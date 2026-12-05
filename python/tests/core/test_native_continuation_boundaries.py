# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Discriminate coalescing, terminal capacity waits, and private-work omissions."""

import threading
import weakref

import holoscan_test_support  # noqa: F401 - registers the existing Singleton POD fixture.
import pytest

import holoscan as hs
from holoscan.schema import String


def compile_local(graph):
    graph.set_default_clock(graph.add_clock(hs.RealtimeClock, "clock"))
    plan = hs.compile(graph)
    assert plan.ok, plan.summary()
    return plan


# REQ: RUNTIME-113
def test_repeated_continuation_requests_preserve_independent_counted_posts():
    """Native posts between identical action calls remain three independent jobs."""
    seed_entered = threading.Event()
    posts_accepted = threading.Event()
    senders = []
    turns = []
    received = []
    accepted = []

    class Source(hs.Operator):
        ready = hs.NotificationSource("ready")
        out = hs.Output("out", hs.payload.uint32)

        def setup(self, spec):
            spec.notification_source(self.ready, capacity=3)
            spec.output(self.out, max_emits_per_compute=1)
            spec.lifecycle().stage(hs.lifecycle.LifecycleStage.ARM, "arm")

        def arm(self, context):
            senders.append(context.notification_sender(self.ready))

        def contract(self):
            return (
                hs.Contract()
                .trigger(hs.OnNotified(self.ready))
                .allow_continuation()
                .seed_on_run_start()
            )

        def compute(self, context):
            reason = context.activation_reason()
            if reason is hs.WorkActivationReason.RUN_START_SEED:
                self.job = 0
                self.index = 0
            elif reason is hs.WorkActivationReason.NOTIFICATION:
                assert self.index == 3
                self.job += 1
                self.index = 0
            else:
                assert reason is hs.WorkActivationReason.CONTINUATION
            turns.append((self.job, self.index, context.tag(), context.origin_tag(), reason))
            self.out.emit(self.job * 10 + self.index)
            self.index += 1
            if self.index < 3:
                context.request_continuation()
                if self.job == 0 and self.index == 1:
                    seed_entered.set()
                    assert posts_accepted.wait(timeout=3), "driver did not post all three jobs"
                # Native posts do not disappear into this callback's repeated next-turn action.
                context.request_continuation()
                context.request_continuation()
            elif self.job == 3:
                context.request_source_end_of_stream()
            # Other job endings return with no action and admit the next counted request.

    class Sink(hs.Operator):
        inp = hs.Input("in", hs.payload.uint32)

        def contract(self):
            return hs.Contract().trigger(hs.OnEach(self.inp))

        def compute(self, context):
            received.append(self.inp.receive_data())

    graph = hs.Graph("coalesced-turns-independent-posts")
    source = graph.op(Source, "source")
    sink = graph.op(Sink, "sink")
    graph.add_flow(source.out, sink["in"], queue_depth=12)
    graph.partition("pipeline").add(source).add(sink)
    with hs.run_async(compile_local(graph)) as session:
        try:
            assert seed_entered.wait(timeout=3), "seed did not enter"
            for index in range(3):
                assert senders[0].post() is None
                accepted.append(index)
            posts_accepted.set()
            assert session.wait(timeout=5), "counted jobs did not drain"
        finally:
            posts_accepted.set()
    assert session.termination is hs.RunTermination.COMPLETED
    assert session.diagnostics == []
    assert accepted == [0, 1, 2]
    assert received == [job * 10 + index for job in range(4) for index in range(3)]
    assert [(job, index) for job, index, *_ in turns] == [
        (job, index) for job in range(4) for index in range(3)
    ]
    assert len({tag for _, _, tag, _, _ in turns}) == 12
    assert len({origin for _, _, _, origin, _ in turns}) == 4
    for job, index, _, origin, reason in turns:
        assert origin == turns[job * 3][2]
        expected = hs.WorkActivationReason.CONTINUATION
        if index == 0:
            expected = (
                hs.WorkActivationReason.RUN_START_SEED
                if job == 0
                else hs.WorkActivationReason.NOTIFICATION
            )
        assert reason is expected


# REQ: RUNTIME-114
@pytest.mark.parametrize("terminal", ["stop", "failure"])
def test_terminal_transition_settles_parked_owner_without_republishing(terminal):
    """A same-partition sink enters only after the blocked producer retires."""
    sink_entered = threading.Event()
    release_sink = threading.Event()
    turns = []
    received = []
    pending_owners = []
    stopped = []

    class Payload:
        def __init__(self, value):
            self.value = value

    class Source(hs.Operator):
        ready = hs.NotificationSource("ready")
        out = hs.Output("out", hs.pyobject)

        def setup(self, spec):
            spec.notification_source(self.ready, capacity=1)
            spec.output(self.out, max_emits_per_compute=2)

        def contract(self):
            return (
                hs.Contract()
                .trigger(hs.OnNotified(self.ready))
                .allow_continuation()
                .seed_on_run_start()
            )

        def compute(self, context):
            turns.append(context.tag())
            assert len(turns) == 1, "terminal transition resumed a parked publication"
            assert self.out.try_emit(Payload(1)).accepted
            self.pending = Payload(2)
            pending_owners.append(weakref.ref(self.pending))
            attempt = self.out.try_emit(self.pending)
            assert attempt.blocked
            assert self.pending.value == 2
            context.request_continuation_when_writable(attempt.wait_token)

        def stop(self):
            # Application ownership survives rejection until application cleanup releases it.
            stopped.append(self.pending.value)
            self.pending = None

    class Sink(hs.Operator):
        inp = hs.Input("in", hs.pyobject)

        def contract(self):
            return hs.Contract().trigger(hs.OnEach(self.inp))

        def compute(self, context):
            received.append(self.inp.receive_data().value)
            sink_entered.set()
            assert release_sink.wait(timeout=3), "driver did not release the selected first value"
            if terminal == "failure":
                raise RuntimeError("parked sink failure sentinel")

    graph = hs.Graph("terminal-parked-owned-payload")
    source = graph.op(Source, "source")
    sink = graph.op(Sink, "sink")
    graph.add_flow(source.out, sink["in"], queue_depth=1)
    graph.partition("pipeline").add(source).add(sink)
    with hs.run_async(compile_local(graph)) as session:
        try:
            assert sink_entered.wait(timeout=3), "producer did not retire into its capacity wait"
            assert pending_owners[0]() is not None
            if terminal == "stop":
                session.request_stop()
            release_sink.set()
            assert session.wait(timeout=5), "terminal transition left parked work unsettled"
        finally:
            release_sink.set()
    expected = hs.RunTermination.STOPPED if terminal == "stop" else hs.RunTermination.FAILED
    assert session.termination is expected
    assert len(turns) == 1
    assert received == [1]
    assert stopped == [2]
    assert pending_owners[0]() is None
    if terminal == "stop":
        assert session.diagnostics == []
    else:
        assert any(
            item.detail is not None and "parked sink failure sentinel" in item.detail.error.message
            for item in session.diagnostics
        )


# REQ: RUNTIME-113
def test_omitted_continuation_finishes_cleanly_but_leaves_private_work_incomplete():
    """No rejected publication exists for the guard to detect in this deliberate bug."""
    received = []
    remaining_at_stop = []

    class Source(hs.Operator):
        ready = hs.NotificationSource("ready")
        out = hs.Output("out", hs.payload.uint32)

        def setup(self, spec):
            spec.notification_source(self.ready, capacity=1)
            spec.output(self.out, max_emits_per_compute=1)

        def contract(self):
            return (
                hs.Contract()
                .trigger(hs.OnNotified(self.ready))
                .allow_continuation()
                .seed_on_run_start()
            )

        def compute(self, context):
            self.out.emit(100)
            context.request_source_end_of_stream()

    class IncompleteJob(hs.Operator):
        inp = hs.Input("in", hs.payload.uint32)
        out = hs.Output("out", hs.payload.uint32)

        def setup(self, spec):
            spec.input(self.inp, queue_depth=1)
            spec.output(self.out, max_emits_per_compute=1)

        def contract(self):
            return hs.Contract().trigger(hs.OnEach(self.inp)).allow_continuation()

        def compute(self, context):
            self.remaining = self.inp.receive_data()
            assert self.out.try_emit(0).accepted
            self.remaining -= 1
            # Deliberately omit request_continuation(): successful return completes this work.

        def stop(self):
            remaining_at_stop.append(self.remaining)

    class Sink(hs.Operator):
        inp = hs.Input("in", hs.payload.uint32)

        def contract(self):
            return hs.Contract().trigger(hs.OnEach(self.inp))

        def compute(self, context):
            received.append(self.inp.receive_data())

    graph = hs.Graph("private-work-is-not-a-blocked-obligation")
    source = graph.op(Source, "source")
    incomplete = graph.op(IncompleteJob, "incomplete")
    sink = graph.op(Sink, "sink")
    graph.add_flow(source.out, incomplete["in"], queue_depth=1)
    graph.add_flow(incomplete.out, sink["in"], queue_depth=1)
    graph.partition("pipeline").add(source).add(incomplete).add(sink)
    with hs.run_async(compile_local(graph)) as session:
        assert session.wait(timeout=5), "implicit work completion did not permit ordered EOS"
    assert session.termination is hs.RunTermination.COMPLETED
    assert session.diagnostics == []
    assert received == [0]
    assert received != list(range(100))
    assert remaining_at_stop == [99]


# REQ: RUNTIME-114
@pytest.mark.parametrize("kind", ["pod", "schema"])
def test_unsupported_python_try_emit_keeps_ordinary_payload_publication(kind):
    # Source --POD/schema--> sink: a named, non-consuming refusal followed by one ordinary emit.
    if kind == "pod":
        payload = hs.payload.resolve("holoscan.test.Singleton")
        value = {"count": 3, "ids": (42,), "gains": (0.5,)}
    else:
        payload = String
        value = String(data="retained")
    received = []
    refused = []

    class Source(hs.Operator):
        ready = hs.NotificationSource("ready")
        out = hs.Output("out", payload)

        def setup(self, spec):
            spec.notification_source(self.ready, capacity=1)
            spec.output(self.out, max_emits_per_compute=1)

        def contract(self):
            return (
                hs.Contract()
                .trigger(hs.OnNotified(self.ready))
                .allow_continuation()
                .seed_on_run_start()
            )

        def compute(self, context):
            with pytest.raises(
                hs.errors.NotSupportedError, match="PYTHON_TRY_EMIT_PAYLOAD_UNSUPPORTED"
            ) as error:
                self.out.try_emit(value)
            refused.append(str(error.value))
            self.out.emit(value)
            context.request_source_end_of_stream()

    class Sink(hs.Operator):
        inp = hs.Input("in", payload)

        def compute(self, context):
            received.append(self.inp.receive_data())

    graph = hs.Graph("python-payload-scope")
    source = graph.op(Source, "source")
    sink = graph.op(Sink, "sink")
    graph.add_flow(source.out, sink.inp, queue_depth=2)
    session = hs.run(compile_local(graph))
    assert session.diagnostics == []
    assert len(refused) == len(received) == 1
    assert "source" in refused[0]
    assert "output=out" in refused[0]
    if kind == "pod":
        assert received[0] == value
    else:
        assert received[0].data == "retained"
