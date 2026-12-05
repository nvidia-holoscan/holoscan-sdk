# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Finite sources seal admission and naturally drain every accepted cooperative job."""

import json
import threading

import pytest

import holoscan as hs


def compile_local(graph, partitions):
    graph.set_default_clock(graph.add_clock(hs.RealtimeClock, "clock"))
    plan = hs.compile(
        graph,
        hs.CompileOptions(
            serialization_domain_splits=hs.execution.SerializationDomainSplitPolicy.ALLOW
        ),
    )
    assert plan.ok, plan.summary()
    document = json.loads(plan.json())
    assert len(document["partitions"]) == partitions
    assert len({row["process_group"] for row in document["vertex_process_placements"]}) == 1
    return plan


def drain(plan):
    """Wait for natural EOS completion; the context manager stops a failing test safely."""
    with hs.run_async(plan) as session:
        assert session.wait(timeout=5), "accepted jobs and ordered EOS did not drain"
    assert session.termination is hs.RunTermination.COMPLETED
    assert session.diagnostics == []
    return session


# REQ: RUNTIME-115
def test_source_end_of_stream_action_is_public():
    assert callable(hs.ExecutionContext.request_source_end_of_stream)


# REQ: RUNTIME-115
@pytest.mark.parametrize("split", [False, True], ids=["same-partition", "split-partitions"])
def test_seeded_source_emits_exact_zero_through_ninety_nine_and_drains(split):
    """The finite wake-demo replacement needs neither a wake input nor a run-stop request."""
    received = []
    turns = []
    contexts = []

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
            if context.activation_reason() is hs.WorkActivationReason.RUN_START_SEED:
                self.next_value = 0
            turns.append((context.tag(), context.origin_tag()))
            result = self.out.try_emit(self.next_value)
            if result.blocked:
                context.request_continuation_when_writable(result.wait_token)
                return
            assert result.accepted
            self.next_value += 1
            if self.next_value < 100:
                context.request_continuation()
            else:
                context.request_source_end_of_stream()
                context.request_source_end_of_stream()  # An identical action coalesces.
                contexts.append(context)

    class Sink(hs.Operator):
        inp = hs.Input("in", hs.payload.uint32)

        def contract(self):
            return hs.Contract().trigger(hs.OnEach(self.inp))

        def compute(self, context):
            received.append(self.inp.receive_data())

    graph = hs.Graph("finite-seeded-zero-through-ninety-nine")
    source = graph.op(Source, "source")
    sink = graph.op(Sink, "sink")
    graph.add_flow(source.out, sink["in"], queue_depth=1)
    if split:
        graph.partition("source").add(source)
        graph.partition("sink").add(sink)
    else:
        graph.partition("both").add(source).add(sink)
    drain(compile_local(graph, 2 if split else 1))
    assert received == list(range(100))
    assert len(turns) >= 100
    assert len({tag for tag, _ in turns}) == len(turns)
    assert all(origin == turns[0][0] for _, origin in turns)
    for context in contexts:
        with pytest.raises(hs.errors.NotReadyError, match="PYTHON_EXECUTION_CONTEXT_EXPIRED"):
            context.request_source_end_of_stream()


# REQ: RUNTIME-115
@pytest.mark.parametrize("split", [False, True], ids=["same-partition", "split-partitions"])
def test_input_flush_job_finishes_hundred_outputs_before_queued_job_and_eos(split):
    """A real flush count creates owned output values while upstream EOS is pending."""
    source_sealing = threading.Event()
    admitted = []
    produced = []
    received = []
    attempts = {}
    origins = {}
    sealed_at = []

    class Requests(hs.Operator):
        ready = hs.NotificationSource("ready")
        out = hs.Output("out", hs.payload.uint32)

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
            # These are two real application jobs. A bounded two-request queue lets the source
            # close before the first job finishes, while the image/output edge stays depth one.
            self.out.emit(100)
            self.out.emit(1)
            context.request_source_end_of_stream()
            sealed_at.append(len(produced))
            source_sealing.set()

    class Reconstruct(hs.Operator):
        inp = hs.Input("in", hs.payload.uint32)
        out = hs.Output("out", hs.pyobject)

        def setup(self, spec):
            spec.input(self.inp, queue_depth=2)
            spec.output(self.out, max_emits_per_compute=1)

        def contract(self):
            return hs.Contract().trigger(hs.OnEach(self.inp)).allow_continuation()

        def compute(self, context):
            if context.activation_reason() is hs.WorkActivationReason.INPUT:
                if split:
                    # The source owns another partition and never waits on this callback.
                    assert source_sealing.wait(timeout=3), "finite upstream source did not seal"
                self.count = self.inp.receive_data()
                self.job = len(admitted)
                self.index = 0
                self.pending = None
                admitted.append((self.count, len(produced)))
            else:
                assert context.activation_reason() is hs.WorkActivationReason.CONTINUATION
            origins.setdefault(self.job, set()).add(context.origin_tag())
            if self.pending is None:
                self.pending = {"job": self.job, "image": self.index}
            key = (self.job, self.index)
            attempts.setdefault(key, set()).add(id(self.pending))
            result = self.out.try_emit(self.pending)
            if result.blocked:
                context.request_continuation_when_writable(result.wait_token)
                return
            assert result.accepted
            produced.append(self.pending)
            self.pending = None
            self.index += 1
            if self.index < self.count:
                context.request_continuation()
            # Successful return completes this input job. Upstream EOS must wait for all jobs.

    class Sink(hs.Operator):
        inp = hs.Input("in", hs.pyobject)

        def contract(self):
            return hs.Contract().trigger(hs.OnEach(self.inp))

        def compute(self, context):
            received.append(self.inp.receive_data())

    graph = hs.Graph("input-flush-job-ordered-eos")
    requests = graph.op(Requests, "requests")
    reconstruct = graph.op(Reconstruct, "reconstruct")
    sink = graph.op(Sink, "sink")
    graph.add_flow(requests.out, reconstruct["in"], queue_depth=2)
    graph.add_flow(reconstruct.out, sink["in"], queue_depth=1)
    if split:
        graph.partition("requests").add(requests)
        graph.partition("reconstruct").add(reconstruct)
        graph.partition("sink").add(sink)
    else:
        graph.partition("pipeline").add(requests).add(reconstruct).add(sink)
    drain(compile_local(graph, 3 if split else 1))
    assert sealed_at == [0]
    assert admitted == [(100, 0), (1, 100)]
    assert received == [{"job": 0, "image": index} for index in range(100)] + [
        {"job": 1, "image": 0}
    ]
    assert all(actual is owner for actual, owner in zip(received, produced, strict=True))
    assert len(attempts) == 101
    assert all(len(owners) == 1 for owners in attempts.values())
    assert len(origins[0]) == len(origins[1]) == 1
    assert origins[0].isdisjoint(origins[1])


# REQ: RUNTIME-115
def test_source_seal_drains_accepted_notifications_and_rejects_later_posts():
    senders = []
    seed_entered = threading.Event()
    prefix_posted = threading.Event()
    sealed_job_entered = threading.Event()
    post_rejected = threading.Event()
    reasons = []
    received = []

    class Source(hs.Operator):
        ready = hs.NotificationSource("ready")
        out = hs.Output("out", hs.payload.uint32)

        def setup(self, spec):
            spec.notification_source(self.ready, capacity=2)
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
            reasons.append(reason)
            if reason is hs.WorkActivationReason.RUN_START_SEED:
                seed_entered.set()
                assert prefix_posted.wait(timeout=3), "driver did not post the accepted prefix"
                context.request_source_end_of_stream()
                return
            assert reason is hs.WorkActivationReason.NOTIFICATION
            if len(reasons) == 2:
                # Entry to the next job witnesses the seed's committed source seal. The driver
                # now races a post against accepted work, not against complete session teardown.
                sealed_job_entered.set()
                assert post_rejected.wait(timeout=3), "driver did not check sealed admission"
            self.out.emit(len(reasons) - 2)

    class Sink(hs.Operator):
        inp = hs.Input("in", hs.payload.uint32)

        def contract(self):
            return hs.Contract().trigger(hs.OnEach(self.inp))

        def compute(self, context):
            received.append(self.inp.receive_data())

    graph = hs.Graph("notification-prefix-source-eos")
    source = graph.op(Source, "source")
    sink = graph.op(Sink, "sink")
    graph.add_flow(source.out, sink["in"], queue_depth=2)
    graph.partition("both").add(source).add(sink)
    plan = compile_local(graph, 1)
    with hs.run_async(plan) as session:
        try:
            assert seed_entered.wait(timeout=3), "seed callback did not start"
            assert senders[0].post() is None
            assert senders[0].post() is None
            prefix_posted.set()
            assert sealed_job_entered.wait(timeout=3), "accepted notification prefix was lost"
            with pytest.raises(hs.errors.ClosedError):
                senders[0].post()
            post_rejected.set()
            assert session.wait(timeout=5), "accepted notifications did not drain after sealing"
        finally:
            prefix_posted.set()
            post_rejected.set()
    assert session.termination is hs.RunTermination.COMPLETED
    assert session.diagnostics == []
    assert (
        reasons
        == [hs.WorkActivationReason.RUN_START_SEED] + [hs.WorkActivationReason.NOTIFICATION] * 2
    )
    assert received == [0, 1]


# REQ: RUNTIME-115
def test_inputful_source_eos_misuse_remains_failure_when_caught():
    caught = []

    class Source(hs.Operator):
        ready = hs.NotificationSource("ready")
        out = hs.Output("out", hs.payload.uint32)

        def setup(self, spec):
            spec.notification_source(self.ready, capacity=1)
            spec.output(self.out)

        def contract(self):
            return (
                hs.Contract()
                .trigger(hs.OnNotified(self.ready))
                .allow_continuation()
                .seed_on_run_start()
            )

        def compute(self, context):
            self.out.emit(1)
            context.request_source_end_of_stream()

    class Inputful(hs.Operator):
        inp = hs.Input("in", hs.payload.uint32)

        def contract(self):
            return hs.Contract().trigger(hs.OnEach(self.inp)).allow_continuation()

        def compute(self, context):
            assert self.inp.receive_data() == 1
            with pytest.raises(hs.errors.InvalidArgumentError):
                context.request_source_end_of_stream()
            caught.append(True)

    graph = hs.Graph("inputful-source-eos-misuse")
    source = graph.op(Source, "source")
    inputful = graph.op(Inputful, "inputful")
    graph.add_flow(source.out, inputful["in"], queue_depth=1)
    graph.partition("both").add(source).add(inputful)
    with hs.run_async(compile_local(graph, 1)) as session:
        assert session.wait(timeout=5), "caught invalid source EOS did not fail the work"
    assert session.termination is hs.RunTermination.FAILED
    assert caught == [True]
