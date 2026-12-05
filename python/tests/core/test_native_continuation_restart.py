# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public queued-restart admission for finite cooperative work and owned images."""

import copy
import threading

import numpy as np
import pytest

import holoscan as hs


def compile_restart_graph(graph):
    graph.set_default_clock(graph.add_clock(hs.RealtimeClock, "clock"))
    plan = hs.compile(
        graph,
        hs.CompileOptions(
            serialization_domain_splits=hs.execution.SerializationDomainSplitPolicy.ALLOW,
            lifecycle_transactions=hs.lifecycle.LifecycleTransactionOptions(
                max_pending_requests=8,
                max_pending_transactions=8,
                max_receipts=16,
                max_fenced_operators=8,
                max_candidate_generations=8,
                max_events=128,
                max_audit_records=32,
                max_quiesce_records=32,
                max_rollback_records=64,
            ),
        ),
    )
    assert plan.ok, plan.summary()
    return plan


def admission_options(*, timeout=5.0, stage=hs.lifecycle.LifecycleStage.START):
    return hs.lifecycle.LifecycleRestartAdmissionOptions(
        restart=hs.lifecycle.LifecycleRestartOptions(from_stage=stage),
        admission=hs.lifecycle.LifecycleRestartAdmission.DRAIN_THEN_RESTART,
        drain_timeout=timeout,
    )


def access_policy(target):
    return hs.lifecycle.LifecycleAccessPolicy(
        targets=[target],
        from_stages=[hs.lifecycle.LifecycleStage.START, hs.lifecycle.LifecycleStage.ARM],
    )


def image_pipeline(*, split, seal_initial=False):
    """Hold one sink selection while the image owner is parked on genuine capacity loss."""
    state = {
        "initial_posted": threading.Event(),
        "blocked": threading.Event(),
        "sink_held": threading.Event(),
        "release_sink": threading.Event(),
        "prefix_drained": threading.Event(),
        "later_posted": threading.Event(),
        "all_drained": threading.Event(),
        "senders": [],
        "starts": [],
        "contexts": [],
        "admitted": [],
        "received": [],
    }

    class Requests(hs.Operator):
        ready = hs.NotificationSource("ready")
        out = hs.Output("out", hs.payload.uint32)

        def setup(self, spec):
            spec.notification_source(self.ready, capacity=2)
            spec.output(self.out, max_emits_per_compute=2)
            spec.lifecycle().stage(hs.lifecycle.LifecycleStage.ARM, "arm")

        def arm(self, context):
            state["senders"].append(context.notification_sender(self.ready))

        def contract(self):
            return (
                hs.Contract()
                .trigger(hs.OnNotified(self.ready))
                .allow_continuation()
                .seed_on_run_start()
            )

        def compute(self, context):
            if context.activation_reason() is hs.WorkActivationReason.RUN_START_SEED:
                self.later_sent = False
                self.out.emit(3)
                self.out.emit(1)
                if seal_initial:
                    context.request_source_end_of_stream()
                state["initial_posted"].set()
            elif not self.later_sent:
                self.out.emit(1)
                self.later_sent = True
                state["later_posted"].set()
            else:
                context.request_source_end_of_stream()

    class Images(hs.Operator):
        inp = hs.Input("in", hs.payload.uint32)
        out = hs.Output("out", hs.payload.Tensor)

        def setup(self, spec):
            spec.input(self.inp, queue_depth=2)
            spec.output(self.out, max_emits_per_compute=2).produces_tensor(
                hs.tensor.OutputSpec(
                    storage="pass_through",
                    memory_kind=hs.tensor.MemoryKind.HOST,
                    dtype="uint32",
                    rank=2,
                    bounds=hs.tensor.TensorBounds(max_shape=(2, 2)),
                )
            )

        def start(self):
            state["starts"].append(1)

        def contract(self):
            return hs.Contract().trigger(hs.OnEach(self.inp)).allow_continuation()

        def compute(self, context):
            if context.activation_reason() is hs.WorkActivationReason.INPUT:
                self.count = self.inp.receive_data()
                self.job = len(state["admitted"])
                state["admitted"].append((self.job, self.count, len(state["starts"])))
                if self.job == 0:
                    state["contexts"].append(context)
                self.index = 0
                self.pending = None
            # Two bounded attempts force the first depth-one rejection before the sink retires.
            for _ in range(2):
                if self.pending is None:
                    self.pending = hs.Tensor.as_tensor(
                        np.full((2, 2), self.job * 100 + self.index, dtype=np.uint32)
                    )
                attempt = self.out.try_emit(self.pending)
                if attempt.blocked:
                    context.request_continuation_when_writable(attempt.wait_token)
                    state["blocked"].set()
                    return
                assert attempt.accepted
                self.pending = None
                self.index += 1
                if self.index == self.count:
                    return
            context.request_continuation()

    class Sink(hs.Operator):
        inp = hs.Input("in", hs.payload.Tensor)

        def contract(self):
            return hs.Contract().trigger(hs.OnEach(self.inp))

        def compute(self, context):
            image = np.from_dlpack(self.inp.receive_data())
            value = int(image[0, 0])
            assert image.shape == (2, 2)
            assert np.all(image == value)
            state["received"].append(value)
            if len(state["received"]) == 1:
                assert state["blocked"].wait(timeout=5), "image owner did not register capacity"
                state["sink_held"].set()
                assert state["release_sink"].wait(timeout=5), "driver did not release drain"
            if len(state["received"]) == 4:
                state["prefix_drained"].set()
            if len(state["received"]) == 5:
                state["all_drained"].set()

    graph = hs.Graph("public-continuation-restart")
    source = graph.op(Requests, "requests")
    images = graph.op(Images, "images")
    sink = graph.op(Sink, "sink")
    graph.add_flow(source.out, images["in"], queue_depth=2)
    graph.add_flow(images.out, sink["in"], queue_depth=1)
    graph.lifecycle().allow_external_restart(images)
    if split:
        graph.partition("requests").add(source)
        graph.partition("images").add(images)
        graph.partition("sink").add(sink)
    else:
        graph.partition("pipeline").add(source).add(images).add(sink)
    return graph, compile_restart_graph(graph), images, state


def wait_for_parked_prefix(state):
    assert state["initial_posted"].wait(timeout=3), "both original input records were not accepted"
    assert state["sink_held"].wait(timeout=3), "output capacity is not held"
    assert state["received"] == [0]


def finish_pipeline(session, state, *, post_later=True):
    state["release_sink"].set()
    if post_later:
        assert state["senders"][0].post() is None
    assert state["all_drained"].wait(timeout=3), "accepted image jobs did not finish"
    assert state["senders"][0].post() is None  # Explicitly finish the finite upstream source.
    assert session.wait(timeout=5), "ordered EOS did not drain"
    assert session.termination is hs.RunTermination.COMPLETED
    assert session.diagnostics == []
    assert state["received"] == [0, 1, 2, 100, 200]


# REQ: RUNTIME-116
@pytest.mark.parametrize("split", [False, True], ids=["same-partition", "split-partitions"])
def test_queued_duplicates_preserve_prefix_deadline_and_park_later_upstream_job(split):
    graph, plan, images, state = image_pipeline(split=split)
    with hs.run_async(plan) as session:
        try:
            wait_for_parked_prefix(state)
            first = session.lifecycle_control(access_policy(images))
            second = session.lifecycle_control(access_policy(images))
            default = hs.lifecycle.LifecycleRestartAdmissionOptions(
                restart=hs.lifecycle.LifecycleRestartOptions(
                    from_stage=hs.lifecycle.LifecycleStage.START
                )
            )
            assert default.admission is hs.lifecycle.LifecycleRestartAdmission.REJECT_IF_BUSY
            # Mutating an options object cannot bypass the native submission invariant.
            default.drain_timeout = 1.0
            with pytest.raises(hs.errors.InvalidArgumentError):
                first.request_restart_with_admission(images, default)
            default.drain_timeout = 0.0
            with pytest.raises(hs.errors.LifecycleRunStateError):
                first.request_restart_with_admission(images, default)
            receipt_a = first.request_restart_with_admission(images, admission_options())
            receipt_b = second.request_restart_with_admission(images, admission_options())
            assert receipt_a.receipt_id != receipt_b.receipt_id
            view_a = first.inspect_restart(receipt_a)
            view_b = second.inspect_restart(receipt_b)
            assert view_a.receipt_view.state is (
                hs.lifecycle.LifecycleTransactionState.WAITING_FOR_DRAIN
            )
            assert view_b.receipt_view.state is (
                hs.lifecycle.LifecycleTransactionState.WAITING_FOR_DRAIN
            )
            assert isinstance(view_a.effective_deadline_ns, int)
            assert view_a.effective_deadline_ns == view_b.effective_deadline_ns
            for invalid_timeout in (0.0, -1.0, float("nan"), float("inf"), 1e30):
                with pytest.raises((ValueError, OverflowError, hs.errors.InvalidArgumentError)):
                    first.request_restart_with_admission(
                        images, admission_options(timeout=invalid_timeout)
                    )
                unchanged = first.inspect_restart(receipt_a)
                assert unchanged.receipt_view.state is (
                    hs.lifecycle.LifecycleTransactionState.WAITING_FOR_DRAIN
                )
                assert unchanged.effective_deadline_ns == view_a.effective_deadline_ns
            for incompatible in (
                admission_options(stage=hs.lifecycle.LifecycleStage.ARM),
                admission_options(timeout=7.0),
            ):
                with pytest.raises(hs.errors.LifecycleRunStateError):
                    first.request_restart_with_admission(images, incompatible)
                assert first.inspect_restart(receipt_a).effective_deadline_ns == (
                    view_a.effective_deadline_ns
                )
            # This counted source job is after the accepted cut; it must survive into generation2.
            assert state["senders"][0].post() is None
            state["release_sink"].set()
            terminal_a = first.await_terminal(receipt_a, timeout=5)
            terminal_b = second.await_terminal(receipt_b, timeout=5)
            assert terminal_a.state is hs.lifecycle.LifecycleTransactionState.PUBLISHED
            assert terminal_b.state is hs.lifecycle.LifecycleTransactionState.PUBLISHED
            execution_a = terminal_a.coalesced_into_transaction or terminal_a.transaction_id
            execution_b = terminal_b.coalesced_into_transaction or terminal_b.transaction_id
            assert execution_a > 0
            assert execution_a == execution_b
            finish_pipeline(session, state, post_later=False)
            assert state["admitted"] == [(0, 3, 1), (1, 1, 1), (2, 1, 2)]
            assert state["starts"] == [1, 1]
            expired = state["contexts"][0]
            with pytest.raises(hs.errors.NotReadyError, match="PYTHON_EXECUTION_CONTEXT_EXPIRED"):
                expired.request_restart_with_admission(admission_options())
            with pytest.raises(hs.errors.NotReadyError, match="PYTHON_EXECUTION_CONTEXT_EXPIRED"):
                expired.inspect_restart(receipt_a)
            with pytest.raises(hs.errors.NotReadyError, match="PYTHON_EXECUTION_CONTEXT_EXPIRED"):
                expired.withdraw_restart(receipt_a)
        finally:
            state["release_sink"].set()
    del graph


# REQ: RUNTIME-116
def test_withdrawal_requires_own_contribution_and_last_intent_releases_admission():
    graph, plan, images, state = image_pipeline(split=False)
    with hs.run_async(plan) as session:
        try:
            wait_for_parked_prefix(state)
            first = session.lifecycle_control(access_policy(images))
            second = session.lifecycle_control(access_policy(images))
            restricted = first.restrict(access_policy(images))
            receipt_a = first.request_restart_with_admission(images, admission_options())
            receipt_b = second.request_restart_with_admission(images, admission_options())
            deadline = first.inspect_restart(receipt_a).effective_deadline_ns
            for observer in (second, restricted):
                with pytest.raises(hs.errors.LifecycleRestartUnauthorizedError):
                    observer.withdraw_restart(receipt_a)
            delegated = copy.copy(first)
            assert delegated.withdraw_restart(receipt_a) is None
            assert delegated.withdraw_restart(receipt_a) is None
            assert first.inspect_restart(receipt_a).receipt_view.state is (
                hs.lifecycle.LifecycleTransactionState.WITHDRAWN
            )
            remaining = second.inspect_restart(receipt_b)
            assert remaining.receipt_view.state is (
                hs.lifecycle.LifecycleTransactionState.WAITING_FOR_DRAIN
            )
            assert remaining.effective_deadline_ns == deadline
            assert second.withdraw_restart(receipt_b) is None
            assert second.inspect_restart(receipt_b).receipt_view.state is (
                hs.lifecycle.LifecycleTransactionState.WITHDRAWN
            )
            finish_pipeline(session, state)
            assert state["admitted"] == [(0, 3, 1), (1, 1, 1), (2, 1, 1)]
            assert state["starts"] == [1]
        finally:
            state["release_sink"].set()
    del graph


# REQ: RUNTIME-116
def test_drain_expiry_releases_future_admission_without_restarting_old_work():
    # The target's lane is free; only the downstream lane waits on the driver's bounded event.
    graph, plan, images, state = image_pipeline(split=True)
    with hs.run_async(plan) as session:
        try:
            wait_for_parked_prefix(state)
            control = session.lifecycle_control(access_policy(images))
            receipt = control.request_restart_with_admission(images, admission_options(timeout=0.1))
            deadline = control.inspect_restart(receipt).effective_deadline_ns
            assert isinstance(deadline, int)
            # Await the native expiry state, never infer it from a sleep or a caller wait timeout.
            terminal = control.await_terminal(receipt, timeout=3)
            assert terminal.state is hs.lifecycle.LifecycleTransactionState.DRAIN_EXPIRED
            assert state["starts"] == [1]
            assert state["senders"][0].post() is None
            assert state["later_posted"].wait(timeout=3), (
                "expired cut still blocks upstream admission"
            )
            finish_pipeline(session, state, post_later=False)
            assert state["admitted"] == [(0, 3, 1), (1, 1, 1), (2, 1, 1)]
            assert state["starts"] == [1]
        finally:
            state["release_sink"].set()
    del graph


# REQ: RUNTIME-116
def test_committed_upstream_eos_rejects_drain_before_restart_entry():
    # Same-partition sink entry follows the upstream source's committed EOS retirement.
    graph, plan, images, state = image_pipeline(split=False, seal_initial=True)
    with hs.run_async(plan) as session:
        try:
            wait_for_parked_prefix(state)
            control = session.lifecycle_control(access_policy(images))
            with pytest.raises(hs.errors.LifecycleRunStateError):
                control.request_restart_with_admission(images, admission_options())
            state["release_sink"].set()
            assert session.wait(timeout=5), "rejected restart interfered with committed EOS"
            assert session.termination is hs.RunTermination.COMPLETED
            assert session.diagnostics == []
            assert state["received"] == [0, 1, 2, 100]
            assert state["starts"] == [1]
        finally:
            state["release_sink"].set()
    del graph


# REQ: RUNTIME-116
def test_actual_source_restart_does_not_reseed_and_accepts_a_new_notification():
    first_received = threading.Event()
    senders = []
    reasons = []
    starts = []
    received = []

    class Source(hs.Operator):
        ready = hs.NotificationSource("ready")
        out = hs.Output("out", hs.payload.uint32)

        def setup(self, spec):
            spec.notification_source(self.ready, capacity=1, sender_reference_capacity=2)
            spec.output(self.out, max_emits_per_compute=1)
            spec.lifecycle().stage(hs.lifecycle.LifecycleStage.ARM, "arm")

        def arm(self, context):
            senders.append(context.notification_sender(self.ready))

        def start(self):
            starts.append(1)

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
                self.next_value = 0
            self.out.emit(self.next_value)
            self.next_value += 1
            if reason is hs.WorkActivationReason.NOTIFICATION:
                context.request_source_end_of_stream()

    class Sink(hs.Operator):
        inp = hs.Input("in", hs.payload.uint32)

        def contract(self):
            return hs.Contract().trigger(hs.OnEach(self.inp))

        def compute(self, context):
            received.append(self.inp.receive_data())
            first_received.set()

    graph = hs.Graph("restart-preserves-seed-consumption")
    source = graph.op(Source, "source")
    sink = graph.op(Sink, "sink")
    graph.add_flow(source.out, sink["in"], queue_depth=2)
    graph.partition("pipeline").add(source).add(sink)
    graph.lifecycle().allow_external_restart(source)
    with hs.run_async(compile_restart_graph(graph)) as session:
        assert first_received.wait(timeout=3)
        control = session.lifecycle_control(access_policy(source))
        receipt = control.request_restart_with_admission(
            source, admission_options(stage=hs.lifecycle.LifecycleStage.ARM)
        )
        terminal = control.await_terminal(receipt, timeout=5)
        assert terminal.state is hs.lifecycle.LifecycleTransactionState.PUBLISHED
        assert starts == [1, 1]
        assert len(senders) == 2
        with pytest.raises(hs.errors.StaleEndpointError):
            senders[0].post()
        assert senders[-1].post() is None
        assert session.wait(timeout=5), "post-restart notification and EOS did not drain"
    assert session.termination is hs.RunTermination.COMPLETED
    assert session.diagnostics == []
    assert reasons == [hs.WorkActivationReason.RUN_START_SEED, hs.WorkActivationReason.NOTIFICATION]
    assert received == [0, 1]


# REQ: RUNTIME-116
@pytest.mark.parametrize(
    "policy, timeout, accepted",
    [
        (hs.lifecycle.LifecycleRestartAdmission.REJECT_IF_BUSY, 0.0, True),
        (hs.lifecycle.LifecycleRestartAdmission.REJECT_IF_BUSY, 1.0, False),
        (hs.lifecycle.LifecycleRestartAdmission.DRAIN_THEN_RESTART, 0.0, False),
        (hs.lifecycle.LifecycleRestartAdmission.DRAIN_THEN_RESTART, 1.0, True),
    ],
)
def test_admission_options_constructor_checks_both_policy_timeout_combinations(
    policy, timeout, accepted
):
    # Constructor validation does not turn this mutable options object into a typestate API.
    if accepted:
        options = hs.lifecycle.LifecycleRestartAdmissionOptions(
            admission=policy, drain_timeout=timeout
        )
        assert options.admission == policy
        assert options.drain_timeout == timeout
    else:
        with pytest.raises(ValueError, match="drain_timeout must be"):
            hs.lifecycle.LifecycleRestartAdmissionOptions(admission=policy, drain_timeout=timeout)


# REQ: RUNTIME-116
def test_withdraw_ordinary_restart_reports_invalid_argument_and_preserves_receipt():
    run_ready = threading.Event()

    class StartupWitness(hs.Operator):
        """Signal that runtime can dispatch compute after opening lifecycle ingress."""

        def contract(self):
            return hs.Contract().trigger(hs.OnClock(period=hs.time.ms(10)))

        def compute(self, context):
            if not run_ready.is_set():
                run_ready.set()

    class IdleSource(hs.Operator):
        """Keep the ordinary restart target idle until the test stops the run."""

        ready = hs.NotificationSource("ready")
        out = hs.Output("out", hs.payload.uint32)

        def setup(self, spec):
            spec.notification_source(self.ready, capacity=1)
            spec.output(self.out)

        def contract(self):
            return hs.Contract().trigger(hs.OnNotified(self.ready)).allow_continuation()

        def compute(self, context):
            raise AssertionError("the idle source must not compute")

    class Sink(hs.Operator):
        """Verify that the restarted source publishes no data."""

        inp = hs.Input("in", hs.payload.uint32)

        def contract(self):
            return hs.Contract().trigger(hs.OnEach(self.inp))

        def compute(self, context):
            raise AssertionError("the idle sink must not compute")

    # Graph topology:
    #   [pipeline]  source.out --[depth=1]--> sink.in
    #   [startup]   startup_witness (OnClock 10 ms, no ports, signals run_ready on first compute)
    graph = hs.Graph("ordinary-receipt-withdrawal")
    source = graph.op(IdleSource, "source")
    sink = graph.op(Sink, "sink")
    witness = graph.op(StartupWitness, "startup_witness")
    graph.add_flow(source.out, sink["in"], queue_depth=1)
    graph.partition("pipeline").add(source).add(sink)
    graph.partition("startup").add(witness)
    graph.lifecycle().allow_external_restart(source)
    with hs.run_async(compile_restart_graph(graph)) as session:
        # Key setup: compute dispatch follows startup, so an ordinary restart can be admitted.
        assert run_ready.wait(timeout=3), session.summary()
        control = session.lifecycle_control(access_policy(source))
        receipt = control.request_restart(
            source,
            hs.lifecycle.LifecycleRestartOptions(from_stage=hs.lifecycle.LifecycleStage.START),
        )
        terminal = control.await_terminal(receipt, timeout=3)
        assert terminal.state is hs.lifecycle.LifecycleTransactionState.PUBLISHED
        # Key assertion: withdrawal rejects the ordinary receipt and preserves its terminal state.
        with pytest.raises(hs.errors.InvalidArgumentError, match="cause=ordinary_restart_receipt"):
            control.withdraw_restart(receipt)
        assert control.inspect(receipt).state is hs.lifecycle.LifecycleTransactionState.PUBLISHED
        session.request_stop()
        assert session.wait(timeout=3)
    assert session.termination is hs.RunTermination.STOPPED
    assert session.diagnostics == []
