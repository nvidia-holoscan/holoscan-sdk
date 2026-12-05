# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Python values for the native, lifecycle-owned notification capability."""

import gc
import json
import os
import signal
import threading
import time
import weakref
from importlib import import_module

import pytest

import holoscan as hs


def notified_plan(operator_type, *, options=None, extra_operator_type=None):
    """Give notification tests an independent, single-input startup witness."""
    import_module("holoscan_test_support")
    started = threading.Event()
    observed = []

    class StartupWitness(hs.Operator):
        inp = hs.Input("in", hs.payload.uint32)

        def setup(self, spec):
            spec.input(self.inp, queue_depth=1)

        def compute(self, context):
            observed.append(self.inp.receive().data)
            started.set()

    graph = hs.Graph("native-notification-sender")
    source = graph.op("holoscan.test.CounterSource", "startup_source", limit=1)
    witness = graph.op(StartupWitness, "startup_witness")
    probe = graph.op(operator_type, "probe")
    graph.add_flow(source.out, witness["in"], queue_depth=1)
    if options is not None:
        graph.lifecycle().allow_external_restart(probe)
    if extra_operator_type is not None:
        graph.op(extra_operator_type, "other")
    graph.set_default_clock(graph.add_clock(hs.RealtimeClock, "clock"))
    plan = hs.compile(graph) if options is None else hs.compile(graph, options)
    assert plan.ok, plan.summary()
    document = json.loads(plan.json())
    assert any(
        {"startup_witness", "probe"} <= set(partition["operator_paths"])
        for partition in document["partitions"]
    )
    assert len({row["process_group"] for row in document["vertex_process_placements"]}) == 1
    return graph, plan, probe, started, observed


def post_after_retirement(sender):
    """Observe released credit with a bounded test-driver retry and GIL yield."""
    deadline = time.monotonic() + 5
    while True:
        try:
            return sender.post()
        except hs.errors.BackpressuredError:
            assert time.monotonic() < deadline, "notification credit did not retire"
            # Callback return precedes native retirement; yield instead of retaining the GIL.
            time.sleep(0)


# REQ: PY-API-047
def test_notification_sender_is_public_core_capability():
    assert "NotificationSender" in hs.__all__
    assert hs.NotificationSender.__module__ == "holoscan"
    assert callable(hs.lifecycle.LifecycleContext.notification_sender)
    with pytest.raises(TypeError):
        hs.NotificationSender()


# REQ: LIFECYCLE-005
# REQ: RUNTIME-105
# REQ: PY-API-047
def test_notification_sender_posts_after_activation_and_full_retirement():
    senders = []
    startup_entered = threading.Event()
    release_startup = threading.Event()
    compute_entered = threading.Event()
    release_compute = threading.Event()
    second_compute = threading.Event()
    computes = []

    class Probe(hs.Operator):
        ready = hs.NotificationSource("ready")

        def setup(self, spec):
            spec.notification_source(self.ready, capacity=1, sender_reference_capacity=1)
            spec.lifecycle().stage(hs.lifecycle.LifecycleStage.ARM, "arm")

        def contract(self):
            return hs.Contract().trigger(hs.OnNotified(self.ready))

        def arm(self, context):
            # No adapter/resource declaration creates a readiness registry for this run.
            with pytest.raises(hs.errors.LifecycleInvalidCallingContextError) as failure:
                context.binding_origin(self.ready)
            assert failure.value.code is hs.errors.ErrorCode.LIFECYCLE_INVALID_CALLING_CONTEXT
            sender = context.notification_sender(self.ready)
            with pytest.raises(hs.errors.NotReadyError):
                sender.post()
            senders.append(sender)

        def start(self):
            startup_entered.set()
            assert release_startup.wait(5)

        def compute(self, context):
            computes.append(len(computes) + 1)
            if len(computes) == 1:
                compute_entered.set()
                assert release_compute.wait(5)
            else:
                second_compute.set()

    graph, plan, _, started, observed = notified_plan(Probe)
    session = hs.run_async(plan)
    try:
        assert startup_entered.wait(5)
        sender = senders[0]
        assert isinstance(sender, hs.NotificationSender)
        with pytest.raises(hs.errors.NotReadyError):
            sender.post()
        release_startup.set()
        assert started.wait(5)
        assert sender.post() is None
        assert compute_entered.wait(5)
        with pytest.raises(hs.errors.BackpressuredError):
            sender.post()
        release_compute.set()
        assert post_after_retirement(sender) is None
        assert second_compute.wait(5)
    finally:
        release_startup.set()
        release_compute.set()
        session.request_stop()
        assert session.wait(timeout=5)
        session.wait()
        assert session.is_joined
    assert observed == [1]
    assert computes == [1, 2]
    assert session.diagnostics == []
    with pytest.raises(hs.errors.ClosedError):
        sender.post()
    del graph


# REQ: RUNTIME-105
# REQ: PY-API-047
def test_notification_sender_retains_no_python_or_run_front_owner():
    def closed_capability():
        senders = []

        class Probe(hs.Operator):
            ready = hs.NotificationSource("ready")

            def setup(self, spec):
                spec.notification_source(self.ready, capacity=1)
                spec.lifecycle().stage(hs.lifecycle.LifecycleStage.ARM, "arm")

            def contract(self):
                return hs.Contract().trigger(hs.OnNotified(self.ready))

            def arm(self, context):
                senders.append(context.notification_sender(self.ready))

            def compute(self, context):
                pass

        graph, plan, _, started, _ = notified_plan(Probe)
        session = hs.run_async(plan)
        try:
            assert started.wait(5)
        finally:
            session.request_stop()
            assert session.wait(timeout=5)
            session.wait()
            assert session.is_joined
        assert session.diagnostics == []
        owner = weakref.ref(Probe)
        sender = senders.pop()
        del graph, plan, session
        return sender, owner

    sender, owner = closed_capability()
    gc.collect()
    assert owner() is None, "notification sender retained its Python operator factory"
    with pytest.raises(hs.errors.ClosedError):
        sender.post()


# REQ: LIFECYCLE-005
# REQ: PY-API-047
# REQ: OPERATOR-080
def test_notification_sender_acquisition_preserves_stage_owner_and_pool_errors():
    foreign_sources = []
    senders = []
    expired = []
    observed = []

    class Other(hs.Operator):
        ready = hs.NotificationSource("ready")

        def setup(self, spec):
            spec.notification_source(self.ready, capacity=1)
            spec.lifecycle().stage(hs.lifecycle.LifecycleStage.CONFIGURE, "configure")

        def contract(self):
            return hs.Contract().trigger(hs.OnNotified(self.ready))

        def configure(self, context):
            foreign_sources.append(self.ready)

        def compute(self, context):
            pass

    class Probe(hs.Operator):
        ready = hs.NotificationSource("ready")

        def setup(self, spec):
            spec.notification_source(self.ready, capacity=1, sender_reference_capacity=1)
            for stage, method in (
                (hs.lifecycle.LifecycleStage.CONFIGURE, "configure"),
                (hs.lifecycle.LifecycleStage.WARM_UP, "warm_up"),
                (hs.lifecycle.LifecycleStage.ARM, "arm"),
                (hs.lifecycle.LifecycleStage.RELEASE, "release"),
            ):
                spec.lifecycle().stage(stage, method)

        def contract(self):
            return hs.Contract().trigger(hs.OnNotified(self.ready))

        def configure(self, context):
            with pytest.raises(hs.errors.LifecycleInvalidCallingContextError):
                context.notification_sender(self.ready)
            observed.append("configure")

        def warm_up(self, context):
            with pytest.raises(hs.errors.LifecycleInvalidCallingContextError):
                context.notification_sender(self.ready)
            observed.append("warm_up")

        def arm(self, context):
            with pytest.raises(TypeError):
                context.notification_sender(object())
            with pytest.raises(hs.errors.NotReadyError, match="SOURCE_NOT_DECLARED"):
                context.notification_sender(type(self).ready)
            assert len(foreign_sources) == 1
            with pytest.raises(hs.errors.InvalidArgumentError):
                context.notification_sender(foreign_sources[0])
            senders.append(context.notification_sender(self.ready))
            with pytest.raises(hs.errors.ResourceExhaustedError):
                context.notification_sender(self.ready)
            expired.append((context, self.ready))
            observed.append("arm")

        def start(self):
            context, source = expired[0]
            with pytest.raises(hs.errors.NotReadyError, match="PYTHON_LIFECYCLE_CONTEXT_EXPIRED"):
                context.notification_sender(source)
            observed.append("expired_in_start")

        def release(self, context):
            # Normal shutdown closes the registry before Release; Closed has native precedence.
            with pytest.raises(hs.errors.ClosedError):
                context.notification_sender(self.ready)
            observed.append("closed_in_release")

        def compute(self, context):
            pass

    graph, plan, _, started, _ = notified_plan(Probe, extra_operator_type=Other)
    session = hs.run_async(plan)
    try:
        assert started.wait(5)
    finally:
        session.request_stop()
        assert session.wait(timeout=5)
        session.wait()
    assert session.is_joined
    assert session.diagnostics == []
    assert observed == ["configure", "warm_up", "arm", "expired_in_start", "closed_in_release"]
    context, source = expired[0]
    with pytest.raises(hs.errors.NotReadyError, match="PYTHON_LIFECYCLE_CONTEXT_EXPIRED"):
        context.notification_sender(source)
    del graph


def restart_options():
    return hs.CompileOptions(
        lifecycle_transactions=hs.lifecycle.LifecycleTransactionOptions(
            max_pending_requests=2,
            max_pending_transactions=2,
            max_receipts=4,
            max_fenced_operators=4,
            max_candidate_generations=4,
            max_events=64,
            max_audit_records=16,
            max_quiesce_records=16,
            max_rollback_records=16,
        )
    )


@pytest.mark.parametrize("failure_stage", [None, "arm", "start"])
# REQ: LIFECYCLE-005
# REQ: OPERATOR-080
# REQ: PY-API-047
# REQ: RUNTIME-105
def test_notification_sender_arm_restart_publishes_or_restores_authority(failure_stage):
    senders = []
    phases = []
    computes = []
    computed = threading.Event()

    class Probe(hs.Operator):
        ready = hs.NotificationSource("ready")

        def setup(self, spec):
            # Retaining old authority while acquiring a candidate needs a second authority slot.
            spec.notification_source(self.ready, capacity=1, sender_reference_capacity=2)
            spec.lifecycle().stage(hs.lifecycle.LifecycleStage.ARM, "arm")

        def contract(self):
            return hs.Contract().trigger(hs.OnNotified(self.ready))

        def arm(self, context):
            self.phase = context.transition_phase
            phases.append(self.phase)
            if self.phase is hs.lifecycle.LifecycleTransitionPhase.RESTORE_OLD:
                with pytest.raises(hs.errors.LifecycleInvalidCallingContextError):
                    context.notification_sender(self.ready)
                return None
            sender = context.notification_sender(self.ready)
            senders.append(sender)
            with pytest.raises(hs.errors.NotReadyError):
                sender.post()
            if (
                self.phase is hs.lifecycle.LifecycleTransitionPhase.RESTART_FORWARD
                and failure_stage == "arm"
            ):
                return hs.lifecycle.LifecycleStatus.FATAL_FAILURE
            return None

        def start(self):
            if (
                self.phase is hs.lifecycle.LifecycleTransitionPhase.RESTART_FORWARD
                and failure_stage == "start"
            ):
                raise RuntimeError("sender candidate start rejected")
            return None

        def compute(self, context):
            computes.append(len(computes) + 1)
            computed.set()

    graph, plan, probe, started, _ = notified_plan(Probe, options=restart_options())
    session = hs.run_async(plan)
    try:
        assert started.wait(5)
        old = senders[0]
        control = session.lifecycle_control(
            hs.lifecycle.LifecycleAccessPolicy(
                targets=[probe], from_stages=[hs.lifecycle.LifecycleStage.ARM]
            )
        )
        receipt = control.request_restart(
            probe, hs.lifecycle.LifecycleRestartOptions(from_stage=hs.lifecycle.LifecycleStage.ARM)
        )
        terminal = control.await_terminal(receipt, timeout=5)
        assert len(senders) == 2
        candidate = senders[1]
        if failure_stage is None:
            assert terminal.state is hs.lifecycle.LifecycleTransactionState.PUBLISHED
            active, stale = candidate, old
            assert phases == [
                hs.lifecycle.LifecycleTransitionPhase.STARTUP_FORWARD,
                hs.lifecycle.LifecycleTransitionPhase.RESTART_FORWARD,
            ]
        else:
            assert terminal.state is hs.lifecycle.LifecycleTransactionState.ROLLED_BACK
            active, stale = old, candidate
            assert phases[-1] is hs.lifecycle.LifecycleTransitionPhase.RESTORE_OLD
        with pytest.raises(hs.errors.StaleEndpointError):
            stale.post()
        assert active.post() is None
        assert computed.wait(5)
    finally:
        session.request_stop()
        assert session.wait(timeout=5)
        session.wait()
    assert session.is_joined
    assert computes == [1]
    diagnostics = session.diagnostics
    if failure_stage is None:
        assert diagnostics == []
    else:
        assert len(diagnostics) == 1
        diagnostic = diagnostics[0]
        assert diagnostic.token == "RUNTIME_LIFECYCLE_CALLBACK_FAILED"
        assert diagnostic.severity is hs.diagnostics.DiagnosticSeverity.WARNING
        detail = diagnostic.detail
        assert detail is not None
        assert detail.operation is hs.diagnostics.DiagnosticOperation.LIFECYCLE
        assert detail.phase is hs.lifecycle.LifecycleTransitionPhase.RESTART_FORWARD
        assert detail.stage is (
            hs.lifecycle.LifecycleStage.ARM
            if failure_stage == "arm"
            else hs.lifecycle.LifecycleStage.START
        )
        assert detail.role is hs.diagnostics.DiagnosticFailureRole.PRIMARY
        assert detail.operator_path == "probe"
        assert detail.transaction_id == terminal.transaction_id
        assert detail.causes == []
        assert not detail.truncated
        if failure_stage == "arm":
            assert detail.error.code is hs.errors.ErrorCode.LIFECYCLE_STAGE_FAILED
            assert detail.error.message == "lifecycle stage failed without an explanatory error"
        else:
            assert detail.error.code is hs.errors.ErrorCode.FAILURE
            assert "RuntimeError: sender candidate start rejected" in detail.error.message
    with pytest.raises(hs.errors.ClosedError):
        active.post()
    del graph


# REQ: OPERATOR-080
# REQ: PY-API-047
# REQ: RUNTIME-105
def test_notification_sender_start_restart_does_not_reacquire_authority():
    senders = []
    starts = []

    class Probe(hs.Operator):
        ready = hs.NotificationSource("ready")

        def setup(self, spec):
            spec.notification_source(self.ready, capacity=1, sender_reference_capacity=1)
            spec.lifecycle().stage(hs.lifecycle.LifecycleStage.ARM, "arm")

        def contract(self):
            return hs.Contract().trigger(hs.OnNotified(self.ready))

        def arm(self, context):
            senders.append(context.notification_sender(self.ready))

        def start(self):
            starts.append(1)

        def compute(self, context):
            pytest.fail("no notification was posted")

    graph, plan, probe, started, _ = notified_plan(Probe, options=restart_options())
    session = hs.run_async(plan)
    try:
        assert started.wait(5)
        control = session.lifecycle_control(
            hs.lifecycle.LifecycleAccessPolicy(
                targets=[probe], from_stages=[hs.lifecycle.LifecycleStage.START]
            )
        )
        receipt = control.request_restart(
            probe,
            hs.lifecycle.LifecycleRestartOptions(from_stage=hs.lifecycle.LifecycleStage.START),
        )
        terminal = control.await_terminal(receipt, timeout=5)
        assert terminal.state is hs.lifecycle.LifecycleTransactionState.PUBLISHED
        assert len(senders) == 1
        assert starts == [1, 1]
        with pytest.raises(hs.errors.StaleEndpointError):
            senders[0].post()
    finally:
        session.request_stop()
        assert session.wait(timeout=5)
        session.wait()
    assert session.is_joined
    assert session.diagnostics == []
    del graph


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires POSIX fork")
# REQ: PY-API-047
def test_notification_sender_rejects_forked_acquisition_and_post():
    held = []
    entered = threading.Event()
    release = threading.Event()
    computed = threading.Event()

    class Probe(hs.Operator):
        ready = hs.NotificationSource("ready")

        def setup(self, spec):
            spec.notification_source(self.ready, capacity=1)
            spec.lifecycle().stage(hs.lifecycle.LifecycleStage.ARM, "arm")

        def contract(self):
            return hs.Contract().trigger(hs.OnNotified(self.ready))

        def arm(self, context):
            held.append((context, self.ready, context.notification_sender(self.ready)))
            entered.set()
            assert release.wait(5)

        def compute(self, context):
            computed.set()

    graph, plan, _, started, _ = notified_plan(Probe)
    session = hs.run_async(plan)
    child = None
    try:
        assert entered.wait(5)
        child = os.fork()
        if child == 0:
            signal.signal(signal.SIGALRM, signal.SIG_DFL)
            signal.alarm(3)
            try:
                context, source, sender = held.pop()
                for operation in (lambda: context.notification_sender(source), sender.post):
                    with pytest.raises(hs.errors.InvalidArgumentError) as failure:
                        operation()
                    assert failure.value.code is hs.errors.ErrorCode.INVALID_ARGUMENT
                    assert failure.value.token == "PYTHON_NOTIFICATION_SENDER_FORKED_PROCESS"
                del failure, operation, context, source, sender
                gc.collect()
            except BaseException:
                os._exit(1)
            os._exit(0)
        deadline = time.monotonic() + 4
        while True:
            waited, status = os.waitpid(child, os.WNOHANG)
            if waited == child:
                child = None
                break
            assert time.monotonic() < deadline, "child sender operations did not return"
            time.sleep(0.001)
        assert os.waitstatus_to_exitcode(status) == 0
        release.set()
        assert started.wait(5)
        assert held[0][2].post() is None
        assert computed.wait(5)
    finally:
        release.set()
        if child is not None:
            os.kill(child, signal.SIGKILL)
            os.waitpid(child, 0)
        session.request_stop()
        assert session.wait(timeout=5)
        session.wait()
    assert session.is_joined
    assert session.diagnostics == []
    del graph
