# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Runtime reconstruction must retain the compiled continuation permission and seed."""

import threading

import pytest

import holoscan as hs


def replay_plan(route, enabled, seed):
    """Build a mutable-contract probe; callbacks expose any startup before replay rejection."""
    policy = {"enabled": enabled, "seed": seed}
    callbacks = []
    started = threading.Event()

    class Probe(hs.Operator):
        ready = hs.NotificationSource("ready")
        inp = hs.Input("in", hs.payload.uint32)

        def setup(self, spec):
            if route == "notification":
                spec.notification_source(self.ready, capacity=1)
            else:
                spec.input(self.inp)

        def contract(self):
            contract = hs.Contract()
            if route == "notification":
                contract.trigger(hs.OnNotified(self.ready))
            elif route == "each":
                contract.trigger(hs.OnEach(self.inp))
            else:
                contract.trigger(hs.OnAnyInput())
            if policy["enabled"]:
                contract.allow_continuation()
            if policy["seed"]:
                contract.seed_on_run_start()
            return contract

        def start(self):
            callbacks.append("probe.start")
            started.set()

        def compute(self, context):
            callbacks.append("probe.compute")
            context.request_completion()

    class IdleSource(hs.Operator):
        ready = hs.NotificationSource("ready")
        out = hs.Output("out", hs.payload.uint32)

        def setup(self, spec):
            spec.notification_source(self.ready, capacity=1)
            spec.output(self.out)

        def contract(self):
            return hs.Contract().trigger(hs.OnNotified(self.ready))

        def start(self):
            callbacks.append("source.start")

        def compute(self, context):
            callbacks.append("source.compute")

    # Topology: one notification probe, or idle notification source -> input probe,
    # all on one owner. No publisher or application notification can hide replay failure.
    graph = hs.Graph("continuation-replay")
    probe = graph.op(Probe, "probe")
    owner = graph.partition("owner")
    owner.add(probe)
    if route != "notification":
        source = graph.op(IdleSource, "source")
        owner.add(source)
        graph.add_flow(source.out, probe.inp)
    graph.set_default_clock(graph.add_clock(hs.RealtimeClock, "clock"))
    plan = hs.compile(
        graph,
        hs.CompileOptions(
            serialization_domain_splits=hs.execution.SerializationDomainSplitPolicy.ALLOW
        ),
    )
    assert plan.ok, plan.summary()
    assert callbacks == []
    return plan, policy, callbacks, started


def expect_replay_rejection(plan, callbacks):
    """Bound liveness and join even when the missing check leaves a source idle."""
    with hs.run_async(plan) as session:
        assert session.wait(timeout=5), "mismatched contract was not rejected during reconstruction"
    # Key assertion: no source or probe start/compute callback ran; failure belongs to replay.
    assert session.termination is hs.RunTermination.FAILED
    assert callbacks == []
    diagnostic = next(
        item
        for item in session.diagnostics
        if item.token == "RUNTIME_OPERATOR_REPLAY_FINGERPRINT_MISMATCH"
    )
    assert diagnostic.detail is not None
    assert diagnostic.detail.error.code is hs.errors.ErrorCode.FAILURE
    assert diagnostic.detail.error.message == "RUNTIME_OPERATOR_REPLAY_MISMATCH"


# REQ: CONTRACT-035
# REQ: PY-OP-004
@pytest.mark.parametrize("route", ["notification", "each", "any-input"])
@pytest.mark.parametrize("compiled_enabled", [False, True])
def test_replay_rejects_changed_continuation_permission(route, compiled_enabled):
    # Key setup: freeze one permission, then change only that public contract declaration.
    plan, policy, callbacks, _ = replay_plan(route, compiled_enabled, False)
    policy["enabled"] = not compiled_enabled
    expect_replay_rejection(plan, callbacks)


# REQ: CONTRACT-035
# REQ: PY-OP-004
@pytest.mark.parametrize("compiled_seed", [False, True])
def test_replay_rejects_changed_continuation_seed(compiled_seed):
    # Key setup: keep permission and notification source identical; change only the seed.
    plan, policy, callbacks, _ = replay_plan("notification", True, compiled_seed)
    policy["seed"] = not compiled_seed
    expect_replay_rejection(plan, callbacks)


# REQ: CONTRACT-035
# REQ: PY-OP-004
@pytest.mark.parametrize("enabled,seed", [(False, False), (True, False), (True, True)])
def test_replay_accepts_unchanged_continuation_policy(enabled, seed):
    # Key assertion: the same replay check admits ordinary, unseeded, and seeded declarations.
    plan, _, callbacks, started = replay_plan("notification", enabled, seed)
    with hs.run_async(plan) as session:
        assert started.wait(timeout=5), "matching contract did not reach startup"
        if seed:
            assert session.wait(timeout=5), "matching seed did not compute"
        else:
            session.request_stop()
    assert not session.diagnostics
    assert callbacks.count("probe.start") == 1
    assert callbacks.count("probe.compute") == int(seed)
