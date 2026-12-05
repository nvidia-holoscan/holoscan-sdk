# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native Condition flags used by Python-authored operators; no Python polling callbacks."""

import gc
import sys
from datetime import timedelta

import holoscan_test_support as support
import pytest

import holoscan as hs


def options():
    return hs.ConditionOptions(poll_period=hs.time.ms(1), invocation_budget=hs.time.ms(500))


# REQ: OPERATOR-086
def test_condition_budget_defaults_to_three_and_retains_explicit_positive_limit():
    assert options().max_consecutive_overruns == 3
    assert (
        hs.ConditionOptions(
            invocation_budget=hs.time.ms(1), max_consecutive_overruns=1
        ).max_consecutive_overruns
        == 1
    )
    with pytest.raises(hs.errors.InvalidArgumentError, match="field_name=max_consecutive_overruns"):
        hs.ConditionOptions(invocation_budget=hs.time.ms(1), max_consecutive_overruns=0)


@pytest.mark.parametrize("period", [hs.time.ns(0), hs.time.ns(-1), hs.time.ns(2**63 - 1)])
# REQ: OPERATOR-086
def test_condition_rejects_invalid_declared_period_before_placement(period):
    with pytest.raises(hs.errors.InvalidArgumentError, match="field_name=poll_period"):
        hs.ConditionOptions(invocation_budget=hs.time.ms(1), poll_period=period)


# REQ: OPERATOR-079
# REQ: OPERATOR-086
# REQ: PY-OP-019
def test_firing_is_required_and_python_callables_are_not_conditions():
    binding = hs.condition_flag("ready", options())
    with pytest.raises(TypeError):
        hs.OnCondition(binding)
    with pytest.raises(TypeError):
        hs.OnCondition(binding, hs.ConditionFiring.RISING_EDGE)
    with pytest.raises(TypeError):
        hs.OnCondition(lambda: True, firing=hs.ConditionFiring.RISING_EDGE)
    with pytest.raises(TypeError):
        hs.OnCondition(binding, firing=1)
    assert hs.OnCondition(binding, firing=hs.ConditionFiring.RISING_EDGE)
    assert hs.OnCondition(binding, firing=hs.ConditionFiring.LEVEL_TRIGGERED)
    hs.ConditionOptions(
        poll_period=timedelta(milliseconds=1), invocation_budget=timedelta(milliseconds=500)
    )


@pytest.mark.parametrize("mode,expected", [("RISING_EDGE", 1), ("LEVEL_TRIGGERED", 3)])
# REQ: OPERATOR-079
# REQ: OPERATOR-086
def test_native_flag_is_retained_and_plan_reuses_fresh_python_operators(mode, expected):
    calls = []
    configured = []

    class Consumer(hs.Operator):
        def __init__(self):
            self.count = 0

        def contract(self):
            return hs.Contract().trigger(
                hs.OnCondition(
                    hs.condition_flag("ready", options()), firing=getattr(hs.ConditionFiring, mode)
                )
            )

        def start(self):
            configured.append(self)

        def compute(self, ctx):
            self.count += 1
            calls.append(self.count)
            if self.count == expected:
                ctx.request_completion()

    graph = hs.Graph("native-flag")
    op = graph.op(Consumer, "consumer")
    selected = hs.select_condition(op, "ready")
    graph.set_default_clock(graph.add_clock(hs.RealtimeClock, "clock"))
    plan = hs.compile(graph)
    assert plan.ok, plan.summary()
    for _ in range(2):
        flag = hs.ConditionFlag(initial=True)
        bindings = hs.RunBindings()
        hs.bind_condition_flag(bindings, selected, flag)
        with pytest.raises(hs.errors.DuplicateNameError):
            hs.bind_condition_flag(bindings, selected, flag)
        del flag
        gc.collect()
        session = hs.run_async(plan, bindings=bindings)
        assert session.wait(5)
        session.wait()
        assert session.termination is hs.RunTermination.REQUESTED_COMPLETED, session.summary()
    assert calls == list(range(1, expected + 1)) * 2
    assert len(configured) == 2
    assert configured[0] is not configured[1]


# REQ: COMPILE-138
# REQ: OPERATOR-086
def test_condition_default_clock_obeys_compile_policy_and_reconstructs_after_graph_release():
    configured = []
    calls = []

    class Consumer(hs.Operator):
        def contract(self):
            return hs.Contract().trigger(
                hs.OnCondition(
                    hs.condition_flag("ready", options()),
                    firing=hs.ConditionFiring.LEVEL_TRIGGERED,
                )
            )

        def start(self):
            configured.append(self)

        def compute(self, context):
            calls.append(self)
            context.request_completion()

    graph = hs.Graph("automatic-condition-clock")
    op = graph.op(Consumer, "consumer")
    selected = hs.select_condition(op, "ready")
    compile_options = hs.CompileOptions(require_explicit_clock=True)
    rejected = hs.compile(graph, compile_options)
    assert not rejected.ok
    assert hs.inspect_resolved_defaults(rejected).clocks == []
    compile_options.require_explicit_clock = False
    plan = hs.compile(graph, compile_options)
    assert plan.ok, plan.summary()
    report = hs.inspect_resolved_defaults(plan)
    assert len(report.clocks) == 1
    assert report.clocks[0].origin is hs.execution.ClockOrigin.CORE_SYNTHESIZED
    del graph, op
    gc.collect()
    for _ in range(2):
        bindings = hs.RunBindings()
        hs.bind_condition_flag(bindings, selected, hs.ConditionFlag(initial=True))
        with hs.run_async(plan, bindings=bindings) as session:
            assert session.wait(5), session.summary()
        assert session.termination is hs.RunTermination.REQUESTED_COMPLETED, session.summary()
    assert len(configured) == 2
    assert configured[0] is not configured[1]
    assert calls == configured


# REQ: OPERATOR-079
# REQ: OPERATOR-086
def test_missing_or_foreign_flag_is_an_inspectable_failed_run():
    class Consumer(hs.Operator):
        def contract(self):
            return hs.Contract().trigger(
                hs.OnCondition(
                    hs.condition_flag("ready", options()), firing=hs.ConditionFiring.RISING_EDGE
                )
            )

        def compute(self, _ctx):
            pytest.fail("missing or foreign attachment must fail before compute")

    graph = hs.Graph("required-flag")
    op = graph.op(Consumer, "consumer")
    graph.set_default_clock(graph.add_clock(hs.RealtimeClock, "clock"))
    plan = hs.compile(graph)
    assert plan.ok, plan.summary()
    with pytest.raises(hs.errors.NotFoundError):
        hs.select_condition(op, "wrong")
    with pytest.raises(TypeError):
        hs.bind_condition_flag(hs.RunBindings(), hs.select_condition(op, "ready"), object())
    session = hs.run_async(plan)
    session.wait()
    assert session.termination is hs.RunTermination.FAILED
    other = hs.Graph("required-flag")
    foreign = other.op(Consumer, "consumer")
    bindings = hs.RunBindings()
    hs.bind_condition_flag(
        bindings, hs.select_condition(foreign, "ready"), hs.ConditionFlag(initial=True)
    )
    rejected = hs.run_async(plan, bindings=bindings)
    rejected.wait()
    assert rejected.termination is hs.RunTermination.FAILED


# REQ: OPERATOR-079
# REQ: OPERATOR-086
@pytest.mark.skipif(sys.platform != "linux", reason="native capture fixture requires Linux pipe2")
def test_provider_native_resource_condition_uses_exclusive_owner_and_replays():
    owners = []

    class NativeReady(hs.Operator):
        backend = hs.ResourceSlot("backend", resource_type=support.FakeCaptureResource)

        def setup(self, spec):
            spec.resource(self.backend)
            spec.lifecycle().stage(hs.lifecycle.LifecycleStage.CONFIGURE, "configure")

        def configure(self, ctx):
            self.owner = ctx.resource(self.backend)
            owners.append(self.owner)

        def start(self):
            self.owner._operator_start()

        def stop(self):
            self.owner._operator_stop()

        def contract(self):
            native = support.capture_streaming_condition(
                self.backend, name="streaming", options=options()
            )
            return hs.Contract().trigger(
                hs.OnCondition(native, firing=hs.ConditionFiring.LEVEL_TRIGGERED)
            )

        def compute(self, ctx):
            assert self.owner.streaming
            assert self.owner.in_use
            ctx.request_completion()

    graph = hs.Graph("native-resource-condition")
    op = graph.op(NativeReady, "ready")
    selection = hs.select_resource(op, "backend", resource_type=support.FakeCaptureResource)
    graph.set_default_clock(graph.add_clock(hs.RealtimeClock, "clock"))
    plan = hs.compile(graph)
    assert plan.ok, plan.summary()
    owner = support.FakeCaptureResource()
    for _ in range(2):
        bindings = hs.RunBindings()
        hs.bind_resource(bindings, selection, owner)
        with hs.run_async(plan, bindings=bindings) as session:
            assert session.wait(5)
        assert session.termination is hs.RunTermination.REQUESTED_COMPLETED, session.summary()
        assert not owner.in_use
        assert not owner.streaming
    assert owners == [owner, owner]
    owner.close()
    with pytest.raises(TypeError):
        support.capture_streaming_condition(object(), name="wrong", options=options())
