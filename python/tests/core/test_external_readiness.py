# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public native readiness state and run attachment contracts."""

import copy
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

import holoscan as hs


# REQ: OPERATOR-092
def test_condition_flag_exposes_explicit_native_boolean_state():
    flag = hs.ConditionFlag(initial=False)
    assert flag.get() is False
    flag.set(True)
    assert flag.get() is True
    flag.set(True)
    assert flag.get() is True
    flag.set(False)
    assert flag.get() is False
    assert hs.ConditionFlag(initial=True).get() is True


# REQ: OPERATOR-092
def test_condition_flag_rejects_implicit_initial_state_and_non_boolean_values():
    with pytest.raises(TypeError):
        hs.ConditionFlag()
    for value in (None, 0, 1, "true", object(), lambda: True):
        with pytest.raises(TypeError):
            hs.ConditionFlag(initial=value)
        flag = hs.ConditionFlag(initial=False)
        with pytest.raises(TypeError):
            flag.set(value)
        assert flag.get() is False


# REQ: OPERATOR-093
# REQ: OPERATOR-088
# REQ: PY-OP-019
def test_hosted_readable_declarations_replay_per_instance_and_select_by_type():
    class Reader(hs.Operator):
        ready = hs.ReadableSource("ready")

        def setup(self, spec):
            spec.readable_source(self.ready, capacity=1)

        def contract(self):
            return hs.Contract().trigger(hs.OnReadable(self.ready))

        def compute(self, context):
            pass

    graph = hs.Graph("python-readable-selection")
    first = graph.op(Reader, "first")
    second = graph.op(Reader, "second")
    graph.set_default_clock(graph.add_clock(hs.RealtimeClock, "clock"))
    assert hs.select_source(first, "ready", source_type=hs.ReadableSource)
    assert hs.select_source(second, "ready", source_type=hs.ReadableSource)
    for _ in range(2):
        plan = hs.compile(graph)
        assert plan.ok, plan.summary()
        rows = json.loads(plan.json())["readiness"]
        assert len(rows) == 2
        assert len({row["owner"] for row in rows}) == 2
        assert all(row["referenced"] and row["name"] == "ready" for row in rows)
    with pytest.raises(hs.errors.NotFoundError, match="BINDING_SOURCE_NOT_FOUND"):
        hs.select_source(first, "wrong", source_type=hs.ReadableSource)
    with pytest.raises(hs.errors.IncompatibleError, match="BINDING_SOURCE_KIND_MISMATCH"):
        hs.select_source(first, "ready", source_type=hs.NotificationSource)


# REQ: OPERATOR-088
def test_hosted_source_rejects_foreign_owner_and_expired_spec():
    saved = []

    class Reader(hs.Operator):
        ready = hs.ReadableSource("ready")

        def setup(self, spec):
            if saved:
                with pytest.raises(hs.HoloscanError, match="SOURCE_OWNER_MISMATCH"):
                    spec.readable_source(saved[0][1], capacity=1)
            spec.readable_source(self.ready, capacity=1)
            saved.append((spec, self.ready))

        def contract(self):
            return hs.Contract().trigger(hs.OnReadable(self.ready))

        def compute(self, context):
            pass

    graph = hs.Graph("source-owner-boundary")
    graph.op(Reader, "first")
    graph.op(Reader, "second")
    graph.set_default_clock(graph.add_clock(hs.RealtimeClock, "clock"))
    plan = hs.compile(graph)
    assert plan.ok, plan.summary()
    with pytest.raises(hs.errors.NotReadyError, match="OPERATOR_SPEC_EXPIRED"):
        saved[0][0].readable_source(saved[0][1], capacity=1)


# REQ: OPERATOR-088
@pytest.mark.parametrize(
    "source_type,declare,trigger,capacity",
    [
        (hs.ReadableSource, "readable_source", hs.OnReadable, 1),
        (hs.NotificationSource, "notification_source", hs.OnNotified, 3),
        (hs.DoorbellSource, "doorbell_source", hs.OnDoorbell, 2),
    ],
)
def test_all_hosted_source_families_replay_inherited_declarations(
    source_type, declare, trigger, capacity
):
    class Base(hs.Operator):
        ready = source_type("ready")

        def setup(self, spec):
            getattr(spec, declare)(self.ready, capacity=capacity)
            with pytest.raises(hs.errors.DuplicateNameError, match="SOURCE_ALREADY_DECLARED"):
                getattr(spec, declare)(self.ready, capacity=capacity)

        def contract(self):
            return hs.Contract().trigger(trigger(self.ready))

        def compute(self, context):
            pass

    class Reader(Base):
        pass

    graph = hs.Graph("source-family")
    op = graph.op(Reader, "reader")
    graph.set_default_clock(graph.add_clock(hs.RealtimeClock, "clock"))
    assert hs.select_source(op, "ready", source_type=source_type)
    with pytest.raises(TypeError, match="BINDING_SOURCE_TYPE_REQUIRED"):
        hs.select_source(op, "ready", source_type=object)
    with pytest.raises(TypeError, match="BINDING_OPERATOR_REQUIRED"):
        hs.select_source(object(), "ready", source_type=source_type)
    for _ in range(2):
        plan = hs.compile(graph)
        assert plan.ok, plan.summary()
        rows = json.loads(plan.json())["readiness"]
        assert len(rows) == 1
        assert rows[0]["capacity"] == capacity


# REQ: OPERATOR-088
def test_source_descriptor_requires_hosted_instance_and_unique_name():
    descriptor = hs.ReadableSource("ready")
    with pytest.raises(TypeError, match="SOURCE_HOSTED_INSTANCE_REQUIRED"):
        descriptor.__get__(object(), object)
    with pytest.raises(hs.errors.NotReadyError, match="SOURCE_NOT_DECLARED"):
        hs.OnReadable(descriptor)

    class Duplicate(hs.Operator):
        first = hs.ReadableSource("ready")
        second = hs.NotificationSource("ready")

        def compute(self, context):
            pass

    graph = hs.Graph("source-duplicate")
    with pytest.raises(hs.HoloscanError, match="SOURCE_NAME_DUPLICATE"):
        graph.op(Duplicate, "reader")


# REQ: OPERATOR-077
# REQ: OPERATOR-089
def test_run_bindings_are_single_run_and_preserve_plan_reuse():
    plan = hs.compile(hs.Graph("empty-binding-run"))
    assert plan.ok, plan.summary()
    bindings = hs.RunBindings()
    with pytest.raises(TypeError):
        copy.copy(bindings)
    with pytest.raises(TypeError):
        copy.deepcopy(bindings)
    first = hs.run(plan, bindings=bindings)
    assert first.termination is hs.RunTermination.COMPLETED
    second = hs.run_async(plan, bindings=bindings)
    assert second.wait(timeout=5)
    second.wait()
    assert second.termination is hs.RunTermination.FAILED
    for _ in range(2):
        with hs.run_async(plan, bindings=hs.RunBindings()) as session:
            assert session.wait(timeout=5)
        assert session.termination is hs.RunTermination.COMPLETED
    assert hs.run(plan).termination is hs.RunTermination.COMPLETED


# REQ: OPERATOR-089
def test_concurrent_python_starts_can_consume_a_binding_set_only_once():
    plan = hs.compile(hs.Graph("concurrent-binding-run"))
    bindings = hs.RunBindings()
    gate = Barrier(2)

    def start():
        gate.wait(timeout=5)
        session = hs.run(plan, bindings=bindings)
        return session.termination, session.diagnostics

    with ThreadPoolExecutor(max_workers=2) as threads:
        first = threads.submit(start)
        second = threads.submit(start)
        outcomes = [first.result(timeout=5), second.result(timeout=5)]
    assert sum(outcome is hs.RunTermination.COMPLETED for outcome, _ in outcomes) == 1
    failures = [
        diagnostics for outcome, diagnostics in outcomes if outcome is hs.RunTermination.FAILED
    ]
    assert len(failures) == 1
    assert any(
        diagnostic.detail is not None
        and diagnostic.detail.error.code is hs.errors.ErrorCode.CLOSED
        and "RUN_BINDINGS_CONSUMED" in diagnostic.detail.error.message
        for diagnostic in failures[0]
    )
