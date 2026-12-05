# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Installed, separately instantiated native recipes retain value identity across DSOs."""

import subprocess
import sys
from pathlib import Path

import holoscan as hs  # Initialize the canonical Core binding before the providers.
import installed_provider_a as provider_a
import installed_provider_b as provider_b
import pytest
from holoscan import readiness


HISTORIES = [(True, False, False), (True, True, False), (False, True, True), (False, False, True)]


# REQ: OPERATOR-087
# REQ: OPERATOR-089
@pytest.mark.parametrize("external", [False, True], ids=["factory-default", "external-override"])
def test_hosted_grouped_fd_uses_installed_factory_or_external_owner_without_arm(external):
    # Key setup: both paths use the installed native provider's registered FD getter/factory.
    # Python authors only a grouped declaration and Configure lookup; no Arm hook binds an FD.
    state = provider_b.prepare_lifetime(provider_a._fixture_provider, 9041)
    owner = provider_a.external_device() if external else None
    selected = []
    observed = []

    class Reader(hs.Operator):
        device = hs.ResourceSlot("device", resource_type=provider_a.Device)
        ready = hs.ReadableSource("ready")

        def __init__(self):
            self.binding = readiness.FDReadinessBinding()

        def setup(self, spec):
            spec.resource(
                self.device,
                supply=hs.BindingSupply.EXTERNAL_OR_OPERATOR_DEFAULT,
                factory=hs.ResourceFactory(resource_type=provider_a.Device),
            )
            self.binding.declare(spec, self.ready, resource=self.device)
            spec.lifecycle().stage(hs.lifecycle.LifecycleStage.CONFIGURE, "configure")

        def configure(self, context):
            self.owner = context.resource(self.device)
            selected.append(self.owner)
            expected = hs.BindingOrigin.EXTERNAL if external else hs.BindingOrigin.OPERATOR
            assert context.binding_origin(self.ready) is expected
            if external:
                assert self.owner is owner

        def contract(self):
            return hs.Contract().trigger(hs.OnReadable(self.ready))

        def compute(self, context):
            assert self.owner.in_use and not self.owner.closed
            self.owner.consume()
            observed.append(self.owner.sentinel)
            context.request_completion()

    try:
        graph = hs.Graph("installed-hosted-grouped-fd", default_clock=hs.RealtimeClock)
        operator = graph.op(Reader, "reader")
        plan = hs.compile(graph)
        assert plan.ok, plan.summary()
        with hs.RunBindings() as bindings:
            if external:
                selection = hs.select_resource(operator, "device", resource_type=provider_a.Device)
                readiness.bind_resource_fd(bindings, selection, owner)
            with hs.run_async(plan, bindings=bindings) as session:
                assert session.wait(timeout=5), session.summary()
        assert session.is_joined
        assert session.termination is hs.RunTermination.REQUESTED_COMPLETED, session.summary()
        assert session.diagnostics == [], session.diagnostics
        assert observed == [9041]
        assert len(selected) == 1
        assert not selected[0].in_use
        assert selected[0].closed is (not external)
        # Key assertion: the external owner is the sole allocation, consumes exactly its seeded
        # byte and never runs factory release. The default creates and releases exactly once.
        row = state.snapshot()
        assert (row["creates"], row["releases"], row["consumes"]) == (
            1,
            0 if external else 1,
            1,
        ), row
        assert row["fd_getters"] >= 1, row
        assert row["released_while_leased"] is (not external), row
    finally:
        if owner is not None:
            owner.close()


def exercise(history, condition, mutation=0, at_compile=False):
    author_a, compile_a, run_a = history
    sentinel = 1000 + 100 * author_a + 10 * compile_a + run_a + 200 * condition
    return provider_b.exercise(
        provider_a._fixture_provider,
        author_a,
        compile_a,
        run_a,
        condition,
        mutation,
        at_compile,
        sentinel,
    )


def assert_selected_declarations(row, history):
    counts = row["declaration_counts"]
    assert len(counts) == 16, row
    phases = [counts[offset : offset + 4] for offset in range(0, 16, 4)]
    for index, from_a in enumerate(history):
        delta = [later - earlier for earlier, later in zip(phases[index], phases[index + 1])]
        expected = [0, 0, 0, 0]
        expected[0 if from_a else 2] = 1
        if index:  # Graph authoring calls setup; native Condition storage is made in contract.
            expected[1 if from_a else 3] = 1
        assert delta == expected, (index, history, row)
    assert row["a_setup_address"] != row["b_setup_address"], row
    assert row["a_contract_address"] != row["b_contract_address"], row


# REQ: OPERATOR-087
# REQ: OPERATOR-086
@pytest.mark.parametrize("condition", [False, True], ids=["grouped-fd", "condition"])
@pytest.mark.parametrize("history", HISTORIES, ids=["A-B-B", "A-A-B", "B-A-A", "B-B-A"])
def test_independent_wrappers_accept_same_native_values(history, condition):
    row = exercise(history, condition)
    assert row["plan_ok"], row
    assert row["terminal_within_bound"], row
    assert row["termination"] == 2, row  # RunTermination::kRequestedCompleted, after full wait.
    assert row["tokens"] == [], row
    assert_selected_declarations(row, history)
    assert (row["creates"], row["releases"], row["destroys"], row["computes"]) == (1, 1, 1, 1), row
    assert row["released_while_leased"], row
    assert row["retained_alias_closed"], row
    assert not row["retained_alias_leased"], row
    assert row["computed_sentinel"] == row["sentinel"], row
    assert row["complete_receiver"] != row["computed_receiver"], row
    if condition:
        assert row["samples"] == 1, row
        assert row["evaluated_receiver"] == row["computed_receiver"], row
        assert row["evaluated_sentinel"] == row["sentinel"], row
        assert row["fd_getters"] == 0, row
    else:
        assert row["samples"] == 0, row
        assert row["fd_getters"] > 0, row


def assert_rejected_before_creation(row, at_compile):
    assert (row["creates"], row["releases"], row["destroys"]) == (0, 0, 0), row
    assert (row["samples"], row["computes"], row["fd_getters"]) == (0, 0, 0), row
    if at_compile:
        assert not row["plan_ok"], row
        expected = ("TEMPORAL_CONTRACT_SETUP_FAILED", "RESOURCE_DECLARATION_REPLAY_MISMATCH", "device")
    else:
        assert row["plan_ok"], row
        assert row["terminal_within_bound"], row
        assert row["termination"] == 4, row  # RunTermination::kFailed, after full wait.
        expected = (
            "RUNTIME_OPERATOR_REPLAY_FINGERPRINT_MISMATCH",
            "RUNTIME_OPERATOR_REPLAY_MISMATCH",
            "device",
        )
    assert expected in list(zip(row["tokens"], row["causes"], row["paths"])), row


# REQ: OPERATOR-087
@pytest.mark.parametrize("condition", [False, True], ids=["grouped-fd", "condition"])
@pytest.mark.parametrize("from_a", [True, False], ids=["A-to-B", "B-to-A"])
@pytest.mark.parametrize("at_compile", [True, False], ids=["compile", "run"])
@pytest.mark.parametrize("mutation", [1, 2], ids=["different-create", "different-release"])
def test_distinct_native_function_values_reject_before_acquisition(
    condition, from_a, at_compile, mutation
):
    history = (from_a, not from_a, not from_a) if at_compile else (from_a, from_a, not from_a)
    assert_rejected_before_creation(exercise(history, condition, mutation, at_compile), at_compile)


# REQ: OPERATOR-086
@pytest.mark.parametrize("compile_a", [True, False], ids=["A-to-B", "B-to-A"])
def test_distinct_condition_member_rejects_before_acquisition(compile_a):
    # The compiler constructs native Condition storage. Change the actual member at run replay.
    row = exercise((compile_a, compile_a, not compile_a), True, mutation=3)
    assert_rejected_before_creation(row, False)


# REQ: PY-API-040
# REQ: OPERATOR-087
def test_active_session_owns_supplier_until_native_retirement():
    result = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("lifetime_probe.py"))],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "F2D_LIFETIME_PASS" in result.stdout, result.stdout
