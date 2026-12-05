# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fresh-process ownership proof; the passive Core observer is private test synchronization."""

import gc
import importlib
import sys
import threading
import weakref
from pathlib import Path

import holoscan as hs
import installed_provider_a as provider_a
import installed_provider_b as provider_b


def main():
    # Load only the noninstalled synchronization helper from test sources. Its native lookup
    # targets the installed holoscan._core already selected by this consumer's PYTHONPATH.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    wait_for_existing_retirements = importlib.import_module(
        "native_session_test_support"
    ).wait_for_existing_retirements

    # The outer imports are deliberately removed too; only this function initially owns them.
    module_a = sys.modules.pop("installed_provider_a")
    module_b = sys.modules.pop("installed_provider_b")
    globals().pop("provider_a")
    globals().pop("provider_b")
    capsule = module_a._fixture_provider
    device_type = module_a.Device
    state = module_b.prepare_lifetime(capsule, 6739)
    started = threading.Event()
    release = threading.Event()
    timed_out = threading.Event()

    class Source(hs.Operator):
        resource = hs.ResourceSlot("device", resource_type=device_type)

        def setup(self, spec):
            spec.resource(
                self.resource,
                supply=hs.BindingSupply.OPERATOR,
                factory=hs.ResourceFactory(resource_type=device_type),
            )
            spec.lifecycle().stage(hs.lifecycle.LifecycleStage.ARM, "arm")

        def contract(self):
            return hs.Contract().trigger(
                hs.OnCondition(
                    module_b.resource_condition(capsule, self.resource),
                    firing=hs.ConditionFiring.LEVEL_TRIGGERED,
                )
            )

        def arm(self, context):
            self.owner = context.resource(self.resource)
            assert self.owner.sentinel == 6739

        def compute(self, context):
            assert self.owner.in_use and not self.owner.closed
            started.set()
            if not release.wait(5):
                timed_out.set()  # Failure watchdog, never the successful release signal.
            context.request_completion()

    graph = hs.Graph("installed-two-dso-lifetime", default_clock=hs.RealtimeClock)
    graph.op(Source, "device")
    plan = hs.compile(graph)
    assert plan.ok, plan.summary()
    session = hs.run_async(plan)
    supplier = weakref.ref(module_a)
    owner_type = weakref.ref(device_type)
    try:
        assert started.wait(5), "compute did not enter"
        # Drop every application/provider reference after all setup/contract replay completed.
        # Closure cells become empty; no bound provider callable or SDK descriptor is retained.
        del module_a._fixture_provider
        del module_a, module_b, capsule, device_type, Source, graph, plan
        gc.collect()
        assert supplier() is not None, "active run lost its supplier"
        assert owner_type() is not None, "active run lost its resource type"
        snapshot = state.snapshot()
        assert (snapshot["creates"], snapshot["releases"], snapshot["destroys"]) == (1, 0, 0), snapshot
        assert snapshot["samples"] >= 1, snapshot
        assert snapshot["evaluated_sentinel"] == 6739, snapshot
        assert snapshot["complete_receiver"] != snapshot["evaluated_receiver"], snapshot
    finally:
        session.request_stop()
        release.set()  # Always release the callback before any fatal check or full join.
        terminal = session.wait(timeout=5)
        session.wait()
    assert terminal, "terminal state was not observed within the bound"
    assert session.is_joined
    assert session.diagnostics == [], session.diagnostics
    assert not timed_out.is_set(), "compute release watchdog expired"
    del session
    # Observes only existing admitted cleanup with the GIL released. It does not create a
    # completion worker, join a run, drain roots, or retain the session front/provider.
    assert wait_for_existing_retirements(5), "native retirement did not settle"
    gc.collect()
    snapshot = state.snapshot()
    assert (snapshot["creates"], snapshot["releases"], snapshot["destroys"]) == (1, 1, 1), snapshot
    assert snapshot["released_while_leased"], snapshot
    assert supplier() is None, "retirement retained the supplier"
    assert owner_type() is None, "retirement retained the resource type"
    print("F2D_LIFETIME_PASS", snapshot)


if __name__ == "__main__":
    main()
