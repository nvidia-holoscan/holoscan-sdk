# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ordinary stable-ABI native provider compiled only against installed SDK headers/targets."""

import holoscan_bridge_provider as provider

import holoscan as hs
from holoscan.rdma_readiness import RDMACompletionResource
from holoscan.readiness import CallbackRegistration


# REQ: PY-API-048
def test_installed_provider_returns_real_typed_native_wrappers():
    registration = provider.registration()
    resource = provider.rdma_resource()
    assert isinstance(registration, CallbackRegistration)
    assert isinstance(resource, RDMACompletionResource)


# REQ: PY-API-048
def test_installed_provider_resource_condition_uses_current_native_slot():
    observed = []

    class Ready(hs.Operator):
        owner = hs.ResourceSlot("owner", resource_type=provider.Resource)

        def setup(self, spec):
            spec.resource(self.owner)

        def contract(self):
            ready = provider.condition(
                self.owner,
                hs.ConditionOptions(
                    poll_period=hs.time.ms(1), invocation_budget=hs.time.ms(500)
                ),
            )
            return hs.Contract().trigger(
                hs.OnCondition(ready, firing=hs.ConditionFiring.LEVEL_TRIGGERED)
            )

        def compute(self, context):
            observed.append(True)
            context.request_completion()

    graph = hs.Graph("installed-bridge-provider")
    operator = graph.op(Ready, "ready")
    graph.set_default_clock(graph.add_clock(hs.RealtimeClock, "clock"))
    selection = hs.select_resource(operator, "owner", resource_type=provider.Resource)
    plan = hs.compile(graph)
    assert plan.ok, plan.summary()
    owner = provider.Resource()
    bindings = hs.RunBindings()
    hs.bind_resource(bindings, selection, owner)
    with hs.run_async(plan, bindings=bindings) as session:
        assert session.wait(timeout=5), session.summary()
    assert session.is_joined
    assert session.termination is hs.RunTermination.REQUESTED_COMPLETED, (
        session.summary()
    )
    assert observed == [True]
