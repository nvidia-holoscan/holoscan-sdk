# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Installed public-header native factory; no private fake bridge and no NIC qualification."""

import gc
import sys
from pathlib import Path

import installed_rdma_provider as provider

import holoscan as hs
from holoscan import rdma_readiness as rdma


# REQ: OPERATOR-083
# REQ: OPERATOR-090
def main():
    prefix = Path(sys.argv[1]).resolve()
    assert Path(hs.__file__).resolve().is_relative_to(prefix)
    assert Path(rdma.__file__).resolve().is_relative_to(prefix)
    assert provider.owners() == 0
    resource = provider.make_resource()
    assert isinstance(resource, rdma.RDMACompletionResource)
    assert provider.owners() == 1
    del resource
    gc.collect()
    assert provider.owners() == 0

    class Consumer(hs.Operator):
        ready = hs.DoorbellSource("ready")

        def __init__(self):
            self.binding = rdma.RDMACompletionBinding(acknowledgement_batch_size=2)

        def setup(self, spec):
            spec.doorbell_source(self.ready, capacity=2)
            self.binding.declare(spec, self.ready)
            spec.lifecycle().stage(hs.lifecycle.LifecycleStage.ARM, "arm")

        def arm(self, context):
            native = provider.make_resource()
            assert provider.owners() == 1
            self.binding.bind(context, native)

        def contract(self):
            return hs.Contract().trigger(hs.OnDoorbell(self.ready))

        def compute(self, _context):
            raise AssertionError("an absent native channel must not reach compute")

    graph = hs.Graph("installed-native-rdma", default_clock=hs.RealtimeClock)
    graph.op(Consumer, "consumer")
    plan = hs.compile(graph)
    assert plan.ok, plan.summary()
    for _ in range(2):
        with hs.run_async(plan) as session:
            assert session.wait(5), session.summary()
        assert session.termination is hs.RunTermination.FAILED
        token = "kInvalidArgument" if provider.backend_compiled else "RDMA_BACKEND_NOT_BUILT"
        assert token in session.summary(), session.summary()
        assert provider.owners() == 0
    print(
        "installed native RDMA factory: retained owner, typed outcome, Plan reuse, cleanup passed"
    )


if __name__ == "__main__":
    main()
