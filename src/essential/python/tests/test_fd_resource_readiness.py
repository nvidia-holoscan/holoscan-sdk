# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Grouped FD declarations using noninstalled native fixture resources."""

import holoscan_test_support as support
import pytest

import holoscan as hs
from holoscan import readiness


# REQ: OPERATOR-087
def test_grouped_fd_failed_declarations_leave_the_source_available_for_retry():
    class Reader(hs.Operator):
        capture = hs.ResourceSlot("capture", resource_type=support.FakeCaptureResource)
        ordinary = hs.ResourceSlot("ordinary", resource_type=support.NonReadableResource)
        ready = hs.ReadableSource("ready")

        def __init__(self):
            self.binding = readiness.FDReadinessBinding()

        def setup(self, spec):
            # Neither failure may declare ready or leave a partial source/resource association.
            with pytest.raises(hs.HoloscanError, match="RESOURCE_NOT_DECLARED"):
                self.binding.declare(spec, self.ready, resource=self.capture)
            spec.resource(self.ordinary, supply=hs.BindingSupply.EXTERNAL_REQUIRED)
            with pytest.raises(hs.HoloscanError, match="RESOURCE_FD_CAPABILITY_REQUIRED"):
                self.binding.declare(spec, self.ready, resource=self.ordinary)
            spec.resource(self.capture, supply=hs.BindingSupply.EXTERNAL_REQUIRED)
            self.binding.declare(spec, self.ready, resource=self.capture)

        def contract(self):
            return hs.Contract().trigger(hs.OnReadable(self.ready))

        def compute(self, ctx):
            ctx.request_completion()

    graph = hs.Graph("grouped-declaration-retry")
    op = graph.op(Reader, "reader")
    graph.set_default_clock(graph.add_clock(hs.RealtimeClock, "clock"))
    plan = hs.compile(graph)
    assert plan.ok, plan.summary()
    capture = support.FakeCaptureResource()
    capture.inject_frame(1)
    with hs.RunBindings() as bindings:
        hs.bind_resource(
            bindings,
            hs.select_resource(op, "ordinary", resource_type=support.NonReadableResource),
            support.NonReadableResource(),
        )
        readiness.bind_resource_fd(
            bindings, hs.select_resource(op, "capture", resource_type=type(capture)), capture
        )
        with hs.run_async(plan, bindings=bindings) as session:
            assert session.wait(timeout=5)
    assert session.termination is hs.RunTermination.REQUESTED_COMPLETED
    capture.close()


# REQ: OPERATOR-087
def test_grouped_fd_declaration_captures_a_native_owner_without_arm():
    observed = []

    class Reader(hs.Operator):
        capture = hs.ResourceSlot("capture", resource_type=support.FakeCaptureResource)
        ready = hs.ReadableSource("ready")

        def __init__(self):
            self.binding = readiness.FDReadinessBinding()

        def setup(self, spec):
            spec.resource(self.capture, supply=hs.BindingSupply.EXTERNAL_REQUIRED)
            with pytest.raises(hs.HoloscanError, match="RESOURCE_OWNER_MISMATCH"):
                self.binding.declare(spec, self.ready, resource=Reader.capture)
            self.binding.declare(spec, self.ready, resource=self.capture)
            spec.lifecycle().stage(hs.lifecycle.LifecycleStage.CONFIGURE, "configure")

        def configure(self, ctx):
            self.owner = ctx.resource(self.capture)

        def start(self):
            self.owner._operator_start()

        def stop(self):
            self.owner._operator_stop()

        def contract(self):
            return hs.Contract().trigger(hs.OnReadable(self.ready))

        def compute(self, ctx):
            observed.append(self.owner.read_frame())
            ctx.request_completion()

    graph = hs.Graph("grouped-fd")
    op = graph.op(Reader, "reader")
    graph.set_default_clock(graph.add_clock(hs.RealtimeClock, "clock"))
    plan = hs.compile(graph)
    assert plan.ok, plan.summary()
    owner = support.FakeCaptureResource()
    owner.inject_frame(42)
    with hs.RunBindings() as bindings:
        readiness.bind_resource_fd(
            bindings, hs.select_resource(op, "capture", resource_type=type(owner)), owner
        )
        with hs.run_async(plan, bindings=bindings) as session:
            assert session.wait(timeout=5)
    assert session.termination is hs.RunTermination.REQUESTED_COMPLETED
    assert observed == [42]
    assert not owner.in_use
    owner.close()


@pytest.mark.parametrize("external", [False, True])
@pytest.mark.parametrize("blocking", [False, True])
# REQ: OPERATOR-087
# REQ: OPERATOR-089
def test_grouped_fd_factory_and_external_override_share_capture_policy(external, blocking):
    support.capture_factory_reset(blocking=blocking)
    observed = []
    starts = []

    class Reader(hs.Operator):
        capture = hs.ResourceSlot("capture", resource_type=support.FakeCaptureResource)
        ready = hs.ReadableSource("ready")

        def __init__(self):
            self.binding = readiness.FDReadinessBinding()

        def setup(self, spec):
            spec.resource(
                self.capture,
                supply=hs.BindingSupply.EXTERNAL_OR_OPERATOR_DEFAULT,
                factory=hs.ResourceFactory(resource_type=support.FakeCaptureResource),
            )
            self.binding.declare(spec, self.ready, resource=self.capture)
            spec.lifecycle().stage(hs.lifecycle.LifecycleStage.CONFIGURE, "configure")

        def configure(self, ctx):
            self.owner = ctx.resource(self.capture)

        def start(self):
            starts.append(True)
            self.owner._operator_start()

        def stop(self):
            self.owner._operator_stop()

        def contract(self):
            return hs.Contract().trigger(hs.OnReadable(self.ready))

        def compute(self, ctx):
            observed.append(self.owner.read_frame())
            ctx.request_completion()

    graph = hs.Graph("grouped-factory")
    op = graph.op(Reader, "reader")
    graph.set_default_clock(graph.add_clock(hs.RealtimeClock, "clock"))
    plan = hs.compile(graph)
    assert plan.ok, plan.summary()
    with hs.RunBindings() as bindings:
        owner = None
        if external:
            owner = support.FakeCaptureResource(nonblocking=not blocking)
            selector = hs.select_resource(op, "capture", resource_type=type(owner))
            if blocking:
                with pytest.raises(hs.HoloscanError, match="FD_NONBLOCK_REQUIRED"):
                    readiness.bind_resource_fd(bindings, selector, owner)
                assert not owner.in_use
                owner.close()
                assert support.capture_factory_counts() == (0, 0)
                return
            owner.inject_frame(73)
            readiness.bind_resource_fd(bindings, selector, owner)
        with hs.run_async(plan, bindings=bindings) as session:
            assert session.wait(timeout=5)
        if blocking:
            assert session.termination is hs.RunTermination.FAILED
            assert starts == []
            assert observed == []
            assert any(
                row.detail
                and row.detail.operator_path == "reader"
                and "FD_NONBLOCK_REQUIRED" in row.detail.error.message
                for row in session.diagnostics
            )
        else:
            assert session.termination is hs.RunTermination.REQUESTED_COMPLETED
            assert observed == [73 if external else 42]
        if owner is not None:
            assert not owner.in_use
            owner.close()
    assert support.capture_factory_counts() == ((0, 0) if external else (1, 1))
