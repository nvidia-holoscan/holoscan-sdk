# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed native resources cannot become arbitrary Python object injection."""

import gc
import sys
import threading
import weakref
from typing import get_args, get_origin, get_type_hints

import holoscan_resource_factory_provider as factory_provider
import holoscan_test_support as support
import pytest

import holoscan as hs
from holoscan import readiness


# REQ: PY-API-049
def test_resource_aliases_evaluate_annotations_and_preserve_descriptor_validation():
    slot_alias = hs.ResourceSlot[factory_provider.FactoryResource]
    selector_alias = hs.ResourceSelector[factory_provider.FactoryResource]
    for alias, origin in ((slot_alias, hs.ResourceSlot), (selector_alias, hs.ResourceSelector)):
        assert get_origin(alias) is origin
        assert get_args(alias) == (factory_provider.FactoryResource,)

    declared = []

    class Capture(hs.Operator):
        capture: "hs.ResourceSlot[factory_provider.FactoryResource]" = slot_alias(
            "capture", resource_type=factory_provider.FactoryResource
        )

        def setup(self, spec):
            spec.resource(self.capture, supply=hs.BindingSupply.EXTERNAL_REQUIRED)
            declared.append(self.capture)

        def compute(self, _context):
            raise AssertionError("declaration-only fixture must not execute")

    hints = get_type_hints(Capture)
    assert get_origin(hints["capture"]) is hs.ResourceSlot
    assert get_args(hints["capture"]) == (factory_provider.FactoryResource,)
    assert isinstance(Capture.capture, hs.ResourceSlot)
    assert Capture.capture.name == "capture"
    graph = hs.Graph("generic-resource-syntax")
    op = graph.op(Capture, "capture")
    assert len(declared) == 1
    assert isinstance(declared[0], hs.ResourceSlot)
    assert declared[0].name == "capture"
    selected = hs.select_resource(op, "capture", resource_type=factory_provider.FactoryResource)
    assert isinstance(selected, hs.ResourceSelector)
    assert selected
    with pytest.raises(TypeError):
        selector_alias()
    with pytest.raises(TypeError, match="RESOURCE_REGISTERED_NATIVE_TYPE_REQUIRED"):
        hs.ResourceSlot[object]("unregistered", resource_type=object)


def capture_plan():
    started = threading.Event()
    observed = []
    retained_views = []

    class Capture(hs.Operator):
        capture = hs.ResourceSlot("capture", resource_type=support.FakeCaptureResource)
        ready = hs.ReadableSource("ready")

        def __init__(self):
            self.binding = readiness.FDReadinessBinding()

        def setup(self, spec):
            spec.resource(self.capture, supply=hs.BindingSupply.EXTERNAL_REQUIRED)
            spec.readable_source(self.ready, capacity=1)
            self.binding.declare(spec, self.ready, supply=hs.BindingSupply.EXTERNAL_REQUIRED)
            spec.resource_source(self.capture, self.ready)
            spec.lifecycle().stage(hs.lifecycle.LifecycleStage.CONFIGURE, "configure")
            retained_views.append((spec, self.capture))

        def configure(self, ctx):
            self.owner = ctx.resource(self.capture)
            assert self.owner is not None
            observed.append(self.owner)
            retained_views.append((ctx, self.capture))

        def start(self):
            self.owner._operator_start()
            started.set()

        def stop(self):
            self.owner._operator_stop()

        def contract(self):
            return hs.Contract().trigger(hs.OnReadable(self.ready))

        def compute(self, ctx):
            assert self.owner.read_frame() == 42
            ctx.request_completion()

    graph = hs.Graph("typed-resource-capture")
    op = graph.op(Capture, "capture")
    resource = hs.select_resource(op, "capture", resource_type=support.FakeCaptureResource)
    source = hs.select_source(op, "ready", source_type=hs.ReadableSource)
    graph.set_default_clock(graph.add_clock(hs.RealtimeClock, "clock"))
    plan = hs.compile(graph)
    assert plan.ok, plan.summary()
    return plan, resource, source, started, observed, retained_views


# REQ: OPERATOR-078
# REQ: OPERATOR-087
def test_resource_slot_rejects_unregistered_python_types():
    class Arbitrary:
        pass

    for kind in (object, int, Arbitrary):
        with pytest.raises(TypeError):
            hs.ResourceSlot("slot", resource_type=kind)


# REQ: OPERATOR-078
# REQ: OPERATOR-087
@pytest.mark.skipif(sys.platform != "linux", reason="native capture fixture requires Linux pipe2")
def test_capture_owner_group_and_exclusive_run_use_preserve_plan_reuse():
    plan, resource, source, started, observed, views = capture_plan()
    owner = support.FakeCaptureResource()
    for _ in range(2):
        started.clear()
        with hs.RunBindings() as bindings:
            with pytest.raises(hs.HoloscanError):
                hs.bind_resource(bindings, resource, owner)
            with pytest.raises(hs.HoloscanError):
                readiness.bind_fd(bindings, source, fd=owner.fileno())
            readiness.bind_resource_fd(bindings, resource, owner)
            with hs.run_async(plan, bindings=bindings) as session:
                assert started.wait(5)
                assert owner.in_use
                assert owner.streaming
                with pytest.raises(hs.HoloscanError):
                    owner.close()
                with (
                    hs.RunBindings() as conflict,
                    pytest.raises(hs.HoloscanError, match="RESOURCE_EXCLUSIVE_USE_CONFLICT"),
                ):
                    readiness.bind_resource_fd(conflict, resource, owner)
                owner.inject_frame(42)
                assert session.wait(timeout=5)
            assert session.termination is hs.RunTermination.REQUESTED_COMPLETED
        assert not owner.in_use
        assert not owner.streaming
    assert observed == [owner, owner]
    for view, slot in views:
        operation = view.resource
        with pytest.raises(hs.HoloscanError):
            operation(slot)
    owner.close()


# REQ: OPERATOR-078
# REQ: OPERATOR-087
@pytest.mark.skipif(sys.platform != "linux", reason="native capture fixture requires Linux pipe2")
def test_staged_native_owner_is_retained_and_failed_staging_is_atomic():
    _, resource, _, _, _, _ = capture_plan()
    owner = support.FakeCaptureResource()
    reference = weakref.ref(owner)
    with hs.RunBindings() as bindings:
        with pytest.raises(TypeError):
            readiness.bind_resource_fd(bindings, resource, object())
        readiness.bind_resource_fd(bindings, resource, owner)
        del owner
        gc.collect()
        assert reference() is not None
    gc.collect()
    assert reference() is None


# REQ: OPERATOR-087
@pytest.mark.parametrize("bind", [hs.bind_resource, readiness.bind_resource_fd])
def test_cleared_resource_selector_rejects_binding_before_provider_access(bind):
    class Holder(hs.Operator):
        resource = hs.ResourceSlot("resource", resource_type=support.NonReadableResource)

        def setup(self, spec):
            spec.resource(self.resource, supply=hs.BindingSupply.EXTERNAL_REQUIRED)

        def compute(self, _context):
            raise AssertionError("selector-only fixture must not execute")

    graph = hs.Graph("cleared-resource-selector")
    op = graph.op(Holder, "holder")
    resource = hs.select_resource(op, "resource", resource_type=support.NonReadableResource)
    owner = support.NonReadableResource()
    support._clear_resource_selector_for_test(resource)
    assert not resource
    with (
        hs.RunBindings() as bindings,
        pytest.raises(TypeError, match="RESOURCE_SELECTOR_CLEARED_OR_INVALID"),
    ):
        bind(bindings, resource, owner)
