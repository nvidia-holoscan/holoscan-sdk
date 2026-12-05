# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private matched-build bridges reject stale identities before callback dispatch."""

import ctypes
import importlib
import os
import sys
import threading
import types
import weakref

import _bridge_test_support as support
import _callback_test_support as callbacks
import _condition_bridge_mismatch_support as mismatch
import holoscan_test_support as resources
import pytest

import holoscan as hs
import holoscan._core as core
from holoscan import readiness
from holoscan.rdma_readiness import RDMACompletionBinding
from holoscan.readiness import (
    CallbackNotificationBinding,
    FDReadinessBinding,
    bind_fd,
    bind_resource_fd,
)


@pytest.mark.parametrize(
    "module_name,attribute,capsule_name,retired_attribute",
    [
        (
            "holoscan._core",
            "_readiness_bridge_v6",
            "holoscan._core.readiness.v6",
            "_readiness_bridge_v5",
        ),
        (
            "holoscan.readiness._readiness",
            "_callback_bridge_v2",
            "holoscan.essential.callback.v2",
            "_callback_bridge_v1",
        ),
        (
            "holoscan.rdma_readiness._rdma_readiness",
            "_rdma_bridge_v2",
            "holoscan.essential.rdma.v2",
            "_rdma_bridge_v1",
        ),
        (
            "holoscan._core",
            "_resource_condition_bridge_v2",
            "holoscan.native_resource.condition.v2",
            "_resource_condition_bridge_v1",
        ),
    ],
    ids=["core-readiness", "callback", "rdma", "resource-condition"],
)
# REQ: PY-API-048
def test_bridge_exports_only_its_current_matched_family_identity(
    module_name, attribute, capsule_name, retired_attribute
):
    # Key setup: resolve the actual exporter without interpreting an older payload layout.
    module = importlib.import_module(module_name)
    capsule = getattr(module, attribute, None)
    is_valid = ctypes.pythonapi.PyCapsule_IsValid
    is_valid.argtypes = [ctypes.py_object, ctypes.c_char_p]
    is_valid.restype = ctypes.c_int

    # Key assertion: only the current exact identity can authorize the new table layout.
    assert capsule is not None, attribute
    assert is_valid(capsule, capsule_name.encode()) == 1
    assert not hasattr(module, retired_attribute)


ERROR_EXPLANATION = ": requires a complete bridge from the matching SDK and Python binding build"


FAMILIES = {
    "readiness": ("holoscan._core", "_readiness_bridge_v6", "READINESS_BRIDGE_INVALID"),
    "callback": (
        "holoscan.readiness._readiness",
        "_callback_bridge_v2",
        "CALLBACK_BRIDGE_INVALID",
    ),
    "rdma": ("holoscan.rdma_readiness._rdma_readiness", "_rdma_bridge_v2", "RDMA_BRIDGE_INVALID"),
    "condition": (
        "holoscan._core",
        "_resource_condition_bridge_v2",
        "RESOURCE_CONDITION_BRIDGE_INVALID",
    ),
}
PREFIX_DEFECTS = (
    "missing",
    "non-capsule",
    "old-tag",
    "wrong-tag",
    "abi",
    "small-size",
    "large-size",
    "null-sdk",
    "sdk",
    "null-build",
    "build",
)
TAIL_DEFECTS = {
    "readiness": (
        "with_spec",
        "with_lifecycle",
        "readable",
        "notification",
        "doorbell",
        "selection",
        "resource_selection",
        "resource_owner",
        "resource_fd",
        "with_grouped_readable",
    ),
    "callback": ("registration", "emitter"),
    "rdma": ("resource",),
    "condition": ("declared_slot",),
}


def invoke(family, probe=lambda: None):
    if family == "readiness":
        FDReadinessBinding().bind(probe, fd=0)
    elif family == "callback":
        support.callback_emitter(probe)
    elif family == "rdma":
        support.rdma_resource()
    else:
        support.condition(
            object(),
            "ready",
            hs.ConditionOptions(poll_period=hs.time.ms(1), invocation_budget=hs.time.ms(5)),
        )


@pytest.mark.parametrize(
    "family,defect",
    [
        (family, defect)
        for family in FAMILIES
        for defect in (*PREFIX_DEFECTS, *TAIL_DEFECTS[family])
    ],
)
# REQ: PY-API-048
def test_bridge_rejects_each_invalid_prefix_and_required_callback_before_dispatch(
    monkeypatch, family, defect
):
    module_name, attribute, token = FAMILIES[family]
    module = importlib.import_module(module_name)
    support.reset_counts()
    if defect == "missing":
        monkeypatch.delattr(module, attribute)
    else:
        replacement = object() if defect == "non-capsule" else support.make_capsule(family, defect)
        monkeypatch.setattr(module, attribute, replacement)
    with pytest.raises(TypeError, match=f"^{token}{ERROR_EXPLANATION}$"):
        invoke(family)
    assert support.counts()[0] == 0


@pytest.mark.parametrize("family", FAMILIES)
# REQ: PY-API-048
def test_matching_bridge_dispatches(family, monkeypatch):
    module_name, attribute, _ = FAMILIES[family]
    module = importlib.import_module(module_name)
    support.reset_counts()
    monkeypatch.setattr(module, attribute, support.make_capsule(family, "valid"))
    if family in ("condition", "callback"):
        with pytest.raises(RuntimeError, match="^BRIDGE_TEST_CALLBACK_ENTERED$"):
            invoke(family)
    else:
        invoke(family)
    assert support.counts()[0] == 1


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("failure", ["import", "lookup"])
# REQ: PY-API-048
def test_bridge_preserves_ordinary_import_and_lookup_exceptions(monkeypatch, family, failure):
    module_name, attribute, _ = FAMILIES[family]
    if failure == "import":
        monkeypatch.setitem(sys.modules, module_name, None)
        with pytest.raises(ModuleNotFoundError):
            invoke(family)
    else:
        error = RuntimeError("lookup interrupted")
        module = types.ModuleType(module_name)

        def lookup(name):
            assert name == attribute
            raise error

        module.__getattr__ = lookup
        monkeypatch.setitem(sys.modules, module_name, module)
        with pytest.raises(RuntimeError) as caught:
            invoke(family)
        assert caught.value is error


@pytest.mark.parametrize("family", ["readiness", "callback"])
# REQ: PY-API-048
def test_reentrant_callback_retains_exporter_and_capsule_until_return_then_reloads(family):
    # Import actual consumers before replacing the exporter's lookup entry.
    invoke_module = importlib.import_module("holoscan.readiness")
    assert invoke_module is not None
    module_name, attribute, token = FAMILIES[family]
    original = importlib.import_module(module_name)
    events = []
    support.reset_counts()
    module = types.ModuleType(module_name)
    setattr(module, attribute, support.make_capsule(family, "valid"))
    owner = weakref.ref(module, lambda _: events.append(("module", support.counts())))
    sys.modules[module_name] = module
    del module

    def remove_ordinary_roots():
        exported = sys.modules.pop(module_name)
        delattr(exported, attribute)
        del exported
        assert owner() is not None
        assert support.counts()[1:] == (0, 0)

    try:
        if family == "callback":
            with pytest.raises(RuntimeError, match="^BRIDGE_TEST_CALLBACK_ENTERED$"):
                invoke(family, remove_ordinary_roots)
        else:
            invoke(family, remove_ordinary_roots)
        assert owner() is None
        assert support.counts() == (1, 1, 0)
        assert events == [("module", (1, 1, 0))]
        # The next call must resolve the current attribute instead of a stored native pointer.
        replacement = types.ModuleType(module_name)
        sys.modules[module_name] = replacement
        with pytest.raises(TypeError, match=f"^{token}{ERROR_EXPLANATION}$"):
            invoke(family)
        assert support.counts()[0] == 1
    finally:
        sys.modules[module_name] = original


# REQ: PY-API-048
def test_second_load_is_rejected_before_replacing_owners():
    module_name, attribute, token = FAMILIES["readiness"]
    original = importlib.import_module(module_name)
    support.reset_counts()
    module = types.ModuleType(module_name)
    setattr(module, attribute, support.make_capsule("readiness", "valid"))
    owner = weakref.ref(module)
    sys.modules[module_name] = module
    del module
    lookups = []

    def replace_exporter():
        old = sys.modules.pop(module_name)
        delattr(old, attribute)
        del old
        replacement = types.ModuleType(module_name)
        replacement.__getattr__ = lambda name: lookups.append(name)
        sys.modules[module_name] = replacement
        assert owner() is not None
        assert support.counts()[1] == 0

    try:
        with pytest.raises(TypeError, match=f"^{token}{ERROR_EXPLANATION}$"):
            support.load_twice(replace_exporter)
        assert lookups == []
        assert owner() is None
        assert support.counts() == (0, 1, 0)
    finally:
        sys.modules[module_name] = original


@pytest.mark.parametrize("bad_loader", [False, True], ids=["product-holder", "negative-control"])
# REQ: PY-API-048
def test_validation_failure_retains_resolved_exporter_through_native_drain(bad_loader):
    module_name, attribute, token = FAMILIES["callback"]
    original = importlib.import_module(module_name)
    support.reset_counts()
    callbacks._reset_callback_counts()
    events = []
    observations = {}
    module = types.ModuleType(module_name)
    setattr(module, attribute, support.make_capsule("callback", "build"))
    owner = weakref.ref(module, lambda _: events.append(("module", support.counts())))
    sys.modules[module_name] = module
    del module

    def worker(_emitter):
        # Exceptions in this backend callback are translated by the fixture, so report every
        # observation/error and assert on the main thread after the real disconnect/drain.
        try:
            exported = sys.modules.pop(module_name)
            delattr(exported, attribute)
            del exported
            observations["module_alive"] = owner() is not None
            observations["capsule_counts"] = support.counts()[1:]
        except BaseException as error:
            observations["error"] = repr(error)
        finally:
            observations["completed"] = True

    try:
        with pytest.raises(TypeError, match=f"^{token}{ERROR_EXPLANATION}$"):
            callbacks._registration_transfer_cleanup(worker, bad_loader)
        assert observations.get("completed") is True
        assert "error" not in observations, observations
        assert callbacks._callback_counts() == (1, 1)
        expected = {"module_alive": True, "capsule_counts": (0, 0), "completed": True}
        if bad_loader:
            # This deliberate private bad scope must fail the exact product lifetime witness.
            with pytest.raises(AssertionError, match="exporter lost before native drain"):
                assert observations == expected, "exporter lost before native drain"
            assert observations == {
                "module_alive": False,
                "capsule_counts": (1, 0),
                "completed": True,
            }
        else:
            assert observations == expected, "exporter lost before native drain"
        assert owner() is None
        assert support.counts() == (0, 1, 0)
        assert events == [("module", (0, 1, 0))]
    finally:
        sys.modules[module_name] = original


# REQ: PY-API-048
def test_helper_only_mismatch_rejects_current_valid_slot_before_declared_slot(monkeypatch):
    support.reset_counts()
    monkeypatch.setattr(core, "_resource_condition_bridge_v2", support.counted_condition_capsule())
    observed = []

    class NativeReady(hs.Operator):
        backend = hs.ResourceSlot("backend", resource_type=support.BridgeResource)

        def setup(self, spec):
            spec.resource(self.backend)

        def contract(self):
            options = hs.ConditionOptions(
                poll_period=hs.time.ms(1), invocation_budget=hs.time.ms(5)
            )
            before = support.counts()[0]
            with pytest.raises(
                TypeError, match=f"^RESOURCE_CONDITION_BRIDGE_INVALID{ERROR_EXPLANATION}$"
            ):
                mismatch.condition(self.backend)
            assert support.counts()[0] == before
            ready = support.condition(self.backend, "ready", options)
            assert support.counts()[0] == before + 1
            observed.append(True)
            return hs.Contract().trigger(
                hs.OnCondition(ready, firing=hs.ConditionFiring.LEVEL_TRIGGERED)
            )

        def compute(self, context):
            pass

    graph = hs.Graph("helper-only-bridge-mismatch")
    graph.op(NativeReady, "ready")
    graph.set_default_clock(graph.add_clock(hs.RealtimeClock, "clock"))
    plan = hs.compile(graph)
    assert plan.ok, plan.summary()
    assert observed


@pytest.mark.parametrize(
    "call",
    [
        "fd-declare",
        "fd-grouped-declare",
        "fd-bind",
        "fd-stage",
        "resource-fd-stage",
        "callback-declare",
        "callback-bind",
        "rdma-declare",
        "rdma-bind",
    ],
)
# REQ: PY-API-048
def test_every_stored_adapter_method_resolves_current_core_bridge_before_argument_access(
    monkeypatch, call
):
    # Construct all adapters before replacing the Core capsule. A captured old raw pointer would
    # reach argument conversion instead of rejecting the new, incompatible envelope.
    fd = FDReadinessBinding()
    callback = CallbackNotificationBinding()
    rdma = RDMACompletionBinding(acknowledgement_batch_size=1)
    bindings = hs.RunBindings()
    touched = []

    class Descriptor:
        def fileno(self):
            touched.append(True)
            return 0

    actions = {
        "fd-declare": lambda: fd.declare(object(), object()),
        "fd-grouped-declare": lambda: fd.declare(object(), object(), resource=object()),
        "fd-bind": lambda: fd.bind(object(), fd=Descriptor()),
        "fd-stage": lambda: bind_fd(bindings, object(), fd=Descriptor()),
        "resource-fd-stage": lambda: bind_resource_fd(bindings, object(), object()),
        "callback-declare": lambda: callback.declare(object(), object()),
        "callback-bind": lambda: callback.bind(object(), lambda _: None),
        "rdma-declare": lambda: rdma.declare(object(), object()),
        "rdma-bind": lambda: rdma.bind(object(), object()),
    }
    support.reset_counts()
    monkeypatch.setattr(core, "_readiness_bridge_v6", support.make_capsule("readiness", "build"))
    with pytest.raises(TypeError, match=f"^READINESS_BRIDGE_INVALID{ERROR_EXPLANATION}$"):
        actions[call]()
    assert touched == []
    assert support.counts()[0] == 0


# REQ: PY-API-048
def test_private_full_api_gil_probe_distinguishes_scoped_release():
    assert support.gil_probe_calibration() == (True, False)


# REQ: OPERATOR-089
@pytest.mark.skipif(sys.platform != "linux", reason="FD origin fixture requires Linux pipe2")
def test_origin_query_checks_context_and_does_not_infer_non_adapter_ownership():
    saved = []
    worker_errors = []
    checks = []
    condition = hs.condition_flag(
        "condition",
        hs.ConditionOptions(poll_period=hs.time.ms(1), invocation_budget=hs.time.ms(500)),
    )

    class ConditionOwner(hs.Operator):
        def compute(self, _context):
            raise AssertionError("selection-only Condition owner must not run")

        def contract(self):
            return hs.Contract().trigger(
                hs.OnCondition(condition, firing=hs.ConditionFiring.RISING_EDGE)
            )

    condition_graph = hs.Graph("origin-condition-selection")
    condition_owner = condition_graph.op(ConditionOwner, "owner")
    selected_condition = hs.select_condition(condition_owner, "condition")
    slot = hs.ResourceSlot("resource", resource_type=resources.FakeCaptureResource)
    read, write = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)

    class Reader(hs.Operator):
        ready = hs.ReadableSource("ready")
        bare = hs.NotificationSource("bare")
        bell = hs.DoorbellSource("bell")

        def __init__(self):
            self.binding = readiness.FDReadinessBinding()

        def setup(self, spec):
            spec.readable_source(self.ready)
            spec.notification_source(self.bare, capacity=1)
            spec.doorbell_source(self.bell, capacity=1)
            self.binding.declare(spec, self.ready)
            spec.lifecycle().stage(hs.lifecycle.LifecycleStage.CONFIGURE, "configure")

        def configure(self, context):
            assert context.binding_origin(self.ready) is hs.BindingOrigin.EXTERNAL
            with pytest.raises(hs.errors.PermissionDeniedError):
                context.binding_origin(self.bare)
            with pytest.raises(hs.errors.NotReadyError, match="SOURCE_NOT_DECLARED"):
                context.binding_origin(type(self).ready)
            for unsupported in (condition, selected_condition, slot):
                with pytest.raises(TypeError, match="binding_origin requires"):
                    context.binding_origin(unsupported)
            source = self.ready

            def foreign_thread():
                try:
                    context.binding_origin(source)
                except Exception as error:
                    worker_errors.append((type(error), error.code))

            worker = threading.Thread(target=foreign_thread)
            worker.start()
            worker.join(timeout=5)
            assert not worker.is_alive()
            saved.append((context, source))
            checks.append(True)

        def contract(self):
            return hs.Contract().trigger(hs.OnReadable(self.ready))

        def compute(self, context):
            assert os.read(read, 1) == b"x"
            context.request_completion()

    try:
        graph = hs.Graph("origin-query")
        op = graph.op(Reader, "reader")
        graph.set_default_clock(graph.add_clock(hs.RealtimeClock, "clock"))
        plan = hs.compile(graph)
        assert plan.ok, plan.summary()
        with hs.RunBindings() as bindings:
            # Cold typed identity remains valid even without an external adapter consumer.
            for name, family in (("bare", hs.NotificationSource), ("bell", hs.DoorbellSource)):
                selected = hs.select_source(op, name, source_type=family)
                assert selected
                with pytest.raises(hs.errors.IncompatibleError, match="BINDING_FAMILY_MISMATCH"):
                    readiness.bind_fd(bindings, selected, fd=read)
            readiness.bind_fd(
                bindings, hs.select_source(op, "ready", source_type=hs.ReadableSource), fd=read
            )
            with hs.run_async(plan, bindings=bindings) as session:
                assert os.write(write, b"x") == 1
                assert session.wait(timeout=5)
                session.wait()
        assert session.termination is hs.RunTermination.REQUESTED_COMPLETED, session.summary()
        assert not session.diagnostics
        assert checks == [True]
        assert worker_errors == [
            (
                hs.errors.LifecycleInvalidCallingContextError,
                hs.errors.ErrorCode.LIFECYCLE_INVALID_CALLING_CONTEXT,
            )
        ]
        assert len(saved) == 1
        context, source = saved[0]
        with pytest.raises(hs.errors.NotReadyError, match="PYTHON_LIFECYCLE_CONTEXT_EXPIRED"):
            context.binding_origin(source)
    finally:
        os.close(read)
        os.close(write)
