# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native provider recipes and their Python ownership are selected explicitly."""

import subprocess
import sys
import textwrap


def run_provider_case(body):
    prelude = """
import gc
import sys
import weakref
import holoscan as hs
import holoscan_resource_factory_provider as provider
from datetime import timedelta

def graph_for(operator):
    graph = hs.Graph("native-factory")
    graph.op(operator, "source")
    graph.set_default_clock(graph.add_clock(hs.RealtimeClock, "clock"))
    return graph

def collect():
    for _ in range(3):
        gc.collect()
"""
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(prelude) + textwrap.dedent(body)],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stdout + result.stderr


# REQ: OPERATOR-087
# REQ: PY-API-040
def test_registration_does_not_implicitly_select_a_factory():
    run_provider_case("""
class Manual(hs.Operator):
    resource = hs.ResourceSlot("resource", resource_type=provider.FactoryResource)
    def setup(self, spec):
        spec.resource(self.resource, supply=hs.BindingSupply.OPERATOR)
        spec.lifecycle().stage(hs.lifecycle.LifecycleStage.CONFIGURE, "configure")
    def configure(self, ctx):
        assert ctx.resource(self.resource) is None
    def contract(self):
        return hs.Contract().trigger(hs.OnClock(period=timedelta(milliseconds=1)))
    def compute(self, ctx):
        ctx.request_completion()
plan = hs.compile(graph_for(Manual))
assert plan.ok, plan.summary()
with hs.run_async(plan) as session:
    assert session.wait(timeout=5)
assert session.diagnostics == [], session.diagnostics
assert provider.counts() == (0, 0, 0), provider.counts()
""")


# REQ: OPERATOR-087
# REQ: PY-API-040
def test_explicit_native_factory_runs_without_params_and_releases_retained_owner():
    run_provider_case("""
assert provider.factory_registration_available
recipe = hs.ResourceFactory(resource_type=provider.FactoryResource)
retained = []
class Source(hs.Operator):
    resource = hs.ResourceSlot("resource", resource_type=provider.FactoryResource)
    def setup(self, spec):
        spec.resource(self.resource, supply=hs.BindingSupply.OPERATOR, factory=recipe)
        spec.lifecycle().stage(hs.lifecycle.LifecycleStage.CONFIGURE, "configure")
    def configure(self, ctx):
        self.owner = ctx.resource(self.resource)
        retained.append(self.owner)
    def contract(self):
        return hs.Contract().trigger(hs.OnClock(period=timedelta(milliseconds=1)))
    def compute(self, ctx):
        assert self.owner.value == 42
        ctx.request_completion()
plan = hs.compile(graph_for(Source))
assert plan.ok, plan.summary()
with hs.run_async(plan) as session:
    assert session.wait(timeout=5)
assert session.diagnostics == [], session.diagnostics
assert provider.counts() == (1, 1, 0), provider.counts()
assert retained[0].closed and not retained[0].in_use
retained.clear()
collect()
assert provider.counts() == (1, 1, 1), provider.counts()
""")


# REQ: OPERATOR-087
# REQ: PY-API-040
def test_opaque_factory_does_not_hide_a_supplier_reference():
    run_provider_case("""
assert provider.factory_registration_available
recipe = hs.ResourceFactory(resource_type=provider.FactoryResource)
reference = weakref.ref(provider)
del sys.modules[provider.__name__]
del provider
collect()
assert reference() is None, "opaque recipe or registration pins supplier"
""")


# REQ: OPERATOR-087
# REQ: PY-API-040
def test_idle_graph_and_plan_provider_cycles_are_collectable():
    run_provider_case("""
assert provider.factory_registration_available
recipe = hs.ResourceFactory(resource_type=provider.FactoryResource)
class Source(hs.Operator):
    resource = hs.ResourceSlot("resource", resource_type=provider.FactoryResource)
    def setup(self, spec):
        spec.resource(self.resource, supply=hs.BindingSupply.OPERATOR, factory=recipe)
    def contract(self):
        return hs.Contract().trigger(hs.OnClock(period=timedelta(milliseconds=1)))
    def compute(self, ctx):
        ctx.request_completion()
graph = graph_for(Source)
plan = hs.compile(graph)
assert plan.ok, plan.summary()
reference = weakref.ref(provider)
provider.retained_graph = graph
provider.retained_plan = plan
del sys.modules[provider.__name__]
del provider
collect()
assert reference() is not None, "idle native graph/plan failed to retain supplier"
del graph, plan, Source
collect()
assert reference() is None, "supplier/Graph/Plan cycle is hidden from GC"
""")


# REQ: PY-API-040
def test_provider_defined_hosted_graph_cycle_is_collectable():
    run_provider_case("""
provider.__dict__.update(hs=hs, timedelta=timedelta)
exec('''
class Source(hs.Operator):
    resource = hs.ResourceSlot("resource", resource_type=FactoryResource)
    def setup(self, spec):
        self.graph = self.__class__.graph
        spec.resource(self.resource, supply=hs.BindingSupply.OPERATOR)
    def contract(self):
        return hs.Contract().trigger(hs.OnClock(period=timedelta(milliseconds=1)))
    def compute(self, ctx):
        ctx.request_completion()
''', provider.__dict__)
graph = hs.Graph("prototype-cycle", default_clock=hs.RealtimeClock)
provider.Source.graph = graph
graph.op(provider.Source, "source")
reference = weakref.ref(provider)
graph_reference = weakref.ref(graph)
del sys.modules[provider.__name__]
del provider, graph
collect()
assert graph_reference() is None, "authored prototype hides its Graph backedge"
assert reference() is None, "hosted type hides its supplying module"
""")


# REQ: PY-API-040
def test_hosted_plan_copies_release_shared_roots_in_either_order():
    run_provider_case("""
def plans():
    class Source(hs.Operator):
        resource = hs.ResourceSlot("resource", resource_type=provider.FactoryResource)
        def setup(self, spec):
            spec.resource(self.resource, supply=hs.BindingSupply.OPERATOR)
        def contract(self):
            return hs.Contract().trigger(hs.OnClock(period=timedelta(milliseconds=1)))
        def compute(self, ctx):
            ctx.request_completion()
    graph = graph_for(Source)
    first = hs.compile(graph)
    second = hs.compile(graph)
    assert first.ok and second.ok
    # The class is retained by both the capture and the prototype's bound methods.
    Source.plans = [first, second]
    return graph, first, second, weakref.ref(Source)
for first_drop in (0, 1):
    graph, first, second, reference = plans()
    del graph
    references = reference().plans
    survivor = references[1 - first_drop]
    references[first_drop] = None
    del first, second, references
    collect()
    assert reference() is not None
    with hs.run_async(survivor) as session:
        assert session.wait(timeout=5)
    assert session.diagnostics == [], session.diagnostics
    del session, survivor
    collect()
    assert reference() is None, "last Plan leaves hidden hosted roots"
""")


# REQ: PY-API-040
def test_reusable_hosted_plan_does_not_accumulate_run_instances():
    run_provider_case("""
runtime_instances = []
class Source(hs.Operator):
    def setup(self, spec):
        spec.lifecycle().stage(hs.lifecycle.LifecycleStage.CONFIGURE, "configure")
    def configure(self, ctx):
        self.cycle = self
        runtime_instances.append(weakref.ref(self))
    def contract(self):
        return hs.Contract().trigger(hs.OnClock(period=timedelta(milliseconds=1)))
    def compute(self, ctx):
        ctx.request_completion()
graph = graph_for(Source)
plan = hs.compile(graph)
assert plan.ok, plan.summary()
del graph
owners = plan.__dict__["__holoscan_constructor_callbacks__"]
root_count = len(gc.get_referents(owners))
for expected in range(1, 4):
    with hs.run_async(plan) as session:
        assert session.wait(timeout=5)
    assert session.diagnostics == [], session.diagnostics
    del session
    collect()
    assert len(runtime_instances) == expected
    assert all(ref() is None for ref in runtime_instances), "joined run contexts leaked"
    assert len(gc.get_referents(owners)) == root_count, "Plan accumulated replay/run roots"
""")


# REQ: PY-API-040
def test_hosted_setup_failure_releases_prototype_and_allows_retry():
    run_provider_case("""
instances = []
class Source(hs.Operator):
    fail = True
    def __init__(self):
        self.cycle = self
        instances.append(weakref.ref(self))
    def setup(self, spec):
        if self.fail:
            raise ValueError("expected authoring failure")
    def contract(self):
        return hs.Contract().trigger(hs.OnClock(period=timedelta(milliseconds=1)))
    def compute(self, ctx):
        ctx.request_completion()
graph = hs.Graph("rollback", default_clock=hs.RealtimeClock)
try:
    graph.op(Source, "source")
except Exception as error:
    assert "expected authoring failure" in str(error), error
else:
    raise AssertionError("setup unexpectedly succeeded")
collect()
assert all(ref() is None for ref in instances), "failed prototype retained"
Source.fail = False
graph.op(Source, "source")
plan = hs.compile(graph)
assert plan.ok, plan.summary()
with hs.run_async(plan) as session:
    assert session.wait(timeout=5)
assert session.diagnostics == [], session.diagnostics
del session, plan, graph
collect()
assert all(ref() is None for ref in instances), "successful prototype remained after owner drop"
""")


# REQ: PY-API-040
def test_nested_hosted_authoring_preserves_all_outer_and_inner_roots():
    run_provider_case("""
instances = []
class Child(hs.Operator):
    def compute(self, ctx):
        ctx.request_completion()
    def contract(self):
        return hs.Contract().trigger(hs.OnClock(period=timedelta(milliseconds=1)))
class Outer(Child):
    nested = False
    def __init__(self):
        instances.append(weakref.ref(self))
    def setup(self, spec):
        if not self.__class__.nested:
            self.__class__.nested = True
            for index in range(20):
                graph.op(Child, "nested" + str(index))
        for stage in (hs.lifecycle.LifecycleStage.CONFIGURE,
                      hs.lifecycle.LifecycleStage.DISCOVER,
                      hs.lifecycle.LifecycleStage.ALLOCATE,
                      hs.lifecycle.LifecycleStage.WARM_UP,
                      hs.lifecycle.LifecycleStage.ARM,
                      hs.lifecycle.LifecycleStage.RELEASE):
            spec.lifecycle().stage(stage, "lifecycle")
    def lifecycle(self, ctx):
        pass
    def start(self):
        pass
    def stop(self):
        pass
graph = hs.Graph("nested-roots", default_clock=hs.RealtimeClock)
graph.op(Outer, "outer")
plan = hs.compile(graph)
assert plan.ok, plan.summary()
del graph
with hs.run_async(plan) as session:
    assert session.wait(timeout=5)
assert session.diagnostics == [], session.diagnostics
del session, plan
collect()
assert all(ref() is None for ref in instances), "nested authoring retained a prototype"
""")


# REQ: OPERATOR-087
# REQ: PY-API-040
def test_native_factory_supplier_metadata_rejects_without_invoking_python():
    run_provider_case("""
called = []
def forged_supplier():
    called.append(True)
    return provider
provider.FactoryResource._holoscan_native_resource_supplier = forged_supplier
try:
    hs.ResourceFactory(resource_type=provider.FactoryResource)
except TypeError as error:
    assert "RESOURCE_PROVIDER_SUPPLIER_INVALID" in str(error), error
else:
    raise AssertionError("arbitrary supplier callable accepted")
assert called == [], "supplier lookup invoked arbitrary Python"
class NonCallableWeakReference(weakref.ref):
    def __call__(self):
        raise AssertionError("weakref subclass override executed")
provider.FactoryResource._holoscan_native_resource_supplier = NonCallableWeakReference(provider)
assert hs.ResourceFactory(resource_type=provider.FactoryResource)
class Unrelated:
    pass
unrelated = Unrelated()
provider.FactoryResource._holoscan_native_resource_supplier = weakref.ref(unrelated)
try:
    hs.ResourceFactory(resource_type=provider.FactoryResource)
except TypeError as error:
    assert "RESOURCE_PROVIDER_SUPPLIER_INVALID" in str(error), error
else:
    raise AssertionError("nonmodule supplier accepted")
del unrelated
collect()
try:
    hs.ResourceFactory(resource_type=provider.FactoryResource)
except hs.errors.NotReadyError as error:
    assert "RESOURCE_PROVIDER_RELEASED" in str(error), error
else:
    raise AssertionError("expired supplier accepted")
assert provider.counts() == (0, 0, 0)
""")


# REQ: OPERATOR-087
# REQ: PY-API-040
def test_native_resource_envelope_rejects_before_descriptor_callbacks():
    run_provider_case("""
import ctypes
class Prefix(ctypes.Structure):
    _fields_ = [("abi", ctypes.c_uint32), ("size", ctypes.c_size_t),
                ("sdk", ctypes.c_char_p), ("build", ctypes.c_char_p)]
get_name = ctypes.pythonapi.PyCapsule_GetName
get_name.argtypes = [ctypes.py_object]
get_name.restype = ctypes.c_char_p
get_pointer = ctypes.pythonapi.PyCapsule_GetPointer
get_pointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
get_pointer.restype = ctypes.c_void_p
make = ctypes.pythonapi.PyCapsule_New
make.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
make.restype = ctypes.py_object
original = provider.FactoryResource._holoscan_native_resource_v3
name = get_name(original)
address = get_pointer(original, name)
prefix = Prefix.from_address(address)
# Allocate the complete descriptor but poison all bytes beyond its checked envelope.
# Any callback before validation would fail the bounded subprocess rather than pass silently.
for field, value in (("abi", prefix.abi + 1), ("size", prefix.size - 1),
                     ("sdk", b"0.0.0"), ("sdk", None),
                     ("build", b"other-build"), ("build", None)):
    storage = ctypes.create_string_buffer(prefix.size)
    ctypes.memmove(storage, address, ctypes.sizeof(Prefix))
    altered = Prefix.from_buffer(storage)
    setattr(altered, field, value)
    provider.FactoryResource._holoscan_native_resource_v3 = make(
        ctypes.addressof(storage), name, None)
    for construct in (lambda: hs.ResourceFactory(resource_type=provider.FactoryResource),
                      lambda: hs.ResourceSlot("owner", resource_type=provider.FactoryResource)):
        try:
            construct()
        except TypeError as error:
            assert "RESOURCE_PROVIDER_ABI_MISMATCH" in str(error), error
        else:
            raise AssertionError((field, value, "mismatched descriptor accepted"))
storage = ctypes.create_string_buffer(prefix.size)
ctypes.memmove(storage, address, ctypes.sizeof(Prefix))
provider.FactoryResource._holoscan_native_resource_v3 = make(
    ctypes.addressof(storage), name, None)
try:
    hs.ResourceFactory(resource_type=provider.FactoryResource)
except TypeError as error:
    assert "RESOURCE_PROVIDER_DESCRIPTOR_INVALID" in str(error), error
else:
    raise AssertionError("null descriptor functions accepted")
provider.FactoryResource._holoscan_native_resource_v3 = original
assert hs.ResourceFactory(resource_type=provider.FactoryResource)
assert provider.counts() == (0, 0, 0)
""")


# REQ: OPERATOR-087
# REQ: PY-API-040
def test_native_factory_reads_each_declared_scalar_and_sequence_snapshot():
    run_provider_case("""
observed = []
class Source(hs.Operator):
    value = hs.Param(7)
    levels = hs.Param([1, 2], max_elements=4)
    resource = hs.ResourceSlot("resource", resource_type=provider.FactoryResource)
    def setup(self, spec):
        spec.resource(self.resource, supply=hs.BindingSupply.OPERATOR,
                      factory=hs.ResourceFactory(resource_type=provider.FactoryResource))
        spec.lifecycle().stage(hs.lifecycle.LifecycleStage.CONFIGURE, "configure")
    def configure(self, ctx):
        owner = ctx.resource(self.resource)
        observed.append((self.value, owner.value, owner.levels, owner))
    def contract(self):
        return hs.Contract().trigger(hs.OnClock(period=timedelta(milliseconds=1)))
    def compute(self, ctx):
        ctx.request_completion()
graph = hs.Graph("distinct-native-factory-params", default_clock=hs.RealtimeClock)
graph.op(Source, "first", value=7, levels=[3, 4])
graph.op(Source, "second", value=42, levels=[])
plan = hs.compile(graph)
assert plan.ok, plan.summary()
for _ in range(2):
    with hs.run_async(plan) as session:
        assert session.wait(timeout=5)
    assert session.diagnostics == [], session.diagnostics
assert [(a, b, c) for a, b, c, _ in observed] == [(7, 7, [3, 4]), (42, 42, [])] * 2
assert provider.counts() == (4, 4, 0), provider.counts()
for _, _, _, owner in observed:
    assert owner.closed and not owner.in_use
    try:
        owner.read()
    except hs.errors.ClosedError as error:
        assert "FACTORY_OWNER_CLOSED" in str(error)
    else:
        raise AssertionError("closed owner permits I/O")
""")


# REQ: OPERATOR-087
# REQ: PY-API-040
def test_native_factory_reports_located_invalid_parameter_shapes_before_creation():
    run_provider_case("""
for default, field_name, expected in ((True, "value", "FACTORY_VALUE_SHAPE"),
                                      (1001, "value", "FACTORY_VALUE_RANGE"),
                                      (7, "other", "FACTORY_VALUE_MISSING"),
                                      (7, "levels", "FACTORY_LEVELS_SHAPE")):
    class Source(hs.Operator):
        locals()[field_name] = hs.Param(default)
        resource = hs.ResourceSlot("resource", resource_type=provider.FactoryResource)
        def setup(self, spec):
            spec.resource(self.resource, supply=hs.BindingSupply.OPERATOR,
                          factory=hs.ResourceFactory(resource_type=provider.FactoryResource))
        def contract(self):
            return hs.Contract().trigger(hs.OnClock(period=timedelta(milliseconds=1)))
        def compute(self, ctx):
            raise AssertionError("invalid factory reached Compute")
    plan = hs.compile(graph_for(Source))
    assert plan.ok, plan.summary()
    with hs.run_async(plan) as session:
        assert session.wait(timeout=5)
    assert session.termination is hs.RunTermination.FAILED
    details = [item.detail for item in session.diagnostics if item.detail]
    assert any(expected in item.error.message and item.operator_path == "source"
               and item.stage is hs.lifecycle.LifecycleStage.CONFIGURE for item in details), details
assert provider.counts() == (0, 0, 0), provider.counts()
""")


# REQ: OPERATOR-087
# REQ: PY-API-040
def test_failed_native_release_retains_supplier_owner_and_exclusive_lease():
    run_provider_case("""
provider.fail_release(True)
retained = []
class Source(hs.Operator):
    resource = hs.ResourceSlot("resource", resource_type=provider.FactoryResource)
    def setup(self, spec):
        spec.resource(self.resource, supply=hs.BindingSupply.OPERATOR,
                      factory=hs.ResourceFactory(resource_type=provider.FactoryResource))
        spec.lifecycle().stage(hs.lifecycle.LifecycleStage.CONFIGURE, "configure")
    def configure(self, ctx):
        retained.append(ctx.resource(self.resource))
    def contract(self):
        return hs.Contract().trigger(hs.OnClock(period=timedelta(milliseconds=1)))
    def compute(self, ctx):
        ctx.request_completion()
graph = graph_for(Source)
plan = hs.compile(graph)
assert plan.ok, plan.summary()
reference = weakref.ref(provider)
with hs.run_async(plan) as session:
    assert session.wait(timeout=5)
assert session.termination is hs.RunTermination.FAILED
assert any(item.detail and "FACTORY_RELEASE_FAILED" in item.detail.error.message
           and item.detail.operator_path == "source" for item in session.diagnostics)
assert retained[0].in_use and not retained[0].closed
assert provider.counts() == (1, 1, 0), provider.counts()
del sys.modules[provider.__name__]
del provider, Source, graph, plan, session
retained.clear()
collect()
assert reference() is not None, "uncertain native callback image owner was released"
assert reference().counts() == (1, 1, 0), "quarantine retried release or destroyed native owner"
""")


# REQ: OPERATOR-087
# REQ: PY-API-040
def test_registered_native_factory_identity_cannot_change():
    run_provider_case("""
provider.reregister_recipe(provider, 0)
for variant in (1, 2, 3):
    try:
        provider.reregister_recipe(provider, variant)
    except TypeError as error:
        assert "RESOURCE_FACTORY_REGISTRATION_CHANGED" in str(error), error
    else:
        raise AssertionError((variant, "native factory identity changed"))
assert hs.ResourceFactory(resource_type=provider.FactoryResource)
assert provider.counts() == (0, 0, 0)
""")


# REQ: OPERATOR-087
# REQ: PY-API-040
def test_native_factory_supplier_is_retained_until_run_cleanup_then_released():
    run_provider_case("""
import threading
import time
started = threading.Event()
class Source(hs.Operator):
    resource = hs.ResourceSlot("resource", resource_type=provider.FactoryResource)
    def setup(self, spec):
        spec.resource(self.resource, supply=hs.BindingSupply.OPERATOR,
                      factory=hs.ResourceFactory(resource_type=provider.FactoryResource))
    def contract(self):
        return hs.Contract().trigger(hs.OnClock(period=timedelta(milliseconds=1)))
    def compute(self, ctx):
        started.set()
graph = graph_for(Source)
plan = hs.compile(graph)
assert plan.ok, plan.summary()
session = hs.run_async(plan)
try:
    assert started.wait(5)
    gone = threading.Event()
    reference = weakref.ref(provider, lambda _: gone.set())
    del sys.modules[provider.__name__]
    del provider, Source, graph, plan
    collect()
    assert reference() is not None, "active native factory lost supplier"
    assert reference().counts() == (1, 0, 0)
finally:
    session.request_stop()
    assert session.wait(timeout=5)
assert session.diagnostics == [], session.diagnostics
del session
# Successful retirement is asynchronous through the existing reaper, never a hidden idle cycle.
deadline = time.monotonic() + 5
while not gone.is_set() and time.monotonic() < deadline:
    collect()
    gone.wait(0.005)
assert gone.is_set() and reference() is None, "successful cleanup retained supplier indefinitely"
""")
