# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hosted factory roots follow individual test attempts and independent Plan fronts."""

import subprocess
import sys
import textwrap


def run_case(body):
    prelude = """
import gc
import sys
import threading
import time
import weakref
import holoscan as hs
import holoscan_resource_factory_provider as provider
from holoscan.testing import OperatorTestHarness

def collect():
    for _ in range(5):
        gc.collect()

def await_collection(reference):
    # The preallocated native pin retires through the reaper after physical join.
    # Collection is eventual; yield the GIL while bounding the witness independently.
    deadline = time.monotonic() + 5
    checkpoint = threading.Event()
    while reference() is not None and time.monotonic() < deadline:
        collect()
        checkpoint.wait(0.005)
    assert reference() is None, "retired attempt carrier remains owned"

def carrier(front):
    referents = gc.get_referents(front)
    for obj in tuple(referents):
        if isinstance(obj, dict):
            referents.extend(obj.values())
    matches = [obj for obj in referents
               if type(obj).__name__ == "_ConstructorCallbackOwners"]
    assert len(matches) == 1, [type(obj).__name__ for obj in gc.get_referents(front)]
    return matches[0]

class Echo(hs.Operator):
    inp = hs.Input("in", hs.payload.uint32)
    out = hs.Output("out", hs.payload.uint32)
    value = hs.Param(42)
    resource = hs.ResourceSlot("resource", resource_type=provider.FactoryResource)
    def setup(self, spec):
        spec.input(self.inp)
        spec.output(self.out)
        spec.resource(self.resource, supply=hs.BindingSupply.OPERATOR,
                      factory=hs.ResourceFactory(resource_type=provider.FactoryResource))
        spec.lifecycle().stage(hs.lifecycle.LifecycleStage.CONFIGURE, "configure")
    def configure(self, ctx):
        self.owner = ctx.resource(self.resource)
    def compute(self, ctx):
        self.out.emit(self.inp.receive_data() + self.owner.value)
"""
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(prelude) + textwrap.dedent(body)],
        text=True,
        capture_output=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stdout + result.stderr


# REQ: OPERATOR-087
# REQ: PY-API-030
# REQ: PY-API-040
def test_idle_harness_provider_cycle_and_probe_failure_are_collectable():
    run_case("""
reference = weakref.ref(provider)
try:
    OperatorTestHarness(Echo, params={"value": "invalid"})
except hs.errors.HoloscanError:
    pass
else:
    raise AssertionError("invalid Params accepted")
harness = OperatorTestHarness(Echo)
provider.harness = harness
del sys.modules[provider.__name__]
del provider, Echo
collect()
assert reference() is not None
# Fixed Harness roots must be traversable; they must not include discarded probe prototypes.
assert len(gc.get_referents(carrier(harness._native))) == 2
del harness
collect()
assert reference() is None, "idle Harness hides provider/type ownership"
""")


# REQ: OPERATOR-087
# REQ: PY-API-030
# REQ: PY-API-040
# REQ: PY-API-031
def test_repeated_attempts_release_carriers_and_return_an_independent_plan():
    run_case("""
harness = OperatorTestHarness(Echo)
fixed = carrier(harness._native)
fixed_count = len(gc.get_referents(fixed))
for offset in range(3):
    harness.push("in", offset)
    result = harness.run()
    assert result.value("out") == offset + 42
    attempt_ref = weakref.ref(carrier(result))
    plan = result.plan
    assert plan.ok, plan.summary()
    del result
    await_collection(attempt_ref)
    with hs.run_async(plan) as session:
        assert session.wait(timeout=5)
    assert session.diagnostics == [], [
        item.detail.error.message for item in session.diagnostics if item.detail
    ]
    del session, plan
    collect()
    assert len(gc.get_referents(fixed)) == fixed_count, "Harness accumulated attempt roots"
harness.close()
""")


# REQ: OPERATOR-087
# REQ: PY-API-030
# REQ: PY-API-040
# REQ: PY-API-031
def test_active_attempt_survives_builder_close_and_reconfigure_rejection():
    run_case("""
from holoscan.testing import FrameRelease, TestRunOptions
harness = OperatorTestHarness(Echo)
harness.push_frame({"in": 7})
running = harness.run_async(TestRunOptions(frames=FrameRelease.MANUAL, timeout_ms=5000))
try:
    harness.set_params({"value": 9})
except Exception as error:
    assert "active" in str(error).lower() or "running" in str(error).lower(), error
else:
    raise AssertionError("active reconfiguration accepted")
harness.close()
del harness, Echo
running.release_frame(timeout_ms=1000)
assert running.wait_for_output("out", 1, timeout_ms=1000)
result = running.finish()
assert result.value("out") == 49
attempt_ref = weakref.ref(carrier(result))
plan = result.plan
plan_carrier = carrier(plan)
assert plan_carrier is not carrier(result)
del result, running
await_collection(attempt_ref)
assert plan.ok
# Manual frames remain single-attempt even though this Plan independently owns its roots.
with hs.run_async(plan) as session:
    assert session.wait(timeout=5)
messages = [item.detail.error.message for item in session.diagnostics if item.detail]
assert any("manual frame plan cannot be replayed; stage a new fixture attempt with run_async()"
           in message for message in messages), messages
""")


# REQ: OPERATOR-087
# REQ: PY-API-030
# REQ: PY-API-040
def test_parameter_copy_keeps_previous_roots_through_reentrant_close():
    run_case("""
harness = OperatorTestHarness(Echo)
previous = weakref.ref(carrier(harness._native))
class CloseDuringCopy:
    def __deepcopy__(self, memo):
        harness.close()
        assert previous() is not None, "borrowed prior type lost its carrier during deepcopy"
        return 9
try:
    harness.set_params({"value": CloseDuringCopy()})
except RuntimeError as error:
    assert "closed" in str(error).lower(), error
else:
    raise AssertionError("closed Harness committed reentrant configuration")
collect()
assert previous() is None
""")
