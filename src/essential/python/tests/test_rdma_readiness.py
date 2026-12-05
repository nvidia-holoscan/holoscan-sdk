# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed native RDMA resources in Python-authored operators; no Python event evaluator."""

import importlib
import os
import subprocess
import sys
from pathlib import Path

import _rdma_test_support as native
import pytest

import holoscan as hs
from holoscan import rdma_readiness as rdma


@pytest.mark.parametrize(
    ("current", "retired"),
    [
        ("RDMACompletionBinding", "RdmaCompletionBinding"),
        ("RDMACompletionResource", "RdmaCompletionResource"),
    ],
)
# REQ: PY-API-018
def test_public_rdma_acronyms_have_one_canonical_spelling(current, retired):
    assert hasattr(rdma, current)
    assert current in rdma.__all__
    assert not hasattr(rdma, retired)
    assert retired not in rdma.__all__


# REQ: OPERATOR-083
# REQ: OPERATOR-090
def test_bundled_rdma_module_is_discoverable_and_canonical():
    assert rdma is importlib.import_module("holoscan.rdma_readiness")


def rdma_plan(resource, compute, *, release_after_bind=False, views=None):
    resources = [resource]

    class Consumer(hs.Operator):
        ready = hs.DoorbellSource("ready")

        def __init__(self):
            self.binding = rdma.RDMACompletionBinding(acknowledgement_batch_size=2)

        def setup(self, spec):
            spec.doorbell_source(self.ready, capacity=2)
            self.binding.declare(spec, self.ready)
            spec.lifecycle().stage(hs.lifecycle.LifecycleStage.ARM, "arm")

        def arm(self, ctx):
            assert ctx.binding_origin(self.ready) is hs.BindingOrigin.OPERATOR
            if views is not None:
                views.append((ctx, self.ready))
            self.binding.bind(ctx, resources[0])
            if release_after_bind:
                resources.clear()

        def contract(self):
            return hs.Contract().trigger(hs.OnDoorbell(self.ready))

        def compute(self, ctx):
            compute()
            ctx.request_completion()

    graph = hs.Graph("python-rdma")
    graph.op(Consumer, "consumer")
    graph.set_default_clock(graph.add_clock(hs.RealtimeClock, "clock"))
    plan = hs.compile(graph)
    assert plan.ok, plan.summary()
    return plan


# REQ: OPERATOR-090
@pytest.mark.parametrize("invalid", [0, True, object()])
def test_rdma_rejects_untyped_pointer_escape_hatches(invalid):
    plan = rdma_plan(invalid, lambda: pytest.fail("invalid attachment reached compute"))
    with hs.run_async(plan) as session:
        assert session.wait(timeout=5)
    assert session.termination is hs.RunTermination.FAILED
    assert "RDMA_NATIVE_RESOURCE_REQUIRED" in session.summary()


# REQ: OPERATOR-090
def test_rdma_wrapper_requires_native_factory_and_explicit_positive_bound():
    with pytest.raises(TypeError):
        rdma.RDMACompletionResource()
    with pytest.raises(TypeError):
        rdma.RDMACompletionBinding()
    with pytest.raises(hs.HoloscanError):
        rdma.RDMACompletionBinding(acknowledgement_batch_size=0)


# REQ: OPERATOR-084
@pytest.mark.skipif(not native.backend_compiled, reason="native verbs fixture requires headers")
def test_native_event_observation_and_python_compute_share_owner():
    backend = native.FakeRdma()
    result = []
    plan = rdma_plan(backend.resource(), lambda: result.append(backend.poll_cqe()))
    backend.emit()
    with hs.run_async(plan) as session:
        assert session.wait(timeout=5)
    assert session.termination is hs.RunTermination.REQUESTED_COMPLETED
    assert result == [True]
    assert backend.acknowledgments == 1
    assert backend.application_cqe_polls == 1


# REQ: OPERATOR-090
def test_public_native_wrapper_uses_typed_backend_absent_or_invalid_pair_outcome():
    plan = rdma_plan(native.native_resource(), lambda: pytest.fail("invalid pair reached compute"))
    with hs.run_async(plan) as session:
        assert session.wait(timeout=5)
    assert session.termination is hs.RunTermination.FAILED
    expected = "kInvalidArgument" if native.backend_compiled else "kNotSupported"
    assert expected in session.summary()


# REQ: OPERATOR-085
def test_production_module_has_no_fixture_injection_capsule():
    module = importlib.import_module("holoscan.rdma_readiness._rdma_readiness")
    assert not hasattr(module, "_rdma_test_bridge_v1")


# REQ: OPERATOR-085
@pytest.mark.parametrize("mode", ["wrapper", "attachment", "rejected", "replacement", "fork"])
@pytest.mark.skipif(not native.backend_compiled, reason="native verbs fixture requires headers")
def test_real_loader_pin_outlives_native_owner_in_separate_process(mode):
    # The selected DSO is a deterministic verbs fixture, not NIC qualification. A subprocess
    # gives each case an independent loader reference count and an actual dlclose witness.
    script = r"""
import gc
import os
import runpy
import sys

import holoscan as hs
from _rdma_test_support import FakeRdma

make_plan = runpy.run_path(sys.argv[1])["rdma_plan"]
mode = sys.argv[2]
reader, writer = os.pipe2(os.O_NONBLOCK)
os.environ["HOLOSCAN_TEST_RDMA_LIFETIME_FD"] = str(writer)
backend = FakeRdma(writer, nonblocking=mode != "rejected")
resource = backend.resource()
plan = make_plan(resource, lambda: None, release_after_bind=mode == "attachment")
if mode != "rejected":
    backend.emit()
if mode == "attachment":
    del resource, backend
with hs.run_async(plan) as session:
    assert session.wait(timeout=5), session.summary()
assert session.termination is (
    hs.RunTermination.FAILED if mode == "rejected" else hs.RunTermination.REQUESTED_COMPLETED
), session.summary()
if mode == "rejected":
    assert "RDMA_NONBLOCK_REQUIRED" in session.summary()
del session, plan
if mode == "attachment":
    gc.collect()
    observed = os.read(reader, 8)
    assert observed == b"OL", observed
    sys.exit(0)
del backend
gc.collect()
try:
    observed = os.read(reader, 8)
except BlockingIOError:
    observed = b""
assert observed == b"", observed
if mode == "fork":
    child = os.fork()
    if child == 0:
        del resource
        gc.collect()
        os._exit(0)
    _, status = os.waitpid(child, 0)
    assert status == 0
elif mode == "replacement":
    resource = FakeRdma().resource()
del resource
gc.collect()
observed = os.read(reader, 8)
assert observed == b"OL", observed
os.close(reader)
os.close(writer)
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(Path(__file__).resolve()), mode],
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(not native.backend_compiled, reason="native verbs fixture requires headers")
# REQ: OPERATOR-089
def test_rdma_binding_origin_is_operator_and_retained_context_expires():
    backend = native.FakeRdma()
    views = []
    results = []
    plan = rdma_plan(backend.resource(), lambda: results.append(backend.poll_cqe()), views=views)
    backend.emit()
    with hs.run_async(plan) as session:
        assert session.wait(timeout=5)
        session.wait()
    assert session.termination is hs.RunTermination.REQUESTED_COMPLETED
    assert not session.diagnostics
    assert results == [True]
    assert backend.acknowledgments == 1
    assert len(views) == 1
    context, source = views[0]
    with pytest.raises(hs.errors.NotReadyError, match="PYTHON_LIFECYCLE_CONTEXT_EXPIRED"):
        context.binding_origin(source)
