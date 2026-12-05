# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capacity waits retain caller-owned values and resume without auxiliary work."""

import copy
import json
import threading
import weakref

import numpy as np
import pytest

import holoscan as hs


def capacity_plan(*, split, payload="scalar", action="wait", foreign_token=None):
    """Hold the first selection until the publisher has observed the full route."""
    blocked = threading.Event()
    evidence = {"turns": [], "received": [], "caught": [], "tokens": [], "contexts": []}
    payload_type = {
        "scalar": hs.payload.uint32,
        "object": hs.pyobject,
        "tensor": hs.payload.Tensor,
    }[payload]
    pending = {"scalar": 42, "object": {"value": 42}, "tensor": None}[payload]
    if payload == "tensor":
        pending = hs.Tensor.as_tensor(np.array([42], dtype=np.int32))
    evidence["pending"] = pending

    def value_of(value):
        if payload == "tensor":
            return int(np.from_dlpack(value)[0])
        return value["value"] if payload == "object" else value

    class Source(hs.Operator):
        ready = hs.NotificationSource("ready")
        out = hs.Output("out", payload_type)

        def setup(self, spec):
            spec.notification_source(self.ready, capacity=1)
            spec.output(self.out, max_emits_per_compute=4)
            if payload == "tensor":
                self.out.produces_tensor(
                    hs.tensor.OutputSpec(
                        storage="pass_through",
                        memory_kind=hs.tensor.MemoryKind.HOST,
                        dtype="int32",
                        rank=1,
                        bounds=hs.tensor.TensorBounds(max_shape=(1,)),
                    )
                )

        def contract(self):
            return (
                hs.Contract()
                .trigger(hs.OnNotified(self.ready))
                .allow_continuation()
                .seed_on_run_start()
            )

        def compute(self, context):
            evidence["contexts"].append(context)
            evidence["turns"].append(
                (context.tag(), context.origin_tag(), context.activation_reason())
            )
            if len(evidence["turns"]) == 1:
                try:
                    accepted = self.out.try_emit(pending)
                    assert accepted.accepted is True
                    assert accepted.blocked is False
                    assert accepted.wait_token is None
                    with pytest.raises(TypeError):
                        bool(accepted)
                    attempt = self.out.try_emit(pending)
                    assert attempt.accepted is False
                    assert attempt.blocked is True
                    token = attempt.wait_token
                    assert isinstance(token, hs.CapacityWaitToken)
                    assert copy.copy(token) == token
                    assert copy.deepcopy(token) == token
                    assert token != object()
                    assert value_of(pending) == 42
                    for name in ("accepted", "blocked", "wait_token"):
                        with pytest.raises(AttributeError):
                            setattr(attempt, name, None)
                    evidence["tokens"].append(token)
                    if action == "ignore":
                        return
                    if action in ("emit", "try_emit", "continue", "complete", "foreign"):

                        def misuse():
                            if action == "emit":
                                self.out.emit(pending)
                            elif action == "try_emit":
                                self.out.try_emit(pending)
                            elif action == "continue":
                                context.request_continuation()
                            elif action == "complete":
                                context.complete_work_item()
                            else:
                                context.request_continuation_when_writable(foreign_token)

                        with pytest.raises(hs.errors.InvalidArgumentError):
                            misuse()
                        evidence["caught"].append(action)
                        # Catching misuse cannot restore the valid token's authority.
                        with pytest.raises(hs.errors.InvalidArgumentError):
                            context.request_continuation_when_writable(token)
                        return
                    context.request_continuation_when_writable(token)
                    context.request_continuation_when_writable(copy.copy(token))
                finally:
                    blocked.set()
                return
            assert len(evidence["turns"]) == 2
            assert value_of(pending) == 42
            if action == "stale":
                with pytest.raises(hs.errors.InvalidArgumentError):
                    context.request_continuation_when_writable(evidence["tokens"][0])
                evidence["caught"].append("stale")
                return
            result = self.out.try_emit(pending, options=hs.EmitOptions(frame_id=42))
            assert result.accepted
            assert not result.blocked
            assert result.wait_token is None
            context.complete_work_item()

    class Sink(hs.Operator):
        inp = hs.Input("in", payload_type)

        def setup(self, spec):
            spec.input(self.inp, queue_depth=1)

        def contract(self):
            return hs.Contract().trigger(hs.OnEach(self.inp))

        def compute(self, context):
            # Retain the first selection until the source has registered its wait. This also
            # forces the capacity change to race callback retirement in split partitions.
            assert blocked.wait(timeout=3), "source did not reach its blocked attempt"
            sample = self.inp.receive()
            assert value_of(sample.data) == 42
            if payload == "object":
                assert sample.data is pending
            evidence["received"].append(sample.metadata.frame_id)
            if len(evidence["received"]) == 2:
                context.request_completion()

    graph = hs.Graph("python-capacity-continuation")
    source = graph.op(Source, "source")
    sink = graph.op(Sink, "sink")
    graph.add_flow(source.out, sink["in"], queue_depth=1)
    if split:
        graph.partition("source").add(source)
        graph.partition("sink").add(sink)
    else:
        graph.partition("both").add(source).add(sink)
    graph.set_default_clock(graph.add_clock(hs.RealtimeClock, "clock"))
    plan = hs.compile(
        graph,
        hs.CompileOptions(
            serialization_domain_splits=hs.execution.SerializationDomainSplitPolicy.ALLOW
        ),
    )
    assert plan.ok, plan.summary()
    document = json.loads(plan.json())
    assert len(document["partitions"]) == (2 if split else 1)
    assert len({row["process_group"] for row in document["vertex_process_placements"]}) == 1
    return plan, evidence


def settle(plan):
    with hs.run_async(plan) as session:
        assert session.wait(timeout=5), "capacity continuation did not settle"
    return session


# REQ: RUNTIME-114
def test_capacity_public_values_are_opaque_and_exported():
    for name in ("CapacityWaitToken", "EmitAttempt"):
        value_type = getattr(hs, name)
        assert value_type.__module__ == "holoscan"
        assert name in hs.__all__
        with pytest.raises(TypeError):
            value_type()


# REQ: RUNTIME-114
@pytest.mark.parametrize("split", [False, True], ids=["same-partition", "split-partitions"])
@pytest.mark.parametrize("payload", ["scalar", "object", "tensor"])
def test_capacity_wait_retains_owner_and_resumes_without_new_input(split, payload):
    plan, evidence = capacity_plan(split=split, payload=payload)
    session = settle(plan)
    assert session.termination is hs.RunTermination.REQUESTED_COMPLETED
    assert session.diagnostics == []
    assert evidence["received"] == [0, 42]
    first, second = evidence["turns"]
    assert first[0] != second[0]
    assert first[1] == second[1] == first[0]
    assert first[2] is hs.WorkActivationReason.RUN_START_SEED
    assert second[2] is hs.WorkActivationReason.CONTINUATION
    # Equal opaque identities must not inherit object hashes that differ across copies.
    token = evidence["tokens"][0]
    copied = copy.copy(token)
    assert copied is not token
    assert copied == token
    for equal_token in (token, copied):
        with pytest.raises(TypeError, match="unhashable type"):
            hash(equal_token)
    for context in evidence["contexts"]:
        with pytest.raises(hs.errors.NotReadyError, match="PYTHON_EXECUTION_CONTEXT_EXPIRED"):
            context.request_continuation_when_writable(evidence["tokens"][0])


# REQ: RUNTIME-114
@pytest.mark.parametrize("split", [False, True], ids=["same-partition", "split-partitions"])
@pytest.mark.parametrize("action", ["ignore", "emit", "try_emit", "continue", "complete", "stale"])
def test_ignored_block_and_caught_misuse_fail_the_work(split, action):
    plan, evidence = capacity_plan(split=split, action=action)
    session = settle(plan)
    assert session.termination is hs.RunTermination.FAILED
    assert len(evidence["turns"]) == (2 if action == "stale" else 1)
    assert evidence["caught"] == ([] if action == "ignore" else [action])
    assert len(evidence["received"]) <= 1


# REQ: RUNTIME-114
def test_token_from_another_run_cannot_satisfy_current_block():
    first_plan, first = capacity_plan(split=False)
    assert settle(first_plan).termination is hs.RunTermination.REQUESTED_COMPLETED
    second_plan, second = capacity_plan(
        split=False, action="foreign", foreign_token=first["tokens"][0]
    )
    assert settle(second_plan).termination is hs.RunTermination.FAILED
    assert second["caught"] == ["foreign"]
    assert second["tokens"][0] != first["tokens"][0]


# REQ: RUNTIME-114
@pytest.mark.parametrize("attempt_without_work", [False, True], ids=["emit", "try-emit-rejected"])
def test_ordinary_emit_remains_available_without_cooperative_work(attempt_without_work):
    received = []
    rejected = []

    class Source(hs.Operator):
        out = hs.Output("out", hs.payload.uint32)

        def contract(self):
            return hs.Contract().trigger(hs.OnClock(period=hs.time.ms(1))).complete_after(1)

        def compute(self, context):
            # Key setup: This finite OnClock callback has no continuation work authority.
            if attempt_without_work:
                with pytest.raises(hs.errors.InvalidArgumentError) as caught:
                    self.out.try_emit(42)
                rejected.append(caught.value)
            assert self.out.emit(42) is None

    class Sink(hs.Operator):
        inp = hs.Input("in", hs.payload.uint32)

        def contract(self):
            return hs.Contract().trigger(hs.OnEach(self.inp))

        def compute(self, context):
            received.append(self.inp.receive_data())

    graph = hs.Graph("ordinary-publication-control", default_clock=hs.RealtimeClock)
    source = graph.op(Source, "source")
    sink = graph.op(Sink, "sink")
    graph.add_flow(source.out, sink["in"], queue_depth=1)
    plan = hs.compile(graph)
    assert plan.ok, plan.summary()
    session = settle(plan)
    assert session.termination is not hs.RunTermination.FAILED
    assert session.diagnostics == []
    # Key assertion: Rejection preserves the actual owner/output and ordinary emit still succeeds.
    assert received == [42]
    assert len(rejected) == int(attempt_without_work)
    for error in rejected:
        assert error.code is hs.errors.ErrorCode.INVALID_ARGUMENT
        message = str(error)
        assert "RUNTIME_CONTINUATION_NOT_ACTIVE " in message
        assert "operator=source " in message
        assert "output=out " in message
        assert "remedy=allow_continuation and call only in its active compute callback" in message


# REQ: RUNTIME-114
def test_cuda_tensor_without_readiness_rejects_before_publication():
    cp = pytest.importorskip("cupy")
    try:
        devices = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError as error:
        if error.status not in (35, 100):  # cudaErrorInsufficientDriver or cudaErrorNoDevice.
            raise
        pytest.skip(f"CUDA unavailable; readiness rejection remains unqualified: {error}")
    if devices == 0:
        pytest.skip("CUDA device required; readiness rejection remains unqualified")

    class LegacyDLPackProducer:
        """Export real synchronized storage through the supported legacy import path."""

        def __init__(self, array):
            self.array = array

        def __dlpack__(self):
            return self.array.__dlpack__(stream=1)

    array = cp.full((1,), 42, dtype=cp.int32)
    cp.cuda.get_current_stream().synchronize()
    producer = LegacyDLPackProducer(array)
    # from_dlpack accepts a producer without the optional device query. The capsule still owns
    # genuine CUDA storage, but this path cannot negotiate a producer readiness contract.
    pending = hs.Tensor.from_dlpack(producer)
    owner = weakref.ref(array)
    before = dict(pending.__cuda_array_interface__)
    del producer, array
    assert owner() is not None
    ready = hs.Tensor.as_tensor(cp.full((1,), 73, dtype=cp.int32))
    rejected = []
    received = []

    class Source(hs.Operator):
        notification = hs.NotificationSource("notification")
        out = hs.Output("out", hs.payload.Tensor)

        def setup(self, spec):
            spec.notification_source(self.notification, capacity=1)
            spec.output(self.out, max_emits_per_compute=1).produces_tensor(
                hs.tensor.OutputSpec(
                    storage="pass_through",
                    memory_kind=hs.tensor.MemoryKind.CUDA_DEVICE,
                    dtype="int32",
                    rank=1,
                    bounds=hs.tensor.TensorBounds(max_shape=(1,)),
                )
            )

        def contract(self):
            return (
                hs.Contract()
                .trigger(hs.OnNotified(self.notification))
                .allow_continuation()
                .seed_on_run_start()
            )

        def compute(self, context):
            for _ in range(2):
                with pytest.raises(
                    hs.errors.NotSupportedError, match="PYTHON_TENSOR_READINESS_STREAM_UNAVAILABLE"
                ):
                    self.out.try_emit(pending)
                rejected.append(True)
            # Repeated rejection proves readiness was not installed on the shared owner.
            assert pending.__cuda_array_interface__ == before
            assert owner() is not None
            assert int(cp.asnumpy(cp.asarray(pending))[0]) == 42
            # A depth-one route and a one-emit budget must still admit its first publication.
            accepted = self.out.try_emit(ready)
            assert accepted.accepted
            assert not accepted.blocked
            assert accepted.wait_token is None
            context.complete_work_item()

    class Sink(hs.Operator):
        inp = hs.Input("in", hs.payload.Tensor, as_=cp)

        def contract(self):
            return hs.Contract().trigger(hs.OnEach(self.inp))

        def compute(self, context):
            sample = self.inp.receive()
            received.append((sample.metadata.sequence, int(cp.asnumpy(sample.data)[0])))
            context.request_completion()

    graph = hs.Graph("cuda-capacity-readiness-rejection", default_clock=hs.RealtimeClock)
    source = graph.op(Source, "source")
    sink = graph.op(Sink, "sink")
    graph.add_flow(source.out, sink["in"], queue_depth=1)
    deployment = hs.execution.DeploymentBinding()
    deployment.bind_tensor_output_device(
        operator_path="source",
        output_port="out",
        device=hs.execution.DeviceId(cp.cuda.runtime.getDevice()),
    )
    plan = hs.compile(graph, hs.CompileOptions(deployment=deployment))
    assert plan.ok, plan.summary()
    session = settle(plan)
    assert session.termination is hs.RunTermination.REQUESTED_COMPLETED
    assert session.diagnostics == []
    assert rejected == [True, True]
    assert received == [(1, 73)]
    assert pending.__cuda_array_interface__ == before
    assert owner() is not None
    assert int(cp.asnumpy(cp.asarray(pending))[0]) == 42
