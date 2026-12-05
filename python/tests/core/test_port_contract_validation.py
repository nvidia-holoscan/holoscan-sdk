# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compile-time proof of connected Tensor requirements from Python."""

# REQ: COMPILE-118
# REQ: COMPILE-119
# REQ: COMPILE-120
# REQ: COMPILE-122

import json
import threading
from collections import UserDict
from types import MappingProxyType

import numpy as np
import pytest

import holoscan as hs
from holoscan.errors import IncompatibleError, InvalidArgumentError
from holoscan.schema import Image, Imu
from holoscan.schema.image import ImageEncoding


class ForwardingSource(hs.Operator):
    """Forward Tensors through an unpooled output that states only its memory kind."""

    out = hs.Output("out", hs.payload.Tensor)

    def setup(self, spec):
        spec.output(self.out).produces_tensor(
            hs.tensor.OutputSpec(memory_kind=hs.tensor.MemoryKind.HOST)
        )

    def compute(self, context):
        pass


class ScoreSink(hs.Operator):
    """Require the exact int16, rank-3 host Tensor a score consumer reads."""

    inp = hs.Input("in", hs.payload.Tensor)

    def setup(self, spec):
        spec.input(self.inp).expects_tensor(
            hs.tensor.InputSpec(
                memory_kind=hs.tensor.MemoryKind.HOST,
                dtype="int16",
                rank=3,
            )
        )

    def compute(self, context):
        pass


def _score_graph():
    graph = hs.Graph("python-port-contract", default_clock=hs.RealtimeClock)
    source = graph.op(ForwardingSource, "forwarder")
    sink = graph.op(ScoreSink, "scores")
    graph.add_flow(source.out, sink["in"])
    return graph


# REQ: COMPILE-113
def test_missing_tensor_evidence_policy_options():
    assert set(hs.MissingEvidencePolicy) == {
        hs.MissingEvidencePolicy.REJECT,
        hs.MissingEvidencePolicy.WARN,
    }
    assert hs.CompileOptions().missing_tensor_evidence is hs.MissingEvidencePolicy.WARN
    options = hs.CompileOptions(missing_tensor_evidence=hs.MissingEvidencePolicy.WARN)
    assert options.missing_tensor_evidence is hs.MissingEvidencePolicy.WARN
    options.missing_tensor_evidence = hs.MissingEvidencePolicy.REJECT
    assert options.missing_tensor_evidence is hs.MissingEvidencePolicy.REJECT


# REQ: COMPILE-113
def test_missing_producer_evidence_fails_compile_unless_relaxed():
    # Key setup: the forwarder states its memory kind but not the dtype and rank the sink needs.
    #
    #   forwarder[host Tensor, pass-through] --Tensor--> scores[int16, rank 3]
    strict = hs.compile(
        _score_graph(), hs.CompileOptions(missing_tensor_evidence=hs.MissingEvidencePolicy.REJECT)
    )
    relaxed = hs.compile(
        _score_graph(),
        hs.CompileOptions(missing_tensor_evidence=hs.MissingEvidencePolicy.WARN),
    )

    # Key assertion: explicit Reject reports missing evidence as an error, while Warn admits it.
    assert not strict.ok
    assert any(item.token == "PORT_CONTRACT_UNRESOLVED" for item in strict.errors)
    assert relaxed.ok
    assert any(item.token == "PORT_CONTRACT_RELAXED" for item in relaxed.warnings)
    assert not any(item.token == "PORT_CONTRACT_UNRESOLVED" for item in relaxed.diagnostics)


_UINT8 = hs.tensor.uint8
_UINT16 = hs.tensor.uint16


def _image_family():
    """Rank 3 or 4 host images with 8- or 16-bit elements, as one form."""
    return hs.tensor.TensorAlternative(
        memory_kind=hs.tensor.MemoryKind.HOST, ranks=[3, 4], dtypes=[_UINT8, _UINT16]
    )


def _alternatives_graph(produced, accepted):
    class FamilySource(hs.Operator):
        out = hs.Output("out", hs.payload.Tensor)

        def setup(self, spec):
            spec.output(self.out).produces_tensor(hs.tensor.OutputSpec(alternatives=produced))

        def compute(self, context):
            pass

    class FamilySink(hs.Operator):
        inp = hs.Input("in", hs.payload.Tensor)

        def setup(self, spec):
            spec.input(self.inp).expects_tensor(hs.tensor.InputSpec(alternatives=accepted))

        def compute(self, context):
            pass

    graph = hs.Graph("python-tensor-alternatives", default_clock=hs.RealtimeClock)
    source = graph.op(FamilySource, "camera")
    sink = graph.op(FamilySink, "resize")
    graph.add_flow(source.out, sink["in"])
    return graph


# REQ: COMPILE-114
def test_alternative_round_trips_its_sets():
    family = _image_family()

    assert family.ranks == (3, 4)
    assert [(dtype.code, dtype.bits) for dtype in family.dtypes] == [(1, 8), (1, 16)]
    assert family.representation.memory_kind == hs.tensor.MemoryKind.HOST
    spec = hs.tensor.InputSpec(alternatives=[family])
    assert len(spec.alternatives) == 1
    assert hs.tensor.InputSpec().alternatives == []


# REQ: COMPILE-114
@pytest.mark.parametrize("ranks", [[], [-1], [2**32]])
def test_alternative_rejects_unrepresentable_ranks(ranks):
    with pytest.raises(InvalidArgumentError, match="field_name=ranks"):
        hs.tensor.TensorAlternative(ranks=ranks)


# REQ: COMPILE-114
def test_consumer_union_covers_the_producer_family():
    # Key setup: the producer promises one family; the consumer lists each rank separately.
    #
    #   camera[{3,4} x {uint8,uint16}] --Tensor--> resize[rank 3 | rank 4]
    accepted = [
        hs.tensor.TensorAlternative(
            memory_kind=hs.tensor.MemoryKind.HOST, rank=rank, dtypes=[_UINT8, _UINT16]
        )
        for rank in (3, 4)
    ]

    plan = hs.compile(_alternatives_graph([_image_family()], accepted))

    # Key assertion: the union of consumer forms proves every producer form.
    assert plan.ok, plan.json()


# REQ: COMPILE-113
def test_uncovered_producer_dtype_is_a_composition_conflict():
    uint8_only = [
        hs.tensor.TensorAlternative(
            memory_kind=hs.tensor.MemoryKind.HOST, ranks=[3, 4], dtype=_UINT8
        )
    ]

    with pytest.raises(IncompatibleError, match="GRAPH_TENSOR_LAYOUT_EDGE_CONFLICT") as raised:
        _alternatives_graph([_image_family()], uint8_only)

    # Key assertion: the uncovered producer dtype is named once, not once per producer rank.
    assert str(raised.value).count("dtype: provided=uint16, required=uint8") == 1


# REQ: OPERATOR-045
def test_output_capacity_is_not_an_authoring_option():
    assert not hasattr(hs.tensor, "TensorCapacity")
    with pytest.raises(TypeError):
        hs.tensor.OutputSpec(capacity=object())


# REQ: COMPILE-114
def test_resolved_defaults_report_slots_sized_by_logical_bounds():
    # Key setup: the logical bound also supplies the internal backing limit.
    class Source(hs.Operator):
        out = hs.Output("out", hs.payload.Tensor)

        def setup(self, spec):
            spec.output(self.out).produces_tensor(
                hs.tensor.OutputSpec(
                    storage="runtime_pool",
                    memory_kind=hs.tensor.MemoryKind.HOST,
                    dtype=_UINT8,
                    rank=1,
                    bounds=hs.tensor.TensorBounds(max_byte_span=64),
                )
            )

        def contract(self):
            return hs.Contract().trigger(hs.OnClock(period=hs.time.ms(1))).complete_after(0)

        def compute(self, context):
            raise AssertionError("zero-limit source must not execute")

    graph = hs.Graph("python-logical-bounds-report", default_clock=hs.RealtimeClock)
    graph.op(Source, "source")
    plan = hs.compile(graph)
    plan.require_no_errors()
    (pool,) = hs.inspect_resolved_defaults(plan).tensor_pools

    # Key assertion: the report shows the provisioned slot span, and the logical bound beside it.
    assert pool.max_slot_bytes == 64
    assert pool.logical_payload_bytes == pool.entries * 64
    assert pool.logical_max_byte_span == 64


def _relay_graph(preserved, static_spec=False):
    """Build camera -> relay -> viewer, where the relay states only its memory kind.

    With `static_spec`, the relay states it on the class attribute instead of in setup().
    """

    class Camera(hs.Operator):
        out = hs.Output("out", hs.payload.Tensor)

        def setup(self, spec):
            spec.output(self.out).produces_tensor(
                hs.tensor.OutputSpec(memory_kind=hs.tensor.MemoryKind.HOST, dtype=_UINT8, rank=3)
            )

        def compute(self, context):
            pass

    relay_spec = hs.tensor.OutputSpec(memory_kind=hs.tensor.MemoryKind.HOST)

    class Relay(hs.Operator):
        inp = hs.Input("in", hs.payload.Tensor)
        out = hs.Output("out", hs.payload.Tensor, tensor_spec=relay_spec if static_spec else None)

        def setup(self, spec):
            frames = spec.input(self.inp)
            output = spec.output(self.out)
            if not static_spec:
                output.produces_tensor(relay_spec)
            if preserved is not None:
                output.preserves(frames, preserved)

        def compute(self, context):
            pass

    class Viewer(hs.Operator):
        inp = hs.Input("in", hs.payload.Tensor)

        def setup(self, spec):
            spec.input(self.inp).expects_tensor(
                hs.tensor.InputSpec(memory_kind=hs.tensor.MemoryKind.HOST, dtype=_UINT8, rank=3)
            )

        def compute(self, context):
            pass

    graph = hs.Graph("python-tensor-preservation", default_clock=hs.RealtimeClock)
    camera = graph.op(Camera, "camera")
    relay = graph.op(Relay, "relay")
    viewer = graph.op(Viewer, "viewer")
    graph.add_flow(camera.out, relay["in"])
    graph.add_flow(relay.out, viewer["in"])
    return graph


# REQ: COMPILE-116
# REQ: COMPILE-123
# REQ: COMPILE-120
# REQ: COMPILE-122
def test_preserved_facts_apply_to_a_class_declared_output_spec():
    # Key setup: the relay's Tensor spec is on its class attribute, which is applied after
    # setup() returns, while preserves() is still called in setup().
    preserved = hs.tensor.TensorFact.DTYPE | hs.tensor.TensorFact.RANK
    plan = hs.compile(_relay_graph(preserved, static_spec=True))

    # Key assertion: the order of the two declarations does not lose the preserved facts.
    assert plan.ok, plan.json()


# REQ: COMPILE-116
# REQ: COMPILE-123
# REQ: COMPILE-120
# REQ: COMPILE-122
def test_preserved_facts_prove_a_downstream_requirement():
    # Key setup: the relay forwards frames unchanged but states only its memory kind.
    #
    #   camera[uint8, rank 3] --> relay[preserves dtype, rank] --> viewer[uint8, rank 3]
    unproved = hs.compile(
        _relay_graph(None),
        hs.CompileOptions(missing_tensor_evidence=hs.MissingEvidencePolicy.REJECT),
    )
    proved = hs.compile(_relay_graph(hs.tensor.TensorFact.DTYPE | hs.tensor.TensorFact.RANK))

    # Key assertion: preserving the camera's facts proves the viewer's requirement.
    assert not unproved.ok
    assert any(item.token == "PORT_CONTRACT_UNRESOLVED" for item in unproved.errors)
    assert proved.ok, proved.json()


# REQ: COMPILE-113
def test_application_declaration_proves_a_vendor_output():
    # Key setup: the forwarder states only its memory kind; the application states the rest.
    #
    #   forwarder[host; app: int16, rank 3] --Tensor--> scores[int16, rank 3]
    graph = hs.Graph("python-port-contract-declaration", default_clock=hs.RealtimeClock)
    source = graph.op(ForwardingSource, "forwarder")
    sink = graph.op(ScoreSink, "scores")
    graph.configure(source.out).produces_tensor(hs.tensor.OutputSpec(dtype="int16", rank=3))
    graph.add_flow(source.out, sink["in"])

    plan = hs.compile(graph)

    # Key assertion: the declaration proves the requirement and is reported as an assertion.
    assert plan.ok, plan.json()
    assert "application_assertion" in plan.json()
    # A declaration may only refine the operator's own facts.
    with pytest.raises(IncompatibleError, match="GRAPH_TENSOR_OVERRIDE_CONFLICT"):
        graph.configure(source.out).produces_tensor(
            hs.tensor.OutputSpec(memory_kind=hs.tensor.MemoryKind.CUDA_DEVICE)
        )


# REQ: COMPILE-114
def test_dtype_set_composes_with_a_maximum_shape():
    # Each listed element type gets its own strides and byte span from the shared shape.
    shaped = hs.tensor.TensorAlternative(
        memory_kind=hs.tensor.MemoryKind.HOST,
        rank=2,
        dtypes=[_UINT8, _UINT16],
        bounds=hs.tensor.TensorBounds(max_shape=[8, 8]),
    )
    accepted = hs.tensor.TensorAlternative(rank=2, dtypes=[_UINT8, _UINT16])

    plan = hs.compile(_alternatives_graph([shaped], [accepted]))

    assert plan.ok, plan.json()


# REQ: COMPILE-116
# REQ: COMPILE-123
# REQ: COMPILE-120
# REQ: COMPILE-122
@pytest.mark.parametrize(
    "accepted",
    [
        [hs.tensor.TensorAlternative(rank=3), hs.tensor.TensorAlternative(rank=4)],
        [hs.tensor.TensorAlternative(ranks=[3, 4])],
    ],
    ids=["separate", "grouped"],
)
def test_preserved_rank_bound_meets_a_consumer_union_however_grouped(accepted):
    # Key setup: the relay bounds a rank it preserves; composition cannot tell which rank occurs.
    #
    #   camera[uint8, rank 3] --> relay[max_rank 4, preserves dtype, rank] --> sink[rank 3 | 4]
    class Camera(hs.Operator):
        out = hs.Output("out", hs.payload.Tensor)

        def setup(self, spec):
            spec.output(self.out).produces_tensor(
                hs.tensor.OutputSpec(memory_kind=hs.tensor.MemoryKind.HOST, dtype=_UINT8, rank=3)
            )

        def compute(self, context):
            pass

    class Relay(hs.Operator):
        inp = hs.Input("in", hs.payload.Tensor)
        out = hs.Output("out", hs.payload.Tensor)

        def setup(self, spec):
            frames = spec.input(self.inp)
            spec.output(self.out).produces_tensor(
                hs.tensor.OutputSpec(
                    memory_kind=hs.tensor.MemoryKind.HOST,
                    bounds=hs.tensor.TensorBounds(max_rank=4),
                )
            ).preserves(frames, hs.tensor.TensorFact.DTYPE | hs.tensor.TensorFact.RANK)

        def compute(self, context):
            pass

    class Sink(hs.Operator):
        inp = hs.Input("in", hs.payload.Tensor)

        def setup(self, spec):
            spec.input(self.inp).expects_tensor(hs.tensor.InputSpec(alternatives=accepted))

        def compute(self, context):
            pass

    graph = hs.Graph("python-preserved-rank-union", default_clock=hs.RealtimeClock)
    camera = graph.op(Camera, "camera")
    relay = graph.op(Relay, "relay")
    sink = graph.op(Sink, "sink")
    graph.add_flow(camera.out, relay["in"])
    graph.add_flow(relay.out, sink["in"])

    # Key assertion: both spellings compile once the camera's rank is propagated.
    plan = hs.compile(graph)
    assert plan.ok, plan.json()


def _bounded_relay_graph(camera_spec, sink_spec, preserved):
    """Build camera -> relay[host, max_rank 4, preserving facts] -> sink, or camera -> sink."""

    class Camera(hs.Operator):
        out = hs.Output("out", hs.payload.Tensor)

        def setup(self, spec):
            spec.output(self.out).produces_tensor(camera_spec)

        def compute(self, context):
            pass

    class Relay(hs.Operator):
        inp = hs.Input("in", hs.payload.Tensor)
        out = hs.Output("out", hs.payload.Tensor)

        def setup(self, spec):
            frames = spec.input(self.inp)
            spec.output(self.out).produces_tensor(
                hs.tensor.OutputSpec(
                    memory_kind=hs.tensor.MemoryKind.HOST,
                    bounds=hs.tensor.TensorBounds(max_rank=4),
                )
            ).preserves(frames, preserved)

        def compute(self, context):
            pass

    class Sink(hs.Operator):
        inp = hs.Input("in", hs.payload.Tensor)

        def setup(self, spec):
            spec.input(self.inp).expects_tensor(sink_spec)

        def compute(self, context):
            pass

    graph = hs.Graph("python-bounded-relay", default_clock=hs.RealtimeClock)
    camera = graph.op(Camera, "camera")
    sink = graph.op(Sink, "sink")
    if preserved is None:
        graph.add_flow(camera.out, sink["in"])
        return graph, None
    relay = graph.op(Relay, "relay")
    graph.add_flow(camera.out, relay["in"])
    graph.add_flow(relay.out, sink["in"])
    return graph, relay


# REQ: COMPILE-113
@pytest.mark.parametrize("require_rank", [False, True], ids=["any-rank", "rank-3"])
def test_application_assertion_stands_where_the_producer_states_nothing(require_rank):
    # Key setup: the camera states no rank, and the application asserts the relay's rank.
    #
    #   camera[host] --> relay[preserves rank; app: rank 3] --> sink[host, rank 3?]
    sink_spec = hs.tensor.InputSpec(
        memory_kind=hs.tensor.MemoryKind.HOST, rank=3 if require_rank else None
    )
    graph, relay = _bounded_relay_graph(
        hs.tensor.OutputSpec(memory_kind=hs.tensor.MemoryKind.HOST),
        sink_spec,
        hs.tensor.TensorFact.RANK,
    )
    graph.configure(relay.out).produces_tensor(hs.tensor.OutputSpec(rank=3))

    plan = hs.compile(graph)

    # Key assertion: the assertion stays an exact rank, checked on every emit.
    assert plan.ok, plan.json()
    asserted = [
        port["tensor_contract"]["representation"]["rank"]
        for port in json.loads(plan.json())["ports"]
        if (port.get("tensor_contract") or {}).get("origins", {}).get("rank")
        == "application_assertion"
    ]
    assert asserted == [3]


# REQ: COMPILE-114
@pytest.mark.parametrize("relayed", [False, True], ids=["direct", "relayed"])
@pytest.mark.parametrize("spelling", ["axis-bounds", "rank-set"])
def test_axis_bounded_rank_range_keeps_its_lowest_rank(spelling, relayed):
    # Key setup: three axis bounds under max_rank 4 admit ranks 3 and 4, like the rank set.
    #
    #   camera[uint8, rank 3..4] [--> relay[preserves rank]] --> sink[rank 3 | 4]
    if spelling == "axis-bounds":
        camera_spec = hs.tensor.OutputSpec(
            memory_kind=hs.tensor.MemoryKind.HOST,
            dtype=_UINT8,
            bounds=hs.tensor.TensorBounds(max_rank=4, max_shape=[8, 8, 3]),
        )
    else:
        camera_spec = hs.tensor.OutputSpec(
            alternatives=[
                hs.tensor.TensorAlternative(
                    memory_kind=hs.tensor.MemoryKind.HOST, dtype=_UINT8, ranks=[3, 4]
                )
            ]
        )
    sink_spec = hs.tensor.InputSpec(alternatives=[hs.tensor.TensorAlternative(ranks=[3, 4])])
    preserved = hs.tensor.TensorFact.RANK if relayed else None
    graph, _ = _bounded_relay_graph(camera_spec, sink_spec, preserved)

    plan = hs.compile(graph)

    # Key assertion: the relay passes on ranks 3 and 4, not every rank up to 4.
    assert plan.ok, plan.json()


@pytest.mark.parametrize("spec_type", [hs.tensor.InputSpec, hs.tensor.OutputSpec])
# REQ: COMPILE-114
def test_direct_sets_are_owned_and_exposed_as_matching_snapshots(spec_type):
    ranks = [3, 4]
    dtypes = ["uint8", "uint16"]
    spec = spec_type(ranks=ranks, dtypes=dtypes)
    ranks.clear()
    dtypes.clear()
    assert spec.ranks == (3, 4)
    assert tuple(value.bits for value in spec.dtypes) == (8, 16)
    assert spec_type().ranks == ()
    assert spec_type().dtypes == ()
    assert hs.tensor.TensorAlternative().ranks == ()
    assert hs.tensor.TensorAlternative().dtypes == ()


@pytest.mark.parametrize("dtype,bits", [("uint8", 8), ("float32", 32)])
# REQ: TENSOR-PY-024
def test_representation_dtype_setter_uses_constructor_conversion(dtype, bits):
    representation = hs.tensor.TensorRepresentation()
    representation.dtype = dtype
    assert representation.dtype.bits == bits
    representation.dtype = None
    assert representation.dtype is None
    with pytest.raises(hs.HoloscanError, match="PYTHON_TENSOR_DTYPE_INVALID field_name=dtype"):
        representation.dtype = object()


# REQ: COMPILE-116
# REQ: COMPILE-123
# REQ: COMPILE-120
# REQ: COMPILE-122
def test_default_preservation_uses_the_same_native_authoring_path():
    class Source(hs.Operator):
        out = hs.Output(hs.Tensor)

        def setup(self, spec):
            spec.output(self.out).produces_tensor(
                hs.tensor.OutputSpec(
                    memory_kind=hs.tensor.MemoryKind.HOST, ranks=[3, 4], dtypes=["uint8", "uint16"]
                )
            )

        def contract(self):
            return hs.Contract().trigger(hs.OnClock(period=hs.time.ms(1))).complete_after(0)

        def compute(self, context):
            raise AssertionError("zero-limit graph must not execute")

    class Relay(hs.Operator):
        incoming = hs.Input(hs.Tensor)
        out = hs.Output(hs.Tensor)

        def setup(self, spec):
            spec.input(self.incoming)
            spec.output(self.out).produces_tensor(
                hs.tensor.OutputSpec(memory_kind=hs.tensor.MemoryKind.HOST)
            ).preserves(self.incoming)

        def compute(self, context):
            raise AssertionError("zero-limit graph must not execute")

    class Sink(hs.Operator):
        incoming = hs.Input(hs.Tensor)

        def setup(self, spec):
            spec.input(self.incoming).expects_tensor(
                hs.tensor.InputSpec(ranks=[3, 4], dtypes=["uint8", "uint16"])
            )

        def compute(self, context):
            raise AssertionError("zero-limit graph must not execute")

    graph = hs.Graph("default-preservation", default_clock=hs.RealtimeClock)
    source = graph.op(Source, "source")
    relay = graph.op(Relay, "relay")
    sink = graph.op(Sink, "sink")
    graph.add_flow(source.out, relay.incoming)
    graph.add_flow(relay.out, sink.incoming)
    plan = hs.compile(graph)
    assert plan.ok, plan.json()
    session = hs.run(plan)
    assert session.termination is hs.RunTermination.COMPLETED


# REQ: COMPILE-114
@pytest.mark.parametrize("keyword,values", [("ranks", range(40)), ("dtypes", ["uint8"] * 17)])
@pytest.mark.parametrize(
    "spec_type", [hs.tensor.TensorAlternative, hs.tensor.InputSpec, hs.tensor.OutputSpec]
)
def test_owned_set_overflow_rejects_before_returning_a_truncated_snapshot(
    keyword, values, spec_type
):
    count, limit = (40, 32) if keyword == "ranks" else (17, 16)
    with pytest.raises(
        hs.HoloscanError, match=f"field_name={keyword}.*provided_count={count} limit={limit}"
    ):
        spec_type(**{keyword: values})


# REQ: COMPILE-114
@pytest.mark.parametrize("rank", [32, 64])
def test_high_rank_singleton_is_accepted_and_compiles_as_an_exact_fact(rank):
    class Source(hs.Operator):
        out = hs.Output(hs.Tensor)

        def setup(self, spec):
            spec.output(self.out).produces_tensor(
                hs.tensor.OutputSpec(memory_kind=hs.tensor.MemoryKind.HOST, ranks=[rank])
            )

        def contract(self):
            return hs.Contract().trigger(hs.OnClock(period=hs.time.ms(1))).complete_after(0)

        def compute(self, context):
            raise AssertionError("the zero-limit source must not execute")

    class Sink(hs.Operator):
        inp = hs.Input(hs.Tensor)

        def setup(self, spec):
            spec.input(self.inp).expects_tensor(hs.tensor.InputSpec(rank=rank))

        def compute(self, context):
            raise AssertionError("the zero-limit sink must not execute")

    declaration = hs.tensor.TensorAlternative(ranks=[rank])
    assert declaration.ranks == (rank,)
    graph = hs.Graph("high-rank-singleton", default_clock=hs.RealtimeClock)
    source = graph.op(Source, "source")
    sink = graph.op(Sink, "sink")
    graph.add_flow(source.out, sink.inp)
    plan = hs.compile(graph)
    assert plan.ok, plan.json()


@pytest.mark.parametrize("value", ["float32", [object()]])
def test_dtype_sets_name_the_invalid_collection(value):
    token = (
        "AUTHORING_TOPIC_OPTION_TYPE_MISMATCH"
        if isinstance(value, str)
        else "PYTHON_TENSOR_DTYPE_INVALID"
    )
    with pytest.raises(hs.HoloscanError, match=f"{token} field_name=dtypes") as raised:
        hs.tensor.TensorAlternative(dtypes=value)
    if isinstance(value, str):
        assert "expected a sequence of element types; use dtype= for one type" in str(raised.value)


def _image_graph(source_encodings, sink_encodings, *, assertion=None):
    """Build camera[Image] -> viewer[Image], with optional encoding promises and requirements."""

    class Camera(hs.Operator):
        out = hs.Output("out", Image)

        def setup(self, spec):
            port = spec.output(self.out)
            if source_encodings is not None:
                port.produces_field("encoding", source_encodings)

        def compute(self, context):
            pass

    class Viewer(hs.Operator):
        inp = hs.Input("in", Image)

        def setup(self, spec):
            spec.input(self.inp).expects_field("encoding", sink_encodings)

        def compute(self, context):
            pass

    graph = hs.Graph("python-image-encoding", default_clock=hs.RealtimeClock)
    camera = graph.op(Camera, "camera")
    viewer = graph.op(Viewer, "viewer")
    if assertion is not None:
        graph.configure(camera.out).produces_field("encoding", assertion)
    graph.add_flow(camera.out, viewer["in"])
    return graph


def test_image_encoding_is_proved_like_a_tensor_fact():
    # Key setup: the camera promises RGB8; the viewer reads RGB8 or RGBA8.
    plan = hs.compile(_image_graph([ImageEncoding.RGB8], [ImageEncoding.RGB8, ImageEncoding.RGBA8]))
    assert plan.ok, plan.json()
    assert not any(item.token == "PORT_CONTRACT_RELAXED" for item in plan.warnings)

    # Key assertion: a camera that may emit BGR8 never connects.
    with pytest.raises(IncompatibleError, match="encoding: provided=BGR8, required=RGB8"):
        _image_graph([ImageEncoding.RGB8, ImageEncoding.BGR8], [ImageEncoding.RGB8])


def test_unstated_image_encoding_warns_until_rejected():
    warned = hs.compile(_image_graph(None, [ImageEncoding.RGB8]))
    assert warned.ok, warned.json()
    relaxed = [item for item in warned.warnings if item.token == "PORT_CONTRACT_RELAXED"]
    assert relaxed
    assert "5.3" in relaxed[0].detail.error.message

    rejected = hs.compile(
        _image_graph(None, [ImageEncoding.RGB8]),
        hs.CompileOptions(missing_field_evidence=hs.MissingEvidencePolicy.REJECT),
    )
    assert not rejected.ok
    assert any(item.token == "PORT_CONTRACT_UNRESOLVED" for item in rejected.errors)

    # The application can state the encoding for a camera that does not.
    asserted = hs.compile(_image_graph(None, [ImageEncoding.RGB8], assertion=ImageEncoding.RGB8))
    assert asserted.ok, asserted.json()
    assert "application_assertion" in asserted.json()


def test_unstated_image_encoding_is_checked_on_delivery():
    """A camera without an encoding promise never hands the viewer an encoding it rejects."""
    received = []

    class Camera(hs.Operator):
        out = hs.Output("out", Image)

        def setup(self, spec):
            spec.output(self.out).produces_tensor(
                hs.tensor.OutputSpec(
                    storage="runtime_pool",
                    memory_kind=hs.tensor.MemoryKind.HOST,
                    dtype="uint8",
                    rank=3,
                    transfer=hs.tensor.TensorTransferPolicy(
                        foreign_emit_policy=hs.tensor.InterfaceTensorEmitPolicy.COPY_IF_NEEDED
                    ),
                ),
                hs.tensor.byte_span(12),
                field="data",
            )

        def contract(self):
            return hs.Contract().trigger(hs.OnClock(period=hs.time.ms(1))).complete_after(1)

        def compute(self, context):
            self.out.emit(
                Image(
                    height=2,
                    width=2,
                    encoding=ImageEncoding.BGR8,
                    data=hs.Tensor.as_tensor(np.zeros((2, 2, 3), dtype=np.uint8)),
                )
            )

    class Viewer(hs.Operator):
        inp = hs.Input("in", Image)

        def setup(self, spec):
            spec.input(self.inp).expects_field("encoding", ImageEncoding.RGB8)

        def compute(self, context):
            received.append(self.inp.receive_data().encoding)

    graph = hs.Graph("python-image-encoding-delivery", default_clock=hs.RealtimeClock)
    camera = graph.op(Camera, "camera")
    viewer = graph.op(Viewer, "viewer")
    graph.add_flow(camera.out, viewer["in"])
    plan = hs.compile(graph)
    assert plan.ok, plan.json()
    assert any(item.token == "PORT_CONTRACT_RELAXED" for item in plan.warnings)

    session = hs.run(plan)

    # Key assertion: the emit fails and names the connection, the value and the accepted value.
    assert session.termination == hs.RunTermination.FAILED
    assert received == []
    failed = [item for item in session.diagnostics if item.detail and item.detail.mismatches]
    assert failed, [item.token for item in session.diagnostics]
    detail = failed[0].detail
    assert (detail.port_name, detail.related_operator_path, detail.related_port_name) == (
        "out",
        "viewer",
        "in",
    )
    mismatch = detail.mismatches[0]
    assert (mismatch.field, mismatch.provided, mismatch.required) == ("encoding", "BGR8", "RGB8")


def test_unknown_image_field_names_the_constrainable_fields():
    class Camera(hs.Operator):
        out = hs.Output("out", Image)

        def setup(self, spec):
            spec.output(self.out).produces_field("encodng", 1)

        def compute(self, context):
            pass

    graph = hs.Graph("python-image-field-name", default_clock=hs.RealtimeClock)
    # The setup failure carries the binding's message naming every field it could have meant.
    with pytest.raises(InvalidArgumentError, match="named 'encodng'; fields: encoding color_space"):
        graph.op(Camera, "camera")


@pytest.mark.parametrize("mapping_type", [dict, MappingProxyType, UserDict])
@pytest.mark.parametrize("use_default", [False, True])
def test_axis_layout_passes_through_a_converter(mapping_type, use_default):
    # Key setup: a converter maps interleaved layouts to planar ones.
    camera_spec = hs.tensor.OutputSpec(
        memory_kind=hs.tensor.MemoryKind.HOST,
        dtype=_UINT8,
        axis_layout=hs.tensor.TensorAxisLayout.HWC,
    )

    class Camera(hs.Operator):
        out = hs.Output("out", hs.payload.Tensor)

        def setup(self, spec):
            spec.output(self.out).produces_tensor(camera_spec)

        def compute(self, context):
            pass

    class Converter(hs.Operator):
        inp = hs.Input("in", hs.payload.Tensor)
        out = hs.Output("out", hs.payload.Tensor)

        def setup(self, spec):
            frames = spec.input(self.inp)
            spec.output(self.out).produces_tensor(
                hs.tensor.OutputSpec(memory_kind=hs.tensor.MemoryKind.HOST)
            ).preserves(
                frames,
                (
                    None
                    if use_default
                    else hs.tensor.TensorFact.DTYPE | hs.tensor.TensorFact.AXIS_LAYOUT
                ),
                axis_layouts=mapping_type(
                    {hs.tensor.TensorAxisLayout.HWC: hs.tensor.TensorAxisLayout.CHW}
                ),
            )

        def compute(self, context):
            pass

    def compile_with(required):
        class Sink(hs.Operator):
            inp = hs.Input("in", hs.payload.Tensor)

            def setup(self, spec):
                spec.input(self.inp).expects_tensor(hs.tensor.InputSpec(axis_layout=required))

            def compute(self, context):
                pass

        graph = hs.Graph("python-axis-layout", default_clock=hs.RealtimeClock)
        camera = graph.op(Camera, "camera")
        converter = graph.op(Converter, "converter")
        sink = graph.op(Sink, "sink")
        graph.add_flow(camera.out, converter["in"])
        graph.add_flow(converter.out, sink["in"])
        return hs.compile(graph)

    # Key assertion: the converter's output is proved planar, and therefore rank 3.
    assert compile_with(hs.tensor.TensorAxisLayout.CHW).ok
    refuted = compile_with(hs.tensor.TensorAxisLayout.HWC)
    assert not refuted.ok
    assert any(item.token == "PHYSICAL_TENSOR_LAYOUT_MISMATCH" for item in refuted.errors)


@pytest.mark.parametrize("mapping_type", [dict, MappingProxyType, UserDict])
def test_field_preservation_accepts_mapping_protocol(mapping_type):
    class Camera(hs.Operator):
        out = hs.Output("out", Image)

        def setup(self, spec):
            spec.output(self.out).produces_field("encoding", ImageEncoding.BAYER_RGGB)

        def compute(self, context):
            pass

    class Relay(hs.Operator):
        inp = hs.Input("in", Image)
        out = hs.Output("out", Image)

        def setup(self, spec):
            frames = spec.input(self.inp)
            spec.output(self.out).preserves_field(
                frames, "encoding", mapping_type({ImageEncoding.BAYER_RGGB: ImageEncoding.CUSTOM})
            )

        def compute(self, context):
            pass

    class Viewer(hs.Operator):
        inp = hs.Input("in", Image)

        def setup(self, spec):
            spec.input(self.inp).expects_field("encoding", ImageEncoding.CUSTOM)

        def compute(self, context):
            pass

    graph = hs.Graph("mapping-field-preservation", default_clock=hs.RealtimeClock)
    camera = graph.op(Camera, "camera")
    relay = graph.op(Relay, "relay")
    viewer = graph.op(Viewer, "viewer")
    graph.add_flow(camera.out, relay["in"])
    graph.add_flow(relay.out, viewer["in"])
    plan = hs.compile(graph)
    assert plan.ok, plan.json()


# REQ: COMPILE-119
def test_field_preservation_rejects_another_schema_with_the_same_field_id():
    class Relay(hs.Operator):
        # Imu linear_acceleration and Image encoding both have field ID 3.
        inp = hs.Input("in", Imu)
        out = hs.Output("out", Image)

        def setup(self, spec):
            frames = spec.input(self.inp)
            spec.output(self.out).preserves_field(frames, "encoding")

        def compute(self, context):
            pass

    graph = hs.Graph("cross-schema-preservation", default_clock=hs.RealtimeClock)
    with pytest.raises(InvalidArgumentError, match="GRAPH_FIELD_PRESERVATION_INVALID"):
        graph.op(Relay, "relay")


FLOAT32 = hs.tensor.float32
INT32 = hs.tensor.int32


class ModelRunner(hs.Operator):
    """Emit one Tensor whose element type and rank bind when the model loads at Discover."""

    out = hs.Output("scores", hs.payload.Tensor)
    bound_dtype = FLOAT32
    binds = True

    def setup(self, spec):
        spec.output(self.out).produces_tensor(
            hs.tensor.OutputSpec(
                storage="runtime_pool",
                memory_kind=hs.tensor.MemoryKind.HOST,
                bounds=hs.tensor.TensorBounds(max_rank=8, max_byte_span=4096),
            )
        ).lifecycle_tensor_facts(
            hs.lifecycle.LifecycleStage.DISCOVER,
            hs.tensor.TensorFact.DTYPE | hs.tensor.TensorFact.RANK,
        )
        spec.lifecycle().stage(hs.lifecycle.LifecycleStage.DISCOVER, "discover")

    def contract(self):
        return hs.Contract().trigger(hs.OnClock(period=hs.time.ms(1))).complete_after(1)

    def discover(self, context):
        if type(self).binds:
            context.bind_tensor_facts(
                self.out, hs.tensor.TensorRepresentation(dtype=type(self).bound_dtype, rank=2)
            )
        return hs.lifecycle.LifecycleStatus.OK

    def compute(self, context):
        with self.out.allocate_tensor(shape=(2, 4), dtype=FLOAT32):
            pass


class ModelScoreSink(hs.Operator):
    """Require float32 rank-2 host Tensors and count them."""

    inp = hs.Input("scores", hs.payload.Tensor)
    received = 0

    def setup(self, spec):
        spec.input(self.inp).expects_tensor(
            hs.tensor.InputSpec(memory_kind=hs.tensor.MemoryKind.HOST, dtype=FLOAT32, rank=2)
        )

    def compute(self, context):
        self.inp.receive()
        type(self).received += 1


def compile_model_pipeline():
    graph = hs.Graph("python-lifecycle-tensor-facts", default_clock=hs.RealtimeClock)
    runner = graph.op(ModelRunner, "runner")
    sink = graph.op(ModelScoreSink, "sink")
    graph.add_flow(runner.scores, sink.scores, queue_depth=1)
    return hs.compile(graph)


# REQ: COMPILE-121
def test_facts_bound_at_discover_prove_the_connection():
    # Key setup: the runner's envelope states neither element type nor rank.
    ModelRunner.bound_dtype, ModelRunner.binds, ModelScoreSink.received = FLOAT32, True, 0
    plan = compile_model_pipeline()

    # Key assertion: the connection waits for Discover instead of failing as unproved, and the
    # bound facts let the Tensor through.
    assert plan.ok, plan.json()
    assert '"port_contract_obligations"' in plan.json()
    session = hs.run(plan)
    assert session.termination is hs.RunTermination.COMPLETED, session.diagnostics
    assert ModelScoreSink.received == 1


# REQ: COMPILE-121
@pytest.mark.parametrize(
    ("binds", "token", "named"),
    [
        (False, "PORT_CONTRACT_UNRESOLVED", "runner.scores declared Tensor facts {dtype, rank}"),
        (True, "PORT_CONTRACT_BINDING_MISMATCH", "dtype provided int32, required float32"),
    ],
)
def test_discover_barrier_fails_startup_before_allocation(binds, token, named):
    ModelRunner.bound_dtype, ModelRunner.binds, ModelScoreSink.received = INT32, binds, 0
    session = hs.run(compile_model_pipeline())

    assert session.termination is hs.RunTermination.FAILED
    found = [item for item in session.diagnostics if item.token == token]
    assert found, [item.token for item in session.diagnostics]
    assert named in found[0].detail.error.message
    assert ModelScoreSink.received == 0


class ModelRelay(hs.Operator):
    """Forward each Tensor, passing its element type and rank through."""

    inp = hs.Input("in", hs.payload.Tensor)
    out = hs.Output("out", hs.payload.Tensor)

    def setup(self, spec):
        frames = spec.input(self.inp)
        spec.output(self.out).produces_tensor(
            hs.tensor.OutputSpec(memory_kind=hs.tensor.MemoryKind.HOST)
        ).preserves(frames, hs.tensor.TensorFact.DTYPE | hs.tensor.TensorFact.RANK)

    def compute(self, context):
        self.out.emit(self.inp.receive_data())


# REQ: COMPILE-121
@pytest.mark.parametrize("relays", [1, 2])
def test_facts_bound_at_discover_pass_through_forwarding_operators(relays):
    ModelRunner.bound_dtype, ModelRunner.binds, ModelScoreSink.received = FLOAT32, True, 0
    graph = hs.Graph("python-lifecycle-relay", default_clock=hs.RealtimeClock)
    upstream = graph.op(ModelRunner, "runner").scores
    for index in range(relays):
        relay = graph.op(ModelRelay, f"relay{index}")
        graph.add_flow(upstream, relay["in"], queue_depth=1)
        upstream = relay.out
    graph.add_flow(upstream, graph.op(ModelScoreSink, "sink").scores, queue_depth=1)
    plan = hs.compile(graph)

    # Key assertion: the relays bind nothing, yet the sink's connection waits for the runner.
    assert plan.ok, plan.json()
    assert '"port_contract_derivations"' in plan.json()
    session = hs.run(plan)
    assert session.termination is hs.RunTermination.COMPLETED, session.diagnostics
    assert ModelScoreSink.received == 1


class FamilyRunner(ModelRunner):
    """Load float32 or int32 rank-2 scores, choosing the element type at Discover."""

    def setup(self, spec):
        spec.output(self.out).produces_tensor(
            hs.tensor.OutputSpec(
                storage="runtime_pool",
                alternatives=[
                    hs.tensor.TensorAlternative(
                        memory_kind=hs.tensor.MemoryKind.HOST,
                        rank=2,
                        dtypes=[FLOAT32, INT32],
                        bounds=hs.tensor.TensorBounds(max_byte_span=4096),
                    )
                ],
            )
        ).lifecycle_tensor_facts(hs.lifecycle.LifecycleStage.DISCOVER, hs.tensor.TensorFact.DTYPE)
        spec.lifecycle().stage(hs.lifecycle.LifecycleStage.DISCOVER, "discover")

    def discover(self, context):
        context.bind_tensor_facts(self.out, hs.tensor.TensorRepresentation(dtype=FLOAT32))
        return hs.lifecycle.LifecycleStatus.OK


# REQ: COMPILE-121
def test_family_bound_at_discover_waits_for_its_selection():
    ModelScoreSink.received = 0
    graph = hs.Graph("python-lifecycle-family", default_clock=hs.RealtimeClock)
    runner = graph.op(FamilyRunner, "runner")
    graph.add_flow(runner.scores, graph.op(ModelScoreSink, "sink").scores, queue_depth=1)
    plan = hs.compile(graph)

    # Key assertion: int32 is a value Discover may not choose, not one the runner emits anyway.
    assert plan.ok, plan.json()
    session = hs.run(plan)
    assert session.termination is hs.RunTermination.COMPLETED, session.diagnostics
    assert ModelScoreSink.received == 1


class StaticSpecRunner(hs.Operator):
    """State ModelRunner's Tensor spec on the class attribute and its Discover facts in setup."""

    out = hs.Output(
        "scores",
        hs.payload.Tensor,
        tensor_spec=hs.tensor.OutputSpec(
            storage="runtime_pool",
            memory_kind=hs.tensor.MemoryKind.HOST,
            bounds=hs.tensor.TensorBounds(max_rank=8, max_byte_span=4096),
        ),
    )
    discover = ModelRunner.discover
    contract = ModelRunner.contract
    compute = ModelRunner.compute
    bound_dtype = FLOAT32
    binds = True

    def setup(self, spec):
        spec.output(self.out).lifecycle_tensor_facts(
            hs.lifecycle.LifecycleStage.DISCOVER,
            hs.tensor.TensorFact.DTYPE | hs.tensor.TensorFact.RANK,
        )
        spec.lifecycle().stage(hs.lifecycle.LifecycleStage.DISCOVER, "discover")


# REQ: COMPILE-121
def test_discover_facts_apply_to_a_class_declared_output_spec():
    ModelScoreSink.received = 0
    graph = hs.Graph("python-lifecycle-static-spec", default_clock=hs.RealtimeClock)
    runner = graph.op(StaticSpecRunner, "runner")
    graph.add_flow(runner.scores, graph.op(ModelScoreSink, "sink").scores, queue_depth=1)
    plan = hs.compile(graph)

    # Key assertion: facts named in setup() bind at Discover although the spec is applied later.
    assert plan.ok, plan.json()
    session = hs.run(plan)
    assert session.termination is hs.RunTermination.COMPLETED, session.diagnostics
    assert ModelScoreSink.received == 1


class RankFamilySink(hs.Operator):
    """Accept rank-2 or rank-3 host Tensors; learn the element type at Discover."""

    inp = hs.Input("scores", hs.payload.Tensor)
    received = 0

    def setup(self, spec):
        spec.input(self.inp).expects_tensor(
            hs.tensor.InputSpec(
                alternatives=[
                    hs.tensor.TensorAlternative(memory_kind=hs.tensor.MemoryKind.HOST, ranks=[2, 3])
                ]
            )
        ).lifecycle_tensor_requirement(
            hs.lifecycle.LifecycleStage.DISCOVER, hs.tensor.TensorFact.DTYPE
        )
        spec.lifecycle().stage(hs.lifecycle.LifecycleStage.DISCOVER, "discover")

    def discover(self, context):
        context.bind_tensor_requirement(self.inp, hs.tensor.TensorRepresentation(dtype=FLOAT32))
        return hs.lifecycle.LifecycleStatus.OK

    def compute(self, context):
        self.inp.receive()
        type(self).received += 1


# REQ: COMPILE-121
def test_consumer_binding_keeps_the_ranks_it_accepts():
    ModelRunner.bound_dtype, ModelRunner.binds, RankFamilySink.received = FLOAT32, True, 0
    graph = hs.Graph("python-lifecycle-rank-family", default_clock=hs.RealtimeClock)
    runner = graph.op(ModelRunner, "runner")
    graph.add_flow(runner.scores, graph.op(RankFamilySink, "sink").scores, queue_depth=1)
    plan = hs.compile(graph)
    assert plan.ok, plan.json()

    session = hs.run(plan)

    # Key assertion: binding the element type does not narrow the sink to one rank.
    assert session.termination is hs.RunTermination.COMPLETED, session.diagnostics
    assert RankFamilySink.received == 1


class UnstatedSink(hs.Operator):
    """Accept any Tensor until Discover, then require float32 rank-2 Tensors."""

    inp = hs.Input("scores", hs.payload.Tensor)
    received = 0
    empty_spec = False

    def setup(self, spec):
        port = spec.input(self.inp)
        if type(self).empty_spec:
            port.expects_tensor(hs.tensor.InputSpec())
        port.lifecycle_tensor_requirement(
            hs.lifecycle.LifecycleStage.DISCOVER,
            hs.tensor.TensorFact.DTYPE | hs.tensor.TensorFact.RANK,
        )
        spec.lifecycle().stage(hs.lifecycle.LifecycleStage.DISCOVER, "discover")

    def discover(self, context):
        context.bind_tensor_requirement(
            self.inp, hs.tensor.TensorRepresentation(dtype=FLOAT32, rank=2)
        )
        return hs.lifecycle.LifecycleStatus.OK

    def compute(self, context):
        self.inp.receive()
        type(self).received += 1


# REQ: COMPILE-121
def test_consumer_binding_starts_from_any_tensor():
    ModelRunner.bound_dtype, ModelRunner.binds = FLOAT32, True
    UnstatedSink.received, UnstatedSink.empty_spec = 0, False
    graph = hs.Graph("python-lifecycle-unstated", default_clock=hs.RealtimeClock)
    runner = graph.op(ModelRunner, "runner")
    graph.add_flow(runner.scores, graph.op(UnstatedSink, "sink").scores, queue_depth=1)
    plan = hs.compile(graph)
    assert plan.ok, plan.json()

    session = hs.run(plan)

    # Key assertion: omitting expects_tensor() leaves the requirement entirely to the binding.
    assert session.termination is hs.RunTermination.COMPLETED, session.diagnostics
    assert UnstatedSink.received == 1

    # An empty spec is rejected, naming the port and the remedy.
    UnstatedSink.empty_spec = True
    with pytest.raises(InvalidArgumentError, match=r"port 'scores' .* omit the declaration"):
        graph.op(UnstatedSink, "empty")


class RankBindingRunner(ModelRunner):
    """Emit float32 scores of rank up to 4, binding a layout or bounds that settle the rank."""

    binds_layout = True

    def setup(self, spec):
        spec.output(self.out).produces_tensor(
            hs.tensor.OutputSpec(
                storage="runtime_pool",
                memory_kind=hs.tensor.MemoryKind.HOST,
                dtype=FLOAT32,
                bounds=hs.tensor.TensorBounds(max_rank=4, max_byte_span=4096),
            )
        ).lifecycle_tensor_facts(
            hs.lifecycle.LifecycleStage.DISCOVER,
            hs.tensor.TensorFact.AXIS_LAYOUT
            if type(self).binds_layout
            else hs.tensor.TensorFact.BOUNDS,
        )
        spec.lifecycle().stage(hs.lifecycle.LifecycleStage.DISCOVER, "discover")

    def discover(self, context):
        if type(self).binds_layout:
            context.bind_tensor_facts(
                self.out, hs.tensor.TensorRepresentation(axis_layout=hs.tensor.TensorAxisLayout.HWC)
            )
        else:
            context.bind_tensor_facts(
                self.out,
                hs.tensor.TensorRepresentation(),
                hs.tensor.TensorBounds(max_rank=2, max_byte_span=4096),
            )
        return hs.lifecycle.LifecycleStatus.OK

    def compute(self, context):
        shape = (2, 4, 3) if type(self).binds_layout else (2, 4)
        with self.out.allocate_tensor(shape=shape, dtype=FLOAT32):
            pass


# REQ: COMPILE-121
@pytest.mark.parametrize("binds_layout", [True, False], ids=["axis-layout", "bounds"])
def test_layout_or_bounds_binding_settles_the_rank(binds_layout):
    class RankSink(hs.Operator):
        inp = hs.Input("scores", hs.payload.Tensor)
        received = 0

        def setup(self, spec):
            spec.input(self.inp).expects_tensor(
                hs.tensor.InputSpec(
                    memory_kind=hs.tensor.MemoryKind.HOST,
                    axis_layout=hs.tensor.TensorAxisLayout.HWC,
                )
                if binds_layout
                else hs.tensor.InputSpec(
                    memory_kind=hs.tensor.MemoryKind.HOST,
                    bounds=hs.tensor.TensorBounds(max_rank=2),
                )
            )

        def compute(self, context):
            self.inp.receive()
            type(self).received += 1

    RankBindingRunner.binds_layout = binds_layout
    graph = hs.Graph("python-lifecycle-rank-binding", default_clock=hs.RealtimeClock)
    runner = graph.op(RankBindingRunner, "runner")
    graph.add_flow(runner.scores, graph.op(RankSink, "sink").scores, queue_depth=1)

    # Key assertion: the rank-4 envelope waits for the binding instead of conflicting at add_flow().
    plan = hs.compile(graph)
    assert plan.ok, plan.json()
    session = hs.run(plan)
    assert session.termination is hs.RunTermination.COMPLETED, session.diagnostics
    assert RankSink.received == 1


class CorrelatedRunner(ModelRunner):
    """Load float32 rank-2 or int32 rank-3 scores; binding the element type selects the rank."""

    def setup(self, spec):
        spec.output(self.out).produces_tensor(
            hs.tensor.OutputSpec(
                storage="runtime_pool",
                alternatives=[
                    hs.tensor.TensorAlternative(
                        memory_kind=hs.tensor.MemoryKind.HOST,
                        dtype=dtype,
                        rank=rank,
                        bounds=hs.tensor.TensorBounds(max_byte_span=4096),
                    )
                    for dtype, rank in ((FLOAT32, 2), (INT32, 3))
                ],
            )
        ).lifecycle_tensor_facts(hs.lifecycle.LifecycleStage.DISCOVER, hs.tensor.TensorFact.DTYPE)
        spec.lifecycle().stage(hs.lifecycle.LifecycleStage.DISCOVER, "discover")

    def discover(self, context):
        context.bind_tensor_facts(
            self.out, hs.tensor.TensorRepresentation(dtype=type(self).bound_dtype)
        )
        return hs.lifecycle.LifecycleStatus.OK


class RankRelay(hs.Operator):
    """Forward each Tensor, preserving only its rank."""

    inp = hs.Input("in", hs.payload.Tensor)
    out = hs.Output("out", hs.payload.Tensor)

    def setup(self, spec):
        frames = spec.input(self.inp)
        spec.output(self.out).produces_tensor(
            hs.tensor.OutputSpec(memory_kind=hs.tensor.MemoryKind.HOST)
        ).preserves(frames, hs.tensor.TensorFact.RANK)

    def compute(self, context):
        self.out.emit(self.inp.receive_data())


class RankTwoSink(ModelScoreSink):
    """Require rank-2 host Tensors of any element type."""

    def setup(self, spec):
        spec.input(self.inp).expects_tensor(
            hs.tensor.InputSpec(memory_kind=hs.tensor.MemoryKind.HOST, rank=2)
        )


# REQ: COMPILE-121
@pytest.mark.parametrize("relayed", [False, True], ids=["direct", "rank-only-relay"])
def test_rank_only_relay_keeps_the_rank_the_binding_selected(relayed):
    def compile_route():
        graph = hs.Graph("python-lifecycle-correlated", default_clock=hs.RealtimeClock)
        upstream = graph.op(CorrelatedRunner, "runner").scores
        if relayed:
            relay = graph.op(RankRelay, "relay")
            graph.add_flow(upstream, relay["in"], queue_depth=1)
            upstream = relay.out
        graph.add_flow(upstream, graph.op(RankTwoSink, "sink").scores, queue_depth=1)
        return hs.compile(graph)

    CorrelatedRunner.bound_dtype, RankTwoSink.received = FLOAT32, 0
    plan = compile_route()
    assert plan.ok, plan.json()
    session = hs.run(plan)
    assert session.termination is hs.RunTermination.COMPLETED, session.diagnostics
    assert RankTwoSink.received == 1

    # Key assertion: int32 selects rank 3, which the barrier refutes on either route.
    CorrelatedRunner.bound_dtype = INT32
    session = hs.run(compile_route())
    assert session.termination is hs.RunTermination.FAILED
    found = [item for item in session.diagnostics if item.token == "PORT_CONTRACT_BINDING_MISMATCH"]
    assert found, [item.token for item in session.diagnostics]
    assert "rank provided 3, required 2" in found[0].detail.error.message


class RankRangeRunner(ModelRunner):
    """Emit float32 scores within rank 4 and 4096 bytes, binding the rank or the bounds."""

    bound_facts = hs.tensor.TensorFact.RANK  # None states rank 3 and the bounds at setup.
    bound_rank = 3

    def setup(self, spec):
        bound_facts = type(self).bound_facts
        port = spec.output(self.out).produces_tensor(
            hs.tensor.OutputSpec(
                storage="runtime_pool",
                memory_kind=hs.tensor.MemoryKind.HOST,
                dtype=FLOAT32,
                rank=None if bound_facts == hs.tensor.TensorFact.RANK else 3,
                bounds=hs.tensor.TensorBounds(max_rank=4, max_byte_span=4096),
            )
        )
        if bound_facts is not None:
            port.lifecycle_tensor_facts(hs.lifecycle.LifecycleStage.DISCOVER, bound_facts)
            spec.lifecycle().stage(hs.lifecycle.LifecycleStage.DISCOVER, "discover")

    def discover(self, context):
        if type(self).bound_facts == hs.tensor.TensorFact.RANK:
            context.bind_tensor_facts(
                self.out, hs.tensor.TensorRepresentation(rank=type(self).bound_rank)
            )
        else:
            context.bind_tensor_facts(
                self.out,
                hs.tensor.TensorRepresentation(),
                hs.tensor.TensorBounds(max_rank=4, max_byte_span=4096),
            )
        return hs.lifecycle.LifecycleStatus.OK

    def compute(self, context):
        shape = (2, 4) if type(self).bound_rank == 2 else (1, 2, 4)
        with self.out.allocate_tensor(shape=shape, dtype=FLOAT32):
            pass


class HostSink(ModelScoreSink):
    """Accept any host Tensor."""

    def setup(self, spec):
        spec.input(self.inp).expects_tensor(
            hs.tensor.InputSpec(memory_kind=hs.tensor.MemoryKind.HOST)
        )


def _run_relayed(relay_type, configure=None):
    HostSink.received = 0
    graph = hs.Graph("python-lifecycle-relay-limits", default_clock=hs.RealtimeClock)
    runner = graph.op(RankRangeRunner, "runner")
    relay = graph.op(relay_type, "relay")
    if configure is not None:
        configure(graph, relay)
    graph.add_flow(runner.scores, relay["in"], queue_depth=1)
    graph.add_flow(relay.out, graph.op(HostSink, "sink").scores, queue_depth=1)
    plan = hs.compile(graph)
    assert plan.ok, plan.json()
    return hs.run(plan)


# REQ: COMPILE-121
@pytest.mark.parametrize("asserted", [False, True], ids=["declared", "application-asserted"])
@pytest.mark.parametrize("bound_rank", [2, 3])
def test_relay_keeps_its_own_rank_limit_over_a_bound_rank(asserted, bound_rank):
    class LimitedRankRelay(hs.Operator):
        inp = hs.Input("in", hs.payload.Tensor)
        out = hs.Output("out", hs.payload.Tensor)

        def setup(self, spec):
            frames = spec.input(self.inp)
            spec.output(self.out).produces_tensor(
                hs.tensor.OutputSpec(
                    memory_kind=hs.tensor.MemoryKind.HOST,
                    bounds=None if asserted else hs.tensor.TensorBounds(max_rank=2),
                )
            ).preserves(frames, hs.tensor.TensorFact.RANK)

        def compute(self, context):
            self.out.emit(self.inp.receive_data())

    def assert_rank_two(graph, relay):
        graph.configure(relay.out).produces_tensor(
            hs.tensor.OutputSpec(bounds=hs.tensor.TensorBounds(max_rank=2))
        )

    RankRangeRunner.bound_facts = hs.tensor.TensorFact.RANK
    RankRangeRunner.bound_rank = bound_rank
    session = _run_relayed(LimitedRankRelay, assert_rank_two if asserted else None)

    if bound_rank == 2:
        assert session.termination is hs.RunTermination.COMPLETED, session.diagnostics
        assert HostSink.received == 1
        return
    # Key assertion: the rank-4 envelope left the connection pending; the relay's own limit still
    # refutes the bound rank 3 at the barrier, before any Tensor reaches the sink.
    assert session.termination is hs.RunTermination.FAILED
    found = [item for item in session.diagnostics if item.token == "PORT_CONTRACT_BINDING_MISMATCH"]
    assert found, [item.token for item in session.diagnostics]
    assert (
        "runner.scores is bound to rank 3; relay.out admits rank <= 2"
        in found[0].detail.error.message
    )
    assert HostSink.received == 0


# REQ: COMPILE-121
@pytest.mark.parametrize("bound", [False, True], ids=["stated-at-setup", "bound-at-discover"])
def test_bounds_only_relay_may_change_the_rank_within_the_bounds(bound):
    class ReshapingRelay(hs.Operator):
        inp = hs.Input("in", hs.payload.Tensor)
        out = hs.Output("out", hs.payload.Tensor)

        def setup(self, spec):
            frames = spec.input(self.inp)
            spec.output(self.out).produces_tensor(
                hs.tensor.OutputSpec(memory_kind=hs.tensor.MemoryKind.HOST)
            ).preserves(frames, hs.tensor.TensorFact.BOUNDS)

        def compute(self, context):
            self.inp.receive()
            self.out.emit(hs.Tensor.as_tensor(np.zeros((2, 4), dtype=np.float32)))

    RankRangeRunner.bound_facts = hs.tensor.TensorFact.BOUNDS if bound else None
    RankRangeRunner.bound_rank = 3
    session = _run_relayed(ReshapingRelay)

    # Key assertion: the relay passes on the rank limit of 4, not the runner's exact rank 3, so its
    # rank-2 Tensor arrives whether the bounds are stated at setup or bound at Discover.
    assert session.termination is hs.RunTermination.COMPLETED, session.diagnostics
    assert HostSink.received == 1


class PartlySelectingRunner(ModelRunner):
    """Load float32 at rank 2 or 3, or int32 at rank 2; one binding may leave several forms."""

    bound_facts = hs.tensor.TensorFact.DTYPE
    bound_value = FLOAT32
    computed = False

    def setup(self, spec):
        spec.output(self.out).produces_tensor(
            hs.tensor.OutputSpec(
                storage="runtime_pool",
                alternatives=[
                    hs.tensor.TensorAlternative(
                        memory_kind=hs.tensor.MemoryKind.HOST,
                        dtype=dtype,
                        rank=rank,
                        bounds=hs.tensor.TensorBounds(max_byte_span=4096),
                    )
                    for dtype, rank in ((FLOAT32, 2), (FLOAT32, 3), (INT32, 2))
                ],
            )
        ).lifecycle_tensor_facts(hs.lifecycle.LifecycleStage.DISCOVER, type(self).bound_facts)
        spec.lifecycle().stage(hs.lifecycle.LifecycleStage.DISCOVER, "discover")

    def discover(self, context):
        if type(self).bound_facts == hs.tensor.TensorFact.DTYPE:
            representation = hs.tensor.TensorRepresentation(dtype=type(self).bound_value)
        else:
            representation = hs.tensor.TensorRepresentation(rank=type(self).bound_value)
        context.bind_tensor_facts(self.out, representation)
        return hs.lifecycle.LifecycleStatus.OK

    def compute(self, context):
        type(self).computed = True
        if type(self).bound_facts == hs.tensor.TensorFact.DTYPE:
            shape, dtype = (2, 4), type(self).bound_value
        else:
            shape, dtype = (1, 2, 4) if type(self).bound_value == 3 else (2, 4), FLOAT32
        with self.out.allocate_tensor(shape=shape, dtype=dtype):
            pass


# REQ: COMPILE-121
@pytest.mark.parametrize(
    ("bound_facts", "bound_value", "refusal"),
    [
        (hs.tensor.TensorFact.DTYPE, INT32, None),
        (
            hs.tensor.TensorFact.DTYPE,
            FLOAT32,
            "runner.scores is bound to rank 2 | rank 3; relay.out admits rank 2",
        ),
        (hs.tensor.TensorFact.RANK, 3, None),
        (
            hs.tensor.TensorFact.RANK,
            2,
            "runner.scores is bound to dtype float32 | dtype int32; relay.out admits dtype float32",
        ),
    ],
    ids=[
        "int32-leaves-rank-2",
        "float32-leaves-ranks-2-3",
        "rank-3-leaves-float32",
        "rank-2-leaves-both",
    ],
)
def test_relay_admits_every_form_a_binding_leaves(bound_facts, bound_value, refusal):
    # Key setup: a rank-2 relay of a dtype binding, or a relay asserted float32 of a rank binding.
    #
    #   runner[{f32 r2} | {f32 r3} | {i32 r2}] --> relay[preserves the other fact] --> sink[host]
    preserved = (
        hs.tensor.TensorFact.RANK
        if bound_facts == hs.tensor.TensorFact.DTYPE
        else hs.tensor.TensorFact.DTYPE
    )

    class Relay(hs.Operator):
        inp = hs.Input("in", hs.payload.Tensor)
        out = hs.Output("out", hs.payload.Tensor)

        def setup(self, spec):
            frames = spec.input(self.inp)
            spec.output(self.out).produces_tensor(
                hs.tensor.OutputSpec(
                    memory_kind=hs.tensor.MemoryKind.HOST,
                    bounds=hs.tensor.TensorBounds(max_rank=2)
                    if preserved == hs.tensor.TensorFact.RANK
                    else None,
                )
            ).preserves(frames, preserved)

        def compute(self, context):
            self.out.emit(self.inp.receive_data())

    HostSink.received = 0
    PartlySelectingRunner.bound_facts = bound_facts
    PartlySelectingRunner.bound_value = bound_value
    PartlySelectingRunner.computed = False
    graph = hs.Graph("python-lifecycle-partial-selection", default_clock=hs.RealtimeClock)
    runner = graph.op(PartlySelectingRunner, "runner")
    relay = graph.op(Relay, "relay")
    if preserved == hs.tensor.TensorFact.DTYPE:
        graph.configure(relay.out).produces_tensor(hs.tensor.OutputSpec(dtype=FLOAT32))
    graph.add_flow(runner.scores, relay["in"], queue_depth=1)
    graph.add_flow(relay.out, graph.op(HostSink, "sink").scores, queue_depth=1)
    plan = hs.compile(graph)
    assert plan.ok, plan.json()

    session = hs.run(plan)

    if refusal is None:
        assert session.termination is hs.RunTermination.COMPLETED, session.diagnostics
        assert HostSink.received == 1
        return
    # Key assertion: a form the binding leaves but the relay refuses fails Discover, before compute.
    assert session.termination is hs.RunTermination.FAILED
    found = [item for item in session.diagnostics if item.token == "PORT_CONTRACT_BINDING_MISMATCH"]
    assert found, [item.token for item in session.diagnostics]
    assert refusal in found[0].detail.error.message
    assert not PartlySelectingRunner.computed


@pytest.mark.parametrize("direction", ["output", "input"])
def test_rank_only_binding_uses_layout_as_rank_evidence(direction):
    received = []

    class Source(hs.Operator):
        out = hs.Output("out", hs.payload.Tensor)

        def setup(self, spec):
            port = spec.output(self.out).produces_tensor(
                hs.tensor.OutputSpec(
                    memory_kind=hs.tensor.MemoryKind.HOST,
                    dtype=FLOAT32,
                    rank=3 if direction == "input" else None,
                    bounds=hs.tensor.TensorBounds(max_rank=4, max_byte_span=4096),
                )
            )
            if direction == "output":
                port.lifecycle_tensor_facts(
                    hs.lifecycle.LifecycleStage.DISCOVER, hs.tensor.TensorFact.RANK
                )
                spec.lifecycle().stage(hs.lifecycle.LifecycleStage.DISCOVER, "discover")

        def discover(self, context):
            context.bind_tensor_facts(
                self.out, hs.tensor.TensorRepresentation(axis_layout=hs.tensor.TensorAxisLayout.HWC)
            )
            return hs.lifecycle.LifecycleStatus.OK

        def contract(self):
            return hs.Contract().trigger(hs.OnClock(period=hs.time.ms(1))).complete_after(1)

        def compute(self, context):
            self.out.emit(hs.Tensor.as_tensor(np.zeros((2, 4, 3), dtype=np.float32)))

    class Sink(hs.Operator):
        inp = hs.Input("in", hs.payload.Tensor)

        def setup(self, spec):
            port = spec.input(self.inp).expects_tensor(
                hs.tensor.InputSpec(
                    memory_kind=hs.tensor.MemoryKind.HOST,
                    dtype=FLOAT32,
                    rank=3 if direction == "output" else None,
                    bounds=hs.tensor.TensorBounds(max_rank=4),
                )
            )
            if direction == "input":
                port.lifecycle_tensor_requirement(
                    hs.lifecycle.LifecycleStage.DISCOVER, hs.tensor.TensorFact.RANK
                )
                spec.lifecycle().stage(hs.lifecycle.LifecycleStage.DISCOVER, "discover")

        def discover(self, context):
            context.bind_tensor_requirement(
                self.inp, hs.tensor.TensorRepresentation(axis_layout=hs.tensor.TensorAxisLayout.HWC)
            )
            return hs.lifecycle.LifecycleStatus.OK

        def compute(self, context):
            received.append(self.inp.receive_data().shape)

    graph = hs.Graph("rank-only-layout-evidence", default_clock=hs.RealtimeClock)
    source = graph.op(Source, "source")
    sink = graph.op(Sink, "sink")
    graph.add_flow(source.out, sink["in"])
    plan = hs.compile(graph)
    assert plan.ok, plan.json()
    session = hs.run(plan)
    assert session.termination is hs.RunTermination.COMPLETED, session.diagnostics
    assert len(received) == 1


class CaughtScalarBindingRunner(ModelRunner):
    """Catch a frontend-only rejection after a valid Tensor binding."""

    scalar = hs.Output("scalar", hs.payload.uint32)
    poison_stage = hs.lifecycle.LifecycleStage.DISCOVER
    poison_phase = hs.lifecycle.LifecycleTransitionPhase.STARTUP_FORWARD
    caught = []
    computed = threading.Event()
    restored = threading.Event()

    def setup(self, spec):
        super().setup(spec)
        spec.output(self.scalar)
        spec.lifecycle().stage(hs.lifecycle.LifecycleStage.ALLOCATE, "on_allocate")

    def contract(self):
        return hs.Contract().trigger(hs.OnClock(period=hs.time.ms(1)))

    def reject_scalar(self, context):
        with pytest.raises(hs.errors.PermissionDeniedError) as rejected:
            context.bind_tensor_facts(self.scalar, hs.tensor.TensorRepresentation(dtype=FLOAT32))
        type(self).caught.append(str(rejected.value))
        return str(rejected.value)

    def poison(self, context):
        first = self.reject_scalar(context)
        with pytest.raises(hs.errors.PermissionDeniedError) as repeated:
            context.bind_tensor_facts(
                self.out, hs.tensor.TensorRepresentation(dtype=FLOAT32, rank=2)
            )
        assert str(repeated.value) == first

    def discover(self, context):
        # Restating the published Tensor after a restoration rejection must still succeed.
        if context.transition_phase is hs.lifecycle.LifecycleTransitionPhase.RESTORE_OLD:
            self.reject_scalar(context)
        result = super().discover(context)
        if (
            type(self).poison_stage is hs.lifecycle.LifecycleStage.DISCOVER
            and context.transition_phase is type(self).poison_phase
        ):
            self.poison(context)
        return result

    def on_allocate(self, context):
        if context.transition_phase is hs.lifecycle.LifecycleTransitionPhase.RESTORE_OLD:
            self.reject_scalar(context)
            type(self).restored.set()
        elif (
            type(self).poison_stage is hs.lifecycle.LifecycleStage.ALLOCATE
            and context.transition_phase is type(self).poison_phase
        ):
            self.poison(context)
        return hs.lifecycle.LifecycleStatus.OK

    def compute(self, context):
        type(self).computed.set()


class ZeroDeclarationScalarRunner(CaughtScalarBindingRunner):
    """Exercise frontend failure state without any lifecycle Tensor declaration."""

    def setup(self, spec):
        spec.output(self.scalar)
        spec.lifecycle().stage(hs.lifecycle.LifecycleStage.DISCOVER, "discover")
        spec.lifecycle().stage(hs.lifecycle.LifecycleStage.ALLOCATE, "on_allocate")

    def poison(self, context):
        first = self.reject_scalar(context)
        with pytest.raises(hs.errors.PermissionDeniedError) as repeated:
            context.bind_tensor_facts(self.scalar, hs.tensor.TensorRepresentation(dtype=FLOAT32))
        assert str(repeated.value) == first

    def discover(self, context):
        if context.transition_phase is hs.lifecycle.LifecycleTransitionPhase.RESTORE_OLD:
            self.reject_scalar(context)
        elif (
            type(self).poison_stage is hs.lifecycle.LifecycleStage.DISCOVER
            and context.transition_phase is type(self).poison_phase
        ):
            self.poison(context)
        return hs.lifecycle.LifecycleStatus.OK


def scalar_binding_graph(runner_type=CaughtScalarBindingRunner):
    CaughtScalarBindingRunner.bound_dtype = FLOAT32
    CaughtScalarBindingRunner.binds = True
    CaughtScalarBindingRunner.caught = []
    CaughtScalarBindingRunner.computed.clear()
    CaughtScalarBindingRunner.restored.clear()
    graph = hs.Graph("caught-scalar-binding", default_clock=hs.RealtimeClock)
    runner = graph.op(runner_type, "runner")
    return graph, runner


# REQ: LIFECYCLE-016
@pytest.mark.parametrize(
    "stage", [hs.lifecycle.LifecycleStage.DISCOVER, hs.lifecycle.LifecycleStage.ALLOCATE]
)
@pytest.mark.parametrize("runner_type", [CaughtScalarBindingRunner, ZeroDeclarationScalarRunner])
def test_caught_scalar_binding_rejects_startup_before_compute(stage, runner_type):
    CaughtScalarBindingRunner.poison_stage = stage
    CaughtScalarBindingRunner.poison_phase = hs.lifecycle.LifecycleTransitionPhase.STARTUP_FORWARD
    graph, _ = scalar_binding_graph(runner_type)
    session = hs.run(hs.compile(graph))
    assert session.termination is hs.RunTermination.FAILED
    assert not CaughtScalarBindingRunner.computed.is_set()
    assert len(CaughtScalarBindingRunner.caught) == 1
    assert any(item.token == "PORT_TENSOR_BIND_NOT_AUTHORIZED" for item in session.diagnostics)


# REQ: LIFECYCLE-016
@pytest.mark.parametrize(
    "stage", [hs.lifecycle.LifecycleStage.DISCOVER, hs.lifecycle.LifecycleStage.ALLOCATE]
)
@pytest.mark.parametrize("runner_type", [CaughtScalarBindingRunner, ZeroDeclarationScalarRunner])
def test_caught_scalar_binding_rolls_back_without_poisoning_restoration(stage, runner_type):
    CaughtScalarBindingRunner.poison_stage = stage
    CaughtScalarBindingRunner.poison_phase = hs.lifecycle.LifecycleTransitionPhase.RESTART_FORWARD
    graph, runner = scalar_binding_graph(runner_type)
    graph.lifecycle().allow_external_restart(runner)
    capacities = hs.lifecycle.LifecycleTransactionOptions(
        max_pending_requests=8,
        max_pending_transactions=8,
        max_receipts=16,
        max_fenced_operators=8,
        max_candidate_generations=8,
        max_events=128,
        max_audit_records=32,
        max_quiesce_records=32,
        max_rollback_records=64,
    )
    plan = hs.compile(graph, hs.CompileOptions(lifecycle_transactions=capacities))
    assert plan.ok, plan.json()
    session = hs.run_async(plan)
    try:
        assert CaughtScalarBindingRunner.computed.wait(timeout=5.0)
        lifecycle = session.lifecycle_control(
            hs.lifecycle.LifecycleAccessPolicy(
                targets=[runner], from_stages=[hs.lifecycle.LifecycleStage.DISCOVER]
            )
        )
        receipt = lifecycle.request_restart(
            runner,
            hs.lifecycle.LifecycleRestartOptions(from_stage=hs.lifecycle.LifecycleStage.DISCOVER),
        )
        terminal = lifecycle.await_terminal(receipt, timeout=5.0)
        assert terminal.state is hs.lifecycle.LifecycleTransactionState.ROLLED_BACK
        assert CaughtScalarBindingRunner.restored.wait(timeout=5.0)
        CaughtScalarBindingRunner.computed.clear()
        assert CaughtScalarBindingRunner.computed.wait(timeout=5.0)
        assert len(CaughtScalarBindingRunner.caught) >= 3
        assert not session.wait(timeout=0.0)
    finally:
        session.request_stop()
        assert session.wait(timeout=5.0)
    assert session.termination is hs.RunTermination.STOPPED


# Port-contract facets declared on class attributes, with no setup().

_HOST = hs.tensor.MemoryKind.HOST


class _UInt8Camera(hs.Operator):
    out = hs.Output(
        hs.payload.Tensor,
        tensor_spec=hs.tensor.OutputSpec(memory_kind=_HOST, dtype="uint8", rank=3),
    )

    def compute(self, context):
        pass


class _UInt8Viewer(hs.Operator):
    frames = hs.Input(
        hs.payload.Tensor, tensor_spec=hs.tensor.InputSpec(memory_kind=_HOST, dtype="uint8", rank=3)
    )

    def compute(self, context):
        pass


# REQ: PY-OP-022
@pytest.mark.parametrize("by_name", [False, True])
@pytest.mark.parametrize("facts", [None, hs.tensor.TensorFact.DTYPE | hs.tensor.TensorFact.RANK])
def test_class_attribute_preserves_proves_a_relay_without_setup(by_name, facts):
    # Key setup: the relay declares everything on its class attributes, naming its input by
    # descriptor or by attribute name.
    class Relay(hs.Operator):
        frames = hs.Input(hs.payload.Tensor)
        out = hs.Output(
            hs.payload.Tensor,
            tensor_spec=hs.tensor.OutputSpec(memory_kind=_HOST),
            preserves=hs.Preserve(
                "frames" if by_name else frames,
                facts,
            ),
        )

        def compute(self, context):
            pass

    graph = hs.Graph("python-static-preserve", default_clock=hs.RealtimeClock)
    camera = graph.op(_UInt8Camera, "camera")
    relay = graph.op(Relay, "relay")
    graph.add_flow(camera.out, relay.frames)
    graph.add_flow(relay.out, graph.op(_UInt8Viewer, "viewer").frames)
    plan = hs.compile(graph)

    # Key assertion: the viewer's requirement is proved through the relay.
    assert plan.ok, plan.json()


# REQ: PY-OP-022
def test_preserve_names_the_inputs_when_its_input_is_unknown():
    class Relay(hs.Operator):
        frames = hs.Input(hs.payload.Tensor)
        out = hs.Output(
            hs.payload.Tensor,
            tensor_spec=hs.tensor.OutputSpec(memory_kind=_HOST),
            preserves=hs.Preserve("frame", hs.tensor.TensorFact.DTYPE),
        )

        def compute(self, context):
            pass

    graph = hs.Graph("python-static-preserve-unknown", default_clock=hs.RealtimeClock)
    with pytest.raises(
        (ValueError, hs.HoloscanError), match="names input 'frame'.*its inputs are: frames"
    ):
        graph.op(Relay, "relay")


# REQ: PY-OP-022
def test_preserve_and_descriptor_keywords_reject_misuse_early():
    assert hs.Preserve("frames").facts is None
    with pytest.raises(TypeError, match="holoscan.Input class attribute or its name"):
        hs.Preserve(3, hs.tensor.TensorFact.DTYPE)
    with pytest.raises(TypeError, match="discover_facts requires a Tensor port"):
        hs.Output(hs.payload.uint32, discover_facts=hs.tensor.TensorFact.DTYPE)
    with pytest.raises(TypeError, match="field_values requires a schema port"):
        hs.Input(hs.payload.Tensor, field_values={"encoding": ImageEncoding.RGB8})
    with pytest.raises(TypeError, match="a holoscan.Preserve or an iterable"):
        hs.Output(hs.payload.Tensor, preserves=hs.tensor.TensorFact.DTYPE)


class StaticModelRunner(hs.Operator):
    """Bind dtype and rank at Discover with no setup()."""

    scores = hs.Output(
        hs.payload.Tensor,
        tensor_spec=hs.tensor.OutputSpec(
            storage="runtime_pool",
            memory_kind=_HOST,
            bounds=hs.tensor.TensorBounds(max_rank=8, max_byte_span=4096),
        ),
        discover_facts=hs.tensor.TensorFact.DTYPE | hs.tensor.TensorFact.RANK,
    )

    def contract(self):
        return hs.Contract().trigger(hs.OnClock(period=hs.time.ms(1))).complete_after(1)

    def discover(self, context):
        context.bind_tensor_facts(
            self.scores, hs.tensor.TensorRepresentation(dtype="float32", rank=2)
        )
        return hs.lifecycle.LifecycleStatus.OK

    def compute(self, context):
        with self.scores.allocate_tensor(shape=(2, 4), dtype=FLOAT32):
            pass


# REQ: PY-OP-022
def test_class_attribute_discover_facts_bind_without_setup():
    ModelScoreSink.received = 0
    graph = hs.Graph("python-static-discover", default_clock=hs.RealtimeClock)
    runner = graph.op(StaticModelRunner, "runner")
    graph.add_flow(runner.scores, graph.op(ModelScoreSink, "sink").scores, queue_depth=1)
    plan = hs.compile(graph)

    # Key assertion: the class's discover() binds the facts the connection waits for.
    assert plan.ok, plan.json()
    session = hs.run(plan)
    assert session.termination is hs.RunTermination.COMPLETED, session.diagnostics
    assert ModelScoreSink.received == 1


# REQ: PY-OP-022
def test_discover_facts_without_a_discover_method_names_the_port():
    class Runner(hs.Operator):
        scores = hs.Output(
            hs.payload.Tensor,
            tensor_spec=hs.tensor.OutputSpec(
                storage="runtime_pool",
                memory_kind=_HOST,
                bounds=hs.tensor.TensorBounds(max_rank=8, max_byte_span=4096),
            ),
            discover_facts=hs.tensor.TensorFact.DTYPE,
        )

        def compute(self, context):
            pass

    graph = hs.Graph("python-static-discover-missing", default_clock=hs.RealtimeClock)
    with pytest.raises(hs.HoloscanError, match="PYTHON_DISCOVER_CALLBACK_REQUIRED port=scores"):
        graph.op(Runner, "runner")


# REQ: PY-OP-022
def test_class_attribute_discover_requirement_binds_without_setup():
    class Sink(hs.Operator):
        scores = hs.Input(
            hs.payload.Tensor,
            tensor_spec=hs.tensor.InputSpec(
                alternatives=[hs.tensor.TensorAlternative(memory_kind=_HOST, ranks=[2, 3])]
            ),
            discover_facts=hs.tensor.TensorFact.DTYPE,
        )
        received = 0

        def discover(self, context):
            context.bind_tensor_requirement(
                self.scores, hs.tensor.TensorRepresentation(dtype="float32")
            )
            return hs.lifecycle.LifecycleStatus.OK

        def compute(self, context):
            self.scores.receive()
            type(self).received += 1

    ModelRunner.bound_dtype, ModelRunner.binds = FLOAT32, True
    graph = hs.Graph("python-static-discover-requirement", default_clock=hs.RealtimeClock)
    runner = graph.op(ModelRunner, "runner")
    graph.add_flow(runner.scores, graph.op(Sink, "sink").scores, queue_depth=1)
    plan = hs.compile(graph)

    # Key assertion: the consumer's Discover binding is checked like one made in setup().
    assert plan.ok, plan.json()
    session = hs.run(plan)
    assert session.termination is hs.RunTermination.COMPLETED, session.diagnostics
    assert Sink.received == 1


def _static_image_graph(source_encodings, sink_encodings, *, relay=False):
    """Build camera[Image] -> (relay ->) viewer[Image] from class-attribute field declarations."""

    class Camera(hs.Operator):
        out = hs.Output(Image, field_values={"encoding": source_encodings})

        def compute(self, context):
            pass

    class Relay(hs.Operator):
        frames = hs.Input(Image)
        out = hs.Output(Image, preserves=hs.Preserve(frames, fields=["encoding"]))

        def compute(self, context):
            pass

    class Viewer(hs.Operator):
        frames = hs.Input(Image, field_values={"encoding": sink_encodings})

        def compute(self, context):
            pass

    graph = hs.Graph("python-static-image-fields", default_clock=hs.RealtimeClock)
    upstream = graph.op(Camera, "camera").out
    if relay:
        node = graph.op(Relay, "relay")
        graph.add_flow(upstream, node.frames)
        upstream = node.out
    graph.add_flow(upstream, graph.op(Viewer, "viewer").frames)
    return graph


# REQ: PY-OP-022
@pytest.mark.parametrize("relay", [False, True])
def test_class_attribute_fields_prove_and_reject_encodings(relay):
    # Key assertion: an RGB8 camera reaches an RGB8 viewer, directly or through a relay that
    # preserves the encoding.
    plan = hs.compile(_static_image_graph(ImageEncoding.RGB8, [ImageEncoding.RGB8], relay=relay))
    assert plan.ok, plan.json()
    assert not any(item.token == "PORT_CONTRACT_RELAXED" for item in plan.warnings)

    # Key assertion: a BGR8 camera does not. A direct connection fails when it is made; through a
    # relay, the preserved encoding is known only when the graph compiles.
    if not relay:
        with pytest.raises(IncompatibleError, match="encoding: provided=BGR8, required=RGB8"):
            _static_image_graph(ImageEncoding.BGR8, [ImageEncoding.RGB8])
        return
    rejected = hs.compile(_static_image_graph(ImageEncoding.BGR8, [ImageEncoding.RGB8], relay=True))
    assert not rejected.ok
    assert any(item.token == "PORT_CONTRACT_FIELD_MISMATCH" for item in rejected.errors), [
        item.token for item in rejected.errors
    ]


# REQ: PY-OP-022
def test_class_attribute_fields_are_read_once_when_declared():
    # Key setup: one-shot iterators, and a list the caller changes after the classes are defined.
    accepted = [ImageEncoding.CUSTOM]

    class Camera(hs.Operator):
        out = hs.Output(Image, field_values={"encoding": iter([ImageEncoding.RGB8])})

        def compute(self, context):
            pass

    class Relay(hs.Operator):
        frames = hs.Input(Image)
        out = hs.Output(
            Image,
            preserves=hs.Preserve(
                frames, fields={"encoding": {ImageEncoding.RGB8: iter([ImageEncoding.CUSTOM])}}
            ),
        )

        def compute(self, context):
            pass

    class Viewer(hs.Operator):
        frames = hs.Input(Image, field_values={"encoding": accepted})

        def compute(self, context):
            pass

    accepted[:] = [ImageEncoding.BGR8]

    # Key assertion: every graph built from the classes states the facts they were declared with.
    for build in range(2):
        graph = hs.Graph(f"python-static-fields-{build}", default_clock=hs.RealtimeClock)
        relay = graph.op(Relay, "relay")
        graph.add_flow(graph.op(Camera, "camera").out, relay.frames)
        graph.add_flow(relay.out, graph.op(Viewer, "viewer").frames)
        plan = hs.compile(graph)
        assert plan.ok, plan.json()
        assert not any(item.token == "PORT_CONTRACT_RELAXED" for item in plan.warnings)


# REQ: PY-OP-022
def test_class_attribute_field_values_that_fail_to_read_reject_the_declaration():
    # Key setup: iterators that yield a valid encoding, then raise while converting the next value.
    def failing():
        return map(int, [ImageEncoding.RGB8, "not an encoding", ImageEncoding.CUSTOM])

    # Key assertion: the error reaches the declaration instead of leaving a partly read iterator
    # to state fewer values later.
    with pytest.raises(ValueError, match="invalid literal"):
        hs.Output(Image, field_values={"encoding": failing()})
    with pytest.raises(ValueError, match="invalid literal"):
        hs.Input(Image, field_values={"encoding": failing()})
    with pytest.raises(ValueError, match="invalid literal"):
        hs.Preserve("frames", fields={"encoding": {ImageEncoding.RGB8: failing()}})


# REQ: PY-OP-022
@pytest.mark.parametrize("mapping_type", [dict, MappingProxyType, UserDict])
def test_class_attribute_declarations_accept_mapping_protocol(mapping_type):
    def compile_with(accepted):
        class Camera(hs.Operator):
            out = hs.Output(
                Image, field_values=mapping_type({"encoding": ImageEncoding.BAYER_RGGB})
            )

            def compute(self, context):
                pass

        class Relay(hs.Operator):
            frames = hs.Input(Image)
            out = hs.Output(
                Image,
                preserves=hs.Preserve(
                    frames,
                    fields=mapping_type(
                        {"encoding": mapping_type({ImageEncoding.BAYER_RGGB: ImageEncoding.CUSTOM})}
                    ),
                ),
            )

            def compute(self, context):
                pass

        class Viewer(hs.Operator):
            frames = hs.Input(Image, field_values=mapping_type({"encoding": accepted}))

            def compute(self, context):
                pass

        graph = hs.Graph("python-static-field-mapping", default_clock=hs.RealtimeClock)
        relay = graph.op(Relay, "relay")
        graph.add_flow(graph.op(Camera, "camera").out, relay.frames)
        graph.add_flow(relay.out, graph.op(Viewer, "viewer").frames)
        return hs.compile(graph)

    # Key assertion: a Mapping states how the relay changes values; it is not a list of names.
    plan = compile_with(ImageEncoding.CUSTOM)
    assert plan.ok, plan.json()
    rejected = compile_with(ImageEncoding.BAYER_RGGB)
    assert not rejected.ok
    assert any(item.token == "PORT_CONTRACT_FIELD_MISMATCH" for item in rejected.errors), [
        item.token for item in rejected.errors
    ]


# REQ: PY-OP-022
def test_preserves_iterable_is_owned_for_repeated_operators():
    reads = []

    def entries():
        reads.append("read")
        yield hs.Preserve("frames")

    class Relay(hs.Operator):
        frames = hs.Input(hs.payload.Tensor)
        out = hs.Output(
            hs.payload.Tensor,
            tensor_spec=hs.tensor.OutputSpec(memory_kind=_HOST),
            preserves=entries(),
        )

        def compute(self, context):
            pass

    assert reads == ["read"]
    graph = hs.Graph("owned-preservation")
    camera = graph.op(_UInt8Camera, "camera")
    for index in range(2):
        relay = graph.op(Relay, f"relay{index}")
        viewer = graph.op(_UInt8Viewer, f"viewer{index}")
        graph.add_flow(camera.out, relay.frames)
        graph.add_flow(relay.out, viewer.frames)
    plan = hs.compile(graph)
    assert plan.ok, plan.json()
    assert reads == ["read"]


# REQ: PY-OP-022
def test_preserves_iterable_failure_rejects_the_declaration():
    def entries():
        yield hs.Preserve("frames")
        raise ValueError("failed preservation iterator")

    with pytest.raises(ValueError, match="failed preservation iterator"):
        hs.Output(hs.payload.Tensor, preserves=entries())


# REQ: PY-OP-022
@pytest.mark.parametrize("port_type", [hs.Input, hs.Output])
def test_schema_value_constraints_use_field_values_keyword(port_type):
    declaration = port_type(Image, field_values={"encoding": [ImageEncoding.RGB8]})
    assert declaration.field_values == {"encoding": (ImageEncoding.RGB8,)}
    with pytest.raises(TypeError):
        port_type(Image, fields={"encoding": ImageEncoding.RGB8})


# REQ: PY-OP-022
@pytest.mark.parametrize("payload", [hs.payload.uint32, Imu])
def test_default_preservation_rejects_unsupported_output_payloads_at_declaration(payload):
    frames = hs.Input("frames", hs.Tensor)
    with pytest.raises(TypeError, match="preserves on output 'out'.*exactly one Tensor field"):
        hs.Output("out", payload, preserves=hs.Preserve(frames))


# REQ: PY-OP-022
@pytest.mark.parametrize("selection", ["omitted", "encoding"])
def test_schema_default_and_fields_only_preservation_have_distinct_meanings(selection):
    class Camera(hs.Operator):
        out = hs.Output(Image)

        def setup(self, spec):
            output = spec.output(self.out)
            output.produces_tensor(
                hs.tensor.OutputSpec(
                    storage="runtime_pool",
                    memory_kind=_HOST,
                    dtype="uint8",
                    rank=3,
                    strides=hs.tensor.TensorStridePolicy.CONTIGUOUS_ONLY,
                ),
                hs.tensor.byte_span(64),
                field="data",
            )
            output.produces_field("encoding", ImageEncoding.RGB8)

        def compute(self, context):
            pass

    selections = {
        "empty-list": [],
        "empty-dict": {},
        "empty-iterator": iter([]),
        "encoding": ["encoding"],
    }

    class Relay(hs.Operator):
        frames = hs.Input(Image)
        out = hs.Output(
            "forwarded",
            Image,
            preserves=hs.Preserve(
                frames, **({} if selection == "omitted" else {"fields": selections[selection]})
            ),
        )

        def compute(self, context):
            pass

    class Viewer(hs.Operator):
        frames = hs.Input(Image)

        def compute(self, context):
            pass

    graph = hs.Graph("schema-default-preserve", default_clock=hs.RealtimeClock)
    camera = graph.op(Camera, "camera")
    relay = graph.op(Relay, "relay")
    graph.add_flow(camera.out, relay.frames)
    graph.add_flow(relay.out, graph.op(Viewer, "viewer").frames)
    plan = hs.compile(graph)
    assert plan.ok, plan.json()
    output = next(
        port for port in json.loads(plan.json())["ports"] if port["local_name"] == "forwarded"
    )
    representation = (output.get("tensor_contract") or {}).get("representation", {})
    if selection == "omitted":
        assert representation["rank"] == 3
        assert representation["dtype"]["bits"] == 8
    else:
        assert representation.get("rank") is None
        assert representation.get("dtype") is None


# REQ: PY-OP-022
@pytest.mark.parametrize("fields", [[], {}, iter(())])
def test_explicit_empty_preserved_fields_reject(fields):
    with pytest.raises(ValueError, match="fields must contain at least one field name"):
        hs.Preserve("frames", fields=fields)


# REQ: PY-OP-022
@pytest.mark.parametrize("fields", [None, ["encoding"]])
def test_explicit_empty_layout_map_rejects_instead_of_enabling_tensor_defaults(fields):
    with pytest.raises(ValueError, match="axis_layouts must contain at least one layout mapping"):
        hs.Preserve("frames", fields=fields, axis_layouts={})


# REQ: PY-OP-022
def test_layout_maps_are_keyword_only():
    with pytest.raises(TypeError):
        hs.Preserve("frames", None, {})


# REQ: PY-OP-022
def test_inferred_output_preservation_error_names_this_output():
    with pytest.raises(TypeError, match="preserves on this output requires a Tensor"):
        hs.Output(hs.payload.uint32, preserves=hs.Preserve("frames"))


# REQ: PY-OP-022
@pytest.mark.parametrize(
    "port_type, spec_type", [(hs.Input, hs.tensor.InputSpec), (hs.Output, hs.tensor.OutputSpec)]
)
def test_tensor_spec_getter_is_a_snapshot(port_type, spec_type):
    port = port_type(
        hs.Tensor,
        tensor_spec=spec_type(
            dtype="uint8", rank=3, bounds=hs.tensor.TensorBounds(max_byte_span=64)
        ),
    )
    snapshot = port.tensor_spec
    snapshot.representation.dtype = "uint16"
    assert port.tensor_spec.representation.dtype.bits == 8
    assert snapshot.representation.dtype.bits == 16
    snapshot.bounds.max_byte_span = 128
    assert port.tensor_spec.bounds.max_byte_span == 64


# REQ: PY-OP-022
def test_port_facet_getters_cannot_mutate_shared_class_declarations():
    frames = hs.Input("frames", Image, field_values={"encoding": [ImageEncoding.RGB8]})
    entry = hs.Preserve(frames, fields={"encoding": {ImageEncoding.RGB8: [ImageEncoding.CUSTOM]}})
    output = hs.Output(
        "out", Image, preserves=entry, field_values={"encoding": [ImageEncoding.CUSTOM]}
    )
    assert output.preserves == (entry,)
    assert isinstance(frames.field_values, MappingProxyType)
    assert isinstance(output.field_values, MappingProxyType)
    assert isinstance(entry.fields, MappingProxyType)
    assert isinstance(entry.fields["encoding"], MappingProxyType)
    for mapping in [
        frames.field_values,
        output.field_values,
        entry.fields,
        entry.fields["encoding"],
    ]:
        with pytest.raises(TypeError):
            mapping["changed"] = 0
    layouts = hs.Preserve(
        "frames", axis_layouts={hs.tensor.TensorAxisLayout.HWC: hs.tensor.TensorAxisLayout.CHW}
    )
    assert isinstance(layouts.axis_layouts, MappingProxyType)
    with pytest.raises(TypeError):
        layouts.axis_layouts[hs.tensor.TensorAxisLayout.HWC] = hs.tensor.TensorAxisLayout.HWC
    assert entry.fields["encoding"][ImageEncoding.RGB8] == (ImageEncoding.CUSTOM,)
    assert frames.field_values["encoding"] == (ImageEncoding.RGB8,)
    assert output.field_values["encoding"] == (ImageEncoding.CUSTOM,)
    assert hs.Output(hs.Tensor).preserves is None
    assert hs.Preserve("frames").axis_layouts is None


# The defaults report says how each constrained connection was settled.


def _connections(plan):
    report = hs.inspect_resolved_defaults(plan)
    return report, {(row.source, row.target): row for row in report.connections}


def test_defaults_report_shows_proved_connections_and_fact_origins():
    plan = hs.compile(_relay_graph(hs.tensor.TensorFact.DTYPE | hs.tensor.TensorFact.RANK))
    assert plan.ok, plan.json()
    report, rows = _connections(plan)

    # Key assertion: the viewer's requirement is proved, and the relay's dtype is attributed to
    # its input rather than to its own declaration.
    proved = rows[("relay.out", "viewer.in")]
    assert proved.status is hs.execution.ConnectionContractStatus.PROVED
    assert proved.stage is None
    facts = {(fact.port, fact.fact): fact for fact in report.output_facts}
    assert facts[("camera.out", "dtype")].value == "uint8"
    assert facts[("camera.out", "dtype")].origin is hs.execution.TensorContractValueOrigin.AUTHORED
    assert (
        facts[("relay.out", "dtype")].origin
        is hs.execution.TensorContractValueOrigin.PROPAGATED_FROM_INPUT
    )
    text = report.format()
    assert 'connection source="relay.out" target="viewer.in" contract=proved' in text
    assert 'fact port="relay.out" dtype=uint8 origin=propagated_from_input' in text


def test_defaults_report_lists_family_facts_by_form():
    host = hs.tensor.MemoryKind.HOST
    produced = [
        hs.tensor.TensorAlternative(memory_kind=host, dtype="uint8", rank=3),
        hs.tensor.TensorAlternative(memory_kind=host, dtypes=["uint8", "uint16"], rank=4),
    ]
    plan = hs.compile(_alternatives_graph(produced, produced))
    assert plan.ok, plan.json()
    report = hs.inspect_resolved_defaults(plan)

    # Key assertion: shared facts carry no form, and each form's own facts stay together, so a
    # rank-3 uint16 Tensor is never implied.
    facts = [(fact.form, fact.fact, fact.value) for fact in report.output_facts]
    assert all(fact.field_id is None for fact in report.output_facts)
    assert (None, "memory_kind", "host") in facts
    assert [fact for fact in facts if fact[0] is not None] == [
        (0, "dtype", "uint8"),
        (0, "rank", "3"),
        (1, "dtype", "uint8|uint16"),
        (1, "rank", "4"),
    ]
    assert 'fact port="camera.out" form=1 dtype=uint8|uint16 origin=authored' in report.format()


def test_defaults_report_shows_connections_awaiting_discover():
    plan = compile_model_pipeline()
    assert plan.ok, plan.json()
    _, rows = _connections(plan)

    # Key assertion: the connection waits for the runner's Discover binding of dtype and rank.
    row = rows[("runner.scores", "sink.scores")]
    assert row.status is hs.execution.ConnectionContractStatus.AWAITING_LIFECYCLE
    assert row.stage is hs.lifecycle.LifecycleStage.DISCOVER
    assert {"dtype", "rank"} <= set(row.facts)


def test_defaults_report_shows_relaxed_connections():
    plan = hs.compile(_image_graph(None, [ImageEncoding.RGB8]))
    assert plan.ok, plan.json()
    report, rows = _connections(plan)

    # Key assertion: the 5.1 warning is visible as a relaxed connection naming the field.
    row = rows[("camera.out", "viewer.in")]
    assert row.status is hs.execution.ConnectionContractStatus.RELAXED
    assert row.facts == ["encoding"]
    assert "contract=relaxed facts=encoding" in report.format()


# REQ: PY-OP-022
def test_preservation_conflict_names_the_output_input_facts_and_fix():
    # Key setup: the relay both declares uint8 and preserves its input's element type.
    class Relay(hs.Operator):
        frames = hs.Input(hs.payload.Tensor)
        out = hs.Output(
            hs.payload.Tensor,
            tensor_spec=hs.tensor.OutputSpec(memory_kind=_HOST, dtype="uint8"),
            preserves=hs.Preserve(frames, hs.tensor.TensorFact.DTYPE),
        )

        def compute(self, context):
            pass

    graph = hs.Graph("python-preservation-conflict", default_clock=hs.RealtimeClock)
    with pytest.raises(hs.HoloscanError) as raised:
        graph.op(Relay, "relay")

    # Key assertion: the error says which declaration to change and how.
    message = str(raised.value)
    assert "GRAPH_TENSOR_PRESERVATION_CONFLICT output=out input=frames facts=dtype" in message
    assert "graph.configure(...).produces_tensor()" in message
    assert "operator=relay" in message


# REQ: PY-OP-022
@pytest.mark.parametrize("payload", [hs.payload.uint32, Imu])
def test_tensor_preservation_rejects_non_tensor_inputs_at_declaration(payload):
    with pytest.raises(TypeError, match="preserves input requires a Tensor"):
        hs.Preserve(hs.Input(payload))


# REQ: PY-OP-022
def test_fields_only_preservation_rejects_unknown_fields_at_declaration():
    with pytest.raises(ValueError, match="preserves input has no constrainable field 'missing'"):
        hs.Preserve(hs.Input(Image), fields=["missing"])
    with pytest.raises(ValueError, match="this output has no constrainable field 'encoding'"):
        hs.Output(Imu, preserves=hs.Preserve("frames", fields=["encoding"]))


# REQ: PY-OP-022
def test_setup_preservation_names_unsupported_output_and_input():
    class Relay(hs.Operator):
        frames = hs.Input(hs.Tensor)
        count = hs.Output(hs.payload.uint32)

        def setup(self, spec):
            spec.output(self.count).preserves(spec.input(self.frames))

        def compute(self, context):
            pass

    with pytest.raises(
        hs.HoloscanError, match="preserves on output 'count' from input 'frames'"
    ) as raised:
        hs.Graph("invalid-setup-preserve").op(Relay, "relay")
    assert "GRAPH_OPERATOR_SETUP_RUNTIME_ERROR" in str(raised.value)


@pytest.mark.parametrize("emitted", [ImageEncoding.RGB8, ImageEncoding.BGR8])
@pytest.mark.parametrize("application_assertion", [False, True])

# REQ: PY-OP-020
# REQ: PY-OP-024
def test_application_narrowed_field_is_checked_on_every_emit(emitted, application_assertion):
    received = []

    class Camera(hs.Operator):
        rgb = hs.Param(False, recompile_required=True)
        out = hs.Output(
            Image,
            field_values={
                "encoding": [ImageEncoding.RGB8, ImageEncoding.BGR8]
                if application_assertion
                else hs.ParameterField("rgb", {False: ImageEncoding.RGB8, True: ImageEncoding.BGR8})
            },
        )

        def setup(self, spec):
            spec.output(self.out).produces_tensor(
                hs.tensor.OutputSpec(
                    storage="runtime_pool",
                    memory_kind=_HOST,
                    dtype="uint8",
                    rank=3,
                    transfer=hs.tensor.TensorTransferPolicy(
                        foreign_emit_policy=hs.tensor.InterfaceTensorEmitPolicy.COPY_IF_NEEDED
                    ),
                ),
                hs.tensor.byte_span(12),
                field="data",
            )

        def contract(self):
            return hs.Contract().trigger(hs.OnClock(period=hs.time.ms(1))).complete_after(2)

        def compute(self, context):
            self.out.emit(
                Image(
                    height=2,
                    width=2,
                    encoding=emitted,
                    data=hs.Tensor.as_tensor(np.zeros((2, 2, 3), dtype=np.uint8)),
                )
            )

    class Viewer(hs.Operator):
        inp = hs.Input(
            Image,
            tensor_spec=hs.tensor.InputSpec(dtype="uint8", rank=3),
            field_values={"encoding": ImageEncoding.RGB8},
        )

        def compute(self, context):
            received.append(self.inp.receive_data().encoding)

    graph = hs.Graph("application-field-promise", default_clock=hs.RealtimeClock)
    source = graph.op(Camera, "camera")
    sink = graph.op(Viewer, "viewer")
    if application_assertion:
        graph.configure(source.out).produces_field("encoding", ImageEncoding.RGB8)
    graph.add_flow(source.out, sink.inp)
    plan = hs.compile(
        graph,
        hs.CompileOptions(
            missing_tensor_evidence=hs.MissingEvidencePolicy.REJECT,
            missing_field_evidence=hs.MissingEvidencePolicy.REJECT,
        ),
    )
    assert plan.ok, plan.json()
    result = hs.run(plan)
    if emitted == ImageEncoding.RGB8:
        assert received == [ImageEncoding.RGB8, ImageEncoding.RGB8]
    else:
        assert result.termination == hs.RunTermination.FAILED
        assert received == []
        assert any(
            row.detail
            and (
                "encoding" in row.detail.error.message
                or any(item.field == "encoding" for item in row.detail.mismatches)
            )
            for row in result.diagnostics
        )


@pytest.mark.parametrize("setup_form", [False, True])
@pytest.mark.parametrize("wide,accepted", [(False, True), (True, False)])
@pytest.mark.parametrize("boolean", [True, False])
# REQ: PY-OP-020
# REQ: PY-OP-024
def test_parameter_field_resolves_before_connection_proof(setup_form, wide, accepted, boolean):
    values = {
        False if boolean else 0: [ImageEncoding.RGB8],
        True if boolean else 1: [ImageEncoding.RGBA8],
    }
    selecting = hs.ParameterField("wide", values)
    values[False].append(ImageEncoding.BGR8)

    class Camera(hs.Operator):
        wide = hs.Param(
            False if boolean else 0, recompile_required=True, allowed=None if boolean else [0, 1]
        )
        out = hs.Output(Image, field_values=None if setup_form else {"encoding": selecting})

        def setup(self, spec):
            port = spec.output(self.out)
            if setup_form:
                port.produces_field("encoding", selecting)

        def compute(self, context):
            pass

    class Viewer(hs.Operator):
        inp = hs.Input(Image, field_values={"encoding": ImageEncoding.RGB8})

        def compute(self, context):
            pass

    graph = hs.Graph("parameter-field", default_clock=hs.RealtimeClock)
    source = graph.op(Camera, "camera", wide=wide if boolean else int(wide))
    sink = graph.op(Viewer, "viewer")
    graph.add_flow(source.out, sink.inp)
    plan = hs.compile(
        graph,
        hs.CompileOptions(
            missing_tensor_evidence=hs.MissingEvidencePolicy.REJECT,
            missing_field_evidence=hs.MissingEvidencePolicy.REJECT,
        ),
    )
    assert plan.ok == accepted, plan.json()
    if accepted:
        report = hs.inspect_resolved_defaults(plan)
        row = next(row for row in report.output_facts if row.fact == "encoding")
        assert row.value == "RGB8"
        assert row.origin == hs.execution.TensorContractValueOrigin.DERIVED_FROM_PARAMETER
    else:
        mismatch = next(row for row in plan.errors if row.token == "PORT_CONTRACT_FIELD_MISMATCH")
        assert "Parameter wide" in mismatch.detail.error.message


# REQ: PY-OP-020
# REQ: PY-OP-024
def test_parameter_field_requires_a_complete_domain_and_output_direction():
    with pytest.raises(TypeError, match="output promise"):
        hs.Input(
            Image, field_values={"encoding": hs.ParameterField("wide", {False: ImageEncoding.RGB8})}
        )

    class Camera(hs.Operator):
        wide = hs.Param(False)
        out = hs.Output(
            Image, field_values={"encoding": hs.ParameterField("wide", {False: ImageEncoding.RGB8})}
        )

        def compute(self, context):
            pass

    # Key assertion: this mapping lacks the true case, not the field or Parameter identity.
    with pytest.raises(hs.HoloscanError, match="GRAPH_FIELD_MAPPING_INVALID") as raised:
        hs.Graph("incomplete-field-mapping").op(Camera, "camera")
    message = str(raised.value)
    assert "port=out field=encoding parameter=wide" in message
    assert "missing cases: true" in message
    assert "operator=camera" in message


# REQ: PY-OP-020
# REQ: PY-OP-024
def test_unknown_parameter_field_name_lists_declared_parameters():
    # Key setup: catch the value error inside setup, before the callback wrapper adds context.
    class Camera(hs.Operator):
        wide = hs.Param(False, recompile_required=True)
        out = hs.Output(Image)

        def setup(self, spec):
            with pytest.raises(ValueError, match="named 'missing'; declared Parameters: wide"):
                spec.output(self.out).produces_field(
                    "encoding",
                    hs.ParameterField(
                        "missing",
                        {
                            False: ImageEncoding.RGB8,
                            True: ImageEncoding.RGBA8,
                        },
                    ),
                )

        def compute(self, context):
            pass

    # Key assertion: the value error is catchable and no malformed field was authored.
    assert hs.Graph("unknown-selecting-parameter").op(Camera, "camera") is not None


# REQ: PY-OP-021
# REQ: PY-OP-023
@pytest.mark.parametrize("setup_form", [False, True])
@pytest.mark.parametrize("default_first", [False, True])
def test_all_fields_default_keeps_explicit_maps_and_promises(setup_form, default_first):
    # Key setup: explicit maps and own promises override a whole-schema default in either order.
    class Camera(hs.Operator):
        out = hs.Output(
            Image,
            field_values={
                "encoding": ImageEncoding.RGB8,
                "color_space": hs.schema.image.ColorSpace.REC709,
            },
        )

        def compute(self, context):
            pass

    class Relay(hs.Operator):
        inp = hs.Input(Image)
        all_fields = hs.Preserve(inp, fields=hs.ALL_FIELDS)
        mapped = hs.Preserve(inp, fields={"encoding": {ImageEncoding.RGB8: ImageEncoding.RGBA8}})
        out = hs.Output(
            Image,
            preserves=None
            if setup_form
            else ((all_fields, mapped) if default_first else (mapped, all_fields)),
            field_values={"color_space": hs.schema.image.ColorSpace.SRGB},
        )

        def setup(self, spec):
            source = spec.input(self.inp)
            output = spec.output(self.out)
            if setup_form:
                if default_first:
                    output.preserves_fields(source)
                output.preserves_field(
                    source, "encoding", {ImageEncoding.RGB8: ImageEncoding.RGBA8}
                )
                if not default_first:
                    output.preserves_fields(source)

        def compute(self, context):
            pass

    class Viewer(hs.Operator):
        inp = hs.Input(
            Image,
            field_values={
                "encoding": ImageEncoding.RGBA8,
                "color_space": hs.schema.image.ColorSpace.SRGB,
            },
        )

        def compute(self, context):
            pass

    graph = hs.Graph("all-fields-default", default_clock=hs.RealtimeClock)
    camera = graph.op(Camera, "camera")
    relay = graph.op(Relay, "relay")
    viewer = graph.op(Viewer, "viewer")
    graph.add_flow(camera.out, relay.inp)
    graph.add_flow(relay.out, viewer.inp)
    plan = hs.compile(
        graph,
        hs.CompileOptions(
            missing_tensor_evidence=hs.MissingEvidencePolicy.REJECT,
            missing_field_evidence=hs.MissingEvidencePolicy.REJECT,
        ),
    )
    # Key assertion: the singleton stays distinct from empty fields and both spellings prove.
    assert Relay.all_fields.fields is hs.ALL_FIELDS
    assert plan.ok, plan.json()
    assert not any(row.token == "PORT_CONTRACT_RELAXED" for row in plan.warnings)


# REQ: PY-OP-021
# REQ: PY-OP-023
def test_all_fields_rejects_unsupported_payloads():
    # Key setup and assertion: ALL_FIELDS means a schema default, not empty Tensor preservation.
    with pytest.raises(TypeError, match="descriptor schema payload"):
        hs.Preserve(hs.Input("tensor", hs.payload.Tensor), fields=hs.ALL_FIELDS)
    with pytest.raises(ValueError, match="at least one"):
        hs.Preserve("input", fields=[])


# REQ: PY-OP-021
# REQ: PY-OP-023
@pytest.mark.parametrize("contradictory", [False, True])
def test_default_preserved_fields_are_checked_on_every_emit(contradictory):
    # Key setup: camera[RGB8] -> relay[all fields] -> viewer[RGB8], with real Image delivery.
    received = []

    class Camera(hs.Operator):
        out = hs.Output(Image, field_values={"encoding": ImageEncoding.RGB8})

        def setup(self, spec):
            spec.output(self.out).produces_tensor(
                hs.tensor.OutputSpec(
                    storage="runtime_pool",
                    memory_kind=_HOST,
                    dtype="uint8",
                    rank=3,
                    transfer=hs.tensor.TensorTransferPolicy(
                        foreign_emit_policy=hs.tensor.InterfaceTensorEmitPolicy.COPY_IF_NEEDED
                    ),
                ),
                hs.tensor.byte_span(12),
                field="data",
            )

        def contract(self):
            return hs.Contract().trigger(hs.OnClock(period=hs.time.ms(1))).complete_after(2)

        def compute(self, context):
            self.out.emit(
                Image(
                    height=2,
                    width=2,
                    encoding=ImageEncoding.RGB8,
                    data=hs.Tensor.as_tensor(np.zeros((2, 2, 3), dtype=np.uint8)),
                )
            )

    class Relay(hs.Operator):
        inp = hs.Input(Image)
        out = hs.Output(Image, preserves=(hs.Preserve(inp), hs.Preserve(inp, fields=hs.ALL_FIELDS)))

        def compute(self, context):
            image = self.inp.receive_data()
            if contradictory:
                image = Image(
                    height=image.height,
                    width=image.width,
                    encoding=ImageEncoding.BGR8,
                    data=image.data,
                )
            self.out.emit(image)

    class Viewer(hs.Operator):
        inp = hs.Input(Image, field_values={"encoding": ImageEncoding.RGB8})

        def compute(self, context):
            received.append(self.inp.receive_data().encoding)

    graph = hs.Graph("default-field-delivery", default_clock=hs.RealtimeClock)
    source = graph.op(Camera, "camera")
    relay = graph.op(Relay, "relay")
    viewer = graph.op(Viewer, "viewer")
    graph.add_flow(source.out, relay.inp)
    graph.add_flow(relay.out, viewer.inp)
    plan = hs.compile(
        graph,
        hs.CompileOptions(
            missing_tensor_evidence=hs.MissingEvidencePolicy.REJECT,
            missing_field_evidence=hs.MissingEvidencePolicy.REJECT,
        ),
    )
    assert plan.ok, plan.json()
    result = hs.run(plan)
    # Key assertion: effective inherited promises reject a bad relay emit before delivery.
    if contradictory:
        assert result.termination == hs.RunTermination.FAILED
        assert received == []
    else:
        assert received == [ImageEncoding.RGB8, ImageEncoding.RGB8]


# REQ: PY-OP-021
# REQ: PY-OP-023
def test_default_field_preservation_errors_name_ports_and_the_required_scope():
    # Key setup: retain setup port handles to check expired scope and a foreign operator's input.
    saved = {}

    class Owner(hs.Operator):
        inp = hs.Input("original", Image)
        out = hs.Output("forwarded", Image)

        def setup(self, spec):
            saved["input"] = spec.input(self.inp)
            saved["output"] = spec.output(self.out)

        def compute(self, context):
            pass

    class Foreign(hs.Operator):
        out = hs.Output("foreign_output", Image)

        def setup(self, spec):
            output = spec.output(self.out)
            with pytest.raises(hs.HoloscanError) as error:
                output.preserves_fields(saved["input"])
            message = str(error.value)
            assert "GRAPH_FIELD_PRESERVATION_INVALID" in message
            assert "output=foreign_output input=original" in message
            assert "both ports must belong to the same Operator" in message

        def compute(self, context):
            pass

    graph = hs.Graph("invalid-field-preservation-scope")
    graph.op(Owner, "owner")
    # Key assertion: the expired setup error is distinct from the foreign-owner error.
    with pytest.raises(hs.HoloscanError) as error:
        saved["output"].preserves_fields(saved["input"])
    message = str(error.value)
    assert "GRAPH_FIELD_PRESERVATION_INVALID" in message
    assert "output=forwarded input=original" in message
    assert "call preserves_fields() during setup()" in message
    graph.op(Foreign, "foreign")
