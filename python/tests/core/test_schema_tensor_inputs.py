# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Schema Tensor input requirements use the same Core proof as C++ selectors."""

import pytest
import stereo_payload

import holoscan as hs
from holoscan.schema.image import Image
from holoscan.schema.imu import Imu

_HOST = hs.tensor.MemoryKind.HOST


# REQ: PY-OP-020
# REQ: PY-OP-024
@pytest.mark.parametrize("class_attribute", [False, True])
@pytest.mark.parametrize(
    "producer_dtype,consumer_dtype,expected",
    [
        ("uint8", "uint8", "proved"),
        (None, "uint8", "unresolved"),
        ("uint16", "uint8", "conflict"),
    ],
)
def test_schema_input_tensor_requirements_match_cpp(
    class_attribute, producer_dtype, consumer_dtype, expected
):
    class Camera(hs.Operator):
        out = hs.Output("out", Image)

        def setup(self, spec):
            spec.output(self.out).produces_tensor(
                hs.tensor.OutputSpec(
                    storage="runtime_pool", memory_kind=_HOST, dtype=producer_dtype, rank=3
                ),
                hs.tensor.byte_span(24),
                field="data",
            )

        def compute(self, context):
            pass

    requirement = hs.tensor.InputSpec(dtype=consumer_dtype, rank=3)

    class Viewer(hs.Operator):
        inp = hs.Input("inp", Image, tensor_spec=requirement if class_attribute else None)

        def setup(self, spec):
            port = spec.input(self.inp)
            if not class_attribute:
                port.expects_tensor(requirement, field="data")

        def compute(self, context):
            pass

    graph = hs.Graph("image-input-tensor-requirement", default_clock=hs.RealtimeClock)
    camera = graph.op(Camera, "camera")
    viewer = graph.op(Viewer, "viewer")
    composition_error = None
    try:
        graph.add_flow(camera.out, viewer.inp)
    except hs.HoloscanError as error:
        composition_error = str(error)
    if composition_error is not None:
        assert expected == "conflict"
        assert "dtype" in composition_error
        return
    plan = hs.compile(
        graph,
        hs.CompileOptions(
            missing_tensor_evidence=hs.MissingEvidencePolicy.REJECT,
            missing_field_evidence=hs.MissingEvidencePolicy.REJECT,
        ),
    )
    assert plan.ok == (expected == "proved"), plan.json()
    if expected == "unresolved":
        assert any(row.token == "PORT_CONTRACT_UNRESOLVED" for row in plan.errors)
    elif expected == "conflict":
        assert any(row.token == "PHYSICAL_TENSOR_LAYOUT_MISMATCH" for row in plan.errors)
    else:
        assert not any(row.token == "PORT_CONTRACT_RELAXED" for row in plan.warnings)


# REQ: PY-OP-020
# REQ: PY-OP-024
def test_schema_input_tensor_field_names_are_validated():
    with pytest.raises(TypeError, match="Tensor fields:"):
        hs.Input("imu", Imu, tensor_spec=hs.tensor.InputSpec(rank=3))

    class Viewer(hs.Operator):
        inp = hs.Input("inp", Image)

        def setup(self, spec):
            spec.input(self.inp).expects_tensor(hs.tensor.InputSpec(rank=3), field="missing")

        def compute(self, context):
            pass

    with pytest.raises(
        hs.HoloscanError, match="unknown Tensor field 'missing'; Tensor fields: data"
    ):
        hs.Graph("unknown-tensor-field").op(Viewer, "viewer")


# REQ: PY-OP-020
# REQ: PY-OP-024
@pytest.mark.parametrize("wrong_field", [None, "left", "right"])
def test_schema_input_tensor_requirements_select_multiple_fields(wrong_field):
    # Key setup: stereo fields have independent dtypes on one payload.
    #
    #   camera[left:uint8, right:uint16] -> viewer[left:uint8, right:uint16]
    requirement = hs.tensor.InputSpec(dtype="uint8", rank=2)
    with pytest.raises(TypeError, match="Tensor fields: left right"):
        hs.Input("inp", stereo_payload.StereoPayload, tensor_spec=requirement)

    class Camera(hs.Operator):
        out = hs.Output("out", stereo_payload.StereoPayload)

        def setup(self, spec):
            port = spec.output(self.out)
            for field, dtype in [("left", "uint8"), ("right", "uint16")]:
                port.produces_tensor(
                    hs.tensor.OutputSpec(
                        storage="runtime_pool",
                        memory_kind=_HOST,
                        dtype=("float32" if wrong_field == field else dtype),
                        rank=2,
                    ),
                    hs.tensor.byte_span(16),
                    field=field,
                )

        def compute(self, context):
            pass

    class Viewer(hs.Operator):
        inp = hs.Input("inp", stereo_payload.StereoPayload)

        def setup(self, spec):
            port = spec.input(self.inp)
            port.expects_tensor(requirement, field="left")
            port.expects_tensor(hs.tensor.InputSpec(dtype="uint16", rank=2), field="right")

        def compute(self, context):
            pass

    graph = hs.Graph("stereo-input-tensor-fields", default_clock=hs.RealtimeClock)
    camera = graph.op(Camera, "camera")
    viewer = graph.op(Viewer, "viewer")
    if wrong_field is not None:
        field_id = 1 if wrong_field == "left" else 2
        with pytest.raises(hs.HoloscanError) as error:
            graph.add_flow(camera.out, viewer.inp)
        # Key assertion: each conflicting field is rejected as early as composition.
        message = str(error.value)
        assert "GRAPH_TENSOR_FIELD_LAYOUT_EDGE_CONFLICT" in message
        assert f"field[{field_id}].tensor[{field_id - 1}].dtype" in message
        return
    graph.add_flow(camera.out, viewer.inp)
    plan = hs.compile(
        graph,
        hs.CompileOptions(
            missing_tensor_evidence=hs.MissingEvidencePolicy.REJECT,
            missing_field_evidence=hs.MissingEvidencePolicy.REJECT,
        ),
    )
    # Key assertion: either field can independently refute the connection.
    assert plan.ok, plan.json()
    assert "PORT_CONTRACT_RELAXED" not in plan.json()


# REQ: PY-OP-020
# REQ: PY-OP-024
def test_unknown_tensor_field_is_a_value_error_in_setup():
    # Key setup: the argument is a string, but its value is not an Image Tensor field.
    class Viewer(hs.Operator):
        inp = hs.Input("inp", Image)

        def setup(self, spec):
            with pytest.raises(
                ValueError, match="unknown Tensor field 'missing'; Tensor fields: data"
            ):
                spec.input(self.inp).expects_tensor(hs.tensor.InputSpec(rank=3), field="missing")

        def compute(self, context):
            pass

    # Key assertion: callers can handle the precise exception before callback wrapping.
    assert hs.Graph("unknown-tensor-field-value").op(Viewer, "viewer") is not None


# REQ: PY-OP-021
# REQ: PY-OP-023
@pytest.mark.parametrize("setup_form", [False, True])
def test_all_fields_accepts_descriptor_schema_without_enum_fields(setup_form):
    # Key setup: StereoPayload has two Tensor fields and no constrainable enum fields.
    class Relay(hs.Operator):
        inp = hs.Input("inp", stereo_payload.StereoPayload)
        out = hs.Output(
            "out",
            stereo_payload.StereoPayload,
            preserves=None if setup_form else hs.Preserve(inp, fields=hs.ALL_FIELDS),
        )

        def setup(self, spec):
            source = spec.input(self.inp)
            output = spec.output(self.out)
            if setup_form:
                output.preserves_fields(source)

        def compute(self, context):
            pass

    # Key assertion: whole-schema defaults remain valid when their current expansion is empty.
    graph = hs.Graph("empty-enum-field-default")
    graph.op(Relay, "relay")
    if not setup_form:
        assert Relay.out.preserves[0].fields is hs.ALL_FIELDS
