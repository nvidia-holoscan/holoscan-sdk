# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Positive ty checks for the installed public surface."""

from collections.abc import Mapping
from datetime import timedelta
from typing import Any, Never, assert_type

import numpy as np

import holoscan as hs
from holoscan import channel, clocks, payload, sensor_io, topics
from holoscan.schema import Header, Image, Imu, Time
from holoscan.schema.geometry import Matrix3f
from holoscan.schema.image import ColorSpace, ImageEncoding, ImagePlaneLayout
from holoscan.schema.imu import ImuFlags

# REQ: PY-API-018
graph = hs.Graph("typing-public-surface")
assert_type(graph, hs.Graph)
assert_type(graph.default_clock(), clocks.ClockKey)

options = topics.TopicOptions(endpoint_name="frames")
assert_type(options, topics.TopicOptions)
assert_type(payload.uint32, payload.PayloadType)
assert_type(payload.schema.Time(), Never)

cuda_options = hs.execution.CudaExecutionCompileOptions(
    compute_stream_policy=hs.execution.CudaComputeStreamPolicy.SHARED_PROCESS_DEVICE
)
compile_options = hs.CompileOptions(cuda_execution=cuda_options)
support_binding = hs.execution.DeploymentBinding()
assert_type(
    support_binding.bind_support_thread_affinity(
        hs.execution.SupportThreadRole.CONTROLLER,
        hs.execution.CPUAffinity([0]),
    ),
    hs.execution.DeploymentBinding,
)
assert_type(
    compile_options.cuda_execution.compute_stream_policy,
    hs.execution.CudaComputeStreamPolicy,
)

plan = hs.compile(graph, compile_options)
assert_type(plan.cuda_compute_stream_policy, hs.execution.CudaComputeStreamPolicy)
for partition in plan.partitions:
    assert_type(partition, hs.execution.ExecutionPartition)
assert_type(list(plan.partitions), list[hs.execution.ExecutionPartition])

contract = hs.Contract().trigger(hs.OnClock(period=timedelta(milliseconds=1)))
assert_type(contract, hs.Contract)
assert_type(hs.LatestWithin(max_age=hs.time.ms(5)).max_age, hs.time.Duration)

header = Header(stamp=Time(time_ns=7), frame_id="camera")
assert_type(header, Header)
assert_type(header.stamp, Time | None)
assert_type(Matrix3f().m, tuple[float, ...])

image = Image(
    header=header,
    height=2,
    width=3,
    encoding=ImageEncoding.MONO8,
    color_space=ColorSpace.UNSPECIFIED,
    plane_layouts=[ImagePlaneLayout()],
)
assert_type(image, Image)
assert_type(image.header, Header | None)
assert_type(image.plane_layouts, list[ImagePlaneLayout])

imu = Imu(flags=ImuFlags.ORIENTATION_VALID, orientation_covariance=Matrix3f())
assert_type(imu, Imu)
assert_type(imu.flags, ImuFlags)
assert_type(imu.orientation_covariance, Matrix3f | None)


def tensor_projection_surface(output: hs.Port, input_: hs.Port, spec_port: hs.OperatorPort) -> None:
    """Type-check descriptor Tensor-field projection authoring."""
    projection = output.project("data")
    assert_type(projection, hs.tensor.TensorProjection)
    assert_type(projection.source, hs.Port)
    assert_type(graph.add_flow(projection, input_), hs.Flow)
    assert_type(spec_port.accepts_projected_tensor(), hs.OperatorPort)


# REQ: PY-API-021
def callback_surface(
    ctx: hs.ExecutionContext,
    port: hs.OperatorPort,
    sample: hs.Sample[int],
    selected: hs.SelectedSample[int],
    batch: hs.SelectedBatch[int],
) -> None:
    """Type-check callback context, selection, and publication value objects."""
    point = hs.time.TimePoint(1_000, 1)
    options = hs.EmitOptions(capture_time=point, frame_id=2, trace_id=3)
    selection = hs.InputSelection(
        state=hs.InputState.SELECTED,
        reason=hs.SelectionReason.NONE,
    )
    clock = hs.OnClock(period=hs.time.ms(1), start_at=point)

    assert_type(ctx.activation_time, hs.time.TimePoint)
    assert_type(ctx.tag_time, hs.time.TagTime)
    assert_type(ctx.activation, hs.ActivationStatus)
    assert_type(selection, hs.InputSelection)
    assert_type(clock.start_at, hs.time.TimePoint | None)
    assert_type(selected.data, int)
    assert_type(selected.metadata, hs.SampleMetadata)
    assert_type(selected.is_stale, bool)
    assert_type(port.selected_sample(), hs.SelectedSample[object])
    assert_type(batch[0], hs.Sample[int])
    assert_type(batch[1::2], list[hs.Sample[int]])
    port.emit(sample.data, options=options)
    port.forward(sample, options=options)


channel_options = channel.ChannelOptions(enable_event_wake=True)
assert_type(channel_options, channel.ChannelOptions)


def check_channel_types(subscriber: channel.Subscriber) -> None:
    assert_type(subscriber.try_receive(), hs.Sample[Any] | None)
    assert_type(subscriber.receive(1.0), hs.Sample[Any])
    assert_type(subscriber.readiness(), channel.ReadinessHandle)


async def check_channel_aio_types(
    subscriber: channel.Subscriber, publisher: channel.Publisher
) -> None:
    assert_type(await channel.aio.Subscriber(subscriber).receive(), hs.Sample[Any])
    assert_type(await channel.aio.Publisher(publisher).emit(1, timeout=1.0), int)


# REQ: PY-API-041
async def check_session_async_types(session: hs.RunSession) -> None:
    # REQ: PY-API-043
    assert_type(session.is_joined, bool)
    assert_type(await session.wait_async(), bool)
    assert_type(await session.wait_async(timeout=0.25), bool)
    async with session as owned:
        assert_type(owned, hs.RunSession)
        assert_type(owned.termination, hs.RunTermination)


def check_sensor_io_types(sample: hs.Sample[int]) -> None:
    tracker = sensor_io.SequenceTracker()
    assert_type(tracker.observe(1), sensor_io.SequenceObservation)
    accumulator = sensor_io.ProvenanceAccumulator()
    accumulator.observe(sample.metadata)
    assert_type(
        accumulator.emit_options(sensor_io.CaptureTimePolicy.EARLIEST),
        hs.EmitOptions,
    )


def borrowed_schema_forwarding(output: hs.OperatorPort, selected: hs.SelectedSample[Imu]) -> None:
    """Type-check borrowed ordinary-schema forwarding and metadata overrides."""
    output.forward(selected)
    output.forward(selected, options=hs.EmitOptions(frame_id=42))


# REQ: OPERATOR-076
assert_type(
    hs.tensor.OutputSpec.bounded_shape(
        (2, 3), dtype=np.dtype(np.float32), memory_kind=hs.tensor.MemoryKind.HOST
    ),
    hs.tensor.OutputSpec,
)


# REQ: PY-OP-022
def preservation_constructor_surface() -> None:
    """Both Output overloads accept the native list and tuple preservation forms."""
    preserve = hs.Preserve("frames", hs.tensor.TensorFact.DTYPE)
    assert_type(hs.Output("scores", hs.Tensor, preserves=preserve), hs.Output)
    assert_type(hs.Output(hs.Tensor, preserves=preserve), hs.Output)
    assert_type(hs.Output("scores", hs.Tensor, preserves=[preserve]), hs.Output)
    assert_type(hs.Output(hs.Tensor, preserves=[preserve]), hs.Output)
    assert_type(hs.Output("scores", hs.Tensor, preserves=(preserve,)), hs.Output)
    assert_type(hs.Output(hs.Tensor, preserves=(preserve,)), hs.Output)


# REQ: PY-OP-022
def immutable_port_facet_surface(port: hs.OperatorPort) -> None:
    """Iterable facets, keyword-only maps, snapshots and mutable dtype conversion are typed."""
    frames = hs.Input(Image, field_values={"encoding": iter([ImageEncoding.RGB8])})
    preserve = hs.Preserve(frames, fields=(name for name in ["encoding"]))
    output = hs.Output(Image, preserves=(entry for entry in [preserve]))
    assert_type(output.preserves, tuple[hs.Preserve, ...] | None)
    assert_type(frames.field_values, Mapping[str, object] | None)
    assert_type(output.field_values, Mapping[str, object] | None)
    assert_type(preserve.fields, Mapping[str, object] | hs.FieldSelection)
    all_fields = hs.Preserve(frames, fields=hs.ALL_FIELDS)
    assert_type(all_fields.fields, Mapping[str, object] | hs.FieldSelection)
    assert_type(hs.ALL_FIELDS, hs.FieldSelection)
    assert_type(
        preserve.axis_layouts,
        Mapping[hs.tensor.TensorAxisLayout, hs.tensor.TensorAxisLayout] | None,
    )
    port.preserves(
        port, axis_layouts={hs.tensor.TensorAxisLayout.HWC: hs.tensor.TensorAxisLayout.CHW}
    )
    spec = hs.tensor.OutputSpec(ranks=[3, 4], dtypes=["uint8", "uint16"])
    assert_type(spec.ranks, tuple[int, ...])
    assert_type(spec.dtypes, tuple[hs.tensor.DLDataType, ...])
    representation = hs.tensor.TensorRepresentation()
    representation.dtype = "uint8"
    representation.dtype = None


def external_readiness_selection(op: hs.Operator) -> hs.SourceSelector:
    return hs.select_source(op, "ready", source_type=hs.ReadableSource)


# REQ: PY-API-040
def native_resource_factory_surface(spec: hs.OperatorSpec, resource_type: type[object]) -> None:
    """Type-check explicit native recipe selection and preserved manual declaration."""
    factory = hs.ResourceFactory(resource_type=resource_type)
    slot = hs.ResourceSlot("device", resource_type=resource_type)
    assert_type(factory, hs.ResourceFactory)
    assert_type(spec.resource(slot, supply=hs.BindingSupply.OPERATOR, factory=factory), None)
    assert_type(spec.resource(slot), None)


# REQ: PY-API-047
def native_notification_sender_surface(
    context: hs.lifecycle.LifecycleContext, source: hs.NotificationSource
) -> None:
    """Type-check the lifecycle-acquired Core capability and counted post result."""
    sender = context.notification_sender(source)
    assert_type(sender, hs.NotificationSender)
    assert_type(sender.post(), None)


class _ResourceOwner:
    """Type-only stand-in for a provider's registered native class."""


# REQ: PY-API-049
def resource_types(
    context: hs.lifecycle.LifecycleContext,
    operator: hs.Operator,
    spec: hs.OperatorSpec,
    bindings: hs.RunBindings,
    slot: hs.ResourceSlot[_ResourceOwner],
    selected: hs.ResourceSelector[_ResourceOwner],
    owner: _ResourceOwner,
) -> None:
    assert_type(context.resource(slot), _ResourceOwner | None)
    assert_type(
        hs.select_resource(operator, "resource", resource_type=_ResourceOwner),
        hs.ResourceSelector[_ResourceOwner],
    )
    assert_type(
        hs.ResourceSlot("resource", resource_type=_ResourceOwner), hs.ResourceSlot[_ResourceOwner]
    )
    spec.resource(slot)
    hs.bind_resource(bindings, selected, owner)
    hs.readiness.bind_resource_fd(bindings, selected, owner)


class _DerivedResourceOwner(_ResourceOwner):
    """A normal subtype value may be passed to a selector of the declared base type."""


# REQ: PY-API-049
def subtype_resource_owner(
    bindings: hs.RunBindings,
    selected: hs.ResourceSelector[_ResourceOwner],
    owner: _DerivedResourceOwner,
) -> None:
    hs.bind_resource(bindings, selected, owner)
    hs.readiness.bind_resource_fd(bindings, selected, owner)
