# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Channel capture metadata, polling, and interrupted loan ownership contracts."""

import gc
import json
import threading

import control_payload
import holoscan_test_support
import pytest
from channel_test_utils import tensor_u8_boundary, unique_channel

import holoscan as hs


def capture_pipeline(payload, *, tensor=False, monitored=False, memory_kind="host", observed=None):
    """Compile a relay whose received sample retains its external capture identity.

    Representative:
        test_captured_scalar_and_schema_preserve_metadata_and_recover_from_invalid_clock.
    """
    # Key setup: import[capture-in] --> relay[Python] --> export[capture-out].
    kind = {
        "host": hs.tensor.MemoryKind.HOST,
        "cuda_device": hs.tensor.MemoryKind.CUDA_DEVICE,
    }[memory_kind]

    class Relay(hs.Operator):
        inp = hs.Input("in", payload)
        out = hs.Output("out", payload)

        def setup(self, spec):
            inp = spec.input(self.inp)
            out = spec.output(self.out)
            if tensor:
                bounds = hs.tensor.TensorBounds(max_shape=(2, 4))
                inp.expects_tensor(
                    hs.tensor.InputSpec(memory_kind=kind, dtype="uint8", rank=2, bounds=bounds)
                )
                out.produces_tensor(
                    hs.tensor.OutputSpec(
                        storage="pass_through",
                        memory_kind=kind,
                        dtype="uint8",
                        rank=2,
                        bounds=bounds,
                    )
                )

        def contract(self):
            return hs.Contract().trigger(hs.OnEach(self.inp))

        def compute(self, context):
            sample = self.inp.receive()
            if observed is not None:
                observed.append(sample.metadata.sequence)
            self.out.forward(sample)

    prefix = unique_channel("capture-contract")
    graph = hs.Graph(prefix)
    clock = graph.add_clock(hs.RealtimeClock, "capture-clock")
    age_clock = graph.add_clock(hs.RealtimeClock, "health-age-clock") if monitored else clock
    graph.set_default_clock(age_clock)
    kwargs = {"tensor": tensor_u8_boundary(memory_kind=kind)} if tensor else {}
    if monitored:
        kwargs["clock_health"] = hs.topics.ClockHealthOptions(
            capability=hs.topics.ClockHealthCapability.STATUS_REPORTS,
            requirement=hs.topics.ClockHealthRequirement.FRESH_HEALTHY_REPORT,
            max_report_age=hs.time.ms(60_000),
        )
    imported = graph.import_topic(
        f"holomq://{prefix}-in", payload, endpoint_name="capture-in", capture_time=clock, **kwargs
    )
    exported = graph.export_topic(
        f"holomq://{prefix}-out",
        payload,
        endpoint_name="capture-out",
        capture_time=clock,
        **({"tensor": tensor_u8_boundary(memory_kind=kind)} if tensor else {}),
    )
    relay = graph.op(Relay, "relay")
    graph.add_flow(imported.output, relay["in"], queue_depth=2)
    graph.add_flow(relay.out, exported.input, queue_depth=2)
    options = hs.CompileOptions()
    if tensor and memory_kind == "cuda_device":
        options.deployment.bind_imported_topic_device(
            endpoint_name="capture-in", device=hs.execution.DeviceId(0)
        )
        options.deployment.bind_tensor_output_device(
            operator_path="relay", output_port="out", device=hs.execution.DeviceId(0)
        )
    plan = hs.compile(graph, options)
    assert plan.ok, plan.json()
    return plan


def start_pending_cuda_readback(
    cp, subscriber, result, consumer, finished, *, poll=False, retained=None
):
    """Queue a consumer copy without waiting for producer completion.

    Representative: test_captured_cuda_loan_orders_pending_producer_before_consumer.
    """
    queued = threading.Event()
    errors = []
    metadata = []

    def receive_and_copy():
        try:
            sample = subscriber.try_receive() if poll else subscriber.receive(2.0)
            if sample is None:
                raise RuntimeError("accepted CUDA sample was absent from the polling receiver")
            if retained is not None:
                retained.append(sample)
            fields = sample.metadata
            metadata.append(
                (
                    fields.capture_timestamp_ns,
                    fields.source_clock_id,
                    fields.frame_id,
                    fields.flags,
                    fields.publish_timestamp_ns,
                )
            )

            class StreamExport:
                # Request the actual consumer stream through the Python DLPack protocol.
                # CUDA array-interface consumers may synchronize the producer on the host.
                def __dlpack_device__(self):
                    return sample.data.__dlpack_device__()

                def __dlpack__(self, *, stream, **kwargs):
                    return sample.data.__dlpack__(stream=stream, max_version=(1, 0))

            with consumer:
                view = cp.from_dlpack(StreamExport())
                cp.cuda.runtime.memcpyAsync(
                    result.data.ptr,
                    view.data.ptr,
                    result.nbytes,
                    cp.cuda.runtime.memcpyDeviceToDevice,
                    consumer.ptr,
                )
                finished.record()
        except BaseException as error:
            errors.append(repr(error))
        finally:
            queued.set()

    worker = threading.Thread(target=receive_and_copy)
    worker.start()
    return worker, queued, errors, metadata


# REQ: PY-CHANNEL-009
# REQ: CHAN-080
# REQ: PY-CHANNEL-010
def test_clock_health_validation_preserves_the_next_captured_publication():
    """Reject invalid reports without sequence loss and suppress unhealthy ingress."""
    # Key setup: an ordered unhealthy report precedes data on a monitored capture relay.
    #
    #   import[capture-in] --> relay[Python] --> export[capture-out]
    observed = []
    plan = capture_pipeline(hs.payload.uint32, monitored=True, observed=observed)
    with hs.run_async(plan) as session, hs.channel.Runtime() as runtime:
        publisher = runtime.publisher(plan.endpoint_catalog, "capture-in")
        subscriber = runtime.subscriber(plan.endpoint_catalog, "capture-out")
        publisher.wait_for_subscribers(2.0)
        subscriber.refresh_connections()
        invalid = hs.channel.ClockHealthReport(
            hs.channel.ClockHealthAssessment.HEALTHY, hs.channel.ClockHealthReason.CLOCK_STALLED
        )
        with pytest.raises(hs.errors.InvalidArgumentError):
            publisher.report_clock_health(invalid)
        publisher.report_clock_health(
            hs.channel.ClockHealthReport.unhealthy(hs.channel.ClockHealthReason.CLOCK_STALLED)
        )
        assert publisher.emit_captured(91, 100000001) == 1
        with pytest.raises(hs.errors.HoloscanTimeoutError):
            subscriber.receive(0.1)
        publisher.report_clock_health(hs.channel.ClockHealthReport.healthy())
        assert publisher.emit_captured(97, 100000003, frame_id=101) == 1
        sample = subscriber.receive(2.0)
        # Key assertion: unhealthy data is suppressed, and invalid reports consume no operation
        # sequence: unhealthy report/data occupy 1/2, healthy report/data occupy 3/4.
        assert observed == [4]
        assert sample.data == 97
        assert sample.metadata.capture_timestamp_ns == 100000003
        assert sample.metadata.frame_id == 101
        assert sample.metadata.flags == hs.SampleFlags.NONE
        session.request_stop()


# REQ: PY-API-004
# REQ: PY-CHANNEL-002
def test_schema_catalog_identity_and_capacity_remain_owned_after_plan_retirement():
    """Retain schema identity and capacity facts after the Plan that produced them retires."""
    # Key setup: Keep endpoint identity views from a compiled generated-schema capture relay.
    #
    #   import[schema] --> relay[Python] --> export[schema]
    plan = capture_pipeline(hs.payload.resolve(control_payload.ControlPayload._registry_name))
    catalog = plan.endpoint_catalog
    endpoint = catalog.endpoint("capture-in")
    identity = endpoint.schema_identity
    document = json.loads(catalog.json())
    row = next(item for item in document["endpoints"] if item["name"] == "capture-in")
    service = next(item for item in document["services"] if item["id"] == row["service"])
    payload = service["payload"]
    expected = payload["schema_identity"]
    assert identity.canonical_name == "python.fixture.ControlPayload"
    assert identity.canonical_name == expected["canonical_name"]
    assert identity.compatibility_epoch == expected["compatibility_epoch"]
    assert identity.family_id == bytes.fromhex(expected["family_id"])
    assert identity.file_identifier == b"PYCP"
    assert endpoint.schema_writer_max_serialized_bytes == payload["writer_max_serialized_bytes"]
    assert endpoint.schema_required_frame_bytes == payload["required_frame_bytes"]
    assert endpoint.schema_transport_profile_tag == payload["transport_profile_tag"]
    assert endpoint.schema_required_frame_bytes > endpoint.schema_writer_max_serialized_bytes
    del endpoint, catalog, plan
    gc.collect()
    assert identity.canonical_name == expected["canonical_name"]
    # Key assertion: Identity, compatibility evidence, and capacity fields remain readable after
    # Plan retirement.
    assert identity.family_id == bytes.fromhex(expected["family_id"])


# REQ: PY-CHANNEL-002
# REQ: PY-CHANNEL-009
@pytest.mark.parametrize(
    ("kind", "wire_kind", "value"),
    [
        ("boolean", "bool", True),
        ("uint8", "u8", 255),
        ("int8", "i8", -128),
        ("uint16", "u16", 65535),
        ("int16", "i16", -32768),
        ("uint32", "u32", 2**32 - 1),
        ("int32", "i32", -(2**31)),
        ("uint64", "u64", 2**64 - 1),
        ("int64", "i64", -(2**63)),
        ("float32", "f32", 1.25),
        ("float64", "f64", -2.5),
    ],
)
def test_scalar_endpoint_identity_matches_catalog_and_preserves_wire_value(kind, wire_kind, value):
    """Match scalar endpoint identity to catalog facts and preserve its actual wire value."""
    # Key setup: Attach typed scalar peers using the compiled endpoint catalog.
    #
    #   import[scalar] --> relay[Python] --> export[scalar]
    plan = capture_pipeline(getattr(hs.payload, kind))
    catalog = plan.endpoint_catalog
    endpoint = catalog.endpoint("capture-in")
    document = json.loads(catalog.json())
    row = next(item for item in document["endpoints"] if item["name"] == endpoint.name)
    service = next(item for item in document["services"] if item["id"] == endpoint.service)
    assert service["payload"]["family"] == "scalar"
    assert endpoint.scalar_identity == kind
    assert service["payload"]["scalar"] == wire_kind
    assert endpoint.uri == row["uri"]
    assert endpoint.schema_identity is None
    assert not endpoint.has_tensor_requirements
    assert endpoint.tensor_requirements is None
    with hs.run_async(plan) as session, hs.channel.Runtime() as runtime:
        publisher = runtime.publisher(catalog, "capture-in")
        subscriber = runtime.subscriber(catalog, "capture-out")
        publisher.wait_for_subscribers(2.0)
        subscriber.refresh_connections()
        assert publisher.emit_captured(value, 123456789) == 1
        sample = subscriber.receive(2.0)
        assert sample.data == value
        assert type(sample.data) is type(value)
        session.request_stop()
    del plan, catalog
    gc.collect()
    assert endpoint.scalar_identity == kind
    # Key assertion: The catalog identity agrees with the endpoint and received values keep
    # their Python type.
    assert endpoint.uri == row["uri"]


# REQ: PY-API-004
# REQ: PY-CHANNEL-002
# REQ: PY-CHANNEL-007
def test_tensor_endpoint_contract_snapshot_matches_catalog_and_survives_plan():
    """Own every projected Tensor contract field independently of Plan lifetime."""
    # Key setup: Retain a Tensor endpoint snapshot alongside its canonical catalog document.
    #
    #   import[Tensor] --> relay[Python] --> export[Tensor]
    np = pytest.importorskip("numpy")
    plan = capture_pipeline(hs.payload.TensorType, tensor=True, monitored=True)
    catalog = plan.endpoint_catalog
    endpoint = catalog.endpoint("capture-in")
    document = json.loads(catalog.json())
    row = next(item for item in document["endpoints"] if item["name"] == endpoint.name)
    service = next(item for item in document["services"] if item["id"] == endpoint.service)
    contract = service["payload"]["tensor"]
    assert endpoint.uri == row["uri"]
    assert endpoint.direction is hs.topics.TopicDirection.IMPORT
    assert row["direction"] == "import"
    assert endpoint.name_origin is hs.topics.EndpointNameOrigin.EXPLICIT
    assert row["name_origin"] == "explicit"
    assert endpoint.scalar_identity is None
    assert endpoint.schema_identity is None
    assert not endpoint.has_pod_identity
    assert endpoint.has_tensor_requirements
    assert endpoint.capture_clock == "capture-clock"
    assert endpoint.memory_conversion is hs.tensor.MemoryConversionPolicy.DEFAULT
    assert row["memory_conversion"] == "default"
    assert endpoint.bounds.publisher.max_loaned_samples == row["publisher"]["max_loaned_samples"]
    assert endpoint.bounds.subscriber is None
    assert endpoint.attach_policy.peer is hs.topics.PeerRequirement.OPTIONAL
    assert endpoint.attach_policy.max_wait.nanoseconds == row["attach"]["max_wait_ns"]
    health = endpoint.clock_health
    assert health.capability is hs.topics.ClockHealthCapability.STATUS_REPORTS
    assert health.requirement is hs.topics.ClockHealthRequirement.FRESH_HEALTHY_REPORT
    assert health.max_report_age.nanoseconds == row["clock_health"]["max_report_age_ns"]
    view = endpoint.tensor_requirements
    representation = contract["representation"]
    assert view.memory_kind is hs.tensor.MemoryKind.HOST
    assert representation["memory_kind"] == "host"
    assert (view.dtype.code, view.dtype.bits, view.dtype.lanes) == (
        representation["dtype"]["code"],
        representation["dtype"]["bits"],
        representation["dtype"]["lanes"],
    )
    assert view.rank == representation["rank"] == 2
    assert view.max_rank == contract["bounds"]["max_rank"]
    assert view.max_byte_span == contract["bounds"]["max_byte_span"]
    axes = tuple(
        (axis["max_extent"], axis["max_abs_stride_bytes"]) for axis in contract["bounds"]["axes"]
    )
    assert view.axes == axes
    assert view.stride_policy is hs.tensor.TensorStridePolicy.CONTIGUOUS_ONLY
    assert representation["strides"] == "contiguous_only"
    assert view.foreign_emit_policy is hs.tensor.InterfaceTensorEmitPolicy.COPY_IF_NEEDED
    assert contract["transfer"]["foreign_emit_policy"] == "copy_if_needed"
    assert view.max_inline_bytes == contract["transfer"]["max_inline_bytes"]
    assert view.max_staging_byte_span == contract["transfer"]["max_staging_byte_span"]

    with hs.run_async(plan) as session, hs.channel.Runtime() as runtime:
        publisher = runtime.publisher(catalog, "capture-in")
        subscriber = runtime.subscriber(catalog, "capture-out")
        publisher.wait_for_subscribers(2.0)
        subscriber.refresh_connections()
        publisher.report_clock_health(hs.channel.ClockHealthReport.healthy())
        expected = np.arange(8, dtype=np.uint8).reshape(2, 4)
        assert publisher.emit_captured(expected, 123456789) == 1
        np.testing.assert_array_equal(np.asarray(subscriber.receive(2.0).data), expected)
        session.request_stop()
    del endpoint, catalog, plan
    gc.collect()
    assert view.axes == axes
    assert view.max_byte_span == 8
    # Key assertion: Bounds, layout, transfer, and clock facts match the artifact and survive
    # Plan retirement.
    assert health.max_report_age.nanoseconds == 60_000_000_000


# REQ: PY-CHANNEL-009
# REQ: PY-CHANNEL-010
@pytest.mark.parametrize("schema", [False, True])
def test_captured_scalar_and_schema_preserve_metadata_and_recover_from_invalid_clock(schema):
    """Reject an invalid capture clock and preserve valid scalar or schema capture metadata."""
    # Key setup: A real runtime relay forwards the sample's capture coordinate and frame flags.
    #
    #   import[capture-in] --> relay[Python] --> export[capture-out]
    payload = (
        hs.payload.resolve(control_payload.ControlPayload._registry_name)
        if schema
        else hs.payload.uint32
    )
    value = (
        control_payload.ControlPayload(sequence=41, gain=1.25, labels=["capture"]) if schema else 41
    )
    plan = capture_pipeline(payload)
    with hs.run_async(plan) as session, hs.channel.Runtime() as runtime:
        publisher = runtime.publisher(plan.endpoint_catalog, "capture-in")
        subscriber = runtime.subscriber(plan.endpoint_catalog, "capture-out")
        publisher.wait_for_subscribers(2.0)
        subscriber.refresh_connections()
        capture = publisher.make_capture_time(123456789)
        with pytest.raises(hs.errors.InvalidArgumentError) as invalid_clock:
            publisher.emit(value, capture_time=hs.time.TimePoint(7, 0))
        assert invalid_clock.value.code is hs.errors.ErrorCode.INVALID_ARGUMENT

        assert (
            publisher.emit_captured(
                value, capture.timestamp_ns, frame_id=53, flags=hs.SampleFlags.DEGRADED
            )
            == 1
        )
        sample = subscriber.receive(2.0)
        assert sample.data == value
        assert sample.metadata.capture_timestamp_ns == capture.timestamp_ns
        assert sample.metadata.source_clock_id == capture.clock_id
        assert sample.metadata.frame_id == 53
        assert sample.metadata.flags == hs.SampleFlags.DEGRADED
        assert sample.metadata.publish_clock_id != 0
        # Key assertion: Values, flags, frame identity, and capture coordinates survive with
        # distinct publication time.
        assert sample.metadata.publish_timestamp_ns != capture.timestamp_ns
        session.request_stop()


# REQ: PY-CHANNEL-007
# REQ: PY-CHANNEL-010
# REQ: TENSOR-PY-018
@pytest.mark.parametrize("loaned", [False, True])
def test_captured_tensor_copies_or_consumes_loan_and_preserves_values(loaned):
    """Preserve capture fields while copying an array or consuming a committed Tensor loan."""
    # Key setup: Publish array-backed or loan-backed bytes through the same bounded capture
    # relay.
    #
    #   import[Tensor] --> relay[Python] --> export[Tensor]
    np = pytest.importorskip("numpy")
    plan = capture_pipeline(hs.payload.TensorType, tensor=True)
    expected = np.arange(8, dtype=np.uint8).reshape(2, 4)
    with hs.run_async(plan) as session, hs.channel.Runtime() as runtime:
        publisher = runtime.publisher(plan.endpoint_catalog, "capture-in")
        subscriber = runtime.subscriber(plan.endpoint_catalog, "capture-out")
        publisher.wait_for_subscribers(2.0)
        subscriber.refresh_connections()
        value = expected.copy()
        if loaned:
            value = publisher.loan((2, 4), "uint8")
            with value.write() as writable:
                view = np.asarray(writable)
                view[...] = expected
                del view
        capture = publisher.make_capture_time(987654321)
        assert publisher.emit_captured(value, capture.timestamp_ns, frame_id=59) == 1
        if not loaned:
            value.fill(255)
        if loaned:
            with pytest.raises(hs.errors.InvalidArgumentError, match="NOT_READY"):
                publisher.emit(value)
        sample = subscriber.receive(2.0)
        assert sample.metadata.capture_timestamp_ns == capture.timestamp_ns
        assert sample.metadata.source_clock_id == capture.clock_id
        assert sample.metadata.frame_id == 59
        assert sample.metadata.publish_timestamp_ns != capture.timestamp_ns
        # Key assertion: Array mutation cannot change the sent copy, and a consumed loan cannot
        # publish twice.
        assert sample.data.is_read_only
        np.testing.assert_array_equal(np.asarray(sample.data), expected)
        session.request_stop()


# REQ: PY-CHANNEL-007
# REQ: PY-CHANNEL-010
# REQ: TENSOR-PY-018
def test_captured_cuda_loan_orders_pending_producer_before_consumer():
    """Preserve capture metadata while a different stream waits for a loan's producer."""
    cp = pytest.importorskip("cupy")
    if cp.cuda.runtime.getDeviceCount() == 0:
        pytest.skip("CUDA device required")
    # Key setup: a gated CUDA write passes through the real capture relay to a separate stream.
    #
    #   producer[gate, fill] --> import --> relay --> export --> consumer[copy, event]
    plan = capture_pipeline(hs.payload.TensorType, tensor=True, memory_kind="cuda_device")
    producer = cp.cuda.Stream(non_blocking=True)
    consumer = cp.cuda.Stream(non_blocking=True)
    finished = cp.cuda.Event()
    result = cp.empty((2, 4), dtype=cp.uint8)
    gate = holoscan_test_support._CUDATensorValueGate()
    worker = None
    with hs.run_async(plan) as session, hs.channel.Runtime() as runtime:
        publisher = runtime.publisher(plan.endpoint_catalog, "capture-in")
        subscriber = runtime.subscriber(plan.endpoint_catalog, "capture-out")
        publisher.wait_for_subscribers(2.0)
        subscriber.refresh_connections()
        try:
            loan = publisher.loan((2, 4), "uint8")
            with producer, loan.write(stream=producer) as writable:
                view = cp.from_dlpack(writable)
                gate.block(producer.ptr)
                cp.cuda.runtime.memsetAsync(view.data.ptr, 42, view.nbytes, producer.ptr)
                del view
            capture = publisher.make_capture_time(987654323)
            assert (
                publisher.emit_captured(
                    loan, capture.timestamp_ns, frame_id=69, flags=hs.SampleFlags.DEGRADED
                )
                == 1
            )
            worker, queued, errors, metadata = start_pending_cuda_readback(
                cp, subscriber, result, consumer, finished
            )
            assert queued.wait(5.0), errors
            assert errors == []
            # Key assertion: receiving metadata does not let the consumer read ahead of the
            # pending producer. Its copy remains queued behind readiness until the gate opens.
            assert not finished.done
        finally:
            gate.release()
            producer.synchronize()
            if worker is not None:
                worker.join(timeout=5.0)
                assert not worker.is_alive()
            consumer.synchronize()
        assert errors == []
        assert metadata[0][:4] == (
            capture.timestamp_ns,
            capture.clock_id,
            69,
            hs.SampleFlags.DEGRADED,
        )
        assert metadata[0][4] != capture.timestamp_ns
        cp.testing.assert_array_equal(result, cp.full((2, 4), 42, dtype=cp.uint8))
        session.request_stop()


# REQ: PY-CHANNEL-009
# REQ: PY-CHANNEL-004
def test_schema_polling_distinguishes_empty_data_and_end_of_stream():
    """Poll empty and queued schema data before observing a latched end of stream."""
    # Key setup: Queue two schema samples and close the publisher before draining either sample.
    name = unique_channel("schema-polling")
    with hs.channel.Runtime() as runtime:
        options = hs.channel.ChannelOptions(enable_event_wake=True)
        subscriber = runtime.subscriber(name, control_payload.ControlPayload, options=options)
        publisher = runtime.publisher(name, control_payload.ControlPayload, options=options)
        publisher.wait_for_subscribers(2.0)
        subscriber.refresh_connections()
        assert subscriber.try_receive() is None
        values = [
            control_payload.ControlPayload(sequence=sequence, gain=2.5, labels=["fifo"])
            for sequence in (61, 62)
        ]
        for value in values:
            assert publisher.emit(value) == 1
        publisher.close()
        for value in values:
            sample = subscriber.try_receive()
            assert isinstance(sample.data, control_payload.ControlPayload)
            # Key assertion: Polling returns FIFO values before EOS, and later polls preserve
            # the closed state.
            assert sample.data == value
        # A blocking receive handles delayed EOS transport; closure then stays latched for polls.
        with pytest.raises(hs.errors.ClosedError):
            subscriber.receive(2.0)
        with pytest.raises(hs.errors.ClosedError):
            subscriber.try_receive()


# REQ: PY-CHANNEL-007
# REQ: TENSOR-PY-018
@pytest.mark.parametrize("memory_kind", ["host", "cuda_device"])
def test_tensor_polling_retains_backing_after_endpoint_close(memory_kind):
    """Poll owned Tensor storage and retain it beyond endpoint closure, including CUDA readiness."""
    # Key setup: Use bounded host or CUDA peers; hold CUDA producer work behind a GPU value
    # gate.
    xp = pytest.importorskip("cupy" if memory_kind == "cuda_device" else "numpy")
    if memory_kind == "cuda_device" and xp.cuda.runtime.getDeviceCount() == 0:
        pytest.skip("CUDA device required")
    name = unique_channel("tensor-polling")
    publisher_json, subscriber_json = holoscan_test_support._tensor_client_catalogs(
        name, memory_kind
    )
    with hs.channel.Runtime() as runtime:
        publisher = runtime.publisher(hs.topics.EndpointCatalog.parse(publisher_json), name)
        subscriber = runtime.subscriber(hs.topics.EndpointCatalog.parse(subscriber_json), name)
        publisher.wait_for_subscribers(2.0)
        subscriber.refresh_connections()
        assert subscriber.try_receive() is None
        expected = xp.arange(8, dtype=xp.uint8).reshape(2, 4)
        if memory_kind == "cuda_device":
            expected = xp.full((2, 4), 42, dtype=xp.uint8)
            xp.cuda.runtime.deviceSynchronize()
            producer = xp.cuda.Stream(non_blocking=True)
            consumer = xp.cuda.Stream(non_blocking=True)
            finished = xp.cuda.Event()
            pending_result = xp.empty_like(expected)
            gate = holoscan_test_support._CUDATensorValueGate()
            worker = None
            retained = []
            try:
                loan = publisher.loan((2, 4), "uint8")
                with producer, loan.write(stream=producer) as writable:
                    view = xp.from_dlpack(writable)
                    gate.block(producer.ptr)
                    xp.cuda.runtime.memsetAsync(view.data.ptr, 42, view.nbytes, producer.ptr)
                    del view
                assert publisher.emit(loan) == 1
                worker, queued, errors, _ = start_pending_cuda_readback(
                    xp, subscriber, pending_result, consumer, finished, poll=True, retained=retained
                )
                assert queued.wait(5.0), errors
                assert errors == []
                assert not finished.done
            finally:
                gate.release()
                producer.synchronize()
                if worker is not None:
                    worker.join(timeout=5.0)
                    assert not worker.is_alive()
                consumer.synchronize()
            assert errors == []
            xp.testing.assert_array_equal(pending_result, xp.full_like(expected, 42))
            sample = retained[0]
        else:
            assert publisher.emit(expected) == 1
            sample = subscriber.try_receive()
        assert sample is not None
        assert sample.data.is_read_only
        # Key assertion: Polling exposes retained read-only storage, and a separate CUDA reader
        # waits for readiness.
        assert subscriber.try_receive() is None
        subscriber.close()
    gc.collect()
    if memory_kind == "cuda_device":
        consumer = xp.cuda.Stream(non_blocking=True)
        finished = xp.cuda.Event()
        with consumer:
            copied = xp.asarray(sample.data).copy()
            finished.record()
        finished.synchronize()
        xp.testing.assert_array_equal(copied, expected)
    else:
        xp.testing.assert_array_equal(xp.asarray(sample.data), expected)


# REQ: PY-CHANNEL-007
# REQ: TENSOR-PY-018
@pytest.mark.parametrize("abandon_phase", [False, True])
def test_interrupted_tensor_write_releases_only_after_exported_alias_retires(abandon_phase):
    """Keep an interrupted write loan alive until its last exported writable alias retires."""
    # Key setup: Retain an array alias across exception unwinding or an abandoned write-context
    # entry.
    np = pytest.importorskip("numpy")
    name = unique_channel("interrupted-loan")
    publisher_json, subscriber_json = holoscan_test_support._tensor_client_catalogs(name, "host")
    with hs.channel.Runtime() as runtime:
        publisher = runtime.publisher(hs.topics.EndpointCatalog.parse(publisher_json), name)
        subscriber = runtime.subscriber(hs.topics.EndpointCatalog.parse(subscriber_json), name)
        publisher.wait_for_subscribers(2.0)
        loan = publisher.loan((2, 4), "uint8")
        retained = None
        writable = None

        def interrupt_write():
            nonlocal retained
            with loan.write() as view:
                retained = np.asarray(view)
                retained[...] = 73
                raise RuntimeError("interrupted write")

        if abandon_phase:
            phase = loan.write()
            writable = phase.__enter__()
            retained = np.asarray(writable)
            del phase
            gc.collect()
        else:
            with pytest.raises(RuntimeError, match="interrupted write"):
                interrupt_write()
        with pytest.raises(hs.errors.PermissionDeniedError, match="VIEW_STILL_EXPORTED"):
            publisher.emit(loan)
        with pytest.raises(hs.errors.ResourceExhaustedError):
            publisher.loan((2, 4), "uint8")
        retained[...] = 79
        del retained, writable
        gc.collect()
        with pytest.raises(hs.errors.InvalidArgumentError, match="NOT_READY"):
            publisher.emit(loan)
        loan.cancel()
        replacement = publisher.loan((2, 4), "uint8")
        with replacement.write() as writable:
            view = np.asarray(writable)
            view[...] = 83
            del view
        # Key assertion: Capacity stays exhausted while the alias lives and returns only after
        # its final release.
        assert publisher.emit(replacement) == 1
        sample = subscriber.receive(2.0)
        np.testing.assert_array_equal(np.asarray(sample.data), np.full((2, 4), 83, dtype=np.uint8))
