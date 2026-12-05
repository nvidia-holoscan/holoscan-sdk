# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SDK capture-resource acceptance; synthetic host frames do not qualify a Camera device."""

import sys

import holoscan_test_support as support
import pytest

import holoscan as hs
from holoscan import readiness

pytestmark = pytest.mark.skipif(
    sys.platform != "linux", reason="native capture fixture requires Linux pipe2"
)

CONFIGURATION = (8, 2, 8, 1, 30, 1, 3)


def capture_plan(*, busy=False, fail_start=False, embedded=False):
    frames = []
    default_opens = []
    configured = []

    class Capture(hs.Operator):
        resource = hs.ResourceSlot("capture", resource_type=support.ConfiguredCaptureResource)
        ready = hs.ReadableSource("ready")

        def __init__(self):
            options = readiness.FDReadinessOptions()
            options.hangup = readiness.FDHangupPolicy.FAIL
            self.binding = readiness.FDReadinessBinding(options)

        def setup(self, spec):
            spec.resource(self.resource, supply=hs.BindingSupply.EXTERNAL_OR_OPERATOR_DEFAULT)
            spec.readable_source(self.ready, capacity=1)
            self.binding.declare(
                spec, self.ready, supply=hs.BindingSupply.EXTERNAL_OR_OPERATOR_DEFAULT
            )
            spec.resource_source(self.resource, self.ready)
            spec.lifecycle().stage(hs.lifecycle.LifecycleStage.CONFIGURE, "configure")
            spec.lifecycle().stage(hs.lifecycle.LifecycleStage.ARM, "arm")
            spec.lifecycle().stage(hs.lifecycle.LifecycleStage.RELEASE, "release")

        def configure(self, ctx):
            self.owner = ctx.resource(self.resource)
            self.default = self.owner is None
            if self.default:
                self.owner = support.ConfiguredCaptureResource()
                self.owner._claim_default()
                default_opens.append(self.owner)
            configured.append(self)
            if self.owner.configuration != CONFIGURATION:
                raise ValueError("CAPTURE_CONFIGURATION_MISMATCH")

        def arm(self, ctx):
            if ctx.binding_origin(self.ready) is hs.BindingOrigin.OPERATOR:
                self.binding.bind(ctx, fd=self.owner)

        def start(self):
            try:
                self.owner._operator_start()
                if fail_start:
                    raise ValueError("CAPTURE_START_ROLLBACK")
            except BaseException:
                self.owner._operator_stop()
                raise

        def stop(self):
            assert self.owner.in_use
            self.owner._operator_stop()

        def release(self, _ctx):
            assert self.owner.in_use
            if self.default:
                self.owner._release_default()

        def contract(self):
            return hs.Contract().trigger(hs.OnReadable(self.ready))

        def compute(self, ctx):
            frame = self.owner.dequeue()
            assert frame["configuration"] == CONFIGURATION
            assert frame["pixels"] == bytes(
                range(frame["sequence"] * 16, (frame["sequence"] + 1) * 16)
            )
            assert (
                frame["capture_time_ns"]
                == frame["stream_epoch"] * 1_000_000 + frame["sequence"] * 1000
            )
            frames.append(frame)
            if frame["sequence"] == 2:
                ctx.request_completion()

    graph = hs.Graph("configured-capture-acceptance", default_clock=hs.RealtimeClock)
    if embedded:

        class Child(hs.Graph):
            def compose(self):
                self.capture = self.op(Capture, "capture")
                self.timeline = self.import_clock("timeline")
                self.set_default_clock(self.timeline)

        child = graph.embed(Child, "child")
        graph.bind_clock(child, child.timeline, graph.add_clock(hs.RealtimeClock, "timeline"))
        op = child.capture
        graph.partition("worker").include_all()
    else:
        op = graph.op(Capture, "capture")
        graph.partition("worker").add(op)
    options = hs.CompileOptions()
    if busy:
        options.deployment.bind_thread_placement(
            "worker", hs.execution.ThreadPlacement(wake_mode=hs.execution.WakeMode.BUSY_POLL)
        )
    plan = hs.compile(graph, options)
    assert plan.ok, plan.summary()
    selection = hs.select_resource(op, "capture", resource_type=support.ConfiguredCaptureResource)
    return plan, selection, frames, default_opens, configured


# REQ: OPERATOR-078
# REQ: OPERATOR-087
@pytest.mark.parametrize("busy", [False, True])
@pytest.mark.parametrize("embedded", [False, True])
def test_configured_capture_frames_preserve_owner_and_metadata_across_reuse(busy, embedded):
    plan, selection, frames, defaults, configured = capture_plan(busy=busy, embedded=embedded)
    owner = support.ConfiguredCaptureResource()
    for _ in range(2):
        with hs.RunBindings() as bindings:
            readiness.bind_resource_fd(bindings, selection, owner)
            with hs.run_async(plan, bindings=bindings) as session:
                assert session.wait(5), session.summary()
            assert session.termination is hs.RunTermination.REQUESTED_COMPLETED, session.summary()
        assert not owner.in_use
        assert not owner.streaming
        assert owner.configuration == CONFIGURATION
    assert not defaults
    assert [frame["sequence"] for frame in frames] == [0, 1, 2, 0, 1, 2]
    assert [frame["stream_epoch"] for frame in frames] == [1, 1, 1, 2, 2, 2]
    assert all(instance.owner is owner for instance in configured)
    assert configured[0] is not configured[1]
    assert owner.starts == owner.stops == 2
    owner.close()


# REQ: OPERATOR-078
# REQ: OPERATOR-087
def test_capture_default_is_created_only_during_runtime_and_is_recreated_per_run():
    plan, _, frames, defaults, configured = capture_plan()
    assert not defaults
    assert not configured
    for _ in range(2):
        with hs.run_async(plan) as session:
            assert session.wait(5), session.summary()
        assert session.termination is hs.RunTermination.REQUESTED_COMPLETED, session.summary()
    assert len(defaults) == 2
    assert defaults[0] is not defaults[1]
    assert len(frames) == 6
    assert all(not owner.in_use and not owner.streaming for owner in defaults)


# REQ: OPERATOR-078
# REQ: OPERATOR-087
@pytest.mark.parametrize(
    "configuration",
    [
        dict(width=4),
        dict(height=4),
        dict(stride=16),
        dict(format=2),
        dict(fps_numerator=60),
        dict(fps_denominator=2),
        dict(buffers=1),
    ],
)
def test_incompatible_capture_never_opens_default_or_changes_supplied_configuration(configuration):
    plan, selection, frames, defaults, _ = capture_plan()
    owner = support.ConfiguredCaptureResource(**configuration)
    before = owner.configuration
    with hs.RunBindings() as bindings:
        readiness.bind_resource_fd(bindings, selection, owner)
        with hs.run_async(plan, bindings=bindings) as session:
            assert session.wait(5), session.summary()
        assert session.termination is hs.RunTermination.FAILED
    assert not defaults
    assert not frames
    assert not owner.in_use
    assert not owner.streaming
    assert owner.starts == 0
    assert owner.configuration == before


# REQ: OPERATOR-078
# REQ: OPERATOR-087
def test_capture_failed_start_returns_caller_resource_idle_without_closing_it():
    plan, selection, frames, defaults, _ = capture_plan(fail_start=True)
    owner = support.ConfiguredCaptureResource()
    with hs.RunBindings() as bindings:
        readiness.bind_resource_fd(bindings, selection, owner)
        with hs.run_async(plan, bindings=bindings) as session:
            assert session.wait(5), session.summary()
        assert session.termination is hs.RunTermination.FAILED
    assert not frames
    assert not defaults
    assert owner.starts == owner.stops == 1
    assert not owner.streaming
    assert not owner.in_use
    assert owner.fileno() >= 0


# REQ: OPERATOR-078
# REQ: OPERATOR-087
def test_closed_capture_attachment_rolls_back_and_staged_close_rejects_before_configure():
    plan, selection, frames, defaults, configured = capture_plan()
    closed = support.ConfiguredCaptureResource()
    closed.close()
    owner = support.ConfiguredCaptureResource()
    with hs.RunBindings() as bindings:
        with pytest.raises(hs.errors.InvalidArgumentError, match="FD_DESCRIPTOR_INVALID"):
            readiness.bind_resource_fd(bindings, selection, closed)
        readiness.bind_resource_fd(bindings, selection, owner)
        owner.close()
        with hs.run_async(plan, bindings=bindings) as session:
            assert session.wait(5), session.summary()
        assert session.termination is hs.RunTermination.FAILED
    assert not configured
    assert not defaults
    assert not frames
    assert not owner.in_use
    assert owner.starts == 0


# REQ: OPERATOR-078
# REQ: OPERATOR-087
def test_active_external_capture_is_rejected_without_stopping_callers_stream():
    plan, selection, frames, defaults, configured = capture_plan()
    owner = support.ConfiguredCaptureResource()
    owner._claim_default()
    owner._operator_start()
    owner._release_default()
    try:
        with hs.RunBindings() as bindings:
            readiness.bind_resource_fd(bindings, selection, owner)
            with hs.run_async(plan, bindings=bindings) as session:
                assert session.wait(5), session.summary()
            assert session.termination is hs.RunTermination.FAILED
        assert not configured
        assert not defaults
        assert not frames
        assert owner.streaming
        assert owner.starts == 1
        assert owner.stops == 0
        assert not owner.in_use
        assert owner.configuration == CONFIGURATION
    finally:
        owner._operator_stop()  # Only the caller owns this pre-existing stream.
        owner.close()
