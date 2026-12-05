# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configured idle capture ownership with synthetic host frames, not a Camera hardware port."""

import argparse

import readiness_demo_native as native
from readiness_demo import compile_graph

import holoscan as hs
from holoscan import readiness

CONFIGURATION = (8, 2, 8, 1, 30, 1, 3)


class Capture(hs.Operator):
    capture = hs.ResourceSlot("capture", resource_type=native.ConfiguredCaptureResource)
    ready = hs.ReadableSource("ready")

    def __init__(self):
        self.binding = readiness.FDReadinessBinding()
        self.sequence = 0

    def setup(self, spec):
        spec.resource(self.capture, supply=hs.BindingSupply.EXTERNAL_OR_OPERATOR_DEFAULT)
        spec.readable_source(self.ready, capacity=1)
        self.binding.declare(spec, self.ready, supply=hs.BindingSupply.EXTERNAL_OR_OPERATOR_DEFAULT)
        spec.resource_source(self.capture, self.ready)
        spec.lifecycle().stage(hs.lifecycle.LifecycleStage.CONFIGURE, "configure")
        spec.lifecycle().stage(hs.lifecycle.LifecycleStage.ARM, "arm")
        spec.lifecycle().stage(hs.lifecycle.LifecycleStage.RELEASE, "release")

    def configure(self, context):
        self.owner = context.resource(self.capture)
        self.default = self.owner is None
        if self.default:
            self.owner = native.ConfiguredCaptureResource()
            self.owner._claim_default()
        if self.owner.configuration != CONFIGURATION:
            raise ValueError("CAPTURE_CONFIGURATION_MISMATCH")

    def arm(self, context):
        if context.binding_origin(self.ready) is hs.BindingOrigin.OPERATOR:
            self.binding.bind(context, fd=self.owner)

    def start(self):
        try:
            self.owner._operator_start()
        except BaseException:
            self.owner._operator_stop()
            raise

    def stop(self):
        self.owner._operator_stop()

    def release(self, _context):
        if self.default:
            self.owner._release_default()

    def contract(self):
        return hs.Contract().trigger(hs.OnReadable(self.ready))

    def compute(self, context):
        frame = self.owner.dequeue()
        assert frame["configuration"] == CONFIGURATION
        assert frame["sequence"] == self.sequence
        assert frame["pixels"] == bytes(range(self.sequence * 16, (self.sequence + 1) * 16))
        assert frame["capture_time_ns"] == frame["stream_epoch"] * 1_000_000 + self.sequence * 1000
        self.sequence += 1
        print(
            f"frame sequence={frame['sequence']} epoch={frame['stream_epoch']} "
            f"capture_ns={frame['capture_time_ns']} geometry=8x2 stride=8 format=1"
        )
        if self.sequence == 3:
            context.request_completion()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-mode", choices=("default", "sleeping", "busy"), default="default")
    parser.add_argument("--cpu", type=int)
    args = parser.parse_args()
    graph = hs.Graph("configured-capture-python")
    op = graph.op(Capture, "capture")
    plan = compile_graph(graph, op, args)
    selection = hs.select_resource(op, "capture", resource_type=native.ConfiguredCaptureResource)
    for external in (False, True):
        owner = native.ConfiguredCaptureResource() if external else None
        for iteration in (1, 2):
            with hs.RunBindings() as bindings:
                if owner is not None:
                    readiness.bind_resource_fd(bindings, selection, owner)
                with hs.run_async(plan, bindings=bindings) as session:
                    assert session.wait(5), session.summary()
                assert session.termination is hs.RunTermination.REQUESTED_COMPLETED, (
                    session.summary()
                )
            if owner is not None:
                assert not owner.in_use
                assert not owner.streaming
                assert owner.starts == owner.stops == iteration
                assert owner.configuration == CONFIGURATION
        print(
            f"configured_capture: selection={'external' if external else 'default'} "
            "runs=2 frames=6 joined=1 synthetic=1"
        )
        if owner is not None:
            owner.close()


if __name__ == "__main__":
    main()
