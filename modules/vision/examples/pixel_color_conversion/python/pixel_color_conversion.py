# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Convert one NV12 frame to RGBA16, BT.2020 PQ, and P010 with the Vision converters."""

import argparse
import math
import threading
import time

import cupy as cp
import numpy as np

import holoscan as hs
from holoscan.schema import Image
from holoscan.schema.image import (
    ChromaLocation,
    ColorRange,
    ColorSpace,
    ImageEncoding,
    ImagePlaneLayout,
)
from holoscan_vision import operators as vision

WIDTH = 4
HEIGHT = 4
# Four limited-range luma rows followed by one neutral 4:2:0 chroma plane.
NV12_VALUES = np.array([16, 64, 128, 235] * HEIGHT + [128] * 8, dtype=np.uint8)
NV12_PLANES = [
    ImagePlaneLayout(offset_bytes=0, row_stride_bytes=WIDTH, size_bytes=WIDTH * HEIGHT),
    ImagePlaneLayout(offset_bytes=WIDTH * HEIGHT, row_stride_bytes=WIDTH, size_bytes=8),
]
P010_WORDS = WIDTH * HEIGHT + (WIDTH // 2) * 2 * (HEIGHT // 2)


def require(condition, message):
    """Keep validation active when Python is invoked with optimization enabled."""
    if not condition:
        raise ValueError(message)


def parse_arguments(argv=None):
    """Accept the same optional alpha and tone-mapped flag as the C++ example."""
    parser = argparse.ArgumentParser(
        description="Compose the Holoscan Vision pixel and color converters."
    )
    parser.add_argument(
        "alpha",
        nargs="?",
        type=float,
        default=1.0,
        help="normalized alpha inserted when RGBA is produced (default: 1.0)",
    )
    parser.add_argument(
        "--tone-mapped-srgb",
        action="store_true",
        help="declare the source as sRGB pixels that were tone-mapped upstream",
    )
    arguments = parser.parse_args(argv)
    if not math.isfinite(arguments.alpha) or not 0.0 <= arguments.alpha <= 1.0:
        parser.error("alpha must be finite and within [0, 1]")
    return arguments


def copy_to_device(tensor, values):
    """Fill a writable pool loan on the current runtime CUDA stream."""
    require(tuple(tensor.shape) == values.shape, "source tensor shape mismatch")
    require(tensor.nbytes == values.nbytes, "source tensor byte span mismatch")
    cp.cuda.runtime.memcpyAsync(
        tensor.data,
        values.ctypes.data,
        values.nbytes,
        cp.cuda.runtime.memcpyHostToDevice,
        cp.cuda.get_current_stream().ptr,
    )


def copy_to_host(tensor, dtype, count):
    """Copy the final P010 words to the host; only this demonstration sink waits for the GPU."""
    require(tuple(tensor.shape) == (count,), "result tensor shape mismatch")
    require(
        (tensor.dtype.code, tensor.dtype.bits, tensor.dtype.lanes)
        == (hs.tensor.DLDataTypeCode.DLUINT, np.dtype(dtype).itemsize * 8, 1),
        "result tensor dtype mismatch",
    )
    require(
        tensor.__dlpack_device__() == (hs.tensor.DLDeviceType.DLCUDA, 0),
        "result must reside on CUDA device 0",
    )
    require(tensor.is_contiguous(), "result tensor must be contiguous")
    host = np.empty(count, dtype=dtype)
    cp.cuda.runtime.memcpyAsync(
        host.ctypes.data,
        tensor.data,
        host.nbytes,
        cp.cuda.runtime.memcpyDeviceToHost,
        cp.cuda.get_current_stream().ptr,
    )
    cp.cuda.get_current_stream().synchronize()
    return host


def run_pipeline(alpha, already_tone_mapped):
    """Compose the same operators, parameters, and fixture as the C++ example."""
    received = threading.Event()

    class CameraSource(hs.Operator):
        output = hs.Output("output", Image)

        def setup(self, spec):
            spec.output(self.output).produces_tensor(
                hs.tensor.OutputSpec(
                    storage="runtime_pool",
                    memory_kind=hs.tensor.MemoryKind.CUDA_DEVICE,
                    dtype=NV12_VALUES.dtype,
                    rank=NV12_VALUES.ndim,
                ),
                hs.tensor.byte_span(NV12_VALUES.nbytes),
                field="data",
            )
            self.emitted = False

        def contract(self):
            return hs.Contract().trigger(hs.OnClock(period=hs.time.ms(10)))

        def compute(self, context):
            if self.emitted:
                return
            self.emitted = True
            # A producer that already tone-mapped into sRGB declares that resulting encoding.
            # Keeping an old PQ tag would decode these samples incorrectly; conversion cannot
            # undo tone mapping.
            image = Image(
                width=WIDTH,
                height=HEIGHT,
                encoding=ImageEncoding.NV12,
                color_space=ColorSpace.SRGB if already_tone_mapped else ColorSpace.REC709,
                color_range=ColorRange.LIMITED,
                chroma_location=ChromaLocation.LEFT,
                plane_layouts=NV12_PLANES,
            )
            options = hs.EmitOptions(capture_time=context.activation_time, frame_id=1)
            request = hs.tensor.LoanRequest(shape=NV12_VALUES.shape, dtype=NV12_VALUES.dtype)
            with (
                context.stream(),
                self.output.allocate_tensors(image, {"data": request}, options=options) as loan,
            ):
                copy_to_device(loan.tensors["data"], NV12_VALUES)

    class InspectionSink(hs.Operator):
        inp = hs.Input("input", Image)

        def setup(self, spec):
            spec.input(self.inp, queue_depth=1)

        def contract(self):
            return hs.Contract().trigger(hs.OnEach(self.inp))

        def compute(self, context):
            sample = self.inp.receive()
            image = sample.data
            require(image.encoding == ImageEncoding.P010, "output encoding must be P010")
            require(image.significant_bits == 10, "P010 output must report ten valid bits")
            require(image.color_space == ColorSpace.REC2020_PQ, "output must be tagged BT.2020 PQ")
            require(image.color_range == ColorRange.LIMITED, "output range mismatch")
            require(image.chroma_location == ChromaLocation.LEFT, "output chroma siting mismatch")
            require(len(image.plane_layouts) == 2, "P010 output must describe two planes")
            require(sample.metadata.frame_id == 1, "frame identity must be preserved")
            with context.stream():
                words = copy_to_host(image.data, np.uint16, P010_WORDS)
            require(not np.any(words & 63), "P010 codes must leave the six low bits zero")
            received.set()

    graph = hs.Graph("pixel-color-conversion", default_clock=hs.RealtimeClock)
    source = graph.op(CameraSource, "camera")
    unpack = vision.PixelFormatConverterOp(
        graph,
        "to_rgb",
        output_format={"layout": "rgba", "element_type": "uint16", "significant_bits": 12},
        alpha=alpha,
    )
    color = vision.ColorSpaceConverterOp(
        graph, "to_pq", output_color_space="rec2020_pq", reference_white_nits=203.0
    )
    pack = vision.PixelFormatConverterOp(
        graph,
        "to_p010",
        output_format={
            "layout": "p010",
            "element_type": "uint16",
            "significant_bits": 10,
            "color_range": "limited",
            "chroma_location": "left",
        },
    )
    sink = graph.op(InspectionSink, "sink")
    graph.add_flow(source.output, unpack.input)
    graph.add_flow(unpack.output, color.input)
    graph.add_flow(color.output, pack.input)
    graph.add_flow(pack.output, sink["input"])
    graph.partition("application").include_all()

    deployment = hs.execution.DeploymentBinding()
    for operator_path in ("camera", "to_rgb", "to_pq", "to_p010"):
        deployment.bind_tensor_output_device(
            operator_path=operator_path, output_port="output", device=hs.execution.DeviceId(0)
        )
    plan = hs.compile(graph, hs.CompileOptions(deployment=deployment))
    if not plan.ok:
        raise RuntimeError(plan.summary())
    with hs.run_async(plan) as session:
        try:
            deadline = time.monotonic() + 5
            while not received.wait(0.01) and time.monotonic() < deadline:
                if session.wait(timeout=0):
                    break
        finally:
            session.request_stop()
            if not session.wait(timeout=5):
                raise TimeoutError("Conversion pipeline did not stop within five seconds")
    require(received.is_set(), f"no converted frame arrived: {session.diagnostics!r}")
    require(not session.diagnostics, f"conversion pipeline diagnostics: {session.diagnostics!r}")
    require(session.termination is hs.RunTermination.STOPPED, "unexpected run termination")
    prefix = "tone-mapped sRGB " if already_tone_mapped else ""
    print(f"pixel_color_conversion_python: {prefix}NV12 -> RGBA16 -> BT.2020 PQ -> P010 passed")


def main(argv=None):
    """Select CUDA device 0, skipping only when no usable CUDA device is available."""
    arguments = parse_arguments(argv)
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            print("pixel_color_conversion_python skipped: no usable CUDA device")
            return 77
        cp.cuda.Device(0).use()
        cp.cuda.runtime.free(0)
    except cp.cuda.runtime.CUDARuntimeError as error:
        if error.status not in (100, 35):  # cudaErrorNoDevice, cudaErrorInsufficientDriver
            raise
        print("pixel_color_conversion_python skipped: no usable CUDA device")
        return 77
    run_pipeline(arguments.alpha, arguments.tone_mapped_srgb)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
