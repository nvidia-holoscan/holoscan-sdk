# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""lut_layer_example (Python) - a label mask colorized by a LUT layer over a grayscale image.

    SceneSource --(schema.Image, MONO8, host uint8 {H, W})--> HolovizOp layer "scene"  (image)
                --(Tensor, CUDA uint8 {H, W} label mask)---> HolovizOp layer "labels" (LUT)

This is the Python port of ``../cpp``. SceneSource renders three moving shapes with numpy: a disc
that circles the center, a bar that slides left and right, and a ring that pulses. The "scene"
output is a grayscale image of the shapes. The "labels" output is a segmentation-style mask that
CuPy copies into CUDA device memory: 0 for background and 1, 2, or 3 for the disc, the bar, and
the ring. The ``LutLayer`` maps each label to a palette color, draws label 0 as transparent, and
blends the colors over the image at the layer opacity.
"""

import argparse
import importlib
import math
import signal
import sys
from dataclasses import dataclass

import numpy as np
from holoscan_visualization.operators import (
    HolovizOp,
    ImageFormat,
    ImageLayer,
    LayerTrigger,
    LutLayer,
    WindowSink,
)

import holoscan as hs
from holoscan.schema import Image
from holoscan.schema.image import ColorSpace, ImageEncoding

WIDTH = 320
HEIGHT = 240
WINDOW_WIDTH = 960
WINDOW_HEIGHT = 720
USAGE = "usage: lut_layer_example.py [--seconds N] [--fps N] [--opacity A] [--device D]"
# Mirrors the C++ kMaxFps and kMaxSeconds: `seconds * fps` must fit an unsigned 64-bit count.
MAX_FPS = 1000
MAX_SECONDS = (2**64 - 1) // MAX_FPS
SKIP_EXIT_CODE = 77
NO_WINDOW_ROUTE = "[holoviz] No window system route"

# Labels of the mask. Each value indexes the LUT layer's palette.
BACKGROUND, DISC, BAR, RING = 0, 1, 2, 3
# One straight RGBA color per label. Label 0 is fully transparent, so the image shows through the
# background; the layer opacity scales the alpha of every entry.
PALETTE = (
    (0.0, 0.0, 0.0, 0.0),  # BACKGROUND
    (1.0, 0.35, 0.2, 1.0),  # DISC
    (0.2, 0.9, 0.3, 1.0),  # BAR
    (0.25, 0.5, 1.0, 1.0),  # RING
)
# Gray level of each shape in the scene image.
SHAPE_LEVEL = np.array([0, 200, 160, 120], dtype=np.uint8)


class UnavailableError(RuntimeError):
    """An optional prerequisite is absent, so the example cannot run."""


def load_cupy():
    """Import CuPy, which copies the label mask into CUDA memory, without hiding broken installs."""
    try:
        return importlib.import_module("cupy")
    except ModuleNotFoundError as error:
        if error.name == "cupy":
            raise UnavailableError("CuPy is not installed") from error
        raise


class SceneSource(hs.Operator):
    """Clock-driven source of a grayscale scene (host) and its label mask (CUDA device memory)."""

    scene = hs.Output("scene", Image)
    labels = hs.Output("labels", hs.payload.Tensor)
    fps = hs.Param(30, range=(1, MAX_FPS))
    # Frames = seconds * fps, after which the source completes; zero leaves it unbounded.
    seconds = hs.Param(0, range=(0, MAX_SECONDS))
    device = hs.Param(0, range=(0, 2**31 - 1))

    def setup(self, spec: hs.OperatorSpec) -> None:
        """Declare the pooled host image output and the pooled CUDA mask output."""
        spec.output(self.scene).produces_tensor(
            hs.tensor.OutputSpec(
                storage="runtime_pool",
                memory_kind=hs.tensor.MemoryKind.HOST,
                dtype=hs.tensor.DLDataType(hs.tensor.DLDataTypeCode.DLUINT, 8, 1),
                rank=2,
                transfer=hs.tensor.TensorTransferPolicy(
                    foreign_emit_policy=hs.tensor.InterfaceTensorEmitPolicy.COPY_IF_NEEDED
                ),
            ),
            hs.tensor.byte_span(WIDTH * HEIGHT),
            field="data",
        )
        # A LUT layer reads its index tensor from CUDA device or managed memory.
        spec.output(self.labels).produces_tensor(
            hs.tensor.OutputSpec(
                storage="runtime_pool",
                memory_kind=hs.tensor.MemoryKind.CUDA_DEVICE,
                dtype=hs.tensor.DLDataType(hs.tensor.DLDataTypeCode.DLUINT, 8, 1),
                rank=2,
            ),
            hs.tensor.byte_span(WIDTH * HEIGHT),
        )

    def contract(self) -> hs.Contract:
        """Tick at the configured frame rate and, with --seconds, complete after its frames."""
        result = hs.Contract().trigger(hs.OnClock(period=hs.time.ns(1_000_000_000 // self.fps)))
        if self.seconds:
            result = result.complete_after(self.seconds * self.fps)
        return result

    def start(self) -> None:
        """Load CuPy and precompute the pixel centers and the background gradient once."""
        self.cupy = load_cupy()
        self.frame_index = 0
        y, x = np.indices((HEIGHT, WIDTH), dtype=np.float32)
        self.px = x + np.float32(0.5)
        self.py = y + np.float32(0.5)
        self.center_distance = np.hypot(self.px - WIDTH / 2.0, self.py - HEIGHT / 2.0)
        self.gradient = (30 + 50 * np.arange(HEIGHT, dtype=np.uint32) // HEIGHT).astype(np.uint8)

    def compute(self, context: hs.ExecutionContext) -> None:
        """Render one frame with the same shapes as the C++ ``label_at()`` and publish both."""
        labels = self.render_labels(self.frame_index)
        self.frame_index += 1
        self.emit_labels(context, labels)

        pixels = np.where(labels == BACKGROUND, self.gradient[:, None], SHAPE_LEVEL[labels])
        self.scene.emit(
            Image(
                height=HEIGHT,
                width=WIDTH,
                encoding=ImageEncoding.MONO8,
                color_space=ColorSpace.UNSPECIFIED,
                data=hs.Tensor.as_tensor(np.ascontiguousarray(pixels, dtype=np.uint8)),
            ),
            options=hs.EmitOptions(capture_time=context.activation_time),
        )

    def render_labels(self, frame_index: int) -> np.ndarray:
        """Return one frame's uint8 label mask; the disc covers the bar, which covers the ring."""
        phase = (frame_index % 600) / 600.0 * 2.0 * math.pi
        center_x, center_y = WIDTH / 2.0, HEIGHT / 2.0
        labels = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)

        ring_radius = 0.2 * HEIGHT * (1.0 + 0.2 * math.sin(3.0 * phase))
        labels[np.abs(self.center_distance - ring_radius) <= 0.04 * HEIGHT] = RING

        bar_x = center_x + 0.35 * WIDTH * math.sin(2.0 * phase)
        bar = (np.abs(self.px - bar_x) <= 0.05 * WIDTH) & (
            np.abs(self.py - center_y) <= 0.3 * HEIGHT
        )
        labels[bar] = BAR

        disc_dx = self.px - (center_x + 0.3 * WIDTH * math.cos(phase))
        disc_dy = self.py - (center_y + 0.3 * HEIGHT * math.sin(phase))
        labels[disc_dx * disc_dx + disc_dy * disc_dy <= (0.12 * HEIGHT) ** 2] = DISC
        return labels

    def emit_labels(self, context: hs.ExecutionContext, labels: np.ndarray) -> None:
        """Copy the host mask into a CUDA tensor loan on the activation stream; emit on exit."""
        cupy = self.cupy
        with (
            cupy.cuda.Device(self.device),
            self.labels.allocate_tensor(shape=(HEIGHT, WIDTH), dtype="uint8") as loan,
        ):
            # The activation stream implements the CUDA stream protocol (__cuda_stream__).
            stream = cupy.cuda.Stream.from_external(context.stream())
            tensor = loan.tensor
            # UnownedMemory keeps the Tensor alive but neither frees nor recycles the pool buffer.
            memory = cupy.cuda.UnownedMemory(
                tensor.data, tensor.nbytes, owner=tensor, device_id=self.device
            )
            mask = cupy.ndarray(
                (HEIGHT, WIDTH), dtype=cupy.uint8, memptr=cupy.cuda.MemoryPointer(memory, 0)
            )
            mask.set(labels, stream=stream)


@dataclass(frozen=True, kw_only=True)
class Arguments:
    """Parsed command line, mirroring the C++ ``Arguments`` struct."""

    seconds: int  # --seconds: frames = seconds * fps (0: run until Ctrl-C)
    fps: int
    opacity: float
    device: int


class _Parser(argparse.ArgumentParser):
    """Report malformed arguments the way the C++ example does and exit with status 1."""

    def error(self, message: str) -> None:
        prefix, separator, detail = message.partition(": ")
        if prefix.startswith("argument ") and separator and detail.startswith("invalid "):
            message = detail
        print(message, file=sys.stderr)
        print(USAGE, file=sys.stderr)
        sys.exit(1)


def _seconds(text: str) -> int:
    if not text.isdigit() or int(text) > MAX_SECONDS:
        raise argparse.ArgumentTypeError(
            f"invalid --seconds value: '{text}' (expected a nonnegative integer)"
        )
    return int(text)


def _fps(text: str) -> int:
    if not text.isdigit() or not 1 <= int(text) <= MAX_FPS:
        raise argparse.ArgumentTypeError(f"invalid --fps value: '{text}' (expected 1..1000)")
    return int(text)


def _opacity(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(
            f"invalid --opacity value: '{text}' (expected a number in [0, 1])"
        )
    return value


def _device(text: str) -> int:
    if not text.isdigit() or int(text) > 2**31 - 1:
        raise argparse.ArgumentTypeError(
            f"invalid --device value: '{text}' (expected a nonnegative CUDA device ordinal)"
        )
    return int(text)


def parse_arguments(argv: list[str]) -> Arguments:
    """Parse the command line with the same options and diagnostics as the C++ example."""
    parser = _Parser(
        prog="lut_layer_example.py",
        usage=USAGE,
        description=__doc__.split("\n\n")[0],
        allow_abbrev=False,
    )
    parser.add_argument("--seconds", type=_seconds, default=0, metavar="N")
    parser.add_argument("--fps", type=_fps, default=30, metavar="N")
    parser.add_argument("--opacity", type=_opacity, default=0.5, metavar="A")
    parser.add_argument("--device", type=_device, default=0, metavar="D")
    args = parser.parse_args(argv)
    return Arguments(seconds=args.seconds, fps=args.fps, opacity=args.opacity, device=args.device)


def build_graph(arguments: Arguments) -> hs.Graph:
    """Compose source -> HolovizOp with an image layer and a LUT layer drawn over it."""
    graph = hs.Graph("lut-layer-example", default_clock=hs.RealtimeClock)
    source = graph.op(
        SceneSource,
        "source",
        fps=arguments.fps,
        seconds=arguments.seconds,
        device=arguments.device,
    )

    # Layers draw in declaration order, so the LUT layer composites over the image layer.
    visualizer = HolovizOp(
        graph,
        "holoviz",
        layers=[
            ImageLayer(
                port_name="scene",
                format=ImageFormat.R8_UNORM,
                max_width=WIDTH,
                max_height=HEIGHT,
            ),
            LutLayer(
                port_name="labels",
                max_width=WIDTH,
                max_height=HEIGHT,
                color_lut=PALETTE,
                opacity=arguments.opacity,
            ),
        ],
        sink=WindowSink(
            title="lut_layer_example (Python)", width=WINDOW_WIDTH, height=WINDOW_HEIGHT
        ),
        trigger=LayerTrigger(layer="labels"),
    )
    # Depth-1 "latest frame" mailboxes never backpressure the source while the window starts up.
    graph.add_flow(
        source.scene, visualizer.scene, queue_policy=hs.QueuePolicy.DROP_OLDEST, queue_depth=1
    )
    graph.add_flow(
        source.labels, visualizer.labels, queue_policy=hs.QueuePolicy.DROP_OLDEST, queue_depth=1
    )
    graph.partition("display").add(visualizer)
    graph.auto_partition_remaining()
    return graph


def compile_options(arguments: Arguments) -> hs.CompileOptions:
    """Place the CUDA mask pool on the device that drives the window."""
    deployment = hs.execution.DeploymentBinding()
    deployment.bind_tensor_output_device(
        operator_path="source",
        output_port="labels",
        device=hs.execution.DeviceId(arguments.device),
    )
    return hs.CompileOptions(deployment=deployment)


def display_unavailable(session) -> bool:
    """Recognize only visualizer startup failures caused by an absent window route."""
    if not session.diagnostics:
        return False
    for diagnostic in session.diagnostics:
        if diagnostic.token != "RUNTIME_LIFECYCLE_CALLBACK_FAILED":
            return False
        detail = diagnostic.detail
        if (
            detail is None
            or detail.stage is not hs.lifecycle.LifecycleStage.START
            or detail.operator_path != "holoviz"
        ):
            return False
        error = detail.error
        if (
            error is None
            or error.code is not hs.errors.ErrorCode.NOT_FOUND
            or NO_WINDOW_ROUTE not in error.message
        ):
            return False
    return True


def _raise_interrupt(_signum: int, _frame: object) -> None:
    raise KeyboardInterrupt


def main(argv: list[str]) -> int:
    """Run the example until Ctrl-C, SIGTERM, or the --seconds frame count completes."""
    arguments = parse_arguments(argv)
    try:
        load_cupy()
    except UnavailableError as error:
        print(f"{error}; skipping")
        return SKIP_EXIT_CODE
    signal.signal(signal.SIGTERM, _raise_interrupt)

    plan = hs.compile(build_graph(arguments), compile_options(arguments))
    if not plan:
        print(plan.json(), file=sys.stderr)
        return 1

    with hs.run_async(plan) as session:
        try:
            while not session.wait(timeout=0.05):
                pass
        except KeyboardInterrupt:
            session.request_stop()
        session.wait()

    if session.diagnostics and display_unavailable(session):
        print("no display available; skipping")
        return SKIP_EXIT_CODE

    for diagnostic in session.diagnostics:
        detail = diagnostic.detail
        message = detail.error.message if detail is not None and detail.error else ""
        print(f"diagnostic: {diagnostic.token}: {message}", file=sys.stderr)
    if session.termination is not hs.RunTermination.COMPLETED or session.diagnostics:
        print(
            f"lut_layer_example: run ended with termination={session.termination.name}"
            f" diagnostics={len(session.diagnostics)}",
            file=sys.stderr,
        )
        return 2
    print("lut_layer_example complete")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
