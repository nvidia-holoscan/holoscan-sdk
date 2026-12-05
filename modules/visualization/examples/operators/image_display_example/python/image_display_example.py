# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Show frames full screen on an exclusive display with DirectDisplayOp, or in a window.

The Python twin of ``../cpp/image_display_example.cpp``::

    CyclingSource --(holoscan.schema.Image, CUDA, 8 encodings)-->
        DirectDisplayOp | WindowDisplayOp | FullscreenWindowDisplayOp

No operator takes a layer or format declaration: each reads every frame's encoding and size,
keeps one GPU texture set per combination it has seen, and stretches the frame over the display,
over a desktop window with ``--window``, or over a whole monitor with ``--fullscreen``.
The source renders the same test pattern as the C++ example (the kernel below is the C++ one,
compiled with CuPy) in every accepted encoding at two sizes, switching every ``--phase-seconds``.

Needs CuPy (``cupy-cuda13x``) and, without ``--window`` or ``--fullscreen``, a display no
compositor owns; see the example README.
"""

from __future__ import annotations

import argparse
import sys
from datetime import timedelta

from holoscan_visualization.operators import (
    DirectDisplayOp,
    FullscreenWindowDisplayOp,
    WindowDisplayOp,
)

import holoscan as hs
from holoscan.schema import Image
from holoscan.schema.image import ColorSpace, ImageEncoding, ImagePlaneLayout

try:
    import cupy as cp
except ImportError:  # reported by main() after argument validation
    cp = None

WIDTH = 1280
HEIGHT = 720
MAX_FPS = 1000
MAX_U32 = 2**32 - 1
MODE_HINT = "expected a nonnegative integer; 0 = largest/fastest"
PRESENT_MODES = ("auto", "fifo", "fifo_latest_ready", "mailbox", "immediate", "fifo_relaxed")

BYTE_DTYPE = hs.tensor.DLDataType(hs.tensor.DLDataTypeCode.DLUINT, 8, 1)

# (encoding, bytes per pixel of the uint8 {rows, width, bytes} view), in the C++ example's order.
ENCODINGS = (
    (ImageEncoding.RGBA8, 4),
    (ImageEncoding.BGRA8, 4),
    (ImageEncoding.RGB8, 3),
    (ImageEncoding.RGBA16, 8),
    (ImageEncoding.MONO8, 1),
    (ImageEncoding.MONO16, 2),
    (ImageEncoding.YUYV, 2),
    (ImageEncoding.NV12, 1),
)
LARGEST_BYTES_PER_PIXEL = 8

# The C++ example's render kernel (cycling_source.cu). The encoding arrives as its integer
# ImageEncoding value; the enum below gives the kernel the same names.
KERNEL_ENCODINGS = (
    "enum : unsigned int {\n"
    + "".join(f"  k{encoding.name} = {int(encoding)}u,\n" for encoding, _ in ENCODINGS)
    + "};\n"
)
KERNEL_SOURCE = (
    KERNEL_ENCODINGS
    + r"""

// The pattern as linear-in-code RGB in [0, 1]: a hue sweep across, darkening downwards, with a
// white bar moving left to right.
__device__ float3 pattern(unsigned int x, unsigned int y, unsigned int width, unsigned int height,
                          unsigned int frame) {
  const unsigned int bar_x = (frame * 4u) % width;
  if (x >= bar_x && x < bar_x + width / 64u + 2u) {
    return make_float3(1.0f, 1.0f, 1.0f);
  }
  const float hue = (float)x / (float)width * 6.0f;
  const float value = 1.0f - 0.75f * (float)y / (float)height;
  const float r = fminf(fmaxf(fabsf(hue - 3.0f) - 1.0f, 0.0f), 1.0f);
  const float g = fminf(fmaxf(2.0f - fabsf(hue - 2.0f), 0.0f), 1.0f);
  const float b = fminf(fmaxf(2.0f - fabsf(hue - 4.0f), 0.0f), 1.0f);
  return make_float3(r * value, g * value, b * value);
}

__device__ unsigned char unorm8(float v) {
  return (unsigned char)(fminf(fmaxf(v, 0.0f), 1.0f) * 255.0f + 0.5f);
}

__device__ unsigned short unorm16(float v) {
  return (unsigned short)(fminf(fmaxf(v, 0.0f), 1.0f) * 65535.0f + 0.5f);
}

__device__ void store16(unsigned char* dst, unsigned short value) {
  dst[0] = (unsigned char)(value & 0xFFu);  // little endian
  dst[1] = (unsigned char)(value >> 8u);
}

// BT.709 luma and limited-range Y/Cb/Cr codes for a pixel.
struct YCbCr {
  float luma;
  unsigned char y;
  unsigned char cb;
  unsigned char cr;
};

__device__ YCbCr to_ycbcr(float3 c) {
  const float luma = 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
  const float cb = (c.z - luma) / 1.8556f;
  const float cr = (c.x - luma) / 1.5748f;
  YCbCr result;
  result.luma = luma;
  result.y = (unsigned char)(16.0f + 219.0f * luma + 0.5f);
  result.cb = (unsigned char)(128.0f + 224.0f * cb + 0.5f);
  result.cr = (unsigned char)(128.0f + 224.0f * cr + 0.5f);
  return result;
}

extern "C" __global__ void render(unsigned char* dst, unsigned int encoding, unsigned int width,
                                  unsigned int height, unsigned int bytes_per_pixel,
                                  unsigned int frame) {
  const unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) {
    return;
  }
  const float3 c = pattern(x, y, width, height, frame);
  unsigned char* p = dst + ((size_t)y * width + x) * bytes_per_pixel;
  switch (encoding) {
    case kRGBA8:
      p[0] = unorm8(c.x);
      p[1] = unorm8(c.y);
      p[2] = unorm8(c.z);
      p[3] = 255u;
      break;
    case kBGRA8:
      p[0] = unorm8(c.z);
      p[1] = unorm8(c.y);
      p[2] = unorm8(c.x);
      p[3] = 255u;
      break;
    case kRGB8:
      p[0] = unorm8(c.x);
      p[1] = unorm8(c.y);
      p[2] = unorm8(c.z);
      break;
    case kRGBA16:
      store16(p, unorm16(c.x));
      store16(p + 2, unorm16(c.y));
      store16(p + 4, unorm16(c.z));
      store16(p + 6, 65535u);
      break;
    case kMONO8:
      p[0] = unorm8(to_ycbcr(c).luma);
      break;
    case kMONO16:
      store16(p, unorm16(to_ycbcr(c).luma));
      break;
    case kYUYV: {
      // Y0 Cb Y1 Cr: each pixel stores its own luma; chroma comes from the even pixel of a pair.
      const YCbCr own = to_ycbcr(c);
      const YCbCr pair = to_ycbcr(pattern(x & ~1u, y, width, height, frame));
      p[0] = own.y;
      p[1] = (x & 1u) == 0u ? pair.cb : pair.cr;
      break;
    }
    case kNV12: {
      // Y plane: one byte per pixel. UV plane (after `height` rows): one Cb/Cr pair per 2x2 block.
      const YCbCr own = to_ycbcr(c);
      p[0] = own.y;
      if ((x & 1u) == 0u && (y & 1u) == 0u) {
        unsigned char* uv = dst + (size_t)height * width + (size_t)(y / 2u) * width + x;
        uv[0] = own.cb;
        uv[1] = own.cr;
      }
      break;
    }
    default:
      break;
  }
}
"""
)
BLOCK = (16, 16, 1)


class CyclingSource(hs.Operator):
    """Render one animated pattern in every encoding DirectDisplayOp accepts, at two sizes.

    Every frame is a ``holoscan.schema.Image`` over a ``uint8 {rows, width, bytes_per_pixel}``
    CUDA tensor (the byte view each encoding admits). YUV frames are BT.709 limited range and say
    so in ``color_space``. Phase *p* shows encoding ``p % 8`` at 1280x720 on even passes through
    the list and at 640x360 on odd ones, so the first two passes fill DirectDisplayOp's texture
    cache with 16 entries and later passes reuse them.
    """

    frame = hs.Output("frame", Image)
    period = hs.Param(timedelta(seconds=1 / 60), description="Emission period.")
    phase_frames = hs.Param(120, range=(1, 2**62), description="Frames per combination.")
    frame_limit = hs.Param(0, range=(0, 2**62), description="Frames before completing; 0 = none.")

    def setup(self, spec):
        spec.output(self.frame).produces_tensor(
            hs.tensor.OutputSpec(
                storage=hs.tensor.OutputStorage.RUNTIME_POOL,
                memory_kind=hs.tensor.MemoryKind.CUDA_DEVICE,
                dtype=BYTE_DTYPE,
                rank=3,
            ),
            hs.tensor.byte_span(WIDTH * HEIGHT * LARGEST_BYTES_PER_PIXEL),
            field="data",
        ).produces_field("encoding", [encoding for encoding, _ in ENCODINGS])

    def contract(self):
        contract = hs.Contract().trigger(hs.OnClock(period=self.period))
        if self.frame_limit:
            contract.complete_after(self.frame_limit)
        return contract

    def start(self):
        self._render = cp.RawKernel(KERNEL_SOURCE, "render")
        self._frame_index = 0

    def compute(self, ctx):
        phase = self._frame_index // self.phase_frames
        encoding, bytes_per_pixel = ENCODINGS[phase % len(ENCODINGS)]
        small = (phase // len(ENCODINGS)) % 2 == 1
        width = WIDTH // 2 if small else WIDTH
        height = HEIGHT // 2 if small else HEIGHT
        nv12 = encoding == ImageEncoding.NV12
        if self._frame_index % self.phase_frames == 0:
            print(f"CyclingSource: now showing {encoding.name} {width}x{height}", flush=True)

        yuv = nv12 or encoding == ImageEncoding.YUYV
        plane_layouts = []
        if nv12:
            luma = width * height
            plane_layouts = [
                ImagePlaneLayout(offset_bytes=0, row_stride_bytes=width, size_bytes=luma),
                ImagePlaneLayout(offset_bytes=luma, row_stride_bytes=width, size_bytes=luma // 2),
            ]
        descriptor = Image(
            height=height,
            width=width,
            encoding=encoding,
            color_space=ColorSpace.REC709 if yuv else ColorSpace.UNSPECIFIED,
            plane_layouts=plane_layouts,
        )
        rows = height + height // 2 if nv12 else height
        request = hs.tensor.LoanRequest(shape=(rows, width, bytes_per_pixel), dtype=BYTE_DTYPE)

        # The loan's CUDA writer is opened on the activation stream; entering ctx.stream() makes
        # it CuPy's current stream, so the kernel is ordered with the publication.
        with (
            ctx.stream(),
            self.frame.allocate_tensors(
                descriptor,
                {"data": request},
                options=hs.EmitOptions(capture_time=ctx.activation_time),
            ) as loan,
        ):
            # View the loan's device memory in place; the loan owns it and publishes it on exit.
            tensor = loan.tensors["data"]
            memory = cp.cuda.UnownedMemory(tensor.data, tensor.nbytes, owner=tensor)
            destination = cp.ndarray(
                (rows, width, bytes_per_pixel), cp.uint8, cp.cuda.MemoryPointer(memory, 0)
            )
            grid = ((width + BLOCK[0] - 1) // BLOCK[0], (height + BLOCK[1] - 1) // BLOCK[1], 1)
            self._render(
                grid,
                BLOCK,
                (
                    destination,
                    cp.uint32(int(encoding)),
                    cp.uint32(width),
                    cp.uint32(height),
                    cp.uint32(bytes_per_pixel),
                    cp.uint32(self._frame_index & 0xFFFFFFFF),
                ),
            )
        self._frame_index += 1


def fail(parser: argparse.ArgumentParser, option: str, text: str, hint: str) -> None:
    """Reject one option value with the same diagnostic as the C++ example, then exit 1."""

    print(f"invalid --{option} value: '{text}' ({hint})", file=sys.stderr)
    parser.print_usage(sys.stderr)
    raise SystemExit(1)


def parse_nonnegative(text: str) -> int | None:
    """Parse the whole of ``text`` as a nonnegative decimal integer, or return None."""

    return int(text) if text.isdecimal() and text.isascii() else None


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Show frames on an exclusive display.")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--window", action="store_true", help="show frames in a desktop window")
    target.add_argument("--display", default="", metavar="NAME", help="DRM connector substring")
    target.add_argument(
        "--fullscreen",
        nargs="?",
        const="",
        default=None,
        metavar="MONITOR",
        help="show frames in a fullscreen window on a monitor (empty = primary)",
    )
    parser.add_argument("--width", default="0", metavar="W", help="display mode width; 0 = largest")
    parser.add_argument("--height", default="0", metavar="H", help="mode height; 0 = largest")
    parser.add_argument("--hz", default="0", metavar="R", help="refresh rate; 0 = fastest")
    parser.add_argument(
        "--present-mode", default="auto", metavar="MODE", help="|".join(PRESENT_MODES)
    )
    parser.add_argument("--seconds", default="0", metavar="N", help="0 runs until Ctrl-C")
    parser.add_argument("--phase-seconds", default="2", metavar="N", help="time per combination")
    parser.add_argument("--fps", default="60", metavar="N", help="source frame rate, 1..1000")
    parser.add_argument("--device", default="0", metavar="D", help="CUDA device ordinal")
    arguments = parser.parse_args()

    if arguments.present_mode not in PRESENT_MODES:
        fail(parser, "present-mode", arguments.present_mode, "expected " + ", ".join(PRESENT_MODES))
    for option, attribute, minimum, maximum, hint in (
        ("seconds", "seconds", 0, None, "expected a nonnegative integer"),
        ("phase-seconds", "phase_seconds", 1, None, "expected a positive integer"),
        ("fps", "fps", 1, MAX_FPS, "expected 1..1000"),
        ("device", "device", 0, None, "expected a nonnegative CUDA device ordinal"),
        ("width", "width", 0, MAX_U32, MODE_HINT),
        ("height", "height", 0, MAX_U32, MODE_HINT),
        ("hz", "hz", 0, MAX_U32, MODE_HINT),
    ):
        text = getattr(arguments, attribute)
        value = parse_nonnegative(text)
        if value is None or value < minimum or (maximum is not None and value > maximum):
            fail(parser, option, text, hint)
        setattr(arguments, attribute, value)
    if arguments.fullscreen is not None and bool(arguments.width) != bool(arguments.height):
        print(
            "--fullscreen needs both --width and --height, or neither to keep the monitor's"
            " current resolution",
            file=sys.stderr,
        )
        parser.print_usage(sys.stderr)
        raise SystemExit(1)
    if arguments.window and (arguments.width or arguments.height or arguments.hz):
        print(
            "--window shows a window; it cannot be combined with --width, --height, or --hz",
            file=sys.stderr,
        )
        parser.print_usage(sys.stderr)
        raise SystemExit(1)
    return arguments


def build_graph(arguments: argparse.Namespace) -> hs.Graph:
    graph = hs.Graph("image-display-example")
    source = graph.op(
        CyclingSource,
        "source",
        period=timedelta(seconds=1 / arguments.fps),
        phase_frames=arguments.phase_seconds * arguments.fps,
        frame_limit=arguments.seconds * arguments.fps,
    )
    # The whole configuration: where frames go, and how they reach it.
    if arguments.fullscreen is not None:
        # Zeros keep the monitor's current video mode; ESC closes the window and ends the run.
        display = FullscreenWindowDisplayOp(
            graph,
            "display",
            display_name=arguments.fullscreen,
            width=arguments.width,
            height=arguments.height,
            refresh_hz=arguments.hz,
            present_mode=arguments.present_mode,
        )
    elif arguments.window:
        # A 0 x 0 size selects the default window size; closing the window ends the run.
        display = WindowDisplayOp(
            graph, "display", title="image_display_example", present_mode=arguments.present_mode
        )
    else:
        # Each mode value left at 0 selects the largest resolution or the fastest refresh rate.
        display = DirectDisplayOp(
            graph,
            "display",
            display_name=arguments.display,
            width=arguments.width,
            height=arguments.height,
            refresh_hz=arguments.hz,
            present_mode=arguments.present_mode,
        )
    # Depth-1 "latest frame" mailbox: a blocked present costs one stale frame, never a backlog.
    graph.add_flow(
        source.frame, display.input, queue_policy=hs.QueuePolicy.DROP_OLDEST, queue_depth=1
    )
    graph.partition("display").add(display)
    graph.auto_partition_remaining()
    graph.set_default_clock(graph.add_clock(hs.RealtimeClock, "clock"))
    return graph


def main() -> int:
    arguments = parse_arguments()
    if cp is None:
        print("image_display_example: CuPy is required (cupy-cuda13x)", file=sys.stderr)
        return 1

    # CUDA tensor pools must be placed explicitly; compile rejects an implicit device 0.
    options = hs.CompileOptions()
    options.deployment.bind_tensor_output_device(
        operator_path="source",
        output_port="frame",
        device=hs.execution.DeviceId(arguments.device),
    )
    plan = hs.compile(build_graph(arguments), options)
    if not plan:
        print(plan.json(), file=sys.stderr)
        return 1

    # Ctrl-C requests a cooperative stop (status 2, like the C++ example); with --seconds the
    # source completes after seconds * fps frames and the run ends on its own.
    with hs.run_async(plan) as session:
        try:
            session.wait()
        except KeyboardInterrupt:
            session.request_stop()
            session.wait()
    if session.diagnostics or session.termination not in (
        hs.RunTermination.COMPLETED,
        hs.RunTermination.REQUESTED_COMPLETED,
    ):
        for diagnostic in session.diagnostics:
            print(f"run failed: {diagnostic.token}", file=sys.stderr)
        print(
            f"image_display_example: run ended with status {session.termination.name}",
            file=sys.stderr,
        )
        return 2
    print("image_display_example complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
