# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Alpha-blend N animated layers in CUDA with CompositorOp and show the result in a window.

The Python twin of ``../cpp/compositor_example.cpp``::

    LayerSource --layer_0 .. layer_<N-1>--> CompositorOp --output--> WindowDisplayOp
                                                    (or DirectDisplayOp with --display)

Every layer is an RGBA8 CUDA image with straight alpha, published with one capture time.
CompositorOp fires once per layer_0 frame and draws the freshest sample of every other layer on
top. The layer patterns come from the C++
example's kernel, compiled with CuPy. With ``--display`` DirectDisplayOp presents directly on a
display no compositor owns instead of in a window. With ``--headless`` a frame counter replaces
the display, so the pipeline runs without one.

Needs CuPy (``cupy-cuda13x``); see the example README.
"""

from __future__ import annotations

import argparse
import contextlib
import sys
from datetime import timedelta

from holoscan_visualization.operators import CompositorOp, DirectDisplayOp, WindowDisplayOp

import holoscan as hs
from holoscan.schema import Image
from holoscan.schema.image import ImageEncoding

try:
    import cupy as cp
except ImportError:  # reported by main() after argument validation
    cp = None

WIDTH = 1280
HEIGHT = 720
MAX_LAYERS = 32
MAX_FPS = 1000
BLOCK = (16, 16, 1)

RGBA_DTYPE = hs.tensor.DLDataType(hs.tensor.DLDataTypeCode.DLUINT, 8, 1)

# The C++ example's layer kernel (layer_source.cu); keep the two copies identical.
KERNEL_SOURCE = r"""
__device__ float smooth_step(float edge0, float edge1, float x) {
  const float t = fminf(fmaxf((x - edge0) / (edge1 - edge0), 0.0f), 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

__device__ float3 hue(float h) {
  h = (h - floorf(h)) * 6.0f;
  return make_float3(fminf(fmaxf(fabsf(h - 3.0f) - 1.0f, 0.0f), 1.0f),
                     fminf(fmaxf(2.0f - fabsf(h - 2.0f), 0.0f), 1.0f),
                     fminf(fmaxf(2.0f - fabsf(h - 4.0f), 0.0f), 1.0f));
}

__device__ unsigned char unorm8(float v) {
  return (unsigned char)(fminf(fmaxf(v, 0.0f), 1.0f) * 255.0f + 0.5f);
}

extern "C" __global__ void render_layer(unsigned char* dst, unsigned int width,
                                        unsigned int height, unsigned int layer,
                                        unsigned int frame) {
  const unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) {
    return;
  }
  const float u = ((float)x + 0.5f) / (float)width;
  const float v = ((float)y + 0.5f) / (float)height;
  const float aspect = (float)width / (float)height;
  const float t = (float)frame / 60.0f;
  const float pixel = 1.0f / (float)height;
  float3 color = make_float3(0.0f, 0.0f, 0.0f);
  float alpha = 0.0f;

  if (layer == 0u) {
    // Opaque background: a slow teal-to-indigo wave.
    const float wave = 0.5f + 0.5f * __sinf(6.2831853f * (u * 0.8f + v * 0.3f + t * 0.05f));
    color = make_float3(0.08f + 0.10f * wave, 0.20f + 0.25f * (1.0f - v), 0.35f + 0.35f * wave);
    alpha = 1.0f;
  } else if (layer == 1u) {
    // Three translucent discs orbiting the centre; where they overlap the nearest one wins.
    for (int i = 0; i < 3; ++i) {
      const float phase = t * 0.4f + (float)i * 2.0943951f;
      const float cx = 0.5f + 0.25f * __cosf(phase);
      const float cy = 0.5f + 0.25f * __sinf(phase);
      const float d = sqrtf((u - cx) * (u - cx) * aspect * aspect + (v - cy) * (v - cy));
      const float coverage = 1.0f - smooth_step(0.16f - pixel, 0.16f + pixel, d);
      const float a = 0.65f * coverage;
      if (a > alpha) {
        alpha = a;
        color = hue((float)i / 3.0f);
      }
    }
  } else if (layer == 2u) {
    // HUD: a dark translucent band with a sweeping marker, and a thin frame border.
    const float border = 4.0f * pixel;
    if (u * aspect < border || (1.0f - u) * aspect < border || v < border || 1.0f - v < border) {
      color = make_float3(1.0f, 1.0f, 1.0f);
      alpha = 0.4f;
    } else if (v > 0.82f && v < 0.94f) {
      const float sweep = 0.05f + 0.9f * (0.5f + 0.5f * __sinf(t * 1.5f));
      if (fabsf(u - sweep) < 0.012f) {
        color = make_float3(1.0f, 0.6f, 0.1f);
        alpha = 0.9f;
      } else {
        color = make_float3(0.02f, 0.02f, 0.05f);
        alpha = 0.55f;
      }
    }
  } else {
    // Faint diagonal stripes, a different hue and speed per extra layer.
    const float k = (float)(layer - 3u);
    const float s = (u * aspect + v) * 6.0f + t * (0.3f + 0.1f * k) + k * 0.37f;
    if (s - floorf(s) < 0.12f) {
      color = hue(0.13f * k + 0.1f);
      alpha = 0.3f;
    }
  }

  unsigned char* out = dst + ((size_t)y * width + x) * 4u;
  out[0] = unorm8(color.x);
  out[1] = unorm8(color.y);
  out[2] = unorm8(color.z);
  out[3] = unorm8(alpha);
}
"""

# Composited frames seen by the --headless counter.
frames_counted = 0


class _LayerSourceBase(hs.Operator):
    """Render ``layer_count`` animated RGBA8 layers and publish all with one capture time.

    Output ports are created per layer by :func:`make_layer_source`; see the C++ ``LayerSource``
    for the layer contents.
    """

    layer_count = 0
    period = hs.Param(timedelta(seconds=1 / 60), description="Emission period.")
    frame_limit = hs.Param(0, range=(0, 2**62), description="Frames before completing; 0 = none.")

    def setup(self, spec):
        for index in range(self.layer_count):
            spec.output(getattr(self, f"layer_{index}")).produces_tensor(
                hs.tensor.OutputSpec(
                    storage=hs.tensor.OutputStorage.RUNTIME_POOL,
                    memory_kind=hs.tensor.MemoryKind.CUDA_DEVICE,
                    dtype=RGBA_DTYPE,
                    rank=3,
                ),
                hs.tensor.byte_span(WIDTH * HEIGHT * 4),
                field="data",
            )

    def contract(self):
        contract = hs.Contract().trigger(hs.OnClock(period=self.period))
        if self.frame_limit:
            contract.complete_after(self.frame_limit)
        return contract

    def start(self):
        self._render = cp.RawKernel(KERNEL_SOURCE, "render_layer")
        self._frame_index = 0

    def compute(self, ctx):
        # One capture time for every layer, so CompositorOp's freshness window admits all of them.
        options = hs.EmitOptions(capture_time=ctx.activation_time)
        descriptor = Image(height=HEIGHT, width=WIDTH, encoding=ImageEncoding.RGBA8)
        request = hs.tensor.LoanRequest(shape=(HEIGHT, WIDTH, 4), dtype=RGBA_DTYPE)
        grid = ((WIDTH + BLOCK[0] - 1) // BLOCK[0], (HEIGHT + BLOCK[1] - 1) // BLOCK[1], 1)
        # Top layer first, layer_0 last: CompositorOp fires on layer_0, and by then this frame's
        # other layers are already published.
        for index in reversed(range(self.layer_count)):
            port = getattr(self, f"layer_{index}")
            # The loan's CUDA writer is opened on the activation stream; entering ctx.stream()
            # makes it CuPy's current stream, so the kernel is ordered with the publication.
            with (
                ctx.stream(),
                port.allocate_tensors(descriptor, {"data": request}, options=options) as loan,
            ):
                tensor = loan.tensors["data"]
                memory = cp.cuda.UnownedMemory(tensor.data, tensor.nbytes, owner=tensor)
                destination = cp.ndarray(
                    (HEIGHT, WIDTH, 4), cp.uint8, cp.cuda.MemoryPointer(memory, 0)
                )
                self._render(
                    grid,
                    BLOCK,
                    (
                        destination,
                        cp.uint32(WIDTH),
                        cp.uint32(HEIGHT),
                        cp.uint32(index),
                        cp.uint32(self._frame_index & 0xFFFFFFFF),
                    ),
                )
        self._frame_index += 1


def make_layer_source(layer_count: int) -> type[hs.Operator]:
    """Return a LayerSource operator class with output ports ``layer_0`` .. ``layer_<N-1>``."""

    ports = {f"layer_{index}": hs.Output(f"layer_{index}", Image) for index in range(layer_count)}
    return type("LayerSource", (_LayerSourceBase,), {"layer_count": layer_count, **ports})


class FrameCounter(hs.Operator):
    """Counts composited frames in --headless mode, in place of the display."""

    frames = hs.Input("frames", Image)

    def contract(self):
        return hs.Contract().trigger(hs.OnEach(self.frames))

    def compute(self, _ctx):
        global frames_counted
        frames_counted += 1


def fail(parser: argparse.ArgumentParser, option: str, text: str, hint: str) -> None:
    """Reject one option value with the same diagnostic as the C++ example, then exit 1."""

    print(f"invalid --{option} value: '{text}' ({hint})", file=sys.stderr)
    parser.print_usage(sys.stderr)
    raise SystemExit(1)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Alpha-blend N animated layers in CUDA.")
    parser.add_argument("--layers", default="3", metavar="N", help="layers to blend, 1..32")
    parser.add_argument("--seconds", default="0", metavar="N", help="0 runs until stopped")
    parser.add_argument("--frames", default="0", metavar="N", help="frames to render, 0 = no limit")
    parser.add_argument("--fps", default="60", metavar="N", help="source frame rate, 1..1000")
    parser.add_argument("--device", default="0", metavar="D", help="CUDA device ordinal")
    parser.add_argument("--headless", action="store_true", help="count frames, no display")
    parser.add_argument(
        "--display",
        nargs="?",
        const="",
        default=None,
        metavar="NAME",
        help="present directly to a display no compositor owns (DRM connector substring, "
        "e.g. DP-2; empty = the first free display)",
    )
    arguments = parser.parse_args()

    for option, minimum, maximum, hint in (
        ("layers", 1, MAX_LAYERS, "expected 1..32"),
        ("seconds", 0, 86_400, "expected 0..86400"),
        ("frames", 0, None, "expected a nonnegative integer"),
        ("fps", 1, MAX_FPS, "expected 1..1000"),
        ("device", 0, 1023, "expected a CUDA device ordinal"),
    ):
        text = getattr(arguments, option)
        value = int(text) if text.isdecimal() and text.isascii() else None
        if value is None or value < minimum or (maximum is not None and value > maximum):
            fail(parser, option, text, hint)
        setattr(arguments, option, value)
    if arguments.display is not None and arguments.headless:
        print("--display and --headless are mutually exclusive", file=sys.stderr)
        raise SystemExit(1)
    return arguments


def build_graph(arguments: argparse.Namespace) -> hs.Graph:
    graph = hs.Graph("compositor-example")
    source = graph.op(
        make_layer_source(arguments.layers),
        "source",
        period=timedelta(seconds=1 / arguments.fps),
        frame_limit=arguments.frames,
    )
    # The whole configuration: how many layers. layer_0 drives the compositor; every other layer
    # contributes its freshest sample within the default 100 ms max_input_age.
    compositor = CompositorOp(graph, "compositor", input_count=arguments.layers)
    # Side-layer edges must be depth-1 "latest frame" mailboxes, since only this edge shape leaves
    # room for the sample CompositorOp holds; the layer_0 edge stays plain so every frame is
    # composited.
    graph.add_flow(source.layer_0, compositor.input_0)
    for index in range(1, arguments.layers):
        graph.add_flow(
            getattr(source, f"layer_{index}"),
            getattr(compositor, f"input_{index}"),
            queue_policy=hs.QueuePolicy.DROP_OLDEST,
            queue_depth=1,
        )

    if arguments.headless:
        # A plain edge: the counter keeps up, so it sees every composited frame.
        counter = graph.op(FrameCounter, "counter")
        graph.add_flow(compositor.output, counter.frames)
    else:
        if arguments.display is not None:
            # The display runs at its largest resolution and fastest refresh, so a modeset may
            # occur. There is no window, so the run ends with Ctrl-C, --seconds, or --frames.
            display = DirectDisplayOp(graph, "display", display_name=arguments.display)
        else:
            # A fixed-size window; closing it requests a stop.
            display = WindowDisplayOp(
                graph, "display", title="compositor_example", width=WIDTH, height=HEIGHT
            )
        # Depth-1 "latest frame" mailbox: a stalled display costs one stale frame and never
        # backpressures the compositor.
        graph.add_flow(
            compositor.output, display.input, queue_policy=hs.QueuePolicy.DROP_OLDEST, queue_depth=1
        )
        # The display presents on its own partition (thread).
        graph.partition("display").add(display)
        graph.auto_partition_remaining()
    graph.set_default_clock(graph.add_clock(hs.RealtimeClock, "clock"))
    return graph


def main() -> int:
    arguments = parse_arguments()
    if cp is None:
        print("compositor_example: CuPy is required (cupy-cuda13x)", file=sys.stderr)
        return 1

    # CUDA tensor pools must be placed explicitly: every layer and the composite.
    device = hs.execution.DeviceId(arguments.device)
    options = hs.CompileOptions()
    for index in range(arguments.layers):
        options.deployment.bind_tensor_output_device(
            operator_path="source", output_port=f"layer_{index}", device=device
        )
    options.deployment.bind_tensor_output_device(
        operator_path="compositor", output_port="output", device=device
    )
    plan = hs.compile(build_graph(arguments), options)
    if not plan:
        print(plan.json(), file=sys.stderr)
        return 1

    # Ctrl-C or --seconds requests a cooperative stop; with --frames the source completes and the
    # run ends on its own.
    with hs.run_async(plan) as session:
        with contextlib.suppress(KeyboardInterrupt):
            session.wait(timeout=arguments.seconds or None)
        session.request_stop()
        session.wait()
    if session.diagnostics or session.termination not in (
        hs.RunTermination.COMPLETED,
        hs.RunTermination.STOPPED,
    ):
        for diagnostic in session.diagnostics:
            print(f"run failed: {diagnostic.token}", file=sys.stderr)
        print(
            f"compositor_example failed: termination={session.termination.name}",
            file=sys.stderr,
        )
        return 2
    if arguments.headless:
        print(f"composited {frames_counted} frames of {arguments.layers} layers")
    print("compositor_example complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
