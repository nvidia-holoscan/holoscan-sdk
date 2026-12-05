# Holoscan Visualization

Holoscan Visualization is a module in Holoscan SDK 5. It provides Holoscan
operators that compose and present frames: to a window, to a display that no
desktop owns, or to a CUDA image output.

`HolovizOp`, `DirectDisplayOp`, `WindowDisplayOp`, `FullscreenWindowDisplayOp`,
and `ImGuiOp` are built on **HoloViz**, a CUDA/Vulkan renderer written for the
Holoscan 5 frame path. HoloViz
preallocates GPU rendering resources from declared maxima rather than creating
them per frame. Host-side frame processing can still allocate, and the first frame
after a swapchain recreation re-creates its framebuffers.

`CompositorOp` uses only CUDA. Its library does not link HoloViz, so a pipeline
that only composites never loads Vulkan.

The operator APIs under `<holoscan/visualization/**>` are the module's supported
public API. That covers each operator's parameters and ports and the shared sink
descriptors. The HoloViz headers (`<holoviz/**>`) install with the module so that
external operators can build on them, but they carry no source or ABI
compatibility promise.

| Operator | Registry name | Ports | Summary |
| --- | --- | --- | --- |
| [`HolovizOp`](#holovizop) | `holoscan.visualization.HolovizOp` | one input per declared layer → optional `output` (CUDA sink) | Composites image, geometry, text, and LUT layers |
| [`DirectDisplayOp`](#directdisplayop) | `holoscan.visualization.DirectDisplayOp` | `input` | Shows one image stream full screen on an exclusive display |
| [`WindowDisplayOp`](#windowdisplayop) | `holoscan.visualization.WindowDisplayOp` | `input` | Shows one image stream in a desktop window |
| [`FullscreenWindowDisplayOp`](#fullscreenwindowdisplayop) | `holoscan.visualization.FullscreenWindowDisplayOp` | `input` | Shows one image stream on a whole desktop monitor; the operator for G-SYNC |
| [`ImGuiOp`](#imguiop) | none (C++ only) | `input` | Shows one image stream in a window with a Dear ImGui overlay |
| [`CompositorOp`](#compositorop) | `holoscan.visualization.CompositorOp` | `input_0` … `input_<N-1>` → `output` | Alpha-blends N same-sized RGBA8 CUDA images without Vulkan |

## Sinks

The sink descriptors in `<holoscan/visualization/sink_desc.hpp>` state where an
operator's rendered frames go. They are shared by the module's operators.

| Sink | Output |
| --- | --- |
| `WindowSinkDesc` | A desktop window, decorated or fullscreen on a named monitor |
| `ExclusiveDisplaySinkDesc` | Direct scanout to a display no display server owns (Linux DRM only) |
| `CudaSinkDesc` | Each frame emitted on the operator's `output` port as a CUDA-resident `schema::ImageT` from a runtime tensor pool |

- **Present modes.** Window and display sinks select presentation with
  `PresentMode`. `kAuto` picks the best tear-free mode available
  (`kFIFOLatestReady`, otherwise `kFIFO`) and never selects `kImmediate`.
- **CUDA sink device binding.** An operator with a `CudaSinkDesc`, like any
  runtime-pool CUDA tensor producer, needs an explicit
  `CompileOptions::deployment.bind_tensor_output_device` binding for
  `<operator>/output`.
- **Pixel formats.** `ImageFormat` (`<holoscan/visualization/image_format.hpp>`)
  is the shared pixel-format vocabulary. `CudaSinkDesc` accepts `kR8Unorm`,
  `kR16Unorm`, `kR8G8B8A8Unorm`, `kB8G8R8A8Unorm`, `kR8G8B8A8Srgb`,
  `kB8G8R8A8Srgb`, and `kR16G16B16A16Unorm`.

See [Enable exclusive display](../../docs/enable_exclusive_display.mdx) and
[Enable G-SYNC](../../docs/enable_gsync.mdx) for display-side setup.

## HolovizOp

`HolovizOp` composites a fixed stack of layers, declared once at construction,
and presents the result to its sink. Each layer becomes one typed input port.

### Layers

Each layer declares the maximum size the renderer allocates for it. A frame can
use any extent or count up to that maximum without triggering a reallocation.
Up to 8 layers of any mix of kinds may be declared per operator. Each port is
reachable by handle, by name, or by declared index (see [C++](#c)).

Every layer descriptor has an `opacity` in [0, 1] (default 1) that scales the
layer's alpha before it is composited over the layers below. A geometry
layer also takes a straight-RGBA `color` (white by default), and a
LUT layer takes its color table from `color_lut`, or from the graph on the
`<port_name>_color_lut` port when `color_lut_input` is set; `lut_size` is the
capacity of the table.

| Layer | Descriptor | Input port payload |
| --- | --- | --- |
| Image | `ImageLayerDesc` | `schema::ImageT`, host or CUDA pixels (`image_layer_input(i)`) |
| Geometry | `GeometryLayerDesc` | Host F32 rank-1 tensor of primitive coordinates: lines, crosses, rectangles, ovals (`tensor_layer_input(i)`) |
| Text | `TextLayerDesc` | Host `uint8 {N, 16 + L}` tensor of fixed-width `TextRunHeader` + UTF-8 records (`tensor_layer_input(i)`) |
| LUT | `LUTLayerDesc` | CUDA device or managed `{H, W}` or `{H, W, 1}` index tensor (`uint8`/`16`/`32`, `int8`/`16`/`32`, or `float32`), colorized through the layer's color table (`tensor_layer_input(i)`, and `color_lut_input(i)` for a table from the graph) |

### Image input formats

| Source format | Tensor layout |
| --- | --- |
| `kR8Unorm`, `kR16Unorm` | `uint8` / `uint16 {H, W}` |
| `kR8G8B8Unorm` | `uint8 {H, W, 3}` |
| `kR8G8B8A8Unorm`, `kB8G8R8A8Unorm` (also with `ColorSpace::kSRGBNonlinear`) | `uint8 {H, W, 4}` |
| `kR16G16B16A16Unorm` | `uint16 {H, W, 4}` |
| `kNV12` | `uint8 {H + H/2, W}`, even H and W |
| `kYUYV422` | `uint8 {H, W, 2}`, even W |

Rows may be padded. YUV layers require an explicit `yuv_model` (BT.601, BT.709,
or BT.2020) and `yuv_range`. A frame whose dtype, channel count, encoding, or
color space disagrees with the layer declaration is dropped, not reinterpreted.

### Triggers

By default `HolovizOp` renders when a frame arrives on the trigger layer, which
is a `LayerTrigger` that names the layer by index, name, or handle. A
`ClockTrigger` renders at a fixed period instead. `max_input_age` (default
100 ms) bounds how stale the other layers may be. Both are fields of
`HolovizOpOptions`, the optional third constructor argument, for example
`HolovizOpOptions{.trigger = ClockTrigger{}}`. The HSDK 5.0 constructor, with
the trigger and `max_input_age` as separate arguments, still works, but it is
deprecated: calls produce a compiler deprecation warning and log one warning per
process. A
late image layer reuses its last frame within that bound, and other stale layers
are skipped.

### C++

```cpp
#include <holoscan/visualization/holoviz_op.hpp>

namespace viz = holoscan::visualization;

viz::LayerStack layers;
viz::ImageLayerHandle video = layers.add_image_layer("video", viz::ImageLayerDesc{
    .format = viz::ImageFormat::kR8G8B8A8Unorm,
    .max_width = 1920,
    .max_height = 1080,
});
layers.add_geometry_layer("overlay", viz::GeometryLayerDesc{
    .topologies = {viz::GeometryTopology::kRectangleList},
    .max_primitives = 64,
});

auto holoviz = graph.op<viz::HolovizOp>(
    "holoviz", std::move(layers),
    viz::WindowSinkDesc{.title = "Demo", .width = 1920, .height = 1080});
graph.add_flow(decoder->output, holoviz->image_layer_input(video));       // by handle
graph.add_flow(detector->boxes, holoviz->tensor_layer_input("overlay"));  // by name
```

Each `add_*_layer` call returns a typed handle (`ImageLayerHandle` or `TensorLayerHandle`).
`image_layer_input` and `tensor_layer_input` take that handle, a layer name, or a declared index.
Layer names must be non-empty and unique. An accessor that gets an unknown name, a handle from
another stack, or a layer of the other kind logs the declared layers and terminates.

### Python

```python
import holoscan as hs
from holoscan.visualization.operators import (
    ClockTrigger, HolovizOp, ImageFormat, ImageLayer, PresentMode, WindowSink,
)

visualizer = HolovizOp(
    graph,
    "visualizer",
    layers=[ImageLayer(port_name="video", format=ImageFormat.RGBA8_UNORM,
                       max_width=1920, max_height=1080)],
    sink=WindowSink(title="Holoscan", width=1920, height=1080,
                    present_mode=PresentMode.FIFO_RELAXED),
    trigger=ClockTrigger(period=hs.time.ms(16)),
)
```

`HolovizOp`'s own declarations are `ImageLayer`, `GeometryLayer`, `TextLayer`,
`LutLayer`, `ViewTransform`, `LayerTrigger`, and
`ClockTrigger`, with the enums
`ColorSpace`, `YuvModel`, `YuvRange`, and `GeometryTopology`.

## Single-image operators

`DirectDisplayOp`, `WindowDisplayOp`, `FullscreenWindowDisplayOp`, and `ImGuiOp`
each show one image stream.
Use them when you do not need layers, a CUDA sink, or a trigger. Each has one
`Input<schema::ImageT>` port named `input`, and each sample is stretched to
fill the output.

The operators accept CUDA-resident MONO8, MONO16, RGB8, RGBA8, BGRA8, RGBA16,
YUYV, and NV12 images. A sample with another encoding, host memory, or
inconsistent geometry is logged once per reason and dropped. The graph keeps
running. Each distinct (encoding, width, height) combination allocates one
texture set, which stays allocated until `stop()`.

The [`image_display_example`](examples/operators/image_display_example/README.md)
cycles through every accepted encoding on each operator.

### DirectDisplayOp

`DirectDisplayOp` shows frames on a display that no desktop owns. Its optional
arguments are `display_name`, `width`, `height`, `refresh_hz`, and
`present_mode`. Display and mode selection work as for
`ExclusiveDisplaySinkDesc`: each mode argument left at 0 selects the largest
resolution or the fastest refresh rate, and nonzero values select the closest
mode the display supports. A lost display stops the run with an error.

```cpp
#include <holoscan/visualization/direct_display_op.hpp>

auto display = graph.op<viz::DirectDisplayOp>("display", "DP-2");
graph.add_flow(camera->frame, display->input);
```

### WindowDisplayOp

`WindowDisplayOp` shows frames in a desktop window. Its optional arguments are
`title`, `width`, `height`, `resizable`, and `present_mode`. A `width` or
`height` of 0 selects 1280 or 720. The window has a fixed size unless
`resizable` is true. A frame that arrives while the window is minimized is
dropped. Closing the window requests a graph stop.

### FullscreenWindowDisplayOp

`FullscreenWindowDisplayOp` shows frames in an undecorated window that covers
one desktop monitor. Its optional arguments are `display_name`, `width`,
`height`, `refresh_hz`, and `present_mode`. `display_name` is the window
system's monitor name, such as `DP-2` on X11; empty selects the primary
monitor. With every mode argument at 0 the monitor keeps its current video
mode. Set `width` and `height` together, `refresh_hz`, or both, to switch to the
closest supported mode; the original mode returns when the operator stops. ESC
closes the window and requests a graph stop.

It is the output operator for G-SYNC and other variable refresh panels. The
driver flips the undecorated window to the panel, so the refresh follows the
frame rate when the frame rate stays inside the panel's range. On NVIDIA X11 the
panel must also be the only active output, and an application that targets a
monitor other than the primary one exports `__GL_SYNC_DISPLAY_DEVICE` before it
starts. See [Fullscreen windows and G-Sync/VRR](DEVELOPER.md#fullscreen-windows-and-g-syncvrr).

```cpp
#include <holoscan/visualization/fullscreen_window_display_op.hpp>

auto display = graph.op<viz::FullscreenWindowDisplayOp>("display", "DP-2");
graph.add_flow(camera->frame, display->input);
```

### ImGuiOp

`ImGuiOp` is a resizable `WindowDisplayOp` with a Dear ImGui overlay. Its first
argument is an `OverlayCallback`, `std::function<void(const schema::ImageT&)>`,
that the operator calls once for each shown frame. Make `ImGui::` calls in the
callback. Include `<holoviz/imgui/ui.hpp>` and link
`holoscan::visualization::holoviz` for those calls.

Keep the callback short. ImGui frame construction and window event dispatch
share one process-wide lock. If the callback throws, the operator drops the
frame and `compute()` returns a failure. `ImGuiOp` has no registry row and no
Python class.

## CompositorOp

`CompositorOp` alpha-blends N same-sized RGBA8 CUDA images into one. It is
CUDA-only. Its library does not link HoloViz, so a pipeline that only
composites never loads Vulkan. Use it when the composite feeds another CUDA
consumer instead of a display.

`CompositorOp(input_count = 2, max_input_age = 100ms)` declares the ports
`input_0` (bottom) through `input_<N-1>` (top), with N in [1, 32], and `output`.
It stacks the layers with straight-alpha Porter-Duff "over". The output is a
packed RGBA8 CUDA `schema::ImageT` that keeps the blended alpha. Output metadata
and provenance come from `input_0`.

Every input must be an `RGBA8` `schema::ImageT` over a `uint8 {H, W, 4}` CUDA
tensor. All inputs must have the same size and be on the same device. Rows may be
padded. If an input does not meet these rules, `compute()` returns
`kInvalidArgument` and names the port.

`input_0` drives the operator (`OnEach`), as `HolovizOp`'s default
`LayerTrigger{0}` does. Each `input_0` sample produces one composite. Every
other input contributes its freshest sample within `max_input_age`
(`LatestWithin`). When nothing new arrives on a side input, the operator reuses
that input's last sample for the same bound (`ReuseLast`). Slow, unsynchronized
overlays are therefore drawn at the rate of `input_0`. No composite runs until
every side input has delivered once, or while a side input is silent for longer
than `max_input_age`.

Side producers must stamp a capture time. Every side-input edge must be a
depth-1 drop-oldest mailbox (`ConnectionOptions{.queue_policy =
QueuePolicy::kDropOldest, .queue_depth = 1}`). On a blocking edge, the held
sample fills the queue and backpressures the producer.

```python
import holoscan as hs
from holoscan_visualization.operators import CompositorOp

compositor = CompositorOp(graph, "compositor", input_count=3)  # max_input_age defaults to 100 ms
# Side layers use depth-1 drop-oldest mailboxes. input_0 stays plain so every frame composites.
mailbox = {"queue_policy": hs.QueuePolicy.DROP_OLDEST, "queue_depth": 1}
graph.add_flow(camera.frame, compositor.input_0)  # bottom layer
graph.add_flow(overlay.frame, compositor.input_1, **mailbox)
graph.add_flow(hud.frame, compositor.input_2, **mailbox)  # top layer
```

The Python facade replays the C++ constructor arguments. Loading
`holoscan::visualization::op_compositor` registers the operator's registry row.
`holoscan::visualization::register_compositor_operator_catalog()` reports the
result.

## Python package

Python uses the module-owned `holoscan_visualization.operators` package. When
its wheel is installed, it is also available under the
`holoscan.visualization.operators` alias. The package is built when the SDK is
configured with `HOLOSCAN_BUILD_PYTHON=ON` and `BUILD_SHARED_LIBS=ON`.

The operators accept typed, keyword-only declarations that mirror the C++
descriptors, or the equivalent tagged dictionaries such as
`{"kind": "window", ...}`. The two forms may be mixed one declaration at a time.
Validation happens in the C++ catalog, so both forms raise identical errors. The
shared declarations are the sinks `WindowSink`, `ExclusiveDisplaySink`, and
`CudaSink`, and the enums `ImageFormat` and `PresentMode`.

`DirectDisplayOp`, `WindowDisplayOp`, and `FullscreenWindowDisplayOp` take
keyword arguments only:

```python
from holoscan.visualization.operators import DirectDisplayOp, WindowDisplayOp

display = DirectDisplayOp(graph, "display", display_name="DP-2", refresh_hz=120)
window = WindowDisplayOp(graph, "window", title="Camera", resizable=True)
graph.add_flow(camera.frame, window.input)
```

Their parameters are available as `DirectDisplayOp.parameters`,
`WindowDisplayOp.parameters`, and `FullscreenWindowDisplayOp.parameters`.

## Examples

### Operator examples

| Example | Operator | Shows |
| --- | --- | --- |
| [`gray_scale_example`](examples/operators/gray_scale_example/README.md) | `HolovizOp` | 16-bit image layer in C++ and Python; window, fullscreen, and exclusive-display sinks |
| [`image_formats`](examples/operators/image_formats/README.md) | `HolovizOp` | RGB8, NV12, and YUYV image layers |
| [`text_layer_example`](examples/operators/text_layer_example/README.md) | `HolovizOp` | Text labels composited over a kernel-rendered image |
| [`cuda_sink_example`](examples/operators/cuda_sink_example/README.md) | `HolovizOp` | Two operators chained through the CUDA sink |
| [`lut_layer_example`](examples/operators/lut_layer_example/README.md) | `HolovizOp` | Segmentation-style label mask colorized by a LUT layer over a grayscale image, in C++ and Python |
| [`holoviz_cupy_pattern`](examples/operators/holoviz_cupy_pattern/README.md) | `HolovizOp` | Python producer filling Image loans in place with CuPy |
| [`compositor_example`](examples/operators/compositor_example/README.md) | `CompositorOp`, `WindowDisplayOp`, `DirectDisplayOp` | Animated layers blended in CUDA and shown in a window or on an exclusive display, in C++ and Python |
| [`holoviz_image_topic`](examples/operators/holoviz_image_topic/README.md) | `HolovizOp` | Python graph composition, timed session wait, cooperative stop |
| [`image_display_example`](examples/operators/image_display_example/README.md) | `DirectDisplayOp`, `WindowDisplayOp`, `FullscreenWindowDisplayOp`, `ImGuiOp` | Every accepted encoding, in C++ and Python; `--window`, `--fullscreen`, and `--imgui` (C++ only) select the operator |

### HoloViz API samples

| Example | Shows |
| --- | --- |
| [`direct_display`](examples/core/direct_display/README.md) | Exclusive display, including `--list` of DRM connector names |
| [`sub_frame`](examples/core/sub_frame/README.md) | Band-by-band rendering with latency measurement |
| `core/textured_quad`, `core/render_to_cuda`, `core/cuda_interop_benchmark` | Windowed rendering, headless render to CUDA, CUDA interop throughput |
| `text/minimal`, `imgui` | Text renderers and Dear ImGui debug UI |

## Build and test

The module uses SDK-level dependencies, linting, tests, containers, and
packaging; it has no module-local runner or container image.

```bash
./run build --config \
  "-DHOLOSCAN_BUILD_VISUALIZATION=ON -DHOLOSCAN_BUILD_EXAMPLES=ON -DHOLOSCAN_BUILD_TESTS=ON"
./run test --options "-L visualization"
./run lint
```

Rendering needs a CUDA-capable NVIDIA GPU with a Vulkan driver. The Vulkan SDK
is not a prerequisite. Building requires the pinned `slangc` shader compiler,
which the SDK build container provides. On a machine without a usable GPU or
window system, the GPU tests report *Skipped*. See [DEVELOPER.md](DEVELOPER.md)
for top-level module builds, Windows, and dependency details.

## Installed CMake package

```cmake
find_package(holoscan COMPONENTS visualization REQUIRED)
target_link_libraries(my_pipeline PRIVATE holoscan::core holoscan::visualization)
```

Standalone consumers can instead use:

```cmake
find_package(holoscan-visualization REQUIRED)
target_link_libraries(my_pipeline PRIVATE holoscan::visualization)
```

Configure with `-Dholoscan-visualization_DIR=<prefix>/lib/cmake/holoscan` when
the package is outside CMake's default search locations.

`holoscan::visualization` links every operator library in the module together
with the HoloViz library (`holoscan::visualization::holoviz`). Each operator
also has its own target for selective linking:

| Operator | Target |
| --- | --- |
| `HolovizOp` | `holoscan::visualization::op_holoviz` |
| `DirectDisplayOp` | `holoscan::visualization::op_direct_display` |
| `WindowDisplayOp` | `holoscan::visualization::op_window_display` |
| `FullscreenWindowDisplayOp` | `holoscan::visualization::op_fullscreen_window_display` |
| `ImGuiOp` | `holoscan::visualization::op_imgui` |
| `CompositorOp` | `holoscan::visualization::op_compositor` |

Link `holoscan::visualization::holoviz` directly only for operators built on the
HoloViz API.

`HOLOSCAN_BUILD_VISUALIZATION` defaults to `ON`. The module is packaged as the
`holoscan-visualization` Debian package and the `holoscan-visualization-cu13`
Python wheel.

## Documentation

- User guide: [Holoscan Visualization](../../docs/holoscan_visualization.mdx),
  [Enable exclusive display](../../docs/enable_exclusive_display.mdx), and
  [Enable G-SYNC](../../docs/enable_gsync.mdx)
- [Design notes](docs/README.mdx)
- [Developer guide](DEVELOPER.md): module layout, build boundary, architecture,
  and known gaps

## License

Apache-2.0; see the repository [LICENSE.txt](../../LICENSE.txt).
