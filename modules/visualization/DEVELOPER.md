# Holoscan Visualization developer guide

Holoscan Visualization keeps the usual Holoscan module layout and uses the
Holoscan SDK's top-level development workflow. The [README](README.md) covers the
user-facing operators. This guide covers the module boundary, the internals
beneath the operators, and the known gaps.

```text
visualization/
├── include/holoviz/                 # HoloViz rendering API (namespace holoviz), installed, internal
│   ├── text/                        # TextRenderer seam and monospace renderer
│   ├── imgui/                       # Dear ImGui integration; ui.hpp is the opt-in ImGui header
│   └── integrations/                # header-only bridges (Holoscan logger)
├── src/                             # backend-agnostic dispatch
│   ├── vulkan/                      # the Vulkan backend (most of the code)
│   ├── cuda/                        # CUDA bootstrap shared across backends
│   ├── window_systems/              # GLFW windowing
│   ├── display_systems/             # direct-display acquisition (kernel DRM ioctls, Linux only)
│   └── text/, imgui/                # text renderers and ImGui integration
├── operators/
│   ├── include/holoscan/visualization/   # installed operator API: one header per operator
│   │                                     # (<name>_op.hpp) plus the shared image_format.hpp
│   │                                     # and sink_desc.hpp
│   ├── src/<name>_op/               # one directory per operator; src/holoviz_op/ is HolovizOp
│   │   └── backends/                # private RenderBackend/PresentBackend seam and implementations
│   ├── src/image_presenter/         # single-image presenter shared by the display/window operators
│   ├── src/common/                  # helpers shared by operators built on HoloViz
│   ├── cmake/                       # holoscan_visualization_add_operator_library()
│   └── tests/                       # operator and backend tests
├── python/                          # holoscan_visualization package, bindings, and Python tests
├── cmake/                           # package config, shader header generator
├── docs/                            # design notes
├── examples/                        # HoloViz API samples (core/, text/, imgui/) and operator samples
└── tests/                           # HoloViz unit tests and installed-consumer system tests
```

There is no module-local `run` wrapper, Dockerfile, or lint configuration. Use the
SDK's `./run` for containerized workflows.

## Module boundary

| Item | Value |
| --- | --- |
| Build option | `HOLOSCAN_BUILD_VISUALIZATION`, default `ON` |
| Build contexts | Embedded in the SDK build, or top-level against an installed SDK |
| Public targets | `holoscan::visualization` (aggregate of everything below), one `holoscan::visualization::op_<name>` per operator (`op_holoviz`, `op_direct_display`, `op_window_display`, `op_fullscreen_window_display`, `op_imgui`, `op_compositor`), `holoscan::visualization::holoviz` |
| Include roots | `<holoscan/visualization/**>` (supported), `<holoviz/**>` (internal) |
| Install components | `holoscan-visualization`; Python: `holoscan-visualization-python_libs` (archive) and `holoscan-wheel-visualization` (wheel only) |
| Consumer forms | `find_package(holoscan COMPONENTS visualization)` or `find_package(holoscan-visualization)` |
| Platforms | Linux x86_64 and aarch64; Windows x64 for module CI. Exclusive display is Linux only |
| Test labels | `visualization`, plus `holoviz`, `examples`, `python`, `display`, `gpu`, `package-boundary` |

`libholoviz` and the `libholoscan_op_<name>` operator libraries are exported together in the module's
own export set, `<libdir>/cmake/holoscan/holoscan-visualization-targets.cmake`.
The SDK's `holoscan-config.cmake` loads that file as its `visualization`
component. An unqualified `find_package(holoscan)` imports the component
whenever it is installed, and `holoscan_visualization_FOUND` reports whether it
was. `HolovizOp` links HoloViz privately, and the installed operator headers
include no HoloViz header. Consumers of `op_holoviz` therefore need only
`holoscan::core`.
`op_compositor` does not link HoloViz at all. It links only Holoscan Core,
`sensor_io`, and the CUDA runtime.
`holoscan::visualization::holoviz` supplies the HoloViz include path, C++20,
`CUDA::cuda_driver`, and `tl::expected`.

### Top-level module build

A top-level configure requires an installed SDK. It augments that SDK in place,
so `CMAKE_INSTALL_PREFIX` is usually the same prefix:

```bash
cmake -S modules/visualization -B /tmp/holoscan-visualization-build -G Ninja \
  -Dholoscan_ROOT=/path/to/holoscan/install \
  -DCMAKE_INSTALL_PREFIX=/path/to/holoscan/install \
  -DHOLOSCAN_BUILD_EXAMPLES=ON
cmake --build /tmp/holoscan-visualization-build
ctest --test-dir /tmp/holoscan-visualization-build --output-on-failure
cmake --install /tmp/holoscan-visualization-build
```

The installed SDK supplies the shared dependencies: tl-expected, magic_enum, and
CUDA. HoloViz resolves its private graphics dependencies from the central recipes
in `cmake/deps/` at the SDK root, so the same pins apply in both build contexts.
`holoscan_security_flags` is SDK-internal, so a top-level build gets only the
toolchain's default hardening.

On Windows, use the **x64 Native Tools Command Prompt for VS**. A regular
Developer Command Prompt defaults to the 32-bit toolchain and fails to link
against CUDA. NMake works as well as Ninja. The module's `.clangd` points at
`build/`:

```cmd
cmake -S . -B build -G "NMake Makefiles" -Dholoscan_ROOT=C:\path\to\holoscan -DCMAKE_BUILD_TYPE=Debug -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DHOLOSCAN_BUILD_EXAMPLES=ON
cmake --build build
```

### Dependencies

| Dependency | Pin | How it is used |
| --- | --- | --- |
| GLFW | 3.4 | Static archive absorbed into `libholoviz`; not installed or exported |
| Slang | 2026.14 | Build-time `slangc` only; no Slang runtime is linked or shipped |
| Vulkan-Headers / Utility-Libraries / volk | vulkan-sdk-1.4.350.0 | Header-only; HoloViz never links the Vulkan loader |
| VMA | 3.4.0 | Header-only |
| imgui | 1.89.3 | Compiled into `libholoviz`; two headers bundled under `holoviz/imgui/vendor/` |
| magic_enum, tl-expected | 0.9.7, 1.1.0 | Shared SDK dependencies |

The pins live in `cmake/deps/*.cmake` at the SDK root. `slangc` is found, never
fetched. You can name it with `HOLOVIZ_SLANGC=<path>` or `slang_ROOT=<prefix>`,
or put it on `CMAKE_PREFIX_PATH` or `PATH`. Configure fails if it does not report
the pinned version. The SDK build container installs it under `/opt/slang`.
Shader generation also needs Python 3.10 or later. On Linux, direct display needs
only the kernel DRM UAPI headers (`linux-libc-dev`) and no libdrm. The NVIDIA
IGX Tegra libdrm shim shadows Mesa's and cannot drive a discrete GPU.

### Symbols and GLFW coexistence

HoloViz is built with hidden visibility and a generated `<holoviz/holoviz_export.h>`.
Only declarations marked `HOLOVIZ_EXPORT` are exported, and nothing from GLFW,
volk, or VMA is re-exported (`--exclude-libs,ALL`).
`scripts/check_export_macro_semantics.py` enforces this in lint.

Because HoloViz's GLFW is private, an application can link its own GLFW into the
same process without a symbol clash. The two instances are independent:

- The application must call HoloViz's `poll_window_events()` alongside its own
  `glfwPollEvents()`.
- The `GLFWwindow*` from `Window::native_object(kGLFWwindow)` belongs to
  HoloViz's GLFW. Deliver input through `Window::set_input_callbacks()` or
  `imgui::Renderer::install_input_callbacks()` instead of the application's GLFW.

## Architecture

**HoloViz** is the bottom layer: a thin rendering hardware interface (RHI),
with a working Vulkan backend and seams reserved for D3D12 and Vulkan SC. The
operators sit above it. Code shared between operators, such as the enum
conversions, lives in `operators/src/common/`. `HolovizOp`'s **layer renderer**
in `operators/src/holoviz_op/backends/` is private to that operator.

The line between them is a substrate boundary. CUDA↔graphics interop has a real,
mostly driver-side cost, so the layer renderer's seam names no graphics types.
That keeps open CUDA-only paths for workloads that can avoid interop entirely.
`CompositorOp` is one such path: it blends layers in CUDA and links no HoloViz.
A CUDA-only present path (for example, one feeding cuDisp) does not exist yet.

### HoloViz core

- **Handles.** Public types (`Buffer`, `Image`, `Pipeline`, `CommandList`,
  `Swapchain`, `Device`, and so on) are move-only handles over
  `std::unique_ptr<detail::XImpl>`, created by `Device::create_*()`. Each handle
  owns exactly one driver object and releases it in its destructor. Resources
  must not outlive their `Device`. `destroy(timeout)` is explicit, and the
  destructor passes a 1-second timeout, but leaf `Buffer` and `Image`
  destruction frees the resource without waiting for GPU or CUDA work. The
  owner must establish completion before dropping a leaf handle. The owner-level
  guard is `HolovizRenderBackend`: when its destructor's bounded drain times
  out, it quarantines every owned handle in a process-lifetime list and poisons
  the device, because letting the member destructors run would be a
  use-after-free, not a leak. Non-owning
  references (`BufferSlice`, `Descriptor`, render-pass attachments, swapchain
  gates) borrow by raw pointer; the headers state what must outlive what.
- **Errors and logging.** Every non-trivial entry point returns
  `holoviz::expected<T, Error>` and is `[[nodiscard]]`; there are no exceptions.
  `ErrorCode` values are append-only. `HOLOVIZ_LOG_*` supports compile-time
  stripping (`HOLOVIZ_LOG_ACTIVE_LEVEL`), runtime filtering (`set_log_level()` or
  `HOLOVIZ_LOG_LEVEL`), and a `set_log_handler()` sink.
  `<holoviz/integrations/holoscan_logger.hpp>` is the only file that includes a
  Holoscan header. It is header-only and forwards HoloViz logs to `holoscan::Logger`.
- **Synchronization.** Every `submit()` advances one device timeline and returns
  a `SubmitSyncToken`. Timeline values are the only sync vocabulary.
  `ExternalSemaphore` bridges a `CUstream` onto the timeline. The swapchain
  confines binary semaphores to pre-allocated, recycled acquire/present gates.
- **Images.** Images have no layout vocabulary. Each image is pinned in a home
  state derived from its usage, and transitions are internal.
- **Pipelines and descriptors.** Shaders are Slang only and are compiled and
  reflected at build time. Descriptors bind by reflected index or by variable
  name, so a shader/binding mismatch is a build or creation error. There are no
  uniform buffers and no compute; runtime data is push constants or storage
  buffers.
- **Command lists.** `kTransient` lists are re-recorded each frame. `kReusable`
  lists are recorded once and replayed.
- **CUDA interop.** A resource created with `ShareMode::kExported` is imported
  into CUDA when it is created. `Buffer::cuda_device_ptr()` and
  `Image::cuda_mipmapped_array()` return CUDA objects. `DeviceDesc` selects the
  CUDA context mode: `kExternal`, or CUDA-in-Graphics (`kCigRequired`/`kCigPreferred`)
  through `VK_NV_external_compute_queue`. Adapters match CUDA devices by UUID.
  `<cuda.h>` and `CUDA::cuda_driver` are hard dependencies.
- **Capabilities.** `CapabilityReport` reports present completion, present
  timing, exclusive display, and per-format support, so features are negotiated
  rather than assumed.
- **Lifecycle.** The intended lifecycle is create → setup → execute, with no
  GPU resource creation in steady state. A layer's declared bounds
  (`max_primitives`, `max_glyphs`) are hard per-frame budgets. The first frame
  after a swapchain recreation re-creates its framebuffers. Host-side
  allocation is not eliminated: for example, `VulkanDevice::submit()` builds
  local semaphore and command-buffer vectors on every call.

### HolovizOp layer renderer

`HolovizRenderBackend` implements `RenderBackend` for all layer kinds.
`SwapchainPresentBackend`, specialized as `WindowSurface` and `DisplaySurface`,
and the swapchain-less `CudaPresentBackend` implement `PresentBackend`.

- `RenderBackend` lifecycle: `allocate()` runs at `initialize()` and does all GPU
  allocation. `build()` runs at `start()` and compiles all pipelines. After that,
  each frame runs `begin_frame()`, `record()`, and `submit()`, with no GPU
  resource allocation (except the post-recreation framebuffers), no
  compilation, and one bounded block. `begin_frame()` returns
  `kBackpressured` when `backpressure_timeout_ns` expires.
  `abort_frame()` is always a safe recovery. A `kInvalidArgument` from `record()`
  leaves the frame open with the rejected layer contributing nothing.
- `FrameCommands`, `SyncToken`, `SurfaceHandle`, and `AcquireToken`
  (`backends/handles.hpp`) are distinct opaque structs, so no Vulkan type
  crosses the seam.
- `backends/frame_data.hpp` defines the per-frame payloads (`ImageFrameData`,
  `GeometryBatch`, `TextRun`, `LutFrameData`). It also documents when device
  buffers may be released: only after a successful quiescing call.
- The operator API's enums (`ImageFormat`, `PresentMode`, `ColorSpace`, and others)
  are deliberately distinct from HoloViz's.
  `operators/src/common/holoviz_conversions.hpp` translates between them for every
  operator.

**Straight alpha.** Layer sources use straight (non-premultiplied) alpha, but
HoloViz's `BlendState` defaults to premultiplied. Every layer pipeline must use
`kStraightAlphaLayerBlend` from `backends/layer_blend.hpp`. A pipeline that
forgets this still renders, but with subtly wrong edges.

### CompositorOp kernel

The kernel (`operators/src/compositor_op/composite_kernel.cu`) reads each input
pixel once and writes each output pixel once. The layer pointers and pitches
travel by value in the launch parameters. Blending runs in registers in
premultiplied form. When every base address and pitch is 16-byte aligned and the
width is a multiple of four, a thread moves four pixels per 16-byte access.
Otherwise it moves one pixel per 4-byte access.

## Sinks

The sink descriptors in `sink_desc.hpp` are shared by all of the module's
operators. Their present backends (`WindowSurface`, `DisplaySurface`,
`CudaPresentBackend`) currently live in `operators/src/holoviz_op/backends/`.

### CUDA sink

`CudaPresentBackend` keeps a two-image ring of exported render targets and one
`ExternalSemaphore` on a backend-owned CUDA stream. Each frame goes through these
steps:

1. `acquire()` hands out a free ring image and orders the render after that
   image's previous resolve.
2. The operator loans the output tensor on its activation stream and registers
   it as the resolve target. An event edge keeps the next resolve behind any
   consumer read that is still queued. If the pool has no free tensor, the tick
   is skipped.
3. `present()` waits for the render and runs `cuMemcpy2DAsync` into the
   pitch-linear tensor. BGRA formats get an in-place red/blue swap, because CUDA
   arrays have no BGRA layout. It then records completion events.
4. The operator joins the activation stream to the ready event and publishes
   with `emit_tensor()`.

If a failure happens after a resolve was enqueued, the loan is parked until the
copy is proven complete. A failed quiescence proof is terminal, and the GPU
resources are retained for the process lifetime. With no surface to choose a
device from, the sink uses the first HoloViz adapter that is backed by a CUDA
device. The output pool's deployment binding must name that same device. No
layer may be named `output`.

### Exclusive display (direct-to-display, DRM)

`DisplaySurface` scans out through `holoviz::Display::create_surface()`. Display
acquisition (`src/display_systems/`) uses kernel DRM ioctls and
`VK_EXT_acquire_drm_display`. The process must become DRM master, so no X server
or Wayland compositor may hold the GPU. The X11 and Windows acquisition paths
were removed until they can be validated. See
[Enable exclusive display](../../docs/enable_exclusive_display.mdx) for the
user-side setup, display naming, and troubleshooting.

Implementation details:

- **Display selection.** `display_name` is a case-sensitive substring of the DRM
  connector name, which can differ from the X11 name.
- **Mode selection.** Zero width/height selects the largest mode, and zero
  `refresh_hz` selects the fastest refresh at that size. Otherwise the closest
  mode wins.
- **Tegra iGPU limits.** On Tegra iGPUs (Orin, Thor), modes are capped at 144 Hz
  and at the bandwidth of 2560x1440 at 144 Hz, because those modes can hang the
  display engine. `HOLOVIZ_DISABLE_IGPU_HZ_CAP=1` lifts both caps.
- **Present mode.** `kAuto` resolves to `kFIFOLatestReady` when the surface
  offers it and to `kFIFO` otherwise, on a two-image swapchain. Presents do not
  block on vblank on current NVIDIA drivers, so the trigger rate paces output.
- **Device access.** The process needs `/dev/dri/card*` and `/dev/dri/renderD*`,
  which means membership in the `video` and `render` groups. `./run launch` adds
  both groups.

### Fullscreen windows and G-Sync/VRR

`WindowSinkDesc::fullscreen` and `FullscreenWindowDisplayOp` create an
undecorated, monitor-sized GLFW window on the monitor named by `display_name`,
which is the window-system name such as `DP-0`. Both keep the monitor's current
video mode unless a mode is requested. `FullscreenWindowDisplayOp` is the
single-image operator meant for G-Sync output.

- The window is created resizable because Mutter refuses fullscreen for
  fixed-size windows. It is still not user-resizable.
- `close_on_escape` closes the window on ESC.
- `holoviz_test_fullscreen_window` runs only when `HOLOVIZ_FULLSCREEN_TESTS=1`.

VRR engagement is decided by the driver and the desktop. Before the panel
follows the presents on NVIDIA X11, all of these must hold:

1. The window is flipped, not composited. On Ubuntu GNOME, the AppIndicator
   extension's legacy tray keeps every window composited; turn it off with
   `gsettings set org.gnome.shell.extensions.appindicator legacy-tray-enabled false`.
2. The panel is the only active output on the X screen.
3. Presents pace on that monitor. The application exports
   `__GL_SYNC_DISPLAY_DEVICE` before any Vulkan use; `HolovizOp` and
   `FullscreenWindowDisplayOp` only log a hint.
4. The frame rate stays inside the panel's VRR range.

Enable the overlay with
`nvidia-settings -a ShowGraphicsVisualIndicator=1 -a ShowVRRVisualIndicator=1`.
`image_display_example --fullscreen <MONITOR> --fps 90` (`FullscreenWindowDisplayOp`)
and `gray_scale_example --fullscreen <MONITOR> --fps 90` (`HolovizOp`) are the
smallest reproductions. See [Enable G-SYNC](../../docs/enable_gsync.mdx) for driver setup.

## Single-image operators

`DirectDisplayOp`, `WindowDisplayOp`, `FullscreenWindowDisplayOp`, and `ImGuiOp`
share one image presenter
in `operators/src/image_presenter/`. They use the public HoloViz API directly
and do not link `op_holoviz`. Each operator library links `holoviz` privately.

- **Admission.** `frame_plan.cpp` derives the texture layout from the image
  encoding and the Tensor metadata. It rejects a sample before upload when the
  device, memory, format, or geometry does not match. NV12 uses explicit luma
  and chroma offsets and strides, bounded by the Tensor's byte span.
- **Texture cache.** Each (encoding, width, height) key owns a set of exported
  textures. The cache only grows and is released at `stop()`. RGB8 expands to
  RGBA in a CUDA kernel. The fullscreen shader decodes BGRA, YUYV, and NV12.
- **Upload and retirement.** The upload stream waits for the producer and for
  the previous graphics use of the texture. Graphics then waits on a semaphore
  for the upload. An event also joins the upload back to the Runtime activation
  stream, which becomes the input's deallocation stream. An imported Tensor
  that cannot register a deallocation stream is retained until its command list
  is reusable.
- **Recovery.** `PresenterWindow` polls window events once per sample and
  supplies the framebuffer size. A zero framebuffer size skips the frame. An
  out-of-date swapchain is resized to the framebuffer extent, and
  an image-count change rebuilds the per-image state. A window close calls
  `ExecutionContext::request_stop()`. On an exclusive display, a lost display
  is fatal.
- **Overlay hook.** `ImGuiOp` implements `PresenterOverlay`. For each shown
  frame it runs the user callback, uploads the ImGui draw data on its own CUDA
  stream, records the draws after the image draw, and adds the upload token to
  the frame's submit. ImGui context operations take the window-system mutex, so
  they never race event dispatch. At shutdown the operator waits for submitted
  work and releases the renderer before its device.

## Text and ImGui

`include/holoviz/text/` declares `TextRenderer`, which has an ImGui-backed
implementation and a push-constant monospace renderer. `HolovizOp`'s text layer
uses the monospace renderer. Its input format is decoded by `decode_text_records` in
`operators/src/holoviz_op/text_input.hpp`:

- Each row starts with a 16-byte `TextRunHeader`: `float x, y, size_px` and
  `uint32 color` (`0xAABBGGRR`). The row continues with up to `L` bytes of
  NUL-padded UTF-8.
- Rows with empty text are skipped.
- `max_glyphs` bounds the summed byte count per frame.
- The built-in font covers ASCII 32–127.
- The Runtime enforces the port's tensor contract (host-resident, `uint8`,
  rank 2) before `compute()`. A sample that violates it is a terminal
  `kProtocolError` that closes the session, and a producer whose declared
  layout disagrees is rejected at graph compile time.
- Record content the Runtime does not check is validated per sample: a row
  shorter than the header, unpacked rows, a non-finite position, a non-positive
  or non-finite `size_px`, or more bytes than `max_glyphs`. Such a sample is
  logged and the text layer is dropped for that activation only; the operator
  keeps running.

`include/holoviz/imgui/` provides `imgui::Renderer`. It supports
`ImGui::Image` through `register_image()` and event-driven GLFW input.
`imgui/ui.hpp` is the only header that exposes ImGui itself.

## Sharing definitions between shaders and C++

A shader and its C++ driver share push-constant layouts and constants through a
`*_interface.hpp` file, written in the common subset of Slang and C++ on top of
`<holoviz/shader_interop.hpp>`:

```cpp
#pragma once
#include <holoviz/shader_interop.hpp>

HOLOVIZ_SHADER_INTERFACE_BEGIN(my_app::my_shader)

HOLOVIZ_SHADER_CONSTANT uint kFlagInvert = 1u;

struct PushConstants {
  float2 scale;
  float2 translate;
  uint   flags;
  uint   pad;
};

HOLOVIZ_SHADER_INTERFACE_END
```

```cmake
holoviz_generate_shader_header(
    OUTPUT ... SLANG my_shader.slang NAMESPACE my_app::my_shader
    PAIRS main=vertex_main:fragment_main
    PUSH_CONSTANTS_TYPE my_app::my_shader::PushConstants
    PUSH_CONSTANTS_INCLUDE my_shader_interface.hpp
)
```

The generated header uses `static_assert` to check the struct's size and every
field offset against the layout that `slangc` reflected. Each shader needs its own
namespace. The layout rules are documented in `shader_interop.hpp`: no `float3`,
no `bool`, no scalar arrays, and explicit padding. The helper and
`holoviz_shader_compiler.py` are installed under `lib/cmake/holoscan/`, so
downstream projects with their own `slangc` can use them.

## Adding an operator library

Each operator ships as its own shared library, so an application loads only the
operators it links. All of an operator's names derive from one `<name>`:

| Item | Name |
| --- | --- |
| Sources | `operators/src/<name>_op/` |
| Public header | `<holoscan/visualization/<name>_op.hpp>` |
| Catalog header and entry point | `<holoscan/visualization/<name>_operator_catalog.hpp>`, `register_<name>_operator_catalog()` |
| CMake target, alias, file | `op_<name>`, `holoscan::visualization::op_<name>`, `libholoscan_op_<name>` |
| Export header and macro | `<holoscan/visualization/holoscan_operator_<name>_export.h>`, `HOLOSCAN_OPERATOR_<NAME>_EXPORT` |

To add an operator:

1. Declare the library in `operators/CMakeLists.txt` with
   `holoscan_visualization_add_operator_library(<name> SOURCES ... PRIVATE_LINKS ...)`.
   The helper is in `operators/cmake/VisualizationOperatorLibrary.cmake`. It
   generates the export header, hides unexported symbols, and installs the
   library into the module's export set. The build derives the
   `holoscan::visualization` umbrella, the installed-package check, the Python
   provider's links, the wheel payload, and the installed-consumer tests from
   this one declaration.
2. Write the catalog row in `operators/src/<name>_op/operator_catalog.cpp`.
   Declare its entry point in `<name>_operator_catalog.hpp`. Follow
   `operators/src/operator_catalog.cpp`: the row registers when the library
   loads, and the entry point reports the result.
3. Add the Python facade class and its stub to
   `python/holoscan_visualization/operators/__init__.py` and `__init__.pyi`.
4. Add the library to each release list that names the payload:
   `OPERATOR_LIBRARIES` in `python/tests/validate_wheel.py` and
   `python/tests/smoke_wheel.py`, `_OPERATOR_NAMES` in
   `python/tests/test_visualization.py`, and the core-package exclusion list in
   `tests/system/check_granular_cpack_debian_packages.cmake` at the SDK root.
5. Test the operator on its own library with
   `holoviz_operator_add_standalone_system_test()` in
   `operators/tests/system/CMakeLists.txt`. Document it in the README and the
   user guide.

If the registry cannot carry the operator's constructor arguments, such as a
C++ callback, declare the library with `CXX_ONLY`. A `CXX_ONLY` library is
built, installed, exported, and linked into the umbrella. It has no registry
row or catalog header, and the Python provider does not link or ship it. Skip
steps 2 and 3, and skip the Python lists in step 4. The core-package exclusion
list still names the library. `ImGuiOp` is declared this way.

## Tests and examples

- `tests/unit/` covers HoloViz and the Vulkan backend. `operators/tests/unit/`
  covers the layer renderer and `HolovizOp`, using headless image comparisons,
  and the single-image operators, using a real window or exclusive display.
  Those tests link the backend object library instead of the operator DSO.
  Python tests live under `python/tests/`, and installed-consumer tests under
  `tests/system/` and `operators/tests/system/`.
- CTest sets `HOLOVIZ_VALIDATION=1` for every test. Outside tests, validation is
  off unless that variable is `1`, `true`, or `on`.
- A machine with no usable GPU or window system prints a `[holoviz-skip]`
  sentinel, and CTest reports the test as *Skipped*. A feature-specific skip
  does not print the sentinel, so the test still reports *Passed*.
- The text renderer comparison tests need imgui's bundled Cousine TTF
  (`HOLOVIZ_TEST_MONO_TTF`) and skip when it is absent.

Example CMake conventions:

- `examples/core`, `examples/text`, and `examples/imgui` are HoloViz API
  samples. They are built only with the module tree and use the module-private
  `stb` and `examples/common` headers.
- `examples/operators/*` follow the `examples/` layout at the SDK root.
  `<example>/cpp/CMakeLists.txt` declares `project(holoscan_<example>)` and
  includes `CMakeLists.min.txt` only when `PROJECT_IS_TOP_LEVEL`.
- Examples install under `${HOLOVIZ_EXAMPLES_INSTALL_DIR}/<example>` in the
  `holoscan-visualization-examples` component. Example tests use
  `LABELS "examples;visualization"`.

## Known gaps

- `DevicePolicy::kSealed` is not implemented. Requesting it fails, and `seal()`
  returns an error. Avoiding GPU resource creation in steady state is a
  convention that `HolovizRenderBackend` upholds by construction. Nothing
  enforces it.
- Depth attachments are not implemented: `RenderPass::set_depth_image()` returns
  an error.
- `HolovizOp` scope:
  - No float image formats. Integer segmentation masks go through the LUT layer.
  - Non-pass-through `color_space` is rejected, except sRGB on 8-bit RGBA/BGRA.
  - No 3D or depth topologies, or per-vertex colors.
  - The LUT layer has one color table per layer: the declared `color_lut`, which
    samples on the optional `color_lut_input` port replace. Lookup is nearest
    (unnormalized) only.
  - Each operator drives a single device.
- Swapchain recreation is automatic on resizable surfaces. Surfaces that report
  no fixed extent, such as Wayland, still need an explicit `resize()`.
- There is no runtime shader compiler and no `VkPipelineCache` persistence.
- Lifetime rules for slices, descriptors, and attachments are documented in the
  headers, not enforced.
- CUDA interop error paths (import failures, context mismatches) have seen
  little exercise.
