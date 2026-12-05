# Alpha-blend N layers in CUDA (`compositor_example`)

`CompositorOp` blends N same-sized RGBA8 CUDA images into one, bottom to top, with straight-alpha
Porter-Duff "over", in a single CUDA kernel that reads each layer pixel once and writes each output
pixel once. This example feeds it N animated layers and shows the result in a window with
`WindowDisplayOp`, or directly on a display with `DirectDisplayOp`.
The same graph is written in C++ (`cpp/`) and Python (`python/`).

```mermaid
flowchart LR
    src["LayerSource<br/>one CUDA kernel launch per layer"]
    src -->|"layer_0: opaque background"| comp["CompositorOp<br/>input_0 .. input_N-1"]
    src -->|"layer_1: translucent discs"| comp
    src -->|"layer_2: HUD band + border"| comp
    src -->|"layer_3..: faint stripes"| comp
    comp -->|"output: ImageT RGBA8<br/>uint8 {H,W,4} CUDA"| display["WindowDisplayOp<br/>or DirectDisplayOp with --display"]
```

- `LayerSource` ticks at `--fps` and publishes one `schema::ImageT` (encoding `RGBA8`, a
  `uint8 {720, 1280, 4}` CUDA tensor with straight alpha) per layer on ports `layer_0` ..
  `layer_<N-1>`. Every layer of a frame carries the same capture time. The layer contents: 0 is an
  opaque animated background, 1 has three orbiting translucent discs, 2 has a dark translucent HUD
  band with a sweeping marker and a thin frame border, and every further layer adds faint moving
  diagonal stripes in its own hue.
- `LayerSource` publishes `layer_0` last in each frame, so its other layers are already
  available when `layer_0` arrives.
- `CompositorOp` is constructed with `--layers` inputs and the default 100 ms `max_input_age`.
  `layer_0` drives it: each `layer_0` frame produces one composite, drawing the freshest sample of
  every other layer on top. A layer whose producer has nothing new keeps its last sample for up to
  `max_input_age`, so a slower, unsynchronized producer (an inference overlay, say) would still be
  composited at `layer_0`'s rate. The side-layer edges must be depth-1 drop-oldest mailboxes:
  only that edge shape leaves room for the held sample, so the producer is never backpressured. The blended frame goes out on `output`.
- `WindowDisplayOp` shows each composite in a fixed 1280x720 window. Closing the window stops the
  run. With `--display`, `DirectDisplayOp` shows it full screen on a display that no desktop owns
  instead. Neither needs the image format declared in advance. The edge into the display is a
  depth-1 drop-oldest mailbox, so a stalled display costs one stale frame and never backpressures
  the compositor.
- With `--headless`, a frame counter replaces the display operator. The pipeline then runs without a display,
  and it prints how many frames it composited.

Every CUDA tensor pool (each `source/layer_<i>` and `compositor/output`) is bound to `--device`
with `CompileOptions::deployment.bind_tensor_output_device`.

## Build and run

The example is built with the visualization module when `HOLOSCAN_BUILD_EXAMPLES` is on. From the
SDK root (`./run launch` starts in the build directory):

```bash
./run launch --run-cmd "cmake --build . --target compositor_example"
./run launch --run-cmd "modules/visualization/examples/operators/compositor_example/cpp/compositor_example --layers 5"
./run launch --run-cmd "python3 ../modules/visualization/examples/operators/compositor_example/python/compositor_example.py --layers 5"
# Direct scanout to a display no compositor owns (DRM name from holoviz_direct_display --list)
./run launch --run-cmd "modules/visualization/examples/operators/compositor_example/cpp/compositor_example --display DP-3 --seconds 20"
```

The windowed run needs a display (`DISPLAY` set in the shell that invokes `./run`). The Python
script also needs CuPy (`cupy-cuda13x`).

Options (the same for both languages):

- `--layers N`: number of layers, 1 to 32 (default 3).
- `--seconds N`: stop after N seconds, 0 to 86400 (default 0 runs until Ctrl-C, the window
  closes, or `--frames` is reached).
- `--frames N`: the source completes after N frames and the run ends (default 0: no limit).
- `--fps N`: source frame rate, 1 to 1000 (default 60).
- `--device D`: CUDA device ordinal for every tensor pool (default 0). Without `--headless`, it
  must be the GPU that drives the window or display; the display operators reject frames from
  another device.
- `--headless`: count composited frames instead of opening a window. Mutually exclusive with
  `--display`.
- `--display [NAME]`: present directly to a display no compositor owns with `DirectDisplayOp`
  (no window system in the path). `NAME` is a case-sensitive
  substring of the DRM connector name (`DP-2`, `HDMI-A-1`); omit it to take the first free
  display. `holoviz_direct_display --list` prints the names with each display's ownership.
  Linux only, and no display server may own the GPU: stop the display manager
  (`sudo systemctl stop gdm`) and run from a TTY. The process needs `/dev/dri` access
  (`video`/`render` groups; `./run launch` adds both). There is no window to close, so the run
  ends with Ctrl-C, `--seconds`, or `--frames`. See "Exclusive display (direct-to-display, DRM)"
  in the [module developer guide](../../../DEVELOPER.md). The display runs at its largest
  resolution and its fastest refresh rate at that resolution, so a modeset may occur.

Malformed values are rejected before any CUDA or graph work with
`invalid --<option> value: '<value>'`.

## Tests

CTest runs the headless pipeline for 30 frames with 1, 3, and 8 layers in C++
(`EXAMPLE_COMPOSITOR.headless_*`) and with 3 layers in Python
(`EXAMPLE_COMPOSITOR_PY.headless_3_layers`). It also checks the argument rejections
(`EXAMPLE_COMPOSITOR_ARGS.*`, `EXAMPLE_COMPOSITOR_PY_ARGS.*`).
