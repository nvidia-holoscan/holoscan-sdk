# Single-input display operators (`image_display_example`)

Shows `DirectDisplayOp`, the minimal display operator: one image input, shown full screen on a
display acquired for exclusive scanout, with no window system in the path. The operator's only
configuration is which display to take and how frames reach it; the pixel format and size are
read from every frame. With `--window`, the same frames go to `WindowDisplayOp` instead, which
shows them in a fixed-size desktop window. With `--fullscreen`, they go to
`FullscreenWindowDisplayOp`, which covers a whole desktop monitor and is the way to drive a
G-SYNC panel. With `--imgui` (C++ only), they go to `ImGuiOp`, which
draws a Dear ImGui panel naming the frame's encoding, size and rate over a resizable window.

```mermaid
flowchart LR
    src["CyclingSource<br/>CUDA kernel, 60 Hz"] -->|"schema::ImageT (CUDA)"| op["DirectDisplayOp<br/>exclusive display"]
    src -.->|"--window"| win["WindowDisplayOp<br/>desktop window"]
    src -.->|"--fullscreen"| full["FullscreenWindowDisplayOp<br/>fullscreen window"]
    src -.->|"--imgui"| gui["ImGuiOp<br/>window + ImGui overlay"]
```

- `CyclingSource` (`cpp/cycling_source.*`) renders one animated test pattern (a hue sweep with a
  moving white bar) and emits it in every encoding `DirectDisplayOp` accepts: RGBA8, BGRA8, RGB8,
  RGBA16, MONO8, MONO16, YUYV, and NV12 (YUV as BT.709 limited range). It switches encoding every
  `--phase-seconds` and alternates between 1280x720 and 640x360 after each full pass. The color
  encodings should look identical on screen and the MONO ones as their gray equivalent; a
  difference points at a decoding problem.
- `python/image_display_example.py` is the same application authored in Python: a Python
  `CyclingSource` operator compiles the C++ example's render kernel with CuPy and writes each frame
  straight into its CUDA output loan, and `DirectDisplayOp` comes from
  `holoscan_visualization.operators`. Both versions draw the same picture and accept the same
  options, except `--imgui`: `ImGuiOp` takes a C++ callback and has no Python facade.
- `DirectDisplayOp` stretches each frame over the display, and `WindowDisplayOp` and `ImGuiOp`
  over the window. Each creates GPU textures the first time it sees an (encoding, size)
  combination and keeps them until it stops, so the first pass through the 16 combinations
  allocates and every later pass reuses what it has.
- The `--imgui` overlay (`make_frame_overlay()` in `cpp/image_display_example.cpp`) is a plain
  ImGui callback: it includes `<holoviz/imgui/ui.hpp>`, and the example links
  `holoscan::visualization::holoviz`, which exports the ImGui functions it calls.

## Build and run

The example is built with the visualization module when `HOLOSCAN_BUILD_EXAMPLES` is on. From the
SDK root, inside the build container (`./run launch` passes the display devices through with
`--device /dev/dri`):

```sh
./run launch --run-cmd "cmake --build . --target image_display_example -j"
./run launch --device /dev/dri --run-cmd "./modules/visualization/examples/operators/image_display_example/cpp/image_display_example --display DP-2 --seconds 40"
# Python version (needs CuPy, which the build container provides)
./run launch --device /dev/dri --run-cmd "python3 ../modules/visualization/examples/operators/image_display_example/python/image_display_example.py --display DP-2 --seconds 40"
```

To try the example on a desktop instead, replace `--display DP-2` with `--window`,
`--fullscreen`, or `--imgui` for the C++ version. The window needs only a running X11 or Wayland session. Closing
the window, or pressing ESC in the fullscreen window, requests a cooperative stop, and both
versions then exit with status 2.

Exclusive display needs a display no compositor owns: stop the display manager
(`sudo systemctl stop gdm`) or use a display the desktop does not drive, and run with access to
`/dev/dri` (`video` and `render` groups). `holoviz_direct_display --list` prints the DRM connector
names and which displays are free. See [Enable exclusive display](../../../../../docs/enable_exclusive_display.mdx)
for the full setup.

Options:

- `--window` show frames in a 1280x720 desktop window with `WindowDisplayOp` instead of on an
  exclusive display. It cannot be combined with `--display`.
- `--fullscreen [MONITOR]` show frames with `FullscreenWindowDisplayOp` in an undecorated window
  that covers the monitor the window system calls `MONITOR` (`DP-2` on X11). Omit the name for
  the primary monitor. ESC closes the window. It cannot be combined with `--window`, `--imgui`,
  or `--display`.
- `--imgui` (C++ only) show frames in a 1280x720 desktop window with `ImGuiOp` and a frame
  overlay. It cannot be combined with `--window` or `--display`.
- `--display NAME` case-sensitive substring of the DRM connector name (`DP-2`, `HDMI-A-1`).
  Omit it to take the first display no compositor owns.
- `--width W`, `--height H`, `--hz R` the mode to use with `--display` or `--fullscreen`.
  Nonzero values select the closest mode the display or monitor supports. With `--display`, each
  value left at 0 (the default) selects the largest resolution or the fastest refresh rate. With
  `--fullscreen`, zeros keep the monitor's current mode, and `--width` and `--height` must be
  given together. They cannot be combined with `--window` or `--imgui`.
- `--present-mode MODE` one of `auto` (default: FIFO-latest-ready when available, else FIFO),
  `fifo`, `fifo_latest_ready`, `mailbox`, `immediate`, `fifo_relaxed`.
- `--seconds N` run N × `--fps` frames and exit 0; the default 0 runs until Ctrl-C.
- `--phase-seconds N` time spent on each (encoding, size) combination (default 2).
- `--fps N` source frame rate, 1..1000 (default 60); frames are shown as they arrive.
- `--device D` CUDA device ordinal for the frame pool (default 0). It must be the GPU driving the
  display or window; the operators reject frames from another device.

## G-SYNC

`--fullscreen` is the G-SYNC test. A variable refresh panel only follows the frame rate when the
frame rate is below the mode's refresh rate, so pick an `--fps` value inside the panel's range,
for example 90 on a 144 Hz or faster panel:

```sh
# From the SDK root, on the desktop that drives the panel.
export __GL_SYNC_DISPLAY_DEVICE=DP-2   # only when DP-2 is not the primary output
# -e forwards the variable into the container; ./run launch passes no host variables by default.
./run launch -e __GL_SYNC_DISPLAY_DEVICE --run-cmd "./modules/visualization/examples/operators/image_display_example/cpp/image_display_example --fullscreen DP-2 --fps 90 --seconds 20"
```

Turn on the driver's indicator with
`nvidia-settings -a ShowGraphicsVisualIndicator=1 -a ShowVRRVisualIndicator=1`. While G-SYNC is
engaged it reads `FLIP` and `G-SYNC`. A `BLIT` label means the desktop is compositing the window;
on Ubuntu GNOME, turn off the AppIndicator legacy tray with
`gsettings set org.gnome.shell.extensions.appindicator legacy-tray-enabled false`. The panel must
also be the only active output on the X screen. With the default `--present-mode auto`, the
indicator reports `VSYNC OFF` even when the driver flips with G-SYNC; use `--present-mode fifo`
for a plain `VSYNC ON` reading. See [Enable G-SYNC](../../../../../docs/enable_gsync.mdx).

Invalid values are rejected before any graph or display work, which is what the example's CTest
entries check for both versions (`ctest -R 'EXAMPLE_IMAGE_DISPLAY(_PY)?_ARGS'`).
