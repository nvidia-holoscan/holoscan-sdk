# LUT layer (`lut_layer_example`)

Shows the HolovizOp color lookup table (LUT) layer (`LUTLayerDesc` in C++, `LutLayer` in Python),
which colorizes an index mask through a palette. A typical use is a segmentation overlay. A source
renders three moving shapes: a disc that circles the center, a bar that slides left and right, and
a ring that pulses. It publishes each frame on two outputs:

- `scene` is a grayscale MONO8 image of the shapes in host memory. The `scene` image layer draws
  it.
- `labels` is a `uint8 {H, W}` label mask in CUDA device memory: 0 for background, 1 for the
  disc, 2 for the bar, and 3 for the ring. The `labels` LUT layer draws it over the image.

```mermaid
flowchart LR
    src["SceneSource<br/>320 x 240, 30 Hz"] -->|"MONO8 Image (host)"| scene["HolovizOp layer scene<br/>r8_unorm image"]
    src -->|"uint8 label Tensor (CUDA)"| labels["HolovizOp layer labels<br/>LUT, 4 entries"]
```

The LUT layer declares a four-entry palette in `color_lut`, one straight RGBA color per label:

| Label | Shape | Palette color |
| --- | --- | --- |
| 0 | Background | Transparent `(0, 0, 0, 0)` |
| 1 | Disc | Orange `(1, 0.35, 0.2, 1)` |
| 2 | Bar | Green `(0.2, 0.9, 0.3, 1)` |
| 3 | Ring | Blue `(0.25, 0.5, 1, 1)` |

Layers draw in declaration order, so the LUT layer composites over the image layer. Label 0 is
transparent, so the image shows through the background. The layer `opacity` (`--opacity`) scales
the alpha of every palette entry, so each shape appears as a tinted version of its gray level. The
LUT layer drives rendering (`LayerTrigger`).

A LUT layer's port takes a `Tensor`, so `add_lut_layer()` returns a `TensorLayerHandle`, and the
graph wires it with `tensor_layer_input()`. The mask must be in CUDA device or managed memory. Its
element type can be `uint8`, `uint16`, `uint32`, `int8`, `int16`, `int32`, or `float32`. An index
past the end of the palette selects the last entry.

- `cpp/lut_layer_example.cpp` renders the mask on the host and copies it into a CUDA tensor loan
  with `cudaMemcpyAsync` on the activation stream.
- `python/lut_layer_example.py` is the Python port. It renders the same frames with numpy, copies
  the mask into the CUDA tensor loan with CuPy, and declares the layers with the typed
  `ImageLayer` and `LutLayer` classes from `holoscan_visualization.operators`. It needs CuPy.

## Build and run

### C++

The example is built with the visualization module when `HOLOSCAN_BUILD_EXAMPLES` is on. From the
SDK root, inside the build container:

```sh
./run launch --run-cmd "cmake --build . --target lut_layer_example -j"
./run launch --run-cmd "./modules/visualization/examples/operators/lut_layer_example/cpp/lut_layer_example"
```

### Python

The Python port needs an SDK build with `HOLOSCAN_BUILD_PYTHON=ON` and CuPy. `./run launch` runs
in the build directory and puts its `python/lib` on `PYTHONPATH`:

```sh
./run launch --run-cmd "python3 ../modules/visualization/examples/operators/lut_layer_example/python/lut_layer_example.py"
```

### Options

- `--seconds N`: render N × `--fps` frames, then exit with status 0. The default 0 runs until you
  close the window or press Ctrl-C.
- `--fps N`: source frame rate in Hz, 1 to 1000. The default is 30.
- `--opacity A`: LUT layer opacity in [0, 1]. The default is 0.5. Use 1 to see the palette
  colors alone, or 0 to hide the overlay.
- `--device D`: CUDA device ordinal for the label mask. The default is 0. HolovizOp rejects a
  mask from another device, so on a host with more than one GPU, choose the GPU that drives the
  window.

A successful bounded run prints this line:

```text
lut_layer_example complete
```

The `EXAMPLE_LUT_LAYER_ARGS.*` (C++) and `EXAMPLE_LUT_LAYER_PYTHON_ARGS.*` (Python) tests check
that malformed options are rejected. `EXAMPLE_LUT_LAYER_PYTHON.window` runs the Python graph for
one second when a window is available. It is skipped when there is no window system or CuPy is not
installed.

To build the C++ variant against an installed SDK:

```sh
cmake -S cpp -B build && cmake --build build
```
