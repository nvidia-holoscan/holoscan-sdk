# Pixel and color conversion pipeline

The C++ and Python variants compose `PixelFormatConverterOp` and `ColorSpaceConverterOp`:

```text
NV12 Rec.709 → RGBA U16/12-bit → RGBA U16/12-bit BT.2020 PQ → P010 BT.2020 PQ
```

The first pixel converter inserts configurable constant alpha; the color converter preserves it;
P010 output removes it. U16 codes remain MSB-aligned. The synthetic camera declares limited range
and left-sited chroma. The PQ conversion uses an explicit SDR reference white of 203 cd/m².
Only the demonstration sink copies data to the host and waits to inspect the result.

The implementations are in [`cpp/pixel_color_conversion.cpp`](cpp/pixel_color_conversion.cpp)
and [`python/pixel_color_conversion.py`](python/pixel_color_conversion.py). Both emit the same
4×4 NV12 fixture, author the converters with the same parameters, and verify the P010 encoding,
ten valid bits, BT.2020 PQ tag, two plane layouts, preserved frame identity, and zero padding
bits in every output word. In Python, the converters come from `holoscan_vision.operators` and
take their pixel formats as nested dictionaries.

Both drivers accept an optional alpha argument and the `--tone-mapped-srgb` flag. The flag
demonstrates a producer whose current pixels are encoded as sRGB after upstream tone mapping.
The source declares `ColorSpace_SRGB` and the operator converts that resulting encoding. It does
not undo upstream processing; an incorrect but plausible color tag cannot be detected. Changing
to PQ does not recreate lost highlights.

## Build and test

From the SDK source root, with the default configured Vision-enabled build directory. For
another configured directory, pass it as the first argument: `./run launch <build-directory> ...`.

```bash
./run launch --run-cmd \
  "cmake --build . --target pixel_color_conversion && \
   modules/vision/examples/pixel_color_conversion/cpp/pixel_color_conversion 0.5"
./run launch --run-cmd \
  "python3 ../modules/vision/examples/pixel_color_conversion/python/pixel_color_conversion.py 0.5"
./run test --name '^PIXEL_COLOR_CONVERSION_' --verbose
```

On success, the drivers print:

```text
pixel_color_conversion: NV12 -> RGBA16 -> BT.2020 PQ -> P010 passed
pixel_color_conversion_python: NV12 -> RGBA16 -> BT.2020 PQ -> P010 passed
```

With `--tone-mapped-srgb`, the message names the tone-mapped sRGB source instead. The Python
driver requires the matching Holoscan Core and Vision bindings, NumPy, CuPy, and CUDA; the SDK
development container supplies them.

To build both variants against an installed SDK that includes Holoscan Vision, configure this
example directory. Configuring `cpp/` directly builds only the C++ variant.

```bash
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

Standalone builds enable the Python example by default when the selected SDK provides Vision
Python bindings. If the bindings are installed as a wheel in the selected Python interpreter,
pass `-DHOLOSCAN_BUILD_PYTHON_EXAMPLES=ON`; pass `-DHOLOSCAN_BUILD_PYTHON_EXAMPLES=OFF` for C++
only. In SDK builds, `HOLOSCAN_BUILD_PYTHON=OFF` omits the Python example.

The CTest entries use a 30-second timeout and a shared GPU resource lock. They require a usable
CUDA device: absent devices return code 77 and CTest reports the tests as skipped. When the SDK
is configured with `HOLOSCAN_INSTALL_EXAMPLE_SOURCE`, the module's example install component
includes this source.
