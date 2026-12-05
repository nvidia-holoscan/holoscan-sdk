# Holoscan Vision sample pipeline

The C++ and Python variants compose the eight CV-CUDA-backed Holoscan Vision operators into one
compiled CUDA graph. A single source emits `schema::ImageT` images and Tensor remap maps, bounding
boxes, and scores with aligned capture times and frame IDs across three
deterministic frames. Each image carries its CUDA Tensor in `ImageT::data`
alongside dimensions, encoding, and sensor metadata. The
static remap map is published with the first frame and reused by `RemapOp`'s
`kLatest` map input for the remaining frames. The graph processes the streams
through independent image and detection branches, then verifies every image,
mask, capture time, clock domain, and frame ID on the host.

The implementations are in [`cpp/vision_pipeline.cpp`](cpp/vision_pipeline.cpp) and
[`python/vision_pipeline.py`](python/vision_pipeline.py). Both generate the same known RGB8,
remap-map, bounding-box, and score fixtures; no input files or downloads are required.
`BayerDemosaicOp` is outside this example because its input must be a Bayer mosaic.

```mermaid
flowchart LR
    source["PipelineSource<br/>three frame IDs and capture times"]

    subgraph image_branch["Image-processing branch"]
        direction LR
        resize["ResizeOp<br/>U8 HWC [4, 4, 3]"]
        crop["CustomCropOp<br/>U8 HWC [2, 2, 3]"]
        border["CopyMakeBorderOp<br/>U8 HWC [4, 4, 3]"]
        remap["RemapOp<br/>U8 HWC [2, 2, 3]"]
        convert["ConvertToOp<br/>F32 HWC [2, 2, 3]"]
        normalize["NormalizeOp<br/>F32 HWC [2, 2, 3]"]
        reformat["ReformatOp<br/>F32 CHW [3, 2, 2]"]
        image_sink["ImageSink<br/>verify pixels and metadata"]

        resize --> crop --> border --> remap --> convert --> normalize --> reformat --> image_sink
    end

    subgraph detection_branch["Detection branch"]
        direction LR
        nms["NonMaximumSuppressionOp<br/>U8 mask [1, 3]"]
        mask_sink["MaskSink<br/>verify mask and metadata"]

        nms --> mask_sink
    end

    source -- "ImageT stream: RGB8 HWC [4, 4, 3]" --> resize
    source -- "map once: F32 HWC [2, 2, 2]<br/>then kLatest reuse" --> remap
    source -- "boxes and scores streams: frame-aligned" --> nms
```

## What it demonstrates

- Chaining `ResizeOp`, `CustomCropOp`, `CopyMakeBorderOp`, `RemapOp`,
  `ConvertToOp`, `NormalizeOp`, and `ReformatOp` without staging intermediate
  tensors on the host.
- Streaming three frame-aligned image, bounding-box, and score samples through
  the graph, while publishing the static remap map only once for `kLatest`
  reuse at `RemapOp`.
- Reusing one causal map across the image stream at `RemapOp`, while joining
  each frame's boxes and scores at `NonMaximumSuppressionOp` by matching
  capture time and frame ID.
- Declaring the image tensor field with
  `.tensor_field(schema::ImageTensorFields::data)`, allocating it from a finite
  runtime tensor pool, and publishing it with `output.emit_tensor(loan, descriptor,
  metadata)`. In Python, declare the field with `produces_tensor(..., field="data")`
  and allocate it with `allocate_tensors(...)`; leaving the loan context publishes
  the image. Every tensor-producing output is bound to CUDA device 0 during compilation.
- Converting interleaved U8 image data to normalized planar F32 data while a
  parallel detection branch produces an NMS mask.
- Copying only the final tensors to the host to verify every frame's image
  values, detection mask, capture timestamp, source clock domain, and frame ID.
- Checking that image dimensions, encoding, precision, color space, ROI, and
  plane layouts describe the resulting pixels. The final planar F32 image has
  `CUSTOM` encoding, unspecified color space, unknown significant bits (255),
  zero ROI offsets, and three rebuilt plane layouts; its sensor header,
  exposure, and gain are preserved. Remap maps and NMS boxes, scores, and
  masks remain Tensor payloads.

## Build and test

From the SDK source root:

```bash
./run build --config \
  "-DHOLOSCAN_BUILD_VISION=ON -DHOLOSCAN_BUILD_PYTHON=ON -DHOLOSCAN_BUILD_EXAMPLES=ON -DHOLOSCAN_BUILD_TESTS=ON"
./run test --name '^VISION_PIPELINE_(PYTHON_)?EXAMPLE$' --verbose
```

On success, the example prints:

```text
vision_pipeline: image and detection branches passed
vision_pipeline_python: image and detection branches passed
```

The Python driver requires the matching Holoscan Core and Vision bindings, NumPy, CuPy,
CUDA, and CV-CUDA. The SDK development container supplies these dependencies. It uses the
runtime CUDA stream to fill finite tensor-pool loans and copies only the final tensors to
the host for validation. Image descriptors and Tensor samples carry the same capture times
and frame IDs in both branches. The map is published once and reused across all three frames.

To build both variants against an installed SDK that includes Holoscan Vision and its Python
bindings, configure this example directory:

```bash
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

Standalone builds enable Python examples by default when the selected SDK provides
Vision Python bindings. If the bindings are installed as a wheel in the selected Python
interpreter, pass `-DHOLOSCAN_BUILD_PYTHON_EXAMPLES=ON` to enable the Python example.
Pass `-DHOLOSCAN_BUILD_PYTHON_EXAMPLES=OFF` for C++ only, or configure `cpp/` directly as before.
In SDK builds, `HOLOSCAN_BUILD_PYTHON=OFF` omits the Python example.

The installed Python driver is under `${CMAKE_INSTALL_LIBDIR}/holoscan/examples/vision_pipeline/python`
on Unix and `${CMAKE_INSTALL_BINDIR}/holoscan/examples/vision_pipeline/python` on Windows, in the
`holoscan-vision-examples` component. From the installed `vision_pipeline` directory, run:

```bash
python3 python/vision_pipeline.py
```

Both CTest entries use a 30-second timeout and a shared GPU resource lock. They require a
usable CUDA device; absent devices or an insufficient driver return code 77, and CTest reports
a skip. Missing Python dependencies, backend errors, numerical mismatches, and metadata failures
fail the Python test.
GPU qualification requires both entries to pass without skips.
