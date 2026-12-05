# Holoscan Vision developer guide

Holoscan Vision keeps the recognizable Holoscan module layout while using the
Holoscan SDK's top-level development workflow.

```text
vision/
├── examples/vision_pipeline/cpp/      # HSDK 5 example graph
├── cmake/                              # installed package configuration template
├── include/holoscan/vision/            # installed public API
├── src/
│   └── detail/                         # private tensor adapter and image metadata rules
└── tests/
    ├── cpp/                            # unit and CUDA pipeline tests
    └── installed_consumer/             # installed CMake package smoke test
```

There is deliberately no module-local Dockerfile, CLI wrapper, CI setup, or
lint configuration. Those responsibilities belong to HSDK.

## Build workflow

From the SDK source root:

```bash
./run build --config \
  "-DHOLOSCAN_BUILD_VISION=ON -DHOLOSCAN_BUILD_EXAMPLES=ON -DHOLOSCAN_BUILD_TESTS=ON"
./run test --options "-L vision" --verbose
./run lint
```

For a focused iteration in an existing SDK build tree:

```bash
./run launch . --run-cmd \
  "cmake --build build-arm64 \
   --target holoscan_vision_tests holoscan_vision_nvcv_warmup_tests vision_pipeline -j 5 && \
   ctest --test-dir build-arm64 --output-on-failure -L vision"
```

## Operator invariants

- Public headers expose only HSDK types; CV-CUDA types stay in private implementation files.
- Port names are stable public API and describe their payload (`input`,
  `output`, `map`, `boxes`, `scores`, or `mask`).
- Structural fields in each operator's typed Parameters determine its immutable
  plan capacity. Fixed-output operators use their output dimensions directly;
  shape-preserving operators inherit the connected input byte bound, with
  `ConvertToOp` additionally scaling for its output dtype. Only genuinely
  capacity-only dimensions remain explicit. Complete parameter loading requires
  those maxima and each `max_batch_size`.
- The seven scalar image operators expose `Input<schema::ImageT>` and
  `Output<schema::ImageT>` directly, without payload templates or Tensor
  compatibility variants. `Image.data` contains a CUDA HWC/NHWC tensor with
  scalar, pitch-linear interleaved storage. `ReformatOp` additionally supports
  CHW/NCHW. `RemapOp::map` and NMS ports remain `Tensor` ports.
- Validate image width/height, encoding, and any supplied plane descriptors
  against tensor dtype, channels, layout, and strides. Compatible scalar
  `CUSTOM` images are supported. Reject packed and chroma-subsampled encodings
  explicitly in these scalar image operations; pixel/color converters use their
  separate format planner for packed and subsampled storage.
- Tensor byte strides and spans submitted to CV-CUDA must fit its 32-bit kernel
  addressing. The pixel/color planner validates wider spans separately and uses
  its custom CUDA fallback when the CV-CUDA restrictions do not hold.
- Read Image inputs with `selected_sample()`, never an owning generated descriptor
  copy in the compute hot path. Validate and describe input pixels from the borrow.
  Keep the view, its references, and all nested pointees immutable and callback-local.
- Each image transform cold-prepares `sensor_io::ImageDescriptorScratch` in its
  private `Impl`. Initialize missing scratch before the operation-ready early return
  in `start()`, so partial initialization can be retried. Reuse prepared state across
  idempotent starts and restarts. Copy metadata field-wise into scratch, preserving
  its owners and capacities; never assign an Image into it or populate its `data`.
  Source Tensor ownership must not remain in an operator member after compute.
- With the supported CV-CUDA 0.19.x line, the adapter passes the original base
  pointer, shape, dtype, and byte strides to `nvcv::TensorWrapData` without a
  cleanup callback. The operators in this module copy wrapper metadata during
  submission and retain no per-submit device workspace. These are
  version-specific implementation properties, not CV-CUDA API guarantees.
- Retain every CV-CUDA operation handle through `Operator::stop()`. Runtime
  performs its terminal CUDA-stream quiescence after `stop()`, so the handle is
  destroyed later with the operator. `start()` must reuse a retained handle on
  a lifecycle restart instead of replacing it.
- Before creating that operation handle, cold-prepare two simultaneous NVCV Tensor handles
  (three for Remap and NMS). The private helper constructs and destroys metadata-only wrappers
  over a temporary host placeholder; NVCV 0.19 copies/validates these descriptors without
  dereferencing the address or querying CUDA. Never submit that placeholder to a GPU operation.
  This version-specific warmup performs no device allocation, retains no handle/backing, and
  changes no process-global pool policy. Preparation failure is retryable; an application-imposed
  insufficient handle limit fails startup with `kResourceExhausted`. Successful idempotent starts
  skip this preparation along with operation creation. Revalidate the metadata-only assumption
  on an NVCV upgrade.
- Operators submit on `ExecutionContext::cuda_stream()` and commit the output
  loan without a host synchronization. Image operators publish the updated
  descriptor with `output.emit_tensor`, attaching the runtime-pool loan without
  copying pixels.
  Runtime's Tensor read leases protect asynchronous pixel reads after compute returns;
  the host descriptor borrow does not. Unregistered side streams are not supported.
- Before adding an operator or changing the supported CV-CUDA line, recheck
  wrapper cleanup behavior, when metadata is copied, and whether submission
  retains asynchronous metadata or workspace. Extend the ownership strategy if
  any of those assumptions changes.
- New operator behavior needs an adapter/unit test and, when it touches device
  execution, a CUDA-gated graph test.

## Shared image metadata rules

`src/detail/image_metadata.hpp` defines the backend-independent
`ImageTensorView` and metadata transformation contract. It imports no CV-CUDA
or other backend headers, so future NPP adapters can use the same validation and
metadata rules. `ImageGeometryChange` describes preserve, crop, pad, resize,
and warp effects; `values_changed` and `preserves_precision` compose numeric
and sampling effects independently. Backend adapters supply actual tensor
shape, dtype, and byte strides instead of duplicating descriptor policy.

Keep the image header, exposure, and gain, along with sample capture time,
frame identity, trace identity, and flags. Rebuild width, height, encoding,
and planes from the output view. For batches, planes describe the first image;
the tensor batch stride locates each subsequent image.

Include `<holoscan/sensor_io/provenance.hpp>` and use
`sensor_io::derive_from(sample->metadata())` for a checked scalar borrow. The updated
descriptor carries image metadata; the emit options carry sample provenance:

```cpp
auto sample = input.selected_sample();
if (!sample) return make_unexpected(sample.error());
// Describe input pixels from sample->data(), not from metadata-only scratch.
auto copied = impl_->image_metadata->copy_metadata_from(sample->data());
if (!copied) return make_unexpected(copied.error());
auto& image = impl_->image_metadata->image();
// Update image metadata, fill the output loan on the admitted stream, and commit.
return output.emit_tensor(std::move(*loan), image, sensor_io::derive_from(sample->metadata()));
```

Scratch reserves four planes and a 512-byte frame ID; it preserves optional Header/Time
presence and rejects oversize copies before mutation. Complete wire-size validation
still happens at publication. Unchanged descriptors can bypass scratch and publish
`sample->data()` directly. See the SDK's
[compiled borrowed Image transform](../../examples/borrowed_image_transform/README.md)
for a self-contained authoring example. The module's Image sink also uses a read-only
borrow; Remap maps and NMS Tensor receives retain their existing ownership path.
This removes descriptor-copy allocations, not necessarily CV-CUDA/NVCV or transport
allocations; whole-operator performance requires separate measurement.

### Descriptor allocation qualification

The maintained [Core/Sensor I/O benchmarks](../../benchmark/runtime/README.md) retain owning,
borrowed, and prepared metadata-edit cases, with collection commands and counter boundaries.
The receive benchmark isolates descriptor access; the production graph benchmark separates
receive, metadata-copy, and publication allocations. These measure host descriptor work,
**not Vision callback or GPU timings**. Save generated JSON outside the SDK source tree, together
with the build/host provenance and interpretation.

`VisionImageMetadata.PreparedScratchEditsDoNotAllocateOnFirstOrRepeatedUse` adds a small
Vision-specific regression in the existing unit target: it counts C++ allocations around
scratch copying and the production Resize/Reformat metadata helpers on the first and 63 repeated
edits, including 512-byte frame IDs and three/four-plane output. It requires zero allocations,
but does not instrument receive, publication, native NVCV/CV-CUDA allocation, or a full callback.
The separate `VisionBorrowedImage` tests cover preparation/retry/restart for all nine Image
operators that construct CV-CUDA resources in `start()` (the seven scalar image operators and
both converters), and a repeated CUDA Resize graph with fanout, provenance, and source
immutability checks.

Run these checks with the SDK container's existing `holoscan_vision_tests` target and
`ctest -R 'VisionBorrowedImage|VisionImageMetadata.PreparedScratch' --output-on-failure`.
The existing `BENCHMARK_RUNTIME_DESCRIPTOR_RECEIVE` and `BENCHMARK_RUNTIME_DESCRIPTOR_GRAPH`
CTest smokes guard their harnesses; they are not controlled timing collection. No Vision-specific
benchmark target or production allocation instrumentation is needed for this qualification.

This establishes removal of the reviewed owning descriptor-copy cost. It does not establish a
whole-callback zero-allocation property or an end-to-end speedup: CUDA execution can dominate
these sub-microsecond host savings. Profile native wrappers or whole operators separately if a
workload needs that evidence; retain new measurements separately from the historical results.

The dedicated `holoscan_vision_nvcv_warmup_tests` executable keeps native `malloc` interposition
out of `holoscan_vision_tests`. Its hook is live throughout the dedicated process even when the
thread-local counting/failure flags are off. The `VisionNvcvWarmupDeathTest` cases re-execute a
fresh process for each operator,
then require zero first/repeated `malloc` calls when wrapping its two or three Tensors after
`start()`. A glibc-only, thread-local test probe is needed because the distributed NVCV library
statically links its C++ allocator and bypasses the existing `operator new` counter. A cold control
proves that the native probe observes the installed library's allocations; non-glibc skips do not
qualify this behavior. This probe does not intercept other native allocation entry points.
Other cases check cold-allocation failure, partial-handle cleanup, caller-controlled fixed capacity,
and startup retry. Build `holoscan_vision_nvcv_warmup_tests`, then run
`ctest -R VisionNvcvWarmup --output-on-failure`. Build both Vision test targets before running
the complete `ctest -L vision` suite.
This avoids normal cold handle-pool initialization during first compute, but is not an exclusive
reservation: other NVCV users, higher concurrent demand, or later application pool reconfiguration
can still cause growth or failure. CUDA kernel/module and NVTX initialization are not warmed here.

NMS observes both boxes and scores with `sensor_io::ProvenanceAccumulator` and
emits its Tensor with the merged options. Remap treats its selected map as
configuration: preserve image capture time, frame identity, and trace identity,
and union the image and map flags, including when the map is retained.
After updating the descriptor, the metadata helper validates its agreement with
the output view. Backend adapters must still validate tensor geometry, strides,
and schema field representability before calling the helper; schema encoding
also validates the descriptor against the committed output tensor.

- Crop adds the origin to ROI offsets with checked arithmetic and shifts Bayer
  phase according to crop parity.
- Padding subtracts left/top from ROI offsets only if both remain nonnegative;
  otherwise reset both offsets. Any padding invalidates a Bayer encoding,
  yielding `CUSTOM`.
- Resize invalidates ROI and Bayer claims only when spatial dimensions change.
  Warp always resets ROI offsets and converts Bayer encoding to `CUSTOM`.
- Nearest resize preserves significant bits. Nearest image sampling during
  remap also preserves them when borders are zero or copy existing samples.
  Zero or sample-copy padding preserves them as well. Other interpolation and
  nonzero synthetic constant borders mark significant bits unknown. Resize and border
  operations that leave geometry unchanged preserve these claims.
- Unscaled lossless casts retain source `significant_bits`, expanding zero to
  the input container width when the dtype changes. Lossy casts and value-changing
  transforms set `schema::kUnknownImageSignificantBits` (255); zero retains its
  meaning of full container width. Dtype changes or value-changing transforms
  clear `color_space`; identity normalization and identity conversion preserve
  both fields. Dtype conversion chooses a corresponding named encoding where one
  exists and `CUSTOM` otherwise. Geometric operations preserve color space.
- Layout conversion preserves color space and significant bits. RGB8/BGR8 map
  to planar `R8_G8_B8`/`B8_G8_R8`, and those map back to interleaved RGB8/BGR8.
  Unsupported encoding/layout combinations become `CUSTOM`.

Test this helper independently of GPU execution, then cover operator wiring and
pixel behavior in CUDA-gated graph tests. See the public headers and
[image metadata contract](README.md#image-metadata) for operator-specific rules.

## Packaging

`HOLOSCAN_BUILD_VISION` controls the module and defaults to `ON`. Installation exports
`holoscan::vision` through the `vision` component of `holoscan-config.cmake` and
assigns files to the `holoscan-vision` CPack component. The granular CPack Debian
path packages the module separately from `holoscan-core`; set `HOLOSCAN_BUILD_VISION=OFF`
for a source build that omits it.

Published SDK Debian packages use shared SDK libraries and bundle the CV-CUDA
runtime. Developers can instead build the SDK from source with
`-DBUILD_SHARED_LIBS=OFF -DHOLOSCAN_BUILD_PYTHON=OFF` and generate a local static
Debian package.

The static Vision package declares a `cvcuda0-dev` dependency in the supported
version range for downstream development. Manually install the matching
CV-CUDA development and runtime Debian packages for your architecture and CUDA
version from the [CV-CUDA release assets](https://github.com/CVCUDA/CV-CUDA/releases).

Static builds also require NPP development files, including the static archives
that the standard SDK container removes.

## Conversion backend coverage

Pixel/color conversion uses the private planner in `src/detail/conversion_plan.cpp`, the
retained backend handles in `conversion_executor.cpp`, and fused fallbacks in
`conversion_kernel.cu`. Public descriptors are independent of backend enums. Both operators
create CV-CUDA handles in `start()` and retain them through terminal runtime quiescence.
Submission borrows source/output storage and uses the runtime stream. It performs no device
allocation, pixel staging, intermediate-image allocation, or host synchronization. Backend
submission errors propagate; they never cause a second submission through another backend.

| Conversion | Implementation | Eligibility |
| --- | --- | --- |
| RGB/BGR/RGBA/BGRA channel reorder, alpha add/drop | CV-CUDA `CvtColor` | Matching U8/full-width U16; inserted alpha must be opaque. |
| Gray → RGB/BGR | CV-CUDA `CvtColor` | Matching U8/full-width U16. |
| RGB/BGR/RGBA/BGRA → gray | CV-CUDA `CvtColor` | U8 with BT.601 luma coefficients. |
| Same-layout normalized U8 ↔ U16, U8/U16 → F32 | CV-CUDA `ConvertTo` | Full-width integer source/destination; no transfer/gamut change. |
| sRGB ↔ Rec.709 | Fused CUDA FP32 transfer kernel | Shared primaries; precise evaluation near encoding breakpoints. |
| Other transfers, gamut conversion, PQ/HLG | Fused CUDA compensated FP32/precise transfer kernel | Explicit luminance parameters where required. |
| Packed formats, YUV, partial-bit U16, F32 source, custom alpha | Fused CUDA pixel kernel | Preserves the complete public range, siting, clipping and packing contract. |

CV-CUDA dispatch is further limited to CUDA vector alignment for each pixel/row, signed 32-bit
byte strides and full addressed spans, width at most `INT32_MAX - 31` (launch arithmetic
headroom), and height at most 65535. These are conservative eligibility choices of this module
rather than limits of the supported CV-CUDA line, which selects 64-bit strides itself for wider
spans; valid layouts outside them use the 64-bit-addressed fallback.
F32 channel copies stay custom because the public contract clips NaN/infinities and out-of-range
values. Partial-bit U16 stays custom to discard input padding and write zero output padding.
`Image.significant_bits` is coded precision, the valid-bit width a consumer uses to decode a
component. Converter output reports the destination representation's width because the codes
were normalized into it, whereas the scalar transforms publish the unknown sentinel after a
value-changing cast that leaves no defined width. `image_pixel_format()` resolves unknown input
precision to full width only for U8 and fixed-field packed inputs and rejects it for U16 and F32
unless the operator declares the width. The planner's `DeclaredInput` carries the converter's
`input_color_space`, `input_color_range`, `input_chroma_location` and `input_significant_bits`;
`make_pixel_plan()` and `make_color_plan()` resolve each field before validation, filling in only
an unspecified or unknown value, rejecting a tagged frame that disagrees with a diagnostic that
names the field and both values (zero and the container width count as the same `significant_bits`
spelling, and a declared width that does not fit the storage is reported against the parameter),
and recording the resolved color space in `ConversionPlan::color.source` so
`update_conversion_metadata()` publishes it. Nothing is inferred from pixel values.
Integer normalization ratios have odd denominators, so nearest-even and half-up rounding agree.
Integer → F32 normalization can differ by a few ULPs between backends because CV-CUDA
multiplies by a rounded reciprocal while the fused kernel divides; both remain within the
`2e-5` absolute normalized F32 error contract.
CV-CUDA's U16 BT.601 fixed-point coefficients can exceed the one-code error budget, and its
`GRAY2BGRA` implementation replicates gray into alpha; both cases therefore stay custom. Its
`RGB2GRAY_TV` code family truncates a torchvision-weighted single-precision sum (0.2989 red), so
it does not meet the half-up rounding contract either.

Neither CV-CUDA `CvtColor` nor `AdvCvtColor` implements the complete normalized YCbCr,
bilinear reconstruction, siting-aware box reduction and HDR contract. The generic YUV names
are not a proof of matching semantics: `AdvCvtColor`, including its full-range `_ER` color
specifications, computes full-range 8-bit arithmetic only, reinterprets limited-range input as
full range, replicates or box-averages 4:2:0 chroma without siting, and accepts no 16-bit or
floating-point samples, so no YUV pair is eligible. No NPP dependency or intermediate
conversion chain is needed. Same-color-space operations may use the pixel/CV-CUDA path because
transfer and gamut processing are bypassed.

Transfer equations follow [BT.2100](https://www.itu.int/rec/R-REC-BT.2100),
[BT.709](https://www.itu.int/rec/R-REC-BT.709), and
[BT.2020](https://www.itu.int/rec/R-REC-BT.2020).
D65 gamut matrices are derived from the specified xy primaries. Source transfer decoding and HLG
luminance scaling in the shared PQ/HLG/BT.2020 kernel use double precision. Integer source codes
are renormalized in double rather than taken from their FP32 load, and the linear gamut stage uses
FP32 value/residual pairs with FMA error compensation. PQ or HLG sources feeding the narrowing
BT.2020 → Rec.709 matrix need these guard digits for the one-U16-code tolerance near nearly
cancelling gamut boundaries.
Destination encoding follows that sensitive arithmetic and uses FP32 `powf`, `logf`, and `sqrtf`.
Its breakpoint comparisons retain the double-precision input: rounding first can cross Rec.709's
discontinuity and introduce a 17-code U16 error. PQ's rational expression also stays in double
before its final power, which amplifies rounding near one. Alpha bypasses all transfer/gamut
processing. Do not enable unsafe fast math for these kernels.
`ColorTransform::display_referred_sdr` (set by the planner from `sdr_reference` only for SDR/HDR
pairs) swaps the Rec.709/BT.2020 OETF pair for the BT.1886 EOTF (`pow(v, 2.4)` in double on the
decode side) and its inverse (`powf(v, 1/2.4)` on the encode side) following
[BT.2408](https://www.itu.int/pub/R-REP-BT.2408); a pure power has no breakpoint and preserves
relative error, so the FP32 encode keeps the one-code contract. sRGB keeps its own curve under
both conventions and SDR pairs never set the flag, which keeps their FP32 fast path.

The fused pixel kernel is instantiated once generically and once per frequently converted
format pair: subsampled YUV (NV12, P010, I420, YUYV, UYVY) to and from the RGB family at U8 and
U16, plus same-element-type sRGB ↔ Rec.709 within the RGB family. A specialization fixes the
YUV layout, the element types and the YUV bit depth at compile time and keeps channel order,
alpha presence and the RGB side's U16 valid bits at runtime; `launch_conversion()` selects the
first matching instantiation and otherwise the generic kernel. Because a fixed field only replaces a runtime value the dispatcher has already
verified, every instantiation computes exactly what the generic kernel computes.
`ConversionKernelSelection::kGeneric` bypasses the specializations, and
`SpecializedKernelsMatchGenericInstantiationByteForByte` in the shared test suite launches both
instantiations for every specialized pair in both directions and requires identical bytes;
`conversion_specialized()` confirms each pair reached a specialization. The reference tests then
validate every pair against the CPU reference within one code.

The CPU references independently derive gamut matrices from chromaticities and integrate chroma
footprints in double precision. Keep boundary-cancellation and HLG inverse-OOTF clipping cases
when changing the numerical path. Exhaustive U8/U16 normalization, dense SDR/HDR and wide-gamut
ramps, transfer breakpoint neighbors after gamut conversion, CV-CUDA capture/replay, and repeated
runtime sessions exercise backend selection and lifetime. CUDA graph tests must continue to
observe one kernel node.

Build and run the [conversion benchmark](../../benchmark/vision/README.md) when changing
backend policy or kernels. It measures production dispatch at 720p, 1080p and 4K, labels each
case with the backend that dispatch selected, and reports GPU execution separately from host
submission cost.
