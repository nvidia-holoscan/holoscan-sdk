# Pixel and color conversion benchmark

`vision_conversion_benchmark` measures the production conversion dispatch of the Vision pixel and
color converters: the same `ConversionExecutor` submission the operators use, including the private
selection between CV-CUDA and the fused CUDA kernel. It requires an SDK source-tree build with
Vision and SDK benchmarks enabled because it uses private conversion implementation headers.
Backend choice is not a user-facing operator option; each case reports the backend that dispatch
selected as its label.

The cases cover integer channel/alpha conversion, grayscale, normalized dtype conversion, NV12/P010,
sRGB, PQ and HLG at 1280×720, 1920×1080 and 3840×2160. `/GPU` cases time GPU execution per frame
and `/Submit` cases time one host submission.

From the SDK source root, using the default configured Vision-enabled build directory. For
another configured directory, pass it as the first argument: `./run launch <build-directory> ...`.

```bash
./run launch --standalone --run-cmd \
  'cmake -S .. -B . -DHOLOSCAN_BUILD_BENCHMARKS=ON && cmake --build . --target vision_conversion_benchmark -j 8'
./run launch --standalone --run-cmd \
  'benchmark/vision/vision_conversion_benchmark --benchmark_filter="/GPU" --benchmark_min_time=0.02s --benchmark_repetitions=3 --benchmark_out=conversion-gpu.json --benchmark_out_format=json'
./run launch --standalone --run-cmd \
  'benchmark/vision/vision_conversion_benchmark --benchmark_filter="/Submit" --benchmark_min_time=0.02s --benchmark_repetitions=3'
```

CTest smoke coverage is `BENCHMARK_VISION_CONVERSION`; unavailable GPUs return skip code 77,
while conversion errors fail the benchmark process.

## Timing

The `Time` column is manual per-frame time; do not use the Google Benchmark `CPU` column as
conversion latency. GPU timing uses CUDA events around graph replay containing 16 identical
submissions, divided by 16. Resources, buffers and input pixels are prepared before timing,
and both kernels and graph are warmed. `/Submit` cases time one host submission, including
descriptor wrapping and backend selection, with stream synchronization after the measured
interval to prevent an increasing queue from distorting the result. Host submission uses 64
samples per repetition, bounding wall time even for expensive HDR kernels.

These are conversion microbenchmarks. They exclude input upload, output allocation, metadata
planning, runtime scheduling and downstream work. Full operator/pipeline latency must be
measured in the application's graph. Fixed buffers can fit in cache, especially at smaller
resolutions; this is not a streaming DRAM bandwidth measurement.

## Provenance and caveats

Baseline measured 2026-10-27 on NVIDIA GB10 (aarch64), Release build for SM120, CUDA 13 and
CV-CUDA 0.19.0, before the FP32 destination-encoding optimization below. Values are medians of
three repetitions with warmed fixed buffers after a discarded warm-up pass. GPU columns are
microseconds per frame at each resolution; the host submit column is microseconds per submission
at 1080p and does not include GPU completion. Performance depends on
device, clock state, resolution, pitches and cache residency. The data shows the cost of particular
paths on one device and is not a guarantee for other hardware.

| Conversion | Backend | 720p | 1080p | 2160p | Host submit |
| --- | --- | ---: | ---: | ---: | ---: |
| BGRA8 → RGBA8 | CV-CUDA CvtColor | 5.6 | 19.0 | 293.5 | 2.6 |
| RGB8 → RGBA8 | CV-CUDA CvtColor | 5.5 | 13.1 | 263.0 | 2.6 |
| BGR16 → RGB16 | CV-CUDA CvtColor | 15.0 | 86.9 | 456.1 | 2.9 |
| RGB8 → gray (BT.601) | CV-CUDA CvtColor | 3.7 | 6.6 | 140.4 | 2.9 |
| RGB8 → RGB32F | CV-CUDA ConvertTo | 37.5 | 144.5 | 584.7 | 3.4 |
| RGBA16 → RGBA8 | CV-CUDA ConvertTo | 5.8 | 61.1 | 429.0 | 3.4 |
| NV12 → RGBA8 | fused kernel | 41.8 | 92.2 | 479.2 | 2.1 |
| RGBA8 → NV12 | fused kernel | 47.3 | 104.0 | 448.0 | 2.1 |
| RGBA16/12-bit → P010 | fused kernel | 48.3 | 109.9 | 469.6 | 2.1 |
| BGRA8 sRGB → Rec.709 | fused kernel | 61.0 | 137.6 | 564.2 | 2.1 |
| RGBA16/12-bit Rec.709 → PQ | fused kernel | 4463.6 | 10049.4 | 40089.0 | 2.2 |
| RGBA32F PQ → sRGB | fused kernel | 4085.2 | 9204.0 | 36729.1 | 2.2 |
| RGBA16 PQ → HLG | fused kernel | 4392.1 | 9888.8 | 39461.0 | 2.2 |

The CV-CUDA rows are L2-resident at 720p and 1080p and vary by several microseconds between
runs; compare paths at 2160p, where every case is DRAM-resident.

The following comparison was measured 2026-11-07 on the same GB10 configuration, with three
repetitions per case and `--benchmark_min_time=0.04s`. Both versions use the warmed CUDA graph
timing described above. Values are median GPU milliseconds per frame. Only destination encoding
changes: `powf`, `logf`, and `sqrtf` replace double-precision transcendentals, while breakpoint
comparisons and PQ's rational expression retain double precision.

| Conversion | Double encoding, 1080p | FP32 encoding, 1080p | Double encoding, 2160p | FP32 encoding, 2160p |
| --- | ---: | ---: | ---: | ---: |
| RGBA16/12-bit Rec.709 → PQ | 10.04 | 4.80 | 39.95 | 19.19 |
| RGBA32F PQ → sRGB | 9.17 | 6.65 | 36.68 | 26.62 |
| RGBA16 PQ → HLG | 9.88 | 7.92 | 39.42 | 31.64 |

Conversions involving PQ/HLG or a BT.2020 gamut change still decode source transfers and apply
HLG luminance scaling in double precision and renormalize integer source codes exactly. PQ/HLG
sources feeding the narrowing gamut matrix need that precision for the one-code contract near
cancelling gamut boundaries. On GPUs with reduced-rate FP64 it remains a substantial cost.
CV-CUDA is selected only where its numerical contract matches the converters'; see the
[backend coverage notes](../../modules/vision/DEVELOPER.md#conversion-backend-coverage).
