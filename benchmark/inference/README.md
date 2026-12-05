# HoloInfer inference benchmarks

This directory holds Google Benchmark targets that measure HoloInfer's
TensorRT dispatch path. It is the long-term home for inference performance
coverage. Tracks CLARAHOLOS-3171.

## What runs today

`bench_inference_dispatch.cpp` provides two benchmark cases:

- **`TRT_IdentityFp32_Batch1_DispatchOverhead`** — one TRT inference of
  `identity_model.onnx` at FP32 batch 1, 3 x 256 x 256. The workload is
  trivially small on purpose: the number is dominated by HoloInfer dispatch,
  CUDA graph launch, and stream synchronization, not by TensorRT execute. It
  guards against regressions on the HoloInfer dispatch surface.
- **`TRT_RealCompute_Pending`** — placeholder slot for a non-trivial-compute
  TRT case. Registered so JSON consumers see the name; immediately
  `SkipWithMessage`'d until the implementation lands.

## Methodology

- **Timing** — Each iteration brackets `execute_inference()` with
  `cudaEventRecord` on the inference stream, then `cudaEventSynchronize` and
  `cudaEventElapsedTime`. The GPU time is reported through
  `state.SetIterationTime` (Google Benchmark is run with `UseManualTime`).
  Host end-to-end latency is captured separately with a `steady_clock`
  bracket and reported as `host_e2e_us`-style counters, so a measurement can
  distinguish host wakeup cost from GPU work.
- **Device scheduling** — `cudaSetDeviceFlags(cudaDeviceScheduleSpin)` is
  called before context creation to minimize host wake-up jitter on the
  tight syncs that frame each iteration. The choice is logged in the
  `[perf]` banner at process start.
- **Sample size** — 10,000 iterations per repetition, 5 repetitions. The
  regression gate uses the **median of repetition medians** on
  `gpu_p50_ns`. `p90` and `p99` are reported as counters but not gated:
  ~6 µs p99 at n = 200 is the 3rd-largest sample and unreasonably noisy.
- **Percentile method** — Lower nearest-rank:
  `samples[static_cast<size_t>(q * (n - 1))]` on the sorted sample vector.
  Chosen to match what most perf tools report by default. Documented in the
  source so the numbers are comparable.
- **Error handling** — Every `cudaEventSynchronize` /
  `cudaDeviceSynchronize` return is checked.  If any CUDA call or HoloInfer
  dispatch fails, the iteration is **not** counted toward the sample set
  and the benchmark terminates via `state.SkipWithError`, so error-path
  timings never mix with success-path samples. The checker and baseline-capture
  tool reject the entire result set if any matching repetition reports an error,
  including partial repetitions with counters. This validation happens before
  a missing baseline can cause SKIP.

## Regression gate

The `BENCHMARK_INFERENCE_DISPATCH_BASELINE_CHECK` CTest runs
`scripts/check_baseline.py`, which reads the benchmark JSON and the
committed baseline file:

```
benchmark/inference/baselines/<gpu_key>.json
```

A baseline file stores:

```json
{
  "gpu_key": "sm120_nvidia_rtx_pro_6000_blackwell_workstation_edition",
  "trt_version": "10.16.1.11",
  "driver_version": 13000,
  "cuda_runtime_version": 13000,
  "sm_clock_khz": 2415000,
  "measurements": {
    "TRT_IdentityFp32_Batch1_DispatchOverhead": {
      "p50_ns": 5650.0,
      "p50_stdev_ns": 120.0,
      "samples_per_rep": 10000,
      "repetitions": 5
    }
  },
  "updated_at": "2026-11-17",
  "updated_by_commit": "<sha>"
}
```

The gate formula is

```
margin_ns = max(3 * baseline.p50_stdev_ns, 0.10 * baseline.p50_ns)
PASS when current.p50_ns - baseline.p50_ns <= margin_ns
```

- The 3-sigma term is variance-derived from the baseline capture.
- The 10% floor keeps the gate sane for very low-noise baselines (where
  stdev underestimates realistic cross-run variability).
- If the baseline file for the current `gpu_key` is missing, the checker
  exits 77. CTest reads that as SKIP via `SKIP_RETURN_CODE`, so a fresh
  runner does not fail CI before its first-time baseline capture.

Example comparison (what the test expects, not the C++ EXPECT syntax):

```cpp
EXPECT_LE(current.p50_ns, baseline.p50_ns + margin_ns);
```

## Scope gate

`bench_inference_dispatch.cpp` currently runs on **compute capability 12.x**
GPUs (RTX/PRO Blackwell `sm120`, GB10/DGX Spark `sm121`). Everything else
exits 77 at `main()` with a clear `SKIP:` line:

- `cudaErrorNoDevice` → SKIP (no GPU present)
- `cc_major != 12` → SKIP (out of perf scope)
- Any other CUDA error → exit 1 so a broken driver (for example
  `cudaErrorInsufficientDriver` on a cc12 runner) does **not** silently
  drop coverage.

Note: cc 12.x is not all of Blackwell. B200 and B300 (cc 10.x) and Jetson /
IGX Thor (cc 11.0 under CUDA 13) are skipped. When their baselines land in
`baselines/`, the constant `kPerfScopeCcMajor` in the source can be
replaced with an explicit allow-list keyed off baseline presence; this is
the preferred end state.

## CI isolation

The benchmark tests carry the labels `benchmark;inference_benchmark` and
`RUN_SERIAL TRUE`. The default merge-request pipeline must run with
`ctest ... -LE benchmark` so these never share a GPU with other tests;
they are intended for the explicit perf job that runs with locked GPU
clocks and exclusive device access.

Note: `ctest -L` is a POSIX regex, so a label of `perf` or `inference_perf`
would be matched by `ctest -L inference` (regex substring match).
`inference_benchmark` is safe under the standard exclusion pattern because
`benchmark` is a canonical label already excluded by the default
merge-request pipeline.

## How to run locally

From the SDK root (`public/`), inside the build container:

```sh
./run build
ctest --test-dir build-x86_64/benchmark/inference \
      -L inference_benchmark --output-on-failure
```

Or launch the binary directly to see the raw Google Benchmark output and
the `[perf]` banner:

```sh
./build-x86_64/benchmark/inference/inference_dispatch_benchmark \
    --benchmark_filter=TRT_IdentityFp32_Batch1_DispatchOverhead \
    --benchmark_repetitions=5 \
    --benchmark_min_time=10000x \
    --benchmark_display_aggregates_only=false
```

## Capturing or refreshing a baseline

Baselines are per-GPU, hand-committed. Run the benchmark with JSON output,
then `scripts/update_baseline.py`:

```sh
./build-x86_64/benchmark/inference/inference_dispatch_benchmark \
    --benchmark_filter=TRT_IdentityFp32_Batch1_DispatchOverhead \
    --benchmark_repetitions=5 \
    --benchmark_min_time=10000x \
    --benchmark_display_aggregates_only=false \
    --benchmark_out=./bench.json \
    --benchmark_out_format=json

python3 benchmark/inference/scripts/update_baseline.py \
    --results ./bench.json \
    --baselines benchmark/inference/baselines \
    --commit $(git rev-parse HEAD)
```

Commit the resulting `benchmark/inference/baselines/<gpu_key>.json` and
link the MR that justifies the baseline move.
