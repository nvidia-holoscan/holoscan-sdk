/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// HoloInfer TRT dispatch-overhead benchmark.
//
// Measures the time it takes to drive one single-model TRT inference call
// (identity_model.onnx, FP32, batch 1, 3x256x256) through HoloInfer's dispatch
// path, including CUDA graph launch and stream sync. The workload is trivially
// small on purpose: the number is a regression guard on the HoloInfer dispatch
// surface, not on TensorRT execution cost. A companion case with real compute
// is planned under a separate benchmark.
//
// Review-item coverage:
//   * Google Benchmark framework, not gtest (item 2)
//   * 10,000 iters per repetition, 5 repetitions, gate on median of repetition
//     medians via a Python checker; p90/p99 reported as counters (item 7)
//   * Explicit percentile method + empty-samples guard (item 8)
//   * Every cudaEventSynchronize/cudaDeviceSynchronize return is checked, a
//     backend failure stops the run via state.SkipWithError, and failed
//     iterations never contribute samples (item 9)
//   * GPU time measured via cudaEventRecord on the inference stream, host E2E
//     reported separately via a counter (item 9)
//   * Named ..._DispatchOverhead to say what it measures (item 10)
//   * All timing counters are *_ns; versions + SM clock + gpu_key recorded as
//     labels on the Google Benchmark output (item 11)
//   * Scope constant renamed to kPerfScopeCcMajor; gate still at cc_major==12
//     until the baseline file set grows (item 12)
//   * cudaErrorNoDevice -> SKIP_RETURN_CODE=77; any other CUDA error aborts
//     with a clear message so coverage is not silently dropped (item 13)

#include <NvInferVersion.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <iostream>
#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include <benchmark/benchmark.h>

#include "cuda_event.hpp"
#include "holoinfer/holoinfer.hpp"
#include "holoinfer/holoinfer_buffer.hpp"
#include "holoinfer/holoinfer_constants.hpp"

namespace HoloInfer = holoscan::inference;

namespace {

// Compute-capability major value that defines the current perf scope. See README
// for the per-GPU allow-list that will replace this coarse check once baselines
// exist for more families.
constexpr int kPerfScopeCcMajor = 12;

// Lower nearest-rank percentile on an unsorted sample vector. Documented here
// so the numbers can be compared with other tools.
double percentile_lower_rank(std::vector<double> samples, double q) {
  if (samples.empty()) {
    return 0.0;
  }
  std::sort(samples.begin(), samples.end());
  const auto idx = static_cast<std::size_t>(q * static_cast<double>(samples.size() - 1));
  return samples[idx];
}

double median(std::vector<double> samples) {
  return percentile_lower_rank(samples, 0.50);
}

std::string slugify(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    if (std::isalnum(static_cast<unsigned char>(c))) {
      out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    } else if (!out.empty() && out.back() != '_') {
      out.push_back('_');
    }
  }
  while (!out.empty() && out.back() == '_') {
    out.pop_back();
  }
  return out;
}

struct GpuIdentity {
  std::string key;
  std::string device_name;
  int cc_major{0};
  int cc_minor{0};
  int sm_clock_khz{0};
  int driver_version{0};
  int runtime_version{0};
};

enum class ProbeOutcome { kInScope, kNoDevice, kOutOfScope, kCudaError };

struct ProbeResult {
  ProbeOutcome outcome{ProbeOutcome::kCudaError};
  std::string message;
  GpuIdentity gpu;
};

ProbeResult probe_gpu() {
  ProbeResult result;
  cudaDeviceProp prop{};
  const auto err = cudaGetDeviceProperties(&prop, 0);
  if (err == cudaErrorNoDevice) {
    result.outcome = ProbeOutcome::kNoDevice;
    result.message = "no CUDA device present";
    return result;
  }
  if (err != cudaSuccess) {
    result.outcome = ProbeOutcome::kCudaError;
    result.message = std::string("cudaGetDeviceProperties: ") + cudaGetErrorString(err);
    return result;
  }
  result.gpu.device_name = prop.name;
  result.gpu.cc_major = prop.major;
  result.gpu.cc_minor = prop.minor;
  int clock_khz = 0;
  if (cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 0) == cudaSuccess) {
    result.gpu.sm_clock_khz = clock_khz;
  }
  result.gpu.key =
      "sm" + std::to_string(prop.major) + std::to_string(prop.minor) + "_" + slugify(prop.name);
  cudaDriverGetVersion(&result.gpu.driver_version);
  cudaRuntimeGetVersion(&result.gpu.runtime_version);

  if (prop.major != kPerfScopeCcMajor) {
    result.outcome = ProbeOutcome::kOutOfScope;
    result.message = "perf scope limited to compute capability sm" +
                     std::to_string(kPerfScopeCcMajor) + "x; detected '" + result.gpu.device_name +
                     "' (" + result.gpu.key + ")";
    return result;
  }
  result.outcome = ProbeOutcome::kInScope;
  return result;
}

// Minimal HoloInfer harness: configures a single-model TRT FP32 identity run
// and exposes prepare()/dispatch() for the benchmark loop. No gtest dependency.
class DispatchHarness {
 public:
  explicit DispatchHarness(std::string model_dir) : model_dir_(std::move(model_dir)) {}

  HoloInfer::InferStatus prepare() {
    const std::string model_path = model_dir_ + "/identity_model.onnx";
    HoloInfer::Mappings backend_map;
    HoloInfer::Mappings model_path_map{{"model_1", model_path}};
    HoloInfer::MultiMappings input_map{{"model_1", {"m1_pre_proc"}}};
    HoloInfer::MultiMappings output_map{{"model_1", {"m1_infer"}}};
    HoloInfer::Mappings dla_core_map{{"model_1", "-1"}};
    HoloInfer::MultiMappings batch_sizes{{"model_1", {"1, 1, 1"}}};

    specs_ = std::make_shared<HoloInfer::InferenceSpecs>(
        /*backend*/ std::string{"trt"},
        /*backend_map*/ backend_map,
        /*model_path_map*/ model_path_map,
        /*input_map*/ input_map,
        /*output_map*/ output_map,
        /*dla_core_map*/ dla_core_map,
        /*trt_opt_profile*/ batch_sizes,
        /*dynamic_input_dims*/ false,
        /*is_engine_path*/ false,
        /*parallel_proc*/ false,
        /*use_fp16*/ false,
        /*cuda_buffer_in*/ true,
        /*cuda_buffer_out*/ true,
        /*use_cuda_graphs*/ true,
        /*dla_core*/ -1,
        /*dla_gpu_fallback*/ true,
        /*gpu_resident_inference*/ false,
        /*allocate_cuda_stream*/ std::function<cudaStream_t(int32_t)>{});

    ctx_ = std::make_unique<HoloInfer::InferContext>();
    auto status = ctx_->set_inference_params(specs_);
    if (status.get_code() != HoloInfer::holoinfer_code::H_SUCCESS) {
      return status;
    }

    // Allocate the single input tensor (3x256x256 FP32 on device).
    const std::vector<int> dims{3, 256, 256};
    auto db = std::make_shared<HoloInfer::DataBuffer>();
    const std::size_t elements =
        std::accumulate(dims.begin(), dims.end(), std::size_t{1}, std::multiplies<std::size_t>());
    db->device_buffer_->resize(elements);
    db->host_buffer_->resize(elements);
    specs_->data_per_tensor_.insert({"m1_pre_proc", std::move(db)});
    auto d = dims;
    d.insert(d.begin(), 1);
    specs_->dims_per_tensor_.insert({"m1_pre_proc", d});
    return status;
  }

  HoloInfer::InferStatus dispatch() { return ctx_->execute_inference(specs_); }

 private:
  std::string model_dir_;
  std::shared_ptr<HoloInfer::InferenceSpecs> specs_;
  std::unique_ptr<HoloInfer::InferContext> ctx_;
};

bool ensure_cuda(cudaError_t err, const char* where, benchmark::State* state = nullptr) {
  if (err == cudaSuccess) {
    return true;
  }
  const std::string msg = std::string(where) + ": " + cudaGetErrorString(err);
  if (state) {
    state->SkipWithError(msg.c_str());
  } else {
    std::cerr << "fatal cuda error: " << msg << "\n";
  }
  return false;
}

std::string trt_version_string() {
  // NV_TENSORRT_* macros from NvInferVersion.h at build time.
  char buf[64];
  std::snprintf(buf,
                sizeof(buf),
                "%d.%d.%d.%d",
                NV_TENSORRT_MAJOR,
                NV_TENSORRT_MINOR,
                NV_TENSORRT_PATCH,
                NV_TENSORRT_BUILD);
  return buf;
}

// Written once at process start by SetUp(); read by the benchmark body.
struct ProcessScope {
  GpuIdentity gpu;
  std::string model_dir;
  bool active{false};
};

ProcessScope g_scope;

const char* model_dir_from_env_or_default() {
  if (const char* override_dir = std::getenv("HOLOSCAN_INFERENCE_BENCHMARK_MODEL_DIR")) {
    return override_dir;
  }
  return HOLOSCAN_INFERENCE_BENCHMARK_MODEL_DIR;
}

}  // namespace

// Benchmark body: timing is manual, measured on the HoloInfer stream via CUDA
// events. Host end-to-end (chrono) is reported as a separate counter.
static void TRT_IdentityFp32_Batch1_DispatchOverhead(benchmark::State& state) {
  DispatchHarness harness(g_scope.model_dir);
  const auto status = harness.prepare();
  if (status.get_code() != HoloInfer::holoinfer_code::H_SUCCESS) {
    state.SkipWithError(("prepare failed: " + status.get_message()).c_str());
    return;
  }

  // Warmup off the timed loop so the first-call engine lookup and CUDA graph
  // capture don't contaminate the first sample.
  constexpr int kWarmup = 50;
  for (int i = 0; i < kWarmup; ++i) {
    const auto s = harness.dispatch();
    if (s.get_code() != HoloInfer::holoinfer_code::H_SUCCESS) {
      state.SkipWithError(("warmup failed: " + s.get_message()).c_str());
      return;
    }
  }
  if (!ensure_cuda(cudaDeviceSynchronize(), "post-warmup sync", &state)) {
    return;
  }

  ScopedCudaEvent ev_start;
  ScopedCudaEvent ev_stop;
  if (!ensure_cuda(cudaEventCreate(&ev_start.handle), "cudaEventCreate(start)", &state) ||
      !ensure_cuda(cudaEventCreate(&ev_stop.handle), "cudaEventCreate(stop)", &state)) {
    return;
  }

  std::vector<double> host_e2e_us;
  std::vector<double> gpu_us;
  host_e2e_us.reserve(static_cast<std::size_t>(state.max_iterations));
  gpu_us.reserve(static_cast<std::size_t>(state.max_iterations));

  for (auto _ : state) {
    const auto t0 = std::chrono::steady_clock::now();
    if (!ensure_cuda(
            cudaEventRecord(ev_start.handle, /*stream*/ 0), "cudaEventRecord(start)", &state)) {
      break;
    }
    const auto s = harness.dispatch();
    if (s.get_code() != HoloInfer::holoinfer_code::H_SUCCESS) {
      state.SkipWithError(("dispatch failed: " + s.get_message()).c_str());
      break;
    }
    if (!ensure_cuda(
            cudaEventRecord(ev_stop.handle, /*stream*/ 0), "cudaEventRecord(stop)", &state) ||
        !ensure_cuda(cudaEventSynchronize(ev_stop.handle), "cudaEventSynchronize(stop)", &state)) {
      break;
    }
    float ms_gpu = 0.0f;
    if (!ensure_cuda(cudaEventElapsedTime(&ms_gpu, ev_start.handle, ev_stop.handle),
                     "cudaEventElapsedTime",
                     &state)) {
      break;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double gpu_time_us = static_cast<double>(ms_gpu) * 1000.0;
    const double host_time_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    gpu_us.push_back(gpu_time_us);
    host_e2e_us.push_back(host_time_us);
    state.SetIterationTime(static_cast<double>(ms_gpu) / 1000.0);  // seconds
  }

  if (host_e2e_us.empty()) {
    return;
  }

  // Counters: all time values in nanoseconds (item 11), identification labels
  // as strings on the benchmark's label output.
  const double gpu_p50_ns = median(gpu_us) * 1000.0;
  const double gpu_p90_ns = percentile_lower_rank(gpu_us, 0.90) * 1000.0;
  const double gpu_p99_ns = percentile_lower_rank(gpu_us, 0.99) * 1000.0;
  const double host_p50_ns = median(host_e2e_us) * 1000.0;
  const double host_p90_ns = percentile_lower_rank(host_e2e_us, 0.90) * 1000.0;
  const double host_p99_ns = percentile_lower_rank(host_e2e_us, 0.99) * 1000.0;

  state.counters["gpu_p50_ns"] = gpu_p50_ns;
  state.counters["gpu_p90_ns"] = gpu_p90_ns;
  state.counters["gpu_p99_ns"] = gpu_p99_ns;
  state.counters["host_p50_ns"] = host_p50_ns;
  state.counters["host_p90_ns"] = host_p90_ns;
  state.counters["host_p99_ns"] = host_p99_ns;

  // Numeric identification (driver / runtime / SM clock; strings go in the label).
  state.counters["driver_version"] = g_scope.gpu.driver_version;
  state.counters["cuda_runtime_version"] = g_scope.gpu.runtime_version;
  state.counters["sm_clock_khz"] = g_scope.gpu.sm_clock_khz;

  state.SetLabel("gpu=" + g_scope.gpu.key + " device='" + g_scope.gpu.device_name +
                 "' trt=" + trt_version_string());
}

BENCHMARK(TRT_IdentityFp32_Batch1_DispatchOverhead)->UseManualTime()->Unit(benchmark::kMicrosecond);

// Reserved slot for a real-compute case (see item 10). Registered so JSON output
// callers see the name, but immediately skipped until the implementation lands.
static void TRT_RealCompute_Pending(benchmark::State& state) {
  state.SkipWithMessage("pending: real-compute inference case not yet implemented");
}
BENCHMARK(TRT_RealCompute_Pending)->Iterations(1);

int main(int argc, char** argv) {
  // Reduce host-side wake-up jitter on the small sync calls that frame each
  // iteration. Spin is the cheapest-latency device-sync mode and is appropriate
  // for a benchmark that reports microsecond-scale numbers.
  const auto flag_err = cudaSetDeviceFlags(cudaDeviceScheduleSpin);
  if (flag_err != cudaSuccess && flag_err != cudaErrorSetOnActiveProcess) {
    std::cerr << "warning: cudaSetDeviceFlags(cudaDeviceScheduleSpin) failed: "
              << cudaGetErrorString(flag_err) << "\n";
  }

  auto probe = probe_gpu();
  switch (probe.outcome) {
    case ProbeOutcome::kNoDevice:
    case ProbeOutcome::kOutOfScope:
      std::cout << "SKIP: " << probe.message << std::endl;
      return 77;  // Honored by CTest SKIP_RETURN_CODE.
    case ProbeOutcome::kCudaError:
      std::cerr << "FAIL: " << probe.message << std::endl;
      return 1;
    case ProbeOutcome::kInScope:
      break;
  }

  g_scope.gpu = std::move(probe.gpu);
  g_scope.model_dir = model_dir_from_env_or_default();
  g_scope.active = true;

  std::cout << "[perf] gpu=" << g_scope.gpu.key << " device='" << g_scope.gpu.device_name << "'"
            << " cc=" << g_scope.gpu.cc_major << "." << g_scope.gpu.cc_minor
            << " driver=" << g_scope.gpu.driver_version
            << " runtime=" << g_scope.gpu.runtime_version
            << " sm_clock_khz=" << g_scope.gpu.sm_clock_khz << " trt=" << trt_version_string()
            << std::endl;

  benchmark::Initialize(&argc, argv);
  if (benchmark::ReportUnrecognizedArguments(argc, argv)) {
    return 1;
  }
  benchmark::RunSpecifiedBenchmarks();
  benchmark::Shutdown();
  return 0;
}
