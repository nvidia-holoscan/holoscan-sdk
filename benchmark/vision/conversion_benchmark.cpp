// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <benchmark/benchmark.h>
#include <cuda_runtime.h>

#include "detail/conversion_executor.hpp"

namespace {
using namespace holoscan;
using namespace holoscan::vision;
namespace detail = holoscan::vision::detail;
using L = PixelLayout;
using T = PixelElementType;
bool benchmark_failed{};

void check(cudaError_t status) {
  if (status != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(status));
  }
}

struct Buffer {
  explicit Buffer(std::size_t bytes) { check(cudaMalloc(&data, bytes)); }
  ~Buffer() { cudaFree(data); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  void* data{};
};

struct Stream {
  Stream() { check(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking)); }
  ~Stream() { cudaStreamDestroy(handle); }
  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;
  operator cudaStream_t() const { return handle; }  // NOLINT(google-explicit-constructor)
  cudaStream_t handle{};
};

struct Event {
  Event() { check(cudaEventCreate(&handle)); }
  ~Event() { cudaEventDestroy(handle); }
  Event(const Event&) = delete;
  Event& operator=(const Event&) = delete;
  operator cudaEvent_t() const { return handle; }  // NOLINT(google-explicit-constructor)
  cudaEvent_t handle{};
};

// Each CUDA handle has its own owner, so a failed later acquisition releases the earlier ones.
struct Resources {
  Resources() = default;
  ~Resources() {
    cudaStreamSynchronize(stream);
    if (executable) {
      cudaGraphExecDestroy(executable);
    }
    if (graph) {
      cudaGraphDestroy(graph);
    }
  }
  Resources(const Resources&) = delete;
  Resources& operator=(const Resources&) = delete;
  Stream stream;
  Event begin;
  Event end;
  cudaGraph_t graph{};
  cudaGraphExec_t executable{};
};

struct Case {
  const char* name;
  PixelFormat source;
  PixelFormat destination;
  schema::ColorSpace source_color{schema::ColorSpace_REC709};
  schema::ColorSpace destination_color{schema::ColorSpace_UNSPECIFIED};
};

constexpr PixelFormat kNV12{
    L::kNV12, T::kU8, 0, schema::ColorRange_LIMITED, schema::ChromaLocation_LEFT};
constexpr PixelFormat kP010{
    L::kP010, T::kU16, 10, schema::ColorRange_LIMITED, schema::ChromaLocation_LEFT};
const Case cases[]{
    {"BGRA8_RGBA8",
     {L::kBGRA, T::kU8},
     {L::kRGBA, T::kU8},
     schema::ColorSpace_REC709,
     schema::ColorSpace_UNSPECIFIED},
    {"RGB8_RGBA8",
     {L::kRGB, T::kU8},
     {L::kRGBA, T::kU8},
     schema::ColorSpace_REC709,
     schema::ColorSpace_UNSPECIFIED},
    {"BGR16_RGB16",
     {L::kBGR, T::kU16},
     {L::kRGB, T::kU16},
     schema::ColorSpace_REC709,
     schema::ColorSpace_UNSPECIFIED},
    {"RGB8_GRAY8",
     {L::kRGB, T::kU8},
     {L::kGRAY, T::kU8},
     schema::ColorSpace_REC601,
     schema::ColorSpace_UNSPECIFIED},
    {"RGB8_RGB32F",
     {L::kRGB, T::kU8},
     {L::kRGB, T::kF32},
     schema::ColorSpace_REC709,
     schema::ColorSpace_UNSPECIFIED},
    {"RGBA16_RGBA8",
     {L::kRGBA, T::kU16},
     {L::kRGBA, T::kU8},
     schema::ColorSpace_REC709,
     schema::ColorSpace_UNSPECIFIED},
    {"NV12_RGBA8", kNV12, {L::kRGBA, T::kU8}},
    {"RGBA8_NV12", {L::kRGBA, T::kU8}, kNV12},
    {"RGBA16_P010", {L::kRGBA, T::kU16, 12}, kP010},
    {"BGRA8_SRGB_709",
     {L::kBGRA, T::kU8},
     {L::kBGRA, T::kU8},
     schema::ColorSpace_SRGB,
     schema::ColorSpace_REC709},
    {"RGBA16_709_PQ",
     {L::kRGBA, T::kU16, 12},
     {L::kRGBA, T::kU16, 12},
     schema::ColorSpace_REC709,
     schema::ColorSpace_REC2020_PQ},
    {"RGBA32F_PQ_SRGB",
     {L::kRGBA, T::kF32},
     {L::kRGBA, T::kF32},
     schema::ColorSpace_REC2020_PQ,
     schema::ColorSpace_SRGB},
    {"RGBA16_PQ_HLG",
     {L::kRGBA, T::kU16},
     {L::kRGBA, T::kU16},
     schema::ColorSpace_REC2020_PQ,
     schema::ColorSpace_REC2020_HLG},
};

const char* backend_name(detail::ConversionBackend backend) {
  switch (backend) {
    case detail::ConversionBackend::kCvtColor:
      return "CV-CUDA CvtColor";
    case detail::ConversionBackend::kConvertTo:
      return "CV-CUDA ConvertTo";
    default:
      return "fused kernel";
  }
}

schema::ImageT image(const Case& test, int width, int height, void* data, std::size_t bytes) {
  auto info = detail::describe_pixel_format(test.source).value();
  auto context = std::make_shared<DLManagedTensorContext>();
  context->dl_shape = {static_cast<std::int64_t>(bytes / info.element_bytes)};
  context->tensor.dl_tensor = {
      .data = data,
      .device = {kDLCUDA, 0},
      .ndim = 1,
      .dtype = {static_cast<std::uint8_t>(test.source.element_type == T::kF32 ? kDLFloat : kDLUInt),
                static_cast<std::uint8_t>(8 * info.element_bytes),
                1},
      .shape = context->dl_shape.data(),
      .strides = nullptr,
      .byte_offset = 0};
  schema::ImageT result;
  result.data = std::make_shared<Tensor>(context);
  result.width = width;
  result.height = height;
  result.encoding = info.encoding;
  result.significant_bits = test.source.significant_bits;
  result.color_space = test.source_color;
  result.color_range = test.source.color_range;
  result.chroma_location = test.source.chroma_location;
  if (info.planes > 1) {
    const std::uint32_t pitch = width * info.element_bytes;
    const auto luma_bytes = static_cast<std::uint64_t>(pitch) * height;
    result.plane_layouts = {{0, pitch, luma_bytes}, {luma_bytes, pitch, luma_bytes / 2}};
  }
  return result;
}

// REQ: VISION-016
void measure(benchmark::State& state, const Case& test, int height, bool host) {
  try {
    const int width = height * 16 / 9;
    const std::size_t capacity = static_cast<std::size_t>(width) * height * 16;
    Resources resources;
    Buffer source(capacity), destination(capacity);
    const auto info = detail::describe_pixel_format(test.source).value();
    std::vector<std::uint8_t> pixels(capacity);
    for (std::size_t i = 0; i < capacity / info.element_bytes; ++i) {
      const auto code = static_cast<std::uint16_t>((i * 7919U + 257U) & 65535U);
      if (test.source.element_type == T::kF32) {
        const float value = code / 65535.F;
        std::memcpy(pixels.data() + i * 4, &value, 4);
      } else if (info.element_bytes == 2) {
        const auto value = static_cast<std::uint16_t>(code & (65535U << (16 - info.bits)));
        std::memcpy(pixels.data() + i * 2, &value, 2);
      } else {
        pixels[i] = static_cast<std::uint8_t>(code);
      }
    }
    check(cudaMemcpyAsync(
        source.data, pixels.data(), capacity, cudaMemcpyHostToDevice, resources.stream));
    auto input = image(test, width, height, source.data, capacity);
    auto planned = test.destination_color == schema::ColorSpace_UNSPECIFIED
                       ? detail::make_pixel_plan(input, test.destination, 1.F)
                       : detail::make_color_plan(input,
                                                 {.output_color_space = test.destination_color,
                                                  .output_format = test.destination,
                                                  .reference_white_nits = 203.F,
                                                  .hlg_peak_nits = 1000.F,
                                                  .hlg_system_gamma = 1.2F});
    if (!planned) {
      throw std::runtime_error(planned.error().message);
    }
    const auto& plan = *planned;
    detail::ConversionExecutor executor;
    // Report the backend that production dispatch selects for this case and these allocations.
    state.SetLabel(backend_name(detail::select_conversion_backend(plan, destination.data).backend));
    auto submit = [&] {
      auto result = executor.submit(plan, destination.data, resources.stream);
      if (!result) {
        throw std::runtime_error(result.error().message);
      }
    };
    for (int i = 0; i < 4; ++i) {
      submit();
    }
    check(cudaStreamSynchronize(resources.stream));
    constexpr int repetitions = 16;
    if (!host) {
      check(cudaStreamBeginCapture(resources.stream, cudaStreamCaptureModeThreadLocal));
      for (int i = 0; i < repetitions; ++i) {
        submit();
      }
      check(cudaStreamEndCapture(resources.stream, &resources.graph));
      check(cudaGraphInstantiate(&resources.executable, resources.graph, 0));
      check(cudaGraphLaunch(resources.executable, resources.stream));
      check(cudaStreamSynchronize(resources.stream));
    }
    for (auto _ : state) {
      if (host) {
        const auto start = std::chrono::steady_clock::now();
        submit();
        const auto stop = std::chrono::steady_clock::now();
        state.SetIterationTime(std::chrono::duration<double>(stop - start).count());
        check(cudaStreamSynchronize(resources.stream));
      } else {
        check(cudaEventRecord(resources.begin, resources.stream));
        check(cudaGraphLaunch(resources.executable, resources.stream));
        check(cudaEventRecord(resources.end, resources.stream));
        check(cudaEventSynchronize(resources.end));
        float milliseconds = 0.F;
        check(cudaEventElapsedTime(&milliseconds, resources.begin, resources.end));
        state.SetIterationTime(milliseconds / (1000.0 * repetitions));
      }
    }
    state.counters["pixels/s"] =
        benchmark::Counter(width * height, benchmark::Counter::kIsIterationInvariantRate);
  } catch (const std::exception& exception) {
    benchmark_failed = true;
    state.SkipWithError(exception.what());
  }
}
}  // namespace

int main(int argc, char** argv) {
  benchmark::Initialize(&argc, argv);
  if (benchmark::ReportUnrecognizedArguments(argc, argv)) {
    return 1;
  }
  cudaDeviceProp device{};
  if (cudaGetDeviceProperties(&device, 0) != cudaSuccess) {
    std::cerr << "No CUDA device available\n";
    return 77;
  }
  benchmark::AddCustomContext("gpu", device.name);
  benchmark::AddCustomContext(
      "timing",
      "production dispatch; warmed fixed buffers; CUDA graph GPU time or host submit only");
  for (const auto& test : cases) {
    for (const int height : {720, 1080, 2160}) {
      for (const bool host : {false, true}) {
        const auto name =
            std::string(test.name) + "/" + std::to_string(height) + (host ? "/Submit" : "/GPU");
        auto* registration =
            benchmark::RegisterBenchmark(name.c_str(), measure, test, height, host);
        registration->UseManualTime()->Unit(benchmark::kMicrosecond);
        if (host) {
          // GPU completion is outside the measured interval. Automatic calibration against
          // microsecond submit time could otherwise schedule minutes of precise HDR work.
          registration->Iterations(64);
        }
      }
    }
  }
  benchmark::RunSpecifiedBenchmarks();
  benchmark::Shutdown();
  return benchmark_failed ? 1 : 0;
}
