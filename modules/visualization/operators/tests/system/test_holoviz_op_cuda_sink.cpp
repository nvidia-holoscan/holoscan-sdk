// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// HolovizOp through its CUDA sink, driven by a real Graph + RunSession:
//  - an empty layer stack publishes clear-color frames on the "output" port as schema::ImageT
//    carrying the declared geometry, wire encoding, color space, and a CUDA Tensor in the
//    format's native element type (RGBA8, MONO16, sRGB-stamped RGBA8, and both BGRA8 kinds);
//  - a host RGBA8 gradient layer survives the capture byte-for-byte, and channel-swapped through
//    a BGRA8 sink;
//  - a second HolovizOp consumes the first one's output as a CUDA image layer (the zero-copy
//    chain the cuda_sink_example builds) and re-captures it unchanged;
//  - under the shared process-device stream policy (one compute stream, logical pool
//    retirement), a consumer whose asynchronous read of a frame is still queued when the pool
//    recycles that frame's allocation still reads its own frame.
// Skips (exit 77) when no CUDA device is available.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <cuda.h>

#include <gtest/gtest.h>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/connection_options.hpp>
#include <holoscan/core/errors.hpp>
#include <holoscan/core/execution_plan.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/payload_options.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/schema_identity.hpp>
#include <holoscan/sensor_io/image_metadata.hpp>
#include <holoscan/sensor_io/sensor_schema_package.hpp>
#include <holoscan/time/realtime_clock.hpp>
#include <holoscan/visualization/holoviz_op.hpp>
#include <holoviz/adapter.hpp>

#include "graph_run_test_util.hpp"

namespace {

using namespace std::chrono_literals;
namespace viz = holoscan::visualization;
using viz::test_util::expect_clean_stop;
using viz::test_util::run_until_done;

constexpr std::uint32_t kWidth = 64;
constexpr std::uint32_t kHeight = 48;
constexpr std::uint32_t kBytesPerPixel = 4;
constexpr std::size_t kTargetFrames = 5;
// RenderConfig's default clear color (opaque black), as RGBA8 bytes.
constexpr std::array<std::uint8_t, 4> kClearRgba{0, 0, 0, 255};

/// One CudaSinkDesc format and the ImageT contract HolovizOp publishes for it (the table in the
/// CudaSinkDesc documentation): wire encoding and color space, the data Tensor's element type
/// and rank, and the packed pixel size the checker copies back.
struct SinkCase {
  viz::ImageFormat format;
  holoscan::schema::ImageEncoding encoding;
  holoscan::schema::ColorSpace color_space;
  DLDataType dtype;
  std::uint32_t rank;
  std::uint32_t bytes_per_pixel;
  const char* name;
};

constexpr std::array<SinkCase, 5> kSinkCases{{
    {viz::ImageFormat::kR8G8B8A8Unorm,
     holoscan::schema::ImageEncoding_RGBA8,
     holoscan::schema::ColorSpace_UNSPECIFIED,
     DLDataType{kDLUInt, 8U, 1U},
     3U,
     4U,
     "Rgba8"},
    {viz::ImageFormat::kR16Unorm,
     holoscan::schema::ImageEncoding_MONO16,
     holoscan::schema::ColorSpace_UNSPECIFIED,
     DLDataType{kDLUInt, 16U, 1U},
     2U,
     2U,
     "Mono16"},
    {viz::ImageFormat::kR8G8B8A8Srgb,
     holoscan::schema::ImageEncoding_RGBA8,
     holoscan::schema::ColorSpace_SRGB,
     DLDataType{kDLUInt, 8U, 1U},
     3U,
     4U,
     "Rgba8Srgb"},
    // The BGRA kinds render into an RGBA target and are channel-swapped in the resolve; they
    // must start and publish under the same contract as their RGBA siblings.
    {viz::ImageFormat::kB8G8R8A8Unorm,
     holoscan::schema::ImageEncoding_BGRA8,
     holoscan::schema::ColorSpace_UNSPECIFIED,
     DLDataType{kDLUInt, 8U, 1U},
     3U,
     4U,
     "Bgra8"},
    {viz::ImageFormat::kB8G8R8A8Srgb,
     holoscan::schema::ImageEncoding_BGRA8,
     holoscan::schema::ColorSpace_SRGB,
     DLDataType{kDLUInt, 8U, 1U},
     3U,
     4U,
     "Bgra8Srgb"},
}};

bool is_bgra(viz::ImageFormat format) {
  return format == viz::ImageFormat::kB8G8R8A8Unorm || format == viz::ImageFormat::kB8G8R8A8Srgb;
}

const SinkCase& sink_case(viz::ImageFormat format) {
  for (const SinkCase& c : kSinkCases) {
    if (c.format == format) {
      return c;
    }
  }
  std::terminate();
}

/// The clear color as the bytes of one packed pixel in \p format: opaque black is all-zero
/// except an 8-bit alpha of 255; a single-channel format has no alpha.
std::vector<std::uint8_t> clear_pixel_bytes(const SinkCase& c) {
  std::vector<std::uint8_t> bytes(c.bytes_per_pixel, 0U);
  if (c.rank == 3U) {
    bytes[c.bytes_per_pixel - 1U] = 255U;
  }
  return bytes;
}

const holoscan::ConnectionOptions kMailbox{.queue_policy = holoscan::QueuePolicy::kDropOldest,
                                           .queue_depth = 1U};

/// Byte-wise comparison with a one-count tolerance for the float -> UNORM8 rounding.
bool matches(const std::uint8_t* pixel, const std::array<std::uint8_t, 4>& expected) {
  for (std::size_t c = 0; c < 4; ++c) {
    const int diff = static_cast<int>(pixel[c]) - static_cast<int>(expected[c]);
    if (diff < -1 || diff > 1) {
      return false;
    }
  }
  return true;
}

/// The CUDA ordinal to place the output pools on, or -1 without a usable device: the same
/// selection HolovizOp's CUDA sink makes in start() — the first HoloViz adapter backed by a CUDA
/// device — so the pools land on the operator's device on multi-GPU hosts too (the operator
/// rejects a mismatched activation device otherwise).
int holoviz_cuda_device() {
  auto adapters = holoviz::enumerate_adapters();
  if (!adapters) {
    return -1;
  }
  for (const holoviz::Adapter& adapter : *adapters) {
    if (adapter.cuda_device_index >= 0) {
      return adapter.cuda_device_index;
    }
  }
  return -1;
}

/// Host RGBA8 gradient: R = 4x, G = 5y, B = R ^ G, A = 255 (kWidth x kHeight keeps all < 256).
/// The layer is uploaded as RGBA8; a BGRA sink publishes it with bytes 0 and 2 exchanged.
std::uint8_t gradient_byte(std::size_t x, std::size_t y, std::size_t c) {
  switch (c) {
    case 0:
      return static_cast<std::uint8_t>(x * 4);
    case 1:
      return static_cast<std::uint8_t>(y * 5);
    case 2:
      return static_cast<std::uint8_t>((x * 4) ^ (y * 5));
    default:
      return 255;
  }
}

struct FrameStats {
  std::atomic<std::size_t> frames{0};
  std::atomic<std::size_t> metadata_mismatches{0};  ///< ImageT wire fields off the contract
  std::atomic<std::size_t> shape_mismatches{0};     ///< data Tensor dtype/shape/residency
  std::atomic<std::size_t> pixel_mismatches{0};
  /// kLutHalvesOrClear: clear frames after the layer was drawn, and drawn frames after a gap.
  std::atomic<std::size_t> layer_gaps{0};
  std::atomic<std::size_t> layer_recoveries{0};

  void reset() {
    frames = 0;
    metadata_mismatches = 0;
    shape_mismatches = 0;
    pixel_mismatches = 0;
    layer_gaps = 0;
    layer_recoveries = 0;
  }
};

// Graph reconstructs operators from copied constructor arguments and rejects pointer/callable
// captures, so the checkers reach their statistics through this file-static instance.
FrameStats g_stats;

/// What a checker expects in every frame.
enum class Expectation : std::uint8_t {
  kClearColor,
  kGradient,
  kHalfRedOutline,
  kLutHalves,
  kAllClear,  ///< every pixel is the clear color
  /// Each frame shows either the kLutHalves colors or the clear color; counts gaps and
  /// recoveries in \ref FrameStats.
  kLutHalvesOrClear,
};

/// Rectangle drawn by \ref RectangleSource, in normalized framebuffer coordinates.
constexpr std::array<float, 4> kOutlineRect{0.25F, 0.25F, 0.75F, 0.75F};
/// Opaque red at layer opacity 0.5 over the opaque black clear.
constexpr std::array<std::uint8_t, 4> kHalfRedRgba{128, 0, 0, 255};
/// LUT palette entries 1 (green) and 2 (blue) at layer opacity 0.5 over the opaque black clear.
constexpr std::array<std::uint8_t, 4> kHalfGreenRgba{0, 128, 0, 255};
constexpr std::array<std::uint8_t, 4> kHalfBlueRgba{0, 0, 128, 255};

/// Sink operator for the captured frames: validates the ImageT's wire fields against the sink
/// format's contract, the data Tensor's dtype/shape/residency, and, once the first non-clear
/// frame arrived for a gradient expectation, every pixel; asks for a cooperative stop after
/// enough frames. The gradient expectation is 8-bit four-channel only (RGBA8 or BGRA8).
class FrameChecker final : public holoscan::Operator<> {
 public:
  explicit FrameChecker(Expectation expectation,
                        viz::ImageFormat format = viz::ImageFormat::kR8G8B8A8Unorm)
      : expectation_(expectation), format_(format) {}

  void setup(holoscan::OperatorSpec& spec) override {
    spec.input(frames, "frames").queue_depth(4U);
  }

  [[nodiscard]] holoscan::Contract contract() const override {
    holoscan::Contract result;
    result.trigger(holoscan::OnEach{frames});
    return result;
  }

  // Keep this complete rendering or retirement scenario and its assertions in execution order.
  // NOLINTNEXTLINE(readability-function-cognitive-complexity)
  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context) override {
    auto image = frames.receive_data();
    if (!image) {
      return holoscan::make_unexpected(std::move(image).error());
    }
    const SinkCase& expected = sink_case(format_);
    // The wire fields are the contract a downstream HolovizOp validates against its own layer:
    // geometry, encoding, and color space must follow the sink's declared format.
    const bool metadata_ok = image->width == static_cast<std::int32_t>(kWidth) &&
                             image->height == static_cast<std::int32_t>(kHeight) &&
                             image->encoding == expected.encoding &&
                             image->color_space == expected.color_space &&
                             image->plane_layouts.empty();
    if (!metadata_ok) {
      g_stats.metadata_mismatches.fetch_add(1, std::memory_order_relaxed);
    }
    if (!image->data) {
      g_stats.shape_mismatches.fetch_add(1, std::memory_order_relaxed);
      return {};
    }
    const holoscan::Tensor& tensor = *image->data;
    const std::vector<std::int64_t> shape = tensor.shape();
    const DLDataType dtype = tensor.dtype();
    // Native element type, {H, W} for one channel and {H, W, 4} otherwise.
    const bool shape_ok = shape.size() == expected.rank && shape[0] == kHeight &&
                          shape[1] == kWidth && (expected.rank == 2U || shape[2] == 4) &&
                          dtype.code == expected.dtype.code && dtype.bits == expected.dtype.bits &&
                          dtype.lanes == 1U && tensor.device().device_type == kDLCUDA;
    if (!shape_ok) {
      g_stats.shape_mismatches.fetch_add(1, std::memory_order_relaxed);
      return {};
    }
    const std::size_t bpp = expected.bytes_per_pixel;
    std::vector<std::uint8_t> host(static_cast<std::size_t>(kWidth) * kHeight * bpp);
    auto copied = tensor.copy_to_host(host.data(), host.size(), context.cuda_stream());
    if (!copied) {
      return holoscan::make_unexpected(std::move(copied).error());
    }
    std::size_t mismatches = 0;
    if (expectation_ == Expectation::kClearColor) {
      const std::vector<std::uint8_t> clear = clear_pixel_bytes(expected);
      for (const std::size_t pixel : {std::size_t{0},
                                      static_cast<std::size_t>(kWidth) * (kHeight / 2) + kWidth / 2,
                                      static_cast<std::size_t>(kWidth) * kHeight - 1}) {
        if (!std::equal(clear.begin(), clear.end(), &host[pixel * bpp])) {
          ++mismatches;
        }
      }
    } else if (expectation_ == Expectation::kLutHalvesOrClear) {
      const std::size_t row = kHeight / 2;
      const std::uint8_t* left = &host[(row * kWidth + kWidth / 4) * kBytesPerPixel];
      const std::uint8_t* right = &host[(row * kWidth + 3 * kWidth / 4) * kBytesPerPixel];
      const auto near = [](const std::uint8_t* pixel, const std::array<std::uint8_t, 4>& want) {
        for (std::size_t c = 0; c < kBytesPerPixel; ++c) {
          if (pixel[c] + 3 < want[c] || pixel[c] > want[c] + 3) {
            return false;
          }
        }
        return true;
      };
      const bool clear = matches(left, kClearRgba) && matches(right, kClearRgba);
      const bool halves = near(left, kHalfGreenRgba) && near(right, kHalfBlueRgba);
      if (!clear && !halves) {
        ++mismatches;
      } else if (clear && seen_layer_ && !in_gap_) {
        in_gap_ = true;
        g_stats.layer_gaps.fetch_add(1, std::memory_order_relaxed);
      } else if (halves) {
        if (in_gap_) {
          g_stats.layer_recoveries.fetch_add(1, std::memory_order_relaxed);
        }
        in_gap_ = false;
        seen_layer_ = true;
      }
    } else if (expectation_ == Expectation::kLutHalves) {
      // MaskSource fills the left half with index 1 and the right half with index 2.
      const std::size_t row = kHeight / 2;
      const std::uint8_t* left = &host[(row * kWidth + kWidth / 4) * kBytesPerPixel];
      const std::uint8_t* right = &host[(row * kWidth + 3 * kWidth / 4) * kBytesPerPixel];
      if (matches(left, kClearRgba) && !seen_layer_) {
        return {};
      }
      seen_layer_ = true;
      for (const auto& [pixel, want] :
           {std::pair{left, kHalfGreenRgba}, std::pair{right, kHalfBlueRgba}}) {
        for (std::size_t c = 0; c < kBytesPerPixel; ++c) {
          if (pixel[c] + 3 < want[c] || pixel[c] > want[c] + 3) {
            ++mismatches;
          }
        }
      }
    } else if (expectation_ == Expectation::kAllClear) {
      for (std::size_t pixel = 0; pixel < static_cast<std::size_t>(kWidth) * kHeight; ++pixel) {
        if (!matches(&host[pixel * kBytesPerPixel], kClearRgba)) {
          ++mismatches;
          break;
        }
      }
    } else if (expectation_ == Expectation::kHalfRedOutline) {
      // Probe the middle of the rectangle's top edge. A frame rendered before the first
      // geometry sample arrived shows only the clear colour there.
      const auto x = static_cast<std::size_t>(kWidth / 2);
      const auto y = static_cast<std::size_t>(kOutlineRect[1] * static_cast<float>(kHeight));
      const std::uint8_t* pixel = &host[(y * kWidth + x) * kBytesPerPixel];
      if (matches(pixel, kClearRgba) && !seen_layer_) {
        return {};
      }
      seen_layer_ = true;
      for (std::size_t c = 0; c < kBytesPerPixel; ++c) {
        if (pixel[c] + 3 < kHalfRedRgba[c] || pixel[c] > kHalfRedRgba[c] + 3) {
          ++mismatches;
        }
      }
    } else {
      // The gradient is black at (0, 0) like the clear colour; probe the centre pixel instead
      // to tell "the layer has not reached the operator yet" from a real mismatch.
      const std::size_t probe =
          (static_cast<std::size_t>(kWidth) * (kHeight / 2) + kWidth / 2) * kBytesPerPixel;
      if (matches(&host[probe], kClearRgba) && !seen_layer_) {
        return {};
      }
      seen_layer_ = true;
      const bool swapped = is_bgra(format_);
      for (std::size_t y = 0; y < kHeight; ++y) {
        for (std::size_t x = 0; x < kWidth; ++x) {
          for (std::size_t c = 0; c < kBytesPerPixel; ++c) {
            const int got = host[(y * kWidth + x) * kBytesPerPixel + c];
            const std::size_t source_channel = swapped && c != 3 ? 2 - c : c;
            const int want = gradient_byte(x, y, source_channel);
            if (got < want - 1 || got > want + 1) {
              ++mismatches;
            }
          }
        }
      }
    }
    g_stats.pixel_mismatches.fetch_add(mismatches, std::memory_order_relaxed);
    if (g_stats.frames.fetch_add(1, std::memory_order_relaxed) + 1 >= kTargetFrames) {
      context.request_stop();
    }
    return {};
  }

  holoscan::Input<holoscan::schema::ImageT> frames;

 private:
  Expectation expectation_;
  viz::ImageFormat format_;
  bool seen_layer_ = false;
  bool in_gap_ = false;
};

/// Consumer for the shared-stream recycling test: takes a blocking host copy of each frame as
/// ground truth, then queues a host-side delay and an asynchronous device copy of the same frame
/// on its activation stream and returns — releasing the Tensor while that read is still queued.
/// Under same-stream readiness elision the pool recycles the allocation logically (no GPU
/// event), so the producer's next resolve into it must be ordered after this queued read; the
/// delayed copy is compared with the ground truth on the following activation.
class DelayedReadChecker final : public holoscan::Operator<> {
 public:
  void setup(holoscan::OperatorSpec& spec) override {
    spec.input(frames, "frames").queue_depth(4U);
  }

  [[nodiscard]] holoscan::Contract contract() const override {
    holoscan::Contract result;
    result.trigger(holoscan::OnEach{frames});
    return result;
  }

  void start() override {
    CUdevice device = 0;
    if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&device, holoviz_cuda_device()) != CUDA_SUCCESS ||
        cuDevicePrimaryCtxRetain(&context_, device) != CUDA_SUCCESS) {
      throw holoscan::RuntimeError{holoscan::ErrorCode::kFailure,
                                   "DelayedReadChecker: CUDA context unavailable"};
    }
    CUcontext previous = nullptr;
    (void)cuCtxGetCurrent(&previous);
    if (cuCtxSetCurrent(context_) != CUDA_SUCCESS) {
      throw holoscan::RuntimeError{holoscan::ErrorCode::kFailure,
                                   "DelayedReadChecker: cuCtxSetCurrent failed"};
    }
    for (Pending& pending : pending_) {
      if (cuMemAlloc(&pending.scratch, kFrameBytes) != CUDA_SUCCESS ||
          cuEventCreate(&pending.done, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS) {
        throw holoscan::RuntimeError{holoscan::ErrorCode::kFailure,
                                     "DelayedReadChecker: scratch allocation failed"};
      }
      pending.truth.resize(kFrameBytes);
    }
    (void)cuCtxSetCurrent(previous);
  }

  void stop() override {
    if (context_ == nullptr) {
      return;
    }
    (void)cuCtxSetCurrent(context_);
    for (Pending& pending : pending_) {
      if (pending.armed) {
        check(pending);
      }
      if (pending.scratch != 0) {
        (void)cuMemFree(pending.scratch);
        pending.scratch = 0;
      }
      if (pending.done != nullptr) {
        (void)cuEventDestroy(pending.done);
        pending.done = nullptr;
      }
    }
    CUdevice device = 0;
    if (cuCtxGetDevice(&device) == CUDA_SUCCESS) {
      (void)cuDevicePrimaryCtxRelease(device);
    }
    context_ = nullptr;
  }

  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context) override {
    auto image = frames.receive_data();
    if (!image) {
      return holoscan::make_unexpected(std::move(image).error());
    }
    if (!image->data || image->data->nbytes() < static_cast<std::int64_t>(kFrameBytes) ||
        image->data->device().device_type != kDLCUDA) {
      g_stats.shape_mismatches.fetch_add(1, std::memory_order_relaxed);
      return {};
    }
    const std::shared_ptr<holoscan::Tensor> tensor = image->data;
    Pending& pending = pending_[next_];
    next_ = (next_ + 1) % pending_.size();
    if (pending.armed) {
      check(pending);  // the read queued two frames ago has long completed
    }
    auto copied = tensor->copy_to_host(pending.truth.data(), kFrameBytes, context.cuda_stream());
    if (!copied) {
      return holoscan::make_unexpected(std::move(copied).error());
    }
    auto* const stream = context.cuda_stream().get();
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
    const auto source = static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(tensor->data()));
    if (cuLaunchHostFunc(stream, &DelayedReadChecker::sleep_a_while, nullptr) != CUDA_SUCCESS ||
        cuMemcpyDtoDAsync(pending.scratch, source, kFrameBytes, stream) != CUDA_SUCCESS ||
        cuEventRecord(pending.done, stream) != CUDA_SUCCESS) {
      return holoscan::make_unexpected(
          holoscan::Error{holoscan::ErrorCode::kFailure, "DelayedReadChecker: enqueue failed"});
    }
    pending.armed = true;
    if (g_stats.frames.fetch_add(1, std::memory_order_relaxed) + 1 >= kRaceFrames) {
      context.request_stop();
    }
    return {};
  }

  holoscan::Input<holoscan::schema::ImageT> frames;

 private:
  static constexpr std::size_t kFrameBytes =
      static_cast<std::size_t>(kWidth) * kHeight * kBytesPerPixel;
  /// Enough frames for the pool to recycle every allocation several times over.
  static constexpr std::size_t kRaceFrames = 12;

  struct Pending {
    CUdeviceptr scratch = 0;
    CUevent done = nullptr;
    std::vector<std::uint8_t> truth;
    bool armed = false;
  };

  static void CUDA_CB sleep_a_while(void* /*user*/) {
    // Widens the window in which the recycled allocation is exposed to the next resolve: long
    // enough for the producer to cycle through every pool slot (source period 8 ms) while this
    // frame's delayed read is still queued.
    std::this_thread::sleep_for(80ms);
  }

  /// Compare the delayed copy with the ground truth taken when the frame arrived.
  void check(Pending& pending) {
    pending.armed = false;
    std::vector<std::uint8_t> delayed(kFrameBytes);
    if (cuEventSynchronize(pending.done) != CUDA_SUCCESS ||
        cuMemcpyDtoH(delayed.data(), pending.scratch, kFrameBytes) != CUDA_SUCCESS) {
      g_stats.pixel_mismatches.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    if (delayed != pending.truth) {
      g_stats.pixel_mismatches.fetch_add(1, std::memory_order_relaxed);
    }
  }

  CUcontext context_ = nullptr;
  std::array<Pending, 2> pending_{};
  std::size_t next_ = 0;
};

class GradientSource final : public holoscan::Operator<> {
 public:
  /// \p animate shifts the gradient by one step per frame so consecutive frames differ.
  explicit GradientSource(bool animate = false) : animate_(animate) {}

  void setup(holoscan::OperatorSpec& spec) override {
    spec.output(frame, "frame")
        .produces_tensor(holoscan::TensorOutputSpec{
            .representation = {.memory_kind = holoscan::MemoryKind::kHost,
                               .dtype = DLDataType{kDLUInt, 8U, 1U},
                               .rank = 3U},
            .bounds = holoscan::tensor_bounds(static_cast<std::uint64_t>(kWidth) * kHeight *
                                              kBytesPerPixel),
            .storage = holoscan::TensorOutputStorage::kRuntimePool,
        })
        .payload_options(holoscan::PayloadOptions{
            .schema = holoscan::schema_identity<holoscan::schema::ImageT>(),
        });
  }

  [[nodiscard]] holoscan::Contract contract() const override {
    holoscan::Contract result;
    result.trigger(holoscan::OnClock{.period = 8ms});
    return result;
  }

  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context) override {
    const std::array<std::int64_t, 3> shape{kHeight, kWidth, kBytesPerPixel};
    auto loan = frame.allocate_tensor(
        holoscan::TensorLoanRequest{.shape = shape, .dtype = DLDataType{kDLUInt, 8U, 1U}});
    if (!loan) {
      return holoscan::make_unexpected(std::move(loan).error());
    }
    auto committed = loan->write_host_and_commit([&](const holoscan::TensorOutputWriteGuard& writer)
                                                     -> holoscan::expected<void, holoscan::Error> {
      auto* dst = static_cast<std::uint8_t*>(writer.data());
      if (dst == nullptr ||
          writer.byte_size() < static_cast<std::size_t>(kWidth) * kHeight * kBytesPerPixel) {
        return holoscan::make_unexpected(holoscan::Error{holoscan::ErrorCode::kInvalidArgument});
      }
      const std::uint8_t shift = animate_ ? static_cast<std::uint8_t>(frame_index_ * 7U) : 0U;
      for (std::size_t y = 0; y < kHeight; ++y) {
        for (std::size_t x = 0; x < kWidth; ++x) {
          for (std::size_t c = 0; c < kBytesPerPixel; ++c) {
            dst[(y * kWidth + x) * kBytesPerPixel + c] =
                c < 3 ? static_cast<std::uint8_t>(gradient_byte(x, y, c) + shift)
                      : gradient_byte(x, y, c);
          }
        }
      }
      return {};
    });
    if (!committed) {
      return holoscan::make_unexpected(std::move(committed).error());
    }
    ++frame_index_;
    // emit_tensor() takes the Tensor from the loan; only the wire fields are set here.
    holoscan::schema::ImageT descriptor{};
    descriptor.height = static_cast<std::int32_t>(kHeight);
    descriptor.width = static_cast<std::int32_t>(kWidth);
    descriptor.encoding = holoscan::schema::ImageEncoding_RGBA8;
    descriptor.color_space = holoscan::schema::ColorSpace_UNSPECIFIED;
    return frame.emit_tensor(std::move(*loan),
                             descriptor,
                             holoscan::EmitOptions{.capture_time = context.activation_time()});
  }

  holoscan::Output<holoscan::schema::ImageT> frame;

 private:
  bool animate_ = false;
  std::size_t frame_index_ = 0;
};

/// Clock-driven source of one rectangle, `{4}` float32 on the host, for a geometry layer.
class RectangleSource final : public holoscan::Operator<> {
 public:
  /// Emit at most \p limit rectangles, then stop emitting. With \p complete_at_limit the source
  /// completes after \p limit compute calls (complete_after) instead of staying live.
  explicit RectangleSource(std::uint64_t limit = std::numeric_limits<std::uint64_t>::max(),
                           bool complete_at_limit = false)
      : limit_(limit), complete_at_limit_(complete_at_limit) {}

  void setup(holoscan::OperatorSpec& spec) override {
    spec.output(rects, "rects")
        .produces_tensor(holoscan::TensorOutputSpec{
            .representation = {.memory_kind = holoscan::MemoryKind::kHost,
                               .dtype = DLDataType{kDLFloat, 32U, 1U},
                               .rank = 1U},
            .bounds = holoscan::tensor_bounds(sizeof(kOutlineRect)),
            .storage = holoscan::TensorOutputStorage::kRuntimePool,
        });
  }

  [[nodiscard]] holoscan::Contract contract() const override {
    holoscan::Contract result;
    result.trigger(holoscan::OnClock{.period = 8ms});
    if (complete_at_limit_) {
      result.complete_after(holoscan::ComputeCalls{.limit = limit_});
    }
    return result;
  }

  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context) override {
    if (emitted_ >= limit_) {
      return {};
    }
    ++emitted_;
    const std::array<std::int64_t, 1> shape{static_cast<std::int64_t>(kOutlineRect.size())};
    auto loan = rects.allocate_tensor(
        holoscan::TensorLoanRequest{.shape = shape, .dtype = DLDataType{kDLFloat, 32U, 1U}});
    if (!loan) {
      return holoscan::make_unexpected(std::move(loan).error());
    }
    auto committed = loan->write_host_and_commit([](const holoscan::TensorOutputWriteGuard& writer)
                                                     -> holoscan::expected<void, holoscan::Error> {
      auto* dst = writer.data_as<float>();
      if (dst == nullptr || writer.byte_size() < sizeof(kOutlineRect)) {
        return holoscan::make_unexpected(holoscan::Error{holoscan::ErrorCode::kInvalidArgument});
      }
      std::copy(kOutlineRect.begin(), kOutlineRect.end(), dst);
      return {};
    });
    if (!committed) {
      return holoscan::make_unexpected(std::move(committed).error());
    }
    return rects.emit(std::move(*loan),
                      holoscan::EmitOptions{.capture_time = context.activation_time()});
  }

  holoscan::Output<holoscan::Tensor> rects;

 private:
  std::uint64_t limit_;
  bool complete_at_limit_;
  std::uint64_t emitted_ = 0;
};

/// What a \ref MaskSource emits besides its masks.
enum class MaskMode : std::uint8_t {
  /// Masks only.
  kPlain,
  /// A color table before each mask. The indices of the two halves and the table entries 1 and
  /// 2 are exchanged on every other frame, so a frame shows a green left half and a blue right
  /// half only when the operator colors each mask with the table that was emitted with it.
  kTables,
  /// A valid table before the first mask, then tables that exchange entries 1 and 2 but have a
  /// component outside [0, 1]. The masks never exchange their indices, so a frame keeps its
  /// green and blue halves only when the operator ignores every later table.
  kRejectedTables,
  /// Masks only, but every other mask is `{H / 2, 2 W}`: wider than the layer's declared
  /// maximum, so the operator rejects it and draws a frame without the layer.
  kAlternatingOversizeMasks,
  /// One color table and one mask whose rows are padded by MaskSource::kRowPadding elements,
  /// then nothing: the source stays live but publishes no more samples, so every later frame
  /// that shows the layer was redrawn from the operator's held copy.
  kSinglePaddedMask,
};

/// Clock-driven source of a `uint16 {H, W}` index mask in CUDA device memory for a LUT layer:
/// index 1 in the left half and index 2 in the right half. \p mode selects the color tables and
/// rejected samples it also emits; see \ref MaskMode.
class MaskSource final : public holoscan::Operator<> {
 public:
  /// Padding, in elements, after each row of a mask emitted with padded rows.
  static constexpr std::int64_t kRowPadding = 16;

  /// With \p frame_limit the source completes after that many compute calls (complete_after).
  explicit MaskSource(MaskMode mode = MaskMode::kPlain,
                      std::optional<std::uint64_t> frame_limit = std::nullopt)
      : with_tables_(mode == MaskMode::kTables || mode == MaskMode::kRejectedTables ||
                     mode == MaskMode::kSinglePaddedMask),
        mode_(mode),
        frame_limit_(frame_limit),
        padded_rows_(mode == MaskMode::kSinglePaddedMask) {}

  void setup(holoscan::OperatorSpec& spec) override {
    if (with_tables_) {
      spec.output(colors, "colors")
          .produces_tensor(holoscan::TensorOutputSpec{
              .representation = {.memory_kind = holoscan::MemoryKind::kHost,
                                 .dtype = DLDataType{kDLFloat, 32U, 1U},
                                 .rank = 2U},
              .bounds = holoscan::tensor_bounds(kTableEntries * 4U * sizeof(float)),
              .storage = holoscan::TensorOutputStorage::kRuntimePool,
          });
    }
    spec.output(mask, "mask")
        .produces_tensor(holoscan::TensorOutputSpec{
            .representation = {.memory_kind = holoscan::MemoryKind::kCudaDevice,
                               .dtype = DLDataType{kDLUInt, 16U, 1U},
                               .rank = 2U},
            .bounds = holoscan::tensor_bounds(static_cast<std::uint64_t>(kWidth + kRowPadding) *
                                              kHeight * 2U),
            .storage = holoscan::TensorOutputStorage::kRuntimePool,
        });
  }

  [[nodiscard]] holoscan::Contract contract() const override {
    holoscan::Contract result;
    result.trigger(holoscan::OnClock{.period = 8ms});
    if (frame_limit_) {
      result.complete_after(holoscan::ComputeCalls{.limit = *frame_limit_});
    }
    return result;
  }

  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context) override {
    const std::uint64_t frame = frame_++;
    if (mode_ == MaskMode::kSinglePaddedMask && frame != 0U) {
      return {};
    }
    const bool odd = (frame % 2U) == 1U;
    // kRejectedTables exchanges only the table entries, and only in the rejected tables.
    const bool exchanged_table =
        (mode_ == MaskMode::kTables && odd) || (mode_ == MaskMode::kRejectedTables && frame > 0U);
    const bool exchanged = mode_ == MaskMode::kTables && odd;
    const bool invalid_table = mode_ == MaskMode::kRejectedTables && frame > 0U;
    const std::uint16_t left_index = exchanged ? 2U : 1U;
    const std::uint16_t right_index = exchanged ? 1U : 2U;
    if (with_tables_) {
      const std::array<std::int64_t, 2> table_shape{kTableEntries, 4};
      auto table = colors.allocate_tensor(holoscan::TensorLoanRequest{
          .shape = table_shape, .dtype = DLDataType{kDLFloat, 32U, 1U}});
      if (!table) {
        return holoscan::make_unexpected(std::move(table).error());
      }
      auto committed = table->write_host_and_commit(
          [exchanged_table, invalid_table](const holoscan::TensorOutputWriteGuard& writer)
              -> holoscan::expected<void, holoscan::Error> {
            constexpr std::array<float, 4> kGreen{0.0F, 1.0F, 0.0F, 1.0F};
            constexpr std::array<float, 4> kBlue{0.0F, 0.0F, 1.0F, 1.0F};
            std::array<float, kTableEntries * 4U> values{};  // entry 0 is transparent
            std::ranges::copy(exchanged_table ? kBlue : kGreen, values.begin() + 4);
            std::ranges::copy(exchanged_table ? kGreen : kBlue, values.begin() + 8);
            if (invalid_table) {
              values[3] = 2.0F;  // entry 0 alpha outside [0, 1]
            }
            if (writer.data() == nullptr || writer.byte_size() < sizeof(values)) {
              return holoscan::make_unexpected(
                  holoscan::Error{holoscan::ErrorCode::kInvalidArgument});
            }
            std::memcpy(writer.data(), values.data(), sizeof(values));
            return {};
          });
      if (!committed) {
        return holoscan::make_unexpected(std::move(committed).error());
      }
      if (auto emitted = colors.emit(
              std::move(*table), holoscan::EmitOptions{.capture_time = context.activation_time()});
          !emitted) {
        return emitted;
      }
    }
    const bool oversize = mode_ == MaskMode::kAlternatingOversizeMasks && odd;
    const std::array<std::int64_t, 2> shape =
        oversize ? std::array<std::int64_t, 2>{kHeight / 2, kWidth * 2}
                 : std::array<std::int64_t, 2>{kHeight, kWidth};
    const std::size_t pitch =
        static_cast<std::size_t>(kWidth + (padded_rows_ ? kRowPadding : 0)) * 2U;
    const std::array<std::int64_t, 2> padded_strides{static_cast<std::int64_t>(pitch), 2};
    auto loan = mask.allocate_tensor(holoscan::TensorLoanRequest{
        .shape = shape,
        .dtype = DLDataType{kDLUInt, 16U, 1U},
        .byte_strides =
            padded_rows_ && !oversize
                ? holoscan::TensorByteStridesView{holoscan::TensorByteStridesSpan{padded_strides}}
                : holoscan::TensorByteStridesView{std::nullopt}});
    if (!loan) {
      return holoscan::make_unexpected(std::move(loan).error());
    }
    {
      auto writer = loan->write(context.cuda_stream());
      if (!writer) {
        return holoscan::make_unexpected(std::move(writer).error());
      }
      // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
      const auto dst = static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(writer->data()));
      const CUstream stream = context.cuda_stream().get();
      const CUdeviceptr right_half = dst + static_cast<CUdeviceptr>(kWidth / 2) * 2U;
      if (cuMemsetD2D16Async(dst, pitch, left_index, kWidth / 2, kHeight, stream) != CUDA_SUCCESS ||
          cuMemsetD2D16Async(right_half, pitch, right_index, kWidth / 2, kHeight, stream) !=
              CUDA_SUCCESS) {
        return holoscan::make_unexpected(holoscan::Error{holoscan::ErrorCode::kFailure});
      }
      auto committed = std::move(*writer).commit();
      if (!committed) {
        return holoscan::make_unexpected(std::move(committed).error());
      }
    }
    return mask.emit(std::move(*loan),
                     holoscan::EmitOptions{.capture_time = context.activation_time()});
  }

  holoscan::Output<holoscan::Tensor> mask;
  /// Color table of each mask; bound only with \p with_tables.
  holoscan::Output<holoscan::Tensor> colors;

 private:
  static constexpr std::size_t kTableEntries = 3;
  bool with_tables_;
  MaskMode mode_;
  std::optional<std::uint64_t> frame_limit_;
  bool padded_rows_;
  std::uint64_t frame_ = 0;
};

viz::CudaSinkDesc cuda_sink(viz::ImageFormat format = viz::ImageFormat::kR8G8B8A8Unorm) {
  return viz::CudaSinkDesc{.width = kWidth, .height = kHeight, .format = format};
}

viz::LayerStack rgba_layer(const char* port) {
  viz::LayerStack stack;
  stack.add_image_layer(port,
                        viz::ImageLayerDesc{viz::ImageFormat::kR8G8B8A8Unorm, kWidth, kHeight});
  return stack;
}

void bind_output_device(holoscan::CompileOptions& options, const char* operator_path,
                        int cuda_device) {
  options.deployment.bind_tensor_output_device(
      holoscan::TensorOutputDevicePlacement{.operator_path = operator_path,
                                            .output_port = "output",
                                            .device = holoscan::DeviceId{cuda_device}});
}

void run_and_check(holoscan::Graph& graph, holoscan::CompileOptions options) {
  graph.set_default_clock(graph.add_clock<holoscan::RealtimeClock>("clock"));
  const holoscan::ExecutionPlan plan = holoscan::compile(graph, std::move(options));
  ASSERT_TRUE(plan.ok()) << plan.json();

  holoscan::RunSession session = holoscan::run_async(plan);
  run_until_done(session, 15s);
  expect_clean_stop(session);
  EXPECT_GE(g_stats.frames.load(), kTargetFrames);
  EXPECT_EQ(g_stats.metadata_mismatches.load(), 0U);
  EXPECT_EQ(g_stats.shape_mismatches.load(), 0U);
  EXPECT_EQ(g_stats.pixel_mismatches.load(), 0U);
}

/// One CudaSinkDesc format per instance; the checker validates the ImageT contract for it.
class HolovizOpCudaSinkFormat : public ::testing::TestWithParam<SinkCase> {};

// Every admitted format kind publishes its clear color under the documented contract: RGBA8 as
// uint8 {H, W, 4}, MONO16 as uint16 {H, W}, and the sRGB kind as RGBA8 stamped ColorSpace_SRGB.
TEST_P(HolovizOpCudaSinkFormat, PublishesClearColorFramesOnTheOutputPort) {
  const int cuda_device = holoviz_cuda_device();
  if (cuda_device < 0) {
    GTEST_SKIP() << "[holoviz-skip] no CUDA device";
  }
  g_stats.reset();
  const SinkCase& c = GetParam();

  holoscan::Graph graph{"holoviz-cuda-sink"};
  const auto viz_op =
      graph.op<viz::HolovizOp>("holoviz",
                               viz::LayerStack{},
                               cuda_sink(c.format),
                               viz::HolovizOpOptions{.trigger = viz::ClockTrigger{.period = 4ms}});
  const auto checker = graph.op<FrameChecker>("checker", Expectation::kClearColor, c.format);
  graph.add_flow(viz_op->output(), checker->frames, kMailbox);
  graph.partition("render").add(viz_op);
  graph.auto_partition_remaining();

  holoscan::CompileOptions options;
  bind_output_device(options, "holoviz", cuda_device);
  run_and_check(graph, std::move(options));
}

INSTANTIATE_TEST_SUITE_P(Formats, HolovizOpCudaSinkFormat, ::testing::ValuesIn(kSinkCases),
                         [](const ::testing::TestParamInfo<SinkCase>& info) {
                           return std::string{info.param.name};
                         });

/// The sink formats a gradient layer is captured through: RGBA8 byte-for-byte, BGRA8 with the
/// red and blue bytes exchanged by the resolve's channel swap.
class HolovizOpCudaSinkGradient : public ::testing::TestWithParam<viz::ImageFormat> {};

// A non-uniform image layer survives the capture: the exported render target and the pitch-linear
// resolve preserve pixel positions and row pitch, and the channel order follows the sink format.
TEST_P(HolovizOpCudaSinkGradient, PreservesLayerPixels) {
  const int cuda_device = holoviz_cuda_device();
  if (cuda_device < 0) {
    GTEST_SKIP() << "[holoviz-skip] no CUDA device";
  }
  g_stats.reset();
  const viz::ImageFormat format = GetParam();

  holoscan::Graph graph{"holoviz-cuda-sink-gradient"};
  const auto source = graph.op<GradientSource>("gradient");
  const auto viz_op = graph.op<viz::HolovizOp>(
      "holoviz",
      rgba_layer("gradient"),
      cuda_sink(format),
      viz::HolovizOpOptions{.trigger = viz::LayerTrigger{}, .max_input_age = 500ms});
  const auto checker = graph.op<FrameChecker>("checker", Expectation::kGradient, format);
  graph.add_flow(source->frame, viz_op->image_layer_input(0), kMailbox);
  graph.add_flow(viz_op->output(), checker->frames, kMailbox);
  graph.partition("render").add(viz_op);
  graph.auto_partition_remaining();

  holoscan::CompileOptions options;
  bind_output_device(options, "holoviz", cuda_device);
  run_and_check(graph, std::move(options));
}

INSTANTIATE_TEST_SUITE_P(Formats, HolovizOpCudaSinkGradient,
                         ::testing::Values(viz::ImageFormat::kR8G8B8A8Unorm,
                                           viz::ImageFormat::kB8G8R8A8Unorm),
                         [](const ::testing::TestParamInfo<viz::ImageFormat>& info) {
                           return info.param == viz::ImageFormat::kB8G8R8A8Unorm ? "Bgra8"
                                                                                 : "Rgba8";
                         });

// The geometry layer's declared color and opacity reach the rendered pixels: an opaque red outline
// at layer opacity 0.5 composes to half red over the black clear.
TEST(HolovizOpCudaSink, GeometryLayerColorAndOpacityReachThePixels) {
  const int cuda_device = holoviz_cuda_device();
  if (cuda_device < 0) {
    GTEST_SKIP() << "[holoviz-skip] no CUDA device";
  }
  g_stats.reset();

  viz::LayerStack stack;
  stack.add_geometry_layer("overlay",
                           viz::GeometryLayerDesc{
                               .topologies = {viz::GeometryTopology::kRectangleList},
                               .max_primitives = 1,
                               .default_line_width = 4.0F,
                               .color = {1.0F, 0.0F, 0.0F, 1.0F},
                               .opacity = 0.5F,
                           });

  holoscan::Graph graph{"holoviz-cuda-sink-geometry-color"};
  const auto source = graph.op<RectangleSource>("rects");
  const auto viz_op = graph.op<viz::HolovizOp>(
      "holoviz",
      std::move(stack),
      cuda_sink(),
      viz::HolovizOpOptions{.trigger = viz::LayerTrigger{}, .max_input_age = 500ms});
  const auto checker = graph.op<FrameChecker>("checker", Expectation::kHalfRedOutline);
  graph.add_flow(source->rects, viz_op->tensor_layer_input(0), kMailbox);
  graph.add_flow(viz_op->output(), checker->frames, kMailbox);
  graph.partition("render").add(viz_op);
  graph.auto_partition_remaining();

  holoscan::CompileOptions options;
  bind_output_device(options, "holoviz", cuda_device);
  run_and_check(graph, std::move(options));
}

// A LUT layer colorizes a device uint16 index mask through its declared palette at its declared
// opacity: index 1 (green) and index 2 (blue) at opacity 0.5 compose to half green and half blue
// over the black clear.
TEST(HolovizOpCudaSink, LutLayerColorizesADeviceIndexMask) {
  const int cuda_device = holoviz_cuda_device();
  if (cuda_device < 0) {
    GTEST_SKIP() << "[holoviz-skip] no CUDA device";
  }
  g_stats.reset();

  viz::LayerStack stack;
  const viz::TensorLayerHandle lut =
      stack.add_lut_layer("mask",
                          viz::LUTLayerDesc{
                              .max_width = kWidth,
                              .max_height = kHeight,
                              .color_lut = {{0.0F, 0.0F, 0.0F, 0.0F},
                                            {0.0F, 1.0F, 0.0F, 1.0F},
                                            {0.0F, 0.0F, 1.0F, 1.0F}},
                              .opacity = 0.5F,
                          });

  holoscan::Graph graph{"holoviz-cuda-sink-lut"};
  const auto source = graph.op<MaskSource>("masks");
  const auto viz_op = graph.op<viz::HolovizOp>(
      "holoviz",
      std::move(stack),
      cuda_sink(),
      viz::HolovizOpOptions{.trigger = viz::LayerTrigger{lut}, .max_input_age = 500ms});
  const auto checker = graph.op<FrameChecker>("checker", Expectation::kLutHalves);
  graph.add_flow(source->mask, viz_op->tensor_layer_input(lut), kMailbox);
  graph.add_flow(viz_op->output(), checker->frames, kMailbox);
  graph.partition("render").add(viz_op);
  graph.auto_partition_remaining();

  holoscan::CompileOptions options;
  bind_output_device(options, "holoviz", cuda_device);
  options.deployment.bind_tensor_output_device(holoscan::TensorOutputDevicePlacement{
      .operator_path = "masks", .output_port = "mask", .device = holoscan::DeviceId{cuda_device}});
  run_and_check(graph, std::move(options));
}

// A LUT layer that declares only a capacity takes its color table from the graph. The source
// changes the table and the mask together on every frame, so the halves keep their colors only
// when each mask is drawn with the table that was emitted with it. The table has fewer entries
// than the capacity.
TEST(HolovizOpCudaSink, LutLayerTakesAColorTablePerFrame) {
  const int cuda_device = holoviz_cuda_device();
  if (cuda_device < 0) {
    GTEST_SKIP() << "[holoviz-skip] no CUDA device";
  }
  g_stats.reset();

  viz::LayerStack stack;
  const viz::TensorLayerHandle lut = stack.add_lut_layer("mask",
                                                         viz::LUTLayerDesc{
                                                             .lut_size = 16,
                                                             .max_width = kWidth,
                                                             .max_height = kHeight,
                                                             .color_lut_input = true,
                                                             .opacity = 0.5F,
                                                         });

  holoscan::Graph graph{"holoviz-cuda-sink-lut-per-frame"};
  const auto source = graph.op<MaskSource>("masks", MaskMode::kTables);
  const auto viz_op = graph.op<viz::HolovizOp>(
      "holoviz",
      std::move(stack),
      cuda_sink(),
      viz::HolovizOpOptions{.trigger = viz::LayerTrigger{lut}, .max_input_age = 500ms});
  const auto checker = graph.op<FrameChecker>("checker", Expectation::kLutHalves);
  graph.add_flow(source->colors, viz_op->color_lut_input(lut));
  graph.add_flow(source->mask, viz_op->tensor_layer_input(lut));
  graph.add_flow(viz_op->output(), checker->frames, kMailbox);
  graph.partition("render").add(viz_op);
  graph.auto_partition_remaining();

  holoscan::CompileOptions options;
  bind_output_device(options, "holoviz", cuda_device);
  options.deployment.bind_tensor_output_device(holoscan::TensorOutputDevicePlacement{
      .operator_path = "masks", .output_port = "mask", .device = holoscan::DeviceId{cuda_device}});
  run_and_check(graph, std::move(options));
}

// A table with a component outside [0, 1] is ignored and the previous table stays in use. Every
// table after the first is invalid and would exchange the colors of the halves if it were used.
TEST(HolovizOpCudaSink, LutLayerKeepsItsTableWhenALaterTableIsRejected) {
  const int cuda_device = holoviz_cuda_device();
  if (cuda_device < 0) {
    GTEST_SKIP() << "[holoviz-skip] no CUDA device";
  }
  g_stats.reset();

  viz::LayerStack stack;
  const viz::TensorLayerHandle lut = stack.add_lut_layer("mask",
                                                         viz::LUTLayerDesc{
                                                             .lut_size = 16,
                                                             .max_width = kWidth,
                                                             .max_height = kHeight,
                                                             .color_lut_input = true,
                                                             .opacity = 0.5F,
                                                         });

  holoscan::Graph graph{"holoviz-cuda-sink-lut-rejected-table"};
  const auto source = graph.op<MaskSource>("masks", MaskMode::kRejectedTables);
  const auto viz_op = graph.op<viz::HolovizOp>(
      "holoviz",
      std::move(stack),
      cuda_sink(),
      viz::HolovizOpOptions{.trigger = viz::LayerTrigger{lut}, .max_input_age = 500ms});
  const auto checker = graph.op<FrameChecker>("checker", Expectation::kLutHalves);
  graph.add_flow(source->colors, viz_op->color_lut_input(lut));
  graph.add_flow(source->mask, viz_op->tensor_layer_input(lut));
  graph.add_flow(viz_op->output(), checker->frames, kMailbox);
  graph.partition("render").add(viz_op);
  graph.auto_partition_remaining();

  holoscan::CompileOptions options;
  bind_output_device(options, "holoviz", cuda_device);
  options.deployment.bind_tensor_output_device(holoscan::TensorOutputDevicePlacement{
      .operator_path = "masks", .output_port = "mask", .device = holoscan::DeviceId{cuda_device}});
  run_and_check(graph, std::move(options));
}

// A rejected mask drops the layer for that frame only: the next valid mask draws again.
TEST(HolovizOpCudaSink, LutLayerDrawsAgainAfterARejectedMask) {
  const int cuda_device = holoviz_cuda_device();
  if (cuda_device < 0) {
    GTEST_SKIP() << "[holoviz-skip] no CUDA device";
  }
  g_stats.reset();

  viz::LayerStack stack;
  const viz::TensorLayerHandle lut =
      stack.add_lut_layer("mask",
                          viz::LUTLayerDesc{
                              .max_width = kWidth,
                              .max_height = kHeight,
                              .color_lut = {{0.0F, 0.0F, 0.0F, 0.0F},
                                            {0.0F, 1.0F, 0.0F, 1.0F},
                                            {0.0F, 0.0F, 1.0F, 1.0F}},
                              .opacity = 0.5F,
                          });

  holoscan::Graph graph{"holoviz-cuda-sink-lut-rejected-mask"};
  const auto source = graph.op<MaskSource>("masks", MaskMode::kAlternatingOversizeMasks);
  const auto viz_op = graph.op<viz::HolovizOp>(
      "holoviz",
      std::move(stack),
      cuda_sink(),
      viz::HolovizOpOptions{.trigger = viz::LayerTrigger{lut}, .max_input_age = 500ms});
  const auto checker = graph.op<FrameChecker>("checker", Expectation::kLutHalvesOrClear);
  graph.add_flow(source->mask, viz_op->tensor_layer_input(lut));
  graph.add_flow(viz_op->output(), checker->frames, kMailbox);
  graph.partition("render").add(viz_op);
  graph.auto_partition_remaining();

  holoscan::CompileOptions options;
  bind_output_device(options, "holoviz", cuda_device);
  options.deployment.bind_tensor_output_device(holoscan::TensorOutputDevicePlacement{
      .operator_path = "masks", .output_port = "mask", .device = holoscan::DeviceId{cuda_device}});
  run_and_check(graph, std::move(options));
  EXPECT_GE(g_stats.layer_gaps.load(), 1U);
  EXPECT_GE(g_stats.layer_recoveries.load(), 1U);
}

// The HSDK 5.0 declaration of a LUT layer, a size and no table: the layer consumes its masks
// and draws nothing, as it did in 5.0.
TEST(HolovizOpCudaSink, LutLayerWithoutATableDrawsNothing) {
  const int cuda_device = holoviz_cuda_device();
  if (cuda_device < 0) {
    GTEST_SKIP() << "[holoviz-skip] no CUDA device";
  }
  g_stats.reset();

  viz::LayerStack stack;
  stack.add_lut_layer(
      "mask", viz::LUTLayerDesc{.lut_size = 256, .max_width = kWidth, .max_height = kHeight});

  holoscan::Graph graph{"holoviz-cuda-sink-lut-v50"};
  const auto source = graph.op<MaskSource>("masks");
  // The 5.0 constructor, deprecated in 5.1, on purpose.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
  const auto viz_op = graph.op<viz::HolovizOp>(
      "holoviz", std::move(stack), cuda_sink(), viz::LayerTrigger{0}, 500ms);
#pragma GCC diagnostic pop
  const auto checker = graph.op<FrameChecker>("checker", Expectation::kAllClear);
  graph.add_flow(source->mask, viz_op->tensor_layer_input(0), kMailbox);
  graph.add_flow(viz_op->output(), checker->frames, kMailbox);
  graph.partition("render").add(viz_op);
  graph.auto_partition_remaining();

  holoscan::CompileOptions options;
  bind_output_device(options, "holoviz", cuda_device);
  options.deployment.bind_tensor_output_device(holoscan::TensorOutputDevicePlacement{
      .operator_path = "masks", .output_port = "mask", .device = holoscan::DeviceId{cuda_device}});
  run_and_check(graph, std::move(options));
}

// Two chained HolovizOps: the first captures the gradient, the second consumes that ImageT's
// CUDA tensor as its own image layer (the direct device-pointer path, no copy; the wire RGBA8
// encoding matches the layer's declared format) and captures it again. The
// checker sees the gradient unchanged after two render passes.
TEST(HolovizOpCudaSink, ChainsIntoASecondHolovizOp) {
  const int cuda_device = holoviz_cuda_device();
  if (cuda_device < 0) {
    GTEST_SKIP() << "[holoviz-skip] no CUDA device";
  }
  g_stats.reset();

  holoscan::Graph graph{"holoviz-cuda-sink-chain"};
  const auto source = graph.op<GradientSource>("gradient");
  const auto first = graph.op<viz::HolovizOp>(
      "first",
      rgba_layer("gradient"),
      cuda_sink(),
      viz::HolovizOpOptions{.trigger = viz::LayerTrigger{}, .max_input_age = 500ms});
  const auto second = graph.op<viz::HolovizOp>(
      "second",
      rgba_layer("captured"),
      cuda_sink(),
      viz::HolovizOpOptions{.trigger = viz::LayerTrigger{}, .max_input_age = 500ms});
  const auto checker = graph.op<FrameChecker>("checker", Expectation::kGradient);
  graph.add_flow(source->frame, first->image_layer_input(0), kMailbox);
  graph.add_flow(first->output(), second->image_layer_input(0), kMailbox);
  graph.add_flow(second->output(), checker->frames, kMailbox);
  graph.partition("first").add(first);
  graph.partition("second").add(second);
  graph.auto_partition_remaining();

  holoscan::CompileOptions options;
  bind_output_device(options, "first", cuda_device);
  bind_output_device(options, "second", cuda_device);
  run_and_check(graph, std::move(options));
}

// Same-stream pool recycling: with one shared compute stream for the whole process, the pool
// retires a released frame logically (no GPU event) and hands the allocation back to HolovizOp
// while the consumer's asynchronous read of it is still queued on that stream (the delay is long
// enough to cycle the whole pool). Every delayed read must still see its own (changing) frame.
// End-to-end coverage of the policy path; the backend-level guarantee that the resolve waits for
// the writer stream is pinned by CudaPresentBackendTest.ResolveWaitsForTheWriterStream (here, a
// layer's upload on the activation stream orders the render after the queued read as well).
TEST(HolovizOpCudaSink, SharedStreamConsumerReadsItsOwnFrame) {
  const int cuda_device = holoviz_cuda_device();
  if (cuda_device < 0) {
    GTEST_SKIP() << "[holoviz-skip] no CUDA device";
  }
  g_stats.reset();

  holoscan::Graph graph{"holoviz-cuda-sink-shared-stream"};
  const auto source = graph.op<GradientSource>("gradient", /*animate=*/true);
  const auto viz_op = graph.op<viz::HolovizOp>(
      "holoviz",
      rgba_layer("gradient"),
      cuda_sink(),
      viz::HolovizOpOptions{.trigger = viz::LayerTrigger{}, .max_input_age = 500ms});
  const auto checker = graph.op<DelayedReadChecker>("checker");
  graph.add_flow(source->frame, viz_op->image_layer_input(0), kMailbox);
  graph.add_flow(viz_op->output(), checker->frames, kMailbox);
  graph.partition("render").add(viz_op);
  graph.auto_partition_remaining();

  holoscan::CompileOptions options;
  options.cuda_execution.compute_stream_policy =
      holoscan::CudaComputeStreamPolicy::kSharedProcessDevice;
  bind_output_device(options, "holoviz", cuda_device);
  graph.set_default_clock(graph.add_clock<holoscan::RealtimeClock>("clock"));
  const holoscan::ExecutionPlan plan = holoscan::compile(graph, std::move(options));
  ASSERT_TRUE(plan.ok()) << plan.json();

  holoscan::RunSession session = holoscan::run_async(plan);
  run_until_done(session, 20s);
  expect_clean_stop(session);
  EXPECT_GE(g_stats.frames.load(), 12U);
  EXPECT_EQ(g_stats.shape_mismatches.load(), 0U);
  EXPECT_EQ(g_stats.pixel_mismatches.load(), 0U);
}

// ---- Side tensor layers: hold between samples ---------------------------------------------

// A geometry layer whose producer is slower than the trigger stays on every frame: the operator
// redraws its last sample until max_input_age, instead of drawing it only on the activation that
// selected it. kHalfRedOutline counts a frame without the outline, after the first one with it, as
// a mismatch.
TEST(HolovizOpCudaSink, SlowerGeometryLayerIsDrawnOnEveryFrame) {
  const int cuda_device = holoviz_cuda_device();
  if (cuda_device < 0) {
    GTEST_SKIP() << "[holoviz-skip] no CUDA device";
  }
  g_stats.reset();

  viz::LayerStack stack;
  const viz::TensorLayerHandle overlay =
      stack.add_geometry_layer("overlay",
                               viz::GeometryLayerDesc{
                                   .topologies = {viz::GeometryTopology::kRectangleList},
                                   .max_primitives = 1,
                                   .default_line_width = 4.0F,
                                   .color = {1.0F, 0.0F, 0.0F, 1.0F},
                                   .opacity = 0.5F,
                               });

  holoscan::Graph graph{"holoviz-cuda-sink-geometry-hold"};
  const auto source = graph.op<RectangleSource>("rects");  // one sample every 8 ms
  const auto viz_op = graph.op<viz::HolovizOp>(
      "holoviz",
      std::move(stack),
      cuda_sink(),
      viz::HolovizOpOptions{.trigger = viz::ClockTrigger{.period = 1ms}, .max_input_age = 500ms});
  const auto checker = graph.op<FrameChecker>("checker", Expectation::kHalfRedOutline);
  graph.add_flow(source->rects, viz_op->tensor_layer_input(overlay));
  graph.add_flow(viz_op->output(), checker->frames, kMailbox);
  graph.partition("render").add(viz_op);
  graph.auto_partition_remaining();

  holoscan::CompileOptions options;
  bind_output_device(options, "holoviz", cuda_device);
  run_and_check(graph, std::move(options));
}

// A LUT side layer under a faster trigger draws each mask with the table its producer emitted
// with it. MaskSource exchanges both the mask halves and the table entries on every other
// frame, so a mask drawn with its neighbor's table shows exchanged colors, and a frame without
// the layer shows the clear color; kLutHalves counts both as mismatches.
TEST(HolovizOpCudaSink, LutSideLayerDrawsEachMaskWithItsTable) {
  const int cuda_device = holoviz_cuda_device();
  if (cuda_device < 0) {
    GTEST_SKIP() << "[holoviz-skip] no CUDA device";
  }
  g_stats.reset();

  viz::LayerStack stack;
  const viz::TensorLayerHandle lut = stack.add_lut_layer("mask",
                                                         viz::LUTLayerDesc{
                                                             .lut_size = 16,
                                                             .max_width = kWidth,
                                                             .max_height = kHeight,
                                                             .color_lut_input = true,
                                                             .opacity = 0.5F,
                                                         });

  holoscan::Graph graph{"holoviz-cuda-sink-lut-side-layer"};
  const auto source = graph.op<MaskSource>("masks", MaskMode::kTables);
  const auto viz_op = graph.op<viz::HolovizOp>(
      "holoviz",
      std::move(stack),
      cuda_sink(),
      viz::HolovizOpOptions{.trigger = viz::ClockTrigger{.period = 2ms}, .max_input_age = 500ms});
  const auto checker = graph.op<FrameChecker>("checker", Expectation::kLutHalves);
  graph.add_flow(source->colors, viz_op->color_lut_input(lut));
  graph.add_flow(source->mask, viz_op->tensor_layer_input(lut));
  graph.add_flow(viz_op->output(), checker->frames, kMailbox);
  graph.partition("render").add(viz_op);
  graph.auto_partition_remaining();

  holoscan::CompileOptions options;
  bind_output_device(options, "holoviz", cuda_device);
  options.deployment.bind_tensor_output_device(holoscan::TensorOutputDevicePlacement{
      .operator_path = "masks", .output_port = "mask", .device = holoscan::DeviceId{cuda_device}});
  run_and_check(graph, std::move(options));
}

// A LUT side layer whose mask rows are padded is redrawn like a packed one. The layer admits a
// row pitch larger than the row, and its redraw copy must keep that sample. The source publishes
// one mask and then stays silent, so the checker's frames after the first are all redraws from
// the held copy; kLutHalves counts a frame without the layer as a mismatch. max_input_age
// matches the run timeout, so expiry cannot end the redraws first.
TEST(HolovizOpCudaSink, LutSideLayerRedrawsAPaddedMask) {
  const int cuda_device = holoviz_cuda_device();
  if (cuda_device < 0) {
    GTEST_SKIP() << "[holoviz-skip] no CUDA device";
  }
  g_stats.reset();

  viz::LayerStack stack;
  const viz::TensorLayerHandle lut = stack.add_lut_layer("mask",
                                                         viz::LUTLayerDesc{
                                                             .lut_size = 16,
                                                             .max_width = kWidth,
                                                             .max_height = kHeight,
                                                             .color_lut_input = true,
                                                             .opacity = 0.5F,
                                                         });

  holoscan::Graph graph{"holoviz-cuda-sink-lut-padded-side-layer"};
  const auto source = graph.op<MaskSource>("masks", MaskMode::kSinglePaddedMask);
  const auto viz_op = graph.op<viz::HolovizOp>(
      "holoviz",
      std::move(stack),
      cuda_sink(),
      viz::HolovizOpOptions{.trigger = viz::ClockTrigger{.period = 2ms}, .max_input_age = 15s});
  const auto checker = graph.op<FrameChecker>("checker", Expectation::kLutHalves);
  graph.add_flow(source->colors, viz_op->color_lut_input(lut));
  graph.add_flow(source->mask, viz_op->tensor_layer_input(lut));
  graph.add_flow(viz_op->output(), checker->frames, kMailbox);
  graph.partition("render").add(viz_op);
  graph.auto_partition_remaining();

  holoscan::CompileOptions options;
  bind_output_device(options, "holoviz", cuda_device);
  options.deployment.bind_tensor_output_device(holoscan::TensorOutputDevicePlacement{
      .operator_path = "masks", .output_port = "mask", .device = holoscan::DeviceId{cuda_device}});
  run_and_check(graph, std::move(options));
}

/// Frames with and without the outline that \ref RectangleSource draws, and frames that show the
/// \ref MaskSource LUT halves outside it.
struct OutlineCounts {
  std::atomic<std::size_t> frames{0};
  std::atomic<std::size_t> with_mask{0};
  std::atomic<std::size_t> with_outline{0};
  std::atomic<std::size_t> without_outline_after{0};  ///< after the first frame with it
};
OutlineCounts g_outline;

/// Count frames with and without the red outline over any background, and stop after
/// \p target frames.
class OutlineCounter final : public holoscan::Operator<> {
 public:
  explicit OutlineCounter(std::uint64_t target) : target_(target) {}

  void setup(holoscan::OperatorSpec& spec) override {
    spec.input(frames, "frames").queue_depth(4U);
  }

  [[nodiscard]] holoscan::Contract contract() const override {
    holoscan::Contract result;
    result.trigger(holoscan::OnEach{frames});
    return result;
  }

  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context) override {
    auto image = frames.receive_data();
    if (!image || !image->data) {
      return {};
    }
    std::vector<std::uint8_t> host(static_cast<std::size_t>(kWidth) * kHeight * kBytesPerPixel);
    auto copied = image->data->copy_to_host(host.data(), host.size(), context.cuda_stream());
    if (!copied) {
      return holoscan::make_unexpected(std::move(copied).error());
    }
    const auto x = static_cast<std::size_t>(kWidth / 2);
    const auto y = static_cast<std::size_t>(kOutlineRect[1] * static_cast<float>(kHeight));
    // Probe the two LUT halves outside the outline: green on the left, blue on the right.
    const std::size_t middle = static_cast<std::size_t>(kHeight / 2) * kWidth;
    const std::uint8_t* left = &host[(middle + kWidth / 8) * kBytesPerPixel];
    const std::uint8_t* right = &host[(middle + 7 * kWidth / 8) * kBytesPerPixel];
    if (left[1] >= 100U && right[2] >= 100U) {
      g_outline.with_mask.fetch_add(1, std::memory_order_relaxed);
    }
    // The outline is opaque red; the LUT colors below it have no red.
    if (host[(y * kWidth + x) * kBytesPerPixel] >= 100U) {
      g_outline.with_outline.fetch_add(1, std::memory_order_relaxed);
    } else if (g_outline.with_outline.load(std::memory_order_relaxed) > 0U) {
      g_outline.without_outline_after.fetch_add(1, std::memory_order_relaxed);
    }
    if (g_outline.frames.fetch_add(1, std::memory_order_relaxed) + 1 >= target_) {
      context.request_stop();
    }
    return {};
  }

  holoscan::Input<holoscan::schema::ImageT> frames;

 private:
  std::uint64_t target_;
};

// A side layer whose producer stops disappears after max_input_age, and the frames driven by the
// trigger layer keep coming. The outline producer emits 10 samples, 8 ms apart, while the LUT
// layer drives 120 frames at the same rate.
TEST(HolovizOpCudaSink, StoppedSideProducerDoesNotStopTheDisplay) {
  const int cuda_device = holoviz_cuda_device();
  if (cuda_device < 0) {
    GTEST_SKIP() << "[holoviz-skip] no CUDA device";
  }
  g_outline.frames = 0;
  g_outline.with_mask = 0;
  g_outline.with_outline = 0;
  g_outline.without_outline_after = 0;
  constexpr std::uint64_t kFrames = 120;

  viz::LayerStack stack;
  const viz::TensorLayerHandle lut =
      stack.add_lut_layer("mask",
                          viz::LUTLayerDesc{
                              .max_width = kWidth,
                              .max_height = kHeight,
                              .color_lut = {{0.0F, 0.0F, 0.0F, 0.0F},
                                            {0.0F, 1.0F, 0.0F, 1.0F},
                                            {0.0F, 0.0F, 1.0F, 1.0F}},
                              .opacity = 0.5F,
                          });
  const viz::TensorLayerHandle overlay = stack.add_geometry_layer(
      "overlay",
      viz::GeometryLayerDesc{.topologies = {viz::GeometryTopology::kRectangleList},
                             .max_primitives = 1,
                             .default_line_width = 4.0F,
                             .color = {1.0F, 0.0F, 0.0F, 1.0F}});

  holoscan::Graph graph{"holoviz-cuda-sink-stopped-side-producer"};
  const auto masks = graph.op<MaskSource>("masks");
  const auto rects = graph.op<RectangleSource>("rects", std::uint64_t{10});
  const auto viz_op = graph.op<viz::HolovizOp>(
      "holoviz",
      std::move(stack),
      cuda_sink(),
      viz::HolovizOpOptions{.trigger = viz::LayerTrigger{lut}, .max_input_age = 100ms});
  const auto counter = graph.op<OutlineCounter>("counter", kFrames);
  graph.add_flow(masks->mask, viz_op->tensor_layer_input(lut));
  graph.add_flow(rects->rects, viz_op->tensor_layer_input(overlay));
  graph.add_flow(viz_op->output(), counter->frames, kMailbox);
  graph.partition("render").add(viz_op);
  graph.auto_partition_remaining();

  holoscan::CompileOptions options;
  bind_output_device(options, "holoviz", cuda_device);
  options.deployment.bind_tensor_output_device(holoscan::TensorOutputDevicePlacement{
      .operator_path = "masks", .output_port = "mask", .device = holoscan::DeviceId{cuda_device}});
  graph.set_default_clock(graph.add_clock<holoscan::RealtimeClock>("clock"));
  const holoscan::ExecutionPlan plan = holoscan::compile(graph, std::move(options));
  ASSERT_TRUE(plan.ok()) << plan.json();
  holoscan::RunSession session = holoscan::run_async(plan);
  run_until_done(session, 15s);
  expect_clean_stop(session);
  EXPECT_EQ(g_outline.frames.load(), kFrames);
  // The outline shows while samples arrive and for up to max_input_age after the last one.
  EXPECT_GE(g_outline.with_outline.load(), 5U);
  EXPECT_GT(g_outline.without_outline_after.load(), 0U);
}

// ---- Finite sources complete naturally through tensor layers ---------------------------------

/// Draw a LUT layer and a geometry layer whose sources both complete after kFrames samples,
/// with \p lut_triggers choosing which layer drives the frames, and require natural completion.
/// The side layer's redraw cache must not keep the producer's pool Tensor: one held past
/// end-of-stream blocks the terminal drain, so the run would never complete.
void expect_finite_tensor_layers_complete(bool lut_triggers) {
  const int cuda_device = holoviz_cuda_device();
  if (cuda_device < 0) {
    GTEST_SKIP() << "[holoviz-skip] no CUDA device";
  }
  g_outline.frames = 0;
  g_outline.with_mask = 0;
  g_outline.with_outline = 0;
  g_outline.without_outline_after = 0;
  constexpr std::uint64_t kFrames = 30;

  viz::LayerStack stack;
  const viz::TensorLayerHandle lut =
      stack.add_lut_layer("mask",
                          viz::LUTLayerDesc{
                              .max_width = kWidth,
                              .max_height = kHeight,
                              .color_lut = {{0.0F, 0.0F, 0.0F, 0.0F},
                                            {0.0F, 1.0F, 0.0F, 1.0F},
                                            {0.0F, 0.0F, 1.0F, 1.0F}},
                              .opacity = 0.5F,
                          });
  const viz::TensorLayerHandle overlay = stack.add_geometry_layer(
      "overlay",
      viz::GeometryLayerDesc{.topologies = {viz::GeometryTopology::kRectangleList},
                             .max_primitives = 1,
                             .default_line_width = 4.0F,
                             .color = {1.0F, 0.0F, 0.0F, 1.0F}});

  holoscan::Graph graph{lut_triggers ? "holoviz-cuda-sink-finite-lut-trigger"
                                     : "holoviz-cuda-sink-finite-lut-side"};
  const auto masks = graph.op<MaskSource>("masks", MaskMode::kPlain, kFrames);
  const auto rects = graph.op<RectangleSource>("rects", kFrames, true);
  const auto viz_op = graph.op<viz::HolovizOp>(
      "holoviz",
      std::move(stack),
      cuda_sink(),
      viz::HolovizOpOptions{.trigger = viz::LayerTrigger{lut_triggers ? lut : overlay}});
  // Never requests a stop: the run must end on its own.
  const auto counter =
      graph.op<OutlineCounter>("counter", std::numeric_limits<std::uint64_t>::max());
  graph.add_flow(masks->mask, viz_op->tensor_layer_input(lut));
  graph.add_flow(rects->rects, viz_op->tensor_layer_input(overlay));
  graph.add_flow(viz_op->output(), counter->frames, kMailbox);
  graph.partition("render").add(viz_op);
  graph.auto_partition_remaining();

  holoscan::CompileOptions options;
  bind_output_device(options, "holoviz", cuda_device);
  options.deployment.bind_tensor_output_device(holoscan::TensorOutputDevicePlacement{
      .operator_path = "masks", .output_port = "mask", .device = holoscan::DeviceId{cuda_device}});
  graph.set_default_clock(graph.add_clock<holoscan::RealtimeClock>("clock"));
  const holoscan::ExecutionPlan plan = holoscan::compile(graph, std::move(options));
  ASSERT_TRUE(plan.ok()) << plan.json();
  holoscan::RunSession session = holoscan::run_async(plan);
  const bool finished = session.wait_for(15s);
  if (!finished) {
    session.request_stop();
  }
  session.wait();
  EXPECT_TRUE(finished) << "the run did not complete on its own after its sources completed";
  for (const auto& diagnostic : session.diagnostics()) {
    ADD_FAILURE() << "diagnostic: " << diagnostic.token
                  << " vertex=" << diagnostic.source.vertex.value;
  }
  EXPECT_EQ(session.termination(), holoscan::RunTermination::kCompleted);
  EXPECT_GT(g_outline.frames.load(), 0U);
  // The trigger alone satisfies the checks above; require the side layer to have been drawn, so
  // the run exercised the side-layer cache whose retention used to block completion.
  if (lut_triggers) {
    EXPECT_GT(g_outline.with_outline.load(), 0U) << "the geometry side layer was never drawn";
  } else {
    EXPECT_GT(g_outline.with_mask.load(), 0U) << "the LUT side layer was never drawn";
  }
}

// The LUT layer drives the frames and the geometry layer is a held side layer (host copy).
// REQ: RUNTIME-077
TEST(HolovizOpCudaSink, FiniteSourcesCompleteWithGeometrySideLayer) {
  expect_finite_tensor_layers_complete(true);
}

// The geometry layer drives the frames and the LUT layer is a held side layer (device copy).
// REQ: RUNTIME-077
TEST(HolovizOpCudaSink, FiniteSourcesCompleteWithLutSideLayer) {
  expect_finite_tensor_layers_complete(false);
}

}  // namespace

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return viz::test_util::skip_aware_exit_code(RUN_ALL_TESTS());
}
