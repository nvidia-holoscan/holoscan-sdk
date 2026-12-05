/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "cycling_source.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>

#include <cuda_runtime_api.h>

#include <holoscan/core/payload_options.hpp>
#include <holoscan/core/schema_identity.hpp>
#include <holoscan/core/tensor_contract.hpp>
#include <holoscan/core/tensor_output_loan.hpp>
#include <holoscan/logger/logger.hpp>

namespace image_display_example {

namespace {

constexpr dim3 kBlock{16U, 16U, 1U};

/// One encoding the source cycles through and its byte view.
struct EncodingInfo {
  holoscan::schema::ImageEncoding encoding;
  std::uint32_t bytes_per_pixel;  ///< innermost tensor dimension (1 for NV12's byte rows)
};

constexpr std::array kEncodings{
    EncodingInfo{holoscan::schema::ImageEncoding_RGBA8, 4U},
    EncodingInfo{holoscan::schema::ImageEncoding_BGRA8, 4U},
    EncodingInfo{holoscan::schema::ImageEncoding_RGB8, 3U},
    EncodingInfo{holoscan::schema::ImageEncoding_RGBA16, 8U},
    EncodingInfo{holoscan::schema::ImageEncoding_MONO8, 1U},
    EncodingInfo{holoscan::schema::ImageEncoding_MONO16, 2U},
    EncodingInfo{holoscan::schema::ImageEncoding_YUYV, 2U},
    EncodingInfo{holoscan::schema::ImageEncoding_NV12, 1U},
};
constexpr std::uint32_t kLargestBytesPerPixel = 8U;

/// The pattern as linear-in-code RGB in [0, 1]: a hue sweep across, darkening downwards, with a
/// white bar moving left to right.
__device__ float3 pattern(std::uint32_t x, std::uint32_t y, std::uint32_t width,
                          std::uint32_t height, std::uint32_t frame) {
  const std::uint32_t bar_x = (frame * 4U) % width;
  if (x >= bar_x && x < bar_x + width / 64U + 2U) {
    return make_float3(1.0F, 1.0F, 1.0F);
  }
  const float hue = static_cast<float>(x) / static_cast<float>(width) * 6.0F;
  const float value = 1.0F - 0.75F * static_cast<float>(y) / static_cast<float>(height);
  const float r = fminf(fmaxf(fabsf(hue - 3.0F) - 1.0F, 0.0F), 1.0F);
  const float g = fminf(fmaxf(2.0F - fabsf(hue - 2.0F), 0.0F), 1.0F);
  const float b = fminf(fmaxf(2.0F - fabsf(hue - 4.0F), 0.0F), 1.0F);
  return make_float3(r * value, g * value, b * value);
}

__device__ std::uint8_t unorm8(float v) {
  return static_cast<std::uint8_t>(fminf(fmaxf(v, 0.0F), 1.0F) * 255.0F + 0.5F);
}

__device__ std::uint16_t unorm16(float v) {
  return static_cast<std::uint16_t>(fminf(fmaxf(v, 0.0F), 1.0F) * 65535.0F + 0.5F);
}

__device__ void store16(std::uint8_t* dst, std::uint16_t value) {
  dst[0] = static_cast<std::uint8_t>(value & 0xFFU);  // little endian
  dst[1] = static_cast<std::uint8_t>(value >> 8U);
}

/// BT.709 luma and limited-range Y/Cb/Cr codes for a pixel.
struct YCbCr {
  float luma;
  std::uint8_t y;
  std::uint8_t cb;
  std::uint8_t cr;
};

__device__ YCbCr to_ycbcr(float3 c) {
  const float luma = 0.2126F * c.x + 0.7152F * c.y + 0.0722F * c.z;
  const float cb = (c.z - luma) / 1.8556F;
  const float cr = (c.x - luma) / 1.5748F;
  return YCbCr{luma,
               static_cast<std::uint8_t>(16.0F + 219.0F * luma + 0.5F),
               static_cast<std::uint8_t>(128.0F + 224.0F * cb + 0.5F),
               static_cast<std::uint8_t>(128.0F + 224.0F * cr + 0.5F)};
}

__global__ void render(std::uint8_t* dst, holoscan::schema::ImageEncoding encoding,
                       std::uint32_t width, std::uint32_t height, std::uint32_t bytes_per_pixel,
                       std::uint32_t frame) {
  const std::uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) {
    return;
  }
  const float3 c = pattern(x, y, width, height, frame);
  std::uint8_t* p = dst + (static_cast<std::size_t>(y) * width + x) * bytes_per_pixel;
  switch (encoding) {
    case holoscan::schema::ImageEncoding_RGBA8:
      p[0] = unorm8(c.x);
      p[1] = unorm8(c.y);
      p[2] = unorm8(c.z);
      p[3] = 255U;
      break;
    case holoscan::schema::ImageEncoding_BGRA8:
      p[0] = unorm8(c.z);
      p[1] = unorm8(c.y);
      p[2] = unorm8(c.x);
      p[3] = 255U;
      break;
    case holoscan::schema::ImageEncoding_RGB8:
      p[0] = unorm8(c.x);
      p[1] = unorm8(c.y);
      p[2] = unorm8(c.z);
      break;
    case holoscan::schema::ImageEncoding_RGBA16:
      store16(p, unorm16(c.x));
      store16(p + 2, unorm16(c.y));
      store16(p + 4, unorm16(c.z));
      store16(p + 6, 65535U);
      break;
    case holoscan::schema::ImageEncoding_MONO8:
      p[0] = unorm8(to_ycbcr(c).luma);
      break;
    case holoscan::schema::ImageEncoding_MONO16:
      store16(p, unorm16(to_ycbcr(c).luma));
      break;
    case holoscan::schema::ImageEncoding_YUYV: {
      // Y0 Cb Y1 Cr: each pixel stores its own luma; chroma comes from the even pixel of a pair.
      const YCbCr own = to_ycbcr(c);
      const YCbCr pair = to_ycbcr(pattern(x & ~1U, y, width, height, frame));
      p[0] = own.y;
      p[1] = (x & 1U) == 0U ? pair.cb : pair.cr;
      break;
    }
    case holoscan::schema::ImageEncoding_NV12: {
      // Y plane: one byte per pixel. UV plane (after `height` rows): one Cb/Cr pair per 2x2 block.
      const YCbCr own = to_ycbcr(c);
      p[0] = own.y;
      if ((x & 1U) == 0U && (y & 1U) == 0U) {
        std::uint8_t* uv = dst + static_cast<std::size_t>(height) * width +
                           static_cast<std::size_t>(y / 2U) * width + x;
        uv[0] = own.cb;
        uv[1] = own.cr;
      }
      break;
    }
    default:
      break;
  }
}

[[nodiscard]] holoscan::expected<void, holoscan::Error> cuda_launch_result(
    cudaError_t result, std::string_view operation) {
  if (result == cudaSuccess) {
    return {};
  }
  std::string message{operation};
  message.append(": ");
  message.append(cudaGetErrorString(result));
  return holoscan::make_unexpected(
      holoscan::Error{holoscan::ErrorCode::kFailure, std::move(message)});
}

}  // namespace

CyclingSource::CyclingSource(std::uint32_t width, std::uint32_t height,
                             std::chrono::nanoseconds period, std::uint64_t phase_frames,
                             std::uint64_t frame_limit)
    : width_(width),
      height_(height),
      period_(period),
      phase_frames_(phase_frames),
      frame_limit_(frame_limit) {}

void CyclingSource::setup(holoscan::OperatorSpec& spec) {
  const std::uint64_t max_bytes =
      static_cast<std::uint64_t>(width_) * height_ * kLargestBytesPerPixel;
  spec.output(frame, "frame")
      .produces_tensor(holoscan::TensorOutputSpec{
          .representation = {.memory_kind = holoscan::MemoryKind::kCudaDevice,
                             .dtype = DLDataType{kDLUInt, 8U, 1U},
                             .rank = 3U},
          .bounds = holoscan::tensor_bounds(max_bytes),
          .storage = holoscan::TensorOutputStorage::kRuntimePool,
      })
      .produces_field(holoscan::schema::ImageFields::encoding,
                      {holoscan::schema::ImageEncoding_MONO8,
                       holoscan::schema::ImageEncoding_MONO16,
                       holoscan::schema::ImageEncoding_RGB8,
                       holoscan::schema::ImageEncoding_RGBA8,
                       holoscan::schema::ImageEncoding_BGRA8,
                       holoscan::schema::ImageEncoding_RGBA16,
                       holoscan::schema::ImageEncoding_NV12,
                       holoscan::schema::ImageEncoding_YUYV})
      .payload_options(holoscan::PayloadOptions{
          .schema = holoscan::schema_identity<holoscan::schema::ImageT>(),
      });
}

holoscan::Contract CyclingSource::contract() const {
  holoscan::Contract result;
  result.trigger(holoscan::OnClock{.period = period_});
  if (frame_limit_ != 0U) {
    result.complete_after(holoscan::ComputeCalls{.limit = frame_limit_});
  }
  return result;
}

holoscan::expected<void, holoscan::Error> CyclingSource::compute(
    holoscan::ExecutionContext& context) {
  cudaStream_t stream = context.cuda_stream().get();
  if (stream == nullptr) {
    return holoscan::make_unexpected(
        holoscan::Error{holoscan::ErrorCode::kNotSupported,
                        "CyclingSource: missing Runtime CUDA compute stream resource"});
  }

  // Phase p shows encoding p % 8 at the large size for even rounds, the small size for odd ones.
  const std::uint64_t phase = frame_index_ / phase_frames_;
  const EncodingInfo info = kEncodings[phase % kEncodings.size()];
  const bool small = (phase / kEncodings.size()) % 2U == 1U;
  const std::uint32_t width = small ? width_ / 2U : width_;
  const std::uint32_t height = small ? height_ / 2U : height_;
  const bool nv12 = info.encoding == holoscan::schema::ImageEncoding_NV12;
  if (frame_index_ % phase_frames_ == 0U) {
    HOLOSCAN_LOG_INFO("CyclingSource: now showing {} {}x{}",
                      holoscan::schema::EnumNameImageEncoding(info.encoding),
                      width,
                      height);
  }

  const std::array<std::int64_t, 3> shape{
      static_cast<std::int64_t>(nv12 ? height + height / 2U : height),
      static_cast<std::int64_t>(width),
      static_cast<std::int64_t>(info.bytes_per_pixel)};
  auto loan = frame.allocate_tensor(
      holoscan::TensorLoanRequest{.shape = shape, .dtype = DLDataType{kDLUInt, 8U, 1U}});
  if (!loan) {
    return holoscan::make_unexpected(std::move(loan).error());
  }
  auto writer = loan->write(context.cuda_stream());
  if (!writer) {
    return holoscan::make_unexpected(std::move(writer).error());
  }

  const dim3 grid{(width + kBlock.x - 1U) / kBlock.x, (height + kBlock.y - 1U) / kBlock.y, 1U};
  render<<<grid, kBlock, 0, stream>>>(static_cast<std::uint8_t*>(writer->data()),
                                      info.encoding,
                                      width,
                                      height,
                                      info.bytes_per_pixel,
                                      static_cast<std::uint32_t>(frame_index_));
  if (auto launched = cuda_launch_result(cudaGetLastError(), "render launch"); !launched) {
    return launched;
  }
  ++frame_index_;

  auto committed = std::move(*writer).commit();
  if (!committed) {
    return holoscan::make_unexpected(std::move(committed).error());
  }

  // emit_tensor() takes the Tensor from the loan; only the semantic fields are set here.
  holoscan::schema::ImageT descriptor{};
  descriptor.height = static_cast<std::int32_t>(height);
  descriptor.width = static_cast<std::int32_t>(width);
  descriptor.encoding = info.encoding;
  const bool yuv = nv12 || info.encoding == holoscan::schema::ImageEncoding_YUYV;
  descriptor.color_space =
      yuv ? holoscan::schema::ColorSpace_REC709 : holoscan::schema::ColorSpace_UNSPECIFIED;
  if (nv12) {
    const std::uint64_t luma = static_cast<std::uint64_t>(width) * height;
    descriptor.plane_layouts = {holoscan::schema::ImagePlaneLayout{0U, width, luma},
                                holoscan::schema::ImagePlaneLayout{luma, width, luma / 2U}};
  }
  return frame.emit_tensor(std::move(*loan),
                           descriptor,
                           holoscan::EmitOptions{.capture_time = context.activation_time()});
}

}  // namespace image_display_example
