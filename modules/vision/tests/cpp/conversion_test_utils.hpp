// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>
#include <holoscan/core/domain/dlpack.hpp>
#include "detail/conversion_executor.hpp"

namespace holoscan::vision::test {

using RGBA = std::array<double, 4>;
using L = PixelLayout;
using T = PixelElementType;

inline double clamp(double value) {
  return std::isnan(value) ? 0.0 : std::clamp(value, 0.0, 1.0);
}

inline std::vector<PixelFormat> formats() {
  std::vector<PixelFormat> result;
  for (auto layout : {L::kRGB, L::kBGR, L::kRGBA, L::kBGRA, L::kGRAY}) {
    result.push_back({layout, T::kU8});
    for (std::uint8_t bits : {0, 10, 12}) {
      result.push_back({layout, T::kU16, bits});
    }
    if (layout != L::kGRAY) {
      result.push_back({layout, T::kF32});
    }
  }
  result.push_back({L::kYUV444, T::kF32, 0, schema::ColorRange_FULL});
  result.push_back({L::kYUV444, T::kF32, 0, schema::ColorRange_LIMITED});
  for (auto layout : {L::kYUYV, L::kUYVY, L::kNV12, L::kI420, L::kP010}) {
    result.push_back({layout,
                      layout == L::kP010 ? T::kU16 : T::kU8,
                      static_cast<std::uint8_t>(layout == L::kP010 ? 10 : 0),
                      schema::ColorRange_LIMITED,
                      schema::ChromaLocation_CENTER});
  }
  // P010 declared with the full-width default still resolves to its fixed 10-bit precision.
  result.push_back(
      {L::kP010, T::kU16, 0, schema::ColorRange_FULL, schema::ChromaLocation_TOP_LEFT});
  result.push_back({L::kRGBA1010102, T::kPacked32});
  return result;
}

struct HostImage {
  schema::ImageT image;
  PixelFormat format;
  std::vector<std::uint8_t> bytes;
  std::vector<std::int64_t> shape;
  std::vector<std::int64_t> strides;
  DLDataType dtype{};
  std::array<std::size_t, 3> offsets{};
  std::array<std::size_t, 3> pitch{};
  int channels{};
  int component_bytes{};
  int bits{};

  HostImage(PixelFormat f, int width, int height, int padding = 0) : format(f) {
    // Test-side layout arithmetic is independent of the planner under test.
    image.width = width;
    image.height = height;
    image.color_space = schema::ColorSpace_REC709;
    image.color_range = f.color_range;
    image.chroma_location = f.chroma_location;
    image.significant_bits = f.significant_bits;
    channels = f.layout == L::kRGB || f.layout == L::kBGR || f.layout == L::kYUV444 ? 3
               : f.layout == L::kRGBA || f.layout == L::kBGRA                       ? 4
                                                                                    : 1;
    component_bytes = f.element_type == T::kU8 ? 1 : f.element_type == T::kU16 ? 2 : 4;
    bits = f.significant_bits ? f.significant_bits : component_bytes * 8;
    if (f.layout == L::kP010 || f.layout == L::kRGBA1010102) {
      bits = 10;
    }
    dtype = {static_cast<std::uint8_t>(f.element_type == T::kF32 ? kDLFloat : kDLUInt),
             static_cast<std::uint8_t>(component_bytes * 8),
             1};
    switch (f.layout) {
      case L::kRGB:
        image.encoding = f.element_type == T::kU8    ? schema::ImageEncoding_RGB8
                         : f.element_type == T::kU16 ? schema::ImageEncoding_RGB16
                                                     : schema::ImageEncoding_RGB32F;
        break;
      case L::kBGR:
        image.encoding = f.element_type == T::kU8    ? schema::ImageEncoding_BGR8
                         : f.element_type == T::kU16 ? schema::ImageEncoding_BGR16
                                                     : schema::ImageEncoding_BGR32F;
        break;
      case L::kRGBA:
        image.encoding = f.element_type == T::kU8    ? schema::ImageEncoding_RGBA8
                         : f.element_type == T::kU16 ? schema::ImageEncoding_RGBA16
                                                     : schema::ImageEncoding_RGBA32F;
        break;
      case L::kBGRA:
        image.encoding = f.element_type == T::kU8    ? schema::ImageEncoding_BGRA8
                         : f.element_type == T::kU16 ? schema::ImageEncoding_BGRA16
                                                     : schema::ImageEncoding_BGRA32F;
        break;
      case L::kGRAY:
        image.encoding =
            f.element_type == T::kU8 ? schema::ImageEncoding_MONO8 : schema::ImageEncoding_MONO16;
        break;
      case L::kYUV444:
        image.encoding = schema::ImageEncoding_YUV32F;
        break;
      case L::kNV12:
        image.encoding = schema::ImageEncoding_NV12;
        break;
      case L::kI420:
        image.encoding = schema::ImageEncoding_I420;
        break;
      case L::kP010:
        image.encoding = schema::ImageEncoding_P010;
        break;
      case L::kYUYV:
        image.encoding = schema::ImageEncoding_YUYV;
        break;
      case L::kUYVY:
        image.encoding = schema::ImageEncoding_UYVY;
        break;
      case L::kRGBA1010102:
        image.encoding = schema::ImageEncoding_RGBA1010102;
        break;
    }
    const bool planar = f.layout == L::kNV12 || f.layout == L::kI420 || f.layout == L::kP010;
    const bool packed422 = f.layout == L::kYUYV || f.layout == L::kUYVY;
    pitch[0] = (packed422 ? 4 * ((width + 1) / 2) : width * channels * component_bytes) + padding;
    std::size_t size = pitch[0] * height;
    if (planar) {
      offsets[1] = size + padding;
      pitch[1] = ((width + 1) / 2) * (f.layout == L::kI420 ? 1 : 2) * component_bytes + padding;
      image.plane_layouts.emplace_back(0, pitch[0], size);
      const auto chroma_size = pitch[1] * ((height + 1) / 2);
      image.plane_layouts.emplace_back(offsets[1], pitch[1], chroma_size);
      size = offsets[1] + chroma_size;
      if (f.layout == L::kI420) {
        offsets[2] = size + padding;
        pitch[2] = pitch[1];
        image.plane_layouts.emplace_back(offsets[2], pitch[2], chroma_size);
        size = offsets[2] + chroma_size;
      }
      shape = {static_cast<std::int64_t>(size / component_bytes)};
      strides = {1};
    } else {
      shape = {height, static_cast<std::int64_t>((pitch[0] - padding) / component_bytes)};
      strides = {static_cast<std::int64_t>(pitch[0] / component_bytes), 1};
    }
    bytes.resize(size, 0xA5);
  }

  void attach(void* device) {
    auto context = std::make_shared<DLManagedTensorContext>();
    context->dl_shape = shape;
    context->dl_strides = strides;
    context->tensor.dl_tensor = {.data = device,
                                 .device = {kDLCUDA, 0},
                                 .ndim = static_cast<int>(shape.size()),
                                 .dtype = dtype,
                                 .shape = context->dl_shape.data(),
                                 .strides = context->dl_strides.data(),
                                 .byte_offset = 0};
    image.data = std::make_shared<Tensor>(context);
  }
};

class DeviceBuffer {
 public:
  explicit DeviceBuffer(std::size_t size) { EXPECT_EQ(cudaMalloc(&pointer_, size), cudaSuccess); }
  ~DeviceBuffer() {
    if (pointer_) {
      cudaFree(pointer_);
    }
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  void* get() const { return pointer_; }

 private:
  void* pointer_{};
};

class ConversionTest : public ::testing::Test {
 protected:
  void SetUp() override {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
      GTEST_SKIP();
    }
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
  }
  void TearDown() override {
    if (stream) {
      cudaStreamDestroy(stream);
    }
  }
  cudaStream_t stream{};
};

inline std::vector<std::uint8_t> convert(HostImage& input, PixelFormat output, cudaStream_t stream,
                                         float alpha = 1.F,
                                         const ColorSpaceConverterOpParams* color = nullptr,
                                         const detail::DeclaredInput& declared = {}) {
  DeviceBuffer src(input.bytes.size());
  input.attach(src.get());
  EXPECT_EQ(cudaMemcpyAsync(
                src.get(), input.bytes.data(), input.bytes.size(), cudaMemcpyHostToDevice, stream),
            cudaSuccess);
  auto plan = color ? detail::make_color_plan(input.image, *color)
                    : detail::make_pixel_plan(input.image, output, alpha, declared);
  EXPECT_TRUE(plan) << (plan ? "" : plan.error().message);
  if (!plan) {
    return {};
  }
  DeviceBuffer dst(plan->bytes);
  detail::ConversionExecutor executor;
  auto submitted = executor.submit(*plan, dst.get(), stream);
  EXPECT_TRUE(submitted) << (submitted ? "" : submitted.error().message);
  std::vector<std::uint8_t> bytes(plan->bytes);
  EXPECT_EQ(cudaMemcpyAsync(bytes.data(), dst.get(), bytes.size(), cudaMemcpyDeviceToHost, stream),
            cudaSuccess);
  EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  return bytes;
}

}  // namespace holoscan::vision::test
