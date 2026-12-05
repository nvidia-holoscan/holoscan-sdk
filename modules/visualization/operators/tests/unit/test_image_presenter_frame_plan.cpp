// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The image presenter's per-frame admission (plan_frame): every accepted encoding maps to the right
// textures, copies, and shader state, and every documented rejection names its reason. Needs a
// CUDA device for the device-resident tensors (skips otherwise); no display or Vulkan device.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <cuda_runtime_api.h>

#include <gtest/gtest.h>

#include <holoscan/memory/tensor_storage.hpp>
#include <holoscan/memory/unbounded_allocator.hpp>
#include <holoscan/sensor_io/sensor_schema_package.hpp>

#include "holoviz_test_skip.hpp"
#include "image_presenter/frame_plan.hpp"

namespace holoscan::visualization::image_presenter {
namespace {

namespace shader = detail::shader;

constexpr std::int64_t kHeight = 8;
constexpr std::int64_t kWidth = 16;
constexpr std::uint32_t kMaxExtent = 4096;

constexpr DLDataType kU8{kDLUInt, 8U, 1U};
constexpr DLDataType kU16{kDLUInt, 16U, 1U};

class ImagePresenterFramePlan : public ::testing::Test {
 protected:
  void SetUp() override {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) {
      HOLOVIZ_ENV_SKIP() << "no CUDA device";
    }
  }

  static Tensor make_tensor_of(MemoryStorageType storage, DLDataType dtype,
                               const std::vector<std::int64_t>& shape) {
    static const auto allocator = std::make_shared<UnboundedAllocator>();
    auto tensor = make_tensor(shape, dtype, std::nullopt, storage, allocator);
    if (!tensor) {
      ADD_FAILURE() << "make_tensor failed: " << tensor.error().message;
      return Tensor{};
    }
    return std::move(*tensor);
  }

  static schema::ImageT make_image(schema::ImageEncoding encoding, Tensor tensor,
                                   std::int32_t width = static_cast<std::int32_t>(kWidth),
                                   std::int32_t height = static_cast<std::int32_t>(kHeight)) {
    schema::ImageT image;
    image.encoding = encoding;
    image.width = width;
    image.height = height;
    image.data = std::make_shared<Tensor>(std::move(tensor));
    return image;
  }

  static schema::ImageT make_device_image(schema::ImageEncoding encoding, DLDataType dtype,
                                          const std::vector<std::int64_t>& shape) {
    return make_image(encoding, make_tensor_of(MemoryStorageType::kDevice, dtype, shape));
  }

  /// NV12 frame: Y plane at offset 0, interleaved UV right after it, both \p kWidth bytes/row.
  static schema::ImageT make_nv12_image() {
    schema::ImageT image =
        make_device_image(schema::ImageEncoding_NV12, kU8, {kHeight * 3 / 2, kWidth});
    const auto luma_bytes = static_cast<std::uint64_t>(kHeight * kWidth);
    const auto chroma_bytes = static_cast<std::uint64_t>((kHeight / 2 - 1) * kWidth + kWidth);
    image.plane_layouts = {
        schema::ImagePlaneLayout{0U, static_cast<std::uint32_t>(kWidth), luma_bytes},
        schema::ImagePlaneLayout{luma_bytes, static_cast<std::uint32_t>(kWidth), chroma_bytes}};
    return image;
  }

  static FramePlan expect_accepted(const schema::ImageT& image) {
    FramePlan plan;
    const auto rejection = plan_frame(image, current_device(), kMaxExtent, plan);
    EXPECT_FALSE(rejection.has_value()) << (rejection ? rejection->detail : std::string{});
    return plan;
  }

  static FrameRejectReason rejection_reason(const schema::ImageT& image,
                                            std::uint32_t max_extent = kMaxExtent) {
    FramePlan plan;
    const auto rejection = plan_frame(image, current_device(), max_extent, plan);
    return rejection ? rejection->reason : FrameRejectReason::kAccepted;
  }

  static int current_device() {
    int device = 0;
    (void)cudaGetDevice(&device);
    return device;
  }
};

struct EncodingCase {
  const char* name;
  schema::ImageEncoding encoding;
  DLDataType dtype;
  std::vector<std::int64_t> shape;
  holoviz::Format texture;
  std::uint32_t texture_width;
  std::uint32_t flags;
  bool expand_rgb;
};

TEST_F(ImagePresenterFramePlan, PlansEverySinglePlaneEncoding) {
  const auto w = static_cast<std::uint32_t>(kWidth);
  const std::vector<EncodingCase> cases{
      {"MONO8",
       schema::ImageEncoding_MONO8,
       kU8,
       {kHeight, kWidth},
       holoviz::Format::kR8Unorm,
       w,
       shader::kFlagGrayscaleReplicate,
       false},
      {"MONO16",
       schema::ImageEncoding_MONO16,
       kU16,
       {kHeight, kWidth, 1},
       holoviz::Format::kR16Unorm,
       w,
       shader::kFlagGrayscaleReplicate,
       false},
      {"MONO16 packed bytes",
       schema::ImageEncoding_MONO16,
       kU8,
       {kHeight, kWidth, 2},
       holoviz::Format::kR16Unorm,
       w,
       shader::kFlagGrayscaleReplicate,
       false},
      {"RGB8",
       schema::ImageEncoding_RGB8,
       kU8,
       {kHeight, kWidth, 3},
       holoviz::Format::kR8G8B8A8Unorm,
       w,
       0U,
       true},
      {"RGBA8",
       schema::ImageEncoding_RGBA8,
       kU8,
       {kHeight, kWidth, 4},
       holoviz::Format::kR8G8B8A8Unorm,
       w,
       0U,
       false},
      {"BGRA8",
       schema::ImageEncoding_BGRA8,
       kU8,
       {kHeight, kWidth, 4},
       holoviz::Format::kR8G8B8A8Unorm,
       w,
       shader::kFlagSwizzleBGRA,
       false},
      {"RGBA16",
       schema::ImageEncoding_RGBA16,
       kU16,
       {kHeight, kWidth, 4},
       holoviz::Format::kR16G16B16A16Unorm,
       w,
       0U,
       false},
      {"YUYV",
       schema::ImageEncoding_YUYV,
       kU8,
       {kHeight, kWidth, 2},
       holoviz::Format::kR8G8B8A8Unorm,
       w / 2,
       shader::kFlagYUYV422,
       false},
  };
  for (const EncodingCase& c : cases) {
    SCOPED_TRACE(c.name);
    const schema::ImageT image = make_device_image(c.encoding, c.dtype, c.shape);
    const FramePlan plan = expect_accepted(image);
    EXPECT_EQ(plan.key, (CacheKey{c.encoding, w, static_cast<std::uint32_t>(kHeight)}));
    EXPECT_EQ(plan.plane_count, 1U);
    EXPECT_EQ(plan.planes[0].format, c.texture);
    EXPECT_EQ(plan.planes[0].extent.width, c.texture_width);
    EXPECT_EQ(plan.planes[0].extent.height, static_cast<std::uint32_t>(kHeight));
    EXPECT_EQ(plan.planes[0].rows, static_cast<std::size_t>(kHeight));
    EXPECT_EQ(plan.planes[0].source,
              static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(image.data->data())));
    EXPECT_EQ(plan.push.flags, c.flags);
    EXPECT_EQ(plan.expand_rgb, c.expand_rgb);
    EXPECT_FLOAT_EQ(plan.push.frame_size[0], static_cast<float>(kWidth));
    EXPECT_FLOAT_EQ(plan.push.frame_size[1], static_cast<float>(kHeight));
  }
}

TEST_F(ImagePresenterFramePlan, PlansNV12AsLumaAndChromaPlanes) {
  const schema::ImageT image = make_nv12_image();
  const FramePlan plan = expect_accepted(image);
  const auto base = static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(image.data->data()));
  EXPECT_EQ(plan.plane_count, 2U);
  EXPECT_EQ(plan.push.flags, shader::kFlagNV12);
  EXPECT_EQ(plan.planes[0].format, holoviz::Format::kR8Unorm);
  EXPECT_EQ(plan.planes[0].extent.width, static_cast<std::uint32_t>(kWidth));
  EXPECT_EQ(plan.planes[0].source, base);
  EXPECT_EQ(plan.planes[1].format, holoviz::Format::kR8G8Unorm);
  EXPECT_EQ(plan.planes[1].extent.width, static_cast<std::uint32_t>(kWidth / 2));
  EXPECT_EQ(plan.planes[1].extent.height, static_cast<std::uint32_t>(kHeight / 2));
  EXPECT_EQ(plan.planes[1].source, base + static_cast<CUdeviceptr>(kHeight * kWidth));
  EXPECT_EQ(plan.planes[1].rows, static_cast<std::size_t>(kHeight / 2));
}

TEST_F(ImagePresenterFramePlan, ColorSpacePicksTheYUVMatrix) {
  const auto kr_term = [](schema::ColorSpace color_space) {
    schema::ImageT image = make_nv12_image();
    image.color_space = color_space;
    return expect_accepted(image).push.yuv_coefficients[0];  // 2 * (1 - Kr)
  };
  EXPECT_FLOAT_EQ(kr_term(schema::ColorSpace_REC601), 2.0F * (1.0F - 0.299F));
  EXPECT_FLOAT_EQ(kr_term(schema::ColorSpace_REC709), 2.0F * (1.0F - 0.2126F));
  EXPECT_FLOAT_EQ(kr_term(schema::ColorSpace_REC2020), 2.0F * (1.0F - 0.2627F));
  // Unlabelled (and any other SDR label) decodes as BT.709.
  EXPECT_FLOAT_EQ(kr_term(schema::ColorSpace_UNSPECIFIED), 2.0F * (1.0F - 0.2126F));
  EXPECT_FLOAT_EQ(kr_term(schema::ColorSpace_SRGB), 2.0F * (1.0F - 0.2126F));

  // Always limited range.
  const FramePlan plan = expect_accepted(make_nv12_image());
  EXPECT_FLOAT_EQ(plan.push.yuv_range[0], 16.0F / 255.0F);
  EXPECT_FLOAT_EQ(plan.push.yuv_range[1], 255.0F / 219.0F);
}

TEST_F(ImagePresenterFramePlan, KeysDistinguishEncodingAndSize) {
  const FramePlan rgba =
      expect_accepted(make_device_image(schema::ImageEncoding_RGBA8, kU8, {kHeight, kWidth, 4}));
  const FramePlan bgra =
      expect_accepted(make_device_image(schema::ImageEncoding_BGRA8, kU8, {kHeight, kWidth, 4}));
  const FramePlan taller = expect_accepted(
      make_image(schema::ImageEncoding_RGBA8,
                 make_tensor_of(MemoryStorageType::kDevice, kU8, {kHeight * 2, kWidth, 4}),
                 static_cast<std::int32_t>(kWidth),
                 static_cast<std::int32_t>(kHeight * 2)));
  const FramePlan same =
      expect_accepted(make_device_image(schema::ImageEncoding_RGBA8, kU8, {kHeight, kWidth, 4}));
  EXPECT_NE(rgba.key, bgra.key);
  EXPECT_NE(rgba.key, taller.key);
  EXPECT_EQ(rgba.key, same.key);
  const CacheKeyHash hash;
  EXPECT_NE(hash(rgba.key), hash(taller.key));
}

TEST_F(ImagePresenterFramePlan, RejectsFramesItCannotShow) {
  schema::ImageT no_data;
  no_data.encoding = schema::ImageEncoding_RGBA8;
  EXPECT_EQ(rejection_reason(no_data), FrameRejectReason::kNoData);

  EXPECT_EQ(
      rejection_reason(make_device_image(schema::ImageEncoding_BGR8, kU8, {kHeight, kWidth, 3})),
      FrameRejectReason::kUnsupportedEncoding);
  EXPECT_EQ(
      rejection_reason(make_device_image(schema::ImageEncoding_CUSTOM, kU8, {kHeight, kWidth, 4})),
      FrameRejectReason::kUnsupportedEncoding);

  schema::ImageT hdr = make_device_image(schema::ImageEncoding_RGBA8, kU8, {kHeight, kWidth, 4});
  hdr.color_space = schema::ColorSpace_REC2020_PQ;
  EXPECT_EQ(rejection_reason(hdr), FrameRejectReason::kColorSpaceIncompatible);

  // Host memory: pinned and pageable are both refused (no upload path).
  EXPECT_EQ(rejection_reason(
                make_image(schema::ImageEncoding_RGBA8,
                           make_tensor_of(MemoryStorageType::kHost, kU8, {kHeight, kWidth, 4}))),
            FrameRejectReason::kUnsupportedMemory);
  EXPECT_EQ(rejection_reason(
                make_image(schema::ImageEncoding_RGBA8,
                           make_tensor_of(MemoryStorageType::kSystem, kU8, {kHeight, kWidth, 4}))),
            FrameRejectReason::kUnsupportedMemory);

  // Geometry: channel count, declared size vs Tensor, odd YUYV width, device limit.
  EXPECT_EQ(
      rejection_reason(make_device_image(schema::ImageEncoding_RGBA8, kU8, {kHeight, kWidth, 3})),
      FrameRejectReason::kGeometryMismatch);
  EXPECT_EQ(rejection_reason(
                make_image(schema::ImageEncoding_RGBA8,
                           make_tensor_of(MemoryStorageType::kDevice, kU8, {kHeight, kWidth, 4}),
                           static_cast<std::int32_t>(kWidth),
                           static_cast<std::int32_t>(kHeight + 1))),
            FrameRejectReason::kGeometryMismatch);
  EXPECT_EQ(rejection_reason(make_image(
                schema::ImageEncoding_YUYV,
                make_tensor_of(MemoryStorageType::kDevice, kU8, {kHeight, kWidth - 1, 2}),
                static_cast<std::int32_t>(kWidth - 1))),
            FrameRejectReason::kGeometryMismatch);
  EXPECT_EQ(
      rejection_reason(make_device_image(schema::ImageEncoding_RGBA8, kU8, {kHeight, kWidth, 4}),
                       static_cast<std::uint32_t>(kWidth - 1)),
      FrameRejectReason::kGeometryMismatch);

  // NV12 without its plane records, or with a plane reaching past the Tensor.
  schema::ImageT no_planes = make_nv12_image();
  no_planes.plane_layouts.clear();
  EXPECT_EQ(rejection_reason(no_planes), FrameRejectReason::kPlaneLayoutsInvalid);
  schema::ImageT overflowing = make_nv12_image();
  overflowing.plane_layouts[1] =
      schema::ImagePlaneLayout{static_cast<std::uint64_t>(kHeight * kWidth + 1),
                               static_cast<std::uint32_t>(kWidth),
                               static_cast<std::uint64_t>(kHeight / 2 * kWidth)};
  EXPECT_EQ(rejection_reason(overflowing), FrameRejectReason::kPlaneLayoutsInvalid);
}

TEST_F(ImagePresenterFramePlan, RejectsATensorOnAnotherCUDADevice) {
  const schema::ImageT image =
      make_device_image(schema::ImageEncoding_RGBA8, kU8, {kHeight, kWidth, 4});
  FramePlan plan;
  const auto rejection = plan_frame(image, current_device() + 1, kMaxExtent, plan);
  ASSERT_TRUE(rejection.has_value());
  EXPECT_EQ(rejection->reason, FrameRejectReason::kUnsupportedMemory);
}

}  // namespace
}  // namespace holoscan::visualization::image_presenter
