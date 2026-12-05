// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// CompositorOp's blend kernel against the host reference: random layers over the layer counts,
// widths, pitches, and base offsets that select the 16-byte, 4-byte, and byte paths, the alpha
// extremes, and the launch-argument checks. Needs a CUDA device (skips otherwise), no window or
// Vulkan.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <cuda_runtime_api.h>

#include <gtest/gtest.h>

#include "compositor_op/composite_kernel.hpp"
#include "compositor_reference.hpp"

namespace holoscan::visualization::compositor::detail {
namespace {

using test_util::composite_reference;
using test_util::Rgba8;
using test_util::rgba_near;

[[nodiscard]] bool has_cuda_device() {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

/// Pitched device image owning its allocation, starting \p offset bytes into it.
class DeviceImage {
 public:
  DeviceImage(std::int32_t width, std::int32_t height, std::int64_t pitch, std::int64_t offset = 0)
      : width_(width), height_(height), pitch_(pitch), offset_(offset) {
    EXPECT_EQ(cudaMalloc(&allocation_, static_cast<std::size_t>(pitch * height + offset)),
              cudaSuccess);
  }
  DeviceImage(const DeviceImage&) = delete;
  DeviceImage& operator=(const DeviceImage&) = delete;
  ~DeviceImage() { cudaFree(allocation_); }

  void upload(const std::vector<Rgba8>& pixels) const {
    ASSERT_EQ(cudaMemcpy2D(data(),
                           pitch_,
                           pixels.data(),
                           static_cast<std::size_t>(width_) * 4U,
                           static_cast<std::size_t>(width_) * 4U,
                           height_,
                           cudaMemcpyHostToDevice),
              cudaSuccess);
  }

  [[nodiscard]] std::vector<Rgba8> download() const {
    std::vector<Rgba8> pixels(static_cast<std::size_t>(width_) * height_);
    EXPECT_EQ(cudaMemcpy2D(pixels.data(),
                           static_cast<std::size_t>(width_) * 4U,
                           data(),
                           pitch_,
                           static_cast<std::size_t>(width_) * 4U,
                           height_,
                           cudaMemcpyDeviceToHost),
              cudaSuccess);
    return pixels;
  }

  [[nodiscard]] std::uint8_t* data() const {
    return static_cast<std::uint8_t*>(allocation_) + offset_;
  }
  [[nodiscard]] std::int64_t pitch() const { return pitch_; }

 private:
  std::int32_t width_;
  std::int32_t height_;
  std::int64_t pitch_;
  std::int64_t offset_;
  void* allocation_ = nullptr;
};

/// Random pixels whose alpha is biased toward the 0 and 255 extremes the blend special-cases.
[[nodiscard]] std::vector<Rgba8> random_layer(std::mt19937& rng, std::size_t pixel_count) {
  std::uniform_int_distribution<int> byte(0, 255);
  std::uniform_int_distribution<int> alpha_kind(0, 3);
  std::vector<Rgba8> pixels(pixel_count);
  for (Rgba8& pixel : pixels) {
    pixel = {static_cast<std::uint8_t>(byte(rng)),
             static_cast<std::uint8_t>(byte(rng)),
             static_cast<std::uint8_t>(byte(rng)),
             0};
    const int kind = alpha_kind(rng);
    pixel[3] = kind == 0 ? 0U : kind == 1 ? 255U : static_cast<std::uint8_t>(byte(rng));
  }
  return pixels;
}

struct Case {
  std::int32_t layers;
  std::int32_t width;
  std::int32_t height;
  std::int64_t pitch_padding;  ///< bytes added to every input row
  std::int64_t base_offset;    ///< bytes between each input allocation and its first pixel
};

[[nodiscard]] std::string case_name(const ::testing::TestParamInfo<Case>& info) {
  return "n" + std::to_string(info.param.layers) + "_w" + std::to_string(info.param.width) + "_h" +
         std::to_string(info.param.height) + "_pad" + std::to_string(info.param.pitch_padding) +
         "_off" + std::to_string(info.param.base_offset);
}

class CompositeKernel : public ::testing::TestWithParam<Case> {};

TEST_P(CompositeKernel, MatchesTheStraightAlphaOverReference) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "[holoviz-skip] no CUDA device";
  }
  const Case& c = GetParam();
  const auto pixel_count = static_cast<std::size_t>(c.width) * c.height;
  std::mt19937 rng(static_cast<std::uint32_t>(c.layers * 7919 + c.width));

  std::vector<std::vector<Rgba8>> host_layers;
  std::vector<std::unique_ptr<DeviceImage>> device_layers;
  CompositeArgs args{};
  args.width = c.width;
  args.height = c.height;
  args.layer_count = c.layers;
  for (std::int32_t layer = 0; layer < c.layers; ++layer) {
    host_layers.push_back(random_layer(rng, pixel_count));
    device_layers.push_back(
        std::make_unique<DeviceImage>(c.width,
                                      c.height,
                                      static_cast<std::int64_t>(c.width) * 4 + c.pitch_padding,
                                      c.base_offset));
    device_layers.back()->upload(host_layers.back());
    args.layers[layer] = device_layers.back()->data();
    args.layer_pitches[layer] = device_layers.back()->pitch();
  }
  const DeviceImage output(c.width, c.height, static_cast<std::int64_t>(c.width) * 4);
  args.output = output.data();
  args.output_pitch = output.pitch();

  ASSERT_EQ(launch_composite(args, nullptr), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  const std::vector<Rgba8> got = output.download();

  std::size_t mismatches = 0;
  std::vector<Rgba8> stack(static_cast<std::size_t>(c.layers));
  for (std::size_t pixel = 0; pixel < pixel_count; ++pixel) {
    for (std::int32_t layer = 0; layer < c.layers; ++layer) {
      stack[layer] = host_layers[layer][pixel];
    }
    const Rgba8 want = composite_reference(stack);
    if (!rgba_near(got[pixel], want) && mismatches++ < 5) {
      ADD_FAILURE() << "pixel " << pixel << " got (" << +got[pixel][0] << ", " << +got[pixel][1]
                    << ", " << +got[pixel][2] << ", " << +got[pixel][3] << ") want (" << +want[0]
                    << ", " << +want[1] << ", " << +want[2] << ", " << +want[3] << ")";
    }
  }
  EXPECT_EQ(mismatches, 0U);
}

// Widths divisible by four with 16-byte pitches and bases take the 16-byte path; odd widths and
// 4-byte padding take the 4-byte path; pitches or bases that are not word-aligned take the byte
// path, which must still match the reference and complete without a misaligned-access fault.
INSTANTIATE_TEST_SUITE_P(Layouts, CompositeKernel,
                         ::testing::Values(Case{1, 64, 32, 0, 0}, Case{2, 64, 32, 0, 0},
                                           Case{3, 64, 32, 64, 0}, Case{8, 128, 17, 0, 0},
                                           Case{32, 64, 8, 0, 0}, Case{2, 67, 13, 0, 0},
                                           Case{3, 64, 16, 4, 0}, Case{32, 33, 9, 12, 0},
                                           Case{3, 64, 16, 1, 0}, Case{2, 67, 13, 3, 0},
                                           Case{3, 64, 16, 0, 1}, Case{8, 33, 9, 2, 2},
                                           Case{32, 64, 8, 5, 3}),
                         case_name);

TEST(CompositeKernelArguments, EmptyImagesLaunchNothing) {
  CompositeArgs args{};
  args.layer_count = 2;
  EXPECT_EQ(launch_composite(args, nullptr), cudaSuccess);
}

TEST(CompositeKernelArguments, RejectsLayerCountsOutsideTheTable) {
  CompositeArgs args{};
  args.width = 4;
  args.height = 4;
  args.layer_count = 0;
  EXPECT_EQ(launch_composite(args, nullptr), cudaErrorInvalidValue);
  args.layer_count = static_cast<std::int32_t>(kMaxCompositeLayers) + 1;
  EXPECT_EQ(launch_composite(args, nullptr), cudaErrorInvalidValue);
}

}  // namespace
}  // namespace holoscan::visualization::compositor::detail
