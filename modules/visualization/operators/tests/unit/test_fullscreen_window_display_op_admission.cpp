// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// FullscreenWindowDisplayOp: the pure mapping from its arguments to the HoloViz window description
// (runs anywhere), then its production compute() path in a real fullscreen window, with
// schema::ImageT samples bound to the input by the private synthetic fixture. The window tests
// need a CUDA device and a window system and skip otherwise. Under Xvfb the monitor has one video
// mode, so the window must cover exactly that mode.

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <cuda_runtime_api.h>

#include <gtest/gtest.h>

#include <holoscan/core/errors.hpp>
#include <holoscan/memory/tensor_storage.hpp>
#include <holoscan/memory/unbounded_allocator.hpp>
#include <holoscan/visualization/fullscreen_window_display_op.hpp>
#include <holoviz/holoviz.hpp>

#include "fullscreen_window_display_op/fullscreen_window_display_op_impl.hpp"
#include "holoviz_test_skip.hpp"
#include "operator_test_fixture.hpp"
#include "vulkan/vk_swapchain_fault_injection.hpp"

namespace holoscan::visualization {
namespace {

using image_presenter::FrameRejectReason;

constexpr DLDataType kU8{kDLUInt, 8U, 1U};
constexpr DLDataType kU16{kDLUInt, 16U, 1U};

// The arguments reach HoloViz as a fullscreen, ESC-closable window description; zeros keep the
// monitor's current video mode and the refresh rate becomes millihertz.
TEST(FullscreenWindowDisplayOpDesc, MapsTheArgumentsToAFullscreenWindow) {
  const auto defaults = fullscreen_window_desc(FullscreenWindowDisplayOp{});
  ASSERT_TRUE(defaults.has_value()) << defaults.error().message;
  EXPECT_TRUE(defaults->fullscreen);
  EXPECT_TRUE(defaults->close_on_escape);
  EXPECT_EQ(defaults->display_name, "");
  EXPECT_EQ(defaults->size.width, 0U);
  EXPECT_EQ(defaults->size.height, 0U);
  EXPECT_EQ(defaults->refresh_rate_mhz, 0U);

  const auto requested =
      fullscreen_window_desc(FullscreenWindowDisplayOp{"DP-2", 1920U, 1080U, 144U});
  ASSERT_TRUE(requested.has_value()) << requested.error().message;
  EXPECT_EQ(requested->display_name, "DP-2");
  EXPECT_EQ(requested->size.width, 1920U);
  EXPECT_EQ(requested->size.height, 1080U);
  EXPECT_EQ(requested->refresh_rate_mhz, 144000U);

  // Only the refresh rate: the current resolution at the closest rate.
  const auto rate_only = fullscreen_window_desc(FullscreenWindowDisplayOp{"", 0U, 0U, 60U});
  ASSERT_TRUE(rate_only.has_value()) << rate_only.error().message;
  EXPECT_EQ(rate_only->size.width, 0U);
  EXPECT_EQ(rate_only->refresh_rate_mhz, 60000U);

  // An absurd rate saturates instead of wrapping to a small one.
  const auto huge = fullscreen_window_desc(FullscreenWindowDisplayOp{"", 0U, 0U, 0xFFFFFFFFU});
  ASSERT_TRUE(huge.has_value()) << huge.error().message;
  EXPECT_GT(huge->refresh_rate_mhz, 4'000'000'000U);
}

TEST(FullscreenWindowDisplayOpDesc, RejectsAHalfSpecifiedResolution) {
  const auto width_only = fullscreen_window_desc(FullscreenWindowDisplayOp{"", 1920U, 0U});
  ASSERT_FALSE(width_only.has_value());
  EXPECT_EQ(width_only.error().code, holoscan::ErrorCode::kInvalidArgument);

  const auto height_only = fullscreen_window_desc(FullscreenWindowDisplayOp{"", 0U, 1080U});
  ASSERT_FALSE(height_only.has_value());
  EXPECT_EQ(height_only.error().code, holoscan::ErrorCode::kInvalidArgument);
}

class FullscreenWindowDisplayOpAdmission : public ::testing::Test {
 protected:
  /// The default operator: the primary monitor in its current video mode.
  [[nodiscard]] static std::unique_ptr<FullscreenWindowDisplayOp> make_op() {
    return std::make_unique<FullscreenWindowDisplayOp>();
  }

  void SetUp() override {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) {
      HOLOVIZ_ENV_SKIP() << "no CUDA device";
    }
    op_ = make_op();
    fixture_ =
        std::make_unique<holoscan::test::SyntheticOperatorFixture<FullscreenWindowDisplayOp>>(*op_);
    ASSERT_TRUE(fixture_->declare_ports().has_value());
    try {
      op_->start();
    } catch (const holoscan::RuntimeError& error) {
      GTEST_SKIP() << "[holoviz-skip] FullscreenWindowDisplayOp::start() could not open a "
                      "fullscreen window: "
                   << error.what();
    }
    // Tensors and the activation stream must live on the GPU presenting to the window.
    ASSERT_EQ(cudaSetDevice(impl().cuda_device()), cudaSuccess);
    ASSERT_EQ(cudaStreamCreate(&stream_), cudaSuccess);
  }

  void TearDown() override {
    if (op_) {
      op_->stop();
    }
    fixture_.reset();
    op_.reset();
    if (stream_ != nullptr) {
      (void)cudaStreamDestroy(stream_);
    }
  }

  FullscreenWindowDisplayOp::Impl& impl() { return FullscreenWindowDisplayOp::Impl::of(*op_); }

  static Tensor device_tensor(DLDataType dtype, const std::vector<std::int64_t>& shape) {
    static const auto allocator = std::make_shared<UnboundedAllocator>();
    auto tensor = make_tensor(shape, dtype, std::nullopt, MemoryStorageType::kDevice, allocator);
    if (!tensor) {
      ADD_FAILURE() << "make_tensor failed: " << tensor.error().message;
      return Tensor{};
    }
    // Mid-gray so a frame on screen is visibly something during a manual run.
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
    (void)cudaMemset(
        const_cast<void*>(tensor->data()), 0x80, static_cast<size_t>(tensor->nbytes()));
    return std::move(*tensor);
  }

  static schema::ImageT image(schema::ImageEncoding encoding, DLDataType dtype, std::int64_t height,
                              std::int64_t width, std::int64_t channels) {
    schema::ImageT result;
    result.encoding = encoding;
    result.height = static_cast<std::int32_t>(height);
    result.width = static_cast<std::int32_t>(width);
    result.data =
        std::make_shared<Tensor>(channels == 0 ? device_tensor(dtype, {height, width})
                                               : device_tensor(dtype, {height, width, channels}));
    return result;
  }

  static schema::ImageT nv12(std::int64_t height, std::int64_t width) {
    schema::ImageT result;
    result.encoding = schema::ImageEncoding_NV12;
    result.height = static_cast<std::int32_t>(height);
    result.width = static_cast<std::int32_t>(width);
    result.data = std::make_shared<Tensor>(device_tensor(kU8, {height * 3 / 2, width}));
    const auto luma = static_cast<std::uint64_t>(height * width);
    result.plane_layouts = {
        schema::ImagePlaneLayout{0U, static_cast<std::uint32_t>(width), luma},
        schema::ImagePlaneLayout{luma, static_cast<std::uint32_t>(width), luma / 2}};
    return result;
  }

  image_presenter::ImagePresenter& presenter() { return impl().window().presenter(); }

  holoviz::vulkan::SwapchainFaultInjection& fault_injection() {
    return holoviz::vulkan::swapchain_fault_injection(presenter().swapchain());
  }

  /// Show \p sample until it is presented; false if it was not within \p attempts.
  bool show_until_presented(const schema::ImageT& sample, int attempts = 10) {
    const std::uint64_t before = presenter().frames_presented();
    for (int i = 0; i < attempts && presenter().frames_presented() == before; ++i) {
      show(sample);
    }
    return presenter().frames_presented() > before;
  }

  /// Show frames until one is presented; false if none was within \p attempts.
  bool show_until_presented(int attempts = 10) {
    return show_until_presented(image(schema::ImageEncoding_RGBA8, kU8, 64, 64, 4), attempts);
  }

  /// Run compute() once on \p sample and require success (dropped frames are successes too).
  void show(const schema::ImageT& sample) {
    ASSERT_TRUE(fixture_->bind_value(op_->input, sample).has_value());
    auto result =
        fixture_->invoke_once(holoscan::detail::SyntheticActivationOptions{.cuda_stream = stream_});
    ASSERT_TRUE(result.has_value()) << result.error().message;
  }

  std::unique_ptr<FullscreenWindowDisplayOp> op_;
  std::unique_ptr<holoscan::test::SyntheticOperatorFixture<FullscreenWindowDisplayOp>> fixture_;
  cudaStream_t stream_ = nullptr;
};

TEST_F(FullscreenWindowDisplayOpAdmission, ShowsEveryEncodingAndCachesOneEntryPerEncodingAndSize) {
  const std::vector<schema::ImageT> samples{
      image(schema::ImageEncoding_MONO8, kU8, 480, 640, 0),
      image(schema::ImageEncoding_MONO16, kU16, 480, 640, 1),
      image(schema::ImageEncoding_RGB8, kU8, 480, 640, 3),
      image(schema::ImageEncoding_RGBA8, kU8, 480, 640, 4),
      image(schema::ImageEncoding_BGRA8, kU8, 480, 640, 4),
      image(schema::ImageEncoding_RGBA16, kU16, 480, 640, 4),
      image(schema::ImageEncoding_YUYV, kU8, 480, 640, 2),
      nv12(480, 640),
  };
  for (const schema::ImageT& sample : samples) {
    SCOPED_TRACE(schema::EnumNameImageEncoding(sample.encoding));
    show(sample);
    EXPECT_EQ(impl().last_reject_reason(), FrameRejectReason::kAccepted);
  }
  EXPECT_EQ(impl().cache_size(), samples.size());
  for (const schema::ImageT& sample : samples) {
    show(sample);
  }
  EXPECT_EQ(impl().cache_size(), samples.size());
  EXPECT_TRUE(show_until_presented());
}

TEST_F(FullscreenWindowDisplayOpAdmission, CoversTheMonitorInItsCurrentVideoMode) {
  ASSERT_TRUE(show_until_presented());
  // The window is created at the monitor's current mode; the swapchain matches its framebuffer.
  auto window_extent = impl().window().window().extent();
  ASSERT_TRUE(window_extent.has_value());
  EXPECT_GT(window_extent->width, 0U);
  EXPECT_GT(window_extent->height, 0U);
  EXPECT_EQ(impl().extent().width, window_extent->width);
  EXPECT_EQ(impl().extent().height, window_extent->height);
}

TEST_F(FullscreenWindowDisplayOpAdmission,
       AnOutOfDateSwapchainRecoversThroughTheFramebufferExtent) {
  ASSERT_TRUE(show_until_presented());
  const holoviz::Extent2D extent = presenter().extent();
  auto generation = presenter().swapchain().generation();
  ASSERT_TRUE(generation.has_value());

  // A fullscreen surface goes out of date when the video mode or focus changes.
  fault_injection().skip_next_acquire_with_result = holoviz::vulkan::kVkErrorOutOfDate;
  show(image(schema::ImageEncoding_RGBA8, kU8, 64, 64, 4));
  ASSERT_EQ(fault_injection().skip_next_acquire_with_result, 0) << "no frame reached acquire()";
  EXPECT_NE(presenter().swapchain().generation().value_or(0), *generation)
      << "the out-of-date swapchain was not recreated";
  EXPECT_TRUE(show_until_presented()) << "presentation did not resume after the recovery";
  EXPECT_EQ(presenter().extent().width, extent.width);
  EXPECT_EQ(presenter().extent().height, extent.height);
}

TEST_F(FullscreenWindowDisplayOpAdmission, StopClosesTheWindowAndStartReopensIt) {
  show(image(schema::ImageEncoding_RGBA8, kU8, 64, 64, 4));
  const holoviz::Extent2D extent = impl().extent();
  EXPECT_GT(extent.width, 0U);
  op_->stop();
  EXPECT_EQ(impl().cache_size(), 0U);
  EXPECT_EQ(impl().extent().width, 0U);
  op_->start();
  EXPECT_EQ(impl().extent().width, extent.width);
  EXPECT_EQ(impl().extent().height, extent.height);
  show(image(schema::ImageEncoding_RGBA8, kU8, 64, 64, 4));
  EXPECT_EQ(impl().cache_size(), 1U);
}

}  // namespace
}  // namespace holoscan::visualization
