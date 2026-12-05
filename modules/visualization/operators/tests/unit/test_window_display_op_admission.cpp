// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// WindowDisplayOp through its production compute() path in a real window: schema::ImageT samples
// wrapping CUDA tensors are bound to the input with the private synthetic fixture. The oracles are
// the image presenter's texture cache (one entry per distinct encoding and size, never shrinking,
// never reallocated for a combination already seen), its last rejection reason, and the swapchain
// extent. Needs a CUDA device and a window system; skips otherwise.

#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <cuda_runtime_api.h>

#include <gtest/gtest.h>

#include <holoscan/core/errors.hpp>
#include <holoscan/memory/block_memory_pool.hpp>
#include <holoscan/memory/tensor_storage.hpp>
#include <holoscan/memory/unbounded_allocator.hpp>
#include <holoscan/visualization/window_display_op.hpp>
#include <holoviz/holoviz.hpp>

#include "holoviz_test_skip.hpp"
#include "operator_test_fixture.hpp"
#include "vulkan/vk_swapchain_fault_injection.hpp"
#include "window_display_op/window_display_op_impl.hpp"

namespace holoscan::visualization {
namespace {

using image_presenter::FrameRejectReason;

constexpr DLDataType kU8{kDLUInt, 8U, 1U};
constexpr DLDataType kU16{kDLUInt, 16U, 1U};

class WindowDisplayOpAdmission : public ::testing::Test {
 protected:
  /// Most tests exercise the swapchain's self-healing recreation, which only a resizable window's
  /// surface opts into; WindowDisplayOpFixedSize overrides this with the default, fixed-size op.
  [[nodiscard]] virtual std::unique_ptr<WindowDisplayOp> make_op() const {
    return std::make_unique<WindowDisplayOp>("Holoscan", 0U, 0U, /*resizable=*/true);
  }

  void SetUp() override {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) {
      HOLOVIZ_ENV_SKIP() << "no CUDA device";
    }
    op_ = make_op();
    fixture_ = std::make_unique<holoscan::test::SyntheticOperatorFixture<WindowDisplayOp>>(*op_);
    ASSERT_TRUE(fixture_->declare_ports().has_value());
    try {
      op_->start();
    } catch (const holoscan::RuntimeError& error) {
      GTEST_SKIP() << "[holoviz-skip] WindowDisplayOp::start() could not open a window: "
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

  WindowDisplayOp::Impl& impl() { return WindowDisplayOp::Impl::of(*op_); }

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

  /// An RGBA8 \p height x \p width image backed by \p pool, or nullopt when the pool has no
  /// free block.
  static std::optional<schema::ImageT> pooled_rgba(const std::shared_ptr<BlockMemoryPool>& pool,
                                                   std::int64_t height, std::int64_t width) {
    const std::vector<std::int64_t> shape{height, width, 4};
    const std::shared_ptr<Allocator> allocator = pool;
    auto tensor = make_tensor(shape, kU8, std::nullopt, MemoryStorageType::kDevice, allocator);
    if (!tensor) {
      return std::nullopt;
    }
    schema::ImageT result;
    result.encoding = schema::ImageEncoding_RGBA8;
    result.height = static_cast<std::int32_t>(height);
    result.width = static_cast<std::int32_t>(width);
    result.data = std::make_shared<Tensor>(std::move(*tensor));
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

  std::unique_ptr<WindowDisplayOp> op_;
  std::unique_ptr<holoscan::test::SyntheticOperatorFixture<WindowDisplayOp>> fixture_;
  cudaStream_t stream_ = nullptr;
};

TEST_F(WindowDisplayOpAdmission, ShowsEveryEncodingAndCachesOneEntryPerEncodingAndSize) {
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

  // Every combination again: nothing new is allocated.
  for (const schema::ImageT& sample : samples) {
    show(sample);
  }
  EXPECT_EQ(impl().cache_size(), samples.size());

  // A new size of a known encoding is a new entry; returning to the old size reuses its entry.
  show(image(schema::ImageEncoding_RGBA8, kU8, 720, 1280, 4));
  EXPECT_EQ(impl().cache_size(), samples.size() + 1U);
  show(image(schema::ImageEncoding_RGBA8, kU8, 480, 640, 4));
  EXPECT_EQ(impl().cache_size(), samples.size() + 1U);
}

TEST_F(WindowDisplayOpAdmission, DropsFramesItCannotShowAndRecovers) {
  show(image(schema::ImageEncoding_BGR8, kU8, 64, 64, 3));
  EXPECT_EQ(impl().last_reject_reason(), FrameRejectReason::kUnsupportedEncoding);
  EXPECT_EQ(impl().cache_size(), 0U);

  schema::ImageT host = image(schema::ImageEncoding_RGBA8, kU8, 64, 64, 4);
  static const auto allocator = std::make_shared<UnboundedAllocator>();
  host.data = std::make_shared<Tensor>(*make_tensor(std::vector<std::int64_t>{64, 64, 4},
                                                    kU8,
                                                    std::nullopt,
                                                    MemoryStorageType::kHost,
                                                    allocator));
  show(host);
  EXPECT_EQ(impl().last_reject_reason(), FrameRejectReason::kUnsupportedMemory);
  EXPECT_EQ(impl().cache_size(), 0U);

  show(image(schema::ImageEncoding_RGBA8, kU8, 64, 64, 4));
  EXPECT_EQ(impl().last_reject_reason(), FrameRejectReason::kAccepted);
  EXPECT_EQ(impl().cache_size(), 1U);
}

TEST_F(WindowDisplayOpAdmission, ZeroSizeSelectsTheDefaultWindowSize) {
  // The fixture's operator has width and height 0. The swapchain matches the
  // window's framebuffer, which equals the window size without HiDPI scaling.
  const holoviz::Extent2D extent = impl().extent();
  EXPECT_EQ(extent.width % WindowDisplayOp::kDefaultWidth, 0U) << extent.width;
  EXPECT_EQ(extent.height % WindowDisplayOp::kDefaultHeight, 0U) << extent.height;
  EXPECT_EQ(extent.width / WindowDisplayOp::kDefaultWidth,
            extent.height / WindowDisplayOp::kDefaultHeight);
}

// The presenter orders an input's deallocation on the Runtime's activation stream, not on its own
// upload stream, which stop() destroys. An alias of a shown input released only after a restart
// must still retire, and a producer with a single block must be able to deliver its next frame.
TEST_F(WindowDisplayOpAdmission, AnInputReleasedAfterARestartReturnsItsBlockToThePool) {
  constexpr std::int64_t kHeight = 64;
  constexpr std::int64_t kWidth = 64;
  auto pool = std::make_shared<BlockMemoryPool>(BlockMemoryPool::Config{
      .storage_type = MemoryStorageType::kDevice,
      .block_size = static_cast<std::uint64_t>(kHeight * kWidth * 4),
      .num_blocks = 1,
      .device_id = impl().cuda_device(),
  });
  ASSERT_TRUE(pool->initialize_pool().has_value());

  {
    auto sample = pooled_rgba(pool, kHeight, kWidth);
    ASSERT_TRUE(sample.has_value());
    Tensor alias = *sample->data;
    // Only a presented frame proves upload ran and registered the deallocation stream.
    ASSERT_TRUE(show_until_presented(*sample)) << "the pooled sample was never presented";
    EXPECT_EQ(impl().last_reject_reason(), FrameRejectReason::kAccepted);

    op_->stop();
    op_->start();
    // Rebinding drops the fixture's copy; the alias and the sample are the last holders.
    show(image(schema::ImageEncoding_RGBA8, kU8, kHeight, kWidth, 4));
    sample.reset();
  }  // the alias releases the block here, after the presenter that uploaded it was stopped

  ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
  auto next = pooled_rgba(pool, kHeight, kWidth);
  ASSERT_TRUE(next.has_value()) << "the released input's block never returned to the pool";
  show(*next);
  EXPECT_EQ(impl().last_reject_reason(), FrameRejectReason::kAccepted);
  const BlockMemoryPool::Stats stats = pool->stats();
  EXPECT_EQ(stats.capacity, 1U);
  EXPECT_EQ(stats.used, 1U);
}

// present() can report that its self-healing recreation changed the swapchain's image count. The
// frame is dropped, not the run, and the per-image state is rebuilt before the next image index
// can reach it: every image of the new count is then shown.
TEST_F(WindowDisplayOpAdmission, AnImageCountChangeReportedByPresentIsAdopted) {
  ASSERT_TRUE(show_until_presented());
  const std::uint32_t before = presenter().image_count();

  fault_injection().override_next_present_result = holoviz::vulkan::kVkErrorOutOfDate;
  fault_injection().bump_next_recreate_image_count = 1;
  // show() requires success: before the fix the changed count failed the activation.
  for (int i = 0; i < 10 && fault_injection().override_next_present_result != 0; ++i) {
    show(image(schema::ImageEncoding_RGBA8, kU8, 64, 64, 4));
  }
  ASSERT_EQ(fault_injection().override_next_present_result, 0) << "no frame reached present()";

  auto swapchain_count = presenter().swapchain().image_count();
  ASSERT_TRUE(swapchain_count.has_value());
  EXPECT_EQ(presenter().image_count(), *swapchain_count)
      << "the per-image state does not match the recreated swapchain";
  if (*swapchain_count == before) {
    GTEST_SKIP() << "the recreation kept the image count on this driver";
  }
  for (std::uint32_t i = 0; i < 2U * *swapchain_count; ++i) {
    ASSERT_TRUE(show_until_presented());
  }
}

// A recovery whose drain timed out after present() consumed the frame drops that frame; the next
// acquire retries the recovery and the run continues.
TEST_F(WindowDisplayOpAdmission, ARecoveryTimeoutAfterAConsumedPresentDropsTheFrame) {
  ASSERT_TRUE(show_until_presented());
  fault_injection().override_next_present_result = holoviz::vulkan::kVkErrorOutOfDate;
  fault_injection().backpressure_next_auto_resize = 1;
  for (int i = 0; i < 10 && fault_injection().override_next_present_result != 0; ++i) {
    show(image(schema::ImageEncoding_RGBA8, kU8, 64, 64, 4));
  }
  ASSERT_EQ(fault_injection().override_next_present_result, 0) << "no frame reached present()";
  EXPECT_EQ(fault_injection().backpressure_next_auto_resize, 0U);
  EXPECT_TRUE(show_until_presented());
}

// On a surface that reports no size of its own (Wayland), HoloViz cannot recreate an out-of-date
// swapchain by itself, and the driver keeps reporting it out of date: the presenter must resize
// it to the window's framebuffer extent, or every later frame is dropped. A minimized window
// (zero extent) drops frames without touching the swapchain, and presentation resumes once the
// window has an extent again. X11 surfaces pin the swapchain to the window's real size, so the
// explicit extent is the window's own.
TEST_F(WindowDisplayOpAdmission, AnUnsizedSurfaceRecoversThroughTheFramebufferExtent) {
  ASSERT_TRUE(show_until_presented());
  const holoviz::Extent2D extent = presenter().extent();
  fault_injection().force_unknown_surface_extent = true;

  // Out of date at acquire: the automatic recovery fails, so only an explicit resize helps.
  auto generation = presenter().swapchain().generation();
  ASSERT_TRUE(generation.has_value());
  fault_injection().skip_next_acquire_with_result = holoviz::vulkan::kVkErrorOutOfDate;
  show(image(schema::ImageEncoding_RGBA8, kU8, 64, 64, 4));
  ASSERT_EQ(fault_injection().skip_next_acquire_with_result, 0) << "no frame reached acquire()";
  EXPECT_NE(presenter().swapchain().generation().value_or(0), *generation)
      << "the out-of-date swapchain was not recreated";
  EXPECT_TRUE(show_until_presented()) << "presentation did not resume after an explicit resize";
  EXPECT_EQ(presenter().extent().width, extent.width);
  EXPECT_EQ(presenter().extent().height, extent.height);

  // Minimized: frames are dropped before the swapchain is touched, so the pending out-of-date
  // acquire stays pending.
  generation = presenter().swapchain().generation();
  ASSERT_TRUE(generation.has_value());
  impl().window().override_framebuffer_extent_for_test(holoviz::Extent2D{0U, 0U});
  fault_injection().skip_next_acquire_with_result = holoviz::vulkan::kVkErrorOutOfDate;
  const std::uint64_t presented = presenter().frames_presented();
  for (int i = 0; i < 5; ++i) {
    show(image(schema::ImageEncoding_RGBA8, kU8, 64, 64, 4));
  }
  EXPECT_EQ(presenter().frames_presented(), presented);
  EXPECT_EQ(presenter().swapchain().generation().value_or(0), *generation);
  EXPECT_NE(fault_injection().skip_next_acquire_with_result, 0)
      << "a minimized frame reached acquire()";

  // Restored: the pending out-of-date acquire fires, the explicit resize recovers again, and
  // presentation resumes.
  impl().window().override_framebuffer_extent_for_test(std::nullopt);
  show(image(schema::ImageEncoding_RGBA8, kU8, 64, 64, 4));
  EXPECT_EQ(fault_injection().skip_next_acquire_with_result, 0);
  EXPECT_NE(presenter().swapchain().generation().value_or(0), *generation);
  EXPECT_TRUE(show_until_presented()) << "presentation did not resume after the restore";
  fault_injection().force_unknown_surface_extent = false;
}

TEST_F(WindowDisplayOpAdmission, StopClosesTheWindowAndStartReopensIt) {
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

// A swapchain whose queued presents never retire must not outlive its parents. stop() keeps the
// swapchain, its surface, its device, and the window for the process lifetime instead of
// destroying the parents under it. A repeated stop() has nothing left to release, and a restart
// opens a new window with all new presentation objects.
TEST_F(WindowDisplayOpAdmission, AStopWhosePresentsNeverRetireKeepsTheSwapchainParents) {
  ASSERT_TRUE(show_until_presented());
  const std::size_t retained_before = image_presenter::retained_for_process_lifetime_count();

  fault_injection().backpressure_present_fence_waits = true;
  op_->stop();
  // The swapchain, surface, and device are retained as one group, and the window separately.
  EXPECT_EQ(image_presenter::retained_for_process_lifetime_count(), retained_before + 2U);
  EXPECT_FALSE(presenter().swapchain()) << "the presenter still holds the unretired swapchain";
  EXPECT_FALSE(presenter().device()) << "the presenter still holds the swapchain's device";
  EXPECT_FALSE(impl().window().window()) << "the window was neither destroyed nor retained";
  EXPECT_EQ(impl().cache_size(), 0U);
  EXPECT_EQ(impl().extent().width, 0U);

  op_->stop();
  EXPECT_EQ(image_presenter::retained_for_process_lifetime_count(), retained_before + 2U)
      << "a repeated stop() retained something again";

  op_->start();
  EXPECT_TRUE(show_until_presented()) << "a restart with new objects did not present";
  // The injection belonged to the retained swapchain; the new one retires normally.
  op_->stop();
  EXPECT_EQ(image_presenter::retained_for_process_lifetime_count(), retained_before + 2U)
      << "the new swapchain did not retire";
}

// The default WindowDisplayOp opens a window the user cannot resize. Its surface does not opt
// into the swapchain's self-healing recreation, so an out-of-date swapchain reaches the presenter
// as kOutOfDate from acquire(). The presenter must still recover it through the window's
// framebuffer extent, at the window's own size, and keep presenting.
class WindowDisplayOpFixedSize : public WindowDisplayOpAdmission {
 protected:
  [[nodiscard]] std::unique_ptr<WindowDisplayOp> make_op() const override {
    return std::make_unique<WindowDisplayOp>();
  }
};

TEST_F(WindowDisplayOpFixedSize, OpensAtTheDefaultSizeAndShowsFrames) {
  ASSERT_FALSE(op_->resizable());
  ASSERT_TRUE(show_until_presented());
  const holoviz::Extent2D extent = impl().extent();
  EXPECT_EQ(extent.width % WindowDisplayOp::kDefaultWidth, 0U) << extent.width;
  EXPECT_EQ(extent.height % WindowDisplayOp::kDefaultHeight, 0U) << extent.height;
}

TEST_F(WindowDisplayOpFixedSize, AnOutOfDateSwapchainRecoversThroughTheFramebufferExtent) {
  ASSERT_TRUE(show_until_presented());
  const holoviz::Extent2D extent = presenter().extent();
  auto generation = presenter().swapchain().generation();
  ASSERT_TRUE(generation.has_value());

  fault_injection().skip_next_acquire_with_result = holoviz::vulkan::kVkErrorOutOfDate;
  show(image(schema::ImageEncoding_RGBA8, kU8, 64, 64, 4));
  ASSERT_EQ(fault_injection().skip_next_acquire_with_result, 0) << "no frame reached acquire()";
  EXPECT_NE(presenter().swapchain().generation().value_or(0), *generation)
      << "the out-of-date swapchain was not recreated";
  EXPECT_TRUE(show_until_presented()) << "presentation did not resume after the recovery";
  EXPECT_EQ(presenter().extent().width, extent.width);
  EXPECT_EQ(presenter().extent().height, extent.height);
}

}  // namespace
}  // namespace holoscan::visualization
