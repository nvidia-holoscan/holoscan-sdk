// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// DirectDisplayOp through its production compute() path on a real exclusive display: schema::ImageT
// samples wrapping CUDA tensors are bound to the input with the private synthetic fixture. The
// oracles are DirectDisplayOp::Impl's texture cache (one entry per distinct encoding and size,
// never shrinking, never reallocated for a combination already seen) and its last rejection
// reason. Needs a CUDA device and a display no compositor owns; skips otherwise.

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
#include <holoscan/visualization/direct_display_op.hpp>
#include <holoviz/holoviz.hpp>

#include "direct_display_op/direct_display_op_impl.hpp"
#include "holoviz_test_skip.hpp"
#include "operator_test_fixture.hpp"

namespace holoscan::visualization {
namespace {

using image_presenter::FrameRejectReason;

constexpr DLDataType kU8{kDLUInt, 8U, 1U};
constexpr DLDataType kU16{kDLUInt, 16U, 1U};

/// True when some adapter reports a display no compositor owns, i.e. one start() can acquire.
bool free_display_available() {
  auto adapters = holoviz::enumerate_adapters();
  if (!adapters) {
    return false;
  }
  for (const holoviz::Adapter& adapter : *adapters) {
    auto displays = holoviz::enumerate_displays(adapter);
    if (!displays) {
      continue;
    }
    for (const holoviz::Display& display : *displays) {
      if (display.ownership == holoviz::DisplayOwnership::kAvailable) {
        return true;
      }
    }
  }
  return false;
}

// The requested mode reaches HoloViz unchanged, with zeros kept as "largest/fastest" and the
// refresh rate in millihertz. Pure: runs without a display.
TEST(DirectDisplayOpMode, MapsTheRequestedModeToTheSurfaceDesc) {
  const holoviz::DisplaySurfaceDesc defaults = display_surface_desc(DirectDisplayOp{});
  EXPECT_EQ(defaults.mode.resolution.width, 0U);
  EXPECT_EQ(defaults.mode.resolution.height, 0U);
  EXPECT_EQ(defaults.mode.refresh_rate_mhz, 0U);

  const holoviz::DisplaySurfaceDesc requested =
      display_surface_desc(DirectDisplayOp{"DP-2", 1920U, 1080U, 60U});
  EXPECT_EQ(requested.mode.resolution.width, 1920U);
  EXPECT_EQ(requested.mode.resolution.height, 1080U);
  EXPECT_EQ(requested.mode.refresh_rate_mhz, 60000U);

  // Only the refresh rate: the largest resolution at the closest rate.
  const holoviz::DisplaySurfaceDesc rate_only =
      display_surface_desc(DirectDisplayOp{"", 0U, 0U, 144U});
  EXPECT_EQ(rate_only.mode.resolution.width, 0U);
  EXPECT_EQ(rate_only.mode.refresh_rate_mhz, 144000U);

  // An absurd rate saturates instead of wrapping to a small one.
  const holoviz::DisplaySurfaceDesc huge =
      display_surface_desc(DirectDisplayOp{"", 0U, 0U, 0xFFFFFFFFU});
  EXPECT_GT(huge.mode.refresh_rate_mhz, 4'000'000'000U);
}

class DirectDisplayOpAdmission : public ::testing::Test {
 protected:
  void SetUp() override {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) {
      HOLOVIZ_ENV_SKIP() << "no CUDA device";
    }
    if (!free_display_available()) {
      HOLOVIZ_ENV_SKIP() << "no display is free for exclusive use (a compositor owns them all)";
    }
    op_ = std::make_unique<DirectDisplayOp>();
    fixture_ = std::make_unique<holoscan::test::SyntheticOperatorFixture<DirectDisplayOp>>(*op_);
    ASSERT_TRUE(fixture_->declare_ports().has_value());
    try {
      op_->start();
    } catch (const holoscan::RuntimeError& error) {
      GTEST_SKIP() << "[holoviz-skip] DirectDisplayOp::start() could not acquire a display: "
                   << error.what();
    }
    // Tensors and the activation stream must live on the GPU driving the display.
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

  DirectDisplayOp::Impl& impl() { return DirectDisplayOp::Impl::of(*op_); }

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

  /// Run compute() once on \p sample and require success (dropped frames are successes too).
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

  void show(const schema::ImageT& sample) {
    ASSERT_TRUE(fixture_->bind_value(op_->input, sample).has_value());
    auto result =
        fixture_->invoke_once(holoscan::detail::SyntheticActivationOptions{.cuda_stream = stream_});
    ASSERT_TRUE(result.has_value()) << result.error().message;
  }

  /// Show \p sample until it is presented; false if it was not within \p attempts.
  bool show_until_presented(const schema::ImageT& sample, int attempts = 10) {
    const std::uint64_t before = impl().frames_presented();
    for (int i = 0; i < attempts && impl().frames_presented() == before; ++i) {
      show(sample);
    }
    return impl().frames_presented() > before;
  }

  std::unique_ptr<DirectDisplayOp> op_;
  std::unique_ptr<holoscan::test::SyntheticOperatorFixture<DirectDisplayOp>> fixture_;
  cudaStream_t stream_ = nullptr;
};

TEST_F(DirectDisplayOpAdmission, ShowsEveryEncodingAndCachesOneEntryPerEncodingAndSize) {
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

TEST_F(DirectDisplayOpAdmission, DropsFramesItCannotShowAndRecovers) {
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

// The presenter orders an input's deallocation on the Runtime's activation stream, not on its own
// upload stream, which stop() destroys. An alias of a shown input released only after a restart
// must still retire, and a producer with a single block must be able to deliver its next frame.
// (The display restart test below checks cache and display recreation, not late retirement.)
TEST_F(DirectDisplayOpAdmission, AnInputReleasedAfterARestartReturnsItsBlockToThePool) {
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

TEST_F(DirectDisplayOpAdmission, StopReleasesTheDisplayForARestart) {
  show(image(schema::ImageEncoding_RGBA8, kU8, 64, 64, 4));
  const holoviz::Extent2D extent = impl().display_extent();
  EXPECT_GT(extent.width, 0U);
  op_->stop();
  EXPECT_EQ(impl().cache_size(), 0U);
  // The display was released, so it can be acquired again at the same mode.
  op_->start();
  EXPECT_EQ(impl().display_extent().width, extent.width);
  EXPECT_EQ(impl().display_extent().height, extent.height);
  show(image(schema::ImageEncoding_RGBA8, kU8, 64, 64, 4));
  EXPECT_EQ(impl().cache_size(), 1U);
}

}  // namespace
}  // namespace holoscan::visualization
