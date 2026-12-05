// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// ImGuiOp through its production compute() path in a real window: schema::ImageT samples wrapping
// CUDA tensors are bound to the input with the private synthetic fixture, and the overlay callback
// builds real ImGui UI. The oracles are the callback's invocations (once per shown frame, with that
// frame), the image presenter's texture cache, and the operator's overlay frame count. Needs a CUDA
// device and a window system; skips otherwise.

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <gtest/gtest.h>

#include <holoscan/core/errors.hpp>
#include <holoscan/memory/tensor_storage.hpp>
#include <holoscan/memory/unbounded_allocator.hpp>
#include <holoscan/visualization/imgui_op.hpp>
#include <holoviz/holoviz.hpp>
#include <holoviz/imgui/ui.hpp>

#include "holoviz_test_skip.hpp"
#include "imgui_op/imgui_op_impl.hpp"
#include "operator_test_fixture.hpp"
#include "vulkan/vk_swapchain_fault_injection.hpp"

namespace holoscan::visualization {
namespace {

using image_presenter::FrameRejectReason;

constexpr DLDataType kU8{kDLUInt, 8U, 1U};
constexpr DLDataType kU16{kDLUInt, 16U, 1U};

class ImGuiOpAdmission : public ::testing::Test {
 protected:
  void SetUp() override {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) {
      HOLOVIZ_ENV_SKIP() << "no CUDA device";
    }
    op_ = std::make_unique<ImGuiOp>([this](const schema::ImageT& frame) {
      ++overlay_calls_;
      last_overlay_encoding_ = frame.encoding;
      last_overlay_width_ = frame.width;
      if (gate_ui_stream_from_overlay_) {
        gate_ui_stream();
      }
      if (throw_from_overlay_) {
        throw std::runtime_error("overlay failure for the test");
      }
      ImGui::Begin("ImGuiOp test");
      ImGui::Text(
          "%s %d x %d", schema::EnumNameImageEncoding(frame.encoding), frame.width, frame.height);
      ImGui::End();
    });
    fixture_ = std::make_unique<holoscan::test::SyntheticOperatorFixture<ImGuiOp>>(*op_);
    ASSERT_TRUE(fixture_->declare_ports().has_value());
    try {
      op_->start();
    } catch (const holoscan::RuntimeError& error) {
      GTEST_SKIP() << "[holoviz-skip] ImGuiOp::start() could not open a window: " << error.what();
    }
    // Tensors and the activation stream must live on the GPU presenting to the window.
    ASSERT_EQ(cudaSetDevice(impl().cuda_device()), cudaSuccess);
    ASSERT_EQ(cudaStreamCreate(&stream_), cudaSuccess);
  }

  void TearDown() override {
    release_ui_stream_gate();  // never leave the UI stream wedged, whatever the outcome
    if (op_) {
      op_->stop();
    }
    fixture_.reset();
    op_.reset();
    if (stream_ != nullptr) {
      (void)cudaStreamDestroy(stream_);
    }
  }

  ImGuiOp::Impl& impl() { return ImGuiOp::Impl::of(*op_); }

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
  void show(const schema::ImageT& sample) {
    ASSERT_TRUE(fixture_->bind_value(op_->input, sample).has_value());
    auto result =
        fixture_->invoke_once(holoscan::detail::SyntheticActivationOptions{.cuda_stream = stream_});
    ASSERT_TRUE(result.has_value()) << result.error().message;
  }

  /// Run compute() once on \p sample and return its result.
  holoscan::expected<void, holoscan::Error> try_show(const schema::ImageT& sample) {
    EXPECT_TRUE(fixture_->bind_value(op_->input, sample).has_value());
    return fixture_->invoke_once(
        holoscan::detail::SyntheticActivationOptions{.cuda_stream = stream_});
  }

  /// Host-gate the overlay's UI stream: everything enqueued after this call (the overlay's own
  /// upload) stays pending until release_ui_stream_gate(). A host function spinning on an
  /// atomic, the same rig as the HoloViz renderer fault-injection tests.
  void gate_ui_stream() {
    ui_stream_gate_released_.store(false);
    ASSERT_EQ(cuLaunchHostFunc(
                  impl().ui_stream(),
                  [](void* user) {
                    auto* released = static_cast<std::atomic<bool>*>(user);
                    while (!released->load()) {
                      std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    }
                  },
                  &ui_stream_gate_released_),
              CUDA_SUCCESS);
  }

  void release_ui_stream_gate() { ui_stream_gate_released_.store(true); }

  int overlay_calls_ = 0;
  schema::ImageEncoding last_overlay_encoding_ = schema::ImageEncoding_CUSTOM;
  std::int32_t last_overlay_width_ = 0;
  bool throw_from_overlay_ = false;
  bool gate_ui_stream_from_overlay_ = false;
  std::atomic<bool> ui_stream_gate_released_{true};
  std::unique_ptr<ImGuiOp> op_;
  std::unique_ptr<holoscan::test::SyntheticOperatorFixture<ImGuiOp>> fixture_;
  cudaStream_t stream_ = nullptr;
};

TEST_F(ImGuiOpAdmission, DrawsTheOverlayOnceOverEveryShownFrame) {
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
    const int calls_before = overlay_calls_;
    show(sample);
    EXPECT_EQ(impl().last_reject_reason(), FrameRejectReason::kAccepted);
    // A shown frame calls the overlay once, with that frame. A frame the swapchain could not
    // take in time is dropped before the overlay runs.
    EXPECT_LE(overlay_calls_ - calls_before, 1);
    if (overlay_calls_ > calls_before) {
      EXPECT_EQ(last_overlay_encoding_, sample.encoding);
      EXPECT_EQ(last_overlay_width_, sample.width);
    }
  }
  EXPECT_EQ(impl().cache_size(), samples.size());
  EXPECT_GT(overlay_calls_, 0);
  EXPECT_EQ(impl().overlay_frames(), static_cast<std::uint64_t>(overlay_calls_));
}

TEST_F(ImGuiOpAdmission, FramesItCannotShowDoNotCallTheOverlay) {
  show(image(schema::ImageEncoding_BGR8, kU8, 64, 64, 3));
  EXPECT_EQ(impl().last_reject_reason(), FrameRejectReason::kUnsupportedEncoding);
  EXPECT_EQ(overlay_calls_, 0);
}

TEST_F(ImGuiOpAdmission, AThrowingOverlayFailsTheActivationAndTheNextFrameRecovers) {
  // Warm up until a frame reaches the overlay, so the throwing frame below is not dropped first.
  for (int attempt = 0; attempt < 10 && overlay_calls_ == 0; ++attempt) {
    show(image(schema::ImageEncoding_RGBA8, kU8, 64, 64, 4));
  }
  ASSERT_GT(overlay_calls_, 0);
  const std::uint64_t submitted = impl().overlay_frames();

  throw_from_overlay_ = true;
  const int calls_before = overlay_calls_;
  holoscan::expected<void, holoscan::Error> failed{};
  for (int attempt = 0; attempt < 10 && overlay_calls_ == calls_before; ++attempt) {
    failed = try_show(image(schema::ImageEncoding_RGBA8, kU8, 64, 64, 4));
  }
  ASSERT_GT(overlay_calls_, calls_before);
  ASSERT_FALSE(failed.has_value());
  EXPECT_EQ(failed.error().code, holoscan::ErrorCode::kFailure);
  EXPECT_NE(failed.error().message.find("overlay failure for the test"), std::string::npos)
      << failed.error().message;
  EXPECT_EQ(impl().overlay_frames(), submitted);  // the failed frame was not submitted

  throw_from_overlay_ = false;
  for (int attempt = 0; attempt < 10 && impl().overlay_frames() == submitted; ++attempt) {
    show(image(schema::ImageEncoding_RGBA8, kU8, 64, 64, 4));
  }
  EXPECT_GT(impl().overlay_frames(), submitted);
}

// An overlay upload abandoned before any graphics submit consumed it is not covered by the
// device's idle wait. When it does not retire within the teardown bound, the renderer must still
// be gone before the device it borrows: quarantined (its CUDA-referenced resources leaked, the
// device poisoned) while that device is alive, never carried across stop() into a restart.
TEST_F(ImGuiOpAdmission, AnUnretiredOverlayUploadQuarantinesTheRendererBeforeTheDevice) {
  // Warm up until a frame reaches the overlay, so the gated frame below is not dropped first.
  for (int attempt = 0; attempt < 10 && overlay_calls_ == 0; ++attempt) {
    show(image(schema::ImageEncoding_RGBA8, kU8, 64, 64, 4));
  }
  ASSERT_GT(overlay_calls_, 0);

  // The overlay wedges its own upload behind the gate and throws: render_ui() still uploads,
  // and the frame is abandoned with no graphics submit.
  gate_ui_stream_from_overlay_ = true;
  throw_from_overlay_ = true;
  const int calls_before = overlay_calls_;
  for (int attempt = 0; attempt < 10 && overlay_calls_ == calls_before; ++attempt) {
    (void)try_show(image(schema::ImageEncoding_RGBA8, kU8, 64, 64, 4));
  }
  ASSERT_GT(overlay_calls_, calls_before);
  gate_ui_stream_from_overlay_ = false;
  throw_from_overlay_ = false;

  // stop()'s first step, with a short bound so the test does not wait the production 5 s.
  impl().set_teardown_timeout(std::chrono::milliseconds(50));
  ASSERT_TRUE(impl().device().wait_idle().has_value());
  impl().release_renderer();
  EXPECT_FALSE(impl().has_renderer()) << "a renderer outlived its teardown";
  EXPECT_EQ(impl().ui_stream(), nullptr);
  EXPECT_TRUE(holoviz::vulkan::device_resources_leaked(impl().device()))
      << "the unretired renderer was not quarantined against its device";

  release_ui_stream_gate();
  op_->stop();
  op_->stop();  // repeated stop is safe
  op_->start();
  EXPECT_TRUE(impl().has_renderer());
  EXPECT_FALSE(holoviz::vulkan::device_resources_leaked(impl().device()))
      << "the restart reused the poisoned device";
  for (int attempt = 0; attempt < 10 && impl().overlay_frames() == 0; ++attempt) {
    show(image(schema::ImageEncoding_RGBA8, kU8, 64, 64, 4));
  }
  EXPECT_GT(impl().overlay_frames(), 0U);
}

TEST_F(ImGuiOpAdmission, StopClosesTheWindowAndStartReopensIt) {
  show(image(schema::ImageEncoding_RGBA8, kU8, 64, 64, 4));
  const holoviz::Extent2D extent = impl().extent();
  EXPECT_GT(extent.width, 0U);
  op_->stop();
  EXPECT_EQ(impl().cache_size(), 0U);
  EXPECT_EQ(impl().extent().width, 0U);
  op_->start();
  EXPECT_EQ(impl().overlay_frames(), 0U);
  EXPECT_EQ(impl().extent().width, extent.width);
  EXPECT_EQ(impl().extent().height, extent.height);
  show(image(schema::ImageEncoding_RGBA8, kU8, 64, 64, 4));
  EXPECT_EQ(impl().cache_size(), 1U);
}

}  // namespace
}  // namespace holoscan::visualization
