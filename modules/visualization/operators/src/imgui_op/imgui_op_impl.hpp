// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// ImGuiOp's private implementation: a PresenterWindow showing every frame, with an ImGui renderer
// drawing the user's overlay through the presenter's overlay hook. Kept out of
// <holoscan/visualization/imgui_op.hpp> so the installed header depends on neither HoloViz nor
// CUDA.

#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include <cuda.h>

#include <holoscan/core/errors.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/expected.hpp>
#include <holoscan/visualization/imgui_op.hpp>
#include <holoviz/holoviz.hpp>
#include <holoviz/imgui.hpp>

#include "image_presenter/presenter_window.hpp"

namespace holoscan::visualization {

struct ImGuiOp::Impl final : image_presenter::PresenterOverlay {
  explicit Impl(ImGuiOp& owner) : op(owner) {}
  Impl(const Impl&) = delete;
  Impl& operator=(const Impl&) = delete;
  ~Impl() override;

  /// The implementation behind \p op, for tests that inspect state the public API hides.
  [[nodiscard]] static Impl& of(ImGuiOp& op) noexcept { return *op.impl_; }

  void start();
  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context);
  void stop() noexcept;

  /// Number of cached (encoding, width, height) texture sets.
  [[nodiscard]] std::size_t cache_size() const noexcept { return window_.presenter().cache_size(); }
  /// CUDA device ordinal of the GPU presenting to the window, -1 before start().
  [[nodiscard]] int cuda_device() const noexcept { return window_.presenter().cuda_device(); }
  /// Extent of the current swapchain, zero before start().
  [[nodiscard]] holoviz::Extent2D extent() const noexcept { return window_.presenter().extent(); }
  /// Reason the most recent frame was dropped, or kAccepted.
  [[nodiscard]] image_presenter::FrameRejectReason last_reject_reason() const noexcept {
    return window_.presenter().last_reject_reason();
  }
  /// Overlay frames submitted since start().
  [[nodiscard]] std::uint64_t overlay_frames() const noexcept { return frame_counter_; }
  /// Whether an ImGui renderer is live (an overlay is set and start() succeeded).
  [[nodiscard]] bool has_renderer() const noexcept { return static_cast<bool>(renderer_); }
  /// The CUDA stream the renderer uploads on, nullptr without a renderer. For tests.
  [[nodiscard]] CUstream ui_stream() const noexcept { return ui_stream_; }
  /// The presenter's device, for tests that inspect it. Valid between start() and stop().
  [[nodiscard]] holoviz::Device& device() noexcept { return window_.presenter().device(); }
  /// Bound on the renderer's teardown wait for its CUDA uploads to retire. Tests shorten it.
  void set_teardown_timeout(std::chrono::nanoseconds timeout) noexcept {
    teardown_timeout_ = timeout;
  }

  /// Release the ImGui renderer and its stream, the first step of stop(); the device must be
  /// idle. When the renderer's uploads do not retire within the teardown timeout, the renderer
  /// is quarantined (its CUDA-referenced resources leaked, the device poisoned) while the
  /// device is still alive. Afterwards has_renderer() is false. Logs, never throws.
  void release_renderer() noexcept;

  // image_presenter::PresenterOverlay
  [[nodiscard]] holoscan::expected<std::optional<holoviz::ExternalSyncToken>, holoscan::Error>
  prepare(const holoscan::schema::ImageT& frame, holoviz::Extent2D extent) override;
  [[nodiscard]] holoscan::expected<void, holoscan::Error> record(holoviz::CommandList& commands,
                                                                 holoviz::Extent2D extent) override;
  void submitted(holoviz::SubmitSyncToken token) override;
  void abandoned() noexcept override;

 private:
  ImGuiOp& op;
  image_presenter::PresenterWindow window_;
  CUstream ui_stream_ = nullptr;
  holoviz::imgui::Renderer renderer_;
  /// Renderer buffer-slot reuse gates, one per slot (frames in flight), keyed by frame_counter_.
  std::vector<holoviz::SubmitSyncToken> slot_tokens_;
  std::uint64_t frame_counter_ = 0;
  std::chrono::nanoseconds teardown_timeout_ = std::chrono::seconds(5);
};

}  // namespace holoscan::visualization
