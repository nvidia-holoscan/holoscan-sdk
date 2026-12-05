// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// WindowDisplayOp's private implementation: a PresenterWindow showing every frame. Kept out of
// <holoscan/visualization/window_display_op.hpp> so the installed header depends on neither
// HoloViz nor CUDA.

#pragma once

#include <cstddef>

#include <holoscan/core/errors.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/expected.hpp>
#include <holoscan/visualization/window_display_op.hpp>
#include <holoviz/holoviz.hpp>

#include "image_presenter/presenter_window.hpp"

namespace holoscan::visualization {

struct WindowDisplayOp::Impl {
  explicit Impl(WindowDisplayOp& owner) : op(owner) {}
  Impl(const Impl&) = delete;
  Impl& operator=(const Impl&) = delete;
  ~Impl() = default;

  /// The implementation behind \p op, for tests that inspect state the public API hides.
  [[nodiscard]] static Impl& of(WindowDisplayOp& op) noexcept { return *op.impl_; }

  void start();
  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context);
  void stop() noexcept { window_.stop(); }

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
  /// The window and its presenter, for tests that inject faults or override its extent.
  [[nodiscard]] image_presenter::PresenterWindow& window() noexcept { return window_; }

 private:
  WindowDisplayOp& op;
  image_presenter::PresenterWindow window_;
};

}  // namespace holoscan::visualization
