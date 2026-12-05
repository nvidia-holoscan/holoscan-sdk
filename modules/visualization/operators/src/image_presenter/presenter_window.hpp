// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// PresenterWindow: an OS window driven by an ImagePresenter, shared by the window-backed
// single-input operators (WindowDisplayOp, FullscreenWindowDisplayOp, ImGuiOp). It opens the
// window, hands its surface to the presenter, pumps window events once per activation, and turns a
// close request into a cooperative stop.

#pragma once

#include <optional>
#include <string>

#include <holoscan/core/errors.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/expected.hpp>
#include <holoscan/visualization/sink_desc.hpp>
#include <holoviz/holoviz.hpp>

#include "image_presenter/image_presenter.hpp"

namespace holoscan::visualization::image_presenter {

class PresenterWindow {
 public:
  PresenterWindow() = default;
  PresenterWindow(const PresenterWindow&) = delete;
  PresenterWindow& operator=(const PresenterWindow&) = delete;
  ~PresenterWindow();

  /// Open the window \p desc describes (decorated or fullscreen) and start the presenter on its
  /// surface with a three-image swapchain. Throws holoscan::RuntimeError on failure, having
  /// released everything it created.
  void start(const holoviz::WindowDesc& desc, PresentMode present_mode, const char* who);

  /// Pump window events, check for a close request, and report the window's framebuffer extent
  /// to the presenter. Returns false, after requesting a cooperative stop through \p context,
  /// when the user closed the window or the session is already stopping; the caller then skips
  /// the frame.
  [[nodiscard]] holoscan::expected<bool, holoscan::Error> poll(holoscan::ExecutionContext& context);

  /// Stop the presenter, then close the window. Idempotent; logs, never throws. If the
  /// presenter's swapchain never retired, the window is kept until the process exits with the
  /// swapchain and surface created from it (see ImagePresenter::stop()).
  void stop() noexcept;

  [[nodiscard]] ImagePresenter& presenter() noexcept { return presenter_; }
  [[nodiscard]] const ImagePresenter& presenter() const noexcept { return presenter_; }
  [[nodiscard]] holoviz::Window& window() noexcept { return window_; }

  /// Report \p extent to the presenter instead of the window's framebuffer extent, or the real
  /// extent again with nullopt. For tests: a minimized window, or a size the window system will
  /// not produce on cue.
  void override_framebuffer_extent_for_test(std::optional<holoviz::Extent2D> extent) noexcept {
    extent_override_ = extent;
  }

 private:
  const char* who_ = "PresenterWindow";
  holoviz::Window window_;  ///< outlives the presenter's surface: destroyed after presenter_.stop()
  ImagePresenter presenter_;
  std::optional<holoviz::Extent2D> extent_override_;
};

}  // namespace holoscan::visualization::image_presenter
