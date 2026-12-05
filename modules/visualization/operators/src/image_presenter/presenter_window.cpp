// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "image_presenter/presenter_window.hpp"

#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include <holoscan/logger/logger.hpp>

#include "holoviz_op/error_translation.hpp"

namespace holoscan::visualization::image_presenter {

namespace {

/// Three images: one being scanned out, one queued, one being rendered.
constexpr std::uint32_t kRequestedImageCount = 3U;
constexpr std::chrono::seconds kTeardownTimeout{5};

}  // namespace

PresenterWindow::~PresenterWindow() {
  stop();
}

void PresenterWindow::start(const holoviz::WindowDesc& desc, PresentMode present_mode,
                            const char* who) {
  stop();  // a restart after stop() begins from a clean slate
  who_ = who;

  auto window = holoviz::create_window(desc);
  if (!window) {
    throw_holoviz_error(window.error(), "create_window");
  }
  window_ = std::move(*window);
  try {
    auto surface = window_.create_surface();
    if (!surface) {
      throw_holoviz_error(surface.error(), "Window::create_surface");
    }
    // The presenter treats every window as resizable, even a fixed-size or fullscreen one: a
    // minimized window still has no presentable area, and a fixed-size surface that goes out of
    // date (minimize and restore, a DPI change, a fullscreen video-mode or focus change) is
    // recovered through the framebuffer extent.
    presenter_.start(std::move(*surface),
                     present_mode,
                     {.who = who, .image_count = kRequestedImageCount, .resizable = true});
  } catch (...) {
    stop();
    throw;
  }
  HOLOSCAN_LOG_INFO("{}: showing frames in window \"{}\".", who, desc.title);
}

holoscan::expected<bool, holoscan::Error> PresenterWindow::poll(
    holoscan::ExecutionContext& context) {
  // Window events (resize, close, input) are serviced once per arriving sample.
  if (window_) {
    holoviz::poll_window_events();
  }
  if (context.cancellation().stop_requested()) {
    return false;
  }
  if (!window_) {
    return true;  // the presenter reports that start() has not run
  }
  auto closed = window_.close_requested();
  if (!closed) {
    const holoscan::Error error = translate_error(closed.error(), "Window::close_requested");
    HOLOSCAN_LOG_ERROR("{}: {}", who_, error.message);
    return holoscan::make_unexpected(error);
  }
  if (*closed) {
    // Closing the window is a normal end of the run, not a failure: request a cooperative stop
    // and let this activation complete.
    HOLOSCAN_LOG_INFO("{}: window closed; requesting stop.", who_);
    context.request_stop();
    return false;
  }
  // The presenter needs the framebuffer size in pixels (not the window size in screen
  // coordinates) to recreate the swapchain on surfaces that report no size of their own, and to
  // recognize a minimized window (zero extent).
  auto extent = window_.extent();
  if (!extent) {
    const holoscan::Error error = translate_error(extent.error(), "Window::extent");
    HOLOSCAN_LOG_ERROR("{}: {}", who_, error.message);
    return holoscan::make_unexpected(error);
  }
  presenter_.set_framebuffer_extent(extent_override_.value_or(*extent));
  return true;
}

void PresenterWindow::stop() noexcept {
  // The swapchain and surface go before the window they were created from.
  if (!presenter_.stop()) {
    // The presenter kept a swapchain that never retired, with its surface. The window they were
    // created from must outlive them too.
    if (window_) {
      retain_for_process_lifetime(std::make_shared<holoviz::Window>(std::move(window_)));
    }
    return;
  }
  if (auto destroyed = window_.destroy(kTeardownTimeout); !destroyed) {
    try {
      HOLOSCAN_LOG_ERROR(
          "{}: {}", who_, translate_error(destroyed.error(), "Window::destroy").message);
    } catch (...) {
    }
  }
}

}  // namespace holoscan::visualization::image_presenter
