// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// FullscreenWindowDisplayOp::Impl: open an undecorated fullscreen window on one monitor and let
// the image presenter show every frame in it; ESC or a window-manager close requests a
// cooperative stop.

#include "fullscreen_window_display_op/fullscreen_window_display_op_impl.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>

#include <holoscan/logger/logger.hpp>

namespace holoscan::visualization {

namespace {

constexpr const char* kWho = "FullscreenWindowDisplayOp";

}  // namespace

holoscan::expected<holoviz::WindowDesc, holoscan::Error> fullscreen_window_desc(
    const FullscreenWindowDisplayOp& op) {
  if ((op.width() == 0U) != (op.height() == 0U)) {
    return holoscan::make_unexpected(holoscan::Error{
        holoscan::ErrorCode::kInvalidArgument,
        std::string(kWho) + ": set both width and height to select a resolution, or neither to " +
            "keep the monitor's current one (got " + std::to_string(op.width()) + "x" +
            std::to_string(op.height()) + ")"});
  }
  constexpr std::uint32_t kMaxHz = std::numeric_limits<std::uint32_t>::max() / 1000U;
  return holoviz::WindowDesc{
      .title = "Holoscan",
      // {0, 0} keeps the monitor's current video mode.
      .size = {op.width(), op.height()},
      .fullscreen = true,
      .display_name = op.display_name(),
      .refresh_rate_mhz = std::min(op.refresh_hz(), kMaxHz) * 1000U,
      // An undecorated fullscreen window has no close button.
      .close_on_escape = true,
  };
}

void FullscreenWindowDisplayOp::Impl::start() {
  auto desc = fullscreen_window_desc(op);
  if (!desc) {
    HOLOSCAN_LOG_ERROR("{}", desc.error().message);
    throw holoscan::RuntimeError{desc.error()};
  }
#if !defined(_WIN32)
  // The NVIDIA X11 driver paces presents on the primary output's vblank unless
  // __GL_SYNC_DISPLAY_DEVICE names the target monitor. The ICD reads it once, when the
  // process-wide Vulkan instance is first created, and setenv() races getenv() on other
  // scheduler threads, so the operator never writes it: the application exports it before any
  // Vulkan use. Only hint when it is missing for a named monitor.
  if (!op.display_name_.empty()) {
    constexpr const char* kSyncDisplayEnv = "__GL_SYNC_DISPLAY_DEVICE";
    if (std::getenv(kSyncDisplayEnv) == nullptr) {
      HOLOSCAN_LOG_INFO(
          "{}: {} is unset; if '{}' is not the primary output, export {}={} before launching so "
          "the NVIDIA X11 driver paces presents on that monitor",
          kWho,
          kSyncDisplayEnv,
          op.display_name_,
          kSyncDisplayEnv,
          op.display_name_);
    }
  }
#endif
  window_.start(*desc, op.present_mode_, kWho);
  const holoviz::Extent2D extent = window_.presenter().extent();
  HOLOSCAN_LOG_INFO("{}: fullscreen at {}x{}.", kWho, extent.width, extent.height);
}

holoscan::expected<void, holoscan::Error> FullscreenWindowDisplayOp::Impl::compute(
    holoscan::ExecutionContext& context) {
  auto proceed = window_.poll(context);
  if (!proceed) {
    return holoscan::make_unexpected(proceed.error());
  }
  if (!*proceed) {
    return {};
  }
  return window_.presenter().present(context, op.input);
}

}  // namespace holoscan::visualization
