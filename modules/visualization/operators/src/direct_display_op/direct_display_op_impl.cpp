// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// DirectDisplayOp::Impl: acquire a display, then let the image presenter show every frame on it.

#include "direct_display_op/direct_display_op_impl.hpp"

#include <cstdint>
#include <utility>

#include <holoscan/logger/logger.hpp>

#include "holoviz_op/error_translation.hpp"
#include "holoviz_op/exclusive_display.hpp"

namespace holoscan::visualization {

namespace {

constexpr const char* kWho = "DirectDisplayOp";
/// Two images: the lowest-latency ring an exclusive display supports.
constexpr std::uint32_t kRequestedImageCount = 2U;

}  // namespace

void DirectDisplayOp::Impl::start() {
  presenter_.stop();  // a restart after stop() begins from a clean slate

  // Resolve the display before creating any GPU resource, so a bad selector fails fast (and
  // testably) with kNotFound.
  auto display = resolve_exclusive_display(op.display_name_, kWho);
  if (!display) {
    HOLOSCAN_LOG_ERROR("{}", display.error().message);
    throw holoscan::RuntimeError{display.error()};
  }
  auto surface = display->create_surface(display_surface_desc(op));
  if (!surface) {
    throw_holoviz_error(surface.error(), "Display::create_surface");
  }
  presenter_.start(std::move(*surface),
                   op.present_mode_,
                   {.who = kWho, .image_count = kRequestedImageCount, .resizable = false});
  const holoviz::Extent2D extent = presenter_.extent();
  HOLOSCAN_LOG_INFO("{}: showing frames on display \"{}\" at {}x{}.",
                    kWho,
                    display->name.data(),
                    extent.width,
                    extent.height);
}

holoscan::expected<void, holoscan::Error> DirectDisplayOp::Impl::compute(
    holoscan::ExecutionContext& context) {
  if (context.cancellation().stop_requested()) {
    return {};
  }
  return presenter_.present(context, op.input);
}

void DirectDisplayOp::Impl::stop() {
  presenter_.stop();
}

}  // namespace holoscan::visualization
