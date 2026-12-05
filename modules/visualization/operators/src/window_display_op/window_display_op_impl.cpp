// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// WindowDisplayOp::Impl: open a window (fixed-size unless the operator asks for a resizable one)
// and let the image presenter show every frame in it; closing the window requests a cooperative
// stop.

#include "window_display_op/window_display_op_impl.hpp"

namespace holoscan::visualization {

void WindowDisplayOp::Impl::start() {
  const holoviz::Extent2D size{op.width_ != 0U ? op.width_ : WindowDisplayOp::kDefaultWidth,
                               op.height_ != 0U ? op.height_ : WindowDisplayOp::kDefaultHeight};
  window_.start(holoviz::WindowDesc{.title = op.title_, .size = size, .resizable = op.resizable_},
                op.present_mode_,
                "WindowDisplayOp");
}

holoscan::expected<void, holoscan::Error> WindowDisplayOp::Impl::compute(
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
