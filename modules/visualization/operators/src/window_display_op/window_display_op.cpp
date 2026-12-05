// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The public face of WindowDisplayOp: the port, the temporal contract, and the lifecycle overrides
// forwarding into WindowDisplayOp::Impl (window_display_op_impl.cpp).

#include <holoscan/visualization/window_display_op.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include "image_presenter/input_contract.hpp"
#include "window_display_op/window_display_op_impl.hpp"

namespace holoscan::visualization {

WindowDisplayOp::WindowDisplayOp(std::string title, std::uint32_t width, std::uint32_t height,
                                 bool resizable, PresentMode present_mode)
    : title_(std::move(title)),
      width_(width),
      height_(height),
      resizable_(resizable),
      present_mode_(present_mode),
      impl_(std::make_unique<Impl>(*this)) {}

WindowDisplayOp::~WindowDisplayOp() = default;

void WindowDisplayOp::setup(holoscan::OperatorSpec& spec) {
  // Keep one queued frame while proving the backing Tensor facts before startup.
  spec.input(input, "input")
      .queue_depth(1U)
      .tensor_field(schema::ImageTensorFields::data, image_presenter::input_tensor_contract())
      .expects_field(schema::ImageFields::encoding, image_presenter::input_encodings());
}

holoscan::Contract WindowDisplayOp::contract() const {
  holoscan::Contract result;
  result.trigger(holoscan::OnEach{input});
  return result;
}

void WindowDisplayOp::start() {
  impl_->start();
}

holoscan::expected<void, holoscan::Error> WindowDisplayOp::compute(
    holoscan::ExecutionContext& context) {
  return impl_->compute(context);
}

void WindowDisplayOp::stop() {
  impl_->stop();
}

}  // namespace holoscan::visualization
