// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The public face of DirectDisplayOp: the port, the temporal contract, and the lifecycle overrides
// forwarding into DirectDisplayOp::Impl (direct_display_op_impl.cpp).

#include <holoscan/visualization/direct_display_op.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include "direct_display_op/direct_display_op_impl.hpp"
#include "image_presenter/input_contract.hpp"

namespace holoscan::visualization {

DirectDisplayOp::DirectDisplayOp(std::string display_name, std::uint32_t width,
                                 std::uint32_t height, std::uint32_t refresh_hz,
                                 PresentMode present_mode)
    : display_name_(std::move(display_name)),
      width_(width),
      height_(height),
      refresh_hz_(refresh_hz),
      present_mode_(present_mode),
      impl_(std::make_unique<Impl>(*this)) {}

DirectDisplayOp::~DirectDisplayOp() = default;

void DirectDisplayOp::setup(holoscan::OperatorSpec& spec) {
  // Keep one queued frame while proving the backing Tensor facts before startup.
  spec.input(input, "input")
      .queue_depth(1U)
      .tensor_field(schema::ImageTensorFields::data, image_presenter::input_tensor_contract())
      .expects_field(schema::ImageFields::encoding, image_presenter::input_encodings());
}

holoscan::Contract DirectDisplayOp::contract() const {
  holoscan::Contract result;
  result.trigger(holoscan::OnEach{input});
  return result;
}

void DirectDisplayOp::start() {
  impl_->start();
}

holoscan::expected<void, holoscan::Error> DirectDisplayOp::compute(
    holoscan::ExecutionContext& context) {
  return impl_->compute(context);
}

void DirectDisplayOp::stop() {
  impl_->stop();
}

}  // namespace holoscan::visualization
