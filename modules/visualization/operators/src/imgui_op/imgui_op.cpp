// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The public face of ImGuiOp: the port, the temporal contract, and the lifecycle overrides
// forwarding into ImGuiOp::Impl (imgui_op_impl.cpp).

#include <holoscan/visualization/imgui_op.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include "image_presenter/input_contract.hpp"
#include "imgui_op/imgui_op_impl.hpp"

namespace holoscan::visualization {

ImGuiOp::ImGuiOp(OverlayCallback overlay, std::string title, std::uint32_t width,
                 std::uint32_t height, PresentMode present_mode)
    : overlay_(std::move(overlay)),
      title_(std::move(title)),
      width_(width),
      height_(height),
      present_mode_(present_mode),
      impl_(std::make_unique<Impl>(*this)) {}

ImGuiOp::~ImGuiOp() = default;

void ImGuiOp::setup(holoscan::OperatorSpec& spec) {
  // Keep one queued frame while proving the backing Tensor facts before startup.
  spec.input(input, "input")
      .queue_depth(1U)
      .tensor_field(schema::ImageTensorFields::data, image_presenter::input_tensor_contract())
      .expects_field(schema::ImageFields::encoding, image_presenter::input_encodings());
}

holoscan::Contract ImGuiOp::contract() const {
  holoscan::Contract result;
  result.trigger(holoscan::OnEach{input});
  return result;
}

void ImGuiOp::start() {
  impl_->start();
}

holoscan::expected<void, holoscan::Error> ImGuiOp::compute(holoscan::ExecutionContext& context) {
  return impl_->compute(context);
}

void ImGuiOp::stop() {
  impl_->stop();
}

}  // namespace holoscan::visualization
