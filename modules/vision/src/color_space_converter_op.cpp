// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include <nvcv/Exception.hpp>

#include <holoscan/sensor_io/image_descriptor_scratch.hpp>
#include <holoscan/sensor_io/provenance.hpp>
#include <holoscan/vision/color_space_converter_op.hpp>

#include "detail/conversion_operator.hpp"
#include "detail/cvcuda_tensor.hpp"
#include "detail/parameter_image_fields.hpp"

namespace holoscan::vision {

const void* ColorSpaceConverterOp::graph_operator_type_token(
    std::type_identity<ColorSpaceConverterOp>) noexcept {
  // Writable storage keeps distinct concrete identities separate under data folding.
  static constinit std::byte token{};
  return &token;
}

namespace {
expected<std::uint64_t, Error> capacity_factor(const ColorSpaceConverterOpParams& params) noexcept {
  return params.output_format ? detail::pixel_capacity_factor(*params.output_format)
                              : expected<std::uint64_t, Error>{1U};
}
}  // namespace

class ColorSpaceConverterOp::Impl {
 public:
  std::optional<sensor_io::ImageDescriptorScratch> image_metadata;
  std::unique_ptr<detail::ConversionExecutor> executor;
};

ColorSpaceConverterOp::ColorSpaceConverterOp() : impl_(std::make_unique<Impl>()) {}
ColorSpaceConverterOp::~ColorSpaceConverterOp() = default;

void ColorSpaceConverterOp::start() {
  const auto& configuration = params();
  if (!detail::supported_output_color_space(configuration.output_color_space)) {
    throw RuntimeError(ErrorCode::kInvalidArgument,
                       "ColorSpaceConverterOp output_color_space must be set to SRGB, REC709, "
                       "REC2020, REC2020_PQ or REC2020_HLG");
  }
  // A declared input color space fixes the conversion every accepted frame will run, so a
  // configuration that lacks its luminance parameters fails here, before any resource is
  // prepared and on every restart, rather than on the first frame. Frames still re-check with
  // their resolved source.
  auto luminance = detail::validate_color_luminance(configuration.input_color_space, configuration);
  if (!luminance) {
    throw RuntimeError(ErrorCode::kInvalidArgument,
                       "ColorSpaceConverterOp " + luminance.error().message);
  }
  if (!impl_->image_metadata) {
    auto created = sensor_io::ImageDescriptorScratch::create();
    if (!created) {
      throw RuntimeError(created.error());
    }
    impl_->image_metadata.emplace(std::move(*created));
  }
  if (impl_->executor) {
    return;
  }
  auto prepared = detail::prepare_nvcv_tensor_handles(2);
  if (!prepared) {
    throw RuntimeError(prepared.error().code,
                       "ColorSpaceConverterOp failed to prepare NVCV Tensor handles");
  }
  try {
    impl_->executor = std::make_unique<detail::ConversionExecutor>();
  } catch (const nvcv::Exception& exception) {
    throw RuntimeError(ErrorCode::kFailure,
                       std::string("ColorSpaceConverterOp failed to create CV-CUDA resources: ") +
                           exception.what());
  }
}

void ColorSpaceConverterOp::stop() {
  // Runtime CUDA quiescence follows stop(); keep backend resources alive until destruction.
}

void ColorSpaceConverterOp::setup(OperatorSpec& spec) {
  const auto factor = parameter_projected_byte_span<&capacity_factor>(
      "holoscan.vision.ColorSpaceConverterOp.output-expansion.v1",
      param_ref<&ColorSpaceConverterOpParams::output_format>());
  auto& image = detail::setup_conversion(
      spec, input, output, input_max_byte_span(input).multiplied_by(factor));
  image.produces_field(schema::ImageFields::encoding,
                       detail::encoding_from_parameter<&detail::optional_output_encoding>(
                           "holoscan.vision.ColorSpaceConverterOp.output-encoding.v1",
                           param_ref<&ColorSpaceConverterOpParams::output_format>())
                           .or_preserves(input));
  image.produces_field(
      schema::ImageFields::color_space,
      parameter_field(
          param_ref<&ColorSpaceConverterOpParams::output_color_space>(),
          {field_case(schema::ColorSpace_SRGB, schema::ColorSpace_SRGB),
           field_case(schema::ColorSpace_REC709, schema::ColorSpace_REC709),
           field_case(schema::ColorSpace_REC2020, schema::ColorSpace_REC2020),
           field_case(schema::ColorSpace_REC2020_PQ, schema::ColorSpace_REC2020_PQ),
           field_case(schema::ColorSpace_REC2020_HLG, schema::ColorSpace_REC2020_HLG)}));
}

Contract ColorSpaceConverterOp::contract() const {
  Contract result;
  result.trigger(OnEach{input});
  return result;
}

expected<void, Error> ColorSpaceConverterOp::compute(ExecutionContext& context) {
  if (!impl_->executor || !impl_->image_metadata) {
    return make_unexpected(
        Error{ErrorCode::kNotReady, "ColorSpaceConverterOp resources are not initialized"});
  }
  auto sample = input.selected_sample();
  if (!sample) {
    return make_unexpected(std::move(sample).error());
  }
  auto plan =
      detail::make_color_plan(sample->data(), context.params<ColorSpaceConverterOpParams>());
  if (!plan) {
    return make_unexpected(std::move(plan).error());
  }
  return detail::submit_conversion(context,
                                   *impl_->executor,
                                   output,
                                   sample->data(),
                                   *impl_->image_metadata,
                                   *plan,
                                   sensor_io::derive_from(sample->metadata()));
}

}  // namespace holoscan::vision
