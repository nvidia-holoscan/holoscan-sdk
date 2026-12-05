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
#include <holoscan/vision/pixel_format_converter_op.hpp>

#include "detail/conversion_operator.hpp"
#include "detail/cvcuda_tensor.hpp"
#include "detail/parameter_image_fields.hpp"

namespace holoscan::vision {

const void* PixelFormatConverterOp::graph_operator_type_token(
    std::type_identity<PixelFormatConverterOp>) noexcept {
  // Writable storage keeps distinct concrete identities separate under data folding.
  static constinit std::byte token{};
  return &token;
}

namespace {
expected<std::uint64_t, Error> capacity_factor(
    const PixelFormatConverterOpParams& params) noexcept {
  return detail::pixel_capacity_factor(params.output_format);
}
}  // namespace

class PixelFormatConverterOp::Impl {
 public:
  std::optional<sensor_io::ImageDescriptorScratch> image_metadata;
  std::unique_ptr<detail::ConversionExecutor> executor;
};

PixelFormatConverterOp::PixelFormatConverterOp() : impl_(std::make_unique<Impl>()) {}
PixelFormatConverterOp::~PixelFormatConverterOp() = default;

void PixelFormatConverterOp::start() {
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
                       "PixelFormatConverterOp failed to prepare NVCV Tensor handles");
  }
  try {
    impl_->executor = std::make_unique<detail::ConversionExecutor>();
  } catch (const nvcv::Exception& exception) {
    throw RuntimeError(ErrorCode::kFailure,
                       std::string("PixelFormatConverterOp failed to create CV-CUDA resources: ") +
                           exception.what());
  }
}

void PixelFormatConverterOp::stop() {
  // Runtime CUDA quiescence follows stop(); keep backend resources alive until destruction.
}

void PixelFormatConverterOp::setup(OperatorSpec& spec) {
  const auto factor = parameter_projected_byte_span<&capacity_factor>(
      "holoscan.vision.PixelFormatConverterOp.output-expansion.v1",
      param_ref<&PixelFormatConverterOpParams::output_format>());
  auto& image = detail::setup_conversion(
      spec, input, output, input_max_byte_span(input).multiplied_by(factor));
  image.produces_field(schema::ImageFields::encoding,
                       detail::encoding_from_parameter<&detail::output_encoding>(
                           "holoscan.vision.PixelFormatConverterOp.output-encoding.v1",
                           param_ref<&PixelFormatConverterOpParams::output_format>()));
  image.produces_field(schema::ImageFields::color_space,
                       parameter_projected_field<&detail::declared_input_color_space>(
                           "holoscan.vision.PixelFormatConverterOp.input-color-space.v1",
                           param_ref<&PixelFormatConverterOpParams::input_color_space>(),
                           {schema::ColorSpace_SRGB,
                            schema::ColorSpace_REC601,
                            schema::ColorSpace_REC709,
                            schema::ColorSpace_REC2020,
                            schema::ColorSpace_REC2020_PQ,
                            schema::ColorSpace_REC2020_HLG})
                           .or_preserves(input));
}

Contract PixelFormatConverterOp::contract() const {
  Contract result;
  result.trigger(OnEach{input});
  return result;
}

expected<void, Error> PixelFormatConverterOp::compute(ExecutionContext& context) {
  if (!impl_->executor || !impl_->image_metadata) {
    return make_unexpected(
        Error{ErrorCode::kNotReady, "PixelFormatConverterOp resources are not initialized"});
  }
  const auto& configuration = context.params<PixelFormatConverterOpParams>();
  auto sample = input.selected_sample();
  if (!sample) {
    return make_unexpected(std::move(sample).error());
  }
  auto plan = detail::make_pixel_plan(
      sample->data(),
      configuration.output_format,
      configuration.alpha,
      detail::DeclaredInput{.color_space = configuration.input_color_space,
                            .color_range = configuration.input_color_range,
                            .chroma_location = configuration.input_chroma_location,
                            .significant_bits = configuration.input_significant_bits});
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
