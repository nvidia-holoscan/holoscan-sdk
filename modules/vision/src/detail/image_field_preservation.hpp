/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <array>
#include <optional>
#include <span>

#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/tensor_contract_types.hpp>
#include <holoscan/sensor_io/schemas/image_schema_traits.hpp>

namespace holoscan::vision::detail {

// How an operator changes the Image fields it does not compute itself. Each value matches what
// update_image_metadata() writes for that operator.
enum class ImageFieldChange : std::uint8_t {
  kPreserve,  // Geometry and values unchanged.
  kResize,    // Resize or pad: a Bayer mosaic that changes size becomes uninterpreted.
  kWarp,      // Remap: a Bayer mosaic always becomes uninterpreted.
  kCrop,      // Crop: a Bayer mosaic keeps a phase set by the crop origin.
  kReformat,  // Interleaved <-> planar: RGB8 and BGR8 swap with their planar forms.
  kConvert,   // Element type change: the encoding follows the new element type.
};

// Swaps an interleaved axis layout with its planar form, for a converter in either direction.
inline constexpr std::array kInterleavedPlanarSwap{
    TensorAxisLayoutMapping{.from = TensorAxisLayout::kHWC, .to = TensorAxisLayout::kCHW},
    TensorAxisLayoutMapping{.from = TensorAxisLayout::kCHW, .to = TensorAxisLayout::kHWC},
    TensorAxisLayoutMapping{.from = TensorAxisLayout::kNHWC, .to = TensorAxisLayout::kNCHW},
    TensorAxisLayoutMapping{.from = TensorAxisLayout::kNCHW, .to = TensorAxisLayout::kNHWC},
};

// Resolve only the direction selected by ReformatOp's mode. The setup map contains both
// directions because the mode is a Parameter; compute must use exactly one of them.
[[nodiscard]] inline std::optional<TensorAxisLayout> reformat_axis_layout(
    const bool interleaved_to_planar, const TensorAxisLayout input) noexcept {
  for (const auto& mapping : kInterleavedPlanarSwap) {
    const bool forward =
        mapping.from == TensorAxisLayout::kHWC || mapping.from == TensorAxisLayout::kNHWC;
    if (mapping.from == input && forward == interleaved_to_planar) {
      return mapping.to;
    }
  }
  return std::nullopt;
}

// Declare the encoding an operator's output emits for each encoding its input receives.
template <typename Builder, typename InputT>
void preserve_image_encoding(Builder& output, const Input<InputT>& input,
                             const ImageFieldChange change) {
  using namespace holoscan::schema;  // NOLINT(google-build-using-namespace)
  const auto& field = ImageFields::encoding;
  switch (change) {
    case ImageFieldChange::kPreserve:
      output.preserves_field(input, field);
      return;
    case ImageFieldChange::kResize:
      output.preserves_field(
          input,
          field,
          {
              {ImageEncoding_BAYER_RGGB, {ImageEncoding_BAYER_RGGB, ImageEncoding_CUSTOM}},
              {ImageEncoding_BAYER_BGGR, {ImageEncoding_BAYER_BGGR, ImageEncoding_CUSTOM}},
              {ImageEncoding_BAYER_GRBG, {ImageEncoding_BAYER_GRBG, ImageEncoding_CUSTOM}},
              {ImageEncoding_BAYER_GBRG, {ImageEncoding_BAYER_GBRG, ImageEncoding_CUSTOM}},
          });
      return;
    case ImageFieldChange::kWarp:
      output.preserves_field(input,
                             field,
                             {
                                 {ImageEncoding_BAYER_RGGB, {ImageEncoding_CUSTOM}},
                                 {ImageEncoding_BAYER_BGGR, {ImageEncoding_CUSTOM}},
                                 {ImageEncoding_BAYER_GRBG, {ImageEncoding_CUSTOM}},
                                 {ImageEncoding_BAYER_GBRG, {ImageEncoding_CUSTOM}},
                             });
      return;
    case ImageFieldChange::kCrop: {
      const auto phases = {ImageEncoding_BAYER_RGGB,
                           ImageEncoding_BAYER_BGGR,
                           ImageEncoding_BAYER_GRBG,
                           ImageEncoding_BAYER_GBRG};
      output.preserves_field(input,
                             field,
                             {
                                 {ImageEncoding_BAYER_RGGB, phases},
                                 {ImageEncoding_BAYER_BGGR, phases},
                                 {ImageEncoding_BAYER_GRBG, phases},
                                 {ImageEncoding_BAYER_GBRG, phases},
                             });
      return;
    }
    case ImageFieldChange::kReformat:
      // Single-channel encodings keep their value; other multi-channel ones become CUSTOM.
      output.preserves_field(input,
                             field,
                             {
                                 {ImageEncoding_RGB8, {ImageEncoding_R8_G8_B8}},
                                 {ImageEncoding_R8_G8_B8, {ImageEncoding_RGB8}},
                                 {ImageEncoding_BGR8, {ImageEncoding_B8_G8_R8}},
                                 {ImageEncoding_B8_G8_R8, {ImageEncoding_BGR8}},
                                 {ImageEncoding_RGBA8, {ImageEncoding_CUSTOM}},
                                 {ImageEncoding_BGRA8, {ImageEncoding_CUSTOM}},
                                 {ImageEncoding_YUYV, {ImageEncoding_CUSTOM}},
                                 {ImageEncoding_UYVY, {ImageEncoding_CUSTOM}},
                                 {ImageEncoding_NV12, {ImageEncoding_CUSTOM}},
                                 {ImageEncoding_I420, {ImageEncoding_CUSTOM}},
                                 {ImageEncoding_RGB32F, {ImageEncoding_CUSTOM}},
                                 {ImageEncoding_RGBA32F, {ImageEncoding_CUSTOM}},
                                 {ImageEncoding_YUV32F, {ImageEncoding_CUSTOM}},
                                 {ImageEncoding_P010, {ImageEncoding_CUSTOM}},
                                 {ImageEncoding_RGBA1010102, {ImageEncoding_CUSTOM}},
                                 {ImageEncoding_RGB16, {ImageEncoding_CUSTOM}},
                                 {ImageEncoding_RGBA16, {ImageEncoding_CUSTOM}},
                                 {ImageEncoding_BGR16, {ImageEncoding_CUSTOM}},
                                 {ImageEncoding_BGRA16, {ImageEncoding_CUSTOM}},
                                 {ImageEncoding_BGR32F, {ImageEncoding_CUSTOM}},
                                 {ImageEncoding_BGRA32F, {ImageEncoding_CUSTOM}},
                             });
      return;
    case ImageFieldChange::kConvert: {
      // The output element type is a Parameter, so each encoding maps to every encoding its
      // family has for some element type, or CUSTOM when the family has none for it.
      const auto mono = {ImageEncoding_MONO8,
                         ImageEncoding_MONO16,
                         ImageEncoding_MONO32,
                         ImageEncoding_MONO32F,
                         ImageEncoding_CUSTOM};
      const auto rgb = {
          ImageEncoding_RGB8, ImageEncoding_RGB16, ImageEncoding_RGB32F, ImageEncoding_CUSTOM};
      const auto rgba = {
          ImageEncoding_RGBA8, ImageEncoding_RGBA16, ImageEncoding_RGBA32F, ImageEncoding_CUSTOM};
      const auto bgr = {
          ImageEncoding_BGR8, ImageEncoding_BGR16, ImageEncoding_BGR32F, ImageEncoding_CUSTOM};
      const auto bgra = {
          ImageEncoding_BGRA8, ImageEncoding_BGRA16, ImageEncoding_BGRA32F, ImageEncoding_CUSTOM};
      output.preserves_field(
          input,
          field,
          {
              {ImageEncoding_MONO8, mono},
              {ImageEncoding_MONO16, mono},
              {ImageEncoding_MONO32, mono},
              {ImageEncoding_MONO32F, mono},
              {ImageEncoding_RGB8, rgb},
              {ImageEncoding_RGB16, rgb},
              {ImageEncoding_RGB32F, rgb},
              {ImageEncoding_RGBA8, rgba},
              {ImageEncoding_RGBA16, rgba},
              {ImageEncoding_RGBA32F, rgba},
              {ImageEncoding_BGR8, bgr},
              {ImageEncoding_BGR16, bgr},
              {ImageEncoding_BGR32F, bgr},
              {ImageEncoding_BGRA8, bgra},
              {ImageEncoding_BGRA16, bgra},
              {ImageEncoding_BGRA32F, bgra},
              {ImageEncoding_YUV32F, {ImageEncoding_YUV32F, ImageEncoding_CUSTOM}},
              {ImageEncoding_R8_G8_B8, {ImageEncoding_R8_G8_B8, ImageEncoding_CUSTOM}},
              {ImageEncoding_B8_G8_R8, {ImageEncoding_B8_G8_R8, ImageEncoding_CUSTOM}},
              {ImageEncoding_YUYV, {ImageEncoding_YUYV, ImageEncoding_CUSTOM}},
              {ImageEncoding_UYVY, {ImageEncoding_UYVY, ImageEncoding_CUSTOM}},
              {ImageEncoding_NV12, {ImageEncoding_NV12, ImageEncoding_CUSTOM}},
              {ImageEncoding_I420, {ImageEncoding_I420, ImageEncoding_CUSTOM}},
              {ImageEncoding_P010, {ImageEncoding_P010, ImageEncoding_CUSTOM}},
              {ImageEncoding_RGBA1010102, {ImageEncoding_RGBA1010102, ImageEncoding_CUSTOM}},
          });
      return;
    }
  }
}

// Declare the color space an operator's output emits. An operator whose values may change, by a
// Parameter-dependent amount, may also report it as unspecified.
template <typename Builder, typename InputT>
void preserve_image_color_space(Builder& output, const Input<InputT>& input,
                                const bool values_may_change) {
  using namespace holoscan::schema;  // NOLINT(google-build-using-namespace)
  const auto& field = ImageFields::color_space;
  if (!values_may_change) {
    output.preserves_field(input, field);
    return;
  }
  output.preserves_field(
      input,
      field,
      {
          {ColorSpace_SRGB, {ColorSpace_SRGB, ColorSpace_UNSPECIFIED}},
          {ColorSpace_REC601, {ColorSpace_REC601, ColorSpace_UNSPECIFIED}},
          {ColorSpace_REC709, {ColorSpace_REC709, ColorSpace_UNSPECIFIED}},
          {ColorSpace_REC2020, {ColorSpace_REC2020, ColorSpace_UNSPECIFIED}},
          {ColorSpace_REC2020_PQ, {ColorSpace_REC2020_PQ, ColorSpace_UNSPECIFIED}},
          {ColorSpace_REC2020_HLG, {ColorSpace_REC2020_HLG, ColorSpace_UNSPECIFIED}},
      });
}

}  // namespace holoscan::vision::detail
