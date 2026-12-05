// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <vector>

#include <holoscan/core/schema_field_expression.hpp>

#include "conversion_plan.hpp"

namespace holoscan::vision::detail {

inline std::optional<std::vector<schema::ImageEncoding>> output_encoding(
    const PixelFormat& format) {
  const auto description = describe_pixel_format(format);
  if (!description)
    return std::vector<schema::ImageEncoding>{};
  return std::vector{description->encoding};
}

inline std::optional<std::vector<schema::ImageEncoding>> optional_output_encoding(
    const std::optional<PixelFormat>& format) {
  return format ? output_encoding(*format) : std::nullopt;
}

inline std::optional<std::vector<schema::ColorSpace>> declared_input_color_space(
    schema::ColorSpace color_space) {
  return color_space == schema::ColorSpace_UNSPECIFIED ? std::nullopt
                                                       : std::optional{std::vector{color_space}};
}

template <auto Projector, auto Member>
auto encoding_from_parameter(std::string_view identity, ParamRef<Member> reference) {
  using namespace schema;
  return parameter_projected_field<Projector>(
      identity, reference, {ImageEncoding_MONO8,  ImageEncoding_MONO16,  ImageEncoding_RGB8,
                            ImageEncoding_RGB16,  ImageEncoding_RGB32F,  ImageEncoding_BGR8,
                            ImageEncoding_BGR16,  ImageEncoding_BGR32F,  ImageEncoding_RGBA8,
                            ImageEncoding_RGBA16, ImageEncoding_RGBA32F, ImageEncoding_BGRA8,
                            ImageEncoding_BGRA16, ImageEncoding_BGRA32F, ImageEncoding_RGBA1010102,
                            ImageEncoding_YUV32F, ImageEncoding_NV12,    ImageEncoding_I420,
                            ImageEncoding_P010,   ImageEncoding_YUYV,    ImageEncoding_UYVY});
}

}  // namespace holoscan::vision::detail
