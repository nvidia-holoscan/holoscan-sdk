// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>

#include <holoscan/vision/color_space_converter_op.hpp>

#include "conversion_kernel.hpp"

namespace holoscan::vision::detail {

struct PixelFormatInfo {
  PixelFormat format{};
  schema::ImageEncoding encoding{};
  int bits{};
  int channels{};
  int element_bytes{};
  int planes{1};
  int subsample_x{1};
  int subsample_y{1};
  bool yuv{};
};

enum class LumaCoefficients : std::uint8_t { kRec709, kRec601, kRec2020 };

// Metadata a converter declares for frames whose Image leaves a field unspecified or its
// precision unknown. An unspecified or zero member declares nothing.
struct DeclaredInput {
  schema::ColorSpace color_space{schema::ColorSpace_UNSPECIFIED};
  schema::ColorRange color_range{schema::ColorRange_UNSPECIFIED};
  schema::ChromaLocation chroma_location{schema::ChromaLocation_UNSPECIFIED};
  std::uint8_t significant_bits{0};
};

// color.source carries the resolved source color space for every plan so the output publishes a
// declared color space; color.enabled stays false for pixel plans.
struct ConversionPlan {
  ConversionImage source{};
  ConversionImage destination{};
  PixelFormatInfo output{};
  std::array<std::int64_t, 3> shape{};
  std::uint32_t rank{};
  DLDataType dtype{};
  std::uint64_t bytes{};
  float alpha{1.F};
  LumaCoefficients luma{LumaCoefficients::kRec709};
  float kr{0.2126F};
  float kb{0.0722F};
  ColorTransform color{};
};

[[nodiscard]] expected<PixelFormatInfo, Error> describe_pixel_format(PixelFormat format);
[[nodiscard]] expected<PixelFormat, Error> image_pixel_format(const schema::ImageT& image,
                                                              const DeclaredInput& declared = {});
[[nodiscard]] expected<ConversionPlan, Error> make_pixel_plan(const schema::ImageT& image,
                                                              PixelFormat output, float alpha,
                                                              const DeclaredInput& declared = {});
[[nodiscard]] expected<ConversionPlan, Error> make_color_plan(
    const schema::ImageT& image, const ColorSpaceConverterOpParams& params);
// Check the luminance parameters a conversion from source to params.output_color_space needs,
// after the scalar range checks every configuration must pass. ColorSpaceConverterOp::start()
// calls it with the declared input color space so a configuration that every frame would reject
// fails before resources are prepared; make_color_plan() calls it with the resolved source. An
// unspecified source leaves the requirements to the frame.
[[nodiscard]] expected<void, Error> validate_color_luminance(
    schema::ColorSpace source, const ColorSpaceConverterOpParams& params);
void update_conversion_metadata(schema::ImageT& image, const ConversionPlan& plan);
[[nodiscard]] expected<std::uint64_t, Error> pixel_capacity_factor(PixelFormat format);

}  // namespace holoscan::vision::detail
