// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>

#include <holoscan/core/parameter_schema.hpp>
#include <holoscan/sensor_io/sensor_schema_package.hpp>

namespace holoscan::vision {

/// @brief Select component order, packing and plane organization independently of element type.
enum class PixelLayout : std::uint8_t {
  kGRAY,         ///< One gray component.
  kRGB,          ///< Interleaved red, green, blue.
  kBGR,          ///< Interleaved blue, green, red.
  kRGBA,         ///< Interleaved red, green, blue, alpha.
  kBGRA,         ///< Interleaved blue, green, red, alpha.
  kYUV444,       ///< Interleaved full-resolution Y, U, V.
  kYUYV,         ///< Y, U, Y, V bytes per pair of pixels.
  kUYVY,         ///< U, Y, V, Y bytes per pair of pixels.
  kNV12,         ///< Y plane followed by interleaved U, V at half width and height.
  kI420,         ///< Y, U, V planes; chroma has half width and height.
  kP010,         ///< NV12 organization with 10-bit codes in bits 15–6 of U16 words.
  kRGBA1010102,  ///< Little-endian word: R bits 0–9, G 10–19, B 20–29, A 30–31.
};

/// @brief Select component storage; packed words have a fixed per-field interpretation.
enum class PixelElementType : std::uint8_t {
  kU8,        ///< Unsigned normalized 8-bit components.
  kU16,       ///< Unsigned normalized 16-bit components, including MSB-aligned 10/12-bit codes.
  kF32,       ///< Transfer-encoded normalized FP32 components (not linear-light RGB).
  kPacked32,  ///< One U32 word per RGBA1010102 pixel, not four scalar components.
};

/// @brief Describe a supported pixel representation without changing color-space identity.
///
/// RGB/BGR/RGBA/BGRA support U8, U16 and F32; GRAY supports U8/U16; YUV444 uses F32;
/// YUYV/UYVY/NV12/I420 use U8; P010 uses U16; RGBA1010102 uses kPacked32.
/// U16 admits 10, 12 or 16 significant bits (P010 requires 10). Zero denotes full width,
/// except P010 resolves to its fixed 10-bit precision. Packed RGBA1010102 admits zero or 10.
/// Generic 10/12-bit U16 is MSB-aligned, including alpha, with zero output padding bits.
/// Integer normalization divides the extracted code by its maximum. F32 RGB and gray are
/// normalized to [0, 1]. YUV uses the schema's color-range convention. Subsampled extents
/// round up; an odd final YUYV/UYVY macropixel repeats its final luma sample.
struct PixelFormat {
  PixelLayout layout{PixelLayout::kRGBA};                ///< Pixel organization.
  PixelElementType element_type{PixelElementType::kU8};  ///< Component or packed-word storage.
  std::uint8_t significant_bits{0};                      ///< Zero means full component width.
  schema::ColorRange color_range{schema::ColorRange_UNSPECIFIED};  ///< Required for YUV.
  /// Required for subsampled YUV; ignored for RGB and gray output.
  schema::ChromaLocation chroma_location{schema::ChromaLocation_UNSPECIFIED};

  /// @brief Compare the complete descriptor.
  bool operator==(const PixelFormat&) const = default;
};

namespace detail {

[[nodiscard]] inline bool rgb_pixel_layout(PixelLayout layout) noexcept {
  return layout == PixelLayout::kRGB || layout == PixelLayout::kBGR ||
         layout == PixelLayout::kRGBA || layout == PixelLayout::kBGRA ||
         layout == PixelLayout::kRGBA1010102;
}

// Shared by parameter validators and the planner's contextual diagnostics.
[[nodiscard]] inline const char* pixel_storage_error(const PixelFormat& format) noexcept {
  using L = PixelLayout;
  using T = PixelElementType;
  const auto type = format.element_type;
  if (type != T::kU8 && type != T::kU16 && type != T::kF32 && type != T::kPacked32) {
    return "Unsupported pixel element type";
  }
  const auto bits = format.significant_bits;
  if (format.layout == L::kP010 || format.layout == L::kRGBA1010102) {
    if (bits != 0 && bits != 10) {
      return "P010 and RGBA1010102 significant_bits must be 0 or 10";
    }
  } else if (bits != 0 && (type == T::kU16 ? (bits != 10 && bits != 12 && bits != 16)
                                           : bits != (type == T::kU8 ? 8 : 32))) {
    return "Unsupported significant_bits: U8 accepts 0 or 8; U16 accepts 0, 10, 12 or 16; "
           "F32 accepts 0 or 32";
  }
  if (rgb_pixel_layout(format.layout) && format.layout != L::kRGBA1010102) {
    return type == T::kPacked32 ? "Packed32 storage is exclusive to RGBA1010102" : nullptr;
  }
  switch (format.layout) {
    case L::kGRAY:
      return type == T::kU8 || type == T::kU16 ? nullptr : "GRAY requires U8 or U16";
    case L::kRGBA1010102:
      return type == T::kPacked32 ? nullptr : "RGBA1010102 requires Packed32 storage";
    case L::kYUV444:
      return type == T::kF32 ? nullptr : "YUV444 requires F32";
    case L::kP010:
    case L::kNV12:
    case L::kI420:
    case L::kYUYV:
    case L::kUYVY:
      return type == (format.layout == L::kP010 ? T::kU16 : T::kU8)
                 ? nullptr
                 : "Subsampled YUV element type contradicts its fixed storage contract";
    default:
      return "Unsupported pixel layout";
  }
}

[[nodiscard]] inline const char* pixel_yuv_metadata_error(const PixelFormat& format) noexcept {
  using L = PixelLayout;
  const bool subsampled = format.layout == L::kYUYV || format.layout == L::kUYVY ||
                          format.layout == L::kNV12 || format.layout == L::kI420 ||
                          format.layout == L::kP010;
  if ((subsampled || format.layout == L::kYUV444) &&
      format.color_range != schema::ColorRange_FULL &&
      format.color_range != schema::ColorRange_LIMITED) {
    return "requires explicit FULL or LIMITED YUV color_range";
  }
  if (subsampled && format.chroma_location != schema::ChromaLocation_CENTER &&
      format.chroma_location != schema::ChromaLocation_LEFT &&
      format.chroma_location != schema::ChromaLocation_TOP_LEFT) {
    return "requires explicit CENTER, LEFT or TOP_LEFT chroma_location";
  }
  return nullptr;
}

[[nodiscard]] inline bool valid_pixel_format(const PixelFormat& format) noexcept {
  return pixel_storage_error(format) == nullptr && pixel_yuv_metadata_error(format) == nullptr;
}

[[nodiscard]] inline bool valid_optional_rgb_pixel_format(
    const std::optional<PixelFormat>& format) noexcept {
  return !format || (rgb_pixel_layout(format->layout) && valid_pixel_format(*format));
}

[[nodiscard]] inline bool supported_output_color_space(const schema::ColorSpace& color) noexcept {
  return color == schema::ColorSpace_SRGB || color == schema::ColorSpace_REC709 ||
         color == schema::ColorSpace_REC2020 || color == schema::ColorSpace_REC2020_PQ ||
         color == schema::ColorSpace_REC2020_HLG;
}

// Valid-bit widths a converter may assume for a frame of unknown precision; zero declares
// nothing. The planner checks the declared width against the frame's element type.
[[nodiscard]] inline bool valid_declared_significant_bits(const std::uint8_t& bits) noexcept {
  return bits == 0 || bits == 8 || bits == 10 || bits == 12 || bits == 16 || bits == 32;
}

}  // namespace detail

HOLOSCAN_PARAM_SCHEMA(
    PixelFormat, holoscan::param_schema("holoscan.vision.PixelFormat", 1),
    holoscan::field<&PixelFormat::layout>("layout")
        .description("Pixel organization: gray, RGB/BGR with or without alpha, YUV 4:4:4, "
                     "packed or planar subsampled YUV, P010, or packed RGBA1010102.")
        .recompile_required()
        .enum_values({holoscan::param_enum_value("gray", PixelLayout::kGRAY),
                      holoscan::param_enum_value("rgb", PixelLayout::kRGB),
                      holoscan::param_enum_value("bgr", PixelLayout::kBGR),
                      holoscan::param_enum_value("rgba", PixelLayout::kRGBA),
                      holoscan::param_enum_value("bgra", PixelLayout::kBGRA),
                      holoscan::param_enum_value("yuv444", PixelLayout::kYUV444),
                      holoscan::param_enum_value("yuyv", PixelLayout::kYUYV),
                      holoscan::param_enum_value("uyvy", PixelLayout::kUYVY),
                      holoscan::param_enum_value("nv12", PixelLayout::kNV12),
                      holoscan::param_enum_value("i420", PixelLayout::kI420),
                      holoscan::param_enum_value("p010", PixelLayout::kP010),
                      holoscan::param_enum_value("rgba1010102", PixelLayout::kRGBA1010102)}),
    holoscan::field<&PixelFormat::element_type>("element_type")
        .description("Component storage: uint8, uint16 (including MSB-aligned 10/12-bit codes), "
                     "normalized float32, or one packed 32-bit word per pixel.")
        .recompile_required()
        .enum_values({holoscan::param_enum_value("uint8", PixelElementType::kU8),
                      holoscan::param_enum_value("uint16", PixelElementType::kU16),
                      holoscan::param_enum_value("float32", PixelElementType::kF32),
                      holoscan::param_enum_value("packed32", PixelElementType::kPacked32)}),
    holoscan::field<&PixelFormat::significant_bits>("significant_bits")
        .description("Valid bits per component; 0 means full width, except P010 resolves to 10. "
                     "uint16 accepts 10, 12 or 16; RGBA1010102 accepts 0 or 10.")
        .recompile_required(),
    holoscan::field<&PixelFormat::color_range>("color_range")
        .description("Quantization range of YUV codes (full or limited); required for YUV "
                     "layouts, ignored for RGB and gray.")
        .recompile_required()
        .enum_values({holoscan::param_enum_value("unspecified", schema::ColorRange_UNSPECIFIED),
                      holoscan::param_enum_value("full", schema::ColorRange_FULL),
                      holoscan::param_enum_value("limited", schema::ColorRange_LIMITED)}),
    holoscan::field<&PixelFormat::chroma_location>("chroma_location")
        .description("Chroma sample siting for subsampled YUV; required for YUYV, UYVY, NV12, "
                     "I420 and P010, ignored otherwise.")
        .recompile_required()
        .enum_values({holoscan::param_enum_value("unspecified", schema::ChromaLocation_UNSPECIFIED),
                      holoscan::param_enum_value("center", schema::ChromaLocation_CENTER),
                      holoscan::param_enum_value("left", schema::ChromaLocation_LEFT),
                      holoscan::param_enum_value("top_left", schema::ChromaLocation_TOP_LEFT)}));

}  // namespace holoscan::vision
