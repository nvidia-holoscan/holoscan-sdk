// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include <holoscan/sensor_io/image_metadata.hpp>

#include "conversion_plan.hpp"

namespace holoscan::vision::detail {
namespace {

using L = PixelLayout;
using T = PixelElementType;
using namespace holoscan::schema;

auto invalid(std::string message) {
  return make_unexpected(Error{ErrorCode::kInvalidArgument, std::move(message)});
}

bool hdr(ColorSpace color) {
  return color == ColorSpace_REC2020_PQ || color == ColorSpace_REC2020_HLG;
}

bool wide(ColorSpace color) {
  return color == ColorSpace_REC2020 || hdr(color);
}

expected<void, Error> validate_yuv(const PixelFormatInfo& info, std::string_view subject) {
  if (const auto* error = pixel_yuv_metadata_error(info.format)) {
    return invalid(std::string(subject) + " " + error);
  }
  return {};
}

// Diagnostic spelling of a schema enum: its generated name, or the raw value when out of range.
template <typename Enum>
std::string enum_label(Enum value, const char* (*name)(Enum)) {
  const std::string label = name(value);
  return label.empty() ? std::to_string(static_cast<int>(value)) : label;
}

// A declaration fills in only a field the frame leaves unspecified. A tagged frame keeps its own
// value, and a tag that contradicts the declaration is rejected naming both values: the policy
// stays explicit, since neither value can be verified against the pixels.
template <typename Enum>
expected<Enum, Error> declared_or_tagged(Enum tagged, Enum declared, Enum unspecified,
                                         std::string_view field, std::string_view parameter,
                                         const char* (*name)(Enum)) {
  if (declared == unspecified || tagged == unspecified) {
    return declared == unspecified ? tagged : declared;
  }
  if (tagged != declared) {
    return invalid("input Image." + std::string(field) + " " + enum_label(tagged, name) +
                   " disagrees with " + std::string(parameter) + " " + enum_label(declared, name));
  }
  return tagged;
}

// Unknown precision takes the declared width after checking it against the frame's storage. A
// known width must agree with the declaration, comparing zero as the container (or fixed-field)
// width so equivalent spellings do not conflict.
expected<std::uint8_t, Error> declared_or_tagged_bits(std::uint8_t tagged, std::uint8_t declared,
                                                      const PixelFormat& format) {
  if (declared == 0 || tagged == declared) {
    return tagged;
  }
  if (tagged == kUnknownImageSignificantBits) {
    PixelFormat probe = format;
    probe.significant_bits = declared;
    if (const auto* error = pixel_storage_error(probe)) {
      return invalid("input_significant_bits " + std::to_string(declared) +
                     " does not fit the input Image encoding: " + error);
    }
    return declared;
  }
  const bool fixed_field = format.layout == L::kP010 || format.layout == L::kRGBA1010102;
  const int full_width = fixed_field                      ? 10
                         : format.element_type == T::kU8  ? 8
                         : format.element_type == T::kU16 ? 16
                                                          : 32;
  if ((tagged == 0 ? full_width : tagged) != declared) {
    return invalid("input Image.significant_bits " + std::to_string(tagged) +
                   " disagrees with input_significant_bits " + std::to_string(declared));
  }
  return tagged;
}

expected<ColorSpace, Error> resolve_color_space(const ImageT& image,
                                                const DeclaredInput& declared) {
  return declared_or_tagged(image.color_space,
                            declared.color_space,
                            ColorSpace_UNSPECIFIED,
                            "color_space",
                            "input_color_space",
                            EnumNameColorSpace);
}

// Geometry uses uint64 before arithmetic; row strides must remain representable by
// ImagePlaneLayout.
expected<std::uint64_t, Error> layout_image(const PixelFormatInfo& info, int width, int height,
                                            ConversionImage& view) {
  if (width <= 0 || height <= 0) {
    return invalid("Pixel conversion requires positive image dimensions");
  }
  view.width = width;
  view.height = height;
  view.layout = info.format.layout;
  view.type = info.format.element_type;
  view.bits = info.bits;
  view.range = info.format.color_range;
  view.chroma = info.format.chroma_location;
  const auto w = static_cast<std::uint64_t>(width);
  const auto h = static_cast<std::uint64_t>(height);
  if (info.planes == 1) {
    view.strides[0] =
        info.subsample_x == 2 ? ((w + 1) / 2) * 4 : w * info.channels * info.element_bytes;
  } else {
    view.strides[0] = w * info.element_bytes;
    view.strides[1] = ((w + 1) / 2) * (info.planes == 2 ? 2 : 1) * info.element_bytes;
    view.strides[2] = view.strides[1];
  }
  std::uint64_t bytes = 0;
  for (int plane = 0; plane < info.planes; ++plane) {
    if (view.strides[plane] > std::numeric_limits<std::uint32_t>::max()) {
      return invalid("Pixel conversion row stride exceeds ImagePlaneLayout capacity");
    }
    view.offsets[plane] = bytes;
    const auto rows = plane == 0 ? h : (h + 1) / 2;
    const auto plane_bytes = rows * view.strides[plane];
    if (plane_bytes > static_cast<std::uint64_t>(INT64_MAX) - bytes) {
      return invalid("Pixel conversion image span exceeds tensor capacity");
    }
    bytes += plane_bytes;
  }
  return bytes;
}

expected<ConversionImage, Error> input_image(const ImageT& image, const PixelFormatInfo& info) {
  if (!image.data || !image.data->data() || image.data->device().device_type != kDLCUDA) {
    return invalid("Pixel conversion requires CUDA device Image.data");
  }
  ConversionImage view;
  auto packed_bytes = layout_image(info, image.width, image.height, view);
  if (!packed_bytes) {
    return make_unexpected(packed_bytes.error());
  }
  const auto shape = image.data->shape_span();
  const auto dl_strides = image.data->dlpack_strides_span();
  const auto dtype = image.data->dtype();
  const bool opaque = dtype.code == kDLUInt && dtype.bits == 8 && dtype.lanes == 1;
  const auto expected_code = info.format.element_type == T::kF32 ? kDLFloat : kDLUInt;
  if (dtype.lanes != 1 ||
      (!opaque && (dtype.code != expected_code || dtype.bits != 8 * info.element_bytes))) {
    return invalid("Pixel conversion tensor dtype contradicts image encoding");
  }
  if (shape.empty() || shape.size() > 3 ||
      (!dl_strides.empty() && dl_strides.size() != shape.size())) {
    return invalid("Pixel conversion accepts one frame as a flat, row-array or HWC tensor");
  }
  std::array<std::uint64_t, 3> strides{};
  std::uint64_t span = dtype.bits / 8;
  std::uint64_t contiguous = span;
  for (std::size_t i = shape.size(); i-- > 0;) {
    if (shape[i] <= 0 || (!dl_strides.empty() && dl_strides[i] <= 0)) {
      return invalid("Pixel conversion requires positive tensor extents and strides");
    }
    if (!dl_strides.empty() &&
        static_cast<std::uint64_t>(dl_strides[i]) > UINT64_MAX / (dtype.bits / 8)) {
      return invalid("Pixel conversion tensor stride overflows");
    }
    strides[i] = dl_strides.empty() ? contiguous
                                    : static_cast<std::uint64_t>(dl_strides[i]) * (dtype.bits / 8);
    if (strides[i] < span || static_cast<std::uint64_t>(shape[i]) > INT64_MAX / strides[i]) {
      return invalid("Pixel conversion tensor strides overlap or overflow");
    }
    span += (shape[i] - 1) * strides[i];
    contiguous = strides[i] * shape[i];
  }
  view.data = image.data->data();
  if (reinterpret_cast<std::uintptr_t>(view.data) % info.element_bytes != 0) {
    return invalid("Pixel conversion tensor base is not component-aligned");
  }
  if (info.planes > 1) {
    if (!image.data->is_contiguous() ||
        image.plane_layouts.size() != static_cast<std::size_t>(info.planes)) {
      return invalid("Multi-planar conversion requires a contiguous backing and all plane layouts");
    }
    for (int plane = 0; plane < info.planes; ++plane) {
      const auto& layout = image.plane_layouts[plane];
      const auto rows = plane == 0 ? static_cast<std::uint64_t>(image.height)
                                   : (static_cast<std::uint64_t>(image.height) + 1) / 2;
      const auto required = (rows - 1) * layout.row_stride_bytes() + view.strides[plane];
      if (layout.row_stride_bytes() < view.strides[plane] || layout.size_bytes() < required ||
          layout.offset_bytes() > span || layout.size_bytes() > span - layout.offset_bytes() ||
          layout.offset_bytes() % info.element_bytes != 0 ||
          layout.row_stride_bytes() % info.element_bytes != 0) {
        return invalid("Pixel conversion plane is undersized, unaligned or outside its tensor");
      }
      for (int previous = 0; previous < plane; ++previous) {
        const auto& other = image.plane_layouts[previous];
        if (layout.offset_bytes() < other.offset_bytes() + other.size_bytes() &&
            other.offset_bytes() < layout.offset_bytes() + layout.size_bytes()) {
          return invalid("Pixel conversion planes overlap");
        }
      }
      view.offsets[plane] = layout.offset_bytes();
      view.strides[plane] = layout.row_stride_bytes();
    }
  } else {
    if (!image.plane_layouts.empty()) {
      return invalid("Single-plane conversion uses tensor strides, not plane_layouts");
    }
    if (shape.size() == 1) {
      if (strides[0] != dtype.bits / 8 || span < *packed_bytes) {
        return invalid("Pixel conversion flat tensor cannot address the packed frame");
      }
    } else {
      const auto row_bytes = view.strides[0];
      if (shape.size() == 3) {
        const auto macropixels = (static_cast<std::int64_t>(image.width) + 1) / 2;
        // Match HolovizOp and TensorPreprocessorOp's HWC convention for packed 4:2:2.
        const bool shape_matches = info.subsample_x == 2
                                       ? ((shape[1] == 2 * macropixels && shape[2] == 2) ||
                                          (shape[1] == macropixels && shape[2] == 4))
                                       : (shape[1] == image.width && shape[2] == info.channels);
        if (!shape_matches || dtype.code != expected_code || dtype.bits != 8 * info.element_bytes) {
          return invalid(
              "Pixel conversion HWC tensor width, channels or dtype contradicts encoding");
        }
      }
      const auto row_span = strides[1] * (shape[1] - 1) +
                            (shape.size() == 3 ? strides[2] * (shape[2] - 1) : 0) + dtype.bits / 8;
      if (shape[0] != image.height || strides[0] < row_bytes || row_span != row_bytes ||
          strides[shape.size() - 1] != dtype.bits / 8 ||
          (shape.size() == 3 && strides[1] != static_cast<std::uint64_t>(shape[2]) * strides[2])) {
        return invalid("Pixel conversion tensor rows must match tightly packed image components");
      }
      if (strides[0] > UINT32_MAX || strides[0] % info.element_bytes != 0) {
        return invalid("Pixel conversion row stride is unaligned or unrepresentable");
      }
      view.strides[0] = strides[0];
    }
  }
  return view;
}

}  // namespace

expected<PixelFormatInfo, Error> describe_pixel_format(PixelFormat format) {
  PixelFormatInfo info;
  info.format = format;
  const auto type = format.element_type;
  if (const auto* error = pixel_storage_error(format)) {
    return invalid(std::string(error) +
                   " (significant_bits=" + std::to_string(format.significant_bits) + ")");
  }
  info.element_bytes = type == T::kU8 ? 1 : (type == T::kU16 ? 2 : 4);
  info.bits = format.significant_bits == 0 ? info.element_bytes * 8 : format.significant_bits;
  if (format.layout == L::kP010 || format.layout == L::kRGBA1010102) {
    info.bits = 10;
  }
  if (rgb_pixel_layout(format.layout) && format.layout != L::kRGBA1010102) {
    info.channels = format.layout == L::kRGB || format.layout == L::kBGR ? 3 : 4;
    switch (format.layout) {
      case L::kRGB:
        info.encoding = type == T::kU8    ? ImageEncoding_RGB8
                        : type == T::kU16 ? ImageEncoding_RGB16
                                          : ImageEncoding_RGB32F;
        break;
      case L::kBGR:
        info.encoding = type == T::kU8    ? ImageEncoding_BGR8
                        : type == T::kU16 ? ImageEncoding_BGR16
                                          : ImageEncoding_BGR32F;
        break;
      case L::kRGBA:
        info.encoding = type == T::kU8    ? ImageEncoding_RGBA8
                        : type == T::kU16 ? ImageEncoding_RGBA16
                                          : ImageEncoding_RGBA32F;
        break;
      case L::kBGRA:
        info.encoding = type == T::kU8    ? ImageEncoding_BGRA8
                        : type == T::kU16 ? ImageEncoding_BGRA16
                                          : ImageEncoding_BGRA32F;
        break;
      default:
        break;
    }
    return info;
  }
  switch (format.layout) {
    case L::kGRAY:
      info.channels = 1;
      info.encoding = type == T::kU8 ? ImageEncoding_MONO8 : ImageEncoding_MONO16;
      break;
    case L::kRGBA1010102:
      info.channels = 1;
      info.encoding = ImageEncoding_RGBA1010102;
      break;
    case L::kYUV444:
      info.channels = 3;
      info.encoding = ImageEncoding_YUV32F;
      info.yuv = true;
      break;
    case L::kP010:
    case L::kNV12:
    case L::kI420:
    case L::kYUYV:
    case L::kUYVY:
      info.channels = 1;
      info.yuv = true;
      info.subsample_x = 2;
      info.subsample_y = format.layout == L::kYUYV || format.layout == L::kUYVY ? 1 : 2;
      info.planes = info.subsample_y == 1 ? 1 : (format.layout == L::kI420 ? 3 : 2);
      switch (format.layout) {
        case L::kP010:
          info.encoding = ImageEncoding_P010;
          break;
        case L::kNV12:
          info.encoding = ImageEncoding_NV12;
          break;
        case L::kI420:
          info.encoding = ImageEncoding_I420;
          break;
        case L::kYUYV:
          info.encoding = ImageEncoding_YUYV;
          break;
        default:
          info.encoding = ImageEncoding_UYVY;
          break;
      }
      break;
    default:
      return invalid("Unsupported pixel layout");
  }
  return info;
}

expected<PixelFormat, Error> image_pixel_format(const schema::ImageT& image,
                                                const DeclaredInput& declared) {
  PixelFormat format;
  switch (image.encoding) {
    case ImageEncoding_RGB8:
      format = {L::kRGB, T::kU8};
      break;
    case ImageEncoding_BGR8:
      format = {L::kBGR, T::kU8};
      break;
    case ImageEncoding_RGBA8:
      format = {L::kRGBA, T::kU8};
      break;
    case ImageEncoding_BGRA8:
      format = {L::kBGRA, T::kU8};
      break;
    case ImageEncoding_RGB16:
      format = {L::kRGB, T::kU16};
      break;
    case ImageEncoding_BGR16:
      format = {L::kBGR, T::kU16};
      break;
    case ImageEncoding_RGBA16:
      format = {L::kRGBA, T::kU16};
      break;
    case ImageEncoding_BGRA16:
      format = {L::kBGRA, T::kU16};
      break;
    case ImageEncoding_RGB32F:
      format = {L::kRGB, T::kF32};
      break;
    case ImageEncoding_BGR32F:
      format = {L::kBGR, T::kF32};
      break;
    case ImageEncoding_RGBA32F:
      format = {L::kRGBA, T::kF32};
      break;
    case ImageEncoding_BGRA32F:
      format = {L::kBGRA, T::kF32};
      break;
    case ImageEncoding_MONO8:
      format = {L::kGRAY, T::kU8};
      break;
    case ImageEncoding_MONO16:
      format = {L::kGRAY, T::kU16};
      break;
    case ImageEncoding_YUV32F:
      format = {L::kYUV444, T::kF32};
      break;
    case ImageEncoding_YUYV:
      format = {L::kYUYV, T::kU8};
      break;
    case ImageEncoding_UYVY:
      format = {L::kUYVY, T::kU8};
      break;
    case ImageEncoding_NV12:
      format = {L::kNV12, T::kU8};
      break;
    case ImageEncoding_I420:
      format = {L::kI420, T::kU8};
      break;
    case ImageEncoding_P010:
      format = {L::kP010, T::kU16};
      break;
    case ImageEncoding_RGBA1010102:
      format = {L::kRGBA1010102, T::kPacked32};
      break;
    default:
      return invalid("input Image.encoding is unsupported by pixel/color conversion");
  }
  auto bits = declared_or_tagged_bits(image.significant_bits, declared.significant_bits, format);
  if (!bits) {
    return make_unexpected(bits.error());
  }
  format.significant_bits = *bits;
  if (format.significant_bits == schema::kUnknownImageSignificantBits) {
    // A value-changing scalar transform publishes unknown precision. That leaves an 8-bit or
    // fixed-field representation unambiguous, since U8 codes span the byte and P010 and
    // RGBA1010102 define their own fields, but a U16 width or F32 normalization cannot be
    // recovered from the storage, so those sources must declare it upstream or through
    // input_significant_bits.
    const bool fixed_width = format.element_type == T::kU8 || format.element_type == T::kPacked32 ||
                             format.layout == L::kP010;
    if (!fixed_width) {
      return invalid(
          "input Image.significant_bits is kUnknownImageSignificantBits (255): the valid-bit "
          "width of U16 codes or the normalization of F32 samples cannot be established and "
          "must be declared upstream or through input_significant_bits");
    }
    format.significant_bits = 0;
  }
  auto range = declared_or_tagged(image.color_range,
                                  declared.color_range,
                                  ColorRange_UNSPECIFIED,
                                  "color_range",
                                  "input_color_range",
                                  EnumNameColorRange);
  if (!range) {
    return make_unexpected(range.error());
  }
  auto siting = declared_or_tagged(image.chroma_location,
                                   declared.chroma_location,
                                   ChromaLocation_UNSPECIFIED,
                                   "chroma_location",
                                   "input_chroma_location",
                                   EnumNameChromaLocation);
  if (!siting) {
    return make_unexpected(siting.error());
  }
  format.color_range = *range;
  format.chroma_location = *siting;
  return format;
}

expected<ConversionPlan, Error> make_pixel_plan(const schema::ImageT& image, PixelFormat output,
                                                float alpha, const DeclaredInput& declared) {
  if (!std::isfinite(alpha) || alpha < 0.F || alpha > 1.F) {
    return invalid("Inserted alpha must be finite and in [0, 1]");
  }
  auto color_space = resolve_color_space(image, declared);
  if (!color_space) {
    return make_unexpected(color_space.error());
  }
  auto format = image_pixel_format(image, declared);
  if (!format) {
    return make_unexpected(format.error());
  }
  auto source_info = describe_pixel_format(*format);
  auto output_info = describe_pixel_format(output);
  if (!source_info) {
    return invalid("input Image: " + source_info.error().message);
  }
  if (!output_info) {
    return invalid("output_format parameter: " + output_info.error().message);
  }
  auto valid_source = validate_yuv(*source_info, "input Image");
  if (!valid_source) {
    return make_unexpected(valid_source.error());
  }
  auto valid_output = validate_yuv(*output_info, "output_format parameter");
  if (!valid_output) {
    return make_unexpected(valid_output.error());
  }
  ConversionPlan plan;
  plan.color.source = *color_space;
  const bool needs_coefficients =
      (rgb_pixel_layout(format->layout) && (output_info->yuv || output.layout == L::kGRAY)) ||
      (source_info->yuv && rgb_pixel_layout(output.layout));
  if (needs_coefficients) {
    switch (*color_space) {
      case ColorSpace_REC601:
        plan.luma = LumaCoefficients::kRec601;
        plan.kr = 0.299F;
        plan.kb = 0.114F;
        break;
      case ColorSpace_SRGB:
      case ColorSpace_REC709:
        break;
      case ColorSpace_REC2020:
      case ColorSpace_REC2020_PQ:
      case ColorSpace_REC2020_HLG:
        plan.luma = LumaCoefficients::kRec2020;
        plan.kr = 0.2627F;
        plan.kb = 0.0593F;
        break;
      default:
        return invalid(
            "RGB(A) to YUV/gray and YUV to RGB(A) conversion requires input "
            "Image.color_space REC601, SRGB, REC709, REC2020, REC2020_PQ or REC2020_HLG");
    }
  }
  auto source = input_image(image, *source_info);
  if (!source) {
    return make_unexpected(source.error());
  }
  plan.source = *source;
  plan.output = *output_info;
  plan.alpha = alpha;
  auto bytes = layout_image(*output_info, image.width, image.height, plan.destination);
  if (!bytes) {
    return make_unexpected(bytes.error());
  }
  plan.bytes = *bytes;
  plan.dtype = {static_cast<std::uint8_t>(output.element_type == T::kF32 ? kDLFloat : kDLUInt),
                static_cast<std::uint8_t>(output_info->element_bytes * 8),
                1};
  if (output_info->planes > 1) {
    plan.rank = 1;
    // layout_image bounds the byte span to INT64_MAX before computing the element count.
    plan.shape[0] = static_cast<std::int64_t>(plan.bytes / output_info->element_bytes);
  } else if (output.layout == L::kRGBA1010102) {
    plan.rank = 2;
    plan.shape = {image.height, image.width, 0};
  } else {
    plan.rank = 3;
    plan.shape = {image.height,
                  output_info->subsample_x == 2
                      ? 2 * ((static_cast<std::int64_t>(image.width) + 1) / 2)
                      : image.width,
                  output_info->subsample_x == 2 ? 2 : output_info->channels};
  }
  return plan;
}

expected<void, Error> validate_color_luminance(schema::ColorSpace source,
                                               const ColorSpaceConverterOpParams& params) {
  if (!std::isfinite(params.reference_white_nits) || params.reference_white_nits < 0.F ||
      params.reference_white_nits > 10000.F) {
    return invalid("reference_white_nits must be in [0, 10000] cd/m²; zero denotes missing");
  }
  if (!std::isfinite(params.hlg_peak_nits) || params.hlg_peak_nits < 0.F ||
      params.hlg_peak_nits > 10000.F) {
    return invalid("hlg_peak_nits must be in [0, 10000] cd/m²; zero denotes missing");
  }
  if (!std::isfinite(params.hlg_system_gamma) || params.hlg_system_gamma < 0.F) {
    return invalid("hlg_system_gamma must be finite and nonnegative; zero denotes missing");
  }
  if (params.sdr_reference != SDRReference::kScene &&
      params.sdr_reference != SDRReference::kDisplay) {
    return invalid("sdr_reference must be scene or display");
  }
  const auto destination = params.output_color_space;
  // Same-space conversion bypasses the luminance arithmetic, and an undeclared source cannot
  // establish which requirements apply until a frame arrives.
  if (source == ColorSpace_UNSPECIFIED || source == destination) {
    return {};
  }
  if (hdr(source) != hdr(destination) &&
      (params.reference_white_nits <= 0.F || params.reference_white_nits > 10000.F)) {
    return invalid("SDR/HDR conversion requires reference_white_nits in (0, 10000] cd/m²");
  }
  if ((source == ColorSpace_REC2020_HLG || destination == ColorSpace_REC2020_HLG) &&
      (params.hlg_peak_nits <= 0.F || params.hlg_peak_nits > 10000.F ||
       params.hlg_system_gamma <= 0.F)) {
    return invalid(
        "HLG conversion requires hlg_peak_nits in (0, 10000] and positive hlg_system_gamma");
  }
  return {};
}

expected<ConversionPlan, Error> make_color_plan(const schema::ImageT& image,
                                                const ColorSpaceConverterOpParams& params) {
  const DeclaredInput declared{.color_space = params.input_color_space,
                               .significant_bits = params.input_significant_bits};
  auto source_color = resolve_color_space(image, declared);
  if (!source_color) {
    return make_unexpected(source_color.error());
  }
  if (!supported_output_color_space(*source_color)) {
    return invalid(
        "input Image.color_space must be SRGB, REC709, REC2020, REC2020_PQ or REC2020_HLG");
  }
  if (!supported_output_color_space(params.output_color_space)) {
    return invalid(
        "output_color_space must be set to SRGB, REC709, REC2020, REC2020_PQ or "
        "REC2020_HLG");
  }
  auto luminance = validate_color_luminance(*source_color, params);
  if (!luminance) {
    return make_unexpected(luminance.error());
  }
  auto source = image_pixel_format(image, declared);
  if (!source) {
    return make_unexpected(source.error());
  }
  const auto destination = params.output_format.value_or(*source);
  if (!rgb_pixel_layout(source->layout)) {
    return invalid(
        "ColorSpaceConverterOp input Image must be RGB(A); "
        "compose a pixel converter for YUV or gray");
  }
  if (!rgb_pixel_layout(destination.layout)) {
    return invalid(
        "ColorSpaceConverterOp output_format must be RGB(A); "
        "compose a pixel converter for YUV or gray");
  }
  auto plan = make_pixel_plan(image, destination, params.alpha, declared);
  if (!plan) {
    return plan;
  }
  auto& color = plan->color;
  color.source = *source_color;
  color.destination = params.output_color_space;
  color.enabled = color.source != color.destination;
  if (!color.enabled) {
    return plan;
  }
  if (hdr(color.source) != hdr(color.destination)) {
    color.reference_white = params.reference_white_nits;
    // The convention only has meaning against PQ/HLG's absolute luminance; SDR pairs keep the
    // relative OETF arithmetic and their FP32 fast path.
    color.display_referred_sdr = params.sdr_reference == SDRReference::kDisplay;
  }
  if (color.source == ColorSpace_REC2020_HLG || color.destination == ColorSpace_REC2020_HLG) {
    color.hlg_peak = params.hlg_peak_nits;
    color.hlg_gamma = params.hlg_system_gamma;
  }
  if (wide(color.source) != wide(color.destination)) {
    constexpr double to_wide[]{0.62740389593469903,
                               0.3292830383778837,
                               0.043313065687417204,
                               0.069097289358232103,
                               0.91954039507545915,
                               0.011362315566309174,
                               0.016391438875150228,
                               0.088013307877225763,
                               0.8955952532476239};
    constexpr double to_narrow[]{1.6604910021084347,
                                 -0.58764113878854918,
                                 -0.072849863319884828,
                                 -0.12455047452159074,
                                 1.1328998971259594,
                                 -0.0083494226043695149,
                                 -0.018150763354905206,
                                 -0.10057889800800739,
                                 1.118729661362913};
    const auto* matrix = wide(color.destination) ? to_wide : to_narrow;
    for (int i = 0; i < 9; ++i) {
      color.matrix[i] = static_cast<float>(matrix[i]);
      color.matrix_residual[i] = static_cast<float>(matrix[i] - color.matrix[i]);
    }
  }
  return plan;
}

void update_conversion_metadata(schema::ImageT& image, const ConversionPlan& plan) {
  image.encoding = plan.output.encoding;
  // Every component was normalized into the destination representation, so publish that
  // representation's valid-bit width: it is what a consumer needs to decode the codes. It bounds
  // the information carried from the source without certifying it; the scalar transforms'
  // unknown-precision rule does not apply because their unscaled casts leave the code range open.
  // Canonical spelling: zero for a full container and 10 for both fixed-field formats, so equal
  // representations compare equal downstream.
  const bool fixed_field =
      plan.output.format.layout == L::kP010 || plan.output.format.layout == L::kRGBA1010102;
  image.significant_bits =
      fixed_field ? 10
                  : (plan.output.format.significant_bits == plan.output.element_bytes * 8
                         ? 0
                         : plan.output.format.significant_bits);
  image.color_range = plan.output.yuv ? plan.output.format.color_range : ColorRange_UNSPECIFIED;
  image.chroma_location =
      plan.output.subsample_x > 1 ? plan.output.format.chroma_location : ChromaLocation_UNSPECIFIED;
  image.plane_layouts.clear();
  constexpr int kPlaneCapacity = std::extent_v<decltype(ConversionImage::offsets)>;
  for (int plane = 0;
       plan.output.planes > 1 && plane < plan.output.planes && plane < kPlaneCapacity;
       ++plane) {
    const auto rows = plane == 0 ? static_cast<std::uint64_t>(image.height)
                                 : (static_cast<std::uint64_t>(image.height) + 1) / 2;
    image.plane_layouts.emplace_back(plan.destination.offsets[plane],
                                     static_cast<std::uint32_t>(plan.destination.strides[plane]),
                                     rows * plan.destination.strides[plane]);
  }
  if (plan.color.destination != ColorSpace_UNSPECIFIED) {
    image.color_space = plan.color.destination;
  } else if (plan.color.source != ColorSpace_UNSPECIFIED) {
    // Pixel conversion preserves color-space identity; a declared input color space becomes
    // part of the published identity so downstream consumers need no second declaration.
    image.color_space = plan.color.source;
  }
}

expected<std::uint64_t, Error> pixel_capacity_factor(PixelFormat format) {
  auto info = describe_pixel_format(format);
  if (!info) {
    return make_unexpected(info.error());
  }
  // Every input pixel occupies at least one byte. Include complete edge cells for 1x1 images.
  if (info->planes > 1) {
    return static_cast<std::uint64_t>(3 * info->element_bytes);
  }
  if (info->subsample_x == 2) {
    return 4U;
  }
  return static_cast<std::uint64_t>(info->channels * info->element_bytes);
}

}  // namespace holoscan::vision::detail
