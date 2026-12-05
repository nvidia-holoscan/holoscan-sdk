// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cmath>
#include <cstdint>

#include <cuda_runtime.h>

#include "conversion_kernel.hpp"

namespace holoscan::vision::detail {
namespace {

using L = PixelLayout;
using T = PixelElementType;
using namespace holoscan::schema;

__device__ float unit(float v) {
  // fmax maps NaN to zero, and infinities saturate predictably.
  return fminf(1.F, fmaxf(0.F, v));
}

__device__ bool yuv(L layout) {
  return layout == L::kYUV444 || layout == L::kYUYV || layout == L::kUYVY || layout == L::kNV12 ||
         layout == L::kI420 || layout == L::kP010;
}

__device__ bool subsampled(L layout) {
  return yuv(layout) && layout != L::kYUV444;
}

__device__ int vertical_subsampling(L layout) {
  return layout == L::kNV12 || layout == L::kI420 || layout == L::kP010 ? 2 : 1;
}

__device__ int channels(L layout) {
  return layout == L::kRGBA || layout == L::kBGRA ? 4 : layout == L::kGRAY ? 1 : 3;
}

__device__ const unsigned char* row(const ConversionImage& image, int plane, int y) {
  return static_cast<const unsigned char*>(image.data) + image.offsets[plane] +
         static_cast<std::uint64_t>(y) * image.strides[plane];
}

__device__ float load(const ConversionImage& image, int plane, std::uint64_t x, int y) {
  const auto* data = row(image, plane, y);
  if (image.type == T::kF32) {
    return unit(reinterpret_cast<const float*>(data)[x]);
  }
  if (image.type == T::kU16) {
    return static_cast<float>(reinterpret_cast<const unsigned short*>(data)[x] >>
                              (16 - image.bits)) /
           static_cast<float>((1U << image.bits) - 1);
  }
  return data[x] / 255.F;
}

__device__ void store(const ConversionImage& image, int plane, std::uint64_t x, int y,
                      float value) {
  auto* data = const_cast<unsigned char*>(row(image, plane, y));
  value = unit(value);
  if (image.type == T::kF32) {
    reinterpret_cast<float*>(data)[x] = value;
  } else if (image.type == T::kU16) {
    const auto code = static_cast<unsigned>(floorf(value * ((1U << image.bits) - 1) + 0.5F));
    reinterpret_cast<unsigned short*>(data)[x] =
        static_cast<unsigned short>(code << (16 - image.bits));
  } else {
    data[x] = static_cast<unsigned char>(floorf(value * 255.F + 0.5F));
  }
}

// Y is normalized to [0,1], and chroma is signed about zero before RGB matrix arithmetic.
__device__ float decode_yuv(float code, const ConversionImage& image, bool chroma) {
  const float maximum = image.type == T::kF32 ? 255.F : static_cast<float>((1U << image.bits) - 1);
  const float scale = image.type == T::kF32 ? 1.F : static_cast<float>(1U << (image.bits - 8));
  if (image.range == ColorRange_LIMITED) {
    return (code * maximum - (chroma ? 128.F : 16.F) * scale) / ((chroma ? 224.F : 219.F) * scale);
  }
  return chroma ? code - (image.type == T::kF32 ? 0.5F : (128.F * scale / maximum)) : code;
}

__device__ float encode_yuv(float value, const ConversionImage& image, bool chroma) {
  const float maximum = image.type == T::kF32 ? 255.F : static_cast<float>((1U << image.bits) - 1);
  const float scale = image.type == T::kF32 ? 1.F : static_cast<float>(1U << (image.bits - 8));
  if (image.range == ColorRange_LIMITED) {
    return ((chroma ? 128.F : 16.F) + (chroma ? 224.F : 219.F) * value) * scale / maximum;
  }
  return chroma ? value + (image.type == T::kF32 ? 0.5F : 128.F * scale / maximum) : value;
}

// Chroma lattice extent as (columns, rows); odd image dimensions round up.
__device__ int2 chroma_extent(const ConversionImage& image) {
  const int sy = vertical_subsampling(image.layout);
  return make_int2(image.width / 2 + image.width % 2, image.height / sy + (image.height % sy != 0));
}

__device__ float chroma_sample(const ConversionImage& image, int x, int y, bool v) {
  const auto layout = image.layout;
  const auto extent = chroma_extent(image);
  x = max(0, min(x, extent.x - 1));
  y = max(0, min(y, extent.y - 1));
  float code;
  if (layout == L::kYUYV || layout == L::kUYVY) {
    code = load(image,
                0,
                static_cast<std::uint64_t>(x) * 4 + (layout == L::kYUYV ? 1 : 0) + (v ? 2 : 0),
                y);
  } else if (layout == L::kI420) {
    code = load(image, v ? 2 : 1, x, y);
  } else {
    code = load(image, 1, static_cast<std::uint64_t>(x) * 2 + (v ? 1 : 0), y);
  }
  return decode_yuv(code, image, true);
}

__device__ float2 chroma_offset(const ConversionImage& image) {
  return make_float2(
      image.chroma == ChromaLocation_CENTER ? 0.5F : 0.F,
      vertical_subsampling(image.layout) == 2 && image.chroma != ChromaLocation_TOP_LEFT ? 0.5F
                                                                                         : 0.F);
}

__device__ float interpolate_chroma(const ConversionImage& image, int ix, int iy, float fx,
                                    float fy, bool v) {
  // Keep absolute cell indices integral: FP32 loses adjacent samples in very large images.
  if (fx < 0.F) {
    --ix;
    fx += 1.F;
  }
  if (fy < 0.F) {
    --iy;
    fy += 1.F;
  }
  // Bound the base cell above before forming its neighbours: on an INT_MAX-row lattice the
  // unbounded iy + 1 would overflow. chroma_sample clamps every index, so results are unchanged.
  const auto extent = chroma_extent(image);
  const int jx = min(ix, extent.x - 1) + 1;
  const int jy = min(iy, extent.y - 1) + 1;
  const float a = chroma_sample(image, ix, iy, v);
  const float b = chroma_sample(image, jx, iy, v);
  const float c = chroma_sample(image, ix, jy, v);
  const float d = chroma_sample(image, jx, jy, v);
  return (a + (b - a) * fx) * (1.F - fy) + (c + (d - c) * fx) * fy;
}

__device__ float chroma_at(const ConversionImage& image, int x, int y, bool v) {
  const auto offset = chroma_offset(image);
  const int sy = vertical_subsampling(image.layout);
  return interpolate_chroma(
      image, x / 2, y / sy, (x % 2 - offset.x) * 0.5F, (y % sy - offset.y) / sy, v);
}

__device__ float3 read_yuv(const ConversionImage& image, int x, int y) {
  if (image.layout == L::kYUV444) {
    return make_float3(
        decode_yuv(load(image, 0, static_cast<std::uint64_t>(x) * 3, y), image, false),
        decode_yuv(load(image, 0, static_cast<std::uint64_t>(x) * 3 + 1, y), image, true),
        decode_yuv(load(image, 0, static_cast<std::uint64_t>(x) * 3 + 2, y), image, true));
  }
  std::uint64_t index = x;
  if (image.layout == L::kYUYV || image.layout == L::kUYVY) {
    index =
        static_cast<std::uint64_t>(x / 2) * 4 + (x % 2) * 2 + (image.layout == L::kUYVY ? 1 : 0);
  }
  return make_float3(decode_yuv(load(image, 0, index, y), image, false),
                     chroma_at(image, x, y, false),
                     chroma_at(image, x, y, true));
}

// RGBFamily states that the layout is RGB, BGR, RGBA or BGRA, so only channel order and alpha
// presence remain to be decided per pixel.
template <bool RGBOnly = false, bool RGBFamily = false>
__device__ float4 read_rgb(const ConversionImage& image, int x, int y, float alpha, float kr,
                           float kb) {
  if constexpr (!RGBFamily) {
    if (image.layout == L::kRGBA1010102) {
      const auto* data = row(image, 0, y) + static_cast<std::uint64_t>(x) * 4;
      // Explicit byte order also documents the contract independently of the host's endianness.
      const unsigned word = data[0] | (static_cast<unsigned>(data[1]) << 8) |
                            (static_cast<unsigned>(data[2]) << 16) |
                            (static_cast<unsigned>(data[3]) << 24);
      return make_float4((word & 1023U) / 1023.F,
                         ((word >> 10) & 1023U) / 1023.F,
                         ((word >> 20) & 1023U) / 1023.F,
                         (word >> 30) / 3.F);
    }
    if (!RGBOnly && yuv(image.layout)) {
      const float3 p = read_yuv(image, x, y);
      const float r = p.x + 2.F * (1.F - kr) * p.z;
      const float b = p.x + 2.F * (1.F - kb) * p.y;
      return make_float4(r, (p.x - kr * r - kb * b) / (1.F - kr - kb), b, alpha);
    }
    if (image.layout == L::kGRAY) {
      const float value = load(image, 0, x, y);
      return make_float4(value, value, value, alpha);
    }
  }
  const int c = channels(image.layout);
  const bool bgr = image.layout == L::kBGR || image.layout == L::kBGRA;
  return make_float4(load(image, 0, static_cast<std::uint64_t>(x) * c + (bgr ? 2 : 0), y),
                     load(image, 0, static_cast<std::uint64_t>(x) * c + 1, y),
                     load(image, 0, static_cast<std::uint64_t>(x) * c + (bgr ? 0 : 2), y),
                     c == 4 ? load(image, 0, static_cast<std::uint64_t>(x) * c + 3, y) : alpha);
}

template <bool RGBFamily = false>
__device__ float3 pixel_yuv(const ConversionImage& image, int x, int y, float kr, float kb) {
  x = max(0, min(x, image.width - 1));
  y = max(0, min(y, image.height - 1));
  if constexpr (!RGBFamily) {
    if (yuv(image.layout)) {
      return read_yuv(image, x, y);
    }
    if (image.layout == L::kGRAY) {
      return make_float3(load(image, 0, x, y), 0.F, 0.F);
    }
  }
  const float4 rgb = read_rgb<false, RGBFamily>(image, x, y, 1.F, kr, kb);
  const float luma = kr * rgb.x + (1.F - kr - kb) * rgb.y + kb * rgb.z;
  return make_float3(
      luma, (rgb.z - luma) / (2.F * (1.F - kb)), (rgb.x - luma) / (2.F * (1.F - kr)));
}

// Transfer evaluation retains guard digits before entering compensated FP32 linear light.
// PQ decoding followed by a nearly cancelling gamut dot product otherwise loses many U16 codes.
// The display flag selects the BT.1886 EOTF for REC709/REC2020 in place of the inverse OETF;
// sRGB's curve is already its display EOTF, so the flag leaves it unchanged.
template <bool SDROnly = false>
__device__ double decode_transfer(double input, ColorSpace space, bool display = false) {
  // fmax maps NaN to zero, as unit() does for FP32 values.
  const double value = fmin(1.0, fmax(0.0, input));
  if (space == ColorSpace_SRGB) {
    return value <= 0.04045 ? value / 12.92 : pow((value + 0.055) / 1.055, 2.4);
  }
  if (!SDROnly && space == ColorSpace_REC2020_PQ) {
    const double p = pow(value, 32.0 / 2523.0);
    return 10000.0 * pow(fmax(p - 3424.0 / 4096.0, 0.0) / (2413.0 / 128.0 - 2392.0 / 128.0 * p),
                         16384.0 / 2610.0);
  }
  if (!SDROnly && space == ColorSpace_REC2020_HLG) {
    constexpr double a = 0.17883277;
    const double b = 1.0 - 4.0 * a;
    const double c = 0.5 - a * log(4.0 * a);
    return value <= 0.5 ? value * value / 3.0 : (exp((value - c) / a) + b) / 12.0;
  }
  if (display) {
    // BT.1886 with zero black luminance reduces to a pure 2.4 power.
    return pow(value, 2.4);
  }
  const double a = space == ColorSpace_REC709 ? 1.099 : 1.09929682680944;
  const double b = space == ColorSpace_REC709 ? 0.018 : 0.018053968510807;
  return value < 4.5 * b ? value / 4.5 : pow((value + a - 1.0) / a, 1.0 / 0.45);
}

template <bool SDROnly = false>
__device__ float encode_transfer(double value, ColorSpace space, bool display = false) {
  if (!SDROnly && space == ColorSpace_REC2020_PQ) {
    const double p =
        powf(static_cast<float>(fmin(1.0, fmax(0.0, value / 10000.0))), 2610.F / 16384.F);
    // The final exponent amplifies rounding near one. Form its base in double before
    // rounding once to FP32; the two powers themselves fit the output error budget.
    const double ratio = (3424.0 / 4096.0 + 2413.0 / 128.0 * p) / (1.0 + 2392.0 / 128.0 * p);
    return powf(static_cast<float>(ratio), 2523.F / 32.F);
  }
  // Encoding follows all gamut cancellation and luminance scaling. Its transcendental
  // functions can use FP32, but branch decisions retain the incoming double precision.
  value = fmin(1.0, fmax(0.0, value));
  if (space == ColorSpace_SRGB) {
    return value <= 0.0031308 ? static_cast<float>(value * 12.92)
                              : 1.055F * powf(static_cast<float>(value), 1.F / 2.4F) - 0.055F;
  }
  if (!SDROnly && space == ColorSpace_REC2020_HLG) {
    constexpr float a = 0.17883277F;
    const float b = 1.F - 4.F * a;
    const float c = 0.5F - a * logf(4.F * a);
    return value <= 1.0 / 12.0 ? sqrtf(3.F * static_cast<float>(value))
                               : a * logf(12.F * static_cast<float>(value) - b) + c;
  }
  if (display) {
    // Inverse BT.1886: a pure power has no breakpoint, so FP32 evaluation keeps relative error.
    return powf(static_cast<float>(value), 1.F / 2.4F);
  }
  const double a = space == ColorSpace_REC709 ? 1.099 : 1.09929682680944;
  const double b = space == ColorSpace_REC709 ? 0.018 : 0.018053968510807;
  // Rounding value to float before this comparison can cross Rec.709's discontinuity.
  return value < b ? static_cast<float>(value * 4.5)
                   : static_cast<float>(a * powf(static_cast<float>(value), 0.45F) - (a - 1.0));
}

struct LinearComponent {
  float value;
  float residual;
};

__device__ LinearComponent split(double value) {
  const float rounded = static_cast<float>(value);
  return {rounded, static_cast<float>(value - rounded)};
}

__device__ LinearComponent add(LinearComponent a, LinearComponent b) {
  const float sum = a.value + b.value;
  const float b_virtual = sum - a.value;
  const float error =
      ((a.value - (sum - b_virtual)) + (b.value - b_virtual)) + (a.residual + b.residual);
  const float result = sum + error;
  return {result, error - (result - sum)};
}

__device__ LinearComponent multiply(LinearComponent a, LinearComponent b) {
  const float product = a.value * b.value;
  const float error =
      fmaf(a.value, b.value, -product) + (a.value * b.residual + a.residual * b.value);
  const float result = product + error;
  return {result, error - (result - product)};
}

// Integer sources normalize their codes to FP32 in load(). PQ decoding followed by a nearly
// cancelling gamut transform amplifies that rounding beyond one U16 output code, so recover the
// stored code, whose FP32 error is far below half a code, and renormalize it in double.
__device__ double exact_component(float value, double maximum) {
  const double normalized = unit(value);
  return maximum > 0.0 ? rint(normalized * maximum) / maximum : normalized;
}

// Largest code of an integer RGB(A) source, or zero for floating-point sources.
__device__ double integer_maximum(const ConversionImage& image) {
  if (image.layout == L::kRGBA1010102) {
    return 1023.0;
  }
  return image.type == T::kF32 ? 0.0 : static_cast<double>((1U << image.bits) - 1);
}

__device__ float4 convert_color(float4 pixel, double maximum, const ColorTransform& color) {
  if (!color.enabled) {
    return pixel;
  }
  const bool display = color.display_referred_sdr;
  double decoded[3]{decode_transfer(exact_component(pixel.x, maximum), color.source, display),
                    decode_transfer(exact_component(pixel.y, maximum), color.source, display),
                    decode_transfer(exact_component(pixel.z, maximum), color.source, display)};
  double scale = color.reference_white;
  if (color.source == ColorSpace_REC2020_PQ) {
    scale = 1.0;
  } else if (color.source == ColorSpace_REC2020_HLG) {
    const double luminance = 0.2627 * decoded[0] + 0.6780 * decoded[1] + 0.0593 * decoded[2];
    scale = luminance > 0.0 ? color.hlg_peak * pow(luminance, color.hlg_gamma - 1.0) : 0.0;
  }
  LinearComponent linear[3]{
      split(decoded[0] * scale), split(decoded[1] * scale), split(decoded[2] * scale)};
  LinearComponent converted[3]{};
  for (int row = 0; row < 3; ++row) {
    for (int c = 0; c < 3; ++c) {
      const int index = row * 3 + c;
      converted[row] = add(
          converted[row], multiply(linear[c], {color.matrix[index], color.matrix_residual[index]}));
    }
  }
  double encoded_input[3]{};
  for (int c = 0; c < 3; ++c) {
    encoded_input[c] = static_cast<double>(converted[c].value) + converted[c].residual;
  }
  if (color.destination == ColorSpace_REC2020_HLG) {
    for (auto& component : encoded_input) {
      component = fmax(0.0, component / color.hlg_peak);
    }
    const double luminance =
        0.2627 * encoded_input[0] + 0.6780 * encoded_input[1] + 0.0593 * encoded_input[2];
    const double inverse = luminance > 0.0 ? pow(luminance, 1.0 / color.hlg_gamma - 1.0) : 0.0;
    // Clip only at the destination encoding boundary. Clipping before inverse OOTF changes the
    // luminance scale of other, still representable components.
    for (auto& component : encoded_input) {
      component *= inverse;
    }
  } else if (color.destination != ColorSpace_REC2020_PQ) {
    for (auto& component : encoded_input) {
      component /= color.reference_white;
    }
  }
  return make_float4(encode_transfer(encoded_input[0], color.destination, display),
                     encode_transfer(encoded_input[1], color.destination, display),
                     encode_transfer(encoded_input[2], color.destination, display),
                     pixel.w);
}

// sRGB and Rec.709 share primaries. Their component-wise transform has no gamut
// cancellation and meets the U16 one-code contract with FP32 transfer evaluation.
__device__ float convert_sdr(float input, ColorSpace source, ColorSpace destination) {
  const float value = unit(input);
  const float linear =
      source == ColorSpace_SRGB
          ? (value <= 0.04045F ? value / 12.92F : powf((value + 0.055F) / 1.055F, 2.4F))
          : (value < 0.081F ? value / 4.5F : powf((value + 0.099F) / 1.099F, 1.F / 0.45F));
  // Rec.709's rounded constants make its breakpoint discontinuous. Preserve branch
  // selection when FP32 rounding could straddle it (or the sRGB encoding breakpoint).
  const float boundary = destination == ColorSpace_SRGB ? 0.0031308F : 0.018F;
  if (fabsf(linear - boundary) < 1e-7F) {
    return encode_transfer<true>(decode_transfer<true>(value, source), destination);
  }
  return destination == ColorSpace_SRGB
             ? (linear <= 0.0031308F ? linear * 12.92F : 1.055F * powf(linear, 1.F / 2.4F) - 0.055F)
             : (linear < 0.018F ? linear * 4.5F : 1.099F * powf(linear, 0.45F) - 0.099F);
}

template <bool RGBFamily = false>
__device__ void write_rgb(const ConversionImage& image, int x, int y, float4 pixel, float kr,
                          float kb) {
  if constexpr (!RGBFamily) {
    if (image.layout == L::kRGBA1010102) {
      const auto r = static_cast<unsigned>(floorf(unit(pixel.x) * 1023.F + 0.5F));
      const auto g = static_cast<unsigned>(floorf(unit(pixel.y) * 1023.F + 0.5F));
      const auto b = static_cast<unsigned>(floorf(unit(pixel.z) * 1023.F + 0.5F));
      const auto a = static_cast<unsigned>(floorf(unit(pixel.w) * 3.F + 0.5F));
      const unsigned word = r | (g << 10) | (b << 20) | (a << 30);
      auto* data = const_cast<unsigned char*>(row(image, 0, y)) + static_cast<std::uint64_t>(x) * 4;
      for (int i = 0; i < 4; ++i) {
        data[i] = static_cast<unsigned char>(word >> (i * 8));
      }
      return;
    }
    if (image.layout == L::kGRAY) {
      store(image, 0, x, y, kr * pixel.x + (1.F - kr - kb) * pixel.y + kb * pixel.z);
      return;
    }
  }
  const int c = channels(image.layout);
  const bool bgr = image.layout == L::kBGR || image.layout == L::kBGRA;
  store(image, 0, static_cast<std::uint64_t>(x) * c, y, bgr ? pixel.z : pixel.x);
  store(image, 0, static_cast<std::uint64_t>(x) * c + 1, y, pixel.y);
  store(image, 0, static_cast<std::uint64_t>(x) * c + 2, y, bgr ? pixel.x : pixel.z);
  if (c == 4) {
    store(image, 0, static_cast<std::uint64_t>(x) * c + 3, y, pixel.w);
  }
}

template <bool SourceRGBFamily = false>
__device__ float2 downsample(const ConversionImage& source, const ConversionImage& destination,
                             int x, int y, float kr, float kb) {
  const int sy = vertical_subsampling(destination.layout);
  const auto offset = chroma_offset(destination);
  const float ox = offset.x;
  const float oy = offset.y;
  if constexpr (!SourceRGBFamily) {
    if (subsampled(source.layout)) {
      // Resample the chroma lattice directly so an unchanged axis preserves its samples.
      const int source_sy = vertical_subsampling(source.layout);
      const auto source_offset = chroma_offset(source);
      const bool same_horizontal_siting =
          (source.chroma == ChromaLocation_CENTER) == (destination.chroma == ChromaLocation_CENTER);
      const bool same_vertical_siting =
          sy == 1 || (source.chroma == ChromaLocation_TOP_LEFT) ==
                         (destination.chroma == ChromaLocation_TOP_LEFT);
      if (source_sy == sy && same_horizontal_siting && same_vertical_siting) {
        return make_float2(chroma_sample(source, x / 2, y / sy, false),
                           chroma_sample(source, x / 2, y / sy, true));
      }
      const int cx = x / 2;
      const float fx = (ox - source_offset.x) * 0.5F;
      if (source_sy >= sy) {
        const int cy = y / source_sy;
        const float fy = (y % source_sy + oy - source_offset.y) / source_sy;
        return make_float2(interpolate_chroma(source, cx, cy, fx, fy, false),
                           interpolate_chroma(source, cx, cy, fx, fy, true));
      }
      float2 sum = make_float2(0.F, 0.F);
      for (int dy = -1; dy <= 1; ++dy) {
        const float weight =
            fmaxf(0.F, fminf(dy + 0.5F, oy + 1.F) - fmaxf(dy - 0.5F, oy - 1.F)) * 0.5F;
        sum.x += weight * interpolate_chroma(source, cx, y + dy, fx, 0.F, false);
        sum.y += weight * interpolate_chroma(source, cx, y + dy, fx, 0.F, true);
      }
      return sum;
    }
  }
  float2 sum = make_float2(0.F, 0.F);
  float weight = 0.F;
  for (int dy = -1; dy <= 1; ++dy) {
    const float wy =
        fmaxf(0.F, fminf(dy + 0.5F, oy + sy * 0.5F) - fmaxf(dy - 0.5F, oy - sy * 0.5F));
    for (int dx = -1; dx <= 1; ++dx) {
      const float wx = fmaxf(0.F, fminf(dx + 0.5F, ox + 1.F) - fmaxf(dx - 0.5F, ox - 1.F));
      const float w = wx * wy;
      if (w > 0.F) {
        const float3 p = pixel_yuv<SourceRGBFamily>(source, x + dx, y + dy, kr, kb);
        sum.x += p.y * w;
        sum.y += p.z * w;
        weight += w;
      }
    }
  }
  return make_float2(sum.x / weight, sum.y / weight);
}

template <bool SourceRGBFamily = false>
__device__ void write_yuv(const ConversionImage& source, const ConversionImage& destination, int x,
                          int y, float kr, float kb) {
  const auto layout = destination.layout;
  const float3 value = pixel_yuv<SourceRGBFamily>(source, x, y, kr, kb);
  if (layout == L::kYUV444) {
    store(destination,
          0,
          static_cast<std::uint64_t>(x) * 3,
          y,
          encode_yuv(value.x, destination, false));
    store(destination,
          0,
          static_cast<std::uint64_t>(x) * 3 + 1,
          y,
          encode_yuv(value.y, destination, true));
    store(destination,
          0,
          static_cast<std::uint64_t>(x) * 3 + 2,
          y,
          encode_yuv(value.z, destination, true));
    return;
  }
  const bool packed = layout == L::kYUYV || layout == L::kUYVY;
  const std::uint64_t index =
      packed ? static_cast<std::uint64_t>(x / 2) * 4 + (x % 2) * 2 + (layout == L::kUYVY ? 1 : 0)
             : x;
  store(destination, 0, index, y, encode_yuv(value.x, destination, false));
  if (packed && x == destination.width - 1 && x % 2 == 0) {
    store(destination, 0, index + 2, y, encode_yuv(value.x, destination, false));
  }
  const int sy = vertical_subsampling(layout);
  if (x % 2 != 0 || y % sy != 0) {
    return;
  }
  const float2 chroma = downsample<SourceRGBFamily>(source, destination, x, y, kr, kb);
  const float u = encode_yuv(chroma.x, destination, true);
  const float v = encode_yuv(chroma.y, destination, true);
  if (packed) {
    const std::uint64_t base = static_cast<std::uint64_t>(x / 2) * 4 + (layout == L::kYUYV ? 1 : 0);
    store(destination, 0, base, y, u);
    store(destination, 0, base + 2, y, v);
  } else if (layout == L::kI420) {
    store(destination, 1, x / 2, y / 2, u);
    store(destination, 2, x / 2, y / 2, v);
  } else {
    store(destination, 1, x, y / 2, u);
    store(destination, 1, x + 1, y / 2, v);
  }
}

enum class KernelKind { kPixel, kSDR, kColor };

constexpr unsigned kBlockWidth = 32;
constexpr unsigned kBlockHeight = 8;
[[maybe_unused]] constexpr unsigned kBlockThreads = kBlockWidth * kBlockHeight;

// Compile-time knowledge about the descriptor fields that drive per-pixel branching. A field set
// to kAny keeps its runtime value and kRGBFamily keeps a runtime RGB, BGR, RGBA or BGRA layout,
// so every specialization computes exactly what the generic kernel computes; the knowledge only
// lets the compiler fold layout, element-type and bit-depth branches and divisions.
constexpr int kAny = -1;
constexpr int kRGBFamily = -2;

constexpr int as_int(L layout) {
  return static_cast<int>(layout);
}
constexpr int as_int(T type) {
  return static_cast<int>(type);
}
constexpr bool rgb_family(int layout) {
  return layout == as_int(L::kRGB) || layout == as_int(L::kBGR) || layout == as_int(L::kRGBA) ||
         layout == as_int(L::kBGRA);
}
constexpr bool layout_matches(int fixed, L layout) {
  if (fixed == kAny) {
    return true;
  }
  return fixed == kRGBFamily ? rgb_family(as_int(layout)) : as_int(layout) == fixed;
}

template <int SourceLayout, int SourceType, int SourceBits, int DestinationLayout,
          int DestinationType, int DestinationBits>
struct Fixed {
  static constexpr bool source_rgb = SourceLayout == kRGBFamily || rgb_family(SourceLayout);
  static constexpr bool destination_rgb =
      DestinationLayout == kRGBFamily || rgb_family(DestinationLayout);
  static constexpr bool generic = SourceLayout == kAny && SourceType == kAny &&
                                  SourceBits == kAny && DestinationLayout == kAny &&
                                  DestinationType == kAny && DestinationBits == kAny;
  // Blackwell keeps three 256-thread blocks of the generic kernel resident within 80 registers;
  // the folded specializations fit four within 64. Older architectures need more registers for
  // this kernel, so they keep their compiler defaults.
  static constexpr int min_blocks_per_sm = generic ? 3 : 4;

  __device__ static void apply(ConversionImage& source, ConversionImage& destination) {
    if constexpr (SourceLayout >= 0) {
      source.layout = static_cast<L>(SourceLayout);
    }
    if constexpr (SourceType != kAny) {
      source.type = static_cast<T>(SourceType);
    }
    if constexpr (SourceBits != kAny) {
      source.bits = SourceBits;
    }
    if constexpr (DestinationLayout >= 0) {
      destination.layout = static_cast<L>(DestinationLayout);
    }
    if constexpr (DestinationType != kAny) {
      destination.type = static_cast<T>(DestinationType);
    }
    if constexpr (DestinationBits != kAny) {
      destination.bits = DestinationBits;
    }
  }

  static bool matches(const ConversionImage& source, const ConversionImage& destination) {
    return layout_matches(SourceLayout, source.layout) &&
           (SourceType == kAny || as_int(source.type) == SourceType) &&
           (SourceBits == kAny || source.bits == SourceBits) &&
           layout_matches(DestinationLayout, destination.layout) &&
           (DestinationType == kAny || as_int(destination.type) == DestinationType) &&
           (DestinationBits == kAny || destination.bits == DestinationBits);
  }
};

// Every field keeps its runtime value.
using Runtime = Fixed<kAny, kAny, kAny, kAny, kAny, kAny>;

template <KernelKind Kind, typename Spec = Runtime>
__global__
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__launch_bounds__(kBlockThreads, Spec::min_blocks_per_sm)
#endif
    void conversion_kernel(ConversionImage source, ConversionImage destination, float alpha,
                           float kr, float kb, ColorTransform color) {
  Spec::apply(source, destination);
  // Two-dimensional tiling avoids per-pixel 64-bit division and modulo. Grid-stride
  // loops retain support for large validated images and arbitrary row/plane pitches.
  for (std::int64_t y = static_cast<std::int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
       y < source.height;
       y += static_cast<std::int64_t>(blockDim.y) * gridDim.y) {
    for (std::int64_t x = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         x < source.width;
         x += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
      if constexpr (Kind == KernelKind::kPixel) {
        if constexpr (Spec::destination_rgb) {
          write_rgb<true>(destination,
                          x,
                          y,
                          read_rgb<false, Spec::source_rgb>(source, x, y, alpha, kr, kb),
                          kr,
                          kb);
        } else if (yuv(destination.layout)) {
          write_yuv<Spec::source_rgb>(source, destination, x, y, kr, kb);
        } else if (destination.layout == L::kGRAY &&
                   (yuv(source.layout) || source.layout == L::kGRAY)) {
          const float luma =
              source.layout == L::kGRAY ? load(source, 0, x, y) : read_yuv(source, x, y).x;
          store(destination, 0, x, y, luma);
        } else {
          write_rgb(destination,
                    x,
                    y,
                    read_rgb<false, Spec::source_rgb>(source, x, y, alpha, kr, kb),
                    kr,
                    kb);
        }
      } else {
        float4 pixel = read_rgb<true, Spec::source_rgb>(source, x, y, alpha, kr, kb);
        if constexpr (Kind == KernelKind::kSDR) {
          pixel.x = convert_sdr(pixel.x, color.source, color.destination);
          pixel.y = convert_sdr(pixel.y, color.source, color.destination);
          pixel.z = convert_sdr(pixel.z, color.source, color.destination);
        } else {
          pixel = convert_color(pixel, integer_maximum(source), color);
        }
        write_rgb<Spec::destination_rgb>(destination, x, y, pixel, kr, kb);
      }
    }
  }
}

struct Launch {
  ConversionImage source;
  ConversionImage destination;
  float alpha;
  float kr;
  float kb;
  ColorTransform color;
  dim3 blocks;
  dim3 threads;
  cudaStream_t stream;
};

template <typename... Specs>
struct SpecList {};

template <typename... Lists>
struct Concat;
template <typename... Specs>
struct Concat<SpecList<Specs...>> {
  using type = SpecList<Specs...>;
};
template <typename... First, typename... Second, typename... Rest>
struct Concat<SpecList<First...>, SpecList<Second...>, Rest...>
    : Concat<SpecList<First..., Second...>, Rest...> {};

template <KernelKind Kind, typename Spec>
bool launch_if_matching(const Launch& launch) {
  if (!Spec::matches(launch.source, launch.destination)) {
    return false;
  }
  conversion_kernel<Kind, Spec><<<launch.blocks, launch.threads, 0, launch.stream>>>(
      launch.source, launch.destination, launch.alpha, launch.kr, launch.kb, launch.color);
  return true;
}

// Launch the first listed specialization whose fixed fields match the descriptors; the generic
// instantiation always matches and is the only candidate when specializations are bypassed.
template <KernelKind Kind, typename... Specs>
void launch_kind(SpecList<Specs...>, const Launch& launch, ConversionKernelSelection selection) {
  if (selection == ConversionKernelSelection::kDispatch &&
      (launch_if_matching<Kind, Specs>(launch) || ...)) {
    return;
  }
  launch_if_matching<Kind, Runtime>(launch);
}

template <typename... Specs>
bool any_specialization_matches(SpecList<Specs...>, const ConversionImage& source,
                                const ConversionImage& destination) {
  return (Specs::matches(source, destination) || ...);
}

// Subsampled YUV to and from the RGB family at U8 and U16: the video decode and encode paths.
// The fixed YUV side folds its chroma addressing, range scaling and bit-depth arithmetic; the
// RGB side keeps its runtime channel order and alpha presence, which cost one uniform branch each.
template <int Layout, int Type, int Bits>
using SubsampledSpecs = SpecList<Fixed<Layout, Type, Bits, kRGBFamily, as_int(T::kU8), 8>,
                                 Fixed<Layout, Type, Bits, kRGBFamily, as_int(T::kU16), kAny>,
                                 Fixed<kRGBFamily, as_int(T::kU8), 8, Layout, Type, Bits>,
                                 Fixed<kRGBFamily, as_int(T::kU16), kAny, Layout, Type, Bits>>;

using PixelSpecs = Concat<SubsampledSpecs<as_int(L::kNV12), as_int(T::kU8), 8>,
                          SubsampledSpecs<as_int(L::kP010), as_int(T::kU16), 10>,
                          SubsampledSpecs<as_int(L::kI420), as_int(T::kU8), 8>,
                          SubsampledSpecs<as_int(L::kYUYV), as_int(T::kU8), 8>,
                          SubsampledSpecs<as_int(L::kUYVY), as_int(T::kU8), 8>>::type;

// Same-element-type sRGB/Rec.709 conversion within the RGB family at U8 and U16.
using SDRSpecs =
    SpecList<Fixed<kRGBFamily, as_int(T::kU8), 8, kRGBFamily, as_int(T::kU8), 8>,
             Fixed<kRGBFamily, as_int(T::kU16), kAny, kRGBFamily, as_int(T::kU16), kAny>>;

constexpr bool sdr_pair(const ColorTransform& color) {
  const auto sdr = [](ColorSpace space) {
    return space == ColorSpace_SRGB || space == ColorSpace_REC709;
  };
  return color.enabled && sdr(color.source) && sdr(color.destination);
}

}  // namespace

cudaError_t launch_conversion(ConversionImage source, ConversionImage destination, void* output,
                              float alpha, float kr, float kb, ColorTransform color,
                              cudaStream_t stream, ConversionKernelSelection selection) {
  destination.data = output;
  const dim3 threads{kBlockWidth, kBlockHeight};
  const dim3 blocks{
      std::min(65535U, (static_cast<unsigned>(source.width) + kBlockWidth - 1) / kBlockWidth),
      std::min(65535U, (static_cast<unsigned>(source.height) + kBlockHeight - 1) / kBlockHeight)};
  const Launch launch{source, destination, alpha, kr, kb, color, blocks, threads, stream};
  if (!color.enabled) {
    launch_kind<KernelKind::kPixel>(PixelSpecs{}, launch, selection);
  } else if (sdr_pair(color)) {
    launch_kind<KernelKind::kSDR>(SDRSpecs{}, launch, selection);
  } else {
    // Source decoding and luminance scaling retain double precision. Color math dominates
    // this path, so it keeps the generic descriptor instantiation.
    launch_kind<KernelKind::kColor>(SpecList<>{}, launch, selection);
  }
  return cudaGetLastError();
}

bool conversion_specialized(const ConversionImage& source, const ConversionImage& destination,
                            const ColorTransform& color) {
  if (!color.enabled) {
    return any_specialization_matches(PixelSpecs{}, source, destination);
  }
  return sdr_pair(color) && any_specialization_matches(SDRSpecs{}, source, destination);
}

}  // namespace holoscan::vision::detail
