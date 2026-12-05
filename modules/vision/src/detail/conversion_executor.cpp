// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>

#include <nvcv/Exception.hpp>

#include "conversion_executor.hpp"
#include "cvcuda_tensor.hpp"

namespace holoscan::vision::detail {
namespace {
using L = PixelLayout;
using T = PixelElementType;

int channels(L layout) {
  switch (layout) {
    case L::kGRAY:
      return 1;
    case L::kRGB:
    case L::kBGR:
      return 3;
    case L::kRGBA:
    case L::kBGRA:
      return 4;
    default:
      return 0;
  }
}

bool full_width(const ConversionImage& image) {
  return (image.type == T::kU8 && image.bits == 8) || (image.type == T::kU16 && image.bits == 16) ||
         image.type == T::kF32;
}

int element_bytes(T type) {
  return type == T::kF32 ? 4 : type == T::kU16 ? 2 : 1;
}

bool backend_geometry(const ConversionImage& image, const void* data) {
  const int count = channels(image.layout);
  if (!data || count == 0 || !full_width(image) || image.width <= 0 || image.height <= 0) {
    return false;
  }
  const auto bytes = static_cast<std::uint64_t>(element_bytes(image.type));
  // CV-CUDA's vectorized pixel loads require CUDA vector alignment, including each row.
  const auto alignment = (count == 4 ? 4 : 1) * bytes;
  const auto pitch = image.strides[0];
  const auto limit = static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max());
  if (reinterpret_cast<std::uintptr_t>(data) % alignment != 0 ||
      image.offsets[0] % alignment != 0 || pitch % alignment != 0 || pitch > limit ||
      static_cast<std::uint64_t>(image.width) > limit - 31 ||
      static_cast<std::uint64_t>(image.width) * count * bytes > pitch) {
    return false;
  }
  // Conservatively bound the full image and row offset, including CV-CUDA's signed indexing
  // and two-dimensional launch geometry. The width headroom above also protects its signed
  // ceil-division when forming vectorized launch grids. Larger images use the CUDA fallback.
  return image.offsets[0] <= limit && pitch * image.height <= limit - image.offsets[0] &&
         image.height <= 65535;
}

expected<nvcv::Tensor, Error> wrap(const ConversionImage& image, const void* data) {
  const int count = channels(image.layout);
  const int bytes = element_bytes(image.type);
  const std::array<std::int64_t, 3> shape{image.height, image.width, count};
  const std::array<std::int64_t, 3> strides{
      static_cast<std::int64_t>(image.strides[0]), count * bytes, bytes};
  const DLDataType dtype{image.type == T::kF32 ? std::uint8_t{kDLFloat} : std::uint8_t{kDLUInt},
                         static_cast<std::uint8_t>(bytes * 8),
                         1};
  return wrap_nvcv_tensor(
      static_cast<const std::uint8_t*>(data) + image.offsets[0], shape, strides, dtype, "HWC");
}
}  // namespace

ConversionDispatch select_conversion_backend(const ConversionPlan& plan, const void* output) {
  const auto& src = plan.source;
  const auto& dst = plan.destination;
  if (plan.color.enabled || src.type == T::kF32 || !backend_geometry(src, src.data) ||
      !backend_geometry(dst, output)) {
    return {};
  }
  if (src.layout == dst.layout) {
    // U8/U16 normalized integer ratios have no exact half-way cases: denominator 255 or
    // 65535 is odd. CV-CUDA nearest-even therefore agrees with our half-up contract. F32
    // sources stay custom to enforce clipping and deterministic NaN handling.
    const double maximum = dst.type == T::kF32 ? 1.0 : (1U << dst.bits) - 1U;
    return {ConversionBackend::kConvertTo, {}, maximum / ((1U << src.bits) - 1U)};
  }
  if (src.type != dst.type) {
    return {};
  }
  const int sc = channels(src.layout), dc = channels(dst.layout);
  if (sc == 1) {
    // GRAY2BGRA in the supported CV-CUDA series replicates gray into alpha as well.
    return dc == 3 ? ConversionDispatch{ConversionBackend::kCvtColor, NVCV_COLOR_GRAY2BGR}
                   : ConversionDispatch{};
  }
  if (dc == 1) {
    // Its fixed-point BT.601 coefficients meet our one-code tolerance for U8, but can
    // differ by more than one U16 code. Rec.709/2020 need their own luma coefficients.
    if (src.type != T::kU8 || plan.luma != LumaCoefficients::kRec601) {
      return {};
    }
    const auto code = src.layout == L::kRGB    ? NVCV_COLOR_RGB2GRAY
                      : src.layout == L::kBGR  ? NVCV_COLOR_BGR2GRAY
                      : src.layout == L::kRGBA ? NVCV_COLOR_RGBA2GRAY
                                               : NVCV_COLOR_BGRA2GRAY;
    return {ConversionBackend::kCvtColor, code};
  }
  if (sc == 3 && dc == 4 && plan.alpha != 1.F) {
    return {};
  }
  const bool swap = (src.layout == L::kBGR || src.layout == L::kBGRA) !=
                    (dst.layout == L::kBGR || dst.layout == L::kBGRA);
  const auto code = sc == 3 && dc == 3   ? NVCV_COLOR_BGR2RGB
                    : sc == 4 && dc == 4 ? NVCV_COLOR_BGRA2RGBA
                    : sc == 3            ? (swap ? NVCV_COLOR_BGR2RGBA : NVCV_COLOR_BGR2BGRA)
                                         : (swap ? NVCV_COLOR_BGRA2RGB : NVCV_COLOR_BGRA2BGR);
  return {ConversionBackend::kCvtColor, code};
}

expected<void, Error> ConversionExecutor::submit(const ConversionPlan& plan, void* output,
                                                 cudaStream_t stream) {
  const auto dispatch = select_conversion_backend(plan, output);
  if (dispatch.backend == ConversionBackend::kCUDA) {
    const auto status = launch_conversion(
        plan.source, plan.destination, output, plan.alpha, plan.kr, plan.kb, plan.color, stream);
    if (status != cudaSuccess) {
      return make_unexpected(Error{
          ErrorCode::kFailure,
          std::string("Pixel/color conversion CUDA launch failed: ") + cudaGetErrorString(status)});
    }
    return {};
  }
  auto input = wrap(plan.source, plan.source.data);
  if (!input) {
    return make_unexpected(std::move(input).error());
  }
  auto destination = wrap(plan.destination, output);
  if (!destination) {
    return make_unexpected(std::move(destination).error());
  }
  try {
    if (dispatch.backend == ConversionBackend::kCvtColor) {
      color_(stream, *input, *destination, dispatch.code);
    } else {
      numeric_(stream, *input, *destination, dispatch.scale, 0.0, NVCV_ROUND_NEAREST);
    }
  } catch (const nvcv::Exception& exception) {
    // Do not retry after a backend error: work may already have been enqueued.
    return make_unexpected(
        Error{ErrorCode::kFailure,
              std::string("Pixel conversion CV-CUDA submission failed: ") + exception.what()});
  }
  return {};
}

}  // namespace holoscan::vision::detail
