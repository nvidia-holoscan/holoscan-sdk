// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <holoscan/core/tensor_dtype.hpp>
#include <limits>
#include <optional>
#include <span>
#include <vector>

#include <holoscan/core/domain/tensor.hpp>
#include <holoscan/core/tensor_contract.hpp>
#include <holoscan/visualization/holoviz_op.hpp>

#include "holoviz_op/backends/image_layout.hpp"

namespace holoscan::visualization {

/// Element type and channel count a single-plane ImageFormat expects from its HWC tensor.
struct FormatElement {
  std::uint8_t bits = 0;
  std::int64_t channels = 0;
};

inline std::optional<FormatElement> format_element(ImageFormat format) noexcept {
  switch (format) {
    case ImageFormat::kR8Unorm:
      return FormatElement{8U, 1};
    case ImageFormat::kR8G8B8Unorm:
      return FormatElement{8U, 3};
    case ImageFormat::kR8G8B8A8Unorm:
    case ImageFormat::kB8G8R8A8Unorm:
      return FormatElement{8U, 4};
    case ImageFormat::kR16Unorm:
      return FormatElement{16U, 1};
    case ImageFormat::kR16G16B16A16Unorm:
      return FormatElement{16U, 4};
    case ImageFormat::kNV12:
      return FormatElement{8U, 1};
    case ImageFormat::kYUYV422:
      return FormatElement{8U, 2};
    case ImageFormat::kUnknown:
    // sRGB formats are output-only; sources declare ColorSpace separately.
    case ImageFormat::kR8G8B8A8Srgb:
    case ImageFormat::kB8G8R8A8Srgb:
      return std::nullopt;
  }
  return std::nullopt;
}

/// True when a tensor's dtype and trailing channel dimension agree with the declared format.
/// Accepts the natural element type with `{H, W}` (single channel only) or `{H, W, channels}`,
/// and a packed byte view `uint8 {H, W, bytes_per_pixel}` for producers that emit raw bytes.
/// Without this check a mismatched sample (e.g. uint16 on a kR8Unorm layer) uploads with the
/// wrong pitch and renders silently garbled.
inline bool tensor_matches_format(const holoscan::Tensor& tensor,
                                  const std::vector<std::int64_t>& shape,
                                  ImageFormat format) noexcept {
  const auto element = format_element(format);
  if (!element || shape.size() < 2U || shape.size() > 3U) {
    return false;
  }
  const DLDataType dtype = tensor.dtype();
  if (dtype.code != kDLUInt || dtype.lanes != 1U) {
    return false;
  }
  const std::int64_t channels = shape.size() == 3U ? shape[2] : 1;
  if (dtype.bits == element->bits) {
    return channels == element->channels;
  }
  return dtype.bits == 8U &&
         channels == static_cast<std::int64_t>(backends::source_pixel_bytes(format));
}

/// Bytes the Tensor can address from its first logical element, honoring byte strides: a padded
/// backing is bounded by what it can address, not by the product of its extents.
inline std::size_t tensor_byte_span(const holoscan::Tensor& tensor) noexcept {
  // Span accessors, not shape()/strides(): those materialize vectors on every admitted frame.
  const std::span<const std::int64_t> shape = tensor.shape_span();
  const std::span<const std::int64_t> strides = tensor.dlpack_strides_span();  // in elements
  if (shape.empty()) {
    return 0;
  }
  if (strides.size() != shape.size()) {
    return static_cast<std::size_t>(std::max<std::int64_t>(tensor.nbytes(), 0));
  }
  constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
  const std::size_t item = static_cast<std::size_t>(tensor.itemsize());
  std::size_t span = item;
  for (std::size_t axis = 0; axis < shape.size(); ++axis) {
    if (shape[axis] <= 0) {
      return 0;
    }
    const auto steps = static_cast<std::size_t>(shape[axis] - 1);
    const auto stride = static_cast<std::size_t>(std::max<std::int64_t>(strides[axis], 0));
    // Overflow means the Tensor cannot describe a real extent; 0 makes every plane fail
    // containment instead of letting a wrapped value pass it.
    if (stride != 0 && steps > kMax / stride) {
      return 0;
    }
    const std::size_t reach = steps * stride;
    if (item != 0 && reach > kMax / item) {
      return 0;
    }
    const std::size_t bytes = reach * item;
    if (bytes > kMax - span) {
      return 0;
    }
    span += bytes;
  }
  return span;
}

/// Tensor forms an image layer reads, stated as its input port requirement so a mismatched
/// producer fails compile rather than every frame.
///
/// Single-plane formats take the forms tensor_matches_format() admits: the natural element type
/// as `{H, W}` (one channel only) or `{H, W, channels}`, or a packed `uint8 {H, W, bytes}` view.
/// NV12 reads uint8 storage of any shape through `ImageT::plane_layouts`. Memory kind is left
/// open because host and CUDA tensors both render.
class ImageLayerRequirement {
 public:
  /// @return The requirement for \p format, or no value when the format cannot be a source.
  [[nodiscard]] static std::optional<ImageLayerRequirement> for_format(
      ImageFormat format) noexcept {
    const auto element = format_element(format);
    if (!element) {
      return std::nullopt;
    }
    ImageLayerRequirement result;
    if (format == ImageFormat::kNV12) {
      result.forms_[result.count_++] = TensorAlternative{.dtypes = kUInt8};
      return result;
    }
    result.forms_[result.count_++] = TensorAlternative{
        .ranks = element->channels == 1 ? TensorRankSet{2U, 3U} : TensorRankSet{3U},
        .dtypes = element->bits == 8U ? std::span<const DLDataType>{kUInt8}
                                      : std::span<const DLDataType>{kUInt16},
    };
    if (element->bits != 8U) {
      result.forms_[result.count_++] = TensorAlternative{.ranks = {3U}, .dtypes = kUInt8};
    }
    return result;
  }

  /// @return A spec borrowing this requirement's forms; keep this object alive while it is used.
  [[nodiscard]] TensorInputSpec spec() const {
    return TensorInputSpec{.alternatives = std::span{forms_.data(), count_}};
  }

 private:
  static constexpr std::array kUInt8{holoscan::dtype::kUInt8};
  static constexpr std::array kUInt16{holoscan::dtype::kUInt16};

  std::array<TensorAlternative, 2> forms_{};
  std::size_t count_{};
};

struct TensorImageLayout {
  backends::ImageLayout layout;
  uint32_t width;
  uint32_t height;
  size_t pitch;
  size_t storage_rows;
};

inline holoscan::expected<TensorImageLayout, holoscan::Error> image_input_layout(
    const Tensor& tensor, const ImageLayerDesc& desc) {
  const auto invalid = [](const char* message) {
    return holoscan::make_unexpected(
        holoscan::Error{holoscan::ErrorCode::kInvalidArgument, message});
  };
  const auto shape = tensor.shape();
  const auto strides = tensor.strides();
  if (!tensor_matches_format(tensor, shape, desc.format) || shape[0] <= 0 || shape[1] <= 0) {
    return invalid("dtype, rank, or channel count does not match the declared format");
  }
  const bool nv12 = desc.format == ImageFormat::kNV12;
  if (nv12 && (shape.size() != 2 || shape[0] % 3 != 0)) {
    return invalid("NV12 requires uint8 {H + H/2, W} storage");
  }
  const auto rows = static_cast<size_t>(shape[0]);
  const auto height = nv12 ? rows / 3 * 2 : rows;
  const auto width = static_cast<size_t>(shape[1]);
  if (width > desc.max_width || height > desc.max_height) {
    return invalid("visible dimensions exceed the declared maximum");
  }
  const auto layout = backends::image_layout(
      desc.format, static_cast<uint32_t>(width), static_cast<uint32_t>(height));
  if (!layout) {
    return invalid("invalid extent or subsampling alignment");
  }
  size_t pitch = layout->row_bytes[0];
  if (!strides.empty()) {
    // Inner strides must be packed, but only where they can reach an address: an extent-1 axis
    // is always indexed at 0, and producers (NumPy, CuPy, Torch) routinely leave a 0 or stale
    // stride there. The row stride is consumed as the pitch below, so it is always checked.
    const auto bpp = static_cast<std::int64_t>(backends::source_pixel_bytes(desc.format));
    const bool width_packed = shape[1] == 1 || strides[1] == bpp;
    const bool channels_packed =
        shape.size() != 3 || shape[2] == 1 || strides[2] == tensor.dtype().bits / 8;
    if (strides.size() != shape.size() || strides[0] <= 0 || !width_packed || !channels_packed) {
      return invalid("image requires positive row pitch and packed pixels/channels");
    }
    pitch = static_cast<size_t>(strides[0]);
  }
  const auto span = backends::image_plane_span(layout->row_bytes[0], rows, pitch);
  const auto address = reinterpret_cast<std::uintptr_t>(tensor.data());
  if (!span || address == 0 || address > std::numeric_limits<std::uintptr_t>::max() - (*span - 1)) {
    return invalid("invalid data pointer or row span");
  }
  return TensorImageLayout{
      *layout, static_cast<uint32_t>(width), static_cast<uint32_t>(height), pitch, rows};
}

}  // namespace holoscan::visualization
