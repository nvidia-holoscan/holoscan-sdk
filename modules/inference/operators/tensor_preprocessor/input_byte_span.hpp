/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

#include <holoscan/core/domain/dlpack_utils.hpp>
#include <holoscan/core/domain/tensor.hpp>

namespace holoscan::ops::detail {

// Overflow-checked helpers used for TensorInputPlane bounds validation.
[[nodiscard]] inline std::optional<std::uint64_t> checked_add(std::uint64_t lhs,
                                                              std::uint64_t rhs) noexcept {
  if (rhs > (std::numeric_limits<std::uint64_t>::max)() - lhs) {
    return std::nullopt;
  }
  return lhs + rhs;
}

[[nodiscard]] inline std::optional<std::uint64_t> checked_mul(std::uint64_t lhs,
                                                              std::uint64_t rhs) noexcept {
  if (lhs != 0 && rhs > (std::numeric_limits<std::uint64_t>::max)() / lhs) {
    return std::nullopt;
  }
  return lhs * rhs;
}

// Bytes from `tensor.data()` through the end of the last addressable element, including stride
// padding. Tensor::nbytes() is the logical size (element count * item size) and under-counts a
// padded view, e.g. shape [6, 2] with element strides [4, 1] has 12 logical bytes but spans 22.
// Returns nullopt for empty, scalar, or negatively strided tensors and on overflow.
[[nodiscard]] inline std::optional<std::uint64_t> addressable_span_bytes(const Tensor& tensor) {
  if (tensor.ndim() <= 0) {
    return std::nullopt;
  }
  const auto strides = tensor.dlpack_strides_span();
  if (strides.empty()) {
    const int64_t bytes = tensor.nbytes();
    return bytes > 0 ? std::optional<std::uint64_t>{static_cast<std::uint64_t>(bytes)}
                     : std::nullopt;
  }
  const auto shape = tensor.shape_span();
  if (shape.size() != strides.size()) {
    return std::nullopt;
  }
  // DLPack strides are in elements. Convert the full span to bytes after checking the offsets.
  std::uint64_t span_elements = 1U;
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (shape[i] <= 0 || strides[i] < 0) {
      return std::nullopt;
    }
    const auto extent = checked_mul(static_cast<std::uint64_t>(shape[i] - 1),
                                    static_cast<std::uint64_t>(strides[i]));
    if (!extent) {
      return std::nullopt;
    }
    const auto next = checked_add(span_elements, *extent);
    if (!next) {
      return std::nullopt;
    }
    span_elements = *next;
  }
  return checked_mul(span_elements, dlpack_dtype_item_size_bytes(tensor.dtype()));
}

}  // namespace holoscan::ops::detail
