/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

#include <holoscan/core/domain/dlpack.hpp>

namespace holoscan::detail {

// Prepare stable element strides before publishing a new context or while exclusively updating
// an idle pool slot. Pools reserve their maximum rank before hot updates, so resizing does not
// allocate there. Keep the internal null-stride representation: descriptor metadata distinguishes
// implicit layouts from explicitly strided layouts even when their addresses are identical.
inline void cache_implicit_dlpack_strides(DLManagedTensorContext& context) {
  const auto& tensor = context.tensor.dl_tensor;
  if (tensor.strides != nullptr) {
    return;
  }
  context.dl_strides.clear();
  if (tensor.ndim <= 0 || tensor.shape == nullptr ||
      context.dl_shape.size() != static_cast<std::size_t>(tensor.ndim)) {
    return;
  }
  context.dl_strides.resize(context.dl_shape.size());
  std::int64_t step = 1;
  for (std::size_t index = context.dl_shape.size(); index > 0U; --index) {
    const auto extent = tensor.shape[index - 1U];
    if (extent < 0 ||
        (index > 1U && extent != 0 && step > std::numeric_limits<std::int64_t>::max() / extent)) {
      context.dl_strides.clear();
      return;
    }
    context.dl_strides[index - 1U] = step;
    if (index > 1U) {
      step *= extent;
    }
  }
}

}  // namespace holoscan::detail
