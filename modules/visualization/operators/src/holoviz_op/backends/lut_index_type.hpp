// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The element types of a LUT layer's index mask. Kept free of SDK headers so the CUDA conversion
// kernel (lut_index.cu, compiled as CUDA C++17) can include it.

#pragma once

#include <cstdint>

namespace holoscan::visualization::backends {

/// Element type of a LUT layer's index mask. The backend converts every type to a palette index
/// on the GPU: integers are indices, kFloat32 is rounded down, and every index is clamped to
/// [0, lut_size - 1].
enum class LutIndexType : uint8_t { kUint8, kUint16, kUint32, kInt8, kInt16, kInt32, kFloat32 };

/// Return the size in bytes of one \p type element.
[[nodiscard]] constexpr uint32_t lut_index_bytes(LutIndexType type) noexcept {
  switch (type) {
    case LutIndexType::kUint8:
    case LutIndexType::kInt8:
      return 1U;
    case LutIndexType::kUint16:
    case LutIndexType::kInt16:
      return 2U;
    case LutIndexType::kUint32:
    case LutIndexType::kInt32:
    case LutIndexType::kFloat32:
      return 4U;
  }
  return 0U;
}

}  // namespace holoscan::visualization::backends
