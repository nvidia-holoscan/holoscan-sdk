/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <holoscan/core/graph_records.hpp>

namespace holoscan::detail {

/// Project the exact representation fields of a normalized boundary without changing its bounds.
[[nodiscard]] inline TensorRepresentation tensor_boundary_representation(
    const TensorBoundaryContractRecord& boundary) noexcept {
  return {.memory_kind = boundary.memory_kind,
          .dtype = boundary.dtype,
          .rank = boundary.rank,
          .strides = boundary.strides};
}

}  // namespace holoscan::detail
