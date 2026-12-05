/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <dlpack/dlpack.h>

namespace holoscan::detail {

/// Return whether DLPack code, width, and lane count are identical.
[[nodiscard]] constexpr bool dl_data_type_exactly_equal(DLDataType left,
                                                        DLDataType right) noexcept {
  return left.code == right.code && left.bits == right.bits && left.lanes == right.lanes;
}

}  // namespace holoscan::detail
