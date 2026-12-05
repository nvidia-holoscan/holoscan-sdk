// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cmath>
#include <optional>

namespace holoscan::params::detail {

// Permit ordinary rounding and representable subnormals, but never silently replace a
// nonzero value with zero. Callers choose whether exact signed zero is canonicalized.
[[nodiscard]] inline std::optional<float> narrow_f32(double value) noexcept {
  const float narrowed = static_cast<float>(value);
  if (!std::isfinite(narrowed) || (value != 0.0 && narrowed == 0.0F)) {
    return std::nullopt;
  }
  return narrowed;
}

}  // namespace holoscan::params::detail
