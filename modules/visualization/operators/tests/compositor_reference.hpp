// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Host reference for CompositorOp's blend, written in the straight-alpha form the operator
// documents rather than the premultiplied form its kernel evaluates, so the tests check the
// kernel against the specification and not against itself.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>

namespace holoscan::visualization::test_util {

using Rgba8 = std::array<std::uint8_t, 4>;

/// Blend \p layers bottom (index 0) to top with straight-alpha Porter-Duff "over".
[[nodiscard]] inline Rgba8 composite_reference(std::span<const Rgba8> layers) {
  double color[3] = {0.0, 0.0, 0.0};
  double alpha = 0.0;
  for (const Rgba8& layer : layers) {
    const double a_s = layer[3] / 255.0;
    const double a_out = a_s + alpha * (1.0 - a_s);
    for (int c = 0; c < 3; ++c) {
      const double c_s = layer[c] / 255.0;
      color[c] = a_out > 0.0 ? (c_s * a_s + color[c] * alpha * (1.0 - a_s)) / a_out : 0.0;
    }
    alpha = a_out;
  }
  const auto unorm8 = [](double value) {
    return static_cast<std::uint8_t>(std::lround(std::clamp(value, 0.0, 1.0) * 255.0));
  };
  return {unorm8(color[0]), unorm8(color[1]), unorm8(color[2]), unorm8(alpha)};
}

/// Whether every channel of \p got is within one unit of \p want (float rounding).
[[nodiscard]] inline bool rgba_near(const Rgba8& got, const Rgba8& want) {
  for (std::size_t c = 0; c < 4; ++c) {
    if (std::abs(static_cast<int>(got[c]) - static_cast<int>(want[c])) > 1) {
      return false;
    }
  }
  return true;
}

}  // namespace holoscan::visualization::test_util
