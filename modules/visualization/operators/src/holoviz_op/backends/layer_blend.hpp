/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cmath>
#include <cstdint>

#include <holoviz/pipeline.hpp>
#include "holoviz_op/types.hpp"

namespace holoscan::visualization::backends {

/// The layer shaders emit straight (non-premultiplied) alpha — layer sources
/// (caller RGBA textures, LUT palettes, geometry colors) are straight alpha by
/// nature. The HoloViz BlendState defaults compose premultiplied (src_color = kOne),
/// so every layer pipeline sets these factors explicitly; this is the same
/// convention and state as the text renderers (see monospace_text_renderer.cpp).
/// The alpha channel accumulates coverage: a = a_s + a_d * (1 - a_s).
inline constexpr holoviz::BlendState kStraightAlphaLayerBlend{
    .enable = true,
    .src_color = holoviz::BlendFactor::kSrcAlpha,
    .dst_color = holoviz::BlendFactor::kOneMinusSrcAlpha,
    .src_alpha = holoviz::BlendFactor::kOne,
    .dst_alpha = holoviz::BlendFactor::kOneMinusSrcAlpha,
};

/// True for a finite value in [0, 1] (the range of a layer opacity or color component).
[[nodiscard]] inline bool is_unit_interval(float value) noexcept {
  return value >= 0.0F && value <= 1.0F;  // NaN compares false
}

/// Multiply the alpha byte of a packed 0xAABBGGRR color by \p opacity in [0, 1], rounding to
/// the nearest representable value.
[[nodiscard]] inline uint32_t scale_packed_alpha(uint32_t color, float opacity) noexcept {
  const auto alpha = static_cast<float>(color >> 24U);
  const auto scaled = static_cast<uint32_t>(std::lround(alpha * opacity));
  return (color & 0x00FFFFFFU) | (scaled << 24U);
}

}  // namespace holoscan::visualization::backends
