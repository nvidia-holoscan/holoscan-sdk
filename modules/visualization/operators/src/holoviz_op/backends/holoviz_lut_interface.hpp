/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Shared between holoviz_lut.slang and holoviz_lut_layer.cpp: the push-constant block of the LUT
// layer. See <holoviz/shader_interop.hpp> for the rules.
// The namespace is the one the generated holoviz_lut.slang.hpp opens (NAMESPACE in
// operators/CMakeLists.txt), and no other shader's interface: each shader's PushConstants
// is a distinct C++ type.

#pragma once

#include <holoviz/shader_interop.hpp>

HOLOVIZ_SHADER_INTERFACE_BEGIN(holoscan::visualization::backends::detail::holoviz_lut)

/// The layer draws one full quad of two triangles.
HOLOVIZ_SHADER_CONSTANT uint kLutQuadVertices = 6u;

struct PushConstants {
  float2 view_offset;  // normalized top-left of the layer's view rect
  float2 view_scale;   // normalized size of the view rect
  uint2 frame_extent;  // frame size in texels; the slot texture is the declared maximum
  uint lut_size;
  float opacity;  // layer opacity, multiplied into the palette alpha
};

HOLOVIZ_SHADER_INTERFACE_END
