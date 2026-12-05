/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Shared between image_presenter.slang and the image presenter sources: the push-constant block
// and its flag bits. See <holoviz/shader_interop.hpp> for the rules. The namespace is the one the
// generated image_presenter.slang.hpp opens (NAMESPACE in operators/CMakeLists.txt).

#pragma once

#include <holoviz/shader_interop.hpp>

HOLOVIZ_SHADER_INTERFACE_BEGIN(holoscan::visualization::image_presenter::detail::shader)

/// The operator draws one fullscreen triangle.
HOLOVIZ_SHADER_CONSTANT uint kFullscreenTriangleVertices = 3u;

/// PushConstants::flags bits.
HOLOVIZ_SHADER_CONSTANT uint kFlagGrayscaleReplicate = 1u;  // single-channel (R8/R16) source
HOLOVIZ_SHADER_CONSTANT uint kFlagSwizzleBGRA = 2u;         // source bytes are B, G, R, A
HOLOVIZ_SHADER_CONSTANT uint kFlagNV12 = 4u;                // Y in source, CbCr in chroma
HOLOVIZ_SHADER_CONSTANT uint kFlagYUYV422 = 8u;             // packed Y0 Cb Y1 Cr in source

struct PushConstants {
  float4 yuv_coefficients;  // R/Cr, B/Cb, G/Cb, G/Cr
  float4 yuv_range;         // Y offset/scale, chroma offset/scale
  float2 frame_size;        // frame extent in pixels (luma extent for YUV)
  uint flags;               // kFlag* bits
  uint pad;
};

HOLOVIZ_SHADER_INTERFACE_END
