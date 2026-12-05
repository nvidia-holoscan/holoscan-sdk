// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The mask is an R32Uint texture of palette indices. lut_index.cu has already converted the
// producer's element type and clamped every index into the palette, so the fragment shader reads
// the texel with Load() (no sampler, so indices never interpolate) and looks it up.

// PushConstants is defined once, shared with holoviz_lut_layer.cpp.
#include "holoviz_lut_interface.hpp"

Texture2D<uint> maskTexture;
StructuredBuffer<float4> lutTable;

[[vk::push_constant]]
ConstantBuffer<PushConstants> pc;

struct VertexInput {
    uint vertex_id : SV_VertexID;
};

struct VertexOutput {
    float4 position : SV_POSITION;
    float2 uv_coord : TEXCOORD0;
};

static const float2 kCorners[kLutQuadVertices] = {
    float2(0.0, 0.0), float2(1.0, 0.0), float2(1.0, 1.0),
    float2(0.0, 0.0), float2(1.0, 1.0), float2(0.0, 1.0)
};

[shader("vertex")]
VertexOutput vertex_main(VertexInput input) {
    float2 corner = kCorners[input.vertex_id];
    float2 pos_norm = pc.view_offset + corner * pc.view_scale;
    VertexOutput output;
    output.position = float4(pos_norm * 2.0 - 1.0, 0.0, 1.0);
    output.uv_coord = corner;
    return output;
}

[shader("fragment")]
float4 fragment_main(VertexOutput input) : SV_TARGET {
    uint2 texel = min(uint2(input.uv_coord * float2(pc.frame_extent)), pc.frame_extent - 1u);
    uint index = min(maskTexture.Load(int3(int2(texel), 0)), pc.lut_size - 1u);
    float4 color = lutTable[index];
    return float4(color.rgb, color.a * pc.opacity);
}
