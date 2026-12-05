// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The image presenter's only shader (DirectDisplayOp, WindowDisplayOp): one fullscreen triangle
// from SV_VertexID that stretches the frame texture over the whole render target. The texture is always exactly the frame's size, so the
// clamp-to-edge sampler bounds every read and no valid-region math is needed. YUV frames are
// decoded here; RGB8 arrives already expanded to RGBA8 and BGRA8 is swizzled back.

// PushConstants and its flag bits are defined once, shared with the operator sources.
#include "image_presenter_interface.hpp"

Texture2D sourceTexture;
Texture2D chromaTexture;
SamplerState sourceSampler;

[[vk::push_constant]]
ConstantBuffer<PushConstants> pc;

struct VertexInput {
    uint vertex_id : SV_VertexID;
};

struct VertexOutput {
    float4 position : SV_POSITION;
    float2 uv_coord : TEXCOORD0;
};

[shader("vertex")]
VertexOutput vertex_main(VertexInput input) {
    // (-1,-1), (3,-1), (-1,3): covers the y-down clip square; UV (0,0) is the top-left texel.
    float2 position = float2(input.vertex_id == 1 ? 3.0 : -1.0, input.vertex_id == 2 ? 3.0 : -1.0);
    VertexOutput output;
    output.position = float4(position, 0.0, 1.0);
    output.uv_coord = position * 0.5 + 0.5;
    return output;
}

// Decode luma before filtering: neighboring Y values occupy different packed channels.
float packed_luma(int2 pixel) {
    pixel = clamp(pixel, int2(0), int2(pc.frame_size) - 1);
    float4 pair = sourceTexture.Load(int3(pixel.x / 2, pixel.y, 0));
    return (pixel.x & 1) == 0 ? pair.r : pair.b;
}

float3 convert_yuv(float y, float2 uv) {
    y = (y - pc.yuv_range.x) * pc.yuv_range.y;
    uv = (uv - pc.yuv_range.z) * pc.yuv_range.w;
    return saturate(float3(y + pc.yuv_coefficients.x * uv.y,
                           y + dot(pc.yuv_coefficients.zw, uv),
                           y + pc.yuv_coefficients.y * uv.x));
}

[shader("fragment")]
float4 fragment_main(VertexOutput input) : SV_TARGET {
    if ((pc.flags & kFlagNV12) != 0u) {
        float y = sourceTexture.Sample(sourceSampler, input.uv_coord).r;
        float2 uv = chromaTexture.Sample(sourceSampler, input.uv_coord).rg;
        return float4(convert_yuv(y, uv), 1.0);
    }
    if ((pc.flags & kFlagYUYV422) != 0u) {
        float2 position = clamp(input.uv_coord * pc.frame_size - 0.5,
                                float2(0), pc.frame_size - 1.0);
        int2 base = int2(floor(position));
        float2 weight = frac(position);
        float y = lerp(lerp(packed_luma(base), packed_luma(base + int2(1, 0)), weight.x),
                       lerp(packed_luma(base + int2(0, 1)),
                            packed_luma(base + int2(1, 1)), weight.x), weight.y);
        // Chroma is centered on each Y0/Y1 pair; clamp to the last pair's center column.
        float2 chroma_max = (pc.frame_size - float2(1.0, 0.5)) / pc.frame_size;
        float2 uv = sourceTexture.Sample(sourceSampler, min(input.uv_coord, chroma_max)).ga;
        return float4(convert_yuv(y, uv), 1.0);
    }
    float4 texel = sourceTexture.Sample(sourceSampler, input.uv_coord);
    if ((pc.flags & kFlagGrayscaleReplicate) != 0u) {
        texel = float4(texel.rrr, 1.0);
    }
    if ((pc.flags & kFlagSwizzleBGRA) != 0u) {
        texel = texel.bgra;
    }
    // Scanout is opaque: straight-alpha sources are shown as their color channels.
    return float4(texel.rgb, 1.0);
}
