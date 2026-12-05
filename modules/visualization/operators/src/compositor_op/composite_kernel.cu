// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdint>

#include <cuda_runtime.h>

#include "compositor_op/composite_kernel.hpp"

namespace holoscan::visualization::compositor::detail {
namespace {

constexpr float kInv255 = 1.0F / 255.0F;
constexpr unsigned kBlockX = 32U;
constexpr unsigned kBlockY = 8U;
constexpr unsigned kMaxGridY = 65535U;

/// Running composite of one pixel, color premultiplied by alpha, all in [0, 1].
struct Accumulator {
  float r = 0.0F;
  float g = 0.0F;
  float b = 0.0F;
  float a = 0.0F;
};

// Straight-alpha "over" in premultiplied form: P = c_s a_s + P (1 - a_s), A = a_s + A (1 - a_s).
// Dividing P by A at the end yields the straight-alpha result of the bottom-to-top chain.
__device__ __forceinline__ void blend_over(Accumulator& acc, std::uint32_t rgba) {
  const float alpha = static_cast<float>(rgba >> 24U) * kInv255;
  const float scale = alpha * kInv255;
  const float keep = 1.0F - alpha;
  acc.r = static_cast<float>(rgba & 0xFFU) * scale + acc.r * keep;
  acc.g = static_cast<float>((rgba >> 8U) & 0xFFU) * scale + acc.g * keep;
  acc.b = static_cast<float>((rgba >> 16U) & 0xFFU) * scale + acc.b * keep;
  acc.a = alpha + acc.a * keep;
}

__device__ __forceinline__ std::uint32_t to_unorm8(float value) {
  return __float2uint_rn(__saturatef(value) * 255.0F);
}

__device__ __forceinline__ std::uint32_t pack(const Accumulator& acc) {
  // Fully transparent pixels have no defined color; emit transparent black.
  const float unpremultiply = acc.a > 0.0F ? __frcp_rn(acc.a) : 0.0F;
  return to_unorm8(acc.r * unpremultiply) | (to_unorm8(acc.g * unpremultiply) << 8U) |
         (to_unorm8(acc.b * unpremultiply) << 16U) | (to_unorm8(acc.a) << 24U);
}

template <typename Pixel>
__device__ __forceinline__ const Pixel* input_row(const CompositeArgs& args, std::int32_t layer,
                                                  std::int64_t y) {
  return reinterpret_cast<const Pixel*>(args.layers[layer] + y * args.layer_pitches[layer]);
}

template <typename Pixel>
__device__ __forceinline__ Pixel* output_row(const CompositeArgs& args, std::int64_t y) {
  return reinterpret_cast<Pixel*>(args.output + y * args.output_pitch);
}

// One RGBA8 pixel from a row that may only be byte-aligned, packed as blend_over() expects.
__device__ __forceinline__ std::uint32_t load_bytes(const std::uint8_t* pixel) {
  return static_cast<std::uint32_t>(__ldg(pixel)) |
         (static_cast<std::uint32_t>(__ldg(pixel + 1)) << 8U) |
         (static_cast<std::uint32_t>(__ldg(pixel + 2)) << 16U) |
         (static_cast<std::uint32_t>(__ldg(pixel + 3)) << 24U);
}

__device__ __forceinline__ void store_bytes(std::uint8_t* pixel, std::uint32_t rgba) {
  pixel[0] = static_cast<std::uint8_t>(rgba);
  pixel[1] = static_cast<std::uint8_t>(rgba >> 8U);
  pixel[2] = static_cast<std::uint8_t>(rgba >> 16U);
  pixel[3] = static_cast<std::uint8_t>(rgba >> 24U);
}

// One pixel per thread: one 4-byte read per layer and one 4-byte write when every base and pitch
// is word-aligned, otherwise four 1-byte accesses each.
template <bool kWordAligned>
__global__ void composite_x1(const CompositeArgs args) {
  const std::int64_t x = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (x >= args.width) {
    return;
  }
  for (std::int64_t y = static_cast<std::int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
       y < args.height;
       y += static_cast<std::int64_t>(gridDim.y) * blockDim.y) {
    Accumulator acc;
    for (std::int32_t layer = 0; layer < args.layer_count; ++layer) {
      if constexpr (kWordAligned) {
        blend_over(acc, __ldg(input_row<std::uint32_t>(args, layer, y) + x));
      } else {
        blend_over(acc, load_bytes(input_row<std::uint8_t>(args, layer, y) + x * 4));
      }
    }
    if constexpr (kWordAligned) {
      output_row<std::uint32_t>(args, y)[x] = pack(acc);
    } else {
      store_bytes(output_row<std::uint8_t>(args, y) + x * 4, pack(acc));
    }
  }
}

// Four pixels per thread: one 16-byte read per layer, one 16-byte write.
__global__ void composite_x4(const CompositeArgs args) {
  const std::int64_t quad = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (quad >= args.width / 4) {
    return;
  }
  for (std::int64_t y = static_cast<std::int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
       y < args.height;
       y += static_cast<std::int64_t>(gridDim.y) * blockDim.y) {
    Accumulator acc[4];
    for (std::int32_t layer = 0; layer < args.layer_count; ++layer) {
      const uint4 pixels = __ldg(input_row<uint4>(args, layer, y) + quad);
      blend_over(acc[0], pixels.x);
      blend_over(acc[1], pixels.y);
      blend_over(acc[2], pixels.z);
      blend_over(acc[3], pixels.w);
    }
    output_row<uint4>(args, y)[quad] =
        make_uint4(pack(acc[0]), pack(acc[1]), pack(acc[2]), pack(acc[3]));
  }
}

bool aligned16(const void* pointer) {
  return (reinterpret_cast<std::uintptr_t>(pointer) & 15U) == 0U;
}

bool aligned4(const void* pointer) {
  return (reinterpret_cast<std::uintptr_t>(pointer) & 3U) == 0U;
}

bool vectorizable(const CompositeArgs& args) {
  if (args.width % 4 != 0 || !aligned16(args.output) || args.output_pitch % 16 != 0) {
    return false;
  }
  for (std::int32_t layer = 0; layer < args.layer_count; ++layer) {
    if (!aligned16(args.layers[layer]) || args.layer_pitches[layer] % 16 != 0) {
      return false;
    }
  }
  return true;
}

bool word_aligned(const CompositeArgs& args) {
  if (!aligned4(args.output) || args.output_pitch % 4 != 0) {
    return false;
  }
  for (std::int32_t layer = 0; layer < args.layer_count; ++layer) {
    if (!aligned4(args.layers[layer]) || args.layer_pitches[layer] % 4 != 0) {
      return false;
    }
  }
  return true;
}

}  // namespace

cudaError_t launch_composite(const CompositeArgs& args, cudaStream_t stream) {
  if (args.width <= 0 || args.height <= 0) {
    return cudaSuccess;
  }
  if (args.layer_count <= 0 || args.layer_count > static_cast<std::int32_t>(kMaxCompositeLayers)) {
    return cudaErrorInvalidValue;
  }
  const bool x4 = vectorizable(args);
  const auto columns = static_cast<unsigned>(x4 ? args.width / 4 : args.width);
  const dim3 block(kBlockX, kBlockY);
  const dim3 grid(
      (columns + kBlockX - 1U) / kBlockX,
      std::min((static_cast<unsigned>(args.height) + kBlockY - 1U) / kBlockY, kMaxGridY));
  if (x4) {
    composite_x4<<<grid, block, 0, stream>>>(args);
  } else if (word_aligned(args)) {
    composite_x1<true><<<grid, block, 0, stream>>>(args);
  } else {
    composite_x1<false><<<grid, block, 0, stream>>>(args);
  }
  return cudaGetLastError();
}

}  // namespace holoscan::visualization::compositor::detail
