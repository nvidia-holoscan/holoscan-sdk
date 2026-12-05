// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "layer_source.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <utility>

#include <cuda_runtime_api.h>

#include <holoscan/core/tensor_contract.hpp>
#include <holoscan/core/tensor_output_loan.hpp>

namespace compositor_example {
namespace {

constexpr DLDataType kRgbaDtype{kDLUInt, 8U, 1U};
constexpr dim3 kBlock{16U, 16U, 1U};

// The layer patterns. python/compositor_example.py compiles the same code with CuPy (as an
// extern "C" kernel); keep the two copies identical.
__device__ float smooth_step(float edge0, float edge1, float x) {
  const float t = fminf(fmaxf((x - edge0) / (edge1 - edge0), 0.0f), 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

__device__ float3 hue(float h) {
  h = (h - floorf(h)) * 6.0f;
  return make_float3(fminf(fmaxf(fabsf(h - 3.0f) - 1.0f, 0.0f), 1.0f),
                     fminf(fmaxf(2.0f - fabsf(h - 2.0f), 0.0f), 1.0f),
                     fminf(fmaxf(2.0f - fabsf(h - 4.0f), 0.0f), 1.0f));
}

__device__ unsigned char unorm8(float v) {
  return (unsigned char)(fminf(fmaxf(v, 0.0f), 1.0f) * 255.0f + 0.5f);
}

__global__ void render_layer(unsigned char* dst, unsigned int width, unsigned int height,
                             unsigned int layer, unsigned int frame) {
  const unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) {
    return;
  }
  const float u = ((float)x + 0.5f) / (float)width;
  const float v = ((float)y + 0.5f) / (float)height;
  const float aspect = (float)width / (float)height;
  const float t = (float)frame / 60.0f;
  const float pixel = 1.0f / (float)height;
  float3 color = make_float3(0.0f, 0.0f, 0.0f);
  float alpha = 0.0f;

  if (layer == 0u) {
    // Opaque background: a slow teal-to-indigo wave.
    const float wave = 0.5f + 0.5f * __sinf(6.2831853f * (u * 0.8f + v * 0.3f + t * 0.05f));
    color = make_float3(0.08f + 0.10f * wave, 0.20f + 0.25f * (1.0f - v), 0.35f + 0.35f * wave);
    alpha = 1.0f;
  } else if (layer == 1u) {
    // Three translucent discs orbiting the centre; where they overlap the nearest one wins.
    for (int i = 0; i < 3; ++i) {
      const float phase = t * 0.4f + (float)i * 2.0943951f;
      const float cx = 0.5f + 0.25f * __cosf(phase);
      const float cy = 0.5f + 0.25f * __sinf(phase);
      const float d = sqrtf((u - cx) * (u - cx) * aspect * aspect + (v - cy) * (v - cy));
      const float coverage = 1.0f - smooth_step(0.16f - pixel, 0.16f + pixel, d);
      const float a = 0.65f * coverage;
      if (a > alpha) {
        alpha = a;
        color = hue((float)i / 3.0f);
      }
    }
  } else if (layer == 2u) {
    // HUD: a dark translucent band with a sweeping marker, and a thin frame border.
    const float border = 4.0f * pixel;
    if (u * aspect < border || (1.0f - u) * aspect < border || v < border || 1.0f - v < border) {
      color = make_float3(1.0f, 1.0f, 1.0f);
      alpha = 0.4f;
    } else if (v > 0.82f && v < 0.94f) {
      const float sweep = 0.05f + 0.9f * (0.5f + 0.5f * __sinf(t * 1.5f));
      if (fabsf(u - sweep) < 0.012f) {
        color = make_float3(1.0f, 0.6f, 0.1f);
        alpha = 0.9f;
      } else {
        color = make_float3(0.02f, 0.02f, 0.05f);
        alpha = 0.55f;
      }
    }
  } else {
    // Faint diagonal stripes, a different hue and speed per extra layer.
    const float k = (float)(layer - 3u);
    const float s = (u * aspect + v) * 6.0f + t * (0.3f + 0.1f * k) + k * 0.37f;
    if (s - floorf(s) < 0.12f) {
      color = hue(0.13f * k + 0.1f);
      alpha = 0.3f;
    }
  }

  unsigned char* out = dst + ((size_t)y * width + x) * 4u;
  out[0] = unorm8(color.x);
  out[1] = unorm8(color.y);
  out[2] = unorm8(color.z);
  out[3] = unorm8(alpha);
}

}  // namespace

LayerSource::LayerSource(std::size_t layer_count, std::uint32_t width, std::uint32_t height,
                         std::chrono::nanoseconds period, std::uint64_t frame_limit)
    : width_(width), height_(height), period_(period), frame_limit_(frame_limit) {
  for (std::size_t index = 0; index < layer_count; ++index) {
    layers.emplace_back("layer_" + std::to_string(index));
  }
}

void LayerSource::setup(holoscan::OperatorSpec& spec) {
  const std::uint64_t frame_bytes = static_cast<std::uint64_t>(width_) * height_ * 4U;
  for (auto& port : layers) {
    spec.output(port)
        .max_emits_per_compute(1U)
        .tensor_field(holoscan::schema::ImageTensorFields::data)
        .produces_tensor(holoscan::TensorOutputSpec{
            .representation = {.memory_kind = holoscan::MemoryKind::kCudaDevice,
                               .dtype = kRgbaDtype,
                               .rank = 3U},
            .bounds = holoscan::tensor_bounds(frame_bytes),
            .storage = holoscan::TensorOutputStorage::kRuntimePool,
        });
  }
}

holoscan::Contract LayerSource::contract() const {
  holoscan::Contract result;
  result.trigger(holoscan::OnClock{.period = period_});
  if (frame_limit_ > 0U) {
    result.complete_after(holoscan::ComputeCalls{.limit = frame_limit_});
  }
  return result;
}

holoscan::expected<void, holoscan::Error> LayerSource::compute(
    holoscan::ExecutionContext& context) {
  const cudaStream_t stream = context.cuda_stream().get();
  if (stream == nullptr) {
    return holoscan::make_unexpected(holoscan::Error{holoscan::ErrorCode::kNotSupported,
                                                     "LayerSource requires a runtime CUDA stream"});
  }
  const std::uint32_t frame_index = frame_index_++;
  // One capture time for every layer, so CompositorOp's freshness window admits all of them.
  const holoscan::EmitOptions options{.capture_time = context.activation_time()};
  const std::array<std::int64_t, 3> shape{
      static_cast<std::int64_t>(height_), static_cast<std::int64_t>(width_), 4};
  const dim3 grid{(width_ + kBlock.x - 1U) / kBlock.x, (height_ + kBlock.y - 1U) / kBlock.y, 1U};

  // Top layer first, layer_0 last: CompositorOp fires on layer_0, and by then this frame's other
  // layers are already published.
  for (std::size_t index = layers.size(); index-- > 0;) {
    auto loan = layers[index].allocate_tensor(
        holoscan::TensorLoanRequest{.shape = shape, .dtype = kRgbaDtype});
    if (!loan) {
      return holoscan::make_unexpected(std::move(loan).error());
    }
    auto writer = loan->write(context.cuda_stream());
    if (!writer) {
      return holoscan::make_unexpected(std::move(writer).error());
    }
    render_layer<<<grid, kBlock, 0, stream>>>(static_cast<unsigned char*>(writer->data()),
                                              width_,
                                              height_,
                                              static_cast<unsigned int>(index),
                                              frame_index);
    if (const cudaError_t launched = cudaGetLastError(); launched != cudaSuccess) {
      return holoscan::make_unexpected(
          holoscan::Error{holoscan::ErrorCode::kFailure,
                          std::string("render_layer launch: ") + cudaGetErrorString(launched)});
    }
    if (auto committed = std::move(*writer).commit(); !committed) {
      return holoscan::make_unexpected(std::move(committed).error());
    }
    holoscan::schema::ImageT descriptor{};
    descriptor.width = static_cast<std::int32_t>(width_);
    descriptor.height = static_cast<std::int32_t>(height_);
    descriptor.encoding = holoscan::schema::ImageEncoding_RGBA8;
    if (auto emitted = layers[index].emit_tensor(std::move(*loan), descriptor, options); !emitted) {
      return emitted;
    }
  }
  return {};
}

}  // namespace compositor_example
