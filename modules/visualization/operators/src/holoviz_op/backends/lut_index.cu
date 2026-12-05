// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <type_traits>

#include <cuda_runtime.h>

#include "holoviz_op/backends/lut_index.hpp"

namespace holoscan::visualization::backends {
namespace {

template <typename T>
__device__ uint32_t to_index(T value, uint32_t last) {
  if constexpr (std::is_floating_point_v<T>) {
    // NaN and values below 0 select entry 0; floorf() matches the HSDK 4 unnormalized lookup.
    if (!(value > 0.0F)) {
      return 0U;
    }
    const float index = floorf(value);
    return index >= static_cast<float>(last) ? last : static_cast<uint32_t>(index);
  } else if constexpr (std::is_signed_v<T>) {
    return value <= 0 ? 0U : min(static_cast<uint32_t>(value), last);
  } else {
    return min(static_cast<uint32_t>(value), last);
  }
}

template <typename T>
__global__ void lut_index(const unsigned char* source, size_t pitch, uint32_t width,
                          uint32_t height, uint32_t last, cudaSurfaceObject_t destination) {
  const uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) {
    return;
  }
  const T value = reinterpret_cast<const T*>(source + static_cast<size_t>(y) * pitch)[x];
  surf2Dwrite(to_index(value, last), destination, x * sizeof(uint32_t), y);
}

template <typename T>
cudaError_t launch(CUdeviceptr source, size_t pitch, uint32_t width, uint32_t height, uint32_t last,
                   CUsurfObject destination, CUstream stream) {
  const dim3 block(32, 8);
  const dim3 grid((width - 1) / block.x + 1, (height - 1) / block.y + 1);
  lut_index<T><<<grid, block, 0, stream>>>(
      reinterpret_cast<const unsigned char*>(source), pitch, width, height, last, destination);
  return cudaGetLastError();
}

}  // namespace

cudaError_t launch_lut_index(CUdeviceptr source, size_t pitch, LutIndexType type, uint32_t width,
                             uint32_t height, uint32_t lut_size, CUsurfObject destination,
                             CUstream stream) {
  if (width == 0 || height == 0 || lut_size == 0) {
    return cudaErrorInvalidValue;
  }
  const uint32_t last = lut_size - 1U;
  switch (type) {
    case LutIndexType::kUint8:
      return launch<uint8_t>(source, pitch, width, height, last, destination, stream);
    case LutIndexType::kUint16:
      return launch<uint16_t>(source, pitch, width, height, last, destination, stream);
    case LutIndexType::kUint32:
      return launch<uint32_t>(source, pitch, width, height, last, destination, stream);
    case LutIndexType::kInt8:
      return launch<int8_t>(source, pitch, width, height, last, destination, stream);
    case LutIndexType::kInt16:
      return launch<int16_t>(source, pitch, width, height, last, destination, stream);
    case LutIndexType::kInt32:
      return launch<int32_t>(source, pitch, width, height, last, destination, stream);
    case LutIndexType::kFloat32:
      return launch<float>(source, pitch, width, height, last, destination, stream);
  }
  return cudaErrorInvalidValue;
}

}  // namespace holoscan::visualization::backends
