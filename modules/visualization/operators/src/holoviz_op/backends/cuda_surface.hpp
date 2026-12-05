// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <utility>

#include <cuda.h>

namespace holoscan::visualization::backends {

/// Owns one CUDA surface object over a layer's slot texture, so that allocation rollback and
/// destruction release it before the texture.
struct CudaSurface {
  CUsurfObject handle = 0;
  CudaSurface() = default;
  CudaSurface(CudaSurface&& other) noexcept : handle(std::exchange(other.handle, 0)) {}
  CudaSurface(const CudaSurface&) = delete;
  CudaSurface& operator=(const CudaSurface&) = delete;
  CudaSurface& operator=(CudaSurface&&) = delete;
  ~CudaSurface() {
    if (handle != 0) {
      cuSurfObjectDestroy(handle);
    }
  }
};

}  // namespace holoscan::visualization::backends
