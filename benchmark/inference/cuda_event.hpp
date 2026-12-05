// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuda_runtime.h>

// Own a timing event even when a later CUDA call or sample allocation fails.
struct ScopedCudaEvent final {
  cudaEvent_t handle{nullptr};

  ScopedCudaEvent() = default;
  ScopedCudaEvent(const ScopedCudaEvent&) = delete;
  ScopedCudaEvent& operator=(const ScopedCudaEvent&) = delete;

  ~ScopedCudaEvent() {
    if (handle != nullptr) {
      static_cast<void>(cudaEventDestroy(handle));
    }
  }
};
