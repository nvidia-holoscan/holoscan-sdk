/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Selects one planned CUDA device for a bounded Runtime operation and restores the prior device.

#pragma once

#include <cuda_runtime_api.h>

#include <holoscan/core/errors.hpp>
#include <holoscan/core/memory_kind.hpp>

namespace holoscan::detail {

class ScopedCudaDevice final {
 public:
  explicit ScopedCudaDevice(DeviceId requested) noexcept {
    if (!requested.valid()) {
      status_ = cudaErrorInvalidDevice;
      return;
    }
    api_ = "cudaGetDevice";
    status_ = cudaGetDevice(&previous_);
    if (status_ != cudaSuccess) {
      return;
    }
    if (previous_ != requested.value) {
      api_ = "cudaSetDevice";
      status_ = cudaSetDevice(requested.value);
      if (status_ != cudaSuccess) {
        return;
      }
      changed_ = true;
    }
    active_ = true;
  }

  ~ScopedCudaDevice() {
    if (changed_) {
      static_cast<void>(cudaSetDevice(previous_));
    }
  }

  [[nodiscard]] bool active() const noexcept { return active_; }
  [[nodiscard]] cudaError_t status() const noexcept { return status_; }
  [[nodiscard]] const char* api() const noexcept { return api_; }
  [[nodiscard]] Error error() const noexcept {
    Error result{ErrorCode::kFailure};
    try {
      result.message.assign(api_).append(": ").append(cudaGetErrorName(status_));
    } catch (...) {
      // Retain the typed failure if diagnostic storage cannot be allocated.
    }
    return result;
  }

 private:
  cudaError_t status_{cudaSuccess};
  const char* api_{"CUDA device selection"};
  int previous_{};
  bool active_{};
  bool changed_{};
};

}  // namespace holoscan::detail
