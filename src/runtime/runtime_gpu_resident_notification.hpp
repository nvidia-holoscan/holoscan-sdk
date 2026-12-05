// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime_api.h>

#include <atomic>
#include <memory>
#include <mutex>
#include <utility>

#include "source_wait.hpp"

namespace holoscan::detail {
inline const char* gpu_resident_terminal_wait_violation(
    const RuntimeWakeState& wake, bool incomplete_poll, bool freshness_pending,
    bool completion_pending, bool terminal_drain_pending,
    bool external_wake_pending = false) noexcept {
#if defined(__linux__)
  external_wake_pending |= wake.external_control_descriptor() >= 0;
#else
  static_cast<void>(wake);
#endif
  if (external_wake_pending) {
    return "external_control_wake";
  }
  if (incomplete_poll) {
    return "incomplete_poll";
  }
  if (freshness_pending) {
    return "freshness_input_fence";
  }
  if (completion_pending) {
    return "completion_receiver";
  }
  if (terminal_drain_pending) {
    return "input_terminal_drain";
  }
  return nullptr;
}

inline bool gpu_resident_terminal_wait_allowed(const RuntimeWakeState& wake, bool incomplete_poll,
                                               bool freshness_pending, bool completion_pending,
                                               bool terminal_drain_pending) noexcept {
  return gpu_resident_terminal_wait_violation(wake,
                                              incomplete_poll,
                                              freshness_pending,
                                              completion_pending,
                                              terminal_drain_pending) == nullptr;
}

// A terminal CUDA callback owns only this host notification state. It never borrows graph,
// mapped control, Operator or RunSession storage and never calls a CUDA API.
struct RuntimeGPUResidentCompletion {
  void deliver(cudaError_t value) noexcept {
    // Keep notification storage alive throughout delivery after the native owner is released.
    const auto retained = std::move(callback_lease);
    publish(value);
  }
  void publish(cudaError_t value) noexcept {
    status.store(value, std::memory_order_release);
    const std::lock_guard lock{mutex};
    if (wake) {
      wake->signal();
    }
  }
  std::shared_ptr<RuntimeGPUResidentCompletion> callback_lease;
  std::atomic<cudaError_t> status{cudaErrorNotReady};
  std::mutex mutex;
  RuntimeWakeState* wake{};
};

// This is the exact native entry point registered by the controller. The standalone host
// regression links it without any CUDA or Holoscan library: CUDA calls in this path fail to link.
inline void CUDART_CB gpu_resident_terminal_callback(cudaStream_t, cudaError_t status,
                                                     void* opaque) {
  static_cast<RuntimeGPUResidentCompletion*>(opaque)->deliver(status);
}

// Registration failure releases the callback reference immediately. The supported error path
// assumes that a failed registration does not deliver a callback. Successful registration keeps
// its reference until delivery, including delivery before the registration call returns.
template <typename RegisterCallback>
inline cudaError_t register_gpu_resident_terminal_callback(
    cudaStream_t stream, const std::shared_ptr<RuntimeGPUResidentCompletion>& completion,
    RegisterCallback register_callback) noexcept {
  completion->callback_lease = completion;
  const auto status =
      register_callback(stream, gpu_resident_terminal_callback, completion.get(), 0U);
  if (status != cudaSuccess) {
    completion->callback_lease.reset();
  }
  return status;
}

// The partition's dispatch state owns this registration. Its destruction disconnects the wake
// before session storage can disappear, including when native owners remain in quarantine.
// The mutex also fences an already-entered callback against destruction of its wake target.
class RuntimeGPUResidentWakeRegistration final {
 public:
  RuntimeGPUResidentWakeRegistration(std::shared_ptr<RuntimeGPUResidentCompletion> completion,
                                     RuntimeWakeState& wake)
      : completion_(std::move(completion)) {
    const std::lock_guard lock{completion_->mutex};
    completion_->wake = &wake;
    if (completion_->status.load(std::memory_order_acquire) != cudaErrorNotReady) {
      wake.signal();
    }
  }
  RuntimeGPUResidentWakeRegistration(const RuntimeGPUResidentWakeRegistration&) = delete;
  RuntimeGPUResidentWakeRegistration& operator=(const RuntimeGPUResidentWakeRegistration&) = delete;
  ~RuntimeGPUResidentWakeRegistration() {
    const std::lock_guard lock{completion_->mutex};
    completion_->wake = nullptr;
  }

 private:
  std::shared_ptr<RuntimeGPUResidentCompletion> completion_;
};
}  // namespace holoscan::detail
