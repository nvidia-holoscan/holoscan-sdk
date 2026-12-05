// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
namespace holoscan::detail {
struct GPUControl {
  // CUDA guarantees system-scope atomic loads/stores on naturally aligned mapped 4-byte words,
  // independently of hostNativeAtomicSupported. Over-align the word to 16 bytes; accesses remain
  // 4 bytes, so the documentation's separate 16-byte-access caveat does not apply.
  // https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cuda-cpp-memory-model.html#atomicity
  alignas(16) std::uint32_t stop{};
  std::uint32_t error{};
  std::uint32_t protocol_error{};
  std::uint64_t completed{};
};
static_assert(alignof(GPUControl) >= 16U && offsetof(GPUControl, stop) % 16U == 0U);

inline void publish_gpu_resident_stop(GPUControl* control) noexcept {
  if (control) {
    std::atomic_ref<std::uint32_t>{control->stop}.store(1U, std::memory_order_release);
  }
}
}  // namespace holoscan::detail
