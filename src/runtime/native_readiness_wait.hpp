/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <atomic>
#include <cstdint>
#include <limits>

namespace holoscan::detail {

// Epoch exhaustion disables reuse permanently; it never fails retirement or wraps to an old
// identity. Zero is also the conservative default for a binding without an identity contract.
[[nodiscard]] constexpr std::uint64_t next_native_wait_epoch(std::uint64_t epoch) noexcept {
  return epoch == 0U || epoch == std::numeric_limits<std::uint64_t>::max() ? 0U : epoch + 1U;
}

inline void advance_native_wait_epoch(std::atomic<std::uint64_t>& epoch) noexcept {
  auto previous = epoch.load(std::memory_order_relaxed);
  while (previous != 0U && !epoch.compare_exchange_weak(previous,
                                                        next_native_wait_epoch(previous),
                                                        std::memory_order_relaxed,
                                                        std::memory_order_relaxed)) {
  }
}

}  // namespace holoscan::detail
