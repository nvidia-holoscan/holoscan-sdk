/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <atomic>
#include <cstdint>

namespace holoscan::detail::runtime_internal {

// Pool stays opaque here so tests can exercise the same admission protocol without Core linkage.
template <typename Pool>
class OutputPoolReferenceControl final {
 public:
  explicit OutputPoolReferenceControl(Pool* pool) noexcept : pool_(pool) {}

  [[nodiscard]] Pool* acquire() noexcept {
    return acquire_impl([] {});
  }

  void release() noexcept {
    // Only detach waits for this count. Read the flag after decrementing: if it is still
    // false, a later detach sees zero or a late admission, whose second check rejects it.
    // That closing rollback also notifies; if detach already observed this pin, notify it.
    // The callback retains this control through the flag load even after releasing its pin.
    if (in_flight_.fetch_sub(1U, std::memory_order_seq_cst) == 1U &&
        detaching_.load(std::memory_order_seq_cst)) {
      in_flight_.notify_all();
    }
  }

  void detach() noexcept {
    detaching_.store(true, std::memory_order_seq_cst);
    pool_.store(nullptr, std::memory_order_seq_cst);
    std::uint32_t current = in_flight_.load(std::memory_order_seq_cst);
    while (current != 0U) {
      in_flight_.wait(current, std::memory_order_seq_cst);
      current = in_flight_.load(std::memory_order_seq_cst);
    }
  }

 private:
  friend struct OutputPoolReferenceControlTestAccess;

  template <typename Observe>
  [[nodiscard]] Pool* acquire_impl(Observe observe) noexcept {
    // The admission flag and count need one total order: detach must see this pin or
    // the second flag check must see closure. Acquire/release alone permits both to miss.
    if (detaching_.load(std::memory_order_seq_cst)) {
      return nullptr;
    }
    // The production observer is empty; tests can pause this admission without runtime hooks.
    observe();
    in_flight_.fetch_add(1U, std::memory_order_seq_cst);
    if (detaching_.load(std::memory_order_seq_cst)) {
      release();
      return nullptr;
    }
    auto* const result = pool_.load(std::memory_order_seq_cst);
    if (result == nullptr) {
      release();
    }
    return result;
  }

  std::atomic<Pool*> pool_{};
  std::atomic<std::uint32_t> in_flight_{};
  std::atomic_bool detaching_{};
};

}  // namespace holoscan::detail::runtime_internal
