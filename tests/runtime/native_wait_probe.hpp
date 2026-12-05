/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <span>

#include "runtime/source_wait.hpp"

namespace holoscan::test {

// Fixed, append-only records make actual ppoll inventories inspectable without holding an
// owner, allocating on its path, or confusing the control slot with application descriptors.
class NativeWaitProbe : public detail::RuntimeExternalWaitObserver {
 public:
  struct Record {
    std::atomic_bool published{};
    std::uint32_t owner{};
    std::array<pollfd, 8U> descriptors{};
    std::size_t count{};
    bool returned{};
    int result{};
    int error{};
    std::chrono::steady_clock::time_point submitted_at{};
    std::chrono::steady_clock::time_point deadline{};
  };

  void submitted(std::uint32_t owner, std::span<const pollfd> descriptors,
                 std::chrono::steady_clock::time_point deadline) noexcept final {
    record(owner, descriptors, false, 0, 0, deadline);
    before_wait(owner, descriptors);
  }

  void returned(std::uint32_t owner, std::span<const pollfd> descriptors, int result,
                int error) noexcept final {
    record(owner, descriptors, true, result, error, {});
    after_wait(owner, descriptors, result, error);
  }

  template <class Predicate>
  std::size_t count_if(Predicate predicate) const {
    std::size_t result{};
    for (const auto& entry : records_) {
      if (entry.published.load(std::memory_order_acquire) && predicate(entry)) {
        ++result;
      }
    }
    return result;
  }

  bool overflowed() const noexcept { return overflow_.load(std::memory_order_relaxed); }
  std::size_t recorded() const noexcept { return next_.load(std::memory_order_relaxed); }

 protected:
  virtual void before_wait(std::uint32_t, std::span<const pollfd>) noexcept {}
  virtual void after_wait(std::uint32_t, std::span<const pollfd>, int, int) noexcept {}

 private:
  void record(std::uint32_t owner, std::span<const pollfd> descriptors, bool returned, int result,
              int error, std::chrono::steady_clock::time_point deadline) noexcept {
    const auto submitted_at =
        returned ? std::chrono::steady_clock::time_point{} : std::chrono::steady_clock::now();
    const auto index = next_.fetch_add(1U, std::memory_order_relaxed);
    if (index >= records_.size() || descriptors.size() > records_.front().descriptors.size()) {
      overflow_.store(true, std::memory_order_relaxed);
      return;
    }
    auto& entry = records_[index];
    entry.owner = owner;
    entry.count = descriptors.size();
    std::ranges::copy(descriptors, entry.descriptors.begin());
    entry.returned = returned;
    entry.result = result;
    entry.error = error;
    entry.submitted_at = submitted_at;
    entry.deadline = deadline;
    entry.published.store(true, std::memory_order_release);
  }

  std::array<Record, 1024U> records_{};
  std::atomic<std::size_t> next_{};
  std::atomic_bool overflow_{};
};

}  // namespace holoscan::test
