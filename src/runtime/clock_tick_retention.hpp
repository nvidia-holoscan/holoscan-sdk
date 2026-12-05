/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <limits>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <utility>

#include "../time/clock_registry_internal.hpp"
#include "temporal_input_cache.hpp"
#include "writer_preferring_shared_mutex.hpp"

namespace holoscan::detail {

// Serialize choosing a coalesced clock witness with replacing its Channel survivors. Stores only
// read the grid and pin, so they share this lock and never wait for one another. The owner takes
// it exclusively only to fix, release, or re-phase the witness, and never takes a Channel cache
// mutex while holding it. Channel mutation takes its cache mutex first, then this guard.
// A staged store keeps its shared hold through sample construction/assignment and promotion, so
// victim selection stays atomic with witness pinning. A pending owner stops new stores and waits
// only for those in flight (WriterPreferringSharedMutex).
// Empty polling and capacity probes acquire no clock guard.
class ClockTickRetention final {
 public:
  using ExclusiveLock = std::unique_lock<WriterPreferringSharedMutex>;

  struct Guard {
    std::shared_lock<WriterPreferringSharedMutex> lock;
    std::int64_t fence_ns{std::numeric_limits<std::int64_t>::max()};
    std::optional<std::int64_t> next_fence_ns{};
  };

  ClockTickRetention(RetainedClock clock, TimePoint phase, std::chrono::nanoseconds period)
      : clock_(std::move(clock)), phase_(phase), period_(period), next_(phase) {}

  [[nodiscard]] ClockId clock_id() const noexcept { return clock_.id(); }

  [[nodiscard]] ExclusiveLock lock_clock() noexcept { return ExclusiveLock{mutex_}; }

  // Called under lock_clock(), together with ClockTriggerPortBinding's schedule transaction.
  [[nodiscard]] bool pinned_locked() const noexcept { return pinned_.has_value(); }

  void pin_locked(TimePoint witness, std::optional<TimePoint> next) noexcept {
    pinned_ = witness;
    next_ = next;
  }

  void restart_locked(TimePoint phase) noexcept {
    phase_ = phase;
    next_ = phase;
    pinned_.reset();
  }

  [[nodiscard]] Guard protect() noexcept {
    std::shared_lock<WriterPreferringSharedMutex> lock{mutex_};
    // Before the next deadline, protect that future cut. After missed periods, protect the
    // latest due cut that the next clock drain would actually choose, not its stale next wake.
    std::int64_t fence = next_ ? next_->timestamp_ns : std::numeric_limits<std::int64_t>::max();
    auto now = clock_.now();
    if (now) {
      const CoalescingClockSchedule grid{phase_, period_};
      auto due = grid.peek_scheduled(*now);
      if (due && *due) {
        fence = std::max(fence, (**due).timestamp_ns);
      }
    }
    return {std::move(lock),
            pinned_ ? pinned_->timestamp_ns : fence,
            pinned_ ? std::optional{fence} : std::nullopt};
  }

  // All Channel inputs of this clock owner have acquired their activation claims. Arrivals may
  // now follow the future clock grid while compute runs; those claims protect the chosen batch.
  void release() noexcept {
    const auto lock = lock_clock();
    pinned_.reset();
  }

 private:
  WriterPreferringSharedMutex mutex_;
  RetainedClock clock_;
  TimePoint phase_;
  std::chrono::nanoseconds period_;
  std::optional<TimePoint> next_;
  std::optional<TimePoint> pinned_;
};

}  // namespace holoscan::detail
