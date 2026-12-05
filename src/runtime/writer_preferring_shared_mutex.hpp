/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>

#include "busy_wait_pause.hpp"

namespace holoscan::detail {

/// Reader/writer mutex in which a waiting writer stops new readers.
///
/// \ref ClockTickRetention needs this policy. Stores into a clock owner's fenced inputs only read
/// the retained witness, so they share the lock and never wait for one another. The owner takes
/// it exclusively to pin, release, or re-phase that witness. Its next tick must then wait only for
/// the stores already in flight, at most one per fenced input. An unbroken run of overlapping
/// stores from several producers must not be able to delay it.
///
/// `std::shared_mutex` cannot express that portably. The standard leaves reader/writer priority
/// unspecified, and implementations differ:
/// - libstdc++ on glibc wraps a `pthread_rwlock_t`, which prefers readers by default. New readers
///   keep entering while a writer waits. `pthread_rwlockattr_setkind_np()` can change that, but
///   only on glibc.
/// - Microsoft's STL uses Windows slim reader/writer (SRW) locks, which are documented as neither
///   fair nor FIFO, so no order is promised.
/// - libc++ happens to stop new readers once a writer waits.
///
/// This mutex states the policy in standard C++20 instead, identically on every platform:
/// - Readers never wait for other readers.
/// - A writer first claims the writer bit; new readers then wait. The writer waits only for the
///   readers already inside.
/// - A waiter pauses briefly before blocking, because writers hold the lock for only a few loads
///   and stores. It then blocks in `std::atomic::wait`, which libstdc++ implements with futex and
///   Microsoft's STL with `WaitOnAddress`.
///
/// It meets the standard SharedMutex requirements, so `std::unique_lock` and `std::shared_lock`
/// work with it. It is neither recursive nor upgradable, and has no timed operations.
class WriterPreferringSharedMutex {
 public:
  WriterPreferringSharedMutex() = default;
  WriterPreferringSharedMutex(const WriterPreferringSharedMutex&) = delete;
  WriterPreferringSharedMutex& operator=(const WriterPreferringSharedMutex&) = delete;

  /// Acquire exclusive ownership, stopping new readers before waiting for current ones.
  void lock() noexcept {
    std::uint32_t observed = state_.load(std::memory_order_relaxed);
    for (;;) {
      if ((observed & kWriter) != 0U) {
        observed = wait_for_change(observed);
      } else if (state_.compare_exchange_weak(observed,
                                              observed | kWriter,
                                              std::memory_order_acquire,
                                              std::memory_order_relaxed)) {
        break;
      }
    }
    // No reader can enter now. Wait for the ones inside, whose release decrements this pairs with.
    observed |= kWriter;
    while (observed != kWriter) {
      observed = wait_for_change(observed);
    }
  }

  /// Acquire exclusive ownership only if no reader or writer holds or awaits the mutex.
  [[nodiscard]] bool try_lock() noexcept {
    std::uint32_t expected = 0U;
    return state_.compare_exchange_strong(
        expected, kWriter, std::memory_order_acquire, std::memory_order_relaxed);
  }

  /// Release exclusive ownership and wake every waiter.
  void unlock() noexcept {
    // Readers cannot enter while the writer bit is set, so the state is exactly the bit.
    state_.store(0U, std::memory_order_release);
    state_.notify_all();
  }

  /// Acquire shared ownership, waiting while a writer holds or awaits the mutex.
  void lock_shared() noexcept {
    std::uint32_t observed = state_.load(std::memory_order_relaxed);
    for (;;) {
      if ((observed & kWriter) != 0U) {
        observed = wait_for_change(observed);
      } else if (state_.compare_exchange_weak(observed,
                                              observed + 1U,
                                              std::memory_order_acquire,
                                              std::memory_order_relaxed)) {
        return;
      }
    }
  }

  /// Acquire shared ownership only if no writer holds or awaits the mutex.
  [[nodiscard]] bool try_lock_shared() noexcept {
    std::uint32_t observed = state_.load(std::memory_order_relaxed);
    while ((observed & kWriter) == 0U) {
      if (state_.compare_exchange_weak(
              observed, observed + 1U, std::memory_order_acquire, std::memory_order_relaxed)) {
        return true;
      }
    }
    return false;
  }

  /// Release shared ownership, waking a waiting writer if this was the last reader.
  void unlock_shared() noexcept {
    if (state_.fetch_sub(1U, std::memory_order_release) == (kWriter | 1U)) {
      state_.notify_all();
    }
  }

 private:
  static constexpr std::uint32_t kWriter = 1U << 31U;
  // Matches the pause the Runtime already allows before a periodic owner parks.
  static constexpr std::chrono::nanoseconds kSpinBeforeWait{2'000};

  // Return the first state that differs from observed: pause briefly, then block.
  [[nodiscard]] std::uint32_t wait_for_change(const std::uint32_t observed) noexcept {
    const auto spin_until = std::chrono::steady_clock::now() + kSpinBeforeWait;
    do {
      busy_wait_pause();
      if (const std::uint32_t current = state_.load(std::memory_order_acquire);
          current != observed) {
        return current;
      }
    } while (std::chrono::steady_clock::now() < spin_until);
    state_.wait(observed, std::memory_order_acquire);
    return state_.load(std::memory_order_acquire);
  }

  // The writer bit, plus the count of readers inside.
  std::atomic<std::uint32_t> state_{0U};
  static_assert(std::atomic<std::uint32_t>::is_always_lock_free);
};

}  // namespace holoscan::detail
