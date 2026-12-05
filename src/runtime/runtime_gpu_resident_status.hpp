/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <holoscan/core/errors.hpp>
#include <holoscan/core/execution_plan_ids.hpp>
#include <holoscan/core/expected.hpp>
#include <holoscan/core/run_session.hpp>

#include "runtime_callback_context.hpp"

namespace holoscan::detail {

/// Cold-path, run-owned status publication. Public views retain only this state, never native
/// CUDA resources or the RunSessionState. Every terminal transition wakes all startup waiters.
class GPUResidentRunState final {
 public:
  enum class Phase { kNotSelected, kStarting, kRunning, kClosed, kFailed };
  struct Entry {
    ExecutionPartitionId partition;
    Phase phase;
    std::string reason{};
  };

  explicit GPUResidentRunState(std::vector<Entry> entries) : entries_(std::move(entries)) {}

  [[nodiscard]] bool is_running(ExecutionPartitionId partition) const noexcept {
    const std::lock_guard lock{mutex_};
    return phase(partition) == Phase::kRunning;
  }

  [[nodiscard]] expected<void, Error> wait_until_running(ExecutionPartitionId partition) {
    if (runtime_callback_context_restricted()) {
      return make_unexpected(Error{ErrorCode::kInvalidArgument});
    }
    std::unique_lock lock{mutex_};
    cv_.wait(lock, [&] { return phase(partition) != Phase::kStarting; });
    return result(partition);
  }

  [[nodiscard]] expected<void, Error> wait_until_running_for(ExecutionPartitionId partition,
                                                             std::chrono::nanoseconds timeout) {
    if (runtime_callback_context_restricted()) {
      return make_unexpected(Error{ErrorCode::kInvalidArgument});
    }
    std::unique_lock lock{mutex_};
    if (!cv_.wait_for(lock, timeout, [&] { return phase(partition) != Phase::kStarting; })) {
      return make_unexpected(Error{ErrorCode::kTimeout});
    }
    return result(partition);
  }

  void publish(ExecutionPartitionId partition, bool selected, std::string reason = {}) noexcept {
    const std::lock_guard lock{mutex_};
    const auto entry = std::ranges::find(entries_, partition, &Entry::partition);
    if (entry != entries_.end() && entry->phase == Phase::kStarting) {
      entry->reason = std::move(reason);
      entry->phase = selected ? Phase::kRunning : Phase::kNotSelected;
    }
    cv_.notify_all();
  }

  // Preserve the first session failure for every live or already-failed candidate, including
  // admission failures published before diagnostics. Closed and host-selected results retain
  // their original meaning. Allocation failure must not interrupt terminal publication.
  void record_failure(std::string_view reason) noexcept {
    const std::lock_guard lock{mutex_};
    for (auto& entry : entries_) {
      if ((entry.phase != Phase::kStarting && entry.phase != Phase::kRunning &&
           entry.phase != Phase::kFailed) ||
          !entry.reason.empty()) {
        continue;
      }
      try {
        entry.reason.assign(reason);
      } catch (...) {
        // Diagnostic text is optional when allocation fails.
      }
    }
  }

  void close_partition(ExecutionPartitionId partition, bool failed = false) noexcept {
    const std::lock_guard lock{mutex_};
    for (auto& entry : entries_) {
      if (entry.partition == partition &&
          (entry.phase == Phase::kStarting || entry.phase == Phase::kRunning)) {
        entry.phase = failed ? Phase::kFailed : Phase::kClosed;
      }
    }
    cv_.notify_all();
  }

  void close(bool failed = false) noexcept {
    const std::lock_guard lock{mutex_};
    for (auto& entry : entries_) {
      if (entry.phase == Phase::kStarting || entry.phase == Phase::kRunning) {
        entry.phase = failed ? Phase::kFailed : Phase::kClosed;
      }
    }
    cv_.notify_all();
  }

 private:
  [[nodiscard]] expected<void, Error> result(ExecutionPartitionId partition) const {
    switch (phase(partition)) {
      case Phase::kRunning:
        return {};
      case Phase::kNotSelected: {
        const auto entry = std::ranges::find(entries_, partition, &Entry::partition);
        return make_unexpected(Error{ErrorCode::kNotSupported, entry->reason});
      }
      case Phase::kFailed: {
        const auto entry = std::ranges::find(entries_, partition, &Entry::partition);
        return make_unexpected(Error{ErrorCode::kFailure, entry->reason});
      }
      default:
        return make_unexpected(Error{ErrorCode::kClosed});
    }
  }

  [[nodiscard]] Phase phase(ExecutionPartitionId partition) const noexcept {
    const auto entry = std::ranges::find(entries_, partition, &Entry::partition);
    return entry == entries_.end() ? Phase::kClosed : entry->phase;
  }
  mutable std::mutex mutex_;
  std::condition_variable cv_;
  std::vector<Entry> entries_;
};

// Source-private bridge for Python signal-aware waiting. The public C++ wait remains unbounded.
class HOLOSCAN_CORE_EXPORT GPUResidentStatusAccess final {
 public:
  [[nodiscard]] static expected<void, Error> wait_for(const GPUResidentStatus& status,
                                                      std::chrono::nanoseconds timeout);

  [[nodiscard]] static GPUResidentStatus make(std::shared_ptr<GPUResidentRunState> state,
                                              ExecutionPartitionId partition) {
    return GPUResidentStatus{std::move(state), partition};
  }
};

}  // namespace holoscan::detail
