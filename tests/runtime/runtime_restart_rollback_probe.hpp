/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>

#include "runtime/runtime_test_controls.hpp"

namespace holoscan::test {

// Retain acceptance-before-release and per-sink delivery observations for
// RunSessionTest.RolledBackRestartPreservesFrozenFanoutValues without changing the general
// Channel probe. The source waits for the first sink's pause and the second sink's first value.
struct RuntimeRestartRollbackProbeState {
  static void reset();
  static void record_sink(std::uint32_t value, bool first_sink) noexcept;

  // Configured before run_async; unchanged until its full wait completes.
  static inline std::shared_ptr<detail::RuntimePreDispatchTestControl>
      rollback_pre_dispatch_control;
  static inline std::atomic_bool rollback_pause_observed{};
  static inline std::atomic<std::size_t> rollback_first_sink_count_at_pause{};
  // Guarded by mutex while running; read only after full wait. Retain two values, count all.
  static inline std::mutex mutex;
  static inline std::condition_variable cv;
  static inline std::atomic_bool second_sink_observed_before_restart{};
  static inline std::array<std::array<std::uint32_t, 2U>, 2U> sink_values_by_owner{};
  static inline std::array<std::size_t, 2U> sink_counts_by_owner{};
};

}  // namespace holoscan::test
