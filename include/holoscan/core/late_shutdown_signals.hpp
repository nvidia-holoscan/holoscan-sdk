/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <memory>

#include <holoscan/holoscan_core_export.h>
#include <holoscan/core/errors.hpp>
#include <holoscan/core/expected.hpp>

namespace holoscan {

class RunSession;

/// @brief Adapt SIGINT and SIGTERM to cooperative stop after other process threads exist.
///
/// This explicit fallback uses async-signal-safe process dispositions instead of the stronger
/// signal-mask domain provided by `ManagedShutdownSignals`. It is intended for hosts where a
/// profiler or embedding runtime created threads before application startup. The first signal
/// requests cooperative stop; repeating the same signal uses the default disposition, not the
/// saved host handler. SIGINT followed by SIGTERM sets the same stop latch without escalation.
///
/// @warning This fallback overrides a prior \c SIG_IGN disposition. The first occurrence requests
/// cooperative stop, and repeating the same signal terminates the process by default. In contrast,
/// ManagedShutdownSignals preserves ignored signals. Successful close restores the saved
/// disposition.
///
/// Create, wait, close, and destroy this object on one thread. Only one instance may own the
/// process dispositions at a time, mutually exclusive with any managed domain. Prefer
/// `ManagedShutdownSignals` when it can be created before other participating threads.
class HOLOSCAN_CORE_EXPORT LateShutdownSignals {
 public:
  /// @brief Install the late-process SIGINT and SIGTERM dispositions.
  /// @note A setup failure permits retry only after successful rollback. A rollback failure
  /// blocks future late and managed ownership; exit or restart the application.
  /// @return A unique signal owner, or a bounded ownership or platform error.
  [[nodiscard]] static expected<LateShutdownSignals, Error> create() noexcept;

  /// @brief Return whether this open adapter observed a shutdown signal.
  /// @return False for a closed or moved-from handle; otherwise the latched signal state.
  [[nodiscard]] bool stop_requested() const noexcept;

  /// @brief Wait for a session and request cooperative stop after a shutdown signal.
  /// @param session Session whose external owner is waiting.
  /// @return Success after the session joins, or a closed-handle or wait error.
  /// @note Success reports joining, not successful execution. Inspect the session termination
  /// and diagnostics separately.
  [[nodiscard]] expected<void, Error> wait(RunSession& session) const noexcept;

  /// @brief Restore prior dispositions and SIGINT/SIGTERM mask membership on the creator.
  /// @note Changes to the creator's mask for other signals are preserved. Restoration attempts
  /// continue after an error. A restoration failure consumes the handle and blocks future late
  /// and managed ownership without claiming restored signal state; exit or restart the application.
  /// @note A wrong-thread call leaves the handle open for retry on its creator thread.
  /// @return Success, or an error for a closed handle, wrong thread, or restoration failure.
  [[nodiscard]] expected<void, Error> close() noexcept;

  /// @brief Transfer the handle without changing creator-thread affinity.
  LateShutdownSignals(LateShutdownSignals&&) noexcept;

  /// @brief Prevent copying exclusive process signal ownership.
  LateShutdownSignals(const LateShutdownSignals&) = delete;
  /// @brief Prevent sharing or replacing exclusive ownership through copy assignment.
  LateShutdownSignals& operator=(const LateShutdownSignals&) = delete;
  /// @brief Prevent replacing an owner whose signal state still requires restoration.
  LateShutdownSignals& operator=(LateShutdownSignals&&) = delete;

  /// @brief Restore process state on the creator thread when still open.
  /// @note Wrong-thread destruction attempts an error diagnostic and permanently blocks new
  /// late and managed signal owners, including the domain used by default \c run(plan). It does
  /// not restore the original process signal state; the application must exit or restart.
  /// Logging failures do not escape this destructor.
  ~LateShutdownSignals() noexcept;

 private:
  /// @brief Store creator-thread identity and saved signal restoration state.
  class Impl;
  /// @brief Adopt successfully installed signal state from the factory.
  /// @param impl Exclusive restoration state for the new open handle.
  explicit LateShutdownSignals(std::unique_ptr<Impl> impl) noexcept;

  std::unique_ptr<Impl> impl_;
};

}  // namespace holoscan
