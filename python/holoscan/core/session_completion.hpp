/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <atomic>
#include <exception>
#include <memory>

#include "../../../src/runtime/session_terminal_observer.hpp"
#include "session_reaper.hpp"

namespace holoscan::python::detail {

class SessionJoinCoordinator;

/// One native completion record per asynchronously observed run, shared by every passive waiter.
/// The descriptor becomes readable only after RunSession::wait() has physically joined the run.
class SessionCompletion final : public holoscan::detail::RunSessionTerminalObserver,
                                public std::enable_shared_from_this<SessionCompletion> {
 public:
  [[nodiscard]] static std::shared_ptr<SessionCompletion> create(
      const std::shared_ptr<RunSessionReaper::Node>& node);
  ~SessionCompletion() override;

  [[nodiscard]] int fileno() const noexcept { return descriptor_; }
  [[nodiscard]] bool completed() const noexcept {
    return completed_.load(std::memory_order_acquire);
  }
  void result() const;
  void terminal_ready() noexcept override;

  /// Wait for already-admitted native join jobs before interpreter finalization; no GIL held.
  static void drain_existing();

  /// Release joined ownership from an interpreter entry point holding the GIL.
  static void destroy_retired() noexcept;

  /// Close or install the interpreter handoff; shutdown drains previously admitted notifications.
  static void set_retirement_notifier(RunSessionReaper::RetirementNotifier notifier) noexcept;

 private:
  SessionCompletion(std::shared_ptr<RunSessionReaper::Node> node,
                    SessionJoinCoordinator& coordinator, int descriptor);

  std::shared_ptr<RunSessionReaper::Node> node_;
  SessionJoinCoordinator& coordinator_;
  int descriptor_;
  std::atomic_bool completed_{};
  std::exception_ptr failure_;
  std::shared_ptr<SessionCompletion> next_;
  friend class SessionJoinCoordinator;
  friend class SessionCompletionTestAccess;
};

}  // namespace holoscan::python::detail
