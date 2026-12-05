/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../../src/runtime/runtime_lifecycle_progress.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <memory>
#include <mutex>
#include <utility>

#include <holoscan/core/run_session.hpp>

namespace holoscan::python::detail {

/// Process-lifetime cleanup owner for sessions finalized from a forbidden wait context.
/// A hosted-language session can enter callbacks or release language-owned state on this worker;
/// adapters must therefore make teardown safe when their interpreter is unavailable or finalizing.
/// Interpreter shutdown closes run admission and drains this owner before Python finalization.
/// Representative: RunSessionReaperTest.StopsAndJoinsAnAbandonedSession.
class RunSessionReaper final {
 public:
  using RetirementNotifier = void (*)() noexcept;

  struct Retirement {
    virtual ~Retirement() noexcept = default;
    virtual void request_stop() noexcept = 0;
    virtual void join() = 0;
  };

  struct Node final : Retirement {
    explicit Node(RunSession&& value, ExecutionPlan retained_plan = {}) noexcept
        : progress(holoscan::detail::session_lifecycle_progress(value)),
          session(std::move(value)),
          plan(std::move(retained_plan)) {}

    // Language-owned state the session can still call into, such as Python constructor
    // callbacks. Declared first so it is destroyed after the session; it is responsible for its
    // own interpreter safety.
    std::shared_ptr<void> language_state;
    void request_stop() noexcept override { session.request_stop(); }
    void join() override {
      session.wait();
      joined.store(true, std::memory_order_release);
    }
    std::shared_ptr<holoscan::detail::RuntimeLifecycleProgress> progress;
    RunSession session;
    ExecutionPlan plan;
    std::atomic_bool joined{};
  };

  // Allocate this ticket before starting a shared session. Enqueueing it preserves the
  // polymorphic cleanup route used by optional operator testing without allocating a
  // shared-pointer control block during forbidden-context finalization.
  struct SharedNode final : Retirement {
    explicit SharedNode(std::shared_ptr<Node> value = {}) noexcept : node(std::move(value)) {}
    void request_stop() noexcept override { node->request_stop(); }
    void join() override { node->join(); }
    std::shared_ptr<Node> node;
  };

  [[nodiscard]] static RunSessionReaper& instance();

  /// Queue one preallocated ownership node. The deque may allocate; failure is logged and the
  /// process-lifetime node is intentionally retained rather than invoking fatal session cleanup.
  void enqueue(std::unique_ptr<Retirement> node) noexcept;

  [[nodiscard]] bool wait_until_idle_for(std::chrono::nanoseconds timeout);

  /// Wait for an already-created process-local reaper and its admitted retirement notifications.
  [[nodiscard]] static bool wait_for_existing_for(std::chrono::nanoseconds timeout) noexcept;

  /// Destroy joined sessions on a Python-owned thread that already holds the GIL.
  static void destroy_retired() noexcept;

  /// Install or close the language-adapter handoff invoked after a session is physically joined.
  static void set_retirement_notifier(RetirementNotifier notifier) noexcept;

 private:
  RunSessionReaper();

  void worker_loop() noexcept;

  [[nodiscard]] bool wait_until_drained_for(std::chrono::nanoseconds timeout);

  std::mutex mutex_;
  std::condition_variable ready_;
  std::condition_variable idle_;
  std::deque<std::unique_ptr<Retirement>> queue_;
  std::deque<std::unique_ptr<Retirement>> retired_;
  std::size_t pending_{};
  std::size_t retirement_notifications_in_flight_{};
};

}  // namespace holoscan::python::detail
