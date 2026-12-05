/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "session_exit_observer.hpp"

#include <cstdint>

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>

#include <holoscan/logger/logger.hpp>

#include "../../../src/channel/process_identity.hpp"
#include "session_registry.hpp"

namespace holoscan::python::detail {
struct SessionExitObserver::State {
  explicit State(ProcessRunRegistry& value) : registry(value) {}
  void run() noexcept {
    if (owner != channel_internal::current_process_identity())
      return;
    try {
      std::unique_lock lock(mutex);
      while (!stopped) {
        if (changed.wait_for(lock, registry.progress_interval_, [this] { return stopped; }))
          break;
        lock.unlock();
        registry.report_exit_progress();
        lock.lock();
      }
    } catch (...) {
      // Optional formatting, sink and observation failures end reporting only. The controller
      // still performs every mandatory full join and later joins this worker before pin release.
      try {
        HOLOSCAN_LOG_WARN(
            "PYTHON_RUN_SESSION_EXIT_PROGRESS_DISABLED: reporting failed; "
            "full joining continues");
      } catch (...) {
        // A failing sink cannot prevent cleanup or make the worker throw across its boundary.
        return;
      }
    }
  }
  const std::uint64_t owner{channel_internal::current_process_identity()};
  ProcessRunRegistry& registry;
  std::mutex mutex;
  std::condition_variable changed;
  bool stopped{};
  bool stop_failed{};
  std::thread worker;
};

SessionExitObserver::SessionExitObserver(ProcessRunRegistry& registry)
    : state_(std::make_unique<State>(registry)) {
  state_->worker = std::thread{[state = state_.get()] { state->run(); }};
}
SessionExitObserver::~SessionExitObserver() noexcept {
  // A genuine observer join failure retains the existing fatal cleanup boundary. No detached
  // worker may keep borrowing registry storage after the owning controller unwinds.
  stop();
}
void SessionExitObserver::stop() {
  if (!state_)
    return;
  if (state_->owner != channel_internal::current_process_identity()) {
    // Never touch inherited synchronization or destroy an inherited joinable std::thread.
    // NOLINTNEXTLINE(bugprone-unused-return-value,clang-analyzer-cplusplus.NewDeleteLeaks)
    static_cast<void>(state_.release());
    return;
  }
  if (state_->stop_failed)
    std::terminate();
  try {
    {
      const std::lock_guard lock(state_->mutex);
      state_->stopped = true;
    }
    state_->changed.notify_all();
    if (state_->worker.joinable())
      state_->worker.join();
  } catch (...) {
    // Do not retry a failed physical observer join during guard unwinding.
    state_->stop_failed = true;
    throw;
  }
}
}  // namespace holoscan::python::detail
