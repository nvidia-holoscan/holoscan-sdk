/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

#include "session_reaper.hpp"

namespace holoscan::python::detail {

/// Process-wide, cold-path run admission and finalization. No Runtime callback consults this state.
/// Call current(), admission and registration while holding the interpreter GIL; drain without it.
class ProcessRunRegistry {
 public:
  using Node = RunSessionReaper::Node;

  [[nodiscard]] static ProcessRunRegistry& current();

  class Admission {
   public:
    explicit Admission(ProcessRunRegistry& registry);
    Admission(const Admission&) = delete;
    Admission& operator=(const Admission&) = delete;
    ~Admission();

    void retain(const std::shared_ptr<Node>& node);

   private:
    ProcessRunRegistry& registry_;
  };

  void close_admission();
  void require_open();
  [[nodiscard]] std::vector<std::shared_ptr<Node>> stop_and_join();

 private:
  explicit ProcessRunRegistry(std::uint64_t owner) : owner_(owner) {}
  [[nodiscard]] const std::vector<std::shared_ptr<Node>>& settle_and_pin();
  void report_exit_progress();

  const std::uint64_t owner_;
  std::mutex mutex_;
  std::condition_variable settled_;
  bool closed_{};
  std::size_t starts_{};
  std::vector<std::weak_ptr<Node>> runs_;
  // Reserved before native run creation. Retain all pins through joining, including unwinding
  // from a join error; only successful shutdown transfers them to the interpreter drain.
  std::vector<std::shared_ptr<Node>> snapshot_;
  bool snapshot_ready_{};
  // Source-tree qualification only, empty in the process singleton. Never consulted by a run.
  std::function<void()> before_settlement_for_test_;
  std::function<void()> before_observer_for_test_;
  std::function<void()> before_observer_stop_for_test_;
  std::function<void(std::size_t, const Node*,
                     std::optional<holoscan::detail::RuntimeLifecycleProgressSnapshot>)>
      report_for_test_;
  std::chrono::milliseconds progress_interval_{5000};
  bool observer_started_{};
  friend class SessionExitObserver;
  friend class ProcessRunRegistryTestAccess;
};

/// A fork child must not destroy inherited RunSession or retained Python plan state.
/// Call without the GIL: allocation failure stops and joins the newly started run before unwind.
[[nodiscard]] std::shared_ptr<RunSessionReaper::Node> own_python_run(RunSession&& session,
                                                                     ExecutionPlan plan);

}  // namespace holoscan::python::detail
