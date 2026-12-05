/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <functional>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "../../../src/channel/process_identity.hpp"
#include "session_registry.hpp"

namespace holoscan::python::detail {

/// Non-installed interleaving seam. Production uses the process singleton without a checkpoint.
class ProcessRunRegistryTestAccess final {
 public:
  [[nodiscard]] static std::unique_ptr<ProcessRunRegistry> make() {
    return std::unique_ptr<ProcessRunRegistry>{
        new ProcessRunRegistry{channel_internal::current_process_identity()}};
  }

  [[nodiscard]] static std::unique_lock<std::mutex> lock(ProcessRunRegistry& registry) {
    return std::unique_lock{registry.mutex_};
  }

  static void before_settlement(ProcessRunRegistry& registry, std::function<void()> checkpoint) {
    registry.before_settlement_for_test_ = std::move(checkpoint);
  }

  static void before_observer(ProcessRunRegistry& registry, std::function<void()> checkpoint) {
    registry.before_observer_for_test_ = std::move(checkpoint);
  }
  static bool observer_started(const ProcessRunRegistry& registry) {
    return registry.observer_started_;
  }
  static void before_observer_stop(ProcessRunRegistry& registry, std::function<void()> checkpoint) {
    registry.before_observer_stop_for_test_ = std::move(checkpoint);
  }
  static void on_report(
      ProcessRunRegistry& registry,
      std::function<void(std::size_t, const ProcessRunRegistry::Node*,
                         std::optional<holoscan::detail::RuntimeLifecycleProgressSnapshot>)>
          report) {
    registry.report_for_test_ = std::move(report);
    registry.progress_interval_ = std::chrono::milliseconds{1};
  }

  [[nodiscard]] static std::size_t pending_starts(ProcessRunRegistry& registry) {
    const std::lock_guard lock(registry.mutex_);
    return registry.starts_;
  }

  static void set_pending_starts_for_overflow_test(ProcessRunRegistry& registry,
                                                   std::size_t starts) {
    const std::lock_guard lock(registry.mutex_);
    registry.starts_ = starts;
  }

  [[nodiscard]] static std::size_t registration_capacity(ProcessRunRegistry& registry) {
    const std::lock_guard lock(registry.mutex_);
    return registry.runs_.capacity();
  }

  [[nodiscard]] static std::vector<std::shared_ptr<ProcessRunRegistry::Node>> settle_and_pin(
      ProcessRunRegistry& registry) {
    static_cast<void>(registry.settle_and_pin());
    return std::move(registry.snapshot_);
  }
};

}  // namespace holoscan::python::detail
