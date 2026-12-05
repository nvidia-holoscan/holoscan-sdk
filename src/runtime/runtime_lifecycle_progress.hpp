/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <type_traits>

#include <unistd.h>

#include <holoscan/holoscan_core_export.h>
#include <holoscan/core/run_session.hpp>

namespace holoscan::detail {

enum class RuntimeLifecycleProgressKind : std::uint8_t {
  kIdle,
  kDispatch,
  kUserCallback,
  kFactoryCreate,
  kFactoryRelease,
  kRetirementFence,
};

enum class RuntimeLifecycleFence : std::uint8_t {
  kNone,
  kResource,
  kReadiness,
  kCuda,
  kChannels,
  kTensors,
  kLanes,
  kRestart,
};

// Metadata only. Labels are resolved separately from the observer's retained immutable Plan.
// Idle means no active tracked lifecycle/provider stage; compute is deliberately uninstrumented.
struct RuntimeLifecycleProgressSnapshot {
  RuntimeLifecycleProgressKind kind{RuntimeLifecycleProgressKind::kIdle};
  RuntimeLifecycleFence fence{RuntimeLifecycleFence::kNone};
  RunGenerationId run_generation{};
  VertexId owner{};
  OperatorInstanceId operator_id{};
  std::optional<std::uint32_t> lane;
  std::optional<std::size_t> resource_index;
  std::optional<LifecycleStage> stage;
  LifecycleTransitionPhase phase{LifecycleTransitionPhase::kNone};
  std::int64_t begin_tick_ns{};
};
static_assert(std::is_trivially_copyable_v<RuntimeLifecycleProgressSnapshot>);

// One slot relies on serialized per-run lifecycle dispatch and controller fences after owner
// tasks settle. Nested lane/provider scopes complete before their enclosing dispatch returns.
// Never use this record in generic concurrent source cancellation or steady-state compute.
// GraphExec/readiness retain this separate owner through quarantine, with no reverse owner edge.
class RuntimeLifecycleProgress final {
 public:
  explicit RuntimeLifecycleProgress(RunGenerationId run) noexcept : run_{run} {
    current_.run_generation = run;
  }
  [[nodiscard]] bool in_owner_process() const noexcept { return owner_ == ::getpid(); }

  [[nodiscard]] std::optional<RuntimeLifecycleProgressSnapshot> snapshot() const noexcept {
    if (!in_owner_process() || !available_.load(std::memory_order_relaxed))
      return std::nullopt;
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
    try {
#endif
      const std::lock_guard lock(mutex_);
      return current_;
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
    } catch (...) {
      available_.store(false, std::memory_order_relaxed);
      return std::nullopt;
    }
#endif
  }

 private:
  bool enter(RuntimeLifecycleProgressSnapshot value,
             RuntimeLifecycleProgressSnapshot& previous) noexcept {
    if (!in_owner_process() || !available_.load(std::memory_order_relaxed))
      return false;
    value.run_generation = run_;
    value.begin_tick_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                              std::chrono::steady_clock::now().time_since_epoch())
                              .count();
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
    try {
#endif
      const std::lock_guard lock(mutex_);
      previous = current_;
      current_ = value;
      return true;
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
    } catch (...) {
      available_.store(false, std::memory_order_relaxed);
      return false;
    }
#endif
  }
  void restore(const RuntimeLifecycleProgressSnapshot& previous) noexcept {
    if (!in_owner_process() || !available_.load(std::memory_order_relaxed))
      return;
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
    try {
#endif
      const std::lock_guard lock(mutex_);
      current_ = previous;
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
    } catch (...) {
      // Optional observation must not turn a reporting failure into skipped native cleanup.
      available_.store(false, std::memory_order_relaxed);
    }
#endif
  }

  const pid_t owner_{::getpid()};
  const RunGenerationId run_;
  mutable std::atomic_bool available_{true};
  mutable std::mutex mutex_;
  RuntimeLifecycleProgressSnapshot current_;
  friend class RuntimeLifecycleProgressScope;
  friend class RuntimeLifecycleProgressTestAccess;
};

// Optional cold observation storage. Allocation failure cannot change native run admission.
[[nodiscard]] inline std::shared_ptr<RuntimeLifecycleProgress> make_lifecycle_progress(
    RunGenerationId run) noexcept {
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
  try {
#endif
    return std::make_shared<RuntimeLifecycleProgress>(run);
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
  } catch (const std::bad_alloc&) {
    return {};
  }
#endif
}

class RuntimeLifecycleProgressScope final {
 public:
  RuntimeLifecycleProgressScope(RuntimeLifecycleProgress* progress,
                                RuntimeLifecycleProgressSnapshot value) noexcept
      : progress_{progress}, active_{progress_ != nullptr && progress_->enter(value, previous_)} {}
  ~RuntimeLifecycleProgressScope() noexcept {
    if (active_)
      progress_->restore(previous_);
  }
  RuntimeLifecycleProgressScope(const RuntimeLifecycleProgressScope&) = delete;
  RuntimeLifecycleProgressScope& operator=(const RuntimeLifecycleProgressScope&) = delete;

 private:
  RuntimeLifecycleProgress* progress_{};
  RuntimeLifecycleProgressSnapshot previous_;
  bool active_{};
};

// Source-private metadata handle. No observer registration, session callback, join or Python query.
[[nodiscard]] HOLOSCAN_CORE_EXPORT std::shared_ptr<RuntimeLifecycleProgress>
session_lifecycle_progress(const RunSession& session) noexcept;

}  // namespace holoscan::detail
