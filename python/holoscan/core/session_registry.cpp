/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "session_registry.hpp"

#include <cstdint>
#include <memory>
#include <vector>

#include <algorithm>
#include <exception>
#include <optional>
#include <string_view>
#include <type_traits>
#include <utility>

#include <holoscan/core/errors.hpp>
#include <holoscan/logger/logger.hpp>

#include "../../../src/channel/process_identity.hpp"
#include "session_exit_observer.hpp"

#include "../../../src/runtime/runtime_callback_context.hpp"

namespace holoscan::python::detail {
namespace {
using holoscan::detail::RuntimeLifecycleFence;
using holoscan::detail::RuntimeLifecycleProgressKind;

std::string_view stage_name(LifecycleStage stage) noexcept {
  switch (stage) {
    case LifecycleStage::kConfigure:
      return "Configure";
    case LifecycleStage::kDiscover:
      return "Discover";
    case LifecycleStage::kAllocate:
      return "Allocate";
    case LifecycleStage::kWarmUp:
      return "WarmUp";
    case LifecycleStage::kArm:
      return "Arm";
    case LifecycleStage::kStart:
      return "Start";
    case LifecycleStage::kStop:
      return "Stop";
    case LifecycleStage::kRelease:
      return "Release";
  }
  return "unknown";
}
std::string_view phase_name(LifecycleTransitionPhase phase) noexcept {
  switch (phase) {
    case LifecycleTransitionPhase::kNone:
      return "None";
    case LifecycleTransitionPhase::kStartupForward:
      return "StartupForward";
    case LifecycleTransitionPhase::kPreRestartTeardown:
      return "PreRestartTeardown";
    case LifecycleTransitionPhase::kRestartForward:
      return "RestartForward";
    case LifecycleTransitionPhase::kForwardRollback:
      return "ForwardRollback";
    case LifecycleTransitionPhase::kRestoreOld:
      return "RestoreOld";
    case LifecycleTransitionPhase::kShutdownTeardown:
      return "ShutdownTeardown";
  }
  return "unknown";
}
std::string_view kind_name(RuntimeLifecycleProgressKind kind) noexcept {
  switch (kind) {
    case RuntimeLifecycleProgressKind::kIdle:
      return "idle";
    case RuntimeLifecycleProgressKind::kDispatch:
      return "dispatch";
    case RuntimeLifecycleProgressKind::kUserCallback:
      return "user callback";
    case RuntimeLifecycleProgressKind::kFactoryCreate:
      return "resource factory create";
    case RuntimeLifecycleProgressKind::kFactoryRelease:
      return "resource factory release";
    case RuntimeLifecycleProgressKind::kRetirementFence:
      return "retirement fence";
  }
  return "unknown";
}
std::string_view fence_name(RuntimeLifecycleFence fence) noexcept {
  switch (fence) {
    case RuntimeLifecycleFence::kNone:
      return "none";
    case RuntimeLifecycleFence::kResource:
      return "resource";
    case RuntimeLifecycleFence::kReadiness:
      return "readiness";
    case RuntimeLifecycleFence::kCuda:
      return "CUDA";
    case RuntimeLifecycleFence::kChannels:
      return "channels";
    case RuntimeLifecycleFence::kTensors:
      return "tensors";
    case RuntimeLifecycleFence::kLanes:
      return "lanes";
    case RuntimeLifecycleFence::kRestart:
      return "restart";
  }
  return "unknown";
}
std::string_view root_graph_name(const ExecutionGraphView& graph) noexcept {
  for (const auto& entry : graph.graphs()) {
    if (!entry.parent)
      return entry.name;
  }
  return "<unnamed>";
}

std::string_view progress_operator_path(const ExecutionPlan& plan,
                                        OperatorInstanceId operator_id) noexcept {
  for (const auto& entry : plan.operator_parameters()) {
    if (entry.owner.id == operator_id)
      return entry.operator_path;
  }
  return "-";
}

std::string_view progress_resource_name(
    const ExecutionGraphView& graph,
    const holoscan::detail::RuntimeLifecycleProgressSnapshot& progress) noexcept {
  if (!progress.resource_index)
    return "-";
  for (const auto& vertex : graph.vertices()) {
    if (vertex.id == progress.owner && *progress.resource_index < vertex.resources.size())
      return vertex.resources[*progress.resource_index].name;
  }
  return "-";
}

void log_observer_failure(std::string_view message) noexcept {
  try {
    HOLOSCAN_LOG_WARN("PYTHON_RUN_SESSION_EXIT_PROGRESS_DISABLED: {}", message);
  } catch (...) {
    // Optional logging must not replace the cleanup result or interrupt full joining.
    return;
  }
}
}  // namespace

ProcessRunRegistry& ProcessRunRegistry::current() {
  // GIL-serialized entry. Test the immutable PID before touching any inherited mutex: another
  // parent thread could have owned that mutex at fork. Inherited state is deliberately abandoned.
  static auto* registry = new ProcessRunRegistry{channel_internal::current_process_identity()};
  if (registry->owner_ != channel_internal::current_process_identity()) {
    registry = new ProcessRunRegistry{channel_internal::current_process_identity()};
  }
  // Process-lifetime state and inherited fork captures must outlive interpreter teardown.
  // NOLINTNEXTLINE(clang-analyzer-cplusplus.NewDeleteLeaks)
  return *registry;
}

ProcessRunRegistry::Admission::Admission(ProcessRunRegistry& registry) : registry_(registry) {
  const std::lock_guard lock(registry_.mutex_);
  if (registry_.closed_) {
    throw RuntimeError{Error{ErrorCode::kClosed, "PYTHON_RUN_ADMISSION_CLOSED"}};
  }
  const auto maximum = std::min(registry_.runs_.max_size(), registry_.snapshot_.max_size());
  const auto registered = registry_.runs_.size();
  if (registered >= maximum || registry_.starts_ >= maximum - registered) {
    throw RuntimeError{
        Error{ErrorCode::kResourceExhausted, "PYTHON_RUN_ADMISSION_CAPACITY_EXCEEDED"}};
  }
  const auto required = registered + registry_.starts_ + 1U;
  // Include every admitted start, even before it registers a weak entry. Either allocation can
  // fail without admitting native creation or changing the count that shutdown must settle.
  registry_.runs_.reserve(required);
  registry_.snapshot_.reserve(required);
  ++registry_.starts_;
}

ProcessRunRegistry::Admission::~Admission() {
  const std::lock_guard lock(registry_.mutex_);
  --registry_.starts_;
  registry_.settled_.notify_all();
}

void ProcessRunRegistry::Admission::retain(const std::shared_ptr<Node>& node) {
  const std::lock_guard lock(registry_.mutex_);
  // Weak entries do not consume ordinary sessions or plans. Repeated fresh runs do not grow an
  // unbounded history: each admission drops entries whose last owner has already retired.
  std::erase_if(registry_.runs_, [](const auto& run) { return run.expired(); });
  registry_.runs_.push_back(node);
}

void ProcessRunRegistry::close_admission() {
  const std::lock_guard lock(mutex_);
  closed_ = true;
}

void ProcessRunRegistry::require_open() {
  const std::lock_guard lock(mutex_);
  if (closed_) {
    throw RuntimeError{Error{ErrorCode::kClosed, "PYTHON_RUN_ADMISSION_CLOSED"}};
  }
}

const std::vector<std::shared_ptr<ProcessRunRegistry::Node>>& ProcessRunRegistry::settle_and_pin() {
  std::unique_lock lock(mutex_);
  if (before_settlement_for_test_) {
    before_settlement_for_test_();
  }
  settled_.wait(lock, [this] { return starts_ == 0; });
  for (auto& weak : runs_) {
    if (auto node = weak.lock()) {
      snapshot_.push_back(std::move(node));
    }
  }
  runs_.clear();
  snapshot_ready_ = true;
  return snapshot_;
}

void ProcessRunRegistry::report_exit_progress() {
  if (owner_ != channel_internal::current_process_identity())
    return;
  std::size_t starts{};
  std::size_t size{};
  bool ready{};
  {
    const std::lock_guard lock(mutex_);
    starts = starts_;
    ready = snapshot_ready_;
    size = snapshot_.size();
  }
  if (!ready) {
    if (report_for_test_)
      report_for_test_(starts, nullptr, std::nullopt);
    HOLOSCAN_LOG_INFO("PYTHON_RUN_SESSION_EXIT_PROGRESS settling admitted starts count={}", starts);
    return;
  }
  for (std::size_t index = 0; index < size; ++index) {
    const Node* node{};
    {
      const std::lock_guard lock(mutex_);
      node = snapshot_[index].get();
    }
    // The controller joins this observer before moving the published immutable snapshot.
    // No registry lock is held while taking the metadata lock, looking up labels or logging.
    if (node->joined.load(std::memory_order_acquire))
      continue;
    const auto progress = node->progress ? node->progress->snapshot() : std::nullopt;
    if (report_for_test_)
      report_for_test_(0U, node, progress);
    const auto graph = node->plan.graph();
    const auto graph_name = root_graph_name(graph);
    if (!progress) {
      HOLOSCAN_LOG_INFO(
          "PYTHON_RUN_SESSION_EXIT_PROGRESS graph={} join pending; metadata unavailable",
          graph_name);
      continue;
    }
    if (progress->kind == RuntimeLifecycleProgressKind::kIdle) {
      HOLOSCAN_LOG_INFO(
          "PYTHON_RUN_SESSION_EXIT_PROGRESS run={} graph={} join pending; "
          "no active tracked lifecycle/provider stage",
          progress->run_generation,
          graph_name);
      continue;
    }
    const auto operator_path = progress_operator_path(node->plan, progress->operator_id);
    const auto resource_name = progress_resource_name(graph, *progress);
    const auto now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                         std::chrono::steady_clock::now().time_since_epoch())
                         .count();
    HOLOSCAN_LOG_INFO(
        "PYTHON_RUN_SESSION_EXIT_PROGRESS run={} graph={} operator={} lane={} "
        "resource={} operation={} stage={} phase={} fence={} elapsed_ms={}",
        progress->run_generation,
        graph_name,
        operator_path,
        progress->lane ? std::to_string(*progress->lane) : "-",
        resource_name,
        kind_name(progress->kind),
        progress->stage ? stage_name(*progress->stage) : "none",
        phase_name(progress->phase),
        fence_name(progress->fence),
        (now - progress->begin_tick_ns) / 1000000);
  }
}

std::vector<std::shared_ptr<ProcessRunRegistry::Node>> ProcessRunRegistry::stop_and_join() {
  if (owner_ != channel_internal::current_process_identity())
    throw RuntimeError{Error{ErrorCode::kInvalidArgument, "PYTHON_SESSION_FORKED_PROCESS"}};
  // Start observation before waiting for admitted creation to settle. Failure is secondary.
  std::optional<SessionExitObserver> observer;
  try {
    if (before_observer_for_test_)
      before_observer_for_test_();
    observer.emplace(*this);
    observer_started_ = true;
  } catch (...) {
    log_observer_failure("observer creation failed; full joining continues");
  }
  try {
    const auto& retained = settle_and_pin();
    // Stop the whole snapshot before waiting for any member: callbacks can coordinate with peers.
    for (const auto& node : retained)
      node->session.request_stop();
    for (const auto& node : retained) {
      node->session.wait();
      node->joined.store(true, std::memory_order_release);
    }
  } catch (...) {
    const auto failure = std::current_exception();
    try {
      std::rethrow_exception(failure);
    } catch (const std::exception& error) {
      log_observer_failure(error.what());
    } catch (...) {
      log_observer_failure("native join raised a nonstandard exception");
    }
    if (observer)
      observer->stop();
    std::rethrow_exception(failure);
  }
  if (before_observer_stop_for_test_)
    before_observer_stop_for_test_();
  if (observer)
    observer->stop();
  // No reader remains. The lock also documents synchronization of the final published move.
  const std::lock_guard lock(mutex_);
  return std::move(snapshot_);
}

std::shared_ptr<RunSessionReaper::Node> own_python_run(RunSession&& session, ExecutionPlan plan) {
  const std::uint64_t owner = channel_internal::current_process_identity();
  const auto destroy_in_owner = [owner](RunSessionReaper::Node* node) {
    if (channel_internal::current_process_identity() == owner) {
      if (holoscan::detail::runtime_callback_context_restricted()) {
        // A retained private completion object can be the last owner inside another run's
        // callback. Transfer its existing node instead of invoking strict RunSession cleanup.
        RunSessionReaper::instance().enqueue(std::unique_ptr<RunSessionReaper::Node>{node});
      } else {
        delete node;
      }
    }
  };
  // shared_ptr requires a non-const deleter type even though the local callable is immutable.
  std::unique_ptr<RunSessionReaper::Node, std::remove_const_t<decltype(destroy_in_owner)>> owned{
      nullptr, destroy_in_owner};
  try {
    // Establish the fallback before any shared owner can escape, including source-tree callers.
    static_cast<void>(RunSessionReaper::instance());
    owned.reset(new RunSessionReaper::Node{std::move(session), std::move(plan)});
    return std::shared_ptr<RunSessionReaper::Node>{std::move(owned)};
  } catch (...) {
    // The shared control block can fail after the native run has started. Construction from a
    // unique_ptr leaves it intact on failure; join before the strict session owner unwinds.
    // Python callers hold no GIL here, so lifecycle callbacks can finish during this join.
    auto& active = owned ? owned->session : session;
    active.request_stop();
    active.wait();
    throw;
  }
}

}  // namespace holoscan::python::detail
