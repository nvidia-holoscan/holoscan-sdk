/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "lifecycle_executor.hpp"
#include "runtime_lifecycle_progress.hpp"
#include "runtime_lifecycle_stage_name.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include <holoscan/core/parameter_catalog.hpp>

#include "../compiler/execution_plan_lookup.hpp"
#include "../compiler/snapshot_lookup.hpp"
#include "../core/diagnostic_registry.hpp"
#include "../core/lifecycle_context_internal.hpp"
#include "../core/lifecycle_parameter_view.hpp"
#include "../core/operator_runtime_access.hpp"
#include "../core/operator_spec_runtime_access.hpp"
#include "execution_lane.hpp"
#include "graph_exec.hpp"
#include "parameter_control_state.hpp"
#include "runtime_callback_context.hpp"
#include "runtime_clock_reconstruction.hpp"
#include "runtime_notification_source.hpp"
#include "runtime_rate_state.hpp"
#include "runtime_readiness_registry.hpp"

namespace holoscan::detail {
namespace {

// A borrowed lifecycle context carries no authority onto a different thread, even while its
// original Arm callback is still active. Only cold lifecycle entry changes this TLS identity.
const void*& readiness_callback_receiver() noexcept {
  static constinit thread_local const void* receiver{nullptr};
  return receiver;
}

// Exception capture normally replaces its destination. Lifecycle native admission or an
// explicit report may already have supplied the primary cause before this later exception.
void append_callback_exception(DiagnosticCapture& capture) noexcept {
  if (capture.count == 0U) {
    capture.capture_exception();
    return;
  }
  DiagnosticCapture exception;
  exception.capture_exception();
  for (std::size_t index = 0U; index < exception.count; ++index) {
    const auto& cause = exception.causes[index];
    capture.append(cause.code, {exception.text.data() + cause.offset, cause.length});
  }
  capture.truncated |= exception.truncated;
}

constexpr std::size_t kForwardStageCount = 6U;
constexpr std::size_t kLifecycleStageCount =
    static_cast<std::size_t>(LifecycleStage::kRelease) + 1U;

[[nodiscard]] LifecycleNodeId first_materialization_node_id(
    std::span<const OperatorInstanceId> members) noexcept {
  return members.empty() ? 1U : static_cast<LifecycleNodeId>(members.back() + 1U);
}

[[nodiscard]] LifecycleNodeId materialization_node_id(std::span<const OperatorInstanceId> members,
                                                      std::size_t index) noexcept {
  return static_cast<LifecycleNodeId>(first_materialization_node_id(members) + index);
}

[[nodiscard]] std::optional<LifecycleNodeId> rate_barrier_node_id(
    const ExecutionPlanState& plan) noexcept {
  OperatorInstanceId maximum_operator{};
  for (const auto& factory : plan.executable_factories.operators) {
    maximum_operator = std::max(maximum_operator, factory.operator_id);
  }
  const std::size_t materialization_count =
      plan.profile_manifest.materialization_obligations.size();
  if (maximum_operator == std::numeric_limits<LifecycleNodeId>::max() ||
      materialization_count > std::numeric_limits<LifecycleNodeId>::max() - maximum_operator - 1U) {
    return std::nullopt;
  }
  return static_cast<LifecycleNodeId>(maximum_operator + materialization_count + 1U);
}

// One synthetic node closes every stage in which rates or Tensor facts bind.
[[nodiscard]] bool port_barrier_stage(const RuntimeRateState* rates,
                                      const RuntimeTensorFactState* tensor_facts,
                                      LifecycleStage stage) noexcept {
  return (rates != nullptr && rates->requires_barrier(stage)) ||
         (tensor_facts != nullptr && tensor_facts->requires_barrier(stage));
}

[[nodiscard]] bool allocation_materialization_stage(const RuntimeRateState* rates,
                                                    LifecycleStage stage) noexcept {
  return rates != nullptr && rates->requires_resource_materialization() &&
         stage == LifecycleStage::kAllocate;
}

[[nodiscard]] bool has_rate_work(const RuntimeRateState* rates,
                                 const RuntimeTensorFactState* tensor_facts) noexcept {
  for (std::size_t index = 0U; index < kForwardStageCount; ++index) {
    const auto stage = static_cast<LifecycleStage>(index);
    if (port_barrier_stage(rates, tensor_facts, stage) ||
        allocation_materialization_stage(rates, stage)) {
      return true;
    }
  }
  return false;
}

[[nodiscard]] bool contains(std::span<const OperatorInstanceId> members,
                            OperatorInstanceId id) noexcept {
  return std::binary_search(members.begin(), members.end(), id);
}

[[nodiscard]] RuntimeOperatorInstance* find_operator(std::span<RuntimeOperatorInstance> operators,
                                                     OperatorInstanceId id) noexcept {
  const auto found = std::find_if(operators.begin(), operators.end(), [id](const auto& instance) {
    return instance.operator_id == id;
  });
  return found == operators.end() ? nullptr : &*found;
}

[[nodiscard]] Error lifecycle_error(std::string token) {
  return Error{ErrorCode::kFailure, std::move(token)};
}

[[nodiscard]] bool checkpoint_levels_match(const LifecycleStageGraph& graph,
                                           const ExecutionPlanState& plan,
                                           std::span<const OperatorInstanceId> members) noexcept {
  for (const auto& checkpoint : plan.lifecycle_checkpoints) {
    if (!contains(members, checkpoint.operator_instance.id)) {
      continue;
    }
    if (static_cast<std::size_t>(checkpoint.stage) >= graph.stages.size()) {
      return false;
    }
    const auto& stage = graph.stages[static_cast<std::size_t>(checkpoint.stage)];
    const auto level = std::find_if(stage.levels.begin(), stage.levels.end(), [&](const auto& row) {
      return std::find(row.node_ids.begin(), row.node_ids.end(), checkpoint.operator_instance.id) !=
             row.node_ids.end();
    });
    if (level == stage.levels.end() ||
        checkpoint.stable_topological_level !=
            static_cast<std::uint32_t>(std::distance(stage.levels.begin(), level))) {
      return false;
    }
  }
  return true;
}

void apply_runtime_stop_order(LifecycleStageGraph& graph) {
  std::vector<LifecycleNodeId> start_order;
  start_order.reserve(graph.nodes.size());
  const auto& start = graph.stages[static_cast<std::size_t>(LifecycleStage::kStart)];
  for (const auto& level : start.levels) {
    start_order.insert(start_order.end(), level.node_ids.begin(), level.node_ids.end());
  }

  auto& stop = graph.stages[static_cast<std::size_t>(LifecycleStage::kStop)];
  for (auto& level : stop.levels) {
    // Exact-stage stop dependencies already separate predecessors and successors into
    // topological levels. Reverse only independent nodes within a level so ordinary legacy
    // stop hooks unwind successful startup order without overriding authored teardown edges.
    std::sort(level.node_ids.begin(), level.node_ids.end(), [&](const auto lhs, const auto rhs) {
      const auto lhs_start = std::find(start_order.begin(), start_order.end(), lhs);
      const auto rhs_start = std::find(start_order.begin(), start_order.end(), rhs);
      return lhs_start > rhs_start;
    });
  }
}

// Reusable Graphs repeat local Operator names, so diagnostics name the canonical path.
[[nodiscard]] std::string clock_caller_path(std::span<const GraphRecord> graphs,
                                            const VertexRecord& vertex) {
  auto path = canonical_operator_path(graphs, vertex);
  return path ? std::move(*path) : vertex.name;
}

// Messages begin in lowercase so Python keeps the error code's name as the exception token.
[[nodiscard]] Error clock_resolution_stage_error(LifecycleStage stage,
                                                 std::span<const GraphRecord> graphs,
                                                 const VertexRecord& vertex) noexcept {
  try {
    return Error{
        ErrorCode::kLifecycleInvalidCallingContext,
        fmt::format("resolve_clock is not available in lifecycle stage {} (operator '{}'); "
                    "resolve clocks in Configure through Start and retain the ClockRef",
                    lifecycle_stage_name(stage),
                    clock_caller_path(graphs, vertex))};
  } catch (...) {
    return Error{ErrorCode::kLifecycleInvalidCallingContext};
  }
}

[[nodiscard]] Error clock_not_declared_error(const ClockKey& key,
                                             std::span<const GraphRecord> graphs,
                                             const VertexRecord& vertex) noexcept {
  try {
    if (key.is_default()) {
      return Error{ErrorCode::kNotFound,
                   fmt::format("no default clock is declared in the Graph that owns operator '{}'",
                               clock_caller_path(graphs, vertex))};
    }
    return Error{ErrorCode::kNotFound,
                 fmt::format("clock '{}' is not declared in the Graph that owns operator '{}'",
                             key.name(),
                             clock_caller_path(graphs, vertex))};
  } catch (...) {
    return Error{ErrorCode::kNotFound};
  }
}

}  // namespace

struct RuntimeLifecycleExecutor::CallbackReceiver {
  RuntimeLifecycleExecutor* executor{};
  RuntimeOperatorInstance* instance{};
  ExecutionLaneSet* lanes{};
  LifecycleNodeId node_id{};
  std::optional<std::size_t> materialization_index;
  bool rate_barrier{};
  std::size_t callback_index{};
  LifecycleStage stage{LifecycleStage::kConfigure};
  bool advanced{};
  bool runtime_only{};
  bool cleanup_only{};
  std::unique_ptr<LifecycleContextState> context;
  std::optional<LifecycleParameterViewSelection> creating_parameter_view;
};

struct RuntimeLifecycleExecutor::RestartRuntime {
  std::vector<OperatorInstanceId> members;
  LifecycleStageGraph graph;
  std::vector<LifecycleCallbackBinding> bindings;
  LifecycleKernelState state;
  bool union_graph{};
};

struct RuntimeLifecycleExecutor::RestartTargetBinding {
  OperatorRef target{};
  OperatorPath path;
  LifecycleRestartTargetDisposition disposition{LifecycleRestartTargetDisposition::kDisabled};
  bool self_allowed{};
};

RuntimeLifecycleExecutor::~RuntimeLifecycleExecutor() = default;

// LifecycleFailureReporter transfers the binding-owned Error into this callback by value.
// NOLINTNEXTLINE(performance-unnecessary-value-param)
void RuntimeLifecycleExecutor::report_callback_failure(void* receiver, Error error) noexcept {
  auto* const bound = static_cast<CallbackReceiver*>(receiver);
  if (bound == nullptr || bound->executor == nullptr || bound->instance == nullptr) {
    return;
  }
  bound->executor->record_failure_diagnostic(error);
}

expected<OperatorRef, Error> RuntimeLifecycleExecutor::resolve_restart_target(
    void* receiver, OperatorRef plan_ref) noexcept {
  auto* const bound = static_cast<CallbackReceiver*>(receiver);
  if (bound == nullptr || bound->executor == nullptr || bound->instance == nullptr) {
    return make_unexpected(Error{ErrorCode::kLifecycleInvalidCallingContext});
  }
  RuntimeLifecycleExecutor& executor = *bound->executor;
  if (plan_ref.run_generation != 0U) {
    return make_unexpected(Error{plan_ref.run_generation == executor.run_generation_
                                     ? ErrorCode::kStaleOperatorRef
                                     : ErrorCode::kCrossSessionOperatorRef});
  }
  if (!plan_ref.plan_bound() || executor.plan_ == nullptr ||
      plan_ref.plan_generation != executor.plan_->plan_generation) {
    return make_unexpected(Error{ErrorCode::kStaleOperatorRef});
  }

  const auto target = std::find_if(
      executor.restart_target_bindings_.begin(),
      executor.restart_target_bindings_.end(),
      [&](const RestartTargetBinding& candidate) { return candidate.target == plan_ref; });
  if (target == executor.restart_target_bindings_.end()) {
    return make_unexpected(Error{ErrorCode::kStaleOperatorRef});
  }
  if (target->disposition != LifecycleRestartTargetDisposition::kAdmitted) {
    return make_unexpected(Error{ErrorCode::kLifecycleRestartUnauthorized});
  }

  const OperatorInstanceId requester = bound->instance->operator_id;
  const OperatorRef requester_ref{
      .id = requester,
      .plan_generation = executor.plan_->plan_generation,
      .run_generation = 0U,
  };
  const bool self_authorized = requester == target->target.id && target->self_allowed;
  const bool cross_authorized = requester != target->target.id &&
                                std::any_of(executor.plan_->lifecycle_restart_permissions.begin(),
                                            executor.plan_->lifecycle_restart_permissions.end(),
                                            [&](const auto& permission) {
                                              return permission.requester == requester_ref &&
                                                     permission.target == target->target;
                                            });
  if (!self_authorized && !cross_authorized) {
    return make_unexpected(Error{ErrorCode::kLifecycleRestartUnauthorized});
  }

  OperatorRef result = target->target;
  result.run_generation = executor.run_generation_;
  return result;
}

expected<OperatorRef, Error> RuntimeLifecycleExecutor::resolve_restart_path(
    void* receiver, const OperatorPath& path) noexcept {
  auto* const bound = static_cast<CallbackReceiver*>(receiver);
  if (bound == nullptr || bound->executor == nullptr || bound->instance == nullptr) {
    return make_unexpected(Error{ErrorCode::kLifecycleInvalidCallingContext});
  }
  RuntimeLifecycleExecutor& executor = *bound->executor;
  const auto target =
      std::find_if(executor.restart_target_bindings_.begin(),
                   executor.restart_target_bindings_.end(),
                   [&](const RestartTargetBinding& candidate) { return candidate.path == path; });
  if (target == executor.restart_target_bindings_.end()) {
    return make_unexpected(Error{ErrorCode::kNotFound});
  }
  return resolve_restart_target(receiver, target->target);
}

expected<NotificationSender, Error> RuntimeLifecycleExecutor::resolve_notification_sender(
    void* receiver, NotificationSource& source) noexcept {
  auto* const bound = static_cast<CallbackReceiver*>(receiver);
  if (bound == nullptr || bound->executor == nullptr || bound->instance == nullptr ||
      bound->context == nullptr || bound->executor->notifications_ == nullptr) {
    return make_unexpected(Error{ErrorCode::kLifecycleInvalidCallingContext});
  }
  return bound->executor->notifications_->acquire_sender(
      bound->instance->vertex, source, bound->stage, bound->context->phase);
}

expected<std::shared_ptr<NativeResource>, Error> RuntimeLifecycleExecutor::resolve_resource(
    void* receiver, const void* declaration, const std::type_info& type) noexcept {
  auto* bound = static_cast<CallbackReceiver*>(receiver);
  if (bound == nullptr || bound != readiness_callback_receiver() || bound->executor == nullptr ||
      bound->instance == nullptr || bound->executor->readiness_ == nullptr) {
    return make_unexpected(Error{ErrorCode::kLifecycleInvalidCallingContext});
  }
  return bound->executor->readiness_->resource(bound->instance->vertex, declaration, type);
}

expected<BindingOrigin, Error> RuntimeLifecycleExecutor::resolve_binding_origin(
    void* receiver, SourceId source, ReadinessSourceKind kind, std::uint64_t provenance) noexcept {
  auto* bound = static_cast<CallbackReceiver*>(receiver);
  if (bound == nullptr || bound != readiness_callback_receiver() || bound->executor == nullptr ||
      bound->instance == nullptr || bound->executor->readiness_ == nullptr) {
    return make_unexpected(Error{ErrorCode::kLifecycleInvalidCallingContext});
  }
  return bound->executor->readiness_->origin(bound->instance->vertex, source, kind, provenance);
}

expected<bool, Error> RuntimeLifecycleExecutor::preflight_readiness(
    void* receiver, const void* declaration, ReadinessBindingFamily family) noexcept {
  auto* bound = static_cast<CallbackReceiver*>(receiver);
  // Foreign threads cannot mutate even the failure latch of the current owner's transaction.
  if (bound == nullptr || bound != readiness_callback_receiver() || bound->executor == nullptr ||
      bound->instance == nullptr || bound->executor->readiness_ == nullptr)
    return make_unexpected(Error{ErrorCode::kLifecycleInvalidCallingContext});
  return bound->executor->readiness_->preflight(bound->instance->vertex, declaration, family);
}

expected<void, Error> RuntimeLifecycleExecutor::attach_readiness(
    void* receiver, const void* declaration, ReadinessBindingFamily family,
    expected<std::shared_ptr<RunReadinessAttachment>, Error> attachment) noexcept {
  auto* bound = static_cast<CallbackReceiver*>(receiver);
  if (bound == nullptr || bound != readiness_callback_receiver() || bound->executor == nullptr ||
      bound->instance == nullptr || bound->executor->readiness_ == nullptr) {
    return make_unexpected(Error{ErrorCode::kLifecycleInvalidCallingContext});
  }
  return bound->executor->readiness_->attach(
      bound->instance->vertex, declaration, family, std::move(attachment));
}

expected<std::shared_ptr<RunReadinessIdentity>, Error>
RuntimeLifecycleExecutor::resolve_readiness_identity(void* receiver, const void* declaration,
                                                     ReadinessBindingFamily family) noexcept {
  auto* bound = static_cast<CallbackReceiver*>(receiver);
  if (bound == nullptr || bound != readiness_callback_receiver() || bound->executor == nullptr ||
      bound->instance == nullptr || bound->executor->readiness_ == nullptr)
    return make_unexpected(Error{ErrorCode::kLifecycleInvalidCallingContext});
  return bound->executor->readiness_->identity(bound->instance->vertex, declaration, family);
}

expected<ClockRef, Error> RuntimeLifecycleExecutor::resolve_clock(void* receiver,
                                                                  const ClockKey& key) noexcept {
  auto* const bound = static_cast<CallbackReceiver*>(receiver);
  if (bound == nullptr || bound->executor == nullptr || bound->instance == nullptr ||
      bound->executor->plan_ == nullptr || bound->executor->exec_ == nullptr) {
    return make_unexpected(Error{ErrorCode::kLifecycleInvalidCallingContext});
  }
  const ExecutionPlanState& plan = *bound->executor->plan_;
  // A ClockKey is authored per Graph, so the same name may name different clocks in independently
  // embedded Graphs. Resolution is therefore scoped to the requesting Operator's owning Graph,
  // which is the only scope in which the authored key means anything.
  const auto vertices = plan.graph.vertices();
  const VertexId owner = bound->instance->vertex;
  const auto vertex = std::find_if(
      vertices.begin(), vertices.end(), [owner](const auto& row) { return row.id == owner; });
  if (vertex == vertices.end()) {
    return make_unexpected(Error{ErrorCode::kLifecycleInvalidCallingContext});
  }
  // A ClockRef is bound for the lifecycle generation, so it is obtained while the generation is
  // brought up and retained; teardown stages receive no new clock authority.
  if (!is_lifecycle_forward_stage(bound->stage)) {
    return make_unexpected(
        clock_resolution_stage_error(bound->stage, plan.graph.graphs(), *vertex));
  }
  // This walks the omitted/default key and any explicit embedded-clock import binding down to the
  // one declaration that owns the domain, then yields its authoritative plan-local identity.
  const ClockId id = resolve_runtime_clock_id(plan, vertex->graph, key);
  if (!id.valid()) {
    return make_unexpected(clock_not_declared_error(key, plan.graph.graphs(), *vertex));
  }
  // Bind through the plan identity rather than the authored name. Runtime reconstruction registers
  // private id-derived keys precisely so equal authored names in embedded Graphs cannot collide,
  // which makes the authored name unusable against the live registry.
  return bound->executor->exec_->resolve_clock(id);
}

expected<void, Error> RuntimeLifecycleExecutor::bind_nominal_rate(void* receiver,
                                                                  const void* declaration,
                                                                  Rate value) noexcept {
  auto* const bound = static_cast<CallbackReceiver*>(receiver);
  if (bound == nullptr || bound->executor == nullptr || bound->executor->rates_ == nullptr ||
      bound->instance == nullptr || bound->context == nullptr) {
    return make_unexpected(
        Error{ErrorCode::kLifecycleInvalidCallingContext, "PORT_RATE_BIND_NOT_AUTHORIZED"});
  }
  auto result = bound->executor->rates_->bind_nominal_rate(
      bound->instance->operator_id, bound->stage, bound->context->phase, declaration, value);
  const bool forward = bound->context->phase == LifecycleTransitionPhase::kStartupForward ||
                       bound->context->phase == LifecycleTransitionPhase::kRestartForward;
  if (!result && forward) {
    bound->executor->record_failure_diagnostic(result.error());
  }
  return result;
}

expected<void, Error> RuntimeLifecycleExecutor::reject_tensor_binding(void* receiver,
                                                                      Error error) noexcept {
  auto* const bound = static_cast<CallbackReceiver*>(receiver);
  if (bound == nullptr || bound->executor == nullptr || bound->context == nullptr ||
      bound->executor->tensor_facts_ == nullptr) {
    return make_unexpected(std::move(error));
  }
  auto result =
      bound->executor->tensor_facts_->reject_binding(bound->context->phase, std::move(error));
  const bool forward = bound->context->phase == LifecycleTransitionPhase::kStartupForward ||
                       bound->context->phase == LifecycleTransitionPhase::kRestartForward;
  if (!result && forward) {
    bound->executor->record_failure_diagnostic(result.error());
  }
  return result;
}

expected<void, Error> RuntimeLifecycleExecutor::bind_tensor_facts(
    void* receiver, const void* declaration, bool output,
    const TensorRepresentation& representation,
    const std::optional<TensorBounds>& bounds) noexcept {
  auto* const bound = static_cast<CallbackReceiver*>(receiver);
  if (bound == nullptr || bound->executor == nullptr || bound->instance == nullptr ||
      bound->context == nullptr) {
    return make_unexpected(
        Error{ErrorCode::kLifecycleInvalidCallingContext, "PORT_TENSOR_BIND_NOT_AUTHORIZED"});
  }
  if (bound->executor->tensor_facts_ == nullptr) {
    return make_unexpected(Error{ErrorCode::kPermissionDenied, "PORT_TENSOR_BIND_NOT_AUTHORIZED"});
  }
  std::string detail;
  auto result =
      bound->executor->tensor_facts_->bind(bound->instance->operator_id,
                                           bound->stage,
                                           bound->context->phase,
                                           declaration,
                                           output ? PortDirection::kOutput : PortDirection::kInput,
                                           representation,
                                           bounds,
                                           detail);
  const bool forward = bound->context->phase == LifecycleTransitionPhase::kStartupForward ||
                       bound->context->phase == LifecycleTransitionPhase::kRestartForward;
  if (!result && forward) {
    if (!detail.empty() && bound->executor->callback_capture_.count == 0U) {
      bound->executor->callback_capture_.append(result.error().code, detail);
    }
    bound->executor->record_failure_diagnostic(result.error());
  }
  return result;
}

expected<PortRateView, Error> RuntimeLifecycleExecutor::resolve_rate(void* receiver,
                                                                     const void* declaration,
                                                                     bool output) noexcept {
  auto* const bound = static_cast<CallbackReceiver*>(receiver);
  if (bound == nullptr || bound->executor == nullptr || bound->executor->rates_ == nullptr ||
      bound->instance == nullptr || bound->context == nullptr) {
    return make_unexpected(Error{ErrorCode::kInvalidArgument, "PORT_RATE_VIEW_INVALID"});
  }
  return bound->executor->rates_->resolve_lifecycle(
      bound->instance->operator_id, bound->stage, bound->context->phase, declaration, output);
}

void RuntimeLifecycleExecutor::record_callback_failure(const CallbackReceiver& bound,
                                                       LifecycleStage stage,
                                                       LifecycleTransitionPhase phase,
                                                       LifecycleStatus status) noexcept {
  if (failure_count_ < failures_.size()) {
    auto& recorded = failures_[failure_count_++];
    recorded.vertex = bound.instance != nullptr ? bound.instance->vertex : VertexId{};
    recorded.source = readiness_ != nullptr ? readiness_->callback_source() : SourceId{};
    recorded.transaction_id = transaction_id_;
    recorded.token = bound.materialization_index ? "PROFILE_MATERIALIZATION_FAILED"
                                                 : "RUNTIME_LIFECYCLE_CALLBACK_FAILED";
    if (const auto* descriptor =
            find_structural_diagnostic(static_cast<StructuralDiagnosticId>(callback_diagnostic_));
        descriptor != nullptr) {
      recorded.token = descriptor->token;
    }
    recorded.component_path = {};
    if (bound.materialization_index && materialization_ &&
        *bound.materialization_index < materialization_->size()) {
      recorded.component_path = materialization_->record(*bound.materialization_index).object_id;
    } else if (bound.rate_barrier) {
      recorded.component_path = "port rate/Tensor binding barrier";
    }
    recorded.failure = LifecycleExecutionFailure{true, bound.node_id, stage, phase, status};
    if (callback_capture_.count == 0U) {
      callback_capture_.append(ErrorCode::kLifecycleStageFailed,
                               "lifecycle stage failed without an explanatory error");
    }
    recorded.capture = callback_capture_;
  } else {
    failures_.back().capture.truncated = true;
  }
}

LifecycleStatus RuntimeLifecycleExecutor::finish_callback(const CallbackReceiver& bound,
                                                          LifecycleStage stage,
                                                          LifecycleTransitionPhase phase,
                                                          LifecycleStatus status) noexcept {
  const bool forward = phase == LifecycleTransitionPhase::kStartupForward ||
                       phase == LifecycleTransitionPhase::kRestartForward;
  if (forward && tensor_facts_ != nullptr && tensor_facts_->candidate_failed()) {
    status = LifecycleStatus::kFatalFailure;
  }
  if (status == LifecycleStatus::kOk || status == LifecycleStatus::kSkipped) {
    return status;
  }
  record_callback_failure(bound, stage, phase, status);
  if (readiness_ != nullptr && bound.instance != nullptr &&
      (stage == LifecycleStage::kStop || stage == LifecycleStage::kRelease)) {
    readiness_->latch_lifecycle_failure(
        bound.instance->vertex, stage, phase, callback_capture_, readiness_->callback_source());
  }
  if (startup_in_progress_ && phase == LifecycleTransitionPhase::kStartupForward) {
    // Apply startup rollback bookkeeping at the single kernel callback
    // boundary so failures during materialization, lane dispatch, Parameter
    // pinning, or user invocation all exclude legacy stop() callbacks whose
    // matching start() was never entered.
    startup_legacy_stop_cutoff_ = !bound.materialization_index.has_value() && !bound.rate_barrier &&
                                          bound.instance != nullptr &&
                                          stage == LifecycleStage::kStart
                                      ? startup_position(bound.instance->operator_id)
                                      : 0U;
  }
  return status;
}

LifecycleStatus RuntimeLifecycleExecutor::invoke_callback(void* receiver, LifecycleStage stage,
                                                          LifecycleTransitionPhase phase) noexcept {
  auto* const receiver_state = static_cast<CallbackReceiver*>(receiver);
  if (receiver_state == nullptr || receiver_state->executor == nullptr) {
    return LifecycleStatus::kFatalFailure;
  }
  auto& bound = *receiver_state;
  auto& executor = *bound.executor;
  const RuntimeLifecycleProgressScope dispatch{
      executor.progress_,
      {.kind = RuntimeLifecycleProgressKind::kDispatch,
       .owner = bound.instance != nullptr ? bound.instance->vertex : VertexId{},
       .operator_id = bound.instance != nullptr ? bound.instance->operator_id : 0U,
       .lane =
           bound.instance != nullptr ? std::optional{bound.instance->execution_lane} : std::nullopt,
       .stage = stage,
       .phase = phase}};
  executor.callback_capture_.clear();
  executor.callback_diagnostic_ = 0U;
  if (executor.readiness_ != nullptr)
    executor.readiness_->begin_callback(executor.callback_capture_);
  const auto finish = [&](LifecycleStatus status) noexcept {
    const auto result = executor.finish_callback(bound, stage, phase, status);
    if (executor.readiness_ != nullptr)
      executor.readiness_->end_callback();
    return result;
  };
  if (bound.materialization_index.has_value() || bound.rate_barrier) {
    return finish(invoke_callback_direct(bound, stage, phase));
  }
  if (bound.instance == nullptr || bound.lanes == nullptr) {
    return finish(LifecycleStatus::kFatalFailure);
  }
  if (!bound.executor->active_restart_members_.empty() &&
      !contains(bound.executor->active_restart_members_, bound.instance->operator_id)) {
    return finish(LifecycleStatus::kSkipped);
  }
  struct LaneInvocation {
    CallbackReceiver* receiver{};
    LifecycleStage stage{LifecycleStage::kConfigure};
    LifecycleTransitionPhase phase{LifecycleTransitionPhase::kStartupForward};
    LifecycleStatus result{LifecycleStatus::kFatalFailure};
  } invocation{
      .receiver = &bound,
      .stage = stage,
      .phase = phase,
  };
  const auto dispatched =
      bound.lanes->dispatch(bound.instance->execution_lane,
                            ExecutionLaneTask{
                                .context = &invocation,
                                .invoke = [](void* state) noexcept -> expected<void, Error> {
                                  auto& task = *static_cast<LaneInvocation*>(state);
                                  task.result = RuntimeLifecycleExecutor::invoke_callback_direct(
                                      *task.receiver, task.stage, task.phase);
                                  return {};
                                },
                                .callback_context = RuntimeCallbackContext::kLifecycle,
                            });
  return finish(dispatched ? invocation.result : LifecycleStatus::kFatalFailure);
}

// This callback is the single transaction boundary that validates the bound receiver, pins the
// phase-correct Parameter generation, records rollback identity, invokes either lifecycle API,
// and releases the pin. Keeping those ordered failure exits together makes the generation claim
// auditable and prevents a helper split from accidentally widening a pin lifetime.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
LifecycleStatus RuntimeLifecycleExecutor::invoke_callback_direct(
    CallbackReceiver& bound, LifecycleStage stage, LifecycleTransitionPhase phase) noexcept {
  const RuntimeCallbackContextScope callback_identity_scope{RuntimeCallbackIdentity{
      .context = RuntimeCallbackContext::kLifecycle,
      .operator_id = bound.instance == nullptr ? 0U : bound.instance->operator_id,
      .lifecycle_stage = stage,
      .lifecycle_phase = phase,
  }};
  if (bound.rate_barrier) {
    if (bound.executor == nullptr || bound.stage != stage) {
      return LifecycleStatus::kFatalFailure;
    }
    if (auto* const tensor_facts = bound.executor->tensor_facts_.get();
        tensor_facts != nullptr && tensor_facts->requires_barrier(stage)) {
      std::string detail;
      auto closed = tensor_facts->close_stage_barrier(stage, phase, detail);
      if (!closed) {
        if (!detail.empty() && bound.executor->callback_capture_.count == 0U) {
          bound.executor->callback_capture_.append(closed.error().code, detail);
        }
        bound.executor->record_failure_diagnostic(closed.error());
        return LifecycleStatus::kFatalFailure;
      }
    }
    if (bound.executor->rates_ == nullptr) {
      return LifecycleStatus::kOk;
    }
    if (bound.executor->rates_->requires_barrier(stage)) {
      auto closed = bound.executor->rates_->close_stage_barrier(stage, phase);
      if (!closed) {
        bound.executor->record_failure_diagnostic(closed.error());
        return LifecycleStatus::kFatalFailure;
      }
    }
    const bool materialize = phase == LifecycleTransitionPhase::kStartupForward ||
                             phase == LifecycleTransitionPhase::kRestartForward;
    const bool apply_candidate =
        materialize && (stage == LifecycleStage::kAllocate || stage == LifecycleStage::kWarmUp ||
                        stage == LifecycleStage::kArm);
    if (!apply_candidate) {
      return LifecycleStatus::kOk;
    }
    auto& binding = bound.executor->rate_materialization_;
    if (binding.state == nullptr || binding.ensure == nullptr) {
      return LifecycleStatus::kFatalFailure;
    }
    struct Invocation {
      RuntimeRateMaterializationBinding* binding{};
      LifecycleStage stage{LifecycleStage::kAllocate};
      LifecycleTransitionPhase phase{LifecycleTransitionPhase::kStartupForward};
    } invocation{.binding = &binding, .stage = stage, .phase = phase};
    const bool require_all_resolved = stage == LifecycleStage::kArm;
    auto ensured = bound.executor->rates_->visit_candidate_materialization(
        &invocation,
        [](void* state,
           const RuntimeRateMaterializationView& view) noexcept -> expected<void, Error> {
          auto& call = *static_cast<Invocation*>(state);
          return call.binding->ensure(call.binding->state, view, call.stage, call.phase);
        },
        require_all_resolved);
    if (!ensured) {
      bound.executor->record_failure_diagnostic(ensured.error());
    }
    return ensured ? LifecycleStatus::kOk : LifecycleStatus::kFatalFailure;
  }
  if (bound.materialization_index.has_value()) {
    if (bound.executor == nullptr || !bound.executor->materialization_.has_value() ||
        bound.stage != stage) {
      return LifecycleStatus::kFatalFailure;
    }
    return bound.executor->materialization_->transition(*bound.materialization_index, stage, phase);
  }
  if (bound.instance == nullptr || bound.instance->op == nullptr || bound.stage != stage) {
    return LifecycleStatus::kFatalFailure;
  }
  if (bound.context == nullptr) {
    return LifecycleStatus::kFatalFailure;
  }
  if (bound.executor == nullptr || bound.executor->exec_ == nullptr) {
    return LifecycleStatus::kFatalFailure;
  }
  if (bound.executor->readiness_ != nullptr &&
      bound.executor->readiness_->unsafe(bound.instance->vertex)) {
    // The first failed inverse already records the cause. Do not call a destructive later
    // inverse, or permit new forward work/restoration against the uncertain native owner.
    return stage == LifecycleStage::kStop || stage == LifecycleStage::kRelease
               ? LifecycleStatus::kSkipped
               : LifecycleStatus::kFatalFailure;
  }
  if (phase == LifecycleTransitionPhase::kForwardRollback &&
      (stage == LifecycleStage::kStop || stage == LifecycleStage::kRelease) &&
      !bound.creating_parameter_view) {
    // A logical checkpoint can complete without running this Operator's user callbacks.
    // The suffix acquired no user state to unwind; its retained prefix still owns that state.
    return LifecycleStatus::kSkipped;
  }
  if (!bound.advanced && !bound.runtime_only && stage == LifecycleStage::kStop &&
      bound.executor->startup_in_progress_ && phase == LifecycleTransitionPhase::kForwardRollback &&
      bound.executor->startup_position(bound.instance->operator_id) >=
          bound.executor->startup_legacy_stop_cutoff_) {
    // A startup failure can occur while preparing a later legacy start()
    // callback, before user code is entered. Filter the matching rollback
    // stop() here, before Parameter pinning or any other callback preparation,
    // so an intentionally unstarted Operator cannot turn rollback itself into
    // a second failure or prevent earlier started Operators from stopping.
    return LifecycleStatus::kSkipped;
  }

  ParameterUpdateCoordinator& parameters = bound.executor->exec_->parameter_updates();
  const OperatorRef owner{
      .id = bound.instance->operator_id,
      .plan_generation = bound.executor->plan_->plan_generation,
      .run_generation = bound.executor->run_generation_,
  };
  auto published = parameters.pin_published(owner);
  if (!published || published->header() == nullptr) {
    return LifecycleStatus::kFatalFailure;
  }
  const auto private_candidate =
      std::find_if(bound.executor->active_restart_candidates_.begin(),
                   bound.executor->active_restart_candidates_.end(),
                   [&](const LifecycleRestartParameterCandidate& candidate) {
                     return candidate.owner == owner;
                   });
  const ParamGeneration published_generation = published->header()->generation;
  const LifecycleParameterViewInputs view_inputs{
      .old_published = published_generation,
      .current_published = published_generation,
      .private_candidate = private_candidate == bound.executor->active_restart_candidates_.end()
                               ? std::optional<ParamGeneration>{}
                               : std::optional<ParamGeneration>{private_candidate->generation},
      .creating_view = bound.creating_parameter_view,
  };
  auto selected = select_lifecycle_parameter_view(phase, view_inputs);
  if (!selected) {
    parameters.release(*published);
    return LifecycleStatus::kFatalFailure;
  }
  if (phase == LifecycleTransitionPhase::kStartupForward ||
      phase == LifecycleTransitionPhase::kRestartForward ||
      phase == LifecycleTransitionPhase::kRestoreOld) {
    // Rollback invokes the node's Stop/Release receiver, not necessarily the receiver that
    // created the forward work. Retain the exact startup, candidate, or restored old view across
    // every callback receiver for this Operator so rollback cannot accidentally consult another
    // generation. All candidate cleanup finishes before the first RestoreOld callback enters.
    for (auto& receiver : bound.executor->receivers_) {
      if (receiver.instance == bound.instance) {
        receiver.creating_parameter_view = *selected;
      }
    }
  }

  ParameterGenerationPin selected_pin;
  if (selected->generation == published_generation) {
    selected_pin = std::move(*published);
  } else {
    parameters.release(*published);
    auto candidate = parameters.pin_lifecycle_generation(owner, selected->generation);
    if (!candidate || candidate->header() == nullptr) {
      return LifecycleStatus::kFatalFailure;
    }
    selected_pin = std::move(*candidate);
  }
  bound.context->phase = phase;
  bound.context->params = selected_pin.header()->value;
  bound.context->params_type = selected_pin.header()->local_type_token;
  bound.context->params_descriptor = &OperatorRuntimeAccess::parameter_type(*bound.instance->op);
  bound.context->params_generation = selected_pin.header()->generation;
  if (!bound.advanced) {
    // Legacy start()/stop() callbacks have no LifecycleContext argument. Keep
    // their typed accessor coherent with the exact phase view selected above;
    // a later rollback or restore callback replaces it again with that phase's
    // old-published view before invoking user code. Advanced callbacks consume
    // the pinned view directly through LifecycleContext instead.
    OperatorRuntimeAccess::replace_runtime_parameter_value(*bound.instance->op,
                                                           selected_pin.header()->value);
  }
  const detail::TensorConsumerScope tensor_scope;
  const ParamGeneralControlContextScope general_control_scope;
  bool user_entered = false;
  const auto invoke_user = [&]() noexcept {
    if (bound.runtime_only)
      return LifecycleStatus::kOk;
    if (bound.advanced && bound.instance->replay_spec == nullptr)
      return LifecycleStatus::kFatalFailure;
    user_entered = true;
    const RuntimeLifecycleProgressScope user_callback{
        bound.executor->progress_,
        {.kind = RuntimeLifecycleProgressKind::kUserCallback,
         .owner = bound.instance->vertex,
         .operator_id = bound.instance->operator_id,
         .lane = bound.instance->execution_lane,
         .stage = stage,
         .phase = phase}};
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
    try {
#endif
      if (bound.advanced) {
        return OperatorSpecRuntimeAccess::invoke(*bound.instance->replay_spec,
                                                 bound.callback_index,
                                                 bound.instance->op.get(),
                                                 *bound.context);
      }
      if (stage == LifecycleStage::kStart) {
        bound.instance->op->start();
        return LifecycleStatus::kOk;
      }
      if (stage == LifecycleStage::kStop) {
        bound.instance->op->stop();
        return LifecycleStatus::kOk;
      }
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
    } catch (...) {
      append_callback_exception(bound.executor->callback_capture_);
      return LifecycleStatus::kFatalFailure;
    }
#endif
    return LifecycleStatus::kFatalFailure;
  };
  auto* readiness = bound.executor->readiness_;
  const void* previous_readiness_receiver = readiness_callback_receiver();
  if (readiness != nullptr)
    readiness_callback_receiver() = &bound;
  if (bound.cleanup_only) {
    auto cleaned = readiness->cleanup_defaults(bound.instance->vertex,
                                               stage,
                                               phase,
                                               bound.executor->cleanup_cause_,
                                               bound.executor->cleanup_creation_phase_);
    if (!cleaned)
      bound.executor->callback_capture_.append(cleaned.error().code, cleaned.error().message);
    readiness_callback_receiver() = previous_readiness_receiver;
    parameters.release(selected_pin);
    return cleaned ? LifecycleStatus::kOk : LifecycleStatus::kFatalFailure;
  }
  LifecycleStatus status = LifecycleStatus::kFatalFailure;
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
  try {
#endif
    expected<void, Error> prepared;
    if (readiness != nullptr) {
      auto context = LifecycleContextRuntimeAccess::make(*bound.context);
      prepared = readiness->enter_callback(bound.instance->vertex, stage, phase, context);
      if (!prepared && !readiness->callback_failed())
        bound.executor->callback_capture_.append(prepared.error().code, prepared.error().message);
    }
    if (prepared)
      status = invoke_user();
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
  } catch (...) {
    append_callback_exception(bound.executor->callback_capture_);
  }
#endif
  if (status != LifecycleStatus::kOk && status != LifecycleStatus::kSkipped) {
    // Materialize the user/preparation failure before native cleanup can add a second cause.
    if (bound.executor->callback_capture_.count == 0U) {
      bound.executor->callback_capture_.append(
          ErrorCode::kLifecycleStageFailed, "lifecycle stage failed without an explanatory error");
    }
    if (readiness != nullptr &&
        (stage == LifecycleStage::kStop || stage == LifecycleStage::kRelease))
      readiness->latch_lifecycle_failure(bound.instance->vertex,
                                         stage,
                                         phase,
                                         bound.executor->callback_capture_,
                                         readiness->callback_source());
  }
  if (readiness != nullptr && !readiness->unsafe(bound.instance->vertex)) {
    auto committed = readiness->leave_callback(
        bound.instance->vertex,
        stage,
        phase,
        status == LifecycleStatus::kOk || status == LifecycleStatus::kSkipped,
        user_entered,
        bound.executor->callback_capture_);
    if (!committed) {
      // The registry records its own failure at the originating branch, including cleanup.
      status = LifecycleStatus::kFatalFailure;
    }
  }
  readiness_callback_receiver() = previous_readiness_receiver;
  parameters.release(selected_pin);
  return status;
}

// Build the complete lifecycle/materialization graph as one fail-closed transaction so callback
// and cleanup edges cannot be accepted from different partial views.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
expected<LifecycleStageGraph, Error> RuntimeLifecycleExecutor::build_graph(
    const ExecutionPlanState& plan, std::span<const OperatorInstanceId> members,
    std::span<const CallbackReceiver> receivers, const RuntimeMaterializationState* materialization,
    const RuntimeRateState* rates, const RuntimeTensorFactState* tensor_facts) {
  LifecycleStageGraphInput input;
  input.scopes.push_back({.scope_id = 1U, .parent_scope_id = std::nullopt});
  const std::size_t materialization_count =
      materialization == nullptr ? 0U : materialization->size();
  const bool include_rate_barrier = has_rate_work(rates, tensor_facts);
  const auto rate_node = include_rate_barrier ? rate_barrier_node_id(plan) : std::nullopt;
  if (include_rate_barrier && !rate_node) {
    return make_unexpected(lifecycle_error("RUNTIME_LIFECYCLE_PLAN_INVALID"));
  }
  if (materialization_count != 0U &&
      ((!members.empty() && members.back() == std::numeric_limits<OperatorInstanceId>::max()) ||
       materialization_count - 1U >
           std::numeric_limits<LifecycleNodeId>::max() - first_materialization_node_id(members))) {
    return make_unexpected(lifecycle_error("PROFILE_MATERIALIZATION_FAILED"));
  }
  input.nodes.reserve(members.size() + materialization_count + (include_rate_barrier ? 1U : 0U));
  for (const OperatorInstanceId id : members) {
    const auto factory =
        std::find_if(plan.executable_factories.operators.begin(),
                     plan.executable_factories.operators.end(),
                     [id](const auto& record) { return record.operator_id == id; });
    if (factory == plan.executable_factories.operators.end()) {
      return make_unexpected(lifecycle_error("RUNTIME_OPERATOR_INVENTORY_MISMATCH"));
    }
    const auto vertex = std::find_if(
        plan.graph.vertices().begin(), plan.graph.vertices().end(), [&](const auto& record) {
          return record.id == factory->vertex;
        });
    if (vertex == plan.graph.vertices().end()) {
      return make_unexpected(lifecycle_error("RUNTIME_OPERATOR_INVENTORY_MISMATCH"));
    }
    const std::size_t parameter_index = static_cast<std::size_t>(id - 1U);
    if (parameter_index >= plan.operator_parameters.size()) {
      return make_unexpected(lifecycle_error("RUNTIME_OPERATOR_INVENTORY_MISMATCH"));
    }
    const auto& parameters = plan.operator_parameters[parameter_index];
    if (parameters.owner.id != id || parameters.owner.plan_generation != plan.plan_generation ||
        parameters.owner.run_generation != 0U || parameters.operator_path.empty()) {
      return make_unexpected(lifecycle_error("RUNTIME_OPERATOR_INVENTORY_MISMATCH"));
    }
    input.nodes.push_back({
        .node_id = id,
        .scope_id = 1U,
        .stable_name = parameters.operator_path,
        .stable_order = static_cast<std::uint32_t>(id - 1U),
    });
  }

  for (std::size_t index = 0U; index < materialization_count; ++index) {
    const auto& record = materialization->record(index);
    const LifecycleNodeId node_id = materialization_node_id(members, index);
    input.nodes.push_back({
        .node_id = node_id,
        .scope_id = 1U,
        .stable_name = "materialization:" + record.object_id + ":" + record.strategy_id,
        .stable_order = static_cast<std::uint32_t>(members.size() + index),
    });
    for (const LifecycleStage stage :
         {record.complete_before_stage, LifecycleStage::kStop, LifecycleStage::kRelease}) {
      input.callbacks.push_back({
          .node_id = node_id,
          .stage = stage,
          .required = true,
          .method = static_cast<LifecycleMethodId>(static_cast<std::uint8_t>(stage) + 1U),
          .origin = LifecycleLogicalCallbackOrigin::kAdvancedMember,
      });
    }
    for (const OperatorInstanceId member : members) {
      input.direct_edges.push_back({
          .declaration_scope_id = 1U,
          .before_node_id = node_id,
          .before_stage = record.complete_before_stage,
          .after_node_id = member,
          .after_stage = record.complete_before_stage,
      });
      for (const LifecycleStage stage : {LifecycleStage::kStop, LifecycleStage::kRelease}) {
        input.direct_edges.push_back({
            .declaration_scope_id = 1U,
            .before_node_id = member,
            .before_stage = stage,
            .after_node_id = node_id,
            .after_stage = stage,
        });
      }
    }
    if (index != 0U) {
      const auto& previous = materialization->record(index - 1U);
      const LifecycleNodeId previous_id = materialization_node_id(members, index - 1U);
      if (previous.complete_before_stage == record.complete_before_stage) {
        input.direct_edges.push_back({
            .declaration_scope_id = 1U,
            .before_node_id = previous_id,
            .before_stage = record.complete_before_stage,
            .after_node_id = node_id,
            .after_stage = record.complete_before_stage,
        });
      }
      for (const LifecycleStage stage : {LifecycleStage::kStop, LifecycleStage::kRelease}) {
        input.direct_edges.push_back({
            .declaration_scope_id = 1U,
            .before_node_id = node_id,
            .before_stage = stage,
            .after_node_id = previous_id,
            .after_stage = stage,
        });
      }
    }
  }

  if (include_rate_barrier) {
    input.nodes.push_back({
        .node_id = *rate_node,
        .scope_id = 1U,
        .stable_name = "runtime:port-rate-barrier",
        .stable_order = static_cast<std::uint32_t>(members.size() + materialization_count),
    });
    for (std::size_t index = 0U; index < kForwardStageCount; ++index) {
      const LifecycleStage stage = static_cast<LifecycleStage>(index);
      const bool rate_resolution_barrier = port_barrier_stage(rates, tensor_facts, stage);
      const bool allocation_materialization = allocation_materialization_stage(rates, stage);
      if (!rate_resolution_barrier && !allocation_materialization) {
        continue;
      }
      input.callbacks.push_back({
          .node_id = *rate_node,
          .stage = stage,
          .required = true,
          .method = static_cast<LifecycleMethodId>(static_cast<std::uint8_t>(stage) + 1U),
          .origin = LifecycleLogicalCallbackOrigin::kAdvancedMember,
      });
      for (const OperatorInstanceId member : members) {
        input.direct_edges.push_back({
            .declaration_scope_id = 1U,
            .before_node_id = allocation_materialization ? *rate_node : member,
            .before_stage = stage,
            .after_node_id = allocation_materialization ? member : *rate_node,
            .after_stage = stage,
        });
      }
    }
  }

  for (const auto& checkpoint : plan.lifecycle_checkpoints) {
    if (!contains(members, checkpoint.operator_instance.id) || !checkpoint.callback_present) {
      continue;
    }
    const bool advanced =
        std::any_of(receivers.begin(), receivers.end(), [&](const auto& receiver) {
          return receiver.instance != nullptr &&
                 receiver.instance->operator_id == checkpoint.operator_instance.id &&
                 receiver.stage == checkpoint.stage && receiver.advanced;
        });
    input.callbacks.push_back({
        .node_id = checkpoint.operator_instance.id,
        .stage = checkpoint.stage,
        .required = checkpoint.required,
        .method = static_cast<LifecycleMethodId>(static_cast<std::uint8_t>(checkpoint.stage) + 1U),
        .origin = advanced ? LifecycleLogicalCallbackOrigin::kAdvancedMember
                  : checkpoint.stage == LifecycleStage::kStart
                      ? LifecycleLogicalCallbackOrigin::kLegacyStart
                  : checkpoint.stage == LifecycleStage::kStop
                      ? LifecycleLogicalCallbackOrigin::kLegacyStop
                      : LifecycleLogicalCallbackOrigin::kAdvancedMember,
    });
  }
  for (const auto& dependency : plan.lifecycle_dependencies) {
    if (!contains(members, dependency.before.id) || !contains(members, dependency.after.id)) {
      continue;
    }
    input.direct_edges.push_back({
        .declaration_scope_id = 1U,
        .before_node_id = dependency.before.id,
        .before_stage = dependency.stage,
        .after_node_id = dependency.after.id,
        .after_stage = dependency.stage,
    });
  }

  // Only the execution/restart receiver inventory contains these records. The authored graph was
  // validated before adding them, so no user callback/checkpoint is invented or reinterpreted.
  for (const auto& receiver : receivers) {
    if (receiver.runtime_only && receiver.instance != nullptr &&
        contains(members, receiver.instance->operator_id)) {
      input.callbacks.push_back({
          .node_id = receiver.instance->operator_id,
          .stage = receiver.stage,
          .required = true,
          .method = static_cast<LifecycleMethodId>(static_cast<std::uint8_t>(receiver.stage) + 1U),
          .origin = LifecycleLogicalCallbackOrigin::kAdvancedMember,
      });
    }
  }

  const LifecycleKernelCapacity capacity{
      .max_scopes = 1U,
      .max_nodes = input.nodes.size(),
      .max_callbacks = input.callbacks.size(),
      .max_dependency_records = 0U,
      .max_direct_edges = input.direct_edges.size(),
      .max_completions = input.nodes.size() * kForwardStageCount,
  };
  auto graph = build_lifecycle_stage_graph(input, capacity);
  if (!graph) {
    return make_unexpected(lifecycle_error("RUNTIME_LIFECYCLE_PLAN_INVALID"));
  }
  return std::move(graph).value();
}

std::vector<LifecycleCallbackBinding> RuntimeLifecycleExecutor::bindings_for(
    std::span<CallbackReceiver> receivers, std::span<const OperatorInstanceId> members,
    bool include_materialization, bool include_rate_barriers) {
  std::vector<LifecycleCallbackBinding> result;
  result.reserve(receivers.size());
  for (auto& receiver : receivers) {
    const bool selected_operator =
        receiver.instance != nullptr && contains(members, receiver.instance->operator_id);
    const bool selected_materialization =
        include_materialization && receiver.materialization_index.has_value();
    const bool selected_rate_barrier = include_rate_barriers && receiver.rate_barrier;
    if (selected_operator || selected_materialization || selected_rate_barrier) {
      result.push_back({
          .node_id = receiver.node_id,
          .stage = receiver.stage,
          .self = &receiver,
          .callback = &RuntimeLifecycleExecutor::invoke_callback,
      });
    }
  }
  return result;
}

expected<void, Error> RuntimeLifecycleExecutor::initialize_restart_runtime(
    const ExecutionPlanState& plan, std::span<CallbackReceiver> receivers,
    std::vector<OperatorInstanceId> members, bool union_graph, RestartRuntime& runtime) {
  const RuntimeLifecycleExecutor* const executor =
      receivers.empty() ? nullptr : receivers.front().executor;
  const RuntimeRateState* const rates = executor == nullptr ? nullptr : executor->rates_;
  const RuntimeTensorFactState* const tensor_facts =
      executor == nullptr ? nullptr : executor->tensor_facts_.get();
  auto graph = build_graph(plan, members, receivers, nullptr, rates, tensor_facts);
  if (!graph) {
    return make_unexpected(std::move(graph.error()));
  }
  runtime.members = std::move(members);
  runtime.graph = std::move(graph).value();
  runtime.bindings =
      bindings_for(receivers, runtime.members, false, has_rate_work(rates, tensor_facts));
  runtime.state = make_lifecycle_kernel_state(runtime.graph);
  runtime.state.defer_failure_report = true;
  for (std::size_t stage_index = 0U; stage_index < kForwardStageCount; ++stage_index) {
    for (const auto& level : runtime.graph.stages[stage_index].levels) {
      for (const LifecycleNodeId node : level.node_ids) {
        runtime.state.completed.push_back(
            {.node_id = node, .stage = static_cast<LifecycleStage>(stage_index)});
      }
    }
  }
  runtime.state.steady_state = true;
  runtime.union_graph = union_graph;
  return {};
}

std::size_t RuntimeLifecycleExecutor::startup_position(OperatorInstanceId id) const noexcept {
  std::size_t position = 0U;
  const auto& start = graph_.stages[static_cast<std::size_t>(LifecycleStage::kStart)];
  for (const auto& level : start.levels) {
    for (const LifecycleNodeId node_id : level.node_ids) {
      if (node_id == id) {
        return position;
      }
      ++position;
    }
  }
  return position;
}

expected<void, Error> RuntimeLifecycleExecutor::set_notifications(
    RuntimeNotificationSourceRegistry* notifications) noexcept {
  if (notifications == nullptr || (notifications_ != nullptr && notifications_ != notifications)) {
    return make_unexpected(lifecycle_error("RUNTIME_LIFECYCLE_PLAN_INVALID"));
  }
  notifications_ = notifications;
  return {};
}

// Cold reconstruction validates every callback, materialization barrier, and restart closure
// before publishing an executor; keeping the inventory adjacent makes omissions fail closed.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
expected<std::unique_ptr<RuntimeLifecycleExecutor>, Error> RuntimeLifecycleExecutor::create(
    const ExecutionPlanState& plan, std::span<RuntimeOperatorInstance> operators,
    RunGenerationId run_generation, const std::atomic_bool* cancellation, GraphExec* exec,
    ExecutionLaneSet* lanes, const RuntimePackageCapabilityMatchReport& package,
    RuntimeNotificationSourceRegistry* notifications, RuntimeRateState* rates,
    RuntimeRateMaterializationBinding rate_materialization, RuntimeReadinessRegistry* readiness,
    RuntimeLifecycleProgress* progress) {
  if (lanes == nullptr || !lanes->ready()) {
    return make_unexpected(lifecycle_error("RUNTIME_LANES_NOT_READY"));
  }
  if (rates != nullptr && rates->requires_resource_materialization() &&
      (rate_materialization.state == nullptr || rate_materialization.ensure == nullptr)) {
    return make_unexpected(lifecycle_error("RUNTIME_LIFECYCLE_PLAN_INVALID"));
  }
  auto result = std::unique_ptr<RuntimeLifecycleExecutor>{new RuntimeLifecycleExecutor};
  result->plan_ = &plan;
  result->exec_ = exec;
  result->lanes_ = lanes;
  result->notifications_ = notifications;
  result->readiness_ = readiness;
  result->progress_ = progress;
  result->rates_ = rates;
  result->rate_materialization_ = rate_materialization;
  result->run_generation_ = run_generation;
  result->cancellation_ = cancellation;
  result->operators_ = operators;
  auto tensor_facts = RuntimeTensorFactState::create(plan, operators);
  if (!tensor_facts) {
    return make_unexpected(std::move(tensor_facts.error()));
  }
  result->tensor_facts_ = std::move(tensor_facts).value();
  const RuntimeTensorFactState* const bound_facts = result->tensor_facts_.get();

  result->restart_target_bindings_.reserve(plan.lifecycle_restart_targets.size());
  for (const auto& target : plan.lifecycle_restart_targets) {
    if (find_operator(operators, target.target.id) == nullptr) {
      continue;
    }
    const auto* parameters = find_operator_parameters_by_owner(plan, target.target);
    if (parameters == nullptr) {
      return make_unexpected(lifecycle_error("RUNTIME_LIFECYCLE_PLAN_INVALID"));
    }
    auto path = OperatorPath::parse(parameters->operator_path);
    if (!path) {
      return make_unexpected(lifecycle_error("RUNTIME_LIFECYCLE_PLAN_INVALID"));
    }
    result->restart_target_bindings_.push_back({
        .target = target.target,
        .path = std::move(path).value(),
        .disposition = target.disposition,
        .self_allowed = target.self_allowed,
    });
  }

  std::vector<OperatorInstanceId> all_members;
  all_members.reserve(operators.size());
  for (auto& instance : operators) {
    all_members.push_back(instance.operator_id);
    if (instance.replay_spec == nullptr) {
      return make_unexpected(lifecycle_error("RUNTIME_OPERATOR_REPLAY_MISMATCH"));
    }
    std::vector<bool> advanced_stage(kLifecycleStageCount, false);
    for (std::size_t index = 0U;
         index < OperatorSpecRuntimeAccess::lifecycle_callback_count(*instance.replay_spec);
         ++index) {
      const LifecycleStage stage =
          OperatorSpecRuntimeAccess::lifecycle_stage(*instance.replay_spec, index);
      advanced_stage[static_cast<std::uint8_t>(stage)] = true;
      result->receivers_.push_back({
          .executor = result.get(),
          .instance = &instance,
          .lanes = lanes,
          .node_id = instance.operator_id,
          .callback_index = index,
          .stage = stage,
          .advanced = true,
          .context = std::make_unique<LifecycleContextState>(),
      });
    }
    for (const LifecycleStage stage : {LifecycleStage::kStart, LifecycleStage::kStop}) {
      const auto checkpoint =
          std::find_if(plan.lifecycle_checkpoints.begin(),
                       plan.lifecycle_checkpoints.end(),
                       [&](const auto& record) {
                         return record.operator_instance.id == instance.operator_id &&
                                record.stage == stage && record.callback_present;
                       });
      if (checkpoint != plan.lifecycle_checkpoints.end() &&
          !advanced_stage[static_cast<std::uint8_t>(stage)]) {
        result->receivers_.push_back({
            .executor = result.get(),
            .instance = &instance,
            .lanes = lanes,
            .node_id = instance.operator_id,
            .callback_index = 0U,
            .stage = stage,
            .advanced = false,
            .context = std::make_unique<LifecycleContextState>(),
        });
      }
    }
  }
  std::sort(all_members.begin(), all_members.end());
  if (has_rate_work(rates, bound_facts)) {
    const auto node_id = rate_barrier_node_id(plan);
    if (!node_id) {
      return make_unexpected(lifecycle_error("RUNTIME_LIFECYCLE_PLAN_INVALID"));
    }
    for (std::size_t index = 0U; index < kForwardStageCount; ++index) {
      const LifecycleStage stage = static_cast<LifecycleStage>(index);
      const bool rate_resolution_barrier = port_barrier_stage(rates, bound_facts, stage);
      const bool allocation_materialization = allocation_materialization_stage(rates, stage);
      if (!rate_resolution_barrier && !allocation_materialization) {
        continue;
      }
      result->receivers_.push_back({
          .executor = result.get(),
          .instance = nullptr,
          .lanes = nullptr,
          .node_id = *node_id,
          .materialization_index = std::nullopt,
          .rate_barrier = true,
          .callback_index = 0U,
          .stage = stage,
          .advanced = false,
          .context = nullptr,
      });
    }
  }
  // Compiler checkpoints describe the authored logical callback graph. Runtime-only
  // rate barriers and resource materializers intentionally add ordering levels, but
  // must not make those immutable authored checkpoint levels appear stale.
  auto logical_graph =
      build_graph(plan, all_members, result->receivers_, nullptr, nullptr, nullptr);
  if (!logical_graph || !checkpoint_levels_match(logical_graph.value(), plan, all_members)) {
    return make_unexpected(lifecycle_error("RUNTIME_LIFECYCLE_PLAN_INVALID"));
  }

  if (readiness != nullptr) {
    for (auto& instance : operators) {
      for (std::size_t index = 0U; index < kLifecycleStageCount; ++index) {
        const auto stage = static_cast<LifecycleStage>(index);
        if (!readiness->requires_callback(instance.vertex, stage) ||
            std::ranges::any_of(result->receivers_, [&](const auto& receiver) {
              return receiver.instance == &instance && receiver.stage == stage;
            }))
          continue;
        result->receivers_.push_back({
            .executor = result.get(),
            .instance = &instance,
            .lanes = lanes,
            .node_id = instance.operator_id,
            .stage = stage,
            .runtime_only = true,
            .context = std::make_unique<LifecycleContextState>(),
        });
      }
    }
  }

  auto materialization = RuntimeMaterializationState::create(plan, package, lanes);
  if (!materialization) {
    return make_unexpected(std::move(materialization.error()));
  }
  result->materialization_ = std::move(materialization).value();
  for (std::size_t index = 0U; index < result->materialization_->size(); ++index) {
    const auto& record = result->materialization_->record(index);
    const LifecycleNodeId node_id = materialization_node_id(all_members, index);
    for (const LifecycleStage stage :
         {record.complete_before_stage, LifecycleStage::kStop, LifecycleStage::kRelease}) {
      result->receivers_.push_back({
          .executor = result.get(),
          .instance = nullptr,
          .lanes = nullptr,
          .node_id = node_id,
          .materialization_index = index,
          .callback_index = 0U,
          .stage = stage,
          .advanced = false,
          .context = nullptr,
      });
    }
  }

  for (auto& receiver : result->receivers_) {
    if (receiver.context == nullptr) {
      continue;
    }
    // Lifecycle callbacks borrow the run-owned monotonic latch directly so a
    // stop requested during a restart becomes visible inside that callback.
    // The context-local atomic remains the fallback used by isolated tests.
    receiver.context->cancellation_source = cancellation;
    receiver.context->service_state = &receiver;
    receiver.context->resolve_clock = &RuntimeLifecycleExecutor::resolve_clock;
    receiver.context->notification_sender = &RuntimeLifecycleExecutor::resolve_notification_sender;
    receiver.context->binding_origin = &RuntimeLifecycleExecutor::resolve_binding_origin;
    receiver.context->bind_readiness = &RuntimeLifecycleExecutor::attach_readiness;
    receiver.context->preflight_readiness = &RuntimeLifecycleExecutor::preflight_readiness;
    receiver.context->readiness_identity = &RuntimeLifecycleExecutor::resolve_readiness_identity;
    receiver.context->resource = &RuntimeLifecycleExecutor::resolve_resource;
    receiver.context->restart_target = &RuntimeLifecycleExecutor::resolve_restart_target;
    receiver.context->restart_path = &RuntimeLifecycleExecutor::resolve_restart_path;
    receiver.context->report_failure = &RuntimeLifecycleExecutor::report_callback_failure;
    receiver.context->rate_state = &receiver;
    receiver.context->bind_nominal_rate = &RuntimeLifecycleExecutor::bind_nominal_rate;
    receiver.context->resolve_rate = &RuntimeLifecycleExecutor::resolve_rate;
    receiver.context->bind_tensor_facts = &RuntimeLifecycleExecutor::bind_tensor_facts;
    receiver.context->reject_tensor_binding = &RuntimeLifecycleExecutor::reject_tensor_binding;
    receiver.context->diagnostic_capture = &result->callback_capture_;
  }

  auto graph = build_graph(
      plan, all_members, result->receivers_, &*result->materialization_, rates, bound_facts);
  if (!graph) {
    return make_unexpected(std::move(graph.error()));
  }
  result->graph_ = std::move(graph).value();
  apply_runtime_stop_order(result->graph_);
  result->bindings_ =
      bindings_for(result->receivers_, all_members, true, has_rate_work(rates, bound_facts));
  result->state_ = make_lifecycle_kernel_state(result->graph_);
  result->state_.defer_failure_report = true;

  result->restarts_.reserve(plan.lifecycle_restart_closures.size() + 1U);
  std::vector<OperatorInstanceId> union_members;
  union_members.reserve(all_members.size());
  for (const auto& closure : plan.lifecycle_restart_closures) {
    if (find_operator(operators, closure.target.id) == nullptr) {
      continue;
    }
    const auto target =
        std::find_if(plan.lifecycle_restart_targets.begin(),
                     plan.lifecycle_restart_targets.end(),
                     [&](const auto& record) { return record.target.id == closure.target.id; });
    if (target == plan.lifecycle_restart_targets.end() ||
        target->disposition != LifecycleRestartTargetDisposition::kAdmitted) {
      continue;
    }
    std::vector<OperatorInstanceId> members;
    members.reserve(closure.closure.size());
    for (const OperatorRef ref : closure.closure) {
      if (find_operator(operators, ref.id) == nullptr) {
        return make_unexpected(lifecycle_error("RUNTIME_LIFECYCLE_PLAN_INVALID"));
      }
      members.push_back(ref.id);
      const auto position = std::lower_bound(union_members.begin(), union_members.end(), ref.id);
      if (position == union_members.end() || *position != ref.id) {
        union_members.insert(position, ref.id);
      }
    }
    RestartRuntime runtime;
    auto initialized =
        initialize_restart_runtime(plan, result->receivers_, std::move(members), false, runtime);
    if (!initialized) {
      return make_unexpected(std::move(initialized.error()));
    }
    result->restarts_.push_back(std::move(runtime));
  }
  const auto existing_union =
      std::find_if(result->restarts_.begin(), result->restarts_.end(), [&](const auto& runtime) {
        return runtime.members == union_members;
      });
  if (existing_union != result->restarts_.end()) {
    existing_union->union_graph = true;
  } else if (!union_members.empty()) {
    RestartRuntime runtime;
    auto initialized = initialize_restart_runtime(
        plan, result->receivers_, std::move(union_members), true, runtime);
    if (!initialized) {
      return make_unexpected(std::move(initialized.error()));
    }
    result->restarts_.push_back(std::move(runtime));
  }
  return result;
}

bool RuntimeLifecycleExecutor::startup() noexcept {
  clear_failure_evidence();
  for (auto& receiver : receivers_) {
    if (receiver.context != nullptr) {
      receiver.context->cancellation_requested.store(
          cancellation_ != nullptr && cancellation_->load(std::memory_order_acquire),
          std::memory_order_release);
    }
  }
  if (tensor_facts_ != nullptr) {
    tensor_facts_->begin_candidate({});
  }
  startup_in_progress_ = true;
  startup_legacy_stop_cutoff_ = graph_.nodes.size();
  result_ = execute_lifecycle_startup(graph_, bindings_, state_);
  if (result_.disposition != LifecycleExecutionDisposition::kCompleted)
    cleanup_pending_defaults(LifecycleTransitionPhase::kForwardRollback);
  const auto& result = result_;
  startup_in_progress_ = false;
  if (result.disposition != LifecycleExecutionDisposition::kCompleted && materialization_) {
    materialization_->cleanup_remaining();
  }
  return result.disposition == LifecycleExecutionDisposition::kCompleted &&
         (!materialization_ || !materialization_->failed());
}

LifecycleRestartExecutionOutcome RuntimeLifecycleExecutor::restart(
    const LifecycleRestartExecutionRequest& request) noexcept {
  clear_failure_evidence();
  transaction_id_ = request.transaction;
  auto found = std::find_if(restarts_.begin(), restarts_.end(), [&](const auto& runtime) {
    return runtime.members.size() == request.members.size() &&
           std::equal(runtime.members.begin(), runtime.members.end(), request.members.begin());
  });
  if (found == restarts_.end()) {
    found = std::find_if(restarts_.begin(), restarts_.end(), [](const auto& runtime) {
      return runtime.union_graph;
    });
  }
  if (found == restarts_.end()) {
    result_.disposition = LifecycleExecutionDisposition::kInvalidBinding;
    return {};
  }
  for (auto& receiver : receivers_) {
    if (receiver.context != nullptr) {
      receiver.context->cancellation_requested.store(
          cancellation_ != nullptr && cancellation_->load(std::memory_order_acquire),
          std::memory_order_release);
    }
  }
  if (tensor_facts_ != nullptr) {
    tensor_facts_->begin_candidate(request.members);
  }
  active_restart_members_ = request.members;
  active_restart_candidates_ = request.parameter_candidates;
  if (readiness_ != nullptr)
    readiness_->set_restart_stage(request.stage, request.transaction);
  for (auto& receiver : receivers_) {
    receiver.creating_parameter_view.reset();
  }
  result_ = execute_lifecycle_restart(
      found->graph,
      found->bindings,
      request.stage,
      found->state,
      LifecycleRestartCleanup{
          .state = this,
          .before_restore = [](void* state, const LifecycleExecutionFailure& primary) noexcept {
            return static_cast<RuntimeLifecycleExecutor*>(state)->cleanup_pending_defaults(
                LifecycleTransitionPhase::kForwardRollback,
                LifecycleTransitionPhase::kRestartForward,
                primary);
          }});
  if (result_.disposition != LifecycleExecutionDisposition::kCompleted &&
      result_.disposition != LifecycleExecutionDisposition::kRolledBack) {
    const bool restoring = result_.restoration_failure.present;
    auto& rollback_failure =
        restoring ? result_.restoration_rollback_failure : result_.rollback_failure;
    const auto cleaned =
        cleanup_pending_defaults(LifecycleTransitionPhase::kForwardRollback,
                                 restoring ? LifecycleTransitionPhase::kRestoreOld
                                           : LifecycleTransitionPhase::kRestartForward,
                                 restoring ? result_.restoration_failure : result_.primary_failure);
    if (!rollback_failure.present && cleaned.present) {
      rollback_failure = cleaned;
      result_.disposition = LifecycleExecutionDisposition::kRollbackFailed;
      result_.steady_state = false;
    }
  }
  if (readiness_ != nullptr)
    readiness_->set_restart_stage({});
  const auto& result = result_;
  active_restart_members_ = {};
  active_restart_candidates_ = {};
  for (auto& receiver : receivers_) {
    receiver.creating_parameter_view.reset();
  }
  const LifecycleRestartExecutionDisposition disposition = [&] {
    switch (result.disposition) {
      case LifecycleExecutionDisposition::kCompleted:
        return LifecycleRestartExecutionDisposition::kPublished;
      case LifecycleExecutionDisposition::kRolledBack:
        return LifecycleRestartExecutionDisposition::kRolledBack;
      case LifecycleExecutionDisposition::kInvalidState:
      case LifecycleExecutionDisposition::kInvalidRestartStage:
      case LifecycleExecutionDisposition::kInvalidBinding:
      case LifecycleExecutionDisposition::kStageFailed:
      case LifecycleExecutionDisposition::kRollbackFailed:
      case LifecycleExecutionDisposition::kCapacityExceeded:
        return LifecycleRestartExecutionDisposition::kFailedStopped;
    }
    return LifecycleRestartExecutionDisposition::kFailedStopped;
  }();
  return {
      .disposition = disposition,
      .primary_failure = result.primary_failure,
      .rollback_failure = result.rollback_failure,
      .restoration_failure = result.restoration_failure,
      .restoration_rollback_failure = result.restoration_rollback_failure,
  };
}

bool RuntimeLifecycleExecutor::shutdown() noexcept {
  clear_failure_evidence();
  for (auto& receiver : receivers_) {
    if (receiver.context != nullptr) {
      receiver.context->cancellation_requested.store(true, std::memory_order_release);
    }
  }
  result_ = execute_lifecycle_shutdown(graph_, bindings_, state_);
  cleanup_pending_defaults(LifecycleTransitionPhase::kShutdownTeardown);
  const auto& result = result_;
  if (materialization_) {
    materialization_->cleanup_remaining();
  }
  const bool complete = result.disposition == LifecycleExecutionDisposition::kCompleted &&
                        (readiness_ == nullptr || !readiness_->unsafe()) &&
                        (!materialization_ || !materialization_->failed());
  if (complete && readiness_ != nullptr)
    readiness_->mark_lifecycle_shutdown_complete();
  return complete;
}

LifecycleExecutionFailure RuntimeLifecycleExecutor::cleanup_pending_defaults(
    LifecycleTransitionPhase phase, LifecycleTransitionPhase created_phase,
    const LifecycleExecutionFailure& primary) noexcept {
  if (readiness_ == nullptr)
    return {};
  cleanup_cause_ = failure_count_ == 0U ? DiagnosticCapture{} : failures_[0].capture;
  // The kernel has not returned/assigned result_ at its pre-restoration boundary. Capture the
  // explicitly supplied failure before cleanup dispatch replaces callback-local scratch state.
  if (primary.present) {
    for (const auto& failure : failures()) {
      if (failure.failure.node_id == primary.node_id && failure.failure.stage == primary.stage &&
          failure.failure.phase == primary.phase && failure.failure.status == primary.status) {
        cleanup_cause_ = failure.capture;
        break;
      }
    }
  }
  cleanup_creation_phase_ = created_phase;
  LifecycleExecutionFailure first_failure;
  // Configure/Discover failures can precede the kernel's Allocate completion. Run only the
  // independent native attempt cleanup in its existing Release receiver's lane/context. During
  // restart, retain predecessor attempts even when they were created by an earlier restart.
  for (auto& receiver : receivers_) {
    if (receiver.instance == nullptr || receiver.stage != LifecycleStage::kRelease ||
        (!active_restart_members_.empty() &&
         !contains(active_restart_members_, receiver.instance->operator_id)))
      continue;
    if (readiness_->unsafe(receiver.instance->vertex)) {
      if (!first_failure.present)
        first_failure = {
            true, receiver.node_id, receiver.stage, phase, LifecycleStatus::kFatalFailure};
      continue;
    }
    if (!readiness_->has_pending_default(receiver.instance->vertex, created_phase))
      continue;
    receiver.cleanup_only = true;
    const auto status = invoke_callback(&receiver, receiver.stage, phase);
    receiver.cleanup_only = false;
    if (status != LifecycleStatus::kOk && status != LifecycleStatus::kSkipped &&
        !first_failure.present)
      first_failure = {true, receiver.node_id, receiver.stage, phase, status};
  }
  cleanup_creation_phase_ = LifecycleTransitionPhase::kNone;
  return first_failure;
}

std::string_view RuntimeLifecycleExecutor::failure_token() const noexcept {
  if (failure_count_ != 0U && !failures_[0].token.empty()) {
    return failures_[0].token;
  }
  const auto raw = failure_diagnostic_.load(std::memory_order_acquire);
  if (raw != 0U) {
    const auto* descriptor = find_structural_diagnostic(static_cast<StructuralDiagnosticId>(raw));
    if (descriptor != nullptr) {
      return descriptor->token;
    }
  }
  if (materialization_ && materialization_->failed()) {
    return "PROFILE_MATERIALIZATION_FAILED";
  }
  return "RUNTIME_LIFECYCLE_CALLBACK_FAILED";
}

void RuntimeLifecycleExecutor::record_failure_diagnostic(const Error& error) noexcept {
  if (callback_capture_.count == 0U) {
    callback_capture_.append(error.code, error.message);
  }
  const std::uint32_t id = diagnostic_id(error.message).value;
  if (id == 0U) {
    return;
  }
  if (callback_diagnostic_ == 0U) {
    callback_diagnostic_ = id;
  }
  std::uint32_t expected{};
  (void)failure_diagnostic_.compare_exchange_strong(
      expected, id, std::memory_order_release, std::memory_order_relaxed);
}

}  // namespace holoscan::detail
