/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "lifecycle_control_state.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <new>
#include <utility>
#include <vector>

#include "../compiler/execution_plan_lookup.hpp"
#include "../core/diagnostic_text.hpp"
#include "../core/lifecycle_capacity_derivation.hpp"
#include "runtime_callback_context.hpp"
#include "runtime_worker.hpp"

namespace holoscan {
namespace detail {
namespace {

[[nodiscard]] bool terminal_state(LifecycleTransactionState state) noexcept {
  switch (state) {
    case LifecycleTransactionState::kAcceptedNoChange:
    case LifecycleTransactionState::kPublished:
    case LifecycleTransactionState::kSuperseded:
    case LifecycleTransactionState::kCanceled:
    case LifecycleTransactionState::kRolledBack:
    case LifecycleTransactionState::kFailedStopped:
    case LifecycleTransactionState::kWithdrawn:
    case LifecycleTransactionState::kDrainExpired:
      return true;
    case LifecycleTransactionState::kRejected:
    case LifecycleTransactionState::kQueued:
    case LifecycleTransactionState::kQuiescing:
    case LifecycleTransactionState::kRestarting:
    case LifecycleTransactionState::kWaitingForDrain:
      return false;
  }
  return false;
}

[[nodiscard]] LifecycleTransactionKernelCapacity kernel_capacity(
    const LifecycleTransactionCapacityValues& values) noexcept {
  return {
      .max_pending_requests = values.max_pending_requests,
      .max_pending_transactions = values.max_pending_transactions,
      .max_receipts = values.max_receipts,
      .max_fenced_operators = values.max_fenced_operators,
      .max_candidate_generations = values.max_candidate_generations,
      .max_events = values.max_events,
      .max_audit_records = values.max_audit_records,
      .max_quiesce_records = values.max_quiesce_records,
      .max_rollback_records = values.max_rollback_records,
  };
}

[[nodiscard]] LifecycleRestartReceiptView base_public_view(
    const LifecycleTransactionReceiptView& view) noexcept {
  return {
      .receipt = view.receipt,
      .state = view.state,
      .transaction_id = view.transaction_id,
      .coalesced_into_transaction = view.coalesced_into_transaction,
      .related_transaction_id = view.related_transaction_id,
      .fence_id = view.fence_id,
      .effective_stage = view.effective_stage,
      .candidate_generation = view.candidate_generation,
  };
}

[[nodiscard]] std::uint8_t stage_bit(LifecycleStage stage) noexcept {
  return static_cast<std::uint8_t>(1U << static_cast<std::uint8_t>(stage));
}

[[nodiscard]] bool valid_transaction_members(std::span<const OperatorInstanceId> members,
                                             OperatorInstanceId target) noexcept {
  if (target == 0U || members.empty()) {
    return false;
  }
  bool contains_target = false;
  OperatorInstanceId previous = 0U;
  for (const OperatorInstanceId member : members) {
    if (member == 0U || member <= previous) {
      return false;
    }
    previous = member;
    contains_target = contains_target || member == target;
  }
  return contains_target;
}

[[nodiscard]] LifecycleTransactionCompatibilityKey shared_compatibility_key(
    std::optional<Profile> profile) noexcept {
  // One LifecycleControlState contains one compiler-admitted authorization,
  // rollback, deadline, and closure-union domain. The effective profile is the
  // only compatibility dimension that can differ within that state.
  return {
      .authorization = 1U,
      .profile = static_cast<std::uint64_t>(profile.value_or(Profile::kStandard)),
      .rollback = 1U,
      .deadline = 0U,
      .closure = 1U,
  };
}

}  // namespace

LifecycleControlState::LifecycleControlState(const std::shared_ptr<const ExecutionPlanState>& plan,
                                             RunGenerationId run_generation,
                                             ProcessGroupId process_group)
    : plan_generation_(plan != nullptr ? plan->plan_generation : PlanGenerationId{}),
      run_generation_(run_generation),
      enabled_(plan != nullptr && plan->lifecycle_transaction_capacity.has_value()),
      diagnostic_sink_(plan != nullptr ? plan->runtime_diagnostic_sink : nullptr) {
  if (plan == nullptr || !plan->lifecycle_transaction_capacity) {
    enabled_ = false;
    return;
  }
  const auto lifecycle_capacity =
      plan->lifecycle_transaction_capacity.value_or(LifecycleTransactionCapacityPlanRecord{});
  const auto& configured = lifecycle_capacity.configured;
  LifecycleTransactionCapacityValues parameter_required{};
  if (const auto& parameter_capacity = plan->parameter_runtime_capacity; parameter_capacity) {
    parameter_required = parameter_capacity->required_lifecycle_capacity;
  }
  std::vector<std::uint8_t> membership_marks(plan->lifecycle_restart_closures.size());
  const auto required = derive_required_lifecycle_capacity(
      configured,
      admitted_lifecycle_restart_capacity(plan->lifecycle_restart_targets,
                                          plan->lifecycle_restart_closures,
                                          plan->plan_generation,
                                          membership_marks),
      parameter_required);
  const bool stage_deltas_valid = std::all_of(
      plan->lifecycle_restart_closures.begin(),
      plan->lifecycle_restart_closures.end(),
      [](const LifecycleRestartClosurePlanRecord& closure) {
        return std::all_of(closure.stage_resolutions.begin(),
                           closure.stage_resolutions.end(),
                           [](const LifecycleRestartStageResolutionPlanRecord& resolution) {
                             return resolution.required_structural_event_records ==
                                    kLifecycleStructuralEventsPerRequest;
                           });
      });
  if (required.arithmetic_overflow || required.invalid_input ||
      !lifecycle_capacity_values_positive(configured) ||
      !lifecycle_capacity_values_equal(lifecycle_capacity.required_minimum, required.values) ||
      !lifecycle_capacity_values_satisfy(configured, required.values) ||
      lifecycle_capacity.derivation_reason != kCanonicalGraphLifecycleCapacityDerivationReason ||
      !stage_deltas_valid) {
    // A malformed injected plan must reach GraphExec's typed cold-start validation without first
    // allocating from wrapped or unbounded capacity evidence.
    enabled_ = false;
    return;
  }
  kernel_ = std::make_unique<LifecycleTransactionKernel>(kernel_capacity(configured));
  accepted_.reserve(configured.max_receipts);
  transaction_parameter_candidates_.reserve(configured.max_candidate_generations);
  diagnostic_records_.reserve(configured.max_receipts);
  restart_targets_.reserve(plan->lifecycle_restart_targets.size());
  target_epochs_.reserve(plan->lifecycle_restart_targets.size());
  for (const auto& target : plan->lifecycle_restart_targets) {
    const auto factory = std::find_if(
        plan->executable_factories.operators.begin(),
        plan->executable_factories.operators.end(),
        [&](const auto& candidate) { return candidate.operator_id == target.target.id; });
    if (factory == plan->executable_factories.operators.end() ||
        (process_group && !worker_owns_vertex(*plan, process_group, factory->vertex))) {
      continue;
    }
    restart_targets_.push_back({
        .target = target.target,
        .effective_profile = target.effective_profile,
        .self_allowed = target.self_allowed,
        .external_control_allowed = target.external_control_allowed,
        .parameter_origin_allowed = target.parameter_origin_allowed,
        .allowed_from_stage_mask = target.allowed_from_stage_mask,
        .disposition = target.disposition,
    });
    // Own a bounded canonical path at construction; error formatting never borrows the plan.
    const auto parameter = std::find_if(
        plan->operator_parameters.begin(), plan->operator_parameters.end(), [&](const auto& item) {
          return item.owner.id == target.target.id;
        });
    if (parameter != plan->operator_parameters.end()) {
      const auto& path = parameter->operator_path;
      const auto bounded =
          bounded_diagnostic_text(path, restart_targets_.back().diagnostic_path.size() - 1U);
      std::copy(bounded.begin(), bounded.end(), restart_targets_.back().diagnostic_path.begin());
      restart_targets_.back().diagnostic_path_truncated = bounded.size() < path.size();
    }
    if (std::none_of(target_epochs_.begin(), target_epochs_.end(), [&](const TargetEpoch& epoch) {
          return epoch.target == target.target.id;
        })) {
      target_epochs_.push_back({.target = target.target.id, .current = 1U});
    }
  }
  if (!plan->operator_continuations.empty()) {
    initialize_work_admission(*plan, process_group);
  }
  restart_closures_.reserve(plan->lifecycle_restart_closures.size());
  for (const auto& closure : plan->lifecycle_restart_closures) {
    if (std::none_of(restart_targets_.begin(), restart_targets_.end(), [&](const auto& target) {
          return target.target.id == closure.target.id;
        })) {
      continue;
    }
    auto& copied = restart_closures_.emplace_back();
    copied.target = closure.target;
    copied.valid_requested_stage_mask = closure.valid_requested_stage_mask;
    copied.stage_resolutions = closure.stage_resolutions;
    copied.closure.reserve(closure.closure.size());
    for (const OperatorRef ref : closure.closure) {
      copied.closure.push_back(ref.id);
    }
  }
  initialize_restart_admission_topology(*plan, configured);
  restart_permissions_.reserve(plan->lifecycle_restart_permissions.size());
  for (const auto& permission : plan->lifecycle_restart_permissions) {
    const bool requester_local =
        std::any_of(restart_targets_.begin(), restart_targets_.end(), [&](const auto& target) {
          return target.target.id == permission.requester.id;
        });
    const bool target_local =
        std::any_of(restart_targets_.begin(), restart_targets_.end(), [&](const auto& target) {
          return target.target.id == permission.target.id;
        });
    if (!requester_local || !target_local) {
      continue;
    }
    restart_permissions_.push_back({
        .requester = permission.requester.id,
        .target = permission.target.id,
    });
  }
}

void LifecycleControlState::initialize_work_admission(const ExecutionPlanState& plan,
                                                      ProcessGroupId process_group) {
  work_admission_.reserve(plan.executable_factories.operators.size());
  for (const auto& factory : plan.executable_factories.operators) {
    if (!process_group || worker_owns_vertex(plan, process_group, factory.vertex)) {
      work_admission_.push_back({.owner = factory.vertex, .operator_id = factory.operator_id});
    }
  }
}

void LifecycleControlState::initialize_continuation_closure(const ExecutionPlanState& plan,
                                                            RestartClosure& closure) {
  closure.affected = closure.closure;
  for (const auto& subscriber : plan.process_local_channel_subscribers) {
    const auto* output =
        find_port_by_id_and_direction(plan, subscriber.source, PortDirection::kOutput);
    const auto* input =
        find_port_by_id_and_direction(plan, subscriber.target, PortDirection::kInput);
    if (output == nullptr || input == nullptr)
      continue;
    const auto source = std::find_if(work_admission_.begin(),
                                     work_admission_.end(),
                                     [&](const auto& item) { return item.owner == output->owner; });
    const auto sink = std::find_if(work_admission_.begin(),
                                   work_admission_.end(),
                                   [&](const auto& item) { return item.owner == input->owner; });
    if (source != work_admission_.end() && sink != work_admission_.end() &&
        std::find(closure.closure.begin(), closure.closure.end(), source->operator_id) !=
            closure.closure.end()) {
      closure.affected.push_back(sink->operator_id);
    }
  }
  std::sort(closure.affected.begin(), closure.affected.end());
  closure.affected.erase(std::unique(closure.affected.begin(), closure.affected.end()),
                         closure.affected.end());
  closure.continuation_affected = std::any_of(
      plan.operator_continuations.begin(),
      plan.operator_continuations.end(),
      [&](const auto& policy) {
        const auto owner =
            std::find_if(work_admission_.begin(), work_admission_.end(), [&](const auto& item) {
              return item.operator_id == policy.owner.id;
            });
        return owner != work_admission_.end() &&
               std::binary_search(
                   closure.affected.begin(), closure.affected.end(), owner->operator_id);
      });
}

OperatorInstanceId LifecycleControlState::operator_id_for_vertex(VertexId vertex) const noexcept {
  const auto it = std::find_if(work_admission_.begin(),
                               work_admission_.end(),
                               [&](const auto& item) { return item.owner == vertex; });
  return it == work_admission_.end() ? OperatorInstanceId{} : it->operator_id;
}

void LifecycleControlState::append_drain_input(const ExecutionPlanState& plan,
                                               RestartClosure& closure, PortId input) {
  const auto sub = std::find_if(plan.process_local_channel_subscribers.begin(),
                                plan.process_local_channel_subscribers.end(),
                                [&](const auto& row) { return row.target == input; });
  if (sub == plan.process_local_channel_subscribers.end()) {
    closure.reject_drain(RestartClosure::DrainFailure::kMissingSubscriber);
    return;
  }
  const auto* output = find_port_by_id_and_direction(plan, sub->source, PortDirection::kOutput);
  const auto source =
      output == nullptr ? OperatorInstanceId{} : operator_id_for_vertex(output->owner);
  if (source == 0U) {
    closure.reject_drain(RestartClosure::DrainFailure::kMissingSource);
    return;
  }
  if (!std::binary_search(closure.affected.begin(), closure.affected.end(), source)) {
    // Park new zero-input upstream jobs, while an already admitted ordinary or
    // continuation callback remains free to publish the accepted finite prefix.
    if (std::any_of(plan.ports.begin(), plan.ports.end(), [&](const auto& candidate) {
          return candidate.owner == output->owner && candidate.direction == PortDirection::kInput;
        }))
      closure.reject_drain(RestartClosure::DrainFailure::kInputfulUpstream);
    closure.upstream.push_back(source);
  }
  const auto service =
      std::find_if(plan.process_local_channel_services.begin(),
                   plan.process_local_channel_services.end(),
                   [&](const auto& row) { return row.service_id == sub->service_id; });
  if (service == plan.process_local_channel_services.end())
    closure.reject_drain(RestartClosure::DrainFailure::kMissingService);
  else if (service->delivery_kind != ProcessLocalChannelDeliveryKind::kDirectRetained)
    closure.reject_drain(RestartClosure::DrainFailure::kNonDirectDelivery);
  else if (service->queue_policy != QueuePolicy::kBlocking)
    closure.reject_drain(RestartClosure::DrainFailure::kNonBlockingQueue);
  else if (!service->tensor_fields.empty())
    closure.reject_drain(RestartClosure::DrainFailure::kTensorFields);
}

void LifecycleControlState::initialize_drain_closure(const ExecutionPlanState& plan,
                                                     RestartClosure& closure, std::size_t index) {
  closure.drain_failure =
      !closure.continuation_affected
          ? RestartClosure::DrainFailure::kNoContinuation
          : (closure.closure.size() == 1U ? RestartClosure::DrainFailure::kNone
                                          : RestartClosure::DrainFailure::kMultipleRestartMembers);
  closure.overlap_domain = index + 1U;
  for (const auto& member : work_admission_) {
    if (std::binary_search(closure.affected.begin(), closure.affected.end(), member.operator_id))
      closure.affected_vertices.push_back(member.owner);
  }
  for (const auto& port : plan.ports) {
    const auto id = operator_id_for_vertex(port.owner);
    if (!std::binary_search(closure.affected.begin(), closure.affected.end(), id))
      continue;
    if (port.direction == PortDirection::kOutput) {
      // Only the restarted producer may have outputs; its immediate recipients are terminal.
      if (id != closure.target.id)
        closure.reject_drain(RestartClosure::DrainFailure::kNonterminalRecipient);
      const auto count = std::count_if(plan.process_local_channel_subscribers.begin(),
                                       plan.process_local_channel_subscribers.end(),
                                       [&](const auto& sub) { return sub.source == port.id; });
      if (count != 1)
        closure.reject_drain(RestartClosure::DrainFailure::kRecipientCount);
    } else {
      append_drain_input(plan, closure, port.id);
    }
  }
  std::sort(closure.upstream.begin(), closure.upstream.end());
  closure.upstream.erase(std::unique(closure.upstream.begin(), closure.upstream.end()),
                         closure.upstream.end());
  closure.domain = closure.affected;
  closure.domain.insert(closure.domain.end(), closure.upstream.begin(), closure.upstream.end());
  std::sort(closure.domain.begin(), closure.domain.end());
  closure.domain.erase(std::unique(closure.domain.begin(), closure.domain.end()),
                       closure.domain.end());
  // A retained unpublished pool loan can outlive compute. Empty Channel queues and retired
  // callbacks do not settle that authority, and the pool has no admission-wake contract.
  // Reject only the queued domain that owns such backing, never unrelated pool owners or
  // pass-through owning Tensor values whose independent backing survives restart.
  const auto owns_pool = [&](const auto& allocation) {
    const auto* port =
        find_port_by_id_and_direction(plan, allocation.output, PortDirection::kOutput);
    return port != nullptr &&
           std::binary_search(
               closure.domain.begin(), closure.domain.end(), operator_id_for_vertex(port->owner));
  };
  closure.drain_tensor_pool =
      std::any_of(plan.tensor_allocations.begin(), plan.tensor_allocations.end(), owns_pool) ||
      std::any_of(
          plan.tensor_field_allocations.begin(), plan.tensor_field_allocations.end(), owns_pool);
}

void LifecycleControlState::initialize_drain_overlap_domains() {
  // Connected overlap components are cold compiled identities; exact keys remain per target.
  for (std::size_t pass = 0; pass < restart_closures_.size(); ++pass) {
    for (auto& lhs : restart_closures_)
      for (auto& rhs : restart_closures_) {
        if (std::any_of(lhs.domain.begin(), lhs.domain.end(), [&](auto member) {
              return std::binary_search(rhs.domain.begin(), rhs.domain.end(), member);
            })) {
          const auto domain = std::min(lhs.overlap_domain, rhs.overlap_domain);
          lhs.overlap_domain = domain;
          rhs.overlap_domain = domain;
        }
      }
  }
}

void LifecycleControlState::initialize_restart_admission_topology(
    const ExecutionPlanState& plan, const LifecycleTransactionCapacityValues& configured) {
  for (auto& closure : restart_closures_) {
    initialize_continuation_closure(plan, closure);
  }
  if (!work_admission_.empty()) {
    drain_intents_ = std::make_unique<LifecycleRestartIntents>(
        run_generation_, configured.max_pending_transactions, configured.max_receipts);
    drains_.resize(configured.max_pending_transactions);
    cut_release_scratch_.resize(configured.max_pending_transactions);
    for (std::size_t index = 0; index < restart_closures_.size(); ++index) {
      initialize_drain_closure(plan, restart_closures_[index], index);
    }
    initialize_drain_overlap_domains();
    initialize_work_admission_relevance();
  }
}

void LifecycleControlState::initialize_work_admission_relevance() {
  // Keep the complete inventory: closure construction and completion evidence need ordinary
  // upstream/downstream owners too. Only admitted, continuation-affected domains consult active
  // claims; a non-admitted self-closure must not make an unrelated partition take the mutex.
  for (const auto& closure : restart_closures_) {
    const auto* target = target_record(closure.target.id);
    if (target == nullptr || target->disposition != LifecycleRestartTargetDisposition::kAdmitted ||
        !closure.continuation_affected)
      continue;
    for (auto& member : work_admission_) {
      if (std::binary_search(closure.domain.begin(), closure.domain.end(), member.operator_id))
        member.relevant = true;
    }
  }
}

bool LifecycleControlState::requires_work_admission(VertexId owner) const noexcept {
  const auto member = std::find_if(work_admission_.begin(),
                                   work_admission_.end(),
                                   [&](const auto& item) { return item.owner == owner; });
  return member != work_admission_.end() && member->relevant;
}

bool LifecycleControlState::work_blocked_locked(VertexId owner) const noexcept {
  const auto member = std::find_if(work_admission_.begin(),
                                   work_admission_.end(),
                                   [&](const auto& item) { return item.owner == owner; });
  if (member == work_admission_.end())
    return false;
  for (const auto& drain : drains_) {
    if (!drain.occupied)
      continue;
    const auto& closure = restart_closures_[drain.closure_index];
    const auto& blocked = drain.entered ? closure.domain : closure.upstream;
    if (std::binary_search(blocked.begin(), blocked.end(), member->operator_id))
      return true;
  }
  for (const auto& work : accepted_) {
    if (work.deferred)
      continue;
    if (work.processed || work.transaction == 0U)
      continue;
    const auto* closure = closure_record(work.receipt.target.id);
    if (closure != nullptr && closure->continuation_affected &&
        std::binary_search(
            closure->affected.begin(), closure->affected.end(), member->operator_id)) {
      return true;
    }
  }
  return false;
}

bool LifecycleControlState::claim_work_locked(VertexId owner) noexcept {
  if (!work_admission_enabled())
    return true;
  auto member = std::find_if(work_admission_.begin(), work_admission_.end(), [&](const auto& item) {
    return item.owner == owner;
  });
  if (member == work_admission_.end())
    return false;
  if (!member->relevant)
    return true;
  if (member->active || work_blocked_locked(owner))
    return false;
  member->active = true;
  return true;
}

void LifecycleControlState::release_admitted_work(VertexId owner) noexcept {
  const std::lock_guard lock(mutex_);
  auto member = std::find_if(work_admission_.begin(), work_admission_.end(), [&](const auto& item) {
    return item.owner == owner;
  });
  if (member != work_admission_.end())
    member->active = false;
  if (draining_.load(std::memory_order_relaxed) && wake_ != nullptr)
    wake_(wake_state_);
}

void LifecycleControlState::mark_source_ended(VertexId owner) noexcept {
  if (!work_admission_enabled())
    return;
  const std::lock_guard lock(mutex_);
  auto member = std::find_if(work_admission_.begin(), work_admission_.end(), [&](const auto& item) {
    return item.owner == owner;
  });
  if (member != work_admission_.end())
    member->source_ended = true;
}

void LifecycleControlState::mark_compute_calls_complete(VertexId owner) noexcept {
  if (!work_admission_enabled())
    return;
  const std::lock_guard lock(mutex_);
  auto member = std::find_if(work_admission_.begin(), work_admission_.end(), [&](const auto& item) {
    return item.owner == owner;
  });
  if (member != work_admission_.end())
    member->compute_calls_complete = true;
}

Error LifecycleControlState::work_admission_error(ErrorCode code, const char* token,
                                                  OperatorRef target, const char* remedy,
                                                  OperatorInstanceId blocking_owner,
                                                  const char* blocking_role,
                                                  const char* cause) const noexcept {
  Error error{code};
  const auto* record = target_record(target.id);
  const auto* blocker = target_record(blocking_owner);
  const auto path = [](const RestartTarget* entry) noexcept {
    return entry != nullptr && entry->diagnostic_path[0] != '\0' ? entry->diagnostic_path.data()
                                                                 : "<unavailable>";
  };
  // The canonical target catalog includes ordinary unrequested operators too. Both paths are
  // owned by this control state and remain valid after the plan and originating run are gone.
  std::array<char, 1024> buffer{};
  const int written =
      std::snprintf(buffer.data(),
                    buffer.size(),
                    "%s target_operator=%s target_operator_path_truncated=%s target_operator_id=%u "
                    "blocking_role=%s blocking_operator=%s blocking_operator_path_truncated=%s "
                    "blocking_operator_id=%u cause=%s remedy=%s",
                    token,
                    path(record),
                    record != nullptr && record->diagnostic_path_truncated ? "true" : "false",
                    target.id,
                    blocking_owner == 0U ? "none" : blocking_role,
                    path(blocker),
                    blocker != nullptr && blocker->diagnostic_path_truncated ? "true" : "false",
                    blocking_owner,
                    cause,
                    remedy);
  if (written > 0) {
    try {
      error.message.assign(buffer.data(),
                           std::min(static_cast<std::size_t>(written), buffer.size() - 1U));
    } catch (...) {
      // The typed failure remains valid even when diagnostic allocation is exhausted.
    }
  }
  return error;
}

expected<void, Error> LifecycleControlState::check_default_work_admission_locked(
    const RestartClosure& closure) const noexcept {
  if (drain_overlap_locked(closure))
    return make_unexpected(
        work_admission_error(ErrorCode::kLifecycleRunState,
                             "LIFECYCLE_RESTART_DRAIN_OVERLAP",
                             closure.target,
                             "wait for the overlapping drain to finish or withdraw it"));
  if (!closure.continuation_affected)
    return {};
  for (const auto& member : work_admission_) {
    if (!std::binary_search(closure.affected.begin(), closure.affected.end(), member.operator_id))
      continue;
    if (member.source_ended)
      return make_unexpected(
          work_admission_error(ErrorCode::kClosed,
                               "LIFECYCLE_RESTART_SOURCE_ENDED",
                               closure.target,
                               "start a new run; source EOS cannot be reopened by restart",
                               member.operator_id));
    if (member.active)
      return make_unexpected(
          work_admission_error(ErrorCode::kLifecycleRunState,
                               "LIFECYCLE_RESTART_WORK_BUSY",
                               closure.target,
                               "finish live work or use DRAIN_THEN_RESTART and return from compute",
                               member.operator_id));
  }
  return {};
}

RuntimeLifecycleRequestOrigin LifecycleControlState::diagnostic_origin(
    LifecycleRuntimeRequestOrigin origin) noexcept {
  switch (origin) {
    case LifecycleRuntimeRequestOrigin::kParameter:
      return RuntimeLifecycleRequestOrigin::kParameter;
    case LifecycleRuntimeRequestOrigin::kExternal:
      return RuntimeLifecycleRequestOrigin::kExternal;
    case LifecycleRuntimeRequestOrigin::kComputeSelf:
      return RuntimeLifecycleRequestOrigin::kComputeSelf;
    case LifecycleRuntimeRequestOrigin::kComputeCrossTarget:
      return RuntimeLifecycleRequestOrigin::kComputeCrossTarget;
  }
  return RuntimeLifecycleRequestOrigin::kExternal;
}

LifecycleControlState::TargetEpoch* LifecycleControlState::target_epoch(
    OperatorInstanceId target) noexcept {
  const auto found = std::find_if(target_epochs_.begin(),
                                  target_epochs_.end(),
                                  [&](const auto& item) { return item.target == target; });
  return found == target_epochs_.end() ? nullptr : &*found;
}

const LifecycleControlState::TargetEpoch* LifecycleControlState::target_epoch(
    OperatorInstanceId target) const noexcept {
  const auto found = std::find_if(target_epochs_.begin(),
                                  target_epochs_.end(),
                                  [&](const auto& item) { return item.target == target; });
  return found == target_epochs_.end() ? nullptr : &*found;
}

void LifecycleControlState::append_diagnostic_record(
    LifecycleRuntimeRequestOrigin origin, OperatorRef requester, LifecycleRestartOptions options,
    const LifecycleTransactionReceiptView& view) noexcept {
  // The kernel and this array share the plan's max_receipts bound. A kernel-accepted receipt must
  // therefore always have a preallocated evidence slot; violating that invariant is an internal
  // contract failure, never a reason to silently drop lineage for an accepted request.
  assert(diagnostic_records_.size() < diagnostic_records_.capacity());
  LifecycleEpoch previous_epoch{};
  LifecycleEpoch candidate_epoch{};
  const auto coalesced =
      std::find_if(diagnostic_records_.begin(), diagnostic_records_.end(), [&](const auto& record) {
        return view.transaction_id != 0U && record.transaction_id == view.transaction_id &&
               record.receipt.target.id == view.receipt.target.id;
      });
  if (coalesced != diagnostic_records_.end()) {
    previous_epoch = coalesced->previous_epoch;
    candidate_epoch = coalesced->candidate_epoch;
  } else if (const TargetEpoch* const epoch = target_epoch(view.receipt.target.id);
             epoch != nullptr) {
    previous_epoch = epoch->current;
    LifecycleEpoch latest_reserved = previous_epoch;
    for (const auto& record : diagnostic_records_) {
      if (record.receipt.target.id == view.receipt.target.id) {
        latest_reserved = std::max(latest_reserved, record.candidate_epoch);
      }
    }
    candidate_epoch =
        latest_reserved == std::numeric_limits<LifecycleEpoch>::max() ? 0U : latest_reserved + 1U;
  }
  const LifecycleRestartReceiptView public_view = public_receipt_view(view);
  diagnostic_records_.push_back({
      .origin = diagnostic_origin(origin),
      .requester = requester,
      .receipt = public_view.receipt,
      .state = public_view.state,
      .transaction_id = public_view.transaction_id,
      .coalesced_into_transaction = public_view.coalesced_into_transaction,
      .related_transaction_id = public_view.related_transaction_id,
      .fence_id = public_view.fence_id,
      .effective_stage = public_view.effective_stage,
      .candidate_generation = public_view.candidate_generation,
      .previous_epoch = previous_epoch,
      .candidate_epoch = candidate_epoch,
      .effective_epoch = previous_epoch,
      .reason = options.reason,
      .recovery = RuntimeLifecycleRecoveryDisposition::kPending,
  });
}

void LifecycleControlState::refresh_receipt_diagnostic(
    const LifecycleTransactionReceiptView& view) noexcept {
  const auto found =
      std::find_if(diagnostic_records_.begin(), diagnostic_records_.end(), [&](const auto& record) {
        return record.receipt.receipt_id == view.receipt.receipt_id;
      });
  if (found == diagnostic_records_.end()) {
    return;
  }
  const LifecycleRestartReceiptView public_view = public_receipt_view(view);
  found->state = public_view.state;
  found->transaction_id = public_view.transaction_id;
  found->coalesced_into_transaction = public_view.coalesced_into_transaction;
  found->related_transaction_id = public_view.related_transaction_id;
  found->fence_id = public_view.fence_id;
  found->effective_stage = public_view.effective_stage;
  found->candidate_generation = public_view.candidate_generation;
}

void LifecycleControlState::prepare_transaction_diagnostics(
    LifecycleTransactionId transaction) noexcept {
  for (auto& record : diagnostic_records_) {
    if (record.transaction_id != transaction) {
      continue;
    }
    const TargetEpoch* const epoch = target_epoch(record.receipt.target.id);
    if (epoch == nullptr) {
      continue;
    }
    record.previous_epoch = epoch->current;
    record.effective_epoch = epoch->current;
    if (record.candidate_epoch <= epoch->current) {
      record.candidate_epoch =
          epoch->current == std::numeric_limits<LifecycleEpoch>::max() ? 0U : epoch->current + 1U;
    }
  }
}

void LifecycleControlState::refresh_transaction_diagnostics(
    LifecycleTransactionId transaction, RuntimeLifecycleRecoveryDisposition recovery,
    const LifecycleRestartExecutionOutcome* execution) noexcept {
  if (recovery == RuntimeLifecycleRecoveryDisposition::kPublished) {
    for (auto& record : diagnostic_records_) {
      if (record.transaction_id != transaction || record.candidate_epoch == 0U) {
        continue;
      }
      TargetEpoch* const epoch = target_epoch(record.receipt.target.id);
      if (epoch != nullptr) {
        epoch->current = record.candidate_epoch;
      }
    }
  }
  for (auto& record : diagnostic_records_) {
    if (record.transaction_id != transaction) {
      continue;
    }
    auto view = kernel_->inspect(record.receipt);
    if (view) {
      refresh_receipt_diagnostic(view.value());
    }
    record.recovery = recovery;
    if (execution != nullptr) {
      record.primary_failure = execution->primary_failure;
      record.rollback_failure = execution->rollback_failure;
      record.restoration_failure = execution->restoration_failure;
      record.restoration_rollback_failure = execution->restoration_rollback_failure;
    }
    switch (recovery) {
      case RuntimeLifecycleRecoveryDisposition::kPending:
        record.effective_epoch = record.previous_epoch;
        break;
      case RuntimeLifecycleRecoveryDisposition::kPublished:
        record.effective_epoch = record.candidate_epoch;
        break;
      case RuntimeLifecycleRecoveryDisposition::kRestoredOldEpoch:
      case RuntimeLifecycleRecoveryDisposition::kCanceled:
        record.effective_epoch = record.previous_epoch;
        break;
      case RuntimeLifecycleRecoveryDisposition::kFailedStopped:
        record.effective_epoch = 0U;
        break;
    }
  }
}

std::size_t LifecycleControlState::copy_diagnostic_records(
    std::span<RuntimeLifecycleReceiptDiagnostic> destination) const noexcept {
  const std::lock_guard lock(mutex_);
  const std::size_t count = std::min(destination.size(), diagnostic_records_.size());
  std::copy_n(diagnostic_records_.begin(), count, destination.begin());
  return count;
}

void LifecycleControlState::publish_diagnostic_records(
    const std::shared_ptr<RuntimeStructuralDiagnosticSink>& sink,
    std::span<const RuntimeLifecycleReceiptDiagnostic> records) noexcept {
  if (sink == nullptr || records.empty()) {
    return;
  }
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
  try {
#endif
    sink->publish_lifecycle_receipts(records);
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
  } catch (...) {  // NOLINT(bugprone-empty-catch)
    // Receipt evidence is diagnostic-only. Sink failure cannot change the
    // transaction's terminal receipt, cleanup, or session outcome.
  }
#endif
}

const LifecycleControlState::RestartTarget* LifecycleControlState::target_record(
    OperatorInstanceId target) const noexcept {
  const auto found =
      std::find_if(restart_targets_.begin(), restart_targets_.end(), [target](const auto& record) {
        return record.target.id == target;
      });
  return found == restart_targets_.end() ? nullptr : &*found;
}

const LifecycleControlState::RestartClosure* LifecycleControlState::closure_record(
    OperatorInstanceId target) const noexcept {
  const auto found = std::find_if(
      restart_closures_.begin(), restart_closures_.end(), [target](const auto& record) {
        return record.target.id == target;
      });
  return found == restart_closures_.end() ? nullptr : &*found;
}

expected<std::shared_ptr<const LifecycleControlState::NormalizedPolicy>, Error>
LifecycleControlState::normalize_policy(const LifecycleAccessPolicy& policy,
                                        const NormalizedPolicy* parent) noexcept {
  constexpr std::size_t kForwardStageCount = 6U;
  const std::size_t target_limit =
      parent == nullptr ? restart_targets_.size() : parent->targets.size();
  const std::size_t stage_limit = parent == nullptr ? kForwardStageCount : parent->stages.size();
  if (policy.allowed_targets.size() > target_limit ||
      policy.allowed_from_stages.size() > stage_limit) {
    return make_unexpected(Error{ErrorCode::kLifecycleRestartUnauthorized});
  }

#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
  try {
#endif
    if (next_authority_ == std::numeric_limits<std::uint64_t>::max())
      return make_unexpected(Error{ErrorCode::kResourceExhausted});
    auto normalized = std::make_shared<NormalizedPolicy>();
    normalized->authority = next_authority_++;
    if (auto result = normalize_policy_targets(policy, parent, *normalized); !result) {
      return make_unexpected(std::move(result.error()));
    }
    if (auto result = normalize_policy_stages(policy, parent, *normalized); !result) {
      return make_unexpected(std::move(result.error()));
    }
    return normalized;
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
  } catch (const std::bad_alloc&) {
    return make_unexpected(Error{ErrorCode::kResourceExhausted});
  }
#endif
}

expected<void, Error> LifecycleControlState::normalize_policy_targets(
    const LifecycleAccessPolicy& policy, const NormalizedPolicy* parent,
    NormalizedPolicy& normalized) const {
  normalized.targets.reserve(policy.allowed_targets.size());
  for (const OperatorRef target : policy.allowed_targets) {
    if (!target.run_bound() || target.plan_generation != plan_generation_ ||
        target.run_generation != run_generation_) {
      return make_unexpected(Error{ErrorCode::kCrossSessionOperatorRef});
    }
    const auto* record = target_record(target.id);
    if (record == nullptr || record->disposition != LifecycleRestartTargetDisposition::kAdmitted ||
        !record->external_control_allowed) {
      return make_unexpected(Error{ErrorCode::kLifecycleRestartUnauthorized});
    }
    if (parent != nullptr && std::find(parent->targets.begin(), parent->targets.end(), target) ==
                                 parent->targets.end()) {
      return make_unexpected(Error{ErrorCode::kLifecycleRestartUnauthorized});
    }
    if (std::find(normalized.targets.begin(), normalized.targets.end(), target) ==
        normalized.targets.end()) {
      normalized.targets.push_back(target);
    }
  }
  std::sort(normalized.targets.begin(),
            normalized.targets.end(),
            [](OperatorRef lhs, OperatorRef rhs) { return lhs.id < rhs.id; });
  return {};
}

expected<void, Error> LifecycleControlState::normalize_policy_stages(
    const LifecycleAccessPolicy& policy, const NormalizedPolicy* parent,
    NormalizedPolicy& normalized) {
  normalized.stages.reserve(policy.allowed_from_stages.size());
  for (const LifecycleStage stage : policy.allowed_from_stages) {
    const bool valid_stage = is_lifecycle_forward_stage(stage);
    if (!valid_stage ||
        (parent != nullptr &&
         std::find(parent->stages.begin(), parent->stages.end(), stage) == parent->stages.end())) {
      return make_unexpected(Error{valid_stage ? ErrorCode::kLifecycleRestartUnauthorized
                                               : ErrorCode::kLifecycleInvalidRestartStage});
    }
    if (std::find(normalized.stages.begin(), normalized.stages.end(), stage) ==
        normalized.stages.end()) {
      normalized.stages.push_back(stage);
    }
  }
  std::sort(normalized.stages.begin(),
            normalized.stages.end(),
            [](LifecycleStage lhs, LifecycleStage rhs) {
              return static_cast<std::uint8_t>(lhs) < static_cast<std::uint8_t>(rhs);
            });
  return {};
}

expected<LifecycleControlHandle, Error> LifecycleControlState::make_handle(
    const LifecycleAccessPolicy& policy) noexcept {
  const std::lock_guard lock(mutex_);
  if (!enabled_) {
    return make_unexpected(Error{ErrorCode::kLifecycleTransactionsDisabled});
  }
  const IngressPhase phase = ingress_phase_.load(std::memory_order_acquire);
  if (phase == IngressPhase::kStopRequested || phase == IngressPhase::kClosed) {
    return make_unexpected(Error{ErrorCode::kClosed});
  }
  auto normalized = normalize_policy(policy);
  if (!normalized) {
    return make_unexpected(std::move(normalized.error()));
  }
  return LifecycleControlAccess::make_handle(shared_from_this(), std::move(normalized).value());
}

bool LifecycleControlState::origin_authorized(LifecycleRuntimeRequestOrigin origin,
                                              OperatorRef requester, const RestartTarget& target,
                                              const NormalizedPolicy* policy) const noexcept {
  switch (origin) {
    case LifecycleRuntimeRequestOrigin::kParameter:
      return target.parameter_origin_allowed;
    case LifecycleRuntimeRequestOrigin::kExternal:
      return policy != nullptr && target.external_control_allowed &&
             std::any_of(policy->targets.begin(), policy->targets.end(), [&](OperatorRef allowed) {
               return allowed.id == target.target.id &&
                      allowed.plan_generation == target.target.plan_generation &&
                      allowed.run_generation == run_generation_;
             });
    case LifecycleRuntimeRequestOrigin::kComputeSelf:
      return requester.id == target.target.id && requester.run_generation == run_generation_ &&
             target.self_allowed;
    case LifecycleRuntimeRequestOrigin::kComputeCrossTarget:
      return requester.run_generation == run_generation_ &&
             std::any_of(restart_permissions_.begin(),
                         restart_permissions_.end(),
                         [&](const auto& permission) {
                           return permission.requester == requester.id &&
                                  permission.target == target.target.id;
                         });
  }
  return false;
}

expected<LifecycleRestartReceipt, Error> LifecycleControlState::submit(
    LifecycleRuntimeRequestOrigin origin, OperatorRef requester, OperatorRef target,
    LifecycleRestartOptions options, const void* policy) noexcept {
  expected<LifecycleRestartReceipt, Error> result;
  {
    const std::lock_guard lock(mutex_);
    result = submit_locked(
        origin, requester, target, options, static_cast<const NormalizedPolicy*>(policy));
    if (result) {
      pending_.store(true, std::memory_order_release);
      // The wake state is borrowed from RunSession. Keep its dereference in the same lifetime
      // domain as finalization so a retained public handle cannot race the session's destruction.
      // Invoking after releasing mutex_ would let finalize_close() clear and retire the borrowed
      // state between the copy and call.
      if (wake_ != nullptr) {
        wake_(wake_state_);
      }
    }
  }
  return result;
}

ParameterLifecycleSubmitBinding LifecycleControlState::parameter_submit_binding() noexcept {
  return {
      .state = this,
      .submit = &LifecycleControlState::submit_parameter_callback,
      .cancel_accepted = &LifecycleControlState::cancel_parameter_callback,
  };
}

expected<ParameterLifecycleSubmitOutcome, Error> LifecycleControlState::submit_parameter_callback(
    void* state, const ParameterLifecycleSubmitRequest& request) noexcept {
  if (state == nullptr) {
    return make_unexpected(Error{ErrorCode::kInvalidArgument});
  }
  return static_cast<LifecycleControlState*>(state)->submit_parameter(request);
}

void LifecycleControlState::cancel_parameter_callback(
    void* state, const ParameterLifecycleSubmitOutcome& outcome) noexcept {
  // A success produced below is assembled from one inspected kernel receipt, so the coordinator's
  // malformed-success unwind is unreachable for this binding. Keep the callback non-null as a
  // defensive contract boundary without canceling unrelated coalesced transaction members.
  static_cast<void>(state);
  static_cast<void>(outcome);
}

expected<ParameterLifecycleSubmitOutcome, Error> LifecycleControlState::submit_parameter(
    const ParameterLifecycleSubmitRequest& request) noexcept {
  expected<ParameterLifecycleSubmitOutcome, Error> result;
  {
    const std::lock_guard lock(mutex_);
    result = submit_parameter_locked(request);
    if (result) {
      pending_.store(true, std::memory_order_release);
      // See submit(): mutex_ also fences the borrowed RunSession wake-state lifetime.
      if (wake_ != nullptr) {
        wake_(wake_state_);
      }
    }
  }
  return result;
}

// Keep Parameter restart admission, predecessor inspection, kernel receipt creation, and
// diagnostic evidence in one mutex-held transaction so no partial outcome becomes observable.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
expected<ParameterLifecycleSubmitOutcome, Error> LifecycleControlState::submit_parameter_locked(
    const ParameterLifecycleSubmitRequest& request) noexcept {
  if (!enabled_ || kernel_ == nullptr) {
    return make_unexpected(Error{ErrorCode::kLifecycleTransactionsDisabled});
  }
  const IngressPhase phase = ingress_phase_.load(std::memory_order_acquire);
  if (phase == IngressPhase::kStarting) {
    return make_unexpected(Error{ErrorCode::kLifecycleRunState});
  }
  if (phase != IngressPhase::kOpen) {
    return make_unexpected(Error{ErrorCode::kClosed});
  }
  if (request.generation == 0U || !is_lifecycle_forward_stage(request.earliest_stage)) {
    return make_unexpected(Error{ErrorCode::kInvalidArgument});
  }
  if (!request.owner.run_bound() || request.owner.plan_generation != plan_generation_) {
    return make_unexpected(Error{ErrorCode::kStaleOperatorRef});
  }
  if (request.owner.run_generation != run_generation_) {
    return make_unexpected(Error{ErrorCode::kCrossSessionOperatorRef});
  }
  const RestartTarget* const target_plan = target_record(request.owner.id);
  const RestartClosure* const closure_plan = closure_record(request.owner.id);
  if (target_plan == nullptr || closure_plan == nullptr || !target_plan->parameter_origin_allowed ||
      target_plan->disposition != LifecycleRestartTargetDisposition::kAdmitted) {
    return make_unexpected(Error{ErrorCode::kLifecycleRestartUnauthorized});
  }
  const std::size_t stage_index = static_cast<std::uint8_t>(request.earliest_stage);
  const std::uint8_t requested_bit = stage_bit(request.earliest_stage);
  if (stage_index >= 6U || (target_plan->allowed_from_stage_mask & requested_bit) == 0 ||
      (closure_plan->valid_requested_stage_mask & requested_bit) == 0) {
    return make_unexpected(Error{ErrorCode::kLifecycleRestartUnauthorized});
  }
  const auto& resolution = closure_plan->stage_resolutions[stage_index];
  if ((target_plan->allowed_from_stage_mask & stage_bit(resolution.effective_stage)) == 0) {
    return make_unexpected(Error{ErrorCode::kLifecycleRestartUnauthorized});
  }
  const std::size_t closure_index =
      static_cast<std::size_t>(closure_plan - restart_closures_.data());
  if (closure_index >= restart_closures_.size()) {
    return make_unexpected(Error{ErrorCode::kFailure});
  }

  auto work_admitted = check_default_work_admission_locked(*closure_plan);
  if (!work_admitted)
    return make_unexpected(std::move(work_admitted.error()));

  LifecycleTransactionId prior_parameter_transaction{};
  for (auto candidate = accepted_.rbegin(); candidate != accepted_.rend(); ++candidate) {
    if (candidate->parameter_generation == 0U || candidate->receipt.target.id != request.owner.id ||
        candidate->transaction == 0U) {
      continue;
    }
    auto prior_view = kernel_->inspect(candidate->receipt);
    if (prior_view && !terminal_state(prior_view->state)) {
      prior_parameter_transaction = candidate->transaction;
      break;
    }
  }

  auto accepted = kernel_->submit(LifecycleTransactionRequest{
      .origin = LifecycleTransactionRequestOrigin::kParameter,
      .target = request.owner,
      .requested_stage = request.earliest_stage,
      .effective_stage = resolution.effective_stage,
      .compatibility = shared_compatibility_key(target_plan->effective_profile),
      .closure = restart_closures_[closure_index].closure,
      .candidate_generation = request.generation,
      .parameter_candidate_equivalent = request.equivalent_to_published,
      .target_state = LifecycleTransactionTargetState::kRunning,
      .structural_event_delta = resolution.required_structural_event_records,
  });
  if (!accepted) {
    return make_unexpected(map_error(accepted.error()));
  }
  auto view = kernel_->inspect(*accepted);
  if (!view) {
    return make_unexpected(map_error(view.error()));
  }

  LifecycleTransactionId superseded_transaction{};
  if (prior_parameter_transaction != 0U && terminal_state(view->state)) {
    const auto prior =
        std::find_if(accepted_.rbegin(), accepted_.rend(), [&](const AcceptedWork& candidate) {
          return candidate.parameter_generation != 0U &&
                 candidate.transaction == prior_parameter_transaction &&
                 candidate.receipt.target.id == request.owner.id;
        });
    if (prior != accepted_.rend()) {
      auto prior_view = kernel_->inspect(prior->receipt);
      if (prior_view && prior_view->state == LifecycleTransactionState::kSuperseded) {
        superseded_transaction = prior_parameter_transaction;
      }
    }
  }
  for (auto& candidate : accepted_) {
    if (candidate.processed) {
      continue;
    }
    auto candidate_view = kernel_->inspect(candidate.receipt);
    if (candidate_view && terminal_state(candidate_view->state)) {
      candidate.processed = true;
    }
  }

  LifecycleTransactionId related_transaction{};
  if (view->transaction_id != 0U && view->coalesced_into_transaction == 0U) {
    const auto predecessor =
        std::find_if(accepted_.rbegin(), accepted_.rend(), [&](const AcceptedWork& candidate) {
          return !candidate.processed && candidate.transaction != 0U &&
                 candidate.transaction != view->transaction_id;
        });
    if (predecessor != accepted_.rend()) {
      related_transaction = predecessor->transaction;
      for (auto& candidate : accepted_) {
        if (!candidate.processed && candidate.transaction == related_transaction) {
          candidate.related_transaction = view->transaction_id;
        }
      }
    }
  }
  accepted_.push_back({
      .receipt = *accepted,
      .transaction = view->transaction_id,
      .related_transaction = related_transaction,
      .gate = LifecycleTransactionGate::kActivationRetired,
      .parameter_generation = request.generation,
      .processed = terminal_state(view->state),
  });
  append_diagnostic_record(LifecycleRuntimeRequestOrigin::kParameter,
                           request.owner,
                           LifecycleRestartOptions{.from_stage = request.earliest_stage},
                           *view);
  refresh_transaction_diagnostics(view->transaction_id,
                                  RuntimeLifecycleRecoveryDisposition::kPending);
  if (related_transaction != 0U) {
    refresh_transaction_diagnostics(related_transaction,
                                    RuntimeLifecycleRecoveryDisposition::kPending);
  }
  changed_.notify_all();
  return ParameterLifecycleSubmitOutcome{
      .receipt = *accepted,
      .state = view->state,
      .transaction = view->transaction_id,
      .coalesced_into = view->coalesced_into_transaction,
      .superseded_transaction = superseded_transaction,
  };
}

// Keep authorization, closure resolution, capacity admission, and receipt evidence in one locked
// transaction so no accepted request can escape with only a subset committed.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
expected<LifecycleRestartReceipt, Error> LifecycleControlState::submit_locked(
    LifecycleRuntimeRequestOrigin origin, OperatorRef requester, OperatorRef target,
    LifecycleRestartOptions options, const NormalizedPolicy* policy) noexcept {
  if (!enabled_) {
    return make_unexpected(Error{ErrorCode::kLifecycleTransactionsDisabled});
  }
  const IngressPhase phase = ingress_phase_.load(std::memory_order_acquire);
  if (phase == IngressPhase::kStarting) {
    return make_unexpected(Error{ErrorCode::kLifecycleRunState});
  }
  if (phase != IngressPhase::kOpen) {
    return make_unexpected(Error{ErrorCode::kClosed});
  }
  if (!is_lifecycle_forward_stage(options.from_stage)) {
    return make_unexpected(Error{ErrorCode::kLifecycleInvalidRestartStage});
  }
  if (!target.run_bound() || target.plan_generation != plan_generation_) {
    return make_unexpected(Error{ErrorCode::kStaleOperatorRef});
  }
  if (origin != LifecycleRuntimeRequestOrigin::kExternal &&
      (!requester.run_bound() || requester.plan_generation != plan_generation_)) {
    return make_unexpected(Error{ErrorCode::kStaleOperatorRef});
  }
  if (target.run_generation != run_generation_ ||
      (requester.valid() && requester.run_generation != run_generation_)) {
    return make_unexpected(Error{ErrorCode::kCrossSessionOperatorRef});
  }
  const auto* target_plan = target_record(target.id);
  const auto* closure_plan = closure_record(target.id);
  if (target_plan == nullptr || closure_plan == nullptr ||
      target_plan->disposition != LifecycleRestartTargetDisposition::kAdmitted ||
      !origin_authorized(origin, requester, *target_plan, policy)) {
    return make_unexpected(Error{ErrorCode::kLifecycleRestartUnauthorized});
  }
  const std::uint8_t bit = stage_bit(options.from_stage);
  const std::size_t stage_index = static_cast<std::uint8_t>(options.from_stage);
  if ((target_plan->allowed_from_stage_mask & bit) == 0 ||
      (closure_plan->valid_requested_stage_mask & bit) == 0 || stage_index >= 6U ||
      (policy != nullptr &&
       std::find(policy->stages.begin(), policy->stages.end(), options.from_stage) ==
           policy->stages.end())) {
    return make_unexpected(Error{ErrorCode::kLifecycleRestartUnauthorized});
  }
  const auto& resolution = closure_plan->stage_resolutions[stage_index];
  if ((target_plan->allowed_from_stage_mask & stage_bit(resolution.effective_stage)) == 0 ||
      (policy != nullptr &&
       std::find(policy->stages.begin(), policy->stages.end(), resolution.effective_stage) ==
           policy->stages.end())) {
    return make_unexpected(Error{ErrorCode::kLifecycleRestartUnauthorized});
  }
  const std::size_t closure_index =
      static_cast<std::size_t>(closure_plan - restart_closures_.data());
  if (closure_index >= restart_closures_.size()) {
    return make_unexpected(Error{ErrorCode::kFailure});
  }

  auto work_admitted = check_default_work_admission_locked(*closure_plan);
  if (!work_admitted)
    return make_unexpected(std::move(work_admitted.error()));

  const auto kernel_origin = origin == LifecycleRuntimeRequestOrigin::kExternal
                                 ? LifecycleTransactionRequestOrigin::kExternalControl
                             : origin == LifecycleRuntimeRequestOrigin::kComputeSelf
                                 ? LifecycleTransactionRequestOrigin::kComputeSelf
                                 : LifecycleTransactionRequestOrigin::kComputeCrossTarget;
  const auto target_state = origin == LifecycleRuntimeRequestOrigin::kExternal
                                ? LifecycleTransactionTargetState::kIdle
                                : LifecycleTransactionTargetState::kRunning;
  const LifecycleTransactionGate gate = origin == LifecycleRuntimeRequestOrigin::kExternal
                                            ? LifecycleTransactionGate::kControlSafePoint
                                            : LifecycleTransactionGate::kActivationRetired;
  auto accepted = kernel_->submit(LifecycleTransactionRequest{
      .origin = kernel_origin,
      .target = target,
      .requested_stage = options.from_stage,
      .effective_stage = resolution.effective_stage,
      .compatibility = shared_compatibility_key(target_plan->effective_profile),
      .closure = restart_closures_[closure_index].closure,
      .candidate_generation = 0U,
      .parameter_candidate_equivalent = false,
      .target_state = target_state,
      .structural_event_delta = resolution.required_structural_event_records,
  });
  if (!accepted) {
    return make_unexpected(map_error(accepted.error()));
  }
  auto view = kernel_->inspect(accepted.value());
  if (!view) {
    return make_unexpected(map_error(view.error()));
  }

  LifecycleTransactionId related_transaction{};
  if (view->transaction_id != 0U && view->coalesced_into_transaction == 0U) {
    const auto predecessor =
        std::find_if(accepted_.rbegin(), accepted_.rend(), [&](const AcceptedWork& candidate) {
          return !candidate.processed && candidate.transaction != 0U &&
                 candidate.transaction != view->transaction_id;
        });
    if (predecessor != accepted_.rend()) {
      related_transaction = predecessor->transaction;
      for (auto& candidate : accepted_) {
        if (!candidate.processed && candidate.transaction == related_transaction) {
          candidate.related_transaction = view->transaction_id;
        }
      }
    }
  }
  accepted_.push_back({
      .receipt = accepted.value(),
      .transaction = view->transaction_id,
      .related_transaction = related_transaction,
      .gate = gate,
      .parameter_generation = 0U,
      .processed = terminal_state(view->state),
  });
  append_diagnostic_record(origin, requester, options, view.value());
  refresh_transaction_diagnostics(view->transaction_id,
                                  RuntimeLifecycleRecoveryDisposition::kPending);
  if (related_transaction != 0U) {
    refresh_transaction_diagnostics(related_transaction,
                                    RuntimeLifecycleRecoveryDisposition::kPending);
  }
  changed_.notify_all();
  return accepted.value();
}

namespace {
std::int64_t drain_now_ns() noexcept {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
}  // namespace

bool LifecycleControlState::drain_overlap_locked(const RestartClosure& closure) const noexcept {
  return std::any_of(drains_.begin(), drains_.end(), [&](const auto& drain) {
    if (!drain.occupied)
      return false;
    const auto& domain = restart_closures_[drain.closure_index].domain;
    return std::any_of(closure.affected.begin(), closure.affected.end(), [&](auto member) {
      return std::binary_search(domain.begin(), domain.end(), member);
    });
  });
}

LifecycleRestartAuthority LifecycleControlState::restart_authority_locked(
    LifecycleRuntimeRequestOrigin origin, OperatorRef requester,
    const NormalizedPolicy* policy) const noexcept {
  if (origin == LifecycleRuntimeRequestOrigin::kExternal)
    return {.kind = LifecycleRestartAuthorityKind::kExternal,
            .external_domain = policy == nullptr ? 0U : policy->authority};
  const auto* epoch = target_epoch(requester.id);
  return {.kind = LifecycleRestartAuthorityKind::kCompute,
          .requester = requester,
          .requester_epoch = epoch == nullptr ? 0U : epoch->current};
}

void LifecycleControlState::bind_drain_resources(LifecycleDrainBinding binding) noexcept {
  const std::lock_guard lock(mutex_);
  drain_binding_ = binding;
}

void LifecycleControlState::synchronize_drain_receipts_locked() noexcept {
  for (auto& work : accepted_) {
    if (!work.deferred || work.processed)
      continue;
    const auto intent = drain_intents_->inspect(work.receipt);
    const auto native = kernel_->inspect(work.receipt);
    if (!intent || !native || native->state != LifecycleTransactionState::kWaitingForDrain)
      continue;
    LifecycleTransactionState state{};
    switch (intent->state) {
      case LifecycleRestartIntentState::kWithdrawn:
        state = LifecycleTransactionState::kWithdrawn;
        break;
      case LifecycleRestartIntentState::kExpired:
        state = LifecycleTransactionState::kDrainExpired;
        break;
      case LifecycleRestartIntentState::kCancelled:
        state = LifecycleTransactionState::kCanceled;
        break;
      default:
        continue;
    }
    const auto terminal = kernel_->terminalize_deferred_receipt(work.receipt, state);
    assert(terminal);
    static_cast<void>(terminal);
    work.processed = true;
    const auto view = kernel_->inspect(work.receipt);
    if (view)
      refresh_receipt_diagnostic(*view);
  }
}

void LifecycleControlState::synchronize_drains_locked() noexcept {
  if (drain_intents_ == nullptr)
    return;
  synchronize_drain_receipts_locked();
  const auto count = drain_intents_->pending_cut_releases(cut_release_scratch_);
  for (std::size_t index = 0; index < count; ++index) {
    const auto release = cut_release_scratch_[index];
    const auto item = std::find_if(drains_.begin(), drains_.end(), [&](const auto& drain) {
      return drain.occupied && drain.transaction == release.transaction_id;
    });
    if (item == drains_.end())
      continue;
    if (drain_binding_.release != nullptr)
      drain_binding_.release(drain_binding_.state,
                             restart_closures_[item->closure_index].affected_vertices,
                             release.cut_id);
    if (!item->entered) {
      const auto released = kernel_->release_deferred(item->transaction);
      assert(released);
      static_cast<void>(released);
    }
    const auto acknowledged = drain_intents_->acknowledge_cut_release(item->transaction);
    assert(acknowledged);
    *item = {};
    if (wake_ != nullptr)
      wake_(wake_state_);
  }
  std::int64_t earliest{};
  for (const auto& work : accepted_) {
    if (!work.deferred || work.processed)
      continue;
    const auto view = drain_intents_->inspect(work.receipt);
    if (view && view->state == LifecycleRestartIntentState::kWaitingForDrain)
      earliest = earliest == 0 ? view->deadline_ns : std::min(earliest, view->deadline_ns);
  }
  drain_deadline_ns_.store(earliest, std::memory_order_release);
  draining_.store(earliest != 0, std::memory_order_release);
  changed_.notify_all();
}

void LifecycleControlState::clear_drain_resources() noexcept {
  const std::lock_guard lock(mutex_);
  if (drain_intents_ != nullptr) {
    for (const auto& drain : drains_)
      if (drain.occupied)
        static_cast<void>(
            drain_intents_->finish(drain.transaction, LifecycleRestartIntentState::kCancelled));
    synchronize_drains_locked();
  }
  drain_binding_ = {};
}

std::optional<std::chrono::steady_clock::time_point> LifecycleControlState::next_drain_deadline()
    const noexcept {
  const auto deadline = drain_deadline_ns_.load(std::memory_order_acquire);
  if (deadline == 0)
    return std::nullopt;
  return std::chrono::steady_clock::time_point{std::chrono::nanoseconds{deadline}};
}

void LifecycleControlState::progress_active_drains() noexcept {
  const std::lock_guard lock(mutex_);
  if (drain_intents_ == nullptr)
    return;
  const auto now = drain_now_ns();
  static_cast<void>(drain_intents_->expire(now));
  synchronize_drains_locked();
  for (auto& drain : drains_) {
    if (!drain.occupied || drain.entered)
      continue;
    const auto& closure = restart_closures_[drain.closure_index];
    const bool closed = ingress_phase_.load(std::memory_order_acquire) != IngressPhase::kOpen;
    const bool ended =
        std::any_of(work_admission_.begin(), work_admission_.end(), [&](const auto& member) {
          return (member.source_ended || member.compute_calls_complete) &&
                 std::binary_search(
                     closure.domain.begin(), closure.domain.end(), member.operator_id);
        });
    if (closed || ended) {
      static_cast<void>(
          drain_intents_->finish(drain.transaction, LifecycleRestartIntentState::kCancelled));
      continue;
    }
    const bool busy =
        std::any_of(work_admission_.begin(), work_admission_.end(), [&](const auto& member) {
          return member.active &&
                 std::binary_search(
                     closure.domain.begin(), closure.domain.end(), member.operator_id);
        });
    if (busy || drain_binding_.drained == nullptr)
      continue;
    const auto drained =
        drain_binding_.drained(drain_binding_.state, closure.affected_vertices, drain.cut);
    if (!drained) {
      static_cast<void>(
          drain_intents_->finish(drain.transaction, LifecycleRestartIntentState::kCancelled));
      continue;
    }
    if (!*drained || !kernel_->preflight_promote_deferred(drain.transaction))
      continue;
    const auto entered = drain_intents_->try_enter(drain.transaction, drain_now_ns(), true);
    if (!entered || !*entered)
      continue;
    const auto promoted = kernel_->promote_deferred(drain.transaction);
    assert(promoted);  // The same mutex protects the successful preflight through promotion.
    static_cast<void>(promoted);
    drain.entered = true;
    pending_.store(true, std::memory_order_release);
    refresh_transaction_diagnostics(drain.transaction,
                                    RuntimeLifecycleRecoveryDisposition::kPending);
    if (wake_ != nullptr)
      wake_(wake_state_);
  }
  synchronize_drains_locked();
}

expected<LifecycleRestartAdmissionView, Error> LifecycleControlState::inspect_admission(
    LifecycleRestartReceipt receipt) const noexcept {
  const std::lock_guard lock(mutex_);
  const auto view = project_receipt_locked(receipt);
  if (!view)
    return make_unexpected(view.error());
  LifecycleRestartAdmissionView result{.receipt_view = *view};
  if (drain_intents_ != nullptr) {
    const auto intent = drain_intents_->inspect(receipt);
    if (intent)
      result.effective_deadline =
          std::chrono::steady_clock::time_point{std::chrono::nanoseconds{intent->deadline_ns}};
  }
  return result;
}

expected<void, Error> LifecycleControlState::validate_withdrawal_receipt_locked(
    LifecycleRestartReceipt receipt) const noexcept {
  if (receipt.target.plan_generation != plan_generation_ ||
      receipt.target.run_generation != run_generation_)
    return make_unexpected(Error{ErrorCode::kCrossSessionOperatorRef});
  if (drain_intents_->inspect(receipt))
    return {};
  // Kernel inspection checks every receipt field. A matching ID alone grants no identity or
  // withdrawal authority, and the existing inspect/await error contract remains unchanged.
  const bool ordinary = kernel_ != nullptr && kernel_->inspect(receipt).has_value();
  return make_unexpected(work_admission_error(
      ordinary ? ErrorCode::kInvalidArgument : ErrorCode::kNotFound,
      "LIFECYCLE_RESTART_WITHDRAWAL_REJECTED",
      receipt.target,
      "withdraw only an exact queued-drain receipt using its accepting authority",
      0U,
      "none",
      ordinary ? "ordinary_restart_receipt" : "unknown_receipt"));
}

expected<void, Error> LifecycleControlState::withdraw_compute(LifecycleRestartReceipt receipt,
                                                              OperatorRef requester) noexcept {
  const std::lock_guard lock(mutex_);
  if (drain_intents_ == nullptr)
    return make_unexpected(Error{ErrorCode::kNotSupported});
  auto identity = validate_withdrawal_receipt_locked(receipt);
  if (!identity)
    return make_unexpected(std::move(identity).error());
  const auto authority =
      restart_authority_locked(LifecycleRuntimeRequestOrigin::kComputeSelf, requester, nullptr);
  auto withdrawn = drain_intents_->withdraw(receipt, authority, drain_now_ns());
  if (!withdrawn)
    return make_unexpected(std::move(withdrawn).error());
  synchronize_drains_locked();
  return {};
}

expected<void, Error> LifecycleControlState::withdraw(
    LifecycleRestartReceipt receipt, LifecycleRestartAuthority authority) noexcept {
  const std::lock_guard lock(mutex_);
  if (drain_intents_ == nullptr)
    return make_unexpected(Error{ErrorCode::kNotSupported});
  auto identity = validate_withdrawal_receipt_locked(receipt);
  if (!identity)
    return make_unexpected(std::move(identity).error());
  auto withdrawn = drain_intents_->withdraw(receipt, authority, drain_now_ns());
  if (!withdrawn)
    return make_unexpected(std::move(withdrawn).error());
  synchronize_drains_locked();
  return {};
}

expected<LifecycleRestartReceipt, Error> LifecycleControlState::submit_admission(
    LifecycleRuntimeRequestOrigin origin, OperatorRef requester, OperatorRef target,
    LifecycleRestartAdmissionOptions options, const void* policy) noexcept {
  if (options.admission == LifecycleRestartAdmission::kRejectIfBusy) {
    if (options.drain_timeout != std::chrono::nanoseconds::zero())
      return make_unexpected(work_admission_error(ErrorCode::kInvalidArgument,
                                                  "LIFECYCLE_RESTART_ADMISSION_TIMEOUT",
                                                  target,
                                                  "REJECT_IF_BUSY requires zero drain_timeout"));
    return submit(origin, requester, target, options.restart, policy);
  }
  if (options.admission != LifecycleRestartAdmission::kDrainThenRestart ||
      options.drain_timeout.count() <= 0)
    return make_unexpected(work_admission_error(
        ErrorCode::kInvalidArgument,
        "LIFECYCLE_RESTART_ADMISSION_TIMEOUT",
        target,
        "select a valid admission policy; DRAIN_THEN_RESTART requires positive drain_timeout"));
  const std::lock_guard lock(mutex_);
  auto accepted = submit_drain_locked(
      origin, requester, target, options, static_cast<const NormalizedPolicy*>(policy));
  if (accepted && wake_ != nullptr)
    wake_(wake_state_);
  return accepted;
}
expected<LifecycleControlState::DrainRequest, Error>
LifecycleControlState::validate_drain_request_locked(
    LifecycleRuntimeRequestOrigin origin, OperatorRef requester, OperatorRef target,
    LifecycleRestartOptions options, const NormalizedPolicy* policy) const noexcept {
  if (!enabled_) {
    return make_unexpected(Error{ErrorCode::kLifecycleTransactionsDisabled});
  }
  const IngressPhase phase = ingress_phase_.load(std::memory_order_acquire);
  if (phase == IngressPhase::kStarting) {
    return make_unexpected(Error{ErrorCode::kLifecycleRunState});
  }
  if (phase != IngressPhase::kOpen) {
    return make_unexpected(Error{ErrorCode::kClosed});
  }
  if (!is_lifecycle_forward_stage(options.from_stage)) {
    return make_unexpected(Error{ErrorCode::kLifecycleInvalidRestartStage});
  }
  if (!target.run_bound() || target.plan_generation != plan_generation_) {
    return make_unexpected(Error{ErrorCode::kStaleOperatorRef});
  }
  if (origin != LifecycleRuntimeRequestOrigin::kExternal &&
      (!requester.run_bound() || requester.plan_generation != plan_generation_)) {
    return make_unexpected(Error{ErrorCode::kStaleOperatorRef});
  }
  if (target.run_generation != run_generation_ ||
      (requester.valid() && requester.run_generation != run_generation_)) {
    return make_unexpected(Error{ErrorCode::kCrossSessionOperatorRef});
  }
  const auto* target_plan = target_record(target.id);
  const auto* closure_plan = closure_record(target.id);
  if (target_plan == nullptr || closure_plan == nullptr ||
      target_plan->disposition != LifecycleRestartTargetDisposition::kAdmitted ||
      !origin_authorized(origin, requester, *target_plan, policy)) {
    return make_unexpected(Error{ErrorCode::kLifecycleRestartUnauthorized});
  }
  const std::uint8_t bit = stage_bit(options.from_stage);
  const std::size_t stage_index = static_cast<std::uint8_t>(options.from_stage);
  if ((target_plan->allowed_from_stage_mask & bit) == 0 ||
      (closure_plan->valid_requested_stage_mask & bit) == 0 || stage_index >= 6U ||
      (policy != nullptr &&
       std::find(policy->stages.begin(), policy->stages.end(), options.from_stage) ==
           policy->stages.end())) {
    return make_unexpected(Error{ErrorCode::kLifecycleRestartUnauthorized});
  }
  const auto& resolution = closure_plan->stage_resolutions[stage_index];
  if ((target_plan->allowed_from_stage_mask & stage_bit(resolution.effective_stage)) == 0 ||
      (policy != nullptr &&
       std::find(policy->stages.begin(), policy->stages.end(), resolution.effective_stage) ==
           policy->stages.end())) {
    return make_unexpected(Error{ErrorCode::kLifecycleRestartUnauthorized});
  }
  return DrainRequest{.target = target_plan, .closure = closure_plan};
}

expected<void, Error> LifecycleControlState::check_drain_work_locked(
    const RestartClosure& closure) const noexcept {
  for (const auto& member : work_admission_) {
    if ((member.source_ended || member.compute_calls_complete) &&
        std::binary_search(closure.domain.begin(), closure.domain.end(), member.operator_id))
      return make_unexpected(work_admission_error(
          ErrorCode::kLifecycleRunState,
          "LIFECYCLE_RESTART_WORK_ENDED",
          closure.target,
          "start a new run; EOS or completed compute budget cannot be reopened",
          member.operator_id));
  }
  for (const auto& work : accepted_) {
    if (work.processed || work.deferred)
      continue;
    const auto* other = closure_record(work.receipt.target.id);
    if (other != nullptr &&
        std::any_of(other->affected.begin(), other->affected.end(), [&](auto id) {
          return std::binary_search(closure.domain.begin(), closure.domain.end(), id);
        }))
      return make_unexpected(
          work_admission_error(ErrorCode::kLifecycleRunState,
                               "LIFECYCLE_RESTART_ACCEPTED_OVERLAP",
                               closure.target,
                               "wait for the overlapping accepted restart to finish",
                               work.receipt.target.id,
                               "conflicting_restart_target"));
  }
  return {};
}

expected<LifecycleControlState::DrainTransaction*, Error>
LifecycleControlState::select_drain_locked(const LifecycleRestartIntentKey& key) noexcept {
  auto drain = std::find_if(drains_.begin(), drains_.end(), [&](const auto& value) {
    return value.occupied && value.key.overlap_domain == key.overlap_domain;
  });
  const bool join = drain != drains_.end();
  if (join && (drain->entered || drain->key != key))
    return make_unexpected(work_admission_error(
        ErrorCode::kLifecycleRunState,
        "LIFECYCLE_RESTART_DRAIN_CONFLICT",
        key.target,
        "join only an identical pending drain or wait for the existing drain to finish"));
  if (!join)
    drain = std::find_if(
        drains_.begin(), drains_.end(), [](const auto& value) { return !value.occupied; });
  if (drain == drains_.end())
    return make_unexpected(work_admission_error(
        ErrorCode::kLifecycleRestartQueueFull,
        "LIFECYCLE_RESTART_DRAIN_CAPACITY",
        key.target,
        "wait for a pending drain receipt to retire or configure sufficient lifecycle capacity"));
  return &*drain;
}

const char* LifecycleControlState::RestartClosure::drain_failure_cause() const noexcept {
  switch (drain_failure) {
    case DrainFailure::kNone:
      return "none";
    case DrainFailure::kNoContinuation:
      return "no_affected_continuation";
    case DrainFailure::kMultipleRestartMembers:
      return "multiple_restart_members";
    case DrainFailure::kMissingSubscriber:
      return "missing_local_subscriber";
    case DrainFailure::kMissingSource:
      return "missing_source_operator";
    case DrainFailure::kInputfulUpstream:
      return "inputful_upstream_source";
    case DrainFailure::kMissingService:
      return "missing_local_channel_service";
    case DrainFailure::kNonDirectDelivery:
      return "channel_delivery_not_direct_retained";
    case DrainFailure::kNonBlockingQueue:
      return "channel_queue_not_blocking";
    case DrainFailure::kTensorFields:
      return "tensor_schema_channel";
    case DrainFailure::kNonterminalRecipient:
      return "recipient_has_outputs";
    case DrainFailure::kRecipientCount:
      return "output_recipient_count_not_one";
  }
  return "unavailable";
}

expected<void, Error> LifecycleControlState::check_drain_support_locked(
    const RestartClosure& closure, std::chrono::nanoseconds timeout,
    std::int64_t now) const noexcept {
  if (now < 0 || timeout.count() > std::numeric_limits<std::int64_t>::max() - now)
    return make_unexpected(work_admission_error(
        ErrorCode::kInvalidArgument,
        "LIFECYCLE_RESTART_ADMISSION_TIMEOUT",
        closure.target,
        "use a positive timeout representable with the current monotonic clock"));
  if (closure.drain_tensor_pool)
    return make_unexpected(work_admission_error(
        ErrorCode::kNotSupported,
        "RUNTIME_QUEUED_RESTART_TENSOR_POOL_UNSUPPORTED",
        closure.target,
        "use REJECT_IF_BUSY; queued drain does not support this tensor pool route"));
  const char* cause = nullptr;
  if (drain_intents_ == nullptr)
    cause = "drain_storage_unavailable";
  else if (closure.drain_failure != RestartClosure::DrainFailure::kNone)
    cause = closure.drain_failure_cause();
  else if (drain_binding_.cut == nullptr || drain_binding_.drained == nullptr ||
           drain_binding_.release == nullptr)
    cause = "drain_resource_binding_unavailable";
  if (cause != nullptr)
    return make_unexpected(
        work_admission_error(ErrorCode::kNotSupported,
                             "LIFECYCLE_RESTART_DRAIN_UNSUPPORTED",
                             closure.target,
                             "use REJECT_IF_BUSY or a finite compiler-supported drain route",
                             0U,
                             "none",
                             cause));
  return {};
}

expected<LifecycleRestartReceipt, Error> LifecycleControlState::submit_drain_locked(
    LifecycleRuntimeRequestOrigin origin, OperatorRef requester, OperatorRef target,
    LifecycleRestartAdmissionOptions admission_options, const NormalizedPolicy* policy) noexcept {
  const auto options = admission_options.restart;
  auto request = validate_drain_request_locked(origin, requester, target, options, policy);
  if (!request) {
    return make_unexpected(std::move(request.error()));
  }
  const auto* target_plan = request->target;
  const auto* closure_plan = request->closure;
  const auto& resolution =
      closure_plan->stage_resolutions[static_cast<std::uint8_t>(options.from_stage)];
  const std::size_t closure_index =
      static_cast<std::size_t>(closure_plan - restart_closures_.data());
  if (closure_index >= restart_closures_.size()) {
    return make_unexpected(Error{ErrorCode::kFailure});
  }

  const auto now = drain_now_ns();
  auto support = check_drain_support_locked(*closure_plan, admission_options.drain_timeout, now);
  if (!support) {
    return make_unexpected(std::move(support.error()));
  }
  static_cast<void>(drain_intents_->expire(now));
  synchronize_drains_locked();
  auto available_work = check_drain_work_locked(*closure_plan);
  if (!available_work) {
    return make_unexpected(std::move(available_work.error()));
  }
  const auto* epoch = target_epoch(target.id);
  if (epoch == nullptr)
    return make_unexpected(Error{ErrorCode::kStaleOperatorRef});
  // Execution compatibility is lifecycle-stable, not a request-time Parameters snapshot.
  // NextCompute updates may publish while draining; lifecycle entry pins current Parameters.
  const LifecycleRestartIntentKey key{.target = target,
                                      .target_epoch = epoch->current,
                                      .requested_stage = options.from_stage,
                                      .effective_stage = resolution.effective_stage,
                                      .overlap_domain = closure_plan->overlap_domain,
                                      .scope_identity = closure_index + 1U,
                                      .configuration_identity = epoch->current,
                                      .drain_timeout = admission_options.drain_timeout};
  auto selected_drain = select_drain_locked(key);
  if (!selected_drain) {
    return make_unexpected(std::move(selected_drain.error()));
  }
  auto* const drain = *selected_drain;
  const bool join = drain->occupied;
  const auto kernel_origin = origin == LifecycleRuntimeRequestOrigin::kExternal
                                 ? LifecycleTransactionRequestOrigin::kExternalControl
                             : origin == LifecycleRuntimeRequestOrigin::kComputeSelf
                                 ? LifecycleTransactionRequestOrigin::kComputeSelf
                                 : LifecycleTransactionRequestOrigin::kComputeCrossTarget;
  const auto gate = origin == LifecycleRuntimeRequestOrigin::kExternal
                        ? LifecycleTransactionGate::kControlSafePoint
                        : LifecycleTransactionGate::kActivationRetired;
  const auto native = kernel_->reserve_deferred(
      {
          .origin = kernel_origin,
          .target = target,
          .requested_stage = options.from_stage,
          .effective_stage = resolution.effective_stage,
          .compatibility = shared_compatibility_key(target_plan->effective_profile),
          .closure = closure_plan->closure,
          .target_state = origin == LifecycleRuntimeRequestOrigin::kExternal
                              ? LifecycleTransactionTargetState::kIdle
                              : LifecycleTransactionTargetState::kRunning,
          .structural_event_delta = resolution.required_structural_event_records,
      },
      join ? drain->transaction : 0U);
  if (!native)
    return make_unexpected(map_error(native.error()));
  auto reservation = drain_intents_->reserve(key,
                                             restart_authority_locked(origin, requester, policy),
                                             native->receipt,
                                             native->transaction_id,
                                             now);
  if (!reservation) {
    static_cast<void>(kernel_->abort_deferred(*native));
    return make_unexpected(std::move(reservation.error()));
  }
  const auto unwind = [&] {
    static_cast<void>(drain_intents_->abort(*reservation));
    static_cast<void>(kernel_->abort_deferred(*native));
  };
  if (!kernel_->preflight_commit_deferred(*native)) {
    unwind();
    return make_unexpected(Error{ErrorCode::kLifecycleRunState});
  }
  if (!join) {
    auto cut =
        drain_binding_.cut(drain_binding_.state, closure_plan->affected_vertices, native->fence_id);
    if (!cut) {
      unwind();
      return make_unexpected(std::move(cut.error()));
    }
  }
  // No receipt escapes until both bounded registries are committed under this mutex.
  auto accepted = drain_intents_->commit_after_cut(*reservation, native->fence_id, drain_now_ns());
  if (!accepted) {
    if (!join)
      drain_binding_.release(
          drain_binding_.state, closure_plan->affected_vertices, native->fence_id);
    unwind();
    return make_unexpected(std::move(accepted.error()));
  }
  const auto committed = kernel_->commit_deferred(*native);
  assert(committed);
  static_cast<void>(committed);
  if (!join)
    *drain = {.key = key,
              .transaction = native->transaction_id,
              .cut = native->fence_id,
              .closure_index = closure_index,
              .occupied = true};
  accepted_.push_back({.receipt = native->receipt,
                       .transaction = native->transaction_id,
                       .gate = gate,
                       .deferred = true});
  const auto view = kernel_->inspect(native->receipt);
  assert(view);
  append_diagnostic_record(origin, requester, options, *view);
  synchronize_drains_locked();
  return native->receipt;
}

LifecycleRestartReceiptView LifecycleControlState::public_receipt_view(
    const LifecycleTransactionReceiptView& view) const noexcept {
  LifecycleRestartReceiptView result = base_public_view(view);
  if (result.related_transaction_id != 0U) {
    return result;
  }
  const auto accepted =
      std::find_if(accepted_.begin(), accepted_.end(), [&](const AcceptedWork& candidate) {
        return candidate.receipt.receipt_id == view.receipt.receipt_id;
      });
  if (accepted != accepted_.end()) {
    result.related_transaction_id = accepted->related_transaction;
  }
  return result;
}

Error LifecycleControlState::map_error(const LifecycleTransactionKernelError& error) noexcept {
  switch (error.code) {
    case LifecycleTransactionKernelErrorCode::kInvalidRestartStage:
      return Error{ErrorCode::kLifecycleInvalidRestartStage};
    case LifecycleTransactionKernelErrorCode::kCapacityExceeded:
    case LifecycleTransactionKernelErrorCode::kSuccessorUnavailable:
    case LifecycleTransactionKernelErrorCode::kIdentityExhausted:
      return Error{ErrorCode::kLifecycleRestartQueueFull};
    case LifecycleTransactionKernelErrorCode::kIngressClosed:
      return Error{ErrorCode::kClosed};
    case LifecycleTransactionKernelErrorCode::kTargetStateRejected:
      return Error{ErrorCode::kLifecycleRunState};
    case LifecycleTransactionKernelErrorCode::kUnknownReceipt:
      return Error{ErrorCode::kCrossSessionOperatorRef};
    case LifecycleTransactionKernelErrorCode::kGateUnsatisfied:
      return Error{ErrorCode::kLifecycleQuiesceFailed};
    case LifecycleTransactionKernelErrorCode::kInvalidRequest:
    case LifecycleTransactionKernelErrorCode::kUnknownTransaction:
    case LifecycleTransactionKernelErrorCode::kInvalidTransition:
      return Error{ErrorCode::kFailure};
  }
  return Error{ErrorCode::kFailure};
}

expected<LifecycleRestartReceiptView, Error> LifecycleControlState::project_receipt_locked(
    LifecycleRestartReceipt receipt) const noexcept {
  if (!enabled_ || kernel_ == nullptr) {
    return make_unexpected(Error{ErrorCode::kLifecycleTransactionsDisabled});
  }
  if (receipt.target.plan_generation != plan_generation_ ||
      receipt.target.run_generation != run_generation_) {
    return make_unexpected(Error{ErrorCode::kCrossSessionOperatorRef});
  }
  auto view = kernel_->inspect(receipt);
  if (!view) {
    return make_unexpected(map_error(view.error()));
  }
  return public_receipt_view(view.value());
}

expected<LifecycleRestartReceiptView, Error> LifecycleControlState::inspect(
    LifecycleRestartReceipt receipt) const noexcept {
  const std::lock_guard lock(mutex_);
  return project_receipt_locked(receipt);
}

expected<LifecycleRestartReceiptView, Error> LifecycleControlState::await(
    LifecycleRestartReceipt receipt, std::chrono::nanoseconds timeout) const {
  if (timeout.count() < 0) {
    return make_unexpected(Error{ErrorCode::kInvalidArgument});
  }
  std::unique_lock lock(mutex_);
  auto initial = project_receipt_locked(receipt);
  if (!initial || terminal_state(initial->state)) {
    return initial;
  }
  const auto terminal = [&] {
    auto view = kernel_->inspect(receipt);
    return !view || terminal_state(view->state);
  };
  if (!changed_.wait_for(lock, timeout, terminal)) {
    return make_unexpected(Error{ErrorCode::kTimeout});
  }
  return project_receipt_locked(receipt);
}

bool LifecycleControlState::open_ingress() noexcept {
  if (!enabled_) {
    return true;
  }
  IngressPhase expected = IngressPhase::kStarting;
  if (ingress_phase_.compare_exchange_strong(
          expected, IngressPhase::kOpen, std::memory_order_release, std::memory_order_acquire)) {
    changed_.notify_all();
    return true;
  }
  return expected == IngressPhase::kOpen;
}

void LifecycleControlState::bind_wake(void* state, void (*wake)(void*) noexcept) noexcept {
  const std::lock_guard lock(mutex_);
  wake_state_ = state;
  wake_ = wake;
}

void LifecycleControlState::request_stop_ingress() noexcept {
  IngressPhase phase = ingress_phase_.load(std::memory_order_acquire);
  while ((phase == IngressPhase::kStarting || phase == IngressPhase::kOpen) &&
         !ingress_phase_.compare_exchange_weak(phase,
                                               IngressPhase::kStopRequested,
                                               std::memory_order_release,
                                               std::memory_order_acquire)) {
  }
  changed_.notify_all();
}

// The control-safe-point state machine must keep kernel transitions, external execution, and
// terminal receipt publication adjacent to preserve exact rollback ordering.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
bool LifecycleControlState::process_pending(LifecycleRestartExecutor executor, void* executor_state,
                                            const std::atomic_bool& stop_requested) noexcept {
  for (;;) {
    OperatorRef target;
    LifecycleStage effective_stage{LifecycleStage::kConfigure};
    LifecycleTransactionId transaction{};
    std::span<const OperatorInstanceId> transaction_members;
    {
      const std::lock_guard lock(mutex_);
      if (!enabled_ || ingress_phase_.load(std::memory_order_acquire) != IngressPhase::kOpen ||
          stop_requested.load(std::memory_order_acquire)) {
        return true;
      }
      auto work = std::find_if(accepted_.begin(), accepted_.end(), [&](const auto& item) {
        if (item.processed || item.transaction == 0U)
          return false;
        if (!item.deferred)
          return true;
        auto view = kernel_->inspect(item.receipt);
        return view && view->state == LifecycleTransactionState::kQueued;
      });
      if (work == accepted_.end()) {
        pending_.store(false, std::memory_order_release);
        return true;
      }
      transaction = work->transaction;
      target = work->receipt.target;
      auto effective = kernel_->effective_stage(transaction);
      if (!effective) {
        return false;
      }
      effective_stage = effective.value();
      transaction_parameter_candidates_.clear();
      for (const auto& candidate : accepted_) {
        if (candidate.processed || candidate.transaction != transaction ||
            candidate.parameter_generation == 0U) {
          continue;
        }
        auto candidate_view = kernel_->inspect(candidate.receipt);
        if (!candidate_view || terminal_state(candidate_view->state)) {
          continue;
        }
        const auto duplicate =
            std::find_if(transaction_parameter_candidates_.begin(),
                         transaction_parameter_candidates_.end(),
                         [&](const LifecycleRestartParameterCandidate& retained) {
                           return retained.owner.id == candidate.receipt.target.id;
                         });
        if (duplicate == transaction_parameter_candidates_.end()) {
          assert(transaction_parameter_candidates_.size() <
                 transaction_parameter_candidates_.capacity());
          transaction_parameter_candidates_.push_back({
              .owner = candidate.receipt.target,
              .generation = candidate.parameter_generation,
          });
        } else {
          duplicate->generation = candidate.parameter_generation;
        }
      }
      prepare_transaction_diagnostics(transaction);
      for (auto& candidate : accepted_) {
        if (!candidate.processed && candidate.transaction == transaction) {
          auto acknowledged =
              kernel_->acknowledge_gate(transaction, candidate.receipt.target.id, candidate.gate);
          if (!acknowledged && acknowledged.error().code !=
                                   LifecycleTransactionKernelErrorCode::kInvalidTransition) {
            return false;
          }
        }
      }
      // Inspect the provisional union while holding the control mutex, which
      // serializes every coalescing mutation. Retain the span for execution
      // only after quiescing/restarting closes the coalescing window below.
      auto members = kernel_->transaction_members(transaction);
      if (!members || !valid_transaction_members(*members, target.id)) {
        return false;
      }
      if (!kernel_->begin_quiescing(transaction) || !kernel_->begin_restarting(transaction)) {
        return false;
      }
      transaction_members = *members;
      refresh_transaction_diagnostics(transaction, RuntimeLifecycleRecoveryDisposition::kPending);
      changed_.notify_all();
    }

    const LifecycleRestartExecutionOutcome restarted =
        executor == nullptr
            ? LifecycleRestartExecutionOutcome{}
            : executor(executor_state,
                       LifecycleRestartExecutionRequest{
                           .transaction = transaction,
                           .target = target,
                           .stage = effective_stage,
                           .members = transaction_members,
                           .parameter_candidates = transaction_parameter_candidates_,
                       });

    {
      const std::lock_guard lock(mutex_);
      expected<void, LifecycleTransactionKernelError> completed;
      switch (restarted.disposition) {
        case LifecycleRestartExecutionDisposition::kPublished:
          completed = kernel_->publish(transaction);
          break;
        case LifecycleRestartExecutionDisposition::kRolledBack:
          completed = kernel_->rollback(transaction, true);
          break;
        case LifecycleRestartExecutionDisposition::kFailedStopped:
          completed = kernel_->rollback(transaction, false);
          break;
      }
      if (!completed) {
        return false;
      }
      const RuntimeLifecycleRecoveryDisposition recovery = [&] {
        switch (restarted.disposition) {
          case LifecycleRestartExecutionDisposition::kPublished:
            return RuntimeLifecycleRecoveryDisposition::kPublished;
          case LifecycleRestartExecutionDisposition::kRolledBack:
            return RuntimeLifecycleRecoveryDisposition::kRestoredOldEpoch;
          case LifecycleRestartExecutionDisposition::kFailedStopped:
            return RuntimeLifecycleRecoveryDisposition::kFailedStopped;
        }
        return RuntimeLifecycleRecoveryDisposition::kFailedStopped;
      }();
      refresh_transaction_diagnostics(transaction, recovery, &restarted);
      if (restarted.disposition == LifecycleRestartExecutionDisposition::kPublished) {
        // Ordinary restart retains its existing ComputeCalls reset semantics. Only explicit
        // continuation source EOS is irreversible across lifecycle generations.
        const auto* closure = closure_record(target.id);
        if (closure != nullptr) {
          for (auto& member : work_admission_) {
            if (std::binary_search(
                    closure->affected.begin(), closure->affected.end(), member.operator_id))
              member.compute_calls_complete = false;
          }
        }
      }
      for (auto& candidate : accepted_) {
        if (candidate.transaction == transaction) {
          candidate.processed = true;
        }
      }
      if (drain_intents_ != nullptr) {
        const auto drain = std::find_if(drains_.begin(), drains_.end(), [&](const auto& item) {
          return item.occupied && item.transaction == transaction;
        });
        if (drain != drains_.end()) {
          static_cast<void>(drain_intents_->finish(
              transaction,
              restarted.disposition == LifecycleRestartExecutionDisposition::kPublished
                  ? LifecycleRestartIntentState::kSucceeded
                  : LifecycleRestartIntentState::kFailed));
          synchronize_drains_locked();
        }
      }
      changed_.notify_all();
      if (restarted.disposition == LifecycleRestartExecutionDisposition::kFailedStopped) {
        return false;
      }
    }
  }
}

void LifecycleControlState::finalize_close() noexcept {
  request_stop_ingress();
  if (finalization_started_.test_and_set(std::memory_order_acq_rel)) {
    return;
  }

  std::shared_ptr<RuntimeStructuralDiagnosticSink> sink;
  {
    const std::lock_guard lock(mutex_);
    // Acquiring the mutex waits for any accepted submitter to finish using the borrowed wake.
    // Clearing it here leaves retained lifecycle handles with a closed, self-contained tombstone.
    wake_ = nullptr;
    wake_state_ = nullptr;
    if (kernel_ != nullptr) {
      kernel_->request_stop();
      for (auto& record : diagnostic_records_) {
        auto view = kernel_->inspect(record.receipt);
        if (view) {
          refresh_receipt_diagnostic(view.value());
          if (view->state == LifecycleTransactionState::kCanceled) {
            record.recovery = RuntimeLifecycleRecoveryDisposition::kCanceled;
            record.effective_epoch = record.previous_epoch;
          }
        }
      }
      static_cast<void>(kernel_->complete_stop_cleanup());
    }
    for (auto& accepted : accepted_) {
      accepted.processed = true;
    }
    changed_.notify_all();
    sink = std::move(diagnostic_sink_);
  }
  publish_diagnostic_records(sink, diagnostic_records_);
  ingress_phase_.store(IngressPhase::kClosed, std::memory_order_release);
  changed_.notify_all();
}

}  // namespace detail

expected<LifecycleControlHandle, Error> detail::LifecycleControlAccess::make_handle(
    std::shared_ptr<detail::LifecycleControlState> state,
    std::shared_ptr<const void> policy) noexcept {
  auto* const handle_state =
      new (std::nothrow) detail::LifecycleControlHandleState{std::move(state), std::move(policy)};
  if (handle_state == nullptr) {
    return make_unexpected(Error{ErrorCode::kResourceExhausted});
  }
  // Ownership transfers immediately to the intrusive public handle. The analyzer cannot follow
  // the private release path through the move-only expected return.
  LifecycleControlHandle handle{handle_state};  // NOLINT(clang-analyzer-cplusplus.NewDeleteLeaks)
  return expected<LifecycleControlHandle, Error>{std::move(handle)};
}

LifecycleControlHandle::LifecycleControlHandle(detail::LifecycleControlHandleState* state) noexcept
    : state_(state) {}

LifecycleControlHandle::LifecycleControlHandle(const LifecycleControlHandle& other) noexcept
    : state_(other.state_) {
  if (state_ != nullptr) {
    state_->retain();
  }
}

LifecycleControlHandle::LifecycleControlHandle(LifecycleControlHandle&& other) noexcept
    : state_(std::exchange(other.state_, nullptr)) {}

LifecycleControlHandle::~LifecycleControlHandle() noexcept {
  if (state_ != nullptr) {
    state_->release();
  }
}

LifecycleControlHandle& LifecycleControlHandle::operator=(
    const LifecycleControlHandle& other) noexcept {
  if (this == &other) {
    return *this;
  }
  if (other.state_ != nullptr) {
    other.state_->retain();
  }
  if (state_ != nullptr) {
    state_->release();
  }
  state_ = other.state_;
  return *this;
}

LifecycleControlHandle& LifecycleControlHandle::operator=(LifecycleControlHandle&& other) noexcept {
  if (this == &other) {
    return *this;
  }
  if (state_ != nullptr) {
    state_->release();
  }
  state_ = std::exchange(other.state_, nullptr);
  return *this;
}

expected<LifecycleControlHandle, Error> LifecycleControlHandle::restrict(
    const LifecycleAccessPolicy& policy) const noexcept {
  if (state_ == nullptr || state_->control_ == nullptr || state_->policy_ == nullptr) {
    return make_unexpected(Error{ErrorCode::kClosed});
  }
  const std::lock_guard lock(state_->control_->mutex_);
  const auto phase = state_->control_->ingress_phase_.load(std::memory_order_acquire);
  if (phase == detail::LifecycleControlState::IngressPhase::kStopRequested ||
      phase == detail::LifecycleControlState::IngressPhase::kClosed) {
    return make_unexpected(Error{ErrorCode::kClosed});
  }
  const auto* parent =
      static_cast<const detail::LifecycleControlState::NormalizedPolicy*>(state_->policy_.get());
  auto normalized = state_->control_->normalize_policy(policy, parent);
  if (!normalized) {
    return make_unexpected(std::move(normalized.error()));
  }
  return detail::LifecycleControlAccess::make_handle(state_->control_,
                                                     std::move(normalized).value());
}

expected<LifecycleRestartReceipt, Error> LifecycleControlHandle::request_restart(
    OperatorRef target, LifecycleRestartOptions options) const noexcept {
  if (detail::runtime_callback_context_restricted()) {
    return make_unexpected(Error{ErrorCode::kLifecycleInvalidCallingContext});
  }
  if (state_ == nullptr || state_->control_ == nullptr || state_->policy_ == nullptr) {
    return make_unexpected(Error{ErrorCode::kClosed});
  }
  return state_->control_->submit(
      detail::LifecycleRuntimeRequestOrigin::kExternal, {}, target, options, state_->policy_.get());
}

expected<LifecycleRestartReceiptView, Error> LifecycleControlHandle::inspect(
    LifecycleRestartReceipt receipt) const noexcept {
  return state_ != nullptr && state_->control_ != nullptr
             ? state_->control_->inspect(receipt)
             : expected<LifecycleRestartReceiptView, Error>{
                   make_unexpected(Error{ErrorCode::kClosed})};
}

expected<LifecycleRestartReceiptView, Error> LifecycleControlHandle::await(
    LifecycleRestartReceipt receipt, std::chrono::nanoseconds timeout) const {
  if (detail::runtime_callback_context_restricted()) {
    return make_unexpected(Error{ErrorCode::kLifecycleInvalidCallingContext});
  }
  return state_ != nullptr && state_->control_ != nullptr
             ? state_->control_->await(receipt, timeout)
             : expected<LifecycleRestartReceiptView, Error>{
                   make_unexpected(Error{ErrorCode::kClosed})};
}

expected<LifecycleRestartReceipt, Error> LifecycleControlHandle::request_restart_with_admission(
    OperatorRef target, LifecycleRestartAdmissionOptions options) const noexcept {
  if (detail::runtime_callback_context_restricted())
    return make_unexpected(Error{ErrorCode::kLifecycleInvalidCallingContext});
  if (state_ == nullptr || state_->control_ == nullptr || state_->policy_ == nullptr)
    return make_unexpected(Error{ErrorCode::kClosed});
  return state_->control_->submit_admission(
      detail::LifecycleRuntimeRequestOrigin::kExternal, {}, target, options, state_->policy_.get());
}

expected<LifecycleRestartAdmissionView, Error> LifecycleControlHandle::inspect_restart(
    LifecycleRestartReceipt receipt) const noexcept {
  if (state_ == nullptr || state_->control_ == nullptr)
    return make_unexpected(Error{ErrorCode::kClosed});
  return state_->control_->inspect_admission(receipt);
}

expected<void, Error> LifecycleControlHandle::withdraw_restart(
    LifecycleRestartReceipt receipt) const noexcept {
  if (detail::runtime_callback_context_restricted())
    return make_unexpected(Error{ErrorCode::kLifecycleInvalidCallingContext});
  if (state_ == nullptr || state_->control_ == nullptr || state_->policy_ == nullptr)
    return make_unexpected(Error{ErrorCode::kClosed});
  const auto* policy =
      static_cast<const detail::LifecycleControlState::NormalizedPolicy*>(state_->policy_.get());
  return state_->control_->withdraw(receipt,
                                    {.kind = detail::LifecycleRestartAuthorityKind::kExternal,
                                     .external_domain = policy->authority});
}

}  // namespace holoscan
