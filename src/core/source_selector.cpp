/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <memory>

#include "source_selector_internal.hpp"

#include <holoscan/authoring/registry.hpp>
#include <holoscan/core/parameter_schema.hpp>

#include <algorithm>
#include <array>
#include <cstdio>
#include <mutex>
#include <new>
#include <string>
#include <utility>

#include "../compiler/execution_plan_state.hpp"
#include "condition_internal.hpp"
#include "graph_state.hpp"
#include "temporal_contract_internal.hpp"

namespace holoscan::detail {
namespace {
// Cold error context is bounded independently of authored name lengths. Preserve complete UTF-8.
std::string_view diagnostic_name(std::string_view value) noexcept {
  auto size = std::min(value.size(), std::size_t{96U});
  while (size < value.size() && size != 0U &&
         (static_cast<unsigned char>(value[size]) & 0xc0U) == 0x80U)
    --size;
  return value.empty() ? std::string_view{""} : value.substr(0U, size);
}
Error selection_error(Error error, std::string_view owner_value, const char* label,
                      std::string_view identity_value, std::string_view required_value,
                      std::string_view provided_value, const char* remedy) noexcept {
  const auto owner = diagnostic_name(owner_value);
  const auto identity = diagnostic_name(identity_value);
  const auto required = diagnostic_name(required_value);
  const auto provided = diagnostic_name(provided_value);
  std::array<char, 1024> text{};
  std::snprintf(text.data(),
                text.size(),
                "%s operator=%.*s %s=%.*s required=%.*s provided=%.*s remedy=%s",
                error.message.c_str(),
                static_cast<int>(owner.size()),
                owner.data(),
                label,
                static_cast<int>(identity.size()),
                identity.data(),
                static_cast<int>(required.size()),
                required.data(),
                static_cast<int>(provided.size()),
                provided.data(),
                remedy);
  try {
    error.message.assign(text.data());
  } catch (const std::bad_alloc&) {
    return error;
  }
  return error;
}
const char* source_kind_name(ReadinessSourceKind kind) noexcept {
  switch (kind) {
    case ReadinessSourceKind::kReadable:
      return "Readable";
    case ReadinessSourceKind::kNotification:
      return "Notification";
    case ReadinessSourceKind::kDoorbell:
      return "Doorbell";
    case ReadinessSourceKind::kSpin:
      return "Spin";
    case ReadinessSourceKind::kCondition:
      return "Condition";
  }
  return "invalid";
}
// Bound only the added identity context; preserve the original normalization cause verbatim.
void append_condition_identity(std::string& message, std::string_view identity) {
  constexpr std::size_t kMaximumIdentityBytes = 96U;
  auto size = std::min(identity.size(), kMaximumIdentityBytes);
  while (size != 0U && !valid_utf8(identity.substr(0U, size)))
    --size;
  message.append(identity.substr(0U, size));
  if (size != identity.size())
    message.append("...");
}
Error condition_selection_error(Error error, std::string_view owner,
                                std::string_view condition) noexcept {
  try {
    auto context = error.message;
    context.append(" operator=");
    append_condition_identity(context, owner);
    context.append(" condition=");
    append_condition_identity(context, condition);
    error.message.swap(context);
  } catch (const std::bad_alloc&) {
    return error;
  }
  return error;
}
}  // namespace

std::shared_ptr<const SourceSelection> SourceSelectionHandleAccess::select(
    const authoring::OpaqueOperatorRef& op, std::string_view name, ReadinessSourceKind kind) {
  return make_source_selection(
      op.state_.lock(), op.index_, op.operator_type_token_, op.handle_identity_.get(), name, kind);
}

std::shared_ptr<const SourceSelection> make_source_selection(
    const std::shared_ptr<GraphState>& graph, std::size_t index, const void* operator_type,
    const void* registration, std::string_view name, ReadinessSourceKind kind) {
  if (!graph) {
    throw RuntimeError{Error{ErrorCode::kInvalidArgument, "BINDING_OPERATOR_HANDLE_INVALID"}};
  }
  const std::lock_guard lock(graph->mutex_);
  if (!graph_operator_valid(graph, index, operator_type, registration)) {
    throw RuntimeError{Error{ErrorCode::kInvalidArgument, "BINDING_OPERATOR_HANDLE_INVALID"}};
  }
  const auto& op = graph->operators_[index];
  if (kind == ReadinessSourceKind::kCondition) {
    auto normalized = TemporalContractAccess::normalize(op.prototype->contract(), 0U);
    if (!normalized) {
      throw RuntimeError{condition_selection_error(std::move(normalized.error()), op.name, name)};
    }
    if (normalized->trigger.kind != TemporalTriggerKind::kCondition ||
        normalized->trigger.condition.name() != name) {
      throw RuntimeError{selection_error(Error{ErrorCode::kNotFound, "CONDITION_NOT_FOUND"},
                                         op.name,
                                         "condition",
                                         name,
                                         "authored Condition trigger",
                                         "name absent",
                                         "select the Condition named by this Operator contract")};
    }
    const auto facts =
        condition_record(normalized->trigger.condition, normalized->trigger.condition_firing);
    return std::make_shared<const SourceSelection>(
        SourceSelection{.registration = op.handle_identity,
                        .operator_name = op.name,
                        .name = std::string{name},
                        .kind = kind,
                        .binding = {.family = ReadinessBindingFamily::kCondition,
                                    .supply = facts.external_flag ? BindingSupply::kExternalRequired
                                                                  : BindingSupply::kOperator},
                        .condition = facts});
  }
  const auto source = std::ranges::find_if(graph->readiness_sources_, [&](const auto& candidate) {
    return candidate.owner == op.vertex && candidate.name == name;
  });
  if (source == graph->readiness_sources_.end()) {
    throw RuntimeError{selection_error(Error{ErrorCode::kNotFound, "BINDING_SOURCE_NOT_FOUND"},
                                       op.name,
                                       "source",
                                       name,
                                       "declared source",
                                       "name absent",
                                       "select a declared source on this Operator")};
  }
  if (source->kind != kind) {
    throw RuntimeError{
        selection_error(Error{ErrorCode::kIncompatible, "BINDING_SOURCE_KIND_MISMATCH"},
                        op.name,
                        "source",
                        name,
                        source_kind_name(source->kind),
                        source_kind_name(kind),
                        "select the source using its declared kind")};
  }
  return std::make_shared<const SourceSelection>(SourceSelection{.registration = op.handle_identity,
                                                                 .operator_name = op.name,
                                                                 .name = std::string{name},
                                                                 .kind = kind,
                                                                 .binding = source->binding});
}

expected<SourceId, Error> resolve_source_selection(
    const ExecutionPlan& plan, const std::shared_ptr<const SourceSelection>& selection) {
  const auto* state = ExecutionPlanAccess::state(plan);
  if (state == nullptr || !plan.ok()) {
    return make_unexpected(Error{ErrorCode::kInvalidArgument, "BINDING_SELECTION_INVALID"});
  }
  return resolve_source_selection(*state, selection);
}

expected<SourceId, Error> resolve_source_selection(
    const ExecutionPlanState& plan, const std::shared_ptr<const SourceSelection>& selection) {
  auto declaration = resolve_source_declaration(plan, selection);
  if (!declaration)
    return make_unexpected(std::move(declaration.error()));
  if (!declaration->active) {
    return make_unexpected(
        selection_error(Error{ErrorCode::kInvalidArgument, "BINDING_SOURCE_UNUSED"},
                        selection->operator_name,
                        selection->kind == ReadinessSourceKind::kCondition ? "condition" : "source",
                        selection->name,
                        "source used by an admitted trigger",
                        "inactive source",
                        "bind only sources used by an admitted trigger"));
  }
  return declaration->source;
}

expected<ResolvedSourceDeclaration, Error> resolve_source_declaration(
    const ExecutionPlanState& plan, const std::shared_ptr<const SourceSelection>& selection,
    VertexId* failure_owner) {
  if (failure_owner != nullptr)
    *failure_owner = {};
  if (!selection || !selection->registration) {
    return make_unexpected(Error{ErrorCode::kInvalidArgument, "BINDING_SELECTION_INVALID"});
  }
  const auto& factories = plan.executable_factories.operators;
  const auto owner = std::ranges::find(
      factories, selection->registration, &ExecutableOperatorFactoryRecord::authoring_registration);
  if (owner == factories.end()) {
    return make_unexpected(
        selection_error(Error{ErrorCode::kIncompatible, "BINDING_FOREIGN_OPERATOR"},
                        selection->operator_name,
                        selection->kind == ReadinessSourceKind::kCondition ? "condition" : "source",
                        selection->name,
                        "registration from this Plan",
                        "foreign registration",
                        "select the source from the graph used to compile this Plan"));
  }
  if (failure_owner != nullptr)
    *failure_owner = owner->vertex;
  const auto& rows = plan.readiness;
  const auto source = std::ranges::find_if(rows, [&](const auto& candidate) {
    return candidate.owner == owner->vertex && candidate.name == selection->name;
  });
  if (source == rows.end() || source->kind != selection->kind ||
      source->binding != selection->binding || source->condition != selection->condition) {
    return make_unexpected(
        selection_error(Error{ErrorCode::kIncompatible, "BINDING_SOURCE_CHANGED"},
                        selection->operator_name,
                        selection->kind == ReadinessSourceKind::kCondition ? "condition" : "source",
                        selection->name,
                        "current Plan declaration",
                        "changed selection",
                        "reselect the source after authoring changes"));
  }
  return ResolvedSourceDeclaration{source->source_id, source->referenced && source->materialized};
}

}  // namespace holoscan::detail
