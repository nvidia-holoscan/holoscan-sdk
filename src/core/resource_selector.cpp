/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <utility>
#include "resource_selector_internal.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <memory>
#include <mutex>
#include <new>
#include <string>

#include <holoscan/authoring/registry.hpp>
#include "../compiler/execution_plan_state.hpp"
#include "graph_state.hpp"
#include "run_bindings_internal.hpp"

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
}  // namespace

std::shared_ptr<const ResourceSelection> ResourceSelectionHandleAccess::select(
    const authoring::OpaqueOperatorRef& op, std::string_view name, std::string_view type,
    const std::type_info& native_type) {
  return make_resource_selection(op.state_.lock(),
                                 op.index_,
                                 op.operator_type_token_,
                                 op.handle_identity_.get(),
                                 name,
                                 type,
                                 native_type);
}
std::shared_ptr<const ResourceSelection> make_resource_selection(
    const std::shared_ptr<GraphState>& graph, std::size_t index, const void* operator_type,
    const void* registration, std::string_view name, std::string_view type,
    const std::type_info& native_type) {
  if (!graph)
    throw RuntimeError{Error{ErrorCode::kInvalidArgument, "RESOURCE_HANDLE_INVALID"}};
  const std::lock_guard lock(graph->mutex_);
  if (!graph_operator_valid(graph, index, operator_type, registration)) {
    throw RuntimeError{Error{ErrorCode::kInvalidArgument, "RESOURCE_HANDLE_INVALID"}};
  }
  const auto& op = graph->operators_[index];
  const auto descriptor = std::ranges::find_if(
      op.resource_bindings, [&](const auto& item) { return item->facts.name == name; });
  if (descriptor == op.resource_bindings.end()) {
    throw RuntimeError{selection_error(Error{ErrorCode::kNotFound, "RESOURCE_SLOT_NOT_FOUND"},
                                       op.name,
                                       "slot",
                                       name,
                                       "declared slot",
                                       "name absent",
                                       "select a declared slot on this Operator")};
  }
  const auto& declared = **descriptor;
  if (declared.facts.type_name != type || declared.type == nullptr ||
      *declared.type != native_type) {
    throw RuntimeError{selection_error(Error{ErrorCode::kIncompatible, "RESOURCE_TYPE_MISMATCH"},
                                       op.name,
                                       "slot",
                                       name,
                                       declared.facts.type_name,
                                       type,
                                       "select the slot with its declared native type")};
  }
  std::shared_ptr<const SourceSelection> source;
  if (!declared.facts.source.empty()) {
    source = make_source_selection(graph,
                                   index,
                                   operator_type,
                                   registration,
                                   declared.facts.source,
                                   ReadinessSourceKind::kReadable);
  }
  return std::make_shared<const ResourceSelection>(
      ResourceSelection{op.handle_identity, op.name, *descriptor, std::move(source)});
}
expected<VertexId, Error> resolve_resource_selection(
    const ExecutionPlanState& plan, const std::shared_ptr<const ResourceSelection>& selection,
    VertexId* failure_owner) {
  if (failure_owner != nullptr)
    *failure_owner = {};
  if (!selection || !selection->registration || !selection->declaration) {
    return make_unexpected(Error{ErrorCode::kInvalidArgument, "RESOURCE_SELECTION_INVALID"});
  }
  const auto& factories = plan.executable_factories.operators;
  const auto owner = std::ranges::find(
      factories, selection->registration, &ExecutableOperatorFactoryRecord::authoring_registration);
  if (owner == factories.end()) {
    return make_unexpected(
        selection_error(Error{ErrorCode::kIncompatible, "RESOURCE_FOREIGN_OPERATOR"},
                        selection->operator_name,
                        "slot",
                        selection->declaration->facts.name,
                        "registration from this Plan",
                        "foreign registration",
                        "select the resource from the graph used to compile this Plan"));
  }
  if (failure_owner != nullptr)
    *failure_owner = owner->vertex;
  const auto vertex = std::ranges::find(plan.graph.vertices(), owner->vertex, &VertexRecord::id);
  if (std::ranges::find(owner->resource_bindings, selection->declaration) ==
          owner->resource_bindings.end() ||
      vertex == plan.graph.vertices().end() ||
      std::ranges::find(vertex->resources, selection->declaration->facts) ==
          vertex->resources.end()) {
    return make_unexpected(
        selection_error(Error{ErrorCode::kIncompatible, "RESOURCE_DECLARATION_CHANGED"},
                        selection->operator_name,
                        "slot",
                        selection->declaration->facts.name,
                        "current Plan declaration",
                        "changed selection",
                        "reselect the resource after authoring changes"));
  }
  return owner->vertex;
}
expected<void, Error> stage_resource(RunBindings& bindings,
                                     std::shared_ptr<const ResourceSelection> selection,
                                     std::shared_ptr<NativeResource> owner) {
  return RunBindingsAccess::stage_resource(bindings, std::move(selection), std::move(owner));
}
}  // namespace holoscan::detail
