/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <memory>
#include <string>

#include <holoscan/core/execution_plan.hpp>
#include <holoscan/core/source_selector.hpp>

namespace holoscan::detail {

struct ExecutionPlanState;

struct SourceSelection {
  std::shared_ptr<const void> registration;
  std::string operator_name;
  std::string name;
  ReadinessSourceKind kind{};
  ReadinessBindingDeclaration binding;
  std::optional<ConditionRecord> condition;
};

struct ResolvedSourceDeclaration {
  SourceId source;
  bool active;
};

// Admission validates the whole declaration before deciding whether to retain its observer.
[[nodiscard]] expected<ResolvedSourceDeclaration, Error> resolve_source_declaration(
    const ExecutionPlanState&, const std::shared_ptr<const SourceSelection>&,
    VertexId* failure_owner = nullptr);

[[nodiscard]] HOLOSCAN_CORE_EXPORT expected<SourceId, Error> resolve_source_selection(
    const ExecutionPlan& plan, const std::shared_ptr<const SourceSelection>& selection);

[[nodiscard]] expected<SourceId, Error> resolve_source_selection(
    const ExecutionPlanState& plan, const std::shared_ptr<const SourceSelection>& selection);

struct SourceSelectorAccess {
  template <SelectableReadinessSource Source>
  [[nodiscard]] static const std::shared_ptr<const SourceSelection>& state(
      const SourceSelector<Source>& selector) noexcept {
    return selector.selection_;
  }

  template <SelectableReadinessSource Source>
  [[nodiscard]] static expected<SourceId, Error> resolve(const ExecutionPlan& plan,
                                                         const SourceSelector<Source>& selector) {
    return resolve_source_selection(plan, selector.selection_);
  }
};

}  // namespace holoscan::detail
