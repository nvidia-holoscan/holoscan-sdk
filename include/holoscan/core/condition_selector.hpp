/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <holoscan/holoscan_core_export.h>
#include <holoscan/core/condition.hpp>
#include <holoscan/core/run_bindings.hpp>
#include <holoscan/core/source_selector.hpp>
#include <memory>
#include <string_view>
#include <utility>

namespace holoscan {
/// @brief Select one exact Operator registration and copied native Condition contract.
class ConditionSelector {
 public:
  using graph_authoring_handle_tag = void;
  ConditionSelector() = default;
  [[nodiscard]] explicit operator bool() const noexcept { return selection_ != nullptr; }

 private:
  explicit ConditionSelector(std::shared_ptr<const detail::SourceSelection> selection)
      : selection_(std::move(selection)) {}
  std::shared_ptr<const detail::SourceSelection> selection_;
  friend struct detail::ConditionBindingAccess;
  template <std::derived_from<OperatorBase> Op>
  friend ConditionSelector select_condition(const OperatorHandle<Op>&, std::string_view);
  friend HOLOSCAN_CORE_EXPORT expected<void, Error> bind_condition_flag(RunBindings&,
                                                                        ConditionSelector,
                                                                        const ConditionFlag&);
};

/// @brief Select a named Condition, retaining registration without retaining its authoring
/// receiver.
template <std::derived_from<OperatorBase> Op>
[[nodiscard]] ConditionSelector select_condition(const OperatorHandle<Op>& op,
                                                 std::string_view name) {
  return ConditionSelector{
      detail::SourceSelectionHandleAccess::select(op, name, ReadinessSourceKind::kCondition)};
}

/// @brief Retain native shared flag state for one named external flag Condition and one run.
/// @return A typed failure on a duplicate, incompatible, foreign or already-consumed attachment.
[[nodiscard]] HOLOSCAN_CORE_EXPORT expected<void, Error> bind_condition_flag(
    RunBindings& bindings, ConditionSelector selected, const ConditionFlag& flag);
}  // namespace holoscan
