/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <algorithm>
#include <cstddef>
#include <holoscan/core/condition.hpp>
#include <holoscan/core/parameter_schema.hpp>
#include <memory>
#include <string>
#include <string_view>
#include "operator_spec_compiler_access.hpp"
namespace holoscan::detail {
struct ConditionDescriptor {
  std::string name;
  ConditionOptions options;
  std::shared_ptr<const ConditionEvaluatorStorage> evaluator;
  CUDAConditionKernel cuda_kernel{};
};
[[nodiscard]] inline ConditionRecord condition_record(const ConditionBinding& binding,
                                                      ConditionFiring firing) {
  const auto& descriptor = ConditionBindingAccess::state(binding);
  const auto* evaluator = descriptor ? descriptor->evaluator.get() : nullptr;
  const auto* resource = evaluator != nullptr ? evaluator->resource_slot() : nullptr;
  return ConditionRecord{
      std::string{binding.name()},
      binding.options(),
      firing,
      resource != nullptr ? resource->name : std::string{},
      resource != nullptr ? std::string{evaluator->resource_type_name()} : std::string{},
      descriptor && evaluator == nullptr && descriptor->cuda_kernel == nullptr,
      descriptor && descriptor->cuda_kernel != nullptr};
}
[[nodiscard]] inline bool valid_condition_receiver(const ConditionBinding& binding,
                                                   const OperatorSpec& spec, OperatorBase& op) {
  const auto& descriptor = ConditionBindingAccess::state(binding);
  if (!descriptor)
    return false;
  const auto* evaluator = descriptor->evaluator.get();
  if (evaluator == nullptr)
    return true;
  const auto* resource = evaluator->resource_slot();
  if (resource == nullptr)
    return evaluator->receiver(op) != nullptr;
  return std::ranges::any_of(OperatorSpecCompilerAccess::resources(spec), [&](const auto& row) {
    return row.identity.get() == resource && !row.descriptor->facts.name.empty() &&
           row.descriptor->facts.name == resource->name && row.descriptor->type != nullptr &&
           evaluator->resource_type() != nullptr &&
           *row.descriptor->type == *evaluator->resource_type() &&
           row.descriptor->facts.type_name == evaluator->resource_type_name();
  });
}
[[nodiscard]] inline std::string_view invalid_condition_option(ConditionOptions options) noexcept {
  const auto finite_positive = [](std::chrono::nanoseconds value) {
    return value.count() > 0 && value != std::chrono::nanoseconds::max();
  };
  if (!finite_positive(options.invocation_budget))
    return "invocation_budget";
  if (options.max_consecutive_overruns == 0)
    return "max_consecutive_overruns";
  if (options.poll_period && !finite_positive(*options.poll_period))
    return "poll_period";
  return {};
}
[[nodiscard]] inline bool valid_condition_options(ConditionOptions options,
                                                  bool cuda_kernel = false) noexcept {
  const auto finite_positive = [](std::chrono::nanoseconds value) {
    return value.count() > 0 && value != std::chrono::nanoseconds::max();
  };
  if (!cuda_kernel) {
    return invalid_condition_option(options).empty();
  }
  return options.invocation_budget.count() == 0 &&
         options.max_consecutive_overruns == ConditionOptions{}.max_consecutive_overruns &&
         (!options.poll_period || finite_positive(*options.poll_period));
}
[[nodiscard]] inline bool valid_condition_record(const ConditionRecord& record) noexcept {
  const auto valid_text = [](std::string_view value) {
    if (value.empty() || !valid_utf8(value))
      return false;
    for (std::size_t index = 0; index < value.size(); ++index) {
      const auto byte = static_cast<unsigned char>(value[index]);
      if (byte < 0x20U || byte == 0x7fU)
        return false;
      // Valid UTF-8 encodes C1 controls as C2 followed by 80 through 9F.
      if (byte == 0xc2U && index + 1 < value.size()) {
        const auto next = static_cast<unsigned char>(value[index + 1]);
        if (next >= 0x80U && next <= 0x9fU)
          return false;
      }
    }
    return true;
  };
  const bool resource_receiver = !record.resource.empty();
  return valid_text(record.name) && valid_condition_options(record.options, record.cuda_kernel) &&
         (record.firing == ConditionFiring::kRisingEdge ||
          record.firing == ConditionFiring::kLevelTriggered) &&
         resource_receiver == !record.resource_type.empty() &&
         (!resource_receiver ||
          (valid_text(record.resource) && valid_text(record.resource_type))) &&
         !(record.external_flag && resource_receiver) &&
         (!record.cuda_kernel || (!record.external_flag && !resource_receiver &&
                                  record.firing == ConditionFiring::kLevelTriggered));
}
}  // namespace holoscan::detail
