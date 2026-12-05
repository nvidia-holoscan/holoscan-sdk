/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <bit>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include <holoscan/core/graph_records.hpp>
#include <holoscan/core/schema_field.hpp>

#include "tensor_contract_comparison.hpp"

namespace holoscan::detail {

/// Name a set of enum values: one name, or `one of {A, B}`.
[[nodiscard]] inline std::string schema_field_values_name(std::uint64_t values,
                                                          const std::vector<std::string>& names) {
  std::string listed;
  for (std::uint32_t value = 0U; values != 0U && value <= kMaximumSchemaFieldValue; ++value) {
    const std::uint64_t bit = std::uint64_t{1U} << value;
    if ((values & bit) == 0U) {
      continue;
    }
    listed += listed.empty() ? "" : ", ";
    listed += value < names.size() && !names[value].empty() ? names[value] : std::to_string(value);
  }
  return std::popcount(values) == 1 ? listed : "one of {" + listed + "}";
}

/// Return a port's effective field constraints: an application assertion on a field replaces the
/// setup declaration of that field.
[[nodiscard]] inline std::vector<SchemaFieldConstraintRecord> effective_field_constraints(
    const PortConfigurationRecord& setup, const PortConfigurationRecord& graph_override) {
  std::vector<SchemaFieldConstraintRecord> result = setup.field_constraints;
  for (const auto& asserted : graph_override.field_constraints) {
    const auto found =
        std::ranges::find(result, asserted.field_id, &SchemaFieldConstraintRecord::field_id);
    if (found != result.end()) {
      *found = asserted;
    } else {
      result.push_back(asserted);
    }
  }
  std::ranges::sort(result, {}, &SchemaFieldConstraintRecord::field_id);
  return result;
}

/// Suggest an application assertion only where producer and consumer have a nonempty intersection.
[[nodiscard]] inline std::string schema_field_narrowing_remedy(
    std::span<const SchemaFieldConstraintRecord> producer,
    std::span<const SchemaFieldConstraintRecord> consumer, std::string_view producer_port) {
  std::string result;
  for (const auto& required : consumer) {
    const auto provided =
        std::ranges::find(producer, required.field_id, &SchemaFieldConstraintRecord::field_id);
    if (provided == producer.end())
      continue;
    if (provided->parameter) {
      if ((provided->values & ~required.values) != 0U) {
        result += "; field " + provided->field_name + " derived from Parameter " +
                  provided->parameter->parameter_path + " resolves to " +
                  schema_field_values_name(provided->values, provided->value_names) +
                  "; change the Parameter or insert a converter";
      }
      continue;
    }
    const auto intersection = provided->values & required.values;
    if (intersection == 0U || (provided->values & ~required.values) == 0U)
      continue;
    result +=
        "; insert a converter, or, if the producer is configured for this fixed mode, use "
        "graph.configure(" +
        std::string(producer_port) + ").produces_field() to narrow " + required.field_name +
        " to " + schema_field_values_name(intersection, required.value_names) +
        "; the application assertion is checked on every emit";
  }
  return result;
}

/// Return whether every value a producer promises for each required field is admitted.
///
/// A required field the producer promises nothing for is unresolved. A promised value outside the
/// requirement is incompatible, and the mismatch names the uncovered values.
[[nodiscard]] inline TensorCoverage evaluate_field_coverage(
    std::span<const SchemaFieldConstraintRecord> producer,
    std::span<const SchemaFieldConstraintRecord> consumer) {
  TensorCoverage result;
  for (const auto& required : consumer) {
    const std::string admitted = schema_field_values_name(required.values, required.value_names);
    const auto found =
        std::ranges::find(producer, required.field_id, &SchemaFieldConstraintRecord::field_id);
    if (found == producer.end()) {
      tensor_mismatch(&result.unresolved, required.field_name.c_str(), "unspecified", admitted);
      continue;
    }
    // Only exhaustive mappings rule out an unstated mode before Parameter resolution.
    if (found->parameter && found->origin != TensorContractValueOrigin::kDerivedFromParameter &&
        (!found->parameter_projector.empty() || !found->parameter_fallback_input.empty() ||
         (found->values & required.values) != 0U)) {
      tensor_mismatch(
          &result.unresolved, required.field_name.c_str(), "Parameter unresolved", admitted);
      continue;
    }
    const std::uint64_t uncovered = found->values & ~required.values;
    if (uncovered != 0U) {
      tensor_mismatch(&result.incompatible,
                      required.field_name.c_str(),
                      schema_field_values_name(uncovered, found->value_names),
                      admitted);
    }
  }
  result.outcome = !result.incompatible.empty() ? TensorCoverageOutcome::kIncompatible
                   : !result.unresolved.empty() ? TensorCoverageOutcome::kUnresolved
                                                : TensorCoverageOutcome::kSatisfied;
  return result;
}

}  // namespace holoscan::detail
