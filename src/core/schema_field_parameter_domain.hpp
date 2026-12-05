// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

#include <holoscan/core/parameter.hpp>
#include <holoscan/core/parameter_schema_types.hpp>
#include <holoscan/core/schema_field.hpp>
#include <holoscan/core/tensor_contract.hpp>

namespace holoscan::detail {

// Hosted integer Parameters use 64-bit carriers; native closed enums use their schema choices.
[[nodiscard]] inline bool schema_field_source_matches_allowed(
    ParamScalarValue source, const ParamConstraintScalar& allowed) noexcept {
  if (allowed.kind == ParamConstraintScalarKind::kSigned)
    return source == ParamScalarValue::from(allowed.signed_value);
  if (allowed.kind == ParamConstraintScalarKind::kUnsigned)
    return source == ParamScalarValue::from(allowed.unsigned_value);
  return false;
}

// Explain a rejected mapping while its owning field and Parameter are still available.
[[nodiscard]] inline std::string schema_field_mapping_problem(
    const TensorFactParameterDependency& parameter, std::span<const SchemaFieldMappingRecord> cases,
    std::uint64_t envelope) {
  for (const auto& row : cases) {
    if (row.values == 0U || (row.values & ~envelope) != 0U)
      return "each case requires a nonempty set of named field values inside the envelope";
    if (std::ranges::count(cases, row.source, &SchemaFieldMappingRecord::source) > 1)
      return "duplicate selecting value; provide exactly one case per Parameter value";
  }
  const auto* field = parameter.field();
  if (field == nullptr)
    return "declare a nonsensitive selecting Parameter";
  std::string missing;
  const auto admit = [&](ParamScalarValue value, std::string_view label) {
    const bool missing_case =
        std::ranges::none_of(cases, [&](const auto& row) { return row.source == value; });
    if (missing_case) {
      missing += missing.empty() ? "" : ", ";
      missing += label;
    }
  };
  if (field->logical_type == ParamLogicalType::kBool) {
    admit(ParamScalarValue::from(false), "false");
    admit(ParamScalarValue::from(true), "true");
  } else if (field->enum_choices.count != 0U) {
    for (std::size_t index = 0U; index < field->enum_choices.count; ++index) {
      const auto& choice = field->enum_choices.values[index];
      admit(choice.value, choice.name);
    }
  } else {
    for (std::size_t index = 0U; index < field->constraints.allowed_value_count; ++index) {
      const auto& allowed = field->constraints.allowed_values[index];
      if (allowed.kind == ParamConstraintScalarKind::kSigned)
        admit(ParamScalarValue::from(allowed.signed_value), std::to_string(allowed.signed_value));
      else if (allowed.kind == ParamConstraintScalarKind::kUnsigned)
        admit(ParamScalarValue::from(allowed.unsigned_value),
              std::to_string(allowed.unsigned_value));
    }
  }
  return missing.empty() ? "provide exactly one case per admitted Parameter value"
                         : "missing cases: " + missing + "; map every admitted Parameter value";
}

}  // namespace holoscan::detail
