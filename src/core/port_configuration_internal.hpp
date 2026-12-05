/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>

#include <holoscan/core/graph_ids.hpp>
#include <holoscan/core/graph_records.hpp>

#include "operator_spec_compiler_access.hpp"
#include "tensor_preservation_default.hpp"

namespace holoscan::detail {

/// A preserved rank comes from the connected producer, so a declared rank bound only limits it.
/// Mark the rank as propagated so coverage does not read the bound as every rank it admits.
inline void mark_preserved_rank(PortConfigurationRecord& record) noexcept {
  if (!record.tensor_contract || record.tensor_contract->representation.rank) {
    return;
  }
  const auto facts = record.preserve_unstated_tensor_facts
                         ? static_cast<TensorFact>(record.preserved_tensor_facts) |
                               default_preserved_tensor_facts(record)
                         : static_cast<TensorFact>(record.preserved_tensor_facts);
  if (contains_tensor_facts(facts, TensorFact::kRank)) {
    record.tensor_contract->origins.rank = TensorContractValueOrigin::kPropagatedFromInput;
  }
}

/// Copy one setup declaration into its canonical Graph representation.
[[nodiscard]] inline PortConfigurationRecord setup_port_configuration(
    const OperatorSpecCompilerAccess::PortMetadata& metadata,
    std::optional<GraphPortId> follows_input = std::nullopt) {
  PortConfigurationRecord result;
  result.rate_kind = metadata.rate_kind;
  result.declared_nominal_rate = metadata.nominal_rate;
  result.declared_expected_rate = metadata.expected_rate;
  result.follows_input = follows_input;
  result.follows_ratio = metadata.follows_ratio;
  result.preserves_input = std::string(metadata.preserves_input_name);
  result.preserve_unstated_fields = metadata.preserve_unstated_fields;
  result.preserved_tensor_facts = metadata.preserved_tensor_facts;
  result.preserve_unstated_tensor_facts = metadata.preserve_unstated_tensor_facts;
  result.preserved_axis_layouts = metadata.preserved_axis_layouts;
  if (metadata.lifecycle_tensor.facts != 0U) {
    result.lifecycle_tensor_stage = metadata.lifecycle_tensor.stage;
    result.lifecycle_tensor_facts = metadata.lifecycle_tensor.facts;
  }
  for (const auto& authored : metadata.field_constraints) {
    result.field_constraints.push_back(authored.record);
  }
  for (const auto& authored : metadata.preserved_fields) {
    result.preserved_fields.push_back(authored.record);
  }
  std::ranges::sort(result.field_constraints, {}, &SchemaFieldConstraintRecord::field_id);
  std::ranges::sort(result.preserved_fields, {}, &SchemaFieldPreservationRecord::field_id);
  result.lifecycle_binding_stage = metadata.lifecycle_binding_stage;
  result.declared_max_nominal_rate = metadata.max_nominal_rate;
  if (metadata.direction == PortDirection::kInput) {
    result.queue_depth = metadata.queue_depth;
    result.memory_conversion = metadata.memory_conversion;
    result.payload_options = metadata.payload_options;
    result.accepts_projected_tensor = metadata.accepts_projected_tensor;
  } else {
    result.max_emits_per_compute = metadata.max_emits_per_compute;
    result.late_joiner_history_depth = metadata.late_joiner_history_depth;
    result.tensor_allocation = metadata.tensor_allocation;
    result.payload_options = metadata.payload_options;
  }
  if (!metadata.diagnostic_alias.empty()) {
    result.diagnostic_alias = std::string(metadata.diagnostic_alias);
  }
  result.tensor_layout = metadata.tensor_layout;
  result.tensor_contract = metadata.tensor_contract;
  // An input that binds its requirement during a lifecycle stage without declaring one at setup
  // starts from an envelope that admits any Tensor.
  if (metadata.direction == PortDirection::kInput && metadata.lifecycle_tensor.facts != 0U &&
      !result.tensor_contract && !result.tensor_layout && metadata.tensor_fields.empty()) {
    result.tensor_contract = TensorContractRecord{.role = TensorContractRole::kInput};
    result.tensor_layout = TensorRepresentation{};
  }
  result.tensor_byte_span_expression = metadata.tensor_byte_span_expression;
  result.tensor_memory_kind_expression = metadata.tensor_memory_kind_expression;
  result.tensor_dtype_expression = metadata.tensor_dtype_expression;
  if (metadata.descriptor_tensor_field_count == 1U && metadata.tensor_fields.size() == 1U) {
    const auto& field = metadata.tensor_fields.front().configuration;
    result.tensor_layout = field.tensor_layout;
    result.tensor_contract = field.tensor_contract;
    result.tensor_byte_span_expression = field.tensor_byte_span_expression;
    result.tensor_memory_kind_expression = field.tensor_memory_kind_expression;
    result.tensor_dtype_expression = field.tensor_dtype_expression;
    if (field.payload_options) {
      result.payload_options = PayloadOptionsRecord{
          .max_inline_bytes = field.payload_options->max_inline_bytes
                                  ? std::optional{static_cast<std::uint32_t>(
                                        *field.payload_options->max_inline_bytes)}
                                  : std::nullopt,
          .max_tensor_byte_span = field.payload_options->max_tensor_byte_span,
          .interface_tensor_emit_policy = field.payload_options->interface_tensor_emit_policy,
      };
    }
    if (metadata.direction == PortDirection::kInput) {
      result.memory_conversion = field.memory_conversion;
    } else {
      result.tensor_allocation = field.tensor_allocation;
    }
    mark_preserved_rank(result);
    return result;
  }
  result.tensor_fields.reserve(metadata.tensor_fields.size());
  for (const auto& field : metadata.tensor_fields) {
    result.tensor_fields.push_back(field.configuration);
  }
  std::sort(result.tensor_fields.begin(),
            result.tensor_fields.end(),
            [](const auto& lhs, const auto& rhs) { return lhs.field_id < rhs.field_id; });
  mark_preserved_rank(result);
  return result;
}

}  // namespace holoscan::detail
