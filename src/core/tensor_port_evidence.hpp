/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>

#include <holoscan/core/graph_records.hpp>
#include <holoscan/core/tensor_contract.hpp>

#include "core/tensor_contract_resolution_internal.hpp"

namespace holoscan::detail {

struct TensorPortEvidence {
  std::optional<TensorContractRecord> contract;
  std::optional<TensorRepresentation> layout;
};

// A single-Tensor schema's aggregate declaration/refinement describes its one field.
// Multi-Tensor schemas retain independent field contracts and never borrow aggregate facts.
[[nodiscard]] inline TensorPortEvidence tensor_output_setup_evidence(
    const PortRecord& port, std::optional<std::uint16_t> field_id = std::nullopt,
    std::uint16_t tensor_index = 0U) {
  const auto& fields = port.setup.tensor_fields;
  const auto field = std::ranges::find_if(fields, [&](const auto& candidate) {
    return field_id ? candidate.field_id == *field_id && candidate.tensor_index == tensor_index
                    : port.descriptor_tensor_field_count == 1U && fields.size() == 1U;
  });
  if (field != fields.end()) {
    return {.contract = field->tensor_contract, .layout = field->tensor_layout};
  }
  if (field_id && port.descriptor_tensor_field_count != 1U)
    return {};
  return {.contract = port.setup.tensor_contract, .layout = port.setup.tensor_layout};
}

[[nodiscard]] inline TensorPortEvidence tensor_output_evidence(
    const PortRecord& port, std::optional<std::uint16_t> field_id = std::nullopt,
    std::uint16_t tensor_index = 0U) {
  auto evidence = tensor_output_setup_evidence(port, field_id, tensor_index);
  if (field_id && port.descriptor_tensor_field_count != 1U)
    return evidence;
  evidence.contract =
      resolve_output_tensor_contract(evidence.contract, port.graph_override.tensor_contract);
  if (evidence.contract) {
    evidence.layout = tensor_representation(*evidence.contract);
  } else if (port.graph_override.tensor_layout) {
    evidence.layout = port.graph_override.tensor_layout;
  }
  return evidence;
}

}  // namespace holoscan::detail
