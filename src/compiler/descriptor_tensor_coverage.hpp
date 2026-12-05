/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>

#include <fmt/format.h>

#include "compiler/physical_plan_lowering_internal.hpp"
#include "compiler/tensor_provider_compatibility.hpp"

namespace holoscan::detail {

// Local schema fields without declarations remain unresolved. Imported catalogs retain the
// existing rule that this pass compares only fields present in their published inventory.
enum class MissingDescriptorField { kUnresolved, kSkip };

struct DescriptorFieldCoverage {
  TensorCoverage coverage;
  std::optional<TensorRepresentation> provided;
};

// A lookup owns the provider-specific comparison; this loop owns field selection, prefixes,
// and result aggregation for both local outputs and imported descriptor schemas.
template <typename Lookup>
[[nodiscard]] DescriptorTensorCoverage descriptor_schema_coverage(std::size_t provider_fields,
                                                                  const PortRecord& consumer,
                                                                  MissingDescriptorField missing,
                                                                  Lookup&& lookup) {
  DescriptorTensorCoverage result;
  const auto compare = [&](std::optional<std::uint16_t> field_id,
                           std::uint32_t tensor_index,
                           const std::optional<TensorRepresentation>& layout,
                           const std::optional<TensorContractRecord>& contract) {
    auto field = lookup(field_id, tensor_index, layout, contract);
    if (!field) {
      if (missing == MissingDescriptorField::kSkip)
        return;
      field = DescriptorFieldCoverage{.coverage =
                                          tensor_pass_through_coverage({}, {}, layout, contract)};
    }
    result.merge(std::move(field->coverage),
                 field_id ? fmt::format("field[{}].tensor[{}].", *field_id, tensor_index) : "",
                 field_id,
                 std::move(field->provided),
                 contract ? std::optional{contract->representation} : layout);
  };
  // Singular schema fields mirror their declaration at port level. Prefer explicit field
  // records so the same requirement is never reported twice.
  if (provider_fields == 1U && consumer.descriptor_tensor_field_count == 1U &&
      consumer.setup.tensor_fields.empty()) {
    const auto contract = resolved_tensor_contract(consumer);
    const auto layout = resolved_layout(consumer);
    if (contract || layout)
      compare(std::nullopt, 0U, layout, contract);
  }
  for (const auto& field : consumer.setup.tensor_fields) {
    if (field.tensor_contract || field.tensor_layout)
      compare(field.field_id, field.tensor_index, field.tensor_layout, field.tensor_contract);
  }
  return result;
}

}  // namespace holoscan::detail
