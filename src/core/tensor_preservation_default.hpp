/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>

#include <holoscan/core/graph_records.hpp>

#include "tensor_contract_comparison.hpp"

namespace holoscan::detail {

// Only setup owns these facts. Application assertions must still be checked against the input.
[[nodiscard]] inline TensorFact declared_tensor_facts(
    const TensorContractRecord& contract) noexcept {
  std::uint32_t declared = 0U;
  const auto mark = [&](bool stated, TensorFact fact) {
    if (stated)
      declared |= static_cast<std::uint32_t>(fact);
  };
  const auto representation = [&](const TensorRepresentation& value) {
    mark(value.memory_kind.has_value(), TensorFact::kMemoryKind);
    mark(value.dtype.has_value(), TensorFact::kDtype);
    mark(value.rank.has_value(), TensorFact::kRank);
    mark(value.strides.has_value(), TensorFact::kStrides);
    mark(value.axis_layout.has_value(), TensorFact::kAxisLayout);
  };
  representation(contract.representation);
  mark(contract.origins.max_rank == TensorContractValueOrigin::kAuthored ||
           contract.origins.max_byte_span == TensorContractValueOrigin::kAuthored ||
           !contract.axes.empty(),
       TensorFact::kBounds);
  for (const auto& form : contract.alternatives) {
    representation(form.representation);
    mark(form.rank_mask != 0U, TensorFact::kRank);
    mark(form.dtype_count != 0U, TensorFact::kDtype);
  }
  return static_cast<TensorFact>(declared);
}

[[nodiscard]] inline TensorFact default_preserved_tensor_facts(
    const PortConfigurationRecord& output) noexcept {
  TensorFact declared = output.tensor_contract ? declared_tensor_facts(*output.tensor_contract)
                                               : static_cast<TensorFact>(0U);
  declared = declared | static_cast<TensorFact>(
                            tensor_facts_settled_by_binding(output.lifecycle_tensor_facts));
  if (output.tensor_byte_span_expression)
    declared = declared | TensorFact::kBounds;
  if (output.tensor_memory_kind_expression)
    declared = declared | TensorFact::kMemoryKind;
  if (output.tensor_dtype_expression)
    declared = declared | TensorFact::kDtype;
  // An operator that changes rank must state its new geometry. The Bounds fact includes axis
  // inventory and rank limits, so none of it is inherited by default across a rank change.
  if (contains_tensor_facts(declared, TensorFact::kRank))
    declared = declared | TensorFact::kBounds | TensorFact::kAxisLayout;
  return static_cast<TensorFact>(static_cast<std::uint32_t>(kAllTensorFacts) &
                                 ~static_cast<std::uint32_t>(declared));
}

}  // namespace holoscan::detail
