/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <optional>
#include <string>

#include <holoscan/core/tensor_contract_types.hpp>

#include "core/plan_record_contracts.hpp"
#include "core/tensor_contract_comparison.hpp"

namespace holoscan::detail {

[[nodiscard]] inline std::string tensor_layout_summary(
    const std::optional<TensorRepresentation>& layout) {
  if (!layout)
    return "memory=any,dtype=any,rank=any";
  const std::string memory =
      layout->memory_kind ? std::string(memory_kind_name(*layout->memory_kind)) : "any";
  const std::string rank = layout->rank ? std::to_string(*layout->rank) : "any";
  const std::string dtype = layout->dtype ? tensor_dtype_name(*layout->dtype) : "any";
  return "memory=" + memory + ",dtype=" + dtype + ",rank=" + rank;
}

}  // namespace holoscan::detail
