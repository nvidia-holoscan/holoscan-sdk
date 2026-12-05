/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <string_view>

#include <holoscan/core/tensor_contract_types.hpp>

namespace holoscan::detail {

/// Test logical fact authority, excluding the transfer-policy staging-bound bookkeeping.
[[nodiscard]] inline bool any_origin_is(const TensorContractOrigins& origins,
                                        TensorContractValueOrigin kind) noexcept {
  return origins.memory_kind == kind || origins.dtype == kind || origins.rank == kind ||
         origins.strides == kind || origins.axis_layout == kind || origins.max_rank == kind ||
         origins.max_byte_span == kind;
}

[[nodiscard]] inline std::string_view tensor_contract_origin_name(
    const TensorContractValueOrigin origin, std::string_view fallback = "absent") noexcept {
  switch (origin) {
    case TensorContractValueOrigin::kAbsent:
      return "absent";
    case TensorContractValueOrigin::kAuthored:
      return "authored";
    case TensorContractValueOrigin::kDerivedExactRank:
      return "derived_exact_rank";
    case TensorContractValueOrigin::kDerivedMaxByteSpan:
      return "derived_max_byte_span";
    case TensorContractValueOrigin::kDefaultedBoundary:
      return "defaulted_boundary";
    case TensorContractValueOrigin::kDerivedShapeBounds:
      return "derived_shape_bounds";
    case TensorContractValueOrigin::kCompilerDerivedByteSpan:
      return "compiler_derived_byte_span";
    case TensorContractValueOrigin::kCompilerDerivedMemoryKind:
      return "compiler_derived_memory_kind";
    case TensorContractValueOrigin::kPropagatedFromInput:
      return "propagated_from_input";
    case TensorContractValueOrigin::kApplicationAssertion:
      return "application_assertion";
    case TensorContractValueOrigin::kCompilerDerivedDtype:
      return "compiler_derived_dtype";
    case TensorContractValueOrigin::kDerivedFromParameter:
      return "derived_from_parameter";
    case TensorContractValueOrigin::kDerivedAxisLayout:
      return "derived_axis_layout";
  }
  return fallback;
}

}  // namespace holoscan::detail
