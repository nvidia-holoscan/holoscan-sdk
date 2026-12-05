/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include <holoscan/holoscan_core_export.h>
#include <holoscan/core/errors.hpp>
#include <holoscan/core/expected.hpp>
#include <holoscan/core/tensor_contract_types.hpp>

namespace holoscan::detail {

/// Recompute a multi-form contract's own facts as the conservative summary of its alternatives:
/// facts every form shares and the largest bounds, each marked as authored.
HOLOSCAN_CORE_EXPORT void summarize_tensor_alternatives(TensorContractRecord& contract);

/// Select whether a plain singleton remains a form or becomes the record's scalar facts.
enum class TensorFormGrouping { kPreserve, kFlattenSingleton };

/// Install forms and summarize them without discarding existing fact authority.
HOLOSCAN_CORE_EXPORT void set_tensor_contract_forms(
    TensorContractRecord& contract, std::vector<TensorAlternativeRecord> forms,
    TensorFormGrouping grouping = TensorFormGrouping::kPreserve);

/// Return whether two normalized forms state identical Tensor domains.
[[nodiscard]] HOLOSCAN_CORE_EXPORT bool tensor_alternative_equal(
    const TensorAlternativeRecord& left, const TensorAlternativeRecord& right) noexcept;
/// The contract of an output that passes `facts` through from `origin`: each form of `envelope`
/// narrowed, on those facts, by each form of `origin` it shares a Tensor with; `axis_layouts` maps
/// an origin layout to the one the output emits instead. Every other fact of the envelope stands.
/// Narrowing by whole forms keeps facts the origin's forms correlate, so selecting the origin's
/// element type also selects the rank of an output that passes only the rank through. Returns
/// an incompatibility when no form survives, or a checker-limit error before an excessive
/// Cartesian product is constructed. Equivalent projected forms are compared only once.
[[nodiscard]] HOLOSCAN_CORE_EXPORT expected<TensorContractRecord, Error>
narrow_preserved_tensor_contract(const TensorContractRecord& envelope,
                                 const TensorContractRecord& origin, std::uint32_t facts,
                                 std::span<const TensorAxisLayoutMapping> axis_layouts);

/// Encode axis-implied rank domains before projecting away the axis bounds.
[[nodiscard]] HOLOSCAN_CORE_EXPORT expected<TensorContractRecord, Error>
project_tensor_rank_domains(TensorContractRecord contract);

/// Keep only the selected facts while retaining axis-implied rank evidence. A rank bound
/// derived from the output's own exact rank is not a declared limit on the input.
[[nodiscard]] HOLOSCAN_CORE_EXPORT expected<TensorContractRecord, Error>
preserved_tensor_facts_only(TensorContractRecord contract, TensorFact facts);

// Exact facts and bounds refine every alternative through the same normalized rank domain.
HOLOSCAN_CORE_EXPORT void narrow_tensor_alternatives(
    std::vector<TensorAlternativeRecord>& alternatives, const TensorRepresentation& refinement);
HOLOSCAN_CORE_EXPORT void bound_tensor_alternatives(
    std::vector<TensorAlternativeRecord>& alternatives,
    const std::optional<std::uint32_t>& max_rank, const std::optional<std::uint64_t>& max_byte_span,
    const std::vector<TensorAxisBounds>& axes);

[[nodiscard]] inline std::optional<TensorContractRecord> resolve_output_tensor_contract(
    const std::optional<TensorContractRecord>& setup,
    const std::optional<TensorContractRecord>& graph_override) {
  if (!setup || !graph_override || graph_override->storage != TensorOutputStorage::kPassThrough) {
    return graph_override ? graph_override : setup;
  }

  TensorContractRecord result = *setup;
  const TensorContractRecord& refinement = *graph_override;
  const auto replace =
      [](auto& target, auto& target_origin, const auto& source, const auto source_origin) {
        if (source) {
          target = source;
          target_origin = source_origin;
        }
      };
  replace(result.representation.memory_kind,
          result.origins.memory_kind,
          refinement.representation.memory_kind,
          refinement.origins.memory_kind);
  replace(result.representation.dtype,
          result.origins.dtype,
          refinement.representation.dtype,
          refinement.origins.dtype);
  replace(result.representation.rank,
          result.origins.rank,
          refinement.representation.rank,
          refinement.origins.rank);
  replace(result.representation.strides,
          result.origins.strides,
          refinement.representation.strides,
          refinement.origins.strides);
  replace(result.representation.axis_layout,
          result.origins.axis_layout,
          refinement.representation.axis_layout,
          refinement.origins.axis_layout);
  replace(
      result.max_rank, result.origins.max_rank, refinement.max_rank, refinement.origins.max_rank);
  replace(result.max_byte_span,
          result.origins.max_byte_span,
          refinement.max_byte_span,
          refinement.origins.max_byte_span);
  if (!refinement.axes.empty()) {
    result.axes = refinement.axes;
  }
  if (refinement.transfer) {
    result.transfer = refinement.transfer;
    result.origins.max_staging_byte_span = refinement.origins.max_staging_byte_span;
  }
  if (refinement.memory_conversion) {
    result.memory_conversion = refinement.memory_conversion;
  }
  // Replacement alternatives still honor the setup's exact facts that the refinement keeps.
  if (!refinement.alternatives.empty()) {
    result.alternatives = refinement.alternatives;
    narrow_tensor_alternatives(result.alternatives, result.representation);
  } else {
    narrow_tensor_alternatives(result.alternatives, refinement.representation);
  }
  // A resolved byte bound is shared evidence, including for forms introduced by a refinement.
  if (setup->origins.max_byte_span == TensorContractValueOrigin::kCompilerDerivedByteSpan &&
      setup->max_byte_span) {
    if (!result.max_byte_span || *setup->max_byte_span < *result.max_byte_span) {
      result.max_byte_span = setup->max_byte_span;
      result.origins.max_byte_span = setup->origins.max_byte_span;
    }
    bound_tensor_alternatives(result.alternatives, std::nullopt, setup->max_byte_span, {});
  }
  return result;
}

}  // namespace holoscan::detail
