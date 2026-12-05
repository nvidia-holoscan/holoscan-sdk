/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <holoscan/core/execution_plan.hpp>

#include "../core/tensor_contract_comparison.hpp"
#include "core/tensor_boundary_representation.hpp"

namespace holoscan::detail {

/// Return the consumer's Tensor requirements, preferring its normalized contract.
[[nodiscard]] inline std::optional<TensorContractFacts> tensor_input_requirements(
    const std::optional<TensorRepresentation>& resolved_input_layout,
    const std::optional<TensorContractRecord>& input_contract) noexcept {
  return tensor_contract_facts(input_contract, resolved_input_layout);
}

/// Compare one planned Tensor provider with a consumer's requirements.
///
/// A provider's memory kind, layout, and bounds are its evidence for every Tensor it can emit.
/// Zero pool bounds and an unknown memory kind state no evidence. The producer's declared logical
/// bounds take priority over the pool's, which may provision more capacity than any emitted Tensor
/// uses. When the producer declares alternatives, each one is its own evidence, with the
/// provider's memory kind where the form leaves it unstated.
[[nodiscard]] inline TensorCoverage tensor_provider_coverage(
    MemoryKind memory_kind, const TensorPoolBounds& provider_bounds,
    std::span<const TensorAxisBounds> provider_axes,
    const std::optional<TensorRepresentation>& provider_layout,
    const std::optional<TensorRepresentation>& resolved_input_layout,
    const std::optional<TensorContractRecord>& input_contract,
    const TensorContractRecord* declared = nullptr, std::uint32_t pending = 0U) {
  TensorContractFacts provider{
      .representation = provider_layout.value_or(TensorRepresentation{}),
      .max_rank =
          provider_bounds.max_rank != 0U ? std::optional{provider_bounds.max_rank} : std::nullopt,
      .max_byte_span = provider_bounds.max_byte_span != 0U
                           ? std::optional{provider_bounds.max_byte_span}
                           : std::nullopt,
      .axes = provider_axes,
      .pending = pending,
  };
  provider.representation.memory_kind = memory_kind;
  if (declared != nullptr) {
    provider.rank_open = tensor_rank_pending(*declared);
    provider.max_rank = declared->max_rank ? declared->max_rank : provider.max_rank;
    provider.max_byte_span =
        declared->max_byte_span ? declared->max_byte_span : provider.max_byte_span;
  }
  const std::span<const TensorAlternativeRecord> declared_forms =
      declared != nullptr ? std::span{declared->alternatives}
                          : std::span<const TensorAlternativeRecord>{};
  std::vector<TensorAlternativeRecord> forms(declared_forms.begin(), declared_forms.end());
  for (auto& form : forms) {
    if (!form.max_byte_span) {
      form.max_byte_span = provider.max_byte_span;
    }
    if (!form.representation.memory_kind) {
      form.representation.memory_kind = memory_kind;
    }
  }
  provider.alternatives = forms;
  return evaluate_tensor_coverage(provider,
                                  tensor_input_requirements(resolved_input_layout, input_contract));
}

/// Compare an external boundary contract with a consumer's requirements.
[[nodiscard]] inline TensorCoverage tensor_boundary_provider_coverage(
    const TensorBoundaryContractRecord& provider,
    const std::optional<TensorRepresentation>& resolved_input_layout,
    const std::optional<TensorContractRecord>& input_contract) {
  return evaluate_tensor_coverage(
      TensorContractFacts{
          .representation = tensor_boundary_representation(provider),
          .max_rank = provider.max_rank ? provider.max_rank : provider.rank,
          .max_byte_span = provider.max_byte_span,
          .axes = provider.axes,
      },
      tensor_input_requirements(resolved_input_layout, input_contract));
}

/// Compare an interface pool's logical boundary contract with a consumer's requirements.
[[nodiscard]] inline TensorCoverage tensor_interface_pool_coverage(
    const TensorInterfacePoolPlanRecord& provider,
    const std::optional<TensorRepresentation>& resolved_input_layout,
    const std::optional<TensorContractRecord>& input_contract) {
  return tensor_boundary_provider_coverage(provider.logical, resolved_input_layout, input_contract);
}

/// Compare an unpooled producer's own port contract with a consumer's requirements.
[[nodiscard]] inline TensorCoverage tensor_pass_through_coverage(
    const std::optional<TensorContractRecord>& source_contract,
    const std::optional<TensorRepresentation>& source_layout,
    const std::optional<TensorRepresentation>& resolved_input_layout,
    const std::optional<TensorContractRecord>& input_contract, std::uint32_t pending = 0U) {
  auto facts = tensor_contract_facts(source_contract, source_layout);
  if (facts) {
    facts->pending = pending;
  }
  return evaluate_tensor_coverage(facts,
                                  tensor_input_requirements(resolved_input_layout, input_contract));
}

/// Hold the combined result for every Tensor a descriptor-backed schema consumer constrains.
struct DescriptorTensorCoverage {
  TensorCoverage coverage;
  std::optional<std::uint16_t> field_id;       ///< First reported field; absent at port level.
  std::optional<TensorRepresentation> source;  ///< First reported producer layout.
  std::optional<TensorRepresentation> target;  ///< First reported consumer layout.

  /// Add one Tensor's coverage, prefixing its mismatch fields with \p prefix. The most severe
  /// outcome is reported: a conflict, then a checker limit, then missing evidence.
  void merge(TensorCoverage tensor, const std::string& prefix,
             std::optional<std::uint16_t> tensor_field_id,
             std::optional<TensorRepresentation> provided,
             std::optional<TensorRepresentation> required) {
    if (tensor.outcome == TensorCoverageOutcome::kSatisfied) {
      return;
    }
    for (auto* mismatches : {&tensor.incompatible, &tensor.unresolved}) {
      for (auto& mismatch : *mismatches) {
        mismatch.field = prefix + mismatch.field;
      }
    }
    const auto severity = [](const TensorCoverageOutcome outcome) {
      return outcome == TensorCoverageOutcome::kIncompatible   ? 3
             : outcome == TensorCoverageOutcome::kCheckerLimit ? 2
             : outcome == TensorCoverageOutcome::kUnresolved   ? 1
                                                               : 0;
    };
    const bool escalates = severity(tensor.outcome) > severity(coverage.outcome) &&
                           coverage.outcome != TensorCoverageOutcome::kSatisfied;
    if (coverage.outcome == TensorCoverageOutcome::kSatisfied || escalates) {
      coverage.outcome = tensor.outcome;
      field_id = tensor_field_id;
      source = std::move(provided);
      target = std::move(required);
    }
    coverage.incompatible.insert(
        coverage.incompatible.end(), tensor.incompatible.begin(), tensor.incompatible.end());
    coverage.unresolved.insert(
        coverage.unresolved.end(), tensor.unresolved.begin(), tensor.unresolved.end());
  }
};

}  // namespace holoscan::detail
