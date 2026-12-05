/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <dlpack/dlpack.h>
#include <fmt/format.h>
#include <holoscan/holoscan_core_export.h>
#include <holoscan/core/diagnostic.hpp>
#include <holoscan/core/memory_kind.hpp>
#include <holoscan/core/tensor_contract_types.hpp>

#include "core/dl_data_type.hpp"

namespace holoscan::detail {

using TensorMismatches = std::vector<DiagnosticMismatch>;

template <typename Provided, typename Required>
inline bool tensor_mismatch(TensorMismatches* mismatches, const char* field,
                            const Provided& provided, const Required& required) {
  if (mismatches != nullptr && mismatches->size() < 16U) {
    mismatches->push_back({field, fmt::format("{}", provided), fmt::format("{}", required)});
  } else if (mismatches != nullptr && mismatches->size() == 16U) {
    mismatches->push_back({"diagnostics", "additional mismatches omitted", "at most 16 entries"});
  }
  return false;
}

inline const char* tensor_memory_name(MemoryKind kind) noexcept {
  switch (kind) {
    case MemoryKind::kUnknown:
      return "unknown";
    case MemoryKind::kHost:
      return "host";
    case MemoryKind::kPinnedHost:
      return "pinned_host";
    case MemoryKind::kCudaDevice:
      return "cuda_device";
    case MemoryKind::kCudaManaged:
      return "cuda_managed";
  }
  return "invalid";
}

inline const char* tensor_stride_name(TensorStridePolicy policy) noexcept {
  switch (policy) {
    case TensorStridePolicy::kContiguousOnly:
      return "contiguous";
    case TensorStridePolicy::kBoundedStrided:
      return "bounded_strided";
  }
  return "invalid";
}

inline const char* tensor_axis_layout_name(TensorAxisLayout layout) noexcept {
  switch (layout) {
    case TensorAxisLayout::kHW:
      return "HW";
    case TensorAxisLayout::kHWC:
      return "HWC";
    case TensorAxisLayout::kCHW:
      return "CHW";
    case TensorAxisLayout::kNHWC:
      return "NHWC";
    case TensorAxisLayout::kNCHW:
      return "NCHW";
  }
  return "invalid";
}

inline std::string tensor_dtype_name(DLDataType dtype) {
  const char* name = nullptr;
  switch (dtype.code) {
    case kDLInt:
      name = "int";
      break;
    case kDLUInt:
      name = "uint";
      break;
    case kDLFloat:
      name = "float";
      break;
    case kDLBfloat:
      name = "bfloat";
      break;
    case kDLComplex:
      name = "complex";
      break;
    case kDLBool:
      name = "bool";
      break;
    default:
      return fmt::format("dtype(code={},bits={},lanes={})", dtype.code, dtype.bits, dtype.lanes);
  }
  return dtype.lanes == 1U ? fmt::format("{}{}", name, dtype.bits)
                           : fmt::format("{}{}x{}", name, dtype.bits, dtype.lanes);
}

inline bool compare_tensor_layouts(const std::optional<TensorRepresentation>& source,
                                   const std::optional<TensorRepresentation>& target,
                                   TensorMismatches* mismatches = nullptr) {
  if (!source || !target) {
    return true;
  }
  bool compatible = true;
  if (source->memory_kind && target->memory_kind && source->memory_kind != target->memory_kind) {
    compatible = tensor_mismatch(mismatches,
                                 "memory_kind",
                                 tensor_memory_name(*source->memory_kind),
                                 tensor_memory_name(*target->memory_kind));
  }
  if (source->rank && target->rank && source->rank != target->rank) {
    compatible = tensor_mismatch(mismatches, "rank", *source->rank, *target->rank);
  }
  if (source->strides && target->strides && source->strides != target->strides) {
    compatible = tensor_mismatch(mismatches,
                                 "strides",
                                 tensor_stride_name(*source->strides),
                                 tensor_stride_name(*target->strides));
  }
  if (source->axis_layout && target->axis_layout && source->axis_layout != target->axis_layout) {
    compatible = tensor_mismatch(mismatches,
                                 "axis_layout",
                                 tensor_axis_layout_name(*source->axis_layout),
                                 tensor_axis_layout_name(*target->axis_layout));
  }
  if (source->dtype && target->dtype &&
      !dl_data_type_exactly_equal(*source->dtype, *target->dtype)) {
    compatible = false;
    if (mismatches != nullptr) {
      tensor_mismatch(mismatches,
                      "dtype",
                      tensor_dtype_name(*source->dtype),
                      tensor_dtype_name(*target->dtype));
    }
  }
  return compatible;
}

/// Classify how a producer's evidence relates to one consumer's Tensor requirements.
enum class TensorCoverageOutcome : std::uint8_t {
  kSatisfied = 0,     ///< Producer evidence entails every required fact.
  kIncompatible = 1,  ///< The producer may emit at least one Tensor the consumer rejects.
  kUnresolved = 2,    ///< The producer states no evidence for at least one required fact.
  kCheckerLimit = 3,  ///< Both sides are declared, but their forms exceed the comparison budget.
};

/// Maximum producer forms times consumer alternatives compared for one connection.
inline constexpr std::size_t kTensorCoverageComparisonBudget = 4096U;

/// Borrow one side of a connected Tensor contract. An absent fact places no obligation on a
/// consumer and supplies no evidence from a producer.
struct TensorContractFacts {
  TensorRepresentation representation;
  std::optional<std::uint32_t> max_rank;
  std::optional<std::uint64_t> max_byte_span;
  std::span<const TensorAxisBounds> axes;
  std::uint32_t rank_mask{};  ///< Admitted ranks when two or more; zero uses the rank.
  /// The rank is preserved from an input and not yet known, so the rank range only limits it.
  bool rank_open{};
  /// TensorFact flags the producer binds during a lifecycle stage. Its declared values for them are
  /// an envelope the binding narrows, so they only rule out what no binding could provide.
  std::uint32_t pending{};
  std::span<const DLDataType> dtypes;  ///< Admitted element types when two or more.
  /// Declared forms, or empty for one form equal to the facts above, which then summarize them.
  std::span<const TensorAlternativeRecord> alternatives;
  std::uint32_t min_rank{};  ///< Projected rank lower endpoint, independent of axis bounds.
};

/// Return the TensorFact flags a lifecycle binding of \p facts may settle. A bound axis layout
/// fixes the rank, and bound bounds may narrow its range, so either leaves the rank open until the
/// binding as well.
[[nodiscard]] constexpr std::uint32_t tensor_facts_settled_by_binding(
    std::uint32_t facts) noexcept {
  constexpr auto kRankSettling = static_cast<std::uint32_t>(TensorFact::kAxisLayout) |
                                 static_cast<std::uint32_t>(TensorFact::kBounds);
  return (facts & kRankSettling) != 0U ? facts | static_cast<std::uint32_t>(TensorFact::kRank)
                                       : facts;
}

/// Hold one coverage result with the facts that are incompatible or lack producer evidence.
struct TensorCoverage {
  TensorCoverageOutcome outcome{TensorCoverageOutcome::kSatisfied};
  TensorMismatches incompatible;  ///< Known producer values outside the requirement.
  TensorMismatches unresolved;    ///< Required facts without producer evidence, or the budget.

  // Each entry is a choice of facts whose binding can settle one unresolved obligation.
  // Keep this semantic evidence independently of the bounded presentation diagnostics.
  std::vector<std::uint32_t> unresolved_fact_choices;

  void require_settlement(TensorFact facts) {
    const auto choice = static_cast<std::uint32_t>(facts);
    if (std::ranges::find(unresolved_fact_choices, choice) == unresolved_fact_choices.end())
      unresolved_fact_choices.push_back(choice);
  }

  [[nodiscard]] bool settled_by(std::uint32_t facts) const noexcept {
    return !unresolved_fact_choices.empty() &&
           std::ranges::all_of(unresolved_fact_choices,
                               [facts](std::uint32_t choice) { return (choice & facts) != 0U; });
  }

  /// Return every recorded mismatch, incompatible facts first.
  [[nodiscard]] TensorMismatches mismatches() const {
    TensorMismatches all = incompatible;
    all.insert(all.end(), unresolved.begin(), unresolved.end());
    return all;
  }
};

/// Return whether a contract's rank is preserved from an input whose producer has not supplied it.
///
/// Setup marks a preserved rank this way, and propagation keeps the mark only while no producer
/// evidence arrives. A rank bound on such a contract limits the eventual rank; it does not promise
/// every rank in its range. Once propagation supplies an exact rank or a rank range, the rank is
/// resolved and the bound is ordinary evidence.
[[nodiscard]] inline bool tensor_rank_pending(const TensorContractRecord& contract) noexcept {
  return !contract.representation.rank &&
         contract.origins.rank == TensorContractValueOrigin::kPropagatedFromInput;
}

[[nodiscard]] inline TensorContractFacts tensor_contract_facts(
    const TensorContractRecord& contract) noexcept {
  return {
      .representation = contract.representation,
      .max_rank = contract.max_rank,
      .max_byte_span = contract.max_byte_span,
      .axes = contract.axes,
      .rank_open = tensor_rank_pending(contract),
      .alternatives = contract.alternatives,
  };
}

[[nodiscard]] inline TensorContractFacts tensor_alternative_facts(
    const TensorAlternativeRecord& form) noexcept {
  return {
      .representation = form.representation,
      .max_rank = form.max_rank,
      .max_byte_span = form.max_byte_span,
      .axes = form.axes,
      .rank_mask = form.rank_mask,
      .dtypes = form.dtypes(),
      .min_rank = form.min_rank,
  };
}

[[nodiscard]] inline std::string tensor_dtype_choices(std::span<const DLDataType> dtypes,
                                                      std::string_view separator) {
  std::string names;
  for (const DLDataType dtype : dtypes) {
    if (!names.empty())
      names += separator;
    names += tensor_dtype_name(dtype);
  }
  return names;
}

[[nodiscard]] inline std::string tensor_rank_choices(std::uint32_t ranks,
                                                     std::string_view separator) {
  std::string names;
  for (std::uint32_t rank = 0U; ranks != 0U; ++rank, ranks >>= 1U) {
    if ((ranks & 1U) != 0U) {
      if (!names.empty())
        names += separator;
      names += std::to_string(rank);
    }
  }
  return names;
}

[[nodiscard]] inline std::string tensor_dtype_set_name(std::span<const DLDataType> dtypes) {
  return fmt::format("one of {{{}}}", tensor_dtype_choices(dtypes, ", "));
}

[[nodiscard]] inline std::string tensor_rank_set_name(std::uint32_t ranks) {
  return fmt::format("one of {{{}}}", tensor_rank_choices(ranks, ", "));
}

/// Prefer a normalized contract and fall back to its bare representation.
[[nodiscard]] inline std::optional<TensorContractFacts> tensor_contract_facts(
    const std::optional<TensorContractRecord>& contract,
    const std::optional<TensorRepresentation>& layout) noexcept {
  if (contract) {
    return tensor_contract_facts(*contract);
  }
  if (layout) {
    return TensorContractFacts{.representation = *layout};
  }
  return std::nullopt;
}

/// Return whether every Tensor the producer may emit satisfies at least one consumer form.
///
/// Every interval fact is an upper bound, so each region of possible Tensors is closed downward. A
/// producer form whose element type and rank are fixed is therefore covered by the consumer's
/// union exactly when a single consumer form covers it. The producer is expanded over its admitted
/// element types and ranks; a bounded rank range is expanded too when the consumer declares
/// alternatives that may split it. A rank preserved from an input is one unknown value within its
/// range, so when some ranks of that range are accepted and others are not, the connection is
/// unresolved until the input's producer supplies the rank. Likewise, a fact the producer binds
/// during a lifecycle stage selects one value of its family: the connection waits for the binding
/// while some selection is accepted, and conflicts only when none is. The result does not depend on
/// how equivalent alternatives are grouped or ordered.
[[nodiscard]] HOLOSCAN_CORE_EXPORT TensorCoverage
evaluate_tensor_coverage(const TensorContractFacts& producer, const TensorContractFacts& consumer);

/// Evaluate optional producer evidence against optional consumer requirements.
[[nodiscard]] inline TensorCoverage evaluate_tensor_coverage(
    const std::optional<TensorContractFacts>& producer,
    const std::optional<TensorContractFacts>& consumer) {
  if (!consumer) {
    return {};
  }
  return evaluate_tensor_coverage(producer.value_or(TensorContractFacts{}), *consumer);
}

}  // namespace holoscan::detail
