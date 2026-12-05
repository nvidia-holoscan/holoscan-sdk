/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "core/tensor_contract_comparison.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fmt/format.h>

namespace holoscan::detail {
namespace {

// One flat pass keeps each fact's satisfied, incompatible, and unresolved cases side by side.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
[[nodiscard]] TensorCoverage evaluate_tensor_form_coverage(const TensorContractFacts& producer,
                                                           const TensorContractFacts& consumer) {
  TensorCoverage result;
  const auto conflict = [&](const std::string& field, const auto& provided, const auto& required) {
    tensor_mismatch(&result.incompatible, field.c_str(), provided, required);
  };
  const auto missing = [&](TensorFact facts, const std::string& field, const auto& required) {
    result.require_settlement(facts);
    tensor_mismatch(&result.unresolved, field.c_str(), "unspecified", required);
  };
  const auto& provided = producer.representation;
  const auto& required = consumer.representation;
  const std::uint32_t settled = tensor_facts_settled_by_binding(producer.pending);
  const auto binds = [&](const TensorFact fact) {
    return (settled & static_cast<std::uint32_t>(fact)) != 0U;
  };
  // A bound the producer narrows later is unresolved, not a conflict, when it exceeds the
  // requirement: some binding may fit.
  const auto exceeds = [&](const std::string& field, const auto& evidence, const auto& bound) {
    if (binds(TensorFact::kBounds)) {
      missing(TensorFact::kBounds, field, bound);
    } else {
      conflict(field, evidence, bound);
    }
  };

  if (required.memory_kind) {
    if (!provided.memory_kind || *provided.memory_kind == MemoryKind::kUnknown) {
      missing(TensorFact::kMemoryKind, "memory_kind", tensor_memory_name(*required.memory_kind));
    } else if (*provided.memory_kind != *required.memory_kind) {
      conflict("memory_kind",
               tensor_memory_name(*provided.memory_kind),
               tensor_memory_name(*required.memory_kind));
    }
  }
  if (required.dtype || !consumer.dtypes.empty()) {
    const auto admitted = [&](const DLDataType dtype) {
      return required.dtype
                 ? dl_data_type_exactly_equal(dtype, *required.dtype)
                 : std::ranges::any_of(consumer.dtypes, [dtype](const DLDataType listed) {
                     return dl_data_type_exactly_equal(listed, dtype);
                   });
    };
    const std::string required_name = required.dtype ? tensor_dtype_name(*required.dtype)
                                                     : tensor_dtype_set_name(consumer.dtypes);
    if (!provided.dtype) {
      missing(TensorFact::kDtype, "dtype", required_name);
    } else if (!admitted(*provided.dtype)) {
      conflict("dtype", tensor_dtype_name(*provided.dtype), required_name);
    }
  }
  if (required.strides) {
    if (!provided.strides) {
      missing(TensorFact::kStrides, "strides", tensor_stride_name(*required.strides));
    } else if (*provided.strides != *required.strides) {
      conflict(
          "strides", tensor_stride_name(*provided.strides), tensor_stride_name(*required.strides));
    }
  }
  if (required.axis_layout) {
    if (!provided.axis_layout) {
      missing(
          TensorFact::kAxisLayout, "axis_layout", tensor_axis_layout_name(*required.axis_layout));
    } else if (*provided.axis_layout != *required.axis_layout) {
      conflict("axis_layout",
               tensor_axis_layout_name(*provided.axis_layout),
               tensor_axis_layout_name(*required.axis_layout));
    }
  }

  const std::size_t lowest = provided.rank
                                 ? std::size_t{*provided.rank}
                                 : std::max<std::size_t>(producer.min_rank, producer.axes.size());
  const std::optional<std::size_t> highest =
      provided.rank       ? std::optional<std::size_t>{*provided.rank}
      : producer.max_rank ? std::optional<std::size_t>{*producer.max_rank}
                          : std::nullopt;
  const auto rank_range = [&]() {
    if (!highest) {
      return fmt::format(">= {}", lowest);
    }
    return lowest == *highest ? fmt::format("{}", lowest) : fmt::format("{}..{}", lowest, *highest);
  };
  // Compare rank domains analytically. An absent upper bound remains unbounded, and a
  // pending preserved rank is one unknown value within its limits rather than the whole range.
  const auto check_rank =
      [&](TensorFact facts, const char* field, bool any, bool all, const auto& required_text) {
        if (!any) {
          conflict(field, rank_range(), required_text);
        } else if (!all) {
          if (highest && !producer.rank_open && !binds(TensorFact::kRank)) {
            conflict(field, rank_range(), required_text);
          } else {
            missing(facts, field, required_text);
          }
        }
      };
  if (required.rank) {
    const auto rank = *required.rank;
    check_rank(TensorFact::kRank,
               "rank",
               lowest <= rank && (!highest || rank <= *highest),
               highest && lowest == rank && *highest == rank,
               rank);
  } else if (consumer.rank_mask != 0U) {
    std::size_t admitted = 0U;
    for (std::uint32_t rank = 0U; rank < 32U; ++rank) {
      if (((consumer.rank_mask >> rank) & 1U) != 0U && lowest <= rank &&
          (!highest || rank <= *highest)) {
        ++admitted;
      }
    }
    check_rank(TensorFact::kRank,
               "rank",
               admitted != 0U,
               highest && *highest >= lowest && admitted == *highest - lowest + 1U,
               tensor_rank_set_name(consumer.rank_mask));
  } else {
    if (consumer.max_rank) {
      check_rank(TensorFact::kRank | TensorFact::kBounds,
                 "max_rank",
                 lowest <= *consumer.max_rank,
                 highest && *highest <= *consumer.max_rank,
                 *consumer.max_rank);
    }
    const auto minimum = std::max<std::size_t>(consumer.min_rank, consumer.axes.size());
    if (minimum != 0U) {
      check_rank(TensorFact::kRank | TensorFact::kBounds,
                 "min_rank",
                 !highest || *highest >= minimum,
                 lowest >= minimum,
                 minimum);
    }
  }
  for (std::size_t axis = 0U; axis < consumer.axes.size(); ++axis) {
    const auto field = [axis](std::string_view constraint) {
      return fmt::format("axes[{}].{}", axis, constraint);
    };
    const auto& bound = consumer.axes[axis];
    if (axis >= producer.axes.size()) {
      missing(TensorFact::kBounds, field("max_extent"), bound.max_extent);
      continue;
    }
    const auto& evidence = producer.axes[axis];
    if (evidence.max_extent > bound.max_extent) {
      exceeds(field("max_extent"), evidence.max_extent, bound.max_extent);
    }
    if (bound.max_abs_stride_bytes == 0U) {
      continue;
    }
    if (evidence.max_abs_stride_bytes == 0U) {
      missing(TensorFact::kBounds, field("max_abs_stride_bytes"), bound.max_abs_stride_bytes);
    } else if (evidence.max_abs_stride_bytes > bound.max_abs_stride_bytes) {
      exceeds(
          field("max_abs_stride_bytes"), evidence.max_abs_stride_bytes, bound.max_abs_stride_bytes);
    }
  }
  if (consumer.max_byte_span) {
    if (!producer.max_byte_span) {
      missing(TensorFact::kBounds, "max_byte_span", *consumer.max_byte_span);
    } else if (*producer.max_byte_span > *consumer.max_byte_span) {
      exceeds("max_byte_span", *producer.max_byte_span, *consumer.max_byte_span);
    }
  }
  result.outcome = !result.incompatible.empty() ? TensorCoverageOutcome::kIncompatible
                   : !result.unresolved.empty() ? TensorCoverageOutcome::kUnresolved
                                                : TensorCoverageOutcome::kSatisfied;
  return result;
}

struct CoverageAtom {
  std::size_t form;
  std::size_t dtype;
  bool open_rank;
  TensorContractFacts facts;
  std::optional<std::uint32_t> selection_max_rank;
};

struct Closest {
  TensorCoverage coverage;
  std::size_t form{};
};

[[nodiscard]] TensorCoverage tensor_coverage_checker_limit() {
  TensorCoverage limited{.outcome = TensorCoverageOutcome::kCheckerLimit};
  tensor_mismatch(&limited.unresolved,
                  "alternatives",
                  fmt::format("more than {} form comparisons", kTensorCoverageComparisonBudget),
                  fmt::format("at most {}", kTensorCoverageComparisonBudget));
  return limited;
}

constexpr std::array kTensorBindingLayouts{TensorAxisLayout::kHW,
                                           TensorAxisLayout::kHWC,
                                           TensorAxisLayout::kCHW,
                                           TensorAxisLayout::kNHWC,
                                           TensorAxisLayout::kNCHW};

bool tensor_dtype_is_open(const TensorContractFacts& form) noexcept {
  return !form.representation.dtype && form.dtypes.empty();
}

// Check cardinality analytically before allocating or enumerating bounded rank ranges.
[[nodiscard]] std::vector<std::uint32_t> tensor_binding_rank_boundaries(
    std::span<const TensorContractFacts> producer_forms,
    std::span<const TensorContractFacts> consumer_forms, std::uint32_t pending) {
  const auto settled = tensor_facts_settled_by_binding(pending);
  const bool partitions_layout =
      (settled & static_cast<std::uint32_t>(TensorFact::kAxisLayout)) != 0U;
  // A rank binding can retain overlapping interval and exact-rank forms. Partition intervals
  // at every producer/consumer boundary so equivalent compact and expanded spellings share
  // selections. One representative per interval suffices: membership and rank coverage are
  // constant between boundaries, even for an unrestricted or UINT32_MAX upper endpoint.
  const bool partitions_bound_rank =
      (settled & static_cast<std::uint32_t>(TensorFact::kRank)) != 0U;
  std::vector<std::uint32_t> rank_boundaries;
  if (partitions_bound_rank) {
    rank_boundaries.push_back(0U);
    const auto add_boundary = [&](std::uint32_t rank, bool after = false) {
      if (!after || rank != UINT32_MAX)
        rank_boundaries.push_back(rank + static_cast<std::uint32_t>(after));
    };
    if (partitions_layout) {
      for (const auto layout : kTensorBindingLayouts) {
        add_boundary(tensor_axis_layout_rank(layout));
        add_boundary(tensor_axis_layout_rank(layout), true);
      }
    }
    const auto partition = [&](const TensorContractFacts& form) {
      add_boundary(
          static_cast<std::uint32_t>(std::max<std::size_t>(form.min_rank, form.axes.size())));
      if (form.representation.rank) {
        add_boundary(*form.representation.rank);
        add_boundary(*form.representation.rank, true);
      }
      if (form.max_rank)
        add_boundary(*form.max_rank, true);
      for (std::uint32_t rank = 0U; rank < 32U; ++rank) {
        if (((form.rank_mask >> rank) & 1U) != 0U) {
          add_boundary(rank);
          add_boundary(rank, true);
        }
      }
    };
    for (const auto& form : producer_forms)
      partition(form);
    for (const auto& form : consumer_forms)
      partition(form);
    std::ranges::sort(rank_boundaries);
    rank_boundaries.erase(std::unique(rank_boundaries.begin(), rank_boundaries.end()),
                          rank_boundaries.end());
  }

  return rank_boundaries;
}

[[nodiscard]] std::optional<std::vector<CoverageAtom>> expand_tensor_atoms(
    std::span<const TensorContractFacts> producer_forms,
    std::span<const TensorContractFacts> consumer_forms, std::uint32_t pending) {
  const auto settled = tensor_facts_settled_by_binding(pending);
  const bool partitions_dtype = (settled & static_cast<std::uint32_t>(TensorFact::kDtype)) != 0U;
  const bool partitions_layout =
      (settled & static_cast<std::uint32_t>(TensorFact::kAxisLayout)) != 0U;

  // Split wildcard dtypes at every named producer/consumer value. The unnamed remainder is
  // relevant only to consumers without a dtype restriction. This keeps selections disjoint:
  // a wildcard must accompany each concrete value it can retain, without merging other values.
  std::vector<DLDataType> dtype_boundaries;
  const bool accepts_other_dtypes = std::ranges::any_of(consumer_forms, tensor_dtype_is_open);
  if (partitions_dtype) {
    const auto append = [&](const TensorContractFacts& form) {
      if (form.representation.dtype)
        dtype_boundaries.push_back(*form.representation.dtype);
      dtype_boundaries.insert(dtype_boundaries.end(), form.dtypes.begin(), form.dtypes.end());
    };
    for (const auto& form : producer_forms)
      append(form);
    for (const auto& form : consumer_forms)
      append(form);
    const auto key = [](DLDataType value) {
      return (std::uint32_t{value.code} << 24U) | (std::uint32_t{value.bits} << 16U) | value.lanes;
    };
    std::ranges::sort(dtype_boundaries, {}, key);
    dtype_boundaries.erase(
        std::unique(dtype_boundaries.begin(),
                    dtype_boundaries.end(),
                    [](DLDataType a, DLDataType b) { return dl_data_type_exactly_equal(a, b); }),
        dtype_boundaries.end());
  }

  const bool partitions_bound_rank =
      (settled & static_cast<std::uint32_t>(TensorFact::kRank)) != 0U;
  const auto rank_boundaries =
      tensor_binding_rank_boundaries(producer_forms, consumer_forms, pending);
  std::vector<CoverageAtom> atoms;
  std::size_t comparisons = 0U;
  for (std::size_t index = 0U; index < producer_forms.size(); ++index) {
    const auto& form = producer_forms[index];
    const auto minimum = std::max<std::size_t>(form.min_rank, form.axes.size());
    const bool partition_range =
        partitions_bound_rank && !form.representation.rank && form.rank_mask == 0U;
    const auto in_range = [&](std::uint32_t rank) {
      return minimum <= rank && (!form.max_rank || rank <= *form.max_rank);
    };
    const bool expand_range = !partition_range && !form.representation.rank &&
                              form.rank_mask == 0U && form.max_rank && consumer_forms.size() > 1U &&
                              minimum <= *form.max_rank;
    const std::uint64_t rank_count = partition_range
                                         ? std::ranges::count_if(rank_boundaries, in_range)
                                     : form.rank_mask != 0U ? std::popcount(form.rank_mask)
                                     : expand_range ? std::uint64_t{*form.max_rank} - minimum + 1U
                                                    : 1U;
    std::vector<std::optional<DLDataType>> dtypes;
    if (partitions_dtype && tensor_dtype_is_open(form)) {
      dtypes.assign(dtype_boundaries.begin(), dtype_boundaries.end());
      if (accepts_other_dtypes)
        dtypes.push_back(std::nullopt);
    } else if (form.dtypes.empty()) {
      dtypes.push_back(form.representation.dtype);
    } else {
      dtypes.assign(form.dtypes.begin(), form.dtypes.end());
    }
    if (dtypes.empty())
      continue;
    const std::size_t available =
        (kTensorCoverageComparisonBudget - comparisons) / consumer_forms.size() / dtypes.size();
    if (rank_count > available)
      return std::nullopt;
    std::vector<std::optional<std::uint32_t>> ranks;
    bool open_rank = form.rank_open;
    if (partition_range) {
      for (const auto rank : rank_boundaries) {
        if (in_range(rank))
          ranks.emplace_back(rank);
      }
      open_rank = true;
    } else if (form.rank_mask != 0U) {
      for (std::uint32_t rank = 0U; rank < 32U; ++rank) {
        if (((form.rank_mask >> rank) & 1U) != 0U) {
          ranks.emplace_back(rank);
        }
      }
    } else if (expand_range) {
      for (std::size_t rank = minimum; rank <= *form.max_rank; ++rank) {
        ranks.emplace_back(static_cast<std::uint32_t>(rank));
      }
      open_rank = form.rank_open || (tensor_facts_settled_by_binding(form.pending) &
                                     static_cast<std::uint32_t>(TensorFact::kRank)) != 0U;
    } else {
      ranks.push_back(form.representation.rank);
    }
    for (std::size_t dtype = 0U; dtype < dtypes.size(); ++dtype) {
      for (const auto& rank : ranks) {
        TensorContractFacts atom = form;
        atom.representation.dtype = dtypes[dtype];
        atom.representation.rank = rank;
        atom.dtypes = {};
        atom.rank_mask = 0U;
        std::optional<std::uint32_t> selection_max_rank;
        if (partition_range) {
          const auto next = std::upper_bound(rank_boundaries.begin(), rank_boundaries.end(), *rank);
          const auto last = next == rank_boundaries.end() ? UINT32_MAX : *next - 1U;
          selection_max_rank = std::min(last, form.max_rank.value_or(UINT32_MAX));
        }
        const auto add_atom = [&](const TensorContractFacts& value) {
          if (consumer_forms.size() > kTensorCoverageComparisonBudget - comparisons)
            return false;
          comparisons += consumer_forms.size();
          atoms.push_back({index, dtype, open_rank, value, selection_max_rank});
          return true;
        };
        if (partitions_layout && !atom.representation.axis_layout) {
          for (const auto layout : kTensorBindingLayouts) {
            if (rank && *rank != tensor_axis_layout_rank(layout))
              continue;
            auto with_layout = atom;
            with_layout.representation.axis_layout = layout;
            if (!add_atom(with_layout))
              return std::nullopt;
          }
        } else if (!add_atom(atom)) {
          return std::nullopt;
        }
      }
    }
  }

  return atoms;
}

[[nodiscard]] Closest closest_consumer_form(const CoverageAtom& atom,
                                            std::span<const TensorContractFacts> producer_forms,
                                            std::span<const TensorContractFacts> consumer_forms) {
  const auto severity = [](const TensorCoverageOutcome outcome) {
    return outcome == TensorCoverageOutcome::kSatisfied    ? 0
           : outcome == TensorCoverageOutcome::kUnresolved ? 1
                                                           : 2;
  };
  Closest closest;
  const auto settled = tensor_facts_settled_by_binding(atom.facts.pending);
  const bool partitions_dtype = (settled & static_cast<std::uint32_t>(TensorFact::kDtype)) != 0U;
  const bool partitions_layout =
      (settled & static_cast<std::uint32_t>(TensorFact::kAxisLayout)) != 0U;
  bool considered = false;
  for (std::size_t index = 0U; index < consumer_forms.size(); ++index) {
    // A residual wildcard stands for dtypes outside every named partition, not a value
    // that could satisfy a concrete consumer dtype already represented by another atom.
    if (partitions_dtype && !atom.facts.representation.dtype &&
        !tensor_dtype_is_open(consumer_forms[index]))
      continue;
    auto coverage = evaluate_tensor_form_coverage(atom.facts, consumer_forms[index]);
    const auto& original = producer_forms[atom.form];
    const auto& required = consumer_forms[index];
    // Partition values describe possible bindings, not facts already supplied at setup.
    const auto needs_binding = [&](TensorFact fact, const char* field, std::string value) {
      if (coverage.outcome != TensorCoverageOutcome::kSatisfied &&
          coverage.outcome != TensorCoverageOutcome::kUnresolved)
        return;
      coverage.outcome = TensorCoverageOutcome::kUnresolved;
      coverage.require_settlement(fact);
      tensor_mismatch(&coverage.unresolved, field, "unspecified", value);
    };
    if (partitions_dtype && tensor_dtype_is_open(original) && !tensor_dtype_is_open(required))
      needs_binding(
          TensorFact::kDtype, "dtype", tensor_dtype_name(*atom.facts.representation.dtype));
    if (partitions_layout && !original.representation.axis_layout &&
        required.representation.axis_layout)
      needs_binding(TensorFact::kAxisLayout,
                    "axis_layout",
                    tensor_axis_layout_name(*required.representation.axis_layout));

    // Prefer an equally unresolved form whose whole obligation can be bound. A diagnostic
    // tie must not discard a viable consumer alternative before lifecycle admission.
    const bool bindable_tie = coverage.outcome == TensorCoverageOutcome::kUnresolved &&
                              closest.coverage.outcome == TensorCoverageOutcome::kUnresolved &&
                              coverage.settled_by(settled) && !closest.coverage.settled_by(settled);
    if (!considered || severity(coverage.outcome) < severity(closest.coverage.outcome) ||
        bindable_tie) {
      closest = {std::move(coverage), index};
    }
    considered = true;
    if (closest.coverage.outcome == TensorCoverageOutcome::kSatisfied) {
      break;
    }
  }
  return closest;
}

void resolve_open_rank_atoms(std::span<const CoverageAtom> atoms,
                             std::span<Closest> closest_by_atom, std::size_t consumer_count) {
  // A rank the consumer rejects within a preserved range is unresolved, not a conflict, while
  // another rank of the same range is accepted: the input's producer decides which one occurs.
  std::vector<bool> rejected(atoms.size());
  for (std::size_t index = 0U; index < atoms.size(); ++index) {
    rejected[index] =
        closest_by_atom[index].coverage.outcome == TensorCoverageOutcome::kIncompatible;
  }
  for (std::size_t index = 0U; index < atoms.size(); ++index) {
    const auto& atom = atoms[index];
    auto& closest = closest_by_atom[index];
    if (!atom.open_rank || !rejected[index]) {
      continue;
    }
    std::string accepted_ranks;
    std::size_t accepted_count = 0U;
    for (std::size_t other = 0U; other < atoms.size(); ++other) {
      if (atoms[other].form == atom.form && atoms[other].dtype == atom.dtype && !rejected[other]) {
        accepted_ranks += accepted_ranks.empty() ? "" : ", ";
        accepted_ranks += std::to_string(atoms[other].facts.representation.rank.value_or(0U));
        ++accepted_count;
      }
    }
    if (accepted_count == 0U) {
      continue;
    }
    closest.coverage = TensorCoverage{.outcome = TensorCoverageOutcome::kUnresolved};
    closest.coverage.require_settlement(TensorFact::kRank);
    tensor_mismatch(
        &closest.coverage.unresolved,
        "rank",
        "unspecified",
        accepted_count == 1U ? accepted_ranks : fmt::format("one of {{{}}}", accepted_ranks));
    closest.form = consumer_count;
  }
}

void resolve_binding_selections(std::uint32_t pending, std::span<const CoverageAtom> atoms,
                                std::span<Closest> closest_by_atom, std::size_t consumer_count) {
  // A fact the producer binds during a lifecycle stage selects one value of its family, and only
  // the atoms that agree with that value can be emitted. Atoms that give the bound facts the same
  // values form one selection. While some selection is wholly accepted, a rejected atom is
  // unresolved until the binding chooses; when every selection has a rejected atom, no binding
  // can satisfy the consumer and the conflict stands.
  const std::uint32_t settled = tensor_facts_settled_by_binding(pending);
  const auto bound = [&](const TensorFact fact) {
    return (settled & static_cast<std::uint32_t>(fact)) != 0U;
  };
  const bool select_dtype = bound(TensorFact::kDtype);
  const bool select_layout = bound(TensorFact::kAxisLayout);
  const bool select_rank = bound(TensorFact::kRank);
  if (select_dtype || select_rank) {
    const auto same_selection = [&](const CoverageAtom& left, const CoverageAtom& right) {
      const auto& a = left.facts.representation;
      const auto& b = right.facts.representation;
      const bool dtype_equal = a.dtype.has_value() == b.dtype.has_value() &&
                               (!a.dtype || dl_data_type_exactly_equal(*a.dtype, *b.dtype));
      return (!select_dtype || dtype_equal) && (!select_rank || a.rank == b.rank) &&
             (!select_layout || a.axis_layout == b.axis_layout);
    };
    // A selection may still be possible even when some missing fact cannot bind. Keep that
    // unresolved outcome when no fully bindable selection exists; composition rejects only
    // known conflicts. Prefer complete bindable selections when a binding can exclude the rest.
    std::vector<bool> possible_selection(atoms.size());
    std::vector<bool> bindable_selection(atoms.size());
    bool any_possible = false;
    bool any_bindable = false;
    for (std::size_t index = 0U; index < atoms.size(); ++index) {
      bool possible = true;
      bool bindable = true;
      for (std::size_t other = 0U; other < atoms.size(); ++other) {
        if (!same_selection(atoms[index], atoms[other]))
          continue;
        const auto& coverage = closest_by_atom[other].coverage;
        const bool satisfied = coverage.outcome == TensorCoverageOutcome::kSatisfied;
        const bool unresolved = coverage.outcome == TensorCoverageOutcome::kUnresolved;
        possible = possible && (satisfied || unresolved);
        bindable = bindable && (satisfied || (unresolved && coverage.settled_by(settled)));
      }
      possible_selection[index] = possible;
      bindable_selection[index] = bindable;
      any_possible = any_possible || possible;
      any_bindable = any_bindable || bindable;
    }
    const auto& accepted_selection = any_bindable ? bindable_selection : possible_selection;
    const bool any_accepted = any_bindable || any_possible;
    if (any_accepted) {
      // Name the values the binding may choose for each bound fact that distinguishes atoms.
      std::vector<std::string> dtypes;
      std::vector<std::string> ranks;
      std::vector<std::string> layouts;
      const auto add = [](std::vector<std::string>& names, std::string name) {
        if (std::ranges::find(names, name) == names.end()) {
          names.push_back(std::move(name));
        }
      };
      for (std::size_t index = 0U; index < atoms.size(); ++index) {
        if (!accepted_selection[index]) {
          continue;
        }
        const auto& representation = atoms[index].facts.representation;
        if (representation.dtype) {
          add(dtypes, tensor_dtype_name(*representation.dtype));
        }
        if (representation.rank) {
          const auto last = atoms[index].selection_max_rank.value_or(*representation.rank);
          add(ranks,
              last == *representation.rank ? std::to_string(last)
                                           : fmt::format("{}..{}", *representation.rank, last));
        }
        if (representation.axis_layout) {
          add(layouts, tensor_axis_layout_name(*representation.axis_layout));
        }
      }
      const auto choice = [](const std::vector<std::string>& names) {
        if (names.size() == 1U) {
          return names.front();
        }
        std::string listed;
        for (const auto& name : names) {
          listed += (listed.empty() ? "" : ", ") + name;
        }
        return fmt::format("one of {{{}}}", listed);
      };
      for (std::size_t index = 0U; index < atoms.size(); ++index) {
        auto& closest = closest_by_atom[index];
        if (accepted_selection[index] ||
            closest.coverage.outcome == TensorCoverageOutcome::kCheckerLimit) {
          continue;
        }
        closest.coverage = TensorCoverage{.outcome = TensorCoverageOutcome::kUnresolved};
        if (select_dtype && !dtypes.empty()) {
          closest.coverage.require_settlement(TensorFact::kDtype);
          tensor_mismatch(&closest.coverage.unresolved, "dtype", "unspecified", choice(dtypes));
        }
        if (select_rank && !ranks.empty()) {
          closest.coverage.require_settlement(TensorFact::kRank);
          tensor_mismatch(&closest.coverage.unresolved, "rank", "unspecified", choice(ranks));
        }
        if (select_layout && !layouts.empty()) {
          closest.coverage.require_settlement(TensorFact::kAxisLayout);
          tensor_mismatch(
              &closest.coverage.unresolved, "axis_layout", "unspecified", choice(layouts));
        }
        if (closest.coverage.unresolved.empty()) {
          closest.coverage.require_settlement(select_dtype ? TensorFact::kDtype
                                                           : TensorFact::kRank);
          tensor_mismatch(&closest.coverage.unresolved,
                          select_dtype ? "dtype" : "rank",
                          "unspecified",
                          "a value the binding selects");
        }
        closest.form = consumer_count;
      }
    }
  }
}

[[nodiscard]] TensorCoverage report_tensor_coverage(bool has_alternatives,
                                                    std::size_t consumer_count,
                                                    std::span<const CoverageAtom> atoms,
                                                    std::span<const Closest> closest_by_atom) {
  TensorCoverage result;
  for (std::size_t index = 0U; index < atoms.size(); ++index) {
    const auto& atom = atoms[index];
    const auto& [closest, closest_form] = closest_by_atom[index];
    if (closest.outcome == TensorCoverageOutcome::kSatisfied) {
      continue;
    }
    // Name the uncovered producer form and the consumer form that came closest to admitting it.
    const std::string prefix = !has_alternatives ? "" : fmt::format("alternative[{}].", atom.form);
    const std::string accepted =
        consumer_count > 1U && closest_form < consumer_count
            ? fmt::format(" (closest accepted alternative[{}] of {})", closest_form, consumer_count)
            : "";
    const bool incompatible = closest.outcome == TensorCoverageOutcome::kIncompatible;
    auto& reported = incompatible ? result.incompatible : result.unresolved;
    if (!incompatible) {
      for (const auto choice : closest.unresolved_fact_choices)
        result.require_settlement(static_cast<TensorFact>(choice));
    }
    for (const auto& mismatch : incompatible ? closest.incompatible : closest.unresolved) {
      // Atoms differing only in an unrelated fact repeat the same mismatch; report it once.
      const std::string field = prefix + mismatch.field;
      const std::string required = mismatch.required + accepted;
      if (std::ranges::none_of(reported, [&](const DiagnosticMismatch& existing) {
            return existing.field == field && existing.provided == mismatch.provided &&
                   existing.required == required;
          })) {
        tensor_mismatch(&reported, field.c_str(), mismatch.provided, required);
      }
    }
  }
  result.outcome = !result.incompatible.empty() ? TensorCoverageOutcome::kIncompatible
                   : !result.unresolved.empty() ? TensorCoverageOutcome::kUnresolved
                                                : TensorCoverageOutcome::kSatisfied;
  return result;
}

}  // namespace

[[nodiscard]] TensorCoverage evaluate_tensor_coverage(const TensorContractFacts& producer,
                                                      const TensorContractFacts& consumer) {
  if (producer.alternatives.empty() && consumer.alternatives.empty() && producer.dtypes.empty() &&
      producer.rank_mask == 0U) {
    return evaluate_tensor_form_coverage(producer, consumer);
  }
  std::vector<TensorContractFacts> producer_forms;
  if (producer.alternatives.empty()) {
    producer_forms.push_back(producer);
  } else {
    for (const auto& form : producer.alternatives) {
      producer_forms.push_back(tensor_alternative_facts(form));
      // A pending preserved rank stays pending in every form; each form's bound only limits it.
      producer_forms.back().rank_open = producer.rank_open;
      producer_forms.back().pending = producer.pending;
    }
  }
  std::vector<TensorContractFacts> consumer_forms;
  if (consumer.alternatives.empty()) {
    consumer_forms.push_back(consumer);
  } else {
    for (const auto& form : consumer.alternatives) {
      consumer_forms.push_back(tensor_alternative_facts(form));
    }
  }

  const auto atoms = expand_tensor_atoms(producer_forms, consumer_forms, producer.pending);
  if (!atoms)
    return tensor_coverage_checker_limit();
  if (atoms->empty()) {
    TensorCoverage result;
    result.outcome = TensorCoverageOutcome::kIncompatible;
    tensor_mismatch(&result.incompatible,
                    "alternatives",
                    "no form within the binding envelope",
                    "a form compatible with the consumer");
    return result;
  }
  std::vector<Closest> closest;
  closest.reserve(atoms->size());
  for (const auto& atom : *atoms)
    closest.push_back(closest_consumer_form(atom, producer_forms, consumer_forms));
  if ((tensor_facts_settled_by_binding(producer.pending) &
       static_cast<std::uint32_t>(TensorFact::kRank)) == 0U)
    resolve_open_rank_atoms(*atoms, closest, consumer_forms.size());
  resolve_binding_selections(producer.pending, *atoms, closest, consumer_forms.size());
  return report_tensor_coverage(
      !producer.alternatives.empty(), consumer_forms.size(), *atoms, closest);
}

}  // namespace holoscan::detail
