/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "tensor_fact_preservation.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <holoscan/core/diagnostic.hpp>
#include <holoscan/core/tensor_contract.hpp>

#include "core/schema_field_comparison.hpp"
#include "core/tensor_boundary_representation.hpp"
#include "core/tensor_contract_comparison.hpp"
#include "core/tensor_contract_origins.hpp"
#include "core/tensor_contract_resolution_internal.hpp"
#include "core/tensor_preservation_default.hpp"
#include "physical_plan_lowering_internal.hpp"
#include "snapshot_lookup.hpp"

namespace holoscan::detail {
namespace {

[[nodiscard]] TensorCoverage preservation_checker_limit(const char* field,
                                                        std::string_view provided,
                                                        std::string_view required) {
  TensorCoverage result{.outcome = TensorCoverageOutcome::kCheckerLimit};
  tensor_mismatch(&result.unresolved, field, provided, required);
  return result;
}

[[nodiscard]] bool preserves(const PortRecord& port, TensorFact fact) noexcept {
  return contains_tensor_facts(static_cast<TensorFact>(port.setup.preserved_tensor_facts), fact);
}

// The effective contract lives in the Graph override when one exists, otherwise in setup.
[[nodiscard]] std::optional<TensorContractRecord>& contract_slot(PortRecord& port) noexcept {
  return port.graph_override.tensor_contract ? port.graph_override.tensor_contract
                                             : port.setup.tensor_contract;
}

[[nodiscard]] std::optional<TensorRepresentation>& layout_slot(PortRecord& port) noexcept {
  return port.graph_override.tensor_contract ? port.graph_override.tensor_layout
                                             : port.setup.tensor_layout;
}

// A producer's evidence is its effective contract, or its bare layout when it declares only that.
[[nodiscard]] std::optional<TensorContractRecord> producer_evidence(
    const GraphSnapshotData& snapshot, const PortRecord& producer) {
  for (const auto& topic : snapshot.external_topics) {
    if (topic.imported && topic.tensor &&
        resolve_interface_port(snapshot, topic.graph_port) == producer.id) {
      const auto& boundary = *topic.tensor;
      return TensorContractRecord{
          .role = TensorContractRole::kOutput,
          .representation = tensor_boundary_representation(boundary),
          .max_rank = boundary.max_rank,
          .max_byte_span = boundary.max_byte_span,
          .axes = boundary.axes,
          .origins = boundary.origins,
      };
    }
  }
  auto contract = resolve_output_tensor_contract(producer.setup.tensor_contract,
                                                 producer.graph_override.tensor_contract);
  if (contract) {
    // The setup rank bound limits a fact learned at Discover; it does not promise every rank.
    // Preserve that missing-evidence meaning even where the binding itself cannot travel.
    if (!contract->representation.rank &&
        (tensor_facts_settled_by_binding(producer.setup.lifecycle_tensor_facts) &
         static_cast<std::uint32_t>(TensorFact::kRank)) != 0U) {
      contract->origins.rank = TensorContractValueOrigin::kPropagatedFromInput;
    }
    return contract;
  }
  const auto& layout = producer.graph_override.tensor_layout ? producer.graph_override.tensor_layout
                                                             : producer.setup.tensor_layout;
  if (!layout) {
    return std::nullopt;
  }
  return TensorContractRecord{.role = TensorContractRole::kOutput, .representation = *layout};
}

// The preserved facts an output passes through unbound because the producer binds them, or binds
// a fact they depend on, during a lifecycle stage. A bound layout fixes the rank and bound bounds
// narrow it. A binding that selects among the producer's forms also selects every fact that varies
// across them, so a rank-only relay of a family whose dtype is bound still waits for that choice.
[[nodiscard]] std::uint32_t inherited_lifecycle_facts(
    const GraphSnapshotData& snapshot, const PortRecord& output, const PortRecord& producer,
    std::span<const VertexProcessPlacementPlanRecord> process_placements) {
  if (process_group_for(process_placements, producer.owner) !=
      process_group_for(process_placements, output.owner)) {
    return 0U;
  }
  std::uint32_t pending = tensor_facts_settled_by_binding(producer.setup.lifecycle_tensor_facts);
  if (pending == 0U) {
    return 0U;
  }
  if (const auto evidence = producer_evidence(snapshot, producer);
      evidence && evidence->alternatives.size() > 1U) {
    pending |= static_cast<std::uint32_t>(kLifecycleBindableTensorFacts);
  }
  return pending & output.setup.preserved_tensor_facts;
}

// Graph composition admits one producer per input; a projected schema field is not propagated.
[[nodiscard]] const PortRecord* single_producer(const GraphSnapshotData& snapshot,
                                                const PortRecord& input) {
  const PortRecord* producer = nullptr;
  for (const auto& edge : snapshot.edges) {
    if (resolve_interface_port(snapshot, edge.target) != input.id) {
      continue;
    }
    const auto* source = find_port(snapshot, resolve_interface_port(snapshot, edge.source));
    if (source == nullptr || edge.tensor_projection || producer != nullptr) {
      return nullptr;
    }
    producer = source;
  }
  return producer;
}

// Name a rank fact that contradicts another fact of the same form, so no Tensor can satisfy both.
[[nodiscard]] std::optional<DiagnosticMismatch> contradictory_rank(
    const TensorRepresentation& representation, const std::uint32_t rank_mask,
    const std::optional<std::uint32_t>& max_rank, const std::size_t axes,
    const std::string& prefix) {
  const auto contradicts = [&](const std::uint32_t rank) {
    return (max_rank && rank > *max_rank) || rank < axes;
  };
  const auto limits = [&]() {
    std::string text = max_rank ? fmt::format("rank <= {}", *max_rank) : std::string{};
    if (axes != 0U) {
      text += fmt::format("{}rank >= {} (axis bounds)", text.empty() ? "" : " and ", axes);
    }
    return text;
  };
  if (representation.rank && contradicts(*representation.rank)) {
    return DiagnosticMismatch{prefix + "rank", std::to_string(*representation.rank), limits()};
  }
  for (std::uint32_t rank = 0U; rank < 32U; ++rank) {
    if (((rank_mask >> rank) & 1U) != 0U && contradicts(rank)) {
      return DiagnosticMismatch{prefix + "rank", tensor_rank_set_name(rank_mask), limits()};
    }
  }
  return std::nullopt;
}

// Name an axis layout whose rank differs from the exact rank beside it.
[[nodiscard]] std::optional<DiagnosticMismatch> contradictory_axis_layout(
    const TensorRepresentation& representation, const std::string& prefix,
    const std::uint32_t rank_mask = 0U) {
  if (!representation.axis_layout) {
    return std::nullopt;
  }
  const auto rank = tensor_axis_layout_rank(*representation.axis_layout);
  if (rank_mask != 0U && (rank >= 32U || ((rank_mask >> rank) & 1U) == 0U)) {
    return DiagnosticMismatch{prefix + "axis_layout",
                              tensor_axis_layout_name(*representation.axis_layout),
                              tensor_rank_set_name(rank_mask)};
  }
  if (representation.rank && rank != *representation.rank) {
    return DiagnosticMismatch{prefix + "axis_layout",
                              tensor_axis_layout_name(*representation.axis_layout),
                              fmt::format("rank {}", *representation.rank)};
  }
  return std::nullopt;
}

[[nodiscard]] std::optional<DiagnosticMismatch> contradictory_rank(
    const TensorContractRecord& contract) {
  if (contract.alternatives.empty()) {
    if (auto found = contradictory_axis_layout(contract.representation, {})) {
      return found;
    }
    return contradictory_rank(
        contract.representation, 0U, contract.max_rank, contract.axes.size(), {});
  }
  for (std::size_t index = 0U; index < contract.alternatives.size(); ++index) {
    const auto& form = contract.alternatives[index];
    if (auto layout = contradictory_axis_layout(
            form.representation, fmt::format("alternative[{}].", index), form.rank_mask)) {
      return layout;
    }
    auto found = contradictory_rank(form.representation,
                                    form.rank_mask,
                                    form.max_rank,
                                    form.axes.size(),
                                    fmt::format("alternative[{}].", index));
    if (found) {
      return found;
    }
  }
  return std::nullopt;
}

// Exact forms can express ranks beyond the mask width. Bound expansion before constructing them
// so removing axis bounds never loses the lower endpoint of the preserved rank interval.
[[nodiscard]] expected<TensorContractRecord, TensorCoverage> rank_domain_evidence(
    TensorContractRecord evidence) {
  auto projected = project_tensor_rank_domains(std::move(evidence));
  if (!projected) {
    TensorCoverage limited{.outcome = TensorCoverageOutcome::kCheckerLimit};
    tensor_mismatch(&limited.unresolved,
                    "rank",
                    "unrepresentable preserved rank domain",
                    fmt::format("at most {} forms", kTensorCoverageComparisonBudget));
    return make_unexpected(std::move(limited));
  }
  return std::move(*projected);
}

// Replace each axis layout the output maps with the layout it emits instead. Mappings keep the
// rank, so the rest of each form still holds.
void map_axis_layouts(TensorContractRecord& evidence,
                      const std::vector<TensorAxisLayoutMapping>& mappings) {
  const auto map = [&](std::optional<TensorAxisLayout>& layout) {
    if (!layout) {
      return;
    }
    const auto found = std::ranges::find(mappings, *layout, &TensorAxisLayoutMapping::from);
    if (found != mappings.end()) {
      layout = found->to;
    }
  };
  map(evidence.representation.axis_layout);
  for (auto& form : evidence.alternatives) {
    map(form.representation.axis_layout);
  }
}

// The evidence an output receives for the facts it preserves from a producer.
[[nodiscard]] expected<std::optional<TensorContractRecord>, TensorCoverage> preserved_evidence(
    const GraphSnapshotData& snapshot, const PortRecord& output, const PortRecord& producer) {
  auto evidence = producer_evidence(snapshot, producer);
  if (evidence && preserves(output, TensorFact::kRank) && !preserves(output, TensorFact::kBounds)) {
    auto projected = rank_domain_evidence(std::move(*evidence));
    if (!projected) {
      return make_unexpected(std::move(projected.error()));
    }
    evidence = std::move(*projected);
  }
  if (evidence && preserves(output, TensorFact::kAxisLayout)) {
    map_axis_layouts(*evidence, output.setup.preserved_axis_layouts);
  }
  return evidence;
}

// An axis layout fixes the rank, so a form that gains one without an exact rank gains that rank.
void derive_axis_layout_rank(TensorRepresentation& representation, std::uint32_t& rank_mask,
                             std::optional<std::uint32_t>& max_rank,
                             TensorContractValueOrigin* origin) {
  if (!representation.axis_layout || representation.rank) {
    return;
  }
  const std::uint32_t rank = tensor_axis_layout_rank(*representation.axis_layout);
  if (rank_mask != 0U && (rank >= 32U || ((rank_mask >> rank) & 1U) == 0U)) {
    return;  // Left for the contradiction check against the remaining rank set.
  }
  representation.rank = rank;
  rank_mask = 0U;
  if (!max_rank) {
    max_rank = rank;
  }
  if (origin != nullptr) {
    *origin = TensorContractValueOrigin::kDerivedAxisLayout;
  }
}

// Intersect each complete declaration with the upstream facts it preserves. A summary cannot
// stand in for its alternatives: it omits precisely the facts those alternatives distinguish.
[[nodiscard]] expected<std::vector<TensorAlternativeRecord>, TensorCoverage>
compose_preserved_forms(const PortRecord& output, const TensorContractRecord& declared,
                        const TensorContractRecord& evidence) {
  auto narrowed =
      narrow_preserved_tensor_contract(declared, evidence, output.setup.preserved_tensor_facts, {});
  if (!narrowed) {
    TensorCoverage rejected{.outcome = narrowed.error().code == ErrorCode::kResourceExhausted
                                           ? TensorCoverageOutcome::kCheckerLimit
                                           : TensorCoverageOutcome::kIncompatible};
    auto& mismatches = rejected.outcome == TensorCoverageOutcome::kCheckerLimit
                           ? rejected.unresolved
                           : rejected.incompatible;
    tensor_mismatch(&mismatches,
                    "alternatives",
                    narrowed.error().message,
                    "a bounded intersection with the complete output declaration");
    return make_unexpected(std::move(rejected));
  }
  if (!narrowed->alternatives.empty())
    return std::move(narrowed->alternatives);
  return std::vector{TensorAlternativeRecord{.representation = narrowed->representation,
                                             .max_rank = narrowed->max_rank,
                                             .max_byte_span = narrowed->max_byte_span,
                                             .axes = std::move(narrowed->axes)}};
}

// One rank origin marks a whole contract pending. When preserving a family leaves some forms'
// ranks pending while the producer resolved others' rank ranges, restate each resolved range as
// one form per rank it admits, so coverage reads those forms as known ranks rather than one
// unknown rank within a bound.
[[nodiscard]] expected<TensorContractRecord, TensorCoverage> state_resolved_rank_ranges(
    TensorContractRecord evidence) {
  std::vector<TensorAlternativeRecord> stated;
  for (auto& form : evidence.alternatives) {
    const std::size_t lowest = std::max<std::size_t>(form.min_rank, form.axes.size());
    const bool expand = !form.representation.rank && form.rank_mask == 0U && form.max_rank &&
                        lowest <= *form.max_rank;
    // Count every appended form, kept or restated, before growing the family.
    const std::uint64_t count = form.rank_mask != 0U ? std::popcount(form.rank_mask)
                                : expand             ? std::uint64_t{*form.max_rank} - lowest + 1U
                                                     : 1U;
    if (count > kTensorCoverageComparisonBudget - stated.size()) {
      return make_unexpected(preservation_checker_limit(
          "rank",
          "resolved rank interval exceeds the preserved-form budget",
          fmt::format("at most {} forms", kTensorCoverageComparisonBudget)));
    }
    if (form.rank_mask != 0U) {
      const auto mask = form.rank_mask;
      form.rank_mask = 0U;
      for (std::uint32_t rank = 0U; rank < 32U; ++rank) {
        if ((mask & (1U << rank)) != 0U) {
          form.representation.rank = rank;
          stated.push_back(form);
        }
      }
      continue;
    }
    if (!expand) {
      stated.push_back(std::move(form));
      continue;
    }
    for (std::uint64_t rank = lowest; rank <= *form.max_rank; ++rank) {
      form.representation.rank = static_cast<std::uint32_t>(rank);
      stated.push_back(form);
    }
  }
  set_tensor_contract_forms(evidence, std::move(stated));
  return evidence;
}

struct CopiedTensorFacts {
  std::uint32_t facts{};
  bool max_rank{};
  bool max_byte_span{};

  void merge(const CopiedTensorFacts& other) noexcept {
    facts |= other.facts;
    max_rank = max_rank || other.max_rank;
    max_byte_span = max_byte_span || other.max_byte_span;
  }
  [[nodiscard]] bool contains(TensorFact fact) const noexcept {
    return (facts & static_cast<std::uint32_t>(fact)) != 0U;
  }
};

// Rank and axis-implied rank have path-specific authority; the other fact copies are identical.
template <typename Target, typename Source>
[[nodiscard]] CopiedTensorFacts copy_preserved_facts(Target& target, const Source& source,
                                                     std::uint32_t facts) {
  CopiedTensorFacts stated;
  const auto copy = [&](TensorFact fact, auto& to, const auto& from) {
    if ((facts & static_cast<std::uint32_t>(fact)) != 0U && from) {
      to = from;
      stated.facts |= static_cast<std::uint32_t>(fact);
    }
  };
  copy(TensorFact::kMemoryKind,
       target.representation.memory_kind,
       source.representation.memory_kind);
  if constexpr (requires {
                  source.dtype_count;
                  target.dtype_count;
                }) {
    if ((facts & static_cast<std::uint32_t>(TensorFact::kDtype)) != 0U &&
        (source.representation.dtype || source.dtype_count != 0U)) {
      target.representation.dtype = source.representation.dtype;
      target.dtype_storage = source.dtype_storage;
      target.dtype_count = source.dtype_count;
      stated.facts |= static_cast<std::uint32_t>(TensorFact::kDtype);
    }
  } else {
    copy(TensorFact::kDtype, target.representation.dtype, source.representation.dtype);
  }
  copy(TensorFact::kStrides, target.representation.strides, source.representation.strides);
  copy(TensorFact::kAxisLayout,
       target.representation.axis_layout,
       source.representation.axis_layout);
  if ((facts & static_cast<std::uint32_t>(TensorFact::kBounds)) != 0U) {
    if (source.max_rank)
      target.max_rank = source.max_rank;
    if (source.max_byte_span)
      target.max_byte_span = source.max_byte_span;
    stated.max_rank = source.max_rank.has_value();
    stated.max_byte_span = source.max_byte_span.has_value();
    if (!source.axes.empty()) {
      target.axes = source.axes;
    }
  }
  return stated;
}

// Each preserved fact the producer states passes through unchanged, never intersected with what the
// preserving operator accepts, so an out-of-family producer stays visible downstream. A preserved
// fact the producer leaves unstated keeps what the output itself declares about it, such as an
// application assertion, so every emit is still checked against that declaration.
// One pass per evidence shape keeps each fact's stated and unstated cases side by side.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
[[nodiscard]] expected<TensorContractRecord, TensorCoverage> propagate(
    const PortRecord& output, const std::optional<TensorContractRecord>& declared,
    const TensorContractRecord& evidence) {
  constexpr auto kPropagated = TensorContractValueOrigin::kPropagatedFromInput;
  TensorContractRecord result =
      declared.value_or(TensorContractRecord{.role = TensorContractRole::kOutput});
  const auto facts = output.setup.preserved_tensor_facts;
  const bool rank = preserves(output, TensorFact::kRank);
  constexpr auto kBounds = static_cast<std::uint32_t>(TensorFact::kBounds);
  CopiedTensorFacts stated;
  // Whether some form's rank is a range the producer resolved, or one still awaiting its own
  // producer. Coverage reads a pending rank as one value within its bound, so a resolved range
  // must not be left marked pending.
  bool resolved_range = false;
  bool pending_rank = false;
  if (!evidence.alternatives.empty()) {
    const TensorAlternativeRecord own{
        .representation = result.representation,
        .max_rank = result.max_rank,
        .max_byte_span = result.max_byte_span,
        .axes = result.axes,
    };
    const auto origins = result.origins;
    bool stated_rank = false;
    result.alternatives.clear();
    for (const auto& upstream : evidence.alternatives) {
      TensorAlternativeRecord form = own;
      const auto copied = copy_preserved_facts(form, upstream, facts & ~kBounds);
      stated.merge(copied);
      if (rank && (upstream.representation.rank || upstream.rank_mask != 0U || upstream.max_rank)) {
        form.representation.rank = upstream.representation.rank;
        form.rank_mask = upstream.rank_mask;
        form.min_rank = std::max(form.min_rank, upstream.min_rank);
        if (!form.max_rank) {
          form.max_rank = upstream.max_rank;
        }
        stated_rank = true;
        if (!form.representation.rank) {
          (tensor_rank_pending(evidence) ? pending_rank : resolved_range) = true;
        }
      } else if (rank && !form.representation.rank) {
        pending_rank = true;
      }
      if (copied.contains(TensorFact::kAxisLayout)) {
        derive_axis_layout_rank(form.representation, form.rank_mask, form.max_rank, nullptr);
      }
      stated.merge(copy_preserved_facts(form, upstream, facts & kBounds));
      result.alternatives.push_back(std::move(form));
    }
    result.origins = origins;
    set_tensor_contract_forms(result, std::move(result.alternatives));
    if (stated_rank) {
      // As for a single form, a resolved rank range is ordinary evidence with no rank origin.
      result.origins.rank =
          resolved_range && !pending_rank ? TensorContractValueOrigin::kAbsent : kPropagated;
    }
  } else {
    const auto copied = copy_preserved_facts(result, evidence, facts & ~kBounds);
    stated.merge(copied);
    if (rank) {
      // An exact rank or a rank range from the producer resolves the rank. Without either, an
      // exact rank the output declares stands; otherwise the rank stays pending and the output's
      // own rank bound still only limits it.
      if (evidence.representation.rank) {
        result.representation.rank = evidence.representation.rank;
        if (!result.max_rank) {
          result.max_rank = std::max(*evidence.representation.rank, 1U);
        }
        result.origins.rank = kPropagated;
      } else if (result.representation.rank) {
        // Preservation conflicts already proved that the producer's rank range admits it.
      } else if (evidence.max_rank && !tensor_rank_pending(evidence)) {
        result.max_rank = evidence.max_rank;
        result.origins.max_rank = kPropagated;
        result.origins.rank = TensorContractValueOrigin::kAbsent;
      } else {
        if (evidence.max_rank && (!result.max_rank || *evidence.max_rank < *result.max_rank)) {
          result.max_rank = evidence.max_rank;
          result.origins.max_rank = kPropagated;
        }
        result.origins.rank = kPropagated;
      }
    }
    if (copied.contains(TensorFact::kAxisLayout)) {
      for (auto& form : result.alternatives) {
        form.representation.axis_layout = evidence.representation.axis_layout;
        derive_axis_layout_rank(form.representation, form.rank_mask, form.max_rank, nullptr);
      }
      std::uint32_t no_rank_set = 0U;
      derive_axis_layout_rank(
          result.representation, no_rank_set, result.max_rank, &result.origins.rank);
    }
    stated.merge(copy_preserved_facts(result, evidence, facts & kBounds));
  }
  const auto mark = [](bool copied, TensorContractValueOrigin& origin) {
    if (copied)
      origin = kPropagated;
  };
  mark(stated.contains(TensorFact::kMemoryKind), result.origins.memory_kind);
  mark(stated.contains(TensorFact::kDtype), result.origins.dtype);
  mark(stated.contains(TensorFact::kStrides), result.origins.strides);
  mark(stated.contains(TensorFact::kAxisLayout), result.origins.axis_layout);
  mark(stated.max_rank, result.origins.max_rank);
  mark(stated.max_byte_span, result.origins.max_byte_span);
  if (!evidence.alternatives.empty() || (declared && !declared->alternatives.empty())) {
    std::optional<TensorContractRecord> rank_evidence;
    if (resolved_range && pending_rank) {
      auto ranks = state_resolved_rank_ranges(evidence);
      if (!ranks)
        return make_unexpected(std::move(ranks).error());
      rank_evidence = std::move(*ranks);
    }
    auto composed = compose_preserved_forms(
        output,
        declared.value_or(TensorContractRecord{.role = TensorContractRole::kOutput}),
        rank_evidence ? *rank_evidence : evidence);
    if (!composed)
      return make_unexpected(std::move(composed).error());
    set_tensor_contract_forms(result, std::move(*composed));
  }
  return result;
}

// Preserving a fact passes the producer's value through, so the output's own declaration of that
// fact, or an application assertion about it, must already admit every value the producer may
// emit. Retain the complete proof outcome, including missing evidence and checker limits.
[[nodiscard]] TensorCoverage preservation_conflicts(
    const PortRecord& output, const std::optional<TensorContractRecord>& declared,
    const TensorContractRecord& evidence, const std::uint32_t pending) {
  if (!declared) {
    return {};
  }
  const auto facts = static_cast<TensorFact>(output.setup.preserved_tensor_facts);
  auto provided = preserved_tensor_facts_only(evidence, facts);
  auto required_facts = facts;
  if (preserves(output, TensorFact::kAxisLayout) && !preserves(output, TensorFact::kRank)) {
    required_facts = required_facts | TensorFact::kRank;
    // A stated layout proves its own rank even when kRank is not independently preserved.
    // Keep the original declared rank families in the requirement, including their masks.
    const auto derive = [](TensorRepresentation& representation) {
      representation.rank =
          representation.axis_layout
              ? std::optional{tensor_axis_layout_rank(*representation.axis_layout)}
              : std::nullopt;
    };
    if (!provided)
      return TensorCoverage{.outcome = TensorCoverageOutcome::kCheckerLimit};
    derive(provided->representation);
    for (auto& form : provided->alternatives) {
      derive(form.representation);
    }
  }
  auto required = preserved_tensor_facts_only(*declared, required_facts);
  if (!provided || !required) {
    TensorCoverage limited{.outcome = TensorCoverageOutcome::kCheckerLimit};
    tensor_mismatch(&limited.unresolved,
                    "rank",
                    "unrepresentable preserved rank domain",
                    fmt::format("at most {} forms", kTensorCoverageComparisonBudget));
    return limited;
  }
  auto provided_facts = tensor_contract_facts(*provided);
  provided_facts.pending = pending;
  return evaluate_tensor_coverage(provided_facts, tensor_contract_facts(*required));
}

[[nodiscard]] PlanLoweringDiagnostic preservation_diagnostic(const GraphSnapshotData& snapshot,
                                                             const PortRecord& output,
                                                             const PortRecord& input,
                                                             const PortRecord& producer,
                                                             TensorMismatches mismatches) {
  std::string conflicting;
  for (const auto& mismatch : mismatches) {
    conflicting += conflicting.empty() ? "" : ", ";
    conflicting += mismatch.field;
  }
  std::string provided = fmt::format("facts of {} preserved from {} (conflicting: {})",
                                     diagnostic_port_label(snapshot, producer.id),
                                     diagnostic_port_label(snapshot, input.id),
                                     conflicting);
  // Facts an application override supplied are trusted claims; name where they came from.
  const auto& asserted = output.graph_override.tensor_contract;
  const auto& origins = asserted ? asserted->origins : TensorContractOrigins{};
  constexpr auto kAsserted = TensorContractValueOrigin::kApplicationAssertion;
  if (any_origin_is(origins, kAsserted)) {
    provided += " (application-declared on " + diagnostic_port_label(snapshot, output.id) + ")";
  }
  DiagnosticDetail detail{
      .operation = DiagnosticOperation::kCompile,
      .error = Error{ErrorCode::kIncompatible,
                     "a preserved Tensor fact contradicts the output's own declaration; the "
                     "producer may emit a value the output promises never to emit"},
      .mismatches = std::move(mismatches),
  };
  return PlanLoweringDiagnostic{
      .token = std::string{kPortContractPreservationConflict},
      .source = DiagnosticSource{.graph_generation = snapshot.generation,
                                 .vertex = output.owner,
                                 .port = PortId{output.id.value}},
      .json_pointer = "/ports/" + std::to_string(output.id.value) + "/tensor_contract",
      .required = "the output's declared Tensor facts",
      .provided = std::move(provided),
      .detail = std::move(detail),
  };
}

[[nodiscard]] PlanLoweringDiagnostic preservation_limit_diagnostic(
    const GraphSnapshotData& snapshot, const PortRecord& output, const PortRecord& input,
    const PortRecord& producer, TensorMismatches mismatches) {
  auto diagnostic =
      preservation_diagnostic(snapshot, output, input, producer, std::move(mismatches));
  diagnostic.token = kPortContractCheckerLimit;
  diagnostic.required =
      fmt::format("at most {} preserved form comparisons", kTensorCoverageComparisonBudget);
  diagnostic.detail->error = Error{ErrorCode::kResourceExhausted,
                                   "preserved Tensor facts exceed the bounded proof budget"};
  return diagnostic;
}

// The values an output emits for the values it receives on a preserved field.
[[nodiscard]] std::uint64_t mapped_field_values(std::uint64_t received,
                                                const SchemaFieldPreservationRecord& preserved) {
  std::uint64_t emitted = 0U;
  for (std::uint32_t value = 0U; value <= kMaximumSchemaFieldValue; ++value) {
    const std::uint64_t bit = std::uint64_t{1U} << value;
    if ((received & bit) == 0U) {
      continue;
    }
    const auto mapping =
        std::ranges::find(preserved.mappings, value, &SchemaFieldValueMapping::from);
    emitted |= mapping != preserved.mappings.end() ? mapping->to : bit;
  }
  return emitted;
}

[[nodiscard]] const PortRecord* preserved_field_input(const GraphSnapshotData& snapshot,
                                                      const PortRecord& output) noexcept {
  if (output.setup.preserved_fields.empty()) {
    return nullptr;
  }
  return find_owned_port(
      snapshot, output.owner, PortDirection::kInput, output.setup.preserves_input);
}

[[nodiscard]] PlanLoweringDiagnostic field_preservation_diagnostic(
    const GraphSnapshotData& snapshot, const PortRecord& output, const PortRecord& input,
    const PortRecord& producer, TensorMismatches mismatches) {
  std::string conflicting;
  for (const auto& mismatch : mismatches) {
    conflicting += conflicting.empty() ? "" : ", ";
    conflicting += mismatch.field;
  }
  return PlanLoweringDiagnostic{
      .token = std::string{kPortContractPreservationConflict},
      .source = DiagnosticSource{.graph_generation = snapshot.generation,
                                 .vertex = output.owner,
                                 .port = PortId{output.id.value}},
      .json_pointer = "/ports/" + std::to_string(output.id.value) + "/field_constraints",
      .required = "the output's asserted field values",
      .provided = fmt::format("values of {} preserved from {} (conflicting: {}) "
                              "(application-declared on {})",
                              diagnostic_port_label(snapshot, producer.id),
                              diagnostic_port_label(snapshot, input.id),
                              conflicting,
                              diagnostic_port_label(snapshot, output.id)),
      .detail =
          DiagnosticDetail{
              .operation = DiagnosticOperation::kCompile,
              .error = Error{ErrorCode::kIncompatible,
                             "a preserved field value contradicts the application's assertion "
                             "about the output; the producer may emit a value the output "
                             "promises never to emit"},
              .mismatches = std::move(mismatches),
          },
  };
}

// Resolve one preserving output without changing the fixed-point state. A failed proof leaves
// the declaration intact; its caller chooses the diagnostic for one checker-limit exit.
struct ResolvedPreservation {
  std::optional<TensorContractRecord> contract;
  bool propagated{};
};

[[nodiscard]] expected<ResolvedPreservation, TensorCoverage> resolve_preserving_output(
    const GraphSnapshotData& snapshot, const PortRecord& output, const PortRecord* producer,
    const std::optional<TensorContractRecord>& declared, std::uint32_t inherited) {
  if (producer == nullptr)
    return ResolvedPreservation{.contract = declared};
  auto projected = preserved_evidence(snapshot, output, *producer);
  if (!projected)
    return make_unexpected(std::move(projected).error());
  if (!*projected)
    return ResolvedPreservation{.contract = declared};
  const auto& evidence = **projected;
  auto coverage = preservation_conflicts(output, declared, evidence, inherited);
  if (coverage.outcome == TensorCoverageOutcome::kCheckerLimit)
    return make_unexpected(std::move(coverage));
  auto conflicts = coverage.outcome == TensorCoverageOutcome::kIncompatible
                       ? std::move(coverage.incompatible)
                       : TensorMismatches{};
  auto propagated = propagate(output, declared, evidence);
  // A pending binding remains bounded by the output's own declaration.
  if (propagated && inherited != 0U && declared) {
    auto narrowed = narrow_preserved_tensor_contract(*propagated, *declared, inherited, {});
    if (!narrowed && narrowed.error().code == ErrorCode::kResourceExhausted) {
      propagated = make_unexpected(preservation_checker_limit(
          "alternatives",
          "excessive distinct intersections",
          fmt::format("at most {} form comparisons", kTensorCoverageComparisonBudget)));
    } else {
      propagated = narrowed ? std::move(*narrowed) : *declared;
    }
  }
  if (!propagated && propagated.error().outcome == TensorCoverageOutcome::kCheckerLimit)
    return make_unexpected(std::move(propagated).error());
  if (!propagated && conflicts.empty())
    conflicts = propagated.error().incompatible;
  if (auto contradiction =
          propagated && conflicts.empty() ? contradictory_rank(*propagated) : std::nullopt)
    conflicts.push_back(std::move(*contradiction));
  if (!conflicts.empty())
    return make_unexpected(TensorCoverage{.outcome = TensorCoverageOutcome::kIncompatible,
                                          .incompatible = std::move(conflicts)});
  return ResolvedPreservation{.contract = std::move(*propagated), .propagated = true};
}

}  // namespace

bool has_field_preservations(const GraphSnapshotData& snapshot) noexcept {
  return std::any_of(snapshot.ports.begin(), snapshot.ports.end(), [](const PortRecord& port) {
    return !port.setup.preserved_fields.empty();
  });
}

std::vector<PlanLoweringDiagnostic> lower_field_preservations(GraphSnapshotData& snapshot) {
  struct Preservation {
    std::size_t output;
    std::size_t input;
    std::vector<SchemaFieldConstraintRecord> asserted;  // Application assertions, as authored.
    std::optional<PlanLoweringDiagnostic> conflict;
  };
  std::vector<Preservation> preservations;
  for (std::size_t index = 0U; index < snapshot.ports.size(); ++index) {
    const auto& port = snapshot.ports[index];
    const auto* input = preserved_field_input(snapshot, port);
    if (input != nullptr) {
      preservations.push_back({
          .output = index,
          .input = static_cast<std::size_t>(input - snapshot.ports.data()),
          .asserted = port.graph_override.field_constraints,
          .conflict = std::nullopt,
      });
    }
  }
  // Each pass resolves at least one more link of every acyclic chain.
  for (std::size_t pass = 0U; pass <= preservations.size(); ++pass) {
    bool changed = false;
    for (auto& preservation : preservations) {
      auto& output = snapshot.ports[preservation.output];
      const auto& input = snapshot.ports[preservation.input];
      const auto* producer = single_producer(snapshot, input);
      const auto evidence = producer != nullptr ? effective_field_constraints(
                                                      producer->setup, producer->graph_override)
                                                : std::vector<SchemaFieldConstraintRecord>{};
      std::vector<SchemaFieldConstraintRecord> propagated = output.setup.field_constraints;
      std::vector<SchemaFieldConstraintRecord> asserted = preservation.asserted;
      TensorMismatches conflicts;
      for (const auto& preserved : output.setup.preserved_fields) {
        const auto own = std::ranges::find(
            propagated, preserved.field_id, &SchemaFieldConstraintRecord::field_id);
        // A previously propagated result must be refreshed on every fixed-point pass.
        if (preserved.only_if_unstated && own != propagated.end() &&
            own->origin != TensorContractValueOrigin::kPropagatedFromInput)
          continue;
        const auto stated =
            std::ranges::find(evidence, preserved.field_id, &SchemaFieldConstraintRecord::field_id);
        std::erase_if(propagated,
                      [&](const auto& record) { return record.field_id == preserved.field_id; });
        if (stated == evidence.end()) {
          continue;  // An assertion about an unstated field stands as the output's promise.
        }
        const std::uint64_t values = mapped_field_values(stated->values, preserved);
        const auto claim =
            std::ranges::find(asserted, preserved.field_id, &SchemaFieldConstraintRecord::field_id);
        if (claim != asserted.end() && (values & ~claim->values) != 0U) {
          tensor_mismatch(&conflicts,
                          preserved.field_name.c_str(),
                          schema_field_values_name(values & ~claim->values, preserved.value_names),
                          schema_field_values_name(claim->values, claim->value_names));
          continue;
        }
        SchemaFieldConstraintRecord record{
            .field_id = preserved.field_id,
            .values = values,
            .origin = TensorContractValueOrigin::kPropagatedFromInput,
            .field_name = preserved.field_name,
            .value_names = preserved.value_names,
        };
        // The propagated values are at least as narrow as an assertion that admits them.
        if (claim != asserted.end()) {
          *claim = record;
        } else {
          propagated.push_back(std::move(record));
        }
      }
      std::ranges::sort(propagated, {}, &SchemaFieldConstraintRecord::field_id);
      preservation.conflict.reset();
      if (!conflicts.empty()) {
        preservation.conflict =
            field_preservation_diagnostic(snapshot, output, input, *producer, std::move(conflicts));
      }
      if (propagated != output.setup.field_constraints ||
          asserted != output.graph_override.field_constraints) {
        output.setup.field_constraints = std::move(propagated);
        output.graph_override.field_constraints = std::move(asserted);
        changed = true;
      }
    }
    if (!changed) {
      break;
    }
  }
  std::vector<PlanLoweringDiagnostic> diagnostics;
  for (auto& preservation : preservations) {
    if (preservation.conflict) {
      diagnostics.push_back(std::move(*preservation.conflict));
    }
  }
  canonicalize_plan_lowering_diagnostics(diagnostics);
  return diagnostics;
}

bool has_tensor_fact_preservations(const GraphSnapshotData& snapshot) noexcept {
  return std::any_of(snapshot.ports.begin(), snapshot.ports.end(), [](const PortRecord& port) {
    return port.setup.preserved_tensor_facts != 0U || port.setup.preserve_unstated_tensor_facts;
  });
}

const PortRecord* preserved_tensor_input(const GraphSnapshotData& snapshot,
                                         const PortRecord& output) noexcept {
  if (output.setup.preserved_tensor_facts == 0U) {
    return nullptr;
  }
  return find_owned_port(
      snapshot, output.owner, PortDirection::kInput, output.setup.preserves_input);
}

const PortRecord* preserved_tensor_producer(const GraphSnapshotData& snapshot,
                                            const PortRecord& output) {
  const auto* input = preserved_tensor_input(snapshot, output);
  return input != nullptr ? single_producer(snapshot, *input) : nullptr;
}

std::vector<PlanLoweringDiagnostic> lower_tensor_fact_preservations(
    GraphSnapshotData& snapshot,
    std::span<const VertexProcessPlacementPlanRecord> process_placements) {
  struct Preservation {
    std::size_t output;
    std::size_t input;
    std::optional<TensorContractRecord> declared;
    std::optional<PlanLoweringDiagnostic> conflict;
    std::optional<LifecycleStage> own_stage;  // The output's own lifecycle declaration.
    std::uint32_t own_facts;
  };
  std::vector<Preservation> preservations;
  for (std::size_t index = 0U; index < snapshot.ports.size(); ++index) {
    auto& port = snapshot.ports[index];
    if (port.setup.preserve_unstated_tensor_facts) {
      // Resolve once from setup before propagation writes upstream evidence into it.
      port.setup.preserved_tensor_facts |=
          static_cast<std::uint32_t>(default_preserved_tensor_facts(port.setup));
    }
    const auto* input = preserved_tensor_input(snapshot, port);
    if (input == nullptr) {
      continue;
    }
    preservations.push_back({
        .output = index,
        .input = static_cast<std::size_t>(input - snapshot.ports.data()),
        .declared = contract_slot(port),
        .conflict = std::nullopt,
        .own_stage = port.setup.lifecycle_tensor_stage,
        .own_facts = port.setup.lifecycle_tensor_facts,
    });
  }
  // Each pass resolves at least one more link of every acyclic chain, so the number of preserving
  // outputs bounds the passes; facts only ever come from producers, never from consumers.
  for (std::size_t pass = 0U; pass <= preservations.size(); ++pass) {
    bool changed = false;
    for (auto& preservation : preservations) {
      auto& output = snapshot.ports[preservation.output];
      const auto& input = snapshot.ports[preservation.input];
      const auto* producer = single_producer(snapshot, input);
      std::optional<TensorContractRecord> next = preservation.declared;
      preservation.conflict.reset();
      // Facts the producer binds during a lifecycle stage stay unbound here too, so this output's
      // consumers wait for the same binding.
      const std::uint32_t inherited =
          producer != nullptr
              ? inherited_lifecycle_facts(snapshot, output, *producer, process_placements)
              : 0U;
      const std::uint32_t lifecycle_facts = preservation.own_facts | inherited;
      const auto lifecycle_stage = preservation.own_stage ? preservation.own_stage
                                   : inherited != 0U      ? producer->setup.lifecycle_tensor_stage
                                                          : std::nullopt;
      if (output.setup.lifecycle_tensor_facts != lifecycle_facts ||
          output.setup.lifecycle_tensor_stage != lifecycle_stage) {
        output.setup.lifecycle_tensor_facts = lifecycle_facts;
        output.setup.lifecycle_tensor_stage = lifecycle_stage;
        changed = true;
      }
      auto resolved =
          resolve_preserving_output(snapshot, output, producer, preservation.declared, inherited);
      if (!resolved) {
        preservation.conflict =
            resolved.error().outcome == TensorCoverageOutcome::kCheckerLimit
                ? preservation_limit_diagnostic(
                      snapshot, output, input, *producer, resolved.error().mismatches())
                : preservation_diagnostic(
                      snapshot, output, input, *producer, std::move(resolved.error().incompatible));
      } else {
        next = std::move(resolved->contract);
        // Settle the setup's pending rank mark as the effective override is settled.
        auto& setup = output.setup.tensor_contract;
        if (resolved->propagated && next && output.graph_override.tensor_contract && setup &&
            !setup->representation.rank && !next->representation.rank &&
            setup->origins.rank != next->origins.rank) {
          setup->origins.rank = next->origins.rank;
          changed = true;
        }
      }
      auto& slot = contract_slot(output);
      if (slot.has_value() == next.has_value() && (!slot || tensor_contract_equal(*slot, *next))) {
        // Equal facts can still change origin, and a rank that stops being pending changes how
        // consumers, including preserving ones, read its bound.
        if (slot) {
          changed = changed || tensor_rank_pending(*slot) != tensor_rank_pending(*next);
          slot->origins = next->origins;
        }
        continue;
      }
      slot = std::move(next);
      layout_slot(output) =
          slot ? std::optional<TensorRepresentation>{tensor_representation(*slot)} : std::nullopt;
      changed = true;
    }
    if (!changed) {
      break;
    }
  }
  std::vector<PlanLoweringDiagnostic> diagnostics;
  for (auto& preservation : preservations) {
    if (preservation.conflict) {
      diagnostics.push_back(std::move(*preservation.conflict));
    }
  }
  canonicalize_plan_lowering_diagnostics(diagnostics);
  return diagnostics;
}

std::vector<PortContractDerivationPlanRecord> lifecycle_tensor_derivations(
    const GraphSnapshotData& snapshot,
    std::span<const VertexProcessPlacementPlanRecord> process_placements) {
  std::vector<PortContractDerivationPlanRecord> result;
  for (const auto& output : snapshot.ports) {
    const auto* input = preserved_tensor_input(snapshot, output);
    const auto* producer = input != nullptr ? single_producer(snapshot, *input) : nullptr;
    const std::uint32_t inherited =
        producer != nullptr
            ? inherited_lifecycle_facts(snapshot, output, *producer, process_placements)
            : 0U;
    if (inherited == 0U) {
      continue;
    }
    result.push_back(PortContractDerivationPlanRecord{
        .output = PortId{output.id.value},
        .origin = PortId{producer->id.value},
        .stage = producer->setup.lifecycle_tensor_stage.value_or(LifecycleStage::kDiscover),
        .facts = inherited,
        .axis_layouts = preserves(output, TensorFact::kAxisLayout)
                            ? output.setup.preserved_axis_layouts
                            : std::vector<TensorAxisLayoutMapping>{},
    });
  }
  std::ranges::sort(result, {}, [](const auto& row) { return row.output.value(); });
  return result;
}

}  // namespace holoscan::detail
