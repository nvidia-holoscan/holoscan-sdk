/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

#include "compiler/detail/checked_arithmetic.hpp"
#include "compiler/physical_plan_lowering.hpp"
#include "compiler/snapshot_lookup.hpp"
#include "compiler/tensor_fact_preservation.hpp"
#include "core/schema_field_comparison.hpp"
#include "core/tensor_contract_comparison.hpp"
#include "core/tensor_contract_origins.hpp"
#include "core/tensor_contract_resolution_internal.hpp"

namespace holoscan::detail {

inline constexpr std::string_view kTensorOverflow{"PHYSICAL_TENSOR_CAPACITY_OVERFLOW"};
inline constexpr std::string_view kTensorLayoutMismatch{"PHYSICAL_TENSOR_LAYOUT_MISMATCH"};
inline constexpr std::string_view kQueueInvalid{"PHYSICAL_QUEUE_CAPACITY_INVALID"};
inline constexpr std::string_view kServiceInvalid{"PHYSICAL_SERVICE_CONTRACT_INVALID"};
inline constexpr std::string_view kTensorDeviceBindingInvalid{
    "PHYSICAL_TENSOR_DEVICE_BINDING_INVALID"};
inline constexpr std::string_view kTensorProviderUnsupported{
    "PHYSICAL_TENSOR_PROVIDER_UNSUPPORTED"};
inline constexpr std::string_view kSchemaTensorFieldUnbounded{
    "CHANNEL_SCHEMA_TENSOR_FIELD_UNBOUNDED"};
inline constexpr std::string_view kSchemaTensorFieldUnsupportedMemory{
    "CHANNEL_SCHEMA_TENSOR_FIELD_UNSUPPORTED_MEMORY"};
inline constexpr std::string_view kProcessLocalChannelInvalid{"PROCESS_LOCAL_CHANNEL_PLAN_INVALID"};
inline constexpr std::string_view kInlineProviderUnsupported{
    "PHYSICAL_TENSOR_INLINE_PROVIDER_UNSUPPORTED"};
inline constexpr std::string_view kTensorMemoryKindUnresolved{
    "PHYSICAL_TENSOR_MEMORY_KIND_UNRESOLVED"};
inline constexpr std::string_view kTensorProcessGroupUnresolved{
    "PHYSICAL_TENSOR_PROCESS_GROUP_UNRESOLVED"};
inline constexpr std::string_view kResourceCoverInvalid{"PARTITION_RESOURCE_REALIZATION_FAILED"};
inline constexpr std::string_view kPortContractUnresolved{"PORT_CONTRACT_UNRESOLVED"};
inline constexpr std::string_view kPortContractCheckerLimit{"PORT_CONTRACT_CHECKER_LIMIT"};
inline constexpr std::string_view kPortContractRelaxed{"PORT_CONTRACT_RELAXED"};
inline constexpr std::string_view kPortContractFieldMismatch{"PORT_CONTRACT_FIELD_MISMATCH"};
inline constexpr std::string_view kPortContractLifecycleCrossProcessUnsupported{
    "PORT_CONTRACT_LIFECYCLE_CROSS_PROCESS_UNSUPPORTED"};
inline constexpr std::string_view kPortContractPreservationConflict{
    "PORT_CONTRACT_PRESERVATION_CONFLICT"};

inline void reject_physical_plan(PhysicalPlanLoweringResult& output, std::string_view token,
                                 DiagnosticSource source = {}, std::string json_pointer = {},
                                 std::string required = {}, std::string provided = {},
                                 std::optional<DiagnosticDetail> detail = std::nullopt) {
  output.errors.push_back(PhysicalPlanDiagnostic{
      .token = std::string(token),
      .source = source,
      .json_pointer = std::move(json_pointer),
      .required = std::move(required),
      .provided = std::move(provided),
      .detail = std::move(detail),
  });
}

inline DiagnosticDetail physical_edge_detail(const GraphSnapshotData& snapshot,
                                             const PortRecord* source, const PortRecord* target,
                                             std::vector<DiagnosticMismatch> mismatches = {}) {
  DiagnosticDetail detail{
      .operation = DiagnosticOperation::kCompile,
      .error = Error{ErrorCode::kIncompatible, "incompatible connection contract"}};
  const auto path = [&](const PortRecord* port) {
    const auto* owner = port != nullptr ? find_vertex(snapshot, port->owner) : nullptr;
    std::string result;
    if (owner == nullptr) {
      return result;
    }
    const auto* graph = find_graph(snapshot, owner->graph);
    if (graph != nullptr && graph->path) {
      for (const auto& segment : graph->path->segments()) {
        append_percent_encoded_uri_path_segment(result, segment);
      }
    }
    append_percent_encoded_uri_path_segment(result, owner->name);
    return result;
  };
  detail.operator_path = path(target);
  detail.related_operator_path = path(source);
  if (target != nullptr) {
    detail.port_name = target->name;
  }
  if (source != nullptr) {
    const auto* owner = find_vertex(snapshot, source->owner);
    detail.related_source = DiagnosticSource{.graph_generation = snapshot.generation,
                                             .graph = owner != nullptr ? owner->graph : GraphId{},
                                             .vertex = source->owner,
                                             .port = PortId{source->id.value}};
    detail.related_port_name = source->name;
  }
  detail.truncated = mismatches.size() > 16U;
  if (detail.truncated) {
    mismatches.resize(16U);
  }
  detail.mismatches = std::move(mismatches);
  return detail;
}

/// Record a connection whose proof waits for facts bound during a lifecycle stage, when that is
/// what its coverage shows, and return whether it did.
///
/// The producer's envelope may leave unresolved only facts it binds; the consumer's binding only
/// narrows what is already satisfied. Anything else is decided now.
[[nodiscard]] inline bool admit_lifecycle_obligation(PhysicalPlanLoweringResult& output,
                                                     const TensorCoverage& coverage,
                                                     const PortRecord* source,
                                                     const PortRecord* target) {
  const std::uint32_t producer_binds =
      source != nullptr ? source->setup.lifecycle_tensor_facts : 0U;
  const std::uint32_t producer_settles = tensor_facts_settled_by_binding(producer_binds);
  const std::uint32_t consumer_binds =
      target != nullptr ? target->setup.lifecycle_tensor_facts : 0U;
  if ((producer_binds | consumer_binds) == 0U) {
    return false;
  }
  bool producer_pending = false;
  if (coverage.outcome == TensorCoverageOutcome::kUnresolved) {
    producer_pending = coverage.settled_by(producer_settles);
    if (!producer_pending) {
      return false;
    }
  } else if (coverage.outcome != TensorCoverageOutcome::kSatisfied || consumer_binds == 0U) {
    return false;
  }
  const bool consumer_pending = consumer_binds != 0U;
  output.port_contract_obligations.push_back(PortContractObligationPlanRecord{
      .source = PortId{source->id.value},
      .target = PortId{target->id.value},
      .stage = (producer_pending ? source : target)
                   ->setup.lifecycle_tensor_stage.value_or(LifecycleStage::kDiscover),
      .direction = producer_pending && consumer_pending ? PortContractObligationDirection::kBoth
                   : producer_pending                   ? PortContractObligationDirection::kProducer
                                      : PortContractObligationDirection::kConsumer,
      .facts = (producer_pending ? producer_binds : 0U) | consumer_binds,
  });
  return true;
}

/// Report one connected Tensor coverage result and return whether the connection stays admitted.
///
/// A known conflict, or contracts too large to compare, rejects the connection. A requirement
/// without producer evidence also rejects it unless \p policy admits it with an advisory, leaving
/// only per-sample enforcement.
[[nodiscard]] inline bool admit_tensor_coverage(
    PhysicalPlanLoweringResult& output, const TensorCoverage& coverage,
    MissingEvidencePolicy policy, const GraphSnapshotData& snapshot, const PortRecord* source,
    const PortRecord* target, DiagnosticSource diagnostic_source, std::string json_pointer,
    std::string required, std::string provided, bool allow_lifecycle_obligation = true) {
  if ((allow_lifecycle_obligation &&
       admit_lifecycle_obligation(output, coverage, source, target)) ||
      coverage.outcome == TensorCoverageOutcome::kSatisfied) {
    return true;
  }
  const bool unresolved = coverage.outcome == TensorCoverageOutcome::kUnresolved;
  const bool limited = coverage.outcome == TensorCoverageOutcome::kCheckerLimit;
  const bool relaxed = unresolved && policy == MissingEvidencePolicy::kWarn;
  auto detail = physical_edge_detail(snapshot, source, target, coverage.mismatches());
  detail.setup_evidence_only = !allow_lifecycle_obligation;
  if (unresolved) {
    detail.error.message =
        relaxed ? "unproved Tensor contract admitted with a warning and checked on delivery; "
                  "Holoscan SDK 5.3 rejects it by default. Declare Tensor facts with "
                  "produces_tensor() or preserves(), or state them with an "
                  "output override"
                : "unproved connection contract; the producer states no "
                  "evidence for a required Tensor fact";
  } else if (limited) {
    detail.error.message =
        "connection contract too large to compare; declare fewer alternatives, "
        "dtypes, or ranks on either port";
  }
  // The layout summaries omit strides and bounds, so name the facts that decided the outcome.
  const auto& deciding = coverage.outcome == TensorCoverageOutcome::kIncompatible
                             ? coverage.incompatible
                             : coverage.unresolved;
  if (!deciding.empty() && !limited) {
    provided += unresolved ? " (unstated: " : " (conflicting: ";
    for (std::size_t index = 0U; index < deciding.size(); ++index) {
      provided += index == 0U ? "" : ", ";
      provided += deciding[index].field;
    }
    provided += ')';
  }
  // A preserving producer passes its own input's evidence along; point at that input so the
  // root cause, which fails on the incoming connection too, is easy to find.
  if (const auto* preserved =
          source != nullptr ? preserved_tensor_input(snapshot, *source) : nullptr;
      preserved != nullptr && !limited) {
    provided += " (preserved from " + diagnostic_port_label(snapshot, preserved->id) + ")";
    if (unresolved && source->setup.preserve_unstated_tensor_facts &&
        !contains_tensor_facts(static_cast<TensorFact>(source->setup.preserved_tensor_facts),
                               TensorFact::kBounds) &&
        std::ranges::any_of(deciding, [](const auto& mismatch) {
          return mismatch.field == "max_byte_span" || mismatch.field.starts_with("axes[");
        })) {
      provided +=
          " (this output's setup or lifecycle declaration excludes default Bounds "
          "preservation; select TensorFact::kBounds explicitly if unchanged, or declare "
          "the output's byte-span bound)";
    }
  }
  // Facts an application override supplied are trusted, not proved; say so.
  if (source != nullptr && !limited) {
    const auto& asserted = source->graph_override.tensor_contract;
    const auto& origins = asserted ? asserted->origins : TensorContractOrigins{};
    constexpr auto kAsserted = TensorContractValueOrigin::kApplicationAssertion;
    if (any_origin_is(origins, kAsserted)) {
      provided += " (application-declared on " + diagnostic_port_label(snapshot, source->id) + ")";
    }
  }
  auto& diagnostics = relaxed ? output.advisories : output.errors;
  diagnostics.push_back(PhysicalPlanDiagnostic{
      .token = std::string(limited       ? kPortContractCheckerLimit
                           : !unresolved ? kTensorLayoutMismatch
                           : relaxed     ? kPortContractRelaxed
                                         : kPortContractUnresolved),
      .source = diagnostic_source,
      .json_pointer = std::move(json_pointer),
      .required = std::move(required),
      .provided = std::move(provided),
      .detail = std::move(detail),
  });
  return relaxed;
}

/// Report one connected schema enum field coverage result and return whether the connection stays
/// admitted.
///
/// A promised value outside the requirement rejects the connection. A required field the
/// producer promises nothing for rejects it unless \p policy admits it with an advisory; the
/// 5.1 default does, and says the connection fails from 5.3.
[[nodiscard]] inline bool admit_field_coverage(
    PhysicalPlanLoweringResult& output, const TensorCoverage& coverage,
    MissingEvidencePolicy policy, const GraphSnapshotData& snapshot, const PortRecord* source,
    const PortRecord* target, DiagnosticSource diagnostic_source, std::string json_pointer) {
  if (coverage.outcome == TensorCoverageOutcome::kSatisfied) {
    return true;
  }
  const bool unresolved = coverage.outcome == TensorCoverageOutcome::kUnresolved;
  const bool relaxed = unresolved && policy == MissingEvidencePolicy::kWarn;
  const auto& deciding = unresolved ? coverage.unresolved : coverage.incompatible;
  std::string required;
  std::string provided;
  for (const auto& mismatch : deciding) {
    required +=
        fmt::format("{}{} {}", required.empty() ? "" : ", ", mismatch.field, mismatch.required);
    provided +=
        fmt::format("{}{} {}", provided.empty() ? "" : ", ", mismatch.field, mismatch.provided);
  }
  auto detail = physical_edge_detail(snapshot, source, target, coverage.mismatches());
  detail.error.message =
      !unresolved ? "the producer may emit a schema field value the consumer does not accept"
      : relaxed   ? "unproved schema field admitted with a warning and checked on delivery; "
                    "Holoscan SDK 5.3 rejects it by default. "
                    "Declare the field on the producer with produces_field() or "
                    "preserves_field(), or state it for the producer with an output override"
                  : "unproved connection contract; the producer promises no value for a "
                    "required schema field";
  if (!unresolved && source != nullptr && target != nullptr) {
    const auto effective = effective_field_constraints(source->setup, source->graph_override);
    detail.error.message += schema_field_narrowing_remedy(
        effective, target->setup.field_constraints, diagnostic_port_label(snapshot, source->id));
  }
  auto& diagnostics = relaxed ? output.advisories : output.errors;
  diagnostics.push_back(PhysicalPlanDiagnostic{
      .token = std::string(!unresolved ? kPortContractFieldMismatch
                           : relaxed   ? kPortContractRelaxed
                                       : kPortContractUnresolved),
      .source = diagnostic_source,
      .json_pointer = std::move(json_pointer),
      .required = std::move(required),
      .provided = std::move(provided),
      .detail = std::move(detail),
  });
  return relaxed;
}

template <typename Enum>
[[nodiscard]] constexpr bool enum_at_most(Enum value, Enum maximum) noexcept {
  using Underlying = std::underlying_type_t<Enum>;
  return static_cast<Underlying>(value) <= static_cast<Underlying>(maximum);
}

[[nodiscard]] inline DiagnosticSource source_for(const GraphSnapshotData& snapshot,
                                                 VertexId vertex = {}, PortId port = {}) noexcept {
  return DiagnosticSource{.graph_generation = snapshot.generation, .vertex = vertex, .port = port};
}

[[nodiscard]] inline std::optional<TensorContractRecord> resolved_tensor_contract(
    const PortRecord& port) {
  return resolve_output_tensor_contract(port.setup.tensor_contract,
                                        port.graph_override.tensor_contract);
}

[[nodiscard]] inline std::optional<TensorRepresentation> resolved_layout(const PortRecord& port) {
  const auto contract = resolved_tensor_contract(port);
  if (contract) {
    return contract->representation;
  }
  return port.graph_override.tensor_layout ? port.graph_override.tensor_layout
                                           : port.setup.tensor_layout;
}

[[nodiscard]] inline bool is_tensor_backed_payload(const PayloadIdentityRecord& payload) noexcept {
  return payload.kind == PayloadIdentityKind::kTensor ||
         (payload.kind == PayloadIdentityKind::kSchema &&
          payload.payload_kind == PayloadKind::kDescriptorBacked);
}

[[nodiscard]] inline std::optional<ProcessGroupId> process_group_for(
    std::span<const VertexProcessPlacementPlanRecord> placements, VertexId vertex) noexcept {
  const auto found = std::find_if(placements.begin(), placements.end(), [&](const auto& placement) {
    return placement.vertex == vertex;
  });
  if (found == placements.end() || !found->process_group) {
    return std::nullopt;
  }
  return found->process_group;
}

[[nodiscard]] inline bool requires_explicit_device(MemoryKind memory) noexcept {
  return memory == MemoryKind::kCudaDevice || memory == MemoryKind::kCudaManaged;
}

[[nodiscard]] inline const TensorByteSpanDerivationPlanRecord* find_tensor_byte_span_derivation(
    std::span<const TensorByteSpanDerivationPlanRecord> derivations, PortId output,
    std::optional<std::uint16_t> field_id = std::nullopt) noexcept {
  const auto found =
      std::find_if(derivations.begin(), derivations.end(), [&](const auto& candidate) {
        return candidate.output == output && candidate.field_id == field_id;
      });
  return found != derivations.end() ? &*found : nullptr;
}

[[nodiscard]] inline const TensorByteSpanDerivationPlanRecord*
find_port_tensor_byte_span_derivation(
    std::span<const TensorByteSpanDerivationPlanRecord> derivations,
    const PortRecord& port) noexcept {
  const bool singular_descriptor_tensor =
      port.payload_identity.kind == PayloadIdentityKind::kSchema &&
      port.payload_identity.payload_kind == PayloadKind::kDescriptorBacked &&
      port.descriptor_tensor_field_count == 1U;
  if (singular_descriptor_tensor) {
    const auto found =
        std::find_if(derivations.begin(), derivations.end(), [&](const auto& candidate) {
          return candidate.output.value() == port.id.value && candidate.field_id.has_value();
        });
    return found != derivations.end() ? &*found : nullptr;
  }
  return find_tensor_byte_span_derivation(derivations, PortId{port.id.value});
}

[[nodiscard]] inline std::string port_pointer(PortId port, std::string_view suffix) {
  return "/ports/" + std::to_string(port.value()) + std::string(suffix);
}

[[nodiscard]] inline std::vector<const TensorFieldConfigurationRecord*> canonical_tensor_fields(
    const std::vector<TensorFieldConfigurationRecord>& fields) {
  std::vector<const TensorFieldConfigurationRecord*> canonical;
  canonical.reserve(fields.size());
  for (const auto& field : fields) {
    canonical.push_back(&field);
  }
  std::sort(canonical.begin(), canonical.end(), [](const auto* lhs, const auto* rhs) {
    return lhs->field_id < rhs->field_id;
  });
  return canonical;
}

[[nodiscard]] constexpr bool is_graph_internal_locality(
    const ChannelLocalityKind locality) noexcept {
  // Process-group identity remains authoritative after placement reconciliation.
  return locality == ChannelLocalityKind::kProcessLocal ||
         locality == ChannelLocalityKind::kCrossProcess;
}

/// Return the Tensor-backed outputs with an edge into another process group of this application,
/// or exported from a placed process. HoloMQ's pinned-host generation protocol uses CUDA stream
/// memory operations, so such an output's pinned-host storage carries a private synchronization
/// device on every service, local ones included.
[[nodiscard]] inline std::unordered_set<std::uint64_t> cross_process_tensor_sources(
    std::span<const PayloadEdgePlanRecord> edges, const GraphSnapshotData& snapshot,
    std::span<const VertexProcessPlacementPlanRecord> process_placements) {
  std::unordered_set<std::uint64_t> sources;
  sources.reserve(edges.size());
  for (const auto& edge : edges) {
    if (!is_tensor_backed_payload(edge.payload_identity)) {
      continue;
    }
    const auto* source = find_port(snapshot, GraphPortId{edge.source.value()});
    if (edge.locality == ChannelLocalityKind::kExternalExport) {
      if (source != nullptr && process_group_for(process_placements, source->owner)) {
        sources.insert(edge.source.value());
      }
      continue;
    }
    if (!is_graph_internal_locality(edge.locality)) {
      continue;
    }
    const auto* target = find_port(snapshot, GraphPortId{edge.target.value()});
    if (source == nullptr || target == nullptr) {
      continue;
    }
    const auto source_group = process_group_for(process_placements, source->owner);
    const auto target_group = process_group_for(process_placements, target->owner);
    if (source_group && target_group && source_group != target_group) {
      sources.insert(edge.source.value());
    }
  }
  return sources;
}

struct TensorClaimContributor {
  std::string_view name;
  std::uint32_t maximum{};
  std::vector<TensorSlotClaimReason> reasons;
};

[[nodiscard]] inline std::optional<std::uint32_t> append_tensor_claim_contributors(
    std::string_view pool_id, std::span<const TensorClaimContributor> contributors,
    std::vector<PoolCapacityContributorRecord>& output) {
  std::uint32_t total = 0U;
  for (const auto& contributor : contributors) {
    if (contributor.maximum == 0U || contributor.reasons.empty()) {
      continue;
    }
    std::uint32_t next = 0U;
    if (!checked_add(total, contributor.maximum, next)) {
      return std::nullopt;
    }
    total = next;
    output.push_back(PoolCapacityContributorRecord{
        .pool_id = std::string(pool_id),
        .contributor_id = std::string(pool_id) + "." + std::string(contributor.name),
        .maximum_distinct_slots = contributor.maximum,
        .reasons = contributor.reasons,
    });
  }
  return total;
}

[[nodiscard]] inline std::size_t accepted_cover_count(
    std::span<const ExecutionPartitionRecord> partitions, VertexId owner) noexcept {
  std::size_t count = 0U;
  for (const auto& partition : partitions) {
    count += static_cast<std::size_t>(
        std::count(partition.members.begin(), partition.members.end(), owner));
  }
  return count;
}

}  // namespace holoscan::detail
