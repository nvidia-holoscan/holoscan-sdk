/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <holoscan/holoscan_core_export.h>
#include <holoscan/core/execution_plan.hpp>

namespace holoscan {

/// @brief Describe one lower-precedence authored queue depth hidden by the effective authority.
struct ShadowedQueueDepth {
  QueueDepthOrigin origin{};  ///< Authored authority that did not win.
  std::uint32_t depth{};      ///< Exact authored depth, including values equal to the winner.
};

/// @brief Explain one resolved edge without owning a queue or a live session.
struct ResolvedQueueDefaults {
  EdgeId edge{};              ///< Plan-local edge identity.
  std::string source;         ///< Canonical source Operator path and port name.
  std::string target;         ///< Canonical target Operator path and port name.
  std::uint32_t depth{};      ///< Effective logical depth; never a physical byte reservation.
  QueuePolicy policy{};       ///< Effective publication policy.
  QueueDepthOrigin origin{};  ///< Authority selecting the effective depth.
  std::vector<ShadowedQueueDepth>
      shadowed;  ///< Lower-precedence explicit settings, in precedence order.
};

/// @brief Explain an Operator's effective trigger and optional finite-source completion rule.
struct ResolvedOperatorDefaults {
  OperatorRef owner{};               ///< Plan-bound logical identity.
  std::string path;                  ///< Canonical Operator path.
  std::optional<std::string> input;  ///< Named driving input, absent for non-input triggers.
  std::optional<std::string> reference_clock;  ///< Named reference domain, absent when clock-free.
  std::optional<TemporalTriggerPlanRecord> trigger;        ///< Absent for an inert Operator.
  std::optional<OperatorCompletionPlanRecord> completion;  ///< Authored finite-source rule, if any.
};

/// @brief Describe one logical Tensor pool using compiler-owned capacity facts.
struct ResolvedTensorPoolDefaults {
  std::string pool_id;  ///< Stable pool identity shared with capacity contributors.
  std::string family;   ///< Direct output, descriptor field, or interface pool.
  /// Byte span each slot is sized for: the provisioned backing envelope,
  /// otherwise its logical byte bound. Capacity can exceed the bound consumers are checked against.
  std::optional<std::uint64_t> max_slot_bytes;
  std::uint32_t entries{};                ///< Bounded number of distinct live slots.
  std::uint64_t logical_payload_bytes{};  ///< Checked slots-times-slot-span payload capacity.
  /// Bytes the allocator reserves, which exist only after allocation; empty in this report.
  std::optional<std::uint64_t> physical_reserved_bytes;
  /// Byte bound the output promises its consumers; smaller than max_slot_bytes when the output
  /// declares pool capacity. Empty for descriptor-field and interface pools.
  std::optional<std::uint64_t> logical_max_byte_span;
  std::vector<PoolCapacityContributorRecord>
      contributors;  ///< Unique-slot evidence, not additive claims.
};

/// @brief How compilation settled one connection's Tensor and schema-field requirements.
enum class ConnectionContractStatus : std::uint8_t {
  /// Every requirement follows from the producer's effective facts, including application
  /// assertions.
  kProved = 0,
  kRelaxed = 1,            ///< A requirement lacks producer evidence; each delivery is checked.
  kAwaitingLifecycle = 2,  ///< Facts bind during a lifecycle stage, whose barrier checks them.
};

/// @brief Explain one connection whose consumer states a Tensor or schema-field requirement.
///
/// A requirement on one Tensor field of a schema input counts, as does one on the port itself.
struct ResolvedConnectionContract {
  std::string source;                   ///< Producer output: Operator path and port name.
  std::string target;                   ///< Consumer input: Operator path and port name.
  ConnectionContractStatus status{};    ///< How compilation settled the requirement.
  std::optional<LifecycleStage> stage;  ///< Binding stage when awaiting a lifecycle stage.
  /// Facts bound at that stage, or facts and fields left unproved by a relaxed connection.
  std::vector<std::string> facts;
};

/// @brief One Tensor fact an output promises, with the authority that supplied it.
///
/// For an output that declares a family of forms, rows without a form hold the facts every form
/// shares and the largest bounds; each form then lists the facts that set it apart, so the facts
/// of one form are never mixed with another's.
struct ResolvedOutputFact {
  std::string port;  ///< Output: Operator path and port name.
  /// Schema enum or Tensor field the fact describes, including a single-Tensor schema's only one;
  /// absent for a raw Tensor output.
  std::optional<std::uint16_t> field_id;
  /// Zero-based index of the declared form the fact belongs to, or absent for shared facts.
  std::optional<std::uint32_t> form;
  /// Tensor fact name, or a schema enum-field name such as `encoding`.
  std::string fact;
  /// Value spelled as diagnostics spell it; a form admitting several dtypes or ranks joins them
  /// with `|`.
  std::string value;
  TensorContractValueOrigin origin{};  ///< Authority that supplied the value.
};

/// @brief Name a family of facts the report leaves out, and why.
///
/// A family is never missing configuration: nothing an application declares would add it.
struct NotReportedFamily {
  std::string family;  ///< Stable family name, such as `physical_allocator_reservations`.
  std::string reason;  ///< Stable reason, such as `known_after_allocation`.
};

/// @brief Explain a Tensor boundary using its owned URI and compiler transfer evidence.
struct ResolvedTensorTransferDefaults {
  std::string topic;              ///< Backend-neutral external topic URI.
  TensorTransferPlanRecord plan;  ///< Owned capacity, realization, and reason evidence.
};

/// @brief Own a cold, noncanonical explanation of immutable compile-time decisions.
///
/// Every nested value is owned. The source plan, Graph, and session may be destroyed.
/// This report acquires no runtime resources, changes no plan state, and does not enter its digest.
/// Rejected plans contain diagnostics only; absence of rows does not prove an empty executable
/// plan.
struct ResolvedDefaultsReport {
  PlanDigest digest{};                   ///< Source plan artifact digest, including its provenance.
  bool accepted{};                       ///< Whether executable defaults can be interpreted.
  std::vector<std::string> diagnostics;  ///< Stable diagnostic tokens, including accepted warnings.
  std::vector<ResolvedOperatorDefaults> operators;  ///< Dense logical Operator order.
  std::vector<ResolvedQueueDefaults> queues;        ///< Canonical payload-edge order.
  std::vector<ClockPlanRecord> clocks;  ///< Resolved clocks, provenance, and capabilities.
  std::vector<ResolvedTensorPoolDefaults> tensor_pools;  ///< All supported Tensor pool families.
  std::vector<ResolvedTensorTransferDefaults>
      tensor_transfers;  ///< Boundary realizations and reason evidence.
  std::vector<ResolvedConnectionContract>
      connections;  ///< Constrained connections, in canonical payload-edge order.
  std::vector<ResolvedOutputFact> output_facts;  ///< Promised output facts, by port then fact.
  std::vector<NotReportedFamily>
      not_reported;  ///< Facts outside this compile-time report, not zero totals.
};

/// @brief Inspect resolved defaults without starting a run or reading live rate evidence.
/// @param plan Immutable accepted or rejected compilation result.
/// @return Deep-owned explanation, or an invalid-argument/resource-exhaustion error.
/// Return an incompatible error if compiled records cannot be joined by their plan-local IDs;
/// no partial report is returned in that case.
[[nodiscard]] HOLOSCAN_CORE_EXPORT expected<ResolvedDefaultsReport, Error>
inspect_resolved_defaults(const ExecutionPlan& plan);

/// @brief Format an owning defaults report as deterministic, noncanonical human text.
/// @param report Report returned by \ref inspect_resolved_defaults.
/// @return Quoted names and stable values in report order; no runtime measurements.
[[nodiscard]] HOLOSCAN_CORE_EXPORT std::string format_resolved_defaults(
    const ResolvedDefaultsReport& report);

}  // namespace holoscan
