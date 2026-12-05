/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <span>
#include <vector>

#include <holoscan/core/execution_plan.hpp>
#include <holoscan/core/graph_records.hpp>

#include "core/graph_snapshot.hpp"
#include "plan_lowering_diagnostic.hpp"
#include "process_plan_records.hpp"

namespace holoscan::detail {

/// @brief Return whether any Tensor output preserves facts from one of its inputs.
/// @param snapshot Canonical Graph declaration.
/// @return `true` when compilation needs a mutable snapshot to propagate preserved facts.
[[nodiscard]] bool has_tensor_fact_preservations(const GraphSnapshotData& snapshot) noexcept;

/// @brief Copy each connected producer's evidence into the outputs that preserve it.
/// @param snapshot Mutable physical-lowering copy of the canonical Graph declaration.
/// @param process_placements Resolved placement; lifecycle bindings remain process-local.
/// @return One `PORT_CONTRACT_PRESERVATION_CONFLICT` per output whose preserved evidence
/// contradicts its own declaration or an application assertion, in canonical order.
///
/// A preserving output receives exactly its single connected producer's evidence for each
/// preserved fact, marked kPropagatedFromInput, combined with the facts the output declares
/// itself. The output's declaration must already admit that evidence: a preserved rank above the
/// output's rank bound, or one that differs from an asserted rank, is a conflict, and the output
/// keeps its declaration instead of a contract no Tensor can satisfy. Chains resolve in
/// dependency order, repeated to a fixed point. An unconnected input or a projected schema field
/// propagates nothing, and so does a cycle with no producer outside it, so the preserved facts
/// stay unresolved for every consumer.
[[nodiscard]] std::vector<PlanLoweringDiagnostic> lower_tensor_fact_preservations(
    GraphSnapshotData& snapshot,
    std::span<const VertexProcessPlacementPlanRecord> process_placements = {});

/// @brief Return whether any schema output preserves an enum field from one of its inputs.
/// @param snapshot Canonical Graph declaration.
/// @return `true` when compilation needs a mutable snapshot to propagate preserved fields.
[[nodiscard]] bool has_field_preservations(const GraphSnapshotData& snapshot) noexcept;

/// @brief Copy each connected producer's promised field values into the outputs that preserve
/// them, mapped as each output declares.
/// @param snapshot Mutable physical-lowering copy of the canonical Graph declaration.
/// @return One `PORT_CONTRACT_PRESERVATION_CONFLICT` per output whose mapped values include one
/// its application assertion excludes, in canonical order.
///
/// The propagated values are marked kPropagatedFromInput. A field the producer promises nothing
/// for keeps any application assertion, and is otherwise left unstated. Chains resolve in
/// dependency order, repeated to a fixed point.
[[nodiscard]] std::vector<PlanLoweringDiagnostic> lower_field_preservations(
    GraphSnapshotData& snapshot);

/// @brief Return the preserving outputs whose facts an upstream producer binds during a lifecycle
/// stage, after lower_tensor_fact_preservations() has passed those facts along each chain.
/// @param snapshot Physical-lowering snapshot the preservation pass has resolved.
/// @param process_placements Resolved placement; remote setup evidence is not a local binding.
/// @return One record per such output, naming the output connected to its preserved input, in
/// output PortId order.
[[nodiscard]] std::vector<PortContractDerivationPlanRecord> lifecycle_tensor_derivations(
    const GraphSnapshotData& snapshot,
    std::span<const VertexProcessPlacementPlanRecord> process_placements = {});

/// @brief Find the input whose producer supplies an output's preserved facts.
/// @param snapshot Graph declaration that owns both ports.
/// @param output Preserving output.
/// @return The same-Operator input, or `nullptr` when the output preserves nothing.
[[nodiscard]] const PortRecord* preserved_tensor_input(const GraphSnapshotData& snapshot,
                                                       const PortRecord& output) noexcept;

/// @brief Find the single unprojected producer feeding an output's preservation input.
/// @param snapshot Graph declaration with default preservation selections resolved.
/// @param output Output whose selected Tensor facts come from its declared input.
/// @return The connected producer, or `nullptr` for absent, projected, or ambiguous evidence.
[[nodiscard]] const PortRecord* preserved_tensor_producer(const GraphSnapshotData& snapshot,
                                                          const PortRecord& output);

}  // namespace holoscan::detail
