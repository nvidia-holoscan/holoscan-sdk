/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <span>
#include <vector>

#include <holoscan/core/execution_plan.hpp>

#include "core/graph_snapshot.hpp"
#include "plan_lowering_diagnostic.hpp"
#include "runtime/executable_factory_inventory.hpp"

namespace holoscan::detail {

/// @brief Own compile-evaluated Parameter-derived Tensor facts and bounded diagnostics.
struct TensorFactDerivationLowering {
  std::vector<TensorMemoryKindDerivationPlanRecord> memory_kinds;  ///< Canonical output evidence.
  std::vector<TensorDtypeDerivationPlanRecord> dtypes;             ///< Canonical output evidence.
  std::vector<PlanLoweringDiagnostic> diagnostics;  ///< Deterministic rejection evidence.
};

/// @brief Return whether a Graph requires a mutable fact-resolution snapshot.
/// @param snapshot Canonical Graph declaration.
/// @return `true` when any raw or descriptor Tensor output derives a fact from a Parameter.
[[nodiscard]] bool has_tensor_fact_derivations(const GraphSnapshotData& snapshot) noexcept;

/// @brief Resolve immutable Parameter-derived Tensor output facts.
/// @param factories Generation-zero factory inventory after Parameter overrides are applied.
/// @param snapshot Mutable physical-lowering copy of the canonical Graph declaration.
/// @param plan_generation Nonzero plan generation for emitted evidence.
/// @param parameter_fields Pointer-free Parameter declaration plan used for identity validation.
/// @return Total derivation evidence and fail-closed diagnostics.
///
/// The source Graph snapshot retained by ExecutionPlan is not passed here. The compiler supplies a
/// private copy so resolved concrete facts flow through all existing physical lowerers while
/// normalized Graph identity continues to describe the unresolved declaration.
[[nodiscard]] TensorFactDerivationLowering lower_tensor_fact_derivations(
    const ExecutableFactoryInventory& factories, GraphSnapshotData& snapshot,
    PlanGenerationId plan_generation, std::span<const ParameterFieldPlanRecord> parameter_fields);

}  // namespace holoscan::detail
