/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <chrono>
#include <cstdint>
#include <optional>
#include <string>

namespace holoscan {

/// @brief Return one non-blocking device readiness observation to Runtime.
struct CUDAConditionResult {
  std::uint32_t ready{};  ///< Zero skips work; one permits one activation.
  std::uint32_t error{};  ///< Zero succeeds; a nonzero application code fails the run.
};

/// @brief Identify a CUDA kernel launched with one block and one thread.
/// @note Return a readiness observation without waiting for input, and preserve queue/payload
/// ownership for the accepted compute work. The application owns device state and filtering.
/// @warning In GPU-resident execution, dynamic parallelism and device-side graph launches are
/// unsupported and their use is undefined behavior. CUDA may not reject them at instantiation.
/// Runtime checks the typed entry point and graph nodes, without inspecting kernel instructions.
using CUDAConditionKernel = void (*)(CUDAConditionResult*);

/// @brief Select whether sampled truth represents a state entry or continued available work.
enum class ConditionFiring : std::uint8_t {
  kRisingEdge = 0,      ///< One activation per observed false-to-true transition.
  kLevelTriggered = 1,  ///< Reevaluate after each complete activation retirement.
};

/// @brief Bound native evaluation and explicitly select periodic or continuous sampling.
struct ConditionOptions {
  /// Positive finite period required by sleeping placement; a valid declared value is ignored
  /// by explicit busy placement and remains part of the immutable declaration. Sleeping deadlines
  /// retain the first sample start as their phase within a source generation, skipping all grid
  /// points through evaluator completion without catch-up calls or a compute-cadence guarantee.
  /// For a CUDA-bound source in a CUDA Graph region, a declared period selects CPU-driven replay
  /// with a GPU-resident fallback warning; existing CPU placement and polling semantics apply.
  std::optional<std::chrono::nanoseconds> poll_period;
  /// Positive finite CPU wall-time budget, including preemption, checked on return.
  /// CUDA conditions require zero; CUDA kernel duration cannot be bounded by a host-call budget.
  std::chrono::nanoseconds invocation_budget{};
  /// Positive CPU consecutive-overrun limit; defaults to three and resets after an in-budget call.
  /// CUDA bindings leave this unsupported option at its default value.
  std::uint32_t max_consecutive_overruns{3};
  friend bool operator==(const ConditionOptions&, const ConditionOptions&) = default;
};

/// @brief Preserve pointer-free Condition semantics in compiled artifacts.
struct ConditionRecord {
  std::string name;          ///< Operator-local identity.
  ConditionOptions options;  ///< Explicit sampling and duration bounds.
  ConditionFiring firing{
      ConditionFiring::kRisingEdge};  ///< Copied from mandatory authoring choice.
  std::string resource;       ///< Native resource slot, empty for operator members and flags.
  std::string resource_type;  ///< Registered native resource type, never a callable address.
  bool external_flag{};       ///< Requires a native flag attachment before the run.
  bool cuda_kernel{};         ///< Reconstruct a CUDA kernel binding from the Operator factory.
  friend bool operator==(const ConditionRecord&, const ConditionRecord&) = default;
};

}  // namespace holoscan
