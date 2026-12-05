/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <holoscan/core/execution_plan.hpp>
#include <holoscan/core/expected.hpp>
#include <holoscan/core/lifecycle_types.hpp>
#include <holoscan/core/tensor_contract_types.hpp>

namespace holoscan::detail {

struct ExecutionPlanState;
struct TensorCoverage;
struct RuntimeOperatorInstance;

/// One port's Tensor contract with the facts bound during its lifecycle stage.
struct RuntimeBoundTensorContract {
  PortId port{};
  PortDirection direction{PortDirection::kOutput};
  TensorContractRecord contract;
};

/// Hold the Tensor facts bound during a lifecycle stage for one RunSession.
///
/// Each declaring port's setup contract is the envelope its binding refines. Bindings collect in a
/// private candidate; the barrier after the stage proves every declared fact was bound, derives the
/// contract of each output that passes bound facts through, proves every waiting connection holds,
/// and then publishes the bound and derived contracts. A restart must rebind identical facts, so
/// the published contracts never change after startup.
class RuntimeTensorFactState {
 public:
  RuntimeTensorFactState(const RuntimeTensorFactState&) = delete;
  RuntimeTensorFactState& operator=(const RuntimeTensorFactState&) = delete;
  RuntimeTensorFactState(RuntimeTensorFactState&&) = delete;
  RuntimeTensorFactState& operator=(RuntimeTensorFactState&&) = delete;
  ~RuntimeTensorFactState();

  /// Index the local Operators' lifecycle Tensor declarations, or return null when there are none.
  [[nodiscard]] static expected<std::unique_ptr<RuntimeTensorFactState>, Error> create(
      const ExecutionPlanState& plan, std::span<RuntimeOperatorInstance> operators);

  /// Return whether a barrier closes `stage`.
  [[nodiscard]] bool requires_barrier(LifecycleStage stage) const noexcept;

  /// Return whether a rejected binding has invalidated the current candidate.
  [[nodiscard]] bool candidate_failed() const noexcept;

  /// Start a candidate in which `members` bind again; empty members start the startup candidate.
  void begin_candidate(std::span<const OperatorInstanceId> members) noexcept;

  /// Bind one declared port's facts in its owner's forward callback for the declared stage.
  ///
  /// On failure, `detail` explains which port and fact were rejected and why.
  [[nodiscard]] expected<void, Error> bind(OperatorInstanceId owner, LifecycleStage stage,
                                           LifecycleTransitionPhase phase, const void* declaration,
                                           PortDirection direction,
                                           const TensorRepresentation& representation,
                                           const std::optional<TensorBounds>& bounds,
                                           std::string& detail) noexcept;

  /// Reject a frontend binding through the phase-aware, sticky candidate failure owner.
  [[nodiscard]] expected<void, Error> reject_binding(LifecycleTransitionPhase phase,
                                                     Error error) noexcept;

  /// Close `stage`: every declared fact is bound and every waiting connection holds.
  ///
  /// On failure, `detail` names the operator, port, or connection at fault.
  [[nodiscard]] expected<void, Error> close_stage_barrier(LifecycleStage stage,
                                                          LifecycleTransitionPhase phase,
                                                          std::string& detail) noexcept;

  /// Return the published bound contracts, empty until the startup barrier closes.
  [[nodiscard]] std::span<const RuntimeBoundTensorContract> published() const noexcept {
    return published_;
  }

 private:
  struct Entry {
    const void* declaration{};
    OperatorInstanceId owner{};
    PortId port{};
    PortDirection direction{PortDirection::kOutput};
    LifecycleStage stage{LifecycleStage::kDiscover};
    std::uint32_t facts{};
    TensorContractRecord envelope;
    std::optional<TensorContractRecord> candidate;
    std::optional<TensorContractRecord> published;
    bool rebinding{};  ///< The current candidate must bind this port again.
  };

  /// An output that passes through facts its origin's binding supplies.
  struct Derived {
    const PortContractDerivationPlanRecord* record{};
    TensorContractRecord envelope;
    std::optional<TensorContractRecord> candidate;
  };

  explicit RuntimeTensorFactState(const ExecutionPlanState& plan) noexcept : plan_(&plan) {}

  [[nodiscard]] std::string_view label(PortId port) const noexcept;
  [[nodiscard]] Entry* find_entry(PortId port) noexcept;
  [[nodiscard]] const Derived* find_derived(PortId port) const noexcept;
  /// The contract a port's binding or derivation has produced in this candidate, or null.
  [[nodiscard]] const TensorContractRecord* bound_contract(PortId port) const noexcept;
  [[nodiscard]] const TensorContractRecord* effective_contract(PortId port) const noexcept;
  [[nodiscard]] TensorCoverage connection_coverage(
      const PortContractObligationPlanRecord& obligation,
      const TensorContractRecord& consumer) const;
  /// Derive every output that passes through facts bound during `stage`, in dependency order.
  [[nodiscard]] expected<void, Error> derive(LifecycleStage stage, std::string& detail);
  [[nodiscard]] expected<TensorContractRecord, Error> refine(
      const Entry& entry, const TensorRepresentation& supplied,
      const std::optional<TensorBounds>& bounds, std::string& detail) const;

  const ExecutionPlanState* plan_{};
  std::vector<Entry> entries_;
  std::vector<Derived> derived_;
  std::vector<std::string> port_labels_;  ///< "operator.port" for each local port, by PortId.
  std::vector<RuntimeBoundTensorContract> published_;
  Error failure_{ErrorCode::kSuccess};
  bool restarting_{};
  mutable std::mutex mutex_;
};

}  // namespace holoscan::detail
