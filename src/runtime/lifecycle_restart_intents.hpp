/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include <holoscan/core/expected.hpp>
#include <holoscan/core/lifecycle.hpp>

namespace holoscan::detail {

enum class LifecycleRestartAuthorityKind : std::uint8_t { kExternal, kCompute };

/// Supplied only by the opaque handle or live callback binding, never by receipt data.
struct LifecycleRestartAuthority {
  LifecycleRestartAuthorityKind kind{LifecycleRestartAuthorityKind::kExternal};
  std::uint64_t external_domain{};
  OperatorRef requester{};
  LifecycleEpoch requester_epoch{};

  friend constexpr bool operator==(LifecycleRestartAuthority,
                                   LifecycleRestartAuthority) noexcept = default;
};

/// Compiler-validated conflict domains are distinct from exact duplicate identity.
/// Equal overlap domains conflict; different domains must have disjoint destructive scopes.
/// Audit reasons remain in caller-owned per-receipt diagnostics, outside execution equivalence.
struct LifecycleRestartIntentKey {
  OperatorRef target{};
  LifecycleEpoch target_epoch{};
  LifecycleStage requested_stage{LifecycleStage::kConfigure};
  LifecycleStage effective_stage{LifecycleStage::kConfigure};
  std::uint64_t overlap_domain{};
  std::uint64_t scope_identity{};
  std::uint64_t configuration_identity{};
  std::chrono::nanoseconds drain_timeout{};

  friend constexpr bool operator==(const LifecycleRestartIntentKey&,
                                   const LifecycleRestartIntentKey&) noexcept = default;
};

enum class LifecycleRestartIntentState : std::uint8_t {
  kWaitingForDrain,
  kEntered,
  kWithdrawn,
  kExpired,
  kCancelled,
  kSucceeded,
  kFailed,
};

struct LifecycleRestartIntentView {
  LifecycleRestartReceipt receipt{};
  LifecycleTransactionId transaction_id{};
  LifecycleFenceId cut_id{};
  std::int64_t deadline_ns{};
  LifecycleRestartIntentState state{LifecycleRestartIntentState::kWaitingForDrain};
};

/// Internal reservation, not an accepted receipt or cancellation capability.
/// Its serial prevents an aborted slot from accepting a stale commit/abort.
struct LifecycleRestartIntentReservation {
  std::size_t slot{};
  std::uint64_t serial{};
  LifecycleTransactionId transaction_id{};
  LifecycleFenceId cut_id{};
  std::int64_t deadline_ns{};
  bool needs_cut{};
};

struct LifecycleRestartCutRelease {
  LifecycleTransactionId transaction_id{};
  LifecycleFenceId cut_id{};
};

/// Bounded accounting for queued restart contributions; owns no native cut or executor.
///
/// Construction allocates all storage. The caller serializes every operation, including
/// observations, with the lifecycle/admission locks. Hold that synchronization throughout
/// reserve/install-cut/commit or rollback/abort, and through try_enter plus the native entry
/// decision. No operation locks, waits, invokes callbacks, or allocates after construction.
///
/// Receipt and transaction identities come from the existing run allocator and must never be
/// reused, including aborted identities. Accepted contribution tombstones live for this object's
/// lifetime. Intent slots are reusable only after acknowledgement of actual cut release.
class LifecycleRestartIntents final {
 public:
  LifecycleRestartIntents(RunGenerationId run_generation, std::size_t intent_capacity,
                          std::size_t contribution_capacity);

  LifecycleRestartIntents(const LifecycleRestartIntents&) = delete;
  LifecycleRestartIntents& operator=(const LifecycleRestartIntents&) = delete;

  /// Reserve capacity without making the receipt observable. New deadlines start at now_ns;
  /// an exact duplicate inherits the first deadline, cut and transaction, ignoring the supplied
  /// candidate transaction. All times use one caller-owned nonnegative signed monotonic
  /// nanosecond clock; negative values are malformed.
  [[nodiscard]] expected<LifecycleRestartIntentReservation, Error> reserve(
      const LifecycleRestartIntentKey& key, LifecycleRestartAuthority authority,
      LifecycleRestartReceipt receipt, LifecycleTransactionId transaction,
      std::int64_t now_ns) noexcept;

  /// Acknowledge a cut installed by the caller and expose the accepted receipt. A duplicate
  /// must acknowledge the identical existing cut. On failure, unwind any newly installed cut
  /// before aborting the still-unaccepted reservation. No late commit extends the deadline.
  [[nodiscard]] expected<LifecycleRestartIntentView, Error> commit_after_cut(
      LifecycleRestartIntentReservation reservation, LifecycleFenceId cut,
      std::int64_t now_ns) noexcept;
  [[nodiscard]] expected<void, Error> abort(LifecycleRestartIntentReservation reservation) noexcept;

  /// Withdraw only the matching submitting authority's contribution. kLifecycleRunState means
  /// teardown entry already won; withdrawn tombstones remain idempotently observable.
  [[nodiscard]] expected<LifecycleRestartIntentView, Error> withdraw(
      LifecycleRestartReceipt receipt, LifecycleRestartAuthority authority,
      std::int64_t now_ns) noexcept;
  [[nodiscard]] expected<void, Error> expire(std::int64_t now_ns) noexcept;

  /// Atomically close coalescing when ready and strictly before the deadline. False also covers
  /// expired, already-entered or reservation-in-progress transactions. Unknown transactions and
  /// malformed clock values are errors. Drain readiness
  /// and current epochs are caller-validated under the same synchronization as this transition.
  [[nodiscard]] expected<bool, Error> try_enter(LifecycleTransactionId transaction,
                                                std::int64_t now_ns, bool drain_ready) noexcept;
  [[nodiscard]] expected<LifecycleRestartIntentView, Error> inspect(
      LifecycleRestartReceipt receipt) const noexcept;

  /// Record the ordinary terminal outcome; cancellation also stops a waiting drain. Already
  /// withdrawn or expired contributions retain their own terminal outcome.
  [[nodiscard]] expected<void, Error> finish(LifecycleTransactionId transaction,
                                             LifecycleRestartIntentState terminal_state) noexcept;

  /// Copy release obligations without consuming them. The caller releases the exact cut before
  /// acknowledgement, under its admission synchronization; only then can its domain be reused.
  [[nodiscard]] std::size_t pending_cut_releases(
      std::span<LifecycleRestartCutRelease> destination) const noexcept;
  [[nodiscard]] expected<void, Error> acknowledge_cut_release(
      LifecycleTransactionId transaction) noexcept;

 private:
  struct Intent {
    LifecycleRestartIntentKey key{};
    LifecycleTransactionId transaction{};
    LifecycleFenceId cut{};
    std::int64_t deadline_ns{};
    LifecycleRestartIntentState state{LifecycleRestartIntentState::kWaitingForDrain};
    std::size_t contributors{};
    std::size_t reservations{};
    bool occupied{};
    bool release_pending{};
  };

  struct Contribution {
    LifecycleRestartIntentView view{};
    LifecycleRestartAuthority authority{};
    std::size_t intent_slot{};
    std::uint64_t reservation_serial{};
    bool occupied{};
    bool accepted{};
    bool entered{};
  };

  struct IntentSlots {
    std::size_t existing{};
    std::size_t available{};
  };

  [[nodiscard]] expected<std::size_t, Error> find_contribution_slot(
      LifecycleRestartReceipt receipt) const noexcept;
  [[nodiscard]] expected<IntentSlots, Error> select_intent_slots(
      const LifecycleRestartIntentKey& key, std::int64_t now_ns) const noexcept;
  [[nodiscard]] bool valid_authority(LifecycleRestartAuthority authority,
                                     PlanGenerationId plan) const noexcept;
  [[nodiscard]] Contribution* reserved(LifecycleRestartIntentReservation reservation) noexcept;
  [[nodiscard]] const Contribution* find_receipt(LifecycleRestartReceipt receipt) const noexcept;
  [[nodiscard]] Intent* find_transaction(LifecycleTransactionId transaction) noexcept;
  void terminalize(Intent& intent, LifecycleRestartIntentState state) noexcept;

  RunGenerationId run_generation_{};
  std::uint64_t next_reservation_serial_{1U};
  std::vector<Intent> intents_;
  std::vector<Contribution> contributions_;
};

}  // namespace holoscan::detail
