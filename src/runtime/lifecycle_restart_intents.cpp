/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <limits>

#include "lifecycle_restart_intents.hpp"

namespace holoscan::detail {
namespace {

using State = LifecycleRestartIntentState;

bool same_receipt(LifecycleRestartReceipt left, LifecycleRestartReceipt right) noexcept {
  return left.receipt_id == right.receipt_id &&
         left.acceptance_sequence == right.acceptance_sequence && left.target == right.target &&
         left.requested_stage == right.requested_stage;
}

}  // namespace

LifecycleRestartIntents::LifecycleRestartIntents(RunGenerationId run_generation,
                                                 std::size_t intent_capacity,
                                                 std::size_t contribution_capacity)
    : run_generation_(run_generation),
      intents_(intent_capacity),
      contributions_(contribution_capacity) {}

bool LifecycleRestartIntents::valid_authority(LifecycleRestartAuthority authority,
                                              PlanGenerationId plan) const noexcept {
  switch (authority.kind) {
    case LifecycleRestartAuthorityKind::kExternal:
      return authority.external_domain != 0U && authority.requester == OperatorRef() &&
             authority.requester_epoch == 0U;
    case LifecycleRestartAuthorityKind::kCompute:
      return authority.external_domain == 0U && authority.requester.run_bound() &&
             authority.requester.run_generation == run_generation_ &&
             authority.requester.plan_generation == plan && authority.requester_epoch != 0U;
  }
  return false;
}

expected<std::size_t, Error> LifecycleRestartIntents::find_contribution_slot(
    LifecycleRestartReceipt receipt) const noexcept {
  std::size_t contribution_slot = contributions_.size();
  for (std::size_t index = 0U; index != contributions_.size(); ++index) {
    const auto& candidate = contributions_[index];
    if (!candidate.occupied) {
      if (contribution_slot == contributions_.size()) {
        contribution_slot = index;
      }
    } else if (candidate.view.receipt.receipt_id == receipt.receipt_id ||
               candidate.view.receipt.acceptance_sequence == receipt.acceptance_sequence) {
      return make_unexpected(Error{ErrorCode::kInvalidArgument});
    }
  }

  return contribution_slot;
}

expected<LifecycleRestartIntents::IntentSlots, Error> LifecycleRestartIntents::select_intent_slots(
    const LifecycleRestartIntentKey& key, std::int64_t now_ns) const noexcept {
  std::size_t intent_slot = intents_.size();
  std::size_t free_intent = intents_.size();
  for (std::size_t index = 0U; index != intents_.size(); ++index) {
    const auto& candidate = intents_[index];
    if (!candidate.occupied) {
      if (free_intent == intents_.size()) {
        free_intent = index;
      }
      continue;
    }
    if (candidate.key.overlap_domain != key.overlap_domain) {
      continue;
    }
    if (candidate.state != State::kWaitingForDrain || candidate.key != key ||
        candidate.release_pending) {
      return make_unexpected(Error{ErrorCode::kLifecycleRunState});
    }
    if (candidate.cut == 0U) {
      return make_unexpected(Error{ErrorCode::kNotReady});
    }
    if (now_ns >= candidate.deadline_ns) {
      return make_unexpected(Error{ErrorCode::kTimeout});
    }
    intent_slot = index;
  }

  return IntentSlots{.existing = intent_slot, .available = free_intent};
}

expected<LifecycleRestartIntentReservation, Error> LifecycleRestartIntents::reserve(
    const LifecycleRestartIntentKey& key, LifecycleRestartAuthority authority,
    LifecycleRestartReceipt receipt, LifecycleTransactionId transaction,
    std::int64_t now_ns) noexcept {
  if (now_ns < 0 || !key.target.run_bound() || key.target_epoch == 0U || key.overlap_domain == 0U ||
      key.scope_identity == 0U || key.drain_timeout.count() <= 0 || transaction == 0U ||
      receipt.receipt_id == 0U || receipt.acceptance_sequence == 0U ||
      receipt.target != key.target || receipt.requested_stage != key.requested_stage) {
    return make_unexpected(Error{ErrorCode::kInvalidArgument});
  }
  if (key.target.run_generation != run_generation_) {
    return make_unexpected(Error{ErrorCode::kCrossSessionOperatorRef});
  }
  if (!is_lifecycle_forward_stage(key.requested_stage) ||
      !is_lifecycle_forward_stage(key.effective_stage)) {
    return make_unexpected(Error{ErrorCode::kLifecycleInvalidRestartStage});
  }
  if (!valid_authority(authority, key.target.plan_generation)) {
    return make_unexpected(Error{ErrorCode::kLifecycleRestartUnauthorized});
  }

  const auto available_contribution = find_contribution_slot(receipt);
  if (!available_contribution) {
    return make_unexpected(available_contribution.error());
  }
  const std::size_t contribution_slot = *available_contribution;
  const auto selection = select_intent_slots(key, now_ns);
  if (!selection) {
    return make_unexpected(selection.error());
  }
  std::size_t intent_slot = selection->existing;
  const std::size_t free_intent = selection->available;

  const bool new_intent = intent_slot == intents_.size();
  std::int64_t deadline_ns{};
  if (new_intent) {
    // Accepted tombstones also reserve transaction identity after an intent slot is reused.
    for (const auto& candidate : contributions_) {
      if (candidate.occupied && candidate.view.transaction_id == transaction) {
        return make_unexpected(Error{ErrorCode::kInvalidArgument});
      }
    }
    if (now_ns > std::numeric_limits<std::int64_t>::max() - key.drain_timeout.count()) {
      return make_unexpected(Error{ErrorCode::kArithmeticOverflow});
    }
    deadline_ns = now_ns + key.drain_timeout.count();
    intent_slot = free_intent;
  }
  if (intent_slot == intents_.size() || contribution_slot == contributions_.size() ||
      next_reservation_serial_ == std::numeric_limits<std::uint64_t>::max()) {
    return make_unexpected(Error{ErrorCode::kLifecycleRestartQueueFull});
  }

  // Every failure check precedes these bounded writes. Reservation consumes no accepted
  // receipt capacity permanently; abort releases it without altering an existing drain.
  auto& intent = intents_[intent_slot];
  if (new_intent) {
    intent = Intent{
        .key = key, .transaction = transaction, .deadline_ns = deadline_ns, .occupied = true};
  }
  ++intent.reservations;
  auto& contribution = contributions_[contribution_slot];
  contribution = Contribution{.view = {.receipt = receipt,
                                       .transaction_id = intent.transaction,
                                       .cut_id = intent.cut,
                                       .deadline_ns = intent.deadline_ns},
                              .authority = authority,
                              .intent_slot = intent_slot,
                              .reservation_serial = next_reservation_serial_++,
                              .occupied = true};
  return LifecycleRestartIntentReservation{.slot = contribution_slot,
                                           .serial = contribution.reservation_serial,
                                           .transaction_id = intent.transaction,
                                           .cut_id = intent.cut,
                                           .deadline_ns = intent.deadline_ns,
                                           .needs_cut = new_intent};
}

LifecycleRestartIntents::Contribution* LifecycleRestartIntents::reserved(
    LifecycleRestartIntentReservation reservation) noexcept {
  if (reservation.slot >= contributions_.size() || reservation.serial == 0U) {
    return nullptr;
  }
  auto& contribution = contributions_[reservation.slot];
  return contribution.occupied && !contribution.accepted &&
                 contribution.reservation_serial == reservation.serial &&
                 contribution.view.transaction_id == reservation.transaction_id
             ? &contribution
             : nullptr;
}

expected<LifecycleRestartIntentView, Error> LifecycleRestartIntents::commit_after_cut(
    LifecycleRestartIntentReservation reservation, LifecycleFenceId cut,
    std::int64_t now_ns) noexcept {
  auto* contribution = reserved(reservation);
  if (contribution == nullptr || cut == 0U || now_ns < 0) {
    return make_unexpected(Error{ErrorCode::kInvalidArgument});
  }
  auto& intent = intents_[contribution->intent_slot];
  if (intent.state != State::kWaitingForDrain || intent.release_pending) {
    return make_unexpected(Error{ErrorCode::kLifecycleRunState});
  }
  if (now_ns >= intent.deadline_ns) {
    return make_unexpected(Error{ErrorCode::kTimeout});
  }
  if (intent.cut != 0U && intent.cut != cut) {
    return make_unexpected(Error{ErrorCode::kInvalidArgument});
  }
  intent.cut = cut;
  --intent.reservations;
  ++intent.contributors;
  contribution->accepted = true;
  contribution->view.cut_id = cut;
  return contribution->view;
}

expected<void, Error> LifecycleRestartIntents::abort(
    LifecycleRestartIntentReservation reservation) noexcept {
  auto* contribution = reserved(reservation);
  if (contribution == nullptr) {
    return make_unexpected(Error{ErrorCode::kInvalidArgument});
  }
  auto& intent = intents_[contribution->intent_slot];
  --intent.reservations;
  *contribution = Contribution{};
  if (intent.cut == 0U && intent.contributors == 0U && intent.reservations == 0U) {
    intent = Intent{};
  }
  return {};
}

const LifecycleRestartIntents::Contribution* LifecycleRestartIntents::find_receipt(
    LifecycleRestartReceipt receipt) const noexcept {
  for (const auto& contribution : contributions_) {
    if (contribution.occupied && contribution.accepted &&
        same_receipt(contribution.view.receipt, receipt)) {
      return &contribution;
    }
  }
  return nullptr;
}

LifecycleRestartIntents::Intent* LifecycleRestartIntents::find_transaction(
    LifecycleTransactionId transaction) noexcept {
  for (auto& intent : intents_) {
    if (intent.occupied && intent.transaction == transaction) {
      return &intent;
    }
  }
  return nullptr;
}

void LifecycleRestartIntents::terminalize(Intent& intent, State state) noexcept {
  for (auto& contribution : contributions_) {
    if (contribution.occupied && contribution.accepted &&
        contribution.view.transaction_id == intent.transaction &&
        (contribution.view.state == State::kWaitingForDrain ||
         contribution.view.state == State::kEntered)) {
      contribution.view.state = state;
    }
  }
  intent.state = state;
  intent.contributors = 0U;
  intent.release_pending = intent.cut != 0U;
}

expected<LifecycleRestartIntentView, Error> LifecycleRestartIntents::withdraw(
    LifecycleRestartReceipt receipt, LifecycleRestartAuthority authority,
    std::int64_t now_ns) noexcept {
  if (now_ns < 0) {
    return make_unexpected(Error{ErrorCode::kInvalidArgument});
  }
  const auto* observed = find_receipt(receipt);
  if (observed == nullptr) {
    return make_unexpected(Error{ErrorCode::kCrossSessionOperatorRef});
  }
  if (observed->authority != authority) {
    return make_unexpected(Error{ErrorCode::kLifecycleRestartUnauthorized});
  }
  if (observed->entered) {
    return make_unexpected(Error{ErrorCode::kLifecycleRunState});
  }
  if (observed->view.state != State::kWaitingForDrain) {
    return observed->view;
  }
  auto& intent = intents_[observed->intent_slot];
  if (now_ns >= intent.deadline_ns) {
    terminalize(intent, State::kExpired);
    return observed->view;
  }
  // Lookup already established this element's identity. Only the matching contribution changes;
  // all other accepted callers retain the first cut/deadline even when the first caller leaves.
  auto& contribution = contributions_[static_cast<std::size_t>(observed - contributions_.data())];
  contribution.view.state = State::kWithdrawn;
  --intent.contributors;
  if (intent.contributors == 0U) {
    terminalize(intent, State::kWithdrawn);
  }
  return contribution.view;
}

expected<void, Error> LifecycleRestartIntents::expire(std::int64_t now_ns) noexcept {
  if (now_ns < 0) {
    return make_unexpected(Error{ErrorCode::kInvalidArgument});
  }
  for (auto& intent : intents_) {
    if (intent.occupied && intent.cut != 0U && intent.state == State::kWaitingForDrain &&
        now_ns >= intent.deadline_ns) {
      terminalize(intent, State::kExpired);
    }
  }
  return {};
}

expected<bool, Error> LifecycleRestartIntents::try_enter(LifecycleTransactionId transaction,
                                                         std::int64_t now_ns,
                                                         bool drain_ready) noexcept {
  if (now_ns < 0) {
    return make_unexpected(Error{ErrorCode::kInvalidArgument});
  }
  auto* intent = find_transaction(transaction);
  if (intent == nullptr) {
    return make_unexpected(Error{ErrorCode::kNotFound});
  }
  if (intent->state != State::kWaitingForDrain || intent->cut == 0U) {
    return false;
  }
  if (now_ns >= intent->deadline_ns) {
    terminalize(*intent, State::kExpired);
    return false;
  }
  if (!drain_ready || intent->contributors == 0U || intent->reservations != 0U) {
    return false;
  }
  intent->state = State::kEntered;
  for (auto& contribution : contributions_) {
    if (contribution.occupied && contribution.accepted &&
        contribution.view.transaction_id == transaction &&
        contribution.view.state == State::kWaitingForDrain) {
      contribution.view.state = State::kEntered;
      contribution.entered = true;
    }
  }
  return true;
}

expected<LifecycleRestartIntentView, Error> LifecycleRestartIntents::inspect(
    LifecycleRestartReceipt receipt) const noexcept {
  const auto* contribution = find_receipt(receipt);
  if (contribution == nullptr) {
    return make_unexpected(Error{ErrorCode::kCrossSessionOperatorRef});
  }
  return contribution->view;
}

expected<void, Error> LifecycleRestartIntents::finish(LifecycleTransactionId transaction,
                                                      State terminal_state) noexcept {
  auto* intent = find_transaction(transaction);
  if (intent == nullptr) {
    return make_unexpected(Error{ErrorCode::kNotFound});
  }
  if (terminal_state != State::kCancelled && terminal_state != State::kSucceeded &&
      terminal_state != State::kFailed) {
    return make_unexpected(Error{ErrorCode::kInvalidArgument});
  }
  if (intent->state == terminal_state) {
    return {};
  }
  if (intent->state != State::kEntered &&
      !(intent->state == State::kWaitingForDrain && terminal_state == State::kCancelled)) {
    return make_unexpected(Error{ErrorCode::kLifecycleRunState});
  }
  terminalize(*intent, terminal_state);
  return {};
}

std::size_t LifecycleRestartIntents::pending_cut_releases(
    std::span<LifecycleRestartCutRelease> destination) const noexcept {
  std::size_t count = 0U;
  for (const auto& intent : intents_) {
    if (intent.occupied && intent.release_pending && intent.reservations == 0U &&
        count != destination.size()) {
      destination[count++] = {.transaction_id = intent.transaction, .cut_id = intent.cut};
    }
  }
  return count;
}

expected<void, Error> LifecycleRestartIntents::acknowledge_cut_release(
    LifecycleTransactionId transaction) noexcept {
  auto* intent = find_transaction(transaction);
  if (intent == nullptr) {
    return make_unexpected(Error{ErrorCode::kNotFound});
  }
  if (!intent->release_pending || intent->reservations != 0U) {
    return make_unexpected(Error{ErrorCode::kLifecycleRunState});
  }
  *intent = Intent{};
  return {};
}

}  // namespace holoscan::detail
