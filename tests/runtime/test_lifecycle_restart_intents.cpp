/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <array>
#include <chrono>
#include <cstdint>
#include <limits>

#include <gtest/gtest.h>

#include "runtime/lifecycle_restart_intents.hpp"

namespace holoscan::detail {
namespace {

using State = LifecycleRestartIntentState;

constexpr RunGenerationId kRun = 7U;
constexpr OperatorRef kTarget{1U, 3U, kRun};
constexpr LifecycleRestartAuthority kFirst{.kind = LifecycleRestartAuthorityKind::kExternal,
                                           .external_domain = 11U};
constexpr LifecycleRestartAuthority kSecond{.kind = LifecycleRestartAuthorityKind::kExternal,
                                            .external_domain = 12U};

LifecycleRestartIntentKey request_key() {
  return {.target = kTarget,
          .target_epoch = 2U,
          .requested_stage = LifecycleStage::kStart,
          .effective_stage = LifecycleStage::kStart,
          .overlap_domain = 1U,
          .scope_identity = 4U,
          .configuration_identity = 5U,
          .drain_timeout = std::chrono::nanoseconds{100}};
}

LifecycleRestartReceipt receipt(std::uint64_t id,
                                const LifecycleRestartIntentKey& key = request_key()) {
  return {.receipt_id = id,
          .acceptance_sequence = id,
          .target = key.target,
          .requested_stage = key.requested_stage};
}

expected<LifecycleRestartIntentView, Error> accept(
    LifecycleRestartIntents& intents, std::uint64_t id, LifecycleRestartAuthority authority,
    std::int64_t now = 0, const LifecycleRestartIntentKey& key = request_key(),
    LifecycleTransactionId transaction = 20U, LifecycleFenceId cut = 30U) {
  auto reservation = intents.reserve(key, authority, receipt(id, key), transaction, now);
  if (!reservation) {
    return make_unexpected(reservation.error());
  }
  return intents.commit_after_cut(*reservation, cut, now);
}

// REQ: RUNTIME-116
TEST(LifecycleRestartIntents, ReservationRequiresCutAndAbortCannotBeReplayed) {
  LifecycleRestartIntents intents{kRun, 1U, 1U};
  auto first = intents.reserve(request_key(), kFirst, receipt(1U), 20U, 0);
  ASSERT_TRUE(first);
  EXPECT_TRUE(first->needs_cut);
  EXPECT_FALSE(intents.inspect(receipt(1U)));
  auto missing_cut = intents.commit_after_cut(*first, 0U, 0);
  ASSERT_FALSE(missing_cut);
  EXPECT_EQ(missing_cut.error().code, ErrorCode::kInvalidArgument);
  ASSERT_TRUE(intents.abort(*first));
  auto second = intents.reserve(request_key(), kFirst, receipt(2U), 21U, 1);
  ASSERT_TRUE(second);
  EXPECT_NE(first->serial, second->serial);
  EXPECT_FALSE(intents.abort(*first));
  EXPECT_FALSE(intents.commit_after_cut(*first, 30U, 1));
  auto accepted = intents.commit_after_cut(*second, 31U, 1);
  ASSERT_TRUE(accepted);
  EXPECT_EQ(accepted->transaction_id, 21U);
  EXPECT_FALSE(intents.inspect(receipt(1U)));
}

// REQ: RUNTIME-116
TEST(LifecycleRestartIntents, DuplicatesKeepFirstCutDeadlineAndIndependentContributions) {
  LifecycleRestartIntents intents{kRun, 1U, 3U};
  auto first = accept(intents, 1U, kFirst, 10);
  ASSERT_TRUE(first);
  auto reservation = intents.reserve(request_key(), kSecond, receipt(2U), 999U, 109);
  ASSERT_TRUE(reservation);
  EXPECT_FALSE(reservation->needs_cut);
  EXPECT_EQ(reservation->transaction_id, first->transaction_id);
  EXPECT_EQ(reservation->cut_id, first->cut_id);
  EXPECT_EQ(reservation->deadline_ns, 110);
  EXPECT_FALSE(intents.commit_after_cut(*reservation, 31U, 109));
  auto second = intents.commit_after_cut(*reservation, first->cut_id, 109);
  ASSERT_TRUE(second);
  EXPECT_EQ(second->deadline_ns, first->deadline_ns);
  ASSERT_TRUE(intents.withdraw(receipt(1U), kFirst, 109));
  EXPECT_EQ(intents.inspect(receipt(1U))->state, State::kWithdrawn);
  EXPECT_EQ(intents.inspect(receipt(2U))->state, State::kWaitingForDrain);
  std::array<LifecycleRestartCutRelease, 1> releases;
  EXPECT_EQ(intents.pending_cut_releases(releases), 0U);
  ASSERT_TRUE(intents.expire(110));
  EXPECT_EQ(intents.inspect(receipt(2U))->state, State::kExpired);
  EXPECT_EQ(intents.inspect(receipt(1U))->state, State::kWithdrawn);
  ASSERT_EQ(intents.pending_cut_releases(releases), 1U);
  EXPECT_EQ(releases[0].transaction_id, 20U);
  EXPECT_EQ(releases[0].cut_id, 30U);
}

// REQ: RUNTIME-116
TEST(LifecycleRestartIntents, EveryExactKeyDifferenceConflictsWithoutChangingOriginal) {
  LifecycleRestartIntents intents{kRun, 2U, 2U};
  ASSERT_TRUE(accept(intents, 1U, kFirst));
  for (int field = 0; field != 7; ++field) {
    auto key = request_key();
    switch (field) {
      case 0:
        ++key.target.id;
        break;
      case 1:
        ++key.target_epoch;
        break;
      case 2:
        key.requested_stage = LifecycleStage::kArm;
        break;
      case 3:
        key.effective_stage = LifecycleStage::kArm;
        break;
      case 4:
        ++key.scope_identity;
        break;
      case 5:
        ++key.configuration_identity;
        break;
      case 6:
        key.drain_timeout += std::chrono::nanoseconds{1};
        break;
      default:
        FAIL() << "Unexpected restart-key field: " << field;
    }
    auto rejected = intents.reserve(key, kSecond, receipt(2U, key), 21U, 50);
    ASSERT_FALSE(rejected) << field;
    EXPECT_EQ(rejected.error().code, ErrorCode::kLifecycleRunState);
    EXPECT_EQ(intents.inspect(receipt(1U))->deadline_ns, 100);
  }
  auto disjoint = request_key();
  disjoint.target.id = 3U;
  disjoint.overlap_domain = 2U;
  ASSERT_TRUE(accept(intents, 2U, kSecond, 50, disjoint, 21U, 31U));
}

// REQ: RUNTIME-116
TEST(LifecycleRestartIntents, DifferentAuditReasonsShareExecutionAndRetainSeparateCallerEvidence) {
  LifecycleRestartIntents intents{kRun, 1U, 2U};
  struct CallerAudit {
    LifecycleRestartReceipt receipt{};
    ReasonId reason{};
  };
  std::array<CallerAudit, 2> audit;
  std::size_t audit_count = 0U;
  // This fixture models the caller-owned receipt audit boundary. The Runtime integration
  // test must independently prove append_diagnostic_record retains each original reason.
  const auto submit = [&](ReasonId reason,
                          std::uint64_t id,
                          LifecycleRestartAuthority authority,
                          std::int64_t now) {
    auto accepted = accept(intents, id, authority, now);
    if (accepted) {
      audit[audit_count++] = {.receipt = accepted->receipt, .reason = reason};
    }
    return accepted;
  };
  auto first = submit(6U, 1U, kFirst, 0);
  auto second = submit(9U, 2U, kSecond, 50);
  ASSERT_TRUE(first);
  ASSERT_TRUE(second);
  EXPECT_NE(first->receipt.receipt_id, second->receipt.receipt_id);
  EXPECT_EQ(first->transaction_id, second->transaction_id);
  EXPECT_EQ(first->cut_id, second->cut_id);
  EXPECT_EQ(first->deadline_ns, second->deadline_ns);
  ASSERT_EQ(audit_count, 2U);
  EXPECT_EQ(audit[0].receipt.receipt_id, first->receipt.receipt_id);
  EXPECT_EQ(audit[0].reason, 6U);
  EXPECT_EQ(audit[1].receipt.receipt_id, second->receipt.receipt_id);
  EXPECT_EQ(audit[1].reason, 9U);
  ASSERT_TRUE(intents.withdraw(first->receipt, kFirst, 51));
  EXPECT_EQ(intents.inspect(first->receipt)->state, State::kWithdrawn);
  EXPECT_EQ(intents.inspect(second->receipt)->state, State::kWaitingForDrain);
  ASSERT_TRUE(intents.try_enter(first->transaction_id, 52, true).value());
  EXPECT_FALSE(intents.try_enter(second->transaction_id, 52, true).value());
}

// REQ: RUNTIME-116
TEST(LifecycleRestartIntents, ReceiptsNeverConferAuthorityAndComputeEpochIsChecked) {
  LifecycleRestartIntents intents{kRun, 1U, 3U};
  ASSERT_TRUE(accept(intents, 1U, kFirst));
  auto denied = intents.withdraw(receipt(1U), kSecond, 10);
  ASSERT_FALSE(denied);
  EXPECT_EQ(denied.error().code, ErrorCode::kLifecycleRestartUnauthorized);
  auto tampered = receipt(1U);
  ++tampered.acceptance_sequence;
  EXPECT_FALSE(intents.withdraw(tampered, kFirst, 10));
  constexpr LifecycleRestartAuthority compute{.kind = LifecycleRestartAuthorityKind::kCompute,
                                              .requester = {2U, 3U, kRun},
                                              .requester_epoch = 9U};
  ASSERT_TRUE(accept(intents, 2U, compute, 10));
  auto stale = compute;
  ++stale.requester_epoch;
  EXPECT_FALSE(intents.withdraw(receipt(2U), stale, 20));
  EXPECT_FALSE(intents.withdraw(receipt(2U), kFirst, 20));
  ASSERT_TRUE(intents.withdraw(receipt(2U), compute, 20));
  ASSERT_TRUE(intents.withdraw(receipt(2U), compute, 21));
  EXPECT_EQ(intents.inspect(receipt(1U))->state, State::kWaitingForDrain);
}

// REQ: RUNTIME-116
TEST(LifecycleRestartIntents, LastWithdrawalRequiresActualCutReleaseBeforeReadmission) {
  LifecycleRestartIntents intents{kRun, 1U, 3U};
  ASSERT_TRUE(accept(intents, 1U, kFirst));
  EXPECT_FALSE(intents.acknowledge_cut_release(20U));
  ASSERT_TRUE(intents.withdraw(receipt(1U), kFirst, 10));
  EXPECT_FALSE(intents.try_enter(20U, 10, true).value());
  EXPECT_FALSE(accept(intents, 2U, kSecond, 10, request_key(), 21U, 31U));
  std::array<LifecycleRestartCutRelease, 1> releases;
  ASSERT_EQ(intents.pending_cut_releases(releases), 1U);
  EXPECT_EQ(intents.pending_cut_releases(releases), 1U);
  ASSERT_TRUE(intents.acknowledge_cut_release(20U));
  EXPECT_EQ(intents.pending_cut_releases(releases), 0U);
  ASSERT_TRUE(accept(intents, 2U, kSecond, 11, request_key(), 21U, 31U));
  EXPECT_EQ(intents.inspect(receipt(2U))->deadline_ns, 111);
  EXPECT_EQ(intents.inspect(receipt(1U))->state, State::kWithdrawn);
}

// REQ: RUNTIME-116
TEST(LifecycleRestartIntents, ReceiptExhaustionAndAbortedDuplicateDoNotChangeDrain) {
  LifecycleRestartIntents intents{kRun, 1U, 2U};
  ASSERT_TRUE(accept(intents, 1U, kFirst));
  auto reserved = intents.reserve(request_key(), kSecond, receipt(2U), 21U, 20);
  ASSERT_TRUE(reserved);
  EXPECT_FALSE(intents.try_enter(20U, 20, true).value());
  ASSERT_TRUE(intents.abort(*reserved));
  ASSERT_TRUE(accept(intents, 3U, kSecond, 21));
  auto full = intents.reserve(request_key(), kFirst, receipt(4U), 22U, 22);
  ASSERT_FALSE(full);
  EXPECT_EQ(full.error().code, ErrorCode::kLifecycleRestartQueueFull);
  EXPECT_EQ(intents.inspect(receipt(1U))->deadline_ns, 100);
  ASSERT_TRUE(intents.withdraw(receipt(3U), kSecond, 22));
  EXPECT_FALSE(intents.reserve(request_key(), kFirst, receipt(4U), 22U, 22));
  EXPECT_EQ(intents.inspect(receipt(1U))->state, State::kWaitingForDrain);
}

// REQ: RUNTIME-116
TEST(LifecycleRestartIntents, ExpiryWinsAtDeadlineAndLateCommitNeverAccepts) {
  LifecycleRestartIntents intents{kRun, 1U, 2U};
  auto reserved = intents.reserve(request_key(), kFirst, receipt(1U), 20U, 0);
  ASSERT_TRUE(reserved);
  auto late = intents.commit_after_cut(*reserved, 30U, 100);
  ASSERT_FALSE(late);
  EXPECT_EQ(late.error().code, ErrorCode::kTimeout);
  EXPECT_FALSE(intents.inspect(receipt(1U)));
  ASSERT_TRUE(intents.abort(*reserved));
  ASSERT_TRUE(accept(intents, 2U, kFirst, 101, request_key(), 21U, 31U));
  EXPECT_FALSE(intents.try_enter(21U, 201, true).value());
  EXPECT_EQ(intents.inspect(receipt(2U))->state, State::kExpired);
  EXPECT_FALSE(intents.try_enter(21U, 202, true).value());
}

// REQ: RUNTIME-116
TEST(LifecycleRestartIntents, EntryWinsOnceAndNeverQueuesOverlappingSuccessor) {
  LifecycleRestartIntents intents{kRun, 2U, 4U};
  ASSERT_TRUE(accept(intents, 1U, kFirst));
  EXPECT_FALSE(intents.try_enter(20U, 50, false).value());
  ASSERT_TRUE(intents.try_enter(20U, 99, true).value());
  EXPECT_FALSE(intents.try_enter(20U, 99, true).value());
  auto late_withdrawal = intents.withdraw(receipt(1U), kFirst, 99);
  ASSERT_FALSE(late_withdrawal);
  EXPECT_EQ(late_withdrawal.error().code, ErrorCode::kLifecycleRunState);
  EXPECT_FALSE(accept(intents, 2U, kSecond, 99, request_key(), 21U, 31U));
  ASSERT_TRUE(intents.expire(1000));
  EXPECT_EQ(intents.inspect(receipt(1U))->state, State::kEntered);
  ASSERT_TRUE(intents.finish(20U, State::kSucceeded));
  EXPECT_FALSE(intents.withdraw(receipt(1U), kFirst, 1000));
  ASSERT_TRUE(intents.acknowledge_cut_release(20U));
  EXPECT_EQ(intents.inspect(receipt(1U))->state, State::kSucceeded);
}

// REQ: RUNTIME-116
TEST(LifecycleRestartIntents, StopPreservesWithdrawnTombstonesAndCancelsRemainingIntent) {
  LifecycleRestartIntents intents{kRun, 1U, 3U};
  ASSERT_TRUE(accept(intents, 1U, kFirst));
  ASSERT_TRUE(accept(intents, 2U, kSecond));
  ASSERT_TRUE(intents.withdraw(receipt(1U), kFirst, 1));
  ASSERT_TRUE(intents.finish(20U, State::kCancelled));
  EXPECT_EQ(intents.inspect(receipt(1U))->state, State::kWithdrawn);
  EXPECT_EQ(intents.inspect(receipt(2U))->state, State::kCancelled);
  EXPECT_FALSE(intents.try_enter(20U, 2, true).value());
}

// REQ: RUNTIME-116
TEST(LifecycleRestartIntents, MalformedClockAndCrossRunIdentityFailWithoutAcceptance) {
  LifecycleRestartIntents intents{kRun, 1U, 2U};
  auto key = request_key();
  key.target.run_generation = kRun + 1U;
  EXPECT_FALSE(intents.reserve(key, kFirst, receipt(1U, key), 20U, 0));
  EXPECT_FALSE(intents.reserve(request_key(), kFirst, receipt(1U), 20U, -1));
  auto overflow = intents.reserve(
      request_key(), kFirst, receipt(1U), 20U, std::numeric_limits<std::int64_t>::max() - 1);
  ASSERT_FALSE(overflow);
  EXPECT_EQ(overflow.error().code, ErrorCode::kArithmeticOverflow);
  EXPECT_FALSE(intents.try_enter(20U, 0, true));
  ASSERT_TRUE(accept(intents, 1U, kFirst));
  EXPECT_FALSE(intents.try_enter(20U, -1, true));
  EXPECT_EQ(intents.inspect(receipt(1U))->state, State::kWaitingForDrain);
  auto forged = receipt(2U);
  forged.acceptance_sequence = receipt(1U).acceptance_sequence;
  EXPECT_FALSE(intents.reserve(request_key(), kSecond, forged, 21U, 0));
}

}  // namespace
}  // namespace holoscan::detail
