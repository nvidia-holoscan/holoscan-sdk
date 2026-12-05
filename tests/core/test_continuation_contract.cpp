/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <chrono>
#include <cstdint>
#include <string>
#include <utility>

#include <gtest/gtest.h>

#include <holoscan/core/operator.hpp>
#include <holoscan/core/readiness_source.hpp>
#include <holoscan/core/temporal_contract.hpp>

#include "core/readiness_source_internal.hpp"
#include "core/source_id_internal.hpp"
#include "core/temporal_contract_internal.hpp"

namespace holoscan::test {
namespace {

using namespace std::chrono_literals;

// Supplies a real typed input declaration for the accepted input-trigger forms.
class ContinuationContractOperator final : public Operator<> {
 public:
  Input<std::uint32_t> input{"input"};
  expected<void, Error> compute(ExecutionContext&) override { return {}; }
};

Contract notified_contract() {
  Contract contract;
  contract.trigger(
      OnNotified{detail::ReadinessSourceAccess::make_ref<ReadinessSourceKind::kNotification>(
          detail::make_source_id(1U), 1U)});
  return contract;
}

// REQ: CONTRACT-035
TEST(ContinuationContract, OrdinaryContractsRemainDisabled) {
  const ContinuationContractOperator op;
  const Contract empty;
  const auto ordinary = detail::TemporalContractAccess::normalize(empty, 1U, op.input.name());
  ASSERT_TRUE(ordinary);
  EXPECT_EQ(ordinary->trigger.kind, detail::TemporalTriggerKind::kEach);
  EXPECT_EQ(ordinary->trigger.port_name, op.input.name());
  EXPECT_TRUE(ordinary->synthesized_default);
  EXPECT_FALSE(ordinary->allow_continuation);
  EXPECT_FALSE(ordinary->seed_on_run_start);

  const auto notified = detail::TemporalContractAccess::normalize(notified_contract(), 0U);
  ASSERT_TRUE(notified);
  EXPECT_FALSE(notified->allow_continuation);
  EXPECT_FALSE(notified->seed_on_run_start);
}

// REQ: CONTRACT-035
TEST(ContinuationContract, OptInAndSeedSurviveCopyMoveAndAssignment) {
  auto original = notified_contract();
  EXPECT_EQ(&original.allow_continuation(), &original);
  EXPECT_EQ(&original.seed_on_run_start(), &original);
  original.allow_continuation().seed_on_run_start();
  Contract copied = original;
  Contract assigned;
  assigned = copied;
  const Contract moved = std::move(assigned);
  const auto normalized = detail::TemporalContractAccess::normalize(moved, 0U);
  ASSERT_TRUE(normalized);
  EXPECT_TRUE(normalized->allow_continuation);
  EXPECT_TRUE(normalized->seed_on_run_start);
  EXPECT_FALSE(normalized->synthesized_default);

  const ContinuationContractOperator op;
  const Contract ordinary;
  copied = ordinary;
  const auto replaced = detail::TemporalContractAccess::normalize(copied, 1U, op.input.name());
  ASSERT_TRUE(replaced);
  EXPECT_EQ(replaced->trigger.kind, detail::TemporalTriggerKind::kEach);
  EXPECT_EQ(replaced->trigger.port_name, op.input.name());
  EXPECT_TRUE(replaced->synthesized_default);
  EXPECT_FALSE(replaced->allow_continuation);
  EXPECT_FALSE(replaced->seed_on_run_start);
}

// REQ: CONTRACT-035
TEST(ContinuationContract, AcceptsExplicitInputAndZeroInputNotificationTriggers) {
  const ContinuationContractOperator op;
  Contract each;
  each.trigger(OnEach{op.input}).allow_continuation();
  const auto each_result = detail::TemporalContractAccess::normalize(each, 1U);
  ASSERT_TRUE(each_result);
  EXPECT_TRUE(each_result->allow_continuation);
  EXPECT_FALSE(each_result->seed_on_run_start);

  Contract any;
  any.trigger(OnAnyInput{}).allow_continuation();
  EXPECT_TRUE(detail::TemporalContractAccess::normalize(any, 1U));
  auto notified = notified_contract();
  notified.allow_continuation();
  EXPECT_TRUE(detail::TemporalContractAccess::normalize(notified, 0U));
}

// REQ: CONTRACT-035
TEST(ContinuationContract, RejectsUnsupportedTriggersAndComputeCallCompletion) {
  Contract periodic;
  periodic.trigger(OnClock{.period = 1ms}).allow_continuation();
  const auto periodic_result = detail::TemporalContractAccess::normalize(periodic, 0U);
  ASSERT_FALSE(periodic_result);
  EXPECT_EQ(periodic_result.error().code, ErrorCode::kInvalidArgument);
  EXPECT_NE(periodic_result.error().message.find("CONTINUATION_TRIGGER"), std::string::npos);

  auto inputful_notification = notified_contract();
  inputful_notification.allow_continuation();
  const auto inputful_result = detail::TemporalContractAccess::normalize(inputful_notification, 1U);
  ASSERT_FALSE(inputful_result);
  EXPECT_NE(inputful_result.error().message.find("CONTINUATION_TRIGGER"), std::string::npos);

  auto counted = notified_contract();
  counted.allow_continuation().complete_after(ComputeCalls{.limit = 0U});
  const auto counted_result = detail::TemporalContractAccess::normalize(counted, 0U);
  ASSERT_FALSE(counted_result);
  EXPECT_NE(counted_result.error().message.find("CONTINUATION_COMPLETION"), std::string::npos);
}

// REQ: CONTRACT-035
TEST(ContinuationContract, SeedRequiresExplicitOptInAndZeroInputNotification) {
  auto no_opt_in = notified_contract();
  no_opt_in.seed_on_run_start();
  const auto no_opt_in_result = detail::TemporalContractAccess::normalize(no_opt_in, 0U);
  ASSERT_FALSE(no_opt_in_result);
  EXPECT_NE(no_opt_in_result.error().message.find("CONTINUATION_SEED"), std::string::npos);

  Contract inputful;
  inputful.trigger(OnAnyInput{}).allow_continuation().seed_on_run_start();
  const auto inputful_result = detail::TemporalContractAccess::normalize(inputful, 1U);
  ASSERT_FALSE(inputful_result);
  EXPECT_NE(inputful_result.error().message.find("CONTINUATION_SEED"), std::string::npos);
}

// REQ: CONTRACT-035
TEST(ContinuationContract, OptInAndSeedNeverSupplyAnImplicitTrigger) {
  Contract continuation;
  continuation.allow_continuation();
  EXPECT_FALSE(detail::TemporalContractAccess::empty(continuation));
  const auto continuation_result = detail::TemporalContractAccess::normalize(continuation, 1U);
  ASSERT_FALSE(continuation_result);
  EXPECT_NE(continuation_result.error().message.find("NO_TRIGGER"), std::string::npos);

  Contract seed;
  seed.seed_on_run_start();
  EXPECT_FALSE(detail::TemporalContractAccess::empty(seed));
  const auto seed_result = detail::TemporalContractAccess::normalize(seed, 0U);
  ASSERT_FALSE(seed_result);
  EXPECT_NE(seed_result.error().message.find("NO_TRIGGER"), std::string::npos);
}

}  // namespace
}  // namespace holoscan::test
