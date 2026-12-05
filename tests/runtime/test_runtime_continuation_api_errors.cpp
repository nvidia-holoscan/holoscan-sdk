/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <gtest/gtest.h>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include "common/allocation_counter.hpp"
#include "core/emit_attempt_internal.hpp"
#include "core/execution_context_internal.hpp"
#include "runtime_channel_binding_schema_tensor_test_support.hpp"
#include "runtime_channel_binding_test_support.hpp"

namespace holoscan::detail {
namespace {
using namespace runtime_channel_binding_test;

// Public Output::try_emit uses an actual Channel output/capacity binding. Only the callback's
// work-token owner is synthetic; the accepted/blocked branches below are real slot operations.
struct ApiWork {
  ApiWork() {
    binding.state = this;
    binding.active = true;
    binding.validate_publication = [](void*) noexcept { return ErrorCode::kSuccess; };
    binding.record_blocked = [](void*,
                                std::uint32_t output) noexcept -> expected<EmitAttempt, Error> {
      return EmitAttemptAccess::blocked(EmitAttemptAccess::token(
          OperatorRef{1U, 1U, 1U}, Tag{1U, 1U, 0U}, Tag{1U, 1U, 0U}, output, 1U));
    };
  }
  ExecutionWorkBinding binding;
};
void ignore_poison(void*, ErrorCode) noexcept {}

// REQ: RUNTIME-114
TEST(RuntimeContinuationApiErrors, InactiveWorkUsesPlanIdentityAndContainsDiagnosticExhaustion) {
  // Key setup: Ordinary plans have no cached cooperative-output identity or bound work token.
  SessionFixture fixture;
  fixture.use_direct_retained_delivery();
  auto& factory = fixture.plan.executable_factories.operators.emplace_back();
  factory.vertex = VertexId{1U};
  factory.operator_id = 37U;
  auto& parameter = fixture.plan.operator_parameters.emplace_back();
  parameter.owner = OperatorRef{37U, fixture.plan.plan_generation, 0U};
  parameter.operator_path = "ordinary/source";
  auto session = RuntimeChannelSession::create(fixture.plan, fixture.replay);
  ASSERT_TRUE(session);
  ASSERT_TRUE((*session)->prepare_activation(VertexId{1U}, 1U, {}));
  const auto rejected = fixture.source.output.try_emit(std::int32_t{7});
  ASSERT_FALSE(rejected);
  EXPECT_EQ(rejected.error().code, ErrorCode::kInvalidArgument);
  EXPECT_NE(rejected.error().message.find("RUNTIME_CONTINUATION_NOT_ACTIVE "), std::string::npos);
  EXPECT_NE(rejected.error().message.find("operator=ordinary/source "), std::string::npos);
  EXPECT_NE(rejected.error().message.find("operator_id=37 "), std::string::npos);
  EXPECT_NE(rejected.error().message.find("output_id=1 "), std::string::npos);
  EXPECT_NE(rejected.error().message.find("remedy=allow_continuation"), std::string::npos);
  expected<EmitAttempt, Error> exhausted = make_unexpected(Error{ErrorCode::kFailure});
  {
    test::ScopedAllocationExhaustion failure{0U};
    exhausted = fixture.source.output.try_emit(std::int32_t{8});
  }
  // Key assertion: Optional diagnostic allocation cannot throw or consume publication capacity.
  ASSERT_FALSE(exhausted);
  EXPECT_EQ(exhausted.error().code, ErrorCode::kInvalidArgument);
  EXPECT_TRUE(exhausted.error().message.empty());
  EXPECT_TRUE(fixture.source.output.emit(std::int32_t{9}));
  const auto state = RuntimeChannelSessionTestAccess::input_reset_state(**session, PortId{2U});
  ASSERT_TRUE(state);
  EXPECT_EQ(state->occupied_samples, 1U);
}

// REQ: RUNTIME-114
TEST(RuntimeContinuationApiErrors, AcceptedAndBlockedPublicAttemptsAllocateNothing) {
  SessionFixture fixture;
  fixture.use_one_slot_direct_retained_delivery();
  auto session = RuntimeChannelSession::create(fixture.plan, fixture.replay);
  ASSERT_TRUE(session);
  ApiWork work;
  ASSERT_TRUE(RuntimeChannelSessionTestAccess::prepare_direct_attempt(
      **session, PortId{1U}, &work, &ignore_poison));
  ASSERT_TRUE((*session)->bind_continuation_work(VertexId{1U}, &work.binding));
  ASSERT_TRUE((*session)->prepare_activation(VertexId{1U}, 1U, {}));
  expected<EmitAttempt, Error> accepted = make_unexpected(Error{ErrorCode::kFailure});
  expected<EmitAttempt, Error> blocked = make_unexpected(Error{ErrorCode::kFailure});
  std::size_t allocations{};
  {
    test::ScopedAllocationCounter counter;
    accepted = fixture.source.output.try_emit(std::int32_t{7});
    blocked = fixture.source.output.try_emit(std::int32_t{8});
    allocations = counter.count();
  }
  ASSERT_TRUE(accepted);
  ASSERT_TRUE(blocked);
  EXPECT_TRUE(accepted->accepted());
  EXPECT_FALSE(blocked->accepted());
  EXPECT_EQ(allocations, 0U);
  const auto sequence =
      RuntimeChannelSessionTestAccess::direct_attempt_sequence(**session, PortId{1U});
  ASSERT_TRUE(sequence);
  EXPECT_EQ(*sequence, 2U);  // The blocked attempt did not publish or advance sequence.
}

// REQ: RUNTIME-114
TEST(RuntimeContinuationApiErrors, UnsupportedRouteRetainsLocationAndOrdinaryPublication) {
  for (const char* owner : {"left/shared", "right/shared"}) {
    SCOPED_TRACE(owner);
    SessionFixture fixture;
    fixture.use_direct_retained_delivery();
    fixture.use_drop_oldest_queue_policy();
    auto& factory = fixture.plan.executable_factories.operators.emplace_back();
    factory.vertex = VertexId{1U};
    factory.operator_id = 1U;
    fixture.plan.operator_continuations.emplace_back().owner =
        OperatorRef{1U, fixture.plan.plan_generation, 0U};
    auto& parameter = fixture.plan.operator_parameters.emplace_back();
    parameter.owner = OperatorRef{1U, fixture.plan.plan_generation, 0U};
    parameter.operator_path = owner;
    auto session = RuntimeChannelSession::create(fixture.plan, fixture.replay);
    ASSERT_TRUE(session);
    ApiWork work;
    ASSERT_TRUE((*session)->bind_continuation_work(VertexId{1U}, &work.binding));
    ASSERT_TRUE((*session)->prepare_activation(VertexId{1U}, 1U, {}));
    const auto rejected = fixture.source.output.try_emit(std::int32_t{7});
    ASSERT_FALSE(rejected);
    EXPECT_EQ(rejected.error().code, ErrorCode::kNotSupported);
    EXPECT_NE(rejected.error().message.find("RUNTIME_TRY_EMIT_UNSUPPORTED"), std::string::npos);
    EXPECT_NE(rejected.error().message.find(std::string("operator=") + owner), std::string::npos);
    EXPECT_NE(rejected.error().message.find("operator_path_truncated=false"), std::string::npos);
    EXPECT_NE(rejected.error().message.find("output_id=1"), std::string::npos);
    EXPECT_NE(rejected.error().message.find("output_name_truncated=false"), std::string::npos);
    EXPECT_NE(rejected.error().message.find("queue_policy_requires_blocking"), std::string::npos);
    expected<EmitAttempt, Error> exhausted = make_unexpected(Error{ErrorCode::kFailure});
    {
      test::ScopedAllocationExhaustion failure{0U};
      exhausted = fixture.source.output.try_emit(std::int32_t{8});
    }
    ASSERT_FALSE(exhausted);
    EXPECT_EQ(exhausted.error().code, ErrorCode::kNotSupported);
    EXPECT_TRUE(exhausted.error().message.empty());
    EXPECT_TRUE(fixture.source.output.emit(std::int32_t{9}));
    const auto state = RuntimeChannelSessionTestAccess::input_reset_state(**session, PortId{2U});
    ASSERT_TRUE(state);
    EXPECT_EQ(state->occupied_samples,
              1U);  // Only ordinary emit publishes; neither refusal consumes.
  }
}

thread_local Error* encode_failure{};
expected<std::size_t, Error> fail_encode(const void*, std::span<std::byte>) noexcept {
  return make_unexpected(std::move(*encode_failure));
}
// REQ: RUNTIME-114
TEST(RuntimeContinuationApiErrors, LongSchemaErrorMovesThroughNoexceptAttemptUnderExhaustion) {
  runtime_channel_binding_schema_tensor_test::GeneratedSchemaSessionFixture fixture;
  fixture.base.use_one_slot_direct_retained_delivery();
  auto type_ops = *fixture.replay[0].type_ops;
  type_ops.encode_payload = &fail_encode;
  fixture.replay[0].type_ops = &type_ops;
  auto session = RuntimeChannelSession::create(fixture.base.plan, fixture.replay);
  ASSERT_TRUE(session);
  ApiWork work;
  ASSERT_TRUE(RuntimeChannelSessionTestAccess::prepare_direct_attempt(
      **session, PortId{1U}, &work, &ignore_poison));
  ASSERT_TRUE((*session)->bind_continuation_work(VertexId{1U}, &work.binding));
  ASSERT_TRUE((*session)->prepare_activation(VertexId{1U}, 1U, {}));
  const std::string message(256U, 'x');
  Error failure{ErrorCode::kProtocolError, message};
  encode_failure = &failure;
  schema::StringT value;
  expected<EmitAttempt, Error> result = make_unexpected(Error{ErrorCode::kFailure});
  {
    test::ScopedAllocationExhaustion exhaustion{0U};
    result = fixture.source.output.try_emit(value);
  }
  encode_failure = nullptr;
  ASSERT_FALSE(result);
  EXPECT_EQ(result.error().code, ErrorCode::kProtocolError);
  EXPECT_EQ(result.error().message, message);
  const auto sequence =
      RuntimeChannelSessionTestAccess::direct_attempt_sequence(**session, PortId{1U});
  ASSERT_TRUE(sequence);
  EXPECT_EQ(*sequence, 1U);
}

// REQ: RUNTIME-114
TEST(RuntimeContinuationApiErrors, ExhaustedFailureContextPreservesOriginalCodeAndMessage) {
  Error original{ErrorCode::kInvalidArgument, std::string(32U, 'o')};
  const auto expected_message = original.message;
  Error annotated;
  {
    test::ScopedAllocationExhaustion exhaustion{0U};
    annotated = describe_work_error(std::move(original),
                                    WorkFailureReason::kInvalidWaitToken,
                                    OperatorRef{3U, 1U, 1U},
                                    "graph/shared",
                                    7U);
  }
  EXPECT_EQ(annotated.code, ErrorCode::kInvalidArgument);
  EXPECT_EQ(annotated.message, expected_message);
}

// REQ: RUNTIME-114
TEST(RuntimeContinuationApiErrors, DiagnosticPortIdentityPreservesAll64Bits) {
  const std::uint64_t output = 0x1'0000'0007ULL;
  const auto error = describe_work_error(Error{ErrorCode::kInvalidArgument},
                                         WorkFailureReason::kInvalidWaitToken,
                                         OperatorRef{3U, 1U, 1U},
                                         "graph/shared",
                                         output);
  EXPECT_EQ(error.code, ErrorCode::kInvalidArgument);
  EXPECT_NE(error.message.find("operator=graph/shared "), std::string::npos);
  EXPECT_NE(error.message.find("operator_id=3 "), std::string::npos);
  EXPECT_NE(error.message.find("output_id=4294967303 "), std::string::npos);
}

// REQ: RUNTIME-114
TEST(RuntimeContinuationApiErrors, ConflictingActionHasItsOwnDiagnosticToken) {
  const auto error = describe_work_error(Error{ErrorCode::kInvalidArgument},
                                         WorkFailureReason::kConflictingAction,
                                         OperatorRef{3U, 1U, 1U},
                                         "graph/shared");
  EXPECT_EQ(error.code, ErrorCode::kInvalidArgument);
  EXPECT_NE(error.message.find("RUNTIME_CONTINUATION_CONFLICTING_ACTION"), std::string::npos);
}

// REQ: RUNTIME-114
TEST(RuntimeContinuationApiErrors, OutputAndOperatorNamesHaveIndependentUtf8Bounds) {
  SessionFixture fixture;
  fixture.use_direct_retained_delivery();
  fixture.use_drop_oldest_queue_policy();
  const std::string owner = std::string(127U, 'p') + "\xc3\xa9-tail";
  const std::string output_name = std::string(95U, 'n') + "\xc3\xa9-tail";
  auto& factory = fixture.plan.executable_factories.operators.emplace_back();
  factory.vertex = VertexId{1U};
  factory.operator_id = 1U;
  fixture.plan.operator_continuations.emplace_back().owner =
      OperatorRef{1U, fixture.plan.plan_generation, 0U};
  auto& parameter = fixture.plan.operator_parameters.emplace_back();
  parameter.owner = OperatorRef{1U, fixture.plan.plan_generation, 0U};
  parameter.operator_path = owner;
  for (auto& port : fixture.plan.ports)
    if (port.id == PortId{1U})
      port.local_name = output_name;
  auto session = RuntimeChannelSession::create(fixture.plan, fixture.replay);
  ASSERT_TRUE(session);
  ApiWork work;
  ASSERT_TRUE((*session)->bind_continuation_work(VertexId{1U}, &work.binding));
  ASSERT_TRUE((*session)->prepare_activation(VertexId{1U}, 1U, {}));
  for (const bool active : {true, false}) {
    SCOPED_TRACE(active);
    work.binding.active = active;
    const auto rejected = fixture.source.output.try_emit(std::int32_t{7});
    ASSERT_FALSE(rejected);
    const auto& message = rejected.error().message;
    EXPECT_NE(message.find("operator=" + std::string(127U, 'p') + " "), std::string::npos);
    EXPECT_NE(message.find("output=" + std::string(95U, 'n') + " "), std::string::npos);
    EXPECT_NE(message.find("operator_path_truncated=true "), std::string::npos);
    EXPECT_NE(message.find("output_name_truncated=true "), std::string::npos);
    EXPECT_NE(message.find("output_id=1 "), std::string::npos);
    EXPECT_EQ(message.find('\xc3'), std::string::npos);
    const auto key = message.find("output=");
    ASSERT_NE(key, std::string::npos);
    EXPECT_EQ(message.find("output=", key + 1U), std::string::npos);
  }
}
}  // namespace
}  // namespace holoscan::detail
