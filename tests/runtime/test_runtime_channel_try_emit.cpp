/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>

#include <gtest/gtest.h>

#include "core/diagnostic_context.hpp"
#include "core/execution_context_internal.hpp"
#include "core/operator_spec_compiler_access.hpp"
#include "prepared_ordinary_schema_traits.hpp"
#include "runtime/runtime_channel_binding.hpp"
#include "runtime/runtime_channel_binding_test_access.hpp"
#include "runtime_channel_binding_schema_tensor_test_support.hpp"
#include "runtime_channel_binding_test_support.hpp"

namespace holoscan::detail {
namespace {

using namespace runtime_channel_binding_test;

struct FailureProbe {
  std::size_t calls{};
  ErrorCode error{ErrorCode::kSuccess};
  static void poison(void* state, ErrorCode error) noexcept {
    auto& self = *static_cast<FailureProbe*>(state);
    ++self.calls;
    self.error = error;
  }
};

// Control work admission independently of Channel poison so competing refusal codes are visible.
// This is a real output binding with a test validator, not a Runtime restart/cancel transaction.
// Changes only work admission while each test keeps real channel capacity and ownership state.
struct WorkAdmissionProbe {
  WorkAdmissionProbe() {
    binding.state = this;
    binding.active = true;
    binding.validate_publication = [](void* state) noexcept {
      auto& self = *static_cast<WorkAdmissionProbe*>(state);
      ++self.validation_calls;
      return self.refusal;
    };
    binding.record_blocked = [](void* state,
                                std::uint32_t) noexcept -> expected<EmitAttempt, Error> {
      ++static_cast<WorkAdmissionProbe*>(state)->blocked_calls;
      // These tests either admit an available slot or reject before capacity registration.
      return make_unexpected(Error{ErrorCode::kProtocolError});
    };
  }

  ExecutionWorkBinding binding{};
  ErrorCode refusal{ErrorCode::kSuccess};
  std::size_t validation_calls{};
  std::size_t blocked_calls{};
};

template <typename T>
void expect_refused_publications(Output<T>& output, const T& value, ErrorCode code,
                                 const WorkAdmissionProbe* work = nullptr) {
  const Sample<T> sample{value, {}};
  const auto check = [code, work](const auto& invoke) {
    const auto previous = work != nullptr ? work->validation_calls : 0U;
    const auto result = invoke();
    EXPECT_FALSE(result);
    if (!result) {
      EXPECT_EQ(result.error().code, code);
    }
    if (work != nullptr) {
      EXPECT_GT(work->validation_calls, previous);
    }
  };
  // Ordinary emit takes copies of these lvalues; only try_emit promises nonconsuming arguments.
  check([&] { return output.emit(value); });
  check([&] { return output.emit(sample); });
  check([&] { return output.try_emit(value); });
  check([&] { return output.try_emit(sample); });
}

void expect_publication_state(RuntimeChannelSession& session, std::uint64_t sequence,
                              std::span<const std::size_t> occupied) {
  const auto current =
      RuntimeChannelSessionTestAccess::direct_attempt_sequence(session, PortId{1U});
  ASSERT_TRUE(current);
  EXPECT_EQ(*current, sequence);
  for (std::size_t index = 0U; index < occupied.size(); ++index) {
    const PortId input{static_cast<std::uint32_t>(index + 2U)};
    const auto reserved = RuntimeChannelSessionTestAccess::direct_reserved_slots(session, input);
    ASSERT_TRUE(reserved);
    EXPECT_EQ(*reserved, 0U);
    const auto state = RuntimeChannelSessionTestAccess::input_reset_state(session, input);
    ASSERT_TRUE(state);
    EXPECT_EQ(state->occupied_samples, occupied[index]);
  }
}

// Keep recipient order explicit: an unrestricted first sink exposes any publication that occurs
// before the second sink's unproven enum requirement is checked.
struct GeneratedFieldAttemptFixture {
  SessionFixture base;
  Output<prepared_schema_test::ScalarsT> output{"output"};
  Input<prepared_schema_test::ScalarsT> first{"input"};
  Input<prepared_schema_test::ScalarsT> second{"input"};
  OperatorSpec output_spec;
  OperatorSpec first_spec;
  OperatorSpec second_spec;
  TensorContractMismatchCapture mismatch;
  std::array<RuntimeChannelPortReplayRecord, 3U> replay;

  explicit GeneratedFieldAttemptFixture(bool producer_promise) {
    base.use_direct_blocking_fanout();
    output_spec.output(output).max_emits_per_compute(8U);
    first_spec.input(first).queue_depth(1U);
    second_spec.input(second).queue_depth(1U).expects_field(
        prepared_schema_test::ScalarsFields::mode, {prepared_schema_test::Mode_Active});
    const auto source = OperatorSpecCompilerAccess::port(output_spec, 0U);
    const auto recipient = OperatorSpecCompilerAccess::port(second_spec, 0U);
    for (auto& port : base.plan.ports) {
      port.payload_identity = source.payload_identity;
      port.serialized_payload_capacity_bytes = source.serialized_payload_capacity_bytes;
    }
    if (producer_promise) {
      // Model the record authored by Graph::configure(output).produces_field().
      constexpr std::array values{prepared_schema_test::Mode_Active};
      const auto promise = authored_schema_field_constraint(
          prepared_schema_test::ScalarsFields::mode, std::span{values});
      base.planned_port(PortId{1U}).field_constraints.push_back(promise.record);
    }
    for (const auto& field : recipient.field_constraints) {
      base.planned_port(PortId{3U}).field_constraints.push_back(field.record);
    }
    for (auto& edge : base.plan.payload_edges) {
      edge.payload_identity = source.payload_identity;
    }
    for (auto& service : base.plan.process_local_channel_services) {
      service.payload_identity = source.payload_identity;
      service.payload_size_bytes =
          source.serialized_payload_capacity_bytes + kSchemaEnvelopeHeaderSize;
    }
    base.plan.generic_output_loans.clear();
    replay = {RuntimeChannelPortReplayRecord{.port = PortId{1U},
                                             .owner = VertexId{1U},
                                             .direction = PortDirection::kOutput,
                                             .declaration = &output,
                                             .type_ops = source.runtime_type_ops,
                                             .tensor_failure = &mismatch},
              RuntimeChannelPortReplayRecord{.port = PortId{2U},
                                             .owner = VertexId{2U},
                                             .direction = PortDirection::kInput,
                                             .declaration = &first,
                                             .type_ops = source.runtime_type_ops},
              RuntimeChannelPortReplayRecord{.port = PortId{3U},
                                             .owner = VertexId{3U},
                                             .direction = PortDirection::kInput,
                                             .declaration = &second,
                                             .type_ops = source.runtime_type_ops}};
  }
};

void check_generated_field_rejection(bool producer_promise) {
  GeneratedFieldAttemptFixture fixture{producer_promise};
  WorkAdmissionProbe work;
  auto session = RuntimeChannelSession::create(fixture.base.plan, fixture.replay);
  ASSERT_TRUE(session);
  FailureProbe cold_route;
  ASSERT_TRUE(RuntimeChannelSessionTestAccess::prepare_direct_attempt(
      **session, PortId{1U}, &cold_route, &FailureProbe::poison));
  ASSERT_TRUE((*session)->bind_continuation_work(VertexId{1U}, &work.binding));
  ASSERT_TRUE((*session)->prepare_activation(VertexId{1U}, 1U, {}));

  prepared_schema_test::ScalarsT supplied;
  supplied.mode = prepared_schema_test::Mode_None;
  const auto rejected = fixture.output.try_emit(supplied);
  ASSERT_FALSE(rejected);
  EXPECT_EQ(rejected.error().code, ErrorCode::kInvalidArgument);
  EXPECT_EQ(supplied.mode, prepared_schema_test::Mode_None);
  EXPECT_EQ(fixture.mismatch.port, PortId{1U});
  EXPECT_EQ(fixture.mismatch.related_port, producer_promise ? PortId{} : PortId{3U});
  EXPECT_EQ(work.binding.action_error, ErrorCode::kSuccess);
  EXPECT_EQ(work.blocked_calls, 0U);
  EXPECT_EQ(cold_route.calls, 0U);
  constexpr std::array<std::size_t, 2U> empty{0U, 0U};
  expect_publication_state(**session, 1U, empty);

  // The same endpoints remain usable; rejection must not leave partial-publication poison.
  supplied.mode = prepared_schema_test::Mode_Active;
  const auto accepted = fixture.output.try_emit(supplied);
  ASSERT_TRUE(accepted);
  EXPECT_TRUE(accepted->accepted());
  EXPECT_EQ(supplied.mode, prepared_schema_test::Mode_Active);
  constexpr std::array<std::size_t, 2U> delivered{1U, 1U};
  expect_publication_state(**session, 2U, delivered);
}

// REQ: RUNTIME-114
// REQ: SCHEMA-021
TEST(RuntimeChannelTryEmit, ProducerFieldPromiseRejectsBeforeAnyAcceptance) {
  // Key setup: Offer a descriptor Tensor field that violates the producer promise.
  // Key assertion: Validation fails before storing a recipient or consuming sequence/capacity
  // authority.
  check_generated_field_rejection(true);
}

// REQ: RUNTIME-114
// REQ: SCHEMA-021
TEST(RuntimeChannelTryEmit, UnprovenRecipientFieldRejectsBeforeAnyFanoutAcceptance) {
  // Key setup: Make one fanout recipient unable to prove the offered field contract.
  // Key assertion: The entire attempt rejects before an earlier compatible recipient can accept
  // it.
  check_generated_field_rejection(false);
}

void check_poison_authority_precedence(bool retire_output) {
  SessionFixture fixture;
  fixture.use_direct_blocking_fanout();
  WorkAdmissionProbe work;
  auto session = RuntimeChannelSession::create(fixture.plan, fixture.replay);
  ASSERT_TRUE(session);
  FailureProbe cold_route;
  ASSERT_TRUE(RuntimeChannelSessionTestAccess::prepare_direct_attempt(
      **session, PortId{1U}, &cold_route, &FailureProbe::poison));
  ASSERT_TRUE((*session)->bind_continuation_work(VertexId{1U}, &work.binding));
  ASSERT_TRUE(RuntimeChannelSessionTestAccess::fail_direct_attempt_after_commits(
      **session, PortId{1U}, 1U));
  constexpr auto kSequenceLimit = std::numeric_limits<std::uint64_t>::max();
  ASSERT_TRUE(RuntimeChannelSessionTestAccess::set_output_next_sequence(
      **session, PortId{1U}, kSequenceLimit - 1U));
  ASSERT_TRUE((*session)->prepare_activation(VertexId{1U}, 1U, {}));
  const auto partial = fixture.source.output.try_emit(std::int32_t{42});
  ASSERT_FALSE(partial);
  ASSERT_EQ(partial.error().code, ErrorCode::kPublicationPartial);
  EXPECT_EQ(work.binding.action_error, ErrorCode::kPublicationPartial);
  const std::array<std::size_t, 2U> delivered{1U, 0U};
  expect_publication_state(**session, kSequenceLimit, delivered);

  work.refusal = ErrorCode::kInvalidArgument;
  work.validation_calls = 0U;
  if (retire_output) {
    ASSERT_TRUE((*session)->retire_activation(VertexId{1U}, 1U, false));
  }
  expect_refused_publications(
      fixture.source.output,
      std::int32_t{43},
      retire_output ? ErrorCode::kStaleEndpoint : ErrorCode::kPublicationPartial);
  EXPECT_EQ(work.validation_calls, 0U);
  EXPECT_EQ(work.blocked_calls, 0U);
  EXPECT_EQ(cold_route.calls, 0U);
  expect_publication_state(**session, kSequenceLimit, delivered);
}

// REQ: RUNTIME-114
TEST(RuntimeChannelTryEmit, InactiveOutputPrecedesPoisonWorkRefusalAndSequenceLimit) {
  // Key setup: Combine an inactive output with other publication refusal conditions.
  // Key assertion: Stale output authority wins without examining work admission or reserving
  // capacity.
  check_poison_authority_precedence(true);
}

// REQ: RUNTIME-114
TEST(RuntimeChannelTryEmit, StickyPartialPrecedesWorkRefusalCapacityAndSequenceLimit) {
  // Key setup: Retain a terminal partial-publication error while later guards could also
  // refuse.
  // Key assertion: The original sticky publication error remains authoritative on another
  // attempt.
  check_poison_authority_precedence(false);
}

// REQ: RUNTIME-114
TEST(RuntimeChannelTryEmit, CapacityStopCauseDoesNotMaskExistingClosedOrPartialFailure) {
  // Key setup: Stop capacity publication after recording an independent closed or partial
  // failure.
  // Key assertion: A later stop marker cannot relabel an existing failure as an ordinary
  // stopped attempt.
  for (const auto prior : {ErrorCode::kSuccess,
                           ErrorCode::kClosed,
                           ErrorCode::kFailure,
                           ErrorCode::kPublicationPartial}) {
    SCOPED_TRACE(static_cast<int>(prior));
    SessionFixture fixture;
    fixture.use_direct_blocking_fanout();
    std::atomic<bool> stop{false};
    WorkAdmissionProbe work;
    auto session = RuntimeChannelSession::create(
        fixture.plan, fixture.replay, {}, RuntimeChannelReadinessWake{.publication_stop = &stop});
    ASSERT_TRUE(session);
    FailureProbe cold_route;
    ASSERT_TRUE(RuntimeChannelSessionTestAccess::prepare_direct_attempt(
        **session, PortId{1U}, &cold_route, &FailureProbe::poison));
    ASSERT_TRUE((*session)->bind_continuation_work(VertexId{1U}, &work.binding));
    ASSERT_TRUE((*session)->prepare_activation(VertexId{1U}, 1U, {}));
    if (prior == ErrorCode::kPublicationPartial) {
      // A real partial fanout creates sticky poison before Stop is accepted.
      ASSERT_TRUE(RuntimeChannelSessionTestAccess::fail_direct_attempt_after_commits(
          **session, PortId{1U}, 1U));
      const auto emitted = fixture.source.output.try_emit(std::int32_t{7});
      ASSERT_FALSE(emitted);
      ASSERT_EQ(emitted.error().code, prior);
    } else if (prior != ErrorCode::kSuccess) {
      RuntimeChannelSessionTestAccess::fail(**session, Error{prior});
    }
    stop.store(true, std::memory_order_release);
    bool stop_caused = true;
    const auto writable = (*session)->cooperative_output_writable(PortId{1U}, &stop_caused);
    ASSERT_FALSE(writable);
    EXPECT_EQ(writable.error().code, prior == ErrorCode::kSuccess ? ErrorCode::kClosed : prior);
    EXPECT_EQ(stop_caused, prior == ErrorCode::kSuccess);
    const std::array<std::size_t, 2U> delivered{prior == ErrorCode::kPublicationPartial ? 1U : 0U,
                                                0U};
    expect_publication_state(
        **session, prior == ErrorCode::kPublicationPartial ? 2U : 1U, delivered);
  }
}

void check_withdrawn_scalar_admission(bool exhaust_capacity_and_sequence) {
  SessionFixture fixture;
  fixture.use_direct_retained_delivery();
  fixture.set_queue_depth(0U, exhaust_capacity_and_sequence ? 1U : 2U);
  WorkAdmissionProbe work;
  auto session = RuntimeChannelSession::create(fixture.plan, fixture.replay);
  ASSERT_TRUE(session);
  FailureProbe cold_route;
  ASSERT_TRUE(RuntimeChannelSessionTestAccess::prepare_direct_attempt(
      **session, PortId{1U}, &cold_route, &FailureProbe::poison));
  ASSERT_TRUE((*session)->bind_continuation_work(VertexId{1U}, &work.binding));
  constexpr auto kSequenceLimit = std::numeric_limits<std::uint64_t>::max();
  ASSERT_TRUE(RuntimeChannelSessionTestAccess::set_output_next_sequence(
      **session, PortId{1U}, exhaust_capacity_and_sequence ? kSequenceLimit - 1U : 1U));
  ASSERT_TRUE((*session)->prepare_activation(VertexId{1U}, 1U, {}));
  const auto accepted = fixture.source.output.try_emit(std::int32_t{7});
  ASSERT_TRUE(accepted);
  ASSERT_TRUE(accepted->accepted());
  EXPECT_GT(work.validation_calls, 0U);
  work.validation_calls = 0U;
  const auto sequence = exhaust_capacity_and_sequence ? kSequenceLimit : 2U;
  const std::array<std::size_t, 1U> delivered{1U};
  expect_publication_state(**session, sequence, delivered);
  const auto writable = (*session)->cooperative_output_writable(PortId{1U});
  ASSERT_TRUE(writable);
  ASSERT_EQ(*writable, !exhaust_capacity_and_sequence);

  // Match the Runtime validator's invalid-phase code while the output remains active.
  work.refusal = ErrorCode::kInvalidArgument;
  const std::int32_t supplied = 42;
  expect_refused_publications(fixture.source.output, supplied, ErrorCode::kInvalidArgument, &work);
  EXPECT_EQ(supplied, 42);
  EXPECT_EQ(work.blocked_calls, 0U);
  EXPECT_EQ(cold_route.calls, 0U);
  expect_publication_state(**session, sequence, delivered);
}

// REQ: RUNTIME-114
TEST(RuntimeChannelTryEmit, WithdrawnWorkAdmissionPreservesScalarPublicationState) {
  // Key setup: Withdraw scalar work admission while its actual channel route remains
  // materialized.
  // Key assertion: The refusal leaves payload, sequence, and reservations unchanged.
  check_withdrawn_scalar_admission(false);
}

// REQ: RUNTIME-114
TEST(RuntimeChannelTryEmit, WorkRefusalPrecedesScalarCapacityAndSequenceLimit) {
  // Key setup: Combine withdrawn scalar work with exhausted capacity and sequence limits.
  // Key assertion: Work refusal is reported before lower-priority capacity or sequence
  // processing.
  check_withdrawn_scalar_admission(true);
}

void check_withdrawn_tensor_admission(bool exhaust_capacity_and_sequence) {
  using namespace runtime_channel_binding_schema_tensor_test;
  TensorSessionFixture fixture;
  fixture.use_direct_retained_delivery();
  fixture.base.set_queue_depth(0U, exhaust_capacity_and_sequence ? 1U : 2U);
  WorkAdmissionProbe work;
  auto session = RuntimeChannelSession::create(fixture.base.plan, fixture.replay);
  ASSERT_TRUE(session);
  FailureProbe cold_route;
  ASSERT_TRUE(RuntimeChannelSessionTestAccess::prepare_direct_attempt(
      **session, PortId{1U}, &cold_route, &FailureProbe::poison));
  ASSERT_TRUE((*session)->bind_continuation_work(VertexId{1U}, &work.binding));
  constexpr auto kSequenceLimit = std::numeric_limits<std::uint64_t>::max();
  ASSERT_TRUE(RuntimeChannelSessionTestAccess::set_output_next_sequence(
      **session, PortId{1U}, exhaust_capacity_and_sequence ? kSequenceLimit - 1U : 1U));
  ASSERT_TRUE((*session)->prepare_activation(VertexId{1U}, 1U, {}));
  auto first = make_owned_tensor_sample(7U);
  ASSERT_TRUE(first);
  const auto accepted = fixture.source.output.try_emit(first->tensor);
  ASSERT_TRUE(accepted);
  ASSERT_TRUE(accepted->accepted());
  EXPECT_GT(work.validation_calls, 0U);
  work.validation_calls = 0U;
  const auto sequence = exhaust_capacity_and_sequence ? kSequenceLimit : 2U;
  const std::array<std::size_t, 1U> delivered{1U};
  expect_publication_state(**session, sequence, delivered);
  const auto writable = (*session)->cooperative_output_writable(PortId{1U});
  ASSERT_TRUE(writable);
  ASSERT_EQ(*writable, !exhaust_capacity_and_sequence);

  work.refusal = ErrorCode::kInvalidArgument;
  auto supplied = make_owned_tensor_sample(42U);
  ASSERT_TRUE(supplied);
  {
    const Tensor value = std::move(supplied->tensor);
    ASSERT_NE(value.data(), nullptr);
    ASSERT_EQ(value.nbytes(), sizeof(std::uint64_t));
    expect_refused_publications(fixture.source.output, value, ErrorCode::kInvalidArgument, &work);
    EXPECT_EQ(value.data(), supplied->data);
    EXPECT_EQ(*static_cast<const std::uint64_t*>(value.data()), 42U);
    EXPECT_EQ(supplied->releases->load(std::memory_order_relaxed), 0U);
    expect_publication_state(**session, sequence, delivered);
  }
  // The session and its occupied first slot still live, so this proves no refused retention.
  EXPECT_EQ(supplied->releases->load(std::memory_order_relaxed), 1U);
  EXPECT_EQ(first->releases->load(std::memory_order_relaxed), 0U);
  EXPECT_EQ(work.blocked_calls, 0U);
  EXPECT_EQ(cold_route.calls, 0U);
}

// REQ: RUNTIME-114
TEST(RuntimeChannelTryEmit, WithdrawnWorkAdmissionRetainsOnlyCallerTensorOwnership) {
  // Key setup: Withdraw admission before offering an owning Tensor to a real recipient.
  // Key assertion: No recipient retention is created; the caller remains the only Tensor owner.
  check_withdrawn_tensor_admission(false);
}

// REQ: RUNTIME-114
TEST(RuntimeChannelTryEmit, WorkRefusalPrecedesTensorCapacityAndSequenceLimit) {
  // Key setup: Combine Tensor work refusal with otherwise blocking capacity and sequence
  // exhaustion.
  // Key assertion: The work error wins without importing or retaining the offered Tensor.
  check_withdrawn_tensor_admission(true);
}

// REQ: RUNTIME-114
TEST(RuntimeChannelTryEmit, FullSlotPreservesPayloadSequenceAndReservations) {
  // Key setup: Fill the real single-slot direct route, then attempt one more scalar
  // publication.
  // Key assertion: Blocked admission stores nothing and preserves the next publication
  // sequence.
  SessionFixture fixture;
  fixture.use_one_slot_direct_retained_delivery();
  auto session = RuntimeChannelSession::create(fixture.plan, fixture.replay);
  ASSERT_TRUE(session);
  FailureProbe failure;
  ASSERT_TRUE(RuntimeChannelSessionTestAccess::prepare_direct_attempt(
      **session, PortId{1U}, &failure, &FailureProbe::poison));
  ASSERT_TRUE((*session)->prepare_activation(VertexId{1U}, 1U, {}));
  const std::int32_t value = 42;
  auto first = RuntimeChannelSessionTestAccess::try_emit_scalar(**session, PortId{1U}, value);
  ASSERT_TRUE(first);
  EXPECT_TRUE(*first);
  auto blocked = RuntimeChannelSessionTestAccess::try_emit_scalar(**session, PortId{1U}, value);
  ASSERT_TRUE(blocked);
  EXPECT_FALSE(*blocked);
  EXPECT_EQ(value, 42);
  auto sequence = RuntimeChannelSessionTestAccess::direct_attempt_sequence(**session, PortId{1U});
  ASSERT_TRUE(sequence);
  EXPECT_EQ(*sequence, 2U);
  auto reserved = RuntimeChannelSessionTestAccess::direct_reserved_slots(**session, PortId{2U});
  ASSERT_TRUE(reserved);
  EXPECT_EQ(*reserved, 0U);
  auto input = RuntimeChannelSessionTestAccess::input_reset_state(**session, PortId{2U});
  ASSERT_TRUE(input);
  EXPECT_EQ(input->occupied_samples, 1U);
  EXPECT_EQ(failure.calls, 0U);
  EXPECT_TRUE((*session)->retire_activation(VertexId{1U}, 1U, true));
}

// REQ: RUNTIME-114
TEST(RuntimeChannelTryEmit, SecondFullRecipientRollsBackFirstClaimAndWakesProducer) {
  // Key setup: Fill the second recipient while the first fanout recipient still has credit.
  // Key assertion: Rollback returns the first claim; releasing the full recipient wakes the
  // publisher.
  SessionFixture fixture;
  fixture.use_direct_blocking_fanout();
  std::size_t producer_wakes{};
  auto session = RuntimeChannelSession::create(
      fixture.plan,
      fixture.replay,
      {},
      RuntimeChannelReadinessWake{.state = &producer_wakes,
                                  .signal = [](void*) noexcept {},
                                  .signal_owner_progress =
                                      [](void* state, VertexId owner) noexcept {
                                        if (owner == VertexId{1U})
                                          ++*static_cast<std::size_t*>(state);
                                      }});
  ASSERT_TRUE(session);
  const std::int32_t incumbent = 7;
  ASSERT_TRUE(RuntimeChannelSessionTestAccess::inject_direct_inline_payload(
      **session,
      PortId{3U},
      std::as_bytes(std::span{&incumbent, 1U}),
      SampleMetadata{.sequence = 1U,
                     .byte_size = sizeof(incumbent),
                     .payload_kind = PayloadKind::kInlineTyped}));
  FailureProbe failure;
  ASSERT_TRUE(RuntimeChannelSessionTestAccess::prepare_direct_attempt(
      **session, PortId{1U}, &failure, &FailureProbe::poison));
  ASSERT_TRUE((*session)->prepare_activation(VertexId{1U}, 1U, {}));
  auto blocked = RuntimeChannelSessionTestAccess::try_emit_scalar(**session, PortId{1U}, 42);
  ASSERT_TRUE(blocked);
  EXPECT_FALSE(*blocked);
  auto sequence = RuntimeChannelSessionTestAccess::direct_attempt_sequence(**session, PortId{1U});
  ASSERT_TRUE(sequence);
  EXPECT_EQ(*sequence, 1U);
  for (const PortId port : {PortId{2U}, PortId{3U}}) {
    auto reserved = RuntimeChannelSessionTestAccess::direct_reserved_slots(**session, port);
    ASSERT_TRUE(reserved);
    EXPECT_EQ(*reserved, 0U);
  }
  auto first = RuntimeChannelSessionTestAccess::input_reset_state(**session, PortId{2U});
  ASSERT_TRUE(first);
  EXPECT_EQ(first->occupied_samples, 0U);
  EXPECT_EQ(producer_wakes, 1U);
  EXPECT_EQ(failure.calls, 0U);
  EXPECT_TRUE((*session)->retire_activation(VertexId{1U}, 1U, true));
}

// REQ: RUNTIME-114
TEST(RuntimeChannelTryEmit, PartialFailurePoisonsWorkAndLegacyEmitEvenWhenIgnored) {
  // Key setup: Inject a failure after one fanout store has already committed.
  // Key assertion: Partial acceptance poisons later attempts and ordinary emit even if the
  // caller ignores it.
  SessionFixture fixture;
  fixture.use_direct_blocking_fanout();
  auto session = RuntimeChannelSession::create(fixture.plan, fixture.replay);
  ASSERT_TRUE(session);
  FailureProbe failure;
  ASSERT_TRUE(RuntimeChannelSessionTestAccess::prepare_direct_attempt(
      **session, PortId{1U}, &failure, &FailureProbe::poison));
  ASSERT_TRUE(RuntimeChannelSessionTestAccess::fail_direct_attempt_after_commits(
      **session, PortId{1U}, 1U));
  ASSERT_TRUE((*session)->prepare_activation(VertexId{1U}, 1U, {}));
  auto partial = RuntimeChannelSessionTestAccess::try_emit_scalar(**session, PortId{1U}, 42);
  ASSERT_FALSE(partial);
  EXPECT_EQ(partial.error().code, ErrorCode::kPublicationPartial);
  EXPECT_EQ(failure.calls, 1U);
  EXPECT_EQ(failure.error, ErrorCode::kPublicationPartial);
  auto retry = RuntimeChannelSessionTestAccess::try_emit_scalar(**session, PortId{1U}, 42);
  EXPECT_FALSE(retry);
  EXPECT_FALSE(fixture.source.output.emit(std::int32_t{42}));
  auto sequence = RuntimeChannelSessionTestAccess::direct_attempt_sequence(**session, PortId{1U});
  ASSERT_TRUE(sequence);
  EXPECT_EQ(*sequence, 2U);
  for (const PortId port : {PortId{2U}, PortId{3U}}) {
    auto reserved = RuntimeChannelSessionTestAccess::direct_reserved_slots(**session, port);
    ASSERT_TRUE(reserved);
    EXPECT_EQ(*reserved, 0U);
  }
}

// REQ: RUNTIME-114
TEST(RuntimeChannelTryEmit, TransportIsUnsupportedRatherThanBlocked) {
  // Key setup: Use a transported route without a complete direct-reservation proof.
  // Key assertion: Unsupported capability is an error, never a retryable capacity-blocked
  // result.
  SessionFixture fixture;
  auto session = RuntimeChannelSession::create(fixture.plan, fixture.replay);
  ASSERT_TRUE(session);
  FailureProbe failure;
  auto prepared = RuntimeChannelSessionTestAccess::prepare_direct_attempt(
      **session, PortId{1U}, &failure, &FailureProbe::poison);
  ASSERT_FALSE(prepared);
  EXPECT_EQ(prepared.error().code, ErrorCode::kNotSupported);
  EXPECT_EQ(failure.calls, 0U);
}

// REQ: RUNTIME-114
TEST(RuntimeChannelTryEmit, ZeroStoreFailureIsAnErrorWithNoPublicationOrPoison) {
  // Key setup: Fail a direct attempt before its first recipient store.
  // Key assertion: No publication is accepted and no partial-publication poison is installed.
  SessionFixture fixture;
  fixture.use_one_slot_direct_retained_delivery();
  auto session = RuntimeChannelSession::create(fixture.plan, fixture.replay);
  ASSERT_TRUE(session);
  FailureProbe failure;
  ASSERT_TRUE(RuntimeChannelSessionTestAccess::prepare_direct_attempt(
      **session, PortId{1U}, &failure, &FailureProbe::poison));
  ASSERT_TRUE(RuntimeChannelSessionTestAccess::fail_direct_attempt_after_commits(
      **session, PortId{1U}, 0U));
  ASSERT_TRUE((*session)->prepare_activation(VertexId{1U}, 1U, {}));
  auto failed = RuntimeChannelSessionTestAccess::try_emit_scalar(**session, PortId{1U}, 42);
  ASSERT_FALSE(failed);
  EXPECT_EQ(failed.error().code, ErrorCode::kFailure);
  auto sequence = RuntimeChannelSessionTestAccess::direct_attempt_sequence(**session, PortId{1U});
  ASSERT_TRUE(sequence);
  EXPECT_EQ(*sequence, 1U);
  EXPECT_EQ(failure.calls, 0U);
  auto retried = RuntimeChannelSessionTestAccess::try_emit_scalar(**session, PortId{1U}, 42);
  ASSERT_TRUE(retried);
  EXPECT_TRUE(*retried);
  EXPECT_TRUE((*session)->retire_activation(VertexId{1U}, 1U, true));
}

// REQ: RUNTIME-114
TEST(RuntimeChannelTryEmit, StaleCommitAndRollbackPreserveNewReservation) {
  // Key setup: Reuse a slot generation after retaining an older reservation identity.
  // Key assertion: Neither stale commit nor rollback can disturb the replacement reservation.
  SessionFixture fixture;
  fixture.use_one_slot_direct_retained_delivery();
  auto session = RuntimeChannelSession::create(fixture.plan, fixture.replay);
  ASSERT_TRUE(session);
  FailureProbe failure;
  ASSERT_TRUE(RuntimeChannelSessionTestAccess::prepare_direct_attempt(
      **session, PortId{1U}, &failure, &FailureProbe::poison));
  ASSERT_TRUE((*session)->prepare_activation(VertexId{1U}, 1U, {}));
  auto preserved = RuntimeChannelSessionTestAccess::stale_direct_attempt_preserves_new_claim(
      **session, PortId{1U});
  ASSERT_TRUE(preserved);
  EXPECT_TRUE(*preserved);
  EXPECT_TRUE((*session)->retire_activation(VertexId{1U}, 1U, true));
}

// REQ: RUNTIME-114
TEST(RuntimeChannelTryEmit, BlockedTensorRetainsCallerOwnershipWithoutRecipientRetention) {
  // Key setup: Fill the real Tensor recipient slot and offer another caller-owned value.
  // Key assertion: Blocking preserves caller ownership without adding recipient retention.
  runtime_channel_binding_schema_tensor_test::TensorSessionFixture fixture;
  fixture.use_direct_retained_delivery();
  fixture.base.set_queue_depth(0U, 1U);
  auto session = RuntimeChannelSession::create(fixture.base.plan, fixture.replay);
  ASSERT_TRUE(session);
  FailureProbe failure;
  ASSERT_TRUE(RuntimeChannelSessionTestAccess::prepare_direct_attempt(
      **session, PortId{1U}, &failure, &FailureProbe::poison));
  ASSERT_TRUE((*session)->prepare_activation(VertexId{1U}, 1U, {}));
  auto first = runtime_channel_binding_schema_tensor_test::make_owned_tensor_sample(7U);
  auto blocked = runtime_channel_binding_schema_tensor_test::make_owned_tensor_sample(42U);
  ASSERT_TRUE(first);
  ASSERT_TRUE(blocked);
  const Sample<Tensor> first_sample{std::move(first->tensor), {}};
  auto committed =
      RuntimeChannelSessionTestAccess::try_emit_tensor(**session, PortId{1U}, first_sample);
  ASSERT_TRUE(committed);
  EXPECT_TRUE(*committed);
  {
    const Sample<Tensor> supplied{std::move(blocked->tensor), {}};
    auto result = RuntimeChannelSessionTestAccess::try_emit_tensor(**session, PortId{1U}, supplied);
    ASSERT_TRUE(result);
    EXPECT_FALSE(*result);
    EXPECT_EQ(blocked->releases->load(std::memory_order_relaxed), 0U);
  }
  // No recipient retained the refused backing, so destroying the caller's value releases it.
  EXPECT_EQ(blocked->releases->load(std::memory_order_relaxed), 1U);
  EXPECT_EQ(failure.calls, 0U);
  EXPECT_TRUE((*session)->retire_activation(VertexId{1U}, 1U, true));
}

}  // namespace
}  // namespace holoscan::detail
