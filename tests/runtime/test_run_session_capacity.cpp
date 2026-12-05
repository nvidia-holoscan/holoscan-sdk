/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>

#include <gtest/gtest.h>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/readiness_source.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/run_session.hpp>
#include <holoscan/time/manual_clock.hpp>
#include <holoscan/time/realtime_clock.hpp>
#include "common/allocation_counter.hpp"
#include "runtime/lifecycle_control_state.hpp"
#include "runtime/runtime_channel_binding_test_access.hpp"
#include "runtime/runtime_phase_counters.hpp"
#include "runtime/runtime_test_access.hpp"
#include "runtime/runtime_test_controls.hpp"

namespace holoscan {
namespace {
using namespace std::chrono_literals;

struct CapacityWorkEvidence {
  std::mutex mutex;
  std::condition_variable condition;
  bool blocked_returned{};
  bool ignore_blocked{};
  bool timed{};
  bool hold_after_capacity_request{};
  bool release_capacity_request{};
  bool fail_after_capacity_request{};
  bool check_allocations{};
  bool exhaust_allocations{};
  bool lifecycle_enabled{};
  std::array<std::size_t, 5U> allocations{};
  std::uint32_t allocation_calls{};
  std::array<ActivationReason, 2> status{};
  bool second_publication_rejected{};
  std::size_t turns{};
  std::size_t received{};
  std::array<std::uint32_t, 2> values{};
  std::array<Tag, 2> tags{};
  std::array<Tag, 2> origins{};
};

// Scope the existing thread-local allocation controls to the actual bound public API call.
// Tests separately count normal calls and exhaust allocation while preserving their result.
template <class Function>
auto observe_work_allocations(CapacityWorkEvidence& evidence, std::size_t index,
                              Function&& function) {
  if (!evidence.check_allocations)
    return function();
  test::ScopedAllocationCounter allocations;
  test::ScopedAllocationExhaustion exhaustion{
      evidence.exhaust_allocations ? 0U : std::numeric_limits<std::size_t>::max()};
  auto result = function();
  evidence.allocations[index] = allocations.count();
  evidence.allocation_calls |= 1U << index;
  return result;
}

class CapacityWorkSource final : public Operator<> {
 public:
  explicit CapacityWorkSource(std::shared_ptr<CapacityWorkEvidence> evidence)
      : evidence_(std::move(evidence)) {}
  Output<std::uint32_t> output;
  void setup(OperatorSpec& spec) override {
    spec.output(output, "output").max_emits_per_compute(4U);
    spec.notification_source(notification_, "notification").capacity(1U);
    if (evidence_->lifecycle_enabled)
      spec.lifecycle().stage(LifecycleStage::kStart, &CapacityWorkSource::start_stage);
  }
  LifecycleStatus start_stage(LifecycleContext&) noexcept { return LifecycleStatus::kOk; }
  Contract contract() const override {
    Contract result;
    result.trigger(OnNotified{notification_}).allow_continuation().seed_on_run_start();
    if (evidence_->timed)
      result.max_start_delay(10ms).on_violation(OnViolation::kEmitWitness);
    return result;
  }
  expected<void, Error> compute(ExecutionContext& context) override {
    const auto index = evidence_->turns++;
    if (index >= evidence_->tags.size())
      return make_unexpected(Error{ErrorCode::kFailure});
    auto origin = context.origin_tag();
    if (!origin)
      return make_unexpected(origin.error());
    evidence_->tags[index] = context.tag();
    evidence_->status[index] = context.activation().reason;
    evidence_->origins[index] = *origin;
    if (index == 0U) {
      const std::uint32_t first = 41U;
      auto accepted =
          observe_work_allocations(*evidence_, 0U, [&] { return output.try_emit(first); });
      if (!accepted || !accepted->accepted() || accepted->wait_token())
        return make_unexpected(Error{ErrorCode::kFailure});
      auto blocked =
          observe_work_allocations(*evidence_, 1U, [&] { return output.try_emit(pending_); });
      if (!blocked)
        return make_unexpected(Error{ErrorCode::kFailure});
      const auto wait_token = blocked->wait_token();
      if (!blocked->blocked() || !wait_token.has_value() || pending_ != 42U)
        return make_unexpected(Error{ErrorCode::kFailure});
      expected<void, Error> action;
      if (evidence_->ignore_blocked) {
        // Ignoring the blocked result must not permit another publication or implicit finish.
        evidence_->second_publication_rejected = !output.emit(std::uint32_t{99U});
      } else {
        action = observe_work_allocations(*evidence_, 2U, [&] {
          return context.request_continuation_when_writable(*wait_token);
        });
      }
      {
        const std::scoped_lock lock{evidence_->mutex};
        evidence_->blocked_returned = true;
      }
      evidence_->condition.notify_all();
      if (evidence_->hold_after_capacity_request) {
        std::unique_lock lock{evidence_->mutex};
        if (!evidence_->condition.wait_for(
                lock, 5s, [&] { return evidence_->release_capacity_request; }))
          return make_unexpected(Error{ErrorCode::kTimeout});
        if (evidence_->fail_after_capacity_request)
          return make_unexpected(Error{ErrorCode::kFailure, "capacity_callback_failure"});
      }
      return action;
    }
    auto accepted =
        observe_work_allocations(*evidence_, 3U, [&] { return output.try_emit(pending_); });
    if (!accepted || !accepted->accepted() || accepted->wait_token())
      return make_unexpected(Error{ErrorCode::kFailure});
    return observe_work_allocations(*evidence_, 4U, [&] { return context.complete_work_item(); });
  }

 private:
  std::shared_ptr<CapacityWorkEvidence> evidence_;
  NotificationSource notification_;
  std::uint32_t pending_{42U};
};

class CapacityWorkSink final : public Operator<> {
 public:
  explicit CapacityWorkSink(std::shared_ptr<CapacityWorkEvidence> evidence)
      : evidence_(std::move(evidence)) {}
  Input<std::uint32_t> input;
  void setup(OperatorSpec& spec) override { spec.input(input, "input").queue_depth(1U); }
  Contract contract() const override {
    Contract result;
    result.trigger(OnEach{input});
    return result;
  }
  expected<void, Error> compute(ExecutionContext& context) override {
    const auto index = evidence_->received++;
    if (index >= evidence_->values.size())
      return make_unexpected(Error{ErrorCode::kFailure});
    auto sample = input.receive();
    if (!sample)
      return make_unexpected(sample.error());
    evidence_->values[index] = sample->data;
    if (index == 0U) {
      std::unique_lock lock{evidence_->mutex};
      if (!evidence_->condition.wait_for(lock, 2s, [&] { return evidence_->blocked_returned; }))
        return make_unexpected(Error{ErrorCode::kFailure});
    } else {
      context.request_completion();
    }
    return {};
  }

 private:
  std::shared_ptr<CapacityWorkEvidence> evidence_;
};

struct UnrelatedAdmissionProgress {
  std::mutex mutex;
  std::condition_variable changed;
  std::size_t calls{};
};

class UnrelatedAdmissionClock final : public Operator<> {
 public:
  explicit UnrelatedAdmissionClock(std::shared_ptr<UnrelatedAdmissionProgress> progress)
      : progress_(std::move(progress)) {}
  Contract contract() const override {
    Contract result;
    result.trigger(OnClock{.period = 1ms});
    return result;
  }
  expected<void, Error> compute(ExecutionContext&) override {
    const std::lock_guard lock(progress_->mutex);
    ++progress_->calls;
    progress_->changed.notify_all();
    return {};
  }

 private:
  std::shared_ptr<UnrelatedAdmissionProgress> progress_;
};

ExecutionPlan capacity_work_plan(
    const std::shared_ptr<CapacityWorkEvidence>& evidence, bool split,
    const std::shared_ptr<ManualClock>& clock = {},
    const std::shared_ptr<UnrelatedAdmissionProgress>& unrelated = {}) {
  Graph graph{"cooperative-capacity"};
  const auto source = graph.op<CapacityWorkSource>("source", evidence);
  const auto sink = graph.op<CapacityWorkSink>("sink", evidence);
  graph.add_flow(source->output, sink->input, ConnectionOptions{.queue_depth = 1U});
  if (evidence->lifecycle_enabled)
    graph.lifecycle().allow_external_restart(source);
  if (split) {
    graph.partition("source").add(source);
    graph.partition("sink").add(sink);
  } else {
    graph.partition("both").add(source).add(sink);
  }
  if (unrelated) {
    const auto clock_owner = graph.op<UnrelatedAdmissionClock>("unrelated", unrelated);
    graph.partition("unrelated").add(clock_owner);
  }
  graph.set_default_clock(clock ? graph.bind_shared_clock("clock", clock)
                                : graph.add_clock<RealtimeClock>("clock"));
  CompileOptions options;
  if (evidence->lifecycle_enabled)
    options.lifecycle_transactions = LifecycleTransactionOptions{
        .max_pending_requests = 8U,
        .max_pending_transactions = 8U,
        .max_receipts = 16U,
        .max_fenced_operators = 8U,
        .max_candidate_generations = 8U,
        .max_events = 128U,
        .max_audit_records = 32U,
        .max_quiesce_records = 32U,
        .max_rollback_records = 64U,
    };
  return compile(graph, options);
}

void wait_capacity_work(RunSession& session) {
  const bool finished = session.wait_for(3s);
  if (!finished)
    session.request_stop();
  session.wait();
  EXPECT_TRUE(finished);
}

// REQ: RUNTIME-114
TEST(RuntimeContinuationCapacity, RetainsBlockedValueAndResumesInSameAndSplitPartitions) {
  for (const bool split : {false, true}) {
    SCOPED_TRACE(split);
    auto evidence = std::make_shared<CapacityWorkEvidence>();
    auto plan = capacity_work_plan(evidence, split);
    ASSERT_TRUE(plan.ok()) << plan.json();
    auto session = run_async(plan);
    wait_capacity_work(session);
    EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
    EXPECT_TRUE(session.diagnostics().empty());
    EXPECT_EQ(evidence->turns, 2U);
    EXPECT_EQ(evidence->received, 2U);
    EXPECT_EQ(evidence->values, (std::array<std::uint32_t, 2>{41U, 42U}));
    EXPECT_NE(evidence->tags[0], evidence->tags[1]);
    EXPECT_EQ(evidence->origins[0], evidence->tags[0]);
    EXPECT_EQ(evidence->origins[1], evidence->tags[0]);
  }
}

// REQ: RUNTIME-114
TEST(RuntimeContinuationCapacity, ActualAcceptedBlockedAndWritableActionsAllocateNoMemory) {
  for (const bool exhaust : {false, true}) {
    SCOPED_TRACE(exhaust);
    auto evidence = std::make_shared<CapacityWorkEvidence>();
    evidence->check_allocations = true;
    evidence->exhaust_allocations = exhaust;
    // The same owner cannot consume the depth-one output before the source returns. This makes
    // the second attempt genuinely blocked while counting only each public API invocation.
    const auto plan = capacity_work_plan(evidence, false);
    ASSERT_TRUE(plan.ok()) << plan.json();
    auto session = run_async(plan);
    wait_capacity_work(session);
    ASSERT_EQ(session.termination(), RunTermination::kRequestedCompleted);
    EXPECT_TRUE(session.diagnostics().empty());
    EXPECT_EQ(evidence->allocation_calls, 0x1fU);
    EXPECT_EQ(evidence->allocations, (std::array<std::size_t, 5U>{}));
    EXPECT_EQ(evidence->values, (std::array<std::uint32_t, 2U>{41U, 42U}));
    EXPECT_EQ(evidence->turns, 2U);
  }
}

// A seeded notification owner requests one real continuation, then ends its source from
// the second callback; the runtime must retire both actions without another turn.
class AllocationActionsWork final : public Operator<> {
 public:
  explicit AllocationActionsWork(std::shared_ptr<CapacityWorkEvidence> evidence)
      : evidence_(std::move(evidence)) {}
  void setup(OperatorSpec& spec) override {
    spec.notification_source(source_, "source").capacity(1U);
  }
  Contract contract() const override {
    Contract result;
    result.trigger(OnNotified{source_}).allow_continuation().seed_on_run_start();
    return result;
  }
  expected<void, Error> compute(ExecutionContext& context) override {
    const auto turn = evidence_->turns++;
    if (turn == 0U) {
      return observe_work_allocations(
          *evidence_, 0U, [&] { return context.request_continuation(); });
    }
    if (turn == 1U) {
      return observe_work_allocations(
          *evidence_, 1U, [&] { return context.request_source_end_of_stream(); });
    }
    return make_unexpected(Error{ErrorCode::kFailure});
  }

 private:
  std::shared_ptr<CapacityWorkEvidence> evidence_;
  NotificationSource source_;
};

// REQ: RUNTIME-113
// REQ: RUNTIME-115
TEST(RuntimeContinuationCapacity, ActualContinuationAndSourceEndActionsAllocateNoMemory) {
  for (const bool exhaust : {false, true}) {
    SCOPED_TRACE(exhaust);
    auto evidence = std::make_shared<CapacityWorkEvidence>();
    evidence->check_allocations = true;
    evidence->exhaust_allocations = exhaust;
    Graph graph{"allocation-work-actions"};
    graph.op<AllocationActionsWork>("work", evidence);
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    const auto plan = compile(graph);
    ASSERT_TRUE(plan.ok()) << plan.json();
    auto session = run_async(plan);
    wait_capacity_work(session);
    EXPECT_EQ(session.termination(), RunTermination::kCompleted);
    EXPECT_TRUE(session.diagnostics().empty());
    EXPECT_EQ(evidence->allocation_calls, 0x3U);
    EXPECT_EQ(evidence->allocations, (std::array<std::size_t, 5U>{}));
    EXPECT_EQ(evidence->turns, 2U);
  }
}

class EmbeddedCapacitySource final : public Graph {
 public:
  explicit EmbeddedCapacitySource(std::shared_ptr<CapacityWorkEvidence> evidence)
      : evidence_(std::move(evidence)) {}
  Output<std::uint32_t> output{"output"};
  ClockKey clock;

 protected:
  void compose() override {
    const auto source = op<CapacityWorkSource>("source", evidence_);
    export_output(output, source->output);
    clock = import_clock("clock");
    set_default_clock(clock);
  }

 private:
  std::shared_ptr<CapacityWorkEvidence> evidence_;
};

class EmbeddedCapacitySink final : public Graph {
 public:
  explicit EmbeddedCapacitySink(std::shared_ptr<CapacityWorkEvidence> evidence)
      : evidence_(std::move(evidence)) {}
  Input<std::uint32_t> input{"input"};
  ClockKey clock;

 protected:
  void compose() override {
    const auto sink = op<CapacityWorkSink>("sink", evidence_);
    export_input(input, sink->input);
    clock = import_clock("clock");
    set_default_clock(clock);
  }

 private:
  std::shared_ptr<CapacityWorkEvidence> evidence_;
};

// REQ: RUNTIME-114
TEST(RuntimeContinuationCapacity, EmbeddedInterfacesKeepOperatorAndVertexIdentitiesDistinct) {
  for (const bool split : {false, true}) {
    SCOPED_TRACE(split);
    auto evidence = std::make_shared<CapacityWorkEvidence>();
    Graph graph{"embedded-capacity-identities"};
    // The earlier child's interface contributes a VertexId, but no OperatorInstanceId.
    const auto sink = graph.embed<EmbeddedCapacitySink>("a-sink", evidence);
    const auto source = graph.embed<EmbeddedCapacitySource>("z-source", evidence);
    graph.add_flow(source->output, sink->input, ConnectionOptions{.queue_depth = 1U});
    const auto clock = graph.add_clock<RealtimeClock>("clock");
    graph.set_default_clock(clock);
    graph.bind_clock(source, source->clock, clock);
    graph.bind_clock(sink, sink->clock, clock);
    if (split) {
      graph.partition("source").add(source);
      graph.partition("sink").add(sink);
    } else {
      graph.partition("both").add(source).add(sink);
    }
    const auto plan = compile(graph);
    ASSERT_TRUE(plan.ok()) << plan.json();
    ASSERT_EQ(plan.operator_continuations().size(), 1U);
    const auto vertices = plan.graph().vertices();
    const auto source_vertex = std::find_if(vertices.begin(), vertices.end(), [](const auto& row) {
      return row.kind == VertexKind::kOperator && row.name == "source";
    });
    ASSERT_NE(source_vertex, vertices.end());
    ASSERT_NE(plan.operator_continuations().front().owner.id, source_vertex->id.value);
    auto session = run_async(plan);
    wait_capacity_work(session);
    EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
    EXPECT_TRUE(session.diagnostics().empty());
    EXPECT_EQ(evidence->turns, 2U);
    EXPECT_EQ(evidence->received, 2U);
    EXPECT_EQ(evidence->values, (std::array<std::uint32_t, 2>{41U, 42U}));
    EXPECT_NE(evidence->tags[0], evidence->tags[1]);
    EXPECT_EQ(evidence->origins[0], evidence->tags[0]);
    EXPECT_EQ(evidence->origins[1], evidence->tags[0]);
  }
}

// REQ: RUNTIME-114
TEST(RuntimeContinuationCapacity, IgnoredBlockedAttemptCannotRepublishOrImplicitlyComplete) {
  auto evidence = std::make_shared<CapacityWorkEvidence>();
  evidence->ignore_blocked = true;
  auto plan = capacity_work_plan(evidence, false);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  wait_capacity_work(session);
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  EXPECT_EQ(evidence->turns, 1U);
  EXPECT_TRUE(evidence->second_publication_rejected);
}

// REQ: RUNTIME-114
TEST(RuntimeContinuationCapacity, CapacityLossAfterFreezeUsesFreshTagAndOriginalDeadline) {
  auto evidence = std::make_shared<CapacityWorkEvidence>();
  evidence->timed = true;
  auto clock = std::make_shared<ManualClock>(5'000'000);
  auto control = std::make_shared<detail::RuntimeContinuationCapacityTestControl>();
  auto plan = capacity_work_plan(evidence, false, clock);
  ASSERT_TRUE(plan.ok()) << plan.json();
  plan = detail::RuntimeTestPlanAccess::with_continuation_capacity_control(plan, control);
  auto session = run_async(plan);
  const bool paused = control->wait_until_paused();
  clock->advance_to(25'000'000);
  control->release();
  if (!paused)
    session.request_stop();
  wait_capacity_work(session);
  ASSERT_TRUE(paused);
  EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
  ASSERT_EQ(evidence->turns, 2U);
  EXPECT_NE(control->resumed_tag, control->first_tag);
  EXPECT_EQ(evidence->tags[1], control->resumed_tag);
  EXPECT_EQ(control->first_runnable.timestamp_ns, 5'000'000);
  EXPECT_EQ(control->resumed_runnable, control->first_runnable);
  EXPECT_EQ(evidence->status[0], ActivationReason::kNominal);
  EXPECT_EQ(evidence->status[1], ActivationReason::kMaxStartDelayExceeded);
  EXPECT_EQ(evidence->origins[1], evidence->tags[0]);
  EXPECT_EQ(evidence->values, (std::array<std::uint32_t, 2>{41U, 42U}));
}

// REQ: RUNTIME-114
// REQ: RUNTIME-116
TEST(RuntimeContinuationCapacity, StopBeforeWritableRecheckReleasesFrozenWorkClaim) {
  auto evidence = std::make_shared<CapacityWorkEvidence>();
  evidence->lifecycle_enabled = true;
  const auto control = std::make_shared<detail::RuntimeContinuationCapacityTestControl>(true);
  auto plan = capacity_work_plan(evidence, false);
  ASSERT_TRUE(plan.ok()) << plan.json();
  ASSERT_TRUE(plan.lifecycle_transaction_capacity().has_value());
  const auto retained = detail::ExecutionPlanAccess::retain(plan);
  ASSERT_TRUE(retained);
  const auto owner = std::ranges::find_if(
      retained->ports, [](const auto& port) { return port.direction == PortDirection::kOutput; });
  ASSERT_NE(owner, retained->ports.end());
  plan = detail::RuntimeTestPlanAccess::with_continuation_capacity_control(plan, control);
  auto session = run_async(plan);
  struct Cleanup {
    detail::RuntimeContinuationCapacityTestControl& control;
    RunSession& session;
    ~Cleanup() {
      control.release();
      session.request_stop();
      session.wait();
    }
  };
  const Cleanup cleanup{*control, session};
  ASSERT_TRUE(control->wait_until_paused());
  ASSERT_NE(control->admission, nullptr);
  ASSERT_EQ(control->selected_owner, owner->owner);
  ASSERT_TRUE(control->admission->enabled());
  ASSERT_TRUE(control->admission->work_admission_enabled());
  {
    auto lock = control->admission->lock_work_admission();
    ASSERT_TRUE(lock.owns_lock());
    ASSERT_FALSE(control->admission->work_blocked_locked(owner->owner));
    ASSERT_FALSE(control->admission->claim_work_locked(owner->owner));
  }
  session.request_stop();
  control->release();
  ASSERT_TRUE(session.wait_for(3s));
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kStopped);
  EXPECT_TRUE(session.diagnostics().empty());
  EXPECT_EQ(evidence->turns, 1U);
  bool reclaimed{};
  {
    auto lock = control->admission->lock_work_admission();
    ASSERT_TRUE(lock.owns_lock());
    EXPECT_FALSE(control->admission->work_blocked_locked(owner->owner));
    reclaimed = control->admission->claim_work_locked(owner->owner);
  }
  EXPECT_TRUE(reclaimed);
  if (reclaimed)
    control->admission->release_work(owner->owner);
}

// REQ: RUNTIME-116
// CONDITIONS: Hold the actual admission mutex while a relevant callback is paused at the
// existing capacity seam. An unrelated clock partition must still freeze, dispatch and park.
TEST(RuntimeContinuationCapacity, UnrelatedPartitionProgressesWhileAdmissionIsHeld) {
  auto evidence = std::make_shared<CapacityWorkEvidence>();
  evidence->lifecycle_enabled = true;
  auto progress = std::make_shared<UnrelatedAdmissionProgress>();
  const auto control = std::make_shared<detail::RuntimeContinuationCapacityTestControl>(true);
  auto plan = capacity_work_plan(evidence, false, {}, progress);
  ASSERT_TRUE(plan.ok()) << plan.json();
  ASSERT_EQ(plan.execution_lanes().size(), 2U);
  const auto retained = detail::ExecutionPlanAccess::retain(plan);
  const auto source_output = std::ranges::find_if(
      retained->ports, [](const auto& port) { return port.direction == PortDirection::kOutput; });
  ASSERT_NE(source_output, retained->ports.end());
  plan = detail::RuntimeTestPlanAccess::with_continuation_capacity_control(plan, control);
  auto session = run_async(plan);
  struct Cleanup {
    detail::RuntimeContinuationCapacityTestControl& control;
    RunSession& session;
    ~Cleanup() {
      control.release();
      session.request_stop();
      session.wait();
    }
  };
  const Cleanup cleanup{*control, session};
  ASSERT_TRUE(control->wait_until_paused());
  ASSERT_NE(control->admission, nullptr);
  ASSERT_EQ(control->selected_owner, source_output->owner);
  {
    auto admission = control->admission->lock_work_admission();
    ASSERT_TRUE(admission.owns_lock());
    // The relevant owner retains its claim while suspended; bypass must never drop that claim.
    EXPECT_FALSE(control->admission->claim_work_locked(control->selected_owner));
    std::unique_lock lock(progress->mutex);
    const auto before = progress->calls;
    EXPECT_TRUE(
        progress->changed.wait_for(lock, 2s, [&] { return progress->calls >= before + 8U; }));
  }
  session.request_stop();
  control->release();
  ASSERT_TRUE(session.wait_for(3s));
  session.wait();
  EXPECT_TRUE(session.diagnostics().empty());
  EXPECT_EQ(session.termination(), RunTermination::kStopped);
  bool reclaimed{};
  {
    auto admission = control->admission->lock_work_admission();
    reclaimed = control->admission->claim_work_locked(control->selected_owner);
  }
  EXPECT_TRUE(reclaimed);
  if (reclaimed)
    control->admission->release_work(control->selected_owner);
}

// REQ: RUNTIME-114
TEST(RuntimeContinuationCapacity, StopDuringCapacityRequestPreservesCallbackFailurePrecedence) {
  for (const bool callback_fails : {false, true}) {
    SCOPED_TRACE(callback_fails);
    auto evidence = std::make_shared<CapacityWorkEvidence>();
    evidence->hold_after_capacity_request = true;
    evidence->fail_after_capacity_request = callback_fails;
    const auto plan = capacity_work_plan(evidence, true);
    ASSERT_TRUE(plan.ok()) << plan.json();
    auto session = run_async(plan);
    struct Cleanup {
      RunSession& session;
      CapacityWorkEvidence& evidence;
      ~Cleanup() {
        {
          const std::lock_guard lock{evidence.mutex};
          evidence.release_capacity_request = true;
        }
        evidence.condition.notify_all();
        session.request_stop();
        session.wait();
      }
    };
    const Cleanup cleanup{session, *evidence};
    {
      std::unique_lock lock{evidence->mutex};
      ASSERT_TRUE(
          evidence->condition.wait_for(lock, 2s, [&] { return evidence->blocked_returned; }));
    }
    // The callback has accepted the capacity action but has not returned. Stop closes
    // publication before the owner performs its post-retirement capacity recheck.
    session.request_stop();
    {
      const std::lock_guard lock{evidence->mutex};
      evidence->release_capacity_request = true;
    }
    evidence->condition.notify_all();
    ASSERT_TRUE(session.wait_for(3s));
    session.wait();
    EXPECT_EQ(evidence->turns, 1U);
    EXPECT_EQ(session.termination(),
              callback_fails ? RunTermination::kFailed : RunTermination::kStopped);
    if (callback_fails) {
      EXPECT_FALSE(session.diagnostics().empty());
    } else {
      EXPECT_TRUE(session.diagnostics().empty());
    }
  }
}

// The feeder and work share one owner; only the sink holds a callback on another owner.
// Representative test: RuntimeContinuationCapacity.ParksSuspendedInputWithSpareReadinessCredit.
struct ParkedWorkEvidence {
  struct Turn {
    std::uint32_t job{};
    Tag tag{};
    Tag origin{};
    WorkActivationReason reason{};
  };
  std::mutex mutex;
  std::condition_variable condition;
  std::optional<NotificationSender> sender;
  std::shared_ptr<detail::RuntimePhaseCounters> counters;
  std::size_t worker_partition{};
  std::size_t sent{};
  std::size_t notifications{};
  std::uint64_t waits_at_second_publication{};
  std::uint64_t long_parks_at_second_publication{};
  std::uint64_t waits_at_credit_probe{};
  std::uint64_t long_parks_at_credit_probe{};
  bool blocked{};
  bool sink_held{};
  bool released{};
  bool probe_published{};
  bool probe_locked{};
  std::atomic<std::size_t> inputs_started{};
  std::atomic<std::size_t> probe_received{};
  std::array<Turn, 8U> turns{};
  std::size_t turn_count{};
  std::array<std::uint32_t, 6U> received{};
  std::size_t expected_outputs{4U};
  std::size_t received_count{};

  std::uint64_t phase(detail::RuntimePhaseCounter counter) const {
    return counters->snapshot()[detail::RuntimePhaseCounters::index(counter)];
  }
  auto owner_snapshot() const { return counters->partition_snapshot()[worker_partition]; }
  std::uint64_t owner(detail::RuntimePartitionCounter counter) const {
    return owner_snapshot()[detail::RuntimePhaseCounters::index(counter)];
  }
  void release() {
    const std::lock_guard lock(mutex);
    released = true;
    condition.notify_all();
  }
};

class ParkedWorkFeeder final : public Operator<> {
 public:
  explicit ParkedWorkFeeder(std::shared_ptr<ParkedWorkEvidence> evidence, bool probe = false)
      : evidence_(std::move(evidence)), probe_(probe) {}
  Output<std::uint32_t> output;
  Output<std::uint32_t> probe_output;
  void setup(OperatorSpec& spec) override {
    spec.output(output, "output");
    if (probe_)
      spec.output(probe_output, "probe");
    spec.notification_source(notification_, "notification")
        .capacity(1U)
        .sender_reference_capacity(1U);
    spec.lifecycle().stage(LifecycleStage::kArm, &ParkedWorkFeeder::arm);
  }
  Contract contract() const override {
    Contract result;
    result.trigger(OnNotified{notification_});
    return result;
  }
  LifecycleStatus arm(LifecycleContext& context) noexcept {
    auto sender = context.notification_sender(notification_);
    if (!sender)
      return LifecycleStatus::kFatalFailure;
    const std::lock_guard lock(evidence_->mutex);
    evidence_->sender = std::move(*sender);
    evidence_->condition.notify_all();
    return LifecycleStatus::kOk;
  }
  expected<void, Error> compute(ExecutionContext&) override {
    if (next_ > 3U)
      return make_unexpected(Error{ErrorCode::kFailure});
    if (next_ == 3U) {
      // This ordinary callback adds a wake/scan without adding another physical input job.
      if (probe_) {
        auto emitted = probe_output.emit(std::uint32_t{77U});
        if (!emitted)
          return emitted;
      }
      std::unique_lock lock(evidence_->mutex);
      if (probe_) {
        evidence_->probe_published = true;
        evidence_->condition.notify_all();
        if (!evidence_->condition.wait_for(
                lock, 5s, [&] { return evidence_->probe_locked || evidence_->released; }))
          return make_unexpected(Error{ErrorCode::kTimeout});
      }
      evidence_->waits_at_credit_probe = evidence_->owner(detail::RuntimePartitionCounter::kWaits);
      evidence_->long_parks_at_credit_probe =
          evidence_->owner(detail::RuntimePartitionCounter::kLongParks);
      ++evidence_->notifications;
      ++next_;
      evidence_->condition.notify_all();
      return {};
    }
    auto emitted = output.emit(next_);
    if (!emitted)
      return emitted;
    const std::lock_guard lock(evidence_->mutex);
    if (next_ == 2U) {
      // This callback cannot retire and enter its next owner wait before taking this snapshot.
      evidence_->waits_at_second_publication =
          evidence_->owner(detail::RuntimePartitionCounter::kWaits);
      evidence_->long_parks_at_second_publication =
          evidence_->owner(detail::RuntimePartitionCounter::kLongParks);
    }
    evidence_->sent = next_++;
    ++evidence_->notifications;
    evidence_->condition.notify_all();
    return {};
  }

 private:
  std::shared_ptr<ParkedWorkEvidence> evidence_;
  bool probe_;
  NotificationSource notification_;
  std::uint32_t next_{1U};
};

class ParkedInputWork final : public Operator<> {
 public:
  explicit ParkedInputWork(std::shared_ptr<ParkedWorkEvidence> evidence, std::uint32_t depth,
                           bool notified = false)
      : evidence_(std::move(evidence)), depth_(depth), notified_(notified) {}
  Input<std::uint32_t> input;
  Output<std::uint32_t> output;
  void setup(OperatorSpec& spec) override {
    if (notified_) {
      spec.notification_source(notification_, "notification").capacity(2U);
      spec.lifecycle().stage(LifecycleStage::kArm, &ParkedInputWork::arm);
    } else {
      spec.input(input, "input").queue_depth(depth_);
    }
    spec.output(output, "output").max_emits_per_compute(2U);
  }
  Contract contract() const override {
    Contract result;
    if (notified_)
      result.trigger(OnNotified{notification_}).allow_continuation().seed_on_run_start();
    else
      result.trigger(OnEach{input}).allow_continuation();
    return result;
  }
  LifecycleStatus arm(LifecycleContext& context) noexcept {
    auto sender = context.notification_sender(notification_);
    if (!sender)
      return LifecycleStatus::kFatalFailure;
    const std::lock_guard lock(evidence_->mutex);
    evidence_->sender = std::move(*sender);
    evidence_->condition.notify_all();
    return LifecycleStatus::kOk;
  }
  expected<void, Error> compute(ExecutionContext& context) override {
    const auto reason = context.activation_reason();
    const auto origin = context.origin_tag();
    if (!reason || !origin || evidence_->turn_count == evidence_->turns.size())
      return make_unexpected(Error{ErrorCode::kFailure});
    if (*reason != WorkActivationReason::kContinuation) {
      if (notified_) {
        ++job_;
      } else {
        auto sample = input.receive();
        if (!sample)
          return make_unexpected(sample.error());
        job_ = sample->data;
      }
      next_part_ = 1U;
      evidence_->inputs_started.fetch_add(1U, std::memory_order_release);
    }
    evidence_->turns[evidence_->turn_count++] = {job_, context.tag(), *origin, *reason};
    for (; next_part_ <= 2U; ++next_part_) {
      const auto value = job_ * 10U + next_part_;
      auto result = output.try_emit(value);
      if (!result)
        return make_unexpected(result.error());
      if (result->blocked()) {
        const auto token = result->wait_token();
        if (!token)
          return make_unexpected(Error{ErrorCode::kFailure});
        auto action = context.request_continuation_when_writable(*token);
        if (job_ == 1U && next_part_ == 2U) {
          const std::lock_guard lock(evidence_->mutex);
          evidence_->blocked = true;
          evidence_->condition.notify_all();
        }
        return action;
      }
      if (!result->accepted())
        return make_unexpected(Error{ErrorCode::kFailure});
    }
    return context.complete_work_item();
  }

 private:
  std::shared_ptr<ParkedWorkEvidence> evidence_;
  std::uint32_t depth_;
  bool notified_;
  NotificationSource notification_;
  std::uint32_t job_{};
  std::uint32_t next_part_{};
};

class ParkedWorkSink final : public Operator<> {
 public:
  explicit ParkedWorkSink(std::shared_ptr<ParkedWorkEvidence> evidence)
      : evidence_(std::move(evidence)) {}
  Input<std::uint32_t> input;
  void setup(OperatorSpec& spec) override { spec.input(input, "input").queue_depth(1U); }
  Contract contract() const override {
    Contract result;
    result.trigger(OnEach{input});
    return result;
  }
  expected<void, Error> compute(ExecutionContext& context) override {
    auto sample = input.receive();
    if (!sample || evidence_->received_count == evidence_->received.size())
      return make_unexpected(Error{ErrorCode::kFailure});
    const auto index = evidence_->received_count++;
    evidence_->received[index] = sample->data;
    if (index == 0U) {
      std::unique_lock lock(evidence_->mutex);
      evidence_->sink_held = true;
      evidence_->condition.notify_all();
      if (!evidence_->condition.wait_for(lock, 5s, [&] { return evidence_->released; }))
        return make_unexpected(Error{ErrorCode::kTimeout});
    }
    if (index + 1U == evidence_->expected_outputs)
      context.request_completion();
    return {};
  }

 private:
  std::shared_ptr<ParkedWorkEvidence> evidence_;
};

// The probe uses real Channel polling/credit; only its retained cache lock is controlled.
class CreditPollProbe final : public Operator<> {
 public:
  explicit CreditPollProbe(std::shared_ptr<ParkedWorkEvidence> evidence)
      : evidence_(std::move(evidence)) {}
  Input<std::uint32_t> input;
  void setup(OperatorSpec& spec) override { spec.input(input, "input").queue_depth(1U); }
  Contract contract() const override {
    Contract result;
    result.trigger(OnEach{input});
    return result;
  }
  expected<void, Error> compute(ExecutionContext&) override {
    auto sample = input.receive();
    if (!sample || sample->data != 77U)
      return make_unexpected(Error{ErrorCode::kFailure});
    evidence_->probe_received.fetch_add(1U, std::memory_order_release);
    return {};
  }

 private:
  std::shared_ptr<ParkedWorkEvidence> evidence_;
};

class CreditPollSessionCapture final : public detail::RuntimeChannelSessionBindTestControl {
 public:
  expected<void, Error> bind(detail::RuntimeChannelSession& value) noexcept override {
    session.store(&value, std::memory_order_release);
    return {};
  }
  std::atomic<detail::RuntimeChannelSession*> session{};
};

class HeldCreditPollInput final {
 public:
  HeldCreditPollInput(detail::RuntimeChannelSession& session, PortId input)
      : thread_([this, &session, input] {
          const auto result = detail::RuntimeChannelSessionTestAccess::with_input_lock(
              session, input, this, [](void* opaque) noexcept {
                auto& self = *static_cast<HeldCreditPollInput*>(opaque);
                std::unique_lock lock(self.mutex_);
                self.held_ = true;
                self.condition_.notify_all();
                self.condition_.wait(lock, [&] { return self.released_; });
              });
          succeeded_.store(result.has_value(), std::memory_order_release);
        }) {}
  ~HeldCreditPollInput() { release(); }
  bool wait_until_held() {
    std::unique_lock lock(mutex_);
    return condition_.wait_for(lock, 1s, [&] { return held_; });
  }
  void release() {
    {
      const std::lock_guard lock(mutex_);
      released_ = true;
      condition_.notify_all();
    }
    if (thread_.joinable())
      thread_.join();
  }
  bool succeeded() const { return succeeded_.load(std::memory_order_acquire); }

 private:
  std::mutex mutex_;
  std::condition_variable condition_;
  bool held_{};
  bool released_{};
  std::atomic_bool succeeded_{};
  std::thread thread_;
};

template <typename Predicate>
bool wait_for_parked_work(RunSession& session, Predicate predicate) {
  const auto deadline = std::chrono::steady_clock::now() + 1s;
  while (!predicate() && session.is_running() && std::chrono::steady_clock::now() < deadline)
    std::this_thread::yield();
  return predicate();
}

void expect_suspended_input_wait(std::uint32_t depth, bool incomplete_probe = false) {
  auto evidence = std::make_shared<ParkedWorkEvidence>();
  std::array<detail::RuntimePhaseTraceRecord, 32U> trace{};
  evidence->counters = std::make_shared<detail::RuntimePhaseCounters>(
      trace, detail::RuntimePhaseTracePoint::kActivationRetirementCompleted);
  Graph graph{"suspended-input-wait"};
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto feeder = graph.op<ParkedWorkFeeder>("feeder", evidence, incomplete_probe);
  const auto work = graph.op<ParkedInputWork>("work", evidence, depth);
  const auto sink = graph.op<ParkedWorkSink>("sink", evidence);
  graph.add_flow(feeder->output, work->input, ConnectionOptions{.queue_depth = depth});
  graph.add_flow(work->output, sink->input, ConnectionOptions{.queue_depth = 1U});
  auto worker_partition = graph.partition("worker").add(feeder).add(work);
  if (incomplete_probe) {
    const auto probe = graph.op<CreditPollProbe>("probe", evidence);
    graph.add_flow(feeder->probe_output, probe->input, ConnectionOptions{.queue_depth = 1U});
    worker_partition.add(probe);
  }
  graph.partition("sink").add(sink);
  CompileOptions options;
  options.deployment.bind_thread_placement(
      "worker", ThreadPlacement{.wake_mode = WakeMode::kSleepingWaitset});
  options.deployment.bind_thread_placement(
      "sink", ThreadPlacement{.wake_mode = WakeMode::kSleepingWaitset});
  auto plan = compile(graph, std::move(options));
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto state = detail::ExecutionPlanAccess::retain(plan);
  ASSERT_NE(state, nullptr);
  ASSERT_EQ(state->partition_runners.size(), 2U);
  const auto runner =
      std::ranges::find_if(state->partition_runners, [incomplete_probe](const auto& row) {
        return row.operators.size() == (incomplete_probe ? 3U : 2U);
      });
  ASSERT_NE(runner, state->partition_runners.end());
  evidence->worker_partition = static_cast<std::size_t>(std::count_if(
      state->partition_runners.begin(),
      state->partition_runners.end(),
      [ordinal = runner->ordinal](const auto& row) { return row.ordinal < ordinal; }));
  const auto work_record = std::ranges::find_if(
      state->operator_parameters, [](const auto& row) { return row.operator_path == "work"; });
  ASSERT_NE(work_record, state->operator_parameters.end());
  const auto work_instance = std::ranges::find_if(
      runner->operators, [&](const auto& row) { return row.operator_id == work_record->owner.id; });
  ASSERT_NE(work_instance, runner->operators.end());
  const auto input = std::ranges::find_if(state->ports, [&](const auto& row) {
    return row.owner == work_instance->vertex && row.direction == PortDirection::kInput;
  });
  ASSERT_NE(input, state->ports.end());
  const auto subscriber =
      std::ranges::find_if(state->process_local_channel_subscribers,
                           [&](const auto& row) { return row.target == input->id; });
  ASSERT_NE(subscriber, state->process_local_channel_subscribers.end());
  ASSERT_EQ(subscriber->readiness_capacity, depth);
  const auto trigger = std::ranges::find_if(
      state->temporal_triggers, [&](const auto& row) { return row.owner == work_record->owner; });
  ASSERT_NE(trigger, state->temporal_triggers.end());
  const auto work_source = trigger->readiness_source;
  const auto capture = std::make_shared<CreditPollSessionCapture>();
  std::shared_ptr<detail::RuntimeChannelIncompletePollTestControl> incomplete;
  PortId probe_input{};
  if (incomplete_probe) {
    const auto probe_record = std::ranges::find_if(
        state->operator_parameters, [](const auto& row) { return row.operator_path == "probe"; });
    ASSERT_NE(probe_record, state->operator_parameters.end());
    const auto instance = std::ranges::find_if(runner->operators, [&](const auto& row) {
      return row.operator_id == probe_record->owner.id;
    });
    ASSERT_NE(instance, runner->operators.end());
    const auto port = std::ranges::find_if(state->ports, [&](const auto& row) {
      return row.owner == instance->vertex && row.direction == PortDirection::kInput;
    });
    ASSERT_NE(port, state->ports.end());
    probe_input = port->id;
    incomplete = std::make_shared<detail::RuntimeChannelIncompletePollTestControl>(
        0U, detail::RuntimeChannelIncompletePollKind::kContentionRetry, instance->vertex);
    plan =
        detail::RuntimeTestPlanAccess::with_channel_incomplete_poll_test_control(plan, incomplete);
    plan = detail::RuntimeTestPlanAccess::with_channel_session_bind_test_control(plan, capture);
  }
  plan = detail::RuntimeTestPlanAccess::with_phase_counters(plan, evidence->counters);
  plan = detail::RuntimeTestPlanAccess::with_owner_park_cap(plan, 10s);
  auto session = run_async(plan);
  struct Cleanup {
    RunSession& session;
    ParkedWorkEvidence& evidence;
    ~Cleanup() {
      evidence.release();
      session.request_stop();
      session.wait();
    }
  };
  const Cleanup cleanup{session, *evidence};
  std::unique_ptr<HeldCreditPollInput> held_input;
  std::optional<NotificationSender> sender;
  {
    std::unique_lock lock(evidence->mutex);
    ASSERT_TRUE(
        evidence->condition.wait_for(lock, 1s, [&] { return evidence->sender.has_value(); }));
    const auto& published_sender = evidence->sender;
    if (!published_sender) {
      FAIL() << "Notification sender was not published";
      return;
    }
    sender = *published_sender;
  }
  auto posted = sender->post();
  ASSERT_TRUE(wait_for_parked_work(session, [&] {
    if (!posted && posted.error().code == ErrorCode::kNotReady)
      posted = sender->post();
    return posted.has_value();
  }));
  {
    std::unique_lock lock(evidence->mutex);
    ASSERT_TRUE(evidence->condition.wait_for(
        lock, 1s, [&] { return evidence->blocked && evidence->sink_held; }));
  }
  ASSERT_TRUE(wait_for_parked_work(session, [&] {
    return evidence->phase(detail::RuntimePhaseCounter::kChannelWitnessRetired) == 1U;
  }));
  ASSERT_TRUE(sender->post());
  {
    std::unique_lock lock(evidence->mutex);
    ASSERT_TRUE(evidence->condition.wait_for(lock, 1s, [&] { return evidence->sent == 2U; }));
  }
  ASSERT_TRUE(wait_for_parked_work(session, [&] {
    return evidence->owner(detail::RuntimePartitionCounter::kWaits) >
           evidence->waits_at_second_publication;
  }));
  EXPECT_EQ(evidence->inputs_started.load(std::memory_order_acquire), 1U);
  EXPECT_EQ(evidence->phase(detail::RuntimePhaseCounter::kChannelWitnessRetired), 1U);
  EXPECT_EQ(evidence->phase(detail::RuntimePhaseCounter::kChannelReadinessPublished), 3U);

  if (depth == 1U) {
    // Ingesting B can consume the last credit after this scan's pre-poll credit check.
    // Force a later scan to encounter zero credit before testing capacity-only long parking.
    ASSERT_TRUE(sender->post());
    if (incomplete_probe) {
      {
        std::unique_lock lock(evidence->mutex);
        ASSERT_TRUE(
            evidence->condition.wait_for(lock, 1s, [&] { return evidence->probe_published; }));
      }
      auto* channels = capture->session.load(std::memory_order_acquire);
      ASSERT_NE(channels, nullptr);
      held_input = std::make_unique<HeldCreditPollInput>(*channels, probe_input);
      ASSERT_TRUE(held_input->wait_until_held());
      incomplete->arm(1'000'000U);
      const std::lock_guard lock(evidence->mutex);
      evidence->probe_locked = true;
      evidence->condition.notify_all();
    }
    {
      std::unique_lock lock(evidence->mutex);
      ASSERT_TRUE(
          evidence->condition.wait_for(lock, 1s, [&] { return evidence->notifications == 3U; }));
    }
    ASSERT_TRUE(wait_for_parked_work(session, [&] {
      return evidence->owner(detail::RuntimePartitionCounter::kWaits) >
             evidence->waits_at_credit_probe;
    }));
    ASSERT_GT(evidence->phase(detail::RuntimePhaseCounter::kReadinessPollSkippedBySourceCredit),
              0U);
  }

  const auto bound_skips =
      evidence->phase(detail::RuntimePhaseCounter::kReadinessPollSkippedByCoordinatorBound);
  if (incomplete_probe) {
    ASSERT_TRUE(wait_for_parked_work(session, [&] { return incomplete->forced() > 0U; }));
    ASSERT_GT(evidence->phase(detail::RuntimePhaseCounter::kChannelPollIncomplete), 0U);
    const auto caps_before_retry = evidence->owner(detail::RuntimePartitionCounter::kCapReturns);
    const auto parks_before_retry = evidence->owner(detail::RuntimePartitionCounter::kLongParks);
    const auto skips_before_retry =
        evidence->phase(detail::RuntimePhaseCounter::kReadinessPollSkippedBySourceCredit);
    // Key assertion: The real held cache lock causes a short-cap return and another credit scan;
    // this incomplete poll cannot become a long park or deliver the still-locked input.
    ASSERT_TRUE(wait_for_parked_work(session, [&] {
      return evidence->owner(detail::RuntimePartitionCounter::kCapReturns) > caps_before_retry &&
             evidence->phase(detail::RuntimePhaseCounter::kReadinessPollSkippedBySourceCredit) >
                 skips_before_retry;
    }));
    EXPECT_EQ(evidence->owner(detail::RuntimePartitionCounter::kLongParks), parks_before_retry);
    EXPECT_EQ(evidence->probe_received.load(std::memory_order_acquire), 0U);
  } else {
    // The snapshot was taken inside the preceding feeder callback, before its retirement scan.
    // Observing the later long-park choice is bounded transition evidence, not an idle-time proof.
    ASSERT_TRUE(wait_for_parked_work(session, [&] {
      return evidence->owner(detail::RuntimePartitionCounter::kLongParks) >
             (depth == 1U ? evidence->long_parks_at_credit_probe
                          : evidence->long_parks_at_second_publication);
    }));
    const auto skips =
        evidence->phase(detail::RuntimePhaseCounter::kReadinessPollSkippedBySourceCredit);
    if (depth > 1U)
      EXPECT_EQ(skips, 0U);
    else
      EXPECT_GT(skips, 0U);
    if (depth > 1U)
      EXPECT_EQ(bound_skips, 0U);
  }
  EXPECT_EQ(evidence->phase(detail::RuntimePhaseCounter::kReadinessPollSkippedByCoordinatorBound),
            bound_skips);
  EXPECT_EQ(evidence->inputs_started.load(std::memory_order_acquire), 1U);
  EXPECT_EQ(evidence->phase(detail::RuntimePhaseCounter::kChannelWitnessRetired), 1U);
  if (held_input) {
    incomplete->arm(0U);
    held_input->release();
    EXPECT_TRUE(held_input->succeeded());
    // Releasing a cache mutex does not announce a readiness change: retained retry must recover.
    EXPECT_TRUE(wait_for_parked_work(
        session, [&] { return evidence->probe_received.load(std::memory_order_acquire) == 1U; }));
  }
  const auto caps_before_release = evidence->owner(detail::RuntimePartitionCounter::kCapReturns);
  const auto wakes_before_release = evidence->owner(detail::RuntimePartitionCounter::kTokenReturns);
  const auto released_at = std::chrono::steady_clock::now();
  evidence->release();
  const bool completed = session.wait_for(2s);
  if (!completed)
    session.request_stop();
  session.wait();
  EXPECT_TRUE(completed);
  EXPECT_LT(std::chrono::steady_clock::now() - released_at, 2s);
  if (!incomplete_probe) {
    EXPECT_GT(evidence->owner(detail::RuntimePartitionCounter::kTokenReturns),
              wakes_before_release);
    EXPECT_EQ(evidence->owner(detail::RuntimePartitionCounter::kCapReturns), caps_before_release);
  }
  EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
  EXPECT_TRUE(session.diagnostics().empty());
  EXPECT_EQ(evidence->received_count, 4U);
  EXPECT_EQ(evidence->sent, 2U);
  EXPECT_EQ(evidence->notifications, depth == 1U ? 3U : 2U);
  EXPECT_EQ(evidence->received, (std::array<std::uint32_t, 6U>{11U, 12U, 21U, 22U, 0U, 0U}));
  EXPECT_EQ(evidence->inputs_started.load(std::memory_order_relaxed), 2U);
  EXPECT_EQ(evidence->phase(detail::RuntimePhaseCounter::kChannelWitnessRetired),
            incomplete_probe ? 7U : 6U);
  Tag origin;
  std::size_t input_turns = 0U;
  for (std::size_t index = 0U; index < evidence->turn_count; ++index) {
    const auto& turn = evidence->turns[index];
    if (turn.reason == WorkActivationReason::kInput) {
      origin = turn.tag;
      EXPECT_EQ(turn.job, ++input_turns);
    } else {
      EXPECT_EQ(turn.reason, WorkActivationReason::kContinuation);
    }
    EXPECT_EQ(turn.origin, origin);
    for (std::size_t prior = 0U; prior < index; ++prior)
      EXPECT_NE(turn.tag, evidence->turns[prior].tag);
  }
  EXPECT_EQ(input_turns, 2U);
  EXPECT_EQ(std::count_if(evidence->counters->trace_records().begin(),
                          evidence->counters->trace_records().end(),
                          [work_source](const auto& row) { return row.source == work_source; }),
            2);
  EXPECT_EQ(evidence->counters->trace_dropped(), 0U);
}

// REQ: RUNTIME-114
TEST(RuntimeContinuationCapacity, ParksSuspendedInputWithSpareReadinessCredit) {
  // Key setup: B is pending behind capacity-blocked A with spare source and coordinator credit.
  // Key assertion: The owner chooses a long park, then capacity wakes ordered work before the cap.
  expect_suspended_input_wait(4U);
}

// REQ: RUNTIME-114
TEST(RuntimeContinuationCapacity, ParksAfterSuspendedInputCreditSkip) {
  // Key setup: A no-payload wake makes a later scan observe B's exhausted readiness credit.
  // Key assertion: Capacity-only incomplete polling parks until the native capacity wake.
  expect_suspended_input_wait(1U);
}

// REQ: RUNTIME-114
TEST(RuntimeContinuationCapacity, RetainsRetryForUnrelatedIncompletePollDuringCapacityWait) {
  // Key setup: A real unrelated Channel cache lock outlives its bounded poll retry.
  // Key assertion: Capacity-only skips do not hide incompleteness; unlocking needs no new wake.
  expect_suspended_input_wait(1U, true);
}

// REQ: RUNTIME-114
TEST(RuntimeContinuationCapacity, ParksAfterCapacityWaitFillsCoordinatorBound) {
  // Key setup: Two posts straddle the owner scan barrier while seeded work holds capacity.
  // Key assertion: The next scan proves global exhaustion, then waits for capacity, not a timer.
  auto evidence = std::make_shared<ParkedWorkEvidence>();
  evidence->expected_outputs = 6U;
  std::array<detail::RuntimePhaseTraceRecord, 32U> trace{};
  evidence->counters = std::make_shared<detail::RuntimePhaseCounters>(
      trace, detail::RuntimePhaseTracePoint::kActivationRetirementCompleted);
  Graph graph{"capacity-bound-notification-wait"};
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto work = graph.op<ParkedInputWork>("work", evidence, 1U, true);
  const auto sink = graph.op<ParkedWorkSink>("sink", evidence);
  graph.add_flow(work->output, sink->input, ConnectionOptions{.queue_depth = 1U});
  graph.partition("worker").add(work);
  graph.partition("sink").add(sink);
  CompileOptions options;
  options.deployment.bind_thread_placement(
      "worker", ThreadPlacement{.wake_mode = WakeMode::kSleepingWaitset});
  options.deployment.bind_thread_placement(
      "sink", ThreadPlacement{.wake_mode = WakeMode::kSleepingWaitset});
  auto plan = compile(graph, std::move(options));
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto state = detail::ExecutionPlanAccess::retain(plan);
  ASSERT_NE(state, nullptr);
  const auto parameter = std::ranges::find_if(
      state->operator_parameters, [](const auto& row) { return row.operator_path == "work"; });
  ASSERT_NE(parameter, state->operator_parameters.end());
  const auto runner = std::ranges::find_if(state->partition_runners, [&](const auto& row) {
    return std::ranges::any_of(
        row.operators, [&](const auto& op) { return op.operator_id == parameter->owner.id; });
  });
  ASSERT_NE(runner, state->partition_runners.end());
  ASSERT_EQ(runner->operators.size(), 1U);
  evidence->worker_partition = static_cast<std::size_t>(std::count_if(
      state->partition_runners.begin(),
      state->partition_runners.end(),
      [ordinal = runner->ordinal](const auto& row) { return row.ordinal < ordinal; }));
  const auto trigger = std::ranges::find_if(
      state->temporal_triggers, [&](const auto& row) { return row.owner == parameter->owner; });
  ASSERT_NE(trigger, state->temporal_triggers.end());
  const auto source = trigger->readiness_source;
  const auto readiness = std::ranges::find_if(
      state->readiness, [&](const auto& row) { return row.source_id == source; });
  ASSERT_NE(readiness, state->readiness.end());
  ASSERT_EQ(readiness->accepted_capacity, 2U);
  auto barrier = std::make_shared<detail::RuntimeLateReadinessDrainTestControl>();
  barrier->arm(source);
  auto scan_barrier = std::make_shared<detail::RuntimeContinuationScanTestControl>();
  plan = detail::RuntimeTestPlanAccess::with_continuation_scan_control(plan, scan_barrier);
  plan = detail::RuntimeTestPlanAccess::with_late_readiness_drain_test_control(plan, barrier);
  plan = detail::RuntimeTestPlanAccess::with_phase_counters(plan, evidence->counters);
  plan = detail::RuntimeTestPlanAccess::with_owner_park_cap(plan, 10s);
  auto session = run_async(plan);
  struct Cleanup {
    RunSession& session;
    ParkedWorkEvidence& evidence;
    detail::RuntimeLateReadinessDrainTestControl& barrier;
    detail::RuntimeContinuationScanTestControl& scan_barrier;
    ~Cleanup() {
      barrier.release();
      scan_barrier.release();
      evidence.release();
      session.request_stop();
      session.wait();
    }
  };
  const Cleanup cleanup{session, *evidence, *barrier, *scan_barrier};
  ASSERT_TRUE(barrier->wait_until_paused());
  std::optional<NotificationSender> sender;
  {
    std::unique_lock lock(evidence->mutex);
    ASSERT_TRUE(evidence->condition.wait_for(lock, 1s, [&] {
      return evidence->blocked && evidence->sink_held && evidence->sender.has_value();
    }));
    const auto& published = evidence->sender;
    if (!published) {
      FAIL() << "Notification sender was not published";
      return;
    }
    sender = *published;
  }
  const auto long_parks_before_post = evidence->owner(detail::RuntimePartitionCounter::kLongParks);
  scan_barrier->arm();
  ASSERT_TRUE(sender->post());
  barrier->release();
  ASSERT_TRUE(scan_barrier->wait_until_paused());
  // The wake for this second post occurs after the current scan drained its token.
  ASSERT_TRUE(sender->post());
  scan_barrier->release();
  ASSERT_TRUE(wait_for_parked_work(session, [&] {
    return evidence->phase(detail::RuntimePhaseCounter::kReadinessPollSkippedByCoordinatorBound) >
           0U;
  }));
  ASSERT_EQ(evidence->inputs_started.load(std::memory_order_acquire), 1U);
  // Key assertion: The causal two-post scan reaches a long park while the original work is held.
  // Releasing capacity must then wake that owner and finish before its configured 10-second cap.
  ASSERT_TRUE(wait_for_parked_work(session, [&] {
    return evidence->owner(detail::RuntimePartitionCounter::kLongParks) > long_parks_before_post;
  }));
  EXPECT_EQ(evidence->inputs_started.load(std::memory_order_acquire), 1U);
  const auto caps_before_release = evidence->owner(detail::RuntimePartitionCounter::kCapReturns);
  const auto wakes_before_release = evidence->owner(detail::RuntimePartitionCounter::kTokenReturns);
  const auto released_at = std::chrono::steady_clock::now();
  evidence->release();
  const bool completed = session.wait_for(2s);
  if (!completed)
    session.request_stop();
  session.wait();
  EXPECT_TRUE(completed);
  EXPECT_LT(std::chrono::steady_clock::now() - released_at, 2s);
  EXPECT_GT(evidence->owner(detail::RuntimePartitionCounter::kTokenReturns), wakes_before_release);
  EXPECT_EQ(evidence->owner(detail::RuntimePartitionCounter::kCapReturns), caps_before_release);
  EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
  EXPECT_TRUE(session.diagnostics().empty());
  EXPECT_EQ(evidence->received_count, 6U);
  EXPECT_EQ(evidence->received, (std::array<std::uint32_t, 6U>{11U, 12U, 21U, 22U, 31U, 32U}));
  EXPECT_EQ(evidence->inputs_started.load(std::memory_order_relaxed), 3U);
  EXPECT_EQ(evidence->phase(detail::RuntimePhaseCounter::kChannelWitnessRetired), 6U);
  Tag origin;
  std::size_t jobs = 0U;
  for (std::size_t index = 0U; index < evidence->turn_count; ++index) {
    const auto& turn = evidence->turns[index];
    if (turn.reason != WorkActivationReason::kContinuation) {
      EXPECT_EQ(
          turn.reason,
          jobs == 0U ? WorkActivationReason::kRunStartSeed : WorkActivationReason::kNotification);
      origin = turn.tag;
      EXPECT_EQ(turn.job, ++jobs);
    }
    EXPECT_EQ(turn.origin, origin);
    for (std::size_t prior = 0U; prior < index; ++prior)
      EXPECT_NE(turn.tag, evidence->turns[prior].tag);
  }
  EXPECT_EQ(jobs, 3U);
  EXPECT_EQ(std::count_if(evidence->counters->trace_records().begin(),
                          evidence->counters->trace_records().end(),
                          [source](const auto& row) { return row.source == source; }),
            2);
  EXPECT_EQ(evidence->counters->trace_dropped(), 0U);
}

// REQ: RUNTIME-114
TEST(RuntimeContinuationCapacity, StopAfterParkedOwnerBeginsCapacityRecheckIsStopped) {
  auto evidence = std::make_shared<ParkedWorkEvidence>();
  evidence->counters = std::make_shared<detail::RuntimePhaseCounters>();
  Graph graph{"stop-parked-capacity"};
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto work = graph.op<ParkedInputWork>("work", evidence, 1U, true);
  const auto sink = graph.op<ParkedWorkSink>("sink", evidence);
  graph.add_flow(work->output, sink->input, ConnectionOptions{.queue_depth = 1U});
  graph.partition("worker").add(work);
  graph.partition("sink").add(sink);
  CompileOptions options;
  options.deployment.bind_thread_placement(
      "worker", ThreadPlacement{.wake_mode = WakeMode::kSleepingWaitset});
  options.deployment.bind_thread_placement(
      "sink", ThreadPlacement{.wake_mode = WakeMode::kSleepingWaitset});
  auto plan = compile(graph, std::move(options));
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto state = detail::ExecutionPlanAccess::retain(plan);
  ASSERT_NE(state, nullptr);
  ASSERT_EQ(state->operator_continuations.size(), 1U);
  const auto runner = std::ranges::find_if(state->partition_runners, [&](const auto& row) {
    return std::ranges::any_of(row.operators, [&](const auto& op) {
      return op.operator_id == state->operator_continuations.front().owner.id;
    });
  });
  ASSERT_NE(runner, state->partition_runners.end());
  ASSERT_EQ(state->partition_runners.size(), 2U);
  evidence->worker_partition = static_cast<std::size_t>(std::count_if(
      state->partition_runners.begin(),
      state->partition_runners.end(),
      [ordinal = runner->ordinal](const auto& row) { return row.ordinal < ordinal; }));
  auto barrier = std::make_shared<detail::RuntimeContinuationScanTestControl>();
  plan = detail::RuntimeTestPlanAccess::with_continuation_scan_control(plan, barrier);
  plan = detail::RuntimeTestPlanAccess::with_phase_counters(plan, evidence->counters);
  plan = detail::RuntimeTestPlanAccess::with_owner_park_cap(plan, 10s);
  auto session = run_async(plan);
  struct Cleanup {
    RunSession& session;
    ParkedWorkEvidence& evidence;
    detail::RuntimeContinuationScanTestControl& barrier;
    ~Cleanup() {
      barrier.release();
      evidence.release();
      session.request_stop();
      session.wait();
    }
  };
  const Cleanup cleanup{session, *evidence, *barrier};
  std::optional<NotificationSender> sender;
  {
    std::unique_lock lock{evidence->mutex};
    ASSERT_TRUE(evidence->condition.wait_for(lock, 2s, [&] {
      return evidence->blocked && evidence->sink_held && evidence->sender.has_value();
    }));
    sender = evidence->sender;
  }
  ASSERT_TRUE(wait_for_parked_work(
      session, [&] { return evidence->owner(detail::RuntimePartitionCounter::kLongParks) > 0U; }));
  // A genuine notification wakes the already parked owner. Hold its next scan after
  // the loop's stop check, then stop before the real output-capacity check executes.
  barrier->arm();
  ASSERT_TRUE(sender->post());
  ASSERT_TRUE(barrier->wait_until_paused());
  session.request_stop();
  barrier->release();
  evidence->release();
  ASSERT_TRUE(session.wait_for(3s));
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kStopped);
  EXPECT_TRUE(session.diagnostics().empty());
  EXPECT_EQ(evidence->inputs_started.load(std::memory_order_acquire), 1U);
  EXPECT_EQ(evidence->turn_count, 1U);
}

}  // namespace
}  // namespace holoscan
