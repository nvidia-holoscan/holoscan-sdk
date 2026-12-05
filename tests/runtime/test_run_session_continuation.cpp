/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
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
#include "runtime/runtime_test_access.hpp"
#include "runtime_external_channel_test_support.hpp"

namespace holoscan {
namespace {
using namespace std::chrono_literals;

// Per-owner histories prevent one partition from satisfying another owner's seed/turn counts.
// Used by SeedsOncePerNewSessionInSameAndSplitPartitions.
struct ContinuationTurnEvidence {
  struct Owner {
    std::array<Tag, 3> tags{};
    std::array<Tag, 3> origins{};
    std::array<WorkActivationReason, 3> reasons{};
    RunGenerationId run{};
    std::size_t count{};
  };
  std::array<Owner, 2> owners{};
  std::atomic<std::size_t> started{};
  std::atomic<std::size_t> completed{};
};

class SeededContinuationProbe final : public Operator<> {
 public:
  SeededContinuationProbe(std::shared_ptr<ContinuationTurnEvidence> evidence, std::size_t index,
                          std::size_t owner_count, bool fail_start = false, bool fail_turn = false,
                          bool conflict = false)
      : evidence_(std::move(evidence)),
        index_(index),
        owner_count_(owner_count),
        fail_start_(fail_start),
        fail_turn_(fail_turn),
        conflict_(conflict) {}
  void setup(OperatorSpec& spec) override {
    spec.notification_source(notification_, "notification")
        .capacity(1U)
        .sender_reference_capacity(1U);
  }
  Contract contract() const override {
    Contract result;
    result.trigger(OnNotified{notification_}).allow_continuation().seed_on_run_start();
    return result;
  }
  void start() override {
    evidence_->started.fetch_add(1U, std::memory_order_relaxed);
    if (fail_start_) {
      throw std::runtime_error{"later local startup failed"};
    }
  }
  expected<void, Error> compute(ExecutionContext& context) override {
    auto reason = context.activation_reason();
    auto origin = context.origin_tag();
    auto& owner = evidence_->owners[index_];
    if (!reason || !origin || owner.count >= owner.tags.size() ||
        evidence_->started.load(std::memory_order_relaxed) != owner_count_) {
      return make_unexpected(Error{ErrorCode::kFailure, "invalid continuation turn admission"});
    }
    const auto index = owner.count++;
    owner.tags[index] = context.tag();
    owner.origins[index] = *origin;
    owner.reasons[index] = *reason;
    owner.run = context.self().run_generation;
    if (owner.count < owner.tags.size()) {
      auto requested = context.request_continuation();
      if (!requested)
        return requested;
      if (fail_turn_)
        return make_unexpected(Error{ErrorCode::kFailure, "failed staged turn"});
      if (conflict_) {
        static_cast<void>(
            context.complete_work_item());  // Deliberately ignore the conflicting error.
        return {};
      }
      return context.request_continuation();  // An identical action coalesces.
    }
    auto completed = context.complete_work_item();
    if (!completed)
      return completed;
    if (evidence_->completed.fetch_add(1U, std::memory_order_acq_rel) + 1U == owner_count_) {
      context.request_completion();
    }
    return {};
  }

 private:
  std::shared_ptr<ContinuationTurnEvidence> evidence_;
  std::size_t index_{};
  std::size_t owner_count_{};
  bool fail_start_{};
  bool fail_turn_{};
  bool conflict_{};
  NotificationSource notification_;
};

ExecutionPlan seed_plan(const std::shared_ptr<ContinuationTurnEvidence>& evidence, bool split,
                        bool fail_start = false, bool fail_turn = false, bool conflict = false) {
  // Seeded owner a    [seeded owner b in the split case]; no data edge joins these roots.
  Graph graph{"continuation-seeds"};
  const std::size_t owner_count = split ? 2U : 1U;
  const auto first = graph.op<SeededContinuationProbe>(
      "a-first", evidence, 0U, owner_count, !split && fail_start, fail_turn, conflict);
  graph.partition("a-first").add(first);
  if (split) {
    const auto second = graph.op<SeededContinuationProbe>(
        "z-second", evidence, 1U, owner_count, fail_start, fail_turn, conflict);
    graph.partition("z-second").add(second);
  }
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  return compile(graph);
}

void join_bounded(RunSession& session) {
  const bool finished = session.wait_for(2s);
  if (!finished)
    session.request_stop();
  session.wait();
  EXPECT_TRUE(finished) << "continuation run did not settle";
}

// REQ: RUNTIME-113
TEST(RuntimeContinuation, SeedsOncePerNewSessionInSameAndSplitPartitions) {
  // Key setup: Reuse one compiled plan for two runs with one or two independently seeded
  // owners.
  // Key assertion: Each owner gets one seed followed by fresh turns sharing its original tag;
  // runs differ.
  for (const bool split : {false, true}) {
    SCOPED_TRACE(split);
    auto evidence = std::make_shared<ContinuationTurnEvidence>();
    const auto plan = seed_plan(evidence, split);
    ASSERT_TRUE(plan.ok()) << plan.json();
    RunGenerationId previous_run{};
    for (std::size_t session_index = 0U; session_index < 2U; ++session_index) {
      SCOPED_TRACE(session_index);
      evidence->owners = {};
      evidence->started.store(0U);
      evidence->completed.store(0U);
      auto session = run_async(plan);
      join_bounded(session);
      EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
      EXPECT_TRUE(session.diagnostics().empty());
      for (std::size_t owner_index = 0U; owner_index < (split ? 2U : 1U); ++owner_index) {
        const auto& owner = evidence->owners[owner_index];
        ASSERT_EQ(owner.count, 3U);
        EXPECT_EQ(owner.reasons[0], WorkActivationReason::kRunStartSeed);
        EXPECT_EQ(owner.reasons[1], WorkActivationReason::kContinuation);
        EXPECT_EQ(owner.reasons[2], WorkActivationReason::kContinuation);
        for (std::size_t i = 0U; i < owner.count; ++i) {
          EXPECT_EQ(owner.origins[i], owner.tags[0]);
          EXPECT_TRUE(owner.tags[i].valid());
          if (i != 0U)
            EXPECT_NE(owner.tags[i], owner.tags[i - 1U]);
        }
        EXPECT_NE(owner.run, previous_run);
      }
      previous_run = evidence->owners[0].run;
    }
  }
}

// REQ: RUNTIME-113
TEST(RuntimeContinuation, LaterLocalStartupFailureDispatchesNoSeeds) {
  // Key setup: Fail a local Start callback after the earlier partition has reached startup.
  // Key assertion: No owner computes until every local Start succeeds, including the earlier
  // seeded owner.
  for (const bool split : {false, true}) {
    SCOPED_TRACE(split);
    auto evidence = std::make_shared<ContinuationTurnEvidence>();
    const auto plan = seed_plan(evidence, split, true);
    ASSERT_TRUE(plan.ok()) << plan.json();
    auto session = run_async(plan);
    join_bounded(session);
    EXPECT_EQ(session.termination(), RunTermination::kFailed);
    EXPECT_EQ(evidence->started.load(), split ? 2U : 1U);
    for (const auto& owner : evidence->owners)
      EXPECT_EQ(owner.count, 0U);
  }
}

// REQ: RUNTIME-113
TEST(RuntimeContinuation, FailedCallbackDoesNotCommitRequestedTurn) {
  // Key setup: Request continuation before the same callback returns a failure.
  // Key assertion: The failed callback never commits a successor turn or completes its work.
  auto evidence = std::make_shared<ContinuationTurnEvidence>();
  const auto plan = seed_plan(evidence, false, false, true);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  join_bounded(session);
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  EXPECT_EQ(evidence->owners[0].count + evidence->owners[1].count, 1U);
  EXPECT_EQ(evidence->completed.load(), 0U);
}

// REQ: RUNTIME-113
TEST(RuntimeContinuation, IgnoredConflictingActionCannotCommitAnEarlierRequest) {
  // Key setup: The callback ignores a conflicting-action error after requesting a continuation.
  // Key assertion: Ignoring that error cannot restore the earlier pending action or dispatch
  // another turn.
  auto evidence = std::make_shared<ContinuationTurnEvidence>();
  const auto plan = seed_plan(evidence, false, false, false, true);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  join_bounded(session);
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  EXPECT_EQ(evidence->owners[0].count + evidence->owners[1].count, 1U);
  EXPECT_EQ(evidence->completed.load(), 0U);
}

struct TimedWorkEvidence {
  std::size_t count{};
  std::array<Tag, 2> tags{};
  std::array<Tag, 2> origins{};
  std::array<ActivationReason, 2> status{};
  std::uint32_t value{};
};

class TimedSeedProbe final : public Operator<> {
 public:
  TimedSeedProbe(std::shared_ptr<TimedWorkEvidence> evidence,
                 std::shared_ptr<detail::RuntimeContinuationScanTestControl> scan, bool delay_seed)
      : evidence_(std::move(evidence)), scan_(std::move(scan)), delay_seed_(delay_seed) {}
  void setup(OperatorSpec& spec) override {
    spec.notification_source(notification_, "notification")
        .capacity(1U)
        .sender_reference_capacity(1U);
  }
  Contract contract() const override {
    Contract result;
    result.trigger(OnNotified{notification_})
        .allow_continuation()
        .seed_on_run_start()
        .max_start_delay(10ms)
        .on_violation(OnViolation::kEmitWitness);
    return result;
  }
  expected<void, Error> compute(ExecutionContext& context) override {
    const auto index = evidence_->count++;
    if (index >= 2U)
      return make_unexpected(Error{ErrorCode::kFailure});
    evidence_->status[index] = context.activation().reason;
    if (delay_seed_ || index == 1U) {
      context.request_completion();
      return {};
    }
    scan_->arm();
    return context.request_continuation();
  }

 private:
  std::shared_ptr<TimedWorkEvidence> evidence_;
  std::shared_ptr<detail::RuntimeContinuationScanTestControl> scan_;
  bool delay_seed_{};
  NotificationSource notification_;
};

// REQ: RUNTIME-113
TEST(RuntimeContinuation, RunnableDelayStartsAtSeedOrSuccessfulRetirementBeforeNextScan) {
  // Key setup: Pause before the owner scan, then advance a shared manual clock past the
  // deadline.
  // Key assertion: Seed and resumed work retain their earlier runnable time instead of adopting
  // scan time.
  for (const bool delay_seed : {false, true}) {
    SCOPED_TRACE(delay_seed);
    auto evidence = std::make_shared<TimedWorkEvidence>();
    auto scan = std::make_shared<detail::RuntimeContinuationScanTestControl>();
    auto clock = std::make_shared<ManualClock>(5'000'000);
    Graph graph{"continuation-runnable-clock"};
    const auto owner = graph.op<TimedSeedProbe>("owner", evidence, scan, delay_seed);
    graph.partition("owner").add(owner);
    graph.set_default_clock(graph.bind_shared_clock("clock", clock));
    const auto compiled = compile(graph);
    ASSERT_TRUE(compiled.ok()) << compiled.json();
    if (delay_seed)
      scan->arm();
    const auto plan = detail::RuntimeTestPlanAccess::with_continuation_scan_control(compiled, scan);
    auto session = run_async(plan);
    const bool paused = scan->wait_until_paused();
    clock->advance_to(25'000'000);
    scan->release();
    if (!paused)
      session.request_stop();
    join_bounded(session);
    ASSERT_TRUE(paused);
    EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
    ASSERT_EQ(evidence->count, delay_seed ? 1U : 2U);
    EXPECT_EQ(evidence->status[evidence->count - 1U], ActivationReason::kMaxStartDelayExceeded);
    if (!delay_seed)
      EXPECT_EQ(evidence->status[0], ActivationReason::kNominal);
  }
}

class CrossClockWorkProbe final : public Operator<> {
 public:
  explicit CrossClockWorkProbe(std::shared_ptr<TimedWorkEvidence> evidence)
      : evidence_(std::move(evidence)) {}
  Input<std::uint32_t> input;
  void setup(OperatorSpec& spec) override { spec.input(input, "input").queue_depth(1U); }
  Contract contract() const override {
    Contract result;
    result.trigger(OnEach{input})
        .allow_continuation()
        .max_start_delay(1h)
        .on_violation(OnViolation::kEmitWitness);
    return result;
  }
  expected<void, Error> compute(ExecutionContext& context) override {
    const auto index = evidence_->count++;
    if (index >= 2U)
      return make_unexpected(Error{ErrorCode::kFailure});
    const auto origin = context.origin_tag();
    if (!origin)
      return make_unexpected(origin.error());
    evidence_->origins[index] = *origin;
    evidence_->tags[index] = context.tag();
    evidence_->status[index] = context.activation().reason;
    if (index == 0U) {
      auto sample = input.receive();
      if (!sample)
        return make_unexpected(std::move(sample.error()));
      evidence_->value = sample->data;
      return context.request_continuation();
    }
    context.request_completion();
    return {};
  }

 private:
  std::shared_ptr<TimedWorkEvidence> evidence_;
};

// REQ: RUNTIME-113
TEST(RuntimeContinuation, CrossClockInputKeepsOriginalBindingWhilePrivateTurnUsesRunnableClock) {
  // Key setup: Import captured data with an explicit conversion into the runtime reference
  // clock.
  // Key assertion: Both turns remain nominal, share one work origin, and leave the compiled
  // plan unchanged.
  using namespace test::external_channel;
  auto evidence = std::make_shared<TimedWorkEvidence>();
  Graph graph{"cross-clock-continuation"};
  const auto capture = graph.add_clock<ManualClock>("capture", std::int64_t{100});
  const auto reference = graph.add_clock<RealtimeClock>("reference");
  graph.set_default_clock(reference);
  graph.add_clock_conversion(
      capture, reference, AffineClockConversion{.offset_ns = RealtimeClock{}.timestamp() - 100});
  const auto endpoint = unique_endpoint_name();
  TopicOptions options;
  options.endpoint_name = endpoint;
  options.capture_time = RequireCaptureTime{.clock = capture};
  options.clock_health = ClockHealthOptions{
      .capability = ClockHealthCapability::kStatusReports,
      .requirement = ClockHealthRequirement::kFreshHealthyReport,
      .max_report_age = 5s,
  };
  const auto imported =
      graph.import_topic<std::uint32_t>("holomq://" + endpoint, std::move(options));
  const auto sink = graph.op<CrossClockWorkProbe>("sink", evidence);
  graph.add_flow(imported.output(), sink->input, ConnectionOptions{.queue_depth = 1U});
  graph.partition("sink").add(sink);
  graph.auto_partition_remaining();
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  ASSERT_EQ(plan.max_start_delays().size(), 1U);
  ASSERT_NE(plan.max_start_delays()[0].source_clock, plan.temporal_triggers()[0].reference_clock);
  const auto frozen_json = plan.json();
  auto runtime = ChannelRuntime::create();
  ASSERT_TRUE(runtime);
  auto publisher = runtime->create_publisher<std::uint32_t>(plan.endpoint_catalog(), endpoint);
  ASSERT_TRUE(publisher);
  auto session = run_async(plan);
  const auto connected = wait_for_subscriber(*publisher);
  if (!connected) {
    session.request_stop();
    session.wait();
    FAIL() << "publisher not connected";
  }
  ASSERT_TRUE(publisher->report_clock_health(ClockHealthReport::healthy()));
  ASSERT_TRUE(publisher->emit_captured(41U, 100));
  join_bounded(session);
  EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
  ASSERT_EQ(evidence->count, 2U);
  EXPECT_EQ(evidence->value, 41U);
  EXPECT_EQ(evidence->origins[0], evidence->tags[0]);
  EXPECT_EQ(evidence->origins[1], evidence->tags[0]);
  EXPECT_NE(evidence->tags[0], evidence->tags[1]);
  EXPECT_EQ(evidence->status[0], ActivationReason::kNominal);
  EXPECT_EQ(evidence->status[1], ActivationReason::kNominal);
  EXPECT_EQ(plan.json(), frozen_json);
}

struct HeldWorkEvidence {
  std::mutex mutex;
  std::condition_variable cv;
  std::size_t count{};
  std::size_t released{};
  std::optional<NotificationSender> sender;
  std::array<Tag, 5> tags{};
  std::array<Tag, 5> origins{};
  std::array<WorkActivationReason, 5> reasons{};
  std::array<std::uint32_t, 5> values{};
  bool empty_continuation_selection{};
  bool wait_for(std::size_t n) {
    std::unique_lock lock(mutex);
    return cv.wait_for(lock, 5s, [&] { return count >= n; });
  }
  void release(std::size_t n) {
    const std::lock_guard lock(mutex);
    released = n;
    cv.notify_all();
  }
  expected<std::size_t, Error> enter(ExecutionContext& context, bool hold) {
    const auto reason = context.activation_reason();
    const auto origin = context.origin_tag();
    if (!reason || !origin)
      return make_unexpected(Error{ErrorCode::kFailure});
    std::unique_lock lock(mutex);
    const auto index = count++;
    if (index >= tags.size())
      return make_unexpected(Error{ErrorCode::kFailure});
    tags[index] = context.tag();
    origins[index] = *origin;
    reasons[index] = *reason;
    cv.notify_all();
    if (hold && !cv.wait_for(lock, 5s, [&] { return released > index; }))
      return make_unexpected(Error{ErrorCode::kTimeout});
    return index;
  }
};

class HeldNotificationWork final : public Operator<> {
 public:
  explicit HeldNotificationWork(std::shared_ptr<HeldWorkEvidence> evidence)
      : evidence_(std::move(evidence)) {}
  void setup(OperatorSpec& spec) override {
    spec.notification_source(notification_, "notification")
        .capacity(1U)
        .sender_reference_capacity(1U);
    spec.lifecycle().stage(LifecycleStage::kArm, &HeldNotificationWork::arm);
  }
  Contract contract() const override {
    Contract result;
    result.trigger(OnNotified{notification_}).allow_continuation();
    return result;
  }
  LifecycleStatus arm(LifecycleContext& context) noexcept {
    auto sender = context.notification_sender(notification_);
    if (!sender)
      return LifecycleStatus::kFatalFailure;
    const std::lock_guard lock(evidence_->mutex);
    evidence_->sender = std::move(*sender);
    evidence_->cv.notify_all();
    return LifecycleStatus::kOk;
  }
  expected<void, Error> compute(ExecutionContext& context) override {
    const auto index = evidence_->enter(context, true);
    if (!index)
      return make_unexpected(index.error());
    if (*index < 2U)
      return context.request_continuation();
    if (*index == 4U)
      context.request_completion();
    return {};  // A3 and B1 finish implicitly; independent B/C must subsequently enter.
  }

 private:
  std::shared_ptr<HeldWorkEvidence> evidence_;
  NotificationSource notification_;
};

// REQ: RUNTIME-113
TEST(RuntimeContinuation,
     NotificationCreditRetiresOnlyForOriginalTurnAndImplicitFinishAdmitsNextJob) {
  // Key setup: Hold successive callbacks while a second physical notification owns the sole
  // credit.
  // Key assertion: Private turns do not retire that next notification; implicit completion
  // admits it once.
  auto evidence = std::make_shared<HeldWorkEvidence>();
  Graph graph{"notification-work-credit"};
  const auto owner = graph.op<HeldNotificationWork>("owner", evidence);
  graph.partition("owner").add(owner);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  std::optional<NotificationSender> sender;
  {
    std::unique_lock lock(evidence->mutex);
    const bool ready =
        evidence->cv.wait_for(lock, 5s, [&] { return evidence->sender.has_value(); });
    if (ready)
      sender = *evidence->sender;
  }
  ASSERT_TRUE(sender);
  auto post = sender->post();
  const auto deadline = std::chrono::steady_clock::now() + 5s;
  while (!post && post.error().code == ErrorCode::kNotReady &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::yield();
    post = sender->post();
  }
  ASSERT_TRUE(post);
  ASSERT_TRUE(evidence->wait_for(1U));
  auto blocked = sender->post();
  ASSERT_FALSE(blocked);
  EXPECT_EQ(blocked.error().code, ErrorCode::kBackpressured);
  evidence->release(1U);
  ASSERT_TRUE(evidence->wait_for(2U));
  ASSERT_TRUE(sender->post());  // B owns the sole new credit while A2 is active.
  blocked = sender->post();
  ASSERT_FALSE(blocked);
  EXPECT_EQ(blocked.error().code, ErrorCode::kBackpressured);
  evidence->release(2U);
  ASSERT_TRUE(evidence->wait_for(3U));
  blocked = sender->post();
  ASSERT_FALSE(blocked);
  EXPECT_EQ(blocked.error().code, ErrorCode::kBackpressured);
  evidence->release(3U);
  ASSERT_TRUE(evidence->wait_for(4U));
  evidence->release(4U);
  post = sender->post();
  const auto retired = std::chrono::steady_clock::now() + 5s;
  while (!post && post.error().code == ErrorCode::kBackpressured &&
         std::chrono::steady_clock::now() < retired) {
    std::this_thread::yield();
    post = sender->post();
  }
  ASSERT_TRUE(post);
  ASSERT_TRUE(evidence->wait_for(5U));
  evidence->release(5U);
  join_bounded(session);
  EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
  EXPECT_EQ(evidence->count, 5U);
  for (std::size_t i = 0; i < 5U; ++i) {
    EXPECT_EQ(evidence->reasons[i],
              i == 1U || i == 2U ? WorkActivationReason::kContinuation
                                 : WorkActivationReason::kNotification);
    EXPECT_EQ(evidence->origins[i], evidence->tags[i < 3U ? 0U : i]);
    if (i != 0U)
      EXPECT_NE(evidence->tags[i], evidence->tags[i - 1U]);
  }
}

class HeldInputWork final : public Operator<> {
 public:
  HeldInputWork(std::shared_ptr<HeldWorkEvidence> evidence, bool hold)
      : evidence_(std::move(evidence)), hold_(hold) {}
  Input<std::uint32_t> input;
  void setup(OperatorSpec& spec) override { spec.input(input, "input").queue_depth(2U); }
  Contract contract() const override {
    Contract result;
    result.trigger(OnEach{input}).allow_continuation();
    return result;
  }
  expected<void, Error> compute(ExecutionContext& context) override {
    const auto index = evidence_->enter(context, hold_);
    if (!index)
      return make_unexpected(index.error());
    if (*index == 1U) {
      evidence_->empty_continuation_selection =
          input.selection().state == InputState::kNotSelected && !input.receive();
      return {};  // This must release A so B can be independently admitted.
    }
    auto sample = input.receive();
    if (!sample)
      return make_unexpected(sample.error());
    evidence_->values[*index] = sample->data;
    if (*index == 0U)
      return context.request_continuation();
    context.request_completion();
    return {};
  }

 private:
  std::shared_ptr<HeldWorkEvidence> evidence_;
  bool hold_{};
};

// REQ: RUNTIME-113
TEST(RuntimeContinuation, InputWitnessRetiresOnceAndImplicitFinishAdmitsQueuedIndependentInput) {
  // Key setup: Queue two imported samples and hold the first work item across a private turn.
  // Key assertion: The original witness retires once; retirement failure prevents that private
  // turn entirely.
  using namespace test::external_channel;
  for (const bool fail_retirement : {false, true}) {
    SCOPED_TRACE(fail_retirement);
    auto evidence = std::make_shared<HeldWorkEvidence>();
    auto counters = std::make_shared<detail::RuntimePhaseCounters>();
    Graph graph{"input-work-retirement"};
    const auto clock = graph.add_clock<ManualClock>("clock", std::int64_t{100});
    graph.set_default_clock(clock);
    const auto endpoint = unique_endpoint_name();
    TopicOptions options;
    options.endpoint_name = endpoint;
    options.capture_time = RequireCaptureTime{.clock = clock};
    const auto imported =
        graph.import_topic<std::uint32_t>("holomq://" + endpoint, std::move(options));
    const auto sink = graph.op<HeldInputWork>("sink", evidence, !fail_retirement);
    graph.add_flow(imported.output(), sink->input, ConnectionOptions{.queue_depth = 2U});
    graph.partition("sink").add(sink);
    graph.auto_partition_remaining();
    auto plan = compile(graph);
    ASSERT_TRUE(plan.ok()) << plan.json();
    plan = detail::RuntimeTestPlanAccess::with_phase_counters(plan, counters);
    if (fail_retirement)
      plan = detail::RuntimeTestPlanAccess::fail_next_channel_activation_retirement_for_test(plan);
    auto runtime = ChannelRuntime::create();
    ASSERT_TRUE(runtime);
    auto publisher = runtime->create_publisher<std::uint32_t>(plan.endpoint_catalog(), endpoint);
    ASSERT_TRUE(publisher);
    auto session = run_async(plan);
    const auto connected = wait_for_subscriber(*publisher);
    if (!connected) {
      session.request_stop();
      session.wait();
      FAIL() << "publisher not connected";
    }
    ASSERT_TRUE(publisher->emit_captured(11U, 100));
    if (!fail_retirement) {
      ASSERT_TRUE(evidence->wait_for(1U));
      ASSERT_TRUE(publisher->emit_captured(22U, 101));
      evidence->release(1U);
      ASSERT_TRUE(evidence->wait_for(2U));
      EXPECT_EQ(counters->snapshot()[static_cast<std::size_t>(
                    detail::RuntimePhaseCounter::kChannelWitnessRetired)],
                1U);
      evidence->release(2U);
      ASSERT_TRUE(evidence->wait_for(3U));
      EXPECT_EQ(counters->snapshot()[static_cast<std::size_t>(
                    detail::RuntimePhaseCounter::kChannelWitnessRetired)],
                1U);
      evidence->release(3U);
    }
    join_bounded(session);
    EXPECT_EQ(session.termination(),
              fail_retirement ? RunTermination::kFailed : RunTermination::kRequestedCompleted);
    ASSERT_EQ(evidence->count, fail_retirement ? 1U : 3U);
    if (!fail_retirement) {
      EXPECT_TRUE(evidence->empty_continuation_selection);
      EXPECT_EQ(evidence->values[0], 11U);
      EXPECT_EQ(evidence->values[2], 22U);
      EXPECT_EQ(evidence->reasons[0], WorkActivationReason::kInput);
      EXPECT_EQ(evidence->reasons[1], WorkActivationReason::kContinuation);
      EXPECT_EQ(evidence->reasons[2], WorkActivationReason::kInput);
      EXPECT_EQ(evidence->origins[1], evidence->tags[0]);
      EXPECT_EQ(evidence->origins[2], evidence->tags[2]);
      EXPECT_NE(evidence->tags[0], evidence->tags[1]);
      EXPECT_NE(evidence->tags[1], evidence->tags[2]);
      EXPECT_EQ(counters->snapshot()[static_cast<std::size_t>(
                    detail::RuntimePhaseCounter::kChannelWitnessRetired)],
                2U);
    }
  }
}

}  // namespace
}  // namespace holoscan
