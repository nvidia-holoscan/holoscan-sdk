/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <utility>

#include <gtest/gtest.h>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/lifecycle.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/readiness_source.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/run_session.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/time/manual_clock.hpp>

namespace holoscan {
namespace {
using namespace std::chrono_literals;

class SeedFailureClock final : public Clock {
 public:
  std::atomic_bool fail{};
  double time() const override { return timestamp_to_time(timestamp()); }
  std::int64_t timestamp() const override {
    if (fail.load(std::memory_order_acquire))
      throw std::runtime_error("seed_clock_failure");
    return 0;
  }
  expected<void, Error> sleep_for(std::int64_t) override { return {}; }
  expected<void, Error> sleep_until(std::int64_t) override { return {}; }
};

class SeedClockFailureSource final : public Operator<> {
 public:
  explicit SeedClockFailureSource(std::shared_ptr<SeedFailureClock> clock)
      : clock_(std::move(clock)) {}
  void setup(OperatorSpec& spec) override {
    spec.notification_source(ready_, "ready").capacity(1U);
    spec.lifecycle().stage(LifecycleStage::kStart, &SeedClockFailureSource::start_stage);
  }
  Contract contract() const override {
    Contract result;
    result.trigger(OnNotified{ready_}).allow_continuation().seed_on_run_start();
    return result;
  }
  LifecycleStatus start_stage(LifecycleContext&) noexcept {
    clock_->fail.store(true, std::memory_order_release);
    return LifecycleStatus::kOk;
  }
  expected<void, Error> compute(ExecutionContext&) override {
    return make_unexpected(Error{ErrorCode::kFailure, "unexpected_seed_compute"});
  }

 private:
  std::shared_ptr<SeedFailureClock> clock_;
  NotificationSource ready_;
};

// REQ: RUNTIME-114
TEST(RuntimeContinuationTiming, SeedClockFailureIncludesOwnerAndService) {
  // Key setup: Make the seeded owner clock fail before its first dispatch.
  // Key assertion: The failure names the seed owner and service instead of producing an
  // anonymous error.
  const auto clock = std::make_shared<SeedFailureClock>();
  Graph graph{"seed-clock-context"};
  const auto source = graph.op<SeedClockFailureSource>("seed-owner", clock);
  graph.partition("owner").add(source);
  graph.set_default_clock(graph.bind_shared_clock("clock", clock));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  ASSERT_TRUE(session.wait_for(3s));
  session.wait();
  ASSERT_EQ(session.termination(), RunTermination::kFailed);
  ASSERT_EQ(session.diagnostics().size(), 1U);
  const auto& diagnostic = session.diagnostics().front();
  EXPECT_EQ(diagnostic.token, "RUNTIME_CLOCK_READ_FAILED");
  EXPECT_TRUE(diagnostic.source.vertex);
  EXPECT_EQ(diagnostic.service, "continuation_seed_clock");
}

// Coordinates real capacity releases and unrelated same-owner probes against a manual timeline.
struct CapacityTimeline {
  std::mutex mutex;
  std::condition_variable condition;
  std::size_t blocked{};
  std::size_t sink_entered{};
  std::size_t sink_released{};
  std::size_t probes{};
  std::optional<NotificationSender> probe_sender;
  std::atomic<std::size_t> turns{};
  std::array<Tag, 3> tags{};
  std::array<Tag, 3> origins{};
  std::array<ActivationReason, 3> statuses{};
  std::array<std::uint32_t, 3> received{};

  void record_block(std::size_t count) {
    const std::lock_guard lock(mutex);
    blocked = count;
    condition.notify_all();
  }

  bool hold_sink(std::size_t count) {
    std::unique_lock lock(mutex);
    if (!condition.wait_for(lock, 5s, [&] { return blocked >= count; }))
      return false;
    sink_entered = count;
    condition.notify_all();
    return condition.wait_for(lock, 5s, [&] { return sink_released >= count; });
  }

  bool wait_for_sink(std::size_t count) {
    std::unique_lock lock(mutex);
    return condition.wait_for(lock, 5s, [&] { return sink_entered >= count; });
  }

  void release_sink(std::size_t count) {
    const std::lock_guard lock(mutex);
    sink_released = count;
    condition.notify_all();
  }

  bool wait_for_probe(std::size_t count) {
    std::unique_lock lock(mutex);
    return condition.wait_for(lock, 5s, [&] { return probes >= count; });
  }
};

class ReblockingSource final : public Operator<> {
 public:
  explicit ReblockingSource(std::shared_ptr<CapacityTimeline> evidence)
      : evidence_(std::move(evidence)) {}
  Output<std::uint32_t> out;
  Output<std::uint32_t> marker;

  void setup(OperatorSpec& spec) override {
    spec.notification_source(ready_, "ready").capacity(1U);
    spec.output(out, "out").max_emits_per_compute(2U);
    spec.output(marker, "marker").max_emits_per_compute(1U);
  }
  Contract contract() const override {
    Contract result;
    result.trigger(OnNotified{ready_})
        .allow_continuation()
        .seed_on_run_start()
        .max_start_delay(10ms)
        .on_violation(OnViolation::kEmitWitness);
    return result;
  }
  expected<void, Error> compute(ExecutionContext& context) override {
    const auto index = evidence_->turns.fetch_add(1U, std::memory_order_relaxed);
    auto origin = context.origin_tag();
    if (index >= 3U || !origin)
      return make_unexpected(Error{ErrorCode::kFailure, "unexpected capacity turn"});
    evidence_->tags[index] = context.tag();
    evidence_->origins[index] = *origin;
    evidence_->statuses[index] = context.activation().reason;
    if (index == 0U) {
      auto marked = marker.emit(std::uint32_t{1U});
      if (!marked)
        return marked;
    }
    auto accepted = out.try_emit(next_);
    if (!accepted)
      return make_unexpected(accepted.error());
    if (!accepted->accepted())
      return make_unexpected(Error{ErrorCode::kFailure, "released slot was not writable"});
    ++next_;
    if (next_ == 4U)
      return context.complete_work_item();
    // The sink retains this turn's accepted sample until the driver releases it.
    auto blocked = out.try_emit(next_);
    if (!blocked)
      return make_unexpected(blocked.error());
    const auto wait_token = blocked->wait_token();
    if (!blocked->blocked() || !wait_token.has_value())
      return make_unexpected(Error{ErrorCode::kFailure, "depth-one route did not block"});
    auto waiting = context.request_continuation_when_writable(*wait_token);
    if (waiting)
      evidence_->record_block(index + 1U);
    return waiting;
  }

 private:
  std::shared_ptr<CapacityTimeline> evidence_;
  NotificationSource ready_;
  std::uint32_t next_{1U};
};

class HeldCapacitySink final : public Operator<> {
 public:
  explicit HeldCapacitySink(std::shared_ptr<CapacityTimeline> evidence)
      : evidence_(std::move(evidence)) {}
  Input<std::uint32_t> in;

  void setup(OperatorSpec& spec) override { spec.input(in, "in").queue_depth(1U); }
  Contract contract() const override {
    Contract result;
    result.trigger(OnEach{in});
    return result;
  }
  expected<void, Error> compute(ExecutionContext& context) override {
    auto sample = in.receive();
    if (!sample)
      return make_unexpected(sample.error());
    if (count_ >= 3U)
      return make_unexpected(Error{ErrorCode::kFailure, "unexpected extra output"});
    evidence_->received[count_] = sample->data;
    ++count_;
    if (count_ < 3U && !evidence_->hold_sink(count_))
      return make_unexpected(Error{ErrorCode::kFailure, "capacity barrier timed out"});
    if (count_ == 3U)
      context.request_completion();
    return {};
  }

 private:
  std::shared_ptr<CapacityTimeline> evidence_;
  std::size_t count_{};
};

class UnrelatedWakeProbe final : public Operator<> {
 public:
  explicit UnrelatedWakeProbe(std::shared_ptr<CapacityTimeline> evidence)
      : evidence_(std::move(evidence)) {}
  Input<std::uint32_t> marker;
  void setup(OperatorSpec& spec) override {
    spec.input(marker, "marker").queue_depth(1U).optional();
    // The second post may arrive before the first callback's credit retires.
    spec.notification_source(ready_, "ready").capacity(2U);
    spec.lifecycle().stage(LifecycleStage::kArm, &UnrelatedWakeProbe::arm);
  }
  Contract contract() const override {
    Contract result;
    // This real side edge makes the authored partition connected; absent exact marker
    // selection never prevents the independent notification from entering its callback.
    result.trigger(OnNotified{ready_}).input(marker, Exact{}).on_missing(marker, SafeDefault{});
    return result;
  }
  LifecycleStatus arm(LifecycleContext& context) noexcept {
    auto sender = context.notification_sender(ready_);
    if (!sender)
      return LifecycleStatus::kFatalFailure;
    const std::lock_guard lock(evidence_->mutex);
    evidence_->probe_sender = std::move(*sender);
    return LifecycleStatus::kOk;
  }
  expected<void, Error> compute(ExecutionContext&) override {
    const std::lock_guard lock(evidence_->mutex);
    ++evidence_->probes;
    evidence_->condition.notify_all();
    return {};
  }

 private:
  std::shared_ptr<CapacityTimeline> evidence_;
  NotificationSource ready_;
};

class ProducerWithProbe final : public Graph {
 public:
  explicit ProducerWithProbe(std::shared_ptr<CapacityTimeline> evidence)
      : evidence_(std::move(evidence)) {}
  Output<std::uint32_t> output{"output"};
  ClockKey clock;

 protected:
  void compose() override {
    const auto source = op<ReblockingSource>("source", evidence_);
    const auto probe = op<UnrelatedWakeProbe>("probe", evidence_);
    add_flow(source->marker, probe->marker, ConnectionOptions{.queue_depth = 1U});
    export_output(output, source->out);
    clock = import_clock("clock");
    set_default_clock(clock);
  }

 private:
  std::shared_ptr<CapacityTimeline> evidence_;
};

// REQ: RUNTIME-114
TEST(RuntimeContinuationTiming, InitialCapacityWaitAndUnrelatedWakesDoNotAgeANewReblockedTurn) {
  // Key setup: Hold real output capacity while a same-lane probe advances and services
  // unrelated wakes.
  // Key assertion: A later successful turn that blocks again starts a new delay interval,
  // preserving origin.
  auto evidence = std::make_shared<CapacityTimeline>();
  auto clock = std::make_shared<ManualClock>(5'000'000);
  Graph graph{"capacity-initial-wait-and-actual-reblock"};
  const auto producer = graph.embed<ProducerWithProbe>("producer", evidence);
  const auto sink = graph.op<HeldCapacitySink>("sink", evidence);
  graph.add_flow(producer->output, sink->in, ConnectionOptions{.queue_depth = 1U});
  // A whole child Graph is the public multiple-root partition route.
  graph.partition("producer-and-probe").add(producer);
  graph.partition("consumer").add(sink);
  const auto root_clock = graph.bind_shared_clock("clock", clock);
  graph.set_default_clock(root_clock);
  graph.bind_clock(producer, producer->clock, root_clock);
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);

  bool progressed = evidence->wait_for_sink(1U);
  EXPECT_TRUE(progressed) << "source did not reach its first genuine blocked publication";
  std::optional<NotificationSender> sender;
  if (progressed) {
    const std::lock_guard lock(evidence->mutex);
    sender = evidence->probe_sender;
    progressed = sender.has_value();
  }
  EXPECT_TRUE(sender.has_value());
  for (std::size_t index = 1U; progressed && index <= 2U; ++index) {
    clock->advance_to(static_cast<std::int64_t>(index) * 50'000'000);
    const auto posted = sender->post();
    EXPECT_TRUE(posted);
    progressed = posted && evidence->wait_for_probe(index);
    EXPECT_TRUE(progressed) << "producer lane did not process the unrelated notification";
    // The probe is on the producer lane; this is not an assertion made while that lane is held.
    EXPECT_EQ(evidence->turns.load(std::memory_order_relaxed), 1U);
  }
  if (progressed) {
    clock->advance_to(150'000'000);
    evidence->release_sink(1U);
    progressed = evidence->wait_for_sink(2U);
    EXPECT_TRUE(progressed) << "first continuation did not execute and genuinely block again";
    EXPECT_EQ(evidence->turns.load(std::memory_order_relaxed), 2U);
  }
  if (progressed) {
    clock->advance_to(300'000'000);
    evidence->release_sink(2U);
  } else {
    session.request_stop();
  }
  evidence->release_sink(3U);
  const bool finished = session.wait_for(5s);
  if (!finished)
    session.request_stop();
  session.wait();
  ASSERT_TRUE(finished);
  ASSERT_TRUE(progressed);
  EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
  EXPECT_TRUE(session.diagnostics().empty());
  EXPECT_EQ(evidence->turns.load(), 3U);
  EXPECT_EQ(evidence->received, (std::array<std::uint32_t, 3>{1U, 2U, 3U}));
  EXPECT_EQ(
      evidence->statuses,
      (std::array<ActivationReason, 3>{
          ActivationReason::kNominal, ActivationReason::kNominal, ActivationReason::kNominal}));
  EXPECT_NE(evidence->tags[0], evidence->tags[1]);
  EXPECT_NE(evidence->tags[1], evidence->tags[2]);
  EXPECT_NE(evidence->tags[0], evidence->tags[2]);
  EXPECT_EQ(evidence->origins,
            (std::array<Tag, 3>{evidence->tags[0], evidence->tags[0], evidence->tags[0]}));
  // The existing CapacityLossAfterFreezeKeepsTurnIdentityAndOriginalDeadline test covers
  // re-parking without callback entry. Here the middle callback actually publishes and blocks:
  // carrying its 150 ms reference into the final turn at 300 ms would exceed the 10 ms budget.
}

}  // namespace
}  // namespace holoscan
