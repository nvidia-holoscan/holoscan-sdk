/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>

#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#endif
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <thread>
#include <utility>

#include <gtest/gtest.h>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/condition.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/lifecycle_control.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/run_session.hpp>
#if defined(__linux__)
#include <holoscan/essential/fd_readiness.hpp>
#endif
#include <holoscan/time/manual_clock.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include "continuation_readiness_test_support.hpp"
#if defined(__linux__)
#include "native_wait_probe.hpp"
#endif
#include "runtime/physical_readiness_binding.hpp"
#include "runtime/runtime_phase_counters.hpp"
#include "runtime/runtime_test_access.hpp"
#include "runtime_external_channel_test_support.hpp"

namespace holoscan {
namespace {

using namespace std::chrono_literals;

// Distinguishes health-suppressed candidates from callbacks that actually acquired live work.
struct HealthSkipEvidence {
  std::atomic<std::size_t> starts{};
  std::atomic<std::size_t> computes{};
  std::atomic<std::uint32_t> value{};
};

class HealthSkipWorkSink final : public Operator<> {
 public:
  explicit HealthSkipWorkSink(std::shared_ptr<HealthSkipEvidence> evidence)
      : evidence_(std::move(evidence)) {}

  Input<std::uint32_t> input;

  void setup(OperatorSpec& spec) override {
    spec.input(input, "input").queue_depth(2U);
    spec.lifecycle()
        .stage(LifecycleStage::kStart, &HealthSkipWorkSink::start_stage)
        .stage(LifecycleStage::kStop, &HealthSkipWorkSink::stop_stage);
  }

  Contract contract() const override {
    Contract result;
    result.trigger(OnEach{input}).allow_continuation();
    return result;
  }

  LifecycleStatus start_stage(LifecycleContext&) noexcept {
    evidence_->starts.fetch_add(1U, std::memory_order_relaxed);
    return LifecycleStatus::kOk;
  }

  LifecycleStatus stop_stage(LifecycleContext&) noexcept { return LifecycleStatus::kOk; }

  expected<void, Error> compute(ExecutionContext& context) override {
    auto sample = input.receive();
    if (!sample)
      return make_unexpected(sample.error());
    evidence_->value.store(sample->data, std::memory_order_relaxed);
    evidence_->computes.fetch_add(1U, std::memory_order_relaxed);
    return context.complete_work_item();
  }

 private:
  std::shared_ptr<HealthSkipEvidence> evidence_;
};

// Keep assertion failures bounded even when the leaked claim prevents later progress.
class HealthSkipSessionCleanup final {
 public:
  explicit HealthSkipSessionCleanup(RunSession& session) : session_(session) {}
  HealthSkipSessionCleanup(const HealthSkipSessionCleanup&) = delete;
  HealthSkipSessionCleanup& operator=(const HealthSkipSessionCleanup&) = delete;
  ~HealthSkipSessionCleanup() {
    session_.request_stop();
    session_.wait();
  }

 private:
  RunSession& session_;
};

void check_health_skip_recovery(bool restart_before_recovery) {
  using namespace test::external_channel;
  auto evidence = std::make_shared<HealthSkipEvidence>();
  const auto endpoint = unique_endpoint_name();
  Graph graph{"health-skipped-work-admission"};
  const auto capture = graph.add_clock<ManualClock>("capture", std::int64_t{100});
  const auto reference = graph.add_clock<RealtimeClock>("reference");
  graph.set_default_clock(reference);
  graph.add_clock_conversion(
      capture, reference, AffineClockConversion{.offset_ns = RealtimeClock{}.timestamp() - 100});
  TopicOptions topic;
  topic.endpoint_name = endpoint;
  topic.capture_time = RequireCaptureTime{.clock = capture};
  topic.clock_health = ClockHealthOptions{
      .capability = ClockHealthCapability::kStatusReports,
      .requirement = ClockHealthRequirement::kFreshHealthyReport,
      .max_report_age = 30s,
  };
  const auto imported = graph.import_topic<std::uint32_t>("holomq://" + endpoint, std::move(topic));
  const auto sink = graph.op<HealthSkipWorkSink>("sink", evidence);
  graph.add_flow(imported.output(), sink->input, ConnectionOptions{.queue_depth = 2U});
  graph.partition("sink").add(sink);
  graph.auto_partition_remaining();
  graph.lifecycle().allow_external_restart(sink);
  CompileOptions options;
  options.profile = Profile::kStandard;
  options.lifecycle_transactions = LifecycleTransactionOptions{
      .max_pending_requests = 8U,
      .max_pending_transactions = 8U,
      .max_receipts = 16U,
      .max_fenced_operators = 8U,
      .max_candidate_generations = 8U,
      .max_events = 256U,
      .max_audit_records = 32U,
      .max_quiesce_records = 32U,
      .max_rollback_records = 64U,
  };
  const auto compiled = compile(graph, options);
  ASSERT_TRUE(compiled.ok()) << compiled.json();
  ASSERT_EQ(compiled.endpoint_clock_health().size(), 1U);
  EXPECT_EQ(compiled.endpoint_clock_health().front().no_report_disposition,
            EndpointClockHealthDisposition::kSkip);
  auto counters = std::make_shared<detail::RuntimePhaseCounters>();
  const auto plan = detail::RuntimeTestPlanAccess::with_phase_counters(compiled, counters);
  auto runtime = ChannelRuntime::create();
  ASSERT_TRUE(runtime);
  auto created = runtime->create_publisher<std::uint32_t>(plan.endpoint_catalog(), endpoint);
  ASSERT_TRUE(created);
  std::optional<ChannelPublisher<std::uint32_t>> publisher{std::move(*created)};
  auto session = run_async(plan);
  const HealthSkipSessionCleanup cleanup(session);
  ASSERT_TRUE(wait_for_subscriber(*publisher));

  const auto phase_count = [&](detail::RuntimePhaseCounter phase) {
    return counters->snapshot()[detail::RuntimePhaseCounters::index(phase)];
  };
  const auto wait_for_phase = [&](detail::RuntimePhaseCounter phase, std::uint64_t count) {
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (phase_count(phase) < count && session.is_running() &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::yield();
    }
    return phase_count(phase) >= count;
  };

  // There is no health report and no other input. Retirement therefore witnesses the
  // real dispatcher's suppressed candidate, rather than merely a connected publisher.
  ASSERT_TRUE(publisher->emit_captured(11U, 100));
  ASSERT_TRUE(wait_for_phase(detail::RuntimePhaseCounter::kChannelWitnessRetired, 1U));
  ASSERT_EQ(phase_count(detail::RuntimePhaseCounter::kCandidatesFrozen), 1U);
  EXPECT_EQ(phase_count(detail::RuntimePhaseCounter::kCandidatesSelected), 0U);
  EXPECT_EQ(evidence->computes.load(), 0U);
  ASSERT_TRUE(session.is_running());

  if (restart_before_recovery) {
    // Restarting an imported Channel requires the prior publisher incarnation to
    // close and disappear. Preserve the skipped-data observation before this EOS.
    ASSERT_TRUE(publisher->close());
    ASSERT_TRUE(wait_for_phase(detail::RuntimePhaseCounter::kChannelReadinessPublished, 2U));
    publisher.reset();
    const auto idle = phase_count(detail::RuntimePhaseCounter::kNoProgressScans);
    ASSERT_TRUE(wait_for_phase(detail::RuntimePhaseCounter::kNoProgressScans, idle + 2U));
    ASSERT_TRUE(session.is_running());
    ASSERT_EQ(plan.lifecycle_restart_targets().size(), 1U);
    const auto target = session.operator_ref(plan.lifecycle_restart_targets().front().target);
    ASSERT_TRUE(target);
    const std::array targets{*target};
    constexpr std::array stages{LifecycleStage::kStart};
    auto control =
        session.lifecycle_control({.allowed_targets = targets, .allowed_from_stages = stages});
    ASSERT_TRUE(control);
    // Default admission must observe an idle operator: a skipped candidate owns no work.
    const auto receipt = control->request_restart(*target, {.from_stage = LifecycleStage::kStart});
    ASSERT_TRUE(receipt) << static_cast<int>(receipt.error().code);
    const auto restarted = control->await(*receipt, 5s);
    ASSERT_TRUE(restarted);
    ASSERT_EQ(restarted->state, LifecycleTransactionState::kPublished);
    EXPECT_EQ(evidence->starts.load(), 2U);
    EXPECT_EQ(evidence->computes.load(), 0U);
    auto replacement = runtime->create_publisher<std::uint32_t>(plan.endpoint_catalog(), endpoint);
    ASSERT_TRUE(replacement);
    publisher.emplace(std::move(*replacement));
    ASSERT_TRUE(wait_for_subscriber(*publisher));
  }

  // Publisher ordering applies the health report before the next data candidate. The
  // no-restart history independently detects a phantom claim when this work is admitted.
  ASSERT_TRUE(publisher->report_clock_health(ClockHealthReport::healthy()));
  ASSERT_TRUE(publisher->emit_captured(22U, 101));
  ASSERT_TRUE(wait_for_phase(detail::RuntimePhaseCounter::kActivationsCompleted, 1U));
  session.request_stop();
  ASSERT_TRUE(session.wait_for(5s));
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kStopped);
  EXPECT_TRUE(session.diagnostics().empty());
  EXPECT_EQ(evidence->computes.load(), 1U);
  EXPECT_EQ(evidence->value.load(), 22U);
  EXPECT_EQ(evidence->starts.load(), restart_before_recovery ? 2U : 1U);
}

// REQ: RUNTIME-009
// REQ: RUNTIME-116
TEST(RuntimeContinuationHealth, SkippedCandidateAllowsLaterHealthyWork) {
  // Key setup: Reject a candidate through clock health, then publish healthy evidence and new
  // data.
  // Key assertion: Skipped work leaves no phantom claim that could suppress the later healthy
  // callback.
  check_health_skip_recovery(false);
}

// REQ: RUNTIME-009
// REQ: RUNTIME-116
TEST(RuntimeContinuationHealth, SkippedCandidateLeavesDefaultRestartAdmissionIdle) {
  // Key setup: Request restart after health suppression and before sending a healthy
  // replacement.
  // Key assertion: The suppressed callback owns no live work claim, so restart and later work
  // both succeed.
  check_health_skip_recovery(true);
}

#if defined(__linux__)
// A real FD token schedules each independent owner scan even when the private Condition
// factory is installed. This fixture therefore covers a mixed Condition + FD owner.
class DrainProbePipe final {
 public:
  DrainProbePipe() {
    if (::pipe2(descriptors_.data(), O_NONBLOCK | O_CLOEXEC) != 0)
      throw RuntimeError{Error{ErrorCode::kFailure}};
  }
  ~DrainProbePipe() {
    ::close(descriptors_[0]);
    ::close(descriptors_[1]);
  }
  DrainProbePipe(const DrainProbePipe&) = delete;
  DrainProbePipe& operator=(const DrainProbePipe&) = delete;
  int reader() const noexcept { return descriptors_[0]; }
  bool post() const noexcept { return ::write(descriptors_[1], "w", 1U) == 1; }

 private:
  std::array<int, 2U> descriptors_{};
};

class DrainFdProbe final : public Operator<> {
 public:
  explicit DrainFdProbe(std::shared_ptr<test::continuation_readiness::State> state)
      : state_(std::move(state)), pipe_(std::make_shared<DrainProbePipe>()) {}
  void setup(OperatorSpec& spec) override {
    spec.readable_source(ready_, "scan").capacity(1U);
    binding_.declare(spec, ready_, BindingSupply::kOperator);
    spec.lifecycle().stage(LifecycleStage::kArm, &DrainFdProbe::arm);
  }
  Contract contract() const override { return Contract{}.trigger(OnReadable{ready_}); }
  expected<void, Error> compute(ExecutionContext&) override {
    char token{};
    if (::read(pipe_->reader(), &token, 1U) != 1 || token != 'w')
      return make_unexpected(Error{ErrorCode::kReceiveError});
    const std::lock_guard lock(state_->mutex);
    if (state_->observe_on_owner)
      state_->observe_on_owner();
    ++state_->probes;
    state_->changed.notify_all();
    return {};
  }

 private:
  LifecycleStatus arm(LifecycleContext& context) noexcept {
    const auto status = binding_.bind(context, essential::borrow_fd(pipe_->reader()));
    if (status == LifecycleStatus::kOk) {
      const std::lock_guard lock(state_->mutex);
      state_->post_probe = [pipe = pipe_] { return pipe->post(); };
    }
    return status;
  }
  std::shared_ptr<test::continuation_readiness::State> state_;
  std::shared_ptr<DrainProbePipe> pipe_;
  ReadableSource ready_;
  essential::FDReadinessBinding binding_;
};

struct DrainConditionState {
  std::atomic<bool> asserted{true};
  std::atomic<unsigned> samples{};
  std::atomic<unsigned> false_samples{};
  std::atomic<unsigned> true_samples{};
  ConditionFiring firing{ConditionFiring::kRisingEdge};
};

class DrainConditionSource final : public Operator<> {
 public:
  DrainConditionSource(std::shared_ptr<test::continuation_readiness::State> state,
                       std::shared_ptr<DrainConditionState> condition_state)
      : state_(std::move(state)), condition_(std::move(condition_state)) {}
  Output<std::uint32_t> output;
  void setup(OperatorSpec& spec) override { spec.output(output, "output"); }
  Contract contract() const override {
    return Contract{}.trigger(
        OnCondition{condition("ready",
                              &DrainConditionSource::ready,
                              {.poll_period = 1ns, .invocation_budget = 500ms}),
                    condition_->firing});
  }
  expected<void, Error> compute(ExecutionContext&) override {
    condition_->asserted.store(false, std::memory_order_release);
    return output.emit(state_->source_computes.fetch_add(1U, std::memory_order_release) + 1U);
  }

 private:
  bool ready() const noexcept { return condition_->asserted.load(std::memory_order_acquire); }
  std::shared_ptr<test::continuation_readiness::State> state_;
  std::shared_ptr<DrainConditionState> condition_;
};

// Reuse the existing private physical factory seam only to observe exact credit and the
// owner-confined deadline. The Runtime still polls, ingests, admits and retires the real binding.
class DrainConditionFactory final : public detail::RuntimePortBindingFactory {
 public:
  explicit DrainConditionFactory(std::shared_ptr<DrainConditionState> state)
      : state_(std::move(state)) {}
  expected<std::unique_ptr<detail::PortBinding>, Error> bind(
      const detail::RuntimePortBindingRequest& request, TimePoint start) noexcept override {
    if (request.kind != detail::RuntimeEventKind::kCondition)
      return make_unexpected(Error{ErrorCode::kInvalidArgument});
    detail::PhysicalReadinessBindingDescriptor descriptor{
        .request = request,
        .wake_mode = WakeMode::kSleepingWaitset,
        .execution_lane = request.execution_lane,
        .poll_state = state_.get(),
        .poll_asserted = &sample,
        .condition = ConditionRecord{.name = "ready",
                                     .options = {.poll_period = 1ns, .invocation_budget = 500ms},
                                     .firing = state_->firing}};
    auto created = detail::PhysicalReadinessBindingFactory::create({&descriptor, 1U});
    if (!created)
      return make_unexpected(created.error());
    auto binding = (*created)->bind(request, start);
    if (!binding)
      return make_unexpected(binding.error());
    auto control = (*created)->control(
        request.source, request.plan_generation, request.run_generation, request.source_generation);
    if (!control)
      return make_unexpected(control.error());
    factory_ = std::move(*created);
    control_ = std::move(*control);
    binding_ = binding->get();
    bound_.store(true, std::memory_order_release);
    return binding;
  }
  std::size_t outstanding() const noexcept {
    return bound_.load(std::memory_order_acquire) ? control_.outstanding() : 0U;
  }
  bool has_wake_on_owner() const noexcept { return binding_->next_monotonic_wake().has_value(); }

 private:
  static expected<bool, Error> sample(void* opaque) noexcept {
    auto& state = *static_cast<DrainConditionState*>(opaque);
    state.samples.fetch_add(1U, std::memory_order_relaxed);
    const bool value = state.asserted.load(std::memory_order_acquire);
    if (value)
      state.true_samples.fetch_add(1U, std::memory_order_release);
    else
      state.false_samples.fetch_add(1U, std::memory_order_release);
    return value;
  }
  std::shared_ptr<DrainConditionState> state_;
  std::shared_ptr<detail::PhysicalReadinessBindingFactory> factory_;
  detail::PhysicalReadinessControl control_;
  detail::PortBinding* binding_{};
  std::atomic<bool> bound_{};
};

// REQ: OPERATOR-086
// REQ: RUNTIME-106
// REQ: RUNTIME-114
// REQ: RUNTIME-116
TEST(RuntimeContinuationHealth, DrainReservationKeepsHeldRisingConditionObservable) {
  // Key setup: Hold Condition work behind capacity and use independent FD scans during a drain
  // cut.
  // Key assertion: The accepted Condition prefix remains observable without consuming newer
  // held evidence.
  namespace mixed = test::continuation_readiness;
  for (const auto firing : {ConditionFiring::kRisingEdge, ConditionFiring::kLevelTriggered}) {
    SCOPED_TRACE(static_cast<int>(firing));
    const auto state = std::make_shared<mixed::State>();
    const auto condition_state = std::make_shared<DrainConditionState>();
    condition_state->firing = firing;
    const auto factory = std::make_shared<DrainConditionFactory>(condition_state);
    std::size_t observed_outstanding{};
    bool observed_wake = true;
    state->observe_on_owner = [&] {
      observed_outstanding = factory->outstanding();
      observed_wake = factory->has_wake_on_owner();
    };
    Graph graph{"continuation-condition-drain"};
    const auto owner = graph.embed<
        mixed::Owner<DrainConditionSource, std::shared_ptr<DrainConditionState>, DrainFdProbe>>(
        "pipeline", state, condition_state);
    const auto sink = graph.op<mixed::Sink>("sink", state);
    graph.add_flow(owner->output, sink->input, ConnectionOptions{.queue_depth = 1U});
    graph.partition("owner").add(owner);
    graph.partition("sink").add(sink);
    const auto clock = graph.add_clock<RealtimeClock>("clock");
    graph.set_default_clock(clock);
    graph.bind_clock(owner, owner->clock, clock);
    auto plan = compile(graph, mixed::options());
    ASSERT_TRUE(plan.ok()) << plan.json();
    plan = detail::RuntimeTestPlanAccess::with_port_binding_factory(plan, factory);
    const auto counters = std::make_shared<detail::RuntimePhaseCounters>();
    plan = detail::RuntimeTestPlanAccess::with_phase_counters(plan, counters);
    const auto plan_state = detail::ExecutionPlanAccess::retain(plan);
    ASSERT_TRUE(plan_state);
    ASSERT_EQ(plan_state->partition_runners.size(), 2U);
    ASSERT_EQ(plan_state->partition_runners[0].process_group,
              plan_state->partition_runners[1].process_group);
    const auto owner_partition = std::ranges::find_if(
        plan.execution_partitions(), [](const auto& row) { return row.authored_name == "owner"; });
    ASSERT_NE(owner_partition, plan.execution_partitions().end());
    const auto owner_runner = std::ranges::find(plan_state->partition_runners,
                                                owner_partition->id,
                                                &detail::PartitionRunnerPlanRecord::partition);
    ASSERT_NE(owner_runner, plan_state->partition_runners.end());
    // Runtime indexes local owner counters by sorted runner ordinal, not authored name or ID.
    const auto owner_slot = static_cast<std::size_t>(std::ranges::count_if(
        plan_state->partition_runners,
        [&](const auto& row) { return row.ordinal < owner_runner->ordinal; }));
    ASSERT_LT(owner_slot, detail::kRuntimePartitionAccountingLimit);
    const auto timeouts = [&] {
      const auto snapshot = counters->partition_snapshot()[owner_slot];
      return snapshot[detail::RuntimePhaseCounters::index(
                 detail::RuntimePartitionCounter::kCapReturns)] +
             snapshot[detail::RuntimePhaseCounters::index(
                 detail::RuntimePartitionCounter::kDeadlineReturns)];
    };
    const auto waits = std::make_shared<test::NativeWaitProbe>();
    plan = detail::RuntimeTestPlanAccess::with_external_wait_observer(plan, waits);
    const auto owner_submissions = [&] {
      return waits->count_if(
          [&](const auto& record) { return record.owner == owner_slot && !record.returned; });
    };
    auto session = run_async(plan);
    const mixed::Cleanup cleanup(session, *state);
    ASSERT_TRUE(mixed::await([&] { return state->parked(); }));
    ASSERT_TRUE(state->scan());
    ASSERT_GT(condition_state->false_samples.load(), 0U);
    const auto authorized = [](const auto& row) { return row.external_control_allowed; };
    ASSERT_EQ(std::ranges::count_if(plan.lifecycle_restart_targets(), authorized), 1);
    const auto restart_target = std::ranges::find_if(plan.lifecycle_restart_targets(), authorized);
    ASSERT_NE(restart_target, plan.lifecycle_restart_targets().end());
    EXPECT_EQ(restart_target->disposition, LifecycleRestartTargetDisposition::kAdmitted);
    const auto worker = std::ranges::find(
        plan.operator_parameters(), restart_target->target, &OperatorParameterPlanRecord::owner);
    ASSERT_NE(worker, plan.operator_parameters().end());
    ASSERT_EQ(plan.operator_continuations().size(), 1U);
    EXPECT_EQ(worker->owner, plan.operator_continuations().front().owner);
    EXPECT_FALSE(worker->operator_path.empty());
    const auto target = session.operator_ref(restart_target->target);
    ASSERT_TRUE(target);
    const std::array targets{*target};
    constexpr std::array stages{LifecycleStage::kStart};
    auto control =
        session.lifecycle_control({.allowed_targets = targets, .allowed_from_stages = stages});
    ASSERT_TRUE(control);
    const auto receipt = control->request_restart_with_admission(
        *target,
        {.restart = {.from_stage = LifecycleStage::kStart},
         .admission = LifecycleRestartAdmission::kDrainThenRestart,
         .drain_timeout = 30s});
    ASSERT_TRUE(receipt);
    const auto admission = control->inspect_restart(*receipt);
    ASSERT_TRUE(admission);
    ASSERT_EQ(admission->receipt_view.state, LifecycleTransactionState::kWaitingForDrain);

    // The second true sample becomes one physical witness behind the real upstream admission
    // fence. Independent FD tokens make its owner scan without releasing sink capacity.
    condition_state->asserted.store(true, std::memory_order_release);
    ASSERT_TRUE(state->scan());
    ASSERT_TRUE(mixed::await([&] { return factory->outstanding() == 1U; }));
    ASSERT_TRUE(state->scan());
    {
      const std::lock_guard lock(state->mutex);
      ASSERT_EQ(observed_outstanding, 1U);
      EXPECT_FALSE(observed_wake);
    }
    ASSERT_EQ(state->source_computes.load(), 1U);
    ASSERT_EQ(state->inputs.load(), 1U);
    const auto samples = condition_state->samples.load();
    const auto false_samples = condition_state->false_samples.load();
    condition_state->asserted.store(false, std::memory_order_release);
    ASSERT_TRUE(state->scan());
    // A probe callback acknowledges its own dispatch, not the Condition evaluator. Wait
    // for the actual false observation before advancing to the next edge phase.
    if (firing == ConditionFiring::kRisingEdge) {
      ASSERT_TRUE(mixed::await([&] {
        return condition_state->false_samples.load(std::memory_order_acquire) > false_samples;
      }));
    } else {
      // A later published wait submission on this exact owner follows a fresh health/credit
      // service pass after the probe ACK. Submission does not assert that the kernel parked.
      const auto after_probe = owner_submissions();
      ASSERT_TRUE(
          mixed::await([&] { return waits->overflowed() || owner_submissions() > after_probe; }));
      ASSERT_FALSE(waits->overflowed());
      EXPECT_EQ(condition_state->samples.load(), samples);
    }
    const auto timeouts_before = timeouts();
    ASSERT_EQ(factory->outstanding(), 1U);
    {
      const std::lock_guard lock(state->mutex);
      EXPECT_EQ(observed_outstanding, 1U);
      EXPECT_FALSE(observed_wake);
    }
    EXPECT_EQ(state->source_computes.load(), 1U);
    EXPECT_EQ(state->inputs.load(), 1U);
    EXPECT_EQ(state->starts.load(), 1U);
    ASSERT_TRUE(state->sink_held.load());
    ASSERT_FALSE(state->released.load());
    ASSERT_EQ(state->received.load(), 0U);
    const auto false_waiting = control->inspect_restart(*receipt);
    ASSERT_TRUE(false_waiting);
    ASSERT_EQ(false_waiting->receipt_view.state, LifecycleTransactionState::kWaitingForDrain);
    // Observe a completed ordinary wait on the exact readiness owner while the sink stays
    // inside its gated callback. The held Condition itself exposes no timed wake.
    ASSERT_TRUE(mixed::await([&] { return timeouts() > timeouts_before; }));
    ASSERT_FALSE(state->released.load());
    ASSERT_EQ(state->received.load(), 0U);
    // Snapshot only after the acknowledged false sample. The single owner has already
    // completed every earlier true observation, so an old sample cannot satisfy this ACK.
    const auto true_samples = condition_state->true_samples.load(std::memory_order_acquire);
    condition_state->asserted.store(true, std::memory_order_release);
    ASSERT_TRUE(state->scan());
    if (firing == ConditionFiring::kRisingEdge) {
      ASSERT_TRUE(mixed::await([&] {
        return condition_state->true_samples.load(std::memory_order_acquire) > true_samples;
      }));
    } else {
      const auto after_probe = owner_submissions();
      ASSERT_TRUE(
          mixed::await([&] { return waits->overflowed() || owner_submissions() > after_probe; }));
      ASSERT_FALSE(waits->overflowed());
      EXPECT_EQ(condition_state->samples.load(), samples);
    }
    ASSERT_EQ(factory->outstanding(), 1U);
    {
      const std::lock_guard lock(state->mutex);
      EXPECT_EQ(observed_outstanding, 1U);
      EXPECT_FALSE(observed_wake);
    }
    ASSERT_TRUE(state->sink_held.load());
    ASSERT_FALSE(state->released.load());
    ASSERT_EQ(state->received.load(), 0U);
    if (firing == ConditionFiring::kLevelTriggered)
      EXPECT_EQ(condition_state->samples.load(), samples);
    EXPECT_EQ(state->source_computes.load(), 1U);
    EXPECT_EQ(state->inputs.load(), 1U);
    EXPECT_EQ(state->starts.load(), 1U);
    const auto still_waiting = control->inspect_restart(*receipt);
    ASSERT_TRUE(still_waiting);
    ASSERT_EQ(still_waiting->receipt_view.state, LifecycleTransactionState::kWaitingForDrain);

    ASSERT_TRUE(control->withdraw_restart(*receipt));
    const auto withdrawn = control->inspect_restart(*receipt);
    ASSERT_TRUE(withdrawn);
    EXPECT_EQ(withdrawn->receipt_view.state, LifecycleTransactionState::kWithdrawn);
    state->release();
    // Rising retains the additional observed false->true edge while witness2 is held. Level
    // does not sample then. The input queue has room for both jobs; the output route stays depth1.
    const unsigned jobs = firing == ConditionFiring::kRisingEdge ? 3U : 2U;
    ASSERT_TRUE(mixed::await([&] {
      return state->received.load(std::memory_order_acquire) == 2U * jobs;
    })) << "received="
        << state->received.load() << " source_computes=" << state->source_computes.load()
        << " inputs=" << state->inputs.load() << " turns=" << state->turns.load()
        << " released=" << state->released.load() << " outstanding=" << factory->outstanding();
    ASSERT_TRUE(mixed::await([&] { return factory->outstanding() == 0U; }));
    session.request_stop();
    ASSERT_TRUE(session.wait_for(5s));
    session.wait();
    EXPECT_EQ(session.termination(), RunTermination::kStopped);
    EXPECT_EQ(state->source_computes.load(), jobs);
    EXPECT_EQ(state->inputs.load(), jobs);
    EXPECT_EQ(state->starts.load(), 1U);
    for (unsigned job = 1U; job <= jobs; ++job) {
      EXPECT_EQ(state->values[(job - 1U) * 2U], job * 10U + 1U);
      EXPECT_EQ(state->values[(job - 1U) * 2U + 1U], job * 10U + 2U);
    }
    EXPECT_TRUE(session.diagnostics().empty());
    EXPECT_FALSE(waits->overflowed());
  }
}

#endif  // defined(__linux__)

}  // namespace
}  // namespace holoscan
