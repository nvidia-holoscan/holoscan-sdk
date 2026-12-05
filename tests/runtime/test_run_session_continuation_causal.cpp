/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>

#include <gtest/gtest.h>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/lifecycle_control.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/readiness_source.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/run_session.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include "runtime/runtime_phase_counters.hpp"
#include "runtime/runtime_test_access.hpp"

namespace holoscan {
namespace {

using namespace std::chrono_literals;

// Holds the sink after its causal predecessor returns so restart must observe the sink's claim.
struct CausalAdmissionEvidence {
  std::mutex mutex;
  std::condition_variable condition;
  TagTime root_tag{};
  TagTime sink_tag{};
  std::size_t root_calls{};
  std::size_t sink_calls{};
  bool sink_held{};
  bool sink_released{};

  bool wait_for_sink() {
    std::unique_lock lock(mutex);
    return condition.wait_for(lock, 5s, [&] { return sink_held; });
  }

  void release_sink() {
    const std::lock_guard lock(mutex);
    sink_released = true;
    condition.notify_all();
  }
};

class CausalAdmissionClockSource final : public Operator<> {
 public:
  explicit CausalAdmissionClockSource(std::shared_ptr<CausalAdmissionEvidence> evidence)
      : evidence_(std::move(evidence)) {}

  Output<std::uint32_t> out;

  void setup(OperatorSpec& spec) override { spec.output(out, "out"); }
  Contract contract() const override {
    Contract result;
    result.trigger(OnClock{.period = 1s});
    return result;
  }
  expected<void, Error> compute(ExecutionContext& context) override {
    {
      const std::lock_guard lock(evidence_->mutex);
      evidence_->root_tag = context.tag_time();
      ++evidence_->root_calls;
    }
    return out.emit(std::uint32_t{17U});
  }

 private:
  std::shared_ptr<CausalAdmissionEvidence> evidence_;
};

// This source never receives a notification. Its real side-input edge makes the held sink
// affected by its restart without introducing a boundary arrival or another active callback.
class CausalAdmissionSideSource final : public Operator<> {
 public:
  explicit CausalAdmissionSideSource(bool continuation) : continuation_(continuation) {}

  Output<std::uint32_t> out;

  void setup(OperatorSpec& spec) override {
    spec.output(out, "out");
    spec.notification_source(ready_, "ready").capacity(1U).sender_reference_capacity(1U);
    spec.lifecycle().stage(LifecycleStage::kStart, &CausalAdmissionSideSource::start_stage);
  }
  Contract contract() const override {
    Contract result;
    result.trigger(OnNotified{ready_});
    if (continuation_)
      result.allow_continuation();
    return result;
  }
  LifecycleStatus start_stage(LifecycleContext&) noexcept { return LifecycleStatus::kOk; }
  expected<void, Error> compute(ExecutionContext&) override {
    return make_unexpected(Error{ErrorCode::kFailure, "idle side source unexpectedly activated"});
  }

 private:
  NotificationSource ready_;
  bool continuation_{};
};

class CausalAdmissionSink final : public Operator<> {
 public:
  explicit CausalAdmissionSink(std::shared_ptr<CausalAdmissionEvidence> evidence)
      : evidence_(std::move(evidence)) {}

  Input<std::uint32_t> in;
  Input<std::uint32_t> side;

  void setup(OperatorSpec& spec) override {
    spec.input(in, "in");
    spec.input(side, "side");
  }
  Contract contract() const override {
    Contract result;
    result.trigger(OnEach{in}).input(side, DrainAll{});
    return result;
  }
  expected<void, Error> compute(ExecutionContext& context) override {
    auto sample = in.receive();
    if (!sample)
      return make_unexpected(sample.error());
    auto batch = side.selected_batch();
    if (!batch)
      return make_unexpected(batch.error());
    if (sample->data != 17U || !batch->empty())
      return make_unexpected(Error{ErrorCode::kFailure, "unexpected causal fixture selection"});
    std::unique_lock lock(evidence_->mutex);
    evidence_->sink_tag = context.tag_time();
    ++evidence_->sink_calls;
    evidence_->sink_held = true;
    evidence_->condition.notify_all();
    if (!evidence_->condition.wait_for(lock, 10s, [&] { return evidence_->sink_released; }))
      return make_unexpected(Error{ErrorCode::kFailure, "driver did not release the causal sink"});
    return {};
  }

 private:
  std::shared_ptr<CausalAdmissionEvidence> evidence_;
};

ExecutionPlan causal_admission_plan(const std::shared_ptr<CausalAdmissionEvidence>& evidence,
                                    bool continuation) {
  // root --> sink <-- side-source; root and sink share a lane, side-source has another.
  Graph graph{"continuation-causal-admission"};
  const auto root = graph.op<CausalAdmissionClockSource>("clock-source", evidence);
  const auto sink = graph.op<CausalAdmissionSink>("sink", evidence);
  const auto side = graph.op<CausalAdmissionSideSource>("side-source", continuation);
  graph.add_flow(root->out, sink->in, ConnectionOptions{.queue_depth = 1U});
  graph.add_flow(side->out, sink->side, ConnectionOptions{.queue_depth = 1U});
  graph.partition("ordinary-chain").add(root).add(sink);
  graph.partition("side-source").add(side);
  graph.lifecycle().allow_external_restart(side);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  CompileOptions options;
  // Lifecycle-enabled dispatch already excludes direct continuation receipts. The
  // ordinary control deliberately omits that capability to exercise the shortcut.
  if (continuation)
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
  return compile(graph, options);
}

class CausalAdmissionCleanup final {
 public:
  CausalAdmissionCleanup(RunSession& session, CausalAdmissionEvidence& evidence)
      : session_(session), evidence_(evidence) {}
  CausalAdmissionCleanup(const CausalAdmissionCleanup&) = delete;
  CausalAdmissionCleanup& operator=(const CausalAdmissionCleanup&) = delete;
  ~CausalAdmissionCleanup() {
    session_.request_stop();
    evidence_.release_sink();
    session_.wait();
  }

 private:
  RunSession& session_;
  CausalAdmissionEvidence& evidence_;
};

void check_causal_admission(bool continuation) {
  const auto evidence = std::make_shared<CausalAdmissionEvidence>();
  const auto compiled = causal_admission_plan(evidence, continuation);
  ASSERT_TRUE(compiled.ok()) << compiled.json();
  const auto counters = std::make_shared<detail::RuntimePhaseCounters>();
  const auto plan = detail::RuntimeTestPlanAccess::with_phase_counters(compiled, counters);
  auto session = run_async(plan);
  const CausalAdmissionCleanup cleanup(session, *evidence);
  ASSERT_TRUE(evidence->wait_for_sink());

  // The sole partition thread has returned from U before it can hold S here. Thus a
  // restart of the other partition's P must account for S's own affected-work claim.
  {
    const std::lock_guard lock(evidence->mutex);
    EXPECT_EQ(evidence->root_calls, 1U);
    EXPECT_EQ(evidence->sink_calls, 1U);
    if (!continuation) {
      EXPECT_EQ(evidence->sink_tag.logical_ns, evidence->root_tag.logical_ns);
      EXPECT_EQ(evidence->sink_tag.microstep, evidence->root_tag.microstep + 1U);
    }
  }
  const auto snapshot = counters->snapshot();
  const auto attempts = snapshot[detail::RuntimePhaseCounters::index(
      detail::RuntimePhaseCounter::kPartitionCausalFrontierAttempts)];
  const auto accepted = snapshot[detail::RuntimePhaseCounters::index(
      detail::RuntimePhaseCounter::kPartitionCausalFrontierAccepted)];
  if (continuation) {
    const auto targets = plan.lifecycle_restart_targets();
    const auto admitted = std::find_if(targets.begin(), targets.end(), [](const auto& target) {
      return target.external_control_allowed;
    });
    ASSERT_NE(admitted, targets.end());
    EXPECT_EQ(attempts, 0U);
    EXPECT_EQ(accepted, 0U);
    const auto target = session.operator_ref(admitted->target);
    ASSERT_TRUE(target);
    const std::array allowed_targets{*target};
    constexpr std::array stages{LifecycleStage::kStart};
    auto lifecycle = session.lifecycle_control(
        {.allowed_targets = allowed_targets, .allowed_from_stages = stages});
    ASSERT_TRUE(lifecycle);
    const auto restart =
        lifecycle->request_restart(*target, {.from_stage = LifecycleStage::kStart});
    EXPECT_FALSE(restart);
    if (!restart)
      EXPECT_EQ(restart.error().code, ErrorCode::kLifecycleRunState);
  } else {
    EXPECT_EQ(attempts, 1U);
    EXPECT_EQ(accepted, 1U);
  }

  session.request_stop();
  evidence->release_sink();
  ASSERT_TRUE(session.wait_for(5s));
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kStopped);
  EXPECT_TRUE(session.diagnostics().empty());
}

// REQ: RUNTIME-116
TEST(RuntimeContinuationCausal, OrdinarySideInputChainRetainsCausalSuccessorEligibility) {
  // Key setup: Use an ordinary same-lane producer/sink chain with a separate side-input
  // producer.
  // Key assertion: The ordinary chain retains exactly one accepted causal successor and its
  // microstep.
  check_causal_admission(false);
}

// REQ: RUNTIME-116
TEST(RuntimeContinuationCausal, ContinuationInOtherPartitionKeepsAffectedSinkVisibleToRestart) {
  // Key setup: Opt the side-input producer into continuation and hold the affected sink
  // callback.
  // Key assertion: Restart observes the sink claim even though the side-input producer already
  // returned.
  check_causal_admission(true);
}

}  // namespace
}  // namespace holoscan
