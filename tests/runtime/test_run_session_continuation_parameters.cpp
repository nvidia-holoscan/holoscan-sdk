/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>

#include <gtest/gtest.h>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/lifecycle_control.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/parameter_control.hpp>
#include <holoscan/core/parameter_schema.hpp>
#include <holoscan/core/readiness_source.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/run_session.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include "parameter_update_test_support.hpp"

namespace holoscan {
namespace {

using namespace std::chrono_literals;
using test::parameter_update::full_local_parameter_policy;
using test::parameter_update::parameter_field;

struct ContinuationParameterProbeParams {
  std::int32_t runtime_value{7};
  std::int32_t lifecycle_value{8};
};

HOLOSCAN_PARAM_SCHEMA(
    ContinuationParameterProbeParams,
    param_schema("holoscan.test.ContinuationParameterProbeParams", 1),
    field<&ContinuationParameterProbeParams::runtime_value>("runtime_value").runtime_mutable(),
    field<&ContinuationParameterProbeParams::lifecycle_value>("lifecycle_value")
        .lifecycle_mutable(LifecycleStage::kStart));

// Holds one accepted drain while callbacks record which parameter generation they observed.
struct ContinuationParameterEvidence {
  struct StartObservation {
    LifecycleTransitionPhase phase{};
    ParamGeneration generation{};
    std::int32_t runtime_value{};
    std::int32_t lifecycle_value{};
  };

  std::mutex mutex;
  std::condition_variable condition;
  bool initial_inputs_posted{};
  bool capacity_blocked{};
  bool sink_held{};
  bool first_output_released{};
  bool second_output_held{};
  bool sink_released{};
  std::optional<NotificationSender> sender;
  std::array<StartObservation, 4> starts{};
  std::size_t start_count{};
  std::array<std::size_t, 3> admitted_start_counts{};
  std::size_t admitted_count{};
  std::array<std::uint32_t, 5> received{};
  std::size_t received_count{};

  bool wait_for_parked_prefix() {
    std::unique_lock lock(mutex);
    return condition.wait_for(lock, 5s, [&] { return initial_inputs_posted && sink_held; });
  }

  bool wait_for_all_outputs() {
    std::unique_lock lock(mutex);
    return condition.wait_for(lock, 5s, [&] { return received_count == received.size(); });
  }

  bool advance_to_second_output() {
    std::unique_lock lock(mutex);
    first_output_released = true;
    condition.notify_all();
    return condition.wait_for(lock, 5s, [&] { return second_output_held; });
  }

  void release_sink() {
    const std::lock_guard lock(mutex);
    sink_released = true;
    condition.notify_all();
  }
};

class ParameterWorkRequests final : public Operator<> {
 public:
  explicit ParameterWorkRequests(std::shared_ptr<ContinuationParameterEvidence> evidence)
      : evidence_(std::move(evidence)) {}
  Output<std::uint32_t> out;

  void setup(OperatorSpec& spec) override {
    spec.notification_source(ready_, "ready").capacity(2U).sender_reference_capacity(2U);
    spec.output(out, "out").max_emits_per_compute(2U);
    spec.lifecycle().stage(LifecycleStage::kArm, &ParameterWorkRequests::arm);
  }
  Contract contract() const override {
    Contract result;
    result.trigger(OnNotified{ready_}).allow_continuation().seed_on_run_start();
    return result;
  }
  LifecycleStatus arm(LifecycleContext& context) noexcept {
    auto sender = context.notification_sender(ready_);
    if (!sender)
      return LifecycleStatus::kFatalFailure;
    const std::lock_guard lock(evidence_->mutex);
    evidence_->sender = std::move(*sender);
    return LifecycleStatus::kOk;
  }
  expected<void, Error> compute(ExecutionContext& context) override {
    const auto reason = context.activation_reason();
    if (!reason)
      return make_unexpected(reason.error());
    if (*reason == WorkActivationReason::kRunStartSeed) {
      auto first = out.emit(std::uint32_t{3U});
      if (!first)
        return first;
      auto second = out.emit(std::uint32_t{1U});
      if (!second)
        return second;
      const std::lock_guard lock(evidence_->mutex);
      evidence_->initial_inputs_posted = true;
      evidence_->condition.notify_all();
      return context.complete_work_item();
    }
    if (!later_sent_) {
      later_sent_ = true;
      auto emitted = out.emit(std::uint32_t{1U});
      if (!emitted)
        return emitted;
      return context.complete_work_item();
    }
    return context.request_source_end_of_stream();
  }

 private:
  std::shared_ptr<ContinuationParameterEvidence> evidence_;
  NotificationSource ready_;
  bool later_sent_{};
};

class ParameterContinuationWorker final : public Operator<ContinuationParameterProbeParams> {
 public:
  explicit ParameterContinuationWorker(std::shared_ptr<ContinuationParameterEvidence> evidence)
      : evidence_(std::move(evidence)) {}
  Input<std::uint32_t> in;
  Output<std::uint32_t> out;

  void setup(OperatorSpec& spec) override {
    spec.input(in, "in").queue_depth(2U);
    spec.output(out, "out").max_emits_per_compute(2U);
    spec.lifecycle()
        .stage(LifecycleStage::kStart, &ParameterContinuationWorker::start_stage)
        .stage(LifecycleStage::kStop, &ParameterContinuationWorker::stop_stage);
  }
  Contract contract() const override {
    Contract result;
    result.trigger(OnEach{in}).allow_continuation();
    return result;
  }
  LifecycleStatus start_stage(LifecycleContext& context) noexcept {
    const auto& params = context.params<ContinuationParameterProbeParams>();
    const std::lock_guard lock(evidence_->mutex);
    if (evidence_->start_count == evidence_->starts.size())
      return LifecycleStatus::kFatalFailure;
    evidence_->starts[evidence_->start_count++] = {
        .phase = context.transition_phase(),
        .generation = context.params_generation(),
        .runtime_value = params.runtime_value,
        .lifecycle_value = params.lifecycle_value,
    };
    return LifecycleStatus::kOk;
  }
  LifecycleStatus stop_stage(LifecycleContext&) noexcept { return LifecycleStatus::kOk; }

  expected<void, Error> compute(ExecutionContext& context) override {
    const auto reason = context.activation_reason();
    if (!reason)
      return make_unexpected(reason.error());
    if (*reason == WorkActivationReason::kInput) {
      auto sample = in.receive();
      if (!sample)
        return make_unexpected(sample.error());
      count_ = sample->data;
      index_ = 0U;
      const std::lock_guard lock(evidence_->mutex);
      if (evidence_->admitted_count == evidence_->admitted_start_counts.size())
        return make_unexpected(Error{ErrorCode::kFailure, "unexpected extra work item"});
      job_ = static_cast<std::uint32_t>(evidence_->admitted_count);
      evidence_->admitted_start_counts[evidence_->admitted_count++] = evidence_->start_count;
    }
    for (std::size_t attempt = 0U; attempt < 2U; ++attempt) {
      const auto emitted = out.try_emit(job_ * 100U + index_);
      if (!emitted)
        return make_unexpected(emitted.error());
      if (emitted->blocked()) {
        if (!emitted->wait_token())
          return make_unexpected(Error{ErrorCode::kFailure, "missing capacity wait token"});
        auto waiting = context.request_continuation_when_writable(*emitted->wait_token());
        if (waiting) {
          const std::lock_guard lock(evidence_->mutex);
          evidence_->capacity_blocked = true;
          evidence_->condition.notify_all();
        }
        return waiting;
      }
      if (!emitted->accepted())
        return make_unexpected(Error{ErrorCode::kFailure, "unexpected publication disposition"});
      if (++index_ == count_)
        return context.complete_work_item();
    }
    return context.request_continuation();
  }

 private:
  std::shared_ptr<ContinuationParameterEvidence> evidence_;
  std::uint32_t count_{};
  std::uint32_t index_{};
  std::uint32_t job_{};
};

class ParameterWorkSink final : public Operator<> {
 public:
  explicit ParameterWorkSink(std::shared_ptr<ContinuationParameterEvidence> evidence)
      : evidence_(std::move(evidence)) {}
  Input<std::uint32_t> in;

  void setup(OperatorSpec& spec) override { spec.input(in, "in").queue_depth(1U); }
  Contract contract() const override {
    Contract result;
    result.trigger(OnEach{in});
    return result;
  }
  expected<void, Error> compute(ExecutionContext&) override {
    auto sample = in.receive();
    if (!sample)
      return make_unexpected(sample.error());
    std::unique_lock lock(evidence_->mutex);
    if (evidence_->received_count == evidence_->received.size())
      return make_unexpected(Error{ErrorCode::kFailure, "unexpected extra output"});
    evidence_->received[evidence_->received_count++] = sample->data;
    evidence_->condition.notify_all();
    if (evidence_->received_count == 1U) {
      if (!evidence_->condition.wait_for(lock, 5s, [&] { return evidence_->capacity_blocked; }))
        return make_unexpected(Error{ErrorCode::kFailure, "producer did not block on capacity"});
      evidence_->sink_held = true;
      evidence_->condition.notify_all();
      if (!evidence_->condition.wait_for(lock, 10s, [&] {
            return evidence_->first_output_released || evidence_->sink_released;
          }))
        return make_unexpected(Error{ErrorCode::kFailure, "driver did not advance the sink"});
    } else if (evidence_->received_count == 2U) {
      evidence_->second_output_held = true;
      evidence_->condition.notify_all();
      if (!evidence_->condition.wait_for(lock, 10s, [&] { return evidence_->sink_released; }))
        return make_unexpected(Error{ErrorCode::kFailure, "driver did not release the sink"});
    }
    return {};
  }

 private:
  std::shared_ptr<ContinuationParameterEvidence> evidence_;
};

ExecutionPlan parameter_continuation_plan(
    const std::shared_ptr<ContinuationParameterEvidence>& evidence) {
  Graph graph{"continuation-parameter-boundaries"};
  const auto source = graph.op<ParameterWorkRequests>("requests", evidence);
  const auto worker = graph.op<ParameterContinuationWorker>("worker", evidence);
  const auto sink = graph.op<ParameterWorkSink>("sink", evidence);
  graph.add_flow(source->out, worker->in, ConnectionOptions{.queue_depth = 2U});
  graph.add_flow(worker->out, sink->in, ConnectionOptions{.queue_depth = 1U});
  graph.partition("requests").add(source);
  graph.partition("worker").add(worker);
  graph.partition("sink").add(sink);
  graph.lifecycle().allow_external_restart(worker);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  CompileOptions options;
  options.profile = Profile::kStandard;
  options.parameters.runtime_updates = ParamRuntimeUpdatePolicy::kEnabledIfAdmitted;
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

// A fatal assertion must release the held sample before joining the session.
class ParameterPipelineCleanup final {
 public:
  ParameterPipelineCleanup(RunSession& session, ContinuationParameterEvidence& evidence)
      : session_(session), evidence_(evidence) {}
  ParameterPipelineCleanup(const ParameterPipelineCleanup&) = delete;
  ParameterPipelineCleanup& operator=(const ParameterPipelineCleanup&) = delete;
  ~ParameterPipelineCleanup() {
    evidence_.release_sink();
    session_.request_stop();
    session_.wait();
  }

 private:
  RunSession& session_;
  ContinuationParameterEvidence& evidence_;
};

// REQ: RUNTIME-116
TEST(RuntimeContinuationParameters,
     RuntimeUpdatePreservesQueuedDuplicateWhileLifecycleUpdateRejectsWithoutRetry) {
  // Key setup: Hold an accepted drain prefix while submitting runtime and lifecycle parameters.
  // Key assertion: Runtime updates retain duplicate admission; lifecycle updates cannot retarget
  // it.
  auto evidence = std::make_shared<ContinuationParameterEvidence>();
  // Requests --> Worker --> Sink, with the Worker retained across continuation callbacks.
  const auto plan = parameter_continuation_plan(evidence);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto runtime_field = parameter_field(plan, "runtime_value");
  const auto lifecycle_field = parameter_field(plan, "lifecycle_value");
  auto session = run_async(plan);
  const ParameterPipelineCleanup cleanup(session, *evidence);
  ASSERT_TRUE(evidence->wait_for_parked_prefix());
  const auto target = session.operator_ref(runtime_field.owner);
  ASSERT_TRUE(target);
  const std::array targets{*target};
  constexpr std::array stages{LifecycleStage::kStart};
  auto lifecycle =
      session.lifecycle_control({.allowed_targets = targets, .allowed_from_stages = stages});
  ASSERT_TRUE(lifecycle);
  auto parameters = session.parameter_control(full_local_parameter_policy());
  ASSERT_TRUE(parameters);
  const LifecycleRestartAdmissionOptions admission{
      .restart = {.from_stage = LifecycleStage::kStart},
      .admission = LifecycleRestartAdmission::kDrainThenRestart,
      .drain_timeout = 30s,
  };
  const auto first = lifecycle->request_restart_with_admission(*target, admission);
  ASSERT_TRUE(first);
  const auto before_update = lifecycle->inspect_restart(*first);
  ASSERT_TRUE(before_update);
  ASSERT_EQ(before_update->receipt_view.state, LifecycleTransactionState::kWaitingForDrain);
  ASSERT_TRUE(before_update->effective_deadline.has_value());

  const ParamAddress runtime_address{.operator_instance = *target, .field = runtime_field.field};
  const ParamAddress lifecycle_address{.operator_instance = *target,
                                       .field = lifecycle_field.field};
  const auto updated = parameters->submit(
      ParamPatch{.target = runtime_address, .value = ParamValue::from(std::int32_t{42})},
      ParamUpdateOptions{.effective = NextCompute{}});
  ASSERT_TRUE(updated.committed);
  ASSERT_EQ(updated.status, ParamUpdateStatus::kAccepted);
  ASSERT_NE(updated.update_sequence, 0U);
  // NextCompute publishes at an actual callback boundary. Release one slot so that
  // boundary executes, then hold the second output to keep the same drain pending.
  ASSERT_TRUE(evidence->advance_to_second_output());
  const auto published = parameters->await(updated.update_sequence, 5s);
  ASSERT_TRUE(published);
  EXPECT_EQ(published->state, ParamUpdateState::kObserved);
  EXPECT_EQ(published->lifecycle_transaction_id, 0U);

  // A runtime-only generation does not change the plain restart's execution identity.
  const auto duplicate = lifecycle->request_restart_with_admission(*target, admission);
  ASSERT_TRUE(duplicate);
  EXPECT_NE(duplicate->receipt_id, first->receipt_id);
  const auto duplicate_view = lifecycle->inspect_restart(*duplicate);
  const auto original_view = lifecycle->inspect_restart(*first);
  ASSERT_TRUE(duplicate_view);
  ASSERT_TRUE(original_view);
  EXPECT_EQ(original_view->receipt_view.state, LifecycleTransactionState::kWaitingForDrain);
  EXPECT_EQ(duplicate_view->receipt_view.state, LifecycleTransactionState::kWaitingForDrain);
  EXPECT_EQ(duplicate_view->receipt_view.transaction_id,
            before_update->receipt_view.transaction_id);
  EXPECT_EQ(duplicate_view->receipt_view.fence_id, before_update->receipt_view.fence_id);
  EXPECT_EQ(duplicate_view->effective_deadline, before_update->effective_deadline);
  EXPECT_EQ(original_view->effective_deadline, before_update->effective_deadline);

  const auto rejected = parameters->submit(
      ParamPatch{.target = lifecycle_address, .value = ParamValue::from(std::int32_t{99})});
  EXPECT_FALSE(rejected.committed);
  EXPECT_EQ(rejected.status, ParamUpdateStatus::kRejected);
  EXPECT_EQ(rejected.update_sequence, 0U);
  EXPECT_EQ(rejected.target_generation, 0U);

  std::optional<NotificationSender> sender;
  {
    const std::lock_guard lock(evidence->mutex);
    ASSERT_EQ(evidence->start_count, 1U);
    ASSERT_EQ(evidence->received_count, 2U);
    sender = evidence->sender;
  }
  if (!sender.has_value()) {
    FAIL() << "Expected the running source notification sender";
  }
  ASSERT_TRUE(sender);
  ASSERT_TRUE(sender->post());  // Future upstream work must wait until the accepted prefix drains.
  evidence->release_sink();
  const auto first_terminal = lifecycle->await(*first, 5s);
  const auto duplicate_terminal = lifecycle->await(*duplicate, 5s);
  ASSERT_TRUE(first_terminal);
  ASSERT_TRUE(duplicate_terminal);
  EXPECT_EQ(first_terminal->state, LifecycleTransactionState::kPublished);
  EXPECT_EQ(duplicate_terminal->state, LifecycleTransactionState::kPublished);
  EXPECT_EQ(first_terminal->transaction_id, before_update->receipt_view.transaction_id);
  EXPECT_EQ(duplicate_terminal->transaction_id, first_terminal->transaction_id);
  ASSERT_TRUE(evidence->wait_for_all_outputs());
  ASSERT_TRUE(sender->post());  // EOS follows the future work item, not the original admission cut.
  ASSERT_TRUE(session.wait_for(5s));
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kCompleted);
  EXPECT_TRUE(session.diagnostics().empty());

  // Joining the finite run makes a silently retried lifecycle update observable as either an
  // extra Start callback, a changed published aggregate, or an unexpected work-item epoch.
  EXPECT_EQ(evidence->received, (std::array<std::uint32_t, 5>{0U, 1U, 2U, 100U, 200U}));
  EXPECT_EQ(evidence->admitted_count, 3U);
  EXPECT_EQ(evidence->admitted_start_counts, (std::array<std::size_t, 3>{1U, 1U, 2U}));
  ASSERT_EQ(evidence->start_count, 2U);
  EXPECT_EQ(evidence->starts[0].runtime_value, 7);
  EXPECT_EQ(evidence->starts[0].lifecycle_value, 8);
  EXPECT_EQ(evidence->starts[1].phase, LifecycleTransitionPhase::kRestartForward);
  EXPECT_EQ(evidence->starts[1].generation, updated.target_generation);
  EXPECT_EQ(evidence->starts[1].runtime_value, 42);
  EXPECT_EQ(evidence->starts[1].lifecycle_value, 8);
  for (const auto view : {ParamReadView::kPublished, ParamReadView::kLatestAccepted}) {
    const auto runtime_value = parameters->read(runtime_address, view);
    const auto lifecycle_value = parameters->read(lifecycle_address, view);
    ASSERT_TRUE(runtime_value);
    ASSERT_TRUE(lifecycle_value);
    EXPECT_EQ(runtime_value->generation, updated.target_generation);
    EXPECT_EQ(lifecycle_value->generation, updated.target_generation);
    const auto runtime_scalar = runtime_value->value.as<std::int32_t>();
    const auto lifecycle_scalar = lifecycle_value->value.as<std::int32_t>();
    ASSERT_TRUE(runtime_scalar);
    ASSERT_TRUE(lifecycle_scalar);
    EXPECT_EQ(*runtime_scalar, 42);
    EXPECT_EQ(*lifecycle_scalar, 8);
  }
  const auto pending = parameters->read(lifecycle_address, ParamReadView::kPending);
  ASSERT_FALSE(pending);
  EXPECT_EQ(pending.error().code, ErrorCode::kNotReady);
}

}  // namespace
}  // namespace holoscan
