/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>

#include <gtest/gtest.h>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/domain/tensor.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/lifecycle_control.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/readiness_source.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/run_session.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/core/tensor_output_loan.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include "run_session_tensor_test_support.hpp"
#include "runtime/runtime_phase_counters.hpp"
#include "runtime/runtime_test_access.hpp"

namespace holoscan {
namespace {
using namespace std::chrono_literals;
using test::run_session_tensor::unique_runtime_graph_name;
using test::run_session_tensor::wait_for_runtime_phase_count;

// Retains unpublished storage independently of callback retirement for queued-drain controls.
struct PoolRestartEvidence {
  std::mutex mutex;
  std::optional<TensorOutputLoan> loan;
  std::optional<Tensor> received;
  std::atomic<std::size_t> starts{};
  std::atomic<std::size_t> computes{};

  void release_loan() {
    std::optional<TensorOutputLoan> released;
    {
      const std::lock_guard lock(mutex);
      if (loan)
        released.emplace(std::move(*loan));
      loan.reset();
    }
    released.reset();
  }
};

// Both routes finish their only seeded work item without permanent source EOS. The pool route
// leaves a producer loan alive; the pass-through route publishes an independently owned Tensor.
class PoolRestartSource final : public Operator<> {
 public:
  PoolRestartSource(std::shared_ptr<PoolRestartEvidence> evidence, TensorOutputStorage storage,
                    Tensor payload = {})
      : evidence_(std::move(evidence)), storage_(storage), payload_(std::move(payload)) {}

  Output<Tensor> out;

  void setup(OperatorSpec& spec) override {
    spec.notification_source(ready_, "ready").capacity(1U);
    spec.output(out, "out")
        .max_emits_per_compute(1U)
        .produces_tensor(TensorOutputSpec{
            .representation = {.memory_kind = MemoryKind::kHost,
                               .dtype = DLDataType{kDLUInt, 64U, 1U},
                               .rank = 0U},
            .bounds = tensor_bounds(8U),
            .storage = storage_,
        });
    spec.lifecycle()
        .stage(LifecycleStage::kStart, &PoolRestartSource::start_stage)
        .stage(LifecycleStage::kStop, &PoolRestartSource::stop_stage);
  }

  Contract contract() const override {
    Contract result;
    result.trigger(OnNotified{ready_}).allow_continuation().seed_on_run_start();
    return result;
  }

  LifecycleStatus start_stage(LifecycleContext&) noexcept {
    evidence_->starts.fetch_add(1U, std::memory_order_relaxed);
    return LifecycleStatus::kOk;
  }

  LifecycleStatus stop_stage(LifecycleContext&) noexcept { return LifecycleStatus::kOk; }

  expected<void, Error> compute(ExecutionContext& context) override {
    if (evidence_->computes.fetch_add(1U, std::memory_order_relaxed) != 0U)
      return make_unexpected(Error{ErrorCode::kFailure, "unexpected extra seeded work"});
    if (storage_ == TensorOutputStorage::kRuntimePool) {
      auto loan = out.allocate_tensor(
          TensorLoanRequest{.shape = TensorShapeView{}, .dtype = DLDataType{kDLUInt, 64U, 1U}});
      if (!loan)
        return make_unexpected(loan.error());
      const std::lock_guard lock(evidence_->mutex);
      evidence_->loan.emplace(std::move(*loan));
    } else {
      auto emitted = out.emit(payload_);
      if (!emitted)
        return emitted;
    }
    return context.complete_work_item();
  }

 private:
  std::shared_ptr<PoolRestartEvidence> evidence_;
  TensorOutputStorage storage_;
  Tensor payload_;
  NotificationSource ready_;
};

class PoolRestartSink final : public Operator<> {
 public:
  explicit PoolRestartSink(std::shared_ptr<PoolRestartEvidence> evidence)
      : evidence_(std::move(evidence)) {}

  Input<Tensor> in;

  void setup(OperatorSpec& spec) override {
    spec.input(in, "in").queue_depth(1U).expects_tensor(
        TensorInputSpec{.representation = {
                            .memory_kind = MemoryKind::kHost,
                            .dtype = DLDataType{kDLUInt, 64U, 1U},
                            .rank = 0U,
                        }});
  }

  Contract contract() const override {
    Contract result;
    result.trigger(OnEach{in});
    return result;
  }

  expected<void, Error> compute(ExecutionContext&) override {
    auto sample = in.receive();
    if (!sample)
      return make_unexpected(sample.error());
    const std::lock_guard lock(evidence_->mutex);
    evidence_->received = sample->data;
    return {};
  }

 private:
  std::shared_ptr<PoolRestartEvidence> evidence_;
};

ExecutionPlan compile_pool_restart_graph(Graph& graph) {
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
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
  return compile(graph, options);
}

class PoolRestartCleanup final {
 public:
  PoolRestartCleanup(RunSession& session, PoolRestartEvidence& evidence)
      : session_(session), evidence_(evidence) {}
  PoolRestartCleanup(const PoolRestartCleanup&) = delete;
  PoolRestartCleanup& operator=(const PoolRestartCleanup&) = delete;
  ~PoolRestartCleanup() {
    evidence_.release_loan();
    session_.request_stop();
    session_.wait();
  }

 private:
  RunSession& session_;
  PoolRestartEvidence& evidence_;
};

// REQ: RUNTIME-116
TEST(RuntimeContinuationPoolRestart, RetainedUnpublishedPoolLoanRejectsQueuedAdmission) {
  // Key setup: Retain an unsubmitted pool loan after the seeded callback has retired its work
  // claim.
  // Key assertion: Unsupported drain is rejected without assuming callback retirement released
  // the loan.
  auto evidence = std::make_shared<PoolRestartEvidence>();
  Graph graph{unique_runtime_graph_name("queued-restart-retained-loan")};
  const auto source =
      graph.op<PoolRestartSource>("source", evidence, TensorOutputStorage::kRuntimePool);
  const auto sink = graph.op<PoolRestartSink>("sink", evidence);
  graph.add_flow(source->out, sink->in, ConnectionOptions{.queue_depth = 1U});
  graph.partition("source").add(source);
  graph.partition("sink").add(sink);
  graph.lifecycle().allow_external_restart(source);
  const auto compiled = compile_pool_restart_graph(graph);
  ASSERT_TRUE(compiled.ok()) << compiled.json();
  ASSERT_EQ(compiled.tensor_allocations().size(), 1U);
  auto counters = std::make_shared<detail::RuntimePhaseCounters>();
  const auto plan = detail::RuntimeTestPlanAccess::with_phase_counters(compiled, counters);
  auto session = run_async(plan);
  const PoolRestartCleanup cleanup(session, *evidence);
  ASSERT_TRUE(wait_for_runtime_phase_count(
      counters, detail::RuntimePhaseCounter::kActivationsCompleted, 1U));
  {
    const std::lock_guard lock(evidence->mutex);
    ASSERT_TRUE(evidence->loan.has_value());
    EXPECT_FALSE(evidence->received.has_value());
  }
  const auto target_records = plan.lifecycle_restart_targets();
  const auto target_record =
      std::find_if(target_records.begin(), target_records.end(), [](const auto& row) {
        return row.external_control_allowed;
      });
  ASSERT_NE(target_record, target_records.end());
  const auto target = session.operator_ref(target_record->target);
  ASSERT_TRUE(target);
  const std::array targets{*target};
  constexpr std::array stages{LifecycleStage::kStart};
  auto control =
      session.lifecycle_control({.allowed_targets = targets, .allowed_from_stages = stages});
  ASSERT_TRUE(control);
  const auto rejected = control->request_restart_with_admission(
      *target,
      {.restart = {.from_stage = LifecycleStage::kStart},
       .admission = LifecycleRestartAdmission::kDrainThenRestart,
       .drain_timeout = 5s});
  ASSERT_FALSE(rejected);
  EXPECT_EQ(rejected.error().code, ErrorCode::kNotSupported);
  EXPECT_EQ(evidence->starts.load(), 1U);
  EXPECT_EQ(evidence->computes.load(), 1U);
  // This is a cold supported-route boundary, not a transient busy result or a waiting receipt.
  evidence->release_loan();
  const auto still_unsupported = control->request_restart_with_admission(
      *target,
      {.restart = {.from_stage = LifecycleStage::kStart},
       .admission = LifecycleRestartAdmission::kDrainThenRestart,
       .drain_timeout = 5s});
  ASSERT_FALSE(still_unsupported);
  EXPECT_EQ(still_unsupported.error().code, ErrorCode::kNotSupported);
  session.request_stop();
  ASSERT_TRUE(session.wait_for(5s));
  session.wait();
  EXPECT_TRUE(session.diagnostics().empty());
}

// REQ: RUNTIME-116
TEST(RuntimeContinuationPoolRestart, UnrelatedPoolLoanAllowsQueuedOwningHostPassThrough) {
  // Key setup: Keep a pool loan outside the target closure while the target uses an owning host
  // Tensor.
  // Key assertion: The unrelated pool cannot reject a provable target drain or disturb retained
  // host ownership.
  struct OwnedScalar {
    std::uint64_t value{47U};
    DLManagedTensor tensor{};
  };
  auto owned = std::make_unique<OwnedScalar>();
  owned->tensor.dl_tensor = DLTensor{.data = &owned->value,
                                     .device = {kDLCPU, 0},
                                     .ndim = 0,
                                     .dtype = {kDLUInt, 64U, 1U},
                                     .shape = nullptr,
                                     .strides = nullptr,
                                     .byte_offset = 0U};
  owned->tensor.manager_ctx = owned.get();
  owned->tensor.deleter = [](DLManagedTensor* tensor) {
    const std::unique_ptr<OwnedScalar> owner(static_cast<OwnedScalar*>(tensor->manager_ctx));
  };
  auto tensor = make_tensor_from_dlpack(&owned->tensor);
  ASSERT_TRUE(tensor);
  static_cast<void>(owned.release());
  auto target_evidence = std::make_shared<PoolRestartEvidence>();
  auto unrelated_evidence = std::make_shared<PoolRestartEvidence>();
  Graph graph{unique_runtime_graph_name("queued-restart-unrelated-pool")};
  const auto target_source = graph.op<PoolRestartSource>(
      "target", target_evidence, TensorOutputStorage::kPassThrough, *tensor);
  const auto target_sink = graph.op<PoolRestartSink>("target_sink", target_evidence);
  const auto unrelated_source = graph.op<PoolRestartSource>(
      "unrelated", unrelated_evidence, TensorOutputStorage::kRuntimePool);
  const auto unrelated_sink = graph.op<PoolRestartSink>("unrelated_sink", unrelated_evidence);
  graph.add_flow(target_source->out, target_sink->in, ConnectionOptions{.queue_depth = 1U});
  graph.add_flow(unrelated_source->out, unrelated_sink->in, ConnectionOptions{.queue_depth = 1U});
  graph.partition("target").add(target_source);
  graph.partition("target_sink").add(target_sink);
  graph.partition("unrelated").add(unrelated_source);
  graph.partition("unrelated_sink").add(unrelated_sink);
  graph.lifecycle().allow_external_restart(target_source);
  const auto compiled = compile_pool_restart_graph(graph);
  ASSERT_TRUE(compiled.ok()) << compiled.json();
  ASSERT_EQ(compiled.tensor_allocations().size(), 1U);
  auto counters = std::make_shared<detail::RuntimePhaseCounters>();
  const auto plan = detail::RuntimeTestPlanAccess::with_phase_counters(compiled, counters);
  auto session = run_async(plan);
  const PoolRestartCleanup cleanup(session, *unrelated_evidence);
  ASSERT_TRUE(wait_for_runtime_phase_count(
      counters, detail::RuntimePhaseCounter::kActivationsCompleted, 3U));
  {
    const std::lock_guard lock(unrelated_evidence->mutex);
    ASSERT_TRUE(unrelated_evidence->loan.has_value());
  }
  {
    const std::lock_guard lock(target_evidence->mutex);
    ASSERT_TRUE(target_evidence->received.has_value());
  }
  const auto target_records = plan.lifecycle_restart_targets();
  const auto target_record =
      std::find_if(target_records.begin(), target_records.end(), [](const auto& row) {
        return row.external_control_allowed;
      });
  ASSERT_NE(target_record, target_records.end());
  const auto target = session.operator_ref(target_record->target);
  ASSERT_TRUE(target);
  const std::array targets{*target};
  constexpr std::array stages{LifecycleStage::kStart};
  auto control =
      session.lifecycle_control({.allowed_targets = targets, .allowed_from_stages = stages});
  ASSERT_TRUE(control);
  const auto accepted = control->request_restart_with_admission(
      *target,
      {.restart = {.from_stage = LifecycleStage::kStart},
       .admission = LifecycleRestartAdmission::kDrainThenRestart,
       .drain_timeout = 5s});
  ASSERT_TRUE(accepted);
  const auto terminal = control->await(*accepted, 5s);
  ASSERT_TRUE(terminal);
  ASSERT_EQ(terminal->state, LifecycleTransactionState::kPublished);
  EXPECT_EQ(target_evidence->starts.load(), 2U);
  EXPECT_EQ(target_evidence->computes.load(), 1U);
  EXPECT_EQ(unrelated_evidence->starts.load(), 1U);
  {
    const std::lock_guard lock(unrelated_evidence->mutex);
    EXPECT_TRUE(unrelated_evidence->loan.has_value());
  }
  // A retained consumer handle is independently valid after the Channel prefix has drained.
  {
    const std::lock_guard lock(target_evidence->mutex);
    if (!target_evidence->received.has_value()) {
      FAIL() << "Expected the retained target Tensor after the accepted prefix drained";
    }
    ASSERT_TRUE(target_evidence->received->synchronize_for_host());
    const auto* value = target_evidence->received->data_as<std::uint64_t>();
    ASSERT_NE(value, nullptr);
    EXPECT_EQ(*value, 47U);
  }
  unrelated_evidence->release_loan();
  session.request_stop();
  ASSERT_TRUE(session.wait_for(5s));
  session.wait();
  EXPECT_TRUE(session.diagnostics().empty());
}

}  // namespace
}  // namespace holoscan
