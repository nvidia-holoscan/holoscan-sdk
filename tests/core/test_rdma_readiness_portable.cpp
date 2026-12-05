/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <chrono>
#include <memory>
#include <utility>

#include <gtest/gtest.h>
#include <holoscan/core/compile.hpp>
#include <holoscan/core/diagnostic.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/essential/rdma_readiness.hpp>
#include <holoscan/time/realtime_clock.hpp>

namespace holoscan {
namespace {
using namespace std::chrono_literals;

struct PortableRDMAState {
  bool inactive{};
  bool wrong_stage{};
  bool ignore_failure{};
  unsigned attempts{};
  unsigned starts{};
  unsigned computes{};
  LifecycleStatus binding_status{LifecycleStatus::kOk};
};

class PortableRDMAConsumer final : public Operator<> {
 public:
  explicit PortableRDMAConsumer(std::shared_ptr<PortableRDMAState> state)
      : state_(std::move(state)) {}

  void setup(OperatorSpec& spec) override {
    spec.doorbell_source(ready_, "ready").capacity(2);
    binding_.declare(spec, ready_);
    spec.lifecycle().stage(LifecycleStage::kArm, &PortableRDMAConsumer::bind);
    if (state_->wrong_stage)
      spec.lifecycle().stage(LifecycleStage::kConfigure, &PortableRDMAConsumer::bind);
  }

  Contract contract() const override {
    return state_->inactive ? Contract{}.trigger(OnClock{1ms})
                            : Contract{}.trigger(OnDoorbell{ready_});
  }

  void start() override { ++state_->starts; }

  expected<void, Error> compute(ExecutionContext& context) override {
    ++state_->computes;
    context.request_completion();
    return {};
  }

 private:
  LifecycleStatus bind(LifecycleContext& context) noexcept {
    ++state_->attempts;
    state_->binding_status =
        binding_.bind(context, essential::borrow_rdma_completion(nullptr, nullptr));
    return state_->ignore_failure ? LifecycleStatus::kOk : state_->binding_status;
  }

  std::shared_ptr<PortableRDMAState> state_;
  DoorbellSource ready_;
  essential::RDMACompletionBinding binding_{{.acknowledgement_batch_size = 2U}};
};

ExecutionPlan portable_rdma_plan(const std::shared_ptr<PortableRDMAState>& state) {
  Graph graph{"portable-rdma"};
  graph.op<PortableRDMAConsumer>("consumer", state);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  return compile(graph);
}

void join_portable_rdma(RunSession& session, RunTermination termination) {
  const bool finished = session.wait_for(5s);
  if (!finished)
    session.request_stop();
  session.wait();
  EXPECT_TRUE(finished);
  EXPECT_EQ(session.termination(), termination);
}

// REQ: OPERATOR-090
TEST(RDMAReadinessPortable, AcknowledgmentBatchMustBePositive) {
  EXPECT_THROW(essential::RDMACompletionBinding({}), RuntimeError);
}

// REQ: OPERATOR-090
TEST(RDMAReadinessPortable, BackendFailurePoisonsArmEvenWhenCallbackIgnoresIt) {
  for (const bool ignore_failure : {false, true}) {
    SCOPED_TRACE(ignore_failure);
    auto state = std::make_shared<PortableRDMAState>();
    state->ignore_failure = ignore_failure;
    const auto plan = portable_rdma_plan(state);
    ASSERT_TRUE(plan.ok()) << plan.json();
    ASSERT_EQ(plan.readiness().size(), 1U);
    const auto source = plan.readiness().front();
    auto session = run_async(plan);
    join_portable_rdma(session, RunTermination::kFailed);
    EXPECT_EQ(state->attempts, 1U);
    EXPECT_EQ(state->binding_status, LifecycleStatus::kFatalFailure);
    EXPECT_EQ(state->starts, 0U);
    EXPECT_EQ(state->computes, 0U);
    ASSERT_EQ(session.diagnostics().size(), 1U);
    const auto& diagnostic = session.diagnostics().front();
    EXPECT_EQ(diagnostic.source.vertex, source.owner);
    EXPECT_EQ(diagnostic.service, source.name);
    if (!diagnostic.detail.has_value()) {
      ADD_FAILURE() << "Missing RDMA backend failure detail";
      return;
    }
    EXPECT_EQ(diagnostic.detail->operator_path, "consumer");
    EXPECT_EQ(diagnostic.detail->operation, DiagnosticOperation::kLifecycle);
    EXPECT_EQ(diagnostic.detail->phase, LifecycleTransitionPhase::kStartupForward);
    EXPECT_EQ(diagnostic.detail->stage, LifecycleStage::kArm);
#if HOLOSCAN_TEST_RDMA_WITH_IBVERBS
    EXPECT_EQ(diagnostic.detail->error.code, ErrorCode::kInvalidArgument);
    EXPECT_EQ(diagnostic.detail->error.message, "RDMA_CHANNEL_CQ_MISMATCH");
#else
    EXPECT_EQ(diagnostic.detail->error.code, ErrorCode::kNotSupported);
    EXPECT_EQ(diagnostic.detail->error.message, "RDMA_BACKEND_NOT_BUILT");
#endif
    EXPECT_TRUE(diagnostic.detail->causes.empty());
  }
}

// REQ: OPERATOR-089
// REQ: OPERATOR-090
TEST(RDMAReadinessPortable, InactiveArmSkipsBackendAndCompletes) {
  auto state = std::make_shared<PortableRDMAState>();
  state->inactive = true;
  const auto plan = portable_rdma_plan(state);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  join_portable_rdma(session, RunTermination::kRequestedCompleted);
  EXPECT_EQ(state->attempts, 1U);
  EXPECT_EQ(state->binding_status, LifecycleStatus::kOk);
  EXPECT_EQ(state->starts, 1U);
  EXPECT_EQ(state->computes, 1U);
  EXPECT_TRUE(session.diagnostics().empty());
}

// REQ: OPERATOR-089
// REQ: OPERATOR-090
TEST(RDMAReadinessPortable, WrongStagePoisonsActiveAndInactiveOwnersEvenWhenIgnored) {
  for (const bool inactive : {false, true}) {
    SCOPED_TRACE(inactive);
    auto state = std::make_shared<PortableRDMAState>();
    state->inactive = inactive;
    state->wrong_stage = true;
    state->ignore_failure = true;
    const auto plan = portable_rdma_plan(state);
    ASSERT_TRUE(plan.ok()) << plan.json();
    auto session = run_async(plan);
    join_portable_rdma(session, RunTermination::kFailed);
    EXPECT_EQ(state->attempts, 1U);
    EXPECT_EQ(state->binding_status, LifecycleStatus::kFatalFailure);
    EXPECT_EQ(state->starts, 0U);
    EXPECT_EQ(state->computes, 0U);
    ASSERT_EQ(session.diagnostics().size(), 1U);
    const auto& diagnostic = session.diagnostics().front();
    if (!diagnostic.detail.has_value()) {
      ADD_FAILURE() << "Missing RDMA lifecycle rejection detail";
      return;
    }
    EXPECT_EQ(diagnostic.detail->operator_path, "consumer");
    EXPECT_EQ(diagnostic.detail->operation, DiagnosticOperation::kLifecycle);
    EXPECT_EQ(diagnostic.detail->phase, LifecycleTransitionPhase::kStartupForward);
    EXPECT_EQ(diagnostic.detail->stage, LifecycleStage::kConfigure);
    EXPECT_EQ(diagnostic.detail->error.code, ErrorCode::kLifecycleInvalidCallingContext);
    EXPECT_EQ(diagnostic.detail->error.message, "READINESS_BINDING_CONTEXT_INVALID");
    EXPECT_TRUE(diagnostic.detail->causes.empty());
  }
}
}  // namespace
}  // namespace holoscan
