// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <chrono>
#include <cstddef>
#include <memory>
#include <string>
#include <utility>

#include <gtest/gtest.h>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/condition.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include "compiler/execution_plan_state.hpp"
#include "runtime/graph_exec.hpp"
#include "runtime/runtime_readiness_registry.hpp"

namespace holoscan::detail {
namespace {
using namespace std::chrono_literals;

struct NativeState {};
struct NativeOwners {
  std::array<std::weak_ptr<NativeState>, 3U> latest;
};

// Direct member ownership deliberately has no ResourceSlot or native readiness attachment.
class DirectOwnerOperator final : public Operator<> {
 public:
  DirectOwnerOperator(std::size_t index, std::shared_ptr<NativeOwners> owners)
      : native_(std::make_shared<NativeState>()) {
    owners->latest[index] = native_;
  }
  bool ready() const noexcept { return false; }
  Contract contract() const override {
    return Contract{}.trigger(
        OnCondition{condition("ready",
                              &DirectOwnerOperator::ready,
                              ConditionOptions{.poll_period = 1ms, .invocation_budget = 1ms}),
                    ConditionFiring::kLevelTriggered});
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }

 private:
  std::shared_ptr<NativeState> native_;
};

class CUDAOwnershipRetention : public testing::Test {
 protected:
  void SetUp() override {
    Graph composition{"direct-native-owners"};
    composition.set_default_clock(composition.add_clock<RealtimeClock>("clock"));
    static_cast<void>(composition.op<DirectOwnerOperator>("source", 0U, owners));
    static_cast<void>(composition.op<DirectOwnerOperator>("middle", 1U, owners));
    static_cast<void>(composition.op<DirectOwnerOperator>("sink", 2U, owners));
    composition.partition("pipeline").include_all();
    auto plan = compile(composition);
    ASSERT_TRUE(plan.ok()) << plan.json();
    auto reconstructed = GraphExec::reconstruct(ExecutionPlanAccess::retain(plan), 17U);
    ASSERT_TRUE(reconstructed) << reconstructed.error().message;
    graph = std::move(*reconstructed);
    ASSERT_EQ(graph->operators().size(), 3U);
    state = std::make_unique<ExecutionPlanState>(graph->plan());
  }
  void select_gpu_partition() {
    // Exercise registry ownership policy with reconstructed host Operators. CUDA observation
    // and execution are covered separately by device tests; this fixture submits no CUDA work.
    state->cuda_graph_execution_regions.push_back(CUDAGraphExecutionRegionPlanRecord{
        .partition = graph->operators().front().partition,
        .process_group = graph->process_group(),
        .gpu_resident = true,
    });
  }
  void bind_registry() {
    auto created = RuntimeReadinessRegistry::create(
        *state, graph->process_group(), graph->operators(), nullptr);
    ASSERT_TRUE(created) << created.error().message;
    registry = std::move(*created);
  }
  void fail_shutdown(VertexId owner, LifecycleStage stage) {
    DiagnosticCapture cause;
    cause.append(ErrorCode::kNotReady, "native DMA completion unproven");
    registry->latch_lifecycle_failure(
        owner, stage, LifecycleTransitionPhase::kShutdownTeardown, cause);
  }
  std::shared_ptr<NativeOwners> owners = std::make_shared<NativeOwners>();
  std::unique_ptr<GraphExec> graph;
  std::unique_ptr<ExecutionPlanState> state;
  std::shared_ptr<RuntimeReadinessRegistry> registry;
};

// REQ: RUNTIME-110
TEST_F(CUDAOwnershipRetention, EveryGPUResidentMemberRetainsFailedStopAndRelease) {
  select_gpu_partition();
  for (const auto stage : {LifecycleStage::kStop, LifecycleStage::kRelease}) {
    for (const auto& member : graph->operators()) {
      bind_registry();
      ASSERT_TRUE(registry);
      EXPECT_FALSE(registry->unsafe());
      for (const auto& sibling : graph->operators()) {
        DiagnosticCapture startup;
        ASSERT_TRUE(registry->leave_callback(sibling.vertex,
                                             LifecycleStage::kStart,
                                             LifecycleTransitionPhase::kStartupForward,
                                             true,
                                             true,
                                             startup));
      }
      fail_shutdown(member.vertex, stage);
      EXPECT_TRUE(registry->unsafe(member.vertex));
      for (const auto& sibling : graph->operators()) {
        EXPECT_TRUE(registry->unsafe(sibling.vertex));
      }
      const auto failed = registry->safety_failure();
      ASSERT_TRUE(failed);
      EXPECT_EQ(failed->owner, member.vertex);
      EXPECT_EQ(failed->stage, stage);
      EXPECT_EQ(failed->phase, LifecycleTransitionPhase::kShutdownTeardown);
      // Suppressed sibling cleanup must preserve the original native failure and its owner.
      registry->finalize_terminal_cleanup();
      ASSERT_TRUE(registry->safety_failure());
      EXPECT_EQ(registry->safety_failure()->owner, member.vertex);
      EXPECT_EQ(registry->safety_failure()->stage, stage);
      // Later terminal bookkeeping cannot clear an unproven native teardown.
      registry->mark_lifecycle_shutdown_complete();
      registry->finalize_terminal_cleanup();
      EXPECT_TRUE(registry->unsafe(member.vertex));
    }
  }
}

// REQ: RUNTIME-110
TEST_F(CUDAOwnershipRetention, CUDAConditionWithoutResourceSlotRetainsNativeFailure) {
  ASSERT_FALSE(state->readiness.empty());
  auto& source = state->readiness.front();
  ASSERT_TRUE(source.condition);
  source.condition->cuda_kernel = true;
  // Use the existing synthetic activation seam to isolate safety registration from CUDA binding.
  state->executable_factories.test_direct_activation_count = 1U;
  bind_registry();
  ASSERT_TRUE(registry);
  fail_shutdown(source.owner, LifecycleStage::kStop);
  EXPECT_TRUE(registry->unsafe(source.owner));
  ASSERT_TRUE(registry->safety_failure());
  EXPECT_EQ(registry->safety_failure()->owner, source.owner);
}

// REQ: OPERATOR-095
TEST_F(CUDAOwnershipRetention, UnusedCUDADeclarationDoesNotChangeOrdinaryOwnerPolicy) {
  ASSERT_FALSE(state->readiness.empty());
  auto& source = state->readiness.front();
  ASSERT_TRUE(source.condition);
  source.condition->cuda_kernel = true;
  source.referenced = false;
  source.materialized = false;
  state->executable_factories.test_direct_activation_count = 1U;
  bind_registry();
  ASSERT_TRUE(registry);
  fail_shutdown(source.owner, LifecycleStage::kStop);
  EXPECT_FALSE(registry->unsafe());
}

// REQ: RUNTIME-110
TEST_F(CUDAOwnershipRetention, NativeTeardownFailureDoesNotPoisonAnIndependentRun) {
  select_gpu_partition();
  bind_registry();
  ASSERT_TRUE(registry);
  auto independent =
      GraphExec::reconstruct(std::make_shared<const ExecutionPlanState>(graph->plan()), 18U);
  ASSERT_TRUE(independent);
  auto other_registry = RuntimeReadinessRegistry::create(
      *state, (*independent)->process_group(), (*independent)->operators(), nullptr);
  ASSERT_TRUE(other_registry);
  const auto native = owners->latest;
  fail_shutdown(graph->operators().back().vertex, LifecycleStage::kStop);
  ASSERT_TRUE(registry->unsafe());
  EXPECT_FALSE((*other_registry)->unsafe());
  (*other_registry)->mark_lifecycle_shutdown_complete();
  (*other_registry)->finalize_terminal_cleanup();
  EXPECT_FALSE((*other_registry)->unsafe());
  other_registry->reset();
  independent->reset();
  for (const auto& owner : native) {
    EXPECT_TRUE(owner.expired());
  }
}

// REQ: RUNTIME-110
TEST_F(CUDAOwnershipRetention, ProvenShutdownReleasesDirectOwners) {
  select_gpu_partition();
  bind_registry();
  ASSERT_TRUE(registry);
  registry->mark_lifecycle_shutdown_complete();
  registry->finalize_terminal_cleanup();
  ASSERT_FALSE(registry->unsafe());
  const auto native = owners->latest;
  registry.reset();
  graph.reset();
  for (const auto& owner : native) {
    EXPECT_TRUE(owner.expired());
  }
}
}  // namespace
}  // namespace holoscan::detail
