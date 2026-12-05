/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <memory>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <holoscan/core/managed_shutdown_signals.hpp>

#include "runtime/runtime_gpu_resident_status.hpp"
#include "runtime/runtime_test_access.hpp"
#include "runtime_test_graph.hpp"
#include "support/direct_port_binding.hpp"

namespace holoscan::detail {
namespace {
using namespace std::chrono_literals;
using Phase = GPUResidentRunState::Phase;
constexpr ExecutionPartitionId kPartition{1U};

std::shared_ptr<GPUResidentRunState> starting() {
  return std::make_shared<GPUResidentRunState>(
      std::vector<GPUResidentRunState::Entry>{{kPartition, Phase::kStarting}});
}

// REQ: RUNTIME-109
TEST(GPUResidentStatusTest, FirstFailureReasonSurvivesLaterDiagnosticsAndSessionClosure) {
  auto state = starting();
  state->record_failure("kernel unavailable; use shared cudart");
  state->record_failure("later cleanup failed");
  state->close(true);
  const auto result = state->wait_until_running(kPartition);
  ASSERT_FALSE(result);
  EXPECT_EQ(result.error().code, ErrorCode::kFailure);
  EXPECT_EQ(result.error().message, "kernel unavailable; use shared cudart");
}

// REQ: RUNTIME-109
TEST(GPUResidentStatusTest, AdmissionFailureRecordsFirstReasonWithoutChangingTerminalResults) {
  auto state = std::make_shared<GPUResidentRunState>(std::vector<GPUResidentRunState::Entry>{
      {kPartition, Phase::kFailed},
      {ExecutionPartitionId{2U}, Phase::kClosed},
      {ExecutionPartitionId{3U}, Phase::kNotSelected, "poll_period_requires_host"}});
  state->record_failure("admission rejected");
  state->record_failure("later failure");
  EXPECT_EQ(state->wait_until_running(kPartition).error().message, "admission rejected");
  EXPECT_EQ(state->wait_until_running(ExecutionPartitionId{2U}).error().code, ErrorCode::kClosed);
  EXPECT_EQ(state->wait_until_running(ExecutionPartitionId{3U}).error().message,
            "poll_period_requires_host");
}

// REQ: RUNTIME-109
TEST(GPUResidentStatusTest, CompileTimeHostSelectionRetainsPlanReason) {
  test::RuntimeProbeState::reset();
  const auto plan = test::enable_direct_runtime(test::make_runtime_test_plan(true));
  ASSERT_TRUE(plan.ok());
  auto state = std::make_shared<ExecutionPlanState>(*ExecutionPlanAccess::retain(plan));
  const auto partition = state->execution_partitions.front().id;
  state->cuda_graph_execution_regions.push_back(
      {.partition = partition,
       .process_group = state->vertex_process_placements.front().process_group,
       .gpu_resident_selection_reason = "poll_period_requires_host"});
  // Exercise status initialization before native reconstruction; no CUDA region is executed.
  state->executable_factories.test_managed_signal_control =
      std::make_shared<RuntimeManagedSignalTestControl>(RuntimeManagedSignalTestPoint::kWorkerStart,
                                                        EIO);
  auto session = run_async(ExecutionPlanAccess::make(state));
  const auto result = session.partition(partition).gpu_resident().wait_until_running();
  ASSERT_FALSE(result);
  EXPECT_EQ(result.error().code, ErrorCode::kNotSupported);
  EXPECT_EQ(result.error().message, "poll_period_requires_host");
  session.request_stop();
  session.wait();
}

// REQ: RUNTIME-109
TEST(GPUResidentStatusTest, FailureClosesOnePartitionBeforeOtherOwnersReturn) {
  auto state = std::make_shared<GPUResidentRunState>(std::vector<GPUResidentRunState::Entry>{
      {kPartition, Phase::kStarting}, {ExecutionPartitionId{2U}, Phase::kStarting}});
  state->publish(kPartition, true);
  state->publish(ExecutionPartitionId{2U}, true);
  state->record_failure("device condition error 17");
  state->close_partition(kPartition, true);
  EXPECT_FALSE(state->is_running(kPartition));
  EXPECT_TRUE(state->is_running(ExecutionPartitionId{2U}));
  const auto result = state->wait_until_running(kPartition);
  ASSERT_FALSE(result);
  EXPECT_EQ(result.error().code, ErrorCode::kFailure);
  EXPECT_EQ(result.error().message, "device condition error 17");
  state->close();
  EXPECT_EQ(state->wait_until_running(kPartition).error().code, ErrorCode::kFailure);
}

// REQ: RUNTIME-109
TEST(GPUResidentStatusTest, StartupFallbackRetainsActionableReason) {
  auto state = starting();
  state->publish(kPartition, false, "conditional body CPU transfer");
  const auto result = state->wait_until_running(kPartition);
  ASSERT_FALSE(result);
  EXPECT_EQ(result.error().code, ErrorCode::kNotSupported);
  EXPECT_EQ(result.error().message, "conditional body CPU transfer");
}

// REQ: RUNTIME-109
TEST(GPUResidentStatusTest, PartitionCompletionClosesOnlyItsOwnStatus) {
  auto state = std::make_shared<GPUResidentRunState>(std::vector<GPUResidentRunState::Entry>{
      {kPartition, Phase::kStarting}, {ExecutionPartitionId{2U}, Phase::kStarting}});
  state->publish(kPartition, true);
  state->publish(ExecutionPartitionId{2U}, true);
  state->close_partition(kPartition);
  EXPECT_FALSE(state->is_running(kPartition));
  EXPECT_TRUE(state->is_running(ExecutionPartitionId{2U}));
  const auto result = state->wait_until_running(kPartition);
  ASSERT_FALSE(result);
  EXPECT_EQ(result.error().code, ErrorCode::kClosed);
  state->publish(kPartition, true);
  EXPECT_FALSE(state->is_running(kPartition));
}

// REQ: RUNTIME-109
TEST(GPUResidentStatusTest, TimedWaitRemainsPendingAndObservesLaterPublication) {
  auto state = starting();
  const auto pending = state->wait_until_running_for(kPartition, 1ms);
  ASSERT_FALSE(pending);
  EXPECT_EQ(pending.error().code, ErrorCode::kTimeout);
  state->publish(kPartition, true);
  EXPECT_TRUE(state->wait_until_running_for(kPartition, 1ms));
  state->close_partition(kPartition);
  EXPECT_EQ(state->wait_until_running_for(kPartition, 1ms).error().code, ErrorCode::kClosed);
}

// REQ: RUNTIME-109
TEST(GPUResidentStatusTest, ConcurrentWaitersWaitForLaunchPublication) {
  auto state = starting();
  std::vector<std::future<expected<void, Error>>> waiters;
  for (unsigned i = 0; i < 4; ++i) {
    waiters.push_back(
        std::async(std::launch::async, [state] { return state->wait_until_running(kPartition); }));
  }
  EXPECT_FALSE(state->is_running(kPartition));
  EXPECT_EQ(waiters.front().wait_for(20ms), std::future_status::timeout);
  state->publish(kPartition, true);
  for (auto& waiter : waiters) {
    EXPECT_TRUE(waiter.get());
  }
  EXPECT_TRUE(state->is_running(kPartition));
  state->close();
  EXPECT_FALSE(state->is_running(kPartition));
}

// REQ: RUNTIME-109
TEST(GPUResidentStatusTest, PhysicalFallbackWakesWaiterWithoutClaimingRunning) {
  auto state = starting();
  auto waiter =
      std::async(std::launch::async, [state] { return state->wait_until_running(kPartition); });
  state->publish(kPartition, false);
  const auto result = waiter.get();
  ASSERT_FALSE(result);
  EXPECT_EQ(result.error().code, ErrorCode::kNotSupported);
  EXPECT_FALSE(state->is_running(kPartition));
}

// REQ: RUNTIME-109
TEST(GPUResidentStatusTest, StopBeforeLaunchCannotBeOverwrittenByLatePublication) {
  auto state = starting();
  auto waiter =
      std::async(std::launch::async, [state] { return state->wait_until_running(kPartition); });
  state->close();
  state->publish(kPartition, true);
  const auto result = waiter.get();
  ASSERT_FALSE(result);
  EXPECT_EQ(result.error().code, ErrorCode::kClosed);
  EXPECT_FALSE(state->is_running(kPartition));
}

// REQ: RUNTIME-109
TEST(GPUResidentStatusTest, FailureBeforeLaunchWakesWaiter) {
  auto state = starting();
  auto waiter =
      std::async(std::launch::async, [state] { return state->wait_until_running(kPartition); });
  state->close(true);
  const auto result = waiter.get();
  ASSERT_FALSE(result);
  EXPECT_EQ(result.error().code, ErrorCode::kFailure);
}

// REQ: RUNTIME-109
TEST(GPUResidentStatusTest, RunsAndPartitionsHaveIndependentStatus) {
  auto first = starting();
  auto second = starting();
  first->publish(kPartition, true);
  EXPECT_TRUE(first->is_running(kPartition));
  EXPECT_FALSE(second->is_running(kPartition));
  EXPECT_FALSE(first->is_running(ExecutionPartitionId{2U}));
  second->close();
  EXPECT_TRUE(first->is_running(kPartition));
}

// REQ: RUNTIME-109
TEST(GPUResidentStatusTest, BlockingWaitRejectsRuntimeCallbacks) {
  auto state = starting();
  for (auto context : {RuntimeCallbackContext::kLifecycle,
                       RuntimeCallbackContext::kCompute,
                       RuntimeCallbackContext::kDispatcher}) {
    const RuntimeCallbackContextScope scope{context};
    const auto result = state->wait_until_running(kPartition);
    ASSERT_FALSE(result);
    EXPECT_EQ(result.error().code, ErrorCode::kInvalidArgument);
  }
}

// REQ: RUNTIME-109
TEST(GPUResidentStatusTest, AdmissionFailuresRetainFailedPartitionStatus) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(
      {
        const auto probe = [&] {
          test::RuntimeProbeState::reset();
          const auto plan = test::enable_direct_runtime(test::make_runtime_test_plan(true));
          ASSERT_TRUE(plan.ok());
          auto state = std::make_shared<ExecutionPlanState>(*ExecutionPlanAccess::retain(plan));
          const auto partition = state->execution_partitions.front().id;
          // Only the pre-worker status inventory is exercised; no CUDA reconstruction or execution.
          state->cuda_graph_execution_regions.push_back(
              {.partition = partition, .gpu_resident = true});
          ASSERT_GE(state->vertex_process_placements.size(), 2U);
          state->vertex_process_placements.back().process_group = ProcessGroupId{99U};
          auto selection_failure = run_async(ExecutionPlanAccess::make(state));
          selection_failure.wait();
          EXPECT_EQ(selection_failure.termination(), RunTermination::kFailed);
          const auto first = selection_failure.partition(partition).gpu_resident();
          EXPECT_FALSE(first.is_running());
          const auto selected = first.wait_until_running();
          ASSERT_FALSE(selected);
          EXPECT_EQ(selected.error().code, ErrorCode::kFailure);
          EXPECT_FALSE(selected.error().message.empty());
#if defined(__linux__)
          // A closed domain rejects the attempt before starting a worker or constructing CUDA
          // owners.
          auto created = ManagedShutdownSignals::create();
          ASSERT_TRUE(created);
          auto signals = std::move(*created);
          ASSERT_TRUE(signals.close());
          auto admission_failure = run_async(ExecutionPlanAccess::make(state), signals);
          admission_failure.wait();
          EXPECT_EQ(admission_failure.termination(), RunTermination::kFailed);
          const auto admitted =
              admission_failure.partition(partition).gpu_resident().wait_until_running();
          ASSERT_FALSE(admitted);
          EXPECT_EQ(admitted.error().code, ErrorCode::kFailure);
          EXPECT_FALSE(admitted.error().message.empty());
          auto foreign = std::make_shared<ExecutionPlanState>(*ExecutionPlanAccess::retain(plan));
          foreign->cuda_graph_execution_regions.push_back(
              {.partition = partition, .process_group = ProcessGroupId{99U}, .gpu_resident = true});
          auto foreign_failure = run_async(ExecutionPlanAccess::make(foreign), signals);
          foreign_failure.wait();
          const auto foreign_status =
              foreign_failure.partition(partition).gpu_resident().wait_until_running();
          ASSERT_FALSE(foreign_status);
          EXPECT_EQ(foreign_status.error().code, ErrorCode::kNotSupported);

#endif
        };
        probe();
        const auto* result = testing::UnitTest::GetInstance()->current_test_info()->result();
        for (int i = 0; i < result->total_part_count(); ++i) {
          const auto& part = result->GetTestPartResult(i);
          if (part.failed())
            std::fprintf(stderr, "%s\n", part.summary());
        }
        std::_Exit(testing::Test::HasFailure() ? 1 : 0);
      },
      testing::ExitedWithCode(0),
      "");
}

// REQ: RUNTIME-109
TEST(GPUResidentStatusTest, ForeignProcessGroupDoesNotClaimLocalGPUExecution) {
  test::RuntimeProbeState::reset();
  const auto plan = test::enable_direct_runtime(test::make_runtime_test_plan(true));
  ASSERT_TRUE(plan.ok());
  auto state = std::make_shared<ExecutionPlanState>(*ExecutionPlanAccess::retain(plan));
  const auto partition = state->execution_partitions.front().id;
  state->cuda_graph_execution_regions.push_back(
      {.partition = partition, .process_group = ProcessGroupId{99U}, .gpu_resident = true});
  state->executable_factories.test_managed_signal_control =
      std::make_shared<RuntimeManagedSignalTestControl>(RuntimeManagedSignalTestPoint::kWorkerStart,
                                                        EIO);
  auto session = run_async(ExecutionPlanAccess::make(state));
  session.wait();
  const auto status = session.partition(partition).gpu_resident();
  EXPECT_FALSE(status.is_running());
  const auto result = status.wait_until_running();
  ASSERT_FALSE(result);
  EXPECT_EQ(result.error().code, ErrorCode::kNotSupported);
}

// REQ: RUNTIME-109
TEST(GPUResidentStatusTest, PublicPartitionLookupRetainsCPUDrivenStatusAcrossMoveAndDestruction) {
  const auto retained = [] {
    test::RuntimeProbeState::reset();
    const auto plan = test::enable_direct_runtime(test::make_runtime_test_plan(true));
    EXPECT_TRUE(plan.ok());
    const auto partition = *plan.partitions().begin();
    auto session = run_async(plan);
    auto view = session.partition(partition.id());
    EXPECT_EQ(view.id(), partition.id());
    if (const auto name = partition.authored_name()) {
      EXPECT_EQ(session.partition(*name).id(), partition.id());
    }
    EXPECT_THROW(static_cast<void>(session.partition("unknown-partition")), RuntimeError);
    EXPECT_THROW(static_cast<void>(session.partition(ExecutionPartitionId{})), RuntimeError);
    auto moved = std::move(session);
    EXPECT_THROW(static_cast<void>(session.partition(partition.id())), RuntimeError);
    moved.request_stop();
    moved.wait();
    EXPECT_NE(moved.termination(), RunTermination::kFailed);
    return view.gpu_resident();
  }();
  EXPECT_FALSE(retained.is_running());
  const auto result = retained.wait_until_running();
  ASSERT_FALSE(result);
  EXPECT_EQ(result.error().code, ErrorCode::kNotSupported);
}

}  // namespace
}  // namespace holoscan::detail
