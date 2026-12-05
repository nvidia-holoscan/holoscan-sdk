// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// P2-1 regression: use the public restart transaction on an ordinary CPU-driven source whose
// OnCondition is a CUDA kernel. No captured region or GPU-resident backend is involved.
// Hold the observer after the old kernel/result copy completes but before CPU consumption. Queue
// restart through LifecycleControlHandle, then release the observer. Start resets native readiness
// to idle. Further held observations prove the runtime consumes a fresh idle check after
// publication or rollback/restoration, without consuming the old ready/error. Fresh readiness must
// still cause exactly one compute and requested completion. Failed restoration must terminate
// without compute.

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <utility>

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/condition.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/lifecycle_control.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include "../common/cuda_test_utils.hpp"
#include "runtime/runtime_cuda_execution_resources.hpp"
#include "runtime/runtime_test_access.hpp"

namespace holoscan::detail {
namespace {
using namespace std::chrono_literals;
__device__ CUDAConditionResult restart_readiness;
__global__ void restart_check(CUDAConditionResult* result) {
  *result = restart_readiness;
}
enum class RestartOutcome { kPublished, kRolledBack, kFailedRestore };

struct RestartProbe {
  CUDAConditionResult old;
  RestartOutcome outcome{};
  bool authored_inverses{true};
  std::array<std::atomic<unsigned>, 7U> starts{};
  std::array<std::atomic<unsigned>, 7U> stops{};
  std::array<std::atomic<unsigned>, 7U> releases{};
  std::atomic<unsigned> computes{};
  std::atomic<unsigned> cuda_failures{};
  std::mutex mutex;
  std::condition_variable changed;
  unsigned observations{};
  unsigned completed_observations{};
  unsigned released_through{};
  bool release_all{};

  void submitted() noexcept {
    std::unique_lock lock(mutex);
    const auto index = ++observations;
    if (index > 3U) {
      return;
    }
    // This is a Runtime test observer, not a CUDA host callback. Complete the real CUDA check
    // while keeping the CPU-side pending observation unconsumed across restart acceptance.
    if (cudaDeviceSynchronize() != cudaSuccess) {
      ++cuda_failures;
    }
    completed_observations = index;
    changed.notify_all();
    changed.wait(lock, [&] { return release_all || released_through >= index; });
  }
  bool await_observation(unsigned index) {
    std::unique_lock lock(mutex);
    return changed.wait_for(lock, 5s, [&] { return completed_observations >= index; });
  }
  void release(unsigned index) {
    const std::lock_guard lock(mutex);
    released_through = index;
    changed.notify_all();
  }
  void unblock() {
    const std::lock_guard lock(mutex);
    release_all = true;
    changed.notify_all();
  }
};
// Declared after RunSession so assertion failures release the observer before session destruction.
class ObservationRelease {
 public:
  explicit ObservationRelease(std::shared_ptr<RestartProbe> probe) : probe_(std::move(probe)) {}
  ~ObservationRelease() { probe_->unblock(); }
  ObservationRelease(const ObservationRelease&) = delete;
  ObservationRelease& operator=(const ObservationRelease&) = delete;

 private:
  std::shared_ptr<RestartProbe> probe_;
};

class RestartableCUDASource final : public Operator<> {
 public:
  explicit RestartableCUDASource(std::shared_ptr<RestartProbe> probe) : probe_(std::move(probe)) {}
  void setup(OperatorSpec& spec) override {
    // The Tensor declaration provides the ordinary source's CUDA device placement.
    constexpr TensorRepresentation representation{.memory_kind = MemoryKind::kCudaDevice,
                                                  .dtype = DLDataType{kDLUInt, 32U, 1U},
                                                  .rank = 1U,
                                                  .strides = TensorStridePolicy::kContiguousOnly};
    constexpr std::array<std::int64_t, 1U> shape{1};
    spec.output(output, "output")
        .produces_tensor({.representation = representation,
                          .bounds = tensor_bounds(shape),
                          .storage = TensorOutputStorage::kRuntimePool});
    spec.lifecycle()
        .stage(LifecycleStage::kConfigure, &RestartableCUDASource::configure)
        .stage(LifecycleStage::kStart, &RestartableCUDASource::start_native);
    if (probe_->authored_inverses) {
      spec.lifecycle()
          .stage(LifecycleStage::kStop, &RestartableCUDASource::stop_native)
          .stage(LifecycleStage::kRelease, &RestartableCUDASource::release_native);
    }
  }
  Contract contract() const override {
    return Contract{}.trigger(OnCondition{condition("ready", bind_condition(&restart_check)),
                                          ConditionFiring::kLevelTriggered});
  }
  expected<void, Error> compute(ExecutionContext& context) override {
    ++probe_->computes;
    context.request_completion();
    return {};
  }
  Output<Tensor> output;

 private:
  LifecycleStatus configure(LifecycleContext&) noexcept { return LifecycleStatus::kOk; }
  LifecycleStatus start_native(LifecycleContext& context) noexcept {
    const auto phase = context.transition_phase();
    ++probe_->starts[static_cast<unsigned>(phase)];
    const auto value =
        phase == LifecycleTransitionPhase::kStartupForward ? probe_->old : CUDAConditionResult{};
    if (cudaMemcpyToSymbol(restart_readiness, &value, sizeof(value)) != cudaSuccess) {
      ++probe_->cuda_failures;
      return LifecycleStatus::kFatalFailure;
    }
    if (phase == LifecycleTransitionPhase::kRestartForward &&
        probe_->outcome != RestartOutcome::kPublished) {
      context.report_error(ErrorCode::kInvalidArgument, "injected candidate Start failure");
      return LifecycleStatus::kFatalFailure;
    }
    if (phase == LifecycleTransitionPhase::kRestoreOld &&
        probe_->outcome == RestartOutcome::kFailedRestore) {
      context.report_error(ErrorCode::kFailure, "injected old-epoch restoration failure");
      return LifecycleStatus::kFatalFailure;
    }
    return LifecycleStatus::kOk;
  }
  LifecycleStatus stop_native(LifecycleContext& context) noexcept {
    ++probe_->stops[static_cast<unsigned>(context.transition_phase())];
    return LifecycleStatus::kOk;
  }
  LifecycleStatus release_native(LifecycleContext& context) noexcept {
    ++probe_->releases[static_cast<unsigned>(context.transition_phase())];
    return LifecycleStatus::kOk;
  }
  std::shared_ptr<RestartProbe> probe_;
};

class CUDAConditionRestartTest : public testing::Test {
 protected:
  void SetUp() override {
    if (!holoscan::test::has_cuda_device()) {
      GTEST_SKIP() << "No CUDA device";
    }
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  }
  void verify(bool old_error, LifecycleStage from, RestartOutcome outcome,
              bool authored_inverses = true) {
    auto probe = std::make_shared<RestartProbe>();
    probe->old = old_error ? CUDAConditionResult{.error = 17U} : CUDAConditionResult{.ready = 1U};
    probe->outcome = outcome;
    probe->authored_inverses = authored_inverses;
    Graph graph{"ordinary-cuda-condition-restart"};
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    auto source = graph.op<RestartableCUDASource>("source", probe);
    graph.partition("source_partition").add(source);
    graph.lifecycle().allow_external_restart(source);
    CompileOptions options;
    options.deployment.bind_thread_placement("source_partition",
                                             {.wake_mode = WakeMode::kBusyPoll});
    options.deployment.bind_tensor_output_device({"source", "output", DeviceId{0}});
    options.lifecycle_transactions = LifecycleTransactionOptions{.max_pending_requests = 8U,
                                                                 .max_pending_transactions = 8U,
                                                                 .max_receipts = 16U,
                                                                 .max_fenced_operators = 8U,
                                                                 .max_candidate_generations = 8U,
                                                                 .max_events = 128U,
                                                                 .max_audit_records = 16U,
                                                                 .max_quiesce_records = 32U,
                                                                 .max_rollback_records = 32U};
    auto plan = compile(graph, options);
    ASSERT_TRUE(plan.ok()) << plan.json();
    ASSERT_EQ(plan.lifecycle_restart_targets().size(), 1U);
    const auto target = plan.lifecycle_restart_targets().front().target;
    // No graph is declared: the unused graph-launch fault point enables only observation.
    auto test_control = std::make_shared<RuntimeCudaExecutionTestControl>(
        RuntimeCudaExecutionFailurePoint::kCUDAGraphLaunch);
    test_control->set_failure_observer(
        RuntimeCudaExecutionObserverPoint::kCUDAConditionSubmitted,
        probe.get(),
        [](void* state) noexcept { static_cast<RestartProbe*>(state)->submitted(); });
    plan = RuntimeTestPlanAccess::with_cuda_execution_test_control(plan, test_control);
    auto session = run_async(plan);
    const ObservationRelease unblock{probe};
    ASSERT_TRUE(probe->await_observation(1U)) << format_diagnostics(session.diagnostics(), {});
    ASSERT_EQ(probe->computes, 0U);
    auto run_target = session.operator_ref(target);
    ASSERT_TRUE(run_target);
    const std::array targets{*run_target};
    const std::array stages{from};
    auto control =
        session.lifecycle_control({.allowed_targets = targets, .allowed_from_stages = stages});
    ASSERT_TRUE(control);
    auto receipt = control->request_restart(*run_target, {.from_stage = from});
    ASSERT_TRUE(receipt);
    probe->release(1U);
    auto completed = control->await(*receipt, 5s);
    ASSERT_TRUE(completed) << format_diagnostics(session.diagnostics(), {});
    const auto expected_state =
        outcome == RestartOutcome::kPublished    ? LifecycleTransactionState::kPublished
        : outcome == RestartOutcome::kRolledBack ? LifecycleTransactionState::kRolledBack
                                                 : LifecycleTransactionState::kFailedStopped;
    EXPECT_EQ(completed->state, expected_state);
    EXPECT_EQ(probe->starts[static_cast<unsigned>(LifecycleTransitionPhase::kStartupForward)], 1U);
    EXPECT_EQ(probe->starts[static_cast<unsigned>(LifecycleTransitionPhase::kRestartForward)], 1U);
    EXPECT_EQ(probe->stops[static_cast<unsigned>(LifecycleTransitionPhase::kPreRestartTeardown)],
              authored_inverses ? 1U : 0U);
    if (outcome != RestartOutcome::kPublished) {
      EXPECT_EQ(probe->starts[static_cast<unsigned>(LifecycleTransitionPhase::kRestoreOld)], 1U);
      if (from == LifecycleStage::kConfigure) {
        EXPECT_EQ(
            probe->releases[static_cast<unsigned>(LifecycleTransitionPhase::kForwardRollback)],
            !authored_inverses                          ? 0U
            : outcome == RestartOutcome::kFailedRestore ? 2U
                                                        : 1U);
      }
    }
    if (outcome == RestartOutcome::kFailedRestore) {
      ASSERT_TRUE(session.wait_for(5s));
      session.wait();
      EXPECT_EQ(session.termination(), RunTermination::kFailed);
      EXPECT_EQ(probe->computes, 0U);
    } else {
      ASSERT_TRUE(probe->await_observation(2U)) << format_diagnostics(session.diagnostics(), {});
      EXPECT_EQ(probe->computes, 0U);  // old ready must not run compute; old error must not fail
      probe->release(2U);
      // Consume the completed idle result and launch another check while native state is idle.
      ASSERT_TRUE(probe->await_observation(3U)) << format_diagnostics(session.diagnostics(), {});
      EXPECT_EQ(probe->computes, 0U);
      const CUDAConditionResult fresh{.ready = 1U};
      ASSERT_EQ(cudaMemcpyToSymbol(restart_readiness, &fresh, sizeof(fresh)), cudaSuccess);
      probe->release(3U);
      const bool finished = session.wait_for(5s);
      if (!finished) {
        session.request_stop();
      }
      session.wait();
      EXPECT_TRUE(finished);
      EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted)
          << format_diagnostics(session.diagnostics(), {});
      EXPECT_EQ(probe->computes, 1U);
    }
    EXPECT_EQ(probe->cuda_failures, 0U);
    const auto diagnostics = format_diagnostics(session.diagnostics(), {});
    EXPECT_EQ(diagnostics.find("failed with device error 17"), std::string::npos);
    if (outcome != RestartOutcome::kPublished) {
      EXPECT_NE(diagnostics.find("injected candidate Start failure"), std::string::npos);
    }
    if (outcome == RestartOutcome::kFailedRestore) {
      EXPECT_NE(diagnostics.find("injected old-epoch restoration failure"), std::string::npos);
    }
  }
};

// REQ: OPERATOR-095
// REQ: RUNTIME-110
TEST_F(CUDAConditionRestartTest, ConfigureRestartDiscardsOldReady) {
  verify(false, LifecycleStage::kConfigure, RestartOutcome::kPublished);
}

// REQ: OPERATOR-095
// REQ: RUNTIME-110
TEST_F(CUDAConditionRestartTest, ConfigureRestartDiscardsOldError) {
  verify(true, LifecycleStage::kConfigure, RestartOutcome::kPublished);
}

// REQ: OPERATOR-095
// REQ: RUNTIME-110
TEST_F(CUDAConditionRestartTest, ConfigureRollbackDiscardsOldReady) {
  verify(false, LifecycleStage::kConfigure, RestartOutcome::kRolledBack);
}

// REQ: OPERATOR-095
// REQ: RUNTIME-110
TEST_F(CUDAConditionRestartTest, ConfigureRollbackDiscardsOldError) {
  verify(true, LifecycleStage::kConfigure, RestartOutcome::kRolledBack);
}

// REQ: OPERATOR-095
// REQ: RUNTIME-110
TEST_F(CUDAConditionRestartTest, ConfigureRestoreFailureDiscardsOldReady) {
  verify(false, LifecycleStage::kConfigure, RestartOutcome::kFailedRestore);
}

// REQ: OPERATOR-095
// REQ: RUNTIME-110
TEST_F(CUDAConditionRestartTest, ConfigureRestoreFailureDiscardsOldError) {
  verify(true, LifecycleStage::kConfigure, RestartOutcome::kFailedRestore);
}

// REQ: OPERATOR-095
// REQ: RUNTIME-110
TEST_F(CUDAConditionRestartTest, StartRestartDiscardsOldReady) {
  verify(false, LifecycleStage::kStart, RestartOutcome::kPublished);
}

// REQ: OPERATOR-095
// REQ: RUNTIME-110
TEST_F(CUDAConditionRestartTest, StartRestartDiscardsOldError) {
  verify(true, LifecycleStage::kStart, RestartOutcome::kPublished);
}

// REQ: OPERATOR-095
// REQ: RUNTIME-110
TEST_F(CUDAConditionRestartTest, StartRollbackDiscardsOldReady) {
  verify(false, LifecycleStage::kStart, RestartOutcome::kRolledBack);
}

// REQ: OPERATOR-095
// REQ: RUNTIME-110
TEST_F(CUDAConditionRestartTest, StartRollbackDiscardsOldError) {
  verify(true, LifecycleStage::kStart, RestartOutcome::kRolledBack);
}

// REQ: OPERATOR-095
// REQ: RUNTIME-110
TEST_F(CUDAConditionRestartTest, StartRestoreFailureDiscardsOldReady) {
  verify(false, LifecycleStage::kStart, RestartOutcome::kFailedRestore);
}

// REQ: OPERATOR-095
// REQ: RUNTIME-110
TEST_F(CUDAConditionRestartTest, StartRestoreFailureDiscardsOldError) {
  verify(true, LifecycleStage::kStart, RestartOutcome::kFailedRestore);
}

// REQ: OPERATOR-095
// REQ: RUNTIME-110
TEST_F(CUDAConditionRestartTest, RuntimeOnlyStartRestartDiscardsOldReady) {
  verify(false, LifecycleStage::kStart, RestartOutcome::kPublished, false);
}

// REQ: OPERATOR-095
// REQ: RUNTIME-110
TEST_F(CUDAConditionRestartTest, RuntimeOnlyStartRestartDiscardsOldError) {
  verify(true, LifecycleStage::kStart, RestartOutcome::kPublished, false);
}

// REQ: OPERATOR-095
// REQ: RUNTIME-110
TEST_F(CUDAConditionRestartTest, RuntimeOnlyConfigureRollbackDiscardsOldReady) {
  verify(false, LifecycleStage::kConfigure, RestartOutcome::kRolledBack, false);
}

// REQ: OPERATOR-095
// REQ: RUNTIME-110
TEST_F(CUDAConditionRestartTest, RuntimeOnlyConfigureRollbackDiscardsOldError) {
  verify(true, LifecycleStage::kConfigure, RestartOutcome::kRolledBack, false);
}

}  // namespace
}  // namespace holoscan::detail
