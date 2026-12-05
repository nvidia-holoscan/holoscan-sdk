// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <utility>

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/condition.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include "../common/cuda_test_utils.hpp"
#include "runtime/graph_exec.hpp"
#include "runtime/runtime_cuda_condition.hpp"
#include "runtime/runtime_cuda_execution_resources.hpp"
#include "runtime/runtime_test_access.hpp"

namespace holoscan::detail {
namespace {
using namespace std::chrono_literals;
__global__ void retirement_idle(CUDAConditionResult* result) {
  result->ready = 0U;
  result->error = 0U;
}

__device__ CUDAConditionResult stale_result;
__global__ void retirement_stale(CUDAConditionResult* result) {
  *result = stale_result;
}

class CUDAConditionRetirementTest : public testing::Test {
 protected:
  void SetUp() override {
    if (!holoscan::test::has_cuda_device()) {
      GTEST_SKIP() << "No CUDA device";
    }
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  }
  void check_stream_fence(bool record_fails) {
    holoscan::test::UniqueCudaStream stream;
    ASSERT_EQ(holoscan::test::create_non_blocking_cuda_stream(stream), cudaSuccess);
    RuntimeOperatorInstance owner;
    owner.compute_device = DeviceId{0};
    owner.compute_stream = stream.get();
    owner.condition_binding = condition("ready", bind_condition(&retirement_idle));
    auto control = record_fails ? std::make_shared<RuntimeCudaExecutionTestControl>(
                                      RuntimeCudaExecutionFailurePoint::kCUDAConditionEventRecord)
                                : nullptr;
    auto created = make_cuda_condition_attachment(owner, control);
    ASSERT_TRUE(created) << created.error().message;
    auto attachment = std::move(*created);
    holoscan::test::BlockingHostState gate;
    holoscan::test::BlockingHostReleaseGuard release{gate};
    ASSERT_EQ(cudaLaunchHostFunc(stream.get(), holoscan::test::blocking_host_callback, &gate),
              cudaSuccess);
    ASSERT_TRUE(holoscan::test::wait_until_started(gate));
    auto observed = attachment->observe_condition();
    if (record_fails) {
      EXPECT_FALSE(observed);
      EXPECT_EQ(control->visits(), 1U);
    } else {
      ASSERT_TRUE(observed);
      EXPECT_FALSE(observed->has_value());
    }
    // Terminal proof remains bounded while a persistent peer could block this stream. A timeout
    // leaves ownership pending; a later successful proof still retires every earlier submission.
    const auto timed = attachment->retire_condition_until(std::chrono::steady_clock::now());
    ASSERT_FALSE(timed);
    EXPECT_EQ(timed.error().code, ErrorCode::kTimeout);
    EXPECT_NE(timed.error().message.find("ready"), std::string::npos);
    EXPECT_NE(timed.error().message.find("shared deadline"), std::string::npos);
    // A late event-record failure must not hide the prior memset/kernel/copy enqueues.
    auto retired = std::async(std::launch::async, [&] { return attachment->retire_condition(); });
    EXPECT_EQ(retired.wait_for(50ms), std::future_status::timeout);
    holoscan::test::release_blocking_host(gate);
    auto completed = retired.get();
    EXPECT_TRUE(completed) << completed.error().message;
    // Retirement discards the old observation; the next scan launches a fresh check.
    auto fresh = attachment->observe_condition();
    ASSERT_TRUE(fresh);
    EXPECT_FALSE(fresh->has_value());
    EXPECT_TRUE(attachment->retire_condition());
  }
};
// REQ: RUNTIME-110
TEST_F(CUDAConditionRetirementTest, PendingCheckRetiresBeforeNativeStateCanBeReleased) {
  check_stream_fence(false);
}
// REQ: RUNTIME-110
TEST_F(CUDAConditionRetirementTest, EventRecordFailureStillRetiresEarlierSubmissions) {
  check_stream_fence(true);
}

// REQ: RUNTIME-110
TEST_F(CUDAConditionRetirementTest, RetirementDiscardsOldReadyAndErrorBeforeFreshCheck) {
  for (const auto old : {CUDAConditionResult{.ready = 1U}, CUDAConditionResult{.error = 17U}}) {
    holoscan::test::UniqueCudaStream stream;
    ASSERT_EQ(holoscan::test::create_non_blocking_cuda_stream(stream), cudaSuccess);
    RuntimeOperatorInstance owner;
    owner.compute_device = DeviceId{0};
    owner.compute_stream = stream.get();
    owner.condition_binding = condition("ready", bind_condition(&retirement_stale));
    auto created = make_cuda_condition_attachment(owner);
    ASSERT_TRUE(created);
    auto attachment = std::move(*created);
    ASSERT_EQ(cudaMemcpyToSymbol(stale_result, &old, sizeof(old)), cudaSuccess);
    ASSERT_TRUE(attachment->observe_condition());
    ASSERT_TRUE(attachment->retire_condition());
    CUDAConditionResult idle{};
    ASSERT_EQ(cudaMemcpyToSymbol(stale_result, &idle, sizeof(idle)), cudaSuccess);
    auto fresh = attachment->observe_condition();
    ASSERT_TRUE(fresh);
    ASSERT_FALSE(fresh->has_value());
    ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
    auto ready = attachment->observe_condition();
    ASSERT_TRUE(ready);
    ASSERT_TRUE(ready->has_value());
    EXPECT_FALSE(**ready);
  }
}

struct NativeConditionProbe {
  std::mutex mutex;
  std::condition_variable changed;
  bool submitted{};
  bool resume{};
  std::atomic<unsigned> stops{};
  std::atomic<unsigned> releases{};
  std::weak_ptr<NativeResource> native;
};
class ConditionNativeOwner final : public NativeResource {};
std::shared_ptr<NativeConditionProbe> managed_probe;
expected<std::shared_ptr<ConditionNativeOwner>, Error> create_native(LifecycleContext&) {
  auto owner = std::make_shared<ConditionNativeOwner>();
  managed_probe->native = owner;
  return owner;
}
expected<void, Error> release_native(ConditionNativeOwner&) noexcept {
  ++managed_probe->releases;
  return {};
}
}  // namespace
}  // namespace holoscan::detail
namespace holoscan {
template <>
struct ResourceTraits<detail::ConditionNativeOwner> {
  static constexpr std::string_view name =
      "holoscan.test.cuda_condition_retirement.ConditionNativeOwner";
};
}  // namespace holoscan
namespace holoscan::detail {
namespace {
__global__ void captured_payload(unsigned* output) {
  *output = 42U;
}
class NativeConditionSource final : public Operator<> {
 public:
  NativeConditionSource(std::shared_ptr<NativeConditionProbe> probe, bool managed, bool host_graph)
      : probe_(std::move(probe)), managed_(managed), host_graph_(host_graph) {
    if (!managed_) {
      native_ = std::make_shared<ConditionNativeOwner>();
      probe_->native = native_;
    }
  }
  void setup(OperatorSpec& spec) override {
    constexpr TensorRepresentation representation{.memory_kind = MemoryKind::kCudaDevice,
                                                  .dtype = DLDataType{kDLUInt, 32U, 1U},
                                                  .rank = 1U,
                                                  .strides = TensorStridePolicy::kContiguousOnly};
    constexpr std::array<std::int64_t, 1> shape{1};
    spec.output(output, "output")
        .produces_tensor({.representation = representation,
                          .bounds = tensor_bounds(shape),
                          .storage = TensorOutputStorage::kRuntimePool});
    if (managed_) {
      spec.resource(resource_,
                    "native",
                    BindingSupply::kOperator,
                    ResourceFactory<ConditionNativeOwner>{
                        create_native, release_native, LifecycleStage::kArm});
    }
    spec.lifecycle().stage(LifecycleStage::kStop, &NativeConditionSource::stop_native);
    spec.cuda_graph_capture_eligible();
  }
  Contract contract() const override {
    return Contract{}.trigger(OnCondition{
        condition("ready",
                  bind_condition(&retirement_idle),
                  host_graph_ ? ConditionOptions{.poll_period = 1ms} : ConditionOptions{}),
        ConditionFiring::kLevelTriggered});
  }
  expected<void, Error> compute(ExecutionContext& context) override {
    constexpr std::array<std::int64_t, 1> shape{1};
    auto loan = output.allocate_tensor(shape);
    if (!loan) {
      return make_unexpected(std::move(loan.error()));
    }
    auto writer = loan->write(context.cuda_stream());
    if (!writer) {
      return make_unexpected(std::move(writer.error()));
    }
    captured_payload<<<1, 1, 0, context.cuda_stream().get()>>>(
        static_cast<unsigned*>(writer->data()));
    if (cudaGetLastError() != cudaSuccess) {
      return make_unexpected(Error{ErrorCode::kFailure});
    }
    if (auto committed = std::move(*writer).commit(); !committed) {
      return committed;
    }
    return output.emit(std::move(*loan));
  }
  Output<Tensor> output;

 private:
  LifecycleStatus stop_native(LifecycleContext&) noexcept {
    ++probe_->stops;
    native_.reset();
    return LifecycleStatus::kOk;
  }
  std::shared_ptr<NativeConditionProbe> probe_;
  bool managed_{};
  bool host_graph_{};
  std::shared_ptr<ConditionNativeOwner> native_;
  ResourceSlot<ConditionNativeOwner> resource_;
};
class NativeConditionSink final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    constexpr TensorRepresentation representation{.memory_kind = MemoryKind::kCudaDevice,
                                                  .dtype = DLDataType{kDLUInt, 32U, 1U},
                                                  .rank = 1U,
                                                  .strides = TensorStridePolicy::kContiguousOnly};
    spec.input(input, "input").queue_depth(1U).expects_tensor({.representation = representation});
    spec.cuda_graph_capture_eligible();
  }
  Contract contract() const override { return Contract{}.trigger(OnEach{input}); }
  expected<void, Error> compute(ExecutionContext&) override {
    auto sample = input.receive();
    return sample ? expected<void, Error>{} : make_unexpected(std::move(sample.error()));
  }
  Input<Tensor> input;
};
void verify_session_quarantine(bool managed, bool host_graph = false) {
  auto probe = std::make_shared<NativeConditionProbe>();
  managed_probe = probe;
  {
    // Drop authoring prototypes before checking retained native lifetime.
    ExecutionPlan plan;
    {
      Graph graph{"pending-native-condition"};
      graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
      auto source = graph.op<NativeConditionSource>("source", probe, managed, host_graph);
      auto partition = graph.partition("source_partition");
      partition.add(source);
      if (host_graph) {
        auto sink = graph.op<NativeConditionSink>("sink");
        graph.add_flow(source->output, sink->input, ConnectionOptions{.queue_depth = 1U});
        partition.add(sink);
        graph.region("capture").add(source).add(sink).constrain(RegionConstraint::cuda_graph());
      }
      CompileOptions options;
      options.deployment.bind_thread_placement("source_partition",
                                               {.wake_mode = WakeMode::kBusyPoll});
      options.deployment.bind_tensor_output_device({"source", "output", DeviceId{0}});
      plan = compile(graph, options);
      ASSERT_TRUE(plan.ok()) << plan.json();
    }
    auto control = std::make_shared<RuntimeCudaExecutionTestControl>(
        RuntimeCudaExecutionFailurePoint::kCUDAConditionRetirement);
    control->set_failure_observer(RuntimeCudaExecutionObserverPoint::kCUDAConditionSubmitted,
                                  probe.get(),
                                  [](void* opaque) noexcept {
                                    auto& state = *static_cast<NativeConditionProbe*>(opaque);
                                    std::unique_lock lock(state.mutex);
                                    state.submitted = true;
                                    state.changed.notify_all();
                                    state.changed.wait(lock, [&] { return state.resume; });
                                  });
    plan = RuntimeTestPlanAccess::with_cuda_execution_test_control(plan, control);
    auto session = run_async(plan);
    bool submitted{};
    {
      std::unique_lock lock(probe->mutex);
      submitted = probe->changed.wait_for(lock, 5s, [&] { return probe->submitted; });
    }
    session.request_stop();
    {
      const std::lock_guard lock(probe->mutex);
      probe->resume = true;
      probe->changed.notify_all();
    }
    const bool finished = session.wait_for(5s);
    EXPECT_TRUE(submitted);
    ASSERT_TRUE(finished);
    session.wait();
    EXPECT_EQ(session.termination(), RunTermination::kFailed);
    const auto diagnostics = session.diagnostics();
    EXPECT_TRUE(std::ranges::any_of(diagnostics, [](const auto& diagnostic) {
      return diagnostic.token == "RUNTIME_READINESS_BINDING_UNAVAILABLE";
    }));
    EXPECT_FALSE(std::ranges::any_of(diagnostics, [](const auto& diagnostic) {
      return diagnostic.token == "CUDA_GRAPH_RUNTIME_QUIESCE_FAILED";
    }));
    EXPECT_EQ(control->visits(), 1U);
    EXPECT_EQ(probe->stops, 0U);
    EXPECT_EQ(probe->releases, 0U);
    EXPECT_FALSE(probe->native.expired());
  }
  // An unsafe run must keep the complete operator/resource closure after RunSession destruction.
  EXPECT_FALSE(probe->native.expired());
  EXPECT_EQ(probe->stops, 0U);
  EXPECT_EQ(probe->releases, 0U);
  managed_probe.reset();
}
// Re-execute quarantine probes in a child so direct multi-test binary runs remain isolated.
// REQ: RUNTIME-110
TEST_F(CUDAConditionRetirementTest, FailedRetirementQuarantinesDirectOwnerAfterSessionDestruction) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(
      {
        verify_session_quarantine(false);
        std::_Exit(testing::Test::HasFailure() ? 1 : 0);
      },
      testing::ExitedWithCode(0),
      "");
}
// REQ: RUNTIME-110
TEST_F(CUDAConditionRetirementTest,
       FailedRetirementQuarantinesManagedOwnerAfterSessionDestruction) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(
      {
        verify_session_quarantine(true);
        std::_Exit(testing::Test::HasFailure() ? 1 : 0);
      },
      testing::ExitedWithCode(0),
      "");
}
// REQ: RUNTIME-110
TEST_F(CUDAConditionRetirementTest, IdleHostGraphRetainsDirectOwnerBeforeFirstReplay) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(
      {
        verify_session_quarantine(false, true);
        std::_Exit(testing::Test::HasFailure() ? 1 : 0);
      },
      testing::ExitedWithCode(0),
      "");
}
// REQ: RUNTIME-110
TEST_F(CUDAConditionRetirementTest, IdleHostGraphRetainsManagedOwnerBeforeFirstReplay) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(
      {
        verify_session_quarantine(true, true);
        std::_Exit(testing::Test::HasFailure() ? 1 : 0);
      },
      testing::ExitedWithCode(0),
      "");
}
}  // namespace
}  // namespace holoscan::detail
