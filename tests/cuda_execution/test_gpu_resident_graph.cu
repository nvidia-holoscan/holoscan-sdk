// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <cuda/atomic>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/condition.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/lifecycle_control.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/cuda_execution/cuda_green_context_pool.hpp>
#include <holoscan/time/realtime_clock.hpp>
#include "../common/cuda_test_utils.hpp"
#include "cuda_execution/cuda_driver_entry_points.hpp"
#include "gpu_resident_graph_test_support.cuh"
#include "runtime/execution_lane.hpp"
#include "runtime/runtime_cuda_execution_resources.hpp"
#include "runtime/runtime_cuda_graph_region_resources.hpp"
#include "runtime/runtime_gpu_resident_body.hpp"
#include "runtime/runtime_gpu_resident_graph.hpp"
#include "runtime/runtime_gpu_resident_notification.hpp"
#include "runtime/runtime_test_access.hpp"

namespace holoscan::detail {
namespace {
using namespace std::chrono_literals;
int probe_exit_code() {
  const auto* result = testing::UnitTest::GetInstance()->current_test_info()->result();
  for (int i = 0; i < result->total_part_count(); ++i) {
    const auto& part = result->GetTestPartResult(i);
    if (part.failed()) {
      std::fprintf(stderr,
                   "probe assertion: %s:%d: %s\n",
                   part.file_name(),
                   part.line_number(),
                   part.summary());
    }
  }
  return testing::Test::HasFailure() ? 1 : 0;
}

struct alignas(16) TestGate {
  alignas(16) unsigned entered{};
  alignas(16) unsigned release{};
};
__device__ TestGate* active_gate;
__device__ void hold_gate(TestGate* gate) {
  cuda::atomic_ref<unsigned, cuda::thread_scope_system>{gate->entered}.store(
      1U, cuda::memory_order_release);
  const auto beginning = clock64();
  while (cuda::atomic_ref<unsigned, cuda::thread_scope_system>{gate->release}.load(
             cuda::memory_order_acquire) == 0U &&
         clock64() - beginning < 8'000'000'000ULL) {
    __nanosleep(100U);
  }
}
__global__ void gated_error(CUDAConditionResult* result) {
  hold_gate(active_gate);
  result->ready = 1U;
  result->error = 17U;
}
__global__ void gated_body(TestGate* gate) {
  hold_gate(gate);
  ++retired;
}
class MappedTestGate {
 public:
  explicit MappedTestGate(std::unique_ptr<RuntimeGPUResidentGraph>& controller)
      : controller_(controller) {}
  ~MappedTestGate() {
    release();
    if (controller_) {
      controller_->request_stop();
      if (!controller_->quiesce()) {
        // A failed proof cannot release mapped storage still borrowed by device code.
        static_cast<void>(controller_.release());
        return;
      }
    }
    if (host) {
      static_cast<void>(cudaFreeHost(host));
    }
  }
  bool prepare() {
    if (cudaHostAlloc(reinterpret_cast<void**>(&host), sizeof(TestGate), cudaHostAllocMapped) !=
        cudaSuccess) {
      return false;
    }
    std::construct_at(host);
    return cudaHostGetDevicePointer(reinterpret_cast<void**>(&device), host, 0U) == cudaSuccess;
  }
  void release() {
    if (host) {
      std::atomic_ref<unsigned>{host->release}.store(1U, std::memory_order_release);
    }
  }
  bool await_entry() {
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (std::chrono::steady_clock::now() < deadline) {
      if (std::atomic_ref<unsigned>{host->entered}.load(std::memory_order_acquire) != 0U) {
        return true;
      }
      std::this_thread::yield();
    }
    return false;
  }
  TestGate* host{};
  TestGate* device{};

 private:
  std::unique_ptr<RuntimeGPUResidentGraph>& controller_;
};

constexpr std::array<std::int64_t, 1U> kShape{1};
constexpr TensorRepresentation kScalar{.memory_kind = MemoryKind::kCudaDevice,
                                       .dtype = DLDataType{kDLUInt, 32U, 1U},
                                       .rank = 1U,
                                       .strides = TensorStridePolicy::kContiguousOnly};
__global__ void produce(unsigned* output) {
  *output = 42U;
}
__global__ void consume(const unsigned* input) {
  if (*input == 42U) {
    ++retired;
  }
}

class PipelineSource : public Operator<> {
 public:
  explicit PipelineSource(bool cpu, bool periodic = false, std::chrono::nanoseconds period = 500ms)
      : cpu_(cpu), periodic_(periodic), period_(period) {}
  void setup(OperatorSpec& spec) override {
    spec.output(output, "output")
        .max_emits_per_compute(1U)
        .produces_tensor(TensorOutputSpec{.representation = kScalar,
                                          .bounds = tensor_bounds(kShape),
                                          .storage = TensorOutputStorage::kRuntimePool});
    spec.cuda_graph_capture_eligible();
  }
  bool ready() const noexcept { return true; }
  Contract contract() const override {
    auto binding =
        cpu_ ? condition(
                   "ready", &PipelineSource::ready, ConditionOptions{.invocation_budget = 500ms})
             : condition("ready",
                         bind_condition(&readiness),
                         periodic_ ? ConditionOptions{.poll_period = period_} : ConditionOptions{});
    Contract result;
    result.trigger(OnCondition{binding, ConditionFiring::kLevelTriggered});
    result.complete_after(ComputeCalls{.limit = 7U});
    return result;
  }
  expected<void, Error> compute(ExecutionContext& context) override {
    ++callbacks;
    auto loan = output.allocate_tensor(kShape);
    if (!loan) {
      return make_unexpected(std::move(loan.error()));
    }
    auto writer = loan->write(context.cuda_stream());
    if (!writer) {
      return make_unexpected(std::move(writer.error()));
    }
    produce<<<1, 1, 0, context.cuda_stream().get()>>>(static_cast<unsigned*>(writer->data()));
    if (cudaGetLastError() != cudaSuccess) {
      return make_unexpected(Error{ErrorCode::kFailure});
    }
    auto committed = std::move(*writer).commit();
    if (!committed) {
      return committed;
    }
    return output.emit(std::move(*loan));
  }
  static inline std::atomic<unsigned> callbacks{};
  Output<Tensor> output;

 private:
  bool cpu_{};
  bool periodic_{};
  std::chrono::nanoseconds period_;
};
class PipelineSink : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.input(input, "input")
        .queue_depth(1U)
        .expects_tensor(TensorInputSpec{.representation = kScalar});
    spec.cuda_graph_capture_eligible();
  }
  Contract contract() const override { return Contract{}.trigger(OnEach{input}); }
  expected<void, Error> compute(ExecutionContext& context) override {
    auto sample = input.receive();
    if (!sample) {
      return make_unexpected(std::move(sample.error()));
    }
    consume<<<1, 1, 0, context.cuda_stream().get()>>>(
        static_cast<const unsigned*>(sample->data.data()));
    return cudaGetLastError() == cudaSuccess ? expected<void, Error>{}
                                             : make_unexpected(Error{ErrorCode::kFailure});
  }
  Input<Tensor> input;
};

class PipelineForward final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.input(input, "input").queue_depth(1U).expects_tensor({.representation = kScalar});
    spec.output(output, "output")
        .max_emits_per_compute(1U)
        .produces_tensor({.representation = kScalar,
                          .bounds = tensor_bounds(kShape),
                          .storage = TensorOutputStorage::kRuntimePool});
    spec.cuda_graph_capture_eligible();
  }
  Contract contract() const override { return Contract{}.trigger(OnEach{input}); }
  expected<void, Error> compute(ExecutionContext& context) override {
    auto sample = input.receive();
    if (!sample) {
      return make_unexpected(std::move(sample.error()));
    }
    auto loan = output.allocate_tensor(kShape);
    if (!loan) {
      return make_unexpected(std::move(loan.error()));
    }
    auto writer = loan->write(context.cuda_stream());
    if (!writer) {
      return make_unexpected(std::move(writer.error()));
    }
    if (cudaMemcpyAsync(writer->data(),
                        sample->data.data(),
                        sizeof(unsigned),
                        cudaMemcpyDeviceToDevice,
                        context.cuda_stream().get()) != cudaSuccess) {
      return make_unexpected(Error{ErrorCode::kFailure});
    }
    if (auto committed = std::move(*writer).commit(); !committed) {
      return committed;
    }
    return output.emit(std::move(*loan));
  }
  Input<Tensor> input;
  Output<Tensor> output;
};

void unregistered_source_kernel(CUDAConditionResult*) {}
class UnregisteredConditionSource final : public PipelineSource {
 public:
  UnregisteredConditionSource() : PipelineSource(false) {}
  Contract contract() const override {
    return Contract{}.trigger(
        OnCondition{condition("unregistered-ready", bind_condition(&unregistered_source_kernel)),
                    ConditionFiring::kLevelTriggered});
  }
};

class UnsupportedBodySource final : public PipelineSource {
 public:
  UnsupportedBodySource() : PipelineSource(false) {}
  expected<void, Error> compute(ExecutionContext& context) override {
    auto result = PipelineSource::compute(context);
    if (!result) {
      return result;
    }
    const auto status = cudaLaunchHostFunc(context.cuda_stream().get(), +[](void*) {}, nullptr);
    return status == cudaSuccess ? expected<void, Error>{}
                                 : make_unexpected(Error{ErrorCode::kFailure});
  }
};

class ContinuingCPUSource final : public Operator<> {
 public:
  Contract contract() const override { return Contract{}.trigger(OnClock{.period = 1ms}); }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }
};

struct CPUPeerLifecycleCounts {
  std::atomic<unsigned> starts{};
  std::atomic<unsigned> stops{};
  std::atomic<unsigned> finish_request{};
};
class RestartableCPUPeer final : public Operator<> {
 public:
  explicit RestartableCPUPeer(std::shared_ptr<CPUPeerLifecycleCounts> counts)
      : counts_(std::move(counts)) {}
  void start() override { ++counts_->starts; }
  void stop() override { ++counts_->stops; }
  Contract contract() const override { return Contract{}.trigger(OnClock{.period = 1ms}); }
  expected<void, Error> compute(ExecutionContext& context) override {
    const auto request = counts_->finish_request.exchange(0U);
    if (request == 1U) {
      context.request_stop();
    }
    if (request == 2U) {
      context.request_completion();
    }
    return {};
  }

 private:
  std::shared_ptr<CPUPeerLifecycleCounts> counts_;
};

struct PeerGate {
  std::atomic_bool entered{};
  std::atomic_bool released{};
  void release() {
    released.store(true);
    released.notify_all();
  }
};
class HeldCPUPeer final : public Operator<> {
 public:
  explicit HeldCPUPeer(std::shared_ptr<PeerGate> gate) : gate_(std::move(gate)) {}
  Contract contract() const override { return Contract{}.trigger(OnClock{.period = 1ms}); }
  expected<void, Error> compute(ExecutionContext&) override {
    gate_->entered.store(true);
    while (!gate_->released.load()) {
      gate_->released.wait(false);
    }
    return {};
  }

 private:
  std::shared_ptr<PeerGate> gate_;
};

class SeededCPUPeer final : public Operator<> {
 public:
  explicit SeededCPUPeer(std::shared_ptr<std::atomic_uint> calls) : calls_(std::move(calls)) {}
  void setup(OperatorSpec& spec) override {
    spec.notification_source(ready_, "ready").capacity(1U);
  }
  Contract contract() const override {
    return Contract{}.trigger(OnNotified{ready_}).allow_continuation().seed_on_run_start();
  }
  expected<void, Error> compute(ExecutionContext& context) override {
    calls_->fetch_add(1U, std::memory_order_release);
    return context.complete_work_item();
  }

 private:
  std::shared_ptr<std::atomic_uint> calls_;
  NotificationSource ready_;
};

class SeedAfterGPULaunchClock final : public Clock {
 public:
  explicit SeedAfterGPULaunchClock(std::shared_ptr<RuntimeCudaExecutionTestControl> control)
      : control_(std::move(control)) {}
  double time() const override { return timestamp_to_time(timestamp()); }
  std::int64_t timestamp() const override {
    if (control_->visits() == 0U) {
      return 0;
    }
    std::unique_lock lock{mutex_};
    entered_ = true;
    condition_.notify_all();
    if (!condition_.wait_for(lock, 10s, [this] { return released_; })) {
      throw std::runtime_error("seed_clock_barrier_timeout");
    }
    throw std::runtime_error("seed_clock_failure_after_gpu_launch");
  }
  expected<void, Error> sleep_for(std::int64_t) override { return {}; }
  expected<void, Error> sleep_until(std::int64_t) override { return {}; }
  bool await_entry() {
    std::unique_lock lock{mutex_};
    return condition_.wait_for(lock, 5s, [this] { return entered_; });
  }
  void release() {
    std::lock_guard lock{mutex_};
    released_ = true;
    condition_.notify_all();
  }

 private:
  std::shared_ptr<RuntimeCudaExecutionTestControl> control_;
  mutable std::mutex mutex_;
  mutable std::condition_variable condition_;
  mutable bool entered_{};
  bool released_{};
};

ExecutionPlan gpu_with_seeded_cpu_peer(std::shared_ptr<std::atomic_uint> calls,
                                       std::shared_ptr<Clock> clock) {
  Graph graph{"gpu-with-seeded-cpu"};
  graph.set_default_clock(graph.bind_shared_clock("clock", std::move(clock)));
  auto source = graph.op<PipelineSource>("source", false);
  auto sink = graph.op<PipelineSink>("sink");
  auto peer = graph.op<SeededCPUPeer>("peer", std::move(calls));
  graph.add_flow(source->output, sink->input, {.queue_depth = 1U});
  graph.partition("pipeline").add(source, sink);
  graph.partition("cpu").add(peer);
  graph.region("capture").add(source).add(sink).constrain(RegionConstraint::cuda_graph());
  CompileOptions options;
  options.deployment.bind_thread_placement("pipeline", {.wake_mode = WakeMode::kBusyPoll});
  options.deployment.bind_tensor_output_device({"source", "output", DeviceId{0}});
  return compile(graph, options);
}

// REQ: RUNTIME-113
// REQ: RUNTIME-112
TEST_F(GPUResidentGraphTest, RejectsHostNodeNestedInChildGraph) {
  struct Child {
    cudaGraph_t handle{};
    ~Child() {
      if (handle) {
        static_cast<void>(cudaGraphDestroy(handle));
      }
    }
  } child;
  ASSERT_EQ(cudaGraphCreate(&child.handle, 0U), cudaSuccess);
  cudaHostNodeParams parameters{};
  parameters.fn = +[](void*) {};
  cudaGraphNode_t host{}, nested{};
  ASSERT_EQ(cudaGraphAddHostNode(&host, child.handle, nullptr, 0U, &parameters), cudaSuccess);
  ASSERT_EQ(cudaGraphAddChildGraphNode(&nested, body, nullptr, 0U, child.handle), cudaSuccess);
  auto result = RuntimeGPUResidentGraph::create(body, &readiness, "frame-ready", 1U);
  ASSERT_FALSE(result);
  EXPECT_EQ(result.error().code, ErrorCode::kNotSupported);
  EXPECT_NE(result.error().message.find("conditional body"), std::string::npos);
}

// REQ: RUNTIME-112
// REQ: RUNTIME-113
TEST_F(GPUResidentGraphTest, AcceptsNestedEmptyAndMemsetBody) {
  struct Storage {
    void* data{};
    cudaGraph_t child{};
    ~Storage() {
      if (child) {
        static_cast<void>(cudaGraphDestroy(child));
      }
      if (data) {
        static_cast<void>(cudaFree(data));
      }
    }
  } storage;
  ASSERT_EQ(cudaMalloc(&storage.data, 8U), cudaSuccess);
  ASSERT_EQ(cudaGraphCreate(&storage.child, 0U), cudaSuccess);
  cudaGraphNode_t empty{}, cleared{}, nested{};
  ASSERT_EQ(cudaGraphAddEmptyNode(&empty, storage.child, nullptr, 0U), cudaSuccess);
  cudaMemsetParams reset{};
  reset.dst = storage.data;
  reset.elementSize = 4U;
  reset.width = 2U;
  reset.height = 1U;
  ASSERT_EQ(cudaGraphAddMemsetNode(&cleared, storage.child, &empty, 1U, &reset), cudaSuccess);
  ASSERT_EQ(cudaGraphAddChildGraphNode(&nested, body, nullptr, 0U, storage.child), cudaSuccess);
  create(1U);
  owner.reset();
}

// REQ: RUNTIME-113
// REQ: RUNTIME-112
TEST_F(GPUResidentGraphTest, RejectsHostTransfersAndEventNodesBeforeConditionalInstantiation) {
  struct Storage {
    void* device{};
    void* host{};
    cudaEvent_t event{};
    cudaGraph_t graph{};
    ~Storage() {
      if (graph) {
        static_cast<void>(cudaGraphDestroy(graph));
      }
      if (event) {
        static_cast<void>(cudaEventDestroy(event));
      }
      if (device) {
        static_cast<void>(cudaFree(device));
      }
      if (host) {
        static_cast<void>(cudaFreeHost(host));
      }
    }
  } storage;
  ASSERT_EQ(cudaMalloc(&storage.device, sizeof(unsigned)), cudaSuccess);
  ASSERT_EQ(cudaMallocHost(&storage.host, sizeof(unsigned)), cudaSuccess);
  ASSERT_EQ(cudaEventCreateWithFlags(&storage.event, cudaEventDisableTiming), cudaSuccess);
  for (unsigned scenario = 0; scenario != 5; ++scenario) {
    SCOPED_TRACE(scenario);
    ASSERT_EQ(cudaGraphCreate(&storage.graph, 0U), cudaSuccess);
    cudaGraphNode_t node{};
    if (scenario < 2) {
      ASSERT_EQ(
          cudaGraphAddMemcpyNode1D(&node,
                                   storage.graph,
                                   nullptr,
                                   0U,
                                   scenario == 0 ? storage.device : storage.host,
                                   scenario == 0 ? storage.host : storage.device,
                                   sizeof(unsigned),
                                   scenario == 0 ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost),
          cudaSuccess);
    } else if (scenario == 2) {
      ASSERT_EQ(cudaGraphAddEventRecordNode(&node, storage.graph, nullptr, 0U, storage.event),
                cudaSuccess);
    } else if (scenario == 3) {
      ASSERT_EQ(cudaGraphAddEventWaitNode(&node, storage.graph, nullptr, 0U, storage.event),
                cudaSuccess);
    } else {
      cudaMemAllocNodeParams allocation{};
      allocation.poolProps.allocType = cudaMemAllocationTypePinned;
      allocation.poolProps.location.type = cudaMemLocationTypeDevice;
      allocation.poolProps.location.id = 0;
      allocation.bytesize = sizeof(unsigned);
      ASSERT_EQ(cudaGraphAddMemAllocNode(&node, storage.graph, nullptr, 0U, &allocation),
                cudaSuccess);
      cudaGraphNode_t released{};
      ASSERT_EQ(cudaGraphAddMemFreeNode(&released, storage.graph, &node, 1U, allocation.dptr),
                cudaSuccess);
    }
    auto result = RuntimeGPUResidentGraph::create(storage.graph, &readiness, "frame-ready", 1U);
    ASSERT_FALSE(result);
    EXPECT_EQ(result.error().code, ErrorCode::kNotSupported);
    EXPECT_NE(result.error().message.find("conditional body"), std::string::npos);
    // Key assertion: unsupported node types are unrelated to driver-copy policy.
    EXPECT_EQ(result.error().message.find("NVIDIA driver release:"), std::string::npos);
    EXPECT_EQ(result.error().message.find("CUDA driver API version:"), std::string::npos);
    ASSERT_EQ(cudaGraphDestroy(storage.graph), cudaSuccess);
    storage.graph = nullptr;
  }
  // Every rejection happened before a device claim; a valid controller is still admitted.
  create(1U);
}

// REQ: RUNTIME-113
// REQ: RUNTIME-112
TEST_F(GPUResidentGraphTest, CapabilityProbeFailureIsAnErrorAndLeavesNoDeviceClaim) {
  auto injected = std::make_shared<RuntimeCudaExecutionTestControl>(
      RuntimeCudaExecutionFailurePoint::kGPUResidentMappedHostProbe);
  auto result = RuntimeGPUResidentGraph::create(body, &readiness, "frame-ready", 1U, injected);
  ASSERT_FALSE(result);
  EXPECT_EQ(result.error().code, ErrorCode::kFailure);
  EXPECT_NE(result.error().message.find("cudaDeviceGetAttribute"), std::string::npos);
  EXPECT_NE(result.error().message.find("cudaErrorUnknown"), std::string::npos);
  EXPECT_EQ(injected->visits(), 1U);
  create(1U);
}

// REQ: RUNTIME-111
TEST_F(GPUResidentGraphTest, RepeatedLevelReadyRetiresTheFiniteCountWithOneSubmission) {
  create(7U);
  if (!owner) {
    return;
  }
  unsigned one{1};
  ASSERT_EQ(publish_available(one), cudaSuccess);
  ASSERT_TRUE(owner->start(stream));
  EXPECT_FALSE(owner->start(stream));
  ASSERT_TRUE(await_terminal());
  auto value = owner->observe();
  ASSERT_TRUE(value);
  ASSERT_TRUE(value->has_value());
  EXPECT_TRUE(**value);
  EXPECT_EQ(owner->completed(), 7U);
  unsigned count{};
  ASSERT_EQ(cudaMemcpyFromSymbol(&count, retired, sizeof(count)), cudaSuccess);
  EXPECT_EQ(count, 7U);
  ASSERT_EQ(cudaMemcpyFromSymbol(&count, observations, sizeof(count)), cudaSuccess);
  EXPECT_EQ(count, 7U);
}

// REQ: RUNTIME-111
TEST_F(GPUResidentGraphTest, IdleStopUsesAnIndependentControlPathAndExecutesNoBody) {
  create(std::nullopt);
  if (!owner) {
    return;
  }
  ASSERT_TRUE(owner->start(stream));
  auto pending = owner->observe();
  ASSERT_TRUE(pending);
  EXPECT_FALSE(pending->has_value());
  owner->request_stop();
  ASSERT_TRUE(owner->quiesce());
  EXPECT_EQ(owner->completed(), 0U);
  unsigned count{};
  ASSERT_EQ(cudaMemcpyFromSymbol(&count, retired, sizeof(count)), cudaSuccess);
  EXPECT_EQ(count, 0U);
}

// REQ: RUNTIME-111
TEST_F(GPUResidentGraphTest, DeviceErrorTerminatesWithoutAcceptingWork) {
  create(std::nullopt);
  if (!owner) {
    return;
  }
  unsigned error{17U};
  ASSERT_EQ(cudaMemcpyToSymbol(device_error, &error, sizeof(error)), cudaSuccess);
  ASSERT_TRUE(owner->start(stream));
  ASSERT_TRUE(await_terminal());
  auto failed = owner->observe();
  ASSERT_FALSE(failed);
  EXPECT_EQ(failed.error().code, ErrorCode::kFailure);
  EXPECT_NE(failed.error().message.find("frame-ready"), std::string::npos);
  EXPECT_NE(failed.error().message.find("17"), std::string::npos);
  EXPECT_EQ(owner->completed(), 0U);
}

// REQ: RUNTIME-111
TEST_F(GPUResidentGraphTest, ConditionErrorOutranksStopWhileCheckIsInFlight) {
  MappedTestGate gate{owner};
  ASSERT_TRUE(gate.prepare());
  ASSERT_EQ(cudaMemcpyToSymbol(active_gate, &gate.device, sizeof(gate.device)), cudaSuccess);
  auto created = RuntimeGPUResidentGraph::create(body, &gated_error, "frame-ready", std::nullopt);
  ASSERT_TRUE(created) << created.error().message;
  owner = std::move(*created);
  ASSERT_TRUE(owner->start(stream));
  const bool entered = gate.await_entry();
  owner->request_stop();
  gate.release();
  ASSERT_TRUE(owner->quiesce());
  EXPECT_TRUE(entered);
  const auto result = owner->observe();
  ASSERT_FALSE(result);
  EXPECT_EQ(result.error().code, ErrorCode::kFailure);
  EXPECT_NE(result.error().message.find("17"), std::string::npos);
  EXPECT_EQ(owner->completed(), 0U);
  owner.reset();
}

// REQ: RUNTIME-111
TEST_F(GPUResidentGraphTest, StopAfterAcceptanceRetiresExactlyTheInFlightBody) {
  MappedTestGate gate{owner};
  ASSERT_TRUE(gate.prepare());
  ASSERT_EQ(cudaGraphDestroy(body), cudaSuccess);
  body = nullptr;
  ASSERT_EQ(cudaGraphCreate(&body, 0U), cudaSuccess);
  cudaKernelNodeParams parameters{};
  parameters.func = reinterpret_cast<void*>(gated_body);
  parameters.gridDim = dim3{1};
  parameters.blockDim = dim3{1};
  void* arguments[]{&gate.device};
  parameters.kernelParams = arguments;
  cudaGraphNode_t node{};
  ASSERT_EQ(cudaGraphAddKernelNode(&node, body, nullptr, 0U, &parameters), cudaSuccess);
  unsigned one{1U};
  ASSERT_EQ(publish_available(one), cudaSuccess);
  create(std::nullopt);
  if (!owner) {
    return;
  }
  ASSERT_TRUE(owner->start(stream));
  const bool entered = gate.await_entry();
  owner->request_stop();
  gate.release();
  ASSERT_TRUE(owner->quiesce());
  EXPECT_TRUE(entered);
  EXPECT_TRUE(owner->observe());
  EXPECT_EQ(owner->completed(), 1U);
  owner.reset();
}

// REQ: RUNTIME-111
TEST_F(GPUResidentGraphTest, InvalidReadyAndMaximumApplicationErrorRemainDistinct) {
  for (bool malformed : {true, false}) {
    unsigned value = malformed ? 2U : 1U;
    unsigned error = malformed ? 0U : 0xffffffffU;
    ASSERT_EQ(publish_available(value), cudaSuccess);
    ASSERT_EQ(cudaMemcpyToSymbol(device_error, &error, sizeof(error)), cudaSuccess);
    create(std::nullopt);
    if (!owner) {
      return;
    }
    ASSERT_TRUE(owner->start(stream));
    ASSERT_TRUE(await_terminal());
    const auto result = owner->observe();
    ASSERT_FALSE(result);
    EXPECT_EQ(result.error().code, malformed ? ErrorCode::kProtocolError : ErrorCode::kFailure);
    EXPECT_NE(result.error().message.find(malformed ? "ready must be 0 or 1" : "4294967295"),
              std::string::npos);
    EXPECT_EQ(owner->completed(), 0U);
    owner.reset();
  }
}

// REQ: RUNTIME-113
// REQ: RUNTIME-112
TEST_F(GPUResidentGraphTest, MissingControllerImageExplainsArchitectureAndLeavesNoDeviceClaim) {
  auto control = std::make_shared<RuntimeCudaExecutionTestControl>(
      RuntimeCudaExecutionFailurePoint::kGPUResidentControllerKernelUnavailable);
  const auto rejected =
      RuntimeGPUResidentGraph::create(body, &readiness, "missing-image", 0U, control);
  ASSERT_FALSE(rejected);
  EXPECT_EQ(rejected.error().code, ErrorCode::kFailure);
  EXPECT_NE(rejected.error().message.find("controller kernel unavailable"), std::string::npos);
  EXPECT_NE(rejected.error().message.find("PTX"), std::string::npos);
  EXPECT_EQ(control->visits(), 1U);
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  auto successor = RuntimeGPUResidentGraph::create(body, &readiness, "successor", 0U);
  ASSERT_TRUE(successor) << successor.error().message;
  EXPECT_TRUE((*successor)->shutdown());
  (*successor)->request_stop();
  EXPECT_TRUE((*successor)->shutdown());
}

// REQ: RUNTIME-110
TEST_F(GPUResidentGraphTest, NativeReleaseFailureRetainsClaimUntilCheckedShutdownSucceeds) {
  for (auto point : {RuntimeCudaExecutionFailurePoint::kGPUResidentExecDestroy,
                     RuntimeCudaExecutionFailurePoint::kGPUResidentGraphDestroy,
                     RuntimeCudaExecutionFailurePoint::kGPUResidentEventDestroy,
                     RuntimeCudaExecutionFailurePoint::kGPUResidentResultFree,
                     RuntimeCudaExecutionFailurePoint::kGPUResidentControlFree}) {
    auto control = std::make_shared<RuntimeCudaExecutionTestControl>(point);
    auto created = RuntimeGPUResidentGraph::create(body, &readiness, "release-proof", 0U, control);
    ASSERT_TRUE(created) << created.error().message;
    owner = std::move(*created);
    const auto released = owner->shutdown();
    ASSERT_FALSE(released);
    EXPECT_EQ(released.error().code, ErrorCode::kFailure);
    EXPECT_EQ(control->visits(), 1U);
    const auto conflicting = RuntimeGPUResidentGraph::create(body, &readiness, "peer", 0U);
    ASSERT_FALSE(conflicting);
    EXPECT_EQ(conflicting.error().code, ErrorCode::kNotSupported);
    EXPECT_NE(conflicting.error().message.find("already owns this device"), std::string::npos);
    EXPECT_TRUE(owner->shutdown());
    owner->request_stop();  // shutdown leaves stop publication harmless
    EXPECT_TRUE(owner->shutdown());
    owner.reset();
    auto reused = RuntimeGPUResidentGraph::create(body, &readiness, "reused", 0U);
    ASSERT_TRUE(reused) << reused.error().message;
  }
}

// REQ: RUNTIME-111
TEST_F(GPUResidentGraphTest, ZeroLimitExecutesNeitherObservationNorBody) {
  create(0U);
  if (!owner) {
    return;
  }
  ASSERT_TRUE(owner->start(stream));
  ASSERT_TRUE(await_terminal());
  EXPECT_EQ(owner->completed(), 0U);
  unsigned count{};
  ASSERT_EQ(cudaMemcpyFromSymbol(&count, observations, sizeof(count)), cudaSuccess);
  EXPECT_EQ(count, 0U);
}

void verify_public_completion(bool continuing_peer, bool stop_while_idle = false) {
  holoscan::test::UniqueCudaStream producer;
  ASSERT_EQ(holoscan::test::create_non_blocking_cuda_stream(producer), cudaSuccess);
  Graph graph{"camera-start-order"};
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  auto source = graph.op<PipelineSource>("source", false);
  auto sink = graph.op<PipelineSink>("sink");
  graph.add_flow(source->output, sink->input, ConnectionOptions{.queue_depth = 1U});
  graph.partition("pipeline").add(source, sink);
  graph.region("capture").add(source).add(sink).constrain(RegionConstraint::cuda_graph());
  if (continuing_peer) {
    auto peer = graph.op<ContinuingCPUSource>("cpu-peer");
    graph.partition("cpu-peer").add(peer);
  }
  CompileOptions options;
  options.deployment.bind_thread_placement("pipeline",
                                           ThreadPlacement{.wake_mode = WakeMode::kBusyPoll});
  options.deployment.bind_tensor_output_device({"source", "output", DeviceId{0}});
  auto plan = compile(graph, options);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto counters = std::make_shared<RuntimePhaseCounters>();
  plan = RuntimeTestPlanAccess::with_phase_counters(plan, counters);
  PipelineSource::callbacks = 0U;
  auto session = run_async(plan);
  auto status = session.partition("pipeline").gpu_resident();
  auto waiter = std::async(std::launch::async, [status] { return status.wait_until_running(); });
  const bool resolved = waiter.wait_for(5s) == std::future_status::ready;
  if (!resolved) {
    session.request_stop();
  }
  auto started = waiter.get();
  ASSERT_TRUE(resolved);
  if (started) {
    EXPECT_TRUE(status.is_running());
  } else {
    EXPECT_EQ(started.error().code, ErrorCode::kNotSupported);
    EXPECT_FALSE(status.is_running());
  }
  if (!started && continuing_peer) {
    session.request_stop();
    session.wait();
    GTEST_SKIP() << "This integration case requires actual GPU-resident selection: "
                 << started.error().message;
  }
  unsigned count{};
  ASSERT_EQ(cudaMemcpyFromSymbol(&count, retired, sizeof(count)), cudaSuccess);
  EXPECT_EQ(count, 0U);  // No frame was produced while startup captured and launched the graph.
  EXPECT_EQ(PipelineSource::callbacks.load(), 1U);
  if (stop_while_idle) {
    session.request_stop();
    ASSERT_TRUE(session.wait_for(5s));
    session.wait();
    EXPECT_EQ(session.termination(), RunTermination::kStopped);
    EXPECT_FALSE(status.is_running());
    ASSERT_EQ(cudaMemcpyFromSymbol(&count, retired, sizeof(count)), cudaSuccess);
    EXPECT_EQ(count, 0U);
    return;
  }
  const auto idle_parks = [&] {
    return counters
        ->snapshot()[RuntimePhaseCounters::index(RuntimePhaseCounter::kGPUResidentLaneIdleParks)];
  };
  const auto before_completion = idle_parks();
  unsigned one{1};
  ASSERT_EQ(publish_available(producer.get(), one), cudaSuccess);  // Start production.
  bool completed{};
  if (continuing_peer) {
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    do {
      completed = !status.is_running();
      if (completed) {
        break;
      }
      std::this_thread::yield();
    } while (std::chrono::steady_clock::now() < deadline);
    EXPECT_FALSE(session.wait_for(10ms));
    EXPECT_EQ(status.wait_until_running().error().code, ErrorCode::kClosed);
    while (idle_parks() <= before_completion && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(1ms);
    }
    EXPECT_GT(idle_parks(), before_completion);
    std::this_thread::sleep_for(5ms);
    const auto parked = idle_parks();
    std::this_thread::sleep_for(20ms);
    EXPECT_EQ(idle_parks(), parked);  // completed GPU lane stays asleep while its CPU peer runs
    session.request_stop();
  } else {
    completed = session.wait_for(5s);
  }
  if (!completed) {
    session.request_stop();
  }
  session.wait();
  EXPECT_TRUE(completed);
  EXPECT_EQ(session.termination(),
            continuing_peer ? RunTermination::kStopped : RunTermination::kCompleted);
  EXPECT_FALSE(status.is_running());
  ASSERT_EQ(cudaMemcpyFromSymbol(&count, retired, sizeof(count)), cudaSuccess);
  EXPECT_EQ(count, 7U);
}

// REQ: RUNTIME-111
TEST_F(GPUResidentGraphTest, ApplicationEnablesProductionOnlyAfterPartitionLaunch) {
  verify_public_completion(false);
}

// REQ: RUNTIME-109
// REQ: RUNTIME-111
TEST_F(GPUResidentGraphTest, FinitePartitionClosesStatusWhileCPUPeerContinues) {
  verify_public_completion(true);
}

// REQ: RUNTIME-110
// REQ: RUNTIME-111
TEST_F(GPUResidentGraphTest, CPUPeerRestartLeavesTheGPUResidentGraphRunning) {
  auto counts = std::make_shared<CPUPeerLifecycleCounts>();
  Graph graph{"resident-with-restartable-cpu-peer"};
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  auto source = graph.op<PipelineSource>("source", false);
  auto sink = graph.op<PipelineSink>("sink");
  auto peer = graph.op<RestartableCPUPeer>("peer", counts);
  graph.add_flow(source->output, sink->input, {.queue_depth = 1U});
  graph.partition("pipeline").add(source, sink);
  graph.partition("cpu-peer").add(peer);
  graph.region("capture").add(source).add(sink).constrain(RegionConstraint::cuda_graph());
  graph.lifecycle().allow_external_restart(peer);
  CompileOptions options;
  options.lifecycle_transactions = LifecycleTransactionOptions{.max_pending_requests = 64U,
                                                               .max_pending_transactions = 64U,
                                                               .max_receipts = 128U,
                                                               .max_fenced_operators = 64U,
                                                               .max_candidate_generations = 64U,
                                                               .max_events = 1024U,
                                                               .max_audit_records = 128U,
                                                               .max_quiesce_records = 256U,
                                                               .max_rollback_records = 256U};
  options.deployment.bind_thread_placement("pipeline", {.wake_mode = WakeMode::kBusyPoll});
  options.deployment.bind_tensor_output_device({"source", "output", DeviceId{0}});
  auto plan = compile(graph, options);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto counters = std::make_shared<RuntimePhaseCounters>();
  auto launches = std::make_shared<RuntimeCudaExecutionTestControl>(
      RuntimeCudaExecutionFailurePoint::kGPUResidentLaunch, 999U);
  plan = RuntimeTestPlanAccess::with_phase_counters(plan, counters);
  plan = RuntimeTestPlanAccess::with_cuda_execution_test_control(plan, launches);
  const auto target = std::ranges::find_if(plan.lifecycle_restart_targets(), [](const auto& row) {
    return row.external_control_allowed;
  });
  ASSERT_NE(target, plan.lifecycle_restart_targets().end());
  PipelineSource::callbacks = 0U;
  auto session = run_async(plan);
  auto status = session.partition("pipeline").gpu_resident();
  const auto started = status.wait_until_running();
  if (!started && started.error().code == ErrorCode::kNotSupported) {
    session.request_stop();
    session.wait();
    GTEST_SKIP() << started.error().message;
  }
  ASSERT_TRUE(started);
  ASSERT_EQ(counts->starts.load(), 1U);
  auto run_target = session.operator_ref(target->target);
  ASSERT_TRUE(run_target);
  const std::array targets{*run_target};
  constexpr std::array stages{LifecycleStage::kStart};
  auto control =
      session.lifecycle_control({.allowed_targets = targets, .allowed_from_stages = stages});
  ASSERT_TRUE(control);
  const auto* retained_plan = ExecutionPlanAccess::state(plan);
  const auto runner = std::ranges::find(retained_plan->partition_runners,
                                        session.partition("pipeline").id(),
                                        &PartitionRunnerPlanRecord::partition);
  ASSERT_NE(runner, retained_plan->partition_runners.end());
  const auto index = static_cast<std::size_t>(runner - retained_plan->partition_runners.begin());
  const auto before_park = counters->partition_snapshot()[index];
  for (unsigned attempt = 0; attempt != 2; ++attempt) {
    auto receipt = control->request_restart(*run_target, {.from_stage = LifecycleStage::kStart});
    ASSERT_TRUE(receipt);
    auto completed = control->await(*receipt, 5s);
    ASSERT_TRUE(completed);
    EXPECT_EQ(completed->state, LifecycleTransactionState::kPublished);
    EXPECT_EQ(counts->starts.load(), attempt + 2U);
    EXPECT_EQ(counts->stops.load(), attempt + 1U);
    EXPECT_TRUE(status.is_running());
    EXPECT_EQ(PipelineSource::callbacks.load(), 1U);  // The GPU graph was not recaptured.
    EXPECT_EQ(launches->visits(), 1U);                // It was not relaunched either.
  }
  const auto park_deadline = std::chrono::steady_clock::now() + 5s;
  bool stable_park{};
  do {
    const auto begin = counters->partition_snapshot()[index];
    std::this_thread::sleep_for(
        200ms);  // Measure a quiet window after pending control wakes drain.
    const auto end = counters->partition_snapshot()[index];
    stable_park = end[RuntimePhaseCounters::index(RuntimePartitionCounter::kLongParks)] >
                  before_park[RuntimePhaseCounters::index(RuntimePartitionCounter::kLongParks)];
    for (const auto counter : {RuntimePartitionCounter::kWaits,
                               RuntimePartitionCounter::kLongParks,
                               RuntimePartitionCounter::kReadinessScans}) {
      stable_park &=
          end[RuntimePhaseCounters::index(counter)] == begin[RuntimePhaseCounters::index(counter)];
    }
  } while (!stable_park && std::chrono::steady_clock::now() < park_deadline);
  EXPECT_TRUE(stable_park) << "GPU owner did not return to a stable OS wait after CPU restarts";
  // The original graph still processes data after both CPU-only restart transactions.
  unsigned one{1U};
  ASSERT_EQ(publish_available(one), cudaSuccess);
  const auto deadline = std::chrono::steady_clock::now() + 5s;
  while (status.is_running() && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(1ms);
  }
  EXPECT_FALSE(status.is_running());
  unsigned count{};
  ASSERT_EQ(cudaMemcpyFromSymbol(&count, retired, sizeof(count)), cudaSuccess);
  EXPECT_EQ(count, 7U);
  session.request_stop();
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kStopped);
}

// REQ: RUNTIME-110
// REQ: RUNTIME-111
TEST_F(GPUResidentGraphTest, CPUPeerStopAndRequestedCompletionWakeTheGPUOwner) {
  for (const unsigned request : {1U, 2U}) {
    SCOPED_TRACE(request);
    auto counts = std::make_shared<CPUPeerLifecycleCounts>();
    Graph graph{"resident-with-cpu-termination"};
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    auto source = graph.op<PipelineSource>("source", false);
    auto sink = graph.op<PipelineSink>("sink");
    auto peer = graph.op<RestartableCPUPeer>("peer", counts);
    graph.add_flow(source->output, sink->input, {.queue_depth = 1U});
    graph.partition("pipeline").add(source, sink);
    graph.partition("cpu-peer").add(peer);
    graph.region("capture").add(source).add(sink).constrain(RegionConstraint::cuda_graph());
    CompileOptions options;
    options.deployment.bind_thread_placement("pipeline", {.wake_mode = WakeMode::kBusyPoll});
    options.deployment.bind_tensor_output_device({"source", "output", DeviceId{0}});
    const auto plan = compile(graph, options);
    ASSERT_TRUE(plan.ok()) << plan.json();
    auto session = run_async(plan);
    auto status = session.partition("pipeline").gpu_resident();
    const auto started = status.wait_until_running();
    if (!started && started.error().code == ErrorCode::kNotSupported) {
      session.request_stop();
      session.wait();
      GTEST_SKIP() << started.error().message;
    }
    ASSERT_TRUE(started);
    counts->finish_request.store(request);
    const bool finished = session.wait_for(5s);
    if (!finished) {
      session.request_stop();
    }
    session.wait();
    EXPECT_TRUE(finished);
    EXPECT_EQ(session.termination(),
              request == 1U ? RunTermination::kStopped : RunTermination::kRequestedCompleted);
    EXPECT_FALSE(status.is_running());
    unsigned count{};
    ASSERT_EQ(cudaMemcpyFromSymbol(&count, retired, sizeof(count)), cudaSuccess);
    EXPECT_EQ(count, 0U);  // CPU termination woke an idle graph without manufacturing a frame.
  }
}

// REQ: RUNTIME-110
TEST_F(GPUResidentGraphTest, WorkerStopClosesGPUResidentPartitionAlongsideCPUPeer) {
  verify_public_completion(true, true);
}

__global__ void fault_readiness(CUDAConditionResult* result) {
  result->ready = cuda::atomic_ref<unsigned, cuda::thread_scope_system>{active_gate->release}.load(
      cuda::memory_order_acquire);
}
__global__ void terminal_device_fault() {
  asm("trap;");
}
// REQ: RUNTIME-111
TEST_F(GPUResidentGraphTest, NativeDeviceFailureWakesParkedOwnerWithoutPolling) {
  // A fatal CUDA error poisons its context. Re-execute the probe in a child and retain native
  // owners until process exit; the parent and later tests keep a usable device context.
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(
      {
        const auto probe = [&] {
          cudaGraphNode_t node{};
          std::size_t count{1U};
          ASSERT_EQ(cudaGraphGetNodes(body, &node, &count), cudaSuccess);
          ASSERT_EQ(count, 1U);
          cudaKernelNodeParams parameters{};
          parameters.func = reinterpret_cast<void*>(terminal_device_fault);
          parameters.gridDim = dim3{1};
          parameters.blockDim = dim3{1};
          ASSERT_EQ(cudaGraphKernelNodeSetParams(node, &parameters), cudaSuccess);
          MappedTestGate gate{owner};
          ASSERT_TRUE(gate.prepare());
          ASSERT_EQ(cudaMemcpyToSymbol(active_gate, &gate.device, sizeof(gate.device)),
                    cudaSuccess);
          auto created =
              RuntimeGPUResidentGraph::create(body, &fault_readiness, "native-fault", 1U);
          ASSERT_TRUE(created) << created.error().message;
          owner = std::move(*created);
          RuntimeWakeState wake;
          auto registered = owner->bind_terminal_wake(wake);
          ASSERT_TRUE(owner->start(stream));
          gate.release();  // CPU-only publication after terminal notification is installed
          EXPECT_TRUE(wake.wait_until_blocking(std::chrono::steady_clock::now() + 5s));
          const auto observed = owner->observe();
          ASSERT_FALSE(observed);
          EXPECT_EQ(observed.error().code, ErrorCode::kFailure);
          EXPECT_FALSE(observed.error().message.empty());
        };
        probe();
        std::fflush(stdout);
        std::_Exit(probe_exit_code());
      },
      testing::ExitedWithCode(0),
      "");
}

class TrappingPipelineSink final : public PipelineSink {
 public:
  expected<void, Error> compute(ExecutionContext& context) override {
    const auto result = PipelineSink::compute(context);
    if (!result) {
      return result;
    }
    terminal_device_fault<<<1, 1, 0, context.cuda_stream().get()>>>();
    return {};
  }
};
// REQ: RUNTIME-111
// REQ: RUNTIME-110
TEST_F(GPUResidentGraphTest, SessionNativeFaultWakesOwnerAndRetainsContextWideFailure) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  for (const bool peer_fault : {false, true}) {
    EXPECT_EXIT(
        ([&] {
          const auto probe = [&] {
            cudaFuncAttributes attributes{};
            ASSERT_EQ(cudaFuncGetAttributes(&attributes, terminal_device_fault), cudaSuccess);
            cudaStream_t peer{};
            ASSERT_EQ(cudaStreamCreateWithFlags(&peer, cudaStreamNonBlocking), cudaSuccess);
            Graph graph{"session-native-fault"};
            graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
            auto source = graph.op<PipelineSource>("source", false);
            CompileOptions options;
            options.deployment.bind_thread_placement("pipeline",
                                                     {.wake_mode = WakeMode::kBusyPoll});
            options.deployment.bind_tensor_output_device({"source", "output", DeviceId{0}});
            if (peer_fault) {
              auto sink = graph.op<PipelineSink>("sink");
              graph.add_flow(source->output, sink->input, {.queue_depth = 1U});
              graph.partition("pipeline").add(source, sink);
              graph.region("capture").add(source).add(sink).constrain(
                  RegionConstraint::cuda_graph());
            } else {
              auto sink = graph.op<TrappingPipelineSink>("sink");
              graph.add_flow(source->output, sink->input, {.queue_depth = 1U});
              graph.partition("pipeline").add(source, sink);
              graph.region("capture").add(source).add(sink).constrain(
                  RegionConstraint::cuda_graph());
            }
            auto plan = compile(graph, options);
            ASSERT_TRUE(plan.ok()) << plan.json();
            auto session = run_async(plan);
            auto status = session.partition("pipeline").gpu_resident();
            ASSERT_TRUE(status.wait_until_running());
            if (peer_fault) {
              terminal_device_fault<<<1, 1, 0, peer>>>();
            } else {
              // Publishing readiness arms a context-wide fault. Observe that failure through
              // the session below; even a producer-stream check can see the expected trap.
              publish_available_kernel<<<1, 1, 0, production_stream.get()>>>(1U);
            }
            const bool finished = session.wait_for(5s);
            if (!finished) {
              session.request_stop();
            }
            EXPECT_TRUE(finished);
            if (!finished) {
              return;
            }
            EXPECT_EQ(session.termination(), RunTermination::kFailed);
            const auto failed = status.wait_until_running();
            ASSERT_FALSE(failed);
            EXPECT_EQ(failed.error().code, ErrorCode::kFailure);
            EXPECT_NE(failed.error().message.find("cudaError"), std::string::npos);
            bool saw_context_error{};
            for (const auto& diagnostic : session.diagnostics()) {
              if (diagnostic.service == "readiness_poll" && diagnostic.detail &&
                  diagnostic.detail->error.message.find("Context-wide CUDA failure") !=
                      std::string::npos) {
                saw_context_error = true;
                EXPECT_EQ(diagnostic.token, "CUDA_GRAPH_GPU_RESIDENT_EXECUTION_FAILED");
                EXPECT_FALSE(diagnostic.source.vertex);
                EXPECT_NE(
                    diagnostic.detail->error.message.find("originating stream/operator is unknown"),
                    std::string::npos);
              }
            }
            EXPECT_TRUE(saw_context_error);
            EXPECT_TRUE(std::ranges::any_of(session.diagnostics(), [](const auto& diagnostic) {
              return diagnostic.token == "CUDA_GRAPH_RUNTIME_QUIESCE_FAILED";
            }));
            auto successor = run_async(plan);
            successor.wait();
            EXPECT_EQ(successor.termination(), RunTermination::kFailed);
            EXPECT_TRUE(std::ranges::any_of(successor.diagnostics(), [](const auto& diagnostic) {
              return diagnostic.token == "CUDA_GREEN_CONTEXT_ACTIVE_OWNER_CONFLICT";
            }));
          };
          probe();
          std::fflush(stdout);
          std::_Exit(probe_exit_code());  // Quarantined CUDA owners live until this child exits.
        }()),
        testing::ExitedWithCode(0),
        "");
  }
}

// REQ: RUNTIME-111
TEST_F(GPUResidentGraphTest, BusyPlacementSleepsUntilCompletionErrorOrStop) {
  for (unsigned finish = 0; finish < 3; ++finish) {
    unsigned zero{};
    ASSERT_EQ(publish_available(zero), cudaSuccess);
    ASSERT_EQ(cudaMemcpyToSymbol(device_error, &zero, sizeof(zero)), cudaSuccess);
    Graph graph{"resident-owner-sleeps"};
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    auto source = graph.op<PipelineSource>("source", false);
    auto sink = graph.op<PipelineSink>("sink");
    graph.add_flow(source->output, sink->input, {.queue_depth = 1U});
    graph.partition("pipeline").add(source, sink);
    graph.region("capture").add(source).add(sink).constrain(RegionConstraint::cuda_graph());
    CompileOptions options;
    options.deployment.bind_thread_placement("pipeline", {.wake_mode = WakeMode::kBusyPoll});
    options.deployment.bind_tensor_output_device({"source", "output", DeviceId{0}});
    auto plan = compile(graph, options);
    ASSERT_TRUE(plan.ok()) << plan.json();
    auto counters = std::make_shared<RuntimePhaseCounters>();
    plan = RuntimeTestPlanAccess::with_phase_counters(plan, counters);
    struct StopWitness {
      std::thread::id requester{std::this_thread::get_id()};
      std::atomic<unsigned> direct_stores{};
    } stop_witness;
    auto control = std::make_shared<RuntimeCudaExecutionTestControl>(
        RuntimeCudaExecutionFailurePoint::kGPUResidentLaunch, 999U);
    control->set_failure_observer(
        RuntimeCudaExecutionObserverPoint::kGPUResidentStopPublished,
        &stop_witness,
        +[](void* opaque) noexcept {
          auto& witness = *static_cast<StopWitness*>(opaque);
          if (std::this_thread::get_id() == witness.requester) {
            ++witness.direct_stores;
          }
        });
    plan = RuntimeTestPlanAccess::with_cuda_execution_test_control(plan, control);
    auto session = run_async(plan);
    auto status = session.partition("pipeline").gpu_resident();
    ASSERT_TRUE(status.wait_until_running());
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (counters->snapshot()[RuntimePhaseCounters::index(RuntimePhaseCounter::kWaitCalls)] ==
               0U &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(1ms);
    }
    ASSERT_GT(counters->snapshot()[RuntimePhaseCounters::index(RuntimePhaseCounter::kWaitCalls)],
              0U);
    const auto before = counters->snapshot();
#if defined(__linux__)
    const auto cpu_before = std::clock();
#endif
    // An idle persistent graph must cause neither periodic readiness scans nor timer returns.
    std::this_thread::sleep_for(100ms);
#if defined(__linux__)
    const auto cpu_seconds = static_cast<double>(std::clock() - cpu_before) / CLOCKS_PER_SEC;
    // Include CUDA's host threads: replacing the owner loop with a spinning helper would fail.
    EXPECT_GE(cpu_seconds, 0.0);
    EXPECT_LT(cpu_seconds, 0.05);
    std::printf("GPU-resident idle: 100 ms wall, %.3f ms process CPU\n", cpu_seconds * 1000.0);
#endif
    const auto after = counters->snapshot();
    EXPECT_EQ(after[RuntimePhaseCounters::index(RuntimePhaseCounter::kReadinessScans)],
              before[RuntimePhaseCounters::index(RuntimePhaseCounter::kReadinessScans)]);
    EXPECT_EQ(after[RuntimePhaseCounters::index(RuntimePhaseCounter::kTimeoutReturns)],
              before[RuntimePhaseCounters::index(RuntimePhaseCounter::kTimeoutReturns)]);
    EXPECT_TRUE(status.is_running());
    if (finish == 0U) {
      const auto stores_before = stop_witness.direct_stores.load();
      session.request_stop();
      EXPECT_GT(stop_witness.direct_stores.load(), stores_before);
      EXPECT_FALSE(status.is_running());
    } else if (finish == 1U) {
      unsigned one{1U};
      ASSERT_EQ(publish_available(one), cudaSuccess);
    } else {
      unsigned error{17U};
      ASSERT_EQ(cudaMemcpyToSymbol(device_error, &error, sizeof(error)), cudaSuccess);
    }
    const bool finished = session.wait_for(5s);
    if (!finished) {
      session.request_stop();
    }
    session.wait();
    ASSERT_TRUE(finished);
    EXPECT_EQ(session.termination(),
              finish == 0U   ? RunTermination::kStopped
              : finish == 1U ? RunTermination::kCompleted
                             : RunTermination::kFailed);
    EXPECT_FALSE(status.is_running());
    if (finish == 2U) {
      const auto failed = status.wait_until_running();
      ASSERT_FALSE(failed);
      EXPECT_EQ(failed.error().code, ErrorCode::kFailure);
      EXPECT_NE(failed.error().message.find("17"), std::string::npos);
      EXPECT_TRUE(std::ranges::any_of(session.diagnostics(), [](const auto& diagnostic) {
        return diagnostic.token == "CUDA_GRAPH_GPU_RESIDENT_EXECUTION_FAILED";
      }));
      EXPECT_EQ(std::ranges::count_if(
                    session.diagnostics(),
                    [](const auto& diagnostic) {
                      return diagnostic.token == "CUDA_GRAPH_GPU_RESIDENT_EXECUTION_FAILED" &&
                             diagnostic.detail &&
                             diagnostic.detail->error.message.find("17") != std::string::npos;
                    }),
                1);
      EXPECT_EQ(std::ranges::count_if(session.diagnostics(),
                                      [](const auto& diagnostic) {
                                        return diagnostic.service == "gpu_resident_terminal";
                                      }),
                0);
    }
  }
}

// REQ: RUNTIME-109
TEST_F(GPUResidentGraphTest, FailedPartitionStatusClosesBeforeHeldCPUPeerReturns) {
  auto gate = std::make_shared<PeerGate>();
  Graph graph{"failed-resident-held-peer"};
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  auto source = graph.op<PipelineSource>("source", false);
  auto sink = graph.op<PipelineSink>("sink");
  auto peer = graph.op<HeldCPUPeer>("peer", gate);
  graph.add_flow(source->output, sink->input, {.queue_depth = 1U});
  graph.partition("pipeline").add(source, sink);
  graph.partition("peer").add(peer);
  graph.region("capture").add(source).add(sink).constrain(RegionConstraint::cuda_graph());
  CompileOptions options;
  options.deployment.bind_thread_placement("pipeline", {.wake_mode = WakeMode::kBusyPoll});
  options.deployment.bind_tensor_output_device({"source", "output", DeviceId{0}});
  auto plan = compile(graph, options);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  struct ReleasePeer {
    std::shared_ptr<PeerGate> gate;
    ~ReleasePeer() { gate->release(); }
  } release{gate};
  auto status = session.partition("pipeline").gpu_resident();
  ASSERT_TRUE(status.wait_until_running());
  const auto deadline = std::chrono::steady_clock::now() + 5s;
  while (!gate->entered.load() && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::yield();
  }
  ASSERT_TRUE(gate->entered.load());
  unsigned error{17U};
  ASSERT_EQ(cudaMemcpyToSymbol(device_error, &error, sizeof(error)), cudaSuccess);
  while (status.is_running() && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::yield();
  }
  EXPECT_FALSE(status.is_running());
  const auto failed = status.wait_until_running();
  ASSERT_FALSE(failed);
  EXPECT_EQ(failed.error().code, ErrorCode::kFailure);
  EXPECT_NE(failed.error().message.find("17"), std::string::npos);
  EXPECT_FALSE(session.wait_for(10ms));
  gate->release();
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
}

// REQ: RUNTIME-110
TEST_F(GPUResidentGraphTest, ControllerReleaseFailureFailsSessionAndRejectsDeviceSuccessor) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(
      {
        const auto probe = [&] {
          Graph graph{"controller-release-quarantine"};
          graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
          auto source = graph.op<PipelineSource>("source", false);
          auto sink = graph.op<PipelineSink>("sink");
          graph.add_flow(source->output, sink->input, {.queue_depth = 1U});
          graph.partition("pipeline").add(source, sink);
          graph.region("capture").add(source).add(sink).constrain(RegionConstraint::cuda_graph());
          CompileOptions options;
          options.deployment.bind_thread_placement("pipeline", {.wake_mode = WakeMode::kBusyPoll});
          options.deployment.bind_tensor_output_device({"source", "output", DeviceId{0}});
          auto plan = compile(graph, options);
          ASSERT_TRUE(plan.ok()) << plan.json();
          auto control = std::make_shared<RuntimeCudaExecutionTestControl>(
              RuntimeCudaExecutionFailurePoint::kGPUResidentExecDestroy);
          plan = RuntimeTestPlanAccess::with_cuda_execution_test_control(plan, control);
          {
            auto session = run_async(plan);
            ASSERT_TRUE(session.partition("pipeline").gpu_resident().wait_until_running());
            session.request_stop();
            session.wait();
            EXPECT_EQ(session.termination(), RunTermination::kFailed);
            EXPECT_EQ(control->visits(), 1U);
            EXPECT_TRUE(std::ranges::any_of(session.diagnostics(), [](const auto& diagnostic) {
              return diagnostic.token == "CUDA_GRAPH_RUNTIME_SHUTDOWN_FAILED";
            }));
          }
          auto successor = run_async(plan);
          successor.wait();
          EXPECT_EQ(successor.termination(), RunTermination::kFailed);
          EXPECT_TRUE(std::ranges::any_of(successor.diagnostics(), [](const auto& diagnostic) {
            return diagnostic.token == "CUDA_GREEN_CONTEXT_ACTIVE_OWNER_CONFLICT";
          }));
          // The unit test NativeReleaseFailureRetainsClaimUntilCheckedShutdownSucceeds checks
          // the controller registry directly. This binary's private archive and libholoscan_core
          // have distinct private registries, so this integration case checks session quarantine
          // and proves that destruction did not retry/release the retained controller.
          EXPECT_EQ(control->visits(), 1U);
        };
        probe();
        std::fflush(stdout);
        std::_Exit(probe_exit_code());
      },
      testing::ExitedWithCode(0),
      "");
}

__global__ void enable_production() {
  cuda::atomic_ref<unsigned, cuda::thread_scope_device>{available}.store(
      1U, cuda::memory_order_release);
}

// REQ: RUNTIME-113
// REQ: RUNTIME-112
TEST_F(GPUResidentGraphTest, PreloadedProducerKernelStartsAfterLaunchWithAdvisoryOnly) {
  cudaFuncAttributes attributes{};
  ASSERT_EQ(cudaFuncGetAttributes(&attributes, enable_production), cudaSuccess);
  holoscan::test::UniqueCudaStream producer;
  ASSERT_EQ(holoscan::test::create_non_blocking_cuda_stream(producer), cudaSuccess);
  Graph graph{"preloaded-producer"};
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  auto source = graph.op<PipelineSource>("source", false);
  auto sink = graph.op<PipelineSink>("sink");
  graph.add_flow(source->output, sink->input, {.queue_depth = 1U});
  graph.partition("pipeline").add(source, sink);
  graph.region("capture").add(source).add(sink).constrain(RegionConstraint::cuda_graph());
  CompileOptions options;
  options.deployment.bind_thread_placement("pipeline", {.wake_mode = WakeMode::kBusyPoll});
  options.deployment.bind_tensor_output_device({"source", "output", DeviceId{0}});
  const auto plan = compile(graph, options);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  EXPECT_TRUE(session.partition("pipeline").gpu_resident().wait_until_running());
  enable_production<<<1, 1, 0, producer.get()>>>();
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  const bool completed = session.wait_for(5s);
  if (!completed) {
    session.request_stop();
  }
  session.wait();
  EXPECT_TRUE(completed);
  EXPECT_EQ(session.termination(), RunTermination::kCompleted);
  EXPECT_EQ(session.operator_completion_progress().front().successful_compute_calls, 7U);
#if HOLOSCAN_CUDA_DRIVER_ENTRY_POINTS_AVAILABLE
  using GetLoadingMode = CUresult (*)(CUmoduleLoadingMode*);
  const auto get = cuda_execution_detail::resolve_driver_entry_point<GetLoadingMode>(
      "cuModuleGetLoadingMode", cuda_execution_detail::kCUDADriverABIVersion12030);
  ASSERT_TRUE(get);
  CUmoduleLoadingMode mode{};
  ASSERT_EQ((*get)(&mode), CUDA_SUCCESS);
  if (const auto* requested = std::getenv("CUDA_MODULE_LOADING")) {
    const std::string_view value{requested};
    ASSERT_TRUE(value == "LAZY" || value == "EAGER")
        << "Unexpected requested CUDA loading mode: " << value;
    EXPECT_EQ(mode, value == "EAGER" ? CU_MODULE_EAGER_LOADING : CU_MODULE_LAZY_LOADING);
  }
  const auto warnings = std::ranges::count_if(session.diagnostics(), [](const auto& diagnostic) {
    return diagnostic.token == "CUDA_GRAPH_GPU_RESIDENT_LAZY_LOADING";
  });
  EXPECT_EQ(warnings, mode == CU_MODULE_LAZY_LOADING ? 1 : 0);
  for (const auto& diagnostic : session.diagnostics()) {
    if (diagnostic.token != "CUDA_GRAPH_GPU_RESIDENT_LAZY_LOADING") {
      continue;
    }
    EXPECT_EQ(diagnostic.severity, ::holoscan::DiagnosticSeverity::kWarning);
    EXPECT_TRUE(diagnostic.source.vertex);
    ASSERT_TRUE(diagnostic.detail);
    EXPECT_EQ(diagnostic.detail->error.code, ErrorCode::kSuccess);
    EXPECT_TRUE(diagnostic.detail->error.message.empty());
    EXPECT_NE(diagnostic.provided.find("LAZY"), std::string::npos);
    const auto text = format_diagnostic(diagnostic, plan.graph());
    EXPECT_NE(text.find("device=0"), std::string::npos);
    EXPECT_NE(text.find("region="), std::string::npos);
  }

#endif
  producer.reset();
}

// REQ: RUNTIME-109
TEST_F(GPUResidentGraphTest, LaunchFailureRetainsNativeAPIAndErrorWithoutPoisoningSuccessor) {
  Graph graph{"launch-failure"};
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  auto source = graph.op<PipelineSource>("source", false);
  auto sink = graph.op<PipelineSink>("sink");
  graph.add_flow(source->output, sink->input, {.queue_depth = 1U});
  graph.partition("pipeline").add(source, sink);
  graph.region("capture").add(source).add(sink).constrain(RegionConstraint::cuda_graph());
  CompileOptions options;
  options.deployment.bind_thread_placement("pipeline", {.wake_mode = WakeMode::kBusyPoll});
  options.deployment.bind_tensor_output_device({"source", "output", DeviceId{0}});
  auto plan = compile(graph, options);
  ASSERT_TRUE(plan.ok()) << plan.json();
  // Synthetic pre-submission errors leave the context usable; this is not sticky-fault recovery.
  for (const auto point : {RuntimeCudaExecutionFailurePoint::kGPUResidentLaunch,
                           RuntimeCudaExecutionFailurePoint::kGPUResidentLaunchDeviceSelect,
                           RuntimeCudaExecutionFailurePoint::kGPUResidentLaunchUnsupported}) {
    auto control = std::make_shared<RuntimeCudaExecutionTestControl>(point);
    auto failed = run_async(RuntimeTestPlanAccess::with_cuda_execution_test_control(plan, control));
    auto status = failed.partition("pipeline").gpu_resident();
    const auto result = status.wait_until_running();
    ASSERT_FALSE(result);
    EXPECT_EQ(result.error().code, ErrorCode::kFailure);
    const bool device_select =
        point == RuntimeCudaExecutionFailurePoint::kGPUResidentLaunchDeviceSelect;
    EXPECT_NE(result.error().message.find(device_select ? "cudaSetDevice" : "cudaGraphLaunch"),
              std::string::npos);
    const bool unsupported =
        point == RuntimeCudaExecutionFailurePoint::kGPUResidentLaunchUnsupported;
    EXPECT_NE(result.error().message.find(device_select ? "cudaErrorInvalidDevice"
                                          : unsupported ? "cudaErrorNotSupported"
                                                        : "cudaErrorLaunchFailure"),
              std::string::npos);
    failed.wait();
    EXPECT_EQ(failed.termination(), RunTermination::kFailed);
    EXPECT_TRUE(std::ranges::any_of(failed.diagnostics(), [](const auto& diagnostic) {
      return diagnostic.service == "gpu_resident_launch" && diagnostic.detail &&
             diagnostic.detail->error.code == ErrorCode::kFailure;
    }));
    EXPECT_EQ(control->visits(), 1U);
    auto successor = run_async(plan);
    EXPECT_TRUE(successor.partition("pipeline").gpu_resident().wait_until_running());
    successor.request_stop();
    successor.wait();
    EXPECT_EQ(successor.termination(), RunTermination::kStopped);
  }
}

// REQ: RUNTIME-109
// REQ: RUNTIME-111
// REQ: RUNTIME-113
TEST_F(GPUResidentGraphTest, SeededCPUPeerRunsOnceAfterSuccessfulGPUStartup) {
  const auto calls = std::make_shared<std::atomic_uint>();
  const auto plan = gpu_with_seeded_cpu_peer(calls, std::make_shared<RealtimeClock>());
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  const auto status = session.partition("pipeline").gpu_resident();
  auto waiter = std::async(std::launch::async, [status] { return status.wait_until_running(); });
  const bool resolved = waiter.wait_for(5s) == std::future_status::ready;
  if (!resolved) {
    session.request_stop();
  }
  const auto running = waiter.get();
  const auto deadline = std::chrono::steady_clock::now() + 5s;
  while (running && calls->load(std::memory_order_acquire) == 0U &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::yield();
  }
  bool completed{};
  bool finite_closed{};
  cudaError_t published = cudaErrorNotReady;
  if (running) {
    published = publish_available(1U);
    const auto completion_deadline = std::chrono::steady_clock::now() + 5s;
    while (published == cudaSuccess && std::chrono::steady_clock::now() < completion_deadline) {
      completed = !status.is_running();
      if (completed) {
        break;
      }
      std::this_thread::yield();
    }
    if (completed) {
      const auto closed = status.wait_until_running();
      finite_closed = !closed && closed.error().code == ErrorCode::kClosed;
      EXPECT_FALSE(session.wait_for(10ms));  // The seeded CPU peer remains idle and alive.
    }
  }
  session.request_stop();
  const bool joined = session.wait_for(5s);
  session.wait();
  ASSERT_TRUE(resolved);
  EXPECT_TRUE(joined);
  if (!running && running.error().code == ErrorCode::kNotSupported) {
    GTEST_SKIP() << "This startup case requires GPU-resident selection: "
                 << running.error().message;
  }
  ASSERT_TRUE(running) << running.error().message;
  EXPECT_EQ(published, cudaSuccess);
  EXPECT_TRUE(completed);
  EXPECT_TRUE(finite_closed);
  EXPECT_EQ(calls->load(std::memory_order_acquire), 1U);
  EXPECT_EQ(session.termination(), RunTermination::kStopped);
  EXPECT_FALSE(status.is_running());
  unsigned count{};
  ASSERT_EQ(cudaMemcpyFromSymbol(&count, retired, sizeof(count)), cudaSuccess);
  EXPECT_EQ(count, 7U);
}

// REQ: RUNTIME-109
// REQ: RUNTIME-113
TEST_F(GPUResidentGraphTest, FailedGPUStartupDispatchesNoCPUPeerSeed) {
  const auto calls = std::make_shared<std::atomic_uint>();
  const auto plan = gpu_with_seeded_cpu_peer(calls, std::make_shared<RealtimeClock>());
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto control = std::make_shared<RuntimeCudaExecutionTestControl>(
      RuntimeCudaExecutionFailurePoint::kGPUResidentLaunch);
  auto session = run_async(RuntimeTestPlanAccess::with_cuda_execution_test_control(plan, control));
  const bool completed = session.wait_for(5s);
  if (!completed) {
    session.request_stop();
  }
  session.wait();
  const auto status = session.partition("pipeline").gpu_resident();
  const auto result = status.wait_until_running();
  if (!result && result.error().code == ErrorCode::kNotSupported) {
    EXPECT_EQ(control->visits(), 0U);
    GTEST_SKIP() << "This startup case requires GPU-resident selection: " << result.error().message;
  }
  ASSERT_TRUE(completed);
  EXPECT_EQ(control->visits(), 1U);
  EXPECT_EQ(calls->load(std::memory_order_acquire), 0U);
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  EXPECT_FALSE(status.is_running());
  ASSERT_FALSE(result);
  EXPECT_EQ(result.error().code, ErrorCode::kFailure);
}

// REQ: RUNTIME-109
// REQ: RUNTIME-113
TEST_F(GPUResidentGraphTest, SeedClockFailureNeverPublishesRunningGPUStatus) {
  const auto calls = std::make_shared<std::atomic_uint>();
  // Count launch visits without failing submission; the existing shared Clock then holds the
  // seed timestamp read after GPU launch and before any CPU owner can dispatch.
  const auto control = std::make_shared<RuntimeCudaExecutionTestControl>(
      RuntimeCudaExecutionFailurePoint::kGPUResidentLaunch,
      std::numeric_limits<std::size_t>::max());
  const auto clock = std::make_shared<SeedAfterGPULaunchClock>(control);
  const auto plan = gpu_with_seeded_cpu_peer(calls, clock);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(RuntimeTestPlanAccess::with_cuda_execution_test_control(plan, control));
  const bool entered = clock->await_entry();
  const auto status = session.partition("pipeline").gpu_resident();
  if (entered) {
    EXPECT_EQ(control->visits(), 1U);
    EXPECT_FALSE(status.is_running());
    EXPECT_EQ(calls->load(std::memory_order_acquire), 0U);
  }
  clock->release();
  const bool completed = session.wait_for(5s);
  if (!completed) {
    session.request_stop();
  }
  session.wait();
  const auto result = status.wait_until_running();
  if (!result && result.error().code == ErrorCode::kNotSupported) {
    EXPECT_EQ(control->visits(), 0U);
    GTEST_SKIP() << "This startup case requires GPU-resident selection: " << result.error().message;
  }
  ASSERT_TRUE(entered);
  ASSERT_TRUE(completed);
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  EXPECT_EQ(calls->load(std::memory_order_acquire), 0U);
  EXPECT_FALSE(status.is_running());
  ASSERT_FALSE(result);
  EXPECT_EQ(result.error().code, ErrorCode::kFailure);
  EXPECT_EQ(result.error().message, "RUNTIME_CLOCK_READ_FAILED");
  EXPECT_TRUE(std::ranges::any_of(session.diagnostics(), [](const auto& diagnostic) {
    return diagnostic.token == "RUNTIME_CLOCK_READ_FAILED" &&
           diagnostic.service == "continuation_seed_clock";
  }));
}

// REQ: RUNTIME-110
TEST_F(GPUResidentGraphTest, ActualRegionDestructorProvesOrRetainsItsNativeController) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  for (const bool fail_proof : {false, true}) {
    EXPECT_EXIT(
        ([&] {
          const auto probe = [&] {
            auto created =
                RuntimeGPUResidentGraph::create(body, &readiness, "destructor", std::nullopt);
            ASSERT_TRUE(created) << created.error().message;
            ASSERT_TRUE((*created)->start(stream));
            auto control = fail_proof ? std::make_shared<RuntimeCudaExecutionTestControl>(
                                            RuntimeCudaExecutionFailurePoint::kCUDAGraphQuiesce)
                                      : nullptr;
            auto resources = RuntimeCUDAGraphRegionResourcesTestAccess::adopt_controller(
                std::move(*created), stream, DeviceId{0}, control);
            ASSERT_TRUE(resources) << resources.error().message;
            resources->reset();  // Execute the real destructor with submitted persistent work.
            auto peer = RuntimeGPUResidentGraph::create(body, &readiness, "successor", 0U);
            if (fail_proof) {
              EXPECT_EQ(control->visits(), 1U);
              ASSERT_FALSE(peer);
              EXPECT_NE(peer.error().message.find("already owns this device"), std::string::npos);
            } else {
              ASSERT_TRUE(peer) << peer.error().message;
              EXPECT_TRUE((*peer)->shutdown());
            }
          };
          probe();
          std::fflush(stdout);
          std::_Exit(probe_exit_code());
        }()),
        testing::ExitedWithCode(0),
        "");
  }
}

// REQ: RUNTIME-113
// REQ: RUNTIME-112
TEST_F(GPUResidentGraphTest, StartupKernelRegistrationFailureReachesRetainedStatus) {
  Graph graph{"unregistered-condition-startup"};
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  auto source = graph.op<UnregisteredConditionSource>("source");
  auto sink = graph.op<PipelineSink>("sink");
  graph.add_flow(source->output, sink->input, {.queue_depth = 1U});
  graph.partition("pipeline").add(source, sink);
  graph.region("capture").add(source).add(sink).constrain(RegionConstraint::cuda_graph());
  CompileOptions options;
  options.deployment.bind_thread_placement("pipeline", {.wake_mode = WakeMode::kBusyPoll});
  options.deployment.bind_tensor_output_device({"source", "output", DeviceId{0}});
  auto plan = compile(graph, options);
  ASSERT_TRUE(plan.ok()) << plan.json();
  PipelineSource::callbacks = 0U;
  auto session = run_async(plan);
  auto status = session.partition("pipeline").gpu_resident();
  const auto failed = status.wait_until_running();
  ASSERT_FALSE(failed);
  EXPECT_EQ(failed.error().code, ErrorCode::kFailure);
  EXPECT_NE(failed.error().message.find("unregistered-ready"), std::string::npos);
  EXPECT_NE(failed.error().message.find("--cudart shared"), std::string::npos);
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  EXPECT_EQ(PipelineSource::callbacks.load(), 0U);
  EXPECT_EQ(status.wait_until_running().error().message, failed.error().message);
}

// REQ: RUNTIME-113
// REQ: RUNTIME-112
TEST_F(GPUResidentGraphTest, UnsupportedBodyFallsBackWithStatusAndSessionDiagnostic) {
  Graph graph{"conditional-body-fallback"};
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  auto source = graph.op<UnsupportedBodySource>("source");
  auto sink = graph.op<PipelineSink>("sink");
  graph.add_flow(source->output, sink->input, ConnectionOptions{.queue_depth = 1U});
  graph.partition("pipeline").add(source, sink);
  graph.region("capture").add(source).add(sink).constrain(RegionConstraint::cuda_graph());
  CompileOptions options;
  options.deployment.bind_thread_placement("pipeline", {.wake_mode = WakeMode::kBusyPoll});
  options.deployment.bind_tensor_output_device({"source", "output", DeviceId{0}});
  auto plan = compile(graph, options);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  auto status = session.partition("pipeline").gpu_resident();
  const auto selected = status.wait_until_running();
  EXPECT_FALSE(selected);
  EXPECT_EQ(selected.error().code, ErrorCode::kNotSupported);
  EXPECT_NE(selected.error().message.find("conditional body"), std::string::npos);
  unsigned one{1};
  ASSERT_EQ(publish_available(one), cudaSuccess);
  const bool completed = session.wait_for(5s);
  if (!completed) {
    session.request_stop();
  }
  session.wait();
  ASSERT_TRUE(completed);
  EXPECT_EQ(session.termination(), RunTermination::kCompleted);
  EXPECT_TRUE(std::ranges::any_of(session.diagnostics(), [](const auto& diagnostic) {
    return diagnostic.token == "CUDA_GRAPH_GPU_RESIDENT_FALLBACK";
  }));
  ASSERT_EQ(session.operator_completion_progress().size(), 1U);
  EXPECT_EQ(session.operator_completion_progress().front().successful_compute_calls, 7U);
}

// Key setup: a captured device-to-device copy would be nested under a conditional in
// GPU-resident execution. The selected backend must preserve all seven source values.
//
// source (42) --> forward (memcpy) --> sink (counts correct values)
// REQ: RUNTIME-113
TEST_F(GPUResidentGraphTest, DeviceCopyBodyUsesDriverPolicyAndPreservesValues) {
  Graph graph{"conditional-copy-fallback"};
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  auto source = graph.op<PipelineSource>("source", false);
  auto forward = graph.op<PipelineForward>("forward");
  auto sink = graph.op<PipelineSink>("sink");
  graph.add_flow(source->output, forward->input, {.queue_depth = 1U});
  graph.add_flow(forward->output, sink->input, {.queue_depth = 1U});
  graph.partition("pipeline").add(source, forward, sink);
  graph.region("capture").add(source).add(forward).add(sink).constrain(
      RegionConstraint::cuda_graph());
  CompileOptions options;
  options.deployment.bind_thread_placement("pipeline", {.wake_mode = WakeMode::kBusyPoll});
  options.deployment.bind_tensor_output_device({"source", "output", DeviceId{0}});
  options.deployment.bind_tensor_output_device({"forward", "output", DeviceId{0}});
  auto plan = compile(graph, options);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto control = std::make_shared<RuntimeCudaExecutionTestControl>(
      RuntimeCudaExecutionFailurePoint::kGPUResidentLaunch, 999U);
  plan = RuntimeTestPlanAccess::with_cuda_execution_test_control(plan, control);
  auto session = run_async(plan);
  auto status = session.partition("pipeline").gpu_resident();
  const auto selected = status.wait_until_running();
  int driver{};
  ASSERT_EQ(cudaDriverGetVersion(&driver), cudaSuccess);
  const std::string_view release = gpu_resident_needs_driver_release(true, driver)
                                       ? std::string_view{gpu_resident_driver_release()}
                                       : std::string_view{};
  const auto policy = select_gpu_resident_copy_policy(release, driver);
  const bool copies_allowed = policy != GPUResidentCopyPolicy::kHostReplay;
  if (copies_allowed) {
    ASSERT_TRUE(selected) << selected.error().message;
    EXPECT_EQ(control->replaced_device_copies.load(),
              policy == GPUResidentCopyPolicy::kRewrite ? 1U : 0U);
  } else {
    ASSERT_FALSE(selected);
    EXPECT_EQ(selected.error().code, ErrorCode::kNotSupported);
    EXPECT_NE(selected.error().message.find("conditional body memcpy"), std::string::npos);
    EXPECT_NE(selected.error().message.find("host replay"), std::string::npos);
    EXPECT_NE(selected.error().message.find("NVIDIA driver release:"), std::string::npos);
  }
  ASSERT_EQ(publish_available(1U), cudaSuccess);
  const bool completed = session.wait_for(5s);
  if (!completed) {
    session.request_stop();
  }
  session.wait();
  // Key assertion: all seven copied values reach the sink under the selected GPU/host policy.
  ASSERT_TRUE(completed);
  EXPECT_EQ(session.termination(), RunTermination::kCompleted);
  EXPECT_EQ(std::ranges::any_of(session.diagnostics(),
                                [](const auto& diagnostic) {
                                  return diagnostic.token == "CUDA_GRAPH_GPU_RESIDENT_FALLBACK" &&
                                         diagnostic.detail &&
                                         diagnostic.detail->error.message.find(
                                             "conditional body memcpy") != std::string::npos;
                                }),
            !copies_allowed);
  unsigned count{};
  ASSERT_EQ(cudaMemcpyFromSymbol(&count, retired, sizeof(count)), cudaSuccess);
  EXPECT_EQ(count, 7U);
  ASSERT_EQ(session.operator_completion_progress().size(), 1U);
  EXPECT_EQ(session.operator_completion_progress().front().successful_compute_calls, 7U);
}

// Key setup: fail controller copy-kernel insertion; the original captured memcpy remains valid.
// source --> forward (memcpy) --> sink, all in one captured region.
// REQ: RUNTIME-113
TEST_F(GPUResidentGraphTest, CopyRewriteFailureFallsBackAndReplaysCorrectValues) {
  Graph graph{"conditional-copy-fallback"};
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  auto source = graph.op<PipelineSource>("source", false);
  auto forward = graph.op<PipelineForward>("forward");
  auto sink = graph.op<PipelineSink>("sink");
  graph.add_flow(source->output, forward->input, {.queue_depth = 1U});
  graph.add_flow(forward->output, sink->input, {.queue_depth = 1U});
  graph.partition("pipeline").add(source, forward, sink);
  graph.region("capture").add(source).add(forward).add(sink).constrain(
      RegionConstraint::cuda_graph());
  CompileOptions options;
  options.deployment.bind_thread_placement("pipeline", {.wake_mode = WakeMode::kBusyPoll});
  options.deployment.bind_tensor_output_device({"source", "output", DeviceId{0}});
  options.deployment.bind_tensor_output_device({"forward", "output", DeviceId{0}});
  auto plan = compile(graph, options);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto control = std::make_shared<RuntimeCudaExecutionTestControl>(
      RuntimeCudaExecutionFailurePoint::kGPUResidentCopyReplacement);
  plan = RuntimeTestPlanAccess::with_cuda_execution_test_control(plan, control);
  auto session = run_async(plan);
  auto status = session.partition("pipeline").gpu_resident();
  const auto selected = status.wait_until_running();
  const bool copies_allowed = false;
  ASSERT_FALSE(selected);
  EXPECT_EQ(selected.error().code, ErrorCode::kNotSupported);
  EXPECT_NE(selected.error().message.find("could not be replaced"), std::string::npos);
  EXPECT_NE(selected.error().message.find("NVIDIA driver release:"), std::string::npos);
  ASSERT_EQ(publish_available(1U), cudaSuccess);
  const bool completed = session.wait_for(5s);
  if (!completed) {
    session.request_stop();
  }
  session.wait();
  // Key assertion: all seven copied values reach the sink under the selected GPU/host policy.
  ASSERT_TRUE(completed);
  EXPECT_EQ(session.termination(), RunTermination::kCompleted);
  EXPECT_EQ(std::ranges::any_of(session.diagnostics(),
                                [](const auto& diagnostic) {
                                  return diagnostic.token == "CUDA_GRAPH_GPU_RESIDENT_FALLBACK" &&
                                         diagnostic.detail &&
                                         diagnostic.detail->error.message.find(
                                             "conditional body memcpy") != std::string::npos;
                                }),
            !copies_allowed);
  unsigned count{};
  ASSERT_EQ(cudaMemcpyFromSymbol(&count, retired, sizeof(count)), cudaSuccess);
  EXPECT_EQ(count, 7U);
  ASSERT_EQ(session.operator_completion_progress().size(), 1U);
  EXPECT_EQ(session.operator_completion_progress().front().successful_compute_calls, 7U);
}

#if HOLOSCAN_CUDA_GREEN_CONTEXT_AVAILABLE
__device__ unsigned green_sm_mask[128];
__global__ void green_ready(CUDAConditionResult* result) {
  ++observations;
  unsigned sm{};
  asm("mov.u32 %0, %%smid;" : "=r"(sm));
  if (sm < 4096U) {
    atomicOr(&green_sm_mask[sm / 32U], 1U << (sm % 32U));
  }
  result->ready = cuda::atomic_ref<unsigned, cuda::thread_scope_device>{available}.load(
      cuda::memory_order_acquire);
}
class GreenPipelineSource final : public PipelineSource {
 public:
  GreenPipelineSource() : PipelineSource(false) {}
  Contract contract() const override {
    return Contract{}
        .trigger(OnCondition{condition("ready", bind_condition(&green_ready)),
                             ConditionFiring::kLevelTriggered})
        .complete_after(ComputeCalls{.limit = 7U});
  }
};
// REQ: RUNTIME-113
// REQ: RUNTIME-112
TEST_F(GPUResidentGraphTest, GreenContextPartitionBuildsAndRunsItsControllerInSourceContext) {
  using GetContext = CUresult (*)(CUcontext*);
  const auto get = cuda_execution_detail::resolve_driver_entry_point<GetContext>(
      "cuCtxGetCurrent", cuda_execution_detail::kCUDADriverABIVersion12030);
  ASSERT_TRUE(get);
  CUcontext primary{};
  ASSERT_EQ((*get)(&primary), CUDA_SUCCESS);
  std::array<unsigned, 128> sm_mask{};
  ASSERT_EQ(cudaMemcpyToSymbol(green_sm_mask, sm_mask.data(), sizeof(sm_mask)), cudaSuccess);
  Graph graph{"green-device-controller"};
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  auto source = graph.op<GreenPipelineSource>("source");
  auto sink = graph.op<PipelineSink>("sink");
  graph.add_flow(source->output, sink->input, {.queue_depth = 1U});
  graph.partition("pipeline").add(source, sink);
  graph.region("capture").add(source).add(sink).constrain(RegionConstraint::cuda_graph());
  CompileOptions options;
  options.deployment.bind_thread_placement("pipeline", {.wake_mode = WakeMode::kBusyPoll});
  options.deployment.bind_cuda_green_context("pipeline", {.device = DeviceId{0}, .sm_count = 8U});
  options.deployment.bind_tensor_output_device({"source", "output", DeviceId{0}});
  auto plan = compile(graph, options);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto counters = std::make_shared<RuntimePhaseCounters>();
  plan = RuntimeTestPlanAccess::with_phase_counters(plan, counters);
  auto context_control = std::make_shared<RuntimeCudaExecutionTestControl>(
      RuntimeCudaExecutionFailurePoint::kGPUResidentLaunch, 999U);
  plan = RuntimeTestPlanAccess::with_cuda_execution_test_control(plan, context_control);
  auto session = run_async(plan);
  auto selected = session.partition("pipeline").gpu_resident().wait_until_running();
  if (!selected) {
    session.request_stop();
    session.wait();
  }
  ASSERT_TRUE(selected) << selected.error().message;
  // Compare the source stream context with the current context at actual controller creation.
  // The supplemental SM mask alone cannot distinguish an idle primary-context controller.
  EXPECT_NE(context_control->expected_gpu_context.load(), nullptr);
  EXPECT_NE(context_control->expected_gpu_context.load(), primary);
  EXPECT_EQ(context_control->observed_gpu_context.load(),
            context_control->expected_gpu_context.load());
  unsigned sampled{};
  const auto sample_deadline = std::chrono::steady_clock::now() + 5s;
  while (sampled < 1024U && std::chrono::steady_clock::now() < sample_deadline) {
    ASSERT_EQ(cudaMemcpyFromSymbol(&sampled, observations, sizeof(sampled)), cudaSuccess);
  }
  EXPECT_GE(sampled, 1024U);
  unsigned one{1U};
  ASSERT_EQ(publish_available(one), cudaSuccess);
  const bool completed = session.wait_for(5s);
  if (!completed) {
    session.request_stop();
  }
  session.wait();
  ASSERT_TRUE(completed);
  EXPECT_EQ(session.termination(), RunTermination::kCompleted);
  ASSERT_EQ(session.operator_completion_progress().size(), 1U);
  EXPECT_EQ(session.operator_completion_progress().front().successful_compute_calls, 7U);
  EXPECT_EQ(
      counters->snapshot()[RuntimePhaseCounters::index(RuntimePhaseCounter::kActivationsCompleted)],
      1U);
  ASSERT_EQ(cudaMemcpyFromSymbol(sm_mask.data(), green_sm_mask, sizeof(sm_mask)), cudaSuccess);
  unsigned observed_sms{};
  for (const auto word : sm_mask) {
    observed_sms += static_cast<unsigned>(__builtin_popcount(word));
  }
  EXPECT_GT(observed_sms, 0U);
  EXPECT_LE(observed_sms, 8U);
}
#endif

// REQ: COMPILE-132
// REQ: RUNTIME-113
// REQ: RUNTIME-112
TEST_F(GPUResidentGraphTest, PartialRegionsDoNotWarnAboutPollingPeriodFallback) {
  unsigned one{1};
  ASSERT_EQ(publish_available(one), cudaSuccess);
  Graph graph{"two-host-regions"};
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  auto source = graph.op<PipelineSource>("source", false, true);
  auto forward = graph.op<PipelineForward>("forward");
  auto sink = graph.op<PipelineSink>("sink");
  graph.add_flow(source->output, forward->input, {.queue_depth = 1U});
  graph.add_flow(forward->output, sink->input, {.queue_depth = 1U});
  graph.partition("pipeline").add(source, forward, sink);
  graph.region("a").add(forward).add(sink).constrain(RegionConstraint::cuda_graph());
  graph.region("b").add(source).constrain(RegionConstraint::cuda_graph());
  CompileOptions options;
  options.deployment.bind_thread_placement("pipeline", {.wake_mode = WakeMode::kBusyPoll});
  options.deployment.bind_tensor_output_device({"source", "output", DeviceId{0}});
  options.deployment.bind_tensor_output_device({"forward", "output", DeviceId{0}});
  auto plan = compile(graph, options);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto warnings = [](auto diagnostics) {
    return std::ranges::count_if(diagnostics, [](const auto& diagnostic) {
      return diagnostic.token == "CUDA_GRAPH_GPU_RESIDENT_FALLBACK";
    });
  };
  EXPECT_EQ(warnings(plan.diagnostics()), 0);
  auto session = run_async(plan);
  const auto status = session.partition("pipeline").gpu_resident().wait_until_running();
  ASSERT_FALSE(status);
  EXPECT_EQ(status.error().code, ErrorCode::kNotSupported);
  EXPECT_EQ(status.error().message.find("poll_period_requires_host"), std::string::npos);
  const bool done = session.wait_for(5s);
  if (!done) {
    session.request_stop();
  }
  session.wait();
  ASSERT_TRUE(done);
  EXPECT_EQ(session.termination(), RunTermination::kCompleted);
  EXPECT_EQ(warnings(session.diagnostics()), warnings(plan.diagnostics()));
}

// REQ: RUNTIME-113
// REQ: RUNTIME-112
TEST_F(GPUResidentGraphTest, CaptureDeviceSelectionFailureKeepsStableTokenAndNativeCause) {
  Graph graph{"capture-device-error"};
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  auto source = graph.op<PipelineSource>("source", false);
  auto sink = graph.op<PipelineSink>("sink");
  graph.add_flow(source->output, sink->input, {.queue_depth = 1U});
  graph.partition("pipeline").add(source, sink);
  graph.region("capture").add(source).add(sink).constrain(RegionConstraint::cuda_graph());
  CompileOptions options;
  options.deployment.bind_thread_placement("pipeline", {.wake_mode = WakeMode::kBusyPoll});
  options.deployment.bind_tensor_output_device({"source", "output", DeviceId{0}});
  auto plan = compile(graph, options);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto control = std::make_shared<RuntimeCudaExecutionTestControl>(
      RuntimeCudaExecutionFailurePoint::kCUDAGraphCaptureDeviceSelect);
  plan = RuntimeTestPlanAccess::with_cuda_execution_test_control(plan, control);
  auto session = run_async(plan);
  const bool done = session.wait_for(5s);
  if (!done) {
    session.request_stop();
  }
  session.wait();
  ASSERT_TRUE(done);
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  const auto diagnostic = std::ranges::find_if(session.diagnostics(), [](const auto& row) {
    return row.token == "RUNTIME_COMPUTE_CUDA_DEVICE_UNAVAILABLE";
  });
  ASSERT_NE(diagnostic, session.diagnostics().end());
  EXPECT_NE(diagnostic->provided.find("cudaSetDevice"), std::string::npos);
  EXPECT_NE(diagnostic->provided.find("cudaErrorInvalidDevice"), std::string::npos);
  EXPECT_EQ(control->visits(), 1U);
}

// REQ: RUNTIME-111
TEST_F(GPUResidentGraphTest, IdleLaneFailureHasOneExecutionDiagnosticAfterSessionJoin) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(
      ([&] {
        const auto probe = [&] {
          struct Gate {
            std::atomic_bool armed{};
            std::atomic_bool failed{};
            std::atomic<RuntimeWakeState*> wake{};
          } gate;
          auto lane_control = std::make_shared<ExecutionLaneDispatchTestControl>();
          lane_control->state = &gate;
          lane_control->observe_idle_wake = +[](void* state, RuntimeWakeState* wake) noexcept {
            static_cast<Gate*>(state)->wake.store(wake);
          };
          lane_control->before_idle_wait = +[](void* state) {
            if (static_cast<Gate*>(state)->armed.exchange(false)) {
              throw std::runtime_error{"RUNTIME_LANE_GPU_RESIDENT_WAIT_FAILED"};
            }
          };
          lane_control->worker_failed =
              +[](void* state) noexcept { static_cast<Gate*>(state)->failed = true; };
          Graph graph{"idle-worker-diagnostic"};
          graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
          auto peer = graph.op<ContinuingCPUSource>("peer");
          auto source = graph.op<PipelineSource>("source", false);
          auto sink = graph.op<PipelineSink>("sink");
          graph.add_flow(source->output, sink->input, {.queue_depth = 1U});
          graph.partition("cpu-peer").add(peer);
          graph.partition("pipeline").add(source, sink);
          graph.region("capture").add(source).add(sink).constrain(RegionConstraint::cuda_graph());
          CompileOptions options;
          options.deployment.bind_thread_placement("pipeline", {.wake_mode = WakeMode::kBusyPoll});
          options.deployment.bind_tensor_output_device({"source", "output", DeviceId{0}});
          auto plan = compile(graph, options);
          ASSERT_TRUE(plan.ok()) << plan.json();
          auto control = std::make_shared<RuntimeCudaExecutionTestControl>(
              RuntimeCudaExecutionFailurePoint::kGPUResidentLaunch, 999U);
          control->lane_dispatch_test_control = lane_control;
          plan = RuntimeTestPlanAccess::with_cuda_execution_test_control(plan, control);
          auto session = run_async(plan);
          auto status = session.partition("pipeline").gpu_resident();
          ASSERT_TRUE(status.wait_until_running());
          unsigned one{1U};
          ASSERT_EQ(publish_available(one), cudaSuccess);
          const auto deadline = std::chrono::steady_clock::now() + 5s;
          while ((status.is_running() || !gate.wake.load()) &&
                 std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(1ms);
          }
          EXPECT_FALSE(status.is_running());
          auto* wake = gate.wake.load();
          if (!wake) {
            session.request_stop();
            session.wait();
            FAIL() << "GPU lane did not enter its between-rounds idle wait";
          }
          gate.armed = true;
          wake->signal();
          const auto failure_deadline = std::chrono::steady_clock::now() + 5s;
          while (!gate.failed.load() && std::chrono::steady_clock::now() < failure_deadline) {
            std::this_thread::sleep_for(1ms);
          }
          EXPECT_TRUE(gate.failed.load());
          // Exercise the final session join; this injected dead lane can also prevent native
          // lifecycle callbacks from running, so this ownership-retention case is isolated until
          // child exit.
          session.request_stop();
          const bool done = session.wait_for(5s);
          if (!done) {
            session.request_stop();
          }
          session.wait();
          ASSERT_TRUE(done);
          EXPECT_TRUE(gate.failed.load());
          EXPECT_EQ(session.termination(), RunTermination::kFailed);
          EXPECT_EQ(std::ranges::count_if(session.diagnostics(),
                                          [](const auto& row) {
                                            return row.token ==
                                                   "RUNTIME_LANE_GPU_RESIDENT_WAIT_FAILED";
                                          }),
                    1);
          EXPECT_FALSE(std::ranges::any_of(session.diagnostics(), [](const auto& row) {
            return row.token == "RUNTIME_LANE_JOIN_FAILED";
          }));
        };
        probe();
        std::fflush(stdout);
        std::_Exit(probe_exit_code());
      }()),
      testing::ExitedWithCode(0),
      "");
}

// REQ: RUNTIME-111
TEST_F(GPUResidentGraphTest, TerminalWaitRejectsEveryHostDependencyWithSessionDiagnostic) {
  constexpr std::array reasons{"incomplete_poll",
                               "freshness_input_fence",
                               "completion_receiver",
                               "input_terminal_drain",
                               "external_control_wake"};
  for (unsigned bit = 0; bit != reasons.size(); ++bit) {
    Graph graph{"hostile-terminal-wait"};
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    auto source = graph.op<PipelineSource>("source", false);
    auto sink = graph.op<PipelineSink>("sink");
    graph.add_flow(source->output, sink->input, {.queue_depth = 1U});
    graph.partition("pipeline").add(source, sink);
    graph.region("capture").add(source).add(sink).constrain(RegionConstraint::cuda_graph());
    CompileOptions options;
    options.deployment.bind_thread_placement("pipeline", {.wake_mode = WakeMode::kBusyPoll});
    options.deployment.bind_tensor_output_device({"source", "output", DeviceId{0}});
    auto plan = compile(graph, options);
    ASSERT_TRUE(plan.ok()) << plan.json();
    auto control = std::make_shared<RuntimeCudaExecutionTestControl>(
        RuntimeCudaExecutionFailurePoint::kGPUResidentLaunch, 999U);
    control->terminal_wait_dependencies = 1U << bit;
    plan = RuntimeTestPlanAccess::with_cuda_execution_test_control(plan, control);
    auto session = run_async(plan);
    const bool done = session.wait_for(5s);
    if (!done) {
      session.request_stop();
    }
    session.wait();
    ASSERT_TRUE(done);
    EXPECT_EQ(session.termination(), RunTermination::kFailed);
    const auto diagnostic = std::ranges::find_if(session.diagnostics(), [](const auto& row) {
      return row.token == "CUDA_GRAPH_GPU_RESIDENT_EXECUTION_FAILED" && row.detail &&
             row.detail->error.code == ErrorCode::kIncompatible;
    });
    ASSERT_NE(diagnostic, session.diagnostics().end());
    EXPECT_EQ(diagnostic->detail->error.message, reasons[bit]);
    EXPECT_EQ(
        diagnostic->source.vertex,
        ExecutionPlanAccess::state(plan)->cuda_graph_execution_regions.front().fused_operator);
    EXPECT_EQ(control->visits(), 1U);
  }
}

// REQ: RUNTIME-111
// REQ: RUNTIME-113
// REQ: RUNTIME-112
TEST_F(GPUResidentGraphTest, PublicAPIComposesOrdinaryHostReplayAndGPUResidentCandidates) {
  for (const auto [region, cpu, periodic, sleeping] : {std::array{false, false, false, false},
                                                       std::array{true, true, false, false},
                                                       std::array{true, false, false, false},
                                                       std::array{true, false, true, false},
                                                       std::array{false, false, true, false},
                                                       std::array{true, false, true, true}}) {
    SCOPED_TRACE(testing::Message() << "region=" << region << ",cpu=" << cpu
                                    << ",periodic=" << periodic << ",sleeping=" << sleeping);
    unsigned one{1}, zero{};
    ASSERT_EQ(publish_available(one), cudaSuccess);
    ASSERT_EQ(cudaMemcpyToSymbol(retired, &zero, sizeof(zero)), cudaSuccess);
    PipelineSource::callbacks = 0U;
    Graph graph{"cuda-readiness-pipeline"};
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    auto source = graph.op<PipelineSource>("source", cpu, periodic, sleeping ? 1ms : 500ms);
    auto sink = graph.op<PipelineSink>("sink");
    graph.add_flow(source->output, sink->input, ConnectionOptions{.queue_depth = 1U});
    graph.partition("pipeline").add(source).add(sink);
    if (region) {
      graph.region("capture").add(source).add(sink).constrain(RegionConstraint::cuda_graph());
    }
    CompileOptions options;
    options.deployment.bind_thread_placement(
        "pipeline",
        ThreadPlacement{.wake_mode = sleeping ? WakeMode::kSleepingWaitset : WakeMode::kBusyPoll});
    options.deployment.bind_tensor_output_device({"source", "output", DeviceId{0}});
    auto plan = compile(graph, options);
    ASSERT_TRUE(plan.ok()) << plan.json();
    const bool expects_period_fallback = region && periodic;
    EXPECT_EQ(std::ranges::count_if(plan.diagnostics(),
                                    [](const auto& diagnostic) {
                                      return diagnostic.token == "CUDA_GRAPH_GPU_RESIDENT_FALLBACK";
                                    }),
              expects_period_fallback ? 1U : 0U);
    auto counters = std::make_shared<RuntimePhaseCounters>();
    plan = RuntimeTestPlanAccess::with_phase_counters(plan, counters);
    const auto begin = std::chrono::steady_clock::now();
    auto session = run_async(plan);
    if (expects_period_fallback) {
      auto status = session.partition("pipeline").gpu_resident();
      EXPECT_FALSE(status.is_running());
      const auto selected = status.wait_until_running();
      ASSERT_FALSE(selected);
      EXPECT_EQ(selected.error().code, ErrorCode::kNotSupported);
      EXPECT_NE(selected.error().message.find("poll_period_requires_host"), std::string::npos);
    }
    const bool joined = session.wait_for(5s);
    if (!joined) {
      session.request_stop();
    }
    session.wait();
    ASSERT_TRUE(joined);
    if (periodic && !sleeping) {
      EXPECT_LT(std::chrono::steady_clock::now() - begin, 1s)
          << "busy polling must ignore the declared 500ms period";
    }
    EXPECT_EQ(session.termination(), RunTermination::kCompleted);
    ASSERT_EQ(session.operator_completion_progress().size(), 1U);
    EXPECT_EQ(session.operator_completion_progress().front().successful_compute_calls, 7U);
    EXPECT_EQ(PipelineSource::callbacks.load(), region ? 1U : 7U);
    unsigned count{};
    ASSERT_EQ(cudaMemcpyFromSymbol(&count, retired, sizeof(count)), cudaSuccess);
    EXPECT_EQ(count, 7U);
    const auto fallback = std::ranges::find_if(session.diagnostics(), [](const auto& diagnostic) {
      return diagnostic.token == "CUDA_GRAPH_GPU_RESIDENT_FALLBACK";
    });
    if (expects_period_fallback) {
      ASSERT_NE(fallback, session.diagnostics().end());
      EXPECT_EQ(fallback->severity, ::holoscan::DiagnosticSeverity::kWarning);
      ASSERT_TRUE(fallback->detail);
      const auto& message = fallback->detail->error.message;
      for (const auto* evidence : {"partition=pipeline",
                                   "condition=ready",
                                   "option=poll_period",
                                   "backend=cpu_driven_cuda_graph"}) {
        EXPECT_NE(message.find(evidence), std::string::npos) << message;
      }
      EXPECT_EQ(
          counters
              ->snapshot()[RuntimePhaseCounters::index(RuntimePhaseCounter::kActivationsCompleted)],
          7U);
    }
    if (region && !cpu && !periodic) {
      // This captured device-only body is eligible without host-native atomic RMW support.
      int mapped{}, driver{};
      ASSERT_EQ(cudaDeviceGetAttribute(&mapped, cudaDevAttrCanMapHostMemory, 0), cudaSuccess);
      ASSERT_EQ(cudaDriverGetVersion(&driver), cudaSuccess);
      EXPECT_EQ(
          counters
              ->snapshot()[RuntimePhaseCounters::index(RuntimePhaseCounter::kActivationsCompleted)],
          mapped != 0 && driver >= 12030 ? 1U : 7U);
    }
  }
}
}  // namespace
}  // namespace holoscan::detail
