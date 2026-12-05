// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <utility>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include "runtime/runtime_gpu_resident_graph.hpp"

namespace holoscan::detail {
namespace {
__global__ void child(unsigned* output) {
  *output = 7U;
}
__global__ void parent(unsigned* output) {
  child<<<1, 1>>>(output);
}
__global__ void ready(CUDAConditionResult* result) {
  result->ready = 1U;
}

struct NativeBody {
  cudaStream_t stream{};
  cudaGraph_t graph{};
  cudaGraphExec_t executable{};
  unsigned* output{};
  ~NativeBody() {
    if (stream) {
      static_cast<void>(cudaStreamSynchronize(stream));
    }
    if (executable) {
      static_cast<void>(cudaGraphExecDestroy(executable));
    }
    if (graph) {
      static_cast<void>(cudaGraphDestroy(graph));
    }
    if (output) {
      static_cast<void>(cudaFree(output));
    }
    if (stream) {
      static_cast<void>(cudaStreamDestroy(stream));
    }
  }
};

// REQ: RUNTIME-113
// REQ: RUNTIME-112
TEST(GPUResidentBodyFallback, DynamicParallelismCharacterizesConditionalAdmissionAndHostReplay) {
  int count{};
  if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
    GTEST_SKIP() << "CUDA device required";
  }
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  NativeBody body;
  ASSERT_EQ(cudaStreamCreateWithFlags(&body.stream, cudaStreamNonBlocking), cudaSuccess);
  ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&body.output), sizeof(unsigned)), cudaSuccess);
  ASSERT_EQ(cudaGraphCreate(&body.graph, 0U), cudaSuccess);
  cudaKernelNodeParams parameters{};
  parameters.func = reinterpret_cast<void*>(parent);
  parameters.gridDim = dim3{1};
  parameters.blockDim = dim3{1};
  void* arguments[]{&body.output};
  parameters.kernelParams = arguments;
  cudaGraphNode_t node{};
  ASSERT_EQ(cudaGraphAddKernelNode(&node, body.graph, nullptr, 0U, &parameters), cudaSuccess);
  const auto rejected = RuntimeGPUResidentGraph::create(body.graph, &ready, "cdp-body", 1U);
  if (rejected) {
    std::printf(
        "CDP conditional body admitted by this driver; unsupported graph is not launched\n");
  } else {
    EXPECT_EQ(rejected.error().code, ErrorCode::kNotSupported);
    EXPECT_NE(
        rejected.error().message.find("conditional graph (condition or body) rejected by CUDA"),
        std::string::npos);
  }
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  // The runtime must validate this same captured body before publishing host fallback.
  ASSERT_EQ(cudaGraphInstantiate(&body.executable, body.graph, 0U), cudaSuccess);
  ASSERT_EQ(cudaGraphLaunch(body.executable, body.stream), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(body.stream), cudaSuccess);
  unsigned result{};
  ASSERT_EQ(cudaMemcpy(&result, body.output, sizeof(result), cudaMemcpyDeviceToHost), cudaSuccess);
  EXPECT_EQ(result, 7U);
}

constexpr std::array<std::int64_t, 1> kShape{1};
constexpr TensorRepresentation kScalar{.memory_kind = MemoryKind::kCudaDevice,
                                       .dtype = DLDataType{kDLUInt, 32U, 1U},
                                       .rank = 1U,
                                       .strides = TensorStridePolicy::kContiguousOnly};
__device__ unsigned verified;
__global__ void verify(const unsigned* input) {
  if (*input == 7U) {
    ++verified;
  }
}
class CDPSource final : public Operator<> {
 public:
  Output<Tensor> output;
  static inline std::atomic<unsigned> callbacks{};
  void setup(OperatorSpec& spec) override {
    spec.output(output, "output")
        .max_emits_per_compute(1U)
        .produces_tensor(TensorOutputSpec{.representation = kScalar,
                                          .bounds = tensor_bounds(kShape),
                                          .storage = TensorOutputStorage::kRuntimePool});
    spec.cuda_graph_capture_eligible();
  }
  Contract contract() const override {
    return Contract{}
        .trigger(OnCondition{condition("cdp-ready", bind_condition(&ready)),
                             ConditionFiring::kLevelTriggered})
        .complete_after(ComputeCalls{.limit = 7U});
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
    parent<<<1, 1, 0, context.cuda_stream().get()>>>(static_cast<unsigned*>(writer->data()));
    if (cudaGetLastError() != cudaSuccess) {
      return make_unexpected(Error{ErrorCode::kFailure});
    }
    if (auto committed = std::move(*writer).commit(); !committed) {
      return committed;
    }
    return output.emit(std::move(*loan));
  }
};
class CDPSink final : public Operator<> {
 public:
  Input<Tensor> input;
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
    verify<<<1, 1, 0, context.cuda_stream().get()>>>(
        static_cast<const unsigned*>(sample->data.data()));
    return cudaGetLastError() == cudaSuccess ? expected<void, Error>{}
                                             : make_unexpected(Error{ErrorCode::kFailure});
  }
};

// REQ: RUNTIME-113
// REQ: RUNTIME-112
TEST(GPUResidentBodyFallback, SessionPublishesConditionalRejectionAndCompletesHostReplay) {
  int count{};
  if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
    GTEST_SKIP() << "CUDA device required";
  }
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  NativeBody preflight;
  ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&preflight.output), sizeof(unsigned)), cudaSuccess);
  ASSERT_EQ(cudaGraphCreate(&preflight.graph, 0U), cudaSuccess);
  cudaKernelNodeParams parameters{};
  parameters.func = reinterpret_cast<void*>(parent);
  parameters.gridDim = dim3{1};
  parameters.blockDim = dim3{1};
  void* arguments[]{&preflight.output};
  parameters.kernelParams = arguments;
  cudaGraphNode_t node{};
  ASSERT_EQ(cudaGraphAddKernelNode(&node, preflight.graph, nullptr, 0U, &parameters), cudaSuccess);
  auto rejected = RuntimeGPUResidentGraph::create(preflight.graph, &ready, "preflight", 1U);
  if (rejected) {
    GTEST_SKIP() << "Driver admitted unsupported CDP; do not execute undefined conditional work";
  }
  ASSERT_EQ(rejected.error().code, ErrorCode::kNotSupported);
  // A legal condition plus a body rejected by conditional instantiation selects host replay.
  // CDP inside a CUDA condition is undefined behavior and is never a supported fallback contract.

  unsigned zero{};
  ASSERT_EQ(cudaMemcpyToSymbol(verified, &zero, sizeof(zero)), cudaSuccess);
  CDPSource::callbacks = 0U;
  Graph graph{"cdp-host-replay"};
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  auto source = graph.op<CDPSource>("source");
  auto sink = graph.op<CDPSink>("sink");
  graph.add_flow(source->output, sink->input, {.queue_depth = 1U});
  graph.partition("pipeline").add(source, sink);
  graph.region("capture").add(source).add(sink).constrain(RegionConstraint::cuda_graph());
  CompileOptions options;
  options.deployment.bind_thread_placement("pipeline", {.wake_mode = WakeMode::kBusyPoll});
  options.deployment.bind_tensor_output_device({"source", "output", DeviceId{0}});
  const auto plan = compile(graph, options);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  const auto status = session.partition("pipeline").gpu_resident();
  const auto selected = status.wait_until_running();
  ASSERT_FALSE(selected);
  EXPECT_EQ(selected.error().code, ErrorCode::kNotSupported);
  EXPECT_NE(selected.error().message.find("conditional graph (condition or body) rejected by CUDA"),
            std::string::npos);
  const bool completed = session.wait_for(std::chrono::seconds{5});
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
  EXPECT_EQ(CDPSource::callbacks.load(), 1U);  // capture once; replay the body seven times
  unsigned processed{};
  ASSERT_EQ(cudaMemcpyFromSymbol(&processed, verified, sizeof(processed)), cudaSuccess);
  EXPECT_EQ(processed, 7U);
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// Device graph launch differs from CUDA dynamic parallelism: this kernel calls cudaGraphLaunch
// on an executable graph prepared/uploaded by the host, rather than launching child<<<...>>>.
// CUDA forbids both inside conditional bodies:
// https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html#conditional-node-body-graph-requirements
// These are characterization probes of forbidden, undefined behavior, not a framework
// detection/protection guarantee. Driver versions may reject at cudaGraphInstantiate, fail
// asynchronously, or admit the
// unsupported graph and leave it pending. Run these vulnerability probes in re-executed children;
// exit without CUDA cleanup when completion is unproven, preserving every borrowed native owner.
__device__ cudaGraphExec_t launchable_graph;
__global__ void launch_graph_body(unsigned* output) {
  const auto status = cudaGraphLaunch(launchable_graph, cudaStreamGraphFireAndForget);
  if (status != cudaSuccess) {
    *output = 1000U + static_cast<unsigned>(status);
  }
}
__global__ void launch_graph_condition(CUDAConditionResult* result) {
  result->error =
      static_cast<unsigned>(cudaGraphLaunch(launchable_graph, cudaStreamGraphFireAndForget));
  result->ready = 1U;
}

void probe_device_graph_launch(bool in_condition) {
  NativeBody inner;
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  ASSERT_EQ(cudaStreamCreateWithFlags(&inner.stream, cudaStreamNonBlocking), cudaSuccess);
  ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&inner.output), sizeof(unsigned)), cudaSuccess);
  ASSERT_EQ(cudaMemset(inner.output, 0, sizeof(unsigned)), cudaSuccess);
  ASSERT_EQ(cudaGraphCreate(&inner.graph, 0U), cudaSuccess);
  cudaKernelNodeParams node{};
  node.func = reinterpret_cast<void*>(child);
  node.gridDim = dim3{1};
  node.blockDim = dim3{1};
  void* arguments[]{&inner.output};
  node.kernelParams = arguments;
  cudaGraphNode_t kernel{};
  ASSERT_EQ(cudaGraphAddKernelNode(&kernel, inner.graph, nullptr, 0U, &node), cudaSuccess);
  ASSERT_EQ(
      cudaGraphInstantiate(&inner.executable, inner.graph, cudaGraphInstantiateFlagDeviceLaunch),
      cudaSuccess);
  ASSERT_EQ(cudaGraphUpload(inner.executable, inner.stream), cudaSuccess);
  ASSERT_EQ(cudaMemcpyToSymbolAsync(launchable_graph,
                                    &inner.executable,
                                    sizeof(inner.executable),
                                    0,
                                    cudaMemcpyHostToDevice,
                                    inner.stream),
            cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(inner.stream), cudaSuccess);

  NativeBody outer;
  ASSERT_EQ(cudaGraphCreate(&outer.graph, 0U), cudaSuccess);
  node.func = reinterpret_cast<void*>(in_condition ? child : launch_graph_body);
  ASSERT_EQ(cudaGraphAddKernelNode(&kernel, outer.graph, nullptr, 0U, &node), cudaSuccess);
  // Body case: ordinary device launch is the positive control. Condition case: this control
  // checks only the child graph/payload setup; the unsupported condition is characterized below.
  ASSERT_EQ(cudaGraphInstantiate(&outer.executable, outer.graph, 0U), cudaSuccess);
  ASSERT_EQ(cudaGraphLaunch(outer.executable, inner.stream), cudaSuccess);
  const auto host_deadline = std::chrono::steady_clock::now() + std::chrono::seconds{5};
  auto status = cudaStreamQuery(inner.stream);
  while (status == cudaErrorNotReady && std::chrono::steady_clock::now() < host_deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds{1});
    status = cudaStreamQuery(inner.stream);
  }
  EXPECT_EQ(status, cudaSuccess);
  if (status != cudaSuccess) {
    std::_Exit(1);  // no blocking cleanup after an unproven host-control launch
  }
  unsigned result{};
  ASSERT_EQ(cudaMemcpy(&result, inner.output, sizeof(result), cudaMemcpyDeviceToHost), cudaSuccess);
  EXPECT_EQ(result, 7U);

  const auto condition = in_condition ? &launch_graph_condition : &ready;
  auto created = RuntimeGPUResidentGraph::create(outer.graph, condition, "device-launch", 1U);
  std::printf("device graph launch in %s: controller finalization=%s\n",
              in_condition ? "condition" : "body",
              created ? "success" : created.error().message.c_str());
  std::fflush(stdout);
  if (!created) {
    // The controller finalization uses cudaGraphInstantiate(). A rejection reaches the caller;
    // conditional incompatibility selects validated host replay. Other CUDA errors remain fatal.
    EXPECT_FALSE(created.error().message.empty());
    EXPECT_TRUE(created.error().code == ErrorCode::kNotSupported ||
                created.error().code == ErrorCode::kFailure);
    return;
  }
  auto owner = std::move(*created);
  auto launched = owner->start(inner.stream);
  if (!launched) {
    EXPECT_FALSE(launched.error().message.empty());
    // A post-submission event failure can still leave the unsupported graph live.
    std::_Exit(testing::Test::HasFailure() ? 1 : 0);
  }
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds{1};
  while (std::chrono::steady_clock::now() < deadline) {
    const auto observed = owner->observe();
    if (!observed || observed->has_value()) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds{1});
  }
  std::printf("device graph launch in %s: cudaGraphLaunch=success, cudaStreamQuery=%s\n",
              in_condition ? "condition" : "body",
              cudaGetErrorName(cudaStreamQuery(inner.stream)));
  std::fflush(stdout);
  // A finite one-iteration controller should finish without host intervention. Preserve the
  // actual native result; instantiate success alone does not establish conditional compatibility.
  auto proved = owner->quiesce(std::chrono::seconds{1});
  std::printf("device graph launch in %s: stop/completion proof=%s\n",
              in_condition ? "condition" : "body",
              proved ? "success" : proved.error().message.c_str());
  std::fflush(stdout);
  if (!proved) {
    EXPECT_TRUE(proved.error().code == ErrorCode::kTimeout ||
                proved.error().code == ErrorCode::kFailure);
    EXPECT_FALSE(proved.error().message.empty());
    const auto peer = RuntimeGPUResidentGraph::create(outer.graph, condition, "peer", 0U);
    EXPECT_FALSE(peer);
    if (!peer) {
      EXPECT_NE(peer.error().message.find("already owns this device"), std::string::npos);
    }
    std::_Exit(testing::Test::HasFailure() ? 1 : 0);
  }
  EXPECT_TRUE(owner->shutdown());
}

// REQ: RUNTIME-110
TEST(GPUResidentDeviceLaunchDeathTest, BodyLaunchReportsCUDARejectionOrRetainsUnprovenOwners) {
  int count{};
  if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
    GTEST_SKIP() << "CUDA device required";
  }
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(
      {
        probe_device_graph_launch(false);
        std::_Exit(testing::Test::HasFailure() ? 1 : 0);
      },
      testing::ExitedWithCode(0),
      "");
}

// REQ: RUNTIME-110
TEST(GPUResidentDeviceLaunchDeathTest, ConditionLaunchReportsCUDARejectionOrRetainsUnprovenOwners) {
  int count{};
  if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
    GTEST_SKIP() << "CUDA device required";
  }
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(
      {
        probe_device_graph_launch(true);
        std::_Exit(testing::Test::HasFailure() ? 1 : 0);
      },
      testing::ExitedWithCode(0),
      "");
}
}  // namespace
}  // namespace holoscan::detail
