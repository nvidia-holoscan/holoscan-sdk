// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <array>
#include <cstdio>
#include <string>
#include <tuple>

// Independent CUDA investigation: this executable links no Holoscan library. Compare a legal
// kernel, CUDA dynamic parallelism and device-side graph launch in the WHILE check position and
// the nested IF body. Inspect the CUDA APIs before executing any unsupported graph. Undefined
// behavior is deliberately never launched here; runtime characterization lives in the separate
// gpu_resident_cdp_fallback_test subprocess probes.
// https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html#conditional-node-body-graph-requirements
namespace {
__device__ cudaGraphExec_t device_graph;
__global__ void leaf(unsigned* output) {
  *output = 7U;
}
__global__ void dynamic_parallelism(unsigned* output) {
  leaf<<<1, 1>>>(output);
}
__global__ void device_graph_launch(unsigned* output) {
  const auto status = cudaGraphLaunch(device_graph, cudaStreamGraphFireAndForget);
  if (status != cudaSuccess) {
    *output = static_cast<unsigned>(status);
  }
}
__global__ void finish(cudaGraphConditionalHandle handle) {
  cudaGraphSetConditional(handle, 0U);
}

struct Owners {
  cudaStream_t stream{};
  cudaGraph_t leaf_graph{};
  cudaGraph_t body{};
  cudaGraph_t graph{};
  cudaGraphExec_t device_exec{};
  cudaGraphExec_t executable{};
  unsigned* output{};
  ~Owners() {
    if (stream) {
      static_cast<void>(cudaStreamSynchronize(stream));
    }
    if (executable) {
      static_cast<void>(cudaGraphExecDestroy(executable));
    }
    if (device_exec) {
      static_cast<void>(cudaGraphExecDestroy(device_exec));
    }
    for (const auto value : {graph, body, leaf_graph}) {
      if (value) {
        static_cast<void>(cudaGraphDestroy(value));
      }
    }
    if (output) {
      static_cast<void>(cudaFree(output));
    }
    if (stream) {
      static_cast<void>(cudaStreamDestroy(stream));
    }
  }
};

cudaError_t add_kernel(cudaGraph_t graph, void* function, void** arguments, cudaGraphNode_t* node,
                       cudaGraphNode_t dependency = nullptr) {
  cudaKernelNodeParams parameters{};
  parameters.func = function;
  parameters.gridDim = dim3{1};
  parameters.blockDim = dim3{1};
  parameters.kernelParams = arguments;
  return cudaGraphAddKernelNode(
      node, graph, dependency ? &dependency : nullptr, dependency ? 1U : 0U, &parameters);
}

class CUDAConditionalLaunchRestrictions : public testing::TestWithParam<std::tuple<int, bool>> {};
// REQ: RUNTIME-113
// REQ: RUNTIME-112
TEST_P(CUDAConditionalLaunchRestrictions, NativeFinalizationAndUploadMatrix) {
  int devices{};
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    GTEST_SKIP() << "CUDA device required";
  }
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  int runtime{}, driver{};
  ASSERT_EQ(cudaRuntimeGetVersion(&runtime), cudaSuccess);
  ASSERT_EQ(cudaDriverGetVersion(&driver), cudaSuccess);
  const auto [kind, check_position] = GetParam();
  const std::array names{"legal", "dynamic-parallelism", "device-graph-launch"};
  const auto report = [&](const char* api, cudaError_t result) {
    std::printf("runtime=%d driver=%d kind=%s position=%s %s=%s\n",
                runtime,
                driver,
                names[kind],
                check_position ? "WHILE-check" : "IF-body",
                api,
                cudaGetErrorName(result));
    std::fflush(stdout);
    static_cast<void>(cudaGetLastError());
    return result;
  };
  Owners owner;
  ASSERT_EQ(cudaStreamCreateWithFlags(&owner.stream, cudaStreamNonBlocking), cudaSuccess);
  ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&owner.output), sizeof(unsigned)), cudaSuccess);
  ASSERT_EQ(cudaMemset(owner.output, 0, sizeof(unsigned)), cudaSuccess);
  ASSERT_EQ(cudaGraphCreate(&owner.leaf_graph, 0U), cudaSuccess);
  cudaGraphNode_t node{};
  void* arguments[]{&owner.output};
  ASSERT_EQ(add_kernel(owner.leaf_graph, reinterpret_cast<void*>(leaf), arguments, &node),
            cudaSuccess);
  ASSERT_EQ(cudaGraphInstantiate(
                &owner.device_exec, owner.leaf_graph, cudaGraphInstantiateFlagDeviceLaunch),
            cudaSuccess);
  ASSERT_EQ(cudaGraphUpload(owner.device_exec, owner.stream), cudaSuccess);
  ASSERT_EQ(cudaMemcpyToSymbolAsync(device_graph,
                                    &owner.device_exec,
                                    sizeof(owner.device_exec),
                                    0,
                                    cudaMemcpyHostToDevice,
                                    owner.stream),
            cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(owner.stream), cudaSuccess);
  ASSERT_EQ(cudaGraphCreate(&owner.body, 0U), cudaSuccess);
  const std::array functions{reinterpret_cast<void*>(leaf),
                             reinterpret_cast<void*>(dynamic_parallelism),
                             reinterpret_cast<void*>(device_graph_launch)};
  auto status = report(
      "cudaGraphAddKernelNode(body)",
      add_kernel(owner.body, check_position ? functions[0] : functions[kind], arguments, &node));
  if (status != cudaSuccess) {
    EXPECT_NE(kind, 0);
    return;
  }
  ASSERT_EQ(cudaGraphCreate(&owner.graph, 0U), cudaSuccess);
  cudaGraphConditionalHandle run{}, fire{};
  ASSERT_EQ(cudaGraphConditionalHandleCreate(&run, owner.graph, 1U, cudaGraphCondAssignDefault),
            cudaSuccess);
  ASSERT_EQ(cudaGraphConditionalHandleCreate(&fire, owner.graph, 1U, cudaGraphCondAssignDefault),
            cudaSuccess);
  cudaGraphNodeParams loop{};
  loop.type = cudaGraphNodeTypeConditional;
  loop.conditional.handle = run;
  loop.conditional.type = cudaGraphCondTypeWhile;
  loop.conditional.size = 1U;
  ASSERT_EQ(cudaGraphAddNode(&node, owner.graph, nullptr, nullptr, 0U, &loop), cudaSuccess);
  const auto iteration = loop.conditional.phGraph_out[0];
  cudaGraphNode_t check{};
  status = report(
      "cudaGraphAddKernelNode(check)",
      add_kernel(iteration, check_position ? functions[kind] : functions[0], arguments, &check));
  if (status != cudaSuccess) {
    EXPECT_NE(kind, 0);
    return;
  }
  cudaGraphNodeParams conditional{};
  conditional.type = cudaGraphNodeTypeConditional;
  conditional.conditional.handle = fire;
  conditional.conditional.type = cudaGraphCondTypeIf;
  conditional.conditional.size = 1U;
  cudaGraphNode_t accepted{};
  ASSERT_EQ(cudaGraphAddNode(&accepted, iteration, &check, nullptr, 1U, &conditional), cudaSuccess);
  status = report("cudaGraphAddChildGraphNode",
                  cudaGraphAddChildGraphNode(
                      &node, conditional.conditional.phGraph_out[0], nullptr, 0U, owner.body));
  if (status != cudaSuccess) {
    EXPECT_NE(kind, 0);
    return;
  }
  void* finish_arguments[]{&run};
  ASSERT_EQ(
      add_kernel(iteration, reinterpret_cast<void*>(finish), finish_arguments, &node, accepted),
      cudaSuccess);
  // Probe both finalization entry points and explicit upload, keeping all unsupported graphs
  // unlaunched. Rejection at any stage is visible in the log; success is not a support guarantee.
  for (int api = 0; api < 3; ++api) {
    cudaGraphInstantiateParams parameters{};
    parameters.uploadStream = owner.stream;
    parameters.flags = api == 2 ? cudaGraphInstantiateFlagUpload : 0U;
    status = report(
        api == 0   ? "cudaGraphInstantiate"
        : api == 1 ? "cudaGraphInstantiateWithParams"
                   : "cudaGraphInstantiateWithParams(Upload)",
        api == 0 ? cudaGraphInstantiate(&owner.executable, owner.graph, 0U)
                 : cudaGraphInstantiateWithParams(&owner.executable, owner.graph, &parameters));
    if (api != 0) {
      std::printf("instantiate result_out=%d\n", static_cast<int>(parameters.result_out));
    }
    if (kind == 0) {
      ASSERT_EQ(status, cudaSuccess);
    }
    // Forbidden constructs are characterization only; driver rejection is not a contract.
    if (status != cudaSuccess) {
      continue;
    }
    const auto uploaded =
        report("cudaGraphUpload", cudaGraphUpload(owner.executable, owner.stream));
    if (kind == 0) {
      ASSERT_EQ(uploaded, cudaSuccess);
    }
    if (uploaded == cudaSuccess) {
      ASSERT_EQ(cudaStreamSynchronize(owner.stream), cudaSuccess);
    }
    if (kind == 0 && uploaded == cudaSuccess) {
      ASSERT_EQ(cudaGraphLaunch(owner.executable, owner.stream), cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(owner.stream), cudaSuccess);
      unsigned result{};
      ASSERT_EQ(cudaMemcpy(&result, owner.output, sizeof(result), cudaMemcpyDeviceToHost),
                cudaSuccess);
      EXPECT_EQ(result, 7U);
    }
    ASSERT_EQ(cudaGraphExecDestroy(owner.executable), cudaSuccess);
    owner.executable = nullptr;
  }
}
std::string native_case_name(const testing::TestParamInfo<std::tuple<int, bool>>& info) {
  const std::array kinds{"Legal", "DynamicParallelism", "DeviceGraphLaunch"};
  return std::string{kinds[std::get<0>(info.param)]}.append(std::get<1>(info.param) ? "WhileCheck"
                                                                                    : "IfBody");
}
INSTANTIATE_TEST_SUITE_P(IndependentCUDA, CUDAConditionalLaunchRestrictions,
                         testing::Combine(testing::Values(0, 1, 2), testing::Bool()),
                         native_case_name);
}  // namespace
