// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <cuda/atomic>

#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <thread>
#include <utility>

#include <holoscan/core/condition.hpp>
#include "../common/cuda_test_utils.hpp"
#include "runtime/runtime_gpu_resident_graph.hpp"

namespace holoscan::detail {
namespace {
using namespace std::chrono_literals;

// Device readiness, body counters and producer publication for the shared controller fixture.
// Representative test:
// GPUResidentGraphTest.RepeatedLevelReadyRetiresTheFiniteCountWithOneSubmission.
__device__ unsigned available;
__device__ unsigned device_error;
__device__ unsigned retired;
__device__ unsigned observations;

__global__ void readiness(CUDAConditionResult* result) {
  ++observations;
  result->ready = cuda::atomic_ref<unsigned, cuda::thread_scope_device>{available}.load(
      cuda::memory_order_acquire);
  result->error = device_error;
}
__global__ void publish_available_kernel(unsigned value) {
  cuda::atomic_ref<unsigned, cuda::thread_scope_device>{available}.store(
      value, cuda::memory_order_release);
}
cudaError_t publish_available(cudaStream_t stream, unsigned value) {
  void* arguments[]{&value};
  const auto launched = cudaLaunchKernel(
      reinterpret_cast<const void*>(publish_available_kernel), 1, 1, arguments, 0, stream);
  return launched == cudaSuccess ? cudaStreamSynchronize(stream) : launched;
}
__global__ void body_kernel() {
  ++retired;
}

// Own a kernel-only body and streams for native controller admission and execution tests.
// Representative test: GPUResidentCopyRewriteTest.CopyRewritePreservesAllBytesAndGuardRegions.
class GPUResidentGraphTest : public testing::Test {
 protected:
  void SetUp() override {
    int count{};
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
      GTEST_SKIP() << "No CUDA device";
    }
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    ASSERT_EQ(holoscan::test::create_non_blocking_cuda_stream(production_stream), cudaSuccess);
    cudaFuncAttributes attributes{};
    ASSERT_EQ(cudaFuncGetAttributes(&attributes, publish_available_kernel), cudaSuccess);
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    ASSERT_EQ(cudaGraphCreate(&body, 0U), cudaSuccess);
    cudaKernelNodeParams parameters{};
    parameters.func = reinterpret_cast<void*>(body_kernel);
    parameters.gridDim = dim3{1};
    parameters.blockDim = dim3{1};
    cudaGraphNode_t node{};
    ASSERT_EQ(cudaGraphAddKernelNode(&node, body, nullptr, 0U, &parameters), cudaSuccess);
    unsigned zero{};
    ASSERT_EQ(publish_available(zero), cudaSuccess);
    ASSERT_EQ(cudaMemcpyToSymbol(device_error, &zero, sizeof(zero)), cudaSuccess);
    ASSERT_EQ(cudaMemcpyToSymbol(retired, &zero, sizeof(zero)), cudaSuccess);
    ASSERT_EQ(cudaMemcpyToSymbol(observations, &zero, sizeof(zero)), cudaSuccess);
  }
  void TearDown() override {
    if (owner) {
      EXPECT_TRUE(owner->quiesce());
    }
    owner.reset();
    if (body) {
      EXPECT_EQ(cudaGraphDestroy(body), cudaSuccess);
    }
    if (stream) {
      EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    }
  }
  void create(std::optional<std::uint64_t> limit) {
    auto created = RuntimeGPUResidentGraph::create(body, &readiness, "frame-ready", limit);
    if (!created && created.error().code == ErrorCode::kNotSupported) {
      GTEST_SKIP() << created.error().message;
    }
    ASSERT_TRUE(created) << created.error().message;
    owner = std::move(*created);
  }
  bool await_terminal(RuntimeGPUResidentGraph* controller = nullptr) {
    auto* observed = controller ? controller : owner.get();
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    do {
      auto value = observed->observe();
      if (!value || value->has_value()) {
        return true;
      }
      std::this_thread::yield();
    } while (std::chrono::steady_clock::now() < deadline);
    return false;
  }
  cudaError_t publish_available(unsigned value) {
    return ::holoscan::detail::publish_available(production_stream.get(), value);
  }
  holoscan::test::UniqueCudaStream production_stream;
  cudaStream_t stream{};
  cudaGraph_t body{};
  std::unique_ptr<RuntimeGPUResidentGraph> owner;
};

}  // namespace
}  // namespace holoscan::detail
