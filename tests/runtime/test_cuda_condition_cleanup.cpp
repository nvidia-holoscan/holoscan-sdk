// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <holoscan/core/condition.hpp>

#include "runtime/graph_exec.hpp"
#include "runtime/runtime_cuda_condition.hpp"

namespace {
struct NativeCalls {
  holoscan::CUDAConditionResult result{};
  holoscan::CUDAConditionResult host{};
  bool select_failure{};
  bool fence_failure{};
  bool enqueue_failure{};
  std::vector<std::string> cleanup;
} calls;
void ready(holoscan::CUDAConditionResult*) {}
}  // namespace

// Linker wrappers exercise the production attachment, including partial submission and device
// selection, without requiring a CUDA driver. Fake allocations are owned by the fixture state.
extern "C" {
cudaError_t __wrap_cudaGetDevice(int* device) {
  *device = calls.select_failure ? 1 : 0;
  return cudaSuccess;
}
cudaError_t __wrap_cudaSetDevice(int) {
  return cudaErrorInvalidDevice;
}
cudaError_t __wrap_cudaFuncGetAttributes(cudaFuncAttributes*, const void*) {
  return cudaSuccess;
}
cudaError_t __wrap_cudaMalloc(void** memory, std::size_t) {
  *memory = &calls.result;
  return cudaSuccess;
}
cudaError_t __wrap_cudaMallocHost(void** memory, std::size_t) {
  *memory = &calls.host;
  return cudaSuccess;
}
cudaError_t __wrap_cudaEventCreateWithFlags(cudaEvent_t* event, unsigned) {
  *event = reinterpret_cast<cudaEvent_t>(&calls);
  return cudaSuccess;
}
cudaError_t __wrap_cudaMemsetAsync(void*, int, std::size_t, cudaStream_t) {
  return calls.enqueue_failure ? cudaErrorUnknown : cudaSuccess;
}
cudaError_t __wrap_cudaLaunchKernel(const void*, dim3, dim3, void**, std::size_t, cudaStream_t) {
  return cudaSuccess;
}
cudaError_t __wrap_cudaMemcpyAsync(void*, const void*, std::size_t, cudaMemcpyKind, cudaStream_t) {
  return cudaSuccess;
}
cudaError_t __wrap_cudaEventRecord(cudaEvent_t, cudaStream_t) {
  return cudaSuccess;
}
cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t) {
  calls.cleanup.emplace_back("fence");
  return calls.fence_failure ? cudaErrorUnknown : cudaSuccess;
}
cudaError_t __wrap_cudaEventDestroy(cudaEvent_t) {
  calls.cleanup.emplace_back("event");
  return cudaSuccess;
}
cudaError_t __wrap_cudaFree(void*) {
  calls.cleanup.emplace_back("device");
  return cudaSuccess;
}
cudaError_t __wrap_cudaFreeHost(void*) {
  calls.cleanup.emplace_back("host");
  return cudaSuccess;
}
}

namespace holoscan::detail {
namespace {
class CUDAConditionCleanup : public testing::Test {
 protected:
  void SetUp() override {
    calls = {};
    owner.compute_device = DeviceId{0};
    owner.compute_stream = reinterpret_cast<cudaStream_t>(&calls);
    owner.condition_binding = condition("ready", bind_condition(&ready));
  }
  std::shared_ptr<RunReadinessAttachment> attachment(bool submit) {
    auto created = make_cuda_condition_attachment(owner);
    EXPECT_TRUE(created);
    if (!created) {
      return {};
    }
    if (submit) {
      const auto observed = (*created)->observe_condition();
      EXPECT_TRUE(observed);
      if (observed) {
        EXPECT_FALSE(observed->has_value());
      }
    }
    return std::move(*created);
  }
  RuntimeOperatorInstance owner;
};

// REQ: RUNTIME-110
TEST_F(CUDAConditionCleanup, UnsubmittedAttachmentReleasesWithoutFencing) {
  auto value = attachment(false);
  ASSERT_TRUE(value);
  value.reset();
  EXPECT_EQ(calls.cleanup, (std::vector<std::string>{"event", "device", "host"}));
}

// REQ: RUNTIME-110
TEST_F(CUDAConditionCleanup, SubmittedAttachmentFencesBeforeEveryRelease) {
  auto value = attachment(true);
  ASSERT_TRUE(value);
  value.reset();
  EXPECT_EQ(calls.cleanup, (std::vector<std::string>{"fence", "event", "device", "host"}));
}

// REQ: RUNTIME-110
TEST_F(CUDAConditionCleanup, FailedFenceRetainsEventAndBothResultBuffers) {
  auto value = attachment(true);
  ASSERT_TRUE(value);
  calls.fence_failure = true;
  value.reset();
  EXPECT_EQ(calls.cleanup, (std::vector<std::string>{"fence"}));
}

// REQ: RUNTIME-110
TEST_F(CUDAConditionCleanup, PartialSubmissionStillRequiresSuccessfulFence) {
  auto value = attachment(false);
  ASSERT_TRUE(value);
  calls.enqueue_failure = true;
  EXPECT_FALSE(value->observe_condition());
  calls.fence_failure = true;
  value.reset();
  EXPECT_EQ(calls.cleanup, (std::vector<std::string>{"fence"}));
}

// REQ: RUNTIME-110
TEST_F(CUDAConditionCleanup, FailedDeviceSelectionRetainsAllHandles) {
  for (const bool submit : {false, true}) {
    calls = {};
    auto value = attachment(submit);
    ASSERT_TRUE(value);
    calls.select_failure = true;
    value.reset();
    EXPECT_TRUE(calls.cleanup.empty());
  }
}

// REQ: RUNTIME-110
TEST_F(CUDAConditionCleanup, RetiredStreamReleasesWithoutTouchingNativeStream) {
  auto lifetime = std::make_shared<holomq::cuda::StreamLifetime>(owner.compute_stream, 0);
  owner.compute_stream_lifetime = lifetime;
  auto value = attachment(true);
  ASSERT_TRUE(value);
  lifetime->close();
  ASSERT_TRUE(lifetime->publish_retired());
  calls.fence_failure = true;
  value.reset();
  EXPECT_EQ(calls.cleanup, (std::vector<std::string>{"event", "device", "host"}));
}
}  // namespace
}  // namespace holoscan::detail
