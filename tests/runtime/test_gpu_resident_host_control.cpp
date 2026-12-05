// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <gtest/gtest.h>
#include <chrono>
#include <future>
#include <memory>
#include "runtime/runtime_gpu_resident_control.hpp"
#include "runtime/runtime_gpu_resident_notification.hpp"
namespace holoscan::detail {
// REQ: RUNTIME-111
TEST(GPUResidentHostControl, TerminalWaitRejectsHostDependenciesAndExternalWakesInRelease) {
  RuntimeWakeState wake;
  EXPECT_TRUE(gpu_resident_terminal_wait_allowed(wake, false, false, false, false));
  for (unsigned bit = 0; bit < 4; ++bit) {
    EXPECT_FALSE(gpu_resident_terminal_wait_allowed(wake, bit == 0, bit == 1, bit == 2, bit == 3));
  }
#if defined(__linux__)
  ASSERT_TRUE(wake.prepare_external_wait());
  EXPECT_FALSE(gpu_resident_terminal_wait_allowed(wake, false, false, false, false));
#endif
}

// REQ: RUNTIME-111
TEST(GPUResidentHostControl, NativeTerminalCallbackAndStopNeedNoCUDAImplementation) {
  // The target deliberately links no CUDA runtime, CUDA driver, or Holoscan shared library.
  // It runs the production callback and direct stop primitive, not copied implementations.
  using namespace std::chrono_literals;
  for (const auto native : {cudaSuccess, cudaErrorLaunchFailure}) {
    RuntimeWakeState wake;
    auto completion = std::make_shared<RuntimeGPUResidentCompletion>();
    RuntimeGPUResidentWakeRegistration registered{completion, wake};
    completion->callback_lease = completion;
    auto waiter = std::async(std::launch::async, [&] {
      return wake.wait_until_blocking(std::chrono::steady_clock::now() + 2s);
    });
    gpu_resident_terminal_callback(nullptr, native, completion.get());
    EXPECT_TRUE(waiter.get());
    EXPECT_EQ(completion->status.load(), native);
    EXPECT_FALSE(completion->callback_lease);
  }
  GPUControl control{};
  EXPECT_EQ(control.stop, 0U);
  publish_gpu_resident_stop(&control);
  EXPECT_EQ(std::atomic_ref<std::uint32_t>{control.stop}.load(std::memory_order_acquire), 1U);
  publish_gpu_resident_stop(nullptr);
}

// REQ: RUNTIME-111
TEST(GPUResidentHostControl, TerminalDeliveryAndRegistrationPublishDistinctPendingTokens) {
  for (const bool deliver_before_registration : {false, true}) {
    RuntimeWakeState wake;
    auto completion = std::make_shared<RuntimeGPUResidentCompletion>();
    completion->callback_lease = completion;
    wake.signal();
    if (deliver_before_registration) {
      gpu_resident_terminal_callback(nullptr, cudaSuccess, completion.get());
    }
    RuntimeGPUResidentWakeRegistration registered{completion, wake};
    if (!deliver_before_registration) {
      gpu_resident_terminal_callback(nullptr, cudaSuccess, completion.get());
    }
    EXPECT_EQ(wake.drain(), 2U);
  }
}
// REQ: RUNTIME-110
TEST(GPUResidentHostControl, SuccessfulRegistrationRetainsHostStateUntilLateDelivery) {
  std::weak_ptr<RuntimeGPUResidentCompletion> retained;
  RuntimeGPUResidentCompletion* callback_state{};
  {
    RuntimeWakeState wake;
    auto completion = std::make_shared<RuntimeGPUResidentCompletion>();
    retained = completion;
    callback_state = completion.get();
    EXPECT_EQ(
        register_gpu_resident_terminal_callback(
            nullptr,
            completion,
            [&](cudaStream_t stream, cudaStreamCallback_t callback, void* data, unsigned flags) {
              EXPECT_EQ(stream, nullptr);
              EXPECT_EQ(callback, &gpu_resident_terminal_callback);
              EXPECT_EQ(data, callback_state);
              EXPECT_EQ(flags, 0U);
              return cudaSuccess;
            }),
        cudaSuccess);
    RuntimeGPUResidentWakeRegistration registration{completion, wake};
    // A successfully registered callback can arrive after its owner and wake are destroyed.
  }
  ASSERT_FALSE(retained.expired());
  gpu_resident_terminal_callback(nullptr, cudaErrorLaunchFailure, callback_state);
  EXPECT_TRUE(retained.expired());
}

// REQ: RUNTIME-110
TEST(GPUResidentHostControl, FailedRegistrationReleasesCallbackReferenceWithoutDelivery) {
  for (const auto error : {cudaErrorInvalidResourceHandle,
                           cudaErrorInvalidValue,
                           cudaErrorNotSupported,
                           cudaErrorLaunchFailure,
                           cudaErrorUnknown}) {
    SCOPED_TRACE(static_cast<int>(error));
    std::weak_ptr<RuntimeGPUResidentCompletion> retained;
    RuntimeWakeState wake;
    {
      auto completion = std::make_shared<RuntimeGPUResidentCompletion>();
      retained = completion;
      RuntimeGPUResidentWakeRegistration registration{completion, wake};
      unsigned calls{};
      EXPECT_EQ(register_gpu_resident_terminal_callback(
                    nullptr,
                    completion,
                    [&](cudaStream_t, cudaStreamCallback_t, void*, unsigned) {
                      ++calls;
                      EXPECT_TRUE(completion->callback_lease);
                      return error;
                    }),
                error);
      EXPECT_EQ(calls, 1U);
      EXPECT_FALSE(completion->callback_lease);
      EXPECT_EQ(completion->status.load(), cudaErrorNotReady);
      EXPECT_FALSE(wake.pending());
    }
    // No callback is needed to break a self-reference after failed registration.
    EXPECT_TRUE(retained.expired());
    EXPECT_FALSE(wake.pending());
  }
}

// REQ: RUNTIME-110
TEST(GPUResidentHostControl, SuccessfulRegistrationAllowsDeliveryBeforeReturning) {
  for (const auto terminal_status : {cudaSuccess, cudaErrorLaunchFailure}) {
    auto completion = std::make_shared<RuntimeGPUResidentCompletion>();
    const std::weak_ptr<RuntimeGPUResidentCompletion> retained = completion;
    RuntimeWakeState wake;
    {
      RuntimeGPUResidentWakeRegistration registration{completion, wake};
      EXPECT_EQ(register_gpu_resident_terminal_callback(
                    nullptr,
                    completion,
                    [&](cudaStream_t stream, cudaStreamCallback_t callback, void* data, unsigned) {
                      callback(stream, terminal_status, data);
                      return cudaSuccess;
                    }),
                cudaSuccess);
      EXPECT_EQ(completion->status.load(), terminal_status);
      EXPECT_FALSE(completion->callback_lease);
      EXPECT_EQ(wake.drain(), 1U);
    }
    completion.reset();
    EXPECT_TRUE(retained.expired());
  }
}
}  // namespace holoscan::detail
