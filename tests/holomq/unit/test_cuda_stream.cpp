/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "buffer_pool/sync/deferred_ref_release.hpp"
#include "cuda/context.hpp"
#include "cuda/stream.hpp"

#include <cuda.h>

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <semaphore>
#include <utility>

namespace {

void skip_unless_cuda_available() {
  const CUresult init_result = cuInit(0);
  if (init_result != CUDA_SUCCESS) {
    GTEST_SKIP() << "CUDA driver not available";
  }

  CUdevice device{};
  if (cuDeviceGet(&device, 0) != CUDA_SUCCESS) {
    GTEST_SKIP() << "No CUDA device available";
  }
}

[[nodiscard]] holomq::cuda::Context make_cuda_context() {
  CUdevice device{};
  if (cuDeviceGet(&device, 0) != CUDA_SUCCESS) {
    return {};
  }
  return holomq::cuda::Context{device};
}

struct HostFnState {
  std::binary_semaphore resume{0};
  std::atomic<bool> ran{false};
  std::atomic<bool> timed_out{false};
};

struct HostFnPayload {
  std::shared_ptr<HostFnState> state;
};

// Declared after its stream so fatal assertions open the gate before stream teardown.
class ScopedHostFnRelease {
 public:
  explicit ScopedHostFnRelease(std::shared_ptr<HostFnState> state) : state_(std::move(state)) {}
  ~ScopedHostFnRelease() { release(); }
  ScopedHostFnRelease(const ScopedHostFnRelease&) = delete;
  ScopedHostFnRelease& operator=(const ScopedHostFnRelease&) = delete;

  void release() {
    if (state_) {
      state_->resume.release();
      state_.reset();
    }
  }

 private:
  std::shared_ptr<HostFnState> state_;
};

void CUDAAPI set_host_fn_flag(void* user_data) {
  const std::unique_ptr<HostFnPayload> payload{static_cast<HostFnPayload*>(user_data)};
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds{5};
  while (!payload->state->resume.try_acquire_until(deadline)) {
    if (std::chrono::steady_clock::now() >= deadline) {
      payload->state->timed_out.store(true, std::memory_order_release);
      break;
    }
  }
  payload->state->ran.store(true, std::memory_order_release);
}

[[nodiscard]] CUresult launch_host_fn(CUstream stream, std::shared_ptr<HostFnState> state) {
  auto payload = std::make_unique<HostFnPayload>(HostFnPayload{std::move(state)});
  const CUresult result = cuLaunchHostFunc(stream, set_host_fn_flag, payload.get());
  if (result == CUDA_SUCCESS) {
    (void)payload.release();
  }
  return result;
}

}  // namespace

TEST(CudaStreamTest, DestructorSynchronizesPendingHostFunction) {
  skip_unless_cuda_available();

  holomq::cuda::Context cuda_ctx = make_cuda_context();
  ASSERT_TRUE(static_cast<bool>(cuda_ctx));
  ASSERT_EQ(cuCtxSetCurrent(cuda_ctx.get()), CUDA_SUCCESS);

  const auto host_fn = std::make_shared<HostFnState>();

  {
    holomq::cuda::Stream stream(CU_STREAM_NON_BLOCKING);
    ASSERT_TRUE(static_cast<bool>(stream));

    ScopedHostFnRelease release_host_fn{host_fn};
    ASSERT_EQ(launch_host_fn(reinterpret_cast<CUstream>(stream.get()), host_fn), CUDA_SUCCESS);
    ASSERT_EQ(cuStreamQuery(reinterpret_cast<CUstream>(stream.get())), CUDA_ERROR_NOT_READY);
    release_host_fn.release();
  }

  EXPECT_TRUE(host_fn->ran.load(std::memory_order_acquire));
  EXPECT_FALSE(host_fn->timed_out.load(std::memory_order_acquire));
}

TEST(CudaStreamTest, MoveAssignDrainsReplacedStream) {
  skip_unless_cuda_available();

  holomq::cuda::Context cuda_ctx = make_cuda_context();
  ASSERT_TRUE(static_cast<bool>(cuda_ctx));
  ASSERT_EQ(cuCtxSetCurrent(cuda_ctx.get()), CUDA_SUCCESS);

  const auto replaced_fn = std::make_shared<HostFnState>();
  const auto transferred_fn = std::make_shared<HostFnState>();

  holomq::cuda::Stream first(CU_STREAM_NON_BLOCKING);
  ASSERT_TRUE(static_cast<bool>(first));
  holomq::cuda::Stream second(CU_STREAM_NON_BLOCKING);
  ASSERT_TRUE(static_cast<bool>(second));

  ScopedHostFnRelease release_transferred_fn{transferred_fn};
  ScopedHostFnRelease release_replaced_fn{replaced_fn};
  ASSERT_EQ(launch_host_fn(reinterpret_cast<CUstream>(first.get()), transferred_fn), CUDA_SUCCESS);
  ASSERT_EQ(launch_host_fn(reinterpret_cast<CUstream>(second.get()), replaced_fn), CUDA_SUCCESS);
  ASSERT_EQ(cuStreamQuery(reinterpret_cast<CUstream>(second.get())), CUDA_ERROR_NOT_READY);

  // CUDA may serialize callbacks from independent streams; neither may block the other here.
  release_transferred_fn.release();
  release_replaced_fn.release();

  CUstream_st* const transferred_handle = first.get();
  second = std::move(first);

  // Move assignment destroys the replaced stream, so its pending host function must have drained.
  // The transferred stream is adopted as-is; its pending work travels with the handle.
  EXPECT_TRUE(replaced_fn->ran.load(std::memory_order_acquire));
  EXPECT_FALSE(replaced_fn->timed_out.load(std::memory_order_acquire));
  EXPECT_FALSE(static_cast<bool>(first));
  EXPECT_EQ(second.get(), transferred_handle);

  // Draining the new owner completes the work that was pending on the transferred stream.
  second = holomq::cuda::Stream{};
  EXPECT_TRUE(transferred_fn->ran.load(std::memory_order_acquire));
  EXPECT_FALSE(transferred_fn->timed_out.load(std::memory_order_acquire));
}

TEST(CudaStreamTest, NullStreamPinsDeferredRefCount) {
  auto mapping_or = holomq::ShmRefCountMapping::create(1U);
  ASSERT_TRUE(mapping_or.has_value());
  holomq::ShmRefCountMappingPtr mapping = std::move(mapping_or).value();
  ASSERT_TRUE(mapping->table().try_acquire_slot(0U));

  holomq::defer_ref_release_on_stream(mapping, 0U, nullptr);
  EXPECT_EQ(mapping->table().ref_count(0U), 1U)
      << "uncertain CUDA completion must keep the slot pinned";

  mapping->table().release_ref(0U);
}
