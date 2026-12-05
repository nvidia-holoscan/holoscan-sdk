// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <chrono>
#include <cstddef>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <utility>

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <holoscan/core/condition.hpp>

#include <holomq/cuda/stream_lifetime.hpp>
#include "../common/cuda_test_utils.hpp"
#include "runtime/graph_exec.hpp"
#include "runtime/runtime_cuda_condition.hpp"

namespace holoscan::detail {
namespace {
using namespace std::chrono_literals;

__global__ void lifetime_ready(CUDAConditionResult* result) {
  result->ready = 1U;
  result->error = 0U;
}

#if defined(__linux__)
// Protect the entire retired object's storage so a borrowed read deterministically faults even
// without a memory checker. Keep the mapping until after the attachment has been destroyed.
class GuardedOperatorOwner {
 public:
  GuardedOperatorOwner() {
    const auto page = static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
    bytes_ = ((sizeof(RuntimeOperatorInstance) + page - 1U) / page) * page;
    storage_ = mmap(nullptr, bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (storage_ != MAP_FAILED) {
      owner_ = std::construct_at(static_cast<RuntimeOperatorInstance*>(storage_));
    }
  }
  ~GuardedOperatorOwner() {
    if (owner_) {
      std::destroy_at(owner_);
    }
    if (storage_ != MAP_FAILED) {
      static_cast<void>(munmap(storage_, bytes_));
    }
  }
  GuardedOperatorOwner(const GuardedOperatorOwner&) = delete;
  GuardedOperatorOwner& operator=(const GuardedOperatorOwner&) = delete;
  RuntimeOperatorInstance* get() const { return owner_; }
  bool retire() {
    std::destroy_at(owner_);
    owner_ = nullptr;
    return mprotect(storage_, bytes_, PROT_NONE) == 0;
  }

 private:
  void* storage_{MAP_FAILED};
  std::size_t bytes_{};
  RuntimeOperatorInstance* owner_{};
};
#endif

class CUDAConditionLifetimeTest : public testing::Test {
 protected:
  void SetUp() override {
    if (!holoscan::test::has_cuda_device()) {
      GTEST_SKIP() << "No CUDA device";
    }
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  }
  void verify_retired_owner(bool submit, bool consume) {
#if defined(__linux__)
    holoscan::test::UniqueCudaStream stream;
    ASSERT_EQ(holoscan::test::create_non_blocking_cuda_stream(stream), cudaSuccess);
    GuardedOperatorOwner storage;
    ASSERT_NE(storage.get(), nullptr);
    storage.get()->compute_device = DeviceId{0};
    storage.get()->compute_stream = stream.get();
    storage.get()->condition_binding = condition("ready", bind_condition(&lifetime_ready));
    auto created = make_cuda_condition_attachment(*storage.get());
    ASSERT_TRUE(created) << created.error().message;
    auto attachment = std::move(*created);
    if (submit) {
      auto first = attachment->observe_condition();
      ASSERT_TRUE(first) << first.error().message;
      ASSERT_FALSE(first->has_value());
      if (consume) {
        const auto deadline = std::chrono::steady_clock::now() + 5s;
        bool ready{};
        do {
          auto observed = attachment->observe_condition();
          ASSERT_TRUE(observed) << observed.error().message;
          if (observed->has_value()) {
            ready = **observed;
            break;
          }
          std::this_thread::yield();
        } while (std::chrono::steady_clock::now() < deadline);
        ASSERT_TRUE(ready);
      }
    }
    ASSERT_TRUE(storage.retire());
    // This order matches the registry outliving GraphExec. No destructor path may read owner_.
    attachment.reset();
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
#else
    GTEST_SKIP() << "Guarded owner storage requires Linux mprotect";
#endif
  }
};

// REQ: RUNTIME-110
TEST_F(CUDAConditionLifetimeTest, UnobservedAttachmentOutlivesItsOperator) {
  verify_retired_owner(false, false);
}

// REQ: RUNTIME-110
TEST_F(CUDAConditionLifetimeTest, CompletedAttachmentOutlivesItsOperator) {
  verify_retired_owner(true, true);
}

// REQ: RUNTIME-110
TEST_F(CUDAConditionLifetimeTest, PendingAttachmentOutlivesItsOperator) {
  verify_retired_owner(true, false);
}

// REQ: RUNTIME-110
TEST_F(CUDAConditionLifetimeTest, PendingAttachmentOutlivesRetiredNativeStream) {
  RuntimeOperatorInstance owner;
  owner.compute_device = DeviceId{0};
  holoscan::test::UniqueCudaStream stream;
  ASSERT_EQ(holoscan::test::create_non_blocking_cuda_stream(stream), cudaSuccess);
  auto lifetime = std::make_shared<holomq::cuda::StreamLifetime>(stream.get(), 0);
  owner.compute_stream = stream.get();
  owner.compute_stream_lifetime = lifetime;
  owner.condition_binding = condition("ready", bind_condition(&lifetime_ready));
  auto created = make_cuda_condition_attachment(owner);
  ASSERT_TRUE(created);
  auto attachment = std::move(*created);
  ASSERT_TRUE(attachment->observe_condition());
  lifetime->close();
  ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
  ASSERT_TRUE(lifetime->publish_retired());
  stream.reset();
  owner.compute_stream = nullptr;
  owner.compute_stream_lifetime.reset();
  attachment.reset();
  // A destructor synchronize on the stale stream leaves cudaErrorInvalidResourceHandle here.
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

void unregistered_host_function(CUDAConditionResult*) {}

// REQ: OPERATOR-095
TEST_F(CUDAConditionLifetimeTest, UnregisteredKernelExplainsEntryPointAndSharedRuntimeRequirement) {
  holoscan::test::UniqueCudaStream stream;
  ASSERT_EQ(holoscan::test::create_non_blocking_cuda_stream(stream), cudaSuccess);
  RuntimeOperatorInstance owner;
  owner.compute_device = DeviceId{0};
  owner.compute_stream = stream.get();
  owner.condition_binding =
      condition("unregistered-ready", bind_condition(&unregistered_host_function));
  auto result = make_cuda_condition_attachment(owner);
  ASSERT_FALSE(result);
  EXPECT_EQ(result.error().code, ErrorCode::kFailure);
  EXPECT_NE(result.error().message.find("unregistered-ready"), std::string::npos);
  EXPECT_NE(result.error().message.find("__global__"), std::string::npos);
  EXPECT_NE(result.error().message.find("--cudart shared"), std::string::npos);
  static_cast<void>(cudaGetLastError());
}

// REQ: RUNTIME-113
// REQ: RUNTIME-112
TEST_F(CUDAConditionLifetimeTest, DeviceSelectionFailureRetainsNativeAPIAndStatus) {
  holoscan::test::UniqueCudaStream stream;
  ASSERT_EQ(holoscan::test::create_non_blocking_cuda_stream(stream), cudaSuccess);
  RuntimeOperatorInstance owner;
  owner.compute_device = DeviceId{std::numeric_limits<std::int32_t>::max()};
  owner.compute_stream = stream.get();
  owner.condition_binding = condition("ready", bind_condition(&lifetime_ready));
  auto result = make_cuda_condition_attachment(owner);
  ASSERT_FALSE(result);
  EXPECT_EQ(result.error().code, ErrorCode::kFailure);
  EXPECT_NE(result.error().message.find("cudaSetDevice"), std::string::npos);
  EXPECT_NE(result.error().message.find("cudaErrorInvalidDevice"), std::string::npos);
  static_cast<void>(cudaGetLastError());
}

// REQ: RUNTIME-110
TEST_F(CUDAConditionLifetimeTest, PreparationFailureReleasesWithoutObservation) {
  RuntimeOperatorInstance owner;
  owner.compute_device = DeviceId{0};
  owner.condition_binding = condition("ready", bind_condition(&lifetime_ready));
  // Missing stream fails before allocation. Destruction must also tolerate partial preparation.
  auto created = make_cuda_condition_attachment(owner);
  ASSERT_FALSE(created);
  EXPECT_EQ(created.error().code, ErrorCode::kIncompatible);
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}
}  // namespace
}  // namespace holoscan::detail
