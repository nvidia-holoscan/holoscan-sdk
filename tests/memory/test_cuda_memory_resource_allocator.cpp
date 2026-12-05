/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <utility>

#include "../common/cuda_test_utils.hpp"

#include <holoscan/memory/cuda_memory_resource_allocator.hpp>
#include <holoscan/memory/memory_buffer.hpp>

namespace holoscan {
using ::holoscan::test::create_non_blocking_cuda_stream;
using ::holoscan::test::has_cuda_device;
using ::holoscan::test::skip_without_cuda_device;
using ::holoscan::test::UniqueCudaStream;

// REQ: MEM-CUDA-MR-001
TEST(CudaMemoryResourceAllocator, InvalidSizeMatrixRejectsBeforeDeviceSetupAndAllowsRetry) {
  // Key setup: An invalid device makes any accidental CUDA setup distinguishable from parsing.
  using Config = CudaMemoryResourceAllocator::Config;
  const std::array members{&Config::device_memory_initial_size,
                           &Config::device_memory_max_size,
                           &Config::host_memory_initial_size,
                           &Config::host_memory_max_size};
  const std::array cases{
      std::pair{"   ", "not a number"},
      std::pair{"0MB", "must be positive"},
      std::pair{"-1MB", "must be positive"},
      std::pair{"nanMB", "not a finite number"},
      std::pair{"infMB", "not a finite number"},
      std::pair{"1e309MB", "out of range"},
      std::pair{"1e-400MB", "out of range"},
      std::pair{"1e30B", "too large"},
      std::pair{"1XB", "Unexpected storage size suffix"},
      std::pair{"0.5B", "rounds down to zero"},
      std::pair{"10000000000TB", "overflows size_t"},
  };
  for (const auto member : members) {
    for (const auto& [text, message] : cases) {
      SCOPED_TRACE(text);
      Config config{"1MB", "2MB", "1MB", "2MB", -1};
      config.*member = text;
      CudaMemoryResourceAllocator allocator(config);
      for (int attempt = 0; attempt < 2; ++attempt) {
        auto rejected = allocator.initialize_pool();
        ASSERT_FALSE(rejected);
        EXPECT_EQ(rejected.error().code, ErrorCode::kInvalidArgument);
        EXPECT_NE(runtime_error_message(rejected.error()).find(message), std::string::npos);
        // Key assertion: Every failed configuration remains uninitialized and safely retryable.
        auto stats = allocator.stats();
        ASSERT_TRUE(stats);
        EXPECT_FALSE(stats->initialized);
        EXPECT_TRUE(allocator.deinitialize_pool());
      }
    }
  }
}

// REQ: MEM-CUDA-MR-001
TEST(CudaMemoryResourceAllocator, RoundedSizeLimitRejectsBeforeIntegerConversion) {
  if constexpr (std::numeric_limits<std::size_t>::digits != 64) {
    GTEST_SKIP() << "64-bit size_t rounding boundary";
  }
  // Key setup: Both values produce exactly 2^64 as a double, beyond the integer range.
  for (const auto& [text, message] :
       {std::pair{"18446744073709551616B", "Storage size value is too large"},
        std::pair{"17592186044416MB", "Storage size overflows size_t"}}) {
    SCOPED_TRACE(text);
    CudaMemoryResourceAllocator allocator(
        CudaMemoryResourceAllocator::Config{text, "2MB", "1MB", "2MB", -1});
    auto rejected = allocator.initialize_pool();
    ASSERT_FALSE(rejected);
    // Key assertion: Reject the upper boundary as overflow, before an out-of-range cast.
    EXPECT_EQ(rejected.error().code, ErrorCode::kInvalidArgument);
    EXPECT_NE(runtime_error_message(rejected.error()).find(message), std::string::npos);
    EXPECT_TRUE(allocator.deinitialize_pool());
  }
}

// REQ: MEM-CUDA-MR-001
// REQ: MEM-CUDA-MR-002
TEST(CudaMemoryResourceAllocator, SizeUnitsAndFractionsReachCapacityValidationBeforeCuda) {
  // Key setup: Bracket each spelling between 1 MiB - 256 and 1 MiB before CUDA setup.
  for (const std::string_view text : {"1048576B",
                                      "1024KB",
                                      "1MB",
                                      "1",
                                      "0.0009765625GB",
                                      "0.00000095367431640625TB",
                                      "  1  mB"}) {
    SCOPED_TRACE(text);
    for (const bool upper_bound : {false, true}) {
      SCOPED_TRACE(upper_bound);
      CudaMemoryResourceAllocator allocator(CudaMemoryResourceAllocator::Config{
          std::string{text}, upper_bound ? "1MB" : "1048320B", "2MB", "1MB", -1});
      auto rejected = allocator.initialize_pool();
      ASSERT_FALSE(rejected);
      EXPECT_EQ(rejected.error().code, ErrorCode::kInvalidArgument);
      // Key assertion: The lower device bound rejects; the upper bound reaches the host check.
      EXPECT_NE(
          runtime_error_message(rejected.error())
              .find(upper_bound ? "Host memory max size must" : "Device memory max size must"),
          std::string::npos);
      EXPECT_TRUE(allocator.deinitialize_pool());
    }
  }
}

// Verifies pure configuration errors are reported before CUDA resources are created. A failed size
// parse should leave the allocator uninitialized and reusable for a clean retry/deinitialize path.
TEST(CudaMemoryResourceAllocator, InvalidSizeFailsBeforeCudaResourceCreation) {
  CudaMemoryResourceAllocator allocator(
      CudaMemoryResourceAllocator::Config{"not-a-size", "2MB", "1MB", "2MB", 0});

  auto first = allocator.initialize_pool();
  EXPECT_FALSE(first);
  EXPECT_NE(runtime_error_message(first.error()).find("Storage size value is not a number"),
            std::string::npos);

  auto stats = allocator.stats();
  ASSERT_TRUE(stats) << runtime_error_message(stats.error());
  EXPECT_FALSE(stats.value().initialized);

  auto second = allocator.initialize_pool();
  EXPECT_FALSE(second);
  EXPECT_NE(runtime_error_message(second.error()).find("Storage size value is not a number"),
            std::string::npos);

  EXPECT_TRUE(allocator.deinitialize_pool());
}

// Verifies initial/max pool-size consistency is checked before CUDA setup. A max smaller than the
// initial reservation should fail as configuration, not as a later CCCL construction error.
TEST(CudaMemoryResourceAllocator, RejectsMaxSizeSmallerThanInitialBeforeCudaSetup) {
  CudaMemoryResourceAllocator allocator(
      CudaMemoryResourceAllocator::Config{"2MB", "1MB", "1MB", "2MB", 0});

  auto result = allocator.initialize_pool();
  EXPECT_FALSE(result);
  EXPECT_NE(runtime_error_message(result.error()).find("Device memory max size must be greater"),
            std::string::npos);

  auto stats = allocator.stats();
  ASSERT_TRUE(stats) << runtime_error_message(stats.error());
  EXPECT_FALSE(stats.value().initialized);

  EXPECT_TRUE(allocator.deinitialize_pool());
}

// Verifies the native stream-aware allocator API reaches the CCCL-backed device allocation path and
// can be used with CUDA work on the same stream.
TEST(CudaMemoryResourceAllocator, GenericStreamApiAllocatesDeviceMemory) {
  skip_without_cuda_device();

  UniqueCudaStream stream;
  ASSERT_EQ(create_non_blocking_cuda_stream(stream), cudaSuccess);

  CudaMemoryResourceAllocator allocator(
      CudaMemoryResourceAllocator::Config{"1MB", "2MB", "1MB", "2MB", 0});
  ASSERT_TRUE(allocator.initialize_pool());

  auto maybe_pointer = allocator.allocate_async(256, MemoryStorageType::kDevice, stream.get());
  ASSERT_TRUE(maybe_pointer) << runtime_error_message(maybe_pointer.error());
  ASSERT_NE(maybe_pointer.value(), nullptr);

  ASSERT_EQ(cudaMemsetAsync(maybe_pointer.value(), 0x5A, 256, stream.get()), cudaSuccess);

  auto free_result = allocator.free_async(maybe_pointer.value(), stream.get());
  ASSERT_TRUE(free_result) << runtime_error_message(free_result.error());
  ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

  EXPECT_TRUE(allocator.deinitialize_pool());
}

// Verifies the Holoscan-facing allocator capacity is enforced before asking CCCL to allocate:
// oversized device and pinned-host requests fail predictably and do not enter the allocation map.
// REQ: MEM-CUDA-MR-004
// REQ: MEM-CUDA-MR-009
TEST(CudaMemoryResourceAllocator, RejectsAllocationsBeyondConfiguredMax) {
  skip_without_cuda_device();

  UniqueCudaStream stream;
  ASSERT_EQ(create_non_blocking_cuda_stream(stream), cudaSuccess);

  CudaMemoryResourceAllocator allocator(
      CudaMemoryResourceAllocator::Config{"1MB", "1MB", "1MB", "1MB", 0});
  ASSERT_TRUE(allocator.initialize_pool());

  auto too_large_device =
      allocator.allocate_async(2 * 1024 * 1024, MemoryStorageType::kDevice, stream.get());
  ASSERT_FALSE(too_large_device);
  EXPECT_EQ(too_large_device.error().code, ErrorCode::kResourceExhausted);
  EXPECT_NE(
      runtime_error_message(too_large_device.error()).find("Requested memory is not available"),
      std::string::npos);

  auto too_large_host = allocator.allocate(2 * 1024 * 1024, MemoryStorageType::kHost);
  ASSERT_FALSE(too_large_host);
  EXPECT_EQ(too_large_host.error().code, ErrorCode::kResourceExhausted);
  EXPECT_NE(runtime_error_message(too_large_host.error()).find("Requested memory is not available"),
            std::string::npos);

  auto stats = allocator.stats();
  ASSERT_TRUE(stats) << runtime_error_message(stats.error());
  EXPECT_EQ(stats.value().allocation_count, 0);
  EXPECT_EQ(stats.value().host_used_bytes, 0);

  EXPECT_TRUE(allocator.deinitialize_pool());
}

// REQ: MEM-CUDA-MR-004
// REQ: MEM-CUDA-MR-009
TEST(CudaMemoryResourceAllocator, NonCapacityFailuresKeepTheirErrorCategories) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "No CUDA devices available";
  }
  // Key setup: An invalid CUDA ordinal distinguishes driver setup failure from finite pressure.
  CudaMemoryResourceAllocator invalid(
      CudaMemoryResourceAllocator::Config{"1MB", "1MB", "1MB", "1MB", -1});
  auto initialization = invalid.initialize_pool();
  ASSERT_FALSE(initialization);
  EXPECT_EQ(initialization.error().code, ErrorCode::kFailure);
  EXPECT_NE(initialization.error().message.find("Failed to set CUDA device"), std::string::npos);
  static_cast<void>(cudaGetLastError());

  CudaMemoryResourceAllocator allocator(
      CudaMemoryResourceAllocator::Config{"1MB", "1MB", "1MB", "1MB", 0});
  for (const auto storage : {MemoryStorageType::kDevice, MemoryStorageType::kHost}) {
    auto availability = allocator.is_available(1U, storage);
    auto allocation = allocator.allocate(1U, storage);
    ASSERT_FALSE(availability);
    ASSERT_FALSE(allocation);
    EXPECT_EQ(availability.error().code, ErrorCode::kFailure);
    EXPECT_EQ(allocation.error().code, ErrorCode::kFailure);
  }
  ASSERT_TRUE(allocator.initialize_pool());
  for (const auto storage : {MemoryStorageType::kSystem, MemoryStorageType::kCudaManaged}) {
    auto availability = allocator.is_available(1U, storage);
    auto allocation = allocator.allocate(1U, storage);
    ASSERT_FALSE(availability);
    ASSERT_FALSE(allocation);
    // Key assertion: Unsupported storage remains an argument error with no allocation to retire.
    EXPECT_EQ(availability.error().code, ErrorCode::kInvalidArgument);
    EXPECT_EQ(allocation.error().code, ErrorCode::kInvalidArgument);
  }
  auto stats = allocator.stats();
  ASSERT_TRUE(stats);
  EXPECT_EQ(stats->allocation_count, 0U);
  EXPECT_EQ(stats->host_used_bytes, 0U);
  EXPECT_TRUE(allocator.deinitialize_pool());
}

// Verifies the CCCL-backed allocator's pinned-host path allocates CUDA-visible host memory and
// tracks host usage separately from the device memory pool.
TEST(CudaMemoryResourceAllocator, AllocatesPinnedHostMemoryAndTracksUsage) {
  skip_without_cuda_device();

  CudaMemoryResourceAllocator allocator(
      CudaMemoryResourceAllocator::Config{"1MB", "2MB", "1MB", "2MB", 0});
  ASSERT_TRUE(allocator.initialize_pool());

  auto maybe_pointer = allocator.allocate(256, MemoryStorageType::kHost);
  ASSERT_TRUE(maybe_pointer) << runtime_error_message(maybe_pointer.error());
  ASSERT_NE(maybe_pointer.value(), nullptr);

  cudaPointerAttributes attributes{};
  ASSERT_EQ(cudaPointerGetAttributes(&attributes, maybe_pointer.value()), cudaSuccess);
  EXPECT_EQ(attributes.type, cudaMemoryTypeHost);

  maybe_pointer.value()[0] = std::byte{0xA5};
  maybe_pointer.value()[255] = std::byte{0x5A};

  auto maybe_used = allocator.pool_size(MemoryStorageType::kHost);
  ASSERT_TRUE(maybe_used) << runtime_error_message(maybe_used.error());
  EXPECT_EQ(maybe_used.value(), 256);

  auto free_result = allocator.free(maybe_pointer.value());
  ASSERT_TRUE(free_result) << runtime_error_message(free_result.error());

  maybe_used = allocator.pool_size(MemoryStorageType::kHost);
  ASSERT_TRUE(maybe_used) << runtime_error_message(maybe_used.error());
  EXPECT_EQ(maybe_used.value(), 0);

  EXPECT_TRUE(allocator.deinitialize_pool());
}

// Verifies the CCCL-backed allocator exposes a single read-only statistics snapshot for runtime
// health checks without requiring callers to query device and host pool paths separately.
TEST(CudaMemoryResourceAllocator, StatsReportDeviceAndHostPoolUsage) {
  skip_without_cuda_device();

  UniqueCudaStream stream;
  ASSERT_EQ(create_non_blocking_cuda_stream(stream), cudaSuccess);

  CudaMemoryResourceAllocator allocator(
      CudaMemoryResourceAllocator::Config{"1MB", "2MB", "1MB", "2MB", 0});
  auto before_init = allocator.stats();
  ASSERT_TRUE(before_init) << runtime_error_message(before_init.error());
  EXPECT_FALSE(before_init.value().initialized);

  ASSERT_TRUE(allocator.initialize_pool());

  auto initial = allocator.stats();
  ASSERT_TRUE(initial) << runtime_error_message(initial.error());
  EXPECT_TRUE(initial.value().initialized);
  EXPECT_EQ(initial.value().device_pool_configured_max_bytes, 2 * 1024 * 1024);
  EXPECT_EQ(initial.value().host_configured_max_bytes, 2 * 1024 * 1024);
  EXPECT_EQ(initial.value().host_used_bytes, 0);
  EXPECT_EQ(initial.value().host_available_bytes, 2 * 1024 * 1024);
  EXPECT_EQ(initial.value().allocation_count, 0);

  // Key setup: one async device allocation and one synchronous host allocation are outstanding.
  // Key assertion: allocation_count, host_used_bytes, and device_pool_used_bytes all update in
  //   the combined stats snapshot; values return to zero after both are freed.
  auto device_pointer = allocator.allocate_async(512, MemoryStorageType::kDevice, stream.get());
  ASSERT_TRUE(device_pointer) << runtime_error_message(device_pointer.error());
  auto host_pointer = allocator.allocate(256, MemoryStorageType::kHost);
  ASSERT_TRUE(host_pointer) << runtime_error_message(host_pointer.error());

  auto in_use = allocator.stats();
  ASSERT_TRUE(in_use) << runtime_error_message(in_use.error());
  EXPECT_TRUE(in_use.value().initialized);
  EXPECT_GE(in_use.value().device_pool_used_bytes, 512);
  EXPECT_LE(in_use.value().device_pool_used_bytes, in_use.value().device_pool_configured_max_bytes);
  EXPECT_GE(in_use.value().device_pool_reserved_bytes, in_use.value().device_pool_used_bytes);
  EXPECT_EQ(in_use.value().host_used_bytes, 256);
  EXPECT_EQ(in_use.value().host_available_bytes, 2 * 1024 * 1024 - 256);
  EXPECT_EQ(in_use.value().allocation_count, 2);

  auto free_device = allocator.free_async(device_pointer.value(), stream.get());
  ASSERT_TRUE(free_device) << runtime_error_message(free_device.error());
  ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
  auto free_host = allocator.free(host_pointer.value());
  ASSERT_TRUE(free_host) << runtime_error_message(free_host.error());

  auto after_free = allocator.stats();
  ASSERT_TRUE(after_free) << runtime_error_message(after_free.error());
  EXPECT_EQ(after_free.value().host_used_bytes, 0);
  EXPECT_EQ(after_free.value().allocation_count, 0);

  EXPECT_TRUE(allocator.deinitialize_pool());
}

// Verifies lifecycle teardown returns outstanding device and pinned-host allocations before
// clearing bookkeeping. This catches leaks from callers that shut down without explicitly freeing
// every allocation, while still treating that path as a warning-worthy lifecycle cleanup fallback.
TEST(CudaMemoryResourceAllocator, DeinitializeReleasesOutstandingAllocations) {
  skip_without_cuda_device();

  CudaMemoryResourceAllocator allocator(
      CudaMemoryResourceAllocator::Config{"1MB", "2MB", "1MB", "2MB", 0});
  ASSERT_TRUE(allocator.initialize_pool());

  // Key setup: device and host allocations are left outstanding when deinitialize_pool() runs.
  // Key assertion: stats show uninitialized state with zero host_used_bytes and allocation_count
  //   after deinitialize, confirming the fallback cleanup path reclaims both allocation types.
  auto device_pointer = allocator.allocate(512, MemoryStorageType::kDevice);
  ASSERT_TRUE(device_pointer) << runtime_error_message(device_pointer.error());
  auto host_pointer = allocator.allocate(256, MemoryStorageType::kHost);
  ASSERT_TRUE(host_pointer) << runtime_error_message(host_pointer.error());

  auto in_use = allocator.stats();
  ASSERT_TRUE(in_use) << runtime_error_message(in_use.error());
  EXPECT_TRUE(in_use.value().initialized);
  EXPECT_EQ(in_use.value().host_used_bytes, 256);
  EXPECT_EQ(in_use.value().allocation_count, 2);

  auto deinitialized = allocator.deinitialize_pool();
  EXPECT_TRUE(deinitialized) << runtime_error_message(deinitialized.error());

  auto after = allocator.stats();
  ASSERT_TRUE(after) << runtime_error_message(after.error());
  EXPECT_FALSE(after.value().initialized);
  EXPECT_EQ(after.value().host_used_bytes, 0);
  EXPECT_EQ(after.value().allocation_count, 0);
}

// Public preflight must agree with actual acquisition under pressure and after ordered release.
// REQ: MEM-CUDA-MR-004
// REQ: MEM-CUDA-MR-005
// REQ: MEM-CUDA-MR-009
TEST(CudaMemoryResourceAllocator, AvailabilityTracksExhaustionAndReuseForDeviceAndPinnedMemory) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "No CUDA devices available";
  }
  UniqueCudaStream stream;
  ASSERT_EQ(create_non_blocking_cuda_stream(stream), cudaSuccess);
  auto allocator = std::make_shared<CudaMemoryResourceAllocator>(
      CudaMemoryResourceAllocator::Config{"1MB", "1MB", "1MB", "1MB", 0});
  EXPECT_FALSE(allocator->is_available(1U, MemoryStorageType::kDevice));
  ASSERT_TRUE(allocator->initialize_pool());
  // Key setup: Each independent host/device pool has exactly one allocation of capacity.
  constexpr std::size_t kCapacity = 1024U * 1024U;
  ASSERT_TRUE(allocator->is_available(kCapacity));
  for (const auto storage : {MemoryStorageType::kDevice, MemoryStorageType::kHost}) {
    SCOPED_TRACE(static_cast<int>(storage));
    for (std::size_t cycle = 0U; cycle < 3U; ++cycle) {
      SCOPED_TRACE(cycle);
      ASSERT_TRUE(allocator->is_available(kCapacity, storage));
      auto allocation = BufferAllocation::allocate(allocator, kCapacity, storage, stream.get());
      ASSERT_TRUE(allocation) << runtime_error_message(allocation.error());
      if (storage == MemoryStorageType::kDevice) {
        ASSERT_EQ(cudaMemsetAsync(allocation->data(), 0x5C, kCapacity, stream.get()), cudaSuccess);
      } else {
        static_cast<std::byte*>(allocation->data())[0] = std::byte{0x5C};
      }
      ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
      const auto before_rejection = allocator->stats();
      ASSERT_TRUE(before_rejection);
      for (const auto size : {0U, 1U}) {
        SCOPED_TRACE(size);
        auto unavailable = allocator->is_available(size, storage);
        ASSERT_FALSE(unavailable);
        EXPECT_EQ(unavailable.error().code, ErrorCode::kResourceExhausted);
      }
      auto synchronous = allocator->allocate(1U, storage);
      ASSERT_FALSE(synchronous);
      EXPECT_EQ(synchronous.error().code, ErrorCode::kResourceExhausted);
      auto full = BufferAllocation::allocate(allocator, 1U, storage, stream.get());
      ASSERT_FALSE(full);
      EXPECT_EQ(full.error().code, ErrorCode::kResourceExhausted);
      const auto after_rejection = allocator->stats();
      ASSERT_TRUE(after_rejection);
      EXPECT_EQ(after_rejection->allocation_count, before_rejection->allocation_count);
      EXPECT_EQ(after_rejection->host_used_bytes, before_rejection->host_used_bytes);
      EXPECT_EQ(after_rejection->device_pool_used_bytes, before_rejection->device_pool_used_bytes);
      // Key assertion: Exhausting one pool leaves the other usable, and retirement restores it.
      const auto other_storage = storage == MemoryStorageType::kDevice ? MemoryStorageType::kHost
                                                                       : MemoryStorageType::kDevice;
      ASSERT_TRUE(allocator->is_available(kCapacity, other_storage));
      auto independent =
          BufferAllocation::allocate(allocator, kCapacity, other_storage, stream.get());
      ASSERT_TRUE(independent) << runtime_error_message(independent.error());
      EXPECT_NE(independent->data(), allocation->data());
      ASSERT_TRUE(independent->release());
      ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
      EXPECT_FALSE(allocator->is_available(1U, storage));
      unsigned char value{};
      ASSERT_EQ(cudaMemcpy(&value, allocation->data(), 1U, cudaMemcpyDefault), cudaSuccess);
      EXPECT_EQ(value, 0x5CU);
      ASSERT_TRUE(allocation->release());
      ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
      EXPECT_TRUE(allocator->is_available(kCapacity, storage));
    }
  }
  ASSERT_TRUE(allocator->deinitialize_pool());
  EXPECT_FALSE(allocator->is_available(1U, MemoryStorageType::kHost));
}

}  // namespace holoscan
