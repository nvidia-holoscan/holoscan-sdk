/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "allocator_test_support.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include <cuda_runtime_api.h>
#include <nanobind/stl/string.h>

#include <holoscan/core/error_helpers.hpp>
#include <holoscan/core/errors.hpp>
#include <holoscan/memory/block_memory_pool.hpp>
#include <holoscan/memory/cuda_memory_resource_allocator.hpp>
#include <holoscan/memory/memory_buffer.hpp>

namespace holoscan::python_test_support {
namespace {

// Forward actual allocator failures through the SDK's existing Python exception translator.
// Used by test_allocator_capacity_errors_preserve_accounting_and_recover and
// test_allocator_noncapacity_errors_keep_their_categories.
class AllocatorErrorProbe {
 public:
  explicit AllocatorErrorProbe(const std::string& storage) {
    if (storage == "system") {
      storage_ = MemoryStorageType::kSystem;
      capacity_ = 64U;
      BlockMemoryPool::Config config{.storage_type = storage_,
                                     .block_size = capacity_,
                                     .num_blocks = 1U,
                                     .enable_stats = true};
      block_ = std::make_shared<BlockMemoryPool>(config);
      allocator_ = block_;
    } else if (storage == "device" || storage == "host") {
      storage_ = storage == "device" ? MemoryStorageType::kDevice : MemoryStorageType::kHost;
      capacity_ = 1024U * 1024U;
      cuda_ = std::make_shared<CudaMemoryResourceAllocator>(
          CudaMemoryResourceAllocator::Config{"1MB", "1MB", "1MB", "1MB", 0});
      allocator_ = cuda_;
    } else {
      throw std::invalid_argument{"unknown allocator probe storage"};
    }
  }

  void initialize() { check(block_ ? block_->initialize_pool() : cuda_->initialize_pool()); }

  void check_available(bool wrong_storage) {
    check(allocator_->is_available(capacity_, requested_storage(wrong_storage)));
  }

  void acquire(bool wrong_storage) {
    auto result =
        BufferAllocation::allocate(allocator_, capacity_, requested_storage(wrong_storage));
    if (!result) {
      throw RuntimeError{std::move(result).error()};
    }
    allocation_.emplace(std::move(*result));
    synchronize();
  }

  void release() {
    if (allocation_) {
      check(allocation_->release());
      allocation_.reset();
      synchronize();
    }
  }

  void deinitialize() {
    release();
    check(block_ ? block_->deinitialize_pool() : cuda_->deinitialize_pool());
  }

  std::uint64_t allocation_count() {
    if (block_) {
      return block_->stats().used;
    }
    auto result = cuda_->stats();
    if (!result) {
      throw RuntimeError{std::move(result).error()};
    }
    return result->allocation_count;
  }

 private:
  static void check(expected<void, Error> result) {
    if (!result) {
      throw RuntimeError{std::move(result).error()};
    }
  }

  MemoryStorageType requested_storage(bool wrong) const {
    return wrong ? (block_ ? MemoryStorageType::kDevice : MemoryStorageType::kSystem) : storage_;
  }

  void synchronize() {
    if (cuda_) {
      check(error_detail::make_cuda_error(cudaDeviceSynchronize(), "allocator probe synchronize"));
    }
  }

  std::shared_ptr<BlockMemoryPool> block_;
  std::shared_ptr<CudaMemoryResourceAllocator> cuda_;
  std::shared_ptr<Allocator> allocator_;
  std::uint64_t capacity_{};
  MemoryStorageType storage_{};
  std::optional<BufferAllocation> allocation_;
};

}  // namespace

void register_allocator_test_support(nanobind::module_& module) {
  nanobind::class_<AllocatorErrorProbe>(module, "_AllocatorErrorProbe")
      .def(nanobind::init<const std::string&>())
      .def("initialize", &AllocatorErrorProbe::initialize)
      .def("check_available",
           &AllocatorErrorProbe::check_available,
           nanobind::arg("wrong_storage") = false)
      .def("acquire", &AllocatorErrorProbe::acquire, nanobind::arg("wrong_storage") = false)
      .def("release", &AllocatorErrorProbe::release)
      .def("deinitialize", &AllocatorErrorProbe::deinitialize)
      .def_prop_ro("allocation_count", &AllocatorErrorProbe::allocation_count);
  module.def("_allocator_has_cuda_device", [] {
    int count{};
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
  });
}

}  // namespace holoscan::python_test_support
