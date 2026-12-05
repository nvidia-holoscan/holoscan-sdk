/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include <holoscan/utils/holoinfer_utils.hpp>

#include "common/cuda_test_utils.hpp"

#if defined(__linux__)
#include "common/allocation_counter.hpp"
#endif

namespace holoscan::inference {
namespace {

// Selects the host and device destinations for ResizesAndRejectsDtypeChanges.
class InferenceInputIngestion : public ::testing::TestWithParam<bool> {};

TEST_P(InferenceInputIngestion, ResizesAndRejectsDtypeChanges) {
  if (!test::has_cuda_device()) {
    GTEST_SKIP() << "Inference input ingestion requires CUDA for copies";
  }
  test::UniqueCudaStream stream;
  ASSERT_EQ(test::create_non_blocking_cuda_stream(stream), cudaSuccess);
  const bool on_cuda = GetParam();
  Input<Tensor> port{"input"};
  const std::map<std::string, Input<Tensor>*> ports{{"input", &port}};
  DataMap buffers;
  std::map<std::string, std::vector<int>> dims;
#if defined(__linux__)
  std::size_t allocation_count = 0U;
#endif

  // Feed one selected Tensor through the same input accessor used by InferenceOp.
  constexpr detail::RuntimeInputBindingOps kBindingOps{
      .scalar = [](const void* sample,
                   std::uint64_t,
                   bool) noexcept -> expected<detail::RuntimeScalarReadBinding, Error> {
        return detail::RuntimeScalarReadBinding{.sample = sample};
      }};
  const auto ingest = [&](void* data, int64_t size, DLDataType dtype) -> expected<void, Error> {
    DLManagedTensor managed{.dl_tensor = {.data = data,
                                          .device = {kDLCPU, 0},
                                          .ndim = 1,
                                          .dtype = dtype,
                                          .shape = &size},
                            .deleter = [](DLManagedTensor*) {}};
    auto tensor = make_tensor_from_dlpack(&managed);
    if (!tensor) {
      return make_unexpected(std::move(tensor).error());
    }
    Sample<Tensor> sample{std::move(*tensor), {}};
    detail::RuntimeInputBinding binding{.state = &sample, .ops = &kBindingOps, .generation = 1U};
    detail::RuntimePortBindingAccess::bind_input(port, &binding);
#if defined(__linux__)
    const test::ScopedAllocationCounter allocations;
#endif
    auto result = utils::get_data_per_model(ports, buffers, dims, on_cuda, "test", stream.get());
#if defined(__linux__)
    allocation_count = allocations.count();
#endif
    detail::RuntimePortBindingAccess::unbind_input(port, &binding);
    return result;
  };

  // Key setup: grow the same float32 input slot and then offer an int32 Tensor whose bytes fit.
  constexpr DLDataType kFloat32{kDLFloat, 32, 1};
  std::array<float, 2> first{1.F, 2.F};
  std::array<float, 4> grown{3.F, 4.F, 5.F, 6.F};
  std::array<std::int32_t, 3> different_dtype{7, 8, 9};
  ASSERT_TRUE(ingest(first.data(), first.size(), kFloat32));
  ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
  const auto* original_buffer = buffers.at("input").get();
  ASSERT_TRUE(ingest(grown.data(), grown.size(), kFloat32));
  ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);
  ASSERT_EQ(buffers.at("input").get(), original_buffer);

  // The next tick reuses both the destination buffer and the accepted dimensions.
  ASSERT_TRUE(ingest(grown.data(), grown.size(), kFloat32));
#if defined(__linux__)
  EXPECT_EQ(allocation_count, 0U);
#endif
  ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

  // Key assertions: rejection preserves the allocated size, accepted dimensions, and copied data.
  const auto rejected = ingest(different_dtype.data(), different_dtype.size(), {kDLInt, 32, 1});
  ASSERT_FALSE(rejected);
  EXPECT_EQ(rejected.error().code, ErrorCode::kInvalidArgument);
  EXPECT_EQ(dims.at("input"), (std::vector<int>{4}));
  const auto& data = *buffers.at("input");
  Buffer& destination = on_cuda ? *data.device_buffer_ : *data.host_buffer_;
  ASSERT_EQ(destination.size(), grown.size());
  ASSERT_EQ(destination.get_bytes(), sizeof(grown));
  std::array<float, 4> actual{};
  if (on_cuda) {
    ASSERT_EQ(cudaMemcpy(actual.data(), destination.data(), sizeof(actual), cudaMemcpyDeviceToHost),
              cudaSuccess);
  } else {
    std::memcpy(actual.data(), destination.data(), sizeof(actual));
  }
  EXPECT_EQ(actual, grown);
}

INSTANTIATE_TEST_SUITE_P(Placement, InferenceInputIngestion, ::testing::Bool(),
                         [](const ::testing::TestParamInfo<bool>& info) {
                           return info.param ? "Device" : "Host";
                         });

}  // namespace
}  // namespace holoscan::inference
