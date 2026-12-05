/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <utility>

#include "common/allocation_counter.hpp"
#include "input_byte_span.hpp"

namespace holoscan::ops {
namespace {

TEST(TensorPreprocessorInputSpan, ReadsContiguousAndPaddedMetadataWithoutAllocating) {
  // Key setup: import both layouts before entering the count scope. The padded Tensor has
  // 12 logical bytes and addresses 22 bytes.
  std::array<std::int64_t, 2> shape{6, 2};
  std::array<std::int64_t, 2> strides{4, 1};
  std::array<std::uint8_t, 22> backing{};
  for (const bool padded : {false, true}) {
    SCOPED_TRACE(padded);
    DLManagedTensor managed{.dl_tensor = {.data = backing.data(),
                                          .device = {kDLCPU, 0},
                                          .ndim = 2,
                                          .dtype = {kDLUInt, 8, 1},
                                          .shape = shape.data(),
                                          .strides = padded ? strides.data() : nullptr},
                            .deleter = [](DLManagedTensor*) {}};
    const auto tensor = make_tensor_from_dlpack(&managed);
    ASSERT_TRUE(tensor);
    const auto [bytes, count] = [&] {
      const test::ScopedAllocationCounter allocations;
      const auto span = detail::addressable_span_bytes(*tensor);
      return std::pair{span, allocations.count()};
    }();

    // Key assertions: account for padding without materializing shape or stride vectors.
    ASSERT_TRUE(bytes);
    EXPECT_EQ(*bytes, padded ? 22U : 12U);
    EXPECT_EQ(count, 0U);
  }
}

}  // namespace
}  // namespace holoscan::ops
