/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Host-only checks of the element-count arithmetic that sizes inference buffers. These run
// without a GPU. They cover the overflow paths that a large or hostile shape could reach.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include <holoinfer/holoinfer_buffer.hpp>

namespace {

constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();

}  // namespace

TEST(BufferSizing, ElementCountOfValidShape) {
  std::size_t count = 0U;
  ASSERT_TRUE(
      holoscan::inference::checked_element_count(std::array<int64_t, 3>{2, 3, 4}, 4U, count));
  EXPECT_EQ(count, 24U);
}

TEST(BufferSizing, ScalarAndZeroExtentShapes) {
  std::size_t count = 99U;
  ASSERT_TRUE(holoscan::inference::checked_element_count({}, 4U, count));
  EXPECT_EQ(count, 1U);

  ASSERT_TRUE(
      holoscan::inference::checked_element_count(std::array<int64_t, 3>{5, 0, 7}, 4U, count));
  EXPECT_EQ(count, 0U);
}

TEST(BufferSizing, ZeroExtentShortCircuitsOverflowButNotValidation) {
  const int64_t huge = std::numeric_limits<int64_t>::max();
  std::size_t count = 99U;
  // A zero extent makes the shape empty, so large extents before it cannot overflow the count.
  ASSERT_TRUE(
      holoscan::inference::checked_element_count(std::array<int64_t, 3>{huge, 3, 0}, 4U, count));
  EXPECT_EQ(count, 0U);

  // A negative extent is still rejected wherever the zero extent sits.
  count = 42U;
  EXPECT_FALSE(
      holoscan::inference::checked_element_count(std::array<int64_t, 2>{0, -1}, 4U, count));
  EXPECT_FALSE(
      holoscan::inference::checked_element_count(std::array<int64_t, 2>{-1, 0}, 4U, count));
  EXPECT_EQ(count, 42U);
}

TEST(BufferSizing, NegativeExtentIsRejected) {
  std::size_t count = 42U;
  EXPECT_FALSE(
      holoscan::inference::checked_element_count(std::array<int64_t, 2>{2, -1}, 4U, count));
  EXPECT_EQ(count, 42U) << "count must be left unchanged on rejection";
}

TEST(BufferSizing, ElementCountOverflowIsRejected) {
  std::size_t count = 0U;
  // 2^32 * 2^32 = 2^64 exceeds size_t on 64-bit and 32-bit platforms alike.
  const int64_t half_range = int64_t{1} << 32;
  EXPECT_FALSE(
      holoscan::inference::checked_element_count(std::array{half_range, half_range}, 1U, count));
}

TEST(BufferSizing, ByteSizeOverflowIsRejected) {
  std::size_t count = 0U;
  // The element count fits, but count * element_bytes does not: kMax / 4 + 1 elements of 4 bytes.
  const auto elements = static_cast<int64_t>(kMax / 4U + 1U);
  EXPECT_FALSE(holoscan::inference::checked_element_count(std::array{elements}, 4U, count));
}

TEST(BufferSizing, LargeButRepresentableShapeIsAccepted) {
  // Fits size_t on this platform in both element count and byte size.
  std::size_t count = 0U;
  ASSERT_TRUE(holoscan::inference::checked_element_count(
      std::array<int64_t, 2>{1 << 20, 1 << 10}, 1U, count));
  EXPECT_EQ(count, static_cast<std::size_t>(1) << 30);
}

TEST(BufferSizing, AllocateBuffersRejectsOverflowBeforeAllocating) {
  holoscan::inference::DataMap buffers;
  const int64_t half_range = int64_t{1} << 32;
  std::vector<int64_t> dims{half_range, half_range};
  const auto status = holoscan::inference::allocate_buffers(
      buffers, dims, holoscan::inference::holoinfer_datatype::h_Float32, "overflow", false, 0);
  EXPECT_NE(status.get_code(), holoscan::inference::holoinfer_code::H_SUCCESS);
  EXPECT_EQ(buffers.count("overflow"), 0U);
}
