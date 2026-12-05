// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "holoviz_op/lut_input.hpp"

namespace holoscan::visualization {
namespace {

constexpr DLDataType kUint8{kDLUInt, 8, 1};
constexpr DLDataType kFloat32{kDLFloat, 32, 1};

/// A tensor that borrows \p data. The import keeps a pointer to the DLManagedTensor until the
/// tensor is released, so both live here and the object is neither copied nor moved. Admission
/// only inspects the tensor's metadata and data pointer, so a host buffer can stand in for
/// device memory.
class ImportedTensor {
 public:
  ImportedTensor(void* data, DLDevice device, DLDataType dtype, std::vector<int64_t> shape,
                 std::vector<int64_t> strides)
      : shape_(std::move(shape)), strides_(std::move(strides)) {
    managed_.dl_tensor = {data,
                          device,
                          static_cast<int32_t>(shape_.size()),
                          dtype,
                          shape_.data(),
                          strides_.empty() ? nullptr : strides_.data(),
                          0};
    auto tensor = make_tensor_from_dlpack(&managed_);
    EXPECT_TRUE(tensor) << tensor.error().message;
    if (tensor) {
      tensor_.emplace(std::move(*tensor));
    }
  }
  ImportedTensor(const ImportedTensor&) = delete;
  ImportedTensor& operator=(const ImportedTensor&) = delete;

  [[nodiscard]] const holoscan::Tensor& get() const { return tensor_.value(); }

 private:
  std::vector<int64_t> shape_;
  std::vector<int64_t> strides_;
  DLManagedTensor managed_{};
  std::optional<holoscan::Tensor> tensor_;  // released before managed_
};

class LutMaskTest : public testing::Test {
 protected:
  holoscan::expected<backends::LutFrameData, LutRejection> admit(std::vector<int64_t> shape,
                                                                 std::vector<int64_t> strides = {},
                                                                 DLDataType dtype = kUint8,
                                                                 DLDevice device = {kDLCUDA, 0},
                                                                 void* data = nullptr) {
    const ImportedTensor tensor{data != nullptr ? data : bytes_.data(),
                                device,
                                dtype,
                                std::move(shape),
                                std::move(strides)};
    return lut_mask_frame(tensor.get(), desc_);
  }

  std::array<std::uint8_t, 4096> bytes_{};
  LUTLayerDesc desc_{.lut_size = 4, .max_width = 16, .max_height = 8};
};

TEST_F(LutMaskTest, AcceptsPackedTwoAndThreeDimensionalMasks) {
  const auto plain = admit({8, 16});
  ASSERT_TRUE(plain) << plain.error().detail;
  EXPECT_EQ(plain->width, 16U);
  EXPECT_EQ(plain->height, 8U);
  EXPECT_EQ(plain->mask.row_pitch_bytes, 16U);
  EXPECT_EQ(plain->index_type, backends::LutIndexType::kUint8);

  const auto channel = admit({8, 16, 1}, {}, {kDLInt, 16, 1}, {kDLCUDAManaged, 0});
  ASSERT_TRUE(channel) << channel.error().detail;
  EXPECT_EQ(channel->mask.row_pitch_bytes, 32U);
  EXPECT_EQ(channel->index_type, backends::LutIndexType::kInt16);
}

TEST_F(LutMaskTest, AcceptsPaddedRows) {
  const auto padded = admit({4, 10}, {16, 1}, kFloat32);
  ASSERT_TRUE(padded) << padded.error().detail;
  EXPECT_EQ(padded->width, 10U);
  EXPECT_EQ(padded->mask.row_pitch_bytes, 64U);  // 16 elements of 4 bytes
  EXPECT_EQ(padded->index_type, backends::LutIndexType::kFloat32);
}

// A stride on an extent-1 axis never reaches an address, as for image inputs.
TEST_F(LutMaskTest, IgnoresStridesOnSingletonDimensions) {
  const auto column = admit({8, 1}, {3, 7});
  ASSERT_TRUE(column) << column.error().detail;
  EXPECT_EQ(column->mask.row_pitch_bytes, 3U);

  const auto row = admit({1, 16}, {0, 1});
  ASSERT_TRUE(row) << row.error().detail;
  EXPECT_EQ(row->mask.row_pitch_bytes, 16U);

  EXPECT_TRUE(admit({8, 16, 1}, {16, 1, 5}));
}

TEST_F(LutMaskTest, RejectsEachUnsupportedProperty) {
  const auto expect_reason = [](const auto& result, LutRejectReason reason) {
    ASSERT_FALSE(result);
    EXPECT_EQ(result.error().reason, reason) << result.error().detail;
    EXPECT_FALSE(result.error().detail.empty());
  };
  expect_reason(admit({8, 16}, {}, kUint8, {kDLCPU, 0}), LutRejectReason::kResidency);
  expect_reason(admit({8, 16}, {}, {kDLFloat, 16, 1}), LutRejectReason::kElementType);
  expect_reason(admit({8, 16}, {}, {kDLInt, 64, 1}), LutRejectReason::kElementType);
  expect_reason(admit({8, 16}, {}, {kDLUInt, 8, 2}), LutRejectReason::kElementType);
  expect_reason(admit({16}), LutRejectReason::kShape);
  expect_reason(admit({8, 16, 2}), LutRejectReason::kShape);
  expect_reason(admit({9, 16}), LutRejectReason::kExtent);
  expect_reason(admit({8, 17}), LutRejectReason::kExtent);
  expect_reason(admit({0, 16}), LutRejectReason::kExtent);
  expect_reason(admit({8, 16}, {32, 2}), LutRejectReason::kLayout);
  expect_reason(admit({8, 16}, {8, 1}), LutRejectReason::kLayout);
}

/// A host float32 color table of \p shape over \p values, with optional element strides.
holoscan::expected<std::span<const float>, LutRejection> admit_table(
    std::vector<float>& values, std::vector<int64_t> shape, std::size_t capacity,
    std::vector<int64_t> strides = {}) {
  const ImportedTensor tensor{
      values.data(), {kDLCPU, 0}, kFloat32, std::move(shape), std::move(strides)};
  return lut_color_table(tensor.get(), capacity);
}

TEST(LutColorTable, AcceptsOneToCapacityPackedRows) {
  std::vector<float> values(4U * 4U, 0.5F);
  const auto one = admit_table(values, {1, 4}, 4);
  ASSERT_TRUE(one) << one.error().detail;
  EXPECT_EQ(one->size(), 4U);
  const auto full = admit_table(values, {4, 4}, 4);
  ASSERT_TRUE(full) << full.error().detail;
  EXPECT_EQ(full->size(), 16U);
  EXPECT_EQ(full->data(), values.data());
}

TEST(LutColorTable, RejectsBadShapesCountsLayoutsAndComponents) {
  const auto expect_reason = [](const auto& result, LutRejectReason reason) {
    ASSERT_FALSE(result);
    EXPECT_EQ(result.error().reason, reason) << result.error().detail;
  };
  std::vector<float> values(8U * 4U, 0.5F);
  expect_reason(admit_table(values, {4, 3}, 8), LutRejectReason::kShape);
  expect_reason(admit_table(values, {16}, 8), LutRejectReason::kShape);
  expect_reason(admit_table(values, {0, 4}, 8), LutRejectReason::kExtent);
  expect_reason(admit_table(values, {5, 4}, 4), LutRejectReason::kExtent);
  // Padded rows: 8 floats per row, 4 of them used.
  expect_reason(admit_table(values, {4, 4}, 8, {8, 1}), LutRejectReason::kLayout);
  // Column-major rows.
  expect_reason(admit_table(values, {4, 4}, 8, {1, 4}), LutRejectReason::kLayout);

  for (const float bad : {-0.01F,
                          1.01F,
                          std::numeric_limits<float>::quiet_NaN(),
                          std::numeric_limits<float>::infinity()}) {
    std::vector<float> table(2U * 4U, 0.5F);
    table[6] = bad;
    expect_reason(admit_table(table, {2, 4}, 4), LutRejectReason::kRange);
  }
}

constexpr ClockId kClock{1};
constexpr ClockId kOtherClock{2};

LutCaptureStamp at(std::int64_t ns, ClockId clock = kClock) {
  return {clock, ns};
}

/// Pending tables in arrival order, identified by their stamps, and the stamp in use.
struct Pairing {
  std::deque<LutCaptureStamp> pending;
  std::optional<LutCaptureStamp> applied;

  /// Draw a mask captured at \p mask and return the stamp of the table it applies, if any.
  std::optional<LutCaptureStamp> draw(LutCaptureStamp mask) {
    return take_color_table(
        pending, mask, applied, [](const LutCaptureStamp& s) -> const LutCaptureStamp& {
          return s;
        });
  }
};

std::vector<std::int64_t> times(const std::deque<LutCaptureStamp>& pending) {
  std::vector<std::int64_t> out;
  for (const LutCaptureStamp& s : pending) {
    out.push_back(s.timestamp_ns);
  }
  return out;
}

std::optional<std::int64_t> time_of(const std::optional<LutCaptureStamp>& s) {
  return s ? std::optional<std::int64_t>{s->timestamp_ns} : std::nullopt;
}

// A mask applies the newest table captured no later than it and retires the older ones; tables
// captured after it wait for their own mask.
TEST(LutColorTablePairing, AppliesTheNewestTableNoLaterThanTheMask) {
  Pairing p{.pending = {at(10), at(20), at(30)}};
  EXPECT_EQ(time_of(p.draw(at(5))), std::nullopt);  // every table is newer
  EXPECT_EQ(times(p.pending), (std::vector<std::int64_t>{10, 20, 30}));
  EXPECT_EQ(time_of(p.draw(at(25))), 20);  // table 30 waits
  EXPECT_EQ(times(p.pending), (std::vector<std::int64_t>{30}));
  EXPECT_EQ(time_of(p.draw(at(99))), 30);
  EXPECT_TRUE(p.pending.empty());
  EXPECT_EQ(time_of(p.draw(at(100))), std::nullopt);
}

// A table that arrives before its mask is not applied to the previous mask, and the mask that
// arrives with it later takes it: the pairing does not depend on delivery order.
TEST(LutColorTablePairing, ATableArrivingBeforeItsMaskWaitsForIt) {
  Pairing p{.pending = {at(16)}};
  EXPECT_EQ(time_of(p.draw(at(8))), std::nullopt);  // previous mask, reused
  EXPECT_EQ(time_of(p.draw(at(16))), 16);
}

// Comparable captures are ordered by capture time, not arrival: a future table that arrived first
// stays pending, and the newest applicable capture wins over a later, older arrival.
TEST(LutColorTablePairing, OrdersReorderedTablesByCaptureTime) {
  Pairing reordered{.pending = {at(30), at(10)}};
  EXPECT_EQ(time_of(reordered.draw(at(10))), 10);
  EXPECT_EQ(times(reordered.pending), (std::vector<std::int64_t>{30}));
  EXPECT_EQ(time_of(reordered.draw(at(30))), 30);

  Pairing newest{.pending = {at(20), at(10)}};
  EXPECT_EQ(time_of(newest.draw(at(25))), 20);
  EXPECT_TRUE(newest.pending.empty());  // table 10 is retired with it
}

// A table captured before the one in use is retired without being applied, so a late delivery
// does not roll the colors back.
TEST(LutColorTablePairing, ALateOlderTableDoesNotReplaceTheTableInUse) {
  Pairing p{.pending = {at(20)}};
  EXPECT_EQ(time_of(p.draw(at(20))), 20);
  p.pending.push_back(at(10));
  EXPECT_EQ(time_of(p.draw(at(30))), std::nullopt);
  EXPECT_TRUE(p.pending.empty());
  EXPECT_EQ(time_of(p.applied), 20);
}

// Samples that cannot be ordered by capture time fall back to arrival order.
TEST(LutColorTablePairing, UnorderedStampsApplyInArrivalOrder) {
  const LutCaptureStamp none{};
  Pairing unstamped{.pending = {none, none}};
  EXPECT_TRUE(unstamped.draw(at(5)).has_value());
  EXPECT_TRUE(unstamped.pending.empty());

  Pairing unstamped_mask{.pending = {at(10)}};
  EXPECT_EQ(time_of(unstamped_mask.draw(none)), 10);

  Pairing other_clock{.pending = {at(10, kOtherClock)}};
  EXPECT_EQ(time_of(other_clock.draw(at(5))), 10);

  // An unordered table after a newer ordered one still applies: arrival order decides, and the
  // future ordered table stays pending.
  Pairing mixed{.pending = {at(50), none}};
  const auto taken = mixed.draw(at(5));
  ASSERT_TRUE(taken.has_value());
  EXPECT_FALSE(taken->clock.valid());
  EXPECT_EQ(times(mixed.pending), (std::vector<std::int64_t>{50}));
}

}  // namespace
}  // namespace holoscan::visualization
