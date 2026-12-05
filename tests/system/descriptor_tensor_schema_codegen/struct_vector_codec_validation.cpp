/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include <flatbuffers/flatbuffer_builder.h>

#include "struct_vector_traits.hpp"

namespace {

// The codec is reached directly rather than through RuntimePortTypeOps so a failure points at the
// generated encode or decode rather than at transport setup around it.
using Codec = app3p::holoscan_generated_StructVectorFrame_package::detail::GeneratedDescriptorCodec;

// Encode `value` and decode it back into `decoded`, reusing whatever `decoded` already holds so the
// decode path is exercised against both fresh and populated targets.
::testing::AssertionResult round_trip(const app3p::StructVectorFrameT& value,
                                      app3p::StructVectorFrameT& decoded) {
  const Codec codec;
  flatbuffers::FlatBufferBuilder builder;
  // The schema's Tensor field is encoded from caller-supplied slots, which stay empty here because
  // this test covers the struct-vector members rather than tensor projection.
  const flatbuffers::Offset<holoscan::schema::Tensor> tensor_slots[1]{};
  const auto offset = codec.encode_root(
      builder, value, std::span<const flatbuffers::Offset<holoscan::schema::Tensor>>{tensor_slots});
  if (!offset) {
    return ::testing::AssertionFailure() << "encode_root failed: " << offset.error().message;
  }
  builder.Finish(*offset);
  const auto* root = flatbuffers::GetRoot<app3p::StructVectorFrame>(builder.GetBufferPointer());
  if (auto assigned = codec.assign_root(decoded, *root); !assigned) {
    return ::testing::AssertionFailure() << "assign_root failed: " << assigned.error().message;
  }
  return ::testing::AssertionSuccess();
}

void expect_same_layout(const app3p::PlaneLayout& actual, const app3p::PlaneLayout& expected) {
  EXPECT_EQ(actual.offset(), expected.offset());
  EXPECT_EQ(actual.stride(), expected.stride());
}

// REQ: SCHEMA-025
// REQ: SCHEMA-026
TEST(StructVectorCodec, AbsentVectorsStayEmptyAtBothDepths) {
  // Key setup: absent struct vectors at both depths, which must stay empty rather than
  // materializing elements the wire never carried.
  const app3p::StructVectorFrameT value;
  app3p::StructVectorFrameT decoded;
  ASSERT_TRUE(round_trip(value, decoded));
  EXPECT_TRUE(decoded.layouts.empty());
  EXPECT_EQ(decoded.group, nullptr);
}

// REQ: SCHEMA-025
// REQ: SCHEMA-026
TEST(StructVectorCodec, RootVectorKeepsEveryElementInOrderBesideAnEmptyNestedOne) {
  // Key setup: an N-element struct vector at the root beside an empty one in a nested table.
  app3p::StructVectorFrameT value;
  value.layouts.emplace_back(11U, 22U);
  value.layouts.emplace_back(33U, 44U);
  value.group = std::make_shared<app3p::PlaneGroupT>();
  value.group->label = "empty";
  app3p::StructVectorFrameT decoded;
  ASSERT_TRUE(round_trip(value, decoded));

  // Key assertion: every element survives in order, and an empty nested vector stays empty.
  ASSERT_EQ(decoded.layouts.size(), 2U);
  expect_same_layout(decoded.layouts[0], value.layouts[0]);
  expect_same_layout(decoded.layouts[1], value.layouts[1]);
  ASSERT_NE(decoded.group, nullptr);
  EXPECT_EQ(decoded.group->label, "empty");
  EXPECT_TRUE(decoded.group->layouts.empty());
}

// REQ: SCHEMA-025
// REQ: SCHEMA-026
TEST(StructVectorCodec, NestedVectorDecodesWhenOnlyTheNestedTableCarriesOne) {
  // Key setup: a struct vector reached only through a nested table.
  app3p::StructVectorFrameT value;
  value.group = std::make_shared<app3p::PlaneGroupT>();
  value.group->label = "nested";
  value.group->layouts.emplace_back(55U, 66U);
  app3p::StructVectorFrameT decoded;
  ASSERT_TRUE(round_trip(value, decoded));

  // Key assertion: the nested walk decodes elements the root vector never carried.
  ASSERT_NE(decoded.group, nullptr);
  ASSERT_EQ(decoded.group->layouts.size(), 1U);
  expect_same_layout(decoded.group->layouts[0], value.group->layouts[0]);
  EXPECT_TRUE(decoded.layouts.empty());
}

// REQ: SCHEMA-025
// REQ: SCHEMA-026
TEST(StructVectorCodec, DecodingAnAbsentVectorClearsReusedStorage) {
  // Key setup: decoding an absent vector into a target that already holds elements, which is the
  // reuse path generated receive storage takes.
  app3p::StructVectorFrameT seeded;
  seeded.layouts.emplace_back(77U, 88U);
  app3p::StructVectorFrameT reused;
  ASSERT_TRUE(round_trip(seeded, reused));
  ASSERT_EQ(reused.layouts.size(), 1U);

  const app3p::StructVectorFrameT empty;
  ASSERT_TRUE(round_trip(empty, reused));
  // Key assertion: no stale element survives a decode that carried none.
  EXPECT_TRUE(reused.layouts.empty());
}

// REQ: SCHEMA-025
// REQ: SCHEMA-026
TEST(StructVectorCodec, DecodingAnAbsentNestedVectorClearsReusedStorage) {
  // Key setup: the nested table stays on the wire but omits its vector, decoded into a target whose
  // nested vector already holds elements.
  app3p::StructVectorFrameT seeded;
  seeded.group = std::make_shared<app3p::PlaneGroupT>();
  seeded.group->label = "seeded";
  seeded.group->layouts.emplace_back(12U, 34U);
  seeded.group->layouts.emplace_back(56U, 78U);
  app3p::StructVectorFrameT reused;
  ASSERT_TRUE(round_trip(seeded, reused));
  ASSERT_NE(reused.group, nullptr);
  ASSERT_EQ(reused.group->layouts.size(), 2U);

  app3p::StructVectorFrameT group_only;
  group_only.group = std::make_shared<app3p::PlaneGroupT>();
  group_only.group->label = "group-only";
  ASSERT_TRUE(round_trip(group_only, reused));
  // Key assertion: the nested table decodes, and no stale element survives in its vector.
  ASSERT_NE(reused.group, nullptr);
  EXPECT_EQ(reused.group->label, "group-only");
  EXPECT_TRUE(reused.group->layouts.empty());
}

// REQ: SCHEMA-025
// REQ: SCHEMA-026
TEST(StructVectorCodec, LongVectorKeepsEveryElementAcrossTheInlineBlock) {
  // Key setup: a vector long enough that its inline block, not any single element, dominates the
  // encoded size, which is where an element-stride mistake would show up.
  constexpr std::uint32_t kElements = 16U;
  app3p::StructVectorFrameT value;
  for (std::uint32_t index = 0U; index < kElements; ++index) {
    value.layouts.emplace_back(static_cast<std::uint64_t>(index) * 100U, index);
  }
  app3p::StructVectorFrameT decoded;
  ASSERT_TRUE(round_trip(value, decoded));

  // Key assertion: no element is dropped, duplicated, or shifted across the block.
  ASSERT_EQ(decoded.layouts.size(), kElements);
  for (std::uint32_t index = 0U; index < kElements; ++index) {
    SCOPED_TRACE(index);
    expect_same_layout(decoded.layouts[index], value.layouts[index]);
  }
}

}  // namespace
