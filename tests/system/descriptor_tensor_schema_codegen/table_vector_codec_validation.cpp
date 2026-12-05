/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <flatbuffers/flatbuffer_builder.h>

#include "table_vector_traits.hpp"

namespace {

// The codec is reached directly rather than through RuntimePortTypeOps so a failure points at the
// generated encode or decode rather than at transport setup around it.
using Codec = app3p::holoscan_generated_TableVectorFrame_package::detail::GeneratedDescriptorCodec;

// Encode `value` into `builder`. A null element has to come back as a checked error rather than
// terminating the process.
auto encode(const app3p::TableVectorFrameT& value, flatbuffers::FlatBufferBuilder& builder) {
  const Codec codec;
  // The schema's Tensor field is encoded from caller-supplied slots, which stay empty here because
  // this test covers the table-vector members rather than tensor projection.
  const flatbuffers::Offset<holoscan::schema::Tensor> tensor_slots[1]{};
  return codec.encode_root(
      builder, value, std::span<const flatbuffers::Offset<holoscan::schema::Tensor>>{tensor_slots});
}

// Encode `value` and decode it back into `decoded`, reusing whatever `decoded` already holds so the
// decode path is exercised against both fresh and populated targets.
::testing::AssertionResult round_trip(const app3p::TableVectorFrameT& value,
                                      app3p::TableVectorFrameT& decoded) {
  flatbuffers::FlatBufferBuilder builder;
  const auto offset = encode(value, builder);
  if (!offset) {
    return ::testing::AssertionFailure() << "encode_root failed: " << offset.error().message;
  }
  builder.Finish(*offset);
  const Codec codec;
  const auto* root = flatbuffers::GetRoot<app3p::TableVectorFrame>(builder.GetBufferPointer());
  if (auto assigned = codec.assign_root(decoded, *root); !assigned) {
    return ::testing::AssertionFailure() << "assign_root failed: " << assigned.error().message;
  }
  return ::testing::AssertionSuccess();
}

// Encode `value` and require the checked null-element error naming `field_path`. The leading ':'
// separates the field path from the schema's root logical path, so `branches.leaves` does not also
// match `trunk.branches.leaves`.
::testing::AssertionResult rejects_null_at(const app3p::TableVectorFrameT& value,
                                           const std::string_view field_path) {
  flatbuffers::FlatBufferBuilder builder;
  const auto offset = encode(value, builder);
  if (offset) {
    return ::testing::AssertionFailure() << "encode_root accepted a null table-vector element";
  }
  if (offset.error().code != holoscan::ErrorCode::kProtocolError) {
    return ::testing::AssertionFailure()
           << "expected kProtocolError, got: " << offset.error().message;
  }
  const std::string expected = ":" + std::string(field_path) + ": table-vector element is null";
  if (offset.error().message.find(expected) == std::string::npos) {
    return ::testing::AssertionFailure()
           << "expected message containing '" << expected << "', got: " << offset.error().message;
  }
  return ::testing::AssertionSuccess();
}

std::shared_ptr<app3p::LeafT> make_leaf(std::string label, std::vector<std::int32_t> tags) {
  auto leaf = std::make_shared<app3p::LeafT>();
  leaf->label = std::move(label);
  leaf->tags = std::move(tags);
  return leaf;
}

std::shared_ptr<app3p::BranchT> make_branch(std::string label, const std::size_t leaves) {
  auto branch = std::make_shared<app3p::BranchT>();
  branch->label = std::move(label);
  for (std::size_t index = 0U; index < leaves; ++index) {
    branch->leaves.push_back(make_leaf("leaf", {static_cast<std::int32_t>(index)}));
  }
  return branch;
}

void expect_same_branch(const std::shared_ptr<app3p::BranchT>& actual,
                        const app3p::BranchT& expected) {
  ASSERT_NE(actual, nullptr);
  EXPECT_EQ(actual->label, expected.label);
  ASSERT_EQ(actual->leaves.size(), expected.leaves.size());
  for (std::size_t index = 0U; index < expected.leaves.size(); ++index) {
    SCOPED_TRACE(index);
    ASSERT_NE(actual->leaves[index], nullptr);
    EXPECT_EQ(actual->leaves[index]->label, expected.leaves[index]->label);
    EXPECT_EQ(actual->leaves[index]->tags, expected.leaves[index]->tags);
  }
}

// REQ: SCHEMA-026
TEST(TableVectorCodec, AbsentVectorsStayEmptyAtBothDepths) {
  // Key setup: absent table vectors at both depths, which must stay empty rather than
  // materializing elements the wire never carried.
  const app3p::TableVectorFrameT value;
  app3p::TableVectorFrameT decoded;
  ASSERT_TRUE(round_trip(value, decoded));
  EXPECT_TRUE(decoded.branches.empty());
  EXPECT_EQ(decoded.trunk, nullptr);
}

// REQ: SCHEMA-026
TEST(TableVectorCodec, ElementsRoundTripInOrderAtEveryDepth) {
  // Key setup: elements at the root, inside a nested table, and inside an element, so every depth
  // the encode walk visits also round-trips.
  app3p::TableVectorFrameT value;
  value.branches.push_back(make_branch("first", 2U));
  value.branches.push_back(make_branch("second", 0U));
  value.trunk = std::make_shared<app3p::TrunkT>();
  value.trunk->branches.push_back(make_branch("nested", 1U));
  app3p::TableVectorFrameT decoded;
  ASSERT_TRUE(round_trip(value, decoded));

  // Key assertion: every element survives in order at every depth, including an element whose own
  // vector is empty.
  ASSERT_EQ(decoded.branches.size(), 2U);
  expect_same_branch(decoded.branches[0], *value.branches[0]);
  expect_same_branch(decoded.branches[1], *value.branches[1]);
  ASSERT_NE(decoded.trunk, nullptr);
  ASSERT_EQ(decoded.trunk->branches.size(), 1U);
  expect_same_branch(decoded.trunk->branches[0], *value.trunk->branches[0]);
}

// REQ: SCHEMA-026
TEST(TableVectorCodec, ShorterDecodeRemovesStaleElementsFromReusedStorage) {
  // Key setup: decoding into a target that already holds more elements than the wire carries,
  // which is the reuse path generated receive storage takes.
  app3p::TableVectorFrameT seeded;
  seeded.branches.push_back(make_branch("a", 1U));
  seeded.branches.push_back(make_branch("b", 1U));
  app3p::TableVectorFrameT reused;
  ASSERT_TRUE(round_trip(seeded, reused));
  ASSERT_EQ(reused.branches.size(), 2U);

  app3p::TableVectorFrameT shorter;
  shorter.branches.push_back(make_branch("only", 0U));
  ASSERT_TRUE(round_trip(shorter, reused));
  // Key assertion: no stale element or stale leaf survives a shorter decode.
  ASSERT_EQ(reused.branches.size(), 1U);
  expect_same_branch(reused.branches[0], *shorter.branches[0]);
}

// The generated per-element Pack dereferences the element, so an unchecked null at any of these
// depths terminates the process instead of returning an error.

// REQ: SCHEMA-026
TEST(TableVectorCodec, NullRootElementIsACheckedError) {
  app3p::TableVectorFrameT value;
  value.branches.push_back(nullptr);
  EXPECT_TRUE(rejects_null_at(value, "branches"));
}

// REQ: SCHEMA-026
TEST(TableVectorCodec, NullElementInsideARootElementIsACheckedError) {
  app3p::TableVectorFrameT value;
  value.branches.push_back(make_branch("bad", 0U));
  value.branches[0]->leaves.push_back(nullptr);
  EXPECT_TRUE(rejects_null_at(value, "branches.leaves"));
}

// REQ: SCHEMA-026
TEST(TableVectorCodec, NullElementInsideANestedTableIsACheckedError) {
  app3p::TableVectorFrameT value;
  value.trunk = std::make_shared<app3p::TrunkT>();
  value.trunk->branches.push_back(nullptr);
  EXPECT_TRUE(rejects_null_at(value, "trunk.branches"));
}

// REQ: SCHEMA-026
TEST(TableVectorCodec, NullElementAtTheDeepestDepthIsACheckedError) {
  app3p::TableVectorFrameT value;
  value.trunk = std::make_shared<app3p::TrunkT>();
  value.trunk->branches.push_back(make_branch("bad", 0U));
  value.trunk->branches[0]->leaves.push_back(nullptr);
  // Key assertion: the deepest null is still a checked error rather than a crash.
  EXPECT_TRUE(rejects_null_at(value, "trunk.branches.leaves"));
}

}  // namespace
