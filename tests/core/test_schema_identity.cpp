/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <type_traits>

#include <holoscan/core/schema_identity.hpp>

#include "../common/schema_id_test_utils.hpp"

namespace holoscan {

// TestGeneratedRoot is a stand-in for any FlatBuffers-generated schema root type.
// Its schema_identity specialization supplies the complete stable family and
// independent buffer identifier.
struct TestGeneratedRoot {};

struct TestFamilyRevisionOne {
  static constexpr const char* GetFullyQualifiedName() { return "holoscan.test.EvolvingRoot"; }
};

struct TestFamilyRevisionTwo {
  static constexpr const char* GetFullyQualifiedName() { return "holoscan.test.EvolvingRoot"; }
};

template <>
consteval SchemaIdentity schema_identity<TestGeneratedRoot>() {
  return make_schema_identity(make_schema_family_identity("holoscan.test.TestGeneratedRoot", 3U),
                              make_flatbuffer_file_identifier("TGRT"));
}

template <>
consteval SchemaFamilyIdentity schema_family_identity<TestFamilyRevisionOne>() {
  return make_schema_family_identity<TestFamilyRevisionOne>();
}

template <>
consteval SchemaFamilyIdentity schema_family_identity<TestFamilyRevisionTwo>() {
  return make_schema_family_identity<TestFamilyRevisionTwo>();
}

namespace {

constexpr SchemaId kTestGeneratedRootFamilyId =
    test::schema_id_from_hex("74fe3384e2e6727d1f48a5c2a0163f9a");
constexpr SchemaId kEvolvingRootFamilyId =
    test::schema_id_from_hex("84ea632a2c99e12128a5e48ba8db4eb0");

static_assert(sizeof(SchemaId) == 16);
static_assert(alignof(SchemaId) == alignof(std::byte));
static_assert(std::is_standard_layout_v<SchemaId>);
static_assert(std::is_trivially_copyable_v<SchemaId>);
static_assert(!std::is_convertible_v<SchemaId, bool>);
static_assert(std::equality_comparable<SchemaId>);
static_assert(std::is_invocable_r_v<std::size_t, std::hash<SchemaId>, SchemaId>);
static_assert(std::is_same_v<decltype(SchemaId::value), std::array<std::byte, 16>>);
static_assert(std::is_same_v<decltype(SchemaIdentity::canonical_name), std::string_view>);
static_assert(std::is_same_v<decltype(SchemaIdentity::compatibility_epoch), std::uint32_t>);
static_assert(std::is_same_v<decltype(SchemaIdentity::family_id), SchemaId>);
static_assert(std::is_same_v<decltype(SchemaIdentity::file_identifier), FlatBufferFileIdentifier>);
static_assert(std::is_standard_layout_v<SchemaFamilyIdentity>);
static_assert(std::is_trivially_copyable_v<SchemaFamilyIdentity>);
static_assert(detail::HasSchemaFamilyIdentity<TestFamilyRevisionOne>);

// REQ: OPERATOR-007
// SchemaId uses all-zero as a valid (not sentinel-null) compact ID. This matters because
// generated schemas may produce a 16-byte compact hash that happens to be all zeros.
TEST(SchemaIdentity, EveryCompactBitPatternIncludingZeroIsAValue) {
  constexpr SchemaId all_zero{};
  constexpr SchemaId another_all_zero{};
  constexpr SchemaId nonzero{.value = {std::byte{1}}};

  static_assert(all_zero == another_all_zero);
  static_assert(all_zero != nonzero);
  EXPECT_EQ(std::hash<SchemaId>{}(all_zero), std::hash<SchemaId>{}(another_all_zero));
}

// REQ: OPERATOR-007
// schema_identity<T>() is consteval, so the full stable identity
// must be accessible at compile time without any runtime initialisation.
TEST(SchemaIdentity, GeneratedSemanticRootProjectsCompleteIdentityAtCompileTime) {
  constexpr SchemaIdentity identity = schema_identity<TestGeneratedRoot>();

  static_assert(identity.canonical_name == "holoscan.test.TestGeneratedRoot");
  static_assert(identity.compatibility_epoch == 3U);
  static_assert(identity.family_id == kTestGeneratedRootFamilyId);
  static_assert(identity.file_identifier == make_flatbuffer_file_identifier("TGRT"));
  EXPECT_EQ(identity.compatibility_epoch, 3U);
}

// REQ: SCHEMA-001
TEST(SchemaIdentity, FamilyIdentityIsStableForCompatibleRevisions) {
  constexpr auto first_family = schema_family_identity<TestFamilyRevisionOne>();
  constexpr auto second_family = schema_family_identity<TestFamilyRevisionTwo>();

  static_assert(first_family == second_family);
  static_assert(first_family.compatibility_epoch == 1U);
  static_assert(first_family.id == kEvolvingRootFamilyId);
  EXPECT_EQ(first_family, second_family);
}

// REQ: SCHEMA-001
TEST(SchemaIdentity, FamilyNameAndEpochOwnTheCompatibilityBoundary) {
  constexpr auto default_identity = make_schema_family_identity<TestFamilyRevisionOne>();
  constexpr auto epoch_identity = make_schema_family_identity<TestFamilyRevisionOne>(2U);
  constexpr auto renamed_identity = make_schema_family_identity("holoscan.test.RenamedRoot");

  static_assert(default_identity.id != epoch_identity.id);
  static_assert(default_identity.id != renamed_identity.id);
  EXPECT_NE(default_identity.id, epoch_identity.id);
  EXPECT_NE(default_identity.id, renamed_identity.id);
}

// REQ: SCHEMA-020
TEST(SchemaIdentity, RuntimeOwnedNamesValidateMultibyteBoundariesAndMalformedSequences) {
  // Key setup: Build owned names from boundary Unicode encodings and malformed byte sequences.
  struct Case {
    const char* description;
    std::string_view suffix;
    bool valid;
  };
  constexpr std::array cases{
      Case{"first printable two-byte scalar", "\xC2\xA0", true},
      Case{"C1 minimum", "\xC2\x80", false},
      Case{"C1 control sequence introducer", "\xC2\x9B", false},
      Case{"C1 maximum", "\xC2\x9F", false},
      Case{"two-byte maximum", "\xDF\xBF", true},
      Case{"three-byte minimum", "\xE0\xA0\x80", true},
      Case{"before surrogates", "\xED\x9F\xBF", true},
      Case{"after surrogates", "\xEE\x80\x80", true},
      Case{"four-byte minimum", "\xF0\x90\x80\x80", true},
      Case{"Unicode maximum", "\xF4\x8F\xBF\xBF", true},
      Case{"truncated two-byte", "\xC2", false},
      Case{"truncated three-byte", "\xE0\xA0", false},
      Case{"truncated four-byte", "\xF0\x90\x80", false},
      Case{"overlong two-byte", "\xC0\xAF", false},
      Case{"overlong three-byte", "\xE0\x80\xAF", false},
      Case{"overlong four-byte", "\xF0\x80\x80\xAF", false},
      Case{"surrogate", "\xED\xA0\x80", false},
      Case{"above Unicode maximum", "\xF4\x90\x80\x80", false},
      Case{"invalid leader", "\xF5\x80\x80\x80", false},
      Case{"unexpected continuation", "\x80", false},
      Case{"invalid continuation", "\xE2(\xA1", false},
      Case{"ASCII control", "\x1F", false},
      Case{"ASCII delete", "\x7F", false},
      Case{"embedded NUL", std::string_view{"A\0B", 3U}, false},
  };
  for (const auto& test_case : cases) {
    SCOPED_TRACE(test_case.description);
    std::string name = "holoscan.test.";
    name.append(test_case.suffix);
    auto identity = schema_identity<TestGeneratedRoot>();
    identity.canonical_name = name;
    identity.family_id = derive_schema_family_id(name, identity.compatibility_epoch);
    // Key assertion: Name and complete-identity validation agree for every boundary case.
    EXPECT_EQ(valid_schema_name(name), test_case.valid);
    EXPECT_EQ(valid_schema_identity(identity), test_case.valid);
  }
}

}  // namespace
}  // namespace holoscan
