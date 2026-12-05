/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <ranges>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <holoscan/config/io.hpp>
#include <holoscan/core/compile.hpp>
#include <holoscan/params/persistence.hpp>

#include "../support/host_unique_test_name.hpp"
#include "compiler/execution_plan_state.hpp"
#include "core/parameter_snapshot_archive_access.hpp"

namespace holoscan::params {
namespace {

// RAII helper that creates a uniquely-named temp file on construction and removes it (plus any
// .holoscan.tmp sidecar) on destruction. Keeps IO tests hermetic and filesystem-clean.
class TemporaryArchive {
 public:
  TemporaryArchive() {
    path_ = std::filesystem::temp_directory_path() /
            (test::make_host_unique_test_name("holoscan-param-archive") + ".json");
  }
  ~TemporaryArchive() {
    std::error_code ignored;
    std::filesystem::remove(path_, ignored);
    std::filesystem::remove(path_.string() + ".holoscan.tmp", ignored);
  }
  [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }

 private:
  std::filesystem::path path_;
};

struct ArchiveParams {
  std::int32_t value{};
};

HOLOSCAN_PARAM_SCHEMA(ArchiveParams, param_schema("holoscan.test.ArchiveParams", 1),
                      field<&ArchiveParams::value>("value"));

class ArchiveOperator final : public Operator<ArchiveParams> {
 public:
  void setup(OperatorSpec&) override {}
  expected<void, Error> compute(ExecutionContext&) override { return {}; }
};

[[nodiscard]] ParamSnapshot archive_rebind_snapshot(std::int32_t value = 42) {
  const ParamSchemaDescriptor* const schema = param_schema_descriptor<ArchiveParams>();
  const ParamFieldDescriptor& field = schema->fields.front();
  auto field_path = ParamPath::parse("value");
  auto operator_path = OperatorPath::parse("archive-op");
  if (!field_path || !operator_path)
    return {};

  std::vector<ParamSnapshotFieldRecord> fields;
  fields.push_back(ParamSnapshotFieldRecord{
      .address = ParamAddress{.field = field.id},
      .full_id = field.full_id,
      .path = std::move(*field_path),
      .logical_type = field.logical_type,
      .type =
          ParamSnapshotTypeIdentity{.id = "holoscan.i32", .version = 1U, .shape = field.type_shape},
      .codec = ParamSnapshotCodecIdentity{.id = "holoscan.config.i32", .version = 1U},
      .projection = ParamProjectionStatus::kIncluded,
      .value = ParamValue::from(value),
  });
  std::vector<ParamSnapshotOperatorRecord> operators;
  operators.push_back(ParamSnapshotOperatorRecord{
      .path = std::move(*operator_path),
      .effective_profile = Profile::kStandard,
      .schema_availability = ParamSchemaAvailability::kDeclared,
      .schema_id = std::string{schema->stable_id},
      .schema_version = schema->version,
      .structural_hash = schema->structural_hash,
      .contract_hash = schema->contract_hash,
      .metadata_hash = schema->metadata_hash,
      .schema_coverage = schema->coverage,
      .schema_proof = schema->proof,
      .generation = 1U,
      .accepted_update_sequence = 1U,
      .published_update_sequence = 1U,
      .state = ParamUpdateState::kPublished,
      .filter = ParamSnapshotFilter::kPolicyDefault,
      .value_coverage = ParamSnapshotValueCoverage::kPolicyFiltered,
      .fields = std::move(fields),
  });
  return holoscan::detail::ParamSnapshotArchiveAccess::snapshot(
      {},
      {},
      {},
      {},
      ParamReadView::kPublished,
      ParamCaptureConsistency::kRequireStopped,
      ParamSnapshotScope::root(),
      ParamUpdateSequence{1U},
      ParamUpdateSequence{1U},
      std::move(operators));
}

[[nodiscard]] const ArchiveParams* compiled_archive_params(const ExecutionPlan& plan) {
  const auto* state = holoscan::detail::ExecutionPlanAccess::state(plan);
  if (state == nullptr || state->executable_factories.operators.empty() ||
      !state->executable_factories.operators.front().factory) {
    return nullptr;
  }
  return static_cast<const ArchiveParams*>(
      state->executable_factories.operators.front().factory->initial_parameter_value());
}

// Builds a snapshot with one operator record ("scalar-source") covering all twelve scalar
// types, including canonical nanosecond durations. Used by
// ScalarTypeIdentityRestoresEveryExactSupportedWidth,
// NumericWireBoundariesRejectBeforeDigestAndRecover, and scalar_snapshot_with_value for
// nonfinite/zero tests.
[[nodiscard]] ParamSnapshot scalar_snapshot() {
  struct ScalarCase {
    std::string_view name;
    std::string_view type;
    ParamFieldTypeShape shape;
    ParamValue value;
  };
  const auto scalar = [](std::string_view name, std::string_view type, auto value) {
    return ScalarCase{
        name, type, holoscan::detail::field_type_shape<decltype(value)>(), ParamValue::from(value)};
  };
  const std::array values{
      scalar("bool", "holoscan.bool", true),
      scalar("i8", "holoscan.i8", std::int8_t{-7}),
      scalar("i16", "holoscan.i16", std::int16_t{-513}),
      scalar("i32", "holoscan.i32", std::int32_t{-65'537}),
      scalar("i64", "holoscan.i64", std::int64_t{-4'294'967'297}),
      scalar("u8", "holoscan.u8", std::uint8_t{251}),
      scalar("u16", "holoscan.u16", std::uint16_t{65'000}),
      scalar("u32", "holoscan.u32", std::uint32_t{4'000'000'001U}),
      scalar("u64", "holoscan.u64", std::uint64_t{9'000'000'000'000'000'001ULL}),
      scalar("f32", "holoscan.f32", 1.25F),
      scalar("f64", "holoscan.f64", -9.5),
      scalar("duration", "holoscan.duration", std::chrono::nanoseconds{-123456789}),
  };

  std::vector<ParamSnapshotFieldRecord> fields;
  fields.reserve(values.size());
  ParamFieldId id = 1U;
  for (const auto& item : values) {
    auto path = ParamPath::parse(item.name);
    if (!path) {
      return {};
    }
    fields.push_back(ParamSnapshotFieldRecord{
        .address = ParamAddress{.field = id++},
        .path = std::move(*path),
        .logical_type = item.shape.type,
        .type =
            ParamSnapshotTypeIdentity{
                .id = std::string{item.type}, .version = 1U, .shape = item.shape},
        .codec =
            ParamSnapshotCodecIdentity{.id = "holoscan.config." + std::string{item.type.substr(9U)},
                                       .version = 1U},
        .projection = ParamProjectionStatus::kIncluded,
        .value = item.value,
    });
  }
  auto path = OperatorPath::parse("scalar-source");
  if (!path) {
    return {};
  }
  ParamSnapshotOperatorRecord record{
      .path = std::move(*path),
      .effective_profile = Profile::kStandard,
      .schema_availability = ParamSchemaAvailability::kDeclared,
      .schema_id = "holoscan.test.scalar-archive",
      .schema_version = 1U,
      .schema_coverage = ParamSchemaCoverage::kComplete,
      .schema_proof = ParamSchemaProof::kProven,
      .generation = 1U,
      .accepted_update_sequence = 1U,
      .published_update_sequence = 1U,
      .state = ParamUpdateState::kPublished,
      .filter = ParamSnapshotFilter::kPolicyDefault,
      .value_coverage = ParamSnapshotValueCoverage::kAllDeclaredFields,
      .fields = std::move(fields),
  };
  std::vector<ParamSnapshotOperatorRecord> operators;
  operators.push_back(std::move(record));
  return holoscan::detail::ParamSnapshotArchiveAccess::snapshot(
      {},
      {},
      {},
      {},
      ParamReadView::kPublished,
      ParamCaptureConsistency::kRequireStopped,
      ParamSnapshotScope::root(),
      ParamUpdateSequence{1U},
      ParamUpdateSequence{1U},
      std::move(operators));
}

// Replace one portable scalar while retaining the archive's real descriptor and frontier metadata.
// Representative tests: NonfiniteSavePreservesDestinationAndAllowsRetry; FloatingZeroIsCanonical.
[[nodiscard]] ParamSnapshot scalar_snapshot_with_value(
    std::string_view name, ParamValue value,
    ParamProjectionStatus projection = ParamProjectionStatus::kIncluded) {
  const auto original = scalar_snapshot();
  std::vector<ParamSnapshotOperatorRecord> records{original.operators().begin(),
                                                   original.operators().end()};
  for (auto& field : records.front().fields) {
    if (field.path.segments().front() == name) {
      field.value = value;
      field.projection = projection;
      if (projection != ParamProjectionStatus::kIncluded)
        records.front().value_coverage = ParamSnapshotValueCoverage::kPolicyFiltered;
    }
  }
  return holoscan::detail::ParamSnapshotArchiveAccess::snapshot(
      {},
      {},
      {},
      {},
      ParamReadView::kPublished,
      ParamCaptureConsistency::kRequireStopped,
      ParamSnapshotScope::root(),
      ParamUpdateSequence{1U},
      ParamUpdateSequence{1U},
      std::move(records));
}

// Builds a snapshot with 5 operators each carrying ~3.5 MB of schema_id metadata (total >17 MB).
// Exceeds the default 16 MB output ceiling; used by SaveHonorsConfiguredOutputBeyondPublicInput-
// Ceiling to verify that raising the limit to 32 MB is honoured.
[[nodiscard]] ParamSnapshot large_metadata_snapshot() {
  constexpr std::size_t kMetadataBytesPerOperator = 3U * 1024U * 1024U + 512U * 1024U;
  std::vector<ParamSnapshotOperatorRecord> operators;
  operators.reserve(5U);
  for (std::uint32_t index = 0; index < 5U; ++index) {
    auto path = OperatorPath::parse("large-" + std::to_string(index));
    if (!path) {
      return {};
    }
    operators.push_back(ParamSnapshotOperatorRecord{
        .path = std::move(*path),
        .effective_profile = Profile::kStandard,
        .schema_availability = ParamSchemaAvailability::kDeclared,
        .schema_id = std::string(kMetadataBytesPerOperator, static_cast<char>('a' + index)),
        .schema_version = 1U,
        .schema_coverage = ParamSchemaCoverage::kComplete,
        .schema_proof = ParamSchemaProof::kProven,
        .generation = 1U,
        .accepted_update_sequence = 1U,
        .published_update_sequence = 1U,
        .state = ParamUpdateState::kPublished,
        .filter = ParamSnapshotFilter::kPolicyDefault,
        .value_coverage = ParamSnapshotValueCoverage::kAllDeclaredFields,
    });
  }
  return holoscan::detail::ParamSnapshotArchiveAccess::snapshot(
      {},
      {},
      {},
      {},
      ParamReadView::kPublished,
      ParamCaptureConsistency::kRequireStopped,
      ParamSnapshotScope::root(),
      ParamUpdateSequence{1U},
      ParamUpdateSequence{1U},
      std::move(operators));
}

// REQ: PARAM-025
// REQ: PARAM-026
TEST(ParameterArchive, EmptySnapshotRoundTripsThroughCanonicalEnvelope) {
  // Key setup: save an empty snapshot with require_complete=true, then verify raw file content
  // matches the canonical single-line JSON envelope structure.
  const TemporaryArchive archive;
  const ParamSnapshot original;
  auto saved = save(original, archive.path(), {.require_complete = true});
  ASSERT_TRUE(saved.has_value());
  EXPECT_GT(saved->written_source_digest.byte_size, 0U);
  EXPECT_TRUE(saved->complete_for_normal_persistence);

  std::ifstream stream{archive.path(), std::ios::binary};
  const std::string text{std::istreambuf_iterator<char>{stream}, std::istreambuf_iterator<char>{}};
  EXPECT_TRUE(text.starts_with(
      "{\"format\":\"holoscan.param-snapshot\",\"version\":1,\"profile\":\"standard\","));
  EXPECT_NE(text.find("\"source\":"), std::string::npos);
  EXPECT_NE(text.find("\"scope\":"), std::string::npos);
  EXPECT_NE(text.find("\"capture\":"), std::string::npos);
  EXPECT_NE(text.find("\"frontier\":"), std::string::npos);
  EXPECT_NE(text.find("\"operators\":"), std::string::npos);
  EXPECT_NE(text.find("\"extensions\":"), std::string::npos);
  EXPECT_NE(text.find("\"digest\":\"sha256:"), std::string::npos);
  EXPECT_EQ(text.find('\n'), std::string::npos);

  auto loaded = load(archive.path());
  ASSERT_TRUE(loaded.has_value());
  EXPECT_TRUE(loaded->operators().empty());
  EXPECT_EQ(loaded->scope().kind(), ParamSnapshotScopeKind::kRoot);
  EXPECT_EQ(loaded->plan_digest(), original.plan_digest());
  const auto identity = archive_identity(*loaded);
  ASSERT_TRUE(identity.has_value());
  if (identity.has_value()) {
    EXPECT_EQ(identity->raw_source_digest, saved->written_source_digest);
  }

  // Key assertion: slicing strips archive identity (only the top-level loaded snapshot has it).
  auto sliced = loaded->slice(ParamSnapshotScope::root());
  ASSERT_TRUE(sliced.has_value());
  EXPECT_FALSE(archive_identity(*sliced).has_value());
}

// REQ: PARAM-047
TEST(ParameterArchive, LoadAndSetAttachesVerifiedArchiveToGraph) {
  const TemporaryArchive archive;
  ASSERT_TRUE(save(archive_rebind_snapshot(), archive.path()).has_value());
  Graph graph{"archive-rebind"};
  (void)graph.op<ArchiveOperator>("archive-op");

  auto attached = load_and_set_params(graph, archive.path());
  ASSERT_TRUE(attached.has_value()) << attached.error().detail().token();
  EXPECT_EQ(attached->source_archive_semantic_version, 1U);
  EXPECT_FALSE(std::ranges::all_of(attached->source_archive_digest,
                                   [](std::byte byte) { return byte == std::byte{}; }));

  const ExecutionPlan plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const ArchiveParams* const resolved = compiled_archive_params(plan);
  ASSERT_NE(resolved, nullptr);
  EXPECT_EQ(resolved->value, 42);
}

// REQ: PARAM-047
TEST(ParameterArchive, LoadFailureLeavesGraphUnchangedAndAttachable) {
  const TemporaryArchive archive;
  Graph graph{"archive-load-failure"};
  (void)graph.op<ArchiveOperator>("archive-op");
  const GraphView before = graph.view();

  auto rejected = load_and_set_params(graph, archive.path());

  ASSERT_FALSE(rejected.has_value());
  EXPECT_EQ(rejected.error().code(), ParamRebindErrorCode::kInvalidSnapshot);
  EXPECT_EQ(rejected.error().stage(), ParamRebindStage::kSourceValidation);
  EXPECT_EQ(rejected.error().detail().token(), "PARAM_ARCHIVE_LOAD_FAILED");
  const GraphView after = graph.view();
  EXPECT_EQ(after.generation(), before.generation());
  EXPECT_EQ(after.identity(), before.identity());
  EXPECT_EQ(after.vertices().size(), before.vertices().size());

  ASSERT_TRUE(save(archive_rebind_snapshot(), archive.path()).has_value());
  auto attached = load_and_set_params(graph, archive.path());
  ASSERT_TRUE(attached.has_value()) << attached.error().detail().token();
  const ExecutionPlan plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const ArchiveParams* const resolved = compiled_archive_params(plan);
  ASSERT_NE(resolved, nullptr);
  EXPECT_EQ(resolved->value, 42);
}

// REQ: PARAM-047
TEST(ParameterArchive, ConversionFailureLeavesGraphUnchangedAndAttachable) {
  const TemporaryArchive archive;
  ASSERT_TRUE(save(archive_rebind_snapshot(), archive.path()).has_value());
  Graph graph{"archive-conversion-failure"};
  (void)graph.op<ArchiveOperator>("archive-op");
  auto valid_path = OperatorPath::parse("archive-op");
  auto missing_path = OperatorPath::parse("missing-op");
  ASSERT_TRUE(valid_path.has_value());
  ASSERT_TRUE(missing_path.has_value());
  const ParamRebindTargetScope mismatched_scope = ParamRebindTargetScope::operator_set(
      std::vector<OperatorPath>{std::move(*valid_path), std::move(*missing_path)});
  const GraphView before = graph.view();

  auto rejected = load_and_set_params(graph, archive.path(), mismatched_scope);

  ASSERT_FALSE(rejected.has_value());
  EXPECT_EQ(rejected.error().code(), ParamRebindErrorCode::kScopeNotFound);
  EXPECT_EQ(rejected.error().stage(), ParamRebindStage::kTargetCapture);
  EXPECT_EQ(rejected.error().detail().token(), "PARAM_REBIND_TARGET_OPERATOR_UNKNOWN");
  const GraphView after = graph.view();
  EXPECT_EQ(after.generation(), before.generation());
  EXPECT_EQ(after.identity(), before.identity());
  EXPECT_EQ(after.vertices().size(), before.vertices().size());

  auto attached = load_and_set_params(graph, archive.path());
  ASSERT_TRUE(attached.has_value()) << attached.error().detail().token();
  const ExecutionPlan plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const ArchiveParams* const resolved = compiled_archive_params(plan);
  ASSERT_NE(resolved, nullptr);
  EXPECT_EQ(resolved->value, 42);
}

// REQ: PARAM-047
TEST(ParameterArchive, OccupiedTransactionRemainsInstalledWhenLoadAndSetFails) {
  const TemporaryArchive archive;
  ASSERT_TRUE(save(archive_rebind_snapshot(42), archive.path()).has_value());
  Graph graph{"archive-occupied-transaction"};
  (void)graph.op<ArchiveOperator>("archive-op");
  auto first = set_params(graph, archive_rebind_snapshot(17));
  ASSERT_TRUE(first.has_value()) << first.error().detail().token();
  const GraphView before = graph.view();

  auto rejected = load_and_set_params(graph, archive.path());

  ASSERT_FALSE(rejected.has_value());
  EXPECT_EQ(rejected.error().code(), ParamRebindErrorCode::kInvalidTarget);
  EXPECT_EQ(rejected.error().stage(), ParamRebindStage::kResultValidation);
  EXPECT_EQ(rejected.error().detail().token(), "PARAM_REBIND_ATTACH_FAILED");
  const auto& core_cause = rejected.error().detail().core_cause();
  ASSERT_TRUE(core_cause.has_value());
  if (core_cause.has_value()) {
    EXPECT_EQ(core_cause->message, "GRAPH_PARAMETER_TRANSACTION_EXISTS");
  }
  const GraphView after = graph.view();
  EXPECT_EQ(after.generation(), before.generation());
  EXPECT_EQ(after.identity(), before.identity());
  EXPECT_EQ(after.vertices().size(), before.vertices().size());

  const ExecutionPlan plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const ArchiveParams* const resolved = compiled_archive_params(plan);
  ASSERT_NE(resolved, nullptr);
  EXPECT_EQ(resolved->value, 17);
}

// REQ: PARAM-025
TEST(ParameterArchive, SaveHonorsConfiguredOutputBeyondPublicInputCeiling) {
  const TemporaryArchive archive;
  ParamSaveOptions options;
  options.io.output_limits.max_output_bytes = 32U * 1024U * 1024U;

  auto saved = save(large_metadata_snapshot(), archive.path(), options);

  ASSERT_TRUE(saved.has_value()) << saved.error().detail().token();
  EXPECT_GT(saved->written_source_digest.byte_size, 16U * 1024U * 1024U);
  EXPECT_EQ(saved->written_source_digest.byte_size, std::filesystem::file_size(archive.path()));
}

// REQ: PARAM-025
TEST(ParameterArchive, ScalarTypeIdentityRestoresEveryExactSupportedWidth) {
  // Key setup: Include the smallest positive/negative f32 subnormal in real archive round trips.
  const TemporaryArchive archive;
  for (const auto& original :
       {scalar_snapshot(),
        scalar_snapshot_with_value("f32",
                                   ParamValue::from(std::numeric_limits<float>::denorm_min())),
        scalar_snapshot_with_value("f32",
                                   ParamValue::from(-std::numeric_limits<float>::denorm_min()))}) {
    ASSERT_EQ(original.operators().size(), 1U);
    auto saved = save(original, archive.path(), {.require_complete = true});
    ASSERT_TRUE(saved.has_value());

    auto loaded = load(archive.path());
    ASSERT_TRUE(loaded.has_value());
    ASSERT_EQ(loaded->operators().size(), 1U);
    const auto original_fields = original.operators().front().fields;
    const auto loaded_fields = loaded->operators().front().fields;
    ASSERT_EQ(loaded_fields.size(), original_fields.size());
    for (std::size_t index = 0; index < original_fields.size(); ++index) {
      const auto& original_value = original_fields[index].value;
      const auto& loaded_value = loaded_fields[index].value;
      ASSERT_TRUE(original_value.has_value());
      ASSERT_TRUE(loaded_value.has_value());
      EXPECT_EQ(loaded_fields[index].type.id, original_fields[index].type.id);
      EXPECT_EQ(loaded_fields[index].type.shape.bit_width,
                original_fields[index].type.shape.bit_width);
      if (original_fields[index].logical_type == ParamLogicalType::kDuration) {
        EXPECT_EQ(loaded_fields[index].type.shape.element_or_rep_type,
                  original_fields[index].type.shape.element_or_rep_type);
        EXPECT_EQ(loaded_fields[index].type.shape.element_or_rep_bit_width,
                  original_fields[index].type.shape.element_or_rep_bit_width);
        EXPECT_EQ(loaded_fields[index].type.shape.duration_period_numerator, 1);
        EXPECT_EQ(loaded_fields[index].type.shape.duration_period_denominator, 1'000'000'000);
      }
      // Key assertion: Every exact value survives, including f32 values below the normal range.
      if (loaded_value.has_value() && original_value.has_value()) {
        EXPECT_EQ(*loaded_value, *original_value);
      }
    }
  }
}

// Mix one public value with five differently excluded values and distinctive payload sentinels.
// Representative test: MixedProjectionRecordsRoundTripWithoutRestoringExcludedValues.
struct MixedArchiveParams {
  std::int32_t value{};
  std::int32_t sensitive{123456789};
  std::int32_t internal{73};
  std::int32_t transient{74};
  std::int32_t profile_filtered{75};
  std::int32_t unqualified{76};
};
HOLOSCAN_PARAM_SCHEMA(MixedArchiveParams, param_schema("holoscan.test.MixedArchiveParams", 1),
                      field<&MixedArchiveParams::value>("value"),
                      field<&MixedArchiveParams::sensitive>("sensitive").sensitive(),
                      field<&MixedArchiveParams::internal>("internal").internal(),
                      field<&MixedArchiveParams::transient>("transient").transient(),
                      field<&MixedArchiveParams::profile_filtered>("profile_filtered"),
                      field<&MixedArchiveParams::unqualified>("unqualified"));
// Verify archive attachment preserves the target defaults for every excluded field.
// Representative test: MixedProjectionRecordsRoundTripWithoutRestoringExcludedValues.
class MixedArchiveOperator final : public Operator<MixedArchiveParams> {
 public:
  void setup(OperatorSpec&) override {}
  expected<void, Error> compute(ExecutionContext&) override { return {}; }
};

// REQ: PARAM-025
// REQ: PARAM-026
// REQ: PARAM-046
TEST(ParameterArchive, MixedProjectionRecordsRoundTripWithoutRestoringExcludedValues) {
  // Key setup: Supply real, distinct excluded values so archive omission is observable.
  const std::array<std::pair<std::string_view, std::int32_t>, 5> private_values{
      {{"sensitive", 123456789},
       {"internal", 234567891},
       {"transient", 345678912},
       {"profile_filtered", 456789123},
       {"unqualified", 567891234}}};
  const auto baseline = archive_rebind_snapshot(42);
  std::vector<ParamSnapshotOperatorRecord> operators{baseline.operators().begin(),
                                                     baseline.operators().end()};
  ASSERT_EQ(operators.size(), 1U);
  const auto* schema = param_schema_descriptor<MixedArchiveParams>();
  ASSERT_NE(schema, nullptr);
  auto& record = operators.front();
  record.schema_id = schema->stable_id;
  record.schema_version = schema->version;
  record.structural_hash = schema->structural_hash;
  record.contract_hash = schema->contract_hash;
  record.metadata_hash = schema->metadata_hash;
  record.schema_coverage = schema->coverage;
  record.schema_proof = schema->proof;
  record.fields.clear();
  for (const auto& descriptor : schema->fields) {
    auto field = baseline.operators().front().fields.front();
    field.address.field = descriptor.id;
    field.full_id = descriptor.full_id;
    field.path = *ParamPath::parse(descriptor.canonical_name);
    field.logical_type = descriptor.logical_type;
    field.type.shape = descriptor.type_shape;
    for (const auto& [name, value] : private_values) {
      if (descriptor.canonical_name == name)
        field.value = ParamValue::from(value);
    }
    if (descriptor.canonical_name == "sensitive")
      field.projection = ParamProjectionStatus::kRedactedSensitive;
    if (descriptor.canonical_name == "internal")
      field.projection = ParamProjectionStatus::kExcludedInternal;
    if (descriptor.canonical_name == "transient")
      field.projection = ParamProjectionStatus::kExcludedTransient;
    if (descriptor.canonical_name == "profile_filtered")
      field.projection = ParamProjectionStatus::kExcludedProfilePolicy;
    if (descriptor.canonical_name == "unqualified") {
      field.projection = ParamProjectionStatus::kExcludedUnsupportedCodec;
      field.codec.reset();
    }
    record.fields.push_back(std::move(field));
  }
  std::ranges::sort(record.fields, {}, [](const auto& field) { return field.address.field; });
  constexpr std::array<std::string_view, 5> reasons{
      "sensitive-redacted", "internal-policy", "transient", "profile-policy", "codec-unavailable"};
  const auto expect_values = [](const ExecutionPlan& plan, std::int32_t expected_value) {
    ASSERT_TRUE(plan.ok()) << plan.json();
    const auto* state = holoscan::detail::ExecutionPlanAccess::state(plan);
    ASSERT_NE(state, nullptr);
    ASSERT_EQ(state->executable_factories.operators.size(), 1U);
    const auto* values = static_cast<const MixedArchiveParams*>(
        state->executable_factories.operators.front().factory->initial_parameter_value());
    ASSERT_NE(values, nullptr);
    EXPECT_EQ(values->value, expected_value);
    EXPECT_EQ(values->sensitive, 123456789);
    EXPECT_EQ(values->internal, 73);
    EXPECT_EQ(values->transient, 74);
    EXPECT_EQ(values->profile_filtered, 75);
    EXPECT_EQ(values->unqualified, 76);
  };
  const auto mixed = holoscan::detail::ParamSnapshotArchiveAccess::snapshot(
      {},
      {},
      {},
      {},
      ParamReadView::kPublished,
      ParamCaptureConsistency::kRequireStopped,
      ParamSnapshotScope::root(),
      ParamUpdateSequence{1U},
      ParamUpdateSequence{1U},
      std::move(operators));
  const TemporaryArchive archive;
  auto saved = save(mixed, archive.path());
  ASSERT_TRUE(saved) << saved.error().detail().token();
  EXPECT_EQ(saved->included_count, 1U);
  EXPECT_EQ(saved->redacted_count, 1U);
  EXPECT_EQ(saved->excluded_count, 3U);
  EXPECT_EQ(saved->error_count, 1U);
  EXPECT_FALSE(saved->complete_for_normal_persistence);
  auto loaded = load(archive.path());
  ASSERT_TRUE(loaded) << loaded.error().detail().token();
  ASSERT_EQ(loaded->operators().size(), 1U);
  ASSERT_EQ(loaded->operators().front().fields.size(), 6U);
  const auto& original_fields = mixed.operators().front().fields;
  const auto& restored_fields = loaded->operators().front().fields;
  for (std::size_t index = 0U; index < restored_fields.size(); ++index) {
    const auto& field = restored_fields[index];
    const auto& original = original_fields[index];
    EXPECT_EQ(field.address.field, original.address.field);
    EXPECT_TRUE(std::ranges::equal(field.path.segments(), original.path.segments()));
    EXPECT_EQ(field.type.id, original.type.id);
    EXPECT_EQ(field.type.shape.bit_width, original.type.shape.bit_width);
    EXPECT_EQ(field.projection, original.projection);
    if (field.projection == ParamProjectionStatus::kIncluded) {
      EXPECT_EQ(field.value, original.value);
    } else {
      EXPECT_TRUE(original.value.has_value());
      // Key assertion: Archive projection strips real excluded values before writing.
      EXPECT_FALSE(field.value.has_value());
    }
    EXPECT_EQ(field.codec.has_value(), original.codec.has_value());
  }
  std::ifstream input{archive.path(), std::ios::binary};
  const std::string text{std::istreambuf_iterator<char>{input}, std::istreambuf_iterator<char>{}};
  for (const auto& [name, value] : private_values) {
    SCOPED_TRACE(name);
    EXPECT_EQ(text.find(std::to_string(value)), std::string::npos);
  }
  for (const auto reason : reasons) {
    std::string marker{"\"reason\":\""};
    marker.append(reason);
    marker.push_back('"');
    EXPECT_NE(text.find(marker), std::string::npos);
  }
  EXPECT_NE(text.find("\"availability\":\"unavailable\",\"reason\":\"no-qualified-codec\""),
            std::string::npos);
  Graph graph{"mixed-archive"};
  auto op = graph.op<MixedArchiveOperator>("archive-op");
  op.set_params(MixedArchiveParams{.value = 9});
  ASSERT_TRUE(load_and_set_params(graph, archive.path()));
  const auto plan = compile(graph);
  expect_values(plan, 42);

  // Completeness rejection cannot overwrite a previously valid destination.
  auto incomplete = save(mixed, archive.path(), {.require_complete = true});
  ASSERT_FALSE(incomplete);
  EXPECT_EQ(incomplete.error().code(), ParamArchiveErrorCode::kIncomplete);
  for (const auto& [name, value] : private_values) {
    SCOPED_TRACE(name);
    EXPECT_EQ(format_error(incomplete.error().detail()).find(std::to_string(value)),
              std::string::npos);
  }
  auto unchanged = load(archive.path());
  ASSERT_TRUE(unchanged);
  EXPECT_EQ(archive_identity(*unchanged)->raw_source_digest, saved->written_source_digest);

  constexpr std::string_view kPrivateText = "private-value-must-not-appear-in-diagnostics";
  for (const auto& [reason_text, token] :
       std::array{std::pair{"sensitive-redacted", "PARAM_ARCHIVE_PAYLOAD_INVALID"},
                  std::pair{"no-qualified-codec", "PARAM_ARCHIVE_CODEC_INVALID"}}) {
    SCOPED_TRACE(reason_text);
    std::string malformed = text;
    const auto reason = malformed.find(reason_text);
    ASSERT_NE(reason, std::string::npos);
    malformed.replace(reason, std::string_view{reason_text}.size(), kPrivateText);
    std::ofstream{archive.path(), std::ios::binary | std::ios::trunc} << malformed;
    auto invalid = load(archive.path());
    ASSERT_FALSE(invalid);
    EXPECT_EQ(invalid.error().code(), ParamArchiveErrorCode::kInvalidArchive);
    EXPECT_EQ(invalid.error().detail().token(), token);
    const auto diagnostic = format_error(invalid.error().detail());
    EXPECT_EQ(diagnostic.find(kPrivateText), std::string::npos);
    for (const auto& [name, value] : private_values) {
      SCOPED_TRACE(name);
      EXPECT_EQ(diagnostic.find(std::to_string(value)), std::string::npos);
    }
    Graph retry_graph{"mixed-archive-retry"};
    auto retry_op = retry_graph.op<MixedArchiveOperator>("archive-op");
    retry_op.set_params(MixedArchiveParams{.value = 9});
    EXPECT_FALSE(load_and_set_params(retry_graph, archive.path()));
    const auto rejected_plan = compile(retry_graph);
    expect_values(rejected_plan, 9);
    std::ofstream{archive.path(), std::ios::binary | std::ios::trunc} << text;
    ASSERT_TRUE(load_and_set_params(retry_graph, archive.path()));
    const auto recovered = compile(retry_graph);
    expect_values(recovered, 42);
  }
}

// Mix declared values with an opaque operator whose local sequences differ from the declared one.
// Representative test: LiveAndOpaqueMetadataRoundTripWithoutInventingGlobalFrontiers.
[[nodiscard]] ParamSnapshot metadata_snapshot(bool stopped) {
  const auto baseline = archive_rebind_snapshot();
  std::vector<ParamSnapshotOperatorRecord> operators{baseline.operators().begin(),
                                                     baseline.operators().end()};
  auto opaque = operators.front();
  opaque.path = *OperatorPath::parse("opaque-op");
  opaque.schema_availability = ParamSchemaAvailability::kOpaqueLocal;
  opaque.schema_id.clear();
  opaque.schema_version = 0U;
  opaque.structural_hash = {};
  opaque.contract_hash = {};
  opaque.metadata_hash = {};
  opaque.schema_coverage = ParamSchemaCoverage::kDeclaredFieldsOnly;
  opaque.schema_proof = ParamSchemaProof::kAuthorAsserted;
  opaque.generation = 7U;
  opaque.accepted_update_sequence = 9U;
  opaque.published_update_sequence = 8U;
  opaque.value_coverage = ParamSnapshotValueCoverage::kUnavailable;
  opaque.fields.clear();
  operators.push_back(std::move(opaque));
  return holoscan::detail::ParamSnapshotArchiveAccess::snapshot(
      {},
      {},
      {},
      {},
      ParamReadView::kPublished,
      stopped ? ParamCaptureConsistency::kRequireStopped
              : ParamCaptureConsistency::kLivePerOperator,
      ParamSnapshotScope::root(),
      stopped ? std::optional<ParamUpdateSequence>{9U} : std::nullopt,
      stopped ? std::optional<ParamUpdateSequence>{8U} : std::nullopt,
      std::move(operators));
}

// REQ: PARAM-025
// REQ: PARAM-026
TEST(ParameterArchive, LiveAndOpaqueMetadataRoundTripWithoutInventingGlobalFrontiers) {
  // Key setup: The same per-operator records admit global frontiers only in a stopped capture.
  const TemporaryArchive archive;
  const TemporaryArchive rewritten;
  for (const bool stopped : {false, true}) {
    SCOPED_TRACE(stopped);
    const auto original = metadata_snapshot(stopped);
    auto saved = save(original, archive.path());
    ASSERT_TRUE(saved) << saved.error().detail().token();
    auto loaded = load(archive.path());
    ASSERT_TRUE(loaded) << loaded.error().detail().token();
    EXPECT_EQ(loaded->consistency(), original.consistency());
    EXPECT_EQ(loaded->view(), original.view());
    // Key assertion: A live archive must not manufacture a global frontier or schema identity.
    EXPECT_EQ(loaded->accepted_through(), original.accepted_through());
    EXPECT_EQ(loaded->published_through(), original.published_through());
    ASSERT_EQ(loaded->operators().size(), 2U);
    for (std::size_t index = 0; index < 2U; ++index) {
      const auto& before = original.operators()[index];
      const auto& after = loaded->operators()[index];
      EXPECT_EQ(after.path, before.path);
      EXPECT_EQ(after.generation, before.generation);
      EXPECT_EQ(after.accepted_update_sequence, before.accepted_update_sequence);
      EXPECT_EQ(after.published_update_sequence, before.published_update_sequence);
      EXPECT_EQ(after.schema_availability, before.schema_availability);
      EXPECT_EQ(after.value_coverage, before.value_coverage);
    }
    const auto& opaque = loaded->operators().back();
    EXPECT_TRUE(opaque.schema_id.empty());
    EXPECT_EQ(opaque.schema_version, 0U);
    EXPECT_EQ(opaque.structural_hash, ParamSchemaHash{});
    EXPECT_EQ(opaque.contract_hash, ParamSchemaHash{});
    EXPECT_EQ(opaque.metadata_hash, ParamSchemaHash{});
    EXPECT_TRUE(opaque.fields.empty());
    ASSERT_EQ(loaded->operators().front().fields.size(), 1U);
    EXPECT_EQ(loaded->operators().front().fields.front().value,
              original.operators().front().fields.front().value);
    ASSERT_TRUE(save(*loaded, rewritten.path()));
    auto reloaded = load(rewritten.path());
    ASSERT_TRUE(reloaded);
    EXPECT_EQ(archive_identity(*reloaded)->archive_digest,
              archive_identity(*loaded)->archive_digest);
    EXPECT_EQ(archive_identity(*reloaded)->raw_source_digest, saved->written_source_digest);
  }
}

// REQ: PARAM-025
TEST(ParameterArchive, InvalidOpaqueAndLiveMetadataRejectBeforeDigestAndAllowRetry) {
  // Key setup: Mutate a valid envelope without recomputing its digest, one metadata field at a
  // time.
  const TemporaryArchive archive;
  ASSERT_TRUE(save(metadata_snapshot(false), archive.path()));
  auto original = config_io::try_load(archive.path(), config_io::Format::kJson);
  ASSERT_TRUE(original);
  struct InvalidMetadata {
    std::string_view path;
    std::string_view token;
  };
  constexpr std::array cases{
      InvalidMetadata{"/operators/1/schema/id/reason", "PARAM_ARCHIVE_SCHEMA_INVALID"},
      InvalidMetadata{"/operators/1/schema/version/availability", "PARAM_ARCHIVE_SCHEMA_INVALID"},
      InvalidMetadata{"/operators/1/schema/hashes/structural/reason",
                      "PARAM_ARCHIVE_SCHEMA_HASH_INVALID"},
      InvalidMetadata{"/operators/1/schema/hashes/contract/reason",
                      "PARAM_ARCHIVE_SCHEMA_HASH_INVALID"},
      InvalidMetadata{"/operators/1/schema/hashes/metadata/reason",
                      "PARAM_ARCHIVE_SCHEMA_HASH_INVALID"},
      InvalidMetadata{"/operators/1/schema/coverage", "PARAM_ARCHIVE_SCHEMA_INVALID"},
      InvalidMetadata{"/operators/1/schema/proof", "PARAM_ARCHIVE_SCHEMA_INVALID"},
      InvalidMetadata{"/capture/frontier/availability", "PARAM_ARCHIVE_FRONTIER_INVALID"},
      InvalidMetadata{"/capture/frontier/accepted_through/reason",
                      "PARAM_ARCHIVE_FRONTIER_INVALID"},
      InvalidMetadata{"/capture/frontier/published_through/reason",
                      "PARAM_ARCHIVE_FRONTIER_INVALID"},
  };
  for (const auto& item : cases) {
    SCOPED_TRACE(item.path);
    auto malformed = original->try_patched(
        config::Edit::replace(item.path, config::ConfigValue::string("invalid")));
    ASSERT_TRUE(malformed);
    ASSERT_TRUE(config_io::try_save(*malformed, archive.path(), config_io::Format::kJson));
    auto rejected = load(archive.path());
    ASSERT_FALSE(rejected);
    // Key assertion: Metadata validation wins over digest mismatch, and restoring the file
    // recovers.
    EXPECT_EQ(rejected.error().code(), ParamArchiveErrorCode::kInvalidArchive);
    EXPECT_EQ(rejected.error().detail().token(), item.token);
    ASSERT_TRUE(config_io::try_save(*original, archive.path(), config_io::Format::kJson));
    auto recovered = load(archive.path());
    ASSERT_TRUE(recovered);
    EXPECT_FALSE(recovered->accepted_through());
    EXPECT_FALSE(recovered->published_through());
    ASSERT_EQ(recovered->operators().front().fields.size(), 1U);
    EXPECT_EQ(recovered->operators().front().fields.front().value,
              std::optional{ParamValue::from(std::int32_t{42})});
  }
}

// REQ: PARAM-025
// REQ: PARAM-026
TEST(ParameterArchive, UnavailableDurationRetainsCanonicalShapeWithoutValue) {
  // Key setup: A filtered duration still carries its stable logical type and canonical period.
  const TemporaryArchive archive;
  ASSERT_TRUE(save(scalar_snapshot_with_value("duration",
                                              ParamValue::from(std::chrono::nanoseconds{42}),
                                              ParamProjectionStatus::kRedactedSensitive),
                   archive.path()));
  auto loaded = load(archive.path());
  ASSERT_TRUE(loaded);
  const auto& fields = loaded->operators().front().fields;
  const auto found = std::ranges::find_if(
      fields, [](const auto& field) { return field.path.segments().front() == "duration"; });
  ASSERT_NE(found, fields.end());
  // Key assertion: No value is invented, and duration uses rep width instead of scalar bit_width.
  EXPECT_FALSE(found->value);
  EXPECT_EQ(found->projection, ParamProjectionStatus::kRedactedSensitive);
  EXPECT_EQ(found->type.shape.bit_width, 0U);
  EXPECT_EQ(found->type.shape.element_or_rep_type, ParamLogicalType::kSignedInteger);
  EXPECT_EQ(found->type.shape.element_or_rep_bit_width, 64U);
  EXPECT_EQ(found->type.shape.duration_period_numerator, 1);
  EXPECT_EQ(found->type.shape.duration_period_denominator, 1'000'000'000);
}

// REQ: PARAM-025
TEST(ParameterArchive, NumericWireBoundariesRejectBeforeDigestAndRecover) {
  // Key setup: Mutate one scalar in a valid archive while leaving its digest untouched.
  const TemporaryArchive archive;
  const auto snapshot = scalar_snapshot();
  ASSERT_TRUE(save(snapshot, archive.path()));
  auto original = config_io::try_load(archive.path(), config_io::Format::kJson);
  ASSERT_TRUE(original);
  struct InvalidScalar {
    std::string_view name;
    config::ConfigValue value;
    std::string_view token;
  };
  const std::array cases{
      InvalidScalar{"bool", config::ConfigValue::string("true"), "PARAM_ARCHIVE_VALUE_INVALID"},
      InvalidScalar{"i8", config::ConfigValue::signed_integer(128), "PARAM_ARCHIVE_VALUE_RANGE"},
      InvalidScalar{"i8", config::ConfigValue::signed_integer(-129), "PARAM_ARCHIVE_VALUE_RANGE"},
      InvalidScalar{"i16", config::ConfigValue::signed_integer(32768), "PARAM_ARCHIVE_VALUE_RANGE"},
      InvalidScalar{
          "i32", config::ConfigValue::signed_integer(2147483648LL), "PARAM_ARCHIVE_VALUE_RANGE"},
      InvalidScalar{"u8", config::ConfigValue::unsigned_integer(256), "PARAM_ARCHIVE_VALUE_RANGE"},
      InvalidScalar{
          "u16", config::ConfigValue::unsigned_integer(65536), "PARAM_ARCHIVE_VALUE_RANGE"},
      InvalidScalar{
          "u32", config::ConfigValue::unsigned_integer(4294967296ULL), "PARAM_ARCHIVE_VALUE_RANGE"},
      InvalidScalar{"u64", config::ConfigValue::signed_integer(-1), "PARAM_ARCHIVE_VALUE_INVALID"},
      InvalidScalar{"f32", config::ConfigValue::floating(3.5e38), "PARAM_ARCHIVE_VALUE_RANGE"},
      InvalidScalar{"f32", config::ConfigValue::floating(1e-50), "PARAM_ARCHIVE_VALUE_RANGE"},
      InvalidScalar{"f32", config::ConfigValue::floating(-1e-50), "PARAM_ARCHIVE_VALUE_RANGE"},
      InvalidScalar{"f64", config::ConfigValue::signed_integer(1), "PARAM_ARCHIVE_VALUE_INVALID"},
      InvalidScalar{"duration", config::ConfigValue::string("nan"), "PARAM_ARCHIVE_VALUE_INVALID"},
  };
  const auto& fields = snapshot.operators().front().fields;
  for (const auto& item : cases) {
    SCOPED_TRACE(item.name);
    const auto found = std::ranges::find_if(
        fields, [&](const auto& field) { return field.path.segments().front() == item.name; });
    ASSERT_NE(found, fields.end());
    const auto path =
        "/operators/0/fields/" + std::to_string(found - fields.begin()) + "/payload/value";
    auto malformed = original->try_patched(config::Edit::replace(path, item.value));
    ASSERT_TRUE(malformed);
    ASSERT_TRUE(config_io::try_save(*malformed, archive.path(), config_io::Format::kJson));
    auto rejected = load(archive.path());
    // Key assertion: Width/kind errors win over digest mismatch and return no partial snapshot.
    ASSERT_FALSE(rejected);
    EXPECT_EQ(rejected.error().code(), ParamArchiveErrorCode::kInvalidArchive);
    EXPECT_EQ(rejected.error().detail().token(), item.token);
    ASSERT_TRUE(config_io::try_save(*original, archive.path(), config_io::Format::kJson));
    auto recovered = load(archive.path());
    ASSERT_TRUE(recovered);
    ASSERT_EQ(recovered->operators().front().fields.size(), fields.size());
    for (std::size_t index = 0; index < fields.size(); ++index)
      EXPECT_EQ(recovered->operators().front().fields[index].value, fields[index].value);
  }
}

// REQ: PARAM-025
// REQ: PARAM-026
TEST(ParameterArchive, NonfiniteSavePreservesDestinationAndAllowsRetry) {
  // Key setup: Keep a valid archive at the destination while supplying a nonfinite included value.
  const TemporaryArchive archive;
  ASSERT_TRUE(save(scalar_snapshot(), archive.path()));
  const auto read_bytes = [&] {
    std::ifstream input{archive.path(), std::ios::binary};
    return std::string{std::istreambuf_iterator<char>{input}, {}};
  };
  const auto original = read_bytes();
  const std::array values{
      std::pair{"f32", ParamValue::from(std::numeric_limits<float>::quiet_NaN())},
      std::pair{"f32", ParamValue::from(std::numeric_limits<float>::infinity())},
      std::pair{"f64", ParamValue::from(std::numeric_limits<double>::quiet_NaN())},
      std::pair{"f64", ParamValue::from(-std::numeric_limits<double>::infinity())},
  };
  for (const auto& [name, value] : values) {
    SCOPED_TRACE(name);
    auto rejected = save(scalar_snapshot_with_value(name, value), archive.path());
    ASSERT_FALSE(rejected);
    EXPECT_EQ(rejected.error().detail().token(), "PARAM_ARCHIVE_FLOAT_NONFINITE");
    // Key assertion: Failed scalar encoding never opens/replaces the destination.
    EXPECT_EQ(read_bytes(), original);
    EXPECT_TRUE(load(archive.path()));
    ASSERT_TRUE(save(scalar_snapshot(), archive.path()));
    EXPECT_EQ(read_bytes(), original);
  }
}

// REQ: PARAM-025
// REQ: CONFIG-010
TEST(ParameterArchive, FloatingZeroIsCanonical) {
  // Key setup: Save negative zero in each supported floating width.
  const TemporaryArchive archive;
  for (const auto& [name, value] :
       {std::pair{"f32", ParamValue::from(-0.0F)}, std::pair{"f64", ParamValue::from(-0.0)}}) {
    const auto path = ParamPath::parse(name);
    ASSERT_TRUE(path);
    ASSERT_TRUE(save(scalar_snapshot_with_value(name, value), archive.path()));
    auto loaded = load(archive.path());
    ASSERT_TRUE(loaded);
    ASSERT_FALSE(loaded->operators().empty());
    const auto& fields = loaded->operators().front().fields;
    const auto found = std::ranges::find(fields, *path, &ParamSnapshotFieldRecord::path);
    ASSERT_NE(found, fields.end());
    const auto& archived_value = found->value;
    ASSERT_TRUE(archived_value);
    // Key assertion: The archive normalizes zero's sign while retaining its exact float width.
    EXPECT_EQ(archived_value->bit_width(), value.bit_width());
    EXPECT_EQ(archived_value->raw_bits(), 0U);
  }
}

// REQ: PARAM-025
TEST(ParameterArchive, DetectsSemanticDigestCorruption) {
  // Key setup: locate the first hex byte of the sha256 digest field in the saved JSON and
  // flip it in-place, leaving every other byte intact.
  const TemporaryArchive archive;
  ASSERT_TRUE(save(ParamSnapshot{}, archive.path()).has_value());
  std::fstream stream{archive.path(), std::ios::in | std::ios::out | std::ios::binary};
  ASSERT_TRUE(stream.good());
  std::string text{std::istreambuf_iterator<char>{stream}, std::istreambuf_iterator<char>{}};
  const auto digest = text.find("\"digest\":\"sha256:");
  ASSERT_NE(digest, std::string::npos);
  const auto byte = digest + std::string_view{"\"digest\":\"sha256:"}.size();
  text[byte] = text[byte] == '0' ? '1' : '0';
  stream.clear();
  stream.seekp(0);
  stream.write(text.data(), static_cast<std::streamsize>(text.size()));
  stream.close();

  // Key assertion: load must fail with kDigestMismatch even for a single-byte change.
  auto loaded = load(archive.path());
  ASSERT_FALSE(loaded.has_value());
  EXPECT_EQ(loaded.error().code(), ParamArchiveErrorCode::kDigestMismatch);
}

// REQ: PARAM-025
// Whitespace is injected after the opening '{' and after the first ',' of the canonical JSON.
// The semantic digest (content-addressed) must not change, but the raw-source digest must differ
// because the byte sequence changed.
TEST(ParameterArchive, AcceptsWhitespaceWithoutChangingSemanticIdentity) {
  const TemporaryArchive canonical;
  auto saved = save(ParamSnapshot{}, canonical.path());
  ASSERT_TRUE(saved.has_value());
  auto loaded = load(canonical.path());
  ASSERT_TRUE(loaded.has_value());
  const auto canonical_identity = archive_identity(*loaded);
  ASSERT_TRUE(canonical_identity.has_value());

  std::ifstream input{canonical.path(), std::ios::binary};
  std::string text{std::istreambuf_iterator<char>{input}, std::istreambuf_iterator<char>{}};
  text.insert(1U, "\n  ");
  const auto comma = text.find(',');
  ASSERT_NE(comma, std::string::npos);
  text.insert(comma + 1U, "\n  ");
  std::ofstream output{canonical.path(), std::ios::binary | std::ios::trunc};
  output << text;
  output.close();

  auto whitespace = load(canonical.path());
  ASSERT_TRUE(whitespace.has_value());
  const auto whitespace_identity = archive_identity(*whitespace);
  ASSERT_TRUE(whitespace_identity.has_value());
  // Key assertion: archive_digest (semantic) is identical; raw_source_digest differs.
  if (whitespace_identity.has_value() && canonical_identity.has_value()) {
    EXPECT_EQ(whitespace_identity->archive_digest, canonical_identity->archive_digest);
    EXPECT_NE(whitespace_identity->raw_source_digest, canonical_identity->raw_source_digest);
  }
}

// REQ: PARAM-025
TEST(ParameterArchive, RejectsUnknownTopLevelMember) {
  const TemporaryArchive archive;
  ASSERT_TRUE(save(ParamSnapshot{}, archive.path()).has_value());
  std::ifstream input{archive.path(), std::ios::binary};
  std::string text{std::istreambuf_iterator<char>{input}, std::istreambuf_iterator<char>{}};
  text.insert(1U, "\"unknown\":null,");
  std::ofstream output{archive.path(), std::ios::binary | std::ios::trunc};
  output << text;
  output.close();

  auto loaded = load(archive.path());
  ASSERT_FALSE(loaded.has_value());
  EXPECT_EQ(loaded.error().code(), ParamArchiveErrorCode::kInvalidArchive);
}

// REQ: PARAM-025
TEST(ParameterArchive, RejectsNonArchiveInput) {
  const TemporaryArchive archive;
  std::ofstream{archive.path()} << "not an archive";
  auto loaded = load(archive.path());
  ASSERT_FALSE(loaded.has_value());
  EXPECT_EQ(loaded.error().code(), ParamArchiveErrorCode::kInvalidArchive);
}

// REQ: PARAM-025
TEST(ParameterArchive, MissingSourceReportsPersistenceFailure) {
  const TemporaryArchive archive;

  auto loaded = load(archive.path());

  ASSERT_FALSE(loaded.has_value());
  EXPECT_EQ(loaded.error().code(), ParamArchiveErrorCode::kPersistenceFailure);
  EXPECT_EQ(loaded.error().detail().token(), "PARAM_ARCHIVE_LOAD_FAILED");
}

}  // namespace
}  // namespace holoscan::params
