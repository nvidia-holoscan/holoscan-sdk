/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <holoscan/core/temporal_contract_records.hpp>
#include "../../src/core/source_id_internal.hpp"

namespace holoscan::test {
namespace {

// Produces an enum value whose underlying integer lies outside every named enumerator. Used to
// simulate a byte-stream payload that typed C++ authoring cannot construct, exercising defensive
// deserialization rejection paths.
template <typename Enum>
[[nodiscard]] Enum unknown_enum() noexcept {
  using Underlying = std::underlying_type_t<Enum>;
  // Deliberately construct a defensive-deserialization case that ordinary typed authoring cannot.
  // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
  return static_cast<Enum>(std::numeric_limits<Underlying>::max());
}

// Builds the minimal valid ContractRecord used as a baseline by most tests: kAnyInput trigger
// with one trigger pin named "in". Tests take a copy and mutate it rather than building anew.
[[nodiscard]] ContractRecord any_input_contract() {
  return ContractRecord{
      .operator_name = "op",
      .origin = TemporalRecordOrigin::kAuthored,
      .trigger = TemporalRecordTriggerKind::kAnyInput,
      .trigger_pins = {{.input_name = "in",
                        .retained_pin_capacity = 2,
                        .capacity_origin = TemporalRecordBoundOrigin::kResolvedRetention,
                        .provenance = {.source = "compiler.trigger-pin", .declaration_order = 1}}},
      .provenance = {.source = "operator.contract", .declaration_order = 0},
  };
}

// Builds a canonical scalar kExact edge with a kTriggerSample reference at the given declaration
// order. Tests copy-and-mutate this record to construct non-canonical edge configurations.
[[nodiscard]] EdgeSelectionRecord exact_edge(std::string name, std::uint32_t order) {
  return EdgeSelectionRecord{
      .input_name = std::move(name),
      .selector = TemporalRecordSelectorKind::kExact,
      .cardinality = TemporalRecordCardinality::kScalar,
      .reference = {.kind = TemporalRecordReferenceKind::kTriggerSample},
      .cache_capacity = 1,
      .cache_capacity_origin = TemporalRecordBoundOrigin::kSingleSample,
      .max_selected_samples = 1,
      .max_selected_origin = TemporalRecordBoundOrigin::kSingleSample,
      .batch_mode = TemporalRecordBatchMode::kScalar,
      .missing = TemporalRecordMissingKind::kUnspecified,
      .provenance = {.source = "contract.input", .declaration_order = order},
  };
}

// REQ: CONTRACT-015
// REQ: CONTRACT-020
// REQ: CONTRACT-023
// REQ: CONTRACT-027
// REQ: CONTRACT-036
// REQ: CONTRACT-024
// REQ: CONTRACT-034
// REQ: CONTRACT-037
TEST(TemporalContractRecords, SerializationMatchesVersionedCanonicalGolden) {
  // Key setup: minimal contract with zero edges; two independent calls must produce byte-identical
  //            output, confirming that serialization is deterministic.
  const auto contract = any_input_contract();
  const std::vector<EdgeSelectionRecord> edges;

  const auto first = serialize_temporal_records(contract, edges);
  const auto second = serialize_temporal_records(contract, edges);
  ASSERT_TRUE(first.has_value()) << first.error().message;
  ASSERT_TRUE(second.has_value()) << second.error().message;
  EXPECT_EQ(*first, *second);

  // Key assertion: serialized JSON matches the pinned versioned canonical string (CONTRACT-015).
  constexpr std::string_view kExpected =
      "{\"schema\":\"holoscan.temporal-records\",\"version\":2,\"contract\":{"
      "\"version\":2,\"operator_name\":\"op\",\"origin\":\"authored\","
      "\"trigger\":\"any_input\",\"trigger_input\":\"\",\"trigger_pins\":[{"
      "\"input_name\":\"in\",\"mode\":"
      "\"accepted_arrival_identity\",\"retained_pin_capacity\":2,"
      "\"capacity_origin\":\"resolved_retention\",\"provenance\":{"
      "\"source\":\"compiler.trigger-pin\",\"declaration_order\":1}}],"
      "\"trigger_source\":0,"
      "\"source_provenance\":\"\",\"trigger_clock\":{\"default\":true,\"name\":\"\"},"
      "\"period_ns\":0,\"phase\":null,\"aligned\":null,\"window\":null,"
      "\"predicate\":null,\"max_start_delay_ns\":null,\"violation\":null,\"provenance\":{"
      "\"source\":\"operator.contract\",\"declaration_order\":0}},\"edges\":[]}";
  EXPECT_EQ(*first, kExpected);
  EXPECT_EQ(first->find("\"condition\":"), std::string::npos);
  // Operator completion is a separate physical-plan record family. A candidate count key must
  // not silently extend or version-skew the temporal-record artifact.
  EXPECT_EQ(first->find("\"count\""), std::string::npos);
}

// REQ: CONTRACT-015
// REQ: CONTRACT-036
// REQ: CONTRACT-029
// REQ: CONTRACT-037
TEST(TemporalContractRecords, PriorAggregatePrefixAndConditionPreserveVersionTwo) {
  // This pre-Condition positional aggregate prefix must continue to compile unchanged.
  const ContractRecord legacy{kTemporalRecordVersion, "legacy"};
  EXPECT_EQ(legacy.version, 2U);
  EXPECT_EQ(legacy.operator_name, "legacy");
  EXPECT_FALSE(legacy.condition);
  static_assert(static_cast<unsigned>(TemporalRecordTriggerKind::kSpin) == 6U);
  static_assert(static_cast<unsigned>(TemporalRecordTriggerKind::kPredicate) == 9U);
  static_assert(static_cast<unsigned>(TemporalRecordTriggerKind::kCondition) == 10U);
  auto condition = any_input_contract();
  condition.trigger = TemporalRecordTriggerKind::kCondition;
  condition.trigger_pins.clear();
  condition.trigger_source = detail::make_source_id(1U);
  condition.source_provenance = "operator.condition";
  condition.condition = ConditionRecord{
      .name = "ready",
      .options = {.invocation_budget = std::chrono::microseconds{1}},
      .firing = ConditionFiring::kRisingEdge,
  };
  const auto bytes = serialize_temporal_records(condition, {});
  ASSERT_TRUE(bytes) << bytes.error().message;
  EXPECT_NE(bytes->find("\"version\":2"), std::string::npos);
  EXPECT_NE(bytes->find("\"condition\":{\"name\":\"ready\""), std::string::npos);
}

// REQ: CONTRACT-015
// REQ: CONTRACT-025
TEST(TemporalContractRecords, RuntimeMultibyteTextPreservesCanonicalSerialization) {
  // Key setup: Place multibyte UTF-8 in public record identities and provenance.
  constexpr std::array suffixes{"\xC2\xA0",
                                "\xDF\xBF",
                                "\xE0\xA0\x80",
                                "\xED\x9F\xBF",
                                "\xEE\x80\x80",
                                "\xF0\x90\x80\x80",
                                "\xF4\x8F\xBF\xBF"};
  for (const auto* suffix : suffixes) {
    auto contract = any_input_contract();
    contract.operator_name = "op-";
    contract.operator_name.append(suffix);
    contract.trigger_pins[0].input_name = "in-";
    contract.trigger_pins[0].input_name.append(suffix);
    contract.provenance.source = "author-";
    contract.provenance.source.append(suffix);
    auto edge = exact_edge(contract.trigger_pins[0].input_name, 1U);
    edge.missing = TemporalRecordMissingKind::kSkip;
    const std::vector edges{std::move(edge)};

    const auto first = serialize_temporal_records(contract, edges);
    ASSERT_TRUE(first) << first.error().message;
    const auto second = serialize_temporal_records(contract, edges);
    ASSERT_TRUE(second) << second.error().message;
    // Key assertion: Equivalent records retain deterministic canonical bytes.
    EXPECT_EQ(*first, *second);
    EXPECT_NE(first->find("\"operator_name\":\"" + contract.operator_name + "\""),
              std::string::npos);
    EXPECT_NE(first->find("\"input_name\":\"" + edges[0].input_name + "\""), std::string::npos);
    EXPECT_NE(first->find("\"source\":\"" + contract.provenance.source + "\""), std::string::npos);
  }
}

// REQ: CONTRACT-015
// REQ: CONTRACT-025
TEST(TemporalContractRecords, MalformedTextRejectsWithoutContaminatingLaterSerialization) {
  // Key setup: Mutate one text field at a time while retaining a known valid record set.
  constexpr std::array malformed{std::string_view{"\xC2"},
                                 std::string_view{"\xE0\xA0"},
                                 std::string_view{"\xF0\x90\x80"},
                                 std::string_view{"\xC0\xAF"},
                                 std::string_view{"\xE0\x80\xAF"},
                                 std::string_view{"\xF0\x80\x80\xAF"},
                                 std::string_view{"\xED\xA0\x80"},
                                 std::string_view{"\xF4\x90\x80\x80"},
                                 std::string_view{"\xF5\x80\x80\x80"},
                                 std::string_view{"\x80"},
                                 std::string_view{"\xE2(\xA1"},
                                 std::string_view{"\n"},
                                 std::string_view{"\x7F"},
                                 std::string_view{"\xC2\x80"},
                                 std::string_view{"\xC2\x9B"},
                                 std::string_view{"\xC2\x9F"},
                                 std::string_view{"a\0b", 3U}};
  const auto valid_contract = any_input_contract();
  auto valid_edge = exact_edge("in", 1U);
  valid_edge.missing = TemporalRecordMissingKind::kSkip;
  const std::vector valid_edges{std::move(valid_edge)};
  const auto canonical = serialize_temporal_records(valid_contract, valid_edges);
  ASSERT_TRUE(canonical);
  for (std::size_t field = 0U; field < 3U; ++field) {
    SCOPED_TRACE(field);
    for (const auto bytes : malformed) {
      SCOPED_TRACE(testing::PrintToString(std::string{bytes}));
      auto contract = valid_contract;
      auto edges = valid_edges;
      if (field == 0U) {
        contract.operator_name.assign(bytes);
      } else if (field == 1U) {
        contract.trigger_pins[0].input_name.assign(bytes);
      } else {
        edges[0].provenance.source.assign(bytes);
      }
      const auto rejected = serialize_temporal_records(contract, edges);
      ASSERT_FALSE(rejected);
      // Key assertion: Each rejected text field leaves subsequent valid serialization unchanged.
      EXPECT_EQ(rejected.error().code, ErrorCode::kInvalidArgument);
      constexpr std::array expected_messages{
          "contract operator name must be valid UTF-8 without control characters",
          "trigger pin input name must be valid UTF-8 without control characters",
          "edge requires stable UTF-8 provenance"};
      EXPECT_EQ(rejected.error().message, expected_messages[field]);

      const auto recovered = serialize_temporal_records(valid_contract, valid_edges);
      ASSERT_TRUE(recovered);
      EXPECT_EQ(*recovered, *canonical);
    }
  }
}

// REQ: CONTRACT-015
// REQ: CONTRACT-023
// REQ: CONTRACT-027
// REQ: CONTRACT-036
// REQ: CONTRACT-037
TEST(TemporalContractRecords, RejectsLegacyVersionOneContractAndEdge) {
  auto contract = any_input_contract();
  contract.version = 1U;
  EXPECT_FALSE(validate_temporal_record(contract));
  EXPECT_FALSE(serialize_temporal_records(contract, {}));

  auto edge = exact_edge("in", 0U);
  edge.version = 1U;
  EXPECT_FALSE(validate_temporal_record(edge));
  const std::vector<EdgeSelectionRecord> edges{edge};
  EXPECT_FALSE(serialize_temporal_records(any_input_contract(), edges));
}

// REQ: CONTRACT-002
// REQ: CONTRACT-015
TEST(TemporalContractRecords, WindowRecordRetainsBoundsClosureAndOverlapSemantics) {
  auto contract = any_input_contract();
  contract.trigger = TemporalRecordTriggerKind::kWindow;
  contract.trigger_pins.clear();
  contract.trigger_input = "camera";
  contract.window = TemporalWindowRecord{
      .anchor_input = "camera",
      .wait_clock = {.is_default = false, .name = "steady"},
      .max_wait_ns = 1'000'000,
      .max_pending_windows = 4,
      .reference =
          TemporalReferenceRecord{
              .kind = TemporalRecordReferenceKind::kWindowClose,
              .clock = {.is_default = false, .name = "camera_hw"},
              .conversion = TemporalRecordConversionKind::kDirectAffine,
              .conversion_record_id = "clock-conversion/v1",
          },
  };

  auto camera = exact_edge("camera", 1);
  camera.reference.kind = TemporalRecordReferenceKind::kWindowClose;
  camera.reference.clock = {.is_default = false, .name = "camera_hw"};
  auto imu = EdgeSelectionRecord{
      .input_name = "imu",
      .selector = TemporalRecordSelectorKind::kBracketedWindow,
      .cardinality = TemporalRecordCardinality::kBatch,
      .lookbehind = 1,
      .lookahead = 2,
      .reference =
          TemporalReferenceRecord{
              .kind = TemporalRecordReferenceKind::kWindowClose,
              .clock = {.is_default = false, .name = "camera_hw"},
          },
      .cache_capacity = 16,
      .cache_capacity_origin = TemporalRecordBoundOrigin::kResolvedRetention,
      .max_selected_samples = 12,
      .max_selected_origin = TemporalRecordBoundOrigin::kSelectorMaximum,
      .batch_mode = TemporalRecordBatchMode::kNondestructiveSnapshot,
      .missing = TemporalRecordMissingKind::kSkip,
      .provenance = {.source = "contract.input", .declaration_order = 2},
  };
  // Key setup: kWindow contract with camera anchor (exact, kWindowClose reference) and a bracketed
  //            IMU edge (lookbehind=1, lookahead=2, batch snapshot, missing=kSkip).
  const std::vector edges{camera, imu};

  const auto serialized = serialize_temporal_records(contract, edges);
  ASSERT_TRUE(serialized.has_value()) << serialized.error().message;
  // Key assertion: all window closure-semantic and overlap flags appear in the output JSON.
  EXPECT_NE(serialized->find("\"previous_current_anchor_roles\":true"), std::string::npos);
  EXPECT_NE(serialized->find("\"strict_outer_samples\":true"), std::string::npos);
  EXPECT_NE(serialized->find("\"inclusive_interior\":true"), std::string::npos);
  EXPECT_NE(serialized->find("\"close_on_timeout\":true"), std::string::npos);
  EXPECT_NE(serialized->find("\"close_on_end_of_stream\":true"), std::string::npos);
  EXPECT_NE(serialized->find("\"retain_overlap\":true"), std::string::npos);
  EXPECT_NE(serialized->find("\"lookbehind\":1"), std::string::npos);
  EXPECT_NE(serialized->find("\"lookahead\":2"), std::string::npos);

  // Key assertion: setting missing=kSkip on the anchor input is a policy conflict and is rejected.
  camera.missing = TemporalRecordMissingKind::kSkip;
  const std::vector redundant_anchor_policy{camera, imu};
  EXPECT_FALSE(serialize_temporal_records(contract, redundant_anchor_policy).has_value());
}

// REQ: CONTRACT-015
TEST(TemporalContractRecords, RejectsReferenceClockThatConflictsWithTriggerCoordinate) {
  // Key setup: for each trigger kind, matching the reference clock to the trigger coordinate must
  //            succeed; any mismatch must produce an error (one positive + one negative per kind).

  // --- kClock sub-case ---
  auto clock = any_input_contract();
  clock.trigger = TemporalRecordTriggerKind::kClock;
  clock.trigger_pins.clear();
  clock.trigger_clock = {.is_default = false, .name = "schedule"};
  clock.period_ns = 1;
  auto scheduled = exact_edge("input", 1);
  scheduled.reference.kind = TemporalRecordReferenceKind::kScheduledTick;
  scheduled.reference.clock = clock.trigger_clock;
  scheduled.missing = TemporalRecordMissingKind::kSkip;
  EXPECT_TRUE(serialize_temporal_records(clock, std::vector{scheduled}).has_value());
  scheduled.reference.clock.name = "other";
  EXPECT_FALSE(serialize_temporal_records(clock, std::vector{scheduled}).has_value());

  // --- kAligned sub-case ---
  auto aligned = any_input_contract();
  aligned.trigger = TemporalRecordTriggerKind::kAligned;
  aligned.trigger_pins.clear();
  aligned.aligned = TemporalAlignedRecord{
      .member_inputs = {"first", "second"},
      .inclusive_window_ns = 1,
      .reference =
          TemporalReferenceRecord{
              .kind = TemporalRecordReferenceKind::kAlignedHigh,
              .clock = {.is_default = false, .name = "aligned"},
          },
  };
  auto first = exact_edge("first", 1);
  auto second = exact_edge("second", 2);
  first.reference = aligned.aligned->reference;
  second.reference = aligned.aligned->reference;
  EXPECT_TRUE(serialize_temporal_records(aligned, std::vector{first, second}).has_value());
  second.reference.clock.name = "other";
  EXPECT_FALSE(serialize_temporal_records(aligned, std::vector{first, second}).has_value());

  // --- kWindow sub-case ---
  auto window = any_input_contract();
  window.trigger = TemporalRecordTriggerKind::kWindow;
  window.trigger_pins.clear();
  window.trigger_input = "anchor";
  window.window = TemporalWindowRecord{
      .anchor_input = "anchor",
      .wait_clock = {.is_default = false, .name = "steady"},
      .max_wait_ns = 1,
      .max_pending_windows = 1,
      .reference =
          TemporalReferenceRecord{
              .kind = TemporalRecordReferenceKind::kWindowClose,
              .clock = {.is_default = false, .name = "camera"},
          },
  };
  auto anchor = exact_edge("anchor", 1);
  anchor.reference = window.window->reference;
  auto bracketed = EdgeSelectionRecord{
      .input_name = "samples",
      .selector = TemporalRecordSelectorKind::kBracketedWindow,
      .cardinality = TemporalRecordCardinality::kBatch,
      .lookbehind = 1,
      .lookahead = 1,
      .reference = window.window->reference,
      .cache_capacity = 4,
      .cache_capacity_origin = TemporalRecordBoundOrigin::kResolvedRetention,
      .max_selected_samples = 4,
      .max_selected_origin = TemporalRecordBoundOrigin::kSelectorMaximum,
      .batch_mode = TemporalRecordBatchMode::kNondestructiveSnapshot,
      .missing = TemporalRecordMissingKind::kSkip,
      .provenance = {.source = "contract.input", .declaration_order = 2},
  };
  EXPECT_TRUE(serialize_temporal_records(window, std::vector{anchor, bracketed}).has_value());
  bracketed.reference.clock.name = "other";
  EXPECT_FALSE(serialize_temporal_records(window, std::vector{anchor, bracketed}).has_value());

  // --- kPredicate sub-case ---
  auto predicate = any_input_contract();
  predicate.trigger = TemporalRecordTriggerKind::kPredicate;
  predicate.trigger_pins.clear();
  predicate.trigger_input = "driver";
  predicate.predicate = TemporalPredicateRecord{
      .record_id = "op/predicate/0",
      .identity = "ready",
      .source = TemporalPredicateSourceKind::kInputUpdate,
      .driver_input = "driver",
      .additional_inputs = {{.input_name = "context"}},
      .callable =
          TemporalPredicateCallableRecord{
              .kind = PredicateCallableKind::kStaticFunction,
              .implementation_fingerprint = "sha256:callable",
              .build_evidence = "package-evidence/v1",
              .size_bytes = 1,
              .alignment_bytes = 1,
          },
  };
  auto driver = exact_edge("driver", 1);
  auto context = exact_edge("context", 2);
  driver.reference.kind = TemporalRecordReferenceKind::kPredicateDriver;
  driver.reference.clock = {.is_default = false, .name = "driver"};
  context.reference = driver.reference;
  context.missing = TemporalRecordMissingKind::kSkip;
  EXPECT_TRUE(serialize_temporal_records(predicate, std::vector{driver, context}).has_value());
  context.reference.clock.name = "other";
  EXPECT_FALSE(serialize_temporal_records(predicate, std::vector{driver, context}).has_value());
}

// REQ: CONTRACT-015
TEST(TemporalContractRecords, RejectsPredicateTickAndDirectAffineClockConflicts) {
  auto predicate = any_input_contract();
  predicate.trigger = TemporalRecordTriggerKind::kPredicate;
  predicate.trigger_pins.clear();
  predicate.predicate = TemporalPredicateRecord{
      .record_id = "op/predicate/clock",
      .identity = "periodic_ready",
      .source = TemporalPredicateSourceKind::kClock,
      .clock = {.is_default = false, .name = "predicate-clock"},
      .period_ns = 1,
      .additional_inputs = {{.input_name = "context"}},
      .callable =
          TemporalPredicateCallableRecord{
              .kind = PredicateCallableKind::kStaticFunction,
              .implementation_fingerprint = "sha256:clock-callable",
              .build_evidence = "package-evidence/v1",
              .size_bytes = 1,
              .alignment_bytes = 1,
          },
  };
  auto context = exact_edge("context", 1);
  context.reference.kind = TemporalRecordReferenceKind::kPredicateTick;
  context.reference.clock = predicate.predicate->clock;
  context.missing = TemporalRecordMissingKind::kSkip;
  EXPECT_TRUE(serialize_temporal_records(predicate, std::vector{context}).has_value());
  context.reference.clock.name = "other";
  EXPECT_FALSE(serialize_temporal_records(predicate, std::vector{context}).has_value());

  auto clock = any_input_contract();
  clock.trigger = TemporalRecordTriggerKind::kClock;
  clock.trigger_pins.clear();
  clock.trigger_clock = {.is_default = false, .name = "schedule"};
  clock.period_ns = 1;
  auto converted = exact_edge("converted", 1);
  converted.reference = {
      .kind = TemporalRecordReferenceKind::kScheduledTick,
      .clock = clock.trigger_clock,
      .conversion = TemporalRecordConversionKind::kDirectAffine,
      .conversion_record_id = "conversion/input-to-schedule",
  };
  converted.missing = TemporalRecordMissingKind::kSkip;
  EXPECT_TRUE(serialize_temporal_records(clock, std::vector{converted}).has_value());
  converted.reference.clock.name = "other";
  EXPECT_FALSE(serialize_temporal_records(clock, std::vector{converted}).has_value());
}

// REQ: CONTRACT-010
// REQ: CONTRACT-015
TEST(TemporalContractRecords, PredicateRecordContainsMetadataButNoCallableOrTypeAddress) {
  auto contract = any_input_contract();
  contract.trigger = TemporalRecordTriggerKind::kPredicate;
  contract.trigger_pins.clear();
  contract.trigger_input = "temperature";
  contract.predicate = TemporalPredicateRecord{
      .record_id = "op/predicate/0",
      .identity = "thermal_trip",
      .scope = TemporalPredicateScope::kOperatorLocal,
      .source = TemporalPredicateSourceKind::kInputUpdate,
      .driver_input = "temperature",
      .additional_inputs = {{.input_name = "pressure"}},
      .firing = PredicateFiring::kOnFalseToTrue,
      .callable =
          TemporalPredicateCallableRecord{
              .kind = PredicateCallableKind::kInlineFunctor,
              .implementation_fingerprint = "sha256:callable",
              .build_evidence = "package-evidence/v1",
              .size_bytes = 16,
              .alignment_bytes = 8,
              .no_dynamic_allocation = true,
              .bounded_call = true,
              .is_noexcept = true,
              .owned_lifetime = true,
          },
      .state =
          TemporalPredicateStateRecord{
              .present = true,
              .size_bytes = 8,
              .alignment_bytes = 8,
              .max_bytes = 8,
              .schema = "thermal-state/v1",
          },
      .replay = TemporalPredicateReplayKind::kLocalGraphExecReevaluation,
  };

  auto temperature = exact_edge("temperature", 1);
  temperature.reference.kind = TemporalRecordReferenceKind::kPredicateDriver;
  auto pressure = exact_edge("pressure", 2);
  pressure.reference.kind = TemporalRecordReferenceKind::kPredicateDriver;
  pressure.missing = TemporalRecordMissingKind::kSkip;
  const std::vector edges{temperature, pressure};

  const auto serialized = serialize_temporal_records(contract, edges);
  ASSERT_TRUE(serialized.has_value()) << serialized.error().message;
  EXPECT_NE(serialized->find("\"local_graph_exec_reevaluation\""), std::string::npos);
  EXPECT_NE(serialized->find("\"reset_events_v1\""), std::string::npos);
  EXPECT_EQ(serialized->find("payload_type_key"), std::string::npos);
  EXPECT_EQ(serialized->find("0x"), std::string::npos);
}

// REQ: CONTRACT-010
// REQ: CONTRACT-015
TEST(TemporalContractRecords, RejectsPredicateEdgesWithNoncanonicalSelectionSemantics) {
  auto contract = any_input_contract();
  contract.trigger = TemporalRecordTriggerKind::kPredicate;
  contract.trigger_pins.clear();
  contract.trigger_input = "driver";
  contract.predicate = TemporalPredicateRecord{
      .record_id = "op/predicate/0",
      .identity = "ready",
      .source = TemporalPredicateSourceKind::kInputUpdate,
      .driver_input = "driver",
      .additional_inputs = {{.input_name = "context"}},
      .callable =
          TemporalPredicateCallableRecord{
              .kind = PredicateCallableKind::kStaticFunction,
              .implementation_fingerprint = "sha256:callable",
              .build_evidence = "package-evidence/v1",
              .size_bytes = 1,
              .alignment_bytes = 1,
          },
  };
  auto driver = exact_edge("driver", 1);
  auto context = exact_edge("context", 2);
  driver.reference.kind = TemporalRecordReferenceKind::kPredicateDriver;
  context.reference.kind = TemporalRecordReferenceKind::kPredicateDriver;
  context.missing = TemporalRecordMissingKind::kSkip;
  const std::vector valid_edges{driver, context};
  EXPECT_TRUE(serialize_temporal_records(contract, valid_edges).has_value());

  auto compute_only = exact_edge("compute", 3);
  compute_only.reference.kind = TemporalRecordReferenceKind::kPredicateDriver;
  EXPECT_FALSE(
      serialize_temporal_records(contract, std::vector{driver, context, compute_only}).has_value());
  compute_only.missing = TemporalRecordMissingKind::kSkip;
  EXPECT_TRUE(
      serialize_temporal_records(contract, std::vector{driver, context, compute_only}).has_value());

  context.missing = TemporalRecordMissingKind::kUnspecified;
  const std::vector missing_policy_absent{driver, context};
  EXPECT_FALSE(serialize_temporal_records(contract, missing_policy_absent).has_value());

  driver.selector = TemporalRecordSelectorKind::kLatestWithin;
  driver.max_age_ns = 1;
  context.missing = TemporalRecordMissingKind::kSkip;
  const std::vector nonexact_driver{driver, context};
  EXPECT_FALSE(serialize_temporal_records(contract, nonexact_driver).has_value());
}

// REQ: CONTRACT-002
// REQ: CONTRACT-015
TEST(TemporalContractRecords, RejectsUnknownEnumsInvalidBoundsAndNoncanonicalOrder) {
  // Key setup: each sub-case injects exactly one structural violation; all must independently fail.
  auto contract = any_input_contract();
  contract.trigger = unknown_enum<TemporalRecordTriggerKind>();
  EXPECT_FALSE(validate_temporal_record(contract).has_value());

  contract = any_input_contract();
  auto edge = exact_edge("in", 1);
  edge.selector = unknown_enum<TemporalRecordSelectorKind>();
  EXPECT_FALSE(validate_temporal_record(edge).has_value());

  edge = exact_edge("in", 1);
  edge.reference.conversion = unknown_enum<TemporalRecordConversionKind>();
  EXPECT_FALSE(validate_temporal_record(edge).has_value());

  edge = exact_edge("in", 1);
  edge.cache_capacity = 0;
  EXPECT_FALSE(validate_temporal_record(edge).has_value());

  edge = exact_edge("in", 1);
  edge.reference.kind = unknown_enum<TemporalRecordReferenceKind>();
  EXPECT_FALSE(validate_temporal_record(edge).has_value());

  edge = exact_edge("in", 1);
  edge.selector = TemporalRecordSelectorKind::kLatestWithin;
  edge.max_age_ns = 1;
  edge.max_selected_origin = TemporalRecordBoundOrigin::kSelectorMaximum;
  EXPECT_FALSE(validate_temporal_record(edge).has_value());

  contract = any_input_contract();
  contract.trigger_clock = {.is_default = false, .name = "irrelevant"};
  EXPECT_FALSE(validate_temporal_record(contract).has_value());

  contract = any_input_contract();
  contract.trigger = TemporalRecordTriggerKind::kPredicate;
  contract.trigger_pins.clear();
  contract.trigger_input = "temperature";
  contract.predicate = TemporalPredicateRecord{
      .record_id = "op/predicate/0",
      .identity = "thermal_trip",
      .source = TemporalPredicateSourceKind::kInputUpdate,
      .driver_input = "temperature",
      .callable =
          TemporalPredicateCallableRecord{
              .kind = unknown_enum<PredicateCallableKind>(),
              .implementation_fingerprint = "sha256:callable",
              .build_evidence = "package-evidence/v1",
              .size_bytes = 8,
              .alignment_bytes = 8,
          },
  };
  EXPECT_FALSE(validate_temporal_record(contract).has_value());

  edge = EdgeSelectionRecord{
      .input_name = "windowed",
      .selector = TemporalRecordSelectorKind::kBracketedWindow,
      .cardinality = TemporalRecordCardinality::kBatch,
      .lookbehind = std::numeric_limits<std::uint32_t>::max(),
      .lookahead = std::numeric_limits<std::uint32_t>::max(),
      .cache_capacity = std::numeric_limits<std::uint32_t>::max(),
      .cache_capacity_origin = TemporalRecordBoundOrigin::kResolvedRetention,
      .max_selected_samples = std::numeric_limits<std::uint32_t>::max(),
      .max_selected_origin = TemporalRecordBoundOrigin::kSelectorMaximum,
      .batch_mode = TemporalRecordBatchMode::kNondestructiveSnapshot,
      .missing = TemporalRecordMissingKind::kSkip,
      .provenance = {.source = "contract.input", .declaration_order = 1},
  };
  EXPECT_FALSE(validate_temporal_record(edge).has_value());

  // Key assertion: edges with non-ascending declaration_order are rejected (canonical order rule).
  contract = any_input_contract();
  const std::vector out_of_order{exact_edge("first", 2), exact_edge("second", 1)};
  EXPECT_FALSE(serialize_temporal_records(contract, out_of_order).has_value());
}

// REQ: CONTRACT-015
TEST(TemporalContractRecords, TriggerPinsAreCanonicalBoundedArrivalIdentityRecords) {
  auto contract = any_input_contract();
  EXPECT_TRUE(validate_temporal_record(contract).has_value());

  contract.trigger_pins.clear();
  EXPECT_FALSE(validate_temporal_record(contract).has_value());

  contract = any_input_contract();
  contract.trigger_pins.front().retained_pin_capacity = 0U;
  EXPECT_FALSE(validate_temporal_record(contract).has_value());

  contract = any_input_contract();
  contract.trigger_pins.push_back(contract.trigger_pins.front());
  contract.trigger_pins.back().provenance.declaration_order = 2U;
  EXPECT_FALSE(validate_temporal_record(contract).has_value());

  contract = any_input_contract();
  contract.trigger = TemporalRecordTriggerKind::kEach;
  contract.trigger_input = "in";
  EXPECT_TRUE(validate_temporal_record(contract).has_value());

  contract.trigger_input = "other";
  EXPECT_FALSE(validate_temporal_record(contract).has_value());

  contract = any_input_contract();
  contract.trigger = TemporalRecordTriggerKind::kClock;
  contract.trigger_pins.clear();
  contract.period_ns = 1U;
  EXPECT_TRUE(validate_temporal_record(contract).has_value());
  contract.trigger_pins = any_input_contract().trigger_pins;
  EXPECT_FALSE(validate_temporal_record(contract).has_value());
}

// REQ: CONTRACT-015
TEST(TemporalContractRecords, PresenceSetRequiresMissingOnlyForFailureCapableEdges) {
  auto clock = any_input_contract();
  clock.trigger = TemporalRecordTriggerKind::kClock;
  clock.trigger_pins.clear();
  clock.period_ns = 1;

  auto ordinary = exact_edge("ordinary", 1);
  ordinary.reference.kind = TemporalRecordReferenceKind::kScheduledTick;
  EXPECT_FALSE(serialize_temporal_records(clock, std::vector{ordinary}).has_value());
  ordinary.missing = TemporalRecordMissingKind::kSkip;
  EXPECT_TRUE(serialize_temporal_records(clock, std::vector{ordinary}).has_value());

  const EdgeSelectionRecord drain{
      .input_name = "batch",
      .selector = TemporalRecordSelectorKind::kDrainAll,
      .cardinality = TemporalRecordCardinality::kBatch,
      .reference = {.kind = TemporalRecordReferenceKind::kScheduledTick},
      .cache_capacity = 4,
      .cache_capacity_origin = TemporalRecordBoundOrigin::kResolvedRetention,
      .max_selected_samples = 4,
      .max_selected_origin = TemporalRecordBoundOrigin::kResolvedRetention,
      .batch_mode = TemporalRecordBatchMode::kConsumeOnAcceptance,
      .provenance = {.source = "contract.input", .declaration_order = 1},
  };
  EXPECT_TRUE(serialize_temporal_records(clock, std::vector{drain}).has_value());

  auto aligned = any_input_contract();
  aligned.trigger = TemporalRecordTriggerKind::kAligned;
  aligned.trigger_pins.clear();
  aligned.aligned = TemporalAlignedRecord{
      .member_inputs = {"first", "second"},
      .inclusive_window_ns = 1,
  };
  auto first = exact_edge("first", 1);
  auto second = exact_edge("second", 2);
  auto extra = exact_edge("extra", 3);
  first.reference.kind = TemporalRecordReferenceKind::kAlignedHigh;
  second.reference.kind = TemporalRecordReferenceKind::kAlignedHigh;
  extra.reference.kind = TemporalRecordReferenceKind::kAlignedHigh;
  EXPECT_FALSE(serialize_temporal_records(aligned, std::vector{first, second, extra}).has_value());
  extra.missing = TemporalRecordMissingKind::kSafeDefault;
  EXPECT_TRUE(serialize_temporal_records(aligned, std::vector{first, second, extra}).has_value());
}

// REQ: CONTRACT-015
TEST(TemporalContractRecords, ConditionRecordsRejectMalformedClosedShapes) {
  using namespace std::chrono_literals;
  auto baseline = any_input_contract();
  baseline.trigger = TemporalRecordTriggerKind::kCondition;
  baseline.trigger_pins.clear();
  baseline.trigger_source = detail::make_source_id(1U);
  baseline.source_provenance = "operator.contract";
  baseline.condition = ConditionRecord{
      .name = "ready",
      .options = {.poll_period = 1ms, .invocation_budget = 1us},
      .firing = ConditionFiring::kRisingEdge,
  };

  // Operator member, resource member and external flag are three distinct closed shapes.
  // Rising-edge zero and both valid period representations must survive serialization.
  for (const unsigned receiver : {0U, 1U, 2U}) {
    for (const auto firing : {ConditionFiring::kRisingEdge, ConditionFiring::kLevelTriggered}) {
      for (const bool declared_period : {false, true}) {
        auto valid = baseline;
        if (receiver == 1U) {
          valid.condition->resource = "backend";
          valid.condition->resource_type = "holoscan.test.RecordBackend";
        }
        valid.condition->external_flag = receiver == 2U;
        valid.condition->firing = firing;
        if (!declared_period) {
          valid.condition->options.poll_period.reset();
        }
        const auto checked = validate_temporal_record(valid);
        ASSERT_TRUE(checked) << checked.error().message;
        const auto serialized = serialize_temporal_records(valid, {});
        ASSERT_TRUE(serialized) << serialized.error().message;
        EXPECT_NE(serialized->find("\"source_provenance\":\"operator.contract\""),
                  std::string::npos);
      }
    }
  }

  const auto expect_rejection = [&](std::string_view label, auto mutate) {
    SCOPED_TRACE(label);
    auto candidate = baseline;
    mutate(candidate);
    const auto checked = validate_temporal_record(candidate);
    EXPECT_FALSE(checked);
    if (!checked) {
      EXPECT_EQ(checked.error().code, ErrorCode::kInvalidArgument);
    }
    EXPECT_FALSE(serialize_temporal_records(candidate, {}));
  };
  expect_rejection("missing Condition", [](auto& row) { row.condition.reset(); });
  expect_rejection("spurious Condition",
                   [](auto& row) { row.trigger = TemporalRecordTriggerKind::kNotified; });
  expect_rejection("unknown firing",
                   [](auto& row) { row.condition->firing = unknown_enum<ConditionFiring>(); });
  expect_rejection("invalid budget",
                   [](auto& row) { row.condition->options.invocation_budget = 0ns; });
  expect_rejection("invalid period", [](auto& row) { row.condition->options.poll_period = 0ns; });
  expect_rejection("invalid overrun limit",
                   [](auto& row) { row.condition->options.max_consecutive_overruns = 0U; });
  expect_rejection("missing name", [](auto& row) { row.condition->name.clear(); });
  expect_rejection("invalid version", [](auto& row) { row.version = 0U; });
  expect_rejection("missing source", [](auto& row) { row.trigger_source = {}; });
  expect_rejection("missing source provenance", [](auto& row) { row.source_provenance.clear(); });
  expect_rejection("missing contract provenance", [](auto& row) { row.provenance.source.clear(); });
  expect_rejection("resource without type", [](auto& row) { row.condition->resource = "backend"; });
  expect_rejection("type without resource",
                   [](auto& row) { row.condition->resource_type = "holoscan.test.RecordBackend"; });
  expect_rejection("flag with resource", [](auto& row) {
    row.condition->resource = "backend";
    row.condition->resource_type = "holoscan.test.RecordBackend";
    row.condition->external_flag = true;
  });
}

// REQ: CONTRACT-025
TEST(TemporalContractRecords, ConditionIdentitiesRejectC1AndPreserveValidUtf8) {
  using namespace std::chrono_literals;
  auto baseline = any_input_contract();
  baseline.trigger = TemporalRecordTriggerKind::kCondition;
  baseline.trigger_pins.clear();
  baseline.trigger_source = detail::make_source_id(1U);
  baseline.source_provenance = "operator.contract";
  baseline.condition = ConditionRecord{
      .name = "ready",
      .options = {.poll_period = 1ms, .invocation_budget = 1us},
      .firing = ConditionFiring::kRisingEdge,
      .resource = "backend",
      .resource_type = "holoscan.test.RecordBackend",
  };
  ASSERT_TRUE(validate_temporal_record(baseline));
  const auto canonical = serialize_temporal_records(baseline, {});
  ASSERT_TRUE(canonical) << canonical.error().message;
  constexpr std::array fields{
      &ConditionRecord::name, &ConditionRecord::resource, &ConditionRecord::resource_type};
  for (unsigned code_point = 0x80U; code_point <= 0x9fU; ++code_point) {
    SCOPED_TRACE(code_point);
    for (std::size_t field = 0; field < fields.size(); ++field) {
      SCOPED_TRACE(field);
      auto invalid = baseline;
      invalid.condition.value().*fields[field] = std::string("before-") + static_cast<char>(0xc2U) +
                                                 static_cast<char>(code_point) + "-after";
      const auto checked = validate_temporal_record(invalid);
      EXPECT_FALSE(checked);
      if (!checked) {
        EXPECT_EQ(checked.error().code, ErrorCode::kInvalidArgument);
      }
      const auto serialized = serialize_temporal_records(invalid, {});
      EXPECT_FALSE(serialized);
      if (!serialized) {
        EXPECT_EQ(serialized.error().code, ErrorCode::kInvalidArgument);
      }
    }
  }
  for (const std::string_view identity : {"ready-~",
                                          "ready-\xc2\xa0",
                                          "ready-\xc3\xa9",
                                          "ready-\xe2\x82\xac",
                                          "ready-\xf0\x9f\x98\x80"}) {
    for (const auto field : fields) {
      auto valid = baseline;
      valid.condition.value().*field = identity;
      ASSERT_TRUE(validate_temporal_record(valid));
      const auto serialized = serialize_temporal_records(valid, {});
      ASSERT_TRUE(serialized) << serialized.error().message;
      EXPECT_NE(serialized.value().find(identity), std::string::npos);
    }
  }
  const auto recovered = serialize_temporal_records(baseline, {});
  ASSERT_TRUE(recovered) << recovered.error().message;
  EXPECT_EQ(recovered.value(), canonical.value());
}

}  // namespace
// REQ: CONTRACT-015
// REQ: CONTRACT-015
// REQ: CONTRACT-029
TEST(TemporalContractRecords, SpinAndConditionRetainDistinctClosedRecordShapes) {
  using namespace std::chrono_literals;
  auto spin = any_input_contract();
  spin.trigger = TemporalRecordTriggerKind::kSpin;
  spin.trigger_pins.clear();
  spin.trigger_source = detail::make_source_id(1U);
  spin.source_provenance = "operator.spin";
  ASSERT_TRUE(validate_temporal_record(spin));
  const auto first = serialize_temporal_records(spin, {});
  const auto second = serialize_temporal_records(spin, {});
  ASSERT_TRUE(first);
  ASSERT_TRUE(second);
  EXPECT_EQ(*first, *second);
  EXPECT_NE(first->find("\"trigger\":\"spin\""), std::string::npos);

  auto condition = spin;
  condition.trigger = TemporalRecordTriggerKind::kCondition;
  condition.condition = ConditionRecord{
      .name = "ready",
      .options = {.poll_period = 1ms, .invocation_budget = 1us},
      .firing = ConditionFiring::kRisingEdge,
  };
  ASSERT_TRUE(validate_temporal_record(condition));
  ASSERT_TRUE(serialize_temporal_records(condition, {}));
  const auto expect_rejection = [](const ContractRecord& candidate) {
    const auto checked = validate_temporal_record(candidate);
    EXPECT_FALSE(checked);
    if (!checked) {
      EXPECT_EQ(checked.error().code, ErrorCode::kInvalidArgument);
    }
    EXPECT_FALSE(serialize_temporal_records(candidate, {}));
  };
  auto mixed = condition;
  mixed.trigger = TemporalRecordTriggerKind::kSpin;
  expect_rejection(mixed);
  mixed = spin;
  mixed.trigger = TemporalRecordTriggerKind::kCondition;
  expect_rejection(mixed);
  mixed = spin;
  mixed.trigger_input = "not-a-Spin-input";
  expect_rejection(mixed);
  mixed = spin;
  mixed.period_ns = 1;
  expect_rejection(mixed);
  mixed = spin;
  mixed.phase = TimePoint{1, ClockId{1U}};
  expect_rejection(mixed);
  mixed = spin;
  mixed.trigger_clock = {.is_default = false, .name = "not-a-Spin-trigger-clock"};
  expect_rejection(mixed);
  mixed = spin;
  mixed.operator_name.clear();
  expect_rejection(mixed);
  mixed = spin;
  mixed.trigger_source = {};
  expect_rejection(mixed);
  mixed = spin;
  mixed.source_provenance.clear();
  expect_rejection(mixed);
  mixed = spin;
  mixed.trigger = unknown_enum<TemporalRecordTriggerKind>();
  expect_rejection(mixed);
}

}  // namespace holoscan::test
