/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/diagnostic.hpp>
#include <holoscan/core/domain/tensor.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/tensor_contract.hpp>

#include "compile_test_graph.hpp"
#include "compiler/physical_plan_lowering_internal.hpp"
#include "core/tensor_contract_comparison.hpp"

// GTest fatal assertions establish optional preconditions that clang-tidy does not model.
// NOLINTBEGIN(bugprone-unchecked-optional-access)
namespace holoscan {
namespace {

using detail::TensorCoverageOutcome;

constexpr DLDataType kUInt8{kDLUInt, 8U, 1U};
constexpr DLDataType kUInt16{kDLUInt, 16U, 1U};
constexpr DLDataType kFloat32{kDLFloat, 32U, 1U};

constexpr std::array kImageDtypes{kUInt8, kUInt16};

// One device image form: rank 3 (HWC) or rank 4 (NHWC), 8- or 16-bit.
constexpr std::array kImageFamily{TensorAlternative{
    .representation = {.memory_kind = MemoryKind::kCudaDevice},
    .ranks = {3U, 4U},
    .dtypes = kImageDtypes,
}};

[[nodiscard]] TensorContractRecord input_contract(std::span<const TensorAlternative> forms) {
  auto normalized = detail::normalize_tensor_input_spec(TensorInputSpec{.alternatives = forms});
  EXPECT_TRUE(normalized.has_value()) << normalized.error().message;
  return normalized ? std::move(*normalized) : TensorContractRecord{};
}

[[nodiscard]] TensorContractRecord output_contract(std::span<const TensorAlternative> forms) {
  auto normalized = detail::normalize_tensor_output_spec(TensorOutputSpec{.alternatives = forms});
  EXPECT_TRUE(normalized.has_value()) << normalized.error().message;
  return normalized ? std::move(*normalized) : TensorContractRecord{};
}

[[nodiscard]] std::string input_error(const TensorInputSpec& spec) {
  auto normalized = detail::normalize_tensor_input_spec(spec);
  return normalized ? std::string{"accepted"} : std::string{normalized.error().message};
}

[[nodiscard]] detail::TensorCoverage cover(const TensorContractRecord& producer,
                                           const TensorContractRecord& consumer) {
  return detail::evaluate_tensor_coverage(detail::tensor_contract_facts(producer),
                                          detail::tensor_contract_facts(consumer));
}

[[nodiscard]] bool has_mismatch(const detail::TensorMismatches& mismatches, std::string_view field,
                                std::string_view provided, std::string_view required) {
  return std::ranges::any_of(mismatches, [&](const DiagnosticMismatch& mismatch) {
    return mismatch.field == field && mismatch.provided == provided &&
           mismatch.required == required;
  });
}

// REQ: COMPILE-114
TEST(TensorAlternatives, NormalizeEachFormAndSummarizeTheirSharedFacts) {
  constexpr std::array forms{
      TensorAlternative{
          .representation = {.memory_kind = MemoryKind::kHost, .dtype = kUInt8, .rank = 2U},
          .bounds = tensor_bounds(1024U),
      },
      TensorAlternative{
          .representation = {.memory_kind = MemoryKind::kHost, .dtype = kUInt8},
          .ranks = {3U},
          .bounds = tensor_bounds(4096U),
      },
  };
  const auto contract = input_contract(forms);

  ASSERT_EQ(contract.alternatives.size(), 2U);
  // A single listed rank normalizes to the exact rank.
  EXPECT_EQ(contract.alternatives[1].representation.rank, 3U);
  EXPECT_EQ(contract.alternatives[1].rank_mask, 0U);
  // The summary keeps shared facts and the largest bounds; differing ranks are left open.
  EXPECT_EQ(contract.representation.memory_kind, MemoryKind::kHost);
  ASSERT_TRUE(contract.representation.dtype);
  EXPECT_EQ(contract.representation.dtype->bits, 8U);
  EXPECT_FALSE(contract.representation.rank);
  EXPECT_EQ(contract.max_rank, 3U);
  EXPECT_EQ(contract.max_byte_span, 4096U);

  const auto family = input_contract(kImageFamily);
  ASSERT_EQ(family.alternatives.size(), 1U);
  EXPECT_EQ(family.alternatives[0].rank_mask, ((1U << 3U) | (1U << 4U)));
  EXPECT_EQ(family.alternatives[0].dtypes().size(), 2U);
  EXPECT_EQ(family.max_rank, 4U);
  EXPECT_FALSE(family.representation.dtype);
}

// A maximum shape sizes each element type differently, so a form listing several element types
// normalizes to one form per type, each with its own strides and byte span.
// REQ: COMPILE-114
TEST(TensorAlternatives, AShapeBoundedDtypeSetBecomesOneFormPerDtype) {
  static constexpr std::array<std::int64_t, 2U> kShape{4, 4};
  constexpr std::array shaped_family{TensorAlternative{
      .representation = {.rank = 2U},
      .dtypes = kImageDtypes,
      .bounds = tensor_bounds(TensorShapeView{kShape}),
  }};

  const auto contract = input_contract(shaped_family);

  ASSERT_EQ(contract.alternatives.size(), 2U);
  EXPECT_EQ(contract.alternatives[0].representation.dtype->bits, 8U);
  EXPECT_EQ(contract.alternatives[0].max_byte_span, 16U);
  EXPECT_EQ(contract.alternatives[0].axes[0].max_abs_stride_bytes, 4U);
  EXPECT_EQ(contract.alternatives[1].representation.dtype->bits, 16U);
  EXPECT_EQ(contract.alternatives[1].max_byte_span, 32U);
  EXPECT_EQ(contract.alternatives[1].axes[0].max_abs_stride_bytes, 8U);
  // Runtime-owned storage is sized from the larger element type.
  EXPECT_EQ(contract.max_byte_span, 32U);
}

// REQ: COMPILE-114
TEST(TensorAlternatives, RejectAmbiguousOrUnboundedDeclarations) {
  constexpr std::array one_form{TensorAlternative{.representation = {.rank = 3U}}};
  EXPECT_EQ(input_error(TensorInputSpec{.representation = {.rank = 3U}, .alternatives = one_form}),
            "GRAPH_TENSOR_ALTERNATIVES_INVALID");

  constexpr std::array exact_and_mask{
      TensorAlternative{.representation = {.rank = 3U}, .ranks = {3U, 4U}}};
  EXPECT_EQ(input_error(TensorInputSpec{.alternatives = exact_and_mask}),
            "GRAPH_TENSOR_ALTERNATIVES_INVALID");

  constexpr std::array bounded_form{
      TensorAlternative{.representation = {.rank = 3U}, .bounds = tensor_bounds(64U)}};
  EXPECT_EQ(
      input_error(TensorInputSpec{.bounds = tensor_bounds(64U), .alternatives = bounded_form}),
      "GRAPH_TENSOR_ALTERNATIVES_INVALID");

  std::vector<TensorAlternative> too_many(kMaximumTensorAlternatives + 1U,
                                          TensorAlternative{.representation = {.rank = 1U}});
  EXPECT_EQ(input_error(TensorInputSpec{.alternatives = too_many}),
            "GRAPH_TENSOR_ALTERNATIVES_INVALID");

  // Two per-axis bounds require at least two axes, so a listed rank 1 is unreachable.
  static constexpr std::array<TensorAxisBounds, 2U> kTwoAxes{
      {{.max_extent = 4U}, {.max_extent = 4U}}};
  constexpr std::array unreachable_rank{TensorAlternative{
      .ranks = {1U, 2U},
      .bounds = TensorBounds{.max_rank = 2U, .axes = kTwoAxes},
  }};
  EXPECT_EQ(input_error(TensorInputSpec{.alternatives = unreachable_rank}),
            "GRAPH_TENSOR_LOGICAL_BOUNDS_INVALID");
}

// REQ: COMPILE-114
TEST(TensorAlternatives, ProducerRanksMayBeCoveredBySeparateConsumerForms) {
  constexpr std::array consumer_forms{
      TensorAlternative{.representation = {.memory_kind = MemoryKind::kCudaDevice, .rank = 3U},
                        .dtypes = kImageDtypes},
      TensorAlternative{.representation = {.memory_kind = MemoryKind::kCudaDevice, .rank = 4U},
                        .dtypes = kImageDtypes},
  };

  EXPECT_EQ(cover(output_contract(kImageFamily), input_contract(consumer_forms)).outcome,
            TensorCoverageOutcome::kSatisfied);
  // Without the rank-4 form, a rank-4 Tensor the producer may emit is uncovered.
  const auto rank3_only =
      cover(output_contract(kImageFamily), input_contract(std::span{consumer_forms}.first(1U)));
  EXPECT_EQ(rank3_only.outcome, TensorCoverageOutcome::kIncompatible);
  EXPECT_TRUE(has_mismatch(rank3_only.incompatible, "alternative[0].rank", "4", "3"));
}

// REQ: COMPILE-114
TEST(TensorAlternatives, UncoveredProducerDtypeIsNamed) {
  constexpr std::array uint8_only{TensorAlternative{
      .representation = {.memory_kind = MemoryKind::kCudaDevice, .dtype = kUInt8},
      .ranks = {3U, 4U},
  }};

  const auto result = cover(output_contract(kImageFamily), input_contract(uint8_only));

  EXPECT_EQ(result.outcome, TensorCoverageOutcome::kIncompatible);
  EXPECT_TRUE(has_mismatch(result.incompatible, "alternative[0].dtype", "uint16", "uint8"));
  EXPECT_FALSE(has_mismatch(result.incompatible, "alternative[0].dtype", "uint8", "uint8"));
}

// Equivalent declarations give the same outcome however their forms are grouped or ordered.
// REQ: COMPILE-114
TEST(TensorAlternatives, CoverageDoesNotDependOnGrouping) {
  constexpr std::array split{
      TensorAlternative{
          .representation = {.memory_kind = MemoryKind::kCudaDevice, .dtype = kUInt16, .rank = 4U}},
      TensorAlternative{
          .representation = {.memory_kind = MemoryKind::kCudaDevice, .dtype = kUInt8, .rank = 3U}},
      TensorAlternative{
          .representation = {.memory_kind = MemoryKind::kCudaDevice, .dtype = kUInt16, .rank = 3U}},
      TensorAlternative{
          .representation = {.memory_kind = MemoryKind::kCudaDevice, .dtype = kUInt8, .rank = 4U}},
  };
  constexpr std::array by_rank{
      TensorAlternative{.representation = {.memory_kind = MemoryKind::kCudaDevice, .rank = 4U},
                        .dtypes = kImageDtypes},
      TensorAlternative{.representation = {.memory_kind = MemoryKind::kCudaDevice, .rank = 3U},
                        .dtypes = kImageDtypes},
  };
  constexpr std::array by_dtype{
      TensorAlternative{.representation = {.memory_kind = MemoryKind::kCudaDevice, .dtype = kUInt8},
                        .ranks = {3U, 4U}},
      TensorAlternative{
          .representation = {.memory_kind = MemoryKind::kCudaDevice, .dtype = kUInt16},
          .ranks = {3U, 4U}},
  };

  for (const std::span<const TensorAlternative> producer :
       {std::span<const TensorAlternative>{kImageFamily},
        std::span<const TensorAlternative>{split},
        std::span<const TensorAlternative>{by_rank},
        std::span<const TensorAlternative>{by_dtype}}) {
    for (const std::span<const TensorAlternative> consumer :
         {std::span<const TensorAlternative>{kImageFamily},
          std::span<const TensorAlternative>{split},
          std::span<const TensorAlternative>{by_rank},
          std::span<const TensorAlternative>{by_dtype}}) {
      EXPECT_EQ(cover(output_contract(producer), input_contract(consumer)).outcome,
                TensorCoverageOutcome::kSatisfied);
    }
    // Every grouping of the producer leaves the same rank-4 uint16 Tensor uncovered.
    const auto missing =
        cover(output_contract(producer), input_contract(std::span{split}.last(3U)));
    EXPECT_EQ(missing.outcome, TensorCoverageOutcome::kIncompatible);
    EXPECT_EQ(std::ranges::count_if(missing.incompatible,
                                    [](const DiagnosticMismatch& mismatch) {
                                      return mismatch.field.ends_with("dtype") &&
                                             mismatch.provided == "uint16";
                                    }),
              1);
  }
}

// REQ: COMPILE-114
TEST(TensorAlternatives, BoundedRankRangeMayBeSplitAcrossConsumerForms) {
  static constexpr std::array<TensorAxisBounds, 3U> kThreeAxes{
      {{.max_extent = 8U}, {.max_extent = 8U}, {.max_extent = 3U}}};
  const detail::TensorContractFacts rank3_or_4{.max_rank = 4U, .axes = kThreeAxes};
  constexpr std::array rank3_and_rank4{
      TensorAlternative{.representation = {.rank = 3U}},
      TensorAlternative{.representation = {.rank = 4U}},
  };
  const auto consumer = input_contract(rank3_and_rank4);

  EXPECT_EQ(
      detail::evaluate_tensor_coverage(rank3_or_4, detail::tensor_contract_facts(consumer)).outcome,
      TensorCoverageOutcome::kSatisfied);
  // A rank bound alone also admits ranks 0 through 2.
  EXPECT_EQ(detail::evaluate_tensor_coverage(detail::TensorContractFacts{.max_rank = 4U},
                                             detail::tensor_contract_facts(consumer))
                .outcome,
            TensorCoverageOutcome::kIncompatible);
}

// Every interval fact is an upper bound, so per-axis coverage is decided jointly: the corner of
// the producer's region must lie inside one consumer form.
// REQ: COMPILE-114
TEST(TensorAlternatives, AxisBoundsAreCoveredJointlyNotAxisByAxis) {
  static constexpr std::array<TensorAxisBounds, 2U> kSquare{
      {{.max_extent = 8U}, {.max_extent = 8U}}};
  static constexpr std::array<TensorAxisBounds, 2U> kTall{{{.max_extent = 8U}, {.max_extent = 4U}}};
  static constexpr std::array<TensorAxisBounds, 2U> kWide{{{.max_extent = 4U}, {.max_extent = 8U}}};
  const detail::TensorContractFacts producer{.representation = {.rank = 2U}, .axes = kSquare};
  constexpr std::array tall_or_wide{
      TensorAlternative{.representation = {.rank = 2U},
                        .bounds = TensorBounds{.max_rank = 2U, .axes = kTall}},
      TensorAlternative{.representation = {.rank = 2U},
                        .bounds = TensorBounds{.max_rank = 2U, .axes = kWide}},
  };
  const auto split = input_contract(tall_or_wide);

  // Each axis is covered by some form, but (8, 8) lies in neither.
  EXPECT_EQ(
      detail::evaluate_tensor_coverage(producer, detail::tensor_contract_facts(split)).outcome,
      TensorCoverageOutcome::kIncompatible);

  constexpr std::array with_square{
      tall_or_wide[0],
      tall_or_wide[1],
      TensorAlternative{.representation = {.rank = 2U},
                        .bounds = TensorBounds{.max_rank = 2U, .axes = kSquare}},
  };
  EXPECT_EQ(detail::evaluate_tensor_coverage(
                producer, detail::tensor_contract_facts(input_contract(with_square)))
                .outcome,
            TensorCoverageOutcome::kSatisfied);
}

// REQ: COMPILE-114
TEST(TensorAlternatives, OversizedComparisonIsACheckerLimitNeverRelaxed) {
  static constexpr std::array<DLDataType, 16U> kSixteenDtypes{{
      {kDLInt, 8U, 1U},
      {kDLInt, 16U, 1U},
      {kDLInt, 32U, 1U},
      {kDLInt, 64U, 1U},
      {kDLUInt, 8U, 1U},
      {kDLUInt, 16U, 1U},
      {kDLUInt, 32U, 1U},
      {kDLUInt, 64U, 1U},
      {kDLFloat, 16U, 1U},
      {kDLFloat, 32U, 1U},
      {kDLFloat, 64U, 1U},
      {kDLBfloat, 16U, 1U},
      {kDLComplex, 64U, 1U},
      {kDLComplex, 128U, 1U},
      {kDLBool, 8U, 1U},
      {kDLInt, 8U, 2U},
  }};
  // 16 dtypes x 17 ranks against 16 consumer forms exceeds the comparison budget.
  constexpr TensorRankSet kSeventeenRanks{
      0U, 1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U, 9U, 10U, 11U, 12U, 13U, 14U, 15U, 16U};
  constexpr std::array producer_forms{
      TensorAlternative{.ranks = kSeventeenRanks, .dtypes = kSixteenDtypes}};
  const std::vector<TensorAlternative> consumer_forms(
      16U, TensorAlternative{.ranks = kSeventeenRanks, .dtypes = kSixteenDtypes});

  const auto limited = cover(output_contract(producer_forms), input_contract(consumer_forms));
  EXPECT_EQ(limited.outcome, TensorCoverageOutcome::kCheckerLimit);

  const detail::GraphSnapshotData snapshot;
  detail::PhysicalPlanLoweringResult result;
  EXPECT_FALSE(detail::admit_tensor_coverage(result,
                                             limited,
                                             MissingEvidencePolicy::kWarn,
                                             snapshot,
                                             nullptr,
                                             nullptr,
                                             {},
                                             "/ports/2/tensor_layout",
                                             {},
                                             {}));
  ASSERT_EQ(result.errors.size(), 1U);
  EXPECT_EQ(result.errors.front().token, "PORT_CONTRACT_CHECKER_LIMIT");
  EXPECT_TRUE(result.advisories.empty());
}

// Compilation binds no CUDA device here, so graph-level cases use host memory.
constexpr std::array kHostImageFamily{TensorAlternative{
    .representation = {.memory_kind = MemoryKind::kHost},
    .ranks = {3U, 4U},
    .dtypes = kImageDtypes,
}};

class FamilySource final : public Operator<> {
 public:
  explicit FamilySource(TensorOutputSpec contract) : contract_(contract) {}

  void setup(OperatorSpec& spec) override {
    spec.output(output, "output").produces_tensor(contract_);
  }

  expected<void, Error> compute(ExecutionContext&) override { return {}; }

  Output<Tensor> output;

 private:
  TensorOutputSpec contract_;
};

class FamilySink final : public Operator<> {
 public:
  explicit FamilySink(TensorInputSpec contract) : contract_(contract) {}

  void setup(OperatorSpec& spec) override { spec.input(input, "input").expects_tensor(contract_); }

  expected<void, Error> compute(ExecutionContext&) override { return {}; }

  Input<Tensor> input;

 private:
  TensorInputSpec contract_;
};

[[nodiscard]] ExecutionPlan compile_family_edge(TensorOutputSpec producer,
                                                TensorInputSpec consumer) {
  Graph graph{"tensor-alternatives-edge"};
  test::add_compile_test_default_clock(graph);
  auto source = graph.op<FamilySource>("camera", producer);
  auto sink = graph.op<FamilySink>("resize", consumer);
  graph.add_flow(source->output, sink->input);
  return compile(graph, test::strict_port_contract_options());
}

// REQ: COMPILE-114
TEST(TensorAlternativesCompile, PassThroughFamilySatisfiesEquivalentConsumerForms) {
  static constexpr std::array kByRank{
      TensorAlternative{.representation = {.memory_kind = MemoryKind::kHost, .rank = 3U},
                        .dtypes = kImageDtypes},
      TensorAlternative{.representation = {.memory_kind = MemoryKind::kHost, .rank = 4U},
                        .dtypes = kImageDtypes},
  };

  const ExecutionPlan plan = compile_family_edge(TensorOutputSpec{.alternatives = kHostImageFamily},
                                                 TensorInputSpec{.alternatives = kByRank});

  EXPECT_TRUE(plan.ok()) << plan.json();
  EXPECT_FALSE(test::has_diagnostic(plan, "PORT_CONTRACT_UNRESOLVED"));
}

// REQ: COMPILE-114
TEST(TensorAlternativesCompile, RuntimePoolFamilyIsJudgedOnItsDeclaredForms) {
  static constexpr std::array kPooled{TensorAlternative{
      .representation = {.memory_kind = MemoryKind::kHost},
      .ranks = {3U, 4U},
      .dtypes = kImageDtypes,
      .bounds = tensor_bounds(1U << 20U),
  }};
  static constexpr std::array kUInt8Only{TensorAlternative{
      .representation = {.memory_kind = MemoryKind::kHost, .dtype = kUInt8},
      .ranks = {3U, 4U},
  }};

  const ExecutionPlan admitted = compile_family_edge(
      TensorOutputSpec{.storage = TensorOutputStorage::kRuntimePool, .alternatives = kPooled},
      TensorInputSpec{.alternatives = kPooled});
  EXPECT_TRUE(admitted.ok()) << admitted.json();

  Graph graph{"tensor-alternatives-conflict"};
  test::add_compile_test_default_clock(graph);
  auto source = graph.op<FamilySource>(
      "camera",
      TensorOutputSpec{.storage = TensorOutputStorage::kRuntimePool, .alternatives = kPooled});
  auto sink = graph.op<FamilySink>("resize", TensorInputSpec{.alternatives = kUInt8Only});
  try {
    graph.add_flow(source->output, sink->input);
    ADD_FAILURE() << "expected GRAPH_TENSOR_LAYOUT_EDGE_CONFLICT";
  } catch (const RuntimeError& error) {
    const std::string_view message = error.what();
    EXPECT_NE(message.find("GRAPH_TENSOR_LAYOUT_EDGE_CONFLICT"), std::string_view::npos) << message;
    EXPECT_NE(message.find("alternative[0].dtype: provided=uint16, required=uint8"),
              std::string_view::npos)
        << message;
  }
}

// REQ: COMPILE-114
TEST(TensorAlternativesCompile, ExactProducerSatisfiesAMatchingConsumerForm) {
  const ExecutionPlan plan = compile_family_edge(
      TensorOutputSpec{
          .representation = {.memory_kind = MemoryKind::kHost, .dtype = kUInt16, .rank = 4U}},
      TensorInputSpec{.alternatives = kHostImageFamily});

  EXPECT_TRUE(plan.ok()) << plan.json();

  // A known dtype outside every accepted form conflicts as soon as the ports are connected.
  Graph graph{"tensor-alternatives-float"};
  test::add_compile_test_default_clock(graph);
  auto source = graph.op<FamilySource>(
      "camera",
      TensorOutputSpec{
          .representation = {.memory_kind = MemoryKind::kHost, .dtype = kFloat32, .rank = 3U}});
  auto sink = graph.op<FamilySink>("resize", TensorInputSpec{.alternatives = kHostImageFamily});
  EXPECT_THROW(graph.add_flow(source->output, sink->input), RuntimeError);
}

// REQ: COMPILE-114
TEST(TensorAlternatives, OwnsHelperReturnedFamiliesAndAcceptsDirectSets) {
  const auto authored = [] {
    std::array types{dtype::kUInt8, dtype::kUInt16};
    std::array forms{TensorAlternative{
        .representation = {.memory_kind = MemoryKind::kHost}, .ranks = {3U, 4U}, .dtypes = types}};
    TensorOutputSpec owned{.alternatives = forms};
    types[0] = dtype::kFloat32;
    forms[0].dtypes = {dtype::kFloat64};
    return owned;
  }();
  const auto provided = detail::normalize_tensor_output_spec(authored);
  const auto required = detail::normalize_tensor_input_spec(
      TensorInputSpec{.representation = {.memory_kind = MemoryKind::kHost},
                      .ranks = {3U, 4U},
                      .dtypes = {dtype::kUInt8, dtype::kUInt16}});
  ASSERT_TRUE(provided);
  ASSERT_TRUE(required);
  EXPECT_EQ(cover(*provided, *required).outcome, TensorCoverageOutcome::kSatisfied);
  ASSERT_EQ(provided->alternatives.size(), 1U);
  EXPECT_EQ(provided->alternatives[0].dtypes()[0].bits, 8U);
  EXPECT_EQ(provided->alternatives[0].dtypes()[1].bits, 16U);
  EXPECT_EQ(cover(*provided, input_contract(kImageFamily)).outcome,
            TensorCoverageOutcome::kIncompatible);  // device memory is a different promise.
}

// REQ: COMPILE-114
TEST(TensorAlternatives, DirectHighRankSetsKeepBothValuesAndRejectConflictingSpellings) {
  const auto high = detail::normalize_tensor_input_spec(TensorInputSpec{.ranks = {32U, 64U}});
  ASSERT_TRUE(high);
  ASSERT_EQ(high->alternatives.size(), 2U);
  EXPECT_EQ(high->alternatives[0].representation.rank, 32U);
  EXPECT_EQ(high->alternatives[1].representation.rank, 64U);
  for (const auto& invalid :
       {TensorInputSpec{.representation = {.rank = 3U}, .ranks = {3U, 4U}},
        TensorInputSpec{.representation = {.dtype = dtype::kUInt8}, .dtypes = {dtype::kUInt8}},
        TensorInputSpec{.alternatives = {{.ranks = {3U}}}, .ranks = {3U, 4U}}}) {
    const auto result = detail::normalize_tensor_input_spec(invalid);
    ASSERT_FALSE(result);
    EXPECT_EQ(result.error().message, "GRAPH_TENSOR_ALTERNATIVES_INVALID");
  }
}

// REQ: COMPILE-114
TEST(TensorAlternatives, DirectSingletonsAreExactFactsAndRanksHaveOneDtypeSource) {
  const auto exact = detail::normalize_tensor_output_spec(
      TensorOutputSpec{.representation = {.dtype = dtype::kFloat32, .rank = 3U}});
  const auto singleton = detail::normalize_tensor_output_spec(
      TensorOutputSpec{.ranks = {3U, 3U}, .dtypes = {dtype::kFloat32, dtype::kFloat32}});
  ASSERT_TRUE(exact);
  ASSERT_TRUE(singleton);
  EXPECT_TRUE(singleton->alternatives.empty());
  EXPECT_TRUE(detail::tensor_contract_equal(*exact, *singleton));
  const auto input = detail::normalize_tensor_input_spec(
      TensorInputSpec{.ranks = {3U}, .dtypes = {dtype::kFloat32}});
  ASSERT_TRUE(input);
  EXPECT_TRUE(input->alternatives.empty());
  EXPECT_EQ(input->representation.rank, 3U);
  const auto derived = detail::normalize_tensor_output_spec_with_derivations(
      TensorOutputSpec{.ranks = {2U, 3U}}, {.dtype = true});
  ASSERT_TRUE(derived);
  ASSERT_EQ(derived->alternatives.size(), 1U);
  EXPECT_EQ(derived->alternatives[0].rank_mask, (1U << 2U) | (1U << 3U));
  EXPECT_FALSE(derived->representation.dtype);
}

// REQ: COMPILE-114
TEST(TensorAlternatives, HighRanksAreUniqueAndLowRanksShareOneForm) {
  const auto grouped =
      detail::normalize_tensor_input_spec(TensorInputSpec{.ranks = {2U, 2U, 3U, 40U, 40U}});
  ASSERT_TRUE(grouped);
  ASSERT_EQ(grouped->alternatives.size(), 2U);
  EXPECT_EQ(grouped->alternatives[0].rank_mask, (1U << 2U) | (1U << 3U));
  EXPECT_EQ(grouped->alternatives[1].representation.rank, 40U);
  std::vector<std::uint32_t> ranks;
  for (std::uint32_t rank = 0U; rank < 16U; ++rank)
    ranks.push_back(rank);
  ranks.push_back(40U);
  const auto compact = detail::normalize_tensor_input_spec(TensorInputSpec{.ranks = ranks});
  ASSERT_TRUE(compact);
  EXPECT_EQ(compact->alternatives.size(), 2U);
}

// REQ: COMPILE-114
TEST(TensorAlternatives, LaterInvalidFormsRetainTheirDiagnosticPastTheFamilyLimit) {
  std::vector<std::uint32_t> many;
  for (std::uint32_t rank = 32U; rank < 49U; ++rank)
    many.push_back(rank);
  const auto result = detail::normalize_tensor_input_spec(TensorInputSpec{
      .alternatives = {{.ranks = many},
                       {.representation = {.dtype = DLDataType{kDLUInt, 0U, 1U}}}}});
  ASSERT_FALSE(result);
  EXPECT_EQ(result.error().message, "GRAPH_TENSOR_DTYPE_INVALID");
  const auto excessive = detail::normalize_tensor_input_spec(TensorInputSpec{.ranks = many});
  ASSERT_FALSE(excessive);
  EXPECT_EQ(excessive.error().message, "GRAPH_TENSOR_ALTERNATIVES_INVALID");
}

}  // namespace
}  // namespace holoscan
// NOLINTEND(bugprone-unchecked-optional-access)
