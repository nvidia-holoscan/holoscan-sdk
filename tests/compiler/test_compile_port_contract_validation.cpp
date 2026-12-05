/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>

#include <gtest/gtest.h>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/diagnostic.hpp>
#include <holoscan/core/domain/tensor.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/schema/flatbuffer_schema_package.hpp>
#include <holoscan/sensor_io/sensor_schema_package.hpp>

#include "compile_test_graph.hpp"
#include "compiler/physical_plan_lowering_internal.hpp"
#include "core/tensor_contract_comparison.hpp"

// GTest fatal assertions establish optional preconditions that clang-tidy does not model.
// NOLINTBEGIN(bugprone-unchecked-optional-access)
namespace holoscan {
namespace {

constexpr DLDataType kInt16{kDLInt, 16U, 1U};
constexpr DLDataType kUInt8{kDLUInt, 8U, 1U};
constexpr DLDataType kFloat32{kDLFloat, 32U, 1U};

// The exact contract NonMaximumSuppressionOp places on its score input.
constexpr TensorRepresentation kScores{
    .memory_kind = MemoryKind::kHost,
    .dtype = kInt16,
    .rank = 3U,
};

[[nodiscard]] bool has_mismatch(const detail::TensorMismatches& mismatches, std::string_view field,
                                std::string_view provided, std::string_view required) {
  return std::ranges::any_of(mismatches, [&](const DiagnosticMismatch& mismatch) {
    return mismatch.field == field && mismatch.provided == provided &&
           mismatch.required == required;
  });
}

[[nodiscard]] detail::TensorCoverage cover(const detail::TensorContractFacts& producer,
                                           const detail::TensorContractFacts& consumer) {
  return detail::evaluate_tensor_coverage(producer, consumer);
}

// REQ: COMPILE-113
TEST(TensorContractCoverage, ExactProducerFactsSatisfyEqualOrLooserRequirements) {
  const detail::TensorContractFacts producer{.representation = kScores, .max_byte_span = 4096U};

  EXPECT_EQ(cover(producer, {.representation = kScores}).outcome,
            detail::TensorCoverageOutcome::kSatisfied);
  EXPECT_EQ(cover(producer, {.max_rank = 4U, .max_byte_span = 8192U}).outcome,
            detail::TensorCoverageOutcome::kSatisfied);
  // An omitted consumer fact places no obligation, even when the producer omits it too.
  EXPECT_EQ(cover({}, {}).outcome, detail::TensorCoverageOutcome::kSatisfied);
  EXPECT_EQ(detail::evaluate_tensor_coverage(std::nullopt, std::nullopt).outcome,
            detail::TensorCoverageOutcome::kSatisfied);
}

// REQ: COMPILE-113
TEST(TensorContractCoverage, MissingProducerFactIsUnresolvedNotSatisfied) {
  const auto result = cover({.representation = {.memory_kind = MemoryKind::kHost}},
                            {.representation = kScores, .max_byte_span = 4096U});

  EXPECT_EQ(result.outcome, detail::TensorCoverageOutcome::kUnresolved);
  EXPECT_TRUE(result.incompatible.empty());
  EXPECT_TRUE(has_mismatch(result.unresolved, "dtype", "unspecified", "int16"));
  EXPECT_TRUE(has_mismatch(result.unresolved, "rank", "unspecified", "3"));
  EXPECT_TRUE(has_mismatch(result.unresolved, "max_byte_span", "unspecified", "4096"));
  // An unknown memory kind is never evidence for a concrete requirement.
  EXPECT_EQ(cover({.representation = {.memory_kind = MemoryKind::kUnknown}},
                  {.representation = {.memory_kind = MemoryKind::kHost}})
                .outcome,
            detail::TensorCoverageOutcome::kUnresolved);
}

// REQ: COMPILE-113
TEST(TensorContractCoverage, KnownConflictIsIncompatibleEvenWithOtherFactsMissing) {
  const auto result = cover({.representation = {.dtype = kFloat32}}, {.representation = kScores});

  EXPECT_EQ(result.outcome, detail::TensorCoverageOutcome::kIncompatible);
  EXPECT_TRUE(has_mismatch(result.incompatible, "dtype", "float32", "int16"));
  // The missing memory kind and rank are still reported, after the conflict.
  EXPECT_TRUE(has_mismatch(result.unresolved, "rank", "unspecified", "3"));
  const auto all = result.mismatches();
  ASSERT_FALSE(all.empty());
  EXPECT_EQ(all.front().field, "dtype");
}

// REQ: COMPILE-113
TEST(TensorContractCoverage, RankIntervalMustLieInsideTheRequirement) {
  const auto incompatible = detail::TensorCoverageOutcome::kIncompatible;
  const auto satisfied = detail::TensorCoverageOutcome::kSatisfied;
  const detail::TensorContractFacts rank3{.representation = {.rank = 3U}};
  const detail::TensorContractFacts rank_up_to4{.max_rank = 4U};

  EXPECT_EQ(cover(rank3, {.max_rank = 4U}).outcome, satisfied);
  EXPECT_EQ(cover({.representation = {.rank = 4U}}, rank3).outcome, incompatible);
  // A rank bound admits ranks the exact requirement rejects; it is not an exact rank.
  const auto bounded = cover(rank_up_to4, rank3);
  EXPECT_EQ(bounded.outcome, incompatible);
  EXPECT_TRUE(has_mismatch(bounded.incompatible, "rank", "0..4", "3"));
  // A producer whose lowest possible rank already exceeds the requirement needs no upper bound.
  const std::array<TensorAxisBounds, 4U> four_axes{};
  EXPECT_EQ(cover({.axes = four_axes}, rank3).outcome, incompatible);
  EXPECT_EQ(cover({.axes = four_axes}, {.max_rank = 2U}).outcome, incompatible);
}

// REQ: COMPILE-113
TEST(TensorContractCoverage, ConsumerAxisBoundsRequireProducerAxisEvidence) {
  const std::array<TensorAxisBounds, 2U> required{{
      {.max_extent = 480U, .max_abs_stride_bytes = 1920U},
      {.max_extent = 640U, .max_abs_stride_bytes = 3U},
  }};
  const std::array<TensorAxisBounds, 2U> smaller{{
      {.max_extent = 240U, .max_abs_stride_bytes = 960U},
      {.max_extent = 320U, .max_abs_stride_bytes = 3U},
  }};
  const std::array<TensorAxisBounds, 2U> larger{{
      {.max_extent = 960U, .max_abs_stride_bytes = 3840U},
      {.max_extent = 640U, .max_abs_stride_bytes = 3U},
  }};
  const detail::TensorContractFacts consumer{.max_rank = 2U, .axes = required};

  EXPECT_EQ(cover({.representation = {.rank = 2U}, .axes = smaller}, consumer).outcome,
            detail::TensorCoverageOutcome::kSatisfied);
  const auto conflict = cover({.representation = {.rank = 2U}, .axes = larger}, consumer);
  EXPECT_EQ(conflict.outcome, detail::TensorCoverageOutcome::kIncompatible);
  EXPECT_TRUE(has_mismatch(conflict.incompatible, "axes[0].max_extent", "960", "480"));

  // An exact rank without extents states nothing about the size of each axis.
  const auto unbounded = cover({.representation = {.rank = 2U}}, consumer);
  EXPECT_EQ(unbounded.outcome, detail::TensorCoverageOutcome::kUnresolved);
  EXPECT_TRUE(has_mismatch(unbounded.unresolved, "axes[1].max_extent", "unspecified", "640"));
}

// REQ: COMPILE-113
TEST(TensorContractCoverage, MigrationPolicyRelaxesOnlyMissingEvidence) {
  const detail::GraphSnapshotData snapshot;
  const auto admit = [&](const detail::TensorCoverage& coverage, MissingEvidencePolicy policy) {
    detail::PhysicalPlanLoweringResult result;
    const bool admitted = detail::admit_tensor_coverage(
        result, coverage, policy, snapshot, nullptr, nullptr, {}, "/ports/2/tensor_layout", {}, {});
    return std::pair{admitted, std::move(result)};
  };
  const auto unresolved =
      cover({.representation = {.memory_kind = MemoryKind::kHost}}, {.representation = kScores});
  const auto incompatible =
      cover({.representation = {.dtype = kFloat32}}, {.representation = kScores});

  const auto [rejected, rejected_result] = admit(unresolved, MissingEvidencePolicy::kReject);
  EXPECT_FALSE(rejected);
  ASSERT_EQ(rejected_result.errors.size(), 1U);
  EXPECT_EQ(rejected_result.errors.front().token, "PORT_CONTRACT_UNRESOLVED");

  const auto [relaxed, relaxed_result] = admit(unresolved, MissingEvidencePolicy::kWarn);
  EXPECT_TRUE(relaxed);
  EXPECT_TRUE(relaxed_result.errors.empty());
  ASSERT_EQ(relaxed_result.advisories.size(), 1U);
  EXPECT_EQ(relaxed_result.advisories.front().token, "PORT_CONTRACT_RELAXED");

  // A known conflict is never relaxed by the migration policy.
  const auto [conflict, conflict_result] = admit(incompatible, MissingEvidencePolicy::kWarn);
  EXPECT_FALSE(conflict);
  ASSERT_EQ(conflict_result.errors.size(), 1U);
  EXPECT_EQ(conflict_result.errors.front().token, "PHYSICAL_TENSOR_LAYOUT_MISMATCH");
  EXPECT_TRUE(conflict_result.advisories.empty());
}

// Producer whose Tensor output declares an optional contract and owns no Runtime pool unless the
// contract requests one.
class ContractTensorSource final : public Operator<> {
 public:
  explicit ContractTensorSource(std::optional<TensorOutputSpec> contract = std::nullopt)
      : contract_(contract) {}

  void setup(OperatorSpec& spec) override {
    if (contract_) {
      spec.output(output, "output").produces_tensor(*contract_);
    } else {
      spec.output(output, "output");
    }
  }

  expected<void, Error> compute(ExecutionContext&) override { return {}; }

  Output<Tensor> output;

 private:
  std::optional<TensorOutputSpec> contract_;
};

class ContractTensorSink final : public Operator<> {
 public:
  explicit ContractTensorSink(std::optional<TensorInputSpec> contract = std::nullopt)
      : contract_(contract) {}

  void setup(OperatorSpec& spec) override {
    if (contract_) {
      spec.input(input, "input").expects_tensor(*contract_);
    } else {
      spec.input(input, "input");
    }
  }

  expected<void, Error> compute(ExecutionContext&) override { return {}; }

  Input<Tensor> input;

 private:
  std::optional<TensorInputSpec> contract_;
};

[[nodiscard]] ExecutionPlan compile_edge(
    std::optional<TensorOutputSpec> producer, std::optional<TensorInputSpec> consumer,
    CompileOptions options = test::strict_port_contract_options()) {
  Graph graph{"port-contract-edge"};
  test::add_compile_test_default_clock(graph);
  auto source = graph.op<ContractTensorSource>("forwarder", std::move(producer));
  auto sink = graph.op<ContractTensorSink>("scores", std::move(consumer));
  graph.add_flow(source->output, sink->input);
  return compile(graph, std::move(options));
}

[[nodiscard]] const Diagnostic* find_diagnostic(const ExecutionPlan& plan, std::string_view token) {
  const auto diagnostics = plan.diagnostics();
  const auto found = std::ranges::find(diagnostics, token, &Diagnostic::token);
  return found == diagnostics.end() ? nullptr : &*found;
}

[[nodiscard]] bool has_port_contract_diagnostic(const ExecutionPlan& plan) {
  return std::ranges::any_of(plan.diagnostics(), [](const Diagnostic& diagnostic) {
    return diagnostic.token.starts_with("PORT_CONTRACT_") ||
           diagnostic.token == "PHYSICAL_TENSOR_LAYOUT_MISMATCH";
  });
}

[[nodiscard]] CompileOptions migration_options() {
  CompileOptions options;
  options.missing_tensor_evidence = MissingEvidencePolicy::kWarn;
  return options;
}

// An unpooled pass-through producer used to satisfy any requirement it did not contradict. Its
// missing dtype and rank now fail compilation, naming both endpoints and each missing fact.
// REQ: COMPILE-113
TEST(PortContractValidationCompile, PassThroughProducerWithoutEvidenceIsUnresolved) {
  const ExecutionPlan plan =
      compile_edge(TensorOutputSpec{.representation = {.memory_kind = MemoryKind::kHost}},
                   TensorInputSpec{.representation = kScores});

  ASSERT_FALSE(plan.ok());
  const Diagnostic* diagnostic = find_diagnostic(plan, "PORT_CONTRACT_UNRESOLVED");
  ASSERT_NE(diagnostic, nullptr) << plan.json();
  EXPECT_EQ(diagnostic->severity, DiagnosticSeverity::kError);
  ASSERT_TRUE(diagnostic->detail);
  EXPECT_EQ(diagnostic->detail->operator_path, "scores");
  EXPECT_EQ(diagnostic->detail->port_name, "input");
  EXPECT_EQ(diagnostic->detail->related_operator_path, "forwarder");
  EXPECT_EQ(diagnostic->detail->related_port_name, "output");
  EXPECT_TRUE(has_mismatch(diagnostic->detail->mismatches, "dtype", "unspecified", "int16"));
  EXPECT_TRUE(has_mismatch(diagnostic->detail->mismatches, "rank", "unspecified", "3"));
  EXPECT_EQ(find_diagnostic(plan, "PHYSICAL_TENSOR_LAYOUT_MISMATCH"), nullptr);
}

// REQ: COMPILE-113
TEST(PortContractValidationCompile, UndeclaredPassThroughProducerIsUnresolved) {
  const ExecutionPlan plan = compile_edge(
      std::nullopt, TensorInputSpec{.representation = {.memory_kind = MemoryKind::kHost}});

  ASSERT_FALSE(plan.ok());
  const Diagnostic* diagnostic = find_diagnostic(plan, "PORT_CONTRACT_UNRESOLVED");
  ASSERT_NE(diagnostic, nullptr) << plan.json();
  ASSERT_TRUE(diagnostic->detail);
  EXPECT_TRUE(has_mismatch(diagnostic->detail->mismatches, "memory_kind", "unspecified", "host"));
}

// REQ: COMPILE-113
TEST(PortContractValidationCompile, ExactPassThroughProducerSatisfiesRequirement) {
  const ExecutionPlan plan = compile_edge(TensorOutputSpec{.representation = kScores},
                                          TensorInputSpec{.representation = kScores});

  EXPECT_TRUE(plan.ok()) << plan.json();
  EXPECT_FALSE(has_port_contract_diagnostic(plan));
}

// REQ: COMPILE-113
TEST(PortContractValidationCompile, PortsWithoutRequirementsAreUnaffected) {
  const ExecutionPlan plan = compile_edge(std::nullopt, std::nullopt);

  EXPECT_TRUE(plan.ok()) << plan.json();
  EXPECT_FALSE(has_port_contract_diagnostic(plan));
}

// REQ: COMPILE-113
TEST(PortContractValidationCompile, MigrationPolicyAdmitsMissingEvidenceWithAdvisory) {
  const ExecutionPlan plan =
      compile_edge(TensorOutputSpec{.representation = {.memory_kind = MemoryKind::kHost}},
                   TensorInputSpec{.representation = kScores},
                   migration_options());

  EXPECT_TRUE(plan.ok()) << plan.json();
  EXPECT_EQ(find_diagnostic(plan, "PORT_CONTRACT_UNRESOLVED"), nullptr);
  const Diagnostic* advisory = find_diagnostic(plan, "PORT_CONTRACT_RELAXED");
  ASSERT_NE(advisory, nullptr) << plan.json();
  EXPECT_EQ(advisory->severity, DiagnosticSeverity::kWarning);
  ASSERT_TRUE(advisory->detail);
  EXPECT_TRUE(has_mismatch(advisory->detail->mismatches, "dtype", "unspecified", "int16"));
}

// A Runtime-pool producer that leaves a required fact unstated used to fail as a layout
// mismatch. It now reports missing evidence, which the migration policy can relax.
// REQ: COMPILE-113
TEST(PortContractValidationCompile, RuntimePoolProducerMissingDtypeIsUnresolved) {
  const TensorOutputSpec pooled{
      .representation = {.memory_kind = MemoryKind::kHost, .rank = 3U},
      .bounds = tensor_bounds(4096U),
      .storage = TensorOutputStorage::kRuntimePool,
  };

  const ExecutionPlan strict = compile_edge(pooled, TensorInputSpec{.representation = kScores});
  ASSERT_FALSE(strict.ok());
  const Diagnostic* unresolved = find_diagnostic(strict, "PORT_CONTRACT_UNRESOLVED");
  ASSERT_NE(unresolved, nullptr) << strict.json();
  // The summaries spell element types by name, not as DLPack code:bits:lanes.
  EXPECT_NE(unresolved->required.find("dtype=int16"), std::string::npos) << unresolved->required;
  EXPECT_NE(unresolved->provided.find("dtype=any"), std::string::npos) << unresolved->provided;
  EXPECT_EQ(find_diagnostic(strict, "PHYSICAL_TENSOR_LAYOUT_MISMATCH"), nullptr);

  const ExecutionPlan relaxed =
      compile_edge(pooled, TensorInputSpec{.representation = kScores}, migration_options());
  EXPECT_TRUE(relaxed.ok()) << relaxed.json();
  EXPECT_NE(find_diagnostic(relaxed, "PORT_CONTRACT_RELAXED"), nullptr);
}

// A producer's rank bound admits ranks an exact requirement rejects, so composition reports the
// conflict as soon as both declarations are present.
// REQ: COMPILE-113
TEST(PortContractValidationCompile, RankBoundConflictsWithExactRankAtComposition) {
  Graph graph{"rank-bound-conflict"};
  test::add_compile_test_default_clock(graph);
  auto source = graph.op<ContractTensorSource>(
      "forwarder",
      TensorOutputSpec{.representation = {.memory_kind = MemoryKind::kHost},
                       .bounds = TensorBounds{.max_rank = 4U}});
  auto sink = graph.op<ContractTensorSink>("scores", TensorInputSpec{.representation = kScores});

  try {
    graph.add_flow(source->output, sink->input);
    ADD_FAILURE() << "expected GRAPH_TENSOR_LAYOUT_EDGE_CONFLICT";
  } catch (const RuntimeError& error) {
    const std::string_view message = error.what();
    EXPECT_NE(message.find("GRAPH_TENSOR_LAYOUT_EDGE_CONFLICT"), std::string_view::npos) << message;
    EXPECT_NE(message.find("rank: provided=0..4, required=3"), std::string_view::npos) << message;
  }
}

// REQ: COMPILE-113
TEST(PortContractValidationCompile, RejectsUnknownMissingEvidencePolicy) {
  for (const bool field_policy : {false, true}) {
    SCOPED_TRACE(field_policy ? "missing_field_evidence" : "missing_tensor_evidence");
    CompileOptions options;
    if (field_policy)
      options.missing_field_evidence = static_cast<MissingEvidencePolicy>(7U);
    else
      options.missing_tensor_evidence = static_cast<MissingEvidencePolicy>(7U);
    const ExecutionPlan plan = compile_edge(std::nullopt, std::nullopt, std::move(options));
    ASSERT_FALSE(plan.ok());
    const auto found = std::ranges::find_if(plan.diagnostics(), [](const auto& diagnostic) {
      return diagnostic.token == "MISSING_EVIDENCE_POLICY_INVALID";
    });
    ASSERT_NE(found, plan.diagnostics().end()) << plan.json();
    EXPECT_EQ(found->id, DiagnosticId{427U});
    EXPECT_FALSE(test::has_diagnostic(plan, "MISSING_PORT_EVIDENCE_POLICY_INVALID")) << plan.json();
  }
}

constexpr TensorFieldSelector<schema::ImageT> kImageData{4U, 0U};

class ImageSource final : public Operator<> {
 public:
  explicit ImageSource(std::optional<TensorOutputSpec> contract) : contract_(contract) {}

  void setup(OperatorSpec& spec) override {
    if (contract_) {
      spec.output(output, "output").tensor_field(kImageData).produces_tensor(*contract_);
    } else {
      spec.output(output, "output");
    }
  }

  expected<void, Error> compute(ExecutionContext&) override { return {}; }

  Output<schema::ImageT> output;

 private:
  std::optional<TensorOutputSpec> contract_;
};

class ImageSink final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.input(input, "input")
        .tensor_field(kImageData)
        .expects_tensor(TensorInputSpec{
            .representation = {.memory_kind = MemoryKind::kHost, .dtype = kUInt8, .rank = 3U},
        });
  }

  expected<void, Error> compute(ExecutionContext&) override { return {}; }

  Input<schema::ImageT> input;
};

class DefaultImageRelay final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.input(input, "input");
    spec.output(output, "output")
        .tensor_field(kImageData)
        .produces_tensor(TensorOutputSpec{.representation = {.memory_kind = MemoryKind::kHost}})
        .preserves(input);
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }
  Input<schema::ImageT> input;
  Output<schema::ImageT> output;
};

// REQ: COMPILE-116
// REQ: COMPILE-123
// REQ: COMPILE-120
TEST(PortContractValidationCompile, DefaultPreservationUsesTheSingleSchemaTensorField) {
  for (const bool compatible : {false, true}) {
    Graph graph{"default-image-field"};
    test::add_compile_test_default_clock(graph);
    const auto camera = graph.op<ImageSource>(
        "camera",
        TensorOutputSpec{.representation = {.memory_kind = MemoryKind::kHost,
                                            .dtype = compatible ? dtype::kUInt8 : dtype::kUInt16,
                                            .rank = 3U}});
    const auto relay = graph.op<DefaultImageRelay>("relay");
    const auto viewer = graph.op<ImageSink>("viewer");
    graph.add_flow(camera->output, relay->input);
    graph.add_flow(relay->output, viewer->input);
    const auto plan = compile(graph, test::strict_port_contract_options());
    EXPECT_EQ(plan.ok(), compatible) << plan.json();
    if (!compatible)
      EXPECT_TRUE(test::has_diagnostic(plan, "PHYSICAL_TENSOR_LAYOUT_MISMATCH")) << plan.json();
  }
}

[[nodiscard]] ExecutionPlan compile_image_edge(std::optional<TensorOutputSpec> producer) {
  Graph graph{"port-contract-image-edge"};
  test::add_compile_test_default_clock(graph);
  auto source = graph.op<ImageSource>("camera", std::move(producer));
  auto sink = graph.op<ImageSink>("viewer");
  graph.add_flow(source->output, sink->input);
  return compile(graph, test::strict_port_contract_options());
}

// Compilation used to compare only memory kind for a schema Tensor field, and skipped a field
// the producer did not declare. Every required fact of every constrained field is now proved.
// REQ: COMPILE-113
TEST(PortContractValidationCompile, SchemaTensorFieldRequiresProducerEvidence) {
  const ExecutionPlan exact = compile_image_edge(TensorOutputSpec{
      .representation = {.memory_kind = MemoryKind::kHost, .dtype = kUInt8, .rank = 3U},
      .bounds = tensor_bounds(4096U),
      .storage = TensorOutputStorage::kRuntimePool,
  });
  EXPECT_TRUE(exact.ok()) << exact.json();
  EXPECT_FALSE(has_port_contract_diagnostic(exact));

  const ExecutionPlan missing_dtype = compile_image_edge(TensorOutputSpec{
      .representation = {.memory_kind = MemoryKind::kHost, .rank = 3U},
      .bounds = tensor_bounds(4096U),
      .storage = TensorOutputStorage::kRuntimePool,
  });
  ASSERT_FALSE(missing_dtype.ok());
  const Diagnostic* diagnostic = find_diagnostic(missing_dtype, "PORT_CONTRACT_UNRESOLVED");
  ASSERT_NE(diagnostic, nullptr) << missing_dtype.json();
  ASSERT_TRUE(diagnostic->detail);
  // A single-Tensor schema records its one field's declaration on the port itself.
  EXPECT_TRUE(has_mismatch(diagnostic->detail->mismatches, "dtype", "unspecified", "uint8"))
      << missing_dtype.json();
  EXPECT_TRUE(diagnostic->json_pointer.ends_with("/tensor_layout")) << diagnostic->json_pointer;
  EXPECT_TRUE(diagnostic->provided.ends_with("(unstated: dtype)")) << diagnostic->provided;

  const ExecutionPlan undeclared = compile_image_edge(std::nullopt);
  ASSERT_FALSE(undeclared.ok());
  EXPECT_NE(find_diagnostic(undeclared, "PORT_CONTRACT_UNRESOLVED"), nullptr) << undeclared.json();
}

// Compiles forwarder -> scores after applying an application override to the forwarder's output.
[[nodiscard]] ExecutionPlan compile_overridden_edge(TensorOutputSpec producer,
                                                    TensorOutputSpec override_spec,
                                                    TensorInputSpec consumer) {
  Graph graph{"port-contract-override"};
  test::add_compile_test_default_clock(graph);
  auto source = graph.op<ContractTensorSource>("forwarder", std::move(producer));
  auto sink = graph.op<ContractTensorSink>("scores", std::move(consumer));
  graph.configure(source->output).produces_tensor(override_spec);
  graph.add_flow(source->output, sink->input);
  return compile(graph, test::strict_port_contract_options());
}

[[nodiscard]] std::string override_error(TensorOutputSpec producer,
                                         TensorOutputSpec override_spec) {
  Graph graph{"port-contract-override-conflict"};
  test::add_compile_test_default_clock(graph);
  auto source = graph.op<ContractTensorSource>("forwarder", std::move(producer));
  try {
    graph.configure(source->output).produces_tensor(override_spec);
  } catch (const RuntimeError& error) {
    return error.what();
  }
  return "accepted";
}

// An application may state a fact a third-party producer leaves unstated. The claim counts toward
// proof, is reported as an application assertion, and is checked on every emit.
// REQ: COMPILE-113
TEST(PortContractValidationCompile, ApplicationOverrideFillsUnstatedProducerFacts) {
  const ExecutionPlan plan = compile_overridden_edge(
      TensorOutputSpec{.representation = {.memory_kind = MemoryKind::kHost}},
      TensorOutputSpec{.representation = {.dtype = kInt16, .rank = 3U}},
      TensorInputSpec{.representation = kScores});

  EXPECT_TRUE(plan.ok()) << plan.json();
  EXPECT_NE(plan.json().find("application_assertion"), std::string::npos);
}

// REQ: COMPILE-113
TEST(PortContractValidationCompile, ApplicationOverrideMayNotContradictOrWidenTheProducer) {
  const TensorOutputSpec float_scores{
      .representation = {.memory_kind = MemoryKind::kHost, .dtype = kFloat32},
      .bounds = TensorBounds{.max_rank = 2U},
  };

  const std::string contradicted =
      override_error(float_scores, TensorOutputSpec{.representation = {.dtype = kInt16}});
  EXPECT_NE(contradicted.find("GRAPH_TENSOR_OVERRIDE_CONFLICT"), std::string::npos) << contradicted;
  EXPECT_NE(contradicted.find("dtype: override=int16, declared=float32"), std::string::npos)
      << contradicted;

  const std::string widened =
      override_error(float_scores, TensorOutputSpec{.bounds = TensorBounds{.max_rank = 4U}});
  EXPECT_NE(widened.find("GRAPH_TENSOR_OVERRIDE_CONFLICT"), std::string::npos) << widened;

  // Restating or narrowing the declaration is a refinement.
  EXPECT_EQ(override_error(float_scores, TensorOutputSpec{.representation = {.rank = 2U}}),
            "accepted");
}

// REQ: COMPILE-113
TEST(PortContractValidationCompile, ApplicationOverrideNarrowsADeclaredFamily) {
  static constexpr std::array kScoreDtypes{kInt16, kFloat32};
  static constexpr std::array kFamily{TensorAlternative{
      .representation = {.memory_kind = MemoryKind::kHost, .rank = 3U},
      .dtypes = kScoreDtypes,
  }};

  const ExecutionPlan plan =
      compile_overridden_edge(TensorOutputSpec{.alternatives = kFamily},
                              TensorOutputSpec{.representation = {.dtype = kInt16}},
                              TensorInputSpec{.representation = kScores});

  EXPECT_TRUE(plan.ok()) << plan.json();
}

// Applies an application bound to a declared family, then returns the effective override.
[[nodiscard]] TensorContractRecord overridden_family(std::span<const TensorAlternative> family,
                                                     TensorBounds claim) {
  Graph graph{"port-contract-override-family"};
  test::add_compile_test_default_clock(graph);
  auto source =
      graph.op<ContractTensorSource>("forwarder", TensorOutputSpec{.alternatives = family});
  graph.configure(source->output).produces_tensor(TensorOutputSpec{.bounds = claim});
  const auto view = graph.view();
  const auto ports = view.ports();
  const auto found = std::ranges::find_if(
      ports, [](const auto& port) { return port.graph_override.tensor_contract.has_value(); });
  if (found == ports.end()) {
    ADD_FAILURE() << "the override was not recorded";
    return {};
  }
  return *found->graph_override.tensor_contract;
}

// A bound the application claims for a declared family holds for every form in it. Summarizing
// the family afterwards used to restore the forms' own, larger bounds.
// REQ: COMPILE-113
TEST(PortContractValidationCompile, ApplicationOverrideBoundsNarrowEveryAlternative) {
  static constexpr std::array kFamily{
      TensorAlternative{
          .representation = {.memory_kind = MemoryKind::kHost, .dtype = kUInt8, .rank = 3U},
          .bounds = tensor_bounds(1000U),
      },
      TensorAlternative{
          .representation = {.memory_kind = MemoryKind::kHost, .dtype = kInt16, .rank = 4U},
          .bounds = tensor_bounds(1000U),
      },
  };

  const TensorContractRecord byte_span = overridden_family(kFamily, tensor_bounds(500U));
  EXPECT_EQ(byte_span.max_byte_span, 500U);
  ASSERT_EQ(byte_span.alternatives.size(), 2U);
  for (const auto& form : byte_span.alternatives) {
    EXPECT_EQ(form.max_byte_span, 500U);
  }
  const ExecutionPlan plan =
      compile_overridden_edge(TensorOutputSpec{.alternatives = kFamily},
                              TensorOutputSpec{.bounds = tensor_bounds(500U)},
                              TensorInputSpec{.bounds = tensor_bounds(500U)});
  EXPECT_TRUE(plan.ok()) << plan.json();

  // A rank bound drops the forms, or the ranks of a form, that it excludes.
  static constexpr std::array kRanks{TensorAlternative{
      .representation = {.memory_kind = MemoryKind::kHost, .dtype = kUInt8},
      .ranks = {2U, 3U, 4U},
      .bounds = tensor_bounds(1000U),
  }};
  const TensorContractRecord ranks = overridden_family(kRanks, TensorBounds{.max_rank = 3U});
  EXPECT_EQ(ranks.max_rank, 3U);
  ASSERT_EQ(ranks.alternatives.size(), 1U);
  EXPECT_EQ(ranks.alternatives.front().rank_mask, ((1U << 2U) | (1U << 3U)));
  const TensorContractRecord one_form = overridden_family(kFamily, TensorBounds{.max_rank = 3U});
  ASSERT_EQ(one_form.alternatives.size(), 1U);
  EXPECT_EQ(one_form.representation.rank, 3U);

  // Per-axis bounds narrow each form's axes.
  static constexpr std::array kWide{TensorAxisBounds{.max_extent = 8U},
                                    TensorAxisBounds{.max_extent = 8U}};
  static constexpr std::array kNarrow{TensorAxisBounds{.max_extent = 4U},
                                      TensorAxisBounds{.max_extent = 4U}};
  static constexpr std::array kPlanes{
      TensorAlternative{
          .representation = {.memory_kind = MemoryKind::kHost, .dtype = kUInt8, .rank = 2U},
          .bounds = TensorBounds{.max_byte_span = 1000U, .axes = kWide},
      },
      TensorAlternative{
          .representation = {.memory_kind = MemoryKind::kHost, .dtype = kInt16, .rank = 2U},
          .bounds = TensorBounds{.max_byte_span = 1000U, .axes = kWide},
      },
  };
  const TensorContractRecord axes =
      overridden_family(kPlanes, TensorBounds{.max_rank = 2U, .axes = kNarrow});
  ASSERT_EQ(axes.alternatives.size(), 2U);
  for (const auto& form : axes.alternatives) {
    ASSERT_EQ(form.axes.size(), 2U);
    EXPECT_EQ(form.axes[0].max_extent, 4U);
    EXPECT_EQ(form.axes[1].max_extent, 4U);
  }
}

// REQ: COMPILE-113
TEST(PortContractValidationCompile, ApplicationOverrideMayNotWidenADeclaredFamily) {
  static constexpr std::array kFamily{
      TensorAlternative{
          .representation = {.memory_kind = MemoryKind::kHost, .dtype = kUInt8, .rank = 3U},
          .bounds = tensor_bounds(1000U),
      },
      TensorAlternative{
          .representation = {.memory_kind = MemoryKind::kHost, .dtype = kInt16, .rank = 4U},
          .bounds = tensor_bounds(1000U),
      },
  };

  const std::string widened = override_error(TensorOutputSpec{.alternatives = kFamily},
                                             TensorOutputSpec{.bounds = tensor_bounds(2000U)});
  EXPECT_NE(widened.find("GRAPH_TENSOR_OVERRIDE_CONFLICT"), std::string::npos) << widened;
  EXPECT_NE(widened.find("max_byte_span: override=2000, declared=1000"), std::string::npos)
      << widened;
}

// REQ: COMPILE-113
TEST(PortContractValidationCompile, UnprovedRequirementNamesTheApplicationDeclaration) {
  const ExecutionPlan plan = compile_overridden_edge(
      TensorOutputSpec{.representation = {.memory_kind = MemoryKind::kHost}},
      TensorOutputSpec{.representation = {.dtype = kInt16}},
      TensorInputSpec{.representation = kScores});

  ASSERT_FALSE(plan.ok());
  const Diagnostic* diagnostic = find_diagnostic(plan, "PORT_CONTRACT_UNRESOLVED");
  ASSERT_NE(diagnostic, nullptr) << plan.json();
  EXPECT_NE(diagnostic->provided.find("application-declared on forwarder.output"),
            std::string::npos)
      << diagnostic->provided;
}

// REQ: COMPILE-113
TEST(TensorContractCoverage, UnboundedRanksAreNeverProvenByAFiniteHorizon) {
  const auto unresolved = detail::TensorCoverageOutcome::kUnresolved;
  for (const std::uint32_t rank : {64U, 65U, std::numeric_limits<std::uint32_t>::max()}) {
    EXPECT_EQ(cover({}, {.max_rank = rank}).outcome, unresolved);
    EXPECT_EQ(cover({}, {.representation = {.rank = rank}}).outcome, unresolved);
    const std::array forms{TensorAlternativeRecord{.max_rank = rank}};
    EXPECT_EQ(cover({}, {.alternatives = forms}).outcome, unresolved);
  }
  EXPECT_EQ(cover({.max_rank = std::numeric_limits<std::uint32_t>::max()},
                  {.max_rank = std::numeric_limits<std::uint32_t>::max()})
                .outcome,
            detail::TensorCoverageOutcome::kSatisfied);
}

// REQ: COMPILE-113
TEST(TensorContractCoverage, RankExpansionChecksTheBudgetBeforeEnumerating) {
  const std::array forms{TensorAlternativeRecord{.representation = {.rank = 3U}},
                         TensorAlternativeRecord{.representation = {.rank = 4U}}};
  EXPECT_EQ(cover({.max_rank = std::numeric_limits<std::uint32_t>::max()}, {.alternatives = forms})
                .outcome,
            detail::TensorCoverageOutcome::kCheckerLimit);
  // A finite interval can be proved analytically against one consumer without expansion.
  EXPECT_EQ(cover({.max_rank = std::numeric_limits<std::uint32_t>::max()},
                  {.representation = {.rank = 65U}})
                .outcome,
            detail::TensorCoverageOutcome::kIncompatible);
}

}  // namespace
}  // namespace holoscan
// NOLINTEND(bugprone-unchecked-optional-access)
