/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/diagnostic.hpp>
#include <holoscan/core/domain/tensor.hpp>
#include <holoscan/core/graph.hpp>

#include "compile_test_graph.hpp"
#include "compiler/tensor_provider_compatibility.hpp"
#include "core/tensor_contract_comparison.hpp"
#include "core/tensor_contract_resolution_internal.hpp"

// GTest fatal assertions establish optional preconditions that clang-tidy does not model.
// NOLINTBEGIN(bugprone-unchecked-optional-access)
namespace holoscan {
namespace {

constexpr DLDataType kUInt8{kDLUInt, 8U, 1U};
constexpr DLDataType kUInt16{kDLUInt, 16U, 1U};
constexpr std::array kImageDtypes{kUInt8, kUInt16};

constexpr TensorRepresentation kHostUInt8Image{
    .memory_kind = MemoryKind::kHost,
    .dtype = kUInt8,
    .rank = 3U,
};

class Camera final : public Operator<> {
 public:
  explicit Camera(TensorOutputSpec contract) : contract_(contract) {}

  void setup(OperatorSpec& spec) override {
    spec.output(output, "frames").produces_tensor(contract_);
  }

  expected<void, Error> compute(ExecutionContext&) override { return {}; }

  Output<Tensor> output;

 private:
  TensorOutputSpec contract_;
};

// Passes each frame on with the same element type and rank; it states only its memory kind.
class Relay final : public Operator<> {
 public:
  explicit Relay(TensorFact preserved = TensorFact::kDtype | TensorFact::kRank,
                 std::optional<TensorRepresentation> declared = std::nullopt)
      : preserved_(preserved), declared_(declared) {}

  void setup(OperatorSpec& spec) override {
    spec.input(input, "input")
        .expects_tensor(TensorInputSpec{.representation = {.memory_kind = MemoryKind::kHost}});
    spec.output(output, "output")
        .produces_tensor(TensorOutputSpec{
            .representation =
                declared_.value_or(TensorRepresentation{.memory_kind = MemoryKind::kHost}),
        })
        .preserves(input, preserved_);
  }

  expected<void, Error> compute(ExecutionContext&) override { return {}; }

  Input<Tensor> input;
  Output<Tensor> output;

 private:
  TensorFact preserved_;
  std::optional<TensorRepresentation> declared_;
};

// Passes each frame on with the facts its input's producer states, and promises a rank bound.
class LimitedRelay final : public Operator<> {
 public:
  explicit LimitedRelay(std::uint32_t max_rank,
                        std::optional<TensorFact> preserved = TensorFact::kDtype |
                                                              TensorFact::kRank)
      : max_rank_(max_rank), preserved_(preserved) {}

  void setup(OperatorSpec& spec) override {
    spec.input(input, "input");
    auto& builder = spec.output(output, "output")
                        .produces_tensor(TensorOutputSpec{
                            .representation = {.memory_kind = MemoryKind::kHost},
                            .bounds = TensorBounds{.max_rank = max_rank_},
                        });
    if (preserved_)
      builder.preserves(input, *preserved_);
    else
      builder.preserves(input);
  }

  expected<void, Error> compute(ExecutionContext&) override { return {}; }

  Input<Tensor> input;
  Output<Tensor> output;

 private:
  std::uint32_t max_rank_;
  std::optional<TensorFact> preserved_;
};

class Viewer final : public Operator<> {
 public:
  explicit Viewer(TensorInputSpec contract) : contract_(contract) {}

  void setup(OperatorSpec& spec) override { spec.input(input, "input").expects_tensor(contract_); }

  expected<void, Error> compute(ExecutionContext&) override { return {}; }

  Input<Tensor> input;

 private:
  TensorInputSpec contract_;
};

// A reusable Graph exposing one preserving relay under port names of its own.
class RelayGraph final : public Graph {
 public:
  [[nodiscard]] ClockKey clock_import() const noexcept { return clock_import_; }

  Input<Tensor> frames{"frames"};
  Output<Tensor> forwarded{"forwarded"};

 protected:
  void compose() override {
    clock_import_ = import_clock("timeline");
    set_default_clock(clock_import_);
    const auto relay = op<Relay>("relay");
    export_input(frames, relay->input);
    export_output(forwarded, relay->output);
  }

 private:
  ClockKey clock_import_;
};

[[nodiscard]] const Diagnostic* find_diagnostic(const ExecutionPlan& plan, std::string_view token) {
  const auto diagnostics = plan.diagnostics();
  const auto found = std::ranges::find(diagnostics, token, &Diagnostic::token);
  return found == diagnostics.end() ? nullptr : &*found;
}

// camera -> relay [-> relay] -> viewer, with an optional relay that preserves nothing.
[[nodiscard]] ExecutionPlan compile_chain(
    TensorOutputSpec camera, TensorInputSpec viewer, std::size_t relays = 1U,
    TensorFact preserved = TensorFact::kDtype | TensorFact::kRank,
    MissingEvidencePolicy policy = MissingEvidencePolicy::kReject) {
  Graph graph{"tensor-preservation-chain"};
  test::add_compile_test_default_clock(graph);
  auto source = graph.op<Camera>("camera", camera);
  const Output<Tensor>* upstream = &source->output;
  for (std::size_t index = 0U; index < relays; ++index) {
    auto relay = graph.op<Relay>("relay" + std::to_string(index), preserved);
    graph.add_flow(*upstream, relay->input);
    upstream = &relay->output;
  }
  auto sink = graph.op<Viewer>("viewer", viewer);
  graph.add_flow(*upstream, sink->input);
  CompileOptions options;
  options.missing_tensor_evidence = policy;
  return compile(graph, options);
}

// camera -> relay[rank bound] -> viewer, with an optional application assertion on the relay.
[[nodiscard]] ExecutionPlan compile_limited_chain(
    TensorOutputSpec camera, std::uint32_t relay_max_rank, TensorInputSpec viewer,
    std::optional<TensorOutputSpec> assertion = std::nullopt,
    std::optional<TensorFact> preserved = TensorFact::kDtype | TensorFact::kRank) {
  Graph graph{"tensor-preservation-limit"};
  test::add_compile_test_default_clock(graph);
  auto source = graph.op<Camera>("camera", camera);
  auto relay = graph.op<LimitedRelay>("relay", relay_max_rank, preserved);
  auto sink = graph.op<Viewer>("viewer", viewer);
  if (assertion) {
    graph.configure(relay->output).produces_tensor(*assertion);
  }
  graph.add_flow(source->output, relay->input);
  graph.add_flow(relay->output, sink->input);
  return compile(graph, test::strict_port_contract_options());
}

// The frozen contract of the single relay's output.
[[nodiscard]] const TensorContractRecord* relay_contract(const ExecutionPlan& plan) {
  const auto ports = plan.ports();
  const auto found = std::ranges::find_if(ports, [](const PortPlanRecord& port) {
    return port.direction == PortDirection::kOutput && port.local_name == "output";
  });
  return found == ports.end() || !found->tensor_contract ? nullptr : &*found->tensor_contract;
}

[[nodiscard]] bool has_mismatch(const Diagnostic& diagnostic, std::string_view field,
                                std::string_view provided, std::string_view required) {
  return diagnostic.detail &&
         std::ranges::any_of(diagnostic.detail->mismatches, [&](const DiagnosticMismatch& entry) {
           return entry.field == field && entry.provided == provided && entry.required == required;
         });
}

// A relay that states only its memory kind used to leave the viewer's dtype and rank unproved.
// Preserving them carries the camera's evidence through every relay.
// REQ: COMPILE-116
// REQ: COMPILE-123
// REQ: COMPILE-120
TEST(TensorPreservation, PreservedFactsProveRequirementsAcrossAChain) {
  const ExecutionPlan plan = compile_chain(TensorOutputSpec{.representation = kHostUInt8Image},
                                           TensorInputSpec{.representation = kHostUInt8Image},
                                           2U);

  EXPECT_TRUE(plan.ok()) << plan.json();
  EXPECT_FALSE(test::has_diagnostic(plan, "PORT_CONTRACT_UNRESOLVED"));
  // The frozen output contract carries the preserved facts, so each emit is checked against them.
  EXPECT_NE(plan.json().find("propagated_from_input"), std::string::npos);
}

// Preservation names the relay's own input. Embedding the relay twice, behind interface ports with
// other names, still carries the camera's facts through both copies.
// REQ: COMPILE-116
// REQ: COMPILE-123
// REQ: COMPILE-120
TEST(TensorPreservation, PreservedFactsCrossEmbeddedGraphsUnderOtherPortNames) {
  const auto compile_embedded = [](TensorOutputSpec camera) {
    Graph graph{"tensor-preservation-embedded"};
    const ClockKey clock = test::add_compile_test_default_clock(graph);
    auto source = graph.op<Camera>("camera", camera);
    auto first = graph.embed<RelayGraph>("first");
    auto second = graph.embed<RelayGraph>("second");
    graph.bind_clock(first, first->clock_import(), clock);
    graph.bind_clock(second, second->clock_import(), clock);
    auto sink = graph.op<Viewer>("viewer", TensorInputSpec{.representation = kHostUInt8Image});
    graph.add_flow(source->output, first->frames);
    graph.add_flow(first->forwarded, second->frames);
    graph.add_flow(second->forwarded, sink->input);
    return compile(graph, test::strict_port_contract_options());
  };

  const ExecutionPlan plan = compile_embedded(TensorOutputSpec{.representation = kHostUInt8Image});
  EXPECT_TRUE(plan.ok()) << plan.json();

  const ExecutionPlan rejected = compile_embedded(TensorOutputSpec{
      .representation = {.memory_kind = MemoryKind::kHost, .dtype = kUInt16, .rank = 3U}});
  ASSERT_FALSE(rejected.ok());
  const Diagnostic* diagnostic = find_diagnostic(rejected, "PHYSICAL_TENSOR_LAYOUT_MISMATCH");
  ASSERT_NE(diagnostic, nullptr) << rejected.json();
  EXPECT_NE(diagnostic->provided.find("preserved from second/relay.input"), std::string::npos)
      << diagnostic->provided;
}

// REQ: COMPILE-116
// REQ: COMPILE-123
// REQ: COMPILE-120
TEST(TensorPreservation, OnlyNamedFactsArePreserved) {
  const ExecutionPlan plan = compile_chain(TensorOutputSpec{.representation = kHostUInt8Image},
                                           TensorInputSpec{.representation = kHostUInt8Image},
                                           1U,
                                           TensorFact::kDtype);

  ASSERT_FALSE(plan.ok());
  const Diagnostic* diagnostic = find_diagnostic(plan, "PORT_CONTRACT_UNRESOLVED");
  ASSERT_NE(diagnostic, nullptr) << plan.json();
  EXPECT_NE(diagnostic->provided.find("unstated: rank"), std::string::npos) << diagnostic->provided;
}

// The preserved facts are the producer's evidence, not narrowed by what the relay accepts, so a
// uint16 frame the camera may emit stays visible to the uint8-only viewer.
// REQ: COMPILE-116
// REQ: COMPILE-123
// REQ: COMPILE-120
TEST(TensorPreservation, AnUncoveredUpstreamFormFailsDownstreamAndNamesTheRoot) {
  static constexpr std::array kFamily{TensorAlternative{
      .representation = {.memory_kind = MemoryKind::kHost, .rank = 3U},
      .dtypes = kImageDtypes,
  }};

  const ExecutionPlan plan = compile_chain(TensorOutputSpec{.alternatives = kFamily},
                                           TensorInputSpec{.representation = kHostUInt8Image});

  ASSERT_FALSE(plan.ok());
  const Diagnostic* diagnostic = find_diagnostic(plan, "PHYSICAL_TENSOR_LAYOUT_MISMATCH");
  ASSERT_NE(diagnostic, nullptr) << plan.json();
  EXPECT_NE(diagnostic->provided.find("preserved from relay0.input"), std::string::npos)
      << diagnostic->provided;
}

// REQ: COMPILE-116
// REQ: COMPILE-123
// REQ: COMPILE-120
TEST(TensorPreservation, AFamilyPassesThroughAsAFamily) {
  static constexpr std::array kFamily{TensorAlternative{
      .representation = {.memory_kind = MemoryKind::kHost},
      .ranks = {3U, 4U},
      .dtypes = kImageDtypes,
  }};
  static constexpr std::array kByRank{
      TensorAlternative{.representation = {.memory_kind = MemoryKind::kHost, .rank = 3U},
                        .dtypes = kImageDtypes},
      TensorAlternative{.representation = {.memory_kind = MemoryKind::kHost, .rank = 4U},
                        .dtypes = kImageDtypes},
  };

  const ExecutionPlan plan = compile_chain(TensorOutputSpec{.alternatives = kFamily},
                                           TensorInputSpec{.alternatives = kByRank});

  EXPECT_TRUE(plan.ok()) << plan.json();
}

// A rank bound on an output whose rank comes from its input limits that rank; it is not a promise
// to emit every rank up to the bound, so it is unresolved rather than a conflict when only some
// ranks in the range are admitted.
// REQ: COMPILE-116
// REQ: COMPILE-123
// REQ: COMPILE-120
TEST(TensorPreservation, APreservedRankBoundIsALimitNotAPromise) {
  const detail::TensorContractFacts preserved{.max_rank = 4U, .rank_open = true};
  const detail::TensorContractFacts declared{.max_rank = 4U};
  const detail::TensorContractFacts rank3{.representation = {.rank = 3U}};
  const detail::TensorContractFacts rank5{.representation = {.rank = 5U}};

  EXPECT_EQ(detail::evaluate_tensor_coverage(preserved, rank3).outcome,
            detail::TensorCoverageOutcome::kUnresolved);
  EXPECT_EQ(detail::evaluate_tensor_coverage(declared, rank3).outcome,
            detail::TensorCoverageOutcome::kIncompatible);
  // No rank within the limit is admitted, so the preserved rank still conflicts.
  EXPECT_EQ(detail::evaluate_tensor_coverage(preserved, rank5).outcome,
            detail::TensorCoverageOutcome::kIncompatible);

  // Split across consumer forms, the limit is still unresolved while some form admits a rank in
  // it, and still conflicts when none does.
  const std::array split{TensorAlternativeRecord{.representation = {.rank = 3U}},
                         TensorAlternativeRecord{.representation = {.rank = 4U}}};
  const std::array beyond{TensorAlternativeRecord{.representation = {.rank = 5U}},
                          TensorAlternativeRecord{.representation = {.rank = 6U}}};
  const auto unresolved = detail::evaluate_tensor_coverage(preserved, {.alternatives = split});
  EXPECT_EQ(unresolved.outcome, detail::TensorCoverageOutcome::kUnresolved);
  ASSERT_EQ(unresolved.unresolved.size(), 1U);
  EXPECT_EQ(unresolved.unresolved.front().field, "rank");
  EXPECT_EQ(unresolved.unresolved.front().required, "one of {3, 4}");
  EXPECT_EQ(detail::evaluate_tensor_coverage(declared, {.alternatives = split}).outcome,
            detail::TensorCoverageOutcome::kIncompatible);
  EXPECT_EQ(detail::evaluate_tensor_coverage(preserved, {.alternatives = beyond}).outcome,
            detail::TensorCoverageOutcome::kIncompatible);
}

// Composition cannot tell which rank a bounded preserved rank will take, so a consumer that
// accepts some of them is left to compilation, however its accepted forms are grouped.
// REQ: COMPILE-116
// REQ: COMPILE-123
// REQ: COMPILE-120
TEST(TensorPreservation, APreservedRankMeetsAConsumerUnionHoweverItIsGrouped) {
  static constexpr std::array kSeparate{TensorAlternative{.representation = {.rank = 3U}},
                                        TensorAlternative{.representation = {.rank = 4U}}};
  static constexpr std::array kGrouped{TensorAlternative{.ranks = {3U, 4U}}};
  const TensorOutputSpec rank2{
      .representation = {.memory_kind = MemoryKind::kHost, .dtype = kUInt8, .rank = 2U}};

  for (const std::span<const TensorAlternative> accepted :
       {std::span<const TensorAlternative>{kSeparate},
        std::span<const TensorAlternative>{kGrouped}}) {
    const ExecutionPlan plan = compile_limited_chain(
        TensorOutputSpec{.representation = kHostUInt8Image}, 4U, {.alternatives = accepted});
    EXPECT_TRUE(plan.ok()) << plan.json();

    // Once compilation propagates the camera's rank, an unaccepted one is a conflict.
    const ExecutionPlan rejected = compile_limited_chain(rank2, 4U, {.alternatives = accepted});
    ASSERT_FALSE(rejected.ok());
    EXPECT_NE(find_diagnostic(rejected, "PHYSICAL_TENSOR_LAYOUT_MISMATCH"), nullptr)
        << rejected.json();
  }
}

// An application may state a preserving output as element-type forms. The preserved rank stays
// pending in every form, so composition does not read each form's rank bound as every rank up to
// it. Compilation then checks the producer's rank, and a rank range the producer resolves is
// checked in full.
// REQ: COMPILE-116
// REQ: COMPILE-123
// REQ: COMPILE-120
TEST(TensorPreservation, APreservedRankStaysPendingInEveryElementTypeForm) {
  static constexpr TensorBounds kRank4{.max_rank = 4U};
  static constexpr std::array kFamily{
      TensorAlternative{.representation = {.memory_kind = MemoryKind::kHost},
                        .dtypes = kImageDtypes,
                        .bounds = kRank4}};
  static constexpr std::array kSeparate{
      TensorAlternative{.representation = {.memory_kind = MemoryKind::kHost, .dtype = kUInt8},
                        .bounds = kRank4},
      TensorAlternative{.representation = {.memory_kind = MemoryKind::kHost, .dtype = kUInt16},
                        .bounds = kRank4}};
  const TensorInputSpec rank3{.representation = {.memory_kind = MemoryKind::kHost, .rank = 3U}};
  const TensorOutputSpec rank5{
      .representation = {.memory_kind = MemoryKind::kHost, .dtype = kUInt8, .rank = 5U}};
  const TensorOutputSpec resolved{.representation = {.memory_kind = MemoryKind::kHost},
                                  .bounds = kRank4};
  const TensorOutputSpec resolved_family{.alternatives = kSeparate};

  for (const std::span<const TensorAlternative> forms :
       {std::span<const TensorAlternative>{kFamily},
        std::span<const TensorAlternative>{kSeparate}}) {
    const TensorOutputSpec assertion{.alternatives = forms};
    const ExecutionPlan plan =
        compile_limited_chain(TensorOutputSpec{.representation = kHostUInt8Image},
                              4U,
                              rank3,
                              assertion,
                              TensorFact::kRank);
    ASSERT_TRUE(plan.ok()) << plan.json();
    const auto* contract = relay_contract(plan);
    ASSERT_NE(contract, nullptr);
    for (const auto& form : contract->alternatives) {
      EXPECT_EQ(form.representation.rank, 3U);
    }

    const ExecutionPlan beyond =
        compile_limited_chain(rank5, 4U, rank3, assertion, TensorFact::kRank);
    ASSERT_FALSE(beyond.ok());
    EXPECT_NE(find_diagnostic(beyond, "PORT_CONTRACT_PRESERVATION_CONFLICT"), nullptr)
        << beyond.json();

    for (const TensorOutputSpec& camera : {resolved, resolved_family}) {
      const ExecutionPlan rejected =
          compile_limited_chain(camera, 4U, rank3, assertion, TensorFact::kRank);
      ASSERT_FALSE(rejected.ok());
      EXPECT_NE(find_diagnostic(rejected, "PHYSICAL_TENSOR_LAYOUT_MISMATCH"), nullptr)
          << rejected.json();
    }
  }
}

// A producer family may mix a rank range it resolves with a form that states no rank, which a
// preserving relay leaves pending. The resolved range stays every rank it admits, so a consumer
// accepting only some of them fails under either missing-evidence policy, however the forms are
// ordered and however many relays forward them.
// REQ: COMPILE-113
// REQ: COMPILE-116
// REQ: COMPILE-123
// REQ: COMPILE-120
TEST(TensorPreservation, AMixedFamilyKeepsEachFormsRankResolution) {
  static constexpr TensorAlternative kUInt8UpToRank4{
      .representation = {.memory_kind = MemoryKind::kHost, .dtype = kUInt8},
      .bounds = TensorBounds{.max_rank = 4U}};
  static constexpr TensorAlternative kUInt8Rank3{
      .representation = {.memory_kind = MemoryKind::kHost, .dtype = kUInt8, .rank = 3U}};
  static constexpr TensorAlternative kUInt16AnyRank{
      .representation = {.memory_kind = MemoryKind::kHost, .dtype = kUInt16}};
  static constexpr std::array kRangeFirst{kUInt8UpToRank4, kUInt16AnyRank};
  static constexpr std::array kRangeLast{kUInt16AnyRank, kUInt8UpToRank4};
  static constexpr std::array kRank3First{kUInt8Rank3, kUInt16AnyRank};
  static constexpr std::array kRank3Last{kUInt16AnyRank, kUInt8Rank3};
  static constexpr std::array kAccepted{kUInt8Rank3, kUInt16AnyRank};
  static constexpr std::array kAcceptedReversed{kUInt16AnyRank, kUInt8Rank3};

  for (const auto policy : {MissingEvidencePolicy::kReject, MissingEvidencePolicy::kWarn}) {
    for (const std::size_t relays : {1U, 2U}) {
      for (const std::span<const TensorAlternative> accepted :
           {std::span<const TensorAlternative>{kAccepted},
            std::span<const TensorAlternative>{kAcceptedReversed}}) {
        for (const std::span<const TensorAlternative> forms :
             {std::span<const TensorAlternative>{kRangeFirst},
              std::span<const TensorAlternative>{kRangeLast}}) {
          const ExecutionPlan rejected = compile_chain(TensorOutputSpec{.alternatives = forms},
                                                       TensorInputSpec{.alternatives = accepted},
                                                       relays,
                                                       TensorFact::kDtype | TensorFact::kRank,
                                                       policy);
          ASSERT_FALSE(rejected.ok());
          const auto* mismatch = find_diagnostic(rejected, "PHYSICAL_TENSOR_LAYOUT_MISMATCH");
          ASSERT_NE(mismatch, nullptr) << rejected.json();
          EXPECT_EQ(find_diagnostic(rejected, "PORT_CONTRACT_RELAXED"), nullptr) << rejected.json();
        }
        for (const std::span<const TensorAlternative> forms :
             {std::span<const TensorAlternative>{kRank3First},
              std::span<const TensorAlternative>{kRank3Last}}) {
          const ExecutionPlan plan = compile_chain(TensorOutputSpec{.alternatives = forms},
                                                   TensorInputSpec{.alternatives = accepted},
                                                   relays,
                                                   TensorFact::kDtype | TensorFact::kRank,
                                                   policy);
          EXPECT_TRUE(plan.ok()) << plan.json();
          EXPECT_EQ(find_diagnostic(plan, "PORT_CONTRACT_RELAXED"), nullptr) << plan.json();
        }
      }
    }
  }

  // The relay's frozen contract states the resolved range as one form per rank it admits.
  const ExecutionPlan forwarded =
      compile_chain(TensorOutputSpec{.alternatives = kRangeFirst},
                    TensorInputSpec{.representation = {.memory_kind = MemoryKind::kHost}});
  ASSERT_TRUE(forwarded.ok()) << forwarded.json();
  const auto* contract = relay_contract(forwarded);
  ASSERT_NE(contract, nullptr);
  std::vector<std::uint32_t> uint8_ranks;
  for (const auto& form : contract->alternatives) {
    if (form.representation.dtype &&
        detail::dl_data_type_exactly_equal(*form.representation.dtype, kUInt8)) {
      ASSERT_TRUE(form.representation.rank) << forwarded.json();
      uint8_ranks.push_back(*form.representation.rank);
    }
  }
  std::ranges::sort(uint8_ranks);
  EXPECT_EQ(uint8_ranks, (std::vector<std::uint32_t>{0U, 1U, 2U, 3U, 4U}));
}

// Restating a mixed family's resolved ranges counts every form it keeps, so a range that fills the
// form budget leaves no room for an open form or a later range. Such a family fails with a checker
// limit at the restatement, before a larger family is built, and one form fewer still compiles.
// REQ: COMPILE-114
// REQ: COMPILE-116
// REQ: COMPILE-123
// REQ: COMPILE-120
TEST(TensorPreservation, RestatedRankRangesStayWithinTheFormBudget) {
  constexpr DLDataType kFloat32{kDLFloat, 32U, 1U};
  const auto range = [](DLDataType dtype, std::uint32_t max_rank) {
    return TensorAlternative{.representation = {.memory_kind = MemoryKind::kHost, .dtype = dtype},
                             .bounds = TensorBounds{.max_rank = max_rank}};
  };
  const TensorAlternative open{
      .representation = {.memory_kind = MemoryKind::kHost, .dtype = kUInt16}};
  // Ranks 0 through 4095 are exactly the budget's 4096 forms.
  const TensorAlternative full = range(kUInt8, 4095U);
  const TensorAlternative large = range(kFloat32, 10000U);
  const std::vector<std::vector<TensorAlternative>> over_budget{
      {full, open}, {open, full}, {full, open, large}, {open, large}};
  const TensorInputSpec host{.representation = {.memory_kind = MemoryKind::kHost}};

  for (const auto policy : {MissingEvidencePolicy::kReject, MissingEvidencePolicy::kWarn}) {
    for (const auto& forms : over_budget) {
      const ExecutionPlan plan = compile_chain(TensorOutputSpec{.alternatives = forms},
                                               host,
                                               1U,
                                               TensorFact::kDtype | TensorFact::kRank,
                                               policy);
      ASSERT_FALSE(plan.ok());
      const auto* limit = find_diagnostic(plan, "PORT_CONTRACT_CHECKER_LIMIT");
      ASSERT_NE(limit, nullptr) << plan.json();
      EXPECT_TRUE(has_mismatch(*limit,
                               "rank",
                               "resolved rank interval exceeds the preserved-form budget",
                               "at most 4096 forms"))
          << plan.json();
    }

    const std::array within_budget{range(kUInt8, 4094U), open};
    const ExecutionPlan at_budget = compile_chain(TensorOutputSpec{.alternatives = within_budget},
                                                  host,
                                                  1U,
                                                  TensorFact::kDtype | TensorFact::kRank,
                                                  policy);
    EXPECT_TRUE(at_budget.ok()) << at_budget.json();
    const auto* contract = relay_contract(at_budget);
    ASSERT_NE(contract, nullptr);
    EXPECT_EQ(contract->alternatives.size(), 4096U);
  }
}

// A producer that bounds its rank without fixing it passes that range on, as the same range
// written as a rank family does. The range is then evidence, not a limit on an unknown rank.
// REQ: COMPILE-116
// REQ: COMPILE-123
// REQ: COMPILE-120
TEST(TensorPreservation, ARankRangePassesThroughLikeTheEquivalentFamily) {
  static constexpr std::array kRanks{TensorAlternative{
      .representation = {.memory_kind = MemoryKind::kHost},
      .ranks = {0U, 1U, 2U, 3U, 4U},
  }};
  const TensorOutputSpec bounded{
      .representation = {.memory_kind = MemoryKind::kHost},
      .bounds = TensorBounds{.max_rank = 4U},
  };
  const TensorOutputSpec family{.alternatives = kRanks};

  for (const TensorOutputSpec& camera : {bounded, family}) {
    const ExecutionPlan plan = compile_chain(
        camera, TensorInputSpec{.bounds = TensorBounds{.max_rank = 4U}}, 1U, TensorFact::kRank);
    EXPECT_TRUE(plan.ok()) << plan.json();

    const ExecutionPlan narrower = compile_chain(
        camera, TensorInputSpec{.bounds = TensorBounds{.max_rank = 2U}}, 1U, TensorFact::kRank);
    ASSERT_FALSE(narrower.ok());
    EXPECT_NE(find_diagnostic(narrower, "PHYSICAL_TENSOR_LAYOUT_MISMATCH"), nullptr)
        << narrower.json();
  }
}

// An output that passes its input's rank through cannot also promise a smaller rank bound than
// that input's producer may emit: no Tensor would satisfy the frozen contract. This fails even
// when no consumer requires a rank.
// REQ: COMPILE-116
// REQ: COMPILE-123
// REQ: COMPILE-120
TEST(TensorPreservation, APreservedRankAboveTheOutputBoundFailsCompilation) {
  const ExecutionPlan plan = compile_limited_chain(
      TensorOutputSpec{.representation = {.memory_kind = MemoryKind::kHost, .rank = 4U}},
      3U,
      TensorInputSpec{.representation = {.memory_kind = MemoryKind::kHost}});

  ASSERT_FALSE(plan.ok());
  const Diagnostic* diagnostic = find_diagnostic(plan, "PORT_CONTRACT_PRESERVATION_CONFLICT");
  ASSERT_NE(diagnostic, nullptr) << plan.json();
  EXPECT_TRUE(has_mismatch(*diagnostic, "max_rank", "4", "3")) << plan.json();
  EXPECT_NE(diagnostic->provided.find("camera.frames preserved from relay.input"),
            std::string::npos)
      << diagnostic->provided;
}

// An application assertion about a preserved fact is checked against the propagated value rather
// than silently replaced by it.
// REQ: COMPILE-116
// REQ: COMPILE-123
// REQ: COMPILE-120
TEST(TensorPreservation, AnAssertionAboutAPreservedRankMustAgreeWithIt) {
  const TensorOutputSpec camera{.representation = {.memory_kind = MemoryKind::kHost, .rank = 3U}};
  const TensorInputSpec viewer{.representation = {.memory_kind = MemoryKind::kHost}};

  const ExecutionPlan contradicted =
      compile_limited_chain(camera, 4U, viewer, TensorOutputSpec{.representation = {.rank = 4U}});
  ASSERT_FALSE(contradicted.ok());
  const Diagnostic* diagnostic =
      find_diagnostic(contradicted, "PORT_CONTRACT_PRESERVATION_CONFLICT");
  ASSERT_NE(diagnostic, nullptr) << contradicted.json();
  EXPECT_TRUE(has_mismatch(*diagnostic, "rank", "3", "4")) << contradicted.json();
  EXPECT_NE(diagnostic->provided.find("application-declared on relay.output"), std::string::npos)
      << diagnostic->provided;

  const ExecutionPlan agreed =
      compile_limited_chain(camera, 4U, viewer, TensorOutputSpec{.representation = {.rank = 3U}});
  EXPECT_TRUE(agreed.ok()) << agreed.json();
}

// A camera that states only its memory kind leaves the relay's preserved facts unknown. The
// application's assertion about them then stands as the relay's promise, which every emit is
// checked against, rather than being replaced by the camera's silence. A camera that does state
// them is still checked against the assertion.
// REQ: COMPILE-116
// REQ: COMPILE-123
// REQ: COMPILE-120
TEST(TensorPreservation, AnAssertionStandsWhereTheProducerStatesNothing) {
  constexpr auto kPreserved = TensorFact::kDtype | TensorFact::kRank | TensorFact::kStrides;
  constexpr auto kAsserted = TensorContractValueOrigin::kApplicationAssertion;
  const TensorOutputSpec assertion{.representation = {
                                       .dtype = kUInt8,
                                       .rank = 3U,
                                       .strides = TensorStridePolicy::kContiguousOnly,
                                   }};
  const TensorOutputSpec camera{.representation = {.memory_kind = MemoryKind::kHost}};
  const TensorInputSpec any{.representation = {.memory_kind = MemoryKind::kHost}};
  const TensorInputSpec contiguous_image{.representation = {
                                             .memory_kind = MemoryKind::kHost,
                                             .dtype = kUInt8,
                                             .rank = 3U,
                                             .strides = TensorStridePolicy::kContiguousOnly,
                                         }};

  for (const TensorInputSpec& viewer : {any, contiguous_image}) {
    const ExecutionPlan plan = compile_limited_chain(camera, 4U, viewer, assertion, kPreserved);
    ASSERT_TRUE(plan.ok()) << plan.json();
    const TensorContractRecord* contract = relay_contract(plan);
    ASSERT_NE(contract, nullptr) << plan.json();
    EXPECT_EQ(contract->representation.dtype->bits, 8U);
    EXPECT_EQ(contract->representation.rank, 3U);
    EXPECT_EQ(contract->representation.strides, TensorStridePolicy::kContiguousOnly);
    EXPECT_EQ(contract->origins.dtype, kAsserted);
    EXPECT_EQ(contract->origins.rank, kAsserted);
    EXPECT_EQ(contract->origins.strides, kAsserted);
  }

  const ExecutionPlan contradicted = compile_limited_chain(
      TensorOutputSpec{.representation = {.memory_kind = MemoryKind::kHost, .dtype = kUInt16}},
      4U,
      any,
      assertion,
      kPreserved);
  ASSERT_FALSE(contradicted.ok());
  const Diagnostic* diagnostic =
      find_diagnostic(contradicted, "PORT_CONTRACT_PRESERVATION_CONFLICT");
  ASSERT_NE(diagnostic, nullptr) << contradicted.json();
  EXPECT_TRUE(has_mismatch(*diagnostic, "dtype", "uint16", "uint8")) << contradicted.json();
}

// Three axis bounds under a rank bound of four admit ranks 3 and 4. A relay that preserves only
// the rank passes on that rank set without the axis extents, as it does the same set written as a
// rank family, so a consumer that accepts ranks 3 and 4 is proved with or without the relay.
// REQ: COMPILE-116
// REQ: COMPILE-123
// REQ: COMPILE-120
TEST(TensorPreservation, AnAxisBoundedRankRangeKeepsItsLowestRank) {
  static constexpr std::array<std::int64_t, 3U> kShape{8, 8, 3};
  static constexpr std::array kFamily{TensorAlternative{
      .representation = {.memory_kind = MemoryKind::kHost, .dtype = kUInt8},
      .ranks = {3U, 4U},
  }};
  static constexpr std::array kAccepted{TensorAlternative{.ranks = {3U, 4U}}};
  const TensorOutputSpec bounded{
      .representation = {.memory_kind = MemoryKind::kHost, .dtype = kUInt8},
      .bounds = tensor_bounds(TensorShapeView{kShape}, {.max_rank = 4U}),
  };
  const TensorOutputSpec family{.alternatives = kFamily};

  for (const TensorOutputSpec& camera : {bounded, family}) {
    for (const std::size_t relays : {0U, 1U}) {
      const ExecutionPlan plan =
          compile_chain(camera, {.alternatives = kAccepted}, relays, TensorFact::kRank);
      EXPECT_TRUE(plan.ok()) << plan.json();
    }
    // Rank 3 still reaches a consumer behind the relay that accepts only rank 4.
    const ExecutionPlan rank4 =
        compile_chain(camera, {.representation = {.rank = 4U}}, 1U, TensorFact::kRank);
    ASSERT_FALSE(rank4.ok());
    EXPECT_NE(find_diagnostic(rank4, "PHYSICAL_TENSOR_LAYOUT_MISMATCH"), nullptr) << rank4.json();
  }

  // With as many axis bounds as its rank bound the rank is exact, so an application may assert it
  // on a relay that preserves it.
  const ExecutionPlan exact = compile_limited_chain(
      TensorOutputSpec{
          .representation = {.memory_kind = MemoryKind::kHost, .dtype = kUInt8},
          .bounds = tensor_bounds(TensorShapeView{kShape}),
      },
      4U,
      TensorInputSpec{.representation = kHostUInt8Image},
      TensorOutputSpec{.representation = {.rank = 3U}});
  EXPECT_TRUE(exact.ok()) << exact.json();
}

// REQ: COMPILE-116
// REQ: COMPILE-123
// REQ: COMPILE-120
TEST(TensorPreservation, APreservedFactCannotAlsoBeDeclared) {
  Graph graph{"tensor-preservation-conflict"};
  test::add_compile_test_default_clock(graph);

  try {
    static_cast<void>(graph.op<Relay>("relay", TensorFact::kDtype, kHostUInt8Image));
    ADD_FAILURE() << "expected GRAPH_TENSOR_PRESERVATION_CONFLICT";
  } catch (const RuntimeError& error) {
    // Key assertion: the message names the output, the input, the fact and the fix.
    const std::string_view message{error.what()};
    EXPECT_NE(message.find("GRAPH_TENSOR_PRESERVATION_CONFLICT output=output input=input "
                           "facts=dtype reason=the output both declares and preserves these facts"),
              std::string_view::npos)
        << message;
    EXPECT_NE(message.find("remedy=drop them from the output's own declaration"),
              std::string_view::npos)
        << message;
    EXPECT_NE(message.find("operator=relay"), std::string_view::npos) << message;
  }
}

// REQ: COMPILE-116
// REQ: COMPILE-123
// REQ: COMPILE-120
TEST(TensorPreservation, APooledPendingRankRemainsUnresolved) {
  const TensorContractRecord declared{
      .role = TensorContractRole::kOutput,
      .representation = {.memory_kind = MemoryKind::kHost},
      .max_rank = 4U,
      .origins = {.rank = TensorContractValueOrigin::kPropagatedFromInput},
  };
  const auto result = detail::tensor_provider_coverage(MemoryKind::kHost,
                                                       {.max_rank = 4U, .max_byte_span = 4096U},
                                                       {},
                                                       declared.representation,
                                                       TensorRepresentation{.rank = 3U},
                                                       std::nullopt,
                                                       &declared);
  EXPECT_EQ(result.outcome, detail::TensorCoverageOutcome::kUnresolved);
  EXPECT_TRUE(result.incompatible.empty());
}

class ByteDerivedCamera final : public Operator<> {
 public:
  explicit ByteDerivedCamera(bool alternative) : alternative_(alternative) {}
  void setup(OperatorSpec& spec) override {
    static constexpr std::array kForms{TensorAlternative{.representation = kHostUInt8Image}};
    const auto output_spec =
        alternative_
            ? TensorOutputSpec{.storage = TensorOutputStorage::kRuntimePool, .alternatives = kForms}
            : TensorOutputSpec{.representation = kHostUInt8Image,
                               .storage = TensorOutputStorage::kRuntimePool};
    spec.output(output, "frames").produces_tensor(output_spec, tensor_byte_span(4096U));
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }
  Output<Tensor> output;

 private:
  bool alternative_;
};

// REQ: COMPILE-116
// REQ: COMPILE-123
// REQ: COMPILE-120
TEST(TensorPreservation, DerivedByteBoundsSurviveAlternativesAndForwarding) {
  for (const bool alternative : {false, true}) {
    for (const bool forward : {false, true}) {
      for (const std::uint64_t bound : {8192U, 2048U}) {
        Graph graph{"derived-byte-preservation"};
        test::add_compile_test_default_clock(graph);
        const auto source = graph.op<ByteDerivedCamera>("camera", alternative);
        const auto sink =
            graph.op<Viewer>("viewer",
                             TensorInputSpec{.representation = kHostUInt8Image,
                                             .bounds = TensorBounds{.max_byte_span = bound}});
        if (forward) {
          const auto relay = graph.op<Relay>(
              "relay", TensorFact::kBounds | TensorFact::kDtype | TensorFact::kRank);
          graph.add_flow(source->output, relay->input);
          graph.add_flow(relay->output, sink->input);
        } else {
          graph.add_flow(source->output, sink->input);
        }
        const auto plan = compile(graph, test::strict_port_contract_options());
        EXPECT_EQ(plan.ok(), bound == 8192U) << plan.json();
        if (bound == 2048U) {
          EXPECT_NE(find_diagnostic(plan, "PHYSICAL_TENSOR_LAYOUT_MISMATCH"), nullptr)
              << plan.json();
        }
      }
    }
  }
}

// REQ: COMPILE-117
TEST(TensorPreservation, RefinedAlternativesKeepSharedDerivedBounds) {
  for (const std::uint64_t required : {3072U, 8192U}) {
    Graph graph{"refined-derived-byte-preservation"};
    test::add_compile_test_default_clock(graph);
    auto source = graph.op<ByteDerivedCamera>("source", false);
    const std::array forms{TensorAlternative{.representation = kHostUInt8Image}};
    graph.configure(source->output).produces_tensor(TensorOutputSpec{.alternatives = forms});
    auto relay =
        graph.op<Relay>("relay", TensorFact::kBounds | TensorFact::kDtype | TensorFact::kRank);
    auto sink =
        graph.op<Viewer>("sink",
                         TensorInputSpec{.representation = kHostUInt8Image,
                                         .bounds = TensorBounds{.max_byte_span = required}});
    graph.add_flow(source->output, relay->input);
    graph.add_flow(relay->output, sink->input);
    const auto plan = compile(graph, test::strict_port_contract_options());
    EXPECT_EQ(plan.ok(), required >= 4096U) << plan.json();
  }
}

// REQ: COMPILE-117
TEST(TensorPreservation, RefinementNeverWidensTighterAlternativeByteBounds) {
  TensorContractRecord setup{
      .role = TensorContractRole::kOutput,
      .representation = kHostUInt8Image,
      .max_byte_span = 4096U,
      .storage = TensorOutputStorage::kRuntimePool,
      .origins = {.max_byte_span = TensorContractValueOrigin::kCompilerDerivedByteSpan}};
  for (const std::uint64_t authored : {2048U, 8192U}) {
    TensorContractRecord refinement{.role = TensorContractRole::kOutput};
    refinement.alternatives.push_back(
        TensorAlternativeRecord{.representation = kHostUInt8Image, .max_byte_span = authored});
    const auto effective = detail::resolve_output_tensor_contract(setup, refinement);
    ASSERT_TRUE(effective);
    ASSERT_EQ(effective->alternatives.size(), 1U);
    EXPECT_EQ(effective->alternatives.front().max_byte_span,
              std::min(authored, std::uint64_t{4096U}));
  }
}

TopicOptions preserved_import_options(bool typed = true) {
  TopicOptions options;
  options.endpoint_name = "preserved-import";
  auto representation = kHostUInt8Image;
  if (!typed) {
    representation.dtype.reset();
  }
  options.tensor = TensorBoundaryContract{
      .representation = representation,
      .bounds = TensorBounds{.max_rank = 3U, .max_byte_span = 4096U},
  };
  return options;
}

class ImportedTensorGraph final : public Graph {
 public:
  Output<Tensor> frames{"frames"};

 protected:
  void compose() override {
    auto imported = import_topic<Tensor>("holomq://preserved-import", preserved_import_options());
    export_output(frames, imported.output());
  }
};

// REQ: COMPILE-116
// REQ: COMPILE-123
// REQ: COMPILE-120
TEST(TensorPreservation, ImportedBoundaryFactsSurviveRelaysAndGraphAliases) {
  for (const bool alias : {false, true}) {
    for (const bool forward : {false, true}) {
      Graph graph{"preserved-import"};
      test::add_compile_test_default_clock(graph);
      auto sink = graph.op<Viewer>("sink",
                                   TensorInputSpec{.representation = kHostUInt8Image,
                                                   .bounds = TensorBounds{.max_byte_span = 8192U}});
      const auto connect = [&](const Output<Tensor>& output) {
        if (forward) {
          auto relay = graph.op<Relay>(
              "relay", TensorFact::kDtype | TensorFact::kRank | TensorFact::kBounds);
          graph.add_flow(output, relay->input);
          graph.add_flow(relay->output, sink->input);
        } else {
          graph.add_flow(output, sink->input);
        }
      };
      if (alias) {
        auto child = graph.embed<ImportedTensorGraph>("imported");
        connect(child->frames);
      } else {
        auto imported =
            graph.import_topic<Tensor>("holomq://preserved-import", preserved_import_options());
        connect(imported.output());
      }
      const auto plan = compile(graph, test::strict_port_contract_options());
      EXPECT_TRUE(plan.ok()) << plan.json();
    }
  }
}

// REQ: COMPILE-116
// REQ: COMPILE-123
// REQ: COMPILE-120
TEST(TensorPreservation, UnstatedImportedFactsRemainUnresolved) {
  Graph graph{"untyped-preserved-import"};
  test::add_compile_test_default_clock(graph);
  auto imported =
      graph.import_topic<Tensor>("holomq://preserved-import", preserved_import_options(false));
  auto relay = graph.op<Relay>("relay");
  auto sink = graph.op<Viewer>("sink", TensorInputSpec{.representation = kHostUInt8Image});
  graph.add_flow(imported.output(), relay->input);
  graph.add_flow(relay->output, sink->input);
  const auto plan = compile(graph, test::strict_port_contract_options());
  EXPECT_FALSE(plan.ok());
  EXPECT_TRUE(test::has_diagnostic(plan, "PORT_CONTRACT_UNRESOLVED")) << plan.json();
}

// REQ: COMPILE-116
// REQ: COMPILE-123
// REQ: COMPILE-120
TEST(TensorPreservation, AxisImpliedRanksSurviveTheMaskBoundary) {
  for (const std::uint32_t rank : {31U, 32U}) {
    const std::vector<std::int64_t> shape(rank, 1);
    const TensorOutputSpec camera{
        .representation = {.memory_kind = MemoryKind::kHost, .dtype = kUInt8},
        .bounds = tensor_bounds(TensorShapeView{shape})};
    for (const std::size_t relays : {0U, 1U}) {
      const auto plan =
          compile_chain(camera, {.representation = {.rank = rank}}, relays, TensorFact::kRank);
      EXPECT_TRUE(plan.ok()) << plan.json();
    }
  }
  const std::vector<std::int64_t> shape(31U, 1);
  const TensorOutputSpec camera{
      .representation = {.memory_kind = MemoryKind::kHost, .dtype = kUInt8},
      .bounds = tensor_bounds(TensorShapeView{shape}, {.max_rank = 32U})};
  constexpr std::array forms{TensorAlternative{.representation = {.rank = 31U}},
                             TensorAlternative{.representation = {.rank = 32U}}};
  for (const std::size_t relays : {0U, 1U}) {
    EXPECT_TRUE(compile_chain(camera, {.alternatives = forms}, relays, TensorFact::kRank).ok());
    if (relays == 0U) {
      EXPECT_THROW(static_cast<void>(compile_chain(
                       camera, {.representation = {.rank = 32U}}, relays, TensorFact::kRank)),
                   RuntimeError);
    } else {
      EXPECT_FALSE(
          compile_chain(camera, {.representation = {.rank = 32U}}, relays, TensorFact::kRank).ok());
    }
  }
}

// REQ: COMPILE-114
// REQ: COMPILE-116
// REQ: COMPILE-123
// REQ: COMPILE-120
TEST(TensorPreservation, AnUnrepresentableRankIntervalFailsBeforeExpansion) {
  constexpr std::array<std::int64_t, 1> shape{1};
  const TensorOutputSpec camera{
      .representation = {.memory_kind = MemoryKind::kHost, .dtype = kUInt8},
      .bounds = tensor_bounds(TensorShapeView{shape},
                              {.max_rank = std::numeric_limits<std::uint32_t>::max()})};
  const auto plan = compile_chain(
      camera, {.representation = {.memory_kind = MemoryKind::kHost}}, 1U, TensorFact::kRank);
  EXPECT_FALSE(plan.ok());
  EXPECT_NE(find_diagnostic(plan, "PORT_CONTRACT_CHECKER_LIMIT"), nullptr) << plan.json();
}

// REQ: COMPILE-113
// REQ: COMPILE-114
// REQ: COMPILE-116
// REQ: COMPILE-123
// REQ: COMPILE-120
TEST(TensorPreservation, AProofAtOrBeyondTheBudgetNeverReplacesTheAssertion) {
  std::array<DLDataType, 16> dtypes;
  for (std::size_t i = 0; i < dtypes.size(); ++i) {
    dtypes[i] = DLDataType{kDLUInt, 8U, static_cast<std::uint16_t>(i + 1U)};
  }
  const std::array upstream{TensorAlternative{
      .representation = {.memory_kind = MemoryKind::kHost},
      .ranks = {0U,  1U,  2U,  3U,  4U,  5U,  6U,  7U,  8U,  9U,  10U, 11U, 12U, 13U, 14U, 15U,
                16U, 17U, 18U, 19U, 20U, 21U, 22U, 23U, 24U, 25U, 26U, 27U, 28U, 29U, 30U, 31U},
      .dtypes = dtypes}};
  for (const std::size_t count : {8U, 9U}) {
    std::vector<TensorAlternative> assertion;
    for (std::size_t i = 0; i < count; ++i) {
      assertion.push_back(TensorAlternative{
          .representation = {.memory_kind = MemoryKind::kHost, .dtype = dtypes[i]},
          .ranks = {0U,  1U,  2U,  3U,  4U,  5U,  6U,  7U,  8U,  9U,  10U,
                    11U, 12U, 13U, 14U, 15U, 16U, 17U, 18U, 19U, 20U, 21U,
                    22U, 23U, 24U, 25U, 26U, 27U, 28U, 29U, 30U, 31U}});
    }
    for (const auto policy : {MissingEvidencePolicy::kReject, MissingEvidencePolicy::kWarn}) {
      Graph graph{"preservation-budget"};
      test::add_compile_test_default_clock(graph);
      const auto camera = graph.op<Camera>("camera", TensorOutputSpec{.alternatives = upstream});
      const auto relay = graph.op<Relay>("relay");
      graph.configure(relay->output).produces_tensor(TensorOutputSpec{.alternatives = assertion});
      const auto viewer = graph.op<Viewer>(
          "viewer", TensorInputSpec{.representation = {.memory_kind = MemoryKind::kHost}});
      graph.add_flow(camera->output, relay->input);
      graph.add_flow(relay->output, viewer->input);
      CompileOptions options;
      options.missing_tensor_evidence = policy;
      const auto plan = compile(graph, options);
      EXPECT_FALSE(plan.ok());
      EXPECT_NE(find_diagnostic(plan,
                                count == 9U ? "PORT_CONTRACT_CHECKER_LIMIT"
                                            : "PORT_CONTRACT_PRESERVATION_CONFLICT"),
                nullptr)
          << plan.json();
      const auto output =
          std::ranges::find(plan.ports(), std::string{"output"}, &PortPlanRecord::local_name);
      ASSERT_NE(output, plan.ports().end());
      ASSERT_TRUE(output->tensor_contract);
      EXPECT_EQ(output->tensor_contract->alternatives.size(), count);
    }
  }
}

// REQ: COMPILE-114
// REQ: COMPILE-116
// REQ: COMPILE-123
// REQ: COMPILE-120
TEST(TensorPreservation, CompleteDeclarationsSurviveEquivalentUpstreamFamilies) {
  const std::array declared{
      TensorAlternative{
          .representation = {.memory_kind = MemoryKind::kHost, .dtype = kUInt8, .rank = 1U}},
      TensorAlternative{
          .representation = {.memory_kind = MemoryKind::kHost, .dtype = kUInt16, .rank = 1U}}};
  for (unsigned spelling : {0U, 1U, 2U}) {
    const std::array upstream{
        TensorAlternative{.representation = {.memory_kind = MemoryKind::kHost, .rank = 1U},
                          .bounds = tensor_bounds(64U)},
        TensorAlternative{.representation = {.memory_kind = MemoryKind::kHost, .rank = 1U},
                          .bounds = tensor_bounds(32U)}};
    const TensorOutputSpec source =
        spelling == 0U
            ? TensorOutputSpec{.representation = {.memory_kind = MemoryKind::kHost, .rank = 1U},
                               .bounds = tensor_bounds(64U)}
            : TensorOutputSpec{.alternatives = std::span{upstream}.first(spelling == 1U ? 1U : 2U)};
    const auto plan =
        compile_limited_chain(source,
                              2U,
                              TensorInputSpec{.representation = {.memory_kind = MemoryKind::kHost}},
                              TensorOutputSpec{.alternatives = declared},
                              TensorFact::kRank);
    ASSERT_TRUE(plan.ok()) << plan.json();
    const auto* actual = relay_contract(plan);
    ASSERT_NE(actual, nullptr);
    ASSERT_EQ(actual->alternatives.size(), 2U);
    const auto expected =
        detail::normalize_tensor_input_spec(TensorInputSpec{.alternatives = declared});
    ASSERT_TRUE(expected);
    EXPECT_EQ(detail::evaluate_tensor_coverage(detail::tensor_contract_facts(*actual),
                                               detail::tensor_contract_facts(*expected))
                  .outcome,
              detail::TensorCoverageOutcome::kSatisfied);
    const auto float_tensor = detail::normalize_tensor_input_spec(TensorInputSpec{
        .representation = {
            .memory_kind = MemoryKind::kHost, .dtype = DLDataType{kDLFloat, 32U, 1U}, .rank = 1U}});
    ASSERT_TRUE(float_tensor);
    EXPECT_EQ(detail::evaluate_tensor_coverage(detail::tensor_contract_facts(*float_tensor),
                                               detail::tensor_contract_facts(*actual))
                  .outcome,
              detail::TensorCoverageOutcome::kIncompatible);
  }
}

// REQ: COMPILE-116
// REQ: COMPILE-123
// REQ: COMPILE-120
TEST(TensorPreservation, SelectedFactsKeepTheDeclarationsCorrelatedConstraints) {
  const std::array declared{
      TensorAlternative{
          .representation = {.memory_kind = MemoryKind::kHost, .dtype = kUInt8, .rank = 1U}},
      TensorAlternative{
          .representation = {.memory_kind = MemoryKind::kHost, .dtype = kUInt16, .rank = 2U}}};
  for (const auto dtype : {kUInt8, kUInt16}) {
    const auto plan = compile_limited_chain(
        TensorOutputSpec{
            .representation = {.memory_kind = MemoryKind::kHost, .dtype = dtype, .rank = 1U}},
        2U,
        TensorInputSpec{.representation = {.memory_kind = MemoryKind::kHost}},
        TensorOutputSpec{.alternatives = declared},
        TensorFact::kDtype);
    ASSERT_TRUE(plan.ok()) << plan.json();
    const auto* actual = relay_contract(plan);
    ASSERT_NE(actual, nullptr);
    ASSERT_EQ(actual->alternatives.size(), 1U);
    EXPECT_EQ(actual->alternatives.front().representation.dtype->bits, dtype.bits);
    EXPECT_EQ(actual->alternatives.front().representation.rank, dtype.bits == 8U ? 1U : 2U);
  }
}

class PendingRankRelay final : public Operator<> {
 public:
  explicit PendingRankRelay(TensorOutputSpec declared) : declared_(declared) {}
  void setup(OperatorSpec& spec) override {
    spec.input(input, "input");
    spec.output(output, "output").produces_tensor(declared_).preserves(input, TensorFact::kRank);
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }
  Input<Tensor> input;
  Output<Tensor> output;

 private:
  TensorOutputSpec declared_;
};

// REQ: COMPILE-113
// REQ: COMPILE-116
// REQ: COMPILE-123
// REQ: COMPILE-120
TEST(TensorPreservation, PendingAxisBoundedRanksKeepTheirDomainAcrossRelays) {
  for (const auto minimum : {0U, 2U, 31U, 32U}) {
    const auto maximum = minimum < 31U ? minimum + 2U : minimum + 1U;
    const auto selected_rank = minimum + 1U;
    const auto outside_rank = minimum == 0U ? maximum + 1U : minimum - 1U;
    const std::vector<TensorAxisBounds> axes(minimum, TensorAxisBounds{8U, 0U});
    const TensorOutputSpec bounded{.representation = {.memory_kind = MemoryKind::kHost},
                                   .bounds = TensorBounds{.max_rank = maximum, .axes = axes}};
    const std::array forms{
        TensorAlternative{.representation = {.memory_kind = MemoryKind::kHost, .dtype = kUInt8},
                          .bounds = TensorBounds{.max_rank = maximum, .axes = axes}},
        TensorAlternative{.representation = {.memory_kind = MemoryKind::kHost, .dtype = kUInt16},
                          .bounds = TensorBounds{.max_rank = maximum, .axes = axes}}};
    for (const bool asserted : {false, true}) {
      for (const bool resolved : {false, true}) {
        for (const auto policy : {MissingEvidencePolicy::kReject, MissingEvidencePolicy::kWarn}) {
          for (const auto relays : {1U, 2U}) {
            for (const auto rank : {outside_rank, selected_rank}) {
              Graph graph{"pending-rank-domain"};
              test::add_compile_test_default_clock(graph);
              const auto camera = graph.op<Camera>(
                  "camera",
                  TensorOutputSpec{.representation = {.memory_kind = MemoryKind::kHost,
                                                      .rank = resolved
                                                                  ? std::optional{selected_rank}
                                                                  : std::nullopt}});
              const auto first = graph.op<PendingRankRelay>("first", bounded);
              if (asserted)
                graph.configure(first->output)
                    .produces_tensor(TensorOutputSpec{.alternatives = forms});
              graph.add_flow(camera->output, first->input);
              const auto viewer = graph.op<Viewer>(
                  "viewer",
                  TensorInputSpec{
                      .representation = {.memory_kind = MemoryKind::kHost, .rank = rank}});
              try {
                if (relays == 2U) {
                  const auto second = graph.op<Relay>("second", TensorFact::kRank);
                  graph.add_flow(first->output, second->input);
                  graph.add_flow(second->output, viewer->input);
                } else {
                  graph.add_flow(first->output, viewer->input);
                }
              } catch (const RuntimeError& error) {
                ASSERT_EQ(rank, outside_rank) << error.what();
                EXPECT_NE(std::string{error.what()}.find("GRAPH_TENSOR_LAYOUT_EDGE_CONFLICT"),
                          std::string::npos);
                continue;
              }
              CompileOptions options;
              options.missing_tensor_evidence = policy;
              const auto plan = compile(graph, options);
              EXPECT_EQ(
                  plan.ok(),
                  rank == selected_rank && (resolved || policy == MissingEvidencePolicy::kWarn))
                  << plan.json();
              if (rank == outside_rank)
                EXPECT_NE(find_diagnostic(plan, "PHYSICAL_TENSOR_LAYOUT_MISMATCH"), nullptr)
                    << plan.json();
              else if (!resolved)
                EXPECT_NE(find_diagnostic(plan,
                                          policy == MissingEvidencePolicy::kWarn
                                              ? "PORT_CONTRACT_RELAXED"
                                              : "PORT_CONTRACT_UNRESOLVED"),
                          nullptr)
                    << plan.json();
            }
          }
        }
      }
    }
  }
}

class UnstatedFactRelay final : public Operator<> {
 public:
  explicit UnstatedFactRelay(TensorRankSet ranks = {}) : ranks_(ranks) {}
  void setup(OperatorSpec& spec) override {
    spec.input(input, "input");
    spec.output(output, "output")
        .produces_tensor(
            TensorOutputSpec{.representation = {.memory_kind = MemoryKind::kHost,
                                                .strides = TensorStridePolicy::kContiguousOnly},
                             .bounds = TensorBounds{.max_rank = 4U},
                             .ranks = ranks_})
        .preserves(input);
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }
  Input<Tensor> input;
  Output<Tensor> output;

 private:
  TensorRankSet ranks_;
};

// REQ: COMPILE-116
// REQ: COMPILE-123
// REQ: COMPILE-120
TEST(TensorPreservation, DefaultKeepsDeclaredFactsAndForwardsTheRemainingFamily) {
  Graph graph{"default-preservation"};
  test::add_compile_test_default_clock(graph);
  const auto camera =
      graph.op<Camera>("camera",
                       TensorOutputSpec{.representation = {.memory_kind = MemoryKind::kHost},
                                        .ranks = {3U, 4U},
                                        .dtypes = {dtype::kUInt8, dtype::kUInt16}});
  const auto first = graph.op<UnstatedFactRelay>("first");
  const auto second = graph.op<UnstatedFactRelay>("second");
  const auto sink = graph.op<Viewer>(
      "sink",
      TensorInputSpec{.representation = {.memory_kind = MemoryKind::kHost,
                                         .strides = TensorStridePolicy::kContiguousOnly},
                      .ranks = {3U, 4U},
                      .dtypes = {dtype::kUInt8, dtype::kUInt16}});
  graph.add_flow(camera->output, first->input);
  graph.add_flow(first->output, second->input);
  graph.add_flow(second->output, sink->input);
  const auto plan = compile(graph, test::strict_port_contract_options());
  EXPECT_TRUE(plan.ok()) << plan.json();
}

// REQ: COMPILE-116
// REQ: COMPILE-123
// REQ: COMPILE-120
TEST(TensorPreservation, DefaultKeepsItsOwnRankFamilyClosedDuringAuthoring) {
  Graph graph{"default-own-rank-family"};
  test::add_compile_test_default_clock(graph);
  const auto source = graph.op<Camera>(
      "camera",
      TensorOutputSpec{.representation = {
                           .memory_kind = MemoryKind::kHost, .dtype = dtype::kUInt8, .rank = 3U}});
  const auto relay = graph.op<UnstatedFactRelay>("relay", TensorRankSet{2U, 4U});
  const auto allowed = graph.op<Viewer>("allowed", TensorInputSpec{.ranks = {2U, 4U}});
  graph.add_flow(source->output, relay->input);
  graph.add_flow(relay->output, allowed->input);
  const auto plan = compile(graph, test::strict_port_contract_options());
  EXPECT_TRUE(plan.ok()) << plan.json();
  const auto excluded =
      graph.op<Viewer>("excluded", TensorInputSpec{.representation = {.rank = 3U}});
  EXPECT_THROW(graph.add_flow(relay->output, excluded->input), RuntimeError);
}

// A rank-changing transform owns its output geometry; a default relay owns only what it states.
class DefaultFactRelay final : public Operator<> {
 public:
  explicit DefaultFactRelay(TensorOutputSpec declaration,
                            TensorFact extra = static_cast<TensorFact>(0U),
                            bool default_first = true)
      : declaration_(std::move(declaration)), extra_(extra), default_first_(default_first) {}
  void setup(OperatorSpec& spec) override {
    spec.input(input, "input");
    auto& builder = spec.output(output, "output").produces_tensor(declaration_);
    if (default_first_)
      builder.preserves(input);
    if (extra_ != static_cast<TensorFact>(0U))
      builder.preserves(input, extra_);
    if (!default_first_)
      builder.preserves(input);
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }
  Input<Tensor> input;
  Output<Tensor> output;

 private:
  TensorOutputSpec declaration_;
  TensorFact extra_;
  bool default_first_;
};

// REQ: COMPILE-114
// REQ: COMPILE-116
// REQ: COMPILE-123
// REQ: COMPILE-120
TEST(TensorPreservation, OwnedSingletonRanksAllowExplicitDtypePreservation) {
  Graph graph{"singleton-preservation"};
  test::add_compile_test_default_clock(graph);
  const auto camera =
      graph.op<Camera>("camera", TensorOutputSpec{.representation = kHostUInt8Image});
  const auto relay = graph.op<DefaultFactRelay>(
      "relay",
      TensorOutputSpec{.representation = {.memory_kind = MemoryKind::kHost}, .ranks = {3U}},
      TensorFact::kDtype);
  graph.add_flow(camera->output, relay->input);
  const auto plan = compile(graph, test::strict_port_contract_options());
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto* output = relay_contract(plan);
  ASSERT_NE(output, nullptr);
  EXPECT_TRUE(output->alternatives.empty());
  EXPECT_EQ(output->representation.rank, 3U);
  ASSERT_TRUE(output->representation.dtype);
  EXPECT_EQ(output->representation.dtype->bits, 8U);
}

// REQ: COMPILE-116
// REQ: COMPILE-123
// REQ: COMPILE-120
TEST(TensorPreservation, DefaultAssertionsMustAgreeWithTheProducer) {
  const TensorOutputSpec camera{.representation = kHostUInt8Image};
  const TensorInputSpec any{.representation = {.memory_kind = MemoryKind::kHost}};
  for (const auto rank : {3U, 4U}) {
    const auto plan = compile_limited_chain(
        camera, 4U, any, TensorOutputSpec{.representation = {.rank = rank}}, std::nullopt);
    if (rank == 3U) {
      ASSERT_TRUE(plan.ok()) << plan.json();
      const auto* output = relay_contract(plan);
      ASSERT_NE(output, nullptr);
      EXPECT_EQ(output->representation.rank, 3U);
      EXPECT_EQ(output->origins.rank, TensorContractValueOrigin::kPropagatedFromInput);
    } else {
      ASSERT_FALSE(plan.ok());
      const auto* diagnostic = find_diagnostic(plan, "PORT_CONTRACT_PRESERVATION_CONFLICT");
      ASSERT_NE(diagnostic, nullptr) << plan.json();
      ASSERT_TRUE(diagnostic->detail);
      ASSERT_EQ(diagnostic->detail->mismatches.size(), 1U);
      EXPECT_TRUE(has_mismatch(*diagnostic, "rank", "3", "4")) << plan.json();
      EXPECT_NE(diagnostic->provided.find("camera.frames preserved from relay.input"),
                std::string::npos)
          << diagnostic->provided;
      EXPECT_NE(diagnostic->provided.find("application-declared on relay.output"),
                std::string::npos)
          << diagnostic->provided;
    }
  }
  const auto silent =
      compile_limited_chain(TensorOutputSpec{.representation = {.memory_kind = MemoryKind::kHost}},
                            4U,
                            any,
                            TensorOutputSpec{.representation = {.rank = 3U}},
                            std::nullopt);
  ASSERT_TRUE(silent.ok()) << silent.json();
  ASSERT_NE(relay_contract(silent), nullptr);
  EXPECT_EQ(relay_contract(silent)->origins.rank, TensorContractValueOrigin::kApplicationAssertion);
}

// REQ: COMPILE-116
// REQ: COMPILE-123
// REQ: COMPILE-120
TEST(TensorPreservation, DefaultRankChangeDoesNotInheritUpstreamGeometry) {
  const std::array axes{
      TensorAxisBounds{8U, 0U}, TensorAxisBounds{8U, 0U}, TensorAxisBounds{3U, 0U}};
  for (const bool bounded : {false, true}) {
    for (const auto rank : {2U, 4U}) {
      Graph graph{"default-rank-change"};
      test::add_compile_test_default_clock(graph);
      const auto camera = graph.op<Camera>(
          "camera",
          TensorOutputSpec{.representation = kHostUInt8Image,
                           .bounds = bounded
                                         ? std::optional{TensorBounds{
                                               .max_rank = 3U, .max_byte_span = 256U, .axes = axes}}
                                         : std::nullopt});
      const auto relay = graph.op<DefaultFactRelay>(
          "relay",
          TensorOutputSpec{.representation = {.memory_kind = MemoryKind::kHost, .rank = rank}});
      const auto viewer = graph.op<Viewer>(
          "viewer", TensorInputSpec{.representation = {.dtype = kUInt8, .rank = rank}});
      graph.add_flow(camera->output, relay->input);
      graph.add_flow(relay->output, viewer->input);
      const auto plan = compile(graph, test::strict_port_contract_options());
      ASSERT_TRUE(plan.ok()) << plan.json();
      const auto* output = relay_contract(plan);
      ASSERT_NE(output, nullptr);
      EXPECT_EQ(output->representation.rank, rank);
      EXPECT_EQ(output->max_rank, rank);
      EXPECT_TRUE(output->axes.empty());
      EXPECT_FALSE(output->max_byte_span);
      EXPECT_EQ(output->origins.rank, TensorContractValueOrigin::kAuthored);
    }
  }
}

// REQ: COMPILE-116
// REQ: COMPILE-123
// REQ: COMPILE-120
TEST(TensorPreservation, DefaultCanResolveToNoInheritedFacts) {
  Graph graph{"default-own-all-facts"};
  test::add_compile_test_default_clock(graph);
  const auto camera = graph.op<Camera>(
      "camera",
      TensorOutputSpec{
          .representation = {.memory_kind = MemoryKind::kHost, .dtype = kUInt16, .rank = 4U}});
  const auto relay = graph.op<DefaultFactRelay>(
      "relay",
      TensorOutputSpec{.representation = {.memory_kind = MemoryKind::kHost,
                                          .dtype = kUInt8,
                                          .rank = 2U,
                                          .strides = TensorStridePolicy::kContiguousOnly},
                       .bounds = TensorBounds{.max_rank = 2U, .max_byte_span = 64U}});
  graph.add_flow(camera->output, relay->input);
  const auto plan = compile(graph, test::strict_port_contract_options());
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto* output = relay_contract(plan);
  ASSERT_NE(output, nullptr);
  EXPECT_EQ(output->representation.rank, 2U);
  ASSERT_TRUE(output->representation.dtype);
  EXPECT_EQ(output->representation.dtype->bits, 8U);
  EXPECT_EQ(output->max_byte_span, 64U);
  EXPECT_EQ(output->origins.rank, TensorContractValueOrigin::kAuthored);
}

// REQ: COMPILE-116
// REQ: COMPILE-123
// REQ: COMPILE-120
TEST(TensorPreservation, DefaultAndExplicitSelectionsComposeInEitherOrder) {
  for (const bool default_first : {false, true}) {
    Graph graph{"default-and-explicit"};
    test::add_compile_test_default_clock(graph);
    const auto camera =
        graph.op<Camera>("camera", TensorOutputSpec{.representation = kHostUInt8Image});
    const auto relay = graph.op<DefaultFactRelay>(
        "relay",
        TensorOutputSpec{.representation = {.memory_kind = MemoryKind::kHost}},
        TensorFact::kRank,
        default_first);
    graph.add_flow(camera->output, relay->input);
    const auto plan = compile(graph, test::strict_port_contract_options());
    ASSERT_TRUE(plan.ok()) << plan.json();
    ASSERT_NE(relay_contract(plan), nullptr);
    EXPECT_EQ(relay_contract(plan)->representation.rank, 3U);
    try {
      (void)graph.op<DefaultFactRelay>("conflict",
                                       TensorOutputSpec{.representation = {.rank = 4U}},
                                       TensorFact::kRank,
                                       default_first);
      FAIL() << "an explicit rank selection cannot also declare that rank";
    } catch (const RuntimeError& error) {
      EXPECT_NE(std::string(error.what()).find("GRAPH_TENSOR_PRESERVATION_CONFLICT"),
                std::string::npos)
          << error.what();
      EXPECT_NE(std::string(error.what()).find("output=output input=input facts=rank"),
                std::string::npos)
          << error.what();
      EXPECT_NE(std::string(error.what()).find("reason=the output both declares and preserves"),
                std::string::npos)
          << error.what();
    }
  }
}

// REQ: COMPILE-116
// REQ: COMPILE-123
// REQ: COMPILE-120
TEST(TensorPreservation, SameRankByteBoundsNeedAnExplicitSelection) {
  constexpr std::array<TensorAxisBounds, 3U> axes{TensorAxisBounds{.max_extent = 4U},
                                                  TensorAxisBounds{.max_extent = 4U},
                                                  TensorAxisBounds{.max_extent = 4U}};
  for (const bool axis_bounds : {false, true}) {
    for (const bool explicit_bounds : {false, true}) {
      Graph graph{"same-rank-bounds"};
      test::add_compile_test_default_clock(graph);
      const auto camera = graph.op<Camera>(
          "camera",
          TensorOutputSpec{
              .representation = kHostUInt8Image,
              .bounds = TensorBounds{.max_byte_span = 256U,
                                     .axes = axis_bounds ? std::span<const TensorAxisBounds>{axes}
                                                         : std::span<const TensorAxisBounds>{}}});
      const auto relay = graph.op<DefaultFactRelay>(
          "relay",
          TensorOutputSpec{.representation = {.memory_kind = MemoryKind::kHost, .rank = 3U}},
          explicit_bounds ? TensorFact::kBounds : static_cast<TensorFact>(0U));
      const auto viewer =
          graph.op<Viewer>("viewer",
                           TensorInputSpec{.representation = {.rank = 3U},
                                           .bounds = axis_bounds ? TensorBounds{.axes = axes}
                                                                 : tensor_bounds(256U)});
      graph.add_flow(camera->output, relay->input);
      graph.add_flow(relay->output, viewer->input);
      const auto plan =
          compile(graph, CompileOptions{.missing_tensor_evidence = MissingEvidencePolicy::kReject});
      ASSERT_EQ(plan.ok(), explicit_bounds) << plan.json();
      if (explicit_bounds) {
        const auto* output = relay_contract(plan);
        ASSERT_NE(output, nullptr);
        EXPECT_EQ(output->max_byte_span, 256U);
        EXPECT_EQ(output->origins.max_byte_span, TensorContractValueOrigin::kPropagatedFromInput);
      } else {
        const auto* diagnostic = find_diagnostic(plan, "PORT_CONTRACT_UNRESOLVED");
        ASSERT_NE(diagnostic, nullptr) << plan.json();
        EXPECT_NE(diagnostic->provided.find("excludes default Bounds preservation"),
                  std::string::npos);
        EXPECT_NE(diagnostic->provided.find("select TensorFact::kBounds explicitly"),
                  std::string::npos);
      }
    }
  }
}

}  // namespace
}  // namespace holoscan
// NOLINTEND(bugprone-unchecked-optional-access)
