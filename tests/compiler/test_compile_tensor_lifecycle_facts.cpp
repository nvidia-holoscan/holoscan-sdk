/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <memory>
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
#include <holoscan/core/resolved_defaults.hpp>

#include "artifact_test_support.hpp"
#include "compile_test_graph.hpp"
#include "compiler/compile_internal.hpp"
#include "compiler/execution_plan_state.hpp"
#include "compiler/plan_artifact_serialization.hpp"
#include "compiler/plan_generation.hpp"
#include "core/tensor_contract_comparison.hpp"
#include "core/tensor_contract_resolution_internal.hpp"
#include "core/tensor_fact_names.hpp"

// GTest fatal assertions establish optional preconditions that clang-tidy does not model.
// NOLINTBEGIN(bugprone-unchecked-optional-access)
namespace holoscan {
namespace {

constexpr DLDataType kFloat32{kDLFloat, 32U, 1U};
constexpr DLDataType kFloat64{kDLFloat, 64U, 1U};
constexpr DLDataType kInt32{kDLInt, 32U, 1U};
constexpr auto kModelFacts = TensorFact::kDtype | TensorFact::kRank | TensorFact::kBounds;

// A model runner: its outputs are sized from an envelope at setup, and their element type, rank and
// bounds bind when the model loads at Discover.
class ModelRunner final : public Operator<> {
 public:
  explicit ModelRunner(TensorOutputSpec envelope = default_envelope(),
                       std::optional<LifecycleStage> stage = LifecycleStage::kDiscover,
                       TensorFact facts = kModelFacts)
      : envelope_(envelope), stage_(stage), facts_(facts) {}

  [[nodiscard]] static TensorOutputSpec default_envelope() {
    return TensorOutputSpec{
        .representation = {.memory_kind = MemoryKind::kHost},
        .bounds = TensorBounds{.max_rank = 8U, .max_byte_span = 256U << 20U},
        .storage = TensorOutputStorage::kRuntimePool,
    };
  }

  void setup(OperatorSpec& spec) override {
    auto& port = spec.output(output, "scores").produces_tensor(envelope_);
    if (stage_) {
      port.lifecycle_tensor_facts(*stage_, facts_);
    }
  }

  expected<void, Error> compute(ExecutionContext&) override { return {}; }

  Output<Tensor> output;

 private:
  TensorOutputSpec envelope_;
  std::optional<LifecycleStage> stage_;
  TensorFact facts_;
};

// A consumer that may also learn its requirement at Discover.
class ScoreSink final : public Operator<> {
 public:
  explicit ScoreSink(TensorInputSpec requirement, bool discovers = false)
      : requirement_(requirement), discovers_(discovers) {}

  void setup(OperatorSpec& spec) override {
    auto& port = spec.input(input, "scores").expects_tensor(requirement_);
    if (discovers_) {
      port.lifecycle_tensor_requirement(LifecycleStage::kDiscover,
                                        TensorFact::kDtype | TensorFact::kRank);
    }
  }

  expected<void, Error> compute(ExecutionContext&) override { return {}; }

  Input<Tensor> input;

 private:
  TensorInputSpec requirement_;
  bool discovers_;
};

class ResolvedSource final : public Operator<> {
 public:
  explicit ResolvedSource(TensorOutputSpec contract) : contract_(contract) {}

  void setup(OperatorSpec& spec) override {
    spec.output(output, "scores").produces_tensor(contract_);
  }

  expected<void, Error> compute(ExecutionContext&) override { return {}; }

  Output<Tensor> output;

 private:
  TensorOutputSpec contract_;
};

[[nodiscard]] ExecutionPlan compile_runner(
    TensorInputSpec requirement, TensorOutputSpec envelope = ModelRunner::default_envelope()) {
  Graph graph{"tensor-lifecycle-producer"};
  test::add_compile_test_default_clock(graph);
  auto runner = graph.op<ModelRunner>("runner", envelope);
  auto sink = graph.op<ScoreSink>("sink", requirement);
  graph.add_flow(runner->output, sink->input);
  return compile(graph, test::strict_port_contract_options());
}

[[nodiscard]] const Diagnostic* find_diagnostic(const ExecutionPlan& plan, std::string_view token) {
  const auto diagnostics = plan.diagnostics();
  const auto found = std::ranges::find(diagnostics, token, &Diagnostic::token);
  return found == diagnostics.end() ? nullptr : &*found;
}

[[nodiscard]] std::string thrown_by(const auto& author) {
  try {
    author();
  } catch (const RuntimeError& error) {
    return error.what();
  }
  return {};
}

// The runner's envelope cannot prove float32 rank-2 scores up to 4 KiB, and nothing rules them
// out, so the connection waits for the binding instead of failing as unproved.
// REQ: COMPILE-121
TEST(TensorLifecycleFacts, AFactBoundAtDiscoverLeavesTheConnectionPending) {
  const ExecutionPlan plan = compile_runner(TensorInputSpec{
      .representation = {.memory_kind = MemoryKind::kHost, .dtype = kFloat32, .rank = 2U},
      .bounds = tensor_bounds(4096U),
  });

  ASSERT_TRUE(plan.ok()) << plan.json();
  EXPECT_EQ(find_diagnostic(plan, "PORT_CONTRACT_UNRESOLVED"), nullptr);
  ASSERT_EQ(plan.port_contract_obligations().size(), 1U) << plan.json();
  const auto& obligation = plan.port_contract_obligations().front();
  EXPECT_EQ(obligation.stage, LifecycleStage::kDiscover);
  EXPECT_EQ(obligation.direction, PortContractObligationDirection::kProducer);
  EXPECT_EQ(obligation.facts, static_cast<std::uint32_t>(kModelFacts));
  EXPECT_NE(plan.json().find("\"port_contract_obligations\""), std::string::npos);
}

// What the envelope already proves needs no binding, and what no binding could provide fails now.
// REQ: COMPILE-121
TEST(TensorLifecycleFacts, TheEnvelopeProvesOrRefutesWhatItCan) {
  const ExecutionPlan proved = compile_runner(TensorInputSpec{
      .representation = {.memory_kind = MemoryKind::kHost},
      .bounds = TensorBounds{.max_rank = 8U},
  });
  ASSERT_TRUE(proved.ok()) << proved.json();
  EXPECT_TRUE(proved.port_contract_obligations().empty());

  // Memory kind is never bound, so a CUDA consumer is refuted by the host envelope.
  EXPECT_NE(thrown_by([] {
              static_cast<void>(compile_runner(TensorInputSpec{
                  .representation = {.memory_kind = MemoryKind::kCudaDevice, .dtype = kFloat32},
              }));
            }).find("GRAPH_TENSOR_LAYOUT_EDGE_CONFLICT"),
            std::string::npos);

  // No rank within the envelope's bound of 2 can be rank 3.
  TensorOutputSpec low_rank = ModelRunner::default_envelope();
  low_rank.bounds = TensorBounds{.max_rank = 2U, .max_byte_span = 4096U};
  EXPECT_NE(thrown_by([&] {
              static_cast<void>(compile_runner(
                  TensorInputSpec{.representation = {.memory_kind = MemoryKind::kHost, .rank = 3U}},
                  low_rank));
            }).find("GRAPH_TENSOR_LAYOUT_EDGE_CONFLICT"),
            std::string::npos);
}

// A consumer that learns its requirement at Discover is never proved before it binds, but a
// producer outside its envelope can never be accepted.
// REQ: COMPILE-121
TEST(TensorLifecycleFacts, AConsumerEnvelopeRefutesButNeverAccepts) {
  const auto compile_discovering_sink = [](MemoryKind produced) {
    Graph graph{"tensor-lifecycle-consumer"};
    test::add_compile_test_default_clock(graph);
    auto source = graph.op<ResolvedSource>(
        "source",
        TensorOutputSpec{
            .representation = {.memory_kind = produced, .dtype = kFloat32, .rank = 3U}});
    auto sink = graph.op<ScoreSink>(
        "sink", TensorInputSpec{.representation = {.memory_kind = MemoryKind::kHost}}, true);
    graph.add_flow(source->output, sink->input);
    return compile(graph, test::strict_port_contract_options());
  };

  const ExecutionPlan pending = compile_discovering_sink(MemoryKind::kHost);
  ASSERT_TRUE(pending.ok()) << pending.json();
  ASSERT_EQ(pending.port_contract_obligations().size(), 1U);
  EXPECT_EQ(pending.port_contract_obligations().front().direction,
            PortContractObligationDirection::kConsumer);

  EXPECT_NE(thrown_by([&] {
              static_cast<void>(compile_discovering_sink(MemoryKind::kCudaDevice));
            }).find("GRAPH_TENSOR_LAYOUT_EDGE_CONFLICT"),
            std::string::npos);
}

// REQ: COMPILE-121
TEST(TensorLifecycleFacts, BindingIsDeclaredForDiscoverAndBindableFactsOnly) {
  EXPECT_EQ(detail::tensor_fact_names_text(static_cast<std::uint32_t>(kAllTensorFacts)),
            "memory_kind, dtype, rank, strides, bounds, axis_layout");
  Graph graph{"tensor-lifecycle-invalid"};
  test::add_compile_test_default_clock(graph);
  EXPECT_NO_THROW(static_cast<void>(graph.op<ModelRunner>("all-bindable",
                                                          ModelRunner::default_envelope(),
                                                          LifecycleStage::kDiscover,
                                                          kLifecycleBindableTensorFacts)));

  EXPECT_NE(thrown_by([&] {
              static_cast<void>(graph.op<ModelRunner>(
                  "allocate", ModelRunner::default_envelope(), LifecycleStage::kAllocate));
            }).find("GRAPH_TENSOR_LIFECYCLE_BINDING_INVALID"),
            std::string::npos);
  EXPECT_NE(thrown_by([&] {
              static_cast<void>(graph.op<ModelRunner>("memory",
                                                      ModelRunner::default_envelope(),
                                                      LifecycleStage::kDiscover,
                                                      TensorFact::kMemoryKind));
            }).find("GRAPH_TENSOR_LIFECYCLE_BINDING_INVALID"),
            std::string::npos);
}

// A model that loads either float32 or int32 rank-2 scores, spelled as one form with a dtype set
// and as two forms. The element type is chosen at Discover.
constexpr std::array<DLDataType, 2U> kFloatOrInt{kFloat32, kInt32};
const std::array<TensorAlternative, 1U> kDtypeSet{TensorAlternative{
    .representation = {.memory_kind = MemoryKind::kHost, .rank = 2U},
    .dtypes = kFloatOrInt,
    .bounds = tensor_bounds(4096U),
}};
const std::array<TensorAlternative, 2U> kSeparateForms{
    TensorAlternative{
        .representation = {.memory_kind = MemoryKind::kHost, .dtype = kFloat32, .rank = 2U},
        .bounds = tensor_bounds(4096U),
    },
    TensorAlternative{
        .representation = {.memory_kind = MemoryKind::kHost, .dtype = kInt32, .rank = 2U},
        .bounds = tensor_bounds(4096U),
    },
};
// float32 at rank 2 or int32 at rank 3: binding the element type also selects the rank.
const std::array<TensorAlternative, 2U> kDtypeSelectsRank{
    TensorAlternative{
        .representation = {.memory_kind = MemoryKind::kHost, .dtype = kFloat32, .rank = 2U},
        .bounds = tensor_bounds(4096U),
    },
    TensorAlternative{
        .representation = {.memory_kind = MemoryKind::kHost, .dtype = kInt32, .rank = 3U},
        .bounds = tensor_bounds(4096U),
    },
};
constexpr std::array<DLDataType, 2U> kIntOrDouble{kInt32, kFloat64};
const std::array<TensorAlternative, 1U> kDisjointSet{TensorAlternative{
    .representation = {.memory_kind = MemoryKind::kHost, .rank = 2U},
    .dtypes = kIntOrDouble,
    .bounds = tensor_bounds(4096U),
}};

[[nodiscard]] TensorOutputSpec family(std::span<const TensorAlternative> forms) {
  return TensorOutputSpec{.storage = TensorOutputStorage::kRuntimePool, .alternatives = forms};
}

[[nodiscard]] ExecutionPlan compile_family(std::span<const TensorAlternative> forms,
                                           std::optional<LifecycleStage> stage, TensorFact facts) {
  Graph graph{"tensor-lifecycle-family"};
  test::add_compile_test_default_clock(graph);
  auto runner = graph.op<ModelRunner>("runner", family(forms), stage, facts);
  auto sink = graph.op<ScoreSink>(
      "sink",
      TensorInputSpec{
          .representation = {.memory_kind = MemoryKind::kHost, .dtype = kFloat32, .rank = 2U},
          .bounds = tensor_bounds(4096U),
      });
  graph.add_flow(runner->output, sink->input);
  return compile(graph, test::strict_port_contract_options());
}

// A family whose element type binds at Discover is one value still to be chosen, not a set of
// values all emitted later. A float32 consumer waits for the choice however the family is spelled,
// and only a family with no acceptable choice fails now.
// REQ: COMPILE-121
TEST(TensorLifecycleFacts, AFamilyBoundAtDiscoverWaitsForItsSelection) {
  for (const auto forms : {std::span<const TensorAlternative>{kDtypeSet},
                           std::span<const TensorAlternative>{kSeparateForms}}) {
    const ExecutionPlan plan = compile_family(forms, LifecycleStage::kDiscover, TensorFact::kDtype);
    ASSERT_TRUE(plan.ok()) << plan.json();
    ASSERT_EQ(plan.port_contract_obligations().size(), 1U) << plan.json();
    EXPECT_EQ(plan.port_contract_obligations().front().facts,
              static_cast<std::uint32_t>(TensorFact::kDtype));
  }
  const ExecutionPlan selected = compile_family(
      kDtypeSelectsRank, LifecycleStage::kDiscover, TensorFact::kDtype | TensorFact::kRank);
  ASSERT_TRUE(selected.ok()) << selected.json();
  EXPECT_EQ(selected.port_contract_obligations().size(), 1U) << selected.json();

  EXPECT_NE(thrown_by([] {
              static_cast<void>(
                  compile_family(kDisjointSet, LifecycleStage::kDiscover, TensorFact::kDtype));
            }).find("GRAPH_TENSOR_LAYOUT_EDGE_CONFLICT"),
            std::string::npos);
  // A family no lifecycle stage narrows may emit every member, so the int32 member conflicts.
  EXPECT_NE(thrown_by([] {
              static_cast<void>(compile_family(kDtypeSet, std::nullopt, TensorFact::kDtype));
            }).find("alternative[0].dtype: provided=int32, required=float32"),
            std::string::npos);
}

// A consumer that binds its requirement at Discover without stating one at setup accepts any Tensor
// until then, so its connection waits for the binding. An empty spec is still rejected, by port.
// REQ: COMPILE-121
TEST(TensorLifecycleFacts, AnInputBindingStartsFromAnyTensor) {
  class Unstated final : public Operator<> {
   public:
    explicit Unstated(bool empty_spec) : empty_spec_(empty_spec) {}
    void setup(OperatorSpec& spec) override {
      auto& port = spec.input(input, "scores");
      if (empty_spec_) {
        port.expects_tensor(TensorInputSpec{});
      }
      port.lifecycle_tensor_requirement(LifecycleStage::kDiscover, TensorFact::kDtype);
    }
    expected<void, Error> compute(ExecutionContext&) override { return {}; }
    Input<Tensor> input;

   private:
    bool empty_spec_;
  };
  class Unconstrained final : public Operator<> {
   public:
    void setup(OperatorSpec& spec) override { spec.input(input, "scores"); }
    expected<void, Error> compute(ExecutionContext&) override { return {}; }
    Input<Tensor> input;
  };
  Graph graph{"tensor-lifecycle-unstated"};
  test::add_compile_test_default_clock(graph);
  auto source = graph.op<ResolvedSource>(
      "source",
      TensorOutputSpec{
          .representation = {.memory_kind = MemoryKind::kHost, .dtype = kFloat32, .rank = 2U}});
  auto sink = graph.op<Unstated>("sink", false);
  graph.add_flow(source->output, sink->input);
  auto ordinary = graph.op<Unconstrained>("ordinary");
  graph.add_flow(source->output, ordinary->input);
  const ExecutionPlan plan = compile(graph, test::strict_port_contract_options());
  ASSERT_TRUE(plan.ok()) << plan.json();
  ASSERT_EQ(plan.port_contract_obligations().size(), 1U) << plan.json();
  EXPECT_EQ(plan.port_contract_obligations().front().direction,
            PortContractObligationDirection::kConsumer);
  const auto report = inspect_resolved_defaults(plan);
  ASSERT_TRUE(report) << report.error().message;
  ASSERT_EQ(report->connections.size(), 1U);
  const auto& connection = report->connections.front();
  EXPECT_EQ(connection.source, "source.scores");
  EXPECT_EQ(connection.target, "sink.scores");
  EXPECT_EQ(connection.status, ConnectionContractStatus::kAwaitingLifecycle);
  EXPECT_EQ(connection.stage, LifecycleStage::kDiscover);
  EXPECT_EQ(connection.facts, (std::vector<std::string>{"dtype"}));
  const auto formatted = format_resolved_defaults(*report);
  EXPECT_NE(formatted.find("contract=awaiting_lifecycle stage=discover facts=dtype"),
            std::string::npos)
      << formatted;
  EXPECT_EQ(formatted.find("connection source=\"source.scores\" target=\"ordinary.scores\""),
            std::string::npos)
      << formatted;

  const std::string thrown =
      thrown_by([&] { static_cast<void>(graph.op<Unstated>("empty", true)); });
  EXPECT_NE(thrown.find("GRAPH_TENSOR_CONTRACT_EMPTY: port 'scores'"), std::string::npos) << thrown;
  EXPECT_NE(thrown.find("omit the declaration"), std::string::npos) << thrown;
}

// float32 host scores of any rank up to 4.
[[nodiscard]] TensorOutputSpec rank_range_envelope() {
  return TensorOutputSpec{
      .representation = {.memory_kind = MemoryKind::kHost, .dtype = kFloat32},
      .bounds = TensorBounds{.max_rank = 4U, .max_byte_span = 4096U},
      .storage = TensorOutputStorage::kRuntimePool,
  };
}

// The same envelope as two forms, float32 or int32.
const std::array<TensorAlternative, 2U> kRankRangeForms{
    TensorAlternative{
        .representation = {.memory_kind = MemoryKind::kHost, .dtype = kFloat32},
        .bounds = TensorBounds{.max_rank = 4U, .max_byte_span = 4096U},
    },
    TensorAlternative{
        .representation = {.memory_kind = MemoryKind::kHost, .dtype = kInt32},
        .bounds = TensorBounds{.max_rank = 4U, .max_byte_span = 4096U},
    },
};

// A bound axis layout fixes the rank and bound bounds may lower the maximum rank, so either binding
// leaves the rank to be chosen, for a single envelope and for forms alike. A rank no binding could
// reach still fails.
// REQ: COMPILE-121
TEST(TensorLifecycleFacts, ALayoutOrBoundsBindingLeavesTheRankToBeChosen) {
  const TensorInputSpec hwc{
      .representation = {.memory_kind = MemoryKind::kHost, .axis_layout = TensorAxisLayout::kHWC}};
  const TensorInputSpec low_rank{.representation = {.memory_kind = MemoryKind::kHost},
                                 .bounds = TensorBounds{.max_rank = 2U}};
  for (const TensorOutputSpec& envelope : {rank_range_envelope(), family(kRankRangeForms)}) {
    for (const auto& [facts, requirement] :
         {std::pair{TensorFact::kAxisLayout, hwc}, std::pair{TensorFact::kBounds, low_rank}}) {
      Graph graph{"tensor-lifecycle-rank-binding"};
      test::add_compile_test_default_clock(graph);
      auto runner = graph.op<ModelRunner>("runner", envelope, LifecycleStage::kDiscover, facts);
      auto sink = graph.op<ScoreSink>("sink", requirement);
      graph.add_flow(runner->output, sink->input);
      const ExecutionPlan plan = compile(graph, test::strict_port_contract_options());
      ASSERT_TRUE(plan.ok()) << plan.json();
      ASSERT_EQ(plan.port_contract_obligations().size(), 1U) << plan.json();
      EXPECT_EQ(plan.port_contract_obligations().front().facts, static_cast<std::uint32_t>(facts));
    }
  }

  TensorOutputSpec below_hwc = rank_range_envelope();
  below_hwc.bounds = TensorBounds{.max_rank = 2U, .max_byte_span = 4096U};
  EXPECT_NE(thrown_by([&] {
              static_cast<void>(compile_runner(hwc, below_hwc));
            }).find("GRAPH_TENSOR_LAYOUT_EDGE_CONFLICT"),
            std::string::npos);
}

// Forwards its input, preserving the element type and rank.
class Relay final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.input(input, "in");
    spec.output(output, "out")
        .produces_tensor(TensorOutputSpec{.representation = {.memory_kind = MemoryKind::kHost}})
        .preserves(input);
  }

  expected<void, Error> compute(ExecutionContext&) override { return {}; }

  Input<Tensor> input;
  Output<Tensor> output;
};

// A forwarding operator passes the facts its source binds at Discover through unbound, so its
// consumer waits for the same binding. Each relay records which output it derives from.
// REQ: COMPILE-121
TEST(TensorLifecycleFacts, APreservingOutputPassesFactsBoundAtDiscoverThrough) {
  for (const std::size_t relays : {1U, 2U}) {
    Graph graph{"tensor-lifecycle-relay"};
    test::add_compile_test_default_clock(graph);
    auto runner = graph.op<ModelRunner>(
        "runner", ModelRunner::default_envelope(), LifecycleStage::kDiscover, kModelFacts);
    auto first = graph.op<Relay>("relay");
    graph.add_flow(runner->output, first->input);
    const Output<Tensor>* last = &first->output;
    if (relays == 2U) {
      auto second = graph.op<Relay>("relay2");
      graph.add_flow(first->output, second->input);
      last = &second->output;
    }
    auto sink = graph.op<ScoreSink>(
        "sink",
        TensorInputSpec{
            .representation = {.memory_kind = MemoryKind::kHost, .dtype = kFloat32, .rank = 2U}});
    graph.add_flow(*last, sink->input);
    const ExecutionPlan plan = compile(graph, test::strict_port_contract_options());

    ASSERT_TRUE(plan.ok()) << plan.json();
    ASSERT_EQ(plan.port_contract_obligations().size(), 1U) << plan.json();
    EXPECT_EQ(plan.port_contract_obligations().front().facts,
              static_cast<std::uint32_t>(kModelFacts));
    const auto derivations = plan.port_contract_derivations();
    ASSERT_EQ(derivations.size(), relays) << plan.json();
    EXPECT_EQ(derivations.front().facts, static_cast<std::uint32_t>(kModelFacts));
    if (relays == 2U) {
      EXPECT_EQ(derivations.back().origin, derivations.front().output);
    }
    EXPECT_NE(plan.json().find("\"port_contract_derivations\""), std::string::npos);
  }
}

class OwnRankDefaultRelay final : public Operator<> {
 public:
  explicit OwnRankDefaultRelay(TensorFact owned = TensorFact::kRank, bool use_default = true)
      : owned_(owned), use_default_(use_default) {}
  void setup(OperatorSpec& spec) override {
    spec.input(input, "in");
    auto& declaration =
        spec.output(output, "out")
            .produces_tensor(TensorOutputSpec{.representation = {.memory_kind = MemoryKind::kHost},
                                              .bounds = TensorBounds{.max_rank = 4U}})
            .lifecycle_tensor_facts(LifecycleStage::kDiscover, owned_);
    if (use_default_)
      declaration.preserves(input);
    else
      declaration.preserves(input, TensorFact::kDtype);
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }
  Input<Tensor> input;
  Output<Tensor> output;

 private:
  TensorFact owned_;
  bool use_default_;
};

// REQ: COMPILE-121
TEST(TensorLifecycleFacts, DefaultRetainsItsOwnBindingAndInheritsOtherFacts) {
  for (const auto owned : {TensorFact::kRank, TensorFact::kBounds, TensorFact::kAxisLayout}) {
    for (const bool use_default : {false, true}) {
      Graph graph{"default-own-lifecycle-binding"};
      test::add_compile_test_default_clock(graph);
      const auto source = graph.op<ModelRunner>("runner");
      const auto relay = graph.op<OwnRankDefaultRelay>("relay", owned, use_default);
      const auto sink = graph.op<ScoreSink>(
          "sink", TensorInputSpec{.representation = {.dtype = dtype::kFloat32, .rank = 3U}});
      graph.add_flow(source->output, relay->input);
      graph.add_flow(relay->output, sink->input);
      const auto plan = compile(graph, test::strict_port_contract_options());
      ASSERT_TRUE(plan.ok()) << plan.json();
      ASSERT_EQ(plan.port_contract_derivations().size(), 1U);
      EXPECT_EQ(plan.port_contract_derivations().front().facts,
                static_cast<std::uint32_t>(TensorFact::kDtype));
      const auto output = std::ranges::find(plan.ports(), "out", &PortPlanRecord::local_name);
      ASSERT_NE(output, plan.ports().end());
      ASSERT_TRUE(output->tensor_contract);
      EXPECT_NE(output->tensor_contract->origins.rank,
                TensorContractValueOrigin::kPropagatedFromInput);
      EXPECT_FALSE(detail::tensor_rank_pending(*output->tensor_contract));
      EXPECT_EQ(output->tensor_contract->max_rank, 4U);
    }
  }
}

// Forwards its input, preserving only its rank; it may change the element type.
class RankRelay final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.input(input, "in");
    spec.output(output, "out")
        .produces_tensor(TensorOutputSpec{.representation = {.memory_kind = MemoryKind::kHost}})
        .preserves(input, TensorFact::kRank);
  }

  expected<void, Error> compute(ExecutionContext&) override { return {}; }

  Input<Tensor> input;
  Output<Tensor> output;
};

// Binding the element type of float32-rank-2 or int32-rank-3 also selects the rank, so a relay that
// preserves only the rank passes it on unbound, and its rank-2 consumer waits for the binding as a
// direct consumer does.
// REQ: COMPILE-121
TEST(TensorLifecycleFacts, ARelayPassesOnFactsTheBindingSelectsWithAnother) {
  Graph graph{"tensor-lifecycle-correlated-relay"};
  test::add_compile_test_default_clock(graph);
  auto runner = graph.op<ModelRunner>(
      "runner", family(kDtypeSelectsRank), LifecycleStage::kDiscover, TensorFact::kDtype);
  auto relay = graph.op<RankRelay>("relay");
  auto sink = graph.op<ScoreSink>(
      "sink", TensorInputSpec{.representation = {.memory_kind = MemoryKind::kHost, .rank = 2U}});
  graph.add_flow(runner->output, relay->input);
  graph.add_flow(relay->output, sink->input);
  const ExecutionPlan plan = compile(graph, test::strict_port_contract_options());

  ASSERT_TRUE(plan.ok()) << plan.json();
  ASSERT_EQ(plan.port_contract_obligations().size(), 1U) << plan.json();
  EXPECT_EQ(plan.port_contract_obligations().front().facts,
            static_cast<std::uint32_t>(TensorFact::kRank));
  ASSERT_EQ(plan.port_contract_derivations().size(), 1U) << plan.json();
  EXPECT_EQ(plan.port_contract_derivations().front().facts,
            static_cast<std::uint32_t>(TensorFact::kRank));
}

// Forwards its input under the output contract a test declares, preserving the facts it names.
class DeclaredRelay final : public Operator<> {
 public:
  DeclaredRelay(TensorOutputSpec declared, TensorFact preserved)
      : declared_(declared), preserved_(preserved) {}

  void setup(OperatorSpec& spec) override {
    spec.input(input, "in");
    spec.output(output, "out").produces_tensor(declared_).preserves(input, preserved_);
  }

  expected<void, Error> compute(ExecutionContext&) override { return {}; }

  Input<Tensor> input;
  Output<Tensor> output;

 private:
  TensorOutputSpec declared_;
  TensorFact preserved_;
};

// runner binding `facts` within `envelope` --> relay --> host sink; returns the relay's contract.
[[nodiscard]] std::optional<TensorContractRecord> relayed_contract(
    const TensorOutputSpec& envelope, TensorFact facts, const TensorOutputSpec& declared,
    TensorFact preserved, std::optional<TensorOutputSpec> assertion = std::nullopt) {
  Graph graph{"tensor-lifecycle-limited-relay"};
  test::add_compile_test_default_clock(graph);
  auto runner = graph.op<ModelRunner>("runner", envelope, LifecycleStage::kDiscover, facts);
  auto relay = graph.op<DeclaredRelay>("relay", declared, preserved);
  if (assertion) {
    graph.configure(relay->output).produces_tensor(*assertion);
  }
  auto sink = graph.op<ScoreSink>(
      "sink", TensorInputSpec{.representation = {.memory_kind = MemoryKind::kHost}});
  graph.add_flow(runner->output, relay->input);
  graph.add_flow(relay->output, sink->input);
  const ExecutionPlan plan = compile(graph, test::strict_port_contract_options());
  EXPECT_TRUE(plan.ok()) << plan.json();
  EXPECT_EQ(plan.port_contract_derivations().size(), 1U) << plan.json();
  const auto ports = plan.ports();
  const auto found = std::ranges::find_if(ports, [](const PortPlanRecord& port) {
    return port.direction == PortDirection::kOutput && port.local_name == "out";
  });
  return found == ports.end() ? std::nullopt : found->tensor_contract;
}

// The setup envelope of a fact bound later can be wider than what a preserving output declares
// about it. The output's own limits, declared or asserted by the application, still bound what the
// binding may pass through, so its contract keeps them rather than taking the envelope's.
// REQ: COMPILE-121
TEST(TensorLifecycleFacts, APreservingOutputKeepsItsOwnLimitsOverABindingEnvelope) {
  const TensorOutputSpec host{.representation = {.memory_kind = MemoryKind::kHost}};
  TensorOutputSpec rank_two = host;
  rank_two.bounds = TensorBounds{.max_rank = 2U};
  for (const auto& contract :
       {relayed_contract(rank_range_envelope(), TensorFact::kRank, rank_two, TensorFact::kRank),
        relayed_contract(rank_range_envelope(),
                         TensorFact::kRank,
                         host,
                         TensorFact::kRank,
                         TensorOutputSpec{.bounds = TensorBounds{.max_rank = 2U}})}) {
    ASSERT_TRUE(contract.has_value());
    EXPECT_EQ(contract->max_rank, std::optional{2U});
  }

  const auto contract = relayed_contract(family(kRankRangeForms),
                                         TensorFact::kDtype,
                                         host,
                                         TensorFact::kDtype,
                                         TensorOutputSpec{.representation = {.dtype = kFloat32}});
  ASSERT_TRUE(contract.has_value());
  EXPECT_TRUE(contract->alternatives.empty());
  ASSERT_TRUE(contract->representation.dtype.has_value());
  EXPECT_EQ(contract->representation.dtype->code, kDLFloat);
}

// REQ: COMPILE-122
TEST(TensorLifecycleFacts, HighRankIntersectionsRetainNumericLimitsAndExactRanks) {
  const TensorContractRecord envelope{.role = TensorContractRole::kOutput, .max_rank = 64U};
  const TensorContractRecord bounded{.role = TensorContractRole::kOutput, .max_rank = 32U};
  const auto narrowed = detail::narrow_preserved_tensor_contract(
      envelope, bounded, static_cast<std::uint32_t>(TensorFact::kBounds), {});
  ASSERT_TRUE(narrowed);
  EXPECT_EQ(narrowed->max_rank, 32U);
  const TensorContractRecord rank64{
      .role = TensorContractRole::kOutput, .representation = {.rank = 64U}, .max_rank = 64U};
  const TensorContractRecord rank32{
      .role = TensorContractRole::kOutput, .representation = {.rank = 32U}, .max_rank = 32U};
  EXPECT_FALSE(detail::narrow_preserved_tensor_contract(
      rank64, rank32, static_cast<std::uint32_t>(TensorFact::kRank), {}));
  EXPECT_FALSE(detail::narrow_preserved_tensor_contract(
      rank32, rank64, static_cast<std::uint32_t>(TensorFact::kRank), {}));
  const auto exact = detail::narrow_preserved_tensor_contract(
      envelope, rank64, static_cast<std::uint32_t>(TensorFact::kRank), {});
  ASSERT_TRUE(exact);
  EXPECT_EQ(exact->representation.rank, 64U);
}

// REQ: COMPILE-121
TEST(TensorLifecycleFacts, RelayIntersectionsCanonicalizeProjectedFormsBeforeExpansion) {
  TensorContractRecord origin{.role = TensorContractRole::kOutput};
  for (std::uint32_t rank = 1U; rank <= 16U; ++rank) {
    origin.alternatives.push_back(TensorAlternativeRecord{
        .representation = {.memory_kind = MemoryKind::kHost, .dtype = kFloat32, .rank = rank},
        .max_rank = rank});
  }
  TensorContractRecord relay{.role = TensorContractRole::kOutput};
  relay.alternatives.assign(
      16U,
      TensorAlternativeRecord{
          .representation = {.memory_kind = MemoryKind::kHost, .dtype = kFloat32}});
  for (unsigned depth = 0; depth < 3U; ++depth) {
    auto narrowed = detail::narrow_preserved_tensor_contract(
        relay, origin, static_cast<std::uint32_t>(TensorFact::kDtype), {});
    ASSERT_TRUE(narrowed);
    EXPECT_TRUE(narrowed->alternatives.empty());
    EXPECT_EQ(narrowed->representation.memory_kind, MemoryKind::kHost);
    ASSERT_TRUE(narrowed->representation.dtype);
    EXPECT_EQ(narrowed->representation.dtype->code, kDLFloat);
    origin = std::move(*narrowed);
  }

  // Rank preservation keeps the lower endpoint implied by source axes without preserving
  // their extents or stride bounds.
  const TensorContractRecord rank_envelope{.role = TensorContractRole::kOutput, .max_rank = 4U};
  const TensorContractRecord rank_origin{
      .role = TensorContractRole::kOutput,
      .max_rank = 4U,
      .axes = {{.max_extent = 8U}, {.max_extent = 8U}, {.max_extent = 8U}}};
  const auto rank_only = detail::narrow_preserved_tensor_contract(
      rank_envelope, rank_origin, static_cast<std::uint32_t>(TensorFact::kRank), {});
  ASSERT_TRUE(rank_only);
  ASSERT_EQ(rank_only->alternatives.size(), 1U);
  EXPECT_EQ(rank_only->alternatives.front().rank_mask, (1U << 3U) | (1U << 4U));
  EXPECT_TRUE(rank_only->alternatives.front().axes.empty());

  TensorContractRecord correlated{.role = TensorContractRole::kOutput};
  correlated.alternatives = {
      TensorAlternativeRecord{.representation = {.dtype = kFloat32, .rank = 2U}},
      TensorAlternativeRecord{.representation = {.dtype = kInt32, .rank = 4U}}};
  const TensorContractRecord host{.role = TensorContractRole::kOutput,
                                  .representation = {.memory_kind = MemoryKind::kHost}};
  const auto paired = detail::narrow_preserved_tensor_contract(
      host, correlated, static_cast<std::uint32_t>(TensorFact::kDtype | TensorFact::kRank), {});
  ASSERT_TRUE(paired);
  ASSERT_EQ(paired->alternatives.size(), 2U);
  EXPECT_EQ(paired->alternatives[0].representation.rank, 2U);
  EXPECT_EQ(paired->alternatives[0].representation.dtype->code, kDLFloat);
  EXPECT_EQ(paired->alternatives[1].representation.rank, 4U);
  EXPECT_EQ(paired->alternatives[1].representation.dtype->code, kDLInt);
  const TensorContractRecord crossed{.role = TensorContractRole::kOutput,
                                     .representation = {.dtype = kFloat32, .rank = 4U}};
  EXPECT_FALSE(detail::narrow_preserved_tensor_contract(
      *paired, crossed, static_cast<std::uint32_t>(TensorFact::kDtype | TensorFact::kRank), {}));
}

// REQ: COMPILE-121
TEST(TensorLifecycleFacts, DistinctIntersectionsRespectTheExistingProofBudget) {
  TensorContractRecord family{.role = TensorContractRole::kOutput};
  for (std::uint32_t rank = 1U; rank <= 65U; ++rank) {
    family.alternatives.push_back(TensorAlternativeRecord{.representation = {.rank = rank}});
  }
  const auto result = detail::narrow_preserved_tensor_contract(
      family, family, static_cast<std::uint32_t>(TensorFact::kRank), {});
  ASSERT_FALSE(result);
  EXPECT_EQ(result.error().code, ErrorCode::kResourceExhausted);
  EXPECT_EQ(result.error().message, "PORT_CONTRACT_CHECKER_LIMIT");
}

// REQ: COMPILE-121
TEST(TensorLifecycleFacts, HighRankIntersectionsRetainBothEndpointsWithoutAxisConstraints) {
  const TensorContractRecord envelope{.role = TensorContractRole::kOutput, .max_rank = 41U};
  TensorContractRecord origin{.role = TensorContractRole::kOutput, .max_rank = 41U};
  origin.axes.assign(40U, TensorAxisBounds{.max_extent = 8U});
  const auto narrowed = detail::narrow_preserved_tensor_contract(
      envelope, origin, static_cast<std::uint32_t>(TensorFact::kRank), {});
  ASSERT_TRUE(narrowed);
  ASSERT_EQ(narrowed->alternatives.size(), 2U);
  EXPECT_EQ(narrowed->alternatives[0].representation.rank, 40U);
  EXPECT_EQ(narrowed->alternatives[1].representation.rank, 41U);
  for (const auto& form : narrowed->alternatives)
    EXPECT_TRUE(form.axes.empty());
  const TensorContractRecord too_small{.representation = {.rank = 39U}};
  EXPECT_EQ(detail::evaluate_tensor_coverage(detail::tensor_contract_facts(too_small),
                                             detail::tensor_contract_facts(*narrowed))
                .outcome,
            detail::TensorCoverageOutcome::kIncompatible);
  origin.max_rank.reset();
  const auto unbounded = detail::narrow_preserved_tensor_contract(
      TensorContractRecord{}, origin, static_cast<std::uint32_t>(TensorFact::kRank), {});
  ASSERT_FALSE(unbounded);
  EXPECT_EQ(unbounded.error().code, ErrorCode::kResourceExhausted);
}

// REQ: COMPILE-122
TEST(TensorLifecycleFacts, BindingEligibilityDoesNotDependOnTheDiagnosticDisplayLimit) {
  for (const auto count : {9U, 10U, 16U}) {
    std::vector<TensorAlternative> forms;
    for (std::uint32_t rank = 1U; rank <= count; ++rank) {
      forms.push_back(TensorAlternative{
          .representation = {.memory_kind = MemoryKind::kHost, .dtype = kFloat32, .rank = rank},
          .bounds = TensorBounds{.max_rank = rank, .max_byte_span = 4096U}});
    }
    for (const bool missing_strides : {false, true}) {
      Graph graph{"binding-diagnostic-budget"};
      test::add_compile_test_default_clock(graph);
      auto source = graph.op<ModelRunner>(
          "source",
          TensorOutputSpec{.storage = TensorOutputStorage::kRuntimePool, .alternatives = forms},
          std::optional{LifecycleStage::kDiscover},
          TensorFact::kDtype | TensorFact::kRank);
      auto sink = graph.op<ScoreSink>(
          "sink",
          TensorInputSpec{
              .representation = {.memory_kind = MemoryKind::kHost,
                                 .dtype = kFloat32,
                                 .rank = missing_strides ? count : 1U,
                                 .strides = missing_strides
                                                ? std::optional{TensorStridePolicy::kContiguousOnly}
                                                : std::nullopt}});
      graph.add_flow(source->output, sink->input);
      // Key setup: proof eligibility uses explicit Reject independently of the migration default.
      const auto plan = compile(graph, test::strict_port_contract_options());
      EXPECT_EQ(plan.ok(), !missing_strides) << plan.json();
      if (missing_strides)
        EXPECT_NE(find_diagnostic(plan, "PORT_CONTRACT_UNRESOLVED"), nullptr) << plan.json();
      else
        EXPECT_EQ(plan.port_contract_obligations().size(), 1U) << plan.json();
    }
  }
}

// REQ: COMPILE-121
TEST(TensorLifecycleFacts, RankExpansionAndLaterFormsShareOneMaterializationBudget) {
  TensorContractRecord origin;
  origin.alternatives = {
      TensorAlternativeRecord{.max_rank = 4127U,
                              .axes = std::vector<TensorAxisBounds>(32U, {.max_extent = 1U})},
      TensorAlternativeRecord{.max_rank = 4127U}};
  const auto result =
      detail::narrow_preserved_tensor_contract(TensorContractRecord{.max_rank = 4127U},
                                               origin,
                                               static_cast<std::uint32_t>(TensorFact::kRank),
                                               {});
  ASSERT_FALSE(result);
  EXPECT_EQ(result.error().code, ErrorCode::kResourceExhausted);
  EXPECT_EQ(result.error().message, "PORT_CONTRACT_CHECKER_LIMIT");
}

// REQ: COMPILE-121
TEST(TensorLifecycleFacts, DiscoverAdmissionKeepsBindableConsumerAlternativesInEitherOrder) {
  for (const bool reverse : {false, true}) {
    for (const auto family : {0U, 1U, 2U, 3U}) {
      for (const bool bind_dtype : {false, true}) {
        for (const bool all_need_strides : {false, true}) {
          std::array accepted{
              TensorAlternative{.representation = {.dtype = kFloat32,
                                                   .rank = 2U,
                                                   .strides = TensorStridePolicy::kContiguousOnly}},
              TensorAlternative{
                  .representation = {
                      .dtype = kInt32,
                      .rank = 2U,
                      .strides = all_need_strides
                                     ? std::optional{TensorStridePolicy::kContiguousOnly}
                                     : std::nullopt}}};
          if (reverse)
            std::ranges::reverse(accepted);
          const std::array offered{
              TensorAlternative{.representation = {.memory_kind = MemoryKind::kHost, .rank = 2U},
                                .bounds = tensor_bounds(32U)},
              TensorAlternative{.representation = {.memory_kind = MemoryKind::kHost, .rank = 2U},
                                .bounds = tensor_bounds(64U)}};
          const std::array explicit_forms{
              TensorAlternative{.representation = {.memory_kind = MemoryKind::kHost,
                                                   .dtype = kFloat32,
                                                   .rank = 2U}},
              TensorAlternative{.representation = {.memory_kind = MemoryKind::kHost,
                                                   .dtype = kInt32,
                                                   .rank = 2U}}};
          const std::array dtypes{kFloat32, kInt32};
          const TensorOutputSpec envelope =
              family == 1U   ? TensorOutputSpec{.alternatives = offered}
              : family == 2U ? TensorOutputSpec{.alternatives = explicit_forms}
              : family == 3U ? TensorOutputSpec{.representation = {.memory_kind = MemoryKind::kHost,
                                                                   .rank = 2U},
                                                .dtypes = dtypes}
                             : TensorOutputSpec{.representation = {.memory_kind = MemoryKind::kHost,
                                                                   .rank = 2U}};
          Graph graph{"discover-consumer-alternatives"};
          test::add_compile_test_default_clock(graph);
          auto source = graph.op<ModelRunner>(
              "source",
              envelope,
              bind_dtype ? std::optional{LifecycleStage::kDiscover} : std::nullopt,
              TensorFact::kDtype);
          auto sink = graph.op<ScoreSink>("sink", TensorInputSpec{.alternatives = accepted});
          graph.add_flow(source->output, sink->input);
          const auto plan = compile(graph, test::strict_port_contract_options());
          EXPECT_EQ(plan.ok(), bind_dtype && !all_need_strides) << plan.json();
          if (plan.ok())
            EXPECT_EQ(plan.port_contract_obligations().size(), 1U) << plan.json();
          else
            EXPECT_NE(find_diagnostic(plan, "PORT_CONTRACT_UNRESOLVED"), nullptr) << plan.json();
        }
      }
    }
  }
}

// The private plan artifact serializes every port-contract record a connection can carry: an
// output's pool capacity, the obligation a Discover binding leaves open, and the derivation of a
// preserving output from it.
// REQ: COMPILE-002
TEST(TensorLifecycleFacts, PortContractArtifactMatchesNormalizedBaseline) {
  // Graph topology:
  //   runner[4 KiB envelope; binds dtype, rank at Discover] --> relay --> sink
  Graph graph{"port-contract-artifact"};
  test::add_compile_test_default_clock(graph);
  TensorOutputSpec envelope = ModelRunner::default_envelope();
  envelope.bounds = TensorBounds{.max_rank = 4U, .max_byte_span = 4096U};
  auto runner = graph.op<ModelRunner>(
      "runner", envelope, LifecycleStage::kDiscover, TensorFact::kDtype | TensorFact::kRank);
  auto relay = graph.op<Relay>("relay");
  auto sink = graph.op<ScoreSink>(
      "sink",
      TensorInputSpec{
          .representation = {.memory_kind = MemoryKind::kHost, .dtype = kFloat32, .rank = 2U}});
  graph.add_flow(runner->output, relay->input);
  graph.add_flow(relay->output, sink->input);
  const ExecutionPlan plan = compile(graph, test::strict_port_contract_options());
  ASSERT_TRUE(plan.ok()) << plan.json();
  ASSERT_EQ(plan.port_contract_obligations().size(), 1U) << plan.json();
  ASSERT_EQ(plan.port_contract_derivations().size(), 1U) << plan.json();

  const auto accepted = detail::ExecutionPlanAccess::retain(plan);
  ASSERT_TRUE(accepted);
  auto normalized = std::make_shared<detail::ExecutionPlanState>(*accepted);
  detail::rebind_plan_generation(*normalized, PlanGenerationId{1U});
  normalized->profile_manifest.target_triple = "normalized-target-triple";
  const auto finalized = detail::finalize_plan_artifact(*normalized);
  ASSERT_TRUE(finalized) << runtime_error_message(finalized.error());
  const ExecutionPlan normalized_plan = detail::ExecutionPlanAccess::make(std::move(normalized));

  const std::string golden_path =
      std::string(HOLOSCAN_COMPILER_TEST_DATA_DIR) + "/port_contract_lifecycle.v14.normalized.json";
  std::ifstream golden_stream{golden_path, std::ios::binary};
  ASSERT_TRUE(golden_stream.is_open()) << golden_path;
  const std::string golden{std::istreambuf_iterator<char>{golden_stream},
                           std::istreambuf_iterator<char>{}};
  ASSERT_TRUE(golden_stream.good() || golden_stream.eof()) << golden_path;

  // Key assertion: pool bounds, obligations and derivations retain a reviewed baseline.
  // The removed authored-capacity fixture leaves no separate capacity declaration.
  const std::string actual =
      detail::artifact_test::normalized_artifact_json(normalized_plan.json());
  EXPECT_NE(actual.find("\"port_contract_obligations\""), std::string::npos);
  EXPECT_NE(actual.find("\"port_contract_derivations\""), std::string::npos);
  EXPECT_EQ(actual.find("\"capacity\""), std::string::npos);
  EXPECT_EQ(actual, golden) << "review the complete artifact diff before updating " << golden_path;
}

// REQ: COMPILE-121
TEST(TensorLifecycleFacts, OverlappingRankFormsRetainEveryUnbindableFact) {
  // source[range plus exact rank 2; binds rank] -> sink[rank 2, contiguous].
  for (const unsigned spelling : {0U, 1U, 2U, 3U}) {
    for (const bool reverse : {false, true}) {
      for (const bool known_strides : {false, true}) {
        for (const auto policy : {MissingEvidencePolicy::kWarn, MissingEvidencePolicy::kReject}) {
          SCOPED_TRACE(::testing::Message() << spelling << ":" << reverse << ":" << known_strides
                                            << ":" << static_cast<int>(policy));
          std::vector<TensorAlternative> forms;
          const auto representation = TensorRepresentation{
              .memory_kind = MemoryKind::kHost,
              .dtype = kFloat32,
              .strides = known_strides ? std::optional{TensorStridePolicy::kContiguousOnly}
                                       : std::nullopt};
          if (spelling == 1U) {
            for (std::uint32_t rank = 0U; rank <= 4U; ++rank) {
              auto exact = representation;
              exact.rank = rank;
              forms.push_back(TensorAlternative{.representation = exact});
            }
          } else {
            forms.push_back(TensorAlternative{
                .representation = representation,
                .bounds = TensorBounds{
                    .max_rank = spelling == 2U ? std::nullopt
                                               : std::optional{spelling == 3U ? UINT32_MAX : 4U}}});
          }
          forms.push_back(TensorAlternative{
              .representation = {.memory_kind = MemoryKind::kHost,
                                 .dtype = kFloat32,
                                 .rank = 2U,
                                 .strides = TensorStridePolicy::kContiguousOnly}});
          if (reverse)
            std::ranges::reverse(forms);
          Graph graph{"overlapping-rank-binding"};
          test::add_compile_test_default_clock(graph);
          auto source = graph.op<ModelRunner>("source",
                                              TensorOutputSpec{.alternatives = forms},
                                              LifecycleStage::kDiscover,
                                              TensorFact::kRank);
          auto sink = graph.op<ScoreSink>(
              "sink",
              TensorInputSpec{.representation = {.dtype = kFloat32,
                                                 .rank = 2U,
                                                 .strides = TensorStridePolicy::kContiguousOnly}});
          graph.add_flow(source->output, sink->input);
          const auto plan = compile(graph, CompileOptions{.missing_tensor_evidence = policy});
          // Key assertion: binding rank 2 retains the range's missing strides. It cannot create
          // a Discover obligation; known-stride controls still defer their rank selection.
          EXPECT_EQ(plan.ok(), known_strides || policy == MissingEvidencePolicy::kWarn)
              << plan.json();
          EXPECT_EQ(plan.port_contract_obligations().size(), known_strides ? 1U : 0U)
              << plan.json();
          if (!known_strides)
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

// REQ: COMPILE-121
TEST(TensorLifecycleFacts, OverlappingWildcardAndBoundsSelectionsRetainUnbindableFacts) {
  for (unsigned selection : {0U, 1U, 2U, 3U}) {
    for (const bool reverse : {false, true}) {
      for (const bool known_strides : {false, true}) {
        for (const auto policy : {MissingEvidencePolicy::kWarn, MissingEvidencePolicy::kReject}) {
          SCOPED_TRACE(::testing::Message() << selection << ":" << reverse << ":" << known_strides
                                            << ":" << static_cast<int>(policy));
          const bool binds_dtype = selection == 0U || selection == 3U;
          const bool binds_layout = selection == 1U || selection == 3U;
          // Key setup: both forms survive the chosen binding; only the control supplies strides.
          TensorRepresentation broad{
              .memory_kind = MemoryKind::kHost,
              .dtype = binds_dtype ? std::nullopt : std::optional{kFloat32},
              .rank = selection == 2U ? std::nullopt : std::optional{2U},
              .strides = known_strides ? std::optional{TensorStridePolicy::kContiguousOnly}
                                       : std::nullopt};
          TensorRepresentation exact{
              .memory_kind = MemoryKind::kHost,
              .dtype = kFloat32,
              .rank = 2U,
              .strides = TensorStridePolicy::kContiguousOnly,
              .axis_layout = binds_layout ? std::optional{TensorAxisLayout::kHW} : std::nullopt};
          std::array forms{
              TensorAlternative{.representation = broad, .bounds = TensorBounds{.max_rank = 4U}},
              TensorAlternative{.representation = exact}};
          if (reverse)
            std::ranges::reverse(forms);
          // Graph topology: source[wildcard plus exact form; Discover narrows both] -> sink.
          Graph graph{"overlapping-wildcard-binding"};
          test::add_compile_test_default_clock(graph);
          const auto facts = selection == 0U   ? TensorFact::kDtype
                             : selection == 1U ? TensorFact::kAxisLayout
                             : selection == 2U ? TensorFact::kBounds
                                               : TensorFact::kDtype | TensorFact::kAxisLayout;
          auto source = graph.op<ModelRunner>(
              "source", TensorOutputSpec{.alternatives = forms}, LifecycleStage::kDiscover, facts);
          auto sink = graph.op<ScoreSink>("sink", TensorInputSpec{.representation = exact});
          graph.add_flow(source->output, sink->input);
          const auto plan = compile(graph, CompileOptions{.missing_tensor_evidence = policy});
          // Key assertion: binding cannot remove the broad form's missing strides. A control
          // that declares strides can still defer the remaining dtype/layout/rank choice.
          EXPECT_EQ(plan.ok(), known_strides || policy == MissingEvidencePolicy::kWarn)
              << plan.json();
          EXPECT_EQ(plan.port_contract_obligations().size(), known_strides ? 1U : 0U)
              << plan.json();
          if (!known_strides)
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

// REQ: COMPILE-121
TEST(TensorLifecycleFacts, WildcardBindingsCanExcludeConcreteBadForms) {
  for (const bool layout : {false, true}) {
    for (const bool constrained : {false, true}) {
      for (const bool reverse : {false, true}) {
        // Key setup: the wildcard is contiguous; only float32/HW lacks stride evidence.
        TensorContractRecord producer{.role = TensorContractRole::kOutput};
        producer.alternatives = {
            TensorAlternativeRecord{
                .representation = {.dtype = layout ? std::optional{kFloat32} : std::nullopt,
                                   .rank = layout ? std::nullopt : std::optional{2U},
                                   .strides = TensorStridePolicy::kContiguousOnly},
                .max_rank = 4U},
            TensorAlternativeRecord{
                .representation = {
                    .dtype = kFloat32,
                    .rank = 2U,
                    .axis_layout = layout ? std::optional{TensorAxisLayout::kHW} : std::nullopt}}};
        if (reverse)
          std::ranges::reverse(producer.alternatives);
        auto offered = detail::tensor_contract_facts(producer);
        const auto facts =
            static_cast<std::uint32_t>(layout ? TensorFact::kAxisLayout : TensorFact::kDtype);
        offered.pending = facts;
        const TensorContractRecord consumer{
            .representation = {.dtype =
                                   !layout && constrained ? std::optional{kFloat64} : std::nullopt,
                               .strides = TensorStridePolicy::kContiguousOnly,
                               .axis_layout = layout && constrained
                                                  ? std::optional{TensorAxisLayout::kCHW}
                                                  : std::nullopt},
            .max_rank = 4U};
        const auto coverage =
            detail::evaluate_tensor_coverage(offered, detail::tensor_contract_facts(consumer));
        // Key assertion: float64 or CHW can exclude the bad form, including with an open sink.
        EXPECT_EQ(coverage.outcome, detail::TensorCoverageOutcome::kUnresolved);
        EXPECT_TRUE(coverage.settled_by(detail::tensor_facts_settled_by_binding(facts)));
      }
    }
  }
}

// REQ: COMPILE-121
TEST(TensorLifecycleFacts, RankBindingCanExcludeOnlyTheOverlappingBadRegion) {
  for (const bool reverse : {false, true}) {
    // Key setup: a contiguous 0..UINT32_MAX family overlaps an unknown-stride rank-2 form.
    // A rank binding of 0, 1, 3 or 4 can meet the consumer and exclude only the bad form.
    TensorContractRecord producer{.role = TensorContractRole::kOutput};
    producer.alternatives = {
        TensorAlternativeRecord{
            .representation = {.dtype = kFloat32, .strides = TensorStridePolicy::kContiguousOnly},
            .max_rank = UINT32_MAX},
        TensorAlternativeRecord{.representation = {.dtype = kFloat32, .rank = 2U}}};
    if (reverse)
      std::ranges::reverse(producer.alternatives);
    auto offered = detail::tensor_contract_facts(producer);
    offered.pending = static_cast<std::uint32_t>(TensorFact::kRank);
    const TensorContractRecord consumer{
        .representation = {.dtype = kFloat32, .strides = TensorStridePolicy::kContiguousOnly},
        .max_rank = 4U};
    const auto coverage =
        detail::evaluate_tensor_coverage(offered, detail::tensor_contract_facts(consumer));
    // Key assertion: retaining overlap must not discard valid binding regions outside rank 2.
    EXPECT_EQ(coverage.outcome, detail::TensorCoverageOutcome::kUnresolved);
    EXPECT_TRUE(coverage.settled_by(static_cast<std::uint32_t>(TensorFact::kRank)));
    EXPECT_TRUE(std::ranges::none_of(coverage.unresolved, [](const auto& mismatch) {
      return mismatch.field.find("strides") != std::string::npos;
    }));
  }
}

// REQ: COMPILE-121
TEST(TensorLifecycleFacts, RemoteOutputUsesSetupEvidenceWithoutAProcessLocalObligation) {
  for (const bool requires_dtype : {false, true}) {
    for (const auto policy : {MissingEvidencePolicy::kReject, MissingEvidencePolicy::kWarn}) {
      Graph graph{"remote-lifecycle-output"};
      test::add_compile_test_default_clock(graph);
      const auto runner = graph.op<ModelRunner>("runner");
      const auto sink = graph.op<ScoreSink>(
          "sink",
          TensorInputSpec{.representation = {
                              .memory_kind = MemoryKind::kHost,
                              .dtype = requires_dtype ? std::optional{kFloat32} : std::nullopt}});
      graph.add_flow(runner->output, sink->input);
      const std::array producers{detail::GraphObjectSelector{.graph_path = "runner"}};
      const std::array consumers{detail::GraphObjectSelector{.graph_path = "sink"}};
      detail::ProcessPlacementBinding placement;
      placement.bind_process_role(
          "producer", detail::ProcessPlacement{.members = producers, .launch_group = "producer"});
      placement.bind_process_role(
          "consumer", detail::ProcessPlacement{.members = consumers, .launch_group = "consumer"});
      const auto plan = detail::compile_with_process_placement(
          graph, CompileOptions{.missing_tensor_evidence = policy}, std::move(placement));
      EXPECT_EQ(plan.ok(), !requires_dtype || policy == MissingEvidencePolicy::kWarn)
          << plan.json();
      EXPECT_TRUE(plan.port_contract_obligations().empty()) << plan.json();
      EXPECT_EQ(find_diagnostic(plan, "PORT_CONTRACT_LIFECYCLE_CROSS_PROCESS_UNSUPPORTED"), nullptr)
          << plan.json();
      if (requires_dtype)
        EXPECT_NE(
            find_diagnostic(plan,
                            policy == MissingEvidencePolicy::kWarn ? "PORT_CONTRACT_RELAXED"
                                                                   : "PORT_CONTRACT_UNRESOLVED"),
            nullptr)
            << plan.json();
      if (requires_dtype) {
        const auto* diagnostic =
            find_diagnostic(plan,
                            policy == MissingEvidencePolicy::kWarn ? "PORT_CONTRACT_RELAXED"
                                                                   : "PORT_CONTRACT_UNRESOLVED");
        ASSERT_NE(diagnostic, nullptr);
        ASSERT_TRUE(diagnostic->detail);
        EXPECT_TRUE(diagnostic->detail->setup_evidence_only);
        // The renderer owns the remedy; the summary must not repeat it.
        EXPECT_EQ(diagnostic->detail->error.message.find("not available to another process"),
                  std::string::npos);
      }
    }
  }
}

// REQ: COMPILE-074
// REQ: COMPILE-121
TEST(TensorLifecycleFacts, ExportedTopicsKeepTheirExplicitCatalogContract) {
  // A catalog contract is explicitly authored by the application. It is not inferred from
  // process-local bindings; adding Discover declarations must not rewrite its public promise.
  for (const bool discovers : {false, true}) {
    for (const auto policy : {MissingEvidencePolicy::kWarn, MissingEvidencePolicy::kReject}) {
      Graph graph{"exported-lifecycle-output"};
      test::add_compile_test_default_clock(graph);
      const auto runner = graph.op<ModelRunner>(
          "runner",
          ModelRunner::default_envelope(),
          discovers ? std::optional{LifecycleStage::kDiscover} : std::nullopt);
      TopicOptions options;
      options.endpoint_name = "scores";
      options.bounds.subscriber =
          SubscriberEndpointBounds{.queue_depth = 1U, .max_borrowed_samples = 1U};
      options.tensor = TensorBoundaryContract{
          .representation = {.memory_kind = MemoryKind::kHost,
                             .dtype = kFloat32,
                             .strides = TensorStridePolicy::kContiguousOnly},
          .bounds = {.max_rank = 8U, .max_byte_span = 256U << 20U},
          .transfer = TensorTransferPolicy{.foreign_emit_policy =
                                               InterfaceTensorEmitPolicy::kCopyIfNeeded}};
      const auto exported = graph.export_topic<Tensor>("holomq://lifecycle-export", options);
      graph.add_flow(runner->output, exported.input());
      const auto plan = compile(graph, CompileOptions{.missing_tensor_evidence = policy});
      ASSERT_TRUE(plan.ok()) << plan.json();
      const auto endpoint = plan.endpoint_catalog().endpoint("scores");
      ASSERT_TRUE(endpoint);
      const auto contract = endpoint->tensor_requirements();
      ASSERT_TRUE(contract);
      ASSERT_TRUE(contract->dtype());
      EXPECT_EQ(contract->dtype()->code, kFloat32.code);
      EXPECT_EQ(contract->dtype()->bits, kFloat32.bits);
      EXPECT_EQ(contract->max_rank(), 8U);
      EXPECT_EQ(find_diagnostic(plan, "PORT_CONTRACT_RELAXED"), nullptr) << plan.json();
      EXPECT_TRUE(plan.port_contract_obligations().empty()) << plan.json();
    }
  }
}

// REQ: COMPILE-121
TEST(TensorLifecycleFacts, RemoteProducerBindingsDoNotReachLocalRelays) {
  for (const bool remote : {false, true}) {
    for (const auto policy : {MissingEvidencePolicy::kReject, MissingEvidencePolicy::kWarn}) {
      for (const auto evidence : {0U, 1U, 2U}) {
        Graph graph{"remote-preserved-facts"};
        test::add_compile_test_default_clock(graph);
        auto envelope = ModelRunner::default_envelope();
        if (evidence != 0U) {
          envelope.representation.dtype = evidence == 1U ? kFloat32 : kInt32;
          envelope.representation.rank = 2U;
        }
        const auto source = graph.op<ModelRunner>("source", envelope);
        const auto relay = graph.op<Relay>("relay");
        const auto sink = graph.op<ScoreSink>(
            "sink",
            TensorInputSpec{.representation = {
                                .memory_kind = MemoryKind::kHost, .dtype = kFloat32, .rank = 2U}});
        graph.add_flow(source->output, relay->input);
        graph.add_flow(relay->output, sink->input);
        const std::array source_members{detail::GraphObjectSelector{.graph_path = "source"}};
        const std::array target_members{detail::GraphObjectSelector{.graph_path = "relay"},
                                        detail::GraphObjectSelector{.graph_path = "sink"}};
        detail::ProcessPlacementBinding placement;
        if (remote) {
          placement.bind_process_role(
              "producer",
              detail::ProcessPlacement{.members = source_members, .launch_group = "producer"});
          placement.bind_process_role(
              "consumer",
              detail::ProcessPlacement{.members = target_members, .launch_group = "consumer"});
        }
        const auto plan = detail::compile_with_process_placement(
            graph, CompileOptions{.missing_tensor_evidence = policy}, std::move(placement));
        const bool accepted =
            evidence == 1U ||
            (evidence == 0U && (!remote || policy == MissingEvidencePolicy::kWarn));
        EXPECT_EQ(plan.ok(), accepted) << plan.json();
        if (remote) {
          EXPECT_TRUE(plan.port_contract_derivations().empty()) << plan.json();
          EXPECT_TRUE(plan.port_contract_obligations().empty()) << plan.json();
          if (evidence == 0U) {
            EXPECT_NE(find_diagnostic(plan,
                                      policy == MissingEvidencePolicy::kWarn
                                          ? "PORT_CONTRACT_RELAXED"
                                          : "PORT_CONTRACT_UNRESOLVED"),
                      nullptr)
                << plan.json();
          }
        } else if (evidence == 0U) {
          EXPECT_EQ(plan.port_contract_derivations().size(), 1U) << plan.json();
          EXPECT_EQ(plan.port_contract_obligations().size(), 1U) << plan.json();
        }
      }
    }
  }
}

}  // namespace
}  // namespace holoscan

// NOLINTEND(bugprone-unchecked-optional-access)
