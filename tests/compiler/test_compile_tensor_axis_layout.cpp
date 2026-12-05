/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <array>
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

#include "compile_test_graph.hpp"

// GTest fatal assertions establish optional preconditions that clang-tidy does not model.
// NOLINTBEGIN(bugprone-unchecked-optional-access)
namespace holoscan {
namespace {

constexpr auto kUInt8 = dtype::kUInt8;

constexpr TensorRepresentation kHostImage{.memory_kind = MemoryKind::kHost, .dtype = kUInt8};

[[nodiscard]] constexpr TensorRepresentation host_image(TensorAxisLayout layout) {
  TensorRepresentation result = kHostImage;
  result.axis_layout = layout;
  return result;
}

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

// Passes frames on with their element type and axis layout, optionally converting the layout.
class Converter final : public Operator<> {
 public:
  explicit Converter(
      std::vector<TensorAxisLayoutMapping> axis_layouts = {},
      std::optional<TensorFact> preserved = std::nullopt,
      TensorOutputSpec declared = {.representation = {.memory_kind = MemoryKind::kHost}})
      : axis_layouts_(std::move(axis_layouts)),
        preserved_(preserved),
        declared_(std::move(declared)) {}

  void setup(OperatorSpec& spec) override {
    spec.input(input, "input");
    auto& declaration = spec.output(output, "output").produces_tensor(declared_);
    if (preserved_) {
      declaration.preserves(input, *preserved_, axis_layouts_);
    } else {
      declaration.preserves(input, axis_layouts_);
    }
  }

  expected<void, Error> compute(ExecutionContext&) override { return {}; }

  Input<Tensor> input;
  Output<Tensor> output;

 private:
  std::vector<TensorAxisLayoutMapping> axis_layouts_;
  std::optional<TensorFact> preserved_;
  TensorOutputSpec declared_;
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

[[nodiscard]] std::vector<TensorAxisLayoutMapping> to_planar() {
  return {
      TensorAxisLayoutMapping{.from = TensorAxisLayout::kHWC, .to = TensorAxisLayout::kCHW},
      TensorAxisLayoutMapping{.from = TensorAxisLayout::kNHWC, .to = TensorAxisLayout::kNCHW},
  };
}

[[nodiscard]] const Diagnostic* find_diagnostic(const ExecutionPlan& plan, std::string_view token) {
  const auto diagnostics = plan.diagnostics();
  const auto found = std::ranges::find(diagnostics, token, &Diagnostic::token);
  return found == diagnostics.end() ? nullptr : &*found;
}

[[nodiscard]] bool has_mismatch(const Diagnostic& diagnostic, std::string_view field,
                                std::string_view provided, std::string_view required) {
  return diagnostic.detail &&
         std::ranges::any_of(diagnostic.detail->mismatches, [&](const DiagnosticMismatch& entry) {
           return entry.field.ends_with(field) && entry.provided == provided &&
                  entry.required == required;
         });
}

// camera [-> converter] -> viewer
[[nodiscard]] ExecutionPlan compile_chain(
    TensorOutputSpec camera, TensorInputSpec viewer,
    std::optional<std::vector<TensorAxisLayoutMapping>> converter = std::nullopt) {
  Graph graph{"tensor-axis-layout"};
  test::add_compile_test_default_clock(graph);
  auto source = graph.op<Camera>("camera", camera);
  auto sink = graph.op<Viewer>("viewer", viewer);
  if (converter) {
    auto convert = graph.op<Converter>("convert", *converter);
    graph.add_flow(source->output, convert->input);
    graph.add_flow(convert->output, sink->input);
  } else {
    graph.add_flow(source->output, sink->input);
  }
  return compile(graph, test::strict_port_contract_options());
}

[[nodiscard]] std::string thrown_by(const auto& author) {
  try {
    author();
  } catch (const RuntimeError& error) {
    return error.what();
  }
  return {};
}

// An axis layout fixes the rank, so it proves a rank requirement; a different rank beside it, or
// a rank set in the same form, is a declaration error.
// REQ: COMPILE-118
TEST(TensorAxisLayout, ALayoutFixesTheRank) {
  const ExecutionPlan plan =
      compile_chain(TensorOutputSpec{.representation = host_image(TensorAxisLayout::kHWC)},
                    TensorInputSpec{.representation = {.rank = 3U}});
  EXPECT_TRUE(plan.ok()) << plan.json();
  EXPECT_NE(plan.json().find("\"derived_axis_layout\""), std::string::npos) << plan.json();

  TensorRepresentation contradicted = host_image(TensorAxisLayout::kNCHW);
  contradicted.rank = 3U;
  Graph graph{"tensor-axis-layout-invalid"};
  test::add_compile_test_default_clock(graph);
  EXPECT_NE(thrown_by([&] {
              static_cast<void>(graph.op<Camera>("contradicted",
                                                 TensorOutputSpec{.representation = contradicted}));
            }).find("GRAPH_TENSOR_LOGICAL_BOUNDS_INVALID"),
            std::string::npos);
  static const std::array kRankSet{TensorAlternative{
      .representation = {.axis_layout = TensorAxisLayout::kHWC},
      .ranks = {3U, 4U},
  }};
  EXPECT_NE(
      thrown_by([&] {
        static_cast<void>(graph.op<Camera>("ranked", TensorOutputSpec{.alternatives = kRankSet}));
      }).find("GRAPH_TENSOR_ALTERNATIVES_INVALID"),
      std::string::npos);
}

// REQ: COMPILE-118
TEST(TensorAxisLayout, ARequiredLayoutIsProvedRefutedOrUnresolved) {
  const TensorInputSpec interleaved{.representation = {.axis_layout = TensorAxisLayout::kHWC}};

  EXPECT_TRUE(compile_chain(TensorOutputSpec{.representation = host_image(TensorAxisLayout::kHWC)},
                            interleaved)
                  .ok());

  // Rank 3 alone does not say whether channels come first or last.
  TensorRepresentation rank3 = kHostImage;
  rank3.rank = 3U;
  const ExecutionPlan unresolved =
      compile_chain(TensorOutputSpec{.representation = rank3}, interleaved);
  ASSERT_FALSE(unresolved.ok());
  const Diagnostic* missing = find_diagnostic(unresolved, "PORT_CONTRACT_UNRESOLVED");
  ASSERT_NE(missing, nullptr) << unresolved.json();
  EXPECT_TRUE(has_mismatch(*missing, "axis_layout", "unspecified", "HWC")) << unresolved.json();

  // A known planar producer never connects to an interleaved-only consumer.
  EXPECT_NE(
      thrown_by([&] {
        static_cast<void>(compile_chain(
            TensorOutputSpec{.representation = host_image(TensorAxisLayout::kCHW)}, interleaved));
      }).find("axis_layout: provided=CHW, required=HWC"),
      std::string::npos);
}

// REQ: COMPILE-118
TEST(TensorAxisLayout, LayoutFamiliesAreCoveredFormByForm) {
  static const std::array kInterleaved{
      TensorAlternative{.representation = {.axis_layout = TensorAxisLayout::kHWC}},
      TensorAlternative{.representation = {.axis_layout = TensorAxisLayout::kNHWC}},
  };
  static const std::array kSingleOrBatch{
      TensorAlternative{.representation = host_image(TensorAxisLayout::kHWC)},
      TensorAlternative{.representation = host_image(TensorAxisLayout::kNHWC)},
  };
  static const std::array kMixed{
      TensorAlternative{.representation = host_image(TensorAxisLayout::kHWC)},
      TensorAlternative{.representation = host_image(TensorAxisLayout::kCHW)},
  };

  EXPECT_TRUE(compile_chain(TensorOutputSpec{.alternatives = kSingleOrBatch},
                            TensorInputSpec{.alternatives = kInterleaved})
                  .ok());
  EXPECT_NE(thrown_by([&] {
              static_cast<void>(compile_chain(TensorOutputSpec{.alternatives = kMixed},
                                              TensorInputSpec{.alternatives = kInterleaved}));
            }).find("alternative[1].axis_layout: provided=CHW"),
            std::string::npos);
}

// A converter maps interleaved layouts to planar ones and keeps the rank, so the planar consumer
// is proved and the interleaved one is refuted.
// REQ: COMPILE-118
TEST(TensorAxisLayout, APreservedLayoutPassesThroughItsMap) {
  const TensorOutputSpec camera{.representation = host_image(TensorAxisLayout::kHWC)};

  EXPECT_TRUE(
      compile_chain(
          camera,
          TensorInputSpec{.representation = {.rank = 3U, .axis_layout = TensorAxisLayout::kHWC}},
          std::vector<TensorAxisLayoutMapping>{})
          .ok());

  const ExecutionPlan planar =
      compile_chain(camera,
                    TensorInputSpec{.representation = {.axis_layout = TensorAxisLayout::kCHW}},
                    to_planar());
  EXPECT_TRUE(planar.ok()) << planar.json();

  const ExecutionPlan interleaved =
      compile_chain(camera,
                    TensorInputSpec{.representation = {.axis_layout = TensorAxisLayout::kHWC}},
                    to_planar());
  ASSERT_FALSE(interleaved.ok());
  const Diagnostic* diagnostic = find_diagnostic(interleaved, "PHYSICAL_TENSOR_LAYOUT_MISMATCH");
  ASSERT_NE(diagnostic, nullptr) << interleaved.json();
  EXPECT_TRUE(has_mismatch(*diagnostic, "axis_layout", "CHW", "HWC")) << interleaved.json();
}

// REQ: COMPILE-118
TEST(TensorAxisLayout, ALayoutMapMustKeepTheRankAndNameTheFact) {
  const std::vector kRankChanging{
      TensorAxisLayoutMapping{.from = TensorAxisLayout::kHWC, .to = TensorAxisLayout::kNHWC}};
  Graph graph{"tensor-axis-layout-map"};
  test::add_compile_test_default_clock(graph);

  EXPECT_NE(thrown_by([&] {
              static_cast<void>(graph.op<Converter>("batching", kRankChanging));
            }).find("GRAPH_TENSOR_PRESERVATION_INVALID"),
            std::string::npos);
  EXPECT_NE(thrown_by([&] {
              static_cast<void>(graph.op<Converter>("unnamed", to_planar(), TensorFact::kDtype));
            }).find("GRAPH_TENSOR_PRESERVATION_INVALID"),
            std::string::npos);
}

// The application may state the layout of an operator's rank-3 output, but not one that changes
// its rank.
// REQ: COMPILE-118
TEST(TensorAxisLayout, AnApplicationMayAssertALayoutThatKeepsTheRank) {
  TensorRepresentation rank3 = kHostImage;
  rank3.rank = 3U;
  Graph graph{"tensor-axis-layout-assertion"};
  test::add_compile_test_default_clock(graph);
  auto source = graph.op<Camera>("camera", TensorOutputSpec{.representation = rank3});
  auto sink = graph.op<Viewer>(
      "viewer", TensorInputSpec{.representation = {.axis_layout = TensorAxisLayout::kHWC}});
  graph.configure(source->output)
      .produces_tensor(TensorOutputSpec{.representation = {.axis_layout = TensorAxisLayout::kHWC}});
  graph.add_flow(source->output, sink->input);

  const ExecutionPlan plan = compile(graph, test::strict_port_contract_options());
  EXPECT_TRUE(plan.ok()) << plan.json();
  EXPECT_NE(plan.json().find("\"axis_layout\":\"application_assertion\""), std::string::npos)
      << plan.json();

  EXPECT_NE(thrown_by([&] {
              graph.configure(source->output)
                  .produces_tensor(
                      TensorOutputSpec{.representation = {.axis_layout = TensorAxisLayout::kNHWC}});
            }).find("GRAPH_TENSOR_OVERRIDE_CONFLICT"),
            std::string::npos);
}

// REQ: COMPILE-118
TEST(TensorAxisLayout, LayoutRankIsKnownBeforeBoundsNormalization) {
  static constexpr std::array<std::int64_t, 3U> kWrongShape{8, 8, 3};
  static constexpr std::array<TensorAxisBounds, 2U> kAxes{{{.max_extent = 8U}, {.max_extent = 8U}}};
  EXPECT_NE(thrown_by([] {
              Graph graph{"layout-shape-conflict"};
              (void)graph.op<Camera>(
                  "source",
                  TensorOutputSpec{.representation = host_image(TensorAxisLayout::kHW),
                                   .bounds = tensor_bounds(TensorShapeView{kWrongShape})});
            }).find("GRAPH_TENSOR_LOGICAL_BOUNDS_INVALID"),
            std::string::npos);
  EXPECT_NE(thrown_by([] {
              Graph graph{"input-layout-shape-conflict"};
              (void)graph.op<Viewer>(
                  "sink",
                  TensorInputSpec{.representation = host_image(TensorAxisLayout::kHW),
                                  .bounds = tensor_bounds(TensorShapeView{kWrongShape})});
            }).find("GRAPH_TENSOR_LOGICAL_BOUNDS_INVALID"),
            std::string::npos);
  const auto plan =
      compile_chain(TensorOutputSpec{.representation = host_image(TensorAxisLayout::kHW),
                                     .bounds = TensorBounds{.axes = kAxes}},
                    TensorInputSpec{.representation = host_image(TensorAxisLayout::kHW),
                                    .bounds = TensorBounds{.axes = kAxes}});
  EXPECT_TRUE(plan.ok()) << plan.json();
}

class RankFamilyConverter final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.input(input, "input");
    spec.output(output, "output")
        .produces_tensor(TensorOutputSpec{.representation = {.memory_kind = MemoryKind::kHost}})
        .preserves(input, TensorFact::kAxisLayout);
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }
  Input<Tensor> input;
  Output<Tensor> output;
};

// REQ: COMPILE-118
TEST(TensorAxisLayout, PreservedLayoutMustBelongToTheDeclaredRankFamily) {
  for (const unsigned spelling : {0U, 1U, 2U, 3U}) {
    for (const bool admitted : {false, true}) {
      const auto ranks = (1U << (admitted ? 3U : 2U)) | (1U << 4U);
      Graph graph{"preserved-layout-rank-set"};
      test::add_compile_test_default_clock(graph);
      const std::array upstream{
          TensorAlternative{.representation = host_image(TensorAxisLayout::kHWC)},
          TensorAlternative{.representation = host_image(spelling == 3U ? TensorAxisLayout::kNHWC
                                                                        : TensorAxisLayout::kCHW)}};
      const TensorOutputSpec source =
          spelling == 0U ? TensorOutputSpec{.representation = host_image(TensorAxisLayout::kHWC)}
                         : TensorOutputSpec{
                               .alternatives = std::span{upstream}.first(spelling == 1U ? 1U : 2U)};
      const auto camera = graph.op<Camera>("camera", source);
      const auto converter = graph.op<RankFamilyConverter>("converter");
      const std::array forms{TensorAlternative{.representation = {.memory_kind = MemoryKind::kHost},
                                               .ranks = {admitted ? 3U : 2U, 4U}}};
      graph.configure(converter->output).produces_tensor(TensorOutputSpec{.alternatives = forms});
      graph.add_flow(camera->output, converter->input);
      const auto plan = compile(graph, test::strict_port_contract_options());
      EXPECT_EQ(plan.ok(), admitted) << plan.json();
      if (!admitted) {
        EXPECT_NE(find_diagnostic(plan, "PORT_CONTRACT_PRESERVATION_CONFLICT"), nullptr)
            << plan.json();
        const auto found = std::ranges::find_if(
            plan.ports(), [](const auto& port) { return port.local_name == "output"; });
        ASSERT_NE(found, plan.ports().end());
        ASSERT_TRUE(found->tensor_contract);
        EXPECT_FALSE(found->tensor_contract->representation.axis_layout);
        EXPECT_EQ(found->tensor_contract->alternatives.front().rank_mask, ranks);
      }
    }
  }
}

// REQ: COMPILE-118
TEST(TensorAxisLayout, PreservedLayoutNarrowsSeparateRankAlternatives) {
  for (const bool mask : {false, true}) {
    for (const bool excludes : {false, true}) {
      Graph graph{"preserved-layout-split-ranks"};
      test::add_compile_test_default_clock(graph);
      const std::array upstream{
          TensorAlternative{.representation = host_image(TensorAxisLayout::kHWC)},
          TensorAlternative{.representation = host_image(TensorAxisLayout::kNHWC)}};
      const auto camera = graph.op<Camera>("camera", TensorOutputSpec{.alternatives = upstream});
      const auto converter = graph.op<RankFamilyConverter>("converter");
      const std::array split{
          TensorAlternative{.representation = {.memory_kind = MemoryKind::kHost, .rank = 3U}},
          TensorAlternative{.representation = {.memory_kind = MemoryKind::kHost, .rank = 4U}}};
      const std::array grouped{
          TensorAlternative{.representation = {.memory_kind = MemoryKind::kHost},
                            .ranks = excludes ? TensorRankSet{3U} : TensorRankSet{3U, 4U}}};
      const auto forms = mask ? std::span<const TensorAlternative>{grouped}
                              : std::span<const TensorAlternative>{split}.first(excludes ? 1U : 2U);
      graph.configure(converter->output).produces_tensor(TensorOutputSpec{.alternatives = forms});
      graph.add_flow(camera->output, converter->input);
      const auto plan = compile(graph, test::strict_port_contract_options());
      EXPECT_EQ(plan.ok(), !excludes) << plan.json();
      if (excludes)
        EXPECT_NE(find_diagnostic(plan, "PORT_CONTRACT_PRESERVATION_CONFLICT"), nullptr)
            << plan.json();
    }
  }
}

// REQ: COMPILE-118
TEST(TensorAxisLayout, DefaultRankChangesDoNotInheritLayout) {
  Graph graph{"default-layout-rank-change"};
  test::add_compile_test_default_clock(graph);
  const auto camera = graph.op<Camera>(
      "camera", TensorOutputSpec{.representation = host_image(TensorAxisLayout::kHWC)});
  const auto converter = graph.op<Converter>(
      "convert",
      std::vector<TensorAxisLayoutMapping>{},
      std::nullopt,
      TensorOutputSpec{.representation = {.memory_kind = MemoryKind::kHost, .rank = 4U}});
  const auto viewer = graph.op<Viewer>("viewer", TensorInputSpec{.representation = {.rank = 4U}});
  graph.add_flow(camera->output, converter->input);
  graph.add_flow(converter->output, viewer->input);
  const auto plan = compile(graph, test::strict_port_contract_options());
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto output = std::ranges::find(plan.ports(), "output", &PortPlanRecord::local_name);
  ASSERT_NE(output, plan.ports().end());
  ASSERT_TRUE(output->tensor_contract);
  EXPECT_EQ(output->tensor_contract->representation.rank, 4U);
  EXPECT_FALSE(output->tensor_contract->representation.axis_layout);
}

// REQ: COMPILE-118
TEST(TensorAxisLayout, DefaultMapsRejectAnOwnLayoutLikeExplicitMaps) {
  for (const auto selection :
       {std::optional<TensorFact>{}, std::optional{TensorFact::kAxisLayout}}) {
    Graph graph{"default-map-own-layout"};
    const auto error = thrown_by([&] {
      (void)graph.op<Converter>(
          "convert",
          to_planar(),
          selection,
          TensorOutputSpec{.representation = host_image(TensorAxisLayout::kCHW)});
    });
    EXPECT_NE(error.find("GRAPH_TENSOR_PRESERVATION_CONFLICT output=output input=input"),
              std::string::npos)
        << error;
    EXPECT_NE(error.find(selection ? "reason=the output both declares and preserves these facts"
                                   : "reason=the preservation selection excludes axis_layout"),
              std::string::npos)
        << error;
    EXPECT_NE(error.find(selection ? "drop them from the output's own declaration"
                                   : "select TensorFact::kAxisLayout explicitly"),
              std::string::npos)
        << error;
  }
}

// REQ: COMPILE-118
TEST(TensorAxisLayout, ExplicitLayoutMappingStillProvesTheConvertedOutput) {
  Graph graph{"explicit-layout-map"};
  test::add_compile_test_default_clock(graph);
  const auto camera = graph.op<Camera>(
      "camera", TensorOutputSpec{.representation = host_image(TensorAxisLayout::kHWC)});
  const auto converter = graph.op<Converter>(
      "convert", to_planar(), TensorFact::kDtype | TensorFact::kRank | TensorFact::kAxisLayout);
  const auto viewer = graph.op<Viewer>(
      "viewer", TensorInputSpec{.representation = host_image(TensorAxisLayout::kCHW)});
  graph.add_flow(camera->output, converter->input);
  graph.add_flow(converter->output, viewer->input);
  const auto plan = compile(graph, test::strict_port_contract_options());
  EXPECT_TRUE(plan.ok()) << plan.json();
}

// REQ: COMPILE-120
TEST(TensorAxisLayout, DefaultMapRejectsAnOwnedRankInsteadOfIgnoringTheMap) {
  Graph graph{"default-map-owned-rank"};
  const auto error = thrown_by([&] {
    (void)graph.op<Converter>(
        "convert",
        to_planar(),
        std::nullopt,
        TensorOutputSpec{.representation = {.memory_kind = MemoryKind::kHost, .rank = 3U}});
  });
  EXPECT_NE(error.find("GRAPH_TENSOR_PRESERVATION_CONFLICT"), std::string::npos);
  EXPECT_NE(error.find("output=output input=input"), std::string::npos);
  EXPECT_NE(error.find("reason=the preservation selection excludes axis_layout"),
            std::string::npos);
  EXPECT_NE(error.find("select TensorFact::kAxisLayout explicitly"), std::string::npos);
}

class DiscoverMappedRelay final : public Operator<> {
 public:
  explicit DiscoverMappedRelay(TensorFact facts) : facts_(facts) {}
  void setup(OperatorSpec& spec) override {
    spec.input(input, "input");
    spec.output(output, "output")
        .produces_tensor(
            TensorOutputSpec{.representation = {.memory_kind = MemoryKind::kHost},
                             .bounds = TensorBounds{.max_rank = 4U, .max_byte_span = 256U}})
        .preserves(input, to_planar())
        .lifecycle_tensor_facts(LifecycleStage::kDiscover, facts_);
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }
  Input<Tensor> input;
  Output<Tensor> output;

 private:
  TensorFact facts_;
};

// REQ: COMPILE-121
TEST(TensorAxisLayout, DefaultMapRejectsLifecycleRankAuthority) {
  for (const auto facts : {TensorFact::kRank, TensorFact::kBounds, TensorFact::kAxisLayout}) {
    Graph graph{"default-map-discover-rank"};
    const auto error = thrown_by([&] { (void)graph.op<DiscoverMappedRelay>("relay", facts); });
    EXPECT_NE(error.find("GRAPH_TENSOR_PRESERVATION_CONFLICT"), std::string::npos) << error;
    EXPECT_NE(error.find("reason=the preservation selection excludes axis_layout"),
              std::string::npos)
        << error;
  }
}

}  // namespace
}  // namespace holoscan
// NOLINTEND(bugprone-unchecked-optional-access)
