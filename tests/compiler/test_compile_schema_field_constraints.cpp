/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <array>
#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/diagnostic.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/schema/sdk_schemas.hpp>
#include <holoscan/sensor_io/sensor_schema_package.hpp>
#include <holoscan/testing/compile_options.hpp>

#include "compile_test_graph.hpp"
#include "compiler/compile_internal.hpp"
#include "core/parameter_schema_test_access.hpp"

// GTest fatal assertions establish optional preconditions that clang-tidy does not model.
// NOLINTBEGIN(bugprone-unchecked-optional-access)
namespace holoscan {
enum class TestFieldMode : std::uint8_t { kRGB, kRGBA, kBoth };
struct FieldDerivationParams {
  TestFieldMode mode{TestFieldMode::kRGB};
  bool runtime_mode{};
};
HOLOSCAN_PARAM_SCHEMA(
    FieldDerivationParams,
    holoscan::detail::ParamSchemaTestAccess::proven(
        holoscan::param_schema("holoscan.test.FieldDerivationParams", 1)),
    holoscan::field<&FieldDerivationParams::mode>("mode").recompile_required().enum_values(
        {param_enum_value("rgb", TestFieldMode::kRGB),
         param_enum_value("rgba", TestFieldMode::kRGBA),
         param_enum_value("both", TestFieldMode::kBoth)}),
    holoscan::field<&FieldDerivationParams::runtime_mode>("runtime_mode").runtime_mutable());

namespace {

using Encodings = std::vector<schema::ImageEncoding>;

// The generated-schema default is unavailable for scalar and bare Tensor ports.
template <typename T>
concept HasDefaultFieldPreservation =
    requires(TensorOutputSpecBuilder& out, const Input<T>& in) { out.preserves_fields(in); };
static_assert(HasDefaultFieldPreservation<schema::ImageT>);
static_assert(HasDefaultFieldPreservation<schema::TensorPacketT>);
static_assert(!HasDefaultFieldPreservation<std::uint32_t>);
static_assert(!HasDefaultFieldPreservation<Tensor>);

// Builds the constraint list once per authoring call; an empty list declares nothing.
template <bool kProducer, typename Builder>
void declare_encodings(Builder& builder, const Encodings& encodings) {
  if (encodings.empty()) {
    return;
  }
  // The authoring API takes an initializer list, so spell the few shapes these tests use.
  const auto apply = [&](std::initializer_list<schema::ImageEncoding> values) {
    if constexpr (kProducer) {
      builder.produces_field(schema::ImageFields::encoding, values);
    } else {
      builder.expects_field(schema::ImageFields::encoding, values);
    }
  };
  switch (encodings.size()) {
    case 1U:
      apply({encodings[0]});
      break;
    case 2U:
      apply({encodings[0], encodings[1]});
      break;
    default:
      apply({encodings[0], encodings[1], encodings[2]});
      break;
  }
}

class Camera final : public Operator<> {
 public:
  explicit Camera(Encodings encodings) : encodings_(std::move(encodings)) {}

  void setup(OperatorSpec& spec) override {
    auto& port = spec.output(output, "frames");
    declare_encodings<true>(port, encodings_);
  }

  expected<void, Error> compute(ExecutionContext&) override { return {}; }

  Output<schema::ImageT> output;

 private:
  Encodings encodings_;
};

// Passes images on with their encoding, except that a Bayer mosaic becomes uninterpreted.
class Resize final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.input(input, "input");
    spec.output(output, "output")
        .preserves_field(input,
                         schema::ImageFields::encoding,
                         {{schema::ImageEncoding_BAYER_RGGB, {schema::ImageEncoding_CUSTOM}}});
  }

  expected<void, Error> compute(ExecutionContext&) override { return {}; }

  Input<schema::ImageT> input;
  Output<schema::ImageT> output;
};

class Viewer final : public Operator<> {
 public:
  explicit Viewer(Encodings encodings) : encodings_(std::move(encodings)) {}

  void setup(OperatorSpec& spec) override {
    auto& port = spec.input(input, "input");
    declare_encodings<false>(port, encodings_);
  }

  expected<void, Error> compute(ExecutionContext&) override { return {}; }

  Input<schema::ImageT> input;

 private:
  Encodings encodings_;
};

[[nodiscard]] const Diagnostic* find_diagnostic(const ExecutionPlan& plan, std::string_view token) {
  const auto diagnostics = plan.diagnostics();
  const auto found = std::ranges::find(diagnostics, token, &Diagnostic::token);
  return found == diagnostics.end() ? nullptr : &*found;
}

[[nodiscard]] bool has_mismatch(const Diagnostic& diagnostic, std::string_view field,
                                std::string_view provided, std::string_view required) {
  return diagnostic.detail &&
         std::ranges::any_of(diagnostic.detail->mismatches, [&](const DiagnosticMismatch& entry) {
           return entry.field == field && entry.provided == provided && entry.required == required;
         });
}

[[nodiscard]] std::string thrown_by(const auto& author) {
  try {
    author();
  } catch (const RuntimeError& error) {
    return error.what();
  }
  return {};
}

struct Chain {
  Encodings camera;
  Encodings viewer;
  bool resize{};
  std::optional<Encodings> resize_assertion;
  CompileOptions options;
};

// camera [-> resize] -> viewer
[[nodiscard]] ExecutionPlan compile_chain(Chain chain) {
  Graph graph{"schema-field-constraints"};
  test::add_compile_test_default_clock(graph);
  auto source = graph.op<Camera>("camera", chain.camera);
  auto sink = graph.op<Viewer>("viewer", chain.viewer);
  if (chain.resize) {
    auto resize = graph.op<Resize>("resize");
    if (chain.resize_assertion) {
      auto& configurator = graph.configure(resize->output);
      declare_encodings<true>(configurator, *chain.resize_assertion);
    }
    graph.add_flow(source->output, resize->input);
    graph.add_flow(resize->output, sink->input);
  } else {
    graph.add_flow(source->output, sink->input);
  }
  return compile(graph, chain.options);
}

// REQ: COMPILE-119
TEST(SchemaFieldConstraints, APromisedEncodingProvesTheRequirement) {
  const ExecutionPlan plan = compile_chain({
      .camera = {schema::ImageEncoding_RGB8},
      .viewer = {schema::ImageEncoding_RGB8, schema::ImageEncoding_RGBA8},
  });

  EXPECT_TRUE(plan.ok()) << plan.json();
  EXPECT_EQ(find_diagnostic(plan, "PORT_CONTRACT_RELAXED"), nullptr) << plan.json();
  EXPECT_NE(plan.json().find("\"field_name\":\"encoding\""), std::string::npos) << plan.json();
}

// A camera that may emit BGR8 never connects to a viewer that reads only RGB8.
// REQ: COMPILE-119
TEST(SchemaFieldConstraints, AnUncoveredEncodingFailsWhenConnected) {
  // Key setup: the family overlaps the consumer, so an application can truthfully narrow it.
  const auto message = thrown_by([] {
    static_cast<void>(compile_chain({
        .camera = {schema::ImageEncoding_RGB8, schema::ImageEncoding_BGR8},
        .viewer = {schema::ImageEncoding_RGB8},
    }));
  });
  // Key assertion: name the actual output rather than an unattached producer_port placeholder.
  EXPECT_NE(message.find("GRAPH_FIELD_EDGE_CONFLICT: cannot connect camera.frames -> viewer.input; "
                         "encoding: provided=BGR8, required=RGB8"),
            std::string::npos);
  EXPECT_NE(message.find("graph.configure(camera.frames).produces_field()"), std::string::npos);
  EXPECT_EQ(message.find("producer_port"), std::string::npos);
}

// In 5.1 an unstated encoding warns rather than failing; an application can already choose the
// 5.2 behavior.
// REQ: COMPILE-119
TEST(SchemaFieldConstraints, AnUnstatedEncodingWarnsUntilTheApplicationRejectsIt) {
  const ExecutionPlan warned = compile_chain({.viewer = {schema::ImageEncoding_RGB8}});
  EXPECT_TRUE(warned.ok()) << warned.json();
  const Diagnostic* advisory = find_diagnostic(warned, "PORT_CONTRACT_RELAXED");
  ASSERT_NE(advisory, nullptr) << warned.json();
  EXPECT_TRUE(has_mismatch(*advisory, "encoding", "unspecified", "RGB8")) << warned.json();
  ASSERT_TRUE(advisory->detail);
  EXPECT_NE(advisory->detail->error.message.find("Holoscan SDK 5.3 rejects it"), std::string::npos)
      << advisory->detail->error.message;

  CompileOptions strict;
  strict.missing_field_evidence = MissingEvidencePolicy::kReject;
  const ExecutionPlan rejected =
      compile_chain({.viewer = {schema::ImageEncoding_RGB8}, .options = strict});
  ASSERT_FALSE(rejected.ok());
  EXPECT_NE(find_diagnostic(rejected, "PORT_CONTRACT_UNRESOLVED"), nullptr) << rejected.json();
}

// The application may state an operator's encoding or narrow it, never widen it.
// REQ: COMPILE-119
TEST(SchemaFieldConstraints, AnApplicationMayStateOrNarrowAnEncoding) {
  Graph graph{"schema-field-assertion"};
  test::add_compile_test_default_clock(graph);
  auto unstated = graph.op<Camera>("unstated", Encodings{});
  auto family =
      graph.op<Camera>("family", Encodings{schema::ImageEncoding_RGB8, schema::ImageEncoding_BGR8});
  auto first = graph.op<Viewer>("first", Encodings{schema::ImageEncoding_RGB8});
  auto second = graph.op<Viewer>("second", Encodings{schema::ImageEncoding_RGB8});
  graph.configure(unstated->output)
      .produces_field(schema::ImageFields::encoding, {schema::ImageEncoding_RGB8});
  graph.configure(family->output)
      .produces_field(schema::ImageFields::encoding, {schema::ImageEncoding_RGB8});
  graph.add_flow(unstated->output, first->input);
  graph.add_flow(family->output, second->input);

  const ExecutionPlan plan = compile(graph, test::strict_port_contract_options());
  EXPECT_TRUE(plan.ok()) << plan.json();
  EXPECT_NE(plan.json().find("\"origin\":\"application_assertion\""), std::string::npos)
      << plan.json();

  EXPECT_NE(thrown_by([&] {
              graph.configure(family->output)
                  .produces_field(schema::ImageFields::encoding, {schema::ImageEncoding_RGBA8});
            }).find("GRAPH_FIELD_OVERRIDE_CONFLICT"),
            std::string::npos);
  // A claim made after the connection must still be admitted by its consumer.
  EXPECT_NE(thrown_by([&] {
              graph.configure(unstated->output)
                  .produces_field(schema::ImageFields::encoding, {schema::ImageEncoding_BGR8});
            }).find("GRAPH_FIELD_EDGE_CONFLICT"),
            std::string::npos);
}

// A resize passes the encoding on, mapping a Bayer mosaic to an uninterpreted image, so a viewer
// that also accepts CUSTOM is proved and one that reads only RGB8 is refuted at compile.
// REQ: COMPILE-119
TEST(SchemaFieldConstraints, APreservedEncodingPassesThroughItsMap) {
  const Encodings mosaic_or_rgb{schema::ImageEncoding_RGB8, schema::ImageEncoding_BAYER_RGGB};

  const ExecutionPlan custom = compile_chain({
      .camera = mosaic_or_rgb,
      .viewer = {schema::ImageEncoding_RGB8, schema::ImageEncoding_CUSTOM},
      .resize = true,
  });
  EXPECT_TRUE(custom.ok()) << custom.json();
  EXPECT_NE(custom.json().find("\"origin\":\"propagated_from_input\""), std::string::npos)
      << custom.json();

  const ExecutionPlan rgb_only = compile_chain({
      .camera = mosaic_or_rgb,
      .viewer = {schema::ImageEncoding_RGB8},
      .resize = true,
  });
  ASSERT_FALSE(rgb_only.ok());
  const Diagnostic* diagnostic = find_diagnostic(rgb_only, "PORT_CONTRACT_FIELD_MISMATCH");
  ASSERT_NE(diagnostic, nullptr) << rgb_only.json();
  EXPECT_TRUE(has_mismatch(*diagnostic, "encoding", "CUSTOM", "RGB8")) << rgb_only.json();
}

// An assertion about a preserved encoding is checked against what the camera promises, and stands
// as the resize's promise when the camera promises nothing.
// REQ: COMPILE-119
TEST(SchemaFieldConstraints, AnAssertionAboutAPreservedEncodingMustAgreeWithIt) {
  const ExecutionPlan contradicted = compile_chain({
      .camera = {schema::ImageEncoding_RGB8, schema::ImageEncoding_BGR8},
      .viewer = {schema::ImageEncoding_RGB8},
      .resize = true,
      .resize_assertion = Encodings{schema::ImageEncoding_RGB8},
  });
  ASSERT_FALSE(contradicted.ok());
  const Diagnostic* conflict = find_diagnostic(contradicted, "PORT_CONTRACT_PRESERVATION_CONFLICT");
  ASSERT_NE(conflict, nullptr) << contradicted.json();
  EXPECT_TRUE(has_mismatch(*conflict, "encoding", "BGR8", "RGB8")) << contradicted.json();

  const ExecutionPlan asserted = compile_chain({
      .viewer = {schema::ImageEncoding_RGB8},
      .resize = true,
      .resize_assertion = Encodings{schema::ImageEncoding_RGB8},
  });
  EXPECT_TRUE(asserted.ok()) << asserted.json();
  EXPECT_EQ(find_diagnostic(asserted, "PORT_CONTRACT_RELAXED"), nullptr) << asserted.json();
}

class InvalidCamera final : public Operator<> {
 public:
  explicit InvalidCamera(bool unnamed) : unnamed_(unnamed) {}

  void setup(OperatorSpec& spec) override {
    if (unnamed_) {
      spec.output(output, "frames")
          .produces_field(schema::ImageFields::encoding, {static_cast<schema::ImageEncoding>(60)});
    } else {
      spec.input(input, "input");
      spec.output(output, "frames")
          .produces_field(schema::ImageFields::encoding, {schema::ImageEncoding_RGB8})
          .preserves_field(input, schema::ImageFields::encoding);
    }
  }

  expected<void, Error> compute(ExecutionContext&) override { return {}; }

  Input<schema::ImageT> input;
  Output<schema::ImageT> output;

 private:
  bool unnamed_;
};

// REQ: COMPILE-119
TEST(SchemaFieldConstraints, RejectsUnnamedValuesAndAPreservedFieldThatIsAlsoPromised) {
  Graph graph{"schema-field-invalid"};
  test::add_compile_test_default_clock(graph);
  EXPECT_NE(thrown_by([&] {
              static_cast<void>(graph.op<InvalidCamera>("unnamed", true));
            }).find("GRAPH_FIELD_CONSTRAINT_INVALID"),
            std::string::npos);
  EXPECT_NE(thrown_by([&] {
              static_cast<void>(graph.op<InvalidCamera>("both", false));
            }).find("GRAPH_FIELD_PRESERVATION_INVALID"),
            std::string::npos);
}

class CrossSchemaRelay final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.input(input, "input");
    spec.output(output, "output").preserves_field(input, schema::ImageFields::encoding);
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }
  Input<schema::ImuT> input;
  Output<schema::ImageT> output;
};

// REQ: COMPILE-119
TEST(SchemaFieldConstraints, RejectsPreservationFromAnotherSchemaWithTheSameFieldId) {
  // Image encoding and Imu linear acceleration both have field ID 3.
  Graph graph{"cross-schema-preservation"};
  EXPECT_NE(thrown_by([&] {
              static_cast<void>(graph.op<CrossSchemaRelay>("relay"));
            }).find("GRAPH_FIELD_PRESERVATION_INVALID"),
            std::string::npos);
}

class FieldSelectingRelay final : public Operator<> {
 public:
  explicit FieldSelectingRelay(bool second) : second_(second) {}
  void setup(OperatorSpec& spec) override {
    spec.input(first, "first");
    spec.input(second, "second");
    spec.output(output, "output")
        .preserves_field(second_ ? second : first, schema::ImageFields::encoding);
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }
  Input<schema::ImageT> first;
  Input<schema::ImageT> second;
  Output<schema::ImageT> output;

 private:
  bool second_;
};

// REQ: COMPILE-119
TEST(SchemaFieldConstraints, FieldOnlyPreservationHashesItsSourceInput) {
  const auto compile_selected = [](bool second) {
    Graph graph{"field-preservation-hash"};
    test::add_compile_test_default_clock(graph);
    const auto rgb = graph.op<Camera>("rgb", Encodings{schema::ImageEncoding_RGB8});
    const auto bgr = graph.op<Camera>("bgr", Encodings{schema::ImageEncoding_BGR8});
    const auto relay = graph.op<FieldSelectingRelay>("relay", second);
    graph.add_flow(rgb->output, relay->first);
    graph.add_flow(bgr->output, relay->second);
    return compile(graph, test::strict_port_contract_options());
  };
  const auto first = compile_selected(false);
  const auto second = compile_selected(true);
  ASSERT_TRUE(first.ok()) << first.json();
  ASSERT_TRUE(second.ok()) << second.json();
  EXPECT_NE(first.graph_hash(), second.graph_hash());
  const auto encoding = [](const ExecutionPlan& plan) {
    const auto found = std::ranges::find_if(
        plan.ports(), [](const auto& port) { return port.local_name == "output"; });
    return found != plan.ports().end() && !found->field_constraints.empty()
               ? found->field_constraints.front().values
               : 0U;
  };
  EXPECT_EQ(encoding(first), std::uint64_t{1U} << schema::ImageEncoding_RGB8);
  EXPECT_EQ(encoding(second), std::uint64_t{1U} << schema::ImageEncoding_BGR8);
}

// Declares an encoding from one finite Parameter, with controls for rejected setup sources.
class ParameterCamera final : public Operator<FieldDerivationParams> {
 public:
  explicit ParameterCamera(bool incomplete = false, bool mutable_source = false,
                           bool literal = false)
      : incomplete_(incomplete), mutable_(mutable_source), literal_(literal) {}
  void setup(OperatorSpec& spec) override {
    auto& image = spec.output(output, "frames");
    TensorOutputSpec storage{.representation = {.memory_kind = MemoryKind::kHost,
                                                .dtype = DLDataType{kDLUInt, 8U, 1U},
                                                .rank = 3U,
                                                .strides = TensorStridePolicy::kContiguousOnly},
                             .bounds = TensorBounds{.max_rank = 3U, .max_byte_span = 12U},
                             .storage = TensorOutputStorage::kRuntimePool};
    storage.transfer =
        TensorTransferPolicy{.foreign_emit_policy = InterfaceTensorEmitPolicy::kCopyIfNeeded};
    image.tensor_field(schema::ImageTensorFields::data).produces_tensor(storage);
    if (incomplete_) {
      image.produces_field(
          schema::ImageFields::encoding,
          parameter_field(param_ref<&FieldDerivationParams::mode>(),
                          {field_case(TestFieldMode::kRGB, schema::ImageEncoding_RGB8)}));
    } else if (mutable_) {
      image.produces_field(schema::ImageFields::encoding,
                           parameter_field(param_ref<&FieldDerivationParams::runtime_mode>(),
                                           {field_case(false, schema::ImageEncoding_RGB8),
                                            field_case(true, schema::ImageEncoding_RGBA8)}));
    } else {
      image.produces_field(
          schema::ImageFields::encoding,
          parameter_field(param_ref<&FieldDerivationParams::mode>(),
                          {field_case(TestFieldMode::kRGB, schema::ImageEncoding_RGB8),
                           field_case(TestFieldMode::kRGBA, {schema::ImageEncoding_RGBA8}),
                           field_case(TestFieldMode::kBoth,
                                      {schema::ImageEncoding_RGB8, schema::ImageEncoding_RGBA8})}));
    }
    if (literal_)
      image.produces_field(schema::ImageFields::encoding, {schema::ImageEncoding_RGB8});
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }
  Output<schema::ImageT> output;

 private:
  bool incomplete_;
  bool mutable_;
  bool literal_;
};

// Selecting the Parameter after setup must narrow the union before local or remote proofs.
// REQ: SCHEMA-023
TEST(SchemaFieldDerivation, ResolvesBeforeProofAndRecordsParameterOrigin) {
  // Key setup: camera[Parameter-selected encoding] -> viewer[RGB8], locally or remotely.
  // Key assertion: compilation uses the selected case rather than the setup-time union.
  for (const auto mode : {TestFieldMode::kRGB, TestFieldMode::kRGBA, TestFieldMode::kBoth}) {
    for (const bool remote : {false, true}) {
      Graph graph{"parameter-encoding"};
      test::add_compile_test_default_clock(graph);
      auto camera = graph.op<ParameterCamera>("camera");
      camera.set_params(FieldDerivationParams{.mode = mode});
      auto viewer = graph.op<Viewer>("viewer", Encodings{schema::ImageEncoding_RGB8});
      graph.add_flow(camera->output, viewer->input);
      detail::ProcessPlacementBinding placement;
      const std::array producers{detail::GraphObjectSelector{.graph_path = "camera"}};
      const std::array consumers{detail::GraphObjectSelector{.graph_path = "viewer"}};
      if (remote) {
        placement.bind_process_role(
            "producer", detail::ProcessPlacement{.members = producers, .launch_group = "producer"});
        placement.bind_process_role(
            "consumer", detail::ProcessPlacement{.members = consumers, .launch_group = "consumer"});
      }
      const auto plan = remote ? detail::compile_with_process_placement(
                                     graph, testing::strict_compile_options(), std::move(placement))
                               : compile(graph, testing::strict_compile_options());
      EXPECT_EQ(plan.ok(), mode == TestFieldMode::kRGB) << plan.json();
      if (plan.ok()) {
        EXPECT_NE(plan.json().find("derived_from_parameter"), std::string::npos);
        EXPECT_EQ(find_diagnostic(plan, "PORT_CONTRACT_RELAXED"), nullptr);
      } else {
        EXPECT_NE(find_diagnostic(plan, "PORT_CONTRACT_FIELD_MISMATCH"), nullptr) << plan.json();
      }
    }
  }
}

// REQ: SCHEMA-023
TEST(SchemaFieldDerivation, RejectsIncompleteDuplicateAndMutableSources) {
  Graph graph{"invalid-parameter-encoding"};
  // Key setup: incomplete mappings and mixed sources fail while the owning port is known.
  const auto incomplete =
      thrown_by([&] { static_cast<void>(graph.op<ParameterCamera>("incomplete", true)); });
  const auto literal = thrown_by(
      [&] { static_cast<void>(graph.op<ParameterCamera>("literal", false, false, true)); });
  // Key assertion: each case has its own token, location, selecting Parameter and remedy.
  EXPECT_TRUE(incomplete.starts_with("kInvalidArgument: GRAPH_FIELD_MAPPING_INVALID"))
      << incomplete;
  EXPECT_NE(incomplete.find("port=frames field=encoding parameter=mode"), std::string::npos);
  EXPECT_NE(incomplete.find("missing cases: rgba, both"), std::string::npos);
  EXPECT_NE(incomplete.find("operator=incomplete"), std::string::npos);
  EXPECT_TRUE(literal.starts_with("kInvalidArgument: GRAPH_FIELD_SOURCE_CONFLICT")) << literal;
  EXPECT_NE(literal.find("port=frames field=encoding parameter=mode"), std::string::npos);
  EXPECT_NE(literal.find("choose one literal, preserved, or Parameter-derived source"),
            std::string::npos);
  EXPECT_NE(literal.find("operator=literal"), std::string::npos);
  Graph mutable_graph{"mutable-parameter-encoding"};
  test::add_compile_test_default_clock(mutable_graph);
  static_cast<void>(mutable_graph.op<ParameterCamera>("camera", false, true));
  const auto rejected = compile(mutable_graph, testing::strict_compile_options());
  EXPECT_FALSE(rejected.ok());
  EXPECT_NE(find_diagnostic(rejected, "PHYSICAL_FIELD_PARAMETER_MUTABILITY_INVALID"), nullptr)
      << rejected.json();
}

// REQ: SCHEMA-023
TEST(SchemaFieldDerivation, ApplicationAssertionsCannotContradictSelectedCase) {
  // Key setup: the application asserts RGBA8 on a Parameter-selected RGB8 output.
  // Key assertion: a contradictory assertion rejects even without a connected consumer.
  Graph graph{"parameter-field-assertion"};
  test::add_compile_test_default_clock(graph);
  auto camera = graph.op<ParameterCamera>("camera");
  camera.set_params(FieldDerivationParams{.mode = TestFieldMode::kRGB});
  graph.configure(camera->output)
      .produces_field(schema::ImageFields::encoding, {schema::ImageEncoding_RGBA8});
  const auto rejected = compile(graph, testing::strict_compile_options());
  EXPECT_FALSE(rejected.ok());
  EXPECT_NE(find_diagnostic(rejected, "PHYSICAL_FIELD_CONTRACT_CONFLICT"), nullptr)
      << rejected.json();
}

// REQ: SCHEMA-024
TEST(SchemaFieldDerivation, ApplicationAssertionsMayNarrowASelectedFamily) {
  // Key setup: camera[RGB8 or RGBA8] -> viewer[RGB8], with an RGB8 application assertion.
  // Key assertion: narrowing a selected family proves this fixed configuration.
  Graph graph{"narrow-selected-encoding-family"};
  test::add_compile_test_default_clock(graph);
  auto camera = graph.op<ParameterCamera>("camera");
  camera.set_params(FieldDerivationParams{.mode = TestFieldMode::kBoth});
  graph.configure(camera->output)
      .produces_field(schema::ImageFields::encoding, {schema::ImageEncoding_RGB8});
  auto viewer = graph.op<Viewer>("viewer", Encodings{schema::ImageEncoding_RGB8});
  graph.add_flow(camera->output, viewer->input);
  const auto plan = compile(graph, testing::strict_compile_options());
  EXPECT_TRUE(plan.ok()) << plan.json();
  EXPECT_EQ(find_diagnostic(plan, "PORT_CONTRACT_RELAXED"), nullptr);
}

std::optional<std::vector<schema::ImageEncoding>> project_encoding(const TestFieldMode& mode) {
  if (mode == TestFieldMode::kRGBA)
    return std::nullopt;
  return std::vector{mode == TestFieldMode::kBoth ? schema::ImageEncoding_BGR8
                                                  : schema::ImageEncoding_RGB8};
}

std::optional<std::vector<schema::ImageEncoding>> other_encoding(const TestFieldMode&) {
  return std::vector{schema::ImageEncoding_RGBA8};
}

// Projects a structured source with controls for identity and result validation.
class ProjectedCamera final : public Operator<FieldDerivationParams> {
 public:
  explicit ProjectedCamera(bool other = false,
                           std::string identity = "holoscan.test.field-encoding.v1")
      : other_(other), identity_(std::move(identity)) {}
  void setup(OperatorSpec& spec) override {
    auto& image = spec.output(output, "frames");
    if (other_) {
      image.produces_field(schema::ImageFields::encoding,
                           parameter_projected_field<&other_encoding>(
                               identity_,
                               param_ref<&FieldDerivationParams::mode>(),
                               {schema::ImageEncoding_RGB8, schema::ImageEncoding_RGBA8}));
    } else {
      image.produces_field(schema::ImageFields::encoding,
                           parameter_projected_field<&project_encoding>(
                               identity_,
                               param_ref<&FieldDerivationParams::mode>(),
                               {schema::ImageEncoding_RGB8, schema::ImageEncoding_RGBA8}));
    }
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }
  Output<schema::ImageT> output;

 private:
  bool other_;
  std::string identity_;
};

// REQ: SCHEMA-024
TEST(SchemaFieldDerivation, InvalidProjectorIdentityNamesItsDeclaration) {
  // Key setup: a projector has valid output values but no semantic identity.
  Graph graph{"invalid-field-projector"};
  const auto message =
      thrown_by([&] { static_cast<void>(graph.op<ProjectedCamera>("camera", false, "")); });
  // Key assertion: identify a malformed derivation rather than an incomplete mapping.
  EXPECT_TRUE(message.starts_with("kInvalidArgument: GRAPH_FIELD_DERIVATION_INVALID")) << message;
  EXPECT_NE(message.find("port=frames field=encoding parameter=mode"), std::string::npos);
  EXPECT_NE(message.find("valid mapping or projector"), std::string::npos);
  EXPECT_NE(message.find("operator=camera"), std::string::npos);
}

// REQ: SCHEMA-024
TEST(SchemaFieldDerivation, InvalidMappedValueKeepsItsOwningContext) {
  // A malformed value reaches field validation so its error can identify the declaration.
  class InvalidValueCamera final : public Operator<FieldDerivationParams> {
   public:
    void setup(OperatorSpec& spec) override {
      spec.output(output, "frames")
          .produces_field(
              schema::ImageFields::encoding,
              parameter_field(
                  param_ref<&FieldDerivationParams::mode>(),
                  {field_case(TestFieldMode::kRGB, static_cast<schema::ImageEncoding>(64)),
                   field_case(TestFieldMode::kRGBA, schema::ImageEncoding_RGBA8),
                   field_case(TestFieldMode::kBoth, schema::ImageEncoding_RGB8)}));
    }
    expected<void, Error> compute(ExecutionContext&) override { return {}; }
    Output<schema::ImageT> output;
  };
  // Key setup: one destination is outside the supported named enum domain.
  Graph graph{"invalid-mapped-value"};
  const auto message =
      thrown_by([&] { static_cast<void>(graph.op<InvalidValueCamera>("camera")); });
  // Key assertion: keep the mapping token and the same context as other setup failures.
  EXPECT_TRUE(message.starts_with("kInvalidArgument: GRAPH_FIELD_MAPPING_INVALID")) << message;
  EXPECT_NE(message.find("port=frames field=encoding parameter=mode"), std::string::npos);
  EXPECT_NE(message.find("nonempty set of named field values"), std::string::npos);
  EXPECT_NE(message.find("operator=camera"), std::string::npos);
}

// REQ: SCHEMA-024
TEST(SchemaFieldDerivation, DisjointParameterEnvelopeRejectsAtComposition) {
  // Key setup: every case is RGB or RGBA, so no initial Parameter can emit BGR.
  Graph graph{"disjoint-parameter-envelope"};
  auto camera = graph.op<ParameterCamera>("camera");
  auto viewer = graph.op<Viewer>("viewer", Encodings{schema::ImageEncoding_BGR8});
  const auto message = thrown_by([&] { graph.add_flow(camera->output, viewer->input); });
  // Key assertion: reject the impossible edge before compilation or Parameter replay.
  EXPECT_TRUE(message.starts_with("kIncompatible: GRAPH_FIELD_EDGE_CONFLICT")) << message;
  EXPECT_NE(message.find("camera.frames -> viewer.input"), std::string::npos);
  EXPECT_NE(message.find("change the Parameter or insert a converter"), std::string::npos);
}

// REQ: SCHEMA-024
TEST(SchemaFieldDerivation, ProjectorsRejectOutsideTheEnvelopeAndLeaveNullOpen) {
  // Key setup: camera[projector: RGB8, null, or invalid BGR8] -> viewer, including BGR8
  // outside the envelope. Null states nothing, so its envelope cannot reject composition.
  for (const auto mode : {TestFieldMode::kRGB, TestFieldMode::kRGBA, TestFieldMode::kBoth}) {
    for (const auto required : {schema::ImageEncoding_RGB8, schema::ImageEncoding_BGR8}) {
      for (const auto policy : {MissingEvidencePolicy::kWarn, MissingEvidencePolicy::kReject}) {
        Graph graph{"projected-field-envelope"};
        test::add_compile_test_default_clock(graph);
        auto camera = graph.op<ProjectedCamera>("camera");
        camera.set_params(FieldDerivationParams{.mode = mode});
        auto viewer = graph.op<Viewer>("viewer", Encodings{required});
        graph.add_flow(camera->output, viewer->input);
        auto options = testing::strict_compile_options();
        options.missing_field_evidence = policy;
        const auto plan = compile(graph, options);
        // Key assertion: null follows missing-evidence policy even outside the envelope;
        // non-null results still obey both their envelope and the consumer's requirement.
        const bool open = mode == TestFieldMode::kRGBA;
        const bool proved = mode == TestFieldMode::kRGB && required == schema::ImageEncoding_RGB8;
        EXPECT_EQ(plan.ok(), proved || (open && policy == MissingEvidencePolicy::kWarn))
            << plan.json();
        if (open)
          EXPECT_NE(
              find_diagnostic(plan,
                              policy == MissingEvidencePolicy::kWarn ? "PORT_CONTRACT_RELAXED"
                                                                     : "PORT_CONTRACT_UNRESOLVED"),
              nullptr)
              << plan.json();
        else if (mode == TestFieldMode::kBoth)
          EXPECT_NE(find_diagnostic(plan, "PHYSICAL_FIELD_VALUE_INVALID"), nullptr) << plan.json();
        else if (!proved)
          EXPECT_NE(find_diagnostic(plan, "PORT_CONTRACT_FIELD_MISMATCH"), nullptr) << plan.json();
      }
    }
  }
}

// REQ: SCHEMA-024
TEST(SchemaFieldDerivation, ProjectorIdentitiesCannotNameDifferentImplementations) {
  // Key setup: two outputs reuse a stable projector identity.
  // Key assertion: replay permits one implementation and rejects a different one.
  for (const bool different : {false, true}) {
    Graph graph{"projected-field-identity"};
    test::add_compile_test_default_clock(graph);
    static_cast<void>(graph.op<ProjectedCamera>("first"));
    static_cast<void>(graph.op<ProjectedCamera>("second", different));
    const auto plan = compile(graph, testing::strict_compile_options());
    EXPECT_EQ(plan.ok(), !different) << plan.json();
    if (different)
      EXPECT_NE(find_diagnostic(plan, "PHYSICAL_FIELD_DERIVATION_INVALID"), nullptr) << plan.json();
  }
}

// REQ: SCHEMA-024
TEST(SchemaFieldDerivation, ResolvedValuesPassThroughExistingFieldPreservation) {
  // Key setup: camera[Parameter-selected RGB8] -> relay[preserve encoding] -> viewer[RGB8].
  // Key assertion: preservation sees the resolved selection before admission.
  Graph graph{"derived-encoding-relay"};
  test::add_compile_test_default_clock(graph);
  auto camera = graph.op<ParameterCamera>("camera");
  camera.set_params(FieldDerivationParams{.mode = TestFieldMode::kRGB});
  auto relay = graph.op<Resize>("relay");
  auto viewer = graph.op<Viewer>("viewer", Encodings{schema::ImageEncoding_RGB8});
  graph.add_flow(camera->output, relay->input);
  graph.add_flow(relay->output, viewer->input);
  const auto plan = compile(graph, testing::strict_compile_options());
  EXPECT_TRUE(plan.ok()) << plan.json();
  EXPECT_EQ(find_diagnostic(plan, "PORT_CONTRACT_RELAXED"), nullptr);
}

// A schema forwarder with independent default fields, explicit maps, and own promises.
class DefaultFieldRelay final : public Operator<> {
 public:
  DefaultFieldRelay(std::string name, bool map_encoding, bool own_color, bool default_first)
      : name_(std::move(name)), map_(map_encoding), own_(own_color), first_(default_first) {}
  void setup(OperatorSpec& spec) override {
    spec.input(input, "input");
    auto& out = spec.output(output, name_);
    if (first_)
      out.preserves_fields(input);
    if (map_)
      out.preserves_field(input,
                          schema::ImageFields::encoding,
                          {{schema::ImageEncoding_RGB8, {schema::ImageEncoding_RGBA8}}});
    if (own_)
      out.produces_field(schema::ImageFields::color_space, {schema::ColorSpace_SRGB});
    if (!first_)
      out.preserves_fields(input);
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }
  Input<schema::ImageT> input;
  Output<schema::ImageT> output;

 private:
  std::string name_;
  bool map_, own_, first_;
};

// REQ: SCHEMA-024
TEST(SchemaFieldDefaults, MapsAndOwnPromisesOverrideDefaultsInEitherOrder) {
  // Key setup: source[RGB8,REC709] -> relay[RGB8->RGBA8, optional SRGB] -> relay -> viewer.
  for (const bool first : {false, true}) {
    for (const bool own_color : {false, true}) {
      Graph graph{"field-default-precedence"};
      test::add_compile_test_default_clock(graph);
      auto camera = graph.op<Camera>("camera", Encodings{schema::ImageEncoding_RGB8});
      graph.configure(camera->output)
          .produces_field(schema::ImageFields::color_space, {schema::ColorSpace_REC709});
      auto relay = graph.op<DefaultFieldRelay>("relay", "first_output", true, own_color, first);
      auto second = graph.op<DefaultFieldRelay>("second", "second_output", false, false, first);
      auto viewer = graph.op<Viewer>("viewer", Encodings{schema::ImageEncoding_RGBA8});
      graph.add_flow(camera->output, relay->input);
      graph.add_flow(relay->output, second->input);
      graph.add_flow(second->output, viewer->input);
      const auto plan = compile(graph, testing::strict_compile_options());
      // Key assertion: explicit encoding maps and own color promises keep priority across relays.
      ASSERT_TRUE(plan.ok()) << plan.json();
      for (const auto* name : {"first_output", "second_output"}) {
        const auto port =
            std::ranges::find(plan.ports(), std::string{name}, &PortPlanRecord::local_name);
        ASSERT_NE(port, plan.ports().end());
        const auto color = std::ranges::find(port->field_constraints,
                                             schema::ImageFields::color_space.field_id,
                                             &SchemaFieldConstraintRecord::field_id);
        ASSERT_NE(color, port->field_constraints.end());
        EXPECT_EQ(
            color->values,
            std::uint64_t{1U} << (own_color ? schema::ColorSpace_SRGB : schema::ColorSpace_REC709));
      }
      const auto authored =
          std::ranges::find(plan.graph().ports(), std::string{"second_output"}, &PortRecord::name);
      ASSERT_NE(authored, plan.graph().ports().end());
      EXPECT_TRUE(authored->setup.preserve_unstated_fields);
      EXPECT_EQ(authored->setup.preserved_tensor_facts, 0U);
      EXPECT_EQ(authored->setup.preserved_fields.size(),
                DescriptorTensorSchemaNativeTraits<schema::ImageT>::Binding::enum_fields.size());
    }
  }
}

// REQ: SCHEMA-024
TEST(SchemaFieldDefaults, MissingEvidenceStaysOpenAndAssertionsRemainChecked) {
  // Key setup: an application asserts RGB8 on a forwarding output whose input is open or wider.
  for (const bool known_family : {false, true}) {
    Graph graph{"field-default-assertion"};
    test::add_compile_test_default_clock(graph);
    auto camera = graph.op<Camera>(
        "camera",
        known_family ? Encodings{schema::ImageEncoding_RGB8, schema::ImageEncoding_BGR8}
                     : Encodings{});
    auto relay = graph.op<DefaultFieldRelay>("relay", "output", false, false, true);
    auto viewer = graph.op<Viewer>("viewer", Encodings{schema::ImageEncoding_RGB8});
    graph.configure(relay->output)
        .produces_field(schema::ImageFields::encoding, {schema::ImageEncoding_RGB8});
    graph.add_flow(camera->output, relay->input);
    graph.add_flow(relay->output, viewer->input);
    const auto plan = compile(graph, testing::strict_compile_options());
    // Key assertion: an assertion can fill missing evidence but cannot narrow forwarded values.
    EXPECT_EQ(plan.ok(), !known_family) << plan.json();
    if (known_family)
      EXPECT_NE(find_diagnostic(plan, "PORT_CONTRACT_PRESERVATION_CONFLICT"), nullptr);
  }
}

// A nullable projector owns non-null cases and otherwise uses its schema input.
std::optional<std::vector<schema::ImageEncoding>> optional_encoding(const TestFieldMode& mode) {
  if (mode == TestFieldMode::kRGB)
    return std::nullopt;
  return std::vector{mode == TestFieldMode::kRGBA ? schema::ImageEncoding_RGBA8
                                                  : schema::ImageEncoding_BGR8};
}
class FallbackFieldRelay final : public Operator<FieldDerivationParams> {
 public:
  explicit FallbackFieldRelay(bool all_fields) : all_(all_fields) {}
  void setup(OperatorSpec& spec) override {
    spec.input(input, "input");
    auto& out = spec.output(output, "forwarded");
    auto projection =
        parameter_projected_field<&optional_encoding>("holoscan.test.optional-field-encoding.v1",
                                                      param_ref<&FieldDerivationParams::mode>(),
                                                      {schema::ImageEncoding_RGBA8});
    if (all_)
      out.produces_field(schema::ImageFields::encoding, projection).preserves_fields(input);
    else
      out.produces_field(schema::ImageFields::encoding, projection.or_preserves(input));
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }
  Input<schema::ImageT> input;
  Output<schema::ImageT> output;

 private:
  bool all_;
};

// REQ: SCHEMA-024
TEST(SchemaFieldDefaults, NullProjectionsPreserveButInvalidResultsNeverFallback) {
  // Key setup: source[RGB8] -> nullable projection[RGBA8 or null] -> viewer[RGB8 or RGBA8].
  for (const bool all : {false, true}) {
    for (const auto mode : {TestFieldMode::kRGB, TestFieldMode::kRGBA, TestFieldMode::kBoth}) {
      for (const auto required : {schema::ImageEncoding_RGB8, schema::ImageEncoding_RGBA8}) {
        Graph graph{"conditional-field-source"};
        test::add_compile_test_default_clock(graph);
        auto camera = graph.op<Camera>("camera", Encodings{schema::ImageEncoding_RGB8});
        auto relay = graph.op<FallbackFieldRelay>("relay", all);
        relay.set_params(FieldDerivationParams{.mode = mode});
        auto viewer = graph.op<Viewer>("viewer", Encodings{required});
        graph.add_flow(camera->output, relay->input);
        graph.add_flow(relay->output, viewer->input);
        const auto plan = compile(graph, testing::strict_compile_options());
        // Key assertion: null inherits RGB8, non-null owns RGBA8, invalid BGR8 rejects outright.
        const bool accepted = mode == TestFieldMode::kRGB ? required == schema::ImageEncoding_RGB8
                              : mode == TestFieldMode::kRGBA
                                  ? required == schema::ImageEncoding_RGBA8
                                  : false;
        EXPECT_EQ(plan.ok(), accepted) << plan.json();
        if (mode == TestFieldMode::kBoth)
          EXPECT_NE(find_diagnostic(plan, "PHYSICAL_FIELD_VALUE_INVALID"), nullptr) << plan.json();
        if (accepted) {
          const auto out = std::ranges::find(
              plan.ports(), std::string{"forwarded"}, &PortPlanRecord::local_name);
          ASSERT_NE(out, plan.ports().end());
          const auto field = std::ranges::find(out->field_constraints,
                                               schema::ImageFields::encoding.field_id,
                                               &SchemaFieldConstraintRecord::field_id);
          ASSERT_NE(field, out->field_constraints.end());
          EXPECT_EQ(field->origin,
                    mode == TestFieldMode::kRGB ? TensorContractValueOrigin::kPropagatedFromInput
                                                : TensorContractValueOrigin::kDerivedFromParameter);
          if (mode == TestFieldMode::kRGBA)
            EXPECT_EQ(field->parameter_fallback_input, "input");
        }
      }
    }
  }
}

// A two-input relay isolates source identity from the resulting values.
class DefaultSourceSelectingRelay final : public Operator<FieldDerivationParams> {
 public:
  DefaultSourceSelectingRelay(bool second, bool conditional)
      : second_(second), conditional_(conditional) {}
  void setup(OperatorSpec& spec) override {
    spec.input(first, "first");
    spec.input(second, "second");
    auto& out = spec.output(output, "output");
    const auto& selected = second_ ? second : first;
    if (conditional_)
      out.produces_field(
          schema::ImageFields::encoding,
          parameter_projected_field<&optional_encoding>("holoscan.test.optional-field-encoding.v1",
                                                        param_ref<&FieldDerivationParams::mode>(),
                                                        {schema::ImageEncoding_RGBA8})
              .or_preserves(selected));
    else
      out.preserves_fields(selected);
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }
  Input<schema::ImageT> first, second;
  Output<schema::ImageT> output;

 private:
  bool second_, conditional_;
};

// REQ: SCHEMA-024
TEST(SchemaFieldDefaults, DefaultAndConditionalSourcesParticipateInGraphIdentity) {
  // Key setup: both inputs promise RGB8, so only the selected source differs.
  for (const bool conditional : {false, true}) {
    const auto selected = [conditional](bool second) {
      Graph graph{"field-default-source-identity"};
      test::add_compile_test_default_clock(graph);
      auto camera = graph.op<Camera>("camera", Encodings{schema::ImageEncoding_RGB8});
      auto relay = graph.op<DefaultSourceSelectingRelay>("relay", second, conditional);
      graph.add_flow(camera->output, relay->first);
      graph.add_flow(camera->output, relay->second);
      return compile(graph, testing::strict_compile_options());
    };
    const auto first = selected(false), second = selected(true);
    ASSERT_TRUE(first.ok()) << first.json();
    ASSERT_TRUE(second.ok()) << second.json();
    // Key assertion: identical resolved values cannot hide a different authored input source.
    EXPECT_NE(first.graph_hash(), second.graph_hash());
  }
}

// REQ: SCHEMA-024
TEST(SchemaFieldDefaults, NullFallbackCannotInventMissingInputEvidence) {
  // Key setup: neither the input nor a null projection states an encoding.
  for (const bool all : {false, true}) {
    Graph graph{"field-fallback-open-input"};
    test::add_compile_test_default_clock(graph);
    auto camera = graph.op<Camera>("camera", Encodings{});
    auto relay = graph.op<FallbackFieldRelay>("relay", all);
    auto viewer = graph.op<Viewer>("viewer", Encodings{schema::ImageEncoding_RGB8});
    graph.add_flow(camera->output, relay->input);
    graph.add_flow(relay->output, viewer->input);
    const auto plan = compile(graph, testing::strict_compile_options());
    // Key assertion: selecting an unstated fallback remains unresolved under Reject.
    EXPECT_FALSE(plan.ok()) << plan.json();
    EXPECT_NE(find_diagnostic(plan, "PORT_CONTRACT_UNRESOLVED"), nullptr) << plan.json();
  }
}

// REQ: SCHEMA-024
TEST(SchemaFieldDefaults, EmptyEnumSchemasStillRequireADeclaredInput) {
  // A schema with no enum fields still carries a default's input identity.
  class Relay final : public Operator<> {
   public:
    explicit Relay(bool undeclared = false) : undeclared_(undeclared) {}
    void setup(OperatorSpec& spec) override {
      spec.input(input, "input");
      spec.output(output, "output").preserves_fields(undeclared_ ? undeclared_input : input);
    }
    expected<void, Error> compute(ExecutionContext&) override { return {}; }
    Input<schema::TensorPacketT> input;
    Output<schema::TensorPacketT> output;

   private:
    Input<schema::TensorPacketT> undeclared_input;
    bool undeclared_;
  };
  // Key setup: a valid empty expansion, then a default naming an undeclared input.
  Graph graph{"empty-enum-field-default"};
  static_cast<void>(graph.op<Relay>("owner"));
  const auto message = thrown_by([&] { static_cast<void>(graph.op<Relay>("undeclared", true)); });
  // Key assertion: an empty expansion cannot bypass the declared-input boundary.
  EXPECT_TRUE(message.starts_with("kInvalidArgument: GRAPH_FIELD_PRESERVATION_INVALID")) << message;
  EXPECT_NE(message.find("output=output"), std::string::npos);
}

// REQ: SCHEMA-024
TEST(SchemaFieldDefaults, OtherSchemaInputsRejectAtSetup) {
  // A deliberately incompatible source verifies the same-schema authoring boundary.
  class OtherSchemaRelay final : public Operator<> {
   public:
    void setup(OperatorSpec& spec) override {
      spec.input(input, "input");
      spec.output(output, "output").preserves_fields(input);
    }
    expected<void, Error> compute(ExecutionContext&) override { return {}; }
    Input<schema::TensorPacketT> input;
    Output<schema::ImageT> output;
  };
  // Key setup and assertion: this is a schema mismatch, not an unresolved connection.
  Graph graph{"field-default-wrong-schema"};
  const auto message = thrown_by([&] { static_cast<void>(graph.op<OtherSchemaRelay>("relay")); });
  EXPECT_TRUE(message.starts_with("kInvalidArgument: GRAPH_FIELD_PRESERVATION_INVALID")) << message;
  EXPECT_NE(message.find("output=output input=input"), std::string::npos);
  EXPECT_NE(message.find("output_schema=holoscan.schema.Image"), std::string::npos);
  EXPECT_NE(message.find("input_schema=holoscan.schema.TensorPacket"), std::string::npos);
  EXPECT_NE(message.find("requires the same schema on both ports"), std::string::npos);
  EXPECT_EQ(message.find("choose one literal"), std::string::npos);
  const auto output = message.find(" output=output");
  ASSERT_NE(output, std::string::npos) << message;
  EXPECT_EQ(message.find(" output=", output + 1U), std::string::npos) << message;
}

// REQ: SCHEMA-024
TEST(SchemaFieldDefaults, ConditionalFallbackRejectsAnotherSchemaAtSetup) {
  // A nullable promise must not import a field from an unrelated descriptor schema.
  class WrongFallback final : public Operator<FieldDerivationParams> {
   public:
    void setup(OperatorSpec& spec) override {
      spec.input(input, "packets");
      spec.output(output, "images")
          .produces_field(schema::ImageFields::encoding,
                          parameter_projected_field<&optional_encoding>(
                              "holoscan.test.optional-field-encoding.v1",
                              param_ref<&FieldDerivationParams::mode>(),
                              {schema::ImageEncoding_RGBA8})
                              .or_preserves(input));
    }
    expected<void, Error> compute(ExecutionContext&) override { return {}; }
    Input<schema::TensorPacketT> input;
    Output<schema::ImageT> output;
  };
  // Key setup and assertion: type identity is checked before selecting a projection case.
  Graph graph{"wrong-fallback-schema"};
  const auto message = thrown_by([&] { static_cast<void>(graph.op<WrongFallback>("relay")); });
  EXPECT_TRUE(message.starts_with("kInvalidArgument: GRAPH_FIELD_PRESERVATION_INVALID")) << message;
  EXPECT_NE(message.find("output=images input=packets"), std::string::npos);
  EXPECT_NE(message.find("output_schema=holoscan.schema.Image"), std::string::npos);
  EXPECT_NE(message.find("input_schema=holoscan.schema.TensorPacket"), std::string::npos);
}

// REQ: SCHEMA-024
TEST(SchemaFieldDefaults, ConflictingInputsNameBothSourcesAndTheSharedInputRule) {
  // Different preservation spellings must all name the same input on one output.
  class ConflictingRelay final : public Operator<> {
   public:
    explicit ConflictingRelay(int form) : form_(form) {}
    void setup(OperatorSpec& spec) override {
      spec.input(first, "first");
      spec.input(second, "second");
      auto& out = spec.output(output, "forwarded");
      if (form_ == 0)
        out.preserves_fields(first).preserves_field(second, schema::ImageFields::encoding);
      else if (form_ == 1)
        out.preserves_field(first, schema::ImageFields::encoding).preserves_fields(second);
      else if (form_ == 2)
        out.preserves(first).preserves_fields(second);
      else
        out.preserves_fields(first).preserves(second);
    }
    expected<void, Error> compute(ExecutionContext&) override { return {}; }
    Input<schema::ImageT> first, second;
    Output<schema::ImageT> output;

   private:
    int form_;
  };
  for (int form = 0; form < 4; ++form) {
    // Key setup and assertion: the rejecting call names both declarations and the output.
    Graph graph{"conflicting-preservation-inputs"};
    const auto message =
        thrown_by([&] { static_cast<void>(graph.op<ConflictingRelay>("relay", form)); });
    EXPECT_NE(message.find(form == 3 ? "GRAPH_TENSOR_PRESERVATION_INVALID"
                                     : "GRAPH_FIELD_PRESERVATION_INVALID"),
              std::string::npos)
        << message;
    EXPECT_NE(message.find("input=first conflicting_input=second"), std::string::npos);
    EXPECT_NE(message.find("all preservation on an output must use one input"), std::string::npos);
    const auto output = message.find(" output=forwarded");
    ASSERT_NE(output, std::string::npos) << message;
    EXPECT_EQ(message.find(" output=", output + 1U), std::string::npos) << message;
    EXPECT_NE(message.find("operator=relay"), std::string::npos);
  }
}

// REQ: SCHEMA-024
TEST(SchemaFieldDerivation, NullProjectionAssertionsCanStateValuesOutsideTheEnvelope) {
  // Key setup: camera[RGB8 or null] -> viewer[BGR8], with a BGR8 application assertion.
  for (const auto mode : {TestFieldMode::kRGB, TestFieldMode::kRGBA}) {
    for (const auto policy : {MissingEvidencePolicy::kWarn, MissingEvidencePolicy::kReject}) {
      Graph graph{"nullable-field-assertion"};
      test::add_compile_test_default_clock(graph);
      auto camera = graph.op<ProjectedCamera>("camera");
      camera.set_params(FieldDerivationParams{.mode = mode});
      graph.configure(camera->output)
          .produces_field(schema::ImageFields::encoding, {schema::ImageEncoding_BGR8});
      auto viewer = graph.op<Viewer>("viewer", Encodings{schema::ImageEncoding_BGR8});
      graph.add_flow(camera->output, viewer->input);
      auto options = testing::strict_compile_options();
      options.missing_field_evidence = policy;
      const auto plan = compile(graph, options);
      // Key assertion: null leaves room for an assertion; non-null RGB8 contradicts it.
      EXPECT_EQ(plan.ok(), mode == TestFieldMode::kRGBA) << plan.json();
      if (mode == TestFieldMode::kRGB)
        EXPECT_NE(find_diagnostic(plan, "PHYSICAL_FIELD_CONTRACT_CONFLICT"), nullptr)
            << plan.json();
      else
        EXPECT_EQ(find_diagnostic(plan, "PORT_CONTRACT_RELAXED"), nullptr) << plan.json();
    }
  }
}

}  // namespace
}  // namespace holoscan
// NOLINTEND(bugprone-unchecked-optional-access)
