/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <stdexcept>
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
#include "core/parameter_schema_test_access.hpp"

namespace holoscan {

enum class TestElementType : std::uint8_t {
  kU8 = 0,
  kF32 = 1,
  kF64 = 2,
};

struct DtypeDerivationParams {
  TestElementType element_type{TestElementType::kF32};
  bool wide{};
  TestElementType runtime_element_type{TestElementType::kF32};
  std::vector<std::uint32_t> shape{3U, 5U};
};

HOLOSCAN_PARAM_SCHEMA(
    DtypeDerivationParams,
    holoscan::detail::ParamSchemaTestAccess::proven(
        holoscan::param_schema("holoscan.test.DtypeDerivationParams", 1)),
    holoscan::field<&DtypeDerivationParams::element_type>("element_type")
        .enum_values({param_enum_value("uint8", TestElementType::kU8),
                      param_enum_value("float32", TestElementType::kF32),
                      param_enum_value("float64", TestElementType::kF64)}),
    holoscan::field<&DtypeDerivationParams::wide>("wide").recompile_required(),
    holoscan::field<&DtypeDerivationParams::runtime_element_type>("runtime_element_type")
        .enum_values({param_enum_value("uint8", TestElementType::kU8),
                      param_enum_value("float32", TestElementType::kF32),
                      param_enum_value("float64", TestElementType::kF64)})
        .runtime_mutable(),
    holoscan::field<&DtypeDerivationParams::shape>("shape").max_elements(2U).recompile_required());

namespace {

constexpr DLDataType kUInt8{kDLUInt, 8U, 1U};
constexpr DLDataType kFloat32{kDLFloat, 32U, 1U};
constexpr DLDataType kFloat64{kDLFloat, 64U, 1U};

const TensorOutputSpec kHostMatrixPool{
    .representation = {.memory_kind = MemoryKind::kHost, .rank = 2U},
    .bounds = TensorBounds{.max_byte_span = 4096U},
    .storage = TensorOutputStorage::kRuntimePool,
};

enum class DtypeSource : std::uint8_t {
  kEnum,
  kBoolean,
  kRuntimeMutable,
  kIncompleteEnum,
};

[[nodiscard]] TensorDtypeExpression element_type_expression(DtypeSource source) {
  switch (source) {
    case DtypeSource::kEnum:
      return parameter_dtype(param_ref<&DtypeDerivationParams::element_type>(),
                             {dtype_case(TestElementType::kU8, kUInt8),
                              dtype_case(TestElementType::kF32, kFloat32),
                              dtype_case(TestElementType::kF64, kFloat64)});
    case DtypeSource::kBoolean:
      return parameter_dtype(param_ref<&DtypeDerivationParams::wide>(),
                             {dtype_case(false, kFloat32), dtype_case(true, kFloat64)});
    case DtypeSource::kRuntimeMutable:
      return parameter_dtype(param_ref<&DtypeDerivationParams::runtime_element_type>(),
                             {dtype_case(TestElementType::kU8, kUInt8),
                              dtype_case(TestElementType::kF32, kFloat32),
                              dtype_case(TestElementType::kF64, kFloat64)});
    case DtypeSource::kIncompleteEnum:
      return parameter_dtype(
          param_ref<&DtypeDerivationParams::element_type>(),
          {dtype_case(TestElementType::kU8, kUInt8), dtype_case(TestElementType::kF32, kFloat32)});
  }
  return {};
}

// Emits host matrices whose element type a Parameter selects.
class ConvertingSource final : public Operator<DtypeDerivationParams> {
 public:
  explicit ConvertingSource(DtypeSource source = DtypeSource::kEnum,
                            TensorOutputSpec spec = kHostMatrixPool)
      : source_(source), spec_(spec) {}

  void setup(OperatorSpec& spec) override {
    spec.output(output, "output")
        .produces_tensor(spec_, TensorOutputDerivations{.dtype = element_type_expression(source_)});
  }

  expected<void, Error> compute(ExecutionContext&) override { return {}; }

  Output<Tensor> output;

 private:
  DtypeSource source_;
  TensorOutputSpec spec_;
};

// Derives dtype and pool capacity on the same output without a literal dtype or byte bound.
// Representative test: ResolvesDtypeBeforeContiguousShapeCapacity.
class ShapeAndDtypeSource final : public Operator<DtypeDerivationParams> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.output(output, "output")
        .produces_tensor(
            TensorOutputSpec{
                .representation = {.memory_kind = MemoryKind::kHost, .rank = 2U},
                .storage = TensorOutputStorage::kRuntimePool,
            },
            TensorOutputDerivations{
                .max_byte_span =
                    parameter_contiguous_byte_span(param_ref<&DtypeDerivationParams::shape>()),
                .dtype = element_type_expression(DtypeSource::kEnum),
            });
  }

  expected<void, Error> compute(ExecutionContext&) override { return {}; }

  Output<Tensor> output;
};

// Compile-only pool that changes shape while preserving dtype; used by the capacity-chain tests.
class ShapeAndPreservedDtypeRelay final : public Operator<DtypeDerivationParams> {
 public:
  explicit ShapeAndPreservedDtypeRelay(bool implicit = false, bool from_input = false)
      : implicit_(implicit), from_input_(from_input) {}
  void setup(OperatorSpec& spec) override {
    spec.input(input, "input")
        .expects_tensor(TensorInputSpec{.representation = {.memory_kind = MemoryKind::kHost}});
    auto& output_spec =
        spec.output(output, "output")
            .produces_tensor(
                TensorOutputSpec{.representation = {.memory_kind = MemoryKind::kHost, .rank = 2U},
                                 .storage = TensorOutputStorage::kRuntimePool},
                from_input_
                    ? input_max_byte_span(input)
                    : parameter_contiguous_byte_span(param_ref<&DtypeDerivationParams::shape>()));
    if (implicit_) {
      output_spec.preserves(input);
    } else {
      output_spec.preserves(input, TensorFact::kDtype);
    }
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }
  Input<Tensor> input;
  Output<Tensor> output;

 private:
  bool implicit_;
  bool from_input_;
};

// Compile-only forwarding link used to carry derived bounds and exercise a pure preservation cycle.
class BoundsForwarder final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.input(input, "input")
        .expects_tensor(TensorInputSpec{.representation = {.memory_kind = MemoryKind::kHost}});
    spec.output(output, "forwarded").preserves(input);
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }
  Input<Tensor> input;
  Output<Tensor> output;
};

// Derives its element type, and can be told to fail when compilation replays its setup.
class ReplayFailingSource final : public Operator<DtypeDerivationParams> {
 public:
  static inline bool fail_setup = false;

  void setup(OperatorSpec& spec) override {
    if (fail_setup) {
      throw std::runtime_error("setup failed during replay");
    }
    spec.output(output, "output")
        .produces_tensor(
            kHostMatrixPool,
            TensorOutputDerivations{.dtype = element_type_expression(DtypeSource::kEnum)});
  }

  expected<void, Error> compute(ExecutionContext&) override { return {}; }

  Output<Tensor> output;
};

class LiteralSource final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    TensorOutputSpec literal = kHostMatrixPool;
    literal.representation.dtype = kFloat32;
    spec.output(output, "output").produces_tensor(literal);
  }

  expected<void, Error> compute(ExecutionContext&) override { return {}; }

  Output<Tensor> output;
};

class MatrixSink final : public Operator<> {
 public:
  explicit MatrixSink(DLDataType dtype, std::optional<std::uint64_t> max_byte_span = std::nullopt)
      : dtype_(dtype), max_byte_span_(max_byte_span) {}

  void setup(OperatorSpec& spec) override {
    TensorInputSpec required{
        .representation = {.memory_kind = MemoryKind::kHost, .dtype = dtype_, .rank = 2U}};
    if (max_byte_span_) {
      required.bounds = TensorBounds{.max_byte_span = max_byte_span_};
    }
    spec.input(input, "input").expects_tensor(required);
  }

  expected<void, Error> compute(ExecutionContext&) override { return {}; }

  Input<Tensor> input;

 private:
  DLDataType dtype_;
  std::optional<std::uint64_t> max_byte_span_;
};

[[nodiscard]] ExecutionPlan compile_chain(DtypeDerivationParams params, DLDataType required,
                                          DtypeSource source = DtypeSource::kEnum,
                                          TensorOutputSpec spec = kHostMatrixPool) {
  Graph graph{"derived-dtype-chain"};
  test::add_compile_test_default_clock(graph);
  auto producer = graph.op<ConvertingSource>("source", source, spec);
  producer.set_params(params);
  auto sink = graph.op<MatrixSink>("sink", required);
  graph.add_flow(producer->output, sink->input);
  return compile(graph, test::strict_port_contract_options());
}

void expect_setup_rejected(std::string_view token, DtypeSource source, TensorOutputSpec spec) {
  Graph graph{"derived-dtype-authoring"};
  test::add_compile_test_default_clock(graph);
  try {
    static_cast<void>(graph.op<ConvertingSource>("source", source, spec));
    ADD_FAILURE() << "expected " << token;
  } catch (const RuntimeError& error) {
    EXPECT_NE(std::string_view{error.what()}.find(token), std::string_view::npos) << error.what();
  }
}

// The consumer requires float32. A source that states no element type could not prove it; the
// Parameter-derived element type proves it once compilation reads the Parameter.
// REQ: COMPILE-115
TEST(TensorDtypeDerivationCompile, ResolvesAnEnumMappingAndProvesTheConsumer) {
  const ExecutionPlan plan =
      compile_chain(DtypeDerivationParams{.element_type = TestElementType::kF32}, kFloat32);

  ASSERT_TRUE(plan.ok()) << plan.json();
  EXPECT_FALSE(test::has_diagnostic(plan, "PORT_CONTRACT_UNRESOLVED"));
  ASSERT_EQ(plan.tensor_dtype_derivations().size(), 1U);
  const TensorDtypeDerivationPlanRecord* record =
      plan.find_tensor_dtype_derivation("source", "output");
  ASSERT_NE(record, nullptr);
  EXPECT_EQ(record, &plan.tensor_dtype_derivations().front());
  EXPECT_EQ(record->resolved_dtype.code, kFloat32.code);
  EXPECT_EQ(record->resolved_dtype.bits, kFloat32.bits);
  EXPECT_EQ(record->form, TensorFactExpressionForm::kMapped);
  EXPECT_EQ(record->mapping.size(), 3U);
  EXPECT_EQ(record->parameter_path, "element_type");
  EXPECT_EQ(record->origin, TensorContractValueOrigin::kCompilerDerivedDtype);
  EXPECT_EQ(record->update_disposition, TensorFactDerivationUpdateDisposition::kFrozenCompileTime);
  EXPECT_NE(plan.json().find("\"tensor_dtype_derivations\""), std::string::npos);
  EXPECT_NE(plan.json().find("compiler_derived_dtype"), std::string::npos);
  EXPECT_TRUE(plan.tensor_memory_kind_derivations().empty());
}

// REQ: COMPILE-067
// REQ: COMPILE-115
TEST(TensorDtypeDerivationCompile, ResolvesDtypeBeforeContiguousShapeCapacity) {
  for (const auto& [element_type, dtype] : {std::pair{TestElementType::kU8, kUInt8},
                                            std::pair{TestElementType::kF32, kFloat32},
                                            std::pair{TestElementType::kF64, kFloat64}}) {
    // Graph topology (host rank-2 Tensors):
    //   source.output --[Parameter-derived dtype and capacity]--> sink.input
    Graph graph{"shape-and-dtype-derivation"};
    test::add_compile_test_default_clock(graph);
    auto source = graph.op<ShapeAndDtypeSource>("source");
    // Key setup: neither dtype nor byte capacity is literal; vary both generation-zero values.
    DtypeDerivationParams params;
    params.element_type = element_type;
    params.shape = {7U, 2U};
    source.set_params(params);
    const auto sink = graph.op<MatrixSink>("sink", dtype);
    graph.add_flow(source->output, sink->input);
    const auto plan = compile(graph, test::strict_port_contract_options());

    // Key assertions: consumer proof and allocation use the same resolved dtype and shape.
    ASSERT_TRUE(plan.ok()) << plan.json();
    ASSERT_EQ(plan.tensor_dtype_derivations().size(), 1U);
    EXPECT_EQ(plan.tensor_dtype_derivations().front().resolved_dtype.bits, dtype.bits);
    ASSERT_EQ(plan.tensor_byte_span_derivations().size(), 1U);
    const auto expected_bytes = 7U * 2U * (dtype.bits / 8U);
    EXPECT_EQ(plan.tensor_byte_span_derivations().front().resolved_max_byte_span, expected_bytes);
    ASSERT_EQ(plan.tensor_allocations().size(), 1U);
    EXPECT_EQ(plan.tensor_allocations().front().bounds.max_byte_span, expected_bytes);
    EXPECT_TRUE(plan.tensor_allocations().front().axes.empty());
  }
}

// REQ: COMPILE-067
// REQ: COMPILE-116
// REQ: COMPILE-115
TEST(TensorDtypeDerivationCompile, PreservedDtypeFeedsShapeCapacityAcrossRelays) {
  for (const bool implicit : {false, true}) {
    for (const bool derived_source : {false, true}) {
      for (const bool two_relays : {false, true}) {
        for (const auto policy : {MissingEvidencePolicy::kWarn, MissingEvidencePolicy::kReject}) {
          // Graph topology (host float32 matrices):
          //   source[literal or Parameter dtype] -> first[shape 2x3] -> (second[shape 2x3]) -> sink
          Graph graph{"preserved-dtype-shape-chain"};
          test::add_compile_test_default_clock(graph);
          auto first = graph.op<ShapeAndPreservedDtypeRelay>("first", implicit);
          DtypeDerivationParams params;
          params.shape = {2U, 3U};
          first.set_params(params);
          if (derived_source) {
            const auto source = graph.op<ConvertingSource>("source");
            graph.add_flow(source->output, first->input);
          } else {
            const auto source = graph.op<LiteralSource>("source");
            graph.add_flow(source->output, first->input);
          }
          const auto sink = graph.op<MatrixSink>("sink", kFloat32, 24U);
          if (two_relays) {
            auto second = graph.op<ShapeAndPreservedDtypeRelay>("second", implicit);
            second.set_params(params);
            graph.add_flow(first->output, second->input);
            graph.add_flow(second->output, sink->input);
          } else {
            graph.add_flow(first->output, sink->input);
          }
          CompileOptions options;
          options.missing_tensor_evidence = policy;
          // Key setup: each pool owns its shape/byte expression and inherits only unstated facts.
          const auto plan = compile(graph, options);
          ASSERT_TRUE(plan.ok()) << plan.json();
          ASSERT_EQ(plan.tensor_byte_span_derivations().size(), two_relays ? 2U : 1U);
          for (const auto& record : plan.tensor_byte_span_derivations()) {
            // Key assertions: upstream float32 supplies the 4-byte element size at every hop.
            EXPECT_EQ(record.resolved_max_byte_span, 24U);
            const auto allocation = std::ranges::find(
                plan.tensor_allocations(), record.output, &TensorAllocationPlanRecord::output);
            ASSERT_NE(allocation, plan.tensor_allocations().end());
            EXPECT_EQ(allocation->bounds.max_byte_span, 24U);
          }
          EXPECT_FALSE(test::has_diagnostic(plan, "PORT_CONTRACT_RELAXED"));
        }
      }
    }
  }
}

// REQ: COMPILE-067
// REQ: COMPILE-116
TEST(TensorDtypeDerivationCompile, PreservedDerivedBoundsFeedAnotherCapacityExpression) {
  for (const bool assert_bound : {false, true}) {
    for (const std::uint64_t required : {23U, 24U}) {
      // Graph topology (host float32 matrices):
      //   source[derived 24 bytes] -> first -> second[preserved bounds] -> pool[input bytes] ->
      //   sink
      Graph graph{"derived-bounds-through-forwarders"};
      test::add_compile_test_default_clock(graph);
      auto source = graph.op<ShapeAndDtypeSource>("source");
      DtypeDerivationParams params;
      params.shape = {2U, 3U};
      source.set_params(params);
      const auto first = graph.op<BoundsForwarder>("first");
      const auto second = graph.op<BoundsForwarder>("second");
      const auto pool = graph.op<ShapeAndPreservedDtypeRelay>("pool", false, true);
      const auto sink = graph.op<MatrixSink>("sink", kFloat32, required);
      graph.add_flow(source->output, first->input);
      graph.add_flow(first->output, second->input);
      graph.add_flow(second->output, pool->input);
      graph.add_flow(pool->output, sink->input);
      if (assert_bound) {
        // Key setup: retain an assertion that conflicts only once the upstream capacity resolves.
        graph.configure(second->output)
            .produces_tensor(TensorOutputSpec{.bounds = TensorBounds{.max_byte_span = 16U}});
      }
      const auto plan = compile(graph, test::strict_port_contract_options());
      EXPECT_EQ(plan.ok(), !assert_bound && required == 24U) << plan.json();
      if (assert_bound) {
        EXPECT_TRUE(test::has_diagnostic(plan, "PORT_CONTRACT_PRESERVATION_CONFLICT"));
      } else {
        // Key assertions: a preserved derived bound remains usable by another expression and proof.
        const auto* record = plan.find_tensor_byte_span_derivation("pool", "output");
        ASSERT_NE(record, nullptr);
        EXPECT_EQ(record->resolved_max_byte_span, 24U);
        EXPECT_EQ(record->update_disposition,
                  TensorByteSpanDerivationUpdateDisposition::kRecompileRequired);
        for (const auto& port : plan.ports()) {
          if (port.direction == PortDirection::kOutput && port.local_name == "forwarded") {
            ASSERT_TRUE(port.tensor_contract);
            EXPECT_EQ(port.tensor_contract->max_byte_span, 24U);
          }
        }
      }
    }
  }
}

// REQ: COMPILE-067
TEST(TensorDtypeDerivationCompile, PreservedBoundsCyclesFailClosed) {
  // Graph topology: first <-> second -> pool[input bytes]. There is no finite origin.
  Graph graph{"preserved-bounds-cycle"};
  test::add_compile_test_default_clock(graph);
  const auto first = graph.op<BoundsForwarder>("first");
  const auto second = graph.op<BoundsForwarder>("second");
  const auto pool = graph.op<ShapeAndPreservedDtypeRelay>("pool", false, true);
  graph.add_flow(first->output, second->input);
  graph.add_flow(second->output, pool->input);
  // Key assertion: reject the cycle at composition, before deriving any capacity from it.
  try {
    graph.add_flow(second->output, first->input);
    ADD_FAILURE() << "expected GRAPH_DIRECT_CYCLE";
  } catch (const RuntimeError& error) {
    EXPECT_NE(std::string_view{error.what()}.find("GRAPH_DIRECT_CYCLE"), std::string_view::npos)
        << error.what();
  }
}

// REQ: COMPILE-115
TEST(TensorDtypeDerivationCompile, RejectsAParameterValueTheConsumerDoesNotAdmit) {
  const ExecutionPlan plan =
      compile_chain(DtypeDerivationParams{.element_type = TestElementType::kU8}, kFloat32);

  ASSERT_FALSE(plan.ok());
  EXPECT_TRUE(test::has_diagnostic(plan, "PHYSICAL_TENSOR_LAYOUT_MISMATCH")) << plan.json();
}

// An element type is a logical fact, so an output that passes through storage it does not own,
// such as a converter writing into a caller's buffer, may derive it too.
// REQ: COMPILE-115
TEST(TensorDtypeDerivationCompile, APassThroughOutputDerivesItsElementType) {
  const TensorOutputSpec pass_through{
      .representation = {.memory_kind = MemoryKind::kHost, .rank = 2U},
  };

  const ExecutionPlan plan =
      compile_chain(DtypeDerivationParams{.element_type = TestElementType::kF64},
                    kFloat64,
                    DtypeSource::kEnum,
                    pass_through);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const TensorDtypeDerivationPlanRecord* record =
      plan.find_tensor_dtype_derivation("source", "output");
  ASSERT_NE(record, nullptr);
  EXPECT_EQ(record->resolved_dtype.bits, kFloat64.bits);
  EXPECT_TRUE(plan.tensor_allocations().empty());

  const ExecutionPlan rejected =
      compile_chain(DtypeDerivationParams{.element_type = TestElementType::kU8},
                    kFloat64,
                    DtypeSource::kEnum,
                    pass_through);
  ASSERT_FALSE(rejected.ok());
  EXPECT_TRUE(test::has_diagnostic(rejected, "PHYSICAL_TENSOR_LAYOUT_MISMATCH")) << rejected.json();
}

// REQ: COMPILE-115
TEST(TensorDtypeDerivationCompile, ResolvesABooleanMapping) {
  const ExecutionPlan plan =
      compile_chain(DtypeDerivationParams{.wide = true}, kFloat64, DtypeSource::kBoolean);

  ASSERT_TRUE(plan.ok()) << plan.json();
  const TensorDtypeDerivationPlanRecord* record =
      plan.find_tensor_dtype_derivation("source", "output");
  ASSERT_NE(record, nullptr);
  EXPECT_EQ(record->resolved_dtype.bits, 64U);
  EXPECT_EQ(record->mapping.size(), 2U);
  EXPECT_EQ(record->update_disposition, TensorFactDerivationUpdateDisposition::kRecompileRequired);
}

// A runtime-mutable Parameter could change the element type after the plan froze it.
// REQ: COMPILE-115
TEST(TensorDtypeDerivationCompile, RejectsARuntimeMutableParameter) {
  const ExecutionPlan plan =
      compile_chain(DtypeDerivationParams{}, kFloat32, DtypeSource::kRuntimeMutable);

  ASSERT_FALSE(plan.ok());
  EXPECT_TRUE(test::has_diagnostic(plan, "PHYSICAL_TENSOR_DTYPE_PARAMETER_MUTABILITY_INVALID"))
      << plan.json();
  EXPECT_TRUE(plan.tensor_dtype_derivations().empty());
}

// REQ: COMPILE-115
TEST(TensorDtypeDerivationCompile, LiteralPlansCarryNoDerivationSection) {
  Graph graph{"literal-dtype-chain"};
  test::add_compile_test_default_clock(graph);
  auto producer = graph.op<LiteralSource>("source");
  auto sink = graph.op<MatrixSink>("sink", kFloat32);
  graph.add_flow(producer->output, sink->input);
  const ExecutionPlan plan = compile(graph, test::strict_port_contract_options());

  ASSERT_TRUE(plan.ok()) << plan.json();
  EXPECT_TRUE(plan.tensor_dtype_derivations().empty());
  EXPECT_EQ(plan.json().find("tensor_dtype_derivations"), std::string::npos);
}

// REQ: COMPILE-115
TEST(TensorDtypeDerivationCompile, RejectsInvalidAuthoring) {
  TensorOutputSpec stated = kHostMatrixPool;
  stated.representation.dtype = kFloat32;
  expect_setup_rejected("GRAPH_TENSOR_DTYPE_SOURCE_CONFLICT", DtypeSource::kEnum, stated);

  expect_setup_rejected(
      "GRAPH_TENSOR_DTYPE_MAPPING_INVALID", DtypeSource::kIncompleteEnum, kHostMatrixPool);
}

// REQ: COMPILE-115
TEST(TensorDtypeDerivationCompile, ExpressionsRejectInvalidAndDuplicateCases) {
  const TensorDtypeExpression invalid = parameter_dtype(
      param_ref<&DtypeDerivationParams::wide>(),
      {dtype_case(false, kFloat32), dtype_case(true, DLDataType{kDLFloat, 0U, 1U})});
  EXPECT_EQ(invalid.invalid_reason(), TensorFactExpressionInvalidReason::kMappingTargetInvalid);

  const TensorDtypeExpression duplicate =
      parameter_dtype(param_ref<&DtypeDerivationParams::wide>(),
                      {dtype_case(false, kFloat32), dtype_case(false, kFloat64)});
  EXPECT_EQ(duplicate.invalid_reason(), TensorFactExpressionInvalidReason::kMappingDuplicate);

  EXPECT_EQ(TensorDtypeExpression{}.invalid_reason(), TensorFactExpressionInvalidReason::kEmpty);
}

// An application override cannot also state a fact the operator derives from a Parameter.
// REQ: COMPILE-115
TEST(TensorDtypeDerivationCompile, AnOverrideCannotStateADerivedElementType) {
  Graph graph{"derived-dtype-override"};
  test::add_compile_test_default_clock(graph);
  auto producer = graph.op<ConvertingSource>("source");

  EXPECT_THROW(graph.configure(producer->output)
                   .produces_tensor(TensorOutputSpec{.representation = {.dtype = kFloat32}}),
               RuntimeError);
}

// Replay serves every derived fact, so a failure names the fact this Operator derives rather than
// one it does not.
// REQ: COMPILE-115
TEST(TensorDtypeDerivationCompile, AReplayFailureNamesTheDerivedElementType) {
  Graph graph{"derived-dtype-replay"};
  test::add_compile_test_default_clock(graph);
  static_cast<void>(graph.op<ReplayFailingSource>("source"));

  ReplayFailingSource::fail_setup = true;
  const ExecutionPlan plan = compile(graph, test::strict_port_contract_options());
  ReplayFailingSource::fail_setup = false;

  ASSERT_FALSE(plan.ok());
  EXPECT_TRUE(test::has_diagnostic(plan, "PHYSICAL_TENSOR_DTYPE_DERIVATION_INVALID"))
      << plan.json();
  EXPECT_FALSE(test::has_diagnostic(plan, "PHYSICAL_TENSOR_MEMORY_KIND_DERIVATION_INVALID"))
      << plan.json();
}

// REQ: COMPILE-115
TEST(TensorDtypeDerivationCompile, APassThroughOutputMayDeclareOnlyADerivedDtype) {
  Graph graph{"dtype-only"};
  test::add_compile_test_default_clock(graph);
  const auto source = graph.op<ConvertingSource>("source", DtypeSource::kEnum, TensorOutputSpec{});
  const auto plan = compile(graph, test::strict_port_contract_options());
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto* record = plan.find_tensor_dtype_derivation("source", "output");
  ASSERT_NE(record, nullptr);
  EXPECT_EQ(record->resolved_dtype.bits, kFloat32.bits);
  EXPECT_TRUE(plan.tensor_allocations().empty());
}

// REQ: COMPILE-115
TEST(TensorDtypeDerivationCompile, PassThroughRefinementRetainsDerivedDtypeAndOrigin) {
  for (const bool alternatives : {false, true}) {
    Graph graph{"derived-dtype-refinement"};
    test::add_compile_test_default_clock(graph);
    auto source = graph.op<ConvertingSource>(
        "source",
        DtypeSource::kEnum,
        TensorOutputSpec{.representation = {.memory_kind = MemoryKind::kHost, .rank = 2U}});
    constexpr std::array forms{TensorAlternative{.ranks = {2U}}};
    graph.configure(source->output)
        .produces_tensor(
            alternatives ? TensorOutputSpec{.alternatives = forms}
                         : TensorOutputSpec{.representation = {.memory_kind = MemoryKind::kHost}});
    auto sink = graph.op<MatrixSink>("sink", kFloat32);
    graph.add_flow(source->output, sink->input);
    const auto plan = compile(graph, test::strict_port_contract_options());
    ASSERT_TRUE(plan.ok()) << plan.json();
    const auto output = std::ranges::find_if(plan.ports(), [](const auto& port) {
      return port.direction == PortDirection::kOutput && port.local_name == "output";
    });
    ASSERT_NE(output, plan.ports().end());
    ASSERT_TRUE(output->tensor_contract);
    ASSERT_TRUE(output->tensor_contract->representation.dtype);
    EXPECT_EQ(output->tensor_contract->representation.dtype->bits, 32U);
    EXPECT_EQ(output->tensor_contract->representation.dtype->code, kDLFloat);
    EXPECT_EQ(output->tensor_contract->origins.dtype,
              TensorContractValueOrigin::kCompilerDerivedDtype);
  }
}

// REQ: COMPILE-114
// REQ: COMPILE-115
TEST(TensorDtypeDerivationCompile, RejectsARefinementThatEliminatesEveryAlternative) {
  Graph graph{"derived-dtype-disjoint-refinement"};
  auto source = graph.op<ConvertingSource>(
      "source",
      DtypeSource::kEnum,
      TensorOutputSpec{.representation = {.memory_kind = MemoryKind::kHost, .rank = 2U}});
  constexpr std::array forms{
      TensorAlternative{.representation = {.memory_kind = MemoryKind::kPinnedHost, .rank = 2U}},
      TensorAlternative{.representation = {.memory_kind = MemoryKind::kCudaDevice, .rank = 2U}},
  };
  try {
    graph.configure(source->output).produces_tensor(TensorOutputSpec{.alternatives = forms});
    FAIL() << "expected GRAPH_TENSOR_DERIVED_ALLOCATION_OVERRIDE_INVALID";
  } catch (const RuntimeError& error) {
    EXPECT_NE(
        std::string_view{error.what()}.find("GRAPH_TENSOR_DERIVED_ALLOCATION_OVERRIDE_INVALID"),
        std::string_view::npos)
        << error.what();
  }
}

// REQ: COMPILE-115
TEST(TensorDtypeDerivationCompile, RejectsAlternativeDtypeSourcesOnDerivedOutputs) {
  Graph graph{"derived-dtype-alternative-source-conflict"};
  auto source = graph.op<ConvertingSource>(
      "source",
      DtypeSource::kEnum,
      TensorOutputSpec{.representation = {.memory_kind = MemoryKind::kHost, .rank = 2U}});
  constexpr std::array forms{
      TensorAlternative{
          .representation = {.memory_kind = MemoryKind::kHost, .dtype = kUInt8, .rank = 2U}},
      TensorAlternative{
          .representation = {.memory_kind = MemoryKind::kHost, .dtype = kFloat64, .rank = 2U}},
  };
  try {
    graph.configure(source->output).produces_tensor(TensorOutputSpec{.alternatives = forms});
    FAIL() << "expected GRAPH_TENSOR_DTYPE_SOURCE_CONFLICT";
  } catch (const RuntimeError& error) {
    EXPECT_NE(std::string_view{error.what()}.find("GRAPH_TENSOR_DTYPE_SOURCE_CONFLICT"),
              std::string_view::npos)
        << error.what();
  }
}

}  // namespace
}  // namespace holoscan
