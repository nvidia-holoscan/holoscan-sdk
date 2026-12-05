/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <memory>
#include <string>

#include <gtest/gtest.h>

#include <core/operator_parameter_binding.hpp>
#include <core/operator_test_binding.hpp>

#if defined(HOLOSCAN_PARAMETER_DSO_PARAMS_TESTS)
#include <array>
#include <ranges>
#include <utility>

#include <holoscan/authoring/register_operator.hpp>
#include <holoscan/core/compile.hpp>
#include <holoscan/params/config.hpp>

#include <compiler/execution_plan_state.hpp>
#include <core/parameter_input_internal.hpp>
#endif

#include "parameter_dso_test_types.hpp"

namespace holoscan::test {
namespace {

// Image producer whose host-side encoding promise an application assertion may narrow.
class SchemaFieldSource final : public Operator<> {
 public:
  Output<schema::ImageT> output{"output"};
  void setup(OperatorSpec& spec) override {
    spec.output(output).produces_field(schema::ImageFields::encoding,
                                       {schema::ImageEncoding_RGBA8, schema::ImageEncoding_RGBA16});
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }
};

// Image consumer that reads only RGBA16, so the broad source promise does not cover it.
class SchemaFieldSink final : public Operator<> {
 public:
  Input<schema::ImageT> input{"input"};
  void setup(OperatorSpec& spec) override {
    spec.input(input).expects_field(schema::ImageFields::encoding, {schema::ImageEncoding_RGBA16});
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }
};

// REQ: COMPILE-119
// An application assertion authored in a hidden-visibility DSO narrows an encoding promised by a
// host-defined operator, even though the DSO holds a distinct local token for schema::ImageT.
TEST(SchemaFieldDSO, NarrowsEncodingAcrossDistinctTypeTokens) {
  // Key setup: The plugin narrows the host operator's output with its own ImageT token.
  //
  //   source(Image, RGBA8|RGBA16) -> sink(Image, RGBA16)
  ASSERT_NE(dso_image_type_token(), &detail::kOperatorSpecLocalTypeToken<schema::ImageT>);
  Graph graph{"schema-field-dso"};
  auto source = graph.op<SchemaFieldSource>("source");
  auto sink = graph.op<SchemaFieldSink>("sink");
  EXPECT_ANY_THROW(graph.add_flow(source->output, sink->input));

  // Key assertion: The cross-DSO assertion narrows the promise to RGBA16 and the edge connects.
  EXPECT_NO_THROW(dso_assert_image_encoding(graph, source->output, schema::ImageEncoding_RGBA16));
  EXPECT_NO_THROW(graph.add_flow(source->output, sink->input));
}

// REQ: COMPILE-119
// Accepting a distinct DSO token does not relax schema identity, value naming, or narrowing.
TEST(SchemaFieldDSO, RejectsWrongSchemaInvalidValuesAndWidening) {
  // Key setup: The plugin asserts encodings on an unconnected host operator output.
  //
  //   source(Image, RGBA8|RGBA16)
  Graph graph{"schema-field-dso-negative"};
  auto source = graph.op<SchemaFieldSource>("source");

  // Key assertion: A wrong-schema selector, an unnamed value, and a widening value are rejected,
  // while a valid narrowing still succeeds afterward.
  EXPECT_ANY_THROW(
      dso_assert_image_encoding(graph, source->output, schema::ImageEncoding_RGBA16, true));
  EXPECT_ANY_THROW(
      dso_assert_image_encoding(graph, source->output, static_cast<schema::ImageEncoding>(255)));
  EXPECT_ANY_THROW(dso_assert_image_encoding(graph, source->output, schema::ImageEncoding_RGB8));
  EXPECT_NO_THROW(dso_assert_image_encoding(graph, source->output, schema::ImageEncoding_RGBA16));
}

// Custom deleter so the DSO-allocated operator is freed via its own module's destructor,
// not the host module's delete — critical for correct cross-DSO memory ownership.
struct DSOOperatorDeleter {
  void operator()(DSOParameterOperator* op) const noexcept { destroy_dso_parameter_operator(op); }
};

#if defined(HOLOSCAN_PARAMETER_DSO_PARAMS_TESTS)
struct DSOGraphDeleter {
  void operator()(DSOParameterGraph* graph) const noexcept { destroy_dso_parameter_graph(graph); }
};

class WrongDSOParameterOperator final : public Operator<DSOParams> {
 public:
  [[nodiscard]] expected<void, Error> compute(ExecutionContext&) override { return {}; }
};

// The inherited accessor takes type_identity<DSOLifecycleBase>, not this concrete type.
class InheritedDSOLifecycleOperator final : public DSOLifecycleBase {
 public:
  void setup(OperatorSpec& spec) override {
    spec.lifecycle().stage(LifecycleStage::kConfigure,
                           &InheritedDSOLifecycleOperator::exact_callback);
  }
  LifecycleStatus exact_callback(LifecycleContext&) noexcept { return LifecycleStatus::kOk; }
};

// Authors the same exported projector from the host module.
// ProjectorIdentityAcceptsOneExportedFunctionAcrossModules pairs it with DSOProjectedOperator.
class HostProjectedOperator final : public Operator<DSOProjectorParams> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.output(output, "output")
        .produces_tensor(
            TensorOutputSpec{
                .representation = {.memory_kind = MemoryKind::kHost, .rank = 1U},
                .storage = TensorOutputStorage::kRuntimePool,
            },
            parameter_projected_byte_span<&dso_shared_byte_span_projector>(
                "holoscan.test.shared-dso-projector.v1", param_ref<&DSOProjectorParams::bytes>()));
  }

  [[nodiscard]] expected<void, Error> compute(ExecutionContext&) override { return {}; }

  Output<Tensor> output;
};

[[nodiscard]] expected<std::uint64_t, Error> alternate_dso_byte_span_projector(
    const DSOProjectorParams& params) noexcept {
  return static_cast<std::uint64_t>(params.bytes) + 1U;
}

[[nodiscard]] expected<std::uint64_t, Error> other_type_byte_span_projector(
    const DSOOpaqueParams& params) noexcept {
  return static_cast<std::uint64_t>(params.threshold);
}

// Deliberately reuses the DSO projector's semantic ID with a different function.
// ProjectorIdentityRejectsDifferentFunctionsAcrossModules verifies collision rejection.
class AlternateHostProjectedOperator final : public Operator<DSOProjectorParams> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.output(output, "output")
        .produces_tensor(
            TensorOutputSpec{
                .representation = {.memory_kind = MemoryKind::kHost, .rank = 1U},
                .storage = TensorOutputStorage::kRuntimePool,
            },
            parameter_projected_byte_span<&alternate_dso_byte_span_projector>(
                "holoscan.test.shared-dso-projector.v1", param_ref<&DSOProjectorParams::bytes>()));
  }

  [[nodiscard]] expected<void, Error> compute(ExecutionContext&) override { return {}; }

  Output<Tensor> output;
};

template <typename Function>
void expect_dso_authoring_error(Function&& function, ErrorCode code, std::string_view token) {
  try {
    std::forward<Function>(function)();
    FAIL() << "expected " << token;
  } catch (const RuntimeError& error) {
    EXPECT_EQ(error.code(), code);
    EXPECT_EQ(make_error(error).message, token);
  }
}

[[nodiscard]] config::Document config_document(std::uint32_t value) {
  auto configured = config::ConfigValue::try_unsigned_integer(value);
  EXPECT_TRUE(configured.has_value());
  const std::array fields{config::ConfigObjectEntry{
      "value", configured ? std::move(*configured) : config::ConfigValue::null()}};
  auto object = config::ConfigValue::try_object(fields);
  EXPECT_TRUE(object.has_value());
  const std::array root{config::ConfigObjectEntry{
      "managed", object ? std::move(*object) : config::ConfigValue::null()}};
  auto value_root = config::ConfigValue::try_object(root);
  EXPECT_TRUE(value_root.has_value());
  auto document = config::Document::try_from_value(value_root ? std::move(*value_root)
                                                              : config::ConfigValue::null());
  EXPECT_TRUE(document.has_value());
  return document ? std::move(*document)
                  : config::Document::try_from_value(config::ConfigValue::null()).value();
}

[[nodiscard]] const DSOParams* compiled_params(const ExecutionPlan& plan) {
  const auto* state = detail::ExecutionPlanAccess::state(plan);
  if (state == nullptr) {
    return nullptr;
  }
  const auto vertex = std::ranges::find(state->graph.vertices(), "op", &VertexRecord::name);
  if (vertex == state->graph.vertices().end()) {
    return nullptr;
  }
  const auto factory = std::ranges::find(state->executable_factories.operators,
                                         vertex->id,
                                         &detail::ExecutableOperatorFactoryRecord::vertex);
  return factory == state->executable_factories.operators.end() || !factory->factory
             ? nullptr
             : static_cast<const DSOParams*>(factory->factory->initial_parameter_value());
}
#endif

// REQ: PARAM-013
// When an operator is defined in a DSO, OperatorParameterBinding must resolve the
// type and schema descriptors from the defining module, not the host's local registry.
// This guards against ODR confusion when two modules define the same struct name.
TEST(ParameterDSO, BindingUsesOperatorDefiningModuleIdentity) {
  // Key setup: operator allocated in the DSO; host has its own copy of DSOParams
  // with different local_type_token / local_field_type_token values.
  std::unique_ptr<DSOParameterOperator, DSOOperatorDeleter> op{create_dso_parameter_operator()};
  ASSERT_NE(op, nullptr);

  const auto& host_type = param_type_descriptor<DSOParams>();
  const auto* const host_schema = param_schema_descriptor<DSOParams>();
  ASSERT_NE(host_schema, nullptr);
  EXPECT_NE(host_type.local_type_token, dso_aggregate_type_token());
  EXPECT_NE(host_schema->fields.front().local_operations.local_field_type_token,
            dso_field_type_token());

  // Key assertion: defining_type/defining_schema on the DSO-allocated operator return
  // the DSO's local tokens, which differ from the host-side tokens observed above.
  const auto& bound_type = detail::OperatorParameterBinding::defining_type(*op);
  const auto* const bound_schema = detail::OperatorParameterBinding::defining_schema(*op);
  ASSERT_NE(bound_schema, nullptr);
  EXPECT_EQ(bound_type.local_type_token, dso_aggregate_type_token());
  EXPECT_EQ(bound_schema->fields.front().local_operations.local_field_type_token,
            dso_field_type_token());

  detail::SyntheticOperatorBinding binding;
  ASSERT_TRUE(binding.declare_ports(*op));
  ASSERT_TRUE(binding.invoke_once(*op));
  ASSERT_NE(op->observed_params(), nullptr);
  EXPECT_EQ(op->observed_params(), &op->params());
  EXPECT_EQ(op->observed_params()->value, DSOFieldValue::kDefault);
}

#if defined(HOLOSCAN_PARAMETER_DSO_PARAMS_TESTS)
// REQ: GRAPH-035
// REQ: PARAM-013
TEST(ParameterDSO, ExportedOperatorLookupAndErasureUseProviderIdentityAfterReconstruction) {
  std::unique_ptr<DSOParameterGraph, DSOGraphDeleter> graph{create_dso_parameter_graph()};
  const auto creation = dso_parameter_operator_handle(graph.get());
  auto recovered = graph->handle<DSOParameterOperator>("op");
  EXPECT_TRUE(creation.graph_valid());
  EXPECT_TRUE(recovered.graph_valid());
  EXPECT_EQ(creation.name(), recovered.name());
  EXPECT_EQ(recovered->params().value, DSOFieldValue::kDefault);

  // Provider erasure must pass the consumer's exact-type thunk, and vice versa.
  auto provider_erased = dso_parameter_operator_erased(graph.get());
  EXPECT_TRUE(provider_erased.graph_valid());
  EXPECT_TRUE(
      authoring::ManualOperatorRegistrationThunks<DSOParameterOperator>::ports(provider_erased)
          .empty());
  auto caller_erased = authoring::OpaqueOperatorRef::from_handle(recovered);
  EXPECT_TRUE(caller_erased.graph_valid());
  EXPECT_TRUE(dso_parameter_erased_has_no_ports(caller_erased));
  EXPECT_TRUE(
      authoring::ManualOperatorRegistrationThunks<DSOParameterOperator>::ports(caller_erased)
          .empty());
  EXPECT_THROW((void)authoring::ManualOperatorRegistrationThunks<WrongDSOParameterOperator>::ports(
                   provider_erased),
               RuntimeError);

  auto prepared = params::try_decode<DSOParams>(config_document(81U), "/managed", DSOParams{});
  ASSERT_TRUE(prepared.has_value());
  recovered.set_params(std::move(*prepared));
  EXPECT_EQ(creation->params().value, DSOFieldValue::kPrepared);
  EXPECT_EQ(recovered->params().value, DSOFieldValue::kPrepared);
  EXPECT_TRUE(provider_erased.graph_valid());
  EXPECT_NE(param_type_descriptor<DSOParams>().local_type_token, dso_aggregate_type_token());
  EXPECT_NE(
      param_schema_descriptor<DSOParams>()->fields.front().local_operations.local_field_type_token,
      dso_field_type_token());
  try {
    (void)graph->handle<WrongDSOParameterOperator>("op");
    FAIL() << "a different concrete operator with the same Params was accepted";
  } catch (const RuntimeError& error) {
    EXPECT_EQ(make_error(error).message, "GRAPH_OPERATOR_TYPE_MISMATCH");
  }

  Graph foreign{"foreign"};
  (void)foreign.op<WrongDSOParameterOperator>("op");
  expect_dso_authoring_error([&] { (void)foreign.handle<DSOParameterOperator>("op"); },
                             ErrorCode::kIncompatible,
                             "GRAPH_OPERATOR_TYPE_MISMATCH");
  graph.reset();
  EXPECT_FALSE(creation.graph_valid());
  EXPECT_FALSE(recovered.graph_valid());
  EXPECT_FALSE(provider_erased.graph_valid());
  EXPECT_FALSE(caller_erased.graph_valid());
  EXPECT_THROW((void)recovered->params(), RuntimeError);
}

// REQ: GRAPH-035
// REQ: LIFECYCLE-002
TEST(ParameterDSO, ExportedLifecycleIdentityRejectsBaseForeignAndInheritedAccessors) {
  // Host Graph registration and provider setup must agree on the concrete callback owner.
  Graph graph{"exported-lifecycle"};
  auto host_created = graph.op<DSOLifecycleOperator>("host");
  auto provider_created = dso_add_lifecycle_operator(graph, "provider");
  auto recovered = graph.handle<DSOLifecycleOperator>("provider");
  EXPECT_TRUE(host_created.graph_valid());
  EXPECT_TRUE(provider_created.graph_valid());
  EXPECT_TRUE(recovered.graph_valid());
  EXPECT_EQ(recovered->params().value, DSOFieldValue::kDefault);
  expect_dso_authoring_error([&] { (void)graph.handle<DSOLifecycleBase>("provider"); },
                             ErrorCode::kIncompatible,
                             "GRAPH_OPERATOR_TYPE_MISMATCH");

  auto inherited = graph.op<InheritedDSOLifecycleOperator>("inherited");
  EXPECT_TRUE(inherited.graph_valid());
  expect_dso_authoring_error([&] { (void)graph.handle<DSOLifecycleBase>("inherited"); },
                             ErrorCode::kIncompatible,
                             "GRAPH_OPERATOR_TYPE_MISMATCH");
  for (const auto invalid : {DSOFieldValue::kConfigured, DSOFieldValue::kPrepared}) {
    const auto before_initial = graph.view().generation();
    try {
      (void)graph.op<DSOLifecycleOperator>("invalid", invalid);
      FAIL() << "base or foreign callback was accepted at initial registration";
    } catch (const RuntimeError& error) {
      EXPECT_EQ(make_error(error).message, "GRAPH_LIFECYCLE_CALLBACK_OWNER_MISMATCH");
    }
    EXPECT_EQ(graph.view().generation(), before_initial);
    const auto before = graph.view().generation();
    auto decoded = params::try_decode<DSOParams>(
        config_document(static_cast<std::uint32_t>(invalid)), "/managed", DSOParams{});
    ASSERT_TRUE(decoded.has_value());
    try {
      recovered.set_params(std::move(*decoded));
      FAIL() << "base or foreign callback was accepted at parameter replay";
    } catch (const RuntimeError& error) {
      EXPECT_EQ(make_error(error).message, "GRAPH_LIFECYCLE_CALLBACK_OWNER_MISMATCH");
    }
    EXPECT_EQ(graph.view().generation(), before);
    EXPECT_EQ(recovered->params().value, DSOFieldValue::kDefault);
  }
  auto decoded = params::try_decode<DSOParams>(config_document(42U), "/managed", DSOParams{});
  ASSERT_TRUE(decoded.has_value());
  recovered.set_params(std::move(*decoded));
  EXPECT_TRUE(provider_created.graph_valid());
  EXPECT_EQ(provider_created->params().value, DSOFieldValue::kDefault);
}

// REQ: PARAM-013
// REQ: PARAM-048
// REQ: COMPILE-073
TEST(ParameterDSO, GraphHandleBindingUsesDefiningModuleIdentity) {
  std::unique_ptr<DSOParameterGraph, DSOGraphDeleter> graph{create_dso_parameter_graph()};
  ASSERT_NE(graph, nullptr);
  auto handle = dso_parameter_operator_handle(graph.get());
  EXPECT_TRUE(handle.graph_valid());
  EXPECT_NE(param_type_descriptor<DSOParams>().local_type_token, dso_aggregate_type_token());
  EXPECT_NE(
      param_schema_descriptor<DSOParams>()->fields.front().local_operations.local_field_type_token,
      dso_field_type_token());

  const config::Document source = config_document(73U);
  auto attached = params::set_params(*graph, source, {params::bind(handle, "/managed")});

  ASSERT_TRUE(attached.has_value()) << attached.error().token();
  const ExecutionPlan plan = compile(*graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const DSOParams* const resolved = compiled_params(plan);
  ASSERT_NE(resolved, nullptr);
  EXPECT_EQ(resolved->value, DSOFieldValue::kConfigured);
}

// REQ: PARAM-013
// REQ: PARAM-048
TEST(ParameterDSO, OpaqueParamsAssignmentRejectsCrossModuleTokenWithoutSchema) {
  const std::unique_ptr<DSOParameterGraph, DSOGraphDeleter> graph{create_dso_parameter_graph()};
  ASSERT_NE(graph, nullptr);
  auto handle = dso_opaque_parameter_operator_handle(graph.get());
  EXPECT_NE(param_type_descriptor<DSOOpaqueParams>().local_type_token,
            dso_opaque_aggregate_type_token());
  EXPECT_EQ(param_schema_descriptor<DSOOpaqueParams>(), nullptr);

  try {
    handle.set_params(DSOOpaqueParams{.threshold = 17U});
    FAIL() << "expected schema-less cross-module type rejection";
  } catch (const RuntimeError& error) {
    EXPECT_EQ(make_error(error).message, "GRAPH_PARAMETER_TYPE_MISMATCH");
  }
}

// REQ: PARAM-013
// REQ: PARAM-048
TEST(ParameterDSO, GraphHandleBindingRejectsContractOnlySchemaMismatch) {
  std::unique_ptr<DSOParameterGraph, DSOGraphDeleter> graph{create_dso_parameter_graph()};
  ASSERT_NE(graph, nullptr);
  auto handle = dso_contract_parameter_operator_handle(graph.get());
  auto target = detail::ParameterConfigBindingAccess::target(handle);
  ASSERT_TRUE(target.has_value()) << target.error().message;
  const ParamSchemaDescriptor* const host_schema = param_schema_descriptor<DSOContractParams>();
  ASSERT_NE(host_schema, nullptr);
  ASSERT_NE(target->schema, nullptr);
  EXPECT_EQ(host_schema->stable_id, target->schema->stable_id);
  EXPECT_EQ(host_schema->version, target->schema->version);
  EXPECT_EQ(host_schema->structural_hash, target->schema->structural_hash);
  EXPECT_NE(host_schema->contract_hash, target->schema->contract_hash);

  auto attached =
      params::set_params(*graph, config_document(73U), {params::bind(handle, "/managed")});

  ASSERT_FALSE(attached.has_value());
  EXPECT_EQ(attached.error().token(), "PARAM_CONFIG_SCHEMA_MISMATCH");
}

// REQ: PARAM-013
// REQ: PARAM-048
TEST(ParameterDSO, GraphHandleBindingRejectsWrongOperatorIdentity) {
  const std::unique_ptr<DSOParameterGraph, DSOGraphDeleter> graph{create_dso_parameter_graph()};
  ASSERT_NE(graph, nullptr);
  auto handle = dso_parameter_operator_handle(graph.get());
  auto state = detail::ParameterConfigBindingAccess::state(handle).lock();
  ASSERT_NE(state, nullptr);

  auto target = detail::graph_operator_parameter_target(
      state, 0U, &detail::kGraphOperatorTypeToken<WrongDSOParameterOperator>, nullptr);

  ASSERT_FALSE(target.has_value());
  EXPECT_EQ(target.error().message, "PARAM_CONFIG_HANDLE_INVALID");
}

// REQ: PARAM-013
// REQ: PARAM-048
// REQ: COMPILE-073
TEST(ParameterDSO, PreparedParamsAssignmentUsesDefiningModuleIdentity) {
  std::unique_ptr<DSOParameterGraph, DSOGraphDeleter> graph{create_dso_parameter_graph()};
  ASSERT_NE(graph, nullptr);
  auto handle = dso_parameter_operator_handle(graph.get());
  const config::Document source = config_document(81U);
  auto decoded = params::try_decode<DSOParams>(source, "/managed", DSOParams{});
  ASSERT_TRUE(decoded.has_value()) << decoded.error().token();

  handle.set_params(std::move(*decoded));

  const ExecutionPlan plan = compile(*graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const DSOParams* const resolved = compiled_params(plan);
  ASSERT_NE(resolved, nullptr);
  EXPECT_EQ(resolved->value, DSOFieldValue::kPrepared);
}

// REQ: PARAM-048
TEST(ParameterDSO, GraphHandleBindingRejectsWrongGraphAndStaleHandle) {
  std::unique_ptr<DSOParameterGraph, DSOGraphDeleter> source_graph{create_dso_parameter_graph()};
  ASSERT_NE(source_graph, nullptr);
  auto handle = dso_parameter_operator_handle(source_graph.get());
  auto binding = params::bind(handle, "/managed");
  Graph other{"other-dso-parameter-graph"};

  auto wrong_graph = params::set_params(other, config_document(12U), {binding});
  ASSERT_FALSE(wrong_graph.has_value());
  EXPECT_EQ(wrong_graph.error().token(), "PARAM_CONFIG_GRAPH_MISMATCH");

  source_graph.reset();
  try {
    (void)params::bind(handle, "/managed");
    FAIL() << "expected stale handle rejection";
  } catch (const RuntimeError& error) {
    EXPECT_EQ(make_error(error).message, "PARAM_CONFIG_HANDLE_INVALID");
  }
}

// REQ: PARAM-013
// REQ: PARAM-048
TEST(ParameterDSO, PreparedParamsAssignmentRejectsMismatchedEvidence) {
  const std::unique_ptr<DSOParameterGraph, DSOGraphDeleter> graph{create_dso_parameter_graph()};
  ASSERT_NE(graph, nullptr);
  auto handle = dso_parameter_operator_handle(graph.get());
  auto decoded = params::try_decode<DSOParams>(config_document(91U), "/managed", DSOParams{});
  ASSERT_TRUE(decoded.has_value()) << decoded.error().token();
  const auto& source_evidence = detail::PreparedParamsAccess::evidence(*decoded);
  ASSERT_NE(source_evidence, nullptr);
  auto mismatched = std::make_shared<detail::ParameterInputEvidenceState>(*source_evidence);
  mismatched->schema_id = "holoscan.test.GenuinelyDifferentParams";
  auto forged = detail::PreparedParamsAccess::make(
      std::move(*decoded).take(),
      std::shared_ptr<const detail::ParameterInputEvidenceState>{std::move(mismatched)});

  try {
    handle.set_params(std::move(forged));
    FAIL() << "expected mismatched prepared evidence rejection";
  } catch (const RuntimeError& error) {
    EXPECT_EQ(make_error(error).message, "GRAPH_PARAMETER_INPUT_EVIDENCE_MISMATCH");
  }
}

// REQ: COMPILE-077
TEST(ParameterDSO, ProjectorIdentityAcceptsOneExportedFunctionAcrossModules) {
  const auto plugin_identity = dso_shared_byte_span_projector_identity();
  const auto host_identity =
      detail::TensorByteSpanProjectorModel<&dso_shared_byte_span_projector,
                                           DSOProjectorParams>::implementation_identity();
  EXPECT_TRUE(detail::same_tensor_byte_span_projector(plugin_identity, plugin_identity));
  EXPECT_TRUE(detail::same_tensor_byte_span_projector(host_identity, host_identity));
  EXPECT_TRUE(detail::same_tensor_byte_span_projector(plugin_identity, host_identity));
  EXPECT_TRUE(detail::same_tensor_byte_span_projector(host_identity, plugin_identity));

  // Key setup: setup executes once through each module, while both declarations name the same
  // exported function and exact Params type.
  //
  // plugin_source    host_source
  Graph graph{"shared-projector-across-modules"};
  (void)graph.op<DSOProjectedOperator>("plugin_source");
  (void)graph.op<HostProjectedOperator>("host_source");
  const ExecutionPlan plan = compile(graph);

  // Key assertion: hidden template state does not create a false implementation collision.
  ASSERT_TRUE(plan.ok()) << plan.json();
  EXPECT_EQ(plan.tensor_allocations().size(), 2U);
}

// REQ: COMPILE-077
TEST(ParameterDSO, ProjectorIdentityRejectsDifferentFunctionsAcrossModules) {
  const auto plugin_identity = dso_shared_byte_span_projector_identity();
  const auto alternate_identity =
      detail::TensorByteSpanProjectorModel<&alternate_dso_byte_span_projector,
                                           DSOProjectorParams>::implementation_identity();
  const auto other_type_identity =
      detail::TensorByteSpanProjectorModel<&other_type_byte_span_projector,
                                           DSOOpaqueParams>::implementation_identity();
  EXPECT_FALSE(detail::same_tensor_byte_span_projector(plugin_identity, alternate_identity));
  EXPECT_FALSE(detail::same_tensor_byte_span_projector(alternate_identity, plugin_identity));
  EXPECT_FALSE(detail::same_tensor_byte_span_projector(plugin_identity, other_type_identity));
  EXPECT_FALSE(detail::same_tensor_byte_span_projector(other_type_identity, plugin_identity));

  // Key setup: one plugin function and one genuinely different host function reuse one stable ID.
  //
  // plugin_source    alternate_source
  Graph graph{"different-projectors-across-modules"};
  (void)graph.op<DSOProjectedOperator>("plugin_source");
  (void)graph.op<AlternateHostProjectedOperator>("alternate_source");
  const ExecutionPlan plan = compile(graph);

  // Key assertion: canonical callable equality still rejects a real semantic-ID collision.
  ASSERT_FALSE(plan.ok());
  EXPECT_TRUE(plan.tensor_allocations().empty());
  EXPECT_NE(plan.json().find("PHYSICAL_TENSOR_BYTE_SPAN_DEPENDENCY_INVALID"), std::string::npos);
}
#endif

}  // namespace
}  // namespace holoscan::test
