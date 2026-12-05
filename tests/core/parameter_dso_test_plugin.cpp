/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <holoscan/authoring/register_operator.hpp>
#include <holoscan/core/execution_context.hpp>

#include "parameter_dso_test_types.hpp"

namespace holoscan::test {

const void* dso_image_type_token() noexcept {
  return &detail::kOperatorSpecLocalTypeToken<schema::ImageT>;
}

void dso_assert_image_encoding(Graph& graph, const Output<schema::ImageT>& output,
                               schema::ImageEncoding encoding, bool wrong_schema) {
  if (wrong_schema) {
    const SchemaEnumFieldSelector<schema::ImuT, schema::ImageEncoding> selector{
        schema::ImageFields::encoding.field_id,
        schema::ImageFields::encoding.name,
        schema::ImageFields::encoding.value_name};
    graph.configure(output).produces_field(selector, {encoding});
  } else {
    graph.configure(output).produces_field(schema::ImageFields::encoding, {encoding});
  }
}

const void* DSOParameterOperator::graph_operator_type_token(
    std::type_identity<DSOParameterOperator>) noexcept {
  static constinit std::byte token{};
  return &token;
}

const void* DSOLifecycleBase::graph_operator_type_token(
    std::type_identity<DSOLifecycleBase>) noexcept {
  static constinit std::byte token{};
  return &token;
}

const void* DSOLifecycleOperator::graph_operator_type_token(
    std::type_identity<DSOLifecycleOperator>) noexcept {
  static constinit std::byte token{};
  return &token;
}

void DSOLifecycleOperator::setup(OperatorSpec& spec) {
  const DSOFieldValue mode = params().value == DSOFieldValue::kDefault ? initial_ : params().value;
  if (mode == DSOFieldValue::kConfigured) {
    spec.lifecycle().stage(LifecycleStage::kConfigure, &DSOLifecycleBase::base_callback);
  } else if (mode == DSOFieldValue::kPrepared) {
    spec.lifecycle().stage(LifecycleStage::kConfigure, &DSOLifecycleForeign::callback);
  } else {
    spec.lifecycle().stage(LifecycleStage::kConfigure, &DSOLifecycleOperator::exact_callback);
  }
}

expected<void, Error> DSOParameterOperator::compute(ExecutionContext& context) {
  observed_params_ = &context.params<DSOParams>();
  return {};
}

expected<void, Error> DSOOpaqueParameterOperator::compute(ExecutionContext&) {
  return {};
}

expected<void, Error> DSOContractParameterOperator::compute(ExecutionContext&) {
  return {};
}

expected<std::uint64_t, Error> dso_shared_byte_span_projector(
    const DSOProjectorParams& params) noexcept {
  return params.bytes;
}

detail::TensorByteSpanProjectorIdentity dso_shared_byte_span_projector_identity() noexcept {
  return detail::TensorByteSpanProjectorModel<&dso_shared_byte_span_projector,
                                              DSOProjectorParams>::implementation_identity();
}

void DSOProjectedOperator::setup(OperatorSpec& spec) {
  spec.output(output, "output")
      .produces_tensor(
          TensorOutputSpec{
              .representation = {.memory_kind = MemoryKind::kHost, .rank = 1U},
              .storage = TensorOutputStorage::kRuntimePool,
          },
          parameter_projected_byte_span<&dso_shared_byte_span_projector>(
              "holoscan.test.shared-dso-projector.v1", param_ref<&DSOProjectorParams::bytes>()));
}

expected<void, Error> DSOProjectedOperator::compute(ExecutionContext&) {
  return {};
}

DSOParameterOperator* create_dso_parameter_operator() {
  return new DSOParameterOperator{};
}

void destroy_dso_parameter_operator(DSOParameterOperator* op) noexcept {
  delete op;
}

const void* dso_aggregate_type_token() noexcept {
  return param_type_descriptor<DSOParams>().local_type_token;
}

const void* dso_field_type_token() noexcept {
  return param_schema_descriptor<DSOParams>()
      ->fields.front()
      .local_operations.local_field_type_token;
}

const void* dso_opaque_aggregate_type_token() noexcept {
  return param_type_descriptor<DSOOpaqueParams>().local_type_token;
}

DSOParameterGraph::DSOParameterGraph() : Graph("dso-parameter-graph") {}

void DSOParameterGraph::compose() {
  parameter_operator_ = op<DSOParameterOperator>("op");
  opaque_parameter_operator_ = op<DSOOpaqueParameterOperator>("opaque");
  contract_parameter_operator_ = op<DSOContractParameterOperator>("contract");
}

OperatorHandle<DSOParameterOperator> DSOParameterGraph::parameter_operator() const {
  return parameter_operator_.value();
}

OperatorHandle<DSOOpaqueParameterOperator> DSOParameterGraph::opaque_parameter_operator() const {
  return opaque_parameter_operator_.value();
}

OperatorHandle<DSOContractParameterOperator> DSOParameterGraph::contract_parameter_operator()
    const {
  return contract_parameter_operator_.value();
}

DSOParameterGraph* create_dso_parameter_graph() {
  return new DSOParameterGraph{};
}

void destroy_dso_parameter_graph(DSOParameterGraph* graph) noexcept {
  delete graph;
}

OperatorHandle<DSOParameterOperator> dso_parameter_operator_handle(DSOParameterGraph* graph) {
  (void)graph->view();
  return graph->parameter_operator();
}

OperatorHandle<DSOOpaqueParameterOperator> dso_opaque_parameter_operator_handle(
    DSOParameterGraph* graph) {
  (void)graph->view();
  return graph->opaque_parameter_operator();
}

OperatorHandle<DSOContractParameterOperator> dso_contract_parameter_operator_handle(
    DSOParameterGraph* graph) {
  (void)graph->view();
  return graph->contract_parameter_operator();
}

authoring::OpaqueOperatorRef dso_parameter_operator_erased(DSOParameterGraph* graph) {
  return authoring::OpaqueOperatorRef::from_handle(dso_parameter_operator_handle(graph));
}

bool dso_parameter_erased_has_no_ports(const authoring::OpaqueOperatorRef& reference) {
  return authoring::ManualOperatorRegistrationThunks<DSOParameterOperator>::ports(reference)
      .empty();
}

OperatorHandle<DSOLifecycleOperator> dso_add_lifecycle_operator(Graph& graph,
                                                                std::string_view name) {
  return graph.op<DSOLifecycleOperator>(name);
}

}  // namespace holoscan::test
