// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <holoscan/visualization/compositor_operator_catalog.hpp>

#include <chrono>
#include <cstdint>
#include <span>
#include <string_view>
#include <utility>

#include <holoscan/authoring/register_operator.hpp>
#include <holoscan/core/parameter_schema.hpp>
#include <holoscan/visualization/compositor_op.hpp>

namespace holoscan::visualization {
namespace {

using authoring::OpaqueOperatorRef;
using authoring::ParameterAssignment;

constexpr std::string_view kRegistryName{"holoscan.visualization.CompositorOp"};

/// CompositorOp's constructor arguments as a declared schema: the row replays them into the
/// constructor, so Python and YAML see typed, documented parameters.
struct CompositorOpArguments {
  std::uint32_t input_count{2U};
  std::chrono::nanoseconds max_input_age{std::chrono::milliseconds{100}};
};

HOLOSCAN_PARAM_SCHEMA(
    CompositorOpArguments, param_schema("holoscan.visualization.CompositorOpArguments", 1),
    field<&CompositorOpArguments::input_count>("input_count")
        .range(1U, static_cast<std::uint32_t>(CompositorOp::kMaxInputs))
        .description("Number of RGBA8 layers to blend; ports input_0 (bottom) .. input_<N-1>."),
    field<&CompositorOpArguments::max_input_age>("max_input_age")
        .range(std::chrono::nanoseconds{1}, std::chrono::nanoseconds::max())
        .description("Freshness window for layers above input_0, and how long each holds its "
                     "last sample."));

[[noreturn]] void type_mismatch() {
  throw RuntimeError{Error{ErrorCode::kInvalidArgument, "AUTHORING_PARAMETER_TYPE_MISMATCH"}};
}

// Replays the declared constructor arguments; the operator's configuration is immutable.
struct CompositorRegistrationThunks final
    : authoring::ManualOperatorRegistrationThunks<CompositorOp> {
  static OpaqueOperatorRef add_to_graph(Graph& graph, std::string_view name,
                                        const authoring::MaterializedParameters* params) {
    const CompositorOpArguments defaults{};
    if (params != nullptr &&
        (params->type() == nullptr ||
         params->type()->local_type_token !=
             param_type_descriptor<CompositorOpArguments>().local_type_token)) {
      type_mismatch();
    }
    const auto* arguments =
        params == nullptr ? &defaults : static_cast<const CompositorOpArguments*>(params->data());
    return make_operator_ref(
        graph.op<CompositorOp>(name, arguments->input_count, arguments->max_input_age));
  }

  static void set_params(const OpaqueOperatorRef&, const authoring::MaterializedParameters&) {
    throw RuntimeError{
        Error{ErrorCode::kNotSupported, "AUTHORING_MANUAL_ROW_PARAMETERS_IMMUTABLE"}};
  }
};

expected<OpaqueOperatorRef, Error> add_from_assignments(
    Graph& graph, std::string_view name, std::span<const ParameterAssignment> assignments) {
  using Thunks = CompositorRegistrationThunks;
  if (assignments.empty()) {
    return Thunks::invoke_add([&] { return Thunks::add_to_graph(graph, name, nullptr); });
  }
  auto materialized =
      authoring::materialize_parameters(param_type_descriptor<CompositorOpArguments>(),
                                        param_schema_descriptor<CompositorOpArguments>(),
                                        assignments);
  if (!materialized) {
    return make_unexpected(std::move(materialized).error());
  }
  return Thunks::invoke_add([&] { return Thunks::add_to_graph(graph, name, &*materialized); });
}

[[nodiscard]] authoring::RegisteredOperatorType make_row() {
  using Thunks = CompositorRegistrationThunks;
  return authoring::RegisteredOperatorType{
      .name = kRegistryName,
      .param_type = &param_type_descriptor<CompositorOpArguments>(),
      .param_schema = param_schema_descriptor<CompositorOpArguments>(),
      .parameter_introspection = authoring::OperatorParameterIntrospection::kConstructorReplay,
      .add_to_graph = &Thunks::add_to_graph,
      .add_to_graph_from_assignments = &add_from_assignments,
      .set_params = &Thunks::set_params,
      .port = &Thunks::port,
      .ports = &Thunks::ports,
      .region_add = &Thunks::region_add,
      .partition_add = &Thunks::partition_add,
      .lifecycle_before = &Thunks::lifecycle_before,
      .lifecycle_allow_self_restart = &Thunks::lifecycle_allow_self_restart,
      .lifecycle_allow_external_restart = &Thunks::lifecycle_allow_external_restart,
      .lifecycle_allow_restart_request = &Thunks::lifecycle_allow_restart_request,
  };
}

[[nodiscard]] const expected<void, Error>& catalog_registration_status() {
  static const expected<void, Error> status = [] {
    return authoring::authoring_registry().register_operator(make_row());
  }();
  return status;
}

[[maybe_unused]] const bool kCatalogRegisteredAtLoad = [] {
  (void)catalog_registration_status();
  return true;
}();

}  // namespace

expected<void, Error> register_compositor_operator_catalog() {
  const expected<void, Error>& status = catalog_registration_status();
  if (!status) {
    return make_unexpected(status.error());
  }
  return {};
}

}  // namespace holoscan::visualization
