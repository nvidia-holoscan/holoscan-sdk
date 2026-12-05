// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <holoscan/visualization/fullscreen_window_display_operator_catalog.hpp>

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>

#include <holoscan/authoring/register_operator.hpp>
#include <holoscan/core/parameter_schema.hpp>
#include <holoscan/visualization/fullscreen_window_display_op.hpp>

namespace holoscan::visualization {
namespace {

using authoring::OpaqueOperatorRef;
using authoring::ParameterAssignment;

constexpr std::string_view kRegistryName{"holoscan.visualization.FullscreenWindowDisplayOp"};

/// FullscreenWindowDisplayOp's constructor arguments as a declared schema: the row replays them
/// into the constructor, so Python and YAML see typed, documented parameters.
struct FullscreenWindowDisplayOpArguments {
  std::string display_name;
  std::uint32_t width{0U};
  std::uint32_t height{0U};
  std::uint32_t refresh_hz{0U};
  PresentMode present_mode{PresentMode::kAuto};
};

HOLOSCAN_PARAM_SCHEMA(
    FullscreenWindowDisplayOpArguments,
    param_schema("holoscan.visualization.FullscreenWindowDisplayOpArguments", 1),
    field<&FullscreenWindowDisplayOpArguments::display_name>("display_name")
        .description("Window-system monitor name (for example DP-2), matched exactly; empty "
                     "selects the primary monitor."),
    field<&FullscreenWindowDisplayOpArguments::width>("width").description(
        "Video mode width in pixels; 0 keeps the current resolution. Set with height."),
    field<&FullscreenWindowDisplayOpArguments::height>("height").description(
        "Video mode height in pixels; 0 keeps the current resolution. Set with width."),
    field<&FullscreenWindowDisplayOpArguments::refresh_hz>("refresh_hz")
        .description("Video mode refresh rate in Hz; 0 keeps the current rate."),
    field<&FullscreenWindowDisplayOpArguments::present_mode>("present_mode")
        .enum_values({param_enum_value("auto", PresentMode::kAuto),
                      param_enum_value("fifo", PresentMode::kFIFO),
                      param_enum_value("fifo_latest_ready", PresentMode::kFIFOLatestReady),
                      param_enum_value("mailbox", PresentMode::kMailbox),
                      param_enum_value("immediate", PresentMode::kImmediate),
                      param_enum_value("fifo_relaxed", PresentMode::kFIFORelaxed)})
        .description("How frames reach the window; auto picks the best tear-free mode."));

[[noreturn]] void type_mismatch() {
  throw RuntimeError{Error{ErrorCode::kInvalidArgument, "AUTHORING_PARAMETER_TYPE_MISMATCH"}};
}

// Replays the declared constructor arguments; the operator's configuration is immutable.
struct FullscreenWindowDisplayRegistrationThunks final
    : authoring::ManualOperatorRegistrationThunks<FullscreenWindowDisplayOp> {
  static OpaqueOperatorRef add_to_graph(Graph& graph, std::string_view name,
                                        const authoring::MaterializedParameters* params) {
    const FullscreenWindowDisplayOpArguments defaults{};
    if (params != nullptr &&
        (params->type() == nullptr ||
         params->type()->local_type_token !=
             param_type_descriptor<FullscreenWindowDisplayOpArguments>().local_type_token)) {
      type_mismatch();
    }
    const auto* arguments =
        params == nullptr ? &defaults
                          : static_cast<const FullscreenWindowDisplayOpArguments*>(params->data());
    return make_operator_ref(graph.op<FullscreenWindowDisplayOp>(name,
                                                                 arguments->display_name,
                                                                 arguments->width,
                                                                 arguments->height,
                                                                 arguments->refresh_hz,
                                                                 arguments->present_mode));
  }

  static void set_params(const OpaqueOperatorRef&, const authoring::MaterializedParameters&) {
    throw RuntimeError{
        Error{ErrorCode::kNotSupported, "AUTHORING_MANUAL_ROW_PARAMETERS_IMMUTABLE"}};
  }
};

expected<OpaqueOperatorRef, Error> add_from_assignments(
    Graph& graph, std::string_view name, std::span<const ParameterAssignment> assignments) {
  using Thunks = FullscreenWindowDisplayRegistrationThunks;
  if (assignments.empty()) {
    return Thunks::invoke_add([&] { return Thunks::add_to_graph(graph, name, nullptr); });
  }
  auto materialized = authoring::materialize_parameters(
      param_type_descriptor<FullscreenWindowDisplayOpArguments>(),
      param_schema_descriptor<FullscreenWindowDisplayOpArguments>(),
      assignments);
  if (!materialized) {
    return make_unexpected(std::move(materialized).error());
  }
  return Thunks::invoke_add([&] { return Thunks::add_to_graph(graph, name, &*materialized); });
}

[[nodiscard]] authoring::RegisteredOperatorType make_row() {
  using Thunks = FullscreenWindowDisplayRegistrationThunks;
  return authoring::RegisteredOperatorType{
      .name = kRegistryName,
      .param_type = &param_type_descriptor<FullscreenWindowDisplayOpArguments>(),
      .param_schema = param_schema_descriptor<FullscreenWindowDisplayOpArguments>(),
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

expected<void, Error> register_fullscreen_window_display_operator_catalog() {
  const expected<void, Error>& status = catalog_registration_status();
  if (!status) {
    return make_unexpected(status.error());
  }
  return {};
}

}  // namespace holoscan::visualization
