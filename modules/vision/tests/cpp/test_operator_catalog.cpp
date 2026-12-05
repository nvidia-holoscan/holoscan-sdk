// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include <gtest/gtest.h>

#include <holoscan/authoring/registry.hpp>
#include <holoscan/core/compile.hpp>
#include <holoscan/core/execution_plan.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/time/manual_clock.hpp>
#include <holoscan/vision/bayer_demosaic_op.hpp>
#include <holoscan/vision/color_space_converter_op.hpp>
#include <holoscan/vision/convert_to_op.hpp>
#include <holoscan/vision/copy_make_border_op.hpp>
#include <holoscan/vision/custom_crop_op.hpp>
#include <holoscan/vision/non_maximum_suppression_op.hpp>
#include <holoscan/vision/normalize_op.hpp>
#include <holoscan/vision/operator_catalog.hpp>
#include <holoscan/vision/pixel_format_converter_op.hpp>
#include <holoscan/vision/reformat_op.hpp>
#include <holoscan/vision/remap_op.hpp>
#include <holoscan/vision/resize_op.hpp>

namespace holoscan::vision {
namespace {

using authoring::ParameterAssignment;
using authoring::ParameterValue;

// Describes one expected catalog row.
// Representative test: VisionOperatorCatalog.RegistersEveryOperatorIdempotently.
struct OperatorExpectation {
  std::string_view name;
  std::size_t port_count;
  std::size_t required_parameter_count;
};

constexpr std::array<OperatorExpectation, 11U> kOperatorExpectations{
    OperatorExpectation{"holoscan.vision.BayerDemosaicOp", 2U, 0U},
    OperatorExpectation{"holoscan.vision.ConvertToOp", 2U, 0U},
    OperatorExpectation{"holoscan.vision.PixelFormatConverterOp", 2U, 0U},
    OperatorExpectation{"holoscan.vision.ColorSpaceConverterOp", 2U, 1U},
    OperatorExpectation{"holoscan.vision.CopyMakeBorderOp", 2U, 3U},
    OperatorExpectation{"holoscan.vision.CustomCropOp", 2U, 1U},
    OperatorExpectation{"holoscan.vision.NonMaximumSuppressionOp", 3U, 2U},
    OperatorExpectation{"holoscan.vision.NormalizeOp", 2U, 0U},
    OperatorExpectation{"holoscan.vision.ReformatOp", 2U, 0U},
    OperatorExpectation{"holoscan.vision.RemapOp", 3U, 1U},
    OperatorExpectation{"holoscan.vision.ResizeOp", 2U, 1U},
};

// Exercise the real module catalog thunk, not a consumer-local registration copy.
// Representative test: VisionOperatorCatalog.ExportedIdentitiesSurviveLookupAndReconstruction.
template <typename Op>
void check_exported_operator_identity(std::string_view registry_name, std::size_t port_count) {
  SCOPED_TRACE(registry_name);
  const auto row = authoring::authoring_registry().operator_type(registry_name);
  ASSERT_TRUE(row);
  auto graph = std::make_unique<Graph>("vision-exported-identity");
  const auto provider_created = row->get().add_to_graph(*graph, "provider", nullptr);
  auto recovered = graph->handle<Op>("provider");
  EXPECT_TRUE(provider_created.graph_valid());
  EXPECT_TRUE(recovered.graph_valid());
  EXPECT_EQ(recovered.name(), "provider");
  const auto consumer_erased = authoring::OpaqueOperatorRef::from_handle(recovered);
  EXPECT_EQ(row->get().ports(consumer_erased).size(), port_count);

  // Whole-aggregate replacement recreates the prototype but must retain both handles.
  auto replacement_params = recovered->params();
  if constexpr (std::is_same_v<Op, ColorSpaceConverterOp>) {
    // Discovery permits defaults; replacement requires a destination color space.
    replacement_params.output_color_space = schema::ColorSpace_REC709;
  }
  recovered.set_params(replacement_params);
  EXPECT_TRUE(provider_created.graph_valid());
  EXPECT_TRUE(recovered.graph_valid());
  EXPECT_EQ(row->get().ports(consumer_erased).size(), port_count);

  auto lifecycle = graph->lifecycle();
  row->get().lifecycle_allow_self_restart(lifecycle, consumer_erased);
  lifecycle.allow_external_restart(recovered);
  const auto view = graph->view();
  ASSERT_EQ(view.vertices().size(), 1U);
  ASSERT_EQ(view.lifecycle_restart_permissions().size(), 2U);
  EXPECT_EQ(view.lifecycle_restart_permissions()[0].origin, LifecycleRestartOrigin::kSelf);
  EXPECT_EQ(view.lifecycle_restart_permissions()[1].origin, LifecycleRestartOrigin::kExternal);
  for (const auto& permission : view.lifecycle_restart_permissions()) {
    EXPECT_EQ(permission.target, view.vertices().front().id);
    EXPECT_FALSE(permission.requester.has_value());
  }
  EXPECT_THROW(row->get().lifecycle_allow_self_restart(lifecycle, consumer_erased), RuntimeError);
  EXPECT_EQ(graph->view().lifecycle_restart_permissions().size(), 2U);
  try {
    (void)graph->handle<Operator<typename Op::Params>>("provider");
    FAIL() << "a Params-compatible base was accepted as the concrete Operator";
  } catch (const RuntimeError& error) {
    EXPECT_EQ(error.code(), ErrorCode::kIncompatible);
    EXPECT_EQ(make_error(error).message, "GRAPH_OPERATOR_TYPE_MISMATCH");
  }
  graph.reset();
  EXPECT_FALSE(provider_created.graph_valid());
  EXPECT_FALSE(recovered.graph_valid());
  EXPECT_FALSE(consumer_erased.graph_valid());
  EXPECT_THROW((void)recovered->params(), RuntimeError);
  EXPECT_THROW(row->get().lifecycle_allow_external_restart(lifecycle, consumer_erased),
               RuntimeError);
}

// REQ: GRAPH-035
// REQ: PARAM-013
// REQ: GRAPH-016
TEST(VisionOperatorCatalog, ExportedIdentitiesSurviveLookupAndReconstruction) {
  ASSERT_TRUE(register_vision_operator_catalog());
  const std::array identities{
      BayerDemosaicOp::graph_operator_type_token(std::type_identity<BayerDemosaicOp>{}),
      ConvertToOp::graph_operator_type_token(std::type_identity<ConvertToOp>{}),
      ColorSpaceConverterOp::graph_operator_type_token(std::type_identity<ColorSpaceConverterOp>{}),
      PixelFormatConverterOp::graph_operator_type_token(
          std::type_identity<PixelFormatConverterOp>{}),
      CopyMakeBorderOp::graph_operator_type_token(std::type_identity<CopyMakeBorderOp>{}),
      CustomCropOp::graph_operator_type_token(std::type_identity<CustomCropOp>{}),
      NonMaximumSuppressionOp::graph_operator_type_token(
          std::type_identity<NonMaximumSuppressionOp>{}),
      NormalizeOp::graph_operator_type_token(std::type_identity<NormalizeOp>{}),
      ReformatOp::graph_operator_type_token(std::type_identity<ReformatOp>{}),
      RemapOp::graph_operator_type_token(std::type_identity<RemapOp>{}),
      ResizeOp::graph_operator_type_token(std::type_identity<ResizeOp>{}),
  };
  ASSERT_EQ(identities.size(), kOperatorExpectations.size());
  for (std::size_t first = 0U; first < identities.size(); ++first) {
    ASSERT_NE(identities[first], nullptr);
    for (std::size_t second = first + 1U; second < identities.size(); ++second) {
      EXPECT_NE(identities[first], identities[second]);
    }
  }
  check_exported_operator_identity<BayerDemosaicOp>("holoscan.vision.BayerDemosaicOp", 2U);
  check_exported_operator_identity<ConvertToOp>("holoscan.vision.ConvertToOp", 2U);
  check_exported_operator_identity<ColorSpaceConverterOp>("holoscan.vision.ColorSpaceConverterOp",
                                                          2U);
  check_exported_operator_identity<PixelFormatConverterOp>("holoscan.vision.PixelFormatConverterOp",
                                                           2U);
  check_exported_operator_identity<CopyMakeBorderOp>("holoscan.vision.CopyMakeBorderOp", 2U);
  check_exported_operator_identity<CustomCropOp>("holoscan.vision.CustomCropOp", 2U);
  check_exported_operator_identity<NonMaximumSuppressionOp>(
      "holoscan.vision.NonMaximumSuppressionOp", 3U);
  check_exported_operator_identity<NormalizeOp>("holoscan.vision.NormalizeOp", 2U);
  check_exported_operator_identity<ReformatOp>("holoscan.vision.ReformatOp", 2U);
  check_exported_operator_identity<RemapOp>("holoscan.vision.RemapOp", 3U);
  check_exported_operator_identity<ResizeOp>("holoscan.vision.ResizeOp", 2U);
}

// REQ: AUTHOR-017
// REQ: AUTHOR-022
TEST(VisionOperatorCatalog, RegistersEveryOperatorIdempotently) {
  // Key setup: Initialize the complete Vision catalog twice.
  ASSERT_TRUE(register_vision_operator_catalog());
  ASSERT_TRUE(register_vision_operator_catalog());

  // Key assertion: Every expected row remains unique, declared, and fully described.
  auto& registry = authoring::authoring_registry();
  for (const OperatorExpectation& expectation : kOperatorExpectations) {
    auto row = registry.operator_type(expectation.name);
    ASSERT_TRUE(row) << expectation.name << ": " << row.error().message;
    EXPECT_EQ(row->get().parameter_introspection,
              authoring::OperatorParameterIntrospection::kDeclared);
    EXPECT_EQ(row->get().bind_config, nullptr) << expectation.name;
    auto description = registry.describe_operator(expectation.name);
    ASSERT_TRUE(description) << expectation.name << ": " << description.error().message;
    EXPECT_EQ(description->ports.size(), expectation.port_count) << expectation.name;
    EXPECT_EQ(description->required_parameters.size(), expectation.required_parameter_count)
        << expectation.name;
    EXPECT_NE(description->param_schema, nullptr) << expectation.name;
  }
}

// REQ: AUTHOR-021
// REQ: AUTHOR-018
TEST(VisionOperatorCatalog, AuthorsTheSameResizePlanAsTheTypedApi) {
  // Key setup: Author equivalent single-operator graphs through typed, named, and numeric forms.
  //
  //   typed:      resize
  //   registered: resize
  //   numeric:    resize
  ASSERT_TRUE(register_vision_operator_catalog());
  constexpr ResizeOpParams kParams{
      .width = 3, .height = 2, .max_batch_size = 2U, .interpolation = InterpolationMode::kCubic};

  Graph typed_graph{"vision-registry-parity"};
  auto typed_resize = typed_graph.op<ResizeOp>("resize");
  typed_resize.set_params(kParams);
  typed_graph.set_default_clock(
      typed_graph.add_clock<ManualClock>("compile-clock", std::int64_t{0}));

  Graph registered_graph{"vision-registry-parity"};
  Graph numeric_graph{"vision-registry-parity"};
  const auto row = authoring::authoring_registry().operator_type("holoscan.vision.ResizeOp");
  ASSERT_TRUE(row) << row.error().message;
  const std::array assignments{
      ParameterAssignment{"max_batch_size", ParameterValue::from(std::uint64_t{2})},
      ParameterAssignment{"width", ParameterValue::from(std::int64_t{3})},
      ParameterAssignment{"height", ParameterValue::from(std::int64_t{2})},
      ParameterAssignment{"interpolation", ParameterValue::from(std::string_view{"cubic"})},
  };
  auto registered_resize =
      row->get().add_to_graph_from_assignments(registered_graph, "resize", assignments);
  ASSERT_TRUE(registered_resize) << registered_resize.error().message;
  registered_graph.set_default_clock(
      registered_graph.add_clock<ManualClock>("compile-clock", std::int64_t{0}));

  const std::array numeric_assignments{
      ParameterAssignment{"max_batch_size", ParameterValue::from(std::uint64_t{2})},
      ParameterAssignment{"width", ParameterValue::from(std::int64_t{3})},
      ParameterAssignment{"height", ParameterValue::from(std::int64_t{2})},
      ParameterAssignment{"interpolation", ParameterValue::from(std::uint64_t{2})},
  };
  auto numeric_resize =
      row->get().add_to_graph_from_assignments(numeric_graph, "resize", numeric_assignments);
  ASSERT_TRUE(numeric_resize) << numeric_resize.error().message;
  numeric_graph.set_default_clock(
      numeric_graph.add_clock<ManualClock>("compile-clock", std::int64_t{0}));

  CompileOptions typed_options;
  typed_options.deployment.bind_tensor_output_device(TensorOutputDevicePlacement{
      .operator_path = "resize", .output_port = "output", .device = DeviceId{0}});
  CompileOptions registered_options;
  registered_options.deployment.bind_tensor_output_device(TensorOutputDevicePlacement{
      .operator_path = "resize", .output_port = "output", .device = DeviceId{0}});
  CompileOptions numeric_options;
  numeric_options.deployment.bind_tensor_output_device(TensorOutputDevicePlacement{
      .operator_path = "resize", .output_port = "output", .device = DeviceId{0}});
  const ExecutionPlan typed_plan = compile(typed_graph, std::move(typed_options));
  const ExecutionPlan registered_plan = compile(registered_graph, std::move(registered_options));
  const ExecutionPlan numeric_plan = compile(numeric_graph, std::move(numeric_options));

  // Key assertion: Every authoring form produces the same admitted plan.
  ASSERT_TRUE(typed_plan.ok()) << typed_plan.json();
  ASSERT_TRUE(registered_plan.ok()) << registered_plan.json();
  ASSERT_TRUE(numeric_plan.ok()) << numeric_plan.json();
  EXPECT_EQ(registered_plan.json(), typed_plan.json());
  EXPECT_EQ(numeric_plan.json(), typed_plan.json());
}

// REQ: AUTHOR-015
// REQ: AUTHOR-018
TEST(VisionOperatorCatalog, RejectsInvalidCapacityAndEnumAssignments) {
  // Key setup: Author single-Resize graphs with invalid capacity and enum assignments.
  //
  //   invalid assignment -X-> resize
  ASSERT_TRUE(register_vision_operator_catalog());
  const auto row = authoring::authoring_registry().operator_type("holoscan.vision.ResizeOp");
  ASSERT_TRUE(row) << row.error().message;

  Graph invalid_capacity_graph{"invalid-capacity"};
  const std::array invalid_capacity{
      ParameterAssignment{"max_batch_size", ParameterValue::from(std::uint64_t{0})}};
  auto capacity_result =
      row->get().add_to_graph_from_assignments(invalid_capacity_graph, "resize", invalid_capacity);

  // Key assertion: Invalid capacity and enum values retain their stable error families.
  ASSERT_FALSE(capacity_result);
  EXPECT_NE(capacity_result.error().message.find("PARAM_VALIDATION_FAILED"), std::string::npos);

  Graph invalid_enum_graph{"invalid-enum"};
  const std::array invalid_enum{
      ParameterAssignment{"interpolation", ParameterValue::from(std::string_view{"lanczos"})}};
  auto enum_result =
      row->get().add_to_graph_from_assignments(invalid_enum_graph, "resize", invalid_enum);
  ASSERT_FALSE(enum_result);
  EXPECT_NE(enum_result.error().message.find("AUTHORING_PARAMETER_TYPE_MISMATCH"),
            std::string::npos);
}

// REQ: AUTHOR-021
TEST(VisionOperatorCatalog, ReturnsTypedAddFailuresAsData) {
  // Key setup: Add one valid Resize operator, then repeat its Graph-local name.
  //
  //   resize --duplicate name--X
  ASSERT_TRUE(register_vision_operator_catalog());
  const auto row = authoring::authoring_registry().operator_type("holoscan.vision.ResizeOp");
  ASSERT_TRUE(row) << row.error().message;
  Graph graph{"typed-add-failure"};
  const std::array assignments{
      ParameterAssignment{"max_batch_size", ParameterValue::from(std::uint64_t{2})},
  };
  ASSERT_TRUE(row->get().add_to_graph_from_assignments(graph, "resize", assignments));

  const auto duplicate = row->get().add_to_graph_from_assignments(graph, "resize", assignments);

  // Key assertion: The erased authoring seam translates the typed exception into Error data.
  ASSERT_FALSE(duplicate);
  EXPECT_NE(duplicate.error().message.find("GRAPH_OPERATOR_NAME_DUPLICATE"), std::string::npos);
}

}  // namespace
}  // namespace holoscan::vision
