// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// FullscreenWindowDisplayOp as an application sees it, linked against its own DSO (not
// HolovizOp's): default construction, the compiled temporal contract (OnEach on "input"), the
// registry row that replays its constructor arguments, and start()'s fail-fast check of a
// half-specified resolution. None of these open a window, so they run without a display, window
// system, or GPU.

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <string>
#include <string_view>

#include <gtest/gtest.h>

#include <holoscan/authoring/registry.hpp>
#include <holoscan/core/compile.hpp>
#include <holoscan/core/connection_options.hpp>
#include <holoscan/core/errors.hpp>
#include <holoscan/core/execution_plan.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/payload_options.hpp>
#include <holoscan/core/schema_identity.hpp>
#include <holoscan/core/temporal_plan.hpp>
#include <holoscan/core/tensor_contract.hpp>
#include <holoscan/time/realtime_clock.hpp>
#include <holoscan/visualization/fullscreen_window_display_op.hpp>
#include <holoscan/visualization/fullscreen_window_display_operator_catalog.hpp>

namespace holoscan::visualization {
namespace {

using namespace std::chrono_literals;
using authoring::ParameterAssignment;
using authoring::ParameterValue;

constexpr std::string_view kRowName{"holoscan.visualization.FullscreenWindowDisplayOp"};

/// Clock-driven ImageT source whose compute() never runs; the graph is only compiled.
class ImageSource final : public holoscan::Operator<> {
 public:
  void setup(holoscan::OperatorSpec& spec) override {
    spec.output(frame, "frame")
        .produces_tensor(holoscan::TensorOutputSpec{
            .representation = {.memory_kind = holoscan::MemoryKind::kCudaDevice,
                               .dtype = DLDataType{kDLUInt, 8U, 1U},
                               .rank = 3U},
            .bounds = holoscan::tensor_bounds(std::uint64_t{64U * 64U * 4U}),
            .storage = holoscan::TensorOutputStorage::kRuntimePool,
        })
        .payload_options(holoscan::PayloadOptions{
            .schema = holoscan::schema_identity<holoscan::schema::ImageT>(),
        });
  }

  [[nodiscard]] holoscan::Contract contract() const override {
    holoscan::Contract result;
    result.trigger(holoscan::OnClock{.period = 16ms});
    return result;
  }

  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext&) override {
    return {};
  }

  holoscan::Output<holoscan::schema::ImageT> frame;
};

TEST(FullscreenWindowDisplayOp, IsDefaultConstructible) {
  const FullscreenWindowDisplayOp op;
  EXPECT_EQ(op.display_name(), "");
  EXPECT_EQ(op.width(), 0U);
  EXPECT_EQ(op.height(), 0U);
  EXPECT_EQ(op.refresh_hz(), 0U);
  EXPECT_EQ(op.present_mode(), PresentMode::kAuto);

  const FullscreenWindowDisplayOp configured{"DP-2", 2560U, 1440U, 144U, PresentMode::kFIFO};
  EXPECT_EQ(configured.display_name(), "DP-2");
  EXPECT_EQ(configured.width(), 2560U);
  EXPECT_EQ(configured.height(), 1440U);
  EXPECT_EQ(configured.refresh_hz(), 144U);
  EXPECT_EQ(configured.present_mode(), PresentMode::kFIFO);
}

TEST(FullscreenWindowDisplayOp, StopWithoutStartIsANoOp) {
  FullscreenWindowDisplayOp op;
  op.stop();
}

TEST(FullscreenWindowDisplayOp, AHalfSpecifiedResolutionFailsStartBeforeOpeningAWindow) {
  FullscreenWindowDisplayOp op{"", 1920U, 0U};
  try {
    op.start();
    FAIL() << "start() accepted a width without a height";
  } catch (const holoscan::RuntimeError& error) {
    EXPECT_EQ(error.code(), holoscan::ErrorCode::kInvalidArgument);
    EXPECT_NE(std::string(error.what()).find("1920x0"), std::string::npos) << error.what();
  }
  op.stop();  // stop() after a failed start() is a no-op
}

TEST(FullscreenWindowDisplayOp, EachArrivingFrameDrivesOneActivation) {
  holoscan::Graph graph{"fullscreen-window-display-contract"};
  const auto source = graph.op<ImageSource>("source");
  const auto display = graph.op<FullscreenWindowDisplayOp>("display");
  graph.add_flow(source->frame,
                 display->input,
                 holoscan::ConnectionOptions{.queue_policy = holoscan::QueuePolicy::kDropOldest,
                                             .queue_depth = 1U});
  graph.partition("display").add(display);
  graph.auto_partition_remaining();
  graph.set_default_clock(graph.add_clock<holoscan::RealtimeClock>("clock"));
  holoscan::CompileOptions options;
  options.deployment.bind_tensor_output_device(holoscan::TensorOutputDevicePlacement{
      .operator_path = "source", .output_port = "frame", .device = holoscan::DeviceId{0}});
  const holoscan::ExecutionPlan plan = holoscan::compile(graph, options);
  ASSERT_TRUE(plan.ok()) << plan.json();

  const auto ports = plan.ports();
  const auto input = std::find_if(ports.begin(), ports.end(), [](const auto& port) {
    return port.direction == holoscan::PortDirection::kInput && port.local_name == "input";
  });
  ASSERT_NE(input, ports.end());
  const auto triggers = plan.temporal_triggers();
  const auto trigger = std::find_if(triggers.begin(), triggers.end(), [&](const auto& record) {
    return record.trigger_input == input->id;
  });
  ASSERT_NE(trigger, triggers.end());
  EXPECT_EQ(trigger->kind, holoscan::TemporalRecordTriggerKind::kEach);
}

TEST(FullscreenWindowDisplayOp, RegistryRowReplaysConstructorArguments) {
  ASSERT_TRUE(register_fullscreen_window_display_operator_catalog().has_value());
  const auto row = authoring::authoring_registry().operator_type(kRowName);
  ASSERT_TRUE(row.has_value()) << row.error().message;
  EXPECT_EQ(row->get().parameter_introspection,
            authoring::OperatorParameterIntrospection::kConstructorReplay);

  holoscan::Graph graph{"fullscreen-window-display-registry"};
  const std::array assignments{
      ParameterAssignment{"display_name", ParameterValue::from(std::string_view{"DP-2"})},
      ParameterAssignment{"width", ParameterValue::from(std::uint64_t{1920})},
      ParameterAssignment{"height", ParameterValue::from(std::uint64_t{1080})},
      ParameterAssignment{"refresh_hz", ParameterValue::from(std::uint64_t{240})},
      ParameterAssignment{"present_mode", ParameterValue::from(std::string_view{"fifo"})},
  };
  const auto added = row->get().add_to_graph_from_assignments(graph, "configured", assignments);
  ASSERT_TRUE(added.has_value()) << added.error().message;
  const auto configured = graph.handle<FullscreenWindowDisplayOp>("configured");
  EXPECT_EQ(configured->display_name(), "DP-2");
  EXPECT_EQ(configured->width(), 1920U);
  EXPECT_EQ(configured->height(), 1080U);
  EXPECT_EQ(configured->refresh_hz(), 240U);
  EXPECT_EQ(configured->present_mode(), PresentMode::kFIFO);

  // No assignments: the defaults, as for FullscreenWindowDisplayOp{}.
  const auto defaulted = row->get().add_to_graph_from_assignments(graph, "defaulted", {});
  ASSERT_TRUE(defaulted.has_value()) << defaulted.error().message;
  const auto defaults = graph.handle<FullscreenWindowDisplayOp>("defaulted");
  EXPECT_EQ(defaults->display_name(), "");
  EXPECT_EQ(defaults->width(), 0U);
  EXPECT_EQ(defaults->height(), 0U);
  EXPECT_EQ(defaults->refresh_hz(), 0U);
  EXPECT_EQ(defaults->present_mode(), PresentMode::kAuto);
}

TEST(FullscreenWindowDisplayOp, RegistryRowRejectsUnknownParametersAndLabels) {
  const auto row = authoring::authoring_registry().operator_type(kRowName);
  ASSERT_TRUE(row.has_value()) << row.error().message;
  holoscan::Graph graph{"fullscreen-window-display-registry-errors"};

  const std::array unknown{
      ParameterAssignment{"title", ParameterValue::from(std::string_view{"Camera"})},
  };
  EXPECT_FALSE(row->get().add_to_graph_from_assignments(graph, "unknown", unknown).has_value());

  const std::array bad_label{
      ParameterAssignment{"present_mode", ParameterValue::from(std::string_view{"vsync"})},
  };
  EXPECT_FALSE(row->get().add_to_graph_from_assignments(graph, "bad_label", bad_label).has_value());
}

}  // namespace
}  // namespace holoscan::visualization

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
