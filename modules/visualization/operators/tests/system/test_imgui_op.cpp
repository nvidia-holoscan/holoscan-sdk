// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// ImGuiOp as an application sees it, linked against its own DSO (not HolovizOp's): construction
// with and without an overlay, and the compiled temporal contract (OnEach on "input"). ImGuiOp is
// C++ only, so it has no registry row to check. None of these open a window, so they run without a
// display, window system, or GPU.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <string>

#include <gtest/gtest.h>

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
#include <holoscan/visualization/imgui_op.hpp>

namespace holoscan::visualization {
namespace {

using namespace std::chrono_literals;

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

TEST(ImGuiOp, IsDefaultConstructible) {
  const ImGuiOp op;
  EXPECT_FALSE(op.has_overlay());
  EXPECT_EQ(op.title(), "Holoscan");
  EXPECT_EQ(op.width(), 0U);
  EXPECT_EQ(op.height(), 0U);
  EXPECT_EQ(op.present_mode(), PresentMode::kAuto);
}

TEST(ImGuiOp, KeepsTheOverlayAndWindowSettings) {
  int calls = 0;
  const ImGuiOp op{[&](const holoscan::schema::ImageT&) { ++calls; },
                   "Camera",
                   640U,
                   480U,
                   PresentMode::kImmediate};
  EXPECT_TRUE(op.has_overlay());
  EXPECT_EQ(op.title(), "Camera");
  EXPECT_EQ(op.width(), 640U);
  EXPECT_EQ(op.height(), 480U);
  EXPECT_EQ(op.present_mode(), PresentMode::kImmediate);
  EXPECT_EQ(calls, 0);  // nothing runs before start()
}

TEST(ImGuiOp, StopWithoutStartIsANoOp) {
  ImGuiOp op;
  op.stop();
}

TEST(ImGuiOp, EachArrivingFrameDrivesOneActivation) {
  holoscan::Graph graph{"imgui-contract"};
  const auto source = graph.op<ImageSource>("source");
  const auto window = graph.op<ImGuiOp>("window");
  graph.add_flow(source->frame,
                 window->input,
                 holoscan::ConnectionOptions{.queue_policy = holoscan::QueuePolicy::kDropOldest,
                                             .queue_depth = 1U});
  graph.partition("window").add(window);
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

}  // namespace
}  // namespace holoscan::visualization

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
