// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <chrono>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>

#include <gtest/gtest.h>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/errors.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/tensor_contract.hpp>
#include <holoscan/time/realtime_clock.hpp>
#include <holoscan/visualization/compositor_op.hpp>
#include <holoscan/visualization/direct_display_op.hpp>
#include <holoscan/visualization/fullscreen_window_display_op.hpp>
#include <holoscan/visualization/imgui_op.hpp>
#include <holoscan/visualization/window_display_op.hpp>

namespace holoscan::visualization {
namespace {

constexpr DLDataType kU8{kDLUInt, 8U, 1U};
constexpr DLDataType kU16{kDLUInt, 16U, 1U};
constexpr DLDataType kF32{kDLFloat, 32U, 1U};

class ContractSource final : public Operator<> {
 public:
  ContractSource(std::optional<DLDataType> dtype, std::uint32_t rank, MemoryKind memory,
                 std::optional<schema::ImageEncoding> encoding)
      : dtype_(dtype), rank_(rank), memory_(memory), encoding_(encoding) {}

  void setup(OperatorSpec& spec) override {
    auto& output =
        spec.output(frame, "frame")
            .produces_tensor(TensorOutputSpec{
                .representation = {.memory_kind = memory_, .dtype = dtype_, .rank = rank_},
                .bounds = tensor_bounds(std::uint64_t{4096U}),
                .storage = TensorOutputStorage::kRuntimePool,
            });
    if (encoding_) {
      output.produces_field(schema::ImageFields::encoding, {*encoding_});
    }
  }
  Contract contract() const override {
    Contract result;
    result.trigger(OnClock{.period = std::chrono::milliseconds{16}});
    return result;
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }
  Output<schema::ImageT> frame;

 private:
  std::optional<DLDataType> dtype_;
  std::uint32_t rank_;
  MemoryKind memory_;
  std::optional<schema::ImageEncoding> encoding_;
};

template <typename Display>
std::string outcome(std::optional<DLDataType> dtype, std::uint32_t rank,
                    MemoryKind memory = MemoryKind::kCudaDevice,
                    MissingEvidencePolicy policy = MissingEvidencePolicy::kReject,
                    std::optional<schema::ImageEncoding> encoding = schema::ImageEncoding_RGBA8,
                    MissingEvidencePolicy field_policy = MissingEvidencePolicy::kWarn) {
  Graph graph{"display-input-contract"};
  auto source = graph.op<ContractSource>("source", dtype, rank, memory, encoding);
  auto display = graph.op<Display>("display");
  try {
    graph.add_flow(source->frame, display->input);
  } catch (const RuntimeError& error) {
    const std::string message{error.what()};
    if (message.find("GRAPH_TENSOR_LAYOUT_EDGE_CONFLICT") != std::string::npos) {
      return "GRAPH_TENSOR_LAYOUT_EDGE_CONFLICT";
    }
    if (message.find("GRAPH_FIELD_EDGE_CONFLICT") != std::string::npos) {
      return "GRAPH_FIELD_EDGE_CONFLICT";
    }
    return message;
  }
  graph.partition("display").add(display);
  graph.auto_partition_remaining();
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  CompileOptions options;
  options.missing_tensor_evidence = policy;
  options.missing_field_evidence = field_policy;
  options.deployment.bind_tensor_output_device(holoscan::TensorOutputDevicePlacement{
      .operator_path = "source", .output_port = "frame", .device = holoscan::DeviceId{0}});
  const auto plan = compile(graph, options);
  for (const auto& diagnostic : plan.diagnostics()) {
    if (!plan.ok() || diagnostic.token == "PORT_CONTRACT_RELAXED") {
      return std::string{diagnostic.token};
    }
  }
  return plan.ok() ? "ok" : std::string{plan.json()};
}

template <typename T>
class DisplayTensorContract : public ::testing::Test {};
using Displays =
    ::testing::Types<DirectDisplayOp, WindowDisplayOp, FullscreenWindowDisplayOp, ImGuiOp>;
TYPED_TEST_SUITE(DisplayTensorContract, Displays);

// REQ: OPERATOR-075
TYPED_TEST(DisplayTensorContract, AcceptsThePresenterTensorForms) {
  for (const auto memory : {MemoryKind::kCudaDevice, MemoryKind::kCudaManaged}) {
    for (const auto rank : {1U, 2U, 3U, 4U}) {
      EXPECT_EQ(outcome<TypeParam>(kU8, rank, memory), "ok");
    }
    for (const auto rank : {2U, 3U}) {
      EXPECT_EQ(outcome<TypeParam>(kU16, rank, memory), "ok");
    }
  }
}

// REQ: OPERATOR-075
TYPED_TEST(DisplayTensorContract, RejectsIncompatibleTensorFacts) {
  EXPECT_EQ(outcome<TypeParam>(kF32, 3U), "GRAPH_TENSOR_LAYOUT_EDGE_CONFLICT");
  EXPECT_EQ(outcome<TypeParam>(kU16, 1U), "GRAPH_TENSOR_LAYOUT_EDGE_CONFLICT");
  EXPECT_EQ(outcome<TypeParam>(kU16, 4U), "GRAPH_TENSOR_LAYOUT_EDGE_CONFLICT");
  EXPECT_EQ(outcome<TypeParam>(kU8, 3U, MemoryKind::kHost), "GRAPH_TENSOR_LAYOUT_EDGE_CONFLICT");
}

// REQ: OPERATOR-075
TYPED_TEST(DisplayTensorContract, MissingEvidenceRequiresTheWarnPolicy) {
  EXPECT_EQ(outcome<TypeParam>(std::nullopt, 3U), "PORT_CONTRACT_UNRESOLVED");
  EXPECT_EQ(
      outcome<TypeParam>(std::nullopt, 3U, MemoryKind::kCudaDevice, MissingEvidencePolicy::kWarn),
      "PORT_CONTRACT_RELAXED");
}

// REQ: SCHEMA-022
TYPED_TEST(DisplayTensorContract, ChecksSupportedEncodings) {
  for (const auto encoding : {schema::ImageEncoding_MONO8,
                              schema::ImageEncoding_MONO16,
                              schema::ImageEncoding_RGB8,
                              schema::ImageEncoding_RGBA8,
                              schema::ImageEncoding_BGRA8,
                              schema::ImageEncoding_RGBA16,
                              schema::ImageEncoding_NV12,
                              schema::ImageEncoding_YUYV}) {
    EXPECT_EQ(outcome<TypeParam>(kU8,
                                 3U,
                                 MemoryKind::kCudaDevice,
                                 MissingEvidencePolicy::kReject,
                                 encoding,
                                 MissingEvidencePolicy::kReject),
              "ok");
  }
  for (const auto encoding : {schema::ImageEncoding_CUSTOM, schema::ImageEncoding_BGR8}) {
    EXPECT_EQ(outcome<TypeParam>(
                  kU8, 3U, MemoryKind::kCudaDevice, MissingEvidencePolicy::kReject, encoding),
              "GRAPH_FIELD_EDGE_CONFLICT");
  }
}

// REQ: SCHEMA-022
TYPED_TEST(DisplayTensorContract, MissingEncodingFollowsFieldPolicy) {
  EXPECT_EQ(outcome<TypeParam>(
                kU8, 3U, MemoryKind::kCudaDevice, MissingEvidencePolicy::kReject, std::nullopt),
            "PORT_CONTRACT_RELAXED");
  EXPECT_EQ(outcome<TypeParam>(kU8,
                               3U,
                               MemoryKind::kCudaDevice,
                               MissingEvidencePolicy::kReject,
                               std::nullopt,
                               MissingEvidencePolicy::kReject),
            "PORT_CONTRACT_UNRESOLVED");
}

// A composited frame reaches a display with every Tensor fact and its encoding proved, even when
// missing field evidence rejects.
// REQ: SCHEMA-022
TYPED_TEST(DisplayTensorContract, AcceptsTheCompositorOutputWithoutRelaxing) {
  Graph graph{"compositor-display-contract"};
  auto source = graph.op<ContractSource>(
      "source", kU8, 3U, MemoryKind::kCudaDevice, schema::ImageEncoding_RGBA8);
  auto compositor = graph.op<CompositorOp>("compositor", 1U);
  auto display = graph.op<TypeParam>("display");
  graph.add_flow(source->frame, compositor->input(0));
  graph.add_flow(compositor->output, display->input);
  graph.partition("display").add(display);
  graph.auto_partition_remaining();
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  CompileOptions options;
  options.missing_field_evidence = MissingEvidencePolicy::kReject;
  for (const auto& [path, port] : {std::pair{"source", "frame"}, {"compositor", "output"}}) {
    options.deployment.bind_tensor_output_device(holoscan::TensorOutputDevicePlacement{
        .operator_path = path, .output_port = port, .device = holoscan::DeviceId{0}});
  }
  const auto plan = compile(graph, options);
  ASSERT_TRUE(plan.ok()) << plan.json();
  for (const auto& diagnostic : plan.diagnostics()) {
    EXPECT_NE(diagnostic.token, "PORT_CONTRACT_RELAXED") << plan.json();
  }
}

}  // namespace
}  // namespace holoscan::visualization

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
