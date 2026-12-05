// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// HolovizOp's temporal contract as the compiler lowers it: a LayerTrigger becomes an OnEach
// trigger on the chosen layer's port with no selector on that port, every other layer is sampled
// by freshness (LatestWithin, ReuseLast for images), and a ClockTrigger keeps the fixed-period
// OnClock form. Compile-only — the operator is never started, so no window, adapter, or GPU is
// needed — plus the construction-time validation of the trigger and freshness parameters.

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>

#include <unistd.h>

#include <gtest/gtest.h>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/connection_options.hpp>
#include <holoscan/core/execution_plan.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/core/temporal_plan.hpp>
#include <holoscan/core/tensor_contract.hpp>
#include <holoscan/time/realtime_clock.hpp>
#include <holoscan/visualization/holoviz_op.hpp>

namespace holoscan::visualization {
namespace {

using namespace std::chrono_literals;

constexpr std::uint32_t kDim = 64;
constexpr std::chrono::nanoseconds kMaxInputAge = 100ms;

/// Clock-driven host Tensor source shaped for one HolovizOp layer kind; compute() never runs.
/// Feeds an image-kind layer, whose port is Input<schema::ImageT>. The contract test only cares
/// that an edge exists and is admitted, so the descriptor carries CUSTOM encoding: it states no
/// organization and is exempt from HolovizOp's encoding check against the declared format.
class ImageLayerSource final : public holoscan::Operator<> {
 public:
  ImageLayerSource(std::optional<DLDataType> dtype, std::uint32_t rank, std::uint64_t max_bytes,
                   std::optional<holoscan::schema::ImageEncoding> encoding =
                       holoscan::schema::ImageEncoding_CUSTOM)
      : dtype_(dtype), rank_(rank), max_bytes_(max_bytes), encoding_(encoding) {}

  void setup(holoscan::OperatorSpec& spec) override {
    auto& output = spec.output(frame, "frame");
    if (encoding_) {
      output.produces_field(holoscan::schema::ImageFields::encoding, {*encoding_});
    }
    output.max_emits_per_compute(1U)
        .produces_tensor(holoscan::TensorOutputSpec{
            .representation = {.memory_kind = holoscan::MemoryKind::kHost,
                               .dtype = dtype_,
                               .rank = rank_},
            .bounds = holoscan::tensor_bounds(max_bytes_),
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

 private:
  std::optional<DLDataType> dtype_;
  std::uint32_t rank_;
  std::uint64_t max_bytes_;
  std::optional<holoscan::schema::ImageEncoding> encoding_;
};

class LayerSource final : public holoscan::Operator<> {
 public:
  LayerSource(DLDataType dtype, std::uint32_t rank, std::uint64_t max_bytes)
      : dtype_(dtype), rank_(rank), max_bytes_(max_bytes) {}

  void setup(holoscan::OperatorSpec& spec) override {
    spec.output(frame, "frame")
        .max_emits_per_compute(1U)
        .produces_tensor(holoscan::TensorOutputSpec{
            .representation = {.memory_kind = holoscan::MemoryKind::kHost,
                               .dtype = dtype_,
                               .rank = rank_},
            .bounds = holoscan::tensor_bounds(max_bytes_),
            .storage = holoscan::TensorOutputStorage::kRuntimePool,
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

  holoscan::Output<holoscan::Tensor> frame;

 private:
  DLDataType dtype_;
  std::uint32_t rank_;
  std::uint64_t max_bytes_;
};

/// Two-layer stack: "video" (image, layer 0) over "overlay" (geometry, layer 1).
[[nodiscard]] LayerStack two_layer_stack() {
  LayerStack stack;
  stack.add_image_layer(
      "video",
      ImageLayerDesc{.format = ImageFormat::kR8G8B8A8Unorm, .max_width = kDim, .max_height = kDim});
  stack.add_geometry_layer(
      "overlay",
      GeometryLayerDesc{.topologies = {GeometryTopology::kRectangleList}, .max_primitives = 16});
  return stack;
}

/// Expect \p construct to throw a holoscan::RuntimeError with ErrorCode::kInvalidArgument whose
/// message contains \p expected.
template <typename Construct>
void expect_rejected(Construct&& construct, std::string_view expected) {
  try {
    std::forward<Construct>(construct)();
  } catch (const holoscan::RuntimeError& e) {
    EXPECT_EQ(e.code(), holoscan::ErrorCode::kInvalidArgument);
    EXPECT_NE(std::string_view{e.what()}.find(expected), std::string_view::npos)
        << "expected \"" << expected << "\" in: " << e.what();
    return;
  }
  ADD_FAILURE() << "expected a holoscan::RuntimeError containing \"" << expected << "\"";
}

/// Two-layer stack: "video" (image, layer 0) under "labels" (text, layer 1).
[[nodiscard]] LayerStack text_layer_stack() {
  LayerStack stack;
  stack.add_image_layer(
      "video",
      ImageLayerDesc{.format = ImageFormat::kR8G8B8A8Unorm, .max_width = kDim, .max_height = kDim});
  stack.add_text_layer("labels", TextLayerDesc{.max_glyphs = 64});
  return stack;
}

/// Compile a source -> HolovizOp graph for the given trigger, mirroring gray_scale_example's
/// composition (explicit display partition, drop-oldest depth-1 edges, RealtimeClock default).
[[nodiscard]] holoscan::ExecutionPlan compile_two_layer_graph(FrameTrigger trigger) {
  holoscan::Graph graph{"holoviz-op-contract"};
  const auto video = graph.op<ImageLayerSource>(
      "video_src", DLDataType{kDLUInt, 8U, 1U}, 3U, std::uint64_t{kDim} * kDim * 4U);
  const auto overlay = graph.op<LayerSource>(
      "overlay_src", DLDataType{kDLFloat, 32U, 1U}, 1U, std::uint64_t{16U * 4U * sizeof(float)});
  const auto viz =
      graph.op<HolovizOp>("holoviz",
                          two_layer_stack(),
                          WindowSinkDesc{.title = "contract"},
                          HolovizOpOptions{.trigger = trigger, .max_input_age = kMaxInputAge});
  const holoscan::ConnectionOptions mailbox{.queue_policy = holoscan::QueuePolicy::kDropOldest,
                                            .queue_depth = 1U};
  graph.add_flow(video->frame, viz->image_layer_input(0), mailbox);
  graph.add_flow(overlay->frame, viz->tensor_layer_input(1), mailbox);
  graph.partition("display").add(viz);
  graph.auto_partition_remaining();
  graph.set_default_clock(graph.add_clock<holoscan::RealtimeClock>("clock"));
  return holoscan::compile(
      graph,
      holoscan::CompileOptions{.missing_tensor_evidence = holoscan::MissingEvidencePolicy::kReject,
                               .missing_field_evidence = holoscan::MissingEvidencePolicy::kReject});
}

/// The two-layer graph wired without indices: the trigger edge through the ImageLayerHandle the
/// stack returned before it was moved into Graph::op, the side edge by layer name.
[[nodiscard]] holoscan::ExecutionPlan compile_two_layer_graph_by_handle_and_name(
    FrameTrigger trigger) {
  holoscan::Graph graph{"holoviz-op-contract-handles"};
  const auto video = graph.op<ImageLayerSource>(
      "video_src", DLDataType{kDLUInt, 8U, 1U}, 3U, std::uint64_t{kDim} * kDim * 4U);
  const auto overlay = graph.op<LayerSource>(
      "overlay_src", DLDataType{kDLFloat, 32U, 1U}, 1U, std::uint64_t{16U * 4U * sizeof(float)});
  LayerStack stack;
  const ImageLayerHandle video_layer = stack.add_image_layer(
      "video",
      ImageLayerDesc{.format = ImageFormat::kR8G8B8A8Unorm, .max_width = kDim, .max_height = kDim});
  stack.add_geometry_layer(
      "overlay",
      GeometryLayerDesc{.topologies = {GeometryTopology::kRectangleList}, .max_primitives = 16});
  const auto viz =
      graph.op<HolovizOp>("holoviz",
                          std::move(stack),
                          WindowSinkDesc{.title = "contract"},
                          HolovizOpOptions{.trigger = trigger, .max_input_age = kMaxInputAge});
  const holoscan::ConnectionOptions mailbox{.queue_policy = holoscan::QueuePolicy::kDropOldest,
                                            .queue_depth = 1U};
  graph.add_flow(video->frame, viz->image_layer_input(video_layer), mailbox);
  graph.add_flow(overlay->frame, viz->tensor_layer_input("overlay"), mailbox);
  graph.partition("display").add(viz);
  graph.auto_partition_remaining();
  graph.set_default_clock(graph.add_clock<holoscan::RealtimeClock>("clock"));
  return holoscan::compile(graph);
}

/// Four layers in an order that separates declared index from physical slot: geometry (0),
/// image (1), geometry (2), image (3). The second image layer is the second image-kind slot even
/// though it is the fourth declared layer.
[[nodiscard]] LayerStack mixed_order_stack() {
  LayerStack stack;
  stack.add_geometry_layer(
      "boxes",
      GeometryLayerDesc{.topologies = {GeometryTopology::kRectangleList}, .max_primitives = 16});
  stack.add_image_layer(
      "video",
      ImageLayerDesc{.format = ImageFormat::kR8G8B8A8Unorm, .max_width = kDim, .max_height = kDim});
  stack.add_geometry_layer(
      "marks",
      GeometryLayerDesc{.topologies = {GeometryTopology::kCrossList}, .max_primitives = 8});
  stack.add_image_layer(
      "inset",
      ImageLayerDesc{.format = ImageFormat::kR8Unorm, .max_width = kDim, .max_height = kDim});
  return stack;
}

/// Compile the mixed-order stack with every edge wired through the public declared-index
/// accessors, the way an application does it.
[[nodiscard]] holoscan::ExecutionPlan compile_mixed_order_graph(FrameTrigger trigger) {
  holoscan::Graph graph{"holoviz-op-mixed-order"};
  const auto boxes = graph.op<LayerSource>(
      "boxes_src", DLDataType{kDLFloat, 32U, 1U}, 1U, std::uint64_t{16U * 4U * sizeof(float)});
  const auto video = graph.op<ImageLayerSource>(
      "video_src", DLDataType{kDLUInt, 8U, 1U}, 3U, std::uint64_t{kDim} * kDim * 4U);
  const auto marks = graph.op<LayerSource>(
      "marks_src", DLDataType{kDLFloat, 32U, 1U}, 1U, std::uint64_t{8U * 3U * sizeof(float)});
  const auto inset = graph.op<ImageLayerSource>(
      "inset_src", DLDataType{kDLUInt, 8U, 1U}, 2U, std::uint64_t{kDim} * kDim);
  const auto viz =
      graph.op<HolovizOp>("holoviz",
                          mixed_order_stack(),
                          WindowSinkDesc{.title = "mixed"},
                          HolovizOpOptions{.trigger = trigger, .max_input_age = kMaxInputAge});
  const holoscan::ConnectionOptions mailbox{.queue_policy = holoscan::QueuePolicy::kDropOldest,
                                            .queue_depth = 1U};
  graph.add_flow(boxes->frame, viz->tensor_layer_input(0), mailbox);
  graph.add_flow(video->frame, viz->image_layer_input(1), mailbox);
  graph.add_flow(marks->frame, viz->tensor_layer_input(2), mailbox);
  graph.add_flow(inset->frame, viz->image_layer_input(3), mailbox);
  graph.partition("display").add(viz);
  graph.auto_partition_remaining();
  graph.set_default_clock(graph.add_clock<holoscan::RealtimeClock>("clock"));
  return holoscan::compile(
      graph,
      holoscan::CompileOptions{.missing_tensor_evidence = holoscan::MissingEvidencePolicy::kReject,
                               .missing_field_evidence = holoscan::MissingEvidencePolicy::kReject});
}

/// A stack of \p count layers of one kind, every port wired through the matching public accessor.
[[nodiscard]] holoscan::ExecutionPlan compile_uniform_graph(std::size_t count, bool image_kind) {
  holoscan::Graph graph{"holoviz-op-uniform"};
  LayerStack stack;
  for (std::size_t i = 0; i < count; ++i) {
    const std::string name = "layer" + std::to_string(i);
    if (image_kind) {
      stack.add_image_layer(
          name,
          ImageLayerDesc{
              .format = ImageFormat::kR8G8B8A8Unorm, .max_width = kDim, .max_height = kDim});
    } else {
      stack.add_geometry_layer(
          name,
          GeometryLayerDesc{.topologies = {GeometryTopology::kLineList}, .max_primitives = 4});
    }
  }
  const auto viz = graph.op<HolovizOp>("holoviz",
                                       std::move(stack),
                                       WindowSinkDesc{.title = "uniform"},
                                       HolovizOpOptions{.trigger = ClockTrigger{20ms}});
  for (std::size_t i = 0; i < count; ++i) {
    const std::string name = "src" + std::to_string(i);
    if (image_kind) {
      const auto source = graph.op<ImageLayerSource>(
          name, DLDataType{kDLUInt, 8U, 1U}, 3U, std::uint64_t{kDim} * kDim * 4U);
      graph.add_flow(source->frame, viz->image_layer_input(i));
    } else {
      const auto source = graph.op<LayerSource>(
          name, DLDataType{kDLFloat, 32U, 1U}, 1U, std::uint64_t{4U * 4U * sizeof(float)});
      graph.add_flow(source->frame, viz->tensor_layer_input(i));
    }
  }
  graph.partition("display").add(viz);
  graph.auto_partition_remaining();
  graph.set_default_clock(graph.add_clock<holoscan::RealtimeClock>("clock"));
  return holoscan::compile(
      graph,
      holoscan::CompileOptions{.missing_tensor_evidence = holoscan::MissingEvidencePolicy::kReject,
                               .missing_field_evidence = holoscan::MissingEvidencePolicy::kReject});
}

/// Same graph shape over text_layer_stack(): the text source emits uint8 {N, 16 + L} records.
[[nodiscard]] holoscan::ExecutionPlan compile_text_layer_graph(FrameTrigger trigger) {
  holoscan::Graph graph{"holoviz-op-text-contract"};
  const auto video = graph.op<ImageLayerSource>(
      "video_src", DLDataType{kDLUInt, 8U, 1U}, 3U, std::uint64_t{kDim} * kDim * 4U);
  const auto labels = graph.op<LayerSource>(
      "labels_src", DLDataType{kDLUInt, 8U, 1U}, 2U, std::uint64_t{4U * (16U + 32U)});
  const auto viz =
      graph.op<HolovizOp>("holoviz",
                          text_layer_stack(),
                          WindowSinkDesc{.title = "contract"},
                          HolovizOpOptions{.trigger = trigger, .max_input_age = kMaxInputAge});
  const holoscan::ConnectionOptions mailbox{.queue_policy = holoscan::QueuePolicy::kDropOldest,
                                            .queue_depth = 1U};
  graph.add_flow(video->frame, viz->image_layer_input(0), mailbox);
  graph.add_flow(labels->frame, viz->tensor_layer_input(1), mailbox);
  graph.partition("display").add(viz);
  graph.auto_partition_remaining();
  graph.set_default_clock(graph.add_clock<holoscan::RealtimeClock>("clock"));
  return holoscan::compile(
      graph,
      holoscan::CompileOptions{.missing_tensor_evidence = holoscan::MissingEvidencePolicy::kReject,
                               .missing_field_evidence = holoscan::MissingEvidencePolicy::kReject});
}

/// Plan-local identity of the input port named \p name (layer port names are unique here).
[[nodiscard]] holoscan::PortId input_port(const holoscan::ExecutionPlan& plan,
                                          std::string_view name) {
  const auto ports = plan.ports();
  const auto it = std::find_if(ports.begin(), ports.end(), [&](const auto& port) {
    return port.direction == holoscan::PortDirection::kInput && port.local_name == name;
  });
  return it == ports.end() ? holoscan::PortId{} : it->id;
}

[[nodiscard]] std::optional<holoscan::TemporalTriggerPlanRecord> trigger_declaring(
    const holoscan::ExecutionPlan& plan, holoscan::PortId input) {
  for (const auto& record : plan.temporal_triggers()) {
    if (record.trigger_input == input ||
        std::find(record.declared_inputs.begin(), record.declared_inputs.end(), input) !=
            record.declared_inputs.end()) {
      return record;
    }
  }
  return std::nullopt;
}

[[nodiscard]] std::optional<holoscan::InputSelectionPlanRecord> selection_for(
    const holoscan::ExecutionPlan& plan, holoscan::PortId input) {
  for (const auto& record : plan.input_selections()) {
    if (record.input == input) {
      return record;
    }
  }
  return std::nullopt;
}

TEST(HolovizOpContract, LayerTriggerLowersToOnEachOnTheTriggerLayer) {
  const auto plan = compile_two_layer_graph(LayerTrigger{0});
  ASSERT_TRUE(plan.ok()) << plan.json();

  const auto video = input_port(plan, "video");
  const auto overlay = input_port(plan, "overlay");
  ASSERT_TRUE(video);
  ASSERT_TRUE(overlay);

  const auto trigger = trigger_declaring(plan, video);
  if (!trigger.has_value()) {
    FAIL() << "Expected trigger to contain a value.";
  }
  EXPECT_EQ(trigger->kind, holoscan::TemporalRecordTriggerKind::kEach);
  EXPECT_EQ(trigger->trigger_input, video);
  EXPECT_EQ(trigger->period_ns, 0);
  EXPECT_NE(std::find(trigger->presence_guaranteed_inputs.begin(),
                      trigger->presence_guaranteed_inputs.end(),
                      video),
            trigger->presence_guaranteed_inputs.end());

  // The OnEach driver carries no selector; the side layer is sampled by freshness and skipped
  // (SafeDefault) when nothing fresh exists, because it is a geometry layer.
  EXPECT_FALSE(selection_for(plan, video).has_value());
  const auto side = selection_for(plan, overlay);
  if (!side.has_value()) {
    FAIL() << "Expected side to contain a value.";
  }
  EXPECT_EQ(side->selector, holoscan::InputSelectorKind::kLatestWithin);
  EXPECT_EQ(side->max_age_ns, kMaxInputAge.count());
  EXPECT_EQ(side->missing, holoscan::TemporalRecordMissingKind::kSafeDefault);
}

TEST(HolovizOpContract, LayerTriggerMayNameAnyDeclaredLayer) {
  const auto plan = compile_two_layer_graph(LayerTrigger{1});
  ASSERT_TRUE(plan.ok()) << plan.json();

  const auto video = input_port(plan, "video");
  const auto overlay = input_port(plan, "overlay");
  ASSERT_TRUE(video);
  ASSERT_TRUE(overlay);
  const auto trigger = trigger_declaring(plan, overlay);
  if (!trigger.has_value()) {
    FAIL() << "Expected trigger to contain a value.";
  }
  EXPECT_EQ(trigger->kind, holoscan::TemporalRecordTriggerKind::kEach);
  EXPECT_EQ(trigger->trigger_input, overlay);

  // The image layer is now a side input: freshest within the bound, holding its last sample for
  // the same bound when nothing new arrived.
  EXPECT_FALSE(selection_for(plan, overlay).has_value());
  const auto side = selection_for(plan, video);
  if (!side.has_value()) {
    FAIL() << "Expected side to contain a value.";
  }
  EXPECT_EQ(side->selector, holoscan::InputSelectorKind::kLatestWithin);
  EXPECT_EQ(side->max_age_ns, kMaxInputAge.count());
  EXPECT_EQ(side->missing, holoscan::TemporalRecordMissingKind::kReuseLast);
  EXPECT_EQ(side->reuse_max_age_ns, kMaxInputAge.count());
}

TEST(HolovizOpContract, ClockTriggerLowersToOnClockWithEveryLayerSelected) {
  const auto plan = compile_two_layer_graph(ClockTrigger{20ms});
  ASSERT_TRUE(plan.ok()) << plan.json();

  const auto video = input_port(plan, "video");
  const auto overlay = input_port(plan, "overlay");
  ASSERT_TRUE(video);
  ASSERT_TRUE(overlay);
  const auto trigger = trigger_declaring(plan, video);
  if (!trigger.has_value()) {
    FAIL() << "Expected trigger to contain a value.";
  }
  EXPECT_EQ(trigger->kind, holoscan::TemporalRecordTriggerKind::kClock);
  EXPECT_FALSE(trigger->trigger_input);
  EXPECT_EQ(trigger->period_ns, std::chrono::nanoseconds{20ms}.count());

  const auto image = selection_for(plan, video);
  if (!image.has_value()) {
    FAIL() << "Expected image to contain a value.";
  }
  EXPECT_EQ(image->selector, holoscan::InputSelectorKind::kLatestWithin);
  EXPECT_EQ(image->missing, holoscan::TemporalRecordMissingKind::kReuseLast);
  const auto geometry = selection_for(plan, overlay);
  if (!geometry.has_value()) {
    FAIL() << "Expected geometry to contain a value.";
  }
  EXPECT_EQ(geometry->selector, holoscan::InputSelectorKind::kLatestWithin);
  EXPECT_EQ(geometry->missing, holoscan::TemporalRecordMissingKind::kSafeDefault);
}

// The declared-index accessors resolve through the kind pools: a geometry layer declared first
// must not shift the image layers' slots, and a LayerTrigger on an image layer must lower to
// OnEach on that layer's Input<schema::ImageT> port.
TEST(HolovizOpContract, MixedOrderStackWiresThroughPublicAccessors) {
  const auto plan = compile_mixed_order_graph(LayerTrigger{1});
  ASSERT_TRUE(plan.ok()) << plan.json();

  const auto boxes = input_port(plan, "boxes");
  const auto video = input_port(plan, "video");
  const auto marks = input_port(plan, "marks");
  const auto inset = input_port(plan, "inset");
  ASSERT_TRUE(boxes);
  ASSERT_TRUE(video);
  ASSERT_TRUE(marks);
  ASSERT_TRUE(inset);

  const auto trigger = trigger_declaring(plan, video);
  if (!trigger.has_value()) {
    FAIL() << "Expected trigger to contain a value.";
  }
  EXPECT_EQ(trigger->kind, holoscan::TemporalRecordTriggerKind::kEach);
  EXPECT_EQ(trigger->trigger_input, video);
  EXPECT_FALSE(selection_for(plan, video).has_value());

  const auto other_image = selection_for(plan, inset);
  if (!other_image.has_value()) {
    FAIL() << "Expected other_image to contain a value.";
  }
  EXPECT_EQ(other_image->selector, holoscan::InputSelectorKind::kLatestWithin);
  EXPECT_EQ(other_image->missing, holoscan::TemporalRecordMissingKind::kReuseLast);
  for (const auto geometry_port : {boxes, marks}) {
    const auto geometry = selection_for(plan, geometry_port);
    if (!geometry.has_value()) {
      FAIL() << "Expected geometry to contain a value.";
    }
    EXPECT_EQ(geometry->selector, holoscan::InputSelectorKind::kLatestWithin);
    EXPECT_EQ(geometry->missing, holoscan::TemporalRecordMissingKind::kSafeDefault);
  }
}

// Any kind mix of up to kMaxLayerPorts layers is legal: eight image layers and eight geometry
// layers both compile with every port bound through the public accessors.
TEST(HolovizOpContract, EveryLegalPartitionOfTheLayerBudgetCompiles) {
  const auto all_images = compile_uniform_graph(kMaxLayerPorts, true);
  EXPECT_TRUE(all_images.ok()) << all_images.json();
  const auto all_geometry = compile_uniform_graph(kMaxLayerPorts, false);
  EXPECT_TRUE(all_geometry.ok()) << all_geometry.json();
}

// A text layer is a side layer like geometry: freshest within the bound, skipped (SafeDefault,
// no hold-last) when nothing fresh exists — and it may itself be the LayerTrigger. The port's
// typed contract (host uint8 rank 2) must accept a matching producer at compile time.
TEST(HolovizOpContract, TextLayerIsSampledByFreshnessAndMayBeTheTrigger) {
  const auto plan = compile_text_layer_graph(LayerTrigger{0});
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto labels = input_port(plan, "labels");
  ASSERT_TRUE(labels);
  const auto side = selection_for(plan, labels);
  if (!side.has_value()) {
    FAIL() << "Expected side to contain a value.";
  }
  EXPECT_EQ(side->selector, holoscan::InputSelectorKind::kLatestWithin);
  EXPECT_EQ(side->max_age_ns, kMaxInputAge.count());
  EXPECT_EQ(side->missing, holoscan::TemporalRecordMissingKind::kSafeDefault);

  const auto text_driven = compile_text_layer_graph(LayerTrigger{1});
  ASSERT_TRUE(text_driven.ok()) << text_driven.json();
  const auto trigger_port = input_port(text_driven, "labels");
  ASSERT_TRUE(trigger_port);
  const auto trigger = trigger_declaring(text_driven, trigger_port);
  if (!trigger.has_value()) {
    FAIL() << "Expected trigger to contain a value.";
  }
  EXPECT_EQ(trigger->kind, holoscan::TemporalRecordTriggerKind::kEach);
  EXPECT_EQ(trigger->trigger_input, trigger_port);
  EXPECT_FALSE(selection_for(text_driven, trigger_port).has_value());
}

TEST(HolovizOpContract, EmptyStackCompilesWithClockTrigger) {
  holoscan::Graph graph{"holoviz-op-empty"};
  (void)graph.op<HolovizOp>("holoviz",
                            LayerStack{},
                            WindowSinkDesc{.title = "empty"},
                            HolovizOpOptions{.trigger = ClockTrigger{}});
  graph.set_default_clock(graph.add_clock<holoscan::RealtimeClock>("clock"));
  const auto plan = holoscan::compile(
      graph,
      holoscan::CompileOptions{.missing_tensor_evidence = holoscan::MissingEvidencePolicy::kReject,
                               .missing_field_evidence = holoscan::MissingEvidencePolicy::kReject});
  EXPECT_TRUE(plan.ok()) << plan.json();
}

// Handle- and name-based wiring are spellings of the same ports: on the mixed-order stack every
// handle and every name resolves to the very port object the declared-index accessor returns,
// including the const overloads, so the pool-slot translation is shared rather than duplicated.
// A handle picks its accessor at compile time: each kind-specific accessor rejects the other
// kind's handle.
template <typename Handle>
concept ImageAccessorTakes =
    requires(HolovizOp& op, Handle handle) { op.image_layer_input(handle); };
template <typename Handle>
concept TensorAccessorTakes =
    requires(HolovizOp& op, Handle handle) { op.tensor_layer_input(handle); };
static_assert(ImageAccessorTakes<ImageLayerHandle> && !ImageAccessorTakes<TensorLayerHandle>);
static_assert(TensorAccessorTakes<TensorLayerHandle> && !TensorAccessorTakes<ImageLayerHandle>);

TEST(HolovizOpContract, HandleAndNameAccessorsAliasTheIndexAccessors) {
  LayerStack stack;
  const TensorLayerHandle boxes = stack.add_geometry_layer(
      "boxes",
      GeometryLayerDesc{.topologies = {GeometryTopology::kRectangleList}, .max_primitives = 16});
  const ImageLayerHandle video = stack.add_image_layer(
      "video",
      ImageLayerDesc{.format = ImageFormat::kR8G8B8A8Unorm, .max_width = kDim, .max_height = kDim});
  const TensorLayerHandle marks = stack.add_geometry_layer(
      "marks",
      GeometryLayerDesc{.topologies = {GeometryTopology::kCrossList}, .max_primitives = 8});
  const ImageLayerHandle inset = stack.add_image_layer(
      "inset",
      ImageLayerDesc{.format = ImageFormat::kR8Unorm, .max_width = kDim, .max_height = kDim});

  // Move the stack in, as an application does; the handles were taken before the move.
  HolovizOp op{std::move(stack),
               WindowSinkDesc{.title = "alias"},
               HolovizOpOptions{.trigger = LayerTrigger{video}}};
  const HolovizOp& const_op = op;

  EXPECT_EQ(&op.tensor_layer_input(boxes), &op.tensor_layer_input(0));
  EXPECT_EQ(&op.image_layer_input(video), &op.image_layer_input(1));
  EXPECT_EQ(&op.tensor_layer_input(marks), &op.tensor_layer_input(2));
  EXPECT_EQ(&op.image_layer_input(inset), &op.image_layer_input(3));

  EXPECT_EQ(&op.tensor_layer_input("boxes"), &op.tensor_layer_input(0));
  EXPECT_EQ(&op.image_layer_input("video"), &op.image_layer_input(1));
  EXPECT_EQ(&op.tensor_layer_input("marks"), &op.tensor_layer_input(2));
  EXPECT_EQ(&op.image_layer_input("inset"), &op.image_layer_input(3));
  const std::string inset_name = "inset";  // std::string converts to the string_view overload
  EXPECT_EQ(&op.image_layer_input(inset_name), &op.image_layer_input(3));

  EXPECT_EQ(&const_op.image_layer_input(video), &op.image_layer_input(video));
  EXPECT_EQ(&const_op.image_layer_input("video"), &op.image_layer_input(video));
  EXPECT_EQ(&const_op.tensor_layer_input("marks"), &op.tensor_layer_input(marks));

  // Two distinct image layers land on distinct ports, as do two distinct tensor layers.
  EXPECT_NE(&op.image_layer_input(video), &op.image_layer_input(inset));
  EXPECT_NE(&op.tensor_layer_input(boxes), &op.tensor_layer_input(marks));

  // A LayerTrigger built from a handle names that layer's declared index.
  ASSERT_TRUE(std::holds_alternative<LayerTrigger>(op.trigger()));
  EXPECT_EQ(op.trigger_layer(), std::optional<std::size_t>{1U});
}

// A graph wired by handle and by name compiles to the same temporal plan as the index-wired one:
// the OnEach driver sits on the handle-wired image port and the name-wired geometry port is the
// freshness-sampled side input.
TEST(HolovizOpContract, HandleAndNameWiringCompilesLikeIndexWiring) {
  const auto by_index = compile_two_layer_graph(LayerTrigger{0});
  const auto by_handle = compile_two_layer_graph_by_handle_and_name(LayerTrigger{0});
  ASSERT_TRUE(by_index.ok()) << by_index.json();
  ASSERT_TRUE(by_handle.ok()) << by_handle.json();

  for (const auto* plan : {&by_index, &by_handle}) {
    const auto video = input_port(*plan, "video");
    const auto overlay = input_port(*plan, "overlay");
    ASSERT_TRUE(video);
    ASSERT_TRUE(overlay);
    const auto trigger = trigger_declaring(*plan, video);
    ASSERT_TRUE(trigger.has_value());
    EXPECT_EQ(trigger->kind, holoscan::TemporalRecordTriggerKind::kEach);
    EXPECT_EQ(trigger->trigger_input, video);
    EXPECT_FALSE(selection_for(*plan, video).has_value());
    const auto side = selection_for(*plan, overlay);
    ASSERT_TRUE(side.has_value());
    EXPECT_EQ(side->selector, holoscan::InputSelectorKind::kLatestWithin);
    EXPECT_EQ(side->max_age_ns, kMaxInputAge.count());
    EXPECT_EQ(side->missing, holoscan::TemporalRecordMissingKind::kSafeDefault);
  }
  EXPECT_EQ(by_index.temporal_triggers().size(), by_handle.temporal_triggers().size());
  EXPECT_EQ(by_index.input_selections().size(), by_handle.input_selections().size());
}

TEST(HolovizOpContract, TriggerAccessorReturnsTheConstructedTrigger) {
  const HolovizOp layer_op{two_layer_stack(),
                           WindowSinkDesc{.title = "t"},
                           HolovizOpOptions{.trigger = LayerTrigger{1}}};
  ASSERT_TRUE(std::holds_alternative<LayerTrigger>(layer_op.trigger()));
  EXPECT_EQ(layer_op.trigger_layer(), std::optional<std::size_t>{1U});
  // A trigger may also name its layer; it resolves to the same declared index.
  const HolovizOp named_op{two_layer_stack(),
                           WindowSinkDesc{.title = "t"},
                           HolovizOpOptions{.trigger = LayerTrigger{"overlay"}}};
  EXPECT_EQ(named_op.trigger_layer(), std::optional<std::size_t>{1U});
  // trigger() reports the resolved index, as it did in HSDK 5.0.
  EXPECT_EQ(std::get<LayerTrigger>(named_op.trigger()).layer, 1U);
  // It reports only the index: a stack that has no "overlay" layer still accepts it.
  LayerStack renamed;
  renamed.add_image_layer(
      "video",
      ImageLayerDesc{.format = ImageFormat::kR8Unorm, .max_width = kDim, .max_height = kDim});
  renamed.add_text_layer("labels", TextLayerDesc{.max_glyphs = 8});
  const HolovizOp reused_op{std::move(renamed),
                            WindowSinkDesc{.title = "t"},
                            HolovizOpOptions{.trigger = named_op.trigger()}};
  EXPECT_EQ(reused_op.trigger_layer(), std::optional<std::size_t>{1U});

  const HolovizOp clock_op{
      LayerStack{}, WindowSinkDesc{.title = "t"}, HolovizOpOptions{.trigger = ClockTrigger{5ms}}};
  ASSERT_TRUE(std::holds_alternative<ClockTrigger>(clock_op.trigger()));
  EXPECT_EQ(std::get<ClockTrigger>(clock_op.trigger()).period, 5ms);
  EXPECT_FALSE(clock_op.trigger_layer().has_value());
}

constexpr DLDataType kU8{kDLUInt, 8U, 1U};
constexpr DLDataType kU16{kDLUInt, 16U, 1U};

/// Compiles source -> one image layer of \p format and returns "ok" or the first rejection token,
/// whether add_flow() rejects a known conflict or compile() reports it.
[[nodiscard]] std::string image_layer_outcome(
    ImageFormat format, std::optional<DLDataType> dtype, std::uint32_t rank,
    std::optional<holoscan::schema::ImageEncoding> encoding = std::nullopt) {
  holoscan::Graph graph{"holoviz-image-layer-requirement"};
  LayerStack stack;
  stack.add_image_layer("video",
                        ImageLayerDesc{.format = format, .max_width = kDim, .max_height = kDim});
  const auto video = graph.op<ImageLayerSource>(
      "video_src", dtype, rank, std::uint64_t{kDim} * kDim * 8U, encoding);
  const auto viz = graph.op<HolovizOp>("holoviz",
                                       std::move(stack),
                                       WindowSinkDesc{.title = "contract"},
                                       HolovizOpOptions{.trigger = LayerTrigger{0}});
  try {
    graph.add_flow(video->frame, viz->image_layer_input(0));
  } catch (const holoscan::RuntimeError& error) {
    const std::string_view message{error.what()};
    for (const std::string_view token :
         {"GRAPH_TENSOR_LAYOUT_EDGE_CONFLICT", "GRAPH_FIELD_EDGE_CONFLICT"}) {
      if (message.find(token) != std::string_view::npos) {
        return std::string{token};
      }
    }
    return std::string{message};
  }
  graph.partition("display").add(viz);
  graph.auto_partition_remaining();
  graph.set_default_clock(graph.add_clock<holoscan::RealtimeClock>("clock"));
  const auto plan = holoscan::compile(
      graph,
      holoscan::CompileOptions{.missing_tensor_evidence = holoscan::MissingEvidencePolicy::kReject,
                               .missing_field_evidence = holoscan::MissingEvidencePolicy::kWarn});
  const auto diagnostics = plan.diagnostics();
  if (plan.ok()) {
    const bool relaxed = std::ranges::any_of(
        diagnostics, [](const auto& row) { return row.token == "PORT_CONTRACT_RELAXED"; });
    return relaxed ? "ok (PORT_CONTRACT_RELAXED)" : "ok";
  }
  return diagnostics.empty() ? std::string{plan.json()} : std::string{diagnostics.front().token};
}

// An image layer requires the Tensor forms its format reads, so a producer of another element
// type or rank fails compile instead of every frame.
// REQ: COMPILE-113
TEST(HolovizOpContract, ImageLayersRequireTheFormsTheirFormatReads) {
  // The source states CUSTOM so only the Tensor forms decide the outcome.
  constexpr auto kCustom = holoscan::schema::ImageEncoding_CUSTOM;
  // Four-channel 8-bit: uint8 {H, W, 4} only.
  EXPECT_EQ(image_layer_outcome(ImageFormat::kR8G8B8A8Unorm, kU8, 3U, kCustom), "ok");
  EXPECT_EQ(image_layer_outcome(ImageFormat::kR8G8B8A8Unorm, kU16, 3U),
            "GRAPH_TENSOR_LAYOUT_EDGE_CONFLICT");
  EXPECT_EQ(image_layer_outcome(ImageFormat::kR8G8B8A8Unorm, kU8, 2U),
            "GRAPH_TENSOR_LAYOUT_EDGE_CONFLICT");
  // One-channel 16-bit: uint16 {H, W} or {H, W, 1}, or a uint8 {H, W, 2} byte view.
  EXPECT_EQ(image_layer_outcome(ImageFormat::kR16Unorm, kU16, 2U, kCustom), "ok");
  EXPECT_EQ(image_layer_outcome(ImageFormat::kR16Unorm, kU16, 3U, kCustom), "ok");
  EXPECT_EQ(image_layer_outcome(ImageFormat::kR16Unorm, kU8, 3U, kCustom), "ok");
  EXPECT_EQ(image_layer_outcome(ImageFormat::kR16Unorm, kU8, 2U),
            "GRAPH_TENSOR_LAYOUT_EDGE_CONFLICT");
  // NV12 storage is addressed through plane_layouts, so a flat uint8 buffer is accepted.
  EXPECT_EQ(image_layer_outcome(ImageFormat::kNV12, kU8, 1U, kCustom), "ok");
  EXPECT_EQ(image_layer_outcome(ImageFormat::kNV12, kU16, 2U), "GRAPH_TENSOR_LAYOUT_EDGE_CONFLICT");
  // A producer that does not state its element type cannot prove the requirement.
  EXPECT_EQ(image_layer_outcome(ImageFormat::kR8G8B8A8Unorm, std::nullopt, 3U),
            "PORT_CONTRACT_UNRESOLVED");
}

// An image layer renders the encodings of its format, and CUSTOM as its format, so a producer
// that states another encoding fails when connected. One that states none is admitted with a
// warning until Holoscan SDK 5.3.
// REQ: COMPILE-119
TEST(HolovizOpContract, ImageLayersRequireAnEncodingTheirFormatRenders) {
  using holoscan::schema::ImageEncoding_BGRA8;
  using holoscan::schema::ImageEncoding_CUSTOM;
  using holoscan::schema::ImageEncoding_RGBA8;
  EXPECT_EQ(image_layer_outcome(ImageFormat::kR8G8B8A8Unorm, kU8, 3U, ImageEncoding_RGBA8), "ok");
  EXPECT_EQ(image_layer_outcome(ImageFormat::kR8G8B8A8Unorm, kU8, 3U, ImageEncoding_CUSTOM), "ok");
  EXPECT_EQ(image_layer_outcome(ImageFormat::kR8G8B8A8Unorm, kU8, 3U, ImageEncoding_BGRA8),
            "GRAPH_FIELD_EDGE_CONFLICT");
  EXPECT_EQ(image_layer_outcome(ImageFormat::kR8G8B8A8Unorm, kU8, 3U),
            "ok (PORT_CONTRACT_RELAXED)");
}

TEST(HolovizOpContract, RejectsInvalidTriggerAndFreshnessAtConstruction) {
  // A LayerTrigger must name a declared layer; the default LayerTrigger{0} on an empty stack is
  // the same mistake.
  expect_rejected(
      [&] {
        (void)HolovizOp{two_layer_stack(),
                        WindowSinkDesc{.title = "t"},
                        HolovizOpOptions{.trigger = LayerTrigger{2}}};
      },
      "LayerTrigger layer 2 is out of range");
  expect_rejected([&] { (void)HolovizOp{LayerStack{}, WindowSinkDesc{.title = "t"}}; },
                  "LayerTrigger layer 0 is out of range");
  // Temporal parameters must be positive.
  expect_rejected(
      [&] {
        (void)HolovizOp{two_layer_stack(),
                        WindowSinkDesc{.title = "t"},
                        HolovizOpOptions{.trigger = ClockTrigger{0ns}}};
      },
      "ClockTrigger period must be > 0 ns");
  expect_rejected(
      [&] {
        (void)HolovizOp{two_layer_stack(),
                        WindowSinkDesc{.title = "t"},
                        HolovizOpOptions{.max_input_age = 0ns}};
      },
      "max_input_age must be > 0 ns");
  // The aggregate layer budget is the only capacity limit; a ninth layer of any kind trips it.
  LayerStack nine_layers;
  for (std::size_t i = 0; i <= kMaxLayerPorts; ++i) {
    nine_layers.add_image_layer(
        "layer" + std::to_string(i),
        ImageLayerDesc{.format = ImageFormat::kR8Unorm, .max_width = kDim, .max_height = kDim});
  }
  expect_rejected(
      [&] {
        (void)HolovizOp{std::move(nine_layers),
                        WindowSinkDesc{.title = "t"},
                        HolovizOpOptions{.trigger = ClockTrigger{}}};
      },
      "exceeds kMaxLayerPorts");
}

// Layer names are port names and the key for name-based wiring, so a stack with a duplicate or
// empty name is rejected at construction.
TEST(HolovizOpContract, RejectsBadLayerNamesAtConstruction) {
  LayerStack duplicate;
  duplicate.add_image_layer(
      "video",
      ImageLayerDesc{.format = ImageFormat::kR8Unorm, .max_width = kDim, .max_height = kDim});
  duplicate.add_geometry_layer(
      "video", GeometryLayerDesc{.topologies = {GeometryTopology::kLineList}, .max_primitives = 4});
  expect_rejected([&] { (void)HolovizOp{duplicate, WindowSinkDesc{.title = "t"}}; },
                  "duplicate layer port name 'video' at layers 0 and 1");

  LayerStack empty_name;
  empty_name.add_text_layer("", TextLayerDesc{.max_glyphs = 8});
  expect_rejected([&] { (void)HolovizOp{empty_name, WindowSinkDesc{.title = "t"}}; },
                  "layer 0 (text) has an empty port name");
}

// Every layer field is checked at construction, before start() reaches the render backend, and
// the message names the layer and the field.
TEST(HolovizOpContract, RejectsInvalidLayerDeclarationsAtConstruction) {
  const WindowSinkDesc sink{.title = "t"};
  const HolovizOpOptions clock{.trigger = ClockTrigger{}};
  const auto with = [](auto add) {
    LayerStack stack;
    add(stack);
    return stack;
  };
  expect_rejected(
      [&] {
        (void)HolovizOp{with([](LayerStack& s) {
                          s.add_image_layer("video",
                                            ImageLayerDesc{.max_width = kDim, .max_height = 0});
                        }),
                        sink,
                        clock};
      },
      "layer 0 'video' (image) has an invalid max_height");
  expect_rejected(
      [&] {
        (void)HolovizOp{
            with([](LayerStack& s) {
              s.add_image_layer(
                  "video", ImageLayerDesc{.max_width = kDim, .max_height = kDim, .opacity = 1.5F});
            }),
            sink,
            clock};
      },
      "has an invalid opacity: value=1.5 accepted=[0,1]");
  expect_rejected(
      [&] {
        (void)HolovizOp{with([](LayerStack& s) {
                          s.add_geometry_layer(
                              "overlay",
                              GeometryLayerDesc{.topologies = {GeometryTopology::kLineList},
                                                .max_primitives = 4,
                                                .color = {1.0F, 2.0F, 0.0F, 1.0F}});
                        }),
                        sink,
                        clock};
      },
      "layer 0 'overlay' (geometry) has an invalid color");
  expect_rejected(
      [&] {
        (void)HolovizOp{
            with([](LayerStack& s) { s.add_text_layer("labels", TextLayerDesc{}); }), sink, clock};
      },
      "layer 0 'labels' (text) has an invalid max_glyphs");
  expect_rejected(
      [&] {
        (void)HolovizOp{with([](LayerStack& s) {
                          s.add_lut_layer("mask",
                                          LUTLayerDesc{.max_width = kDim, .max_height = kDim});
                        }),
                        sink,
                        clock};
      },
      "layer 0 'mask' (lut) has an invalid lut_size");
  expect_rejected(
      [&] {
        (void)HolovizOp{with([](LayerStack& s) {
                          s.add_lut_layer("mask",
                                          LUTLayerDesc{.lut_size = 1,
                                                       .max_width = kDim,
                                                       .max_height = kDim,
                                                       .color_lut = {{0, 0, 0, 1}, {1, 1, 1, 1}}});
                        }),
                        sink,
                        clock};
      },
      "layer 0 'mask' (lut) has an invalid color_lut");
  expect_rejected(
      [&] {
        (void)HolovizOp{
            two_layer_stack(), sink, HolovizOpOptions{.trigger = LayerTrigger{"missing"}}};
      },
      "LayerTrigger names layer 'missing', which is not declared");
  // An empty name matches no layer; it must not fall back to layer 0 as LayerTrigger{} does.
  expect_rejected(
      [&] {
        (void)HolovizOp{two_layer_stack(), sink, HolovizOpOptions{.trigger = LayerTrigger{""}}};
      },
      "LayerTrigger names layer '', which is not declared");
  expect_rejected(
      [&] {
        (void)HolovizOp{
            two_layer_stack(), sink, HolovizOpOptions{.trigger = LayerTrigger{std::string{}}}};
      },
      "LayerTrigger names layer '', which is not declared");
}

// A handle from the shared prefix of two diverged copies still drives either copy, as a handle
// taken before Graph::op copies the stack must.
TEST(HolovizOpContract, SharedPrefixHandleResolvesOnDivergedCopies) {
  LayerStack left;
  const ImageLayerHandle video = left.add_image_layer(
      "video",
      ImageLayerDesc{.format = ImageFormat::kR8Unorm, .max_width = kDim, .max_height = kDim});
  LayerStack right = left;
  left.add_text_layer("text", TextLayerDesc{.max_glyphs = 8});
  right.add_geometry_layer(
      "overlay",
      GeometryLayerDesc{.topologies = {GeometryTopology::kLineList}, .max_primitives = 4});
  const HolovizOp left_op{
      left, WindowSinkDesc{.title = "t"}, HolovizOpOptions{.trigger = LayerTrigger{video}}};
  const HolovizOp right_op{
      right, WindowSinkDesc{.title = "t"}, HolovizOpOptions{.trigger = LayerTrigger{video}}};
  EXPECT_EQ(&left_op.image_layer_input(video), &left_op.image_layer_input(0));
  EXPECT_EQ(&right_op.image_layer_input(video), &right_op.image_layer_input(0));
}

// A handle trigger resolves to its declaration, reports only the index, and rejects a handle
// from another stack instead of driving whatever layer has the same index there.
TEST(HolovizOpContract, HandleTriggerIsCheckedAgainstTheDeclaration) {
  LayerStack stack;
  stack.add_image_layer(
      "video",
      ImageLayerDesc{.format = ImageFormat::kR8Unorm, .max_width = kDim, .max_height = kDim});
  const TensorLayerHandle overlay = stack.add_geometry_layer(
      "overlay",
      GeometryLayerDesc{.topologies = {GeometryTopology::kLineList}, .max_primitives = 4});
  const HolovizOp op{
      stack, WindowSinkDesc{.title = "t"}, HolovizOpOptions{.trigger = LayerTrigger{overlay}}};
  EXPECT_EQ(op.trigger_layer(), std::optional<std::size_t>{1U});
  EXPECT_EQ(std::get<LayerTrigger>(op.trigger()).layer, 1U);

  // two_layer_stack() also has a layer at index 1, but not this declaration.
  expect_rejected(
      [&] {
        (void)HolovizOp{two_layer_stack(),
                        WindowSinkDesc{.title = "t"},
                        HolovizOpOptions{.trigger = LayerTrigger{overlay}}};
      },
      "LayerTrigger handle (index 1) does not name a layer of this LayerStack");
  expect_rejected(
      [&] {
        (void)HolovizOp{two_layer_stack(),
                        WindowSinkDesc{.title = "t"},
                        HolovizOpOptions{.trigger = LayerTrigger{TensorLayerHandle{}}}};
      },
      "LayerTrigger handle (index 0) does not name a layer of this LayerStack");
}

// A layer trigger is spelled with a constructor; a bare integer or string is not a trigger.
static_assert(!std::is_aggregate_v<LayerTrigger>);
static_assert(!std::is_convertible_v<int, LayerTrigger>);
static_assert(!std::is_convertible_v<int, FrameTrigger>);
static_assert(!std::is_convertible_v<const char*, FrameTrigger>);
static_assert(std::is_constructible_v<LayerTrigger, std::size_t>);
static_assert(std::is_constructible_v<LayerTrigger, const char*>);
static_assert(std::is_constructible_v<LayerTrigger, ImageLayerHandle>);
static_assert(std::is_constructible_v<LayerTrigger, TensorLayerHandle>);

// ---- HSDK 5.0 source compatibility ------------------------------------------------------
//
// These tests freeze the spellings a program written against v5.0.0.8 uses. They must keep
// compiling and keep their meaning; do not modernize them.
//
// They call the deprecated 5.0 constructors on purpose, so the deprecation warning is silenced
// for this section only.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"

TEST(HolovizOpV50Compat, LegacyConstructorBuildsTheSameOperatorAndWarnsOnce) {
  const WindowSinkDesc sink{.title = "t"};

  // The supported forms do not warn: two arguments, an empty brace, and the options struct.
  testing::internal::CaptureStderr();
  {
    const HolovizOp two_arguments{two_layer_stack(), sink};
    const HolovizOp empty_brace{two_layer_stack(), sink, {}};
    const HolovizOp options{two_layer_stack(), sink, HolovizOpOptions{.trigger = LayerTrigger{1}}};
    EXPECT_EQ(empty_brace.trigger_layer(), std::optional<std::size_t>{0U});
    EXPECT_EQ(empty_brace.max_input_age(), 100ms);
  }
  EXPECT_EQ(testing::internal::GetCapturedStderr().find("deprecated"), std::string::npos);

  // The 5.0 forms: a trigger as the third argument, with and without max_input_age.
  testing::internal::CaptureStderr();
  const HolovizOp clock_op{LayerStack{}, sink, ClockTrigger{5ms}};
  const std::string first = testing::internal::GetCapturedStderr();
  EXPECT_NE(first.find("deprecated"), std::string::npos) << first;
  EXPECT_NE(first.find("HolovizOpOptions"), std::string::npos) << first;
  ASSERT_TRUE(std::holds_alternative<ClockTrigger>(clock_op.trigger()));
  EXPECT_EQ(std::get<ClockTrigger>(clock_op.trigger()).period, 5ms);
  EXPECT_EQ(clock_op.max_input_age(), 100ms);

  testing::internal::CaptureStderr();
  const HolovizOp layer_op{two_layer_stack(), sink, LayerTrigger{1}, 250ms};
  const FrameTrigger variant = ClockTrigger{};
  const HolovizOp variant_op{two_layer_stack(), sink, variant, std::chrono::milliseconds{20}};
  // The warning is logged once per process.
  EXPECT_EQ(testing::internal::GetCapturedStderr().find("deprecated"), std::string::npos);
  EXPECT_EQ(layer_op.trigger_layer(), std::optional<std::size_t>{1U});
  EXPECT_EQ(layer_op.max_input_age(), 250ms);
  EXPECT_TRUE(std::holds_alternative<ClockTrigger>(variant_op.trigger()));
  EXPECT_EQ(variant_op.max_input_age(), 20ms);

  // The legacy form reports invalid arguments like the supported one.
  expect_rejected([&] { (void)HolovizOp{two_layer_stack(), sink, LayerTrigger{2}}; },
                  "LayerTrigger layer 2 is out of range");
  expect_rejected([&] { (void)HolovizOp{two_layer_stack(), sink, LayerTrigger{}, 0ns}; },
                  "max_input_age must be > 0 ns");
}

TEST(HolovizOpV50Compat, LegacyConstructorForwardsThroughGraphOp) {
  holoscan::Graph graph{"holoviz-v50-compat"};
  const auto clock_op =
      graph.op<HolovizOp>("clock", two_layer_stack(), WindowSinkDesc{.title = "t"}, ClockTrigger{});
  const auto aged_op = graph.op<HolovizOp>(
      "aged", two_layer_stack(), WindowSinkDesc{.title = "t"}, LayerTrigger{1}, 250ms);
  EXPECT_TRUE(std::holds_alternative<ClockTrigger>(clock_op->trigger()));
  EXPECT_EQ(aged_op->max_input_age(), 250ms);
}

// HSDK 5.0 accepted a braced trigger together with max_input_age. The constructor template
// cannot take a braced argument, so the non-template legacy overload keeps these calls building.
TEST(HolovizOpV50Compat, BracedTriggerWithMaxInputAgeBuildsTheSameOperator) {
  const WindowSinkDesc sink{.title = "t"};

  // An empty brace is LayerTrigger{0}, as in 5.0.
  const HolovizOp empty_brace{two_layer_stack(), sink, {}, 50ms};
  ASSERT_TRUE(std::holds_alternative<LayerTrigger>(empty_brace.trigger()));
  EXPECT_EQ(empty_brace.trigger_layer(), std::optional<std::size_t>{0U});
  EXPECT_EQ(empty_brace.max_input_age(), 50ms);

  const HolovizOp braced_layer{two_layer_stack(), sink, {LayerTrigger{1}}, 250ms};
  EXPECT_EQ(braced_layer.trigger_layer(), std::optional<std::size_t>{1U});
  EXPECT_EQ(braced_layer.max_input_age(), 250ms);

  const HolovizOp braced_clock{two_layer_stack(), sink, {ClockTrigger{5ms}}, 20ms};
  ASSERT_TRUE(std::holds_alternative<ClockTrigger>(braced_clock.trigger()));
  EXPECT_EQ(std::get<ClockTrigger>(braced_clock.trigger()).period, 5ms);
  EXPECT_EQ(braced_clock.max_input_age(), 20ms);

  // The overload reports invalid arguments like the other constructors.
  expect_rejected([&] { (void)HolovizOp{two_layer_stack(), sink, {LayerTrigger{2}}, 50ms}; },
                  "LayerTrigger layer 2 is out of range");
  expect_rejected([&] { (void)HolovizOp{two_layer_stack(), sink, {}, 0ns}; },
                  "max_input_age must be > 0 ns");
}

#if GTEST_HAS_DEATH_TEST
/// Exit code of a child process whose construction took the HolovizOpOptions constructor.
constexpr int kOptionsConstructor = 0;
/// Exit code of a child process whose construction took a deprecated 5.0 constructor.
constexpr int kLegacyConstructor = 1;

/// Run \p construct and exit with the code of the constructor it selected. The deprecation
/// warning is logged once per process, so each call must run in a fresh death-test child. The
/// child redirects stderr to a file itself, because the death test already captures it.
template <typename Construct>
[[noreturn]] void exit_with_selected_constructor(Construct&& construct) {
  std::FILE* log = std::tmpfile();
  if (log == nullptr || ::dup2(::fileno(log), STDERR_FILENO) < 0) {
    std::_Exit(2);
  }
  std::forward<Construct>(construct)();
  std::fflush(stderr);
  std::rewind(log);
  std::string logged;
  for (int c = std::fgetc(log); c != EOF; c = std::fgetc(log)) {
    logged.push_back(static_cast<char>(c));
  }
  std::_Exit(logged.find("deprecated") == std::string::npos ? kOptionsConstructor
                                                            : kLegacyConstructor);
}

// Each 5.0 and 5.1 call form selects one constructor. A braced or HolovizOpOptions third
// argument selects the HolovizOpOptions constructor; a typed trigger or a max_input_age argument
// selects a deprecated one.
TEST(HolovizOpV50CompatDeathTest, EachCallFormSelectsTheExpectedConstructor) {
  const WindowSinkDesc sink{.title = "t"};
  const FrameTrigger variant = ClockTrigger{};
  const auto expect_selected = [&](int expected, auto construct) {
    EXPECT_EXIT(exit_with_selected_constructor(construct), testing::ExitedWithCode(expected), "");
  };

  // The HolovizOpOptions constructor.
  expect_selected(kOptionsConstructor, [&] { (void)HolovizOp{two_layer_stack(), sink}; });
  expect_selected(kOptionsConstructor, [&] { (void)HolovizOp{two_layer_stack(), sink, {}}; });
  expect_selected(kOptionsConstructor,
                  [&] { (void)HolovizOp{two_layer_stack(), sink, {LayerTrigger{1}}}; });
  expect_selected(kOptionsConstructor,
                  [&] { (void)HolovizOp{two_layer_stack(), sink, {.trigger = ClockTrigger{}}}; });
  expect_selected(kOptionsConstructor, [&] {
    (void)HolovizOp{two_layer_stack(), sink, HolovizOpOptions{.max_input_age = 50ms}};
  });

  // The deprecated constructors.
  expect_selected(kLegacyConstructor,
                  [&] { (void)HolovizOp{two_layer_stack(), sink, LayerTrigger{1}}; });
  expect_selected(kLegacyConstructor,
                  [&] { (void)HolovizOp{two_layer_stack(), sink, ClockTrigger{}, 50ms}; });
  expect_selected(kLegacyConstructor, [&] { (void)HolovizOp{two_layer_stack(), sink, variant}; });
  expect_selected(kLegacyConstructor,
                  [&] { (void)HolovizOp{two_layer_stack(), sink, variant, 50ms}; });
  expect_selected(kLegacyConstructor, [&] { (void)HolovizOp{two_layer_stack(), sink, {}, 50ms}; });
  expect_selected(kLegacyConstructor,
                  [&] { (void)HolovizOp{two_layer_stack(), sink, {LayerTrigger{1}}, 50ms}; });
}
#endif

// LayerTrigger is no longer an aggregate (see the 5.1 migration guide): the designated
// `LayerTrigger{.layer = 1}` and copy-list `LayerTrigger t = {1}` forms are gone. The index form
// and the public `layer` field remain.
TEST(HolovizOpV50Compat, LayerTriggerKeepsItsIndexForm) {
  LayerTrigger assigned;
  assigned.layer = 1;
  const LayerTrigger braced{1};
  EXPECT_EQ(assigned.layer, braced.layer);

  const HolovizOp op{two_layer_stack(), WindowSinkDesc{.title = "t"}, assigned};
  EXPECT_EQ(std::get<LayerTrigger>(op.trigger()).layer, 1U);
}

TEST(HolovizOpV50Compat, LayerDeclarationsKeepTheirFieldOrder) {
  // Positional initializers bind the 5.0 fields.
  const LUTLayerDesc positional{256, 64, 32};
  EXPECT_EQ(positional.lut_size, 256U);
  EXPECT_EQ(positional.max_width, 64U);
  EXPECT_EQ(positional.max_height, 32U);
  const GeometryLayerDesc geometry{{GeometryTopology::kLineList}, 4, 2.0F};
  EXPECT_EQ(geometry.max_primitives, 4U);
  EXPECT_FLOAT_EQ(geometry.default_line_width, 2.0F);
  const TextLayerDesc text{8, true};
  EXPECT_EQ(text.max_glyphs, 8U);
  EXPECT_TRUE(text.normalized_coordinates);

  // The add_*_layer calls are plain statements, and a 5.0 LUT layer declares only its size.
  LayerStack stack;
  stack.add_image_layer(
      "video",
      ImageLayerDesc{.format = ImageFormat::kR8Unorm, .max_width = kDim, .max_height = kDim});
  stack.add_lut_layer("mask", LUTLayerDesc{.lut_size = 256, .max_width = kDim, .max_height = kDim});
  // 5.0 did not check default_line_width at construction.
  stack.add_geometry_layer("overlay",
                           GeometryLayerDesc{.topologies = {GeometryTopology::kLineList},
                                             .max_primitives = 4,
                                             .default_line_width = 0.0F});
  const HolovizOp op{std::move(stack), WindowSinkDesc{.title = "t"}};
  EXPECT_EQ(&op.image_layer_input(0), &op.image_layer_input("video"));
  EXPECT_EQ(&op.tensor_layer_input(1), &op.tensor_layer_input("mask"));
}

#pragma GCC diagnostic pop

// ---- LUT color table port -----------------------------------------------------------------

TEST(HolovizOpContract, ColorLutInputBindsAPortThatNeverTriggers) {
  LayerStack stack;
  const TensorLayerHandle mask = stack.add_lut_layer(
      "mask",
      LUTLayerDesc{.lut_size = 16, .max_width = kDim, .max_height = kDim, .color_lut_input = true});
  const TensorLayerHandle fixed = stack.add_lut_layer(
      "fixed", LUTLayerDesc{.max_width = kDim, .max_height = kDim, .color_lut = {{0, 0, 0, 1}}});
  (void)fixed;
  const HolovizOp op{stack, WindowSinkDesc{.title = "t"}};
  EXPECT_EQ(&op.color_lut_input(mask), &op.color_lut_input(0));
  EXPECT_EQ(&op.color_lut_input(mask), &op.color_lut_input("mask"));
  EXPECT_NE(&op.color_lut_input(mask), &op.tensor_layer_input(mask));

  // The table port is named after the layer, so no layer may take that name.
  LayerStack collision = stack;
  collision.add_text_layer("mask_color_lut", TextLayerDesc{.max_glyphs = 8});
  expect_rejected([&] { (void)HolovizOp{collision, WindowSinkDesc{.title = "t"}}; },
                  "collides with the color table port of LUT layer 'mask'");
}

#if GTEST_HAS_DEATH_TEST
TEST(HolovizOpContractDeathTest, ColorLutInputTerminatesForALayerWithoutTheTablePort) {
  LayerStack stack;
  stack.add_lut_layer(
      "fixed", LUTLayerDesc{.max_width = kDim, .max_height = kDim, .color_lut = {{0, 0, 0, 1}}});
  stack.add_text_layer("labels", TextLayerDesc{.max_glyphs = 8});
  const HolovizOp op{stack, WindowSinkDesc{.title = "t"}};
  EXPECT_DEATH((void)op.color_lut_input(0), "binds no color table port");
  EXPECT_DEATH((void)op.color_lut_input("labels"), "has no color table port");
}
#endif

#if GTEST_HAS_DEATH_TEST
// Every accessor terminates with a diagnostic that names the failure and lists the declared
// layers: a default or foreign handle (even one at a matching index and kind), an unknown or
// wrong-kind name, and (as before) an out-of-range or wrong-kind index.
TEST(HolovizOpContractDeathTest, LayerLookupFailuresTerminateWithTheLayerTable) {
  LayerStack stack;
  const ImageLayerHandle video = stack.add_image_layer(
      "video",
      ImageLayerDesc{.format = ImageFormat::kR8G8B8A8Unorm, .max_width = kDim, .max_height = kDim});
  stack.add_geometry_layer(
      "overlay",
      GeometryLayerDesc{.topologies = {GeometryTopology::kRectangleList}, .max_primitives = 16});
  const HolovizOp op{stack, WindowSinkDesc{.title = "t"}};
  (void)op.image_layer_input(video);  // the handle itself is valid

  EXPECT_DEATH((void)op.image_layer_input(ImageLayerHandle{}),
               "default-constructed LayerHandle names no layer.*video\\[image\\], "
               "overlay\\[geometry\\]");
  LayerStack other;
  const ImageLayerHandle foreign = other.add_image_layer(
      "video",
      ImageLayerDesc{.format = ImageFormat::kR8G8B8A8Unorm, .max_width = kDim, .max_height = kDim});
  EXPECT_DEATH((void)op.image_layer_input(foreign),
               "LayerHandle \\(layer 0\\) names a declaration that this operator's LayerStack "
               "does not hold");
  // A handle minted after the op was built, which the stack copy inside the op never saw.
  const TensorLayerHandle late = stack.add_text_layer("late", TextLayerDesc{.max_glyphs = 8});
  EXPECT_DEATH((void)op.tensor_layer_input(late),
               "LayerHandle \\(layer 2\\) names a declaration that this operator's LayerStack "
               "does not hold");

  // A name of the other kind names the accessor to use instead.
  EXPECT_DEATH((void)op.image_layer_input("overlay"),
               "layer 1 'overlay' is geometry-kind, not image-kind; use tensor_layer_input\\(\\).*"
               "video\\[image\\], overlay\\[geometry\\]");
  EXPECT_DEATH((void)op.tensor_layer_input("video"),
               "layer 0 'video' is image-kind, not tensor-kind; use image_layer_input\\(\\)");
  EXPECT_DEATH((void)op.tensor_layer_input("missing"), "no tensor-kind layer named 'missing'");

  EXPECT_DEATH((void)op.image_layer_input(2), "image-kind layer index 2 is out of range for 2");
  EXPECT_DEATH((void)op.image_layer_input(1),
               "layer 1 'overlay' is geometry-kind, not image-kind; use tensor_layer_input\\(\\)");
  EXPECT_DEATH((void)op.tensor_layer_input(0),
               "layer 0 'video' is image-kind, not tensor-kind; use image_layer_input\\(\\)");
}
#endif

}  // namespace
}  // namespace holoscan::visualization

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
