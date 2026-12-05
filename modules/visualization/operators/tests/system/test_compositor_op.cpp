// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// CompositorOp through the public API and a real Graph + RunSession:
//  - constructor validation, port naming, and the compiled temporal contract (OnEach on input_0,
//    LatestWithin + ReuseLast on every other input);
//  - N solid translucent layers compose to the host reference in every pixel, with RGBA8 metadata
//    and a packed {H, W, 4} CUDA Tensor on the output;
//  - a slow side layer is held between its updates, so composites follow input_0's cadence;
//  - a set whose sizes disagree fails the run.
// The graph tests skip (exit 77) when no CUDA device is available; nothing here needs a window.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <cuda_runtime_api.h>

#include <gtest/gtest.h>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/connection_options.hpp>
#include <holoscan/core/errors.hpp>
#include <holoscan/core/execution_plan.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/core/temporal_plan.hpp>
#include <holoscan/core/tensor_contract.hpp>
#include <holoscan/core/tensor_output_loan.hpp>
#include <holoscan/sensor_io/sensor_schema_package.hpp>
#include <holoscan/time/realtime_clock.hpp>
#include <holoscan/visualization/compositor_op.hpp>

#include "compositor_reference.hpp"
#include "graph_run_test_util.hpp"

namespace holoscan::visualization {
namespace {

using namespace std::chrono_literals;
using test_util::composite_reference;
using test_util::expect_clean_stop;
using test_util::Rgba8;
using test_util::rgba_near;
using test_util::run_until_done;

constexpr std::int32_t kWidth = 64;
constexpr std::int32_t kHeight = 48;
constexpr std::size_t kTargetFrames = 5;
constexpr DLDataType kU8{kDLUInt, 8U, 1U};

/// Opaque bottom colour followed by translucent layers of varying alpha.
constexpr std::array<Rgba8, 5> kPalette{{
    {20, 40, 200, 255},
    {250, 10, 10, 128},
    {10, 250, 10, 64},
    {255, 255, 255, 0},
    {30, 30, 90, 200},
}};

[[nodiscard]] Rgba8 layer_color(std::size_t index) {
  return kPalette[index % kPalette.size()];
}

[[nodiscard]] Rgba8 expected_color(std::size_t layer_count) {
  std::vector<Rgba8> stack;
  for (std::size_t index = 0; index < layer_count; ++index) {
    stack.push_back(layer_color(index));
  }
  return composite_reference(stack);
}

[[nodiscard]] bool has_cuda_device() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0 || cudaSetDevice(0) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return false;
  }
  return true;
}

/// Publishes one solid image per layer every \p period, all with the same capture time. Output
/// \c layer_i carries palette colour \p first_color + i; the layer at \p odd_layer (if in range)
/// is two pixels wider than the others.
class SolidLayers final : public Operator<> {
 public:
  explicit SolidLayers(std::size_t layer_count, std::size_t odd_layer = SIZE_MAX,
                       std::chrono::nanoseconds period = 5ms, std::size_t first_color = 0)
      : odd_layer_(odd_layer), period_(period), first_color_(first_color) {
    for (std::size_t index = 0; index < layer_count; ++index) {
      layers.emplace_back("layer_" + std::to_string(index));
    }
  }

  void setup(OperatorSpec& spec) override {
    for (auto& port : layers) {
      spec.output(port)
          .max_emits_per_compute(1U)
          .tensor_field(schema::ImageTensorFields::data)
          .produces_tensor(TensorOutputSpec{
              .representation = {.memory_kind = MemoryKind::kCudaDevice, .dtype = kU8, .rank = 3U},
              .bounds = tensor_bounds(static_cast<std::uint64_t>(kWidth + 2) * kHeight * 4U),
              .storage = TensorOutputStorage::kRuntimePool,
          });
    }
  }

  [[nodiscard]] Contract contract() const override {
    Contract result;
    result.trigger(OnClock{.period = period_});
    return result;
  }

  [[nodiscard]] expected<void, Error> compute(ExecutionContext& context) override {
    const cudaStream_t stream = context.cuda_stream().get();
    const EmitOptions options{.capture_time = context.activation_time()};
    // Top layer first, layer_0 last: a CompositorOp driven by layer_0 then sees this tick's other
    // layers rather than the previous tick's.
    for (std::size_t index = layers.size(); index-- > 0;) {
      const std::int32_t width = index == odd_layer_ ? kWidth + 2 : kWidth;
      const std::array<std::int64_t, 3> shape{kHeight, width, 4};
      auto loan = layers[index].allocate_tensor(TensorLoanRequest{.shape = shape, .dtype = kU8});
      if (!loan) {
        return make_unexpected(std::move(loan).error());
      }
      auto writer = loan->write(context.cuda_stream());
      if (!writer) {
        return make_unexpected(std::move(writer).error());
      }
      // The pattern lives in the operator until the synchronous copy below completes.
      pattern_.assign(static_cast<std::size_t>(width) * kHeight, layer_color(first_color_ + index));
      if (cudaMemcpyAsync(writer->data(),
                          pattern_.data(),
                          pattern_.size() * sizeof(Rgba8),
                          cudaMemcpyHostToDevice,
                          stream) != cudaSuccess ||
          cudaStreamSynchronize(stream) != cudaSuccess) {
        return make_unexpected(Error{ErrorCode::kFailure, "SolidLayers upload failed"});
      }
      if (auto committed = std::move(*writer).commit(); !committed) {
        return make_unexpected(std::move(committed).error());
      }
      schema::ImageT descriptor{};
      descriptor.width = width;
      descriptor.height = kHeight;
      descriptor.encoding = schema::ImageEncoding_RGBA8;
      if (auto emitted = layers[index].emit_tensor(std::move(*loan), descriptor, options);
          !emitted) {
        return emitted;
      }
    }
    if (first_color_ != 0U) {
      side_publishes_.fetch_add(1);
    }
    return {};
  }

  /// Ticks published by sources that do not start at the bottom colour (side-layer sources).
  [[nodiscard]] static std::size_t side_publishes() { return side_publishes_.load(); }
  static void reset_side_publishes() { side_publishes_ = 0; }

  std::deque<Output<schema::ImageT>> layers;

 private:
  // Graph reconstructs operators from copied constructor arguments, so the count lives here.
  static inline std::atomic<std::size_t> side_publishes_{0};

  std::size_t odd_layer_;
  std::chrono::nanoseconds period_;
  std::size_t first_color_;
  std::vector<Rgba8> pattern_;
};

struct Stats {
  std::atomic<std::size_t> frames{0};
  std::atomic<std::size_t> metadata_mismatches{0};
  std::atomic<std::size_t> pixel_mismatches{0};

  void reset() {
    frames = 0;
    metadata_mismatches = 0;
    pixel_mismatches = 0;
  }
};
// Graph reconstructs operators from copied constructor arguments, so the checker reports here.
static Stats g_stats;

/// Checks every composited frame against \p expected and stops the run after \p target frames.
class CompositeChecker final : public Operator<> {
 public:
  explicit CompositeChecker(Rgba8 expected, std::size_t target = kTargetFrames)
      : expected_(expected), target_(target) {}

  void setup(OperatorSpec& spec) override { spec.input(frames, "frames").queue_depth(4U); }

  [[nodiscard]] Contract contract() const override {
    Contract result;
    result.trigger(OnEach{frames});
    return result;
  }

  [[nodiscard]] expected<void, Error> compute(ExecutionContext& context) override {
    auto image = frames.receive_data();
    if (!image) {
      return make_unexpected(std::move(image).error());
    }
    const bool metadata_ok =
        image->width == kWidth && image->height == kHeight &&
        image->encoding == schema::ImageEncoding_RGBA8 && image->plane_layouts.empty() &&
        image->data && image->data->shape() == std::vector<std::int64_t>{kHeight, kWidth, 4} &&
        image->data->device().device_type == kDLCUDA && image->data->is_contiguous();
    if (!metadata_ok) {
      g_stats.metadata_mismatches.fetch_add(1);
      return {};
    }
    std::vector<Rgba8> host(static_cast<std::size_t>(kWidth) * kHeight);
    auto copied =
        image->data->copy_to_host(host.data(), host.size() * sizeof(Rgba8), context.cuda_stream());
    if (!copied) {
      return make_unexpected(std::move(copied).error());
    }
    g_stats.pixel_mismatches.fetch_add(
        static_cast<std::size_t>(std::count_if(host.begin(), host.end(), [&](const Rgba8& pixel) {
          return !rgba_near(pixel, expected_);
        })));
    if (g_stats.frames.fetch_add(1) + 1 >= target_) {
      context.request_stop();
    }
    return {};
  }

  Input<schema::ImageT> frames;

 private:
  Rgba8 expected_;
  std::size_t target_;
};

constexpr ConnectionOptions kMailbox{.queue_policy = QueuePolicy::kDropOldest, .queue_depth = 1U};

/// Build source -> CompositorOp(\p layer_count) -> checker and compile it on device 0.
[[nodiscard]] ExecutionPlan compile_composite_graph(std::size_t layer_count,
                                                    std::size_t odd_layer = SIZE_MAX) {
  Graph graph{"compositor-op"};
  const auto source = graph.op<SolidLayers>("source", layer_count, odd_layer);
  const auto compositor = graph.op<CompositorOp>("compositor", layer_count);
  const auto checker = graph.op<CompositeChecker>("checker", expected_color(layer_count));
  // Side layers need a depth-1 drop-oldest mailbox: only it leaves room for the held sample.
  graph.add_flow(source->layers[0], compositor->input(0));
  for (std::size_t index = 1; index < layer_count; ++index) {
    graph.add_flow(source->layers[index], compositor->input(index), kMailbox);
  }
  graph.add_flow(compositor->output, checker->frames);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));

  CompileOptions options;
  for (std::size_t index = 0; index < layer_count; ++index) {
    options.deployment.bind_tensor_output_device(
        TensorOutputDevicePlacement{.operator_path = "source",
                                    .output_port = "layer_" + std::to_string(index),
                                    .device = DeviceId{0}});
  }
  options.deployment.bind_tensor_output_device(TensorOutputDevicePlacement{
      .operator_path = "compositor", .output_port = "output", .device = DeviceId{0}});
  return compile(graph, std::move(options));
}

constexpr std::chrono::nanoseconds kBasePeriod = 5ms;
constexpr std::chrono::nanoseconds kSidePeriod = 25ms;
constexpr std::size_t kCadenceFrames = 40;

/// Build a base source (layer 0, every 5 ms) and a slower side source (layer 1, every 25 ms) into
/// a two-input CompositorOp.
[[nodiscard]] ExecutionPlan compile_slow_side_layer_graph() {
  Graph graph{"compositor-op-slow-side"};
  const auto base = graph.op<SolidLayers>("base", 1U, SIZE_MAX, kBasePeriod, 0U);
  const auto side = graph.op<SolidLayers>("side", 1U, SIZE_MAX, kSidePeriod, 1U);
  const auto compositor = graph.op<CompositorOp>("compositor", 2U);
  const auto checker = graph.op<CompositeChecker>("checker", expected_color(2U), kCadenceFrames);
  graph.add_flow(base->layers[0], compositor->input(0));
  graph.add_flow(side->layers[0], compositor->input(1), kMailbox);
  graph.add_flow(compositor->output, checker->frames);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));

  CompileOptions options;
  for (const char* source : {"base", "side"}) {
    options.deployment.bind_tensor_output_device(TensorOutputDevicePlacement{
        .operator_path = source, .output_port = "layer_0", .device = DeviceId{0}});
  }
  options.deployment.bind_tensor_output_device(TensorOutputDevicePlacement{
      .operator_path = "compositor", .output_port = "output", .device = DeviceId{0}});
  return compile(graph, std::move(options));
}

[[nodiscard]] PortId input_port(const ExecutionPlan& plan, std::string_view name) {
  const auto ports = plan.ports();
  const auto it = std::find_if(ports.begin(), ports.end(), [&](const auto& port) {
    return port.direction == PortDirection::kInput && port.local_name == name;
  });
  return it == ports.end() ? PortId{} : it->id;
}

[[nodiscard]] std::optional<TemporalTriggerPlanRecord> trigger_declaring(const ExecutionPlan& plan,
                                                                         PortId input) {
  for (const auto& record : plan.temporal_triggers()) {
    if (record.trigger_input == input ||
        std::find(record.declared_inputs.begin(), record.declared_inputs.end(), input) !=
            record.declared_inputs.end()) {
      return record;
    }
  }
  return std::nullopt;
}

[[nodiscard]] std::optional<InputSelectionPlanRecord> selection_for(const ExecutionPlan& plan,
                                                                    PortId input) {
  for (const auto& record : plan.input_selections()) {
    if (record.input == input) {
      return record;
    }
  }
  return std::nullopt;
}

TEST(CompositorOp, DefaultConstructsTwoInputsHeldForOneHundredMilliseconds) {
  const CompositorOp op;
  EXPECT_EQ(op.input_count(), 2U);
  EXPECT_EQ(op.max_input_age(), 100ms);
}

TEST(CompositorOp, NamesOneInputPortPerLayer) {
  CompositorOp op{4, 3ms};
  EXPECT_EQ(op.max_input_age(), 3ms);
  for (std::size_t index = 0; index < 4; ++index) {
    EXPECT_EQ(op.input(index).name(), "input_" + std::to_string(index));
  }
  EXPECT_EQ(op.output.name(), "output");
  EXPECT_THROW(static_cast<void>(op.input(4)), RuntimeError);
}

TEST(CompositorOp, RejectsOutOfRangeArguments) {
  EXPECT_THROW(CompositorOp{0}, RuntimeError);
  EXPECT_THROW(CompositorOp{CompositorOp::kMaxInputs + 1}, RuntimeError);
  EXPECT_THROW((CompositorOp{2, 0ns}), RuntimeError);
  EXPECT_THROW((CompositorOp{2, -1ns}), RuntimeError);
  EXPECT_NO_THROW(CompositorOp{CompositorOp::kMaxInputs});
}

TEST(CompositorOpContract, DrivesFromInputZeroAndHoldsSideLayers) {
  const ExecutionPlan plan = compile_composite_graph(3);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const PortId first = input_port(plan, "input_0");
  ASSERT_TRUE(first);
  const auto trigger = trigger_declaring(plan, first);
  ASSERT_TRUE(trigger.has_value());
  EXPECT_EQ(trigger->kind, TemporalRecordTriggerKind::kEach);
  EXPECT_EQ(trigger->trigger_input, first);

  // Key assertion: the driver carries no selector; every side layer is sampled by freshness and
  // held for the same bound when nothing fresh exists.
  EXPECT_FALSE(selection_for(plan, first).has_value());
  for (const char* name : {"input_1", "input_2"}) {
    const PortId port = input_port(plan, name);
    ASSERT_TRUE(port) << name;
    const auto side = selection_for(plan, port);
    ASSERT_TRUE(side.has_value()) << name;
    EXPECT_EQ(side->selector, InputSelectorKind::kLatestWithin) << name;
    EXPECT_EQ(side->max_age_ns, std::chrono::nanoseconds{100ms}.count()) << name;
    EXPECT_EQ(side->missing, TemporalRecordMissingKind::kReuseLast) << name;
  }
}

TEST(CompositorOpContract, TriggersOnEachSampleOfASingleInput) {
  const ExecutionPlan plan = compile_composite_graph(1);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const PortId only = input_port(plan, "input_0");
  ASSERT_TRUE(only);
  const auto trigger = trigger_declaring(plan, only);
  ASSERT_TRUE(trigger.has_value());
  EXPECT_EQ(trigger->kind, TemporalRecordTriggerKind::kEach);
  EXPECT_EQ(trigger->trigger_input, only);
}

class CompositorOpRun : public ::testing::TestWithParam<std::size_t> {};

TEST_P(CompositorOpRun, ComposesLayersToTheReference) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "[holoviz-skip] no CUDA device";
  }
  g_stats.reset();
  const ExecutionPlan plan = compile_composite_graph(GetParam());
  ASSERT_TRUE(plan.ok()) << plan.json();

  RunSession session = run_async(plan);
  run_until_done(session, 15s);
  expect_clean_stop(session);
  EXPECT_GE(g_stats.frames.load(), kTargetFrames);
  EXPECT_EQ(g_stats.metadata_mismatches.load(), 0U);
  EXPECT_EQ(g_stats.pixel_mismatches.load(), 0U);
}

INSTANTIATE_TEST_SUITE_P(LayerCounts, CompositorOpRun, ::testing::Values(1U, 2U, 3U, 5U, 32U),
                         [](const ::testing::TestParamInfo<std::size_t>& info) {
                           return "n" + std::to_string(info.param);
                         });

TEST(CompositorOpRun, KeepsInputZeroCadenceUnderASlowSideLayer) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "[holoviz-skip] no CUDA device";
  }
  g_stats.reset();
  SolidLayers::reset_side_publishes();
  const ExecutionPlan plan = compile_slow_side_layer_graph();
  ASSERT_TRUE(plan.ok()) << plan.json();

  RunSession session = run_async(plan);
  run_until_done(session, 15s);
  expect_clean_stop(session);

  // Key assertion: composites follow the 5 ms base, not the 25 ms side layer, and every one of
  // them -- fresh or held side sample -- matches the two-layer reference.
  EXPECT_GE(g_stats.frames.load(), kCadenceFrames);
  EXPECT_LT(SolidLayers::side_publishes() * 2U, g_stats.frames.load());
  EXPECT_EQ(g_stats.metadata_mismatches.load(), 0U);
  EXPECT_EQ(g_stats.pixel_mismatches.load(), 0U);
}

TEST(CompositorOpRun, FailsTheRunWhenLayerSizesDisagree) {
  if (!has_cuda_device()) {
    GTEST_SKIP() << "[holoviz-skip] no CUDA device";
  }
  g_stats.reset();
  const ExecutionPlan plan = compile_composite_graph(3, 1);
  ASSERT_TRUE(plan.ok()) << plan.json();

  RunSession session = run_async(plan);
  run_until_done(session, 15s);
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  EXPECT_EQ(g_stats.frames.load(), 0U);

  // Key assertion: compute() failed with a typed error that names the offending port.
  const auto diagnostics = session.diagnostics();
  const bool named_port = std::any_of(diagnostics.begin(), diagnostics.end(), [](const auto& d) {
    return d.detail && d.detail->error.code == ErrorCode::kInvalidArgument &&
           d.detail->error.message.find("input_1") != std::string::npos;
  });
  EXPECT_TRUE(named_port);
}

}  // namespace
}  // namespace holoscan::visualization

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return holoscan::visualization::test_util::skip_aware_exit_code(RUN_ALL_TESTS());
}
