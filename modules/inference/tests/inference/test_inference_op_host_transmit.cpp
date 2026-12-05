/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// InferenceOp with `transmit_on_cuda=false` emits each output into host memory. These tests run the
// identity model and check that the emitted host Tensor holds the input values. A one-model graph
// covers host and device inputs and model output buffers with static and dynamic dispatch. A
// two-model graph covers both output placements with sequential and parallel dispatch.

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/diagnostic.hpp>
#include <holoscan/core/domain/tensor.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/tensor_output_loan.hpp>
#include <holoscan/cuda_execution/cuda_stream_pool.hpp>
#include <holoscan/operators/inference/inference.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include "test_core.hpp"

namespace holoscan::ops {
namespace {

using namespace std::chrono_literals;

constexpr DLDataType kFloat32{kDLFloat, 32U, 1U};
constexpr std::array<std::int64_t, 4U> kModelShape{1, 3, 256, 256};
constexpr std::uint64_t kModelElements = 1U * 3U * 256U * 256U;
constexpr std::uint64_t kModelBytes = kModelElements * sizeof(float);
constexpr float kValue = 0.5F;

std::atomic<std::uint32_t> g_received{};
std::atomic<std::uint32_t> g_intact{};

// Emits one host or device float32 Tensor shaped like the identity model's input.
class FrameSource final : public Operator<> {
 public:
  explicit FrameSource(bool on_cuda) : on_cuda_(on_cuda), values_(kModelElements, kValue) {}

  void setup(OperatorSpec& spec) override {
    spec.output(output, "frame")
        .max_emits_per_compute(1U)
        .produces_tensor(TensorOutputSpec{
            .representation = {.memory_kind =
                                   on_cuda_ ? MemoryKind::kCudaDevice : MemoryKind::kHost,
                               .dtype = kFloat32,
                               .rank = 4U},
            .bounds = tensor_bounds(kModelBytes),
            .storage = TensorOutputStorage::kRuntimePool,
        });
  }

  [[nodiscard]] Contract contract() const override {
    Contract result;
    result.trigger(OnClock{.period = 1ms});
    return result;
  }

  [[nodiscard]] expected<void, Error> compute(ExecutionContext& context) override {
    if (emitted_) {
      return {};
    }
    emitted_ = true;
    auto loan = output.allocate_tensor(TensorLoanRequest{.shape = kModelShape, .dtype = kFloat32});
    if (!loan) {
      return make_unexpected(loan.error());
    }
    auto writer = on_cuda_ ? loan->write(context.cuda_stream()) : loan->write_host();
    if (!writer) {
      return make_unexpected(writer.error());
    }
    if (on_cuda_) {
      if (cudaMemcpyAsync(writer->data(),
                          values_.data(),
                          kModelBytes,
                          cudaMemcpyHostToDevice,
                          context.cuda_stream().get()) != cudaSuccess) {
        return make_unexpected(Error{ErrorCode::kFailure});
      }
    } else {
      std::fill_n(writer->data_as<float>(), kModelElements, kValue);
    }
    auto committed = std::move(*writer).commit();
    if (!committed) {
      return make_unexpected(committed.error());
    }
    return output.emit(std::move(*loan));
  }

  Output<Tensor> output;

 private:
  bool on_cuda_;
  std::vector<float> values_;
  bool emitted_{};
};

// Receives host Tensors and checks every element survived the identity model.
class HostScoreSink final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.input(input, "scores")
        .expects_tensor(TensorInputSpec{.representation = {.memory_kind = MemoryKind::kHost}});
  }

  [[nodiscard]] expected<void, Error> compute(ExecutionContext&) override {
    auto tensor = input.receive_data();
    if (!tensor) {
      return {};
    }
    const auto* values = static_cast<const float*>(tensor->data());
    const bool intact =
        static_cast<std::uint64_t>(tensor->nbytes()) == kModelBytes && values != nullptr &&
        std::all_of(values, values + kModelElements, [](float value) { return value == kValue; });
    if (intact) {
      g_intact.fetch_add(1U, std::memory_order_acq_rel);
    }
    g_received.fetch_add(1U, std::memory_order_acq_rel);
    return {};
  }

  Input<Tensor> input;
};

class InferenceOpHostTransmitTest
    : public HoloInferTests,
      public ::testing::WithParamInterface<std::tuple<bool, bool, bool>> {
 protected:
  void TearDown() override { cleanup_engines(); }
};

// Key setup: device input keeps kFast/kDynFast eligible; host input exercises kStandard.
// Both output placements transmit into a host loan, covering device-to-host and host-to-host
// copies.
//
// source --frame (host/device)--> inference --scores (host)--> sink
// REQ: INFERENCE-001
TEST_P(InferenceOpHostTransmitTest, EmitsTheModelOutputIntoHostMemory) {
  g_received.store(0U);
  g_intact.store(0U);
  InferenceOpParams params;
  params.model_path_map = {{"model", model_folder + "identity_model.onnx"}};
  params.input_map = {{"model", {"frame"}}};
  params.output_map = {{"model", {"scores"}}};
  const auto [input_on_cuda, output_on_cuda, dynamic_input_dims] = GetParam();
  params.input_on_cuda = input_on_cuda;
  params.output_on_cuda = output_on_cuda;
  params.dynamic_input_dims = dynamic_input_dims;
  params.transmit_on_cuda = false;
  params.enable_cuda_graphs = false;
  params.parallel_inference = false;

  Graph graph{"inference-op-host-transmit"};
  auto source = graph.op<FrameSource>("source", input_on_cuda);
  auto inference = graph.op<InferenceOp>("inference", std::move(params));
  auto sink = graph.op<HostScoreSink>("sink");
  graph.add_flow(source->output, *inference->input_port("frame"));
  graph.add_flow(*inference->output_port("scores"), sink->input);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("inference-test-clock"));
  CompileOptions options;
  if (input_on_cuda) {
    options.deployment.bind_tensor_output_device(TensorOutputDevicePlacement{
        .operator_path = "source",
        .output_port = "frame",
        .device = DeviceId{0},
    });
  }
  const ExecutionPlan plan = compile(graph, std::move(options));
  ASSERT_TRUE(plan.ok()) << plan.json();

  RunSession session = run_async(plan);
  // Building the TensorRT engine at startup can take a while on a cold cache.
  for (int waited = 0; waited < 1200 && g_received.load() == 0U && !session.wait_for(100ms);
       ++waited) {
  }
  session.request_stop();
  session.wait();

  std::string tokens;
  for (const Diagnostic& diagnostic : session.diagnostics()) {
    tokens += diagnostic.token + " ";
  }
  // Key assertion: the host consumer sees every model result byte after the copy completes.
  EXPECT_EQ(g_received.load(), 1U) << tokens;
  EXPECT_EQ(g_intact.load(), 1U) << tokens;
  EXPECT_EQ(session.termination(), RunTermination::kStopped) << tokens;
}

INSTANTIATE_TEST_SUITE_P(ModelOutputPlacement, InferenceOpHostTransmitTest,
                         ::testing::Combine(::testing::Bool(), ::testing::Bool(),
                                            ::testing::Bool()),
                         ([](const ::testing::TestParamInfo<std::tuple<bool, bool, bool>>& info) {
                           const auto [input_on_cuda, output_on_cuda, dynamic_input_dims] =
                               info.param;
                           return std::string(input_on_cuda ? "DeviceInput" : "HostInput") +
                                  (output_on_cuda ? "DeviceOutput" : "HostOutput") +
                                  (dynamic_input_dims ? "Dynamic" : "Static");
                         }));

constexpr std::uint32_t kFramePairCount = 2U;

// Emits a fixed number of aligned device frame pairs for EmitsEachModelOutputIntoHostMemory.
// Each pair carries the activation's capture time and distinct values for the two models.
class DeviceFramePairSource final : public Operator<> {
 public:
  DeviceFramePairSource(float value_a, float value_b)
      : values_a_(kModelElements, value_a), values_b_(kModelElements, value_b) {}

  void setup(OperatorSpec& spec) override {
    const TensorOutputSpec frame{
        .representation = {.memory_kind = MemoryKind::kCudaDevice, .dtype = kFloat32, .rank = 4U},
        .bounds = tensor_bounds(kModelBytes),
        .storage = TensorOutputStorage::kRuntimePool,
    };
    spec.output(output_a, "frame_a").max_emits_per_compute(1U).produces_tensor(frame);
    spec.output(output_b, "frame_b").max_emits_per_compute(1U).produces_tensor(frame);
  }

  [[nodiscard]] Contract contract() const override {
    Contract result;
    result.trigger(OnClock{.period = 1ms});
    return result;
  }

  [[nodiscard]] expected<void, Error> compute(ExecutionContext& context) override {
    if (emitted_pairs_ == kFramePairCount) {
      return {};
    }
    ++emitted_pairs_;
    if (auto emitted = emit_frame(context, output_a, values_a_); !emitted) {
      return emitted;
    }
    return emit_frame(context, output_b, values_b_);
  }

  Output<Tensor> output_a;
  Output<Tensor> output_b;

 private:
  [[nodiscard]] static expected<void, Error> emit_frame(ExecutionContext& context,
                                                        Output<Tensor>& output,
                                                        const std::vector<float>& values) {
    auto loan = output.allocate_tensor(TensorLoanRequest{.shape = kModelShape, .dtype = kFloat32});
    if (!loan) {
      return make_unexpected(loan.error());
    }
    auto writer = loan->write(context.cuda_stream());
    if (!writer) {
      return make_unexpected(writer.error());
    }
    if (cudaMemcpyAsync(writer->data(),
                        values.data(),
                        kModelBytes,
                        cudaMemcpyHostToDevice,
                        context.cuda_stream().get()) != cudaSuccess) {
      return make_unexpected(Error{ErrorCode::kFailure});
    }
    auto committed = std::move(*writer).commit();
    if (!committed) {
      return make_unexpected(committed.error());
    }
    // InferenceOp aligns its inputs on capture time.
    return output.emit(std::move(*loan), EmitOptions{.capture_time = context.activation_time()});
  }

  std::vector<float> values_a_;
  std::vector<float> values_b_;
  std::uint32_t emitted_pairs_{};
};

// Per-sink receipt counters for the two-model graph, indexed by ExpectedValueSink::index_.
std::array<std::atomic<std::uint32_t>, 2U> g_pair_received{};
std::array<std::atomic<std::uint32_t>, 2U> g_pair_intact{};

// Receives host Tensors and counts those whose every element equals `expected`.
class ExpectedValueSink final : public Operator<> {
 public:
  ExpectedValueSink(std::size_t index, float expected) : index_(index), expected_(expected) {}

  void setup(OperatorSpec& spec) override {
    spec.input(input, "scores")
        .expects_tensor(TensorInputSpec{.representation = {.memory_kind = MemoryKind::kHost}});
  }

  [[nodiscard]] expected<void, Error> compute(ExecutionContext&) override {
    auto tensor = input.receive_data();
    if (!tensor) {
      return {};
    }
    const auto* values = static_cast<const float*>(tensor->data());
    const bool intact =
        static_cast<std::uint64_t>(tensor->nbytes()) == kModelBytes && values != nullptr &&
        std::all_of(values, values + kModelElements, [this](float v) { return v == expected_; });
    if (intact) {
      g_pair_intact.at(index_).fetch_add(1U, std::memory_order_acq_rel);
    }
    g_pair_received.at(index_).fetch_add(1U, std::memory_order_acq_rel);
    return {};
  }

  Input<Tensor> input;

 private:
  std::size_t index_;
  float expected_;
};

class InferenceOpMultiModelHostOutputTest
    : public HoloInferTests,
      public ::testing::WithParamInterface<std::tuple<bool, bool, bool>> {
 protected:
  void TearDown() override { cleanup_engines(); }
};

// Key setup: two independent identity models with device inputs and host transmission.
// Host model output buffers select kStandard; device buffers select kSeqFast/kParFast or their
// dynamic variants. Each model receives a distinct value, so a zero-filled or swapped output
// is detected. Parameters vary parallel_inference, output_on_cuda, and dynamic_input_dims,
// with a stream pool large enough for one stream per model.
//
//            --frame_a (0.25, device)--> +-----------+ --scores_a (host)--> sink_a
//   source                                | inference |
//            --frame_b (0.75, device)--> +-----------+ --scores_b (host)--> sink_b
// REQ: INFERENCE-001
TEST_P(InferenceOpMultiModelHostOutputTest, EmitsEachModelOutputIntoHostMemory) {
  constexpr float kValueA = 0.25F;
  constexpr float kValueB = 0.75F;
  for (std::size_t index = 0U; index < 2U; ++index) {
    g_pair_received.at(index).store(0U);
    g_pair_intact.at(index).store(0U);
  }
  InferenceOpParams params;
  params.model_path_map = {{"model_a", model_folder + "identity_model.onnx"},
                           {"model_b", model_folder + "identity_model.onnx"}};
  params.input_map = {{"model_a", {"frame_a"}}, {"model_b", {"frame_b"}}};
  params.output_map = {{"model_a", {"scores_a"}}, {"model_b", {"scores_b"}}};
  params.input_on_cuda = true;
  const auto [parallel_inference, output_on_cuda, dynamic_input_dims] = GetParam();
  params.output_on_cuda = output_on_cuda;
  params.dynamic_input_dims = dynamic_input_dims;
  params.transmit_on_cuda = false;
  params.enable_cuda_graphs = false;
  params.parallel_inference = parallel_inference;
  params.cuda_stream_pool = std::make_shared<CudaStreamPool>(CudaStreamPool::Config{});

  Graph graph{"inference-op-multi-model-host-output"};
  auto source = graph.op<DeviceFramePairSource>("source", kValueA, kValueB);
  auto inference = graph.op<InferenceOp>("inference", std::move(params));
  auto sink_a = graph.op<ExpectedValueSink>("sink_a", 0U, kValueA);
  auto sink_b = graph.op<ExpectedValueSink>("sink_b", 1U, kValueB);
  // Each edge can hold the whole burst even if its consumer has yet to run.
  const ConnectionOptions connection{.queue_depth = kFramePairCount};
  graph.add_flow(source->output_a, *inference->input_port("frame_a"), connection);
  graph.add_flow(source->output_b, *inference->input_port("frame_b"), connection);
  graph.add_flow(*inference->output_port("scores_a"), sink_a->input, connection);
  graph.add_flow(*inference->output_port("scores_b"), sink_b->input, connection);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("inference-test-clock"));
  CompileOptions options;
  for (const char* port : {"frame_a", "frame_b"}) {
    options.deployment.bind_tensor_output_device(TensorOutputDevicePlacement{
        .operator_path = "source",
        .output_port = port,
        .device = DeviceId{0},
    });
  }
  const ExecutionPlan plan = compile(graph, std::move(options));
  ASSERT_TRUE(plan.ok()) << plan.json();

  RunSession session = run_async(plan);
  // Building the TensorRT engines at startup can take a while on a cold cache.
  for (int waited = 0; waited < 1200 &&
                       (g_pair_received.at(0U).load() < kFramePairCount ||
                        g_pair_received.at(1U).load() < kFramePairCount) &&
                       !session.wait_for(100ms);
       ++waited) {
  }
  session.request_stop();
  session.wait();

  std::string tokens;
  for (const Diagnostic& diagnostic : session.diagnostics()) {
    tokens += diagnostic.token + " ";
  }
  // Key assertion: each sink receives every result with the expected values from its model.
  for (std::size_t index = 0U; index < 2U; ++index) {
    EXPECT_EQ(g_pair_received.at(index).load(), kFramePairCount)
        << "sink " << index << ": " << tokens;
    EXPECT_EQ(g_pair_intact.at(index).load(), kFramePairCount)
        << "sink " << index << ": " << tokens;
  }
  EXPECT_EQ(session.termination(), RunTermination::kStopped) << tokens;
}

INSTANTIATE_TEST_SUITE_P(Dispatch, InferenceOpMultiModelHostOutputTest,
                         ::testing::Combine(::testing::Bool(), ::testing::Bool(),
                                            ::testing::Bool()),
                         ([](const ::testing::TestParamInfo<std::tuple<bool, bool, bool>>& info) {
                           const auto [parallel_inference, output_on_cuda, dynamic_input_dims] =
                               info.param;
                           return std::string(parallel_inference ? "Parallel" : "Sequential") +
                                  (output_on_cuda ? "DeviceOutput" : "HostOutput") +
                                  (dynamic_input_dims ? "Dynamic" : "Static");
                         }));

}  // namespace
}  // namespace holoscan::ops
