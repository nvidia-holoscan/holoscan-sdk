/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// InferenceOp loads its models at Discover and binds each output's element type, rank, and byte
// span there. These tests run a one-model graph on the identity model to show that a consumer's
// requirement is proved by those bound facts, not left unproved at compile.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <span>
#include <string>
#include <utility>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/diagnostic.hpp>
#include <holoscan/core/domain/tensor.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/lifecycle.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/tensor_output_loan.hpp>
#include <holoscan/operators/inference/inference.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include "output_byte_span.hpp"
#include "test_core.hpp"

namespace holoscan::ops {
namespace {

using namespace std::chrono_literals;

constexpr DLDataType kFloat32{kDLFloat, 32U, 1U};
constexpr DLDataType kFloat16{kDLFloat, 16U, 1U};
constexpr std::array<std::int64_t, 4U> kModelShape{1, 3, 256, 256};
constexpr std::uint64_t kModelBytes = 1U * 3U * 256U * 256U * sizeof(float);

std::atomic<std::uint32_t> g_received{};
std::atomic<bool> g_send_again{};
std::atomic<bool> g_fail_warmup_once{};
std::atomic<bool> g_fail_start_once{};

// Emits one host float32 Tensor shaped like the identity model's input.
class FrameSource final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.output(output, "frame")
        .max_emits_per_compute(1U)
        .produces_tensor(TensorOutputSpec{
            .representation = {.memory_kind = MemoryKind::kHost, .dtype = kFloat32, .rank = 4U},
            .bounds = tensor_bounds(kModelBytes),
            .storage = TensorOutputStorage::kRuntimePool,
        });
  }

  [[nodiscard]] Contract contract() const override {
    Contract result;
    result.trigger(OnClock{.period = 1ms});
    return result;
  }

  [[nodiscard]] expected<void, Error> compute(ExecutionContext&) override {
    if (emitted_ && !g_send_again.exchange(false)) {
      return {};
    }
    emitted_ = true;
    auto loan = output.allocate_tensor(TensorLoanRequest{.shape = kModelShape, .dtype = kFloat32});
    if (!loan) {
      return make_unexpected(loan.error());
    }
    auto writer = loan->write_host();
    if (!writer) {
      return make_unexpected(writer.error());
    }
    std::fill_n(writer->data_as<float>(), kModelBytes / sizeof(float), 0.5F);
    auto committed = std::move(*writer).commit();
    if (!committed) {
      return make_unexpected(committed.error());
    }
    return output.emit(std::move(*loan));
  }

  Output<Tensor> output;

 private:
  bool emitted_{};
};

// Requires rank-4 device Tensors of one element type.
class ScoreSink final : public Operator<> {
 public:
  explicit ScoreSink(DLDataType dtype) : dtype_(dtype) {}

  void setup(OperatorSpec& spec) override {
    spec.input(input, "scores")
        .expects_tensor(TensorInputSpec{.representation = {.memory_kind = MemoryKind::kCudaDevice,
                                                           .dtype = dtype_,
                                                           .rank = 4U}});
    spec.lifecycle()
        .stage(LifecycleStage::kWarmUp, &ScoreSink::warm_up)
        .stage(LifecycleStage::kStart, &ScoreSink::on_start);
  }

  LifecycleStatus warm_up(LifecycleContext& context) noexcept {
    if (context.transition_phase() == LifecycleTransitionPhase::kRestartForward &&
        g_fail_warmup_once.exchange(false)) {
      context.report_error(ErrorCode::kFailure, "one-shot WarmUp failure");
      return LifecycleStatus::kFatalFailure;
    }
    return LifecycleStatus::kOk;
  }

  LifecycleStatus on_start(LifecycleContext& context) noexcept {
    if (context.transition_phase() == LifecycleTransitionPhase::kRestartForward &&
        g_fail_start_once.exchange(false)) {
      context.report_error(ErrorCode::kFailure, "one-shot Start failure");
      return LifecycleStatus::kFatalFailure;
    }
    return LifecycleStatus::kOk;
  }

  [[nodiscard]] expected<void, Error> compute(ExecutionContext&) override {
    if (input.receive()) {
      g_received.fetch_add(1U, std::memory_order_acq_rel);
    }
    return {};
  }

  Input<Tensor> input;

 private:
  DLDataType dtype_;
};

class InferenceOpContractTest : public HoloInferTests {
 protected:
  void TearDown() override {
    g_send_again.store(false);
    g_fail_warmup_once.store(false);
    g_fail_start_once.store(false);
    cleanup_engines();
  }

  [[nodiscard]] ExecutionPlan compile_pipeline(DLDataType sink_dtype, bool restarting = false) {
    InferenceOpParams params;
    params.model_path_map = {{"model", model_folder + "identity_model.onnx"}};
    params.input_map = {{"model", {"frame"}}};
    params.output_map = {{"model", {"scores"}}};
    params.input_on_cuda = false;
    params.enable_cuda_graphs = false;
    params.parallel_inference = false;

    Graph graph{"inference-op-contract"};
    auto source = graph.op<FrameSource>("source");
    auto inference = graph.op<InferenceOp>("inference", std::move(params));
    auto sink = graph.op<ScoreSink>("sink", sink_dtype);
    graph.add_flow(source->output, *inference->input_port("frame"));
    graph.add_flow(*inference->output_port("scores"), sink->input);
    graph.set_default_clock(graph.add_clock<RealtimeClock>("inference-test-clock"));
    CompileOptions options;
    options.missing_tensor_evidence = holoscan::MissingEvidencePolicy::kReject;
    options.missing_field_evidence = holoscan::MissingEvidencePolicy::kReject;
    options.deployment.bind_tensor_output_device(TensorOutputDevicePlacement{
        .operator_path = "inference",
        .output_port = "scores",
        .device = DeviceId{0},
    });
    if (restarting) {
      graph.lifecycle()
          .before(inference, sink, LifecycleStage::kStart)
          .allow_external_restart(inference);
      options.lifecycle_transactions = LifecycleTransactionOptions{.max_pending_requests = 8U,
                                                                   .max_pending_transactions = 8U,
                                                                   .max_receipts = 16U,
                                                                   .max_fenced_operators = 8U,
                                                                   .max_candidate_generations = 8U,
                                                                   .max_events = 1024U,
                                                                   .max_audit_records = 32U,
                                                                   .max_quiesce_records = 64U,
                                                                   .max_rollback_records = 64U};
    }
    return compile(graph, std::move(options));
  }
};

// Compilation leaves the sink's element type and rank to the model, and the loaded identity model
// proves them at Discover: the scores arrive.
// REQ: LIFECYCLE-015
TEST_F(InferenceOpContractTest, LoadedModelProvesTheConsumerRequirement) {
  g_received.store(0U);
  const ExecutionPlan plan = compile_pipeline(kFloat32);
  ASSERT_TRUE(plan.ok()) << plan.json();
  ASSERT_EQ(plan.port_contract_obligations().size(), 1U) << plan.json();

  RunSession session = run_async(plan);
  // Building the TensorRT engine at Discover can take a while on a cold cache.
  for (int waited = 0; waited < 1200 && g_received.load() == 0U && !session.wait_for(100ms);
       ++waited) {
  }
  session.request_stop();
  session.wait();

  std::string tokens;
  for (const Diagnostic& diagnostic : session.diagnostics()) {
    tokens += diagnostic.token + " ";
  }
  EXPECT_EQ(g_received.load(), 1U) << tokens;
  EXPECT_EQ(session.termination(), RunTermination::kStopped) << tokens;
}

// The identity model emits float32, so a float16 consumer fails when Discover completes, naming
// the connection and the element type, before any allocation.
// REQ: LIFECYCLE-015
TEST_F(InferenceOpContractTest, LoadedModelRefutesAMismatchedConsumer) {
  g_received.store(0U);
  const ExecutionPlan plan = compile_pipeline(kFloat16);
  ASSERT_TRUE(plan.ok()) << plan.json();

  RunSession session = run_async(plan);
  session.wait();

  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  const auto diagnostics = session.diagnostics();
  const auto mismatch =
      std::ranges::find(diagnostics, "PORT_CONTRACT_BINDING_MISMATCH", &Diagnostic::token);
  ASSERT_NE(mismatch, diagnostics.end());
  ASSERT_TRUE(mismatch->detail.has_value());
  const std::string text = mismatch->detail->error.message;
  EXPECT_NE(text.find("inference.scores -> sink.scores"), std::string::npos) << text;
  EXPECT_NE(text.find("dtype provided float32, required float16"), std::string::npos) << text;
  EXPECT_EQ(g_received.load(), 0U);
}

// InferenceOp binds each loaded model output's byte span. The measurement keeps an open extent
// open, and never wraps a span too large to count into a small one.
// REQ: LIFECYCLE-016
TEST(InferenceOpOutputByteSpan, MeasuresKnownSpansAndKeepsOpenExtentsOpen) {
  constexpr std::uint64_t kCapacity = 256ULL * 1024ULL * 1024ULL;
  // Exactly the 256 MiB capacity, and the first float32 shape past it.
  constexpr std::array<std::int64_t, 4U> kAtCapacity{1, 1, 8192, 8192};
  constexpr std::array<std::int64_t, 4U> kAboveCapacity{1, 1, 8193, 8192};
  EXPECT_EQ(detail::output_byte_span(kFloat32, kAtCapacity).bytes, kCapacity);
  EXPECT_EQ(detail::output_byte_span(kFloat32, kAboveCapacity).bytes, 268'468'224U);
  EXPECT_EQ(detail::output_byte_span(kFloat16, kModelShape).bytes, kModelBytes / 2U);

  constexpr std::array<std::int64_t, 3U> kOverflowing{1LL << 32, 1LL << 32, 2};
  const auto overflowing = detail::output_byte_span(kFloat32, kOverflowing);
  EXPECT_TRUE(overflowing.overflows);
  EXPECT_FALSE(overflowing.bytes.has_value());

  constexpr std::array<std::int64_t, 4U> kOpen{-1, 3, 256, 256};
  const auto open = detail::output_byte_span(kFloat32, kOpen);
  EXPECT_FALSE(open.overflows);
  EXPECT_FALSE(open.bytes.has_value());
}

// REQ: LIFECYCLE-015
TEST_F(InferenceOpContractTest, AllocateRollbackRetainsModelsAndDiscoverRestartsReplaceThem) {
  g_received.store(0U);
  const auto plan = compile_pipeline(kFloat32, true);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  const auto received = [&](std::uint32_t count) {
    for (int attempt = 0; attempt < 1200 && g_received.load() < count; ++attempt) {
      if (session.wait_for(100ms))
        break;
    }
    return g_received.load() >= count;
  };
  ASSERT_TRUE(received(1U));
  const auto declared_target =
      std::ranges::find_if(plan.lifecycle_restart_targets(),
                           [](const auto& item) { return item.external_control_allowed; });
  ASSERT_NE(declared_target, plan.lifecycle_restart_targets().end());
  const auto target = session.operator_ref(declared_target->target);
  ASSERT_TRUE(target);
  const std::array targets{*target};
  const std::array stages{LifecycleStage::kAllocate, LifecycleStage::kDiscover};
  auto control =
      session.lifecycle_control({.allowed_targets = targets, .allowed_from_stages = stages});
  ASSERT_TRUE(control);

  std::uint32_t count = 1U;
  for (const auto [stage, after_start] : std::array{std::pair{LifecycleStage::kAllocate, false},
                                                    std::pair{LifecycleStage::kAllocate, true},
                                                    std::pair{LifecycleStage::kDiscover, false}}) {
    (after_start ? g_fail_start_once : g_fail_warmup_once).store(true);
    const auto failed = control->request_restart(*target, {.from_stage = stage});
    ASSERT_TRUE(failed);
    const auto rolled_back = control->await(*failed, 30s);
    ASSERT_TRUE(rolled_back);
    EXPECT_EQ(rolled_back->state, LifecycleTransactionState::kRolledBack);
    g_send_again.store(true);
    ASSERT_TRUE(received(++count));
  }

  for (const auto stage : stages) {
    const auto receipt = control->request_restart(*target, {.from_stage = stage});
    ASSERT_TRUE(receipt);
    const auto completed = control->await(*receipt, 30s);
    ASSERT_TRUE(completed);
    EXPECT_EQ(completed->state, LifecycleTransactionState::kPublished);
    g_send_again.store(true);
    ASSERT_TRUE(received(++count));
  }
  session.request_stop();
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kStopped);
}

}  // namespace
}  // namespace holoscan::ops
