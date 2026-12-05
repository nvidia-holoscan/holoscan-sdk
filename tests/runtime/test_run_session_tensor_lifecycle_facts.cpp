/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <holoscan/authoring/register_payload.hpp>
#include <holoscan/core/compile.hpp>
#include <holoscan/core/diagnostic.hpp>
#include <holoscan/core/domain/tensor.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/lifecycle.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/readiness_source.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/tensor_output_loan.hpp>
#include <holoscan/memory/tensor_storage.hpp>
#include <holoscan/memory/unbounded_allocator.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include "compiler/execution_plan_state.hpp"
#include "run_session_test_support.hpp"
#include "runtime/graph_exec.hpp"
#include "runtime/runtime_tensor_fact_state.hpp"
#include "runtime/runtime_test_access.hpp"
#include "runtime_channel_binding_schema_tensor_test_support.hpp"

namespace holoscan {
namespace {

using namespace std::chrono_literals;

constexpr DLDataType kFloat32{kDLFloat, 32U, 1U};
constexpr DLDataType kFloat64{kDLFloat, 64U, 1U};
constexpr DLDataType kInt32{kDLInt, 32U, 1U};
constexpr std::uint64_t kEnvelopeBytes = 4096U;

// What a test's operators bind during Discover and emit afterwards.
struct LifecycleFactProbe {
  static void reset() {
    const std::lock_guard lock(mutex);
    bound_dtype = kFloat32;
    bound_rank = 2U;
    bound_bytes = kEnvelopeBytes;
    skip_binding = false;
    emit_dtype = kFloat32;
    restart_dtype = kFloat32;
    bind_error.reset();
    emit_error.reset();
    received = 0U;
    emitted = false;
    restarted = false;
    restored_starts = 0U;
    startup_control.reset();
    first_receipt_startup_calls.reset();
  }

  static void record_emit(std::optional<ErrorCode> error) {
    {
      const std::lock_guard lock(mutex);
      emitted = true;
      emit_error = error;
    }
    cv.notify_all();
  }

  static void record_receive() {
    {
      const std::lock_guard lock(mutex);
      if (received == 0U && startup_control) {
        first_receipt_startup_calls =
            startup_control->startup_calls.load(std::memory_order_acquire);
      }
      ++received;
    }
    cv.notify_all();
  }

  [[nodiscard]] static bool wait_for_receipts(std::uint32_t count) {
    std::unique_lock lock(mutex);
    return cv.wait_for(lock, 5s, [count] { return received >= count || emit_error; });
  }

  [[nodiscard]] static bool wait_for_emit() {
    std::unique_lock lock(mutex);
    return cv.wait_for(lock, 5s, [] { return emitted && (emit_error || received != 0U); });
  }

  static inline std::mutex mutex;
  static inline std::condition_variable cv;
  static inline DLDataType bound_dtype{kFloat32};
  static inline std::uint32_t bound_rank{2U};
  static inline std::uint64_t bound_bytes{kEnvelopeBytes};
  static inline bool skip_binding{};
  static inline DLDataType emit_dtype{kFloat32};
  static inline std::optional<ErrorCode> bind_error;
  static inline std::optional<ErrorCode> emit_error;
  static inline std::uint32_t received{};
  static inline bool emitted{};
  static inline DLDataType restart_dtype{kFloat32};
  static inline bool restarted{};
  static inline std::uint32_t restored_starts{};
  static inline std::shared_ptr<detail::RuntimeResourceLifecycleTestControl> startup_control;
  static inline std::optional<unsigned> first_receipt_startup_calls;
};

constexpr std::array<std::int64_t, 2U> kRank2Shape{2, 4};

// Emit one Tensor of the probe's element type, rank 2 unless `shape` says otherwise, once, and
// record the outcome.
void emit_once(Output<Tensor>& output, bool& emitted,
               std::span<const std::int64_t> shape = kRank2Shape) {
  if (emitted) {
    return;
  }
  emitted = true;
  DLDataType dtype{};
  {
    const std::lock_guard lock(LifecycleFactProbe::mutex);
    dtype = LifecycleFactProbe::emit_dtype;
  }
  auto loan = output.allocate_tensor(TensorLoanRequest{.shape = shape, .dtype = dtype});
  if (!loan) {
    LifecycleFactProbe::record_emit(loan.error().code);
    return;
  }
  auto writer = loan->write_host();
  if (!writer) {
    LifecycleFactProbe::record_emit(writer.error().code);
    return;
  }
  auto committed = std::move(*writer).commit();
  if (!committed) {
    LifecycleFactProbe::record_emit(committed.error().code);
    return;
  }
  auto published = output.emit(std::move(*loan));
  LifecycleFactProbe::record_emit(published ? std::nullopt : std::optional{published.error().code});
}

// A model runner: its output pool is sized from an envelope at setup, and the element type, rank,
// and bounds bind when the model loads at Discover.
class ModelRunner final : public Operator<> {
 public:
  explicit ModelRunner(bool poison_start = false, bool scalar_frontend = false)
      : poison_start_(poison_start), scalar_frontend_(scalar_frontend) {}

  void setup(OperatorSpec& spec) override {
    spec.output(output, "scores")
        .max_emits_per_compute(1U)
        .produces_tensor(TensorOutputSpec{
            .representation = {.memory_kind = MemoryKind::kHost},
            .bounds = TensorBounds{.max_rank = 8U, .max_byte_span = kEnvelopeBytes},
            .storage = TensorOutputStorage::kRuntimePool,
        })
        .lifecycle_tensor_facts(LifecycleStage::kDiscover,
                                TensorFact::kDtype | TensorFact::kRank | TensorFact::kBounds);
    spec.lifecycle().stage(LifecycleStage::kDiscover, &ModelRunner::discover);
    if (poison_start_) {
      spec.lifecycle().stage(LifecycleStage::kStart, &ModelRunner::on_start);
    }
  }

  [[nodiscard]] Contract contract() const override {
    Contract result;
    result.trigger(OnClock{.period = 1ms});
    return result;
  }

  LifecycleStatus discover(LifecycleContext& context) noexcept {
    const std::lock_guard lock(LifecycleFactProbe::mutex);
    if (LifecycleFactProbe::skip_binding) {
      return LifecycleStatus::kOk;
    }
    auto bound =
        context.bind_tensor_facts(output,
                                  TensorRepresentation{.dtype = LifecycleFactProbe::bound_dtype,
                                                       .rank = LifecycleFactProbe::bound_rank},
                                  TensorBounds{.max_byte_span = LifecycleFactProbe::bound_bytes});
    if (!bound) {
      LifecycleFactProbe::bind_error = bound.error().code;
      return LifecycleStatus::kFatalFailure;
    }
    return LifecycleStatus::kOk;
  }

  LifecycleStatus on_start(LifecycleContext& context) noexcept {
    const auto result =
        scalar_frontend_
            ? authoring::detail::PayloadRegistrationThunks<
                  std::uint32_t>::bind_lifecycle_tensor_facts(context, {}, {}, std::nullopt)
            : context.bind_tensor_facts(output,
                                        TensorRepresentation{.dtype = kFloat32, .rank = 2U},
                                        tensor_bounds(kEnvelopeBytes));
    const std::lock_guard lock(LifecycleFactProbe::mutex);
    if (!result) {
      LifecycleFactProbe::bind_error = result.error().code;
    }
    return LifecycleStatus::kOk;  // The callback deliberately swallows the binding failure.
  }

  [[nodiscard]] expected<void, Error> compute(ExecutionContext&) override {
    emit_once(output, emitted_);
    return {};
  }

  Output<Tensor> output;

 private:
  bool poison_start_{};
  bool scalar_frontend_{};
  bool emitted_{};
};

struct SeededTensorFactsProbe {
  std::shared_ptr<detail::RuntimeResourceLifecycleTestControl> startup_control;
  std::shared_ptr<std::atomic<std::uint32_t>> rejected_releases;
  ErrorCode bind_error{ErrorCode::kSuccess};
  ErrorCode rejected_error{ErrorCode::kSuccess};
  WorkActivationReason reason{};
  unsigned computes{};
  unsigned receipts{};
  unsigned startup_calls_at_compute{};
  bool caller_retained{};
  bool accepted{};
};

class SeededDiscoverTensorSource final : public Operator<> {
 public:
  SeededDiscoverTensorSource(std::shared_ptr<SeededTensorFactsProbe> probe, bool poison_start)
      : probe_(std::move(probe)), poison_start_(poison_start) {}

  void setup(OperatorSpec& spec) override {
    spec.notification_source(notification_, "notification")
        .capacity(1U)
        .sender_reference_capacity(1U);
    spec.output(output, "scores")
        .max_emits_per_compute(1U)
        .produces_tensor(TensorOutputSpec{
            .representation = {.memory_kind = MemoryKind::kHost},
            .bounds = TensorBounds{.max_rank = 8U, .max_byte_span = kEnvelopeBytes}})
        .lifecycle_tensor_facts(LifecycleStage::kDiscover,
                                TensorFact::kDtype | TensorFact::kRank | TensorFact::kBounds);
    spec.lifecycle().stage(LifecycleStage::kDiscover, &SeededDiscoverTensorSource::discover);
    spec.lifecycle().stage(LifecycleStage::kStart, &SeededDiscoverTensorSource::on_start);
  }

  Contract contract() const override {
    Contract result;
    result.trigger(OnNotified{notification_}).allow_continuation().seed_on_run_start();
    return result;
  }

  LifecycleStatus discover(LifecycleContext& context) noexcept {
    const auto bound = context.bind_tensor_facts(
        output, TensorRepresentation{.dtype = kFloat32, .rank = 2U}, tensor_bounds(kEnvelopeBytes));
    return bound ? LifecycleStatus::kOk : LifecycleStatus::kFatalFailure;
  }

  LifecycleStatus on_start(LifecycleContext& context) noexcept {
    if (poison_start_) {
      const auto bound =
          context.bind_tensor_facts(output,
                                    TensorRepresentation{.dtype = kFloat32, .rank = 2U},
                                    tensor_bounds(kEnvelopeBytes));
      probe_->bind_error = bound ? ErrorCode::kSuccess : bound.error().code;
    }
    return LifecycleStatus::kOk;  // Deliberately swallow the unauthorized Start binding.
  }

  expected<void, Error> compute(ExecutionContext& context) override {
    ++probe_->computes;
    probe_->startup_calls_at_compute = probe_->startup_control->startup_calls.load();
    const auto reason = context.activation_reason();
    if (!reason)
      return make_unexpected(reason.error());
    probe_->reason = *reason;
    {
      // UInt64/rank1 fits the setup envelope and unrestricted sink, but not Discover's facts.
      auto invalid =
          detail::runtime_channel_binding_schema_tensor_test::make_owned_tensor_sample(7U);
      if (!invalid)
        return make_unexpected(std::move(invalid).error());
      probe_->rejected_releases = invalid->releases;
      const auto rejected = output.try_emit(invalid->tensor);
      probe_->rejected_error = rejected ? ErrorCode::kSuccess : rejected.error().code;
      probe_->caller_retained =
          invalid->tensor.data() == invalid->data && invalid->releases->load() == 0U;
      if (rejected || rejected.error().code != ErrorCode::kInvalidArgument)
        return make_unexpected(
            Error{ErrorCode::kFailure, "Discover-bound Tensor was not rejected"});
    }
    auto valid = make_tensor(kRank2Shape,
                             kFloat32,
                             std::nullopt,
                             MemoryStorageType::kSystem,
                             std::make_shared<UnboundedAllocator>());
    if (!valid)
      return make_unexpected(std::move(valid).error());
    auto accepted = output.try_emit(*valid);
    if (!accepted)
      return make_unexpected(std::move(accepted).error());
    probe_->accepted = accepted->accepted();
    return context.complete_work_item();
  }

  Output<Tensor> output;

 private:
  std::shared_ptr<SeededTensorFactsProbe> probe_;
  bool poison_start_{};
  NotificationSource notification_;
};

class SeededTensorFactsSink final : public Operator<> {
 public:
  explicit SeededTensorFactsSink(std::shared_ptr<SeededTensorFactsProbe> probe)
      : probe_(std::move(probe)) {}
  void setup(OperatorSpec& spec) override { spec.input(input).queue_depth(1U); }
  expected<void, Error> compute(ExecutionContext& context) override {
    if (input.receive()) {
      ++probe_->receipts;
      context.request_completion();
    }
    return {};
  }
  Input<Tensor> input{"input"};

 private:
  std::shared_ptr<SeededTensorFactsProbe> probe_;
};

// A consumer that requires host Tensors of a given rank within the runner's envelope.
class ScoreSink final : public Operator<> {
 public:
  explicit ScoreSink(std::optional<DLDataType> dtype = kFloat32) : dtype_(dtype) {}

  void setup(OperatorSpec& spec) override {
    spec.input(input, "scores")
        .expects_tensor(TensorInputSpec{
            .representation = {.memory_kind = MemoryKind::kHost, .dtype = dtype_, .rank = 2U},
            .bounds = tensor_bounds(kEnvelopeBytes),
        });
  }

  [[nodiscard]] expected<void, Error> compute(ExecutionContext&) override {
    if (input.receive()) {
      LifecycleFactProbe::record_receive();
    }
    return {};
  }

  Input<Tensor> input;

 private:
  std::optional<DLDataType> dtype_;
};

// A source whose facts are fixed at setup.
class ResolvedSource final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.output(output, "scores")
        .max_emits_per_compute(1U)
        .produces_tensor(TensorOutputSpec{
            .representation = {.memory_kind = MemoryKind::kHost, .dtype = kFloat32, .rank = 2U},
            .bounds = tensor_bounds(kEnvelopeBytes),
            .storage = TensorOutputStorage::kRuntimePool,
        });
  }

  [[nodiscard]] Contract contract() const override {
    Contract result;
    result.trigger(OnClock{.period = 1ms});
    return result;
  }

  [[nodiscard]] expected<void, Error> compute(ExecutionContext&) override {
    emit_once(output, emitted_);
    return {};
  }

  Output<Tensor> output;

 private:
  bool emitted_{};
};

// A consumer that learns the rank it accepts when its model loads at Discover.
class DiscoveringSink final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.input(input, "scores")
        .expects_tensor(TensorInputSpec{.representation = {.memory_kind = MemoryKind::kHost}})
        .lifecycle_tensor_requirement(LifecycleStage::kDiscover,
                                      TensorFact::kDtype | TensorFact::kRank);
    spec.lifecycle().stage(LifecycleStage::kDiscover, &DiscoveringSink::discover);
  }

  LifecycleStatus discover(LifecycleContext& context) noexcept {
    const std::lock_guard lock(LifecycleFactProbe::mutex);
    auto bound = context.bind_tensor_requirement(
        input,
        TensorRepresentation{.dtype = LifecycleFactProbe::bound_dtype,
                             .rank = LifecycleFactProbe::bound_rank});
    if (!bound) {
      LifecycleFactProbe::bind_error = bound.error().code;
      return LifecycleStatus::kFatalFailure;
    }
    return LifecycleStatus::kOk;
  }

  [[nodiscard]] expected<void, Error> compute(ExecutionContext&) override {
    if (input.receive()) {
      LifecycleFactProbe::record_receive();
    }
    return {};
  }

  Input<Tensor> input;
};

// A runner that reloads its model by restarting from Discover after its first Tensor arrives.
class RestartingRunner final : public Operator<> {
 public:
  explicit RestartingRunner(bool poison_start = false, bool scalar_frontend = false)
      : poison_start_(poison_start), scalar_frontend_(scalar_frontend) {}

  void setup(OperatorSpec& spec) override {
    spec.output(output, "scores")
        .max_emits_per_compute(1U)
        .produces_tensor(TensorOutputSpec{
            .representation = {.memory_kind = MemoryKind::kHost},
            .bounds = TensorBounds{.max_rank = 8U, .max_byte_span = kEnvelopeBytes},
            .storage = TensorOutputStorage::kRuntimePool,
        })
        .lifecycle_tensor_facts(LifecycleStage::kDiscover,
                                TensorFact::kDtype | TensorFact::kRank | TensorFact::kBounds);
    spec.lifecycle().stage(LifecycleStage::kDiscover, &RestartingRunner::discover);
    if (poison_start_) {
      spec.lifecycle().stage(LifecycleStage::kStart, &RestartingRunner::on_start);
    }
  }

  [[nodiscard]] Contract contract() const override {
    Contract result;
    result.trigger(OnClock{.period = 1ms});
    return result;
  }

  // The restarted model may bind other facts; restoring the old generation binds the old ones.
  LifecycleStatus discover(LifecycleContext& context) noexcept {
    const std::lock_guard lock(LifecycleFactProbe::mutex);
    const bool reloaded = context.transition_phase() == LifecycleTransitionPhase::kRestartForward;
    auto bound = context.bind_tensor_facts(
        output,
        TensorRepresentation{.dtype = reloaded ? LifecycleFactProbe::restart_dtype : kFloat32,
                             .rank = 2U},
        TensorBounds{.max_byte_span = kEnvelopeBytes});
    if (!bound) {
      LifecycleFactProbe::bind_error = bound.error().code;
      return LifecycleStatus::kFatalFailure;
    }
    return LifecycleStatus::kOk;
  }

  LifecycleStatus on_start(LifecycleContext& context) noexcept {
    if (context.transition_phase() == LifecycleTransitionPhase::kRestartForward) {
      const auto result =
          scalar_frontend_
              ? authoring::detail::PayloadRegistrationThunks<
                    std::uint32_t>::bind_lifecycle_tensor_facts(context, {}, {}, std::nullopt)
              : context.bind_tensor_facts(output,
                                          TensorRepresentation{.dtype = kFloat32, .rank = 2U},
                                          tensor_bounds(kEnvelopeBytes));
      const std::lock_guard lock(LifecycleFactProbe::mutex);
      if (!result) {
        LifecycleFactProbe::bind_error = result.error().code;
      }
    } else if (context.transition_phase() == LifecycleTransitionPhase::kRestoreOld) {
      const std::lock_guard lock(LifecycleFactProbe::mutex);
      ++LifecycleFactProbe::restored_starts;
    }
    return LifecycleStatus::kOk;
  }

  [[nodiscard]] expected<void, Error> compute(ExecutionContext& context) override {
    if (!emitted_first_) {
      emit_once(output, emitted_first_);
      return {};
    }
    if (!restart_requested_) {
      {
        const std::lock_guard lock(LifecycleFactProbe::mutex);
        if (LifecycleFactProbe::received == 0U) {
          return {};
        }
        LifecycleFactProbe::emitted = false;
      }
      restart_requested_ = true;
      auto receipt =
          context.request_restart(LifecycleRestartOptions{.from_stage = LifecycleStage::kDiscover});
      if (!receipt) {
        LifecycleFactProbe::record_emit(receipt.error().code);
      }
      return {};
    }
    emit_once(output, emitted_second_);
    return {};
  }

  Output<Tensor> output;

 private:
  bool poison_start_{};
  bool scalar_frontend_{};
  bool emitted_first_{};
  bool restart_requested_{};
  bool emitted_second_{};
};

[[nodiscard]] ExecutionPlan compile_restarting_runner(bool poison_start = false,
                                                      bool scalar_frontend = false) {
  Graph graph{"runtime-tensor-lifecycle-restart"};
  auto runner = graph.op<RestartingRunner>("runner", poison_start, scalar_frontend);
  auto sink = graph.op<ScoreSink>("sink");
  graph.add_flow(runner->output, sink->input, ConnectionOptions{.queue_depth = 1U});
  graph.lifecycle().allow_self_restart(runner);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("runtime-test-clock"));
  CompileOptions options;
  options.lifecycle_transactions = LifecycleTransactionOptions{
      .max_pending_requests = 4U,
      .max_pending_transactions = 4U,
      .max_receipts = 8U,
      .max_fenced_operators = 8U,
      .max_candidate_generations = 8U,
      .max_events = 64U,
      .max_audit_records = 16U,
      .max_quiesce_records = 16U,
      .max_rollback_records = 32U,
  };
  return compile(graph, std::move(options));
}

[[nodiscard]] ExecutionPlan compile_runner(std::optional<DLDataType> sink_dtype = kFloat32,
                                           bool poison_start = false,
                                           bool scalar_frontend = false) {
  Graph graph{"runtime-tensor-lifecycle-producer"};
  auto runner = graph.op<ModelRunner>("runner", poison_start, scalar_frontend);
  auto sink = graph.op<ScoreSink>("sink", sink_dtype);
  graph.add_flow(runner->output, sink->input, ConnectionOptions{.queue_depth = 1U});
  graph.set_default_clock(graph.add_clock<RealtimeClock>("runtime-test-clock"));
  return compile(graph);
}

[[nodiscard]] ExecutionPlan compile_discovering_sink() {
  Graph graph{"runtime-tensor-lifecycle-consumer"};
  auto source = graph.op<ResolvedSource>("source");
  auto sink = graph.op<DiscoveringSink>("sink");
  graph.add_flow(source->output, sink->input, ConnectionOptions{.queue_depth = 1U});
  graph.set_default_clock(graph.add_clock<RealtimeClock>("runtime-test-clock"));
  return compile(graph);
}

// Run until startup fails, and return the session's diagnostics.
[[nodiscard]] std::vector<Diagnostic> failed_startup(const ExecutionPlan& plan) {
  RunSession session = run_async(plan);
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  const auto diagnostics = session.diagnostics();
  return {diagnostics.begin(), diagnostics.end()};
}

[[nodiscard]] const Diagnostic* find_token(std::span<const Diagnostic> diagnostics,
                                           std::string_view token) {
  const auto found = std::ranges::find(diagnostics, token, &Diagnostic::token);
  return found == diagnostics.end() ? nullptr : &*found;
}

// Every explanatory message a diagnostic carries, for checking what it names.
[[nodiscard]] std::string explanation(const Diagnostic& diagnostic) {
  std::string text;
  if (diagnostic.detail) {
    text = diagnostic.detail->error.message;
    for (const Error& cause : diagnostic.detail->causes) {
      text += "\n" + cause.message;
    }
  }
  return text;
}

[[nodiscard]] std::string tokens(std::span<const Diagnostic> diagnostics) {
  std::string text;
  for (const Diagnostic& diagnostic : diagnostics) {
    text += diagnostic.token + " ";
  }
  return text;
}

// The runner binds float32 rank-2 scores within its envelope, so the connection the compiler left
// waiting holds and the Tensor arrives.
// REQ: LIFECYCLE-016
TEST(RunSessionTensorLifecycleFacts, BoundFactsSatisfyAWaitingConnection) {
  LifecycleFactProbe::reset();
  const ExecutionPlan plan = compile_runner();
  ASSERT_TRUE(plan.ok()) << plan.json();
  ASSERT_EQ(plan.port_contract_obligations().size(), 1U);

  RunSession session = run_async(plan);
  const bool observed = LifecycleFactProbe::wait_for_emit();
  session.request_stop();
  session.wait();

  ASSERT_TRUE(observed) << tokens(session.diagnostics());
  EXPECT_EQ(session.termination(), RunTermination::kStopped);
  EXPECT_TRUE(session.diagnostics().empty()) << tokens(session.diagnostics());
  const std::lock_guard lock(LifecycleFactProbe::mutex);
  EXPECT_FALSE(LifecycleFactProbe::bind_error.has_value());
  EXPECT_FALSE(LifecycleFactProbe::emit_error.has_value());
  EXPECT_EQ(LifecycleFactProbe::received, 1U);
}

// Application facts on a binding output are an envelope for its Discover result too.
// REQ: LIFECYCLE-016
TEST(RunSessionTensorLifecycleFacts, AnOutputAssertionConstrainsItsDiscoverBinding) {
  for (const bool agrees : {true, false}) {
    LifecycleFactProbe::reset();
    LifecycleFactProbe::bound_dtype = agrees ? kFloat32 : kInt32;
    Graph graph{"asserted-lifecycle-output"};
    auto runner = graph.op<ModelRunner>("runner");
    auto sink = graph.op<ScoreSink>("sink", kFloat32);
    graph.configure(runner->output)
        .produces_tensor(TensorOutputSpec{.representation = {.dtype = kFloat32}});
    graph.add_flow(runner->output, sink->input, ConnectionOptions{.queue_depth = 1U});
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    const auto plan = compile(graph);
    ASSERT_TRUE(plan.ok()) << plan.json();
    if (!agrees) {
      const auto diagnostics = failed_startup(plan);
      EXPECT_FALSE(diagnostics.empty());
      EXPECT_EQ(LifecycleFactProbe::received, 0U);
      EXPECT_TRUE(LifecycleFactProbe::bind_error.has_value());
    } else {
      auto session = run_async(plan);
      EXPECT_TRUE(LifecycleFactProbe::wait_for_emit());
      session.request_stop();
      session.wait();
      EXPECT_TRUE(session.diagnostics().empty()) << tokens(session.diagnostics());
    }
  }
}

// A declared fact left unbound fails startup at the Discover barrier, naming the port and facts.
// REQ: LIFECYCLE-016
TEST(RunSessionTensorLifecycleFacts, AnUnboundFactFailsStartupAtTheBarrier) {
  LifecycleFactProbe::reset();
  LifecycleFactProbe::skip_binding = true;
  const ExecutionPlan plan = compile_runner();
  ASSERT_TRUE(plan.ok()) << plan.json();

  const auto diagnostics = failed_startup(plan);
  const Diagnostic* unresolved = find_token(diagnostics, "PORT_CONTRACT_UNRESOLVED");
  ASSERT_NE(unresolved, nullptr) << tokens(diagnostics);
  const std::string text = explanation(*unresolved);
  EXPECT_NE(text.find("runner.scores"), std::string::npos) << text;
  EXPECT_NE(text.find("{dtype, rank, bounds}"), std::string::npos) << text;
  EXPECT_NE(text.find("Discover"), std::string::npos) << text;
}

class UnboundNamedFacts final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.output(output, "out")
        .produces_tensor(
            TensorOutputSpec{.representation = {.memory_kind = MemoryKind::kHost},
                             .bounds = TensorBounds{.max_rank = 4U, .max_byte_span = 64U}})
        .lifecycle_tensor_facts(
            LifecycleStage::kDiscover,
            TensorFact::kDtype | TensorFact::kRank | TensorFact::kBounds | TensorFact::kAxisLayout);
    spec.lifecycle().stage(LifecycleStage::kDiscover, &UnboundNamedFacts::discover);
  }
  [[nodiscard]] Contract contract() const override {
    Contract result;
    result.trigger(OnClock{.period = 1ms});
    return result;
  }
  LifecycleStatus discover(LifecycleContext&) noexcept { return LifecycleStatus::kOk; }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }
  Output<Tensor> output;
};

// REQ: LIFECYCLE-016
TEST(RunSessionTensorLifecycleFacts, UnboundBarrierPinsCompoundFactNamesAndOrdering) {
  Graph graph{"unbound-named-facts"};
  graph.op<UnboundNamedFacts>("source");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("runtime-test-clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto diagnostics = failed_startup(plan);
  const auto* unresolved = find_token(diagnostics, "PORT_CONTRACT_UNRESOLVED");
  ASSERT_NE(unresolved, nullptr) << tokens(diagnostics);
  const auto text = explanation(*unresolved);
  EXPECT_NE(text.find("source.out"), std::string::npos) << text;
  EXPECT_NE(text.find("{dtype, rank, bounds, axis_layout}"), std::string::npos) << text;
}

// A binding the envelope does not cover is rejected when it is made.
// REQ: LIFECYCLE-016
TEST(RunSessionTensorLifecycleFacts, ABindingOutsideTheEnvelopeIsRejected) {
  LifecycleFactProbe::reset();
  LifecycleFactProbe::bound_bytes = kEnvelopeBytes * 2U;
  const ExecutionPlan plan = compile_runner();
  ASSERT_TRUE(plan.ok()) << plan.json();

  const auto diagnostics = failed_startup(plan);
  const Diagnostic* invalid = find_token(diagnostics, "PORT_TENSOR_BINDING_INVALID");
  ASSERT_NE(invalid, nullptr) << tokens(diagnostics);
  const std::string text = explanation(*invalid);
  EXPECT_NE(text.find("runner.scores: the binding falls outside the envelope"), std::string::npos)
      << text;
  EXPECT_NE(text.find("max_byte_span provided 8192, required 4096"), std::string::npos) << text;
  const std::lock_guard lock(LifecycleFactProbe::mutex);
  EXPECT_EQ(LifecycleFactProbe::bind_error, ErrorCode::kInvalidArgument);
}

// The runner binds int32 scores, which its envelope admits but the consumer does not: the
// connection fails at the barrier, before any allocation.
// REQ: LIFECYCLE-016
TEST(RunSessionTensorLifecycleFacts, BoundFactsThatBreakTheConnectionFailStartup) {
  LifecycleFactProbe::reset();
  LifecycleFactProbe::bound_dtype = kInt32;
  const ExecutionPlan plan = compile_runner();
  ASSERT_TRUE(plan.ok()) << plan.json();

  const auto diagnostics = failed_startup(plan);
  const Diagnostic* mismatch = find_token(diagnostics, "PORT_CONTRACT_BINDING_MISMATCH");
  ASSERT_NE(mismatch, nullptr) << tokens(diagnostics);
  const std::string text = explanation(*mismatch);
  EXPECT_NE(text.find("runner.scores -> sink.scores"), std::string::npos) << text;
  EXPECT_NE(text.find("dtype"), std::string::npos) << text;
}

// The consumer leaves the element type open, so only the runner's bound float32 rules out a
// float64 Tensor, and the emit fails at the source.
// REQ: LIFECYCLE-016
TEST(RunSessionTensorLifecycleFacts, AnEmitOutsideTheBoundFactsFails) {
  LifecycleFactProbe::reset();
  LifecycleFactProbe::emit_dtype = kFloat64;
  const ExecutionPlan plan = compile_runner(std::nullopt);
  ASSERT_TRUE(plan.ok()) << plan.json();

  RunSession session = run_async(plan);
  const bool observed = LifecycleFactProbe::wait_for_emit();
  session.request_stop();
  session.wait();

  ASSERT_TRUE(observed);
  const std::lock_guard lock(LifecycleFactProbe::mutex);
  EXPECT_EQ(LifecycleFactProbe::emit_error, ErrorCode::kInvalidArgument);
  EXPECT_EQ(LifecycleFactProbe::received, 0U);
}

// A consumer that binds its requirement at Discover is checked against the resolved producer at
// the barrier.
// REQ: LIFECYCLE-016
TEST(RunSessionTensorLifecycleFacts, AConsumerBindsItsRequirementAtDiscover) {
  LifecycleFactProbe::reset();
  {
    const ExecutionPlan plan = compile_discovering_sink();
    ASSERT_TRUE(plan.ok()) << plan.json();
    ASSERT_EQ(plan.port_contract_obligations().size(), 1U);
    RunSession session = run_async(plan);
    const bool observed = LifecycleFactProbe::wait_for_emit();
    session.request_stop();
    session.wait();
    ASSERT_TRUE(observed) << tokens(session.diagnostics());
    EXPECT_EQ(session.termination(), RunTermination::kStopped) << tokens(session.diagnostics());
    const std::lock_guard lock(LifecycleFactProbe::mutex);
    EXPECT_EQ(LifecycleFactProbe::received, 1U);
  }

  LifecycleFactProbe::reset();
  LifecycleFactProbe::bound_rank = 3U;
  const auto diagnostics = failed_startup(compile_discovering_sink());
  const Diagnostic* mismatch = find_token(diagnostics, "PORT_CONTRACT_BINDING_MISMATCH");
  ASSERT_NE(mismatch, nullptr) << tokens(diagnostics);
  EXPECT_NE(explanation(*mismatch).find("source.scores -> sink.scores"), std::string::npos)
      << explanation(*mismatch);
}

// A restart that reloads the same model rebinds the same facts and keeps running.
// REQ: LIFECYCLE-016
TEST(RunSessionTensorLifecycleFacts, ARestartThatRebindsTheSameFactsKeepsRunning) {
  LifecycleFactProbe::reset();
  const ExecutionPlan plan = compile_restarting_runner();
  ASSERT_TRUE(plan.ok()) << plan.json();

  RunSession session = run_async(plan);
  const bool observed = LifecycleFactProbe::wait_for_receipts(2U);
  session.request_stop();
  session.wait();

  ASSERT_TRUE(observed) << tokens(session.diagnostics());
  EXPECT_EQ(session.termination(), RunTermination::kStopped) << tokens(session.diagnostics());
  EXPECT_TRUE(session.diagnostics().empty()) << tokens(session.diagnostics());
  const std::lock_guard lock(LifecycleFactProbe::mutex);
  EXPECT_FALSE(LifecycleFactProbe::bind_error.has_value());
  EXPECT_FALSE(LifecycleFactProbe::emit_error.has_value());
}

// Connections were proved against the facts published at startup, so a restart may not change
// them: the restart is rejected and the old generation keeps running.
// REQ: LIFECYCLE-016
TEST(RunSessionTensorLifecycleFacts, ARestartThatBindsOtherFactsIsRejected) {
  LifecycleFactProbe::reset();
  LifecycleFactProbe::restart_dtype = kInt32;
  const ExecutionPlan plan = compile_restarting_runner();
  ASSERT_TRUE(plan.ok()) << plan.json();

  RunSession session = run_async(plan);
  const bool observed = LifecycleFactProbe::wait_for_receipts(2U);
  session.request_stop();
  session.wait();

  ASSERT_TRUE(observed) << tokens(session.diagnostics());
  const auto diagnostics = session.diagnostics();
  const Diagnostic* conflict = find_token(diagnostics, "PORT_TENSOR_BINDING_CONFLICT");
  ASSERT_NE(conflict, nullptr) << tokens(diagnostics);
  EXPECT_NE(explanation(*conflict).find("runner.scores must rebind"), std::string::npos)
      << explanation(*conflict);
  const std::lock_guard lock(LifecycleFactProbe::mutex);
  EXPECT_EQ(LifecycleFactProbe::bind_error, ErrorCode::kIncompatible);
}

// REQ: LIFECYCLE-016
TEST(RunSessionTensorLifecycleFacts, ASwallowedStartBindingErrorFailsStartupBeforeCompute) {
  for (const bool scalar_frontend : {false, true}) {
    LifecycleFactProbe::reset();
    const auto plan = compile_runner(kFloat32, true, scalar_frontend);
    ASSERT_TRUE(plan.ok()) << plan.json();
    auto session = run_async(plan);
    const bool ended = session.wait_for(5s);
    session.request_stop();
    session.wait();
    ASSERT_TRUE(ended);
    EXPECT_EQ(session.termination(), RunTermination::kFailed);
    EXPECT_NE(find_token(session.diagnostics(), "PORT_TENSOR_BIND_NOT_AUTHORIZED"), nullptr)
        << tokens(session.diagnostics());
    const std::lock_guard lock(LifecycleFactProbe::mutex);
    EXPECT_EQ(LifecycleFactProbe::bind_error, ErrorCode::kPermissionDenied);
    EXPECT_FALSE(LifecycleFactProbe::emitted);
    EXPECT_EQ(LifecycleFactProbe::received, 0U);
  }
}

// REQ: LIFECYCLE-016
TEST(RunSessionTensorLifecycleFacts, TensorAdmissionPrecedesThePostStartupHookAndFirstReceipt) {
  for (const bool poison_start : {true, false}) {
    SCOPED_TRACE(poison_start);
    LifecycleFactProbe::reset();
    const auto control = std::make_shared<detail::RuntimeResourceLifecycleTestControl>(false);
    LifecycleFactProbe::startup_control = control;
    const auto baseline = compile_runner(kFloat32, poison_start);
    ASSERT_TRUE(baseline.ok()) << baseline.json();
    const auto plan =
        detail::RuntimeTestPlanAccess::with_resource_lifecycle_test_control(baseline, control);
    auto session = run_async(plan);
    const bool observed =
        poison_start ? session.wait_for(5s) : LifecycleFactProbe::wait_for_receipts(1U);
    session.request_stop();
    session.wait();
    ASSERT_TRUE(observed) << tokens(session.diagnostics());
    const auto diagnostics = session.diagnostics();
    const std::lock_guard lock(LifecycleFactProbe::mutex);
    if (poison_start) {
      EXPECT_EQ(session.termination(), RunTermination::kFailed);
      const auto* failure = find_token(diagnostics, "PORT_TENSOR_BIND_NOT_AUTHORIZED");
      ASSERT_NE(failure, nullptr) << tokens(diagnostics);
      EXPECT_NE(explanation(*failure).find("runner.scores"), std::string::npos);
      EXPECT_EQ(LifecycleFactProbe::bind_error, ErrorCode::kPermissionDenied);
      EXPECT_EQ(control->startup_calls.load(), 0U);
      EXPECT_FALSE(LifecycleFactProbe::emitted);
      EXPECT_EQ(LifecycleFactProbe::received, 0U);
      EXPECT_FALSE(LifecycleFactProbe::first_receipt_startup_calls.has_value());
    } else {
      EXPECT_EQ(session.termination(), RunTermination::kStopped);
      EXPECT_TRUE(diagnostics.empty()) << tokens(diagnostics);
      EXPECT_EQ(control->startup_calls.load(), 1U);
      EXPECT_TRUE(LifecycleFactProbe::emitted);
      EXPECT_EQ(LifecycleFactProbe::received, 1U);
      EXPECT_EQ(LifecycleFactProbe::first_receipt_startup_calls, 1U);
    }
  }
}

// REQ: LIFECYCLE-016
// REQ: RUNTIME-113
// REQ: RUNTIME-114
TEST(RunSessionTensorLifecycleFacts, DiscoverFactsPrecedeSeededTryPublication) {
  for (const bool poison_start : {true, false}) {
    SCOPED_TRACE(poison_start);
    auto probe = std::make_shared<SeededTensorFactsProbe>();
    probe->startup_control = std::make_shared<detail::RuntimeResourceLifecycleTestControl>(false);
    Graph graph{"seeded-discover-tensor"};
    const auto source = graph.op<SeededDiscoverTensorSource>("source", probe, poison_start);
    const auto sink = graph.op<SeededTensorFactsSink>("sink", probe);
    graph.partition("owner").add(source, sink);
    graph.add_flow(source->output, sink->input, ConnectionOptions{.queue_depth = 1U});
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    const auto baseline = compile(graph);
    ASSERT_TRUE(baseline.ok()) << baseline.json();
    const auto plan = detail::RuntimeTestPlanAccess::with_resource_lifecycle_test_control(
        baseline, probe->startup_control);
    auto session = run_async(plan);
    // Bound the completion observation, then always perform the full owner join.
    const bool ended = session.wait_for(5s);
    if (!ended)
      session.request_stop();
    session.wait();
    ASSERT_TRUE(ended) << tokens(session.diagnostics());
    if (poison_start) {
      EXPECT_EQ(session.termination(), RunTermination::kFailed);
      EXPECT_NE(find_token(session.diagnostics(), "PORT_TENSOR_BIND_NOT_AUTHORIZED"), nullptr);
      EXPECT_EQ(probe->bind_error, ErrorCode::kPermissionDenied);
      EXPECT_EQ(probe->startup_control->startup_calls.load(), 0U);
      EXPECT_EQ(probe->computes, 0U);
      EXPECT_EQ(probe->receipts, 0U);
      EXPECT_FALSE(probe->rejected_releases);
    } else {
      EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted)
          << tokens(session.diagnostics());
      EXPECT_EQ(probe->computes, 1U);
      EXPECT_EQ(probe->reason, WorkActivationReason::kRunStartSeed);
      EXPECT_EQ(probe->startup_calls_at_compute, 1U);
      EXPECT_EQ(probe->rejected_error, ErrorCode::kInvalidArgument);
      EXPECT_TRUE(probe->caller_retained);
      ASSERT_TRUE(probe->rejected_releases);
      EXPECT_EQ(probe->rejected_releases->load(), 1U);
      EXPECT_TRUE(probe->accepted);
      EXPECT_EQ(probe->receipts, 1U);
    }
  }
}

// REQ: LIFECYCLE-016
TEST(RunSessionTensorLifecycleFacts, ASwallowedStartBindingErrorRollsBackTheRestart) {
  for (const bool scalar_frontend : {false, true}) {
    LifecycleFactProbe::reset();
    const auto baseline = compile_restarting_runner(true, scalar_frontend);
    ASSERT_TRUE(baseline.ok()) << baseline.json();
    const auto sink = std::make_shared<test::run_session::RecordingDiagnosticSink>();
    const auto plan = detail::RuntimeTestPlanAccess::with_diagnostic_sink(baseline, sink);
    auto session = run_async(plan);
    const bool delivered = LifecycleFactProbe::wait_for_receipts(2U);
    session.request_stop();
    session.wait();
    ASSERT_TRUE(delivered) << tokens(session.diagnostics());
    EXPECT_EQ(session.termination(), RunTermination::kStopped);
    EXPECT_NE(find_token(session.diagnostics(), "PORT_TENSOR_BIND_NOT_AUTHORIZED"), nullptr)
        << tokens(session.diagnostics());
    const auto receipts = sink->snapshot_lifecycle_receipts();
    ASSERT_EQ(receipts.size(), 1U);
    ASSERT_EQ(receipts.front().size(), 1U);
    const auto& receipt = receipts.front().front();
    EXPECT_EQ(receipt.state, LifecycleTransactionState::kRolledBack);
    EXPECT_EQ(receipt.previous_epoch, 1U);
    EXPECT_EQ(receipt.candidate_epoch, 2U);
    EXPECT_EQ(receipt.effective_epoch, 1U);
    const std::lock_guard lock(LifecycleFactProbe::mutex);
    EXPECT_EQ(LifecycleFactProbe::bind_error, ErrorCode::kPermissionDenied);
    EXPECT_EQ(LifecycleFactProbe::restored_starts, 1U);
  }
}

// Forwards each Tensor it receives, passing its element type, rank and bounds through.
class Relay final : public Operator<> {
 public:
  explicit Relay(bool use_default = true) : use_default_(use_default) {}
  void setup(OperatorSpec& spec) override {
    spec.input(input, "in");
    auto& declaration = spec.output(output, "out")
                            .max_emits_per_compute(1U)
                            .produces_tensor(TensorOutputSpec{
                                .representation = {.memory_kind = MemoryKind::kHost}});
    if (use_default_)
      declaration.preserves(input);
    else
      declaration.preserves(input, TensorFact::kDtype | TensorFact::kRank | TensorFact::kBounds);
  }

  [[nodiscard]] expected<void, Error> compute(ExecutionContext&) override {
    auto sample = input.receive();
    if (!sample) {
      return {};
    }
    if (auto emitted = output.emit(std::move(*sample)); !emitted) {
      LifecycleFactProbe::record_emit(emitted.error().code);
    }
    return {};
  }

  Input<Tensor> input;
  Output<Tensor> output;

 private:
  bool use_default_;
};

// runner --> relay [--> relay2] --> sink
[[nodiscard]] ExecutionPlan compile_relayed_runner(std::size_t relays, bool use_default = true) {
  Graph graph{"runtime-tensor-lifecycle-relay"};
  auto runner = graph.op<ModelRunner>("runner");
  auto relay = graph.op<Relay>("relay", use_default);
  graph.add_flow(runner->output, relay->input, ConnectionOptions{.queue_depth = 1U});
  const Output<Tensor>* last = &relay->output;
  if (relays == 2U) {
    auto second = graph.op<Relay>("relay2", use_default);
    graph.add_flow(relay->output, second->input, ConnectionOptions{.queue_depth = 1U});
    last = &second->output;
  }
  auto sink = graph.op<ScoreSink>("sink");
  graph.add_flow(*last, sink->input, ConnectionOptions{.queue_depth = 1U});
  graph.set_default_clock(graph.add_clock<RealtimeClock>("runtime-test-clock"));
  return compile(graph);
}

// Forwarding operators pass the runner's bound facts through without binding anything themselves,
// so the sink's connection is proved at the barrier and the Tensor arrives.
// REQ: LIFECYCLE-016
TEST(RunSessionTensorLifecycleFacts, BoundFactsPassThroughForwardingOperators) {
  for (const bool use_default : {false, true}) {
    for (const std::size_t relays : {1U, 2U}) {
      LifecycleFactProbe::reset();
      const ExecutionPlan plan = compile_relayed_runner(relays, use_default);
      ASSERT_TRUE(plan.ok()) << plan.json();
      ASSERT_EQ(plan.port_contract_derivations().size(), relays);

      RunSession session = run_async(plan);
      const bool observed = LifecycleFactProbe::wait_for_receipts(1U);
      session.request_stop();
      session.wait();

      ASSERT_TRUE(observed) << tokens(session.diagnostics());
      EXPECT_EQ(session.termination(), RunTermination::kStopped) << tokens(session.diagnostics());
      EXPECT_TRUE(session.diagnostics().empty()) << tokens(session.diagnostics());
      const std::lock_guard lock(LifecycleFactProbe::mutex);
      EXPECT_FALSE(LifecycleFactProbe::emit_error.has_value());
      EXPECT_EQ(LifecycleFactProbe::received, 1U);
    }
  }
}

// int32 scores pass through both relays, so the last relay's connection fails at the barrier.
// REQ: LIFECYCLE-016
TEST(RunSessionTensorLifecycleFacts, AForwardedBindingTheConsumerRejectsFailsStartup) {
  LifecycleFactProbe::reset();
  LifecycleFactProbe::bound_dtype = kInt32;
  const ExecutionPlan plan = compile_relayed_runner(2U);
  ASSERT_TRUE(plan.ok()) << plan.json();

  const auto diagnostics = failed_startup(plan);
  const Diagnostic* mismatch = find_token(diagnostics, "PORT_CONTRACT_BINDING_MISMATCH");
  ASSERT_NE(mismatch, nullptr) << tokens(diagnostics);
  const std::string text = explanation(*mismatch);
  EXPECT_NE(text.find("relay2.out -> sink.scores: dtype provided int32, required float32"),
            std::string::npos)
      << text;
}

// A consumer that accepts rank 2 or 3 and learns only its element type at Discover.
class RankFamilySink final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.input(input, "scores")
        .expects_tensor(TensorInputSpec{.alternatives = kForms})
        .lifecycle_tensor_requirement(LifecycleStage::kDiscover, TensorFact::kDtype);
    spec.lifecycle().stage(LifecycleStage::kDiscover, &RankFamilySink::discover);
  }

  LifecycleStatus discover(LifecycleContext& context) noexcept {
    const std::lock_guard lock(LifecycleFactProbe::mutex);
    auto bound = context.bind_tensor_requirement(
        input, TensorRepresentation{.dtype = LifecycleFactProbe::bound_dtype});
    if (!bound) {
      LifecycleFactProbe::bind_error = bound.error().code;
      return LifecycleStatus::kFatalFailure;
    }
    return LifecycleStatus::kOk;
  }

  [[nodiscard]] expected<void, Error> compute(ExecutionContext&) override {
    if (input.receive()) {
      LifecycleFactProbe::record_receive();
    }
    return {};
  }

  Input<Tensor> input;

 private:
  static constexpr std::array<TensorAlternative, 1U> kForms{TensorAlternative{
      .representation = {.memory_kind = MemoryKind::kHost},
      .ranks = {2U, 3U},
  }};
};

// Binding the element type keeps the ranks the consumer accepts.
// REQ: LIFECYCLE-016
TEST(RunSessionTensorLifecycleFacts, AConsumerBindingKeepsTheRanksItAccepts) {
  LifecycleFactProbe::reset();
  Graph graph{"runtime-tensor-lifecycle-rank-family"};
  auto source = graph.op<ResolvedSource>("source");
  auto sink = graph.op<RankFamilySink>("sink");
  graph.add_flow(source->output, sink->input, ConnectionOptions{.queue_depth = 1U});
  graph.set_default_clock(graph.add_clock<RealtimeClock>("runtime-test-clock"));
  const ExecutionPlan plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();

  RunSession session = run_async(plan);
  const bool observed = LifecycleFactProbe::wait_for_receipts(1U);
  session.request_stop();
  session.wait();

  ASSERT_TRUE(observed) << tokens(session.diagnostics());
  EXPECT_EQ(session.termination(), RunTermination::kStopped) << tokens(session.diagnostics());
  const std::lock_guard lock(LifecycleFactProbe::mutex);
  EXPECT_FALSE(LifecycleFactProbe::bind_error.has_value());
  EXPECT_EQ(LifecycleFactProbe::received, 1U);
}

constexpr std::array<DLDataType, 2U> kFloatOrInt{kFloat32, kInt32};

// A runner whose model emits rank 2 or 3, as float32 or int32, and binds only the element type.
class RankFamilyRunner final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.output(output, "scores")
        .max_emits_per_compute(1U)
        .produces_tensor(TensorOutputSpec{
            .storage = TensorOutputStorage::kRuntimePool,
            .alternatives = kForms,
        })
        .lifecycle_tensor_facts(LifecycleStage::kDiscover, TensorFact::kDtype);
    spec.lifecycle().stage(LifecycleStage::kDiscover, &RankFamilyRunner::discover);
  }

  [[nodiscard]] Contract contract() const override {
    Contract result;
    result.trigger(OnClock{.period = 1ms});
    return result;
  }

  LifecycleStatus discover(LifecycleContext& context) noexcept {
    const std::lock_guard lock(LifecycleFactProbe::mutex);
    auto bound = context.bind_tensor_facts(
        output, TensorRepresentation{.dtype = LifecycleFactProbe::bound_dtype});
    if (!bound) {
      LifecycleFactProbe::bind_error = bound.error().code;
      return LifecycleStatus::kFatalFailure;
    }
    return LifecycleStatus::kOk;
  }

  [[nodiscard]] expected<void, Error> compute(ExecutionContext&) override {
    emit_once(output, emitted_);
    return {};
  }

  Output<Tensor> output;

 private:
  static constexpr std::array<TensorAlternative, 1U> kForms{TensorAlternative{
      .representation = {.memory_kind = MemoryKind::kHost},
      .ranks = {2U, 3U},
      .dtypes = kFloatOrInt,
      .bounds = tensor_bounds(kEnvelopeBytes),
  }};
  bool emitted_{};
};

// A consumer of float32 at rank 2 or 3.
class FloatRankFamilySink final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.input(input, "scores").expects_tensor(TensorInputSpec{.alternatives = kForms});
  }

  [[nodiscard]] expected<void, Error> compute(ExecutionContext&) override {
    if (input.receive()) {
      LifecycleFactProbe::record_receive();
    }
    return {};
  }

  Input<Tensor> input;

 private:
  static constexpr std::array<TensorAlternative, 1U> kForms{TensorAlternative{
      .representation = {.memory_kind = MemoryKind::kHost, .dtype = kFloat32},
      .ranks = {2U, 3U},
      .bounds = tensor_bounds(kEnvelopeBytes),
  }};
};

// Binding the element type keeps the ranks the producer may emit.
// REQ: LIFECYCLE-016
TEST(RunSessionTensorLifecycleFacts, AProducerBindingKeepsTheRanksItMayEmit) {
  LifecycleFactProbe::reset();
  Graph graph{"runtime-tensor-lifecycle-producer-rank-family"};
  auto runner = graph.op<RankFamilyRunner>("runner");
  auto sink = graph.op<FloatRankFamilySink>("sink");
  graph.add_flow(runner->output, sink->input, ConnectionOptions{.queue_depth = 1U});
  graph.set_default_clock(graph.add_clock<RealtimeClock>("runtime-test-clock"));
  const ExecutionPlan plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  ASSERT_EQ(plan.port_contract_obligations().size(), 1U);

  RunSession session = run_async(plan);
  const bool observed = LifecycleFactProbe::wait_for_receipts(1U);
  session.request_stop();
  session.wait();

  ASSERT_TRUE(observed) << tokens(session.diagnostics());
  EXPECT_EQ(session.termination(), RunTermination::kStopped) << tokens(session.diagnostics());
  const std::lock_guard lock(LifecycleFactProbe::mutex);
  EXPECT_FALSE(LifecycleFactProbe::bind_error.has_value());
  EXPECT_FALSE(LifecycleFactProbe::emit_error.has_value());
  EXPECT_EQ(LifecycleFactProbe::received, 1U);
}

// Emits one float32 image in HWC layout.
class ImageSource final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.output(output, "image")
        .max_emits_per_compute(1U)
        .produces_tensor(TensorOutputSpec{
            .representation = {.memory_kind = MemoryKind::kHost,
                               .dtype = kFloat32,
                               .axis_layout = TensorAxisLayout::kHWC},
            .bounds = tensor_bounds(kEnvelopeBytes),
            .storage = TensorOutputStorage::kRuntimePool,
        });
  }

  [[nodiscard]] Contract contract() const override {
    Contract result;
    result.trigger(OnClock{.period = 1ms});
    return result;
  }

  [[nodiscard]] expected<void, Error> compute(ExecutionContext&) override {
    constexpr std::array<std::int64_t, 3U> kShape{2, 4, 3};
    emit_once(output, emitted_, kShape);
    return {};
  }

  Output<Tensor> output;

 private:
  bool emitted_{};
};

// A consumer that reads HWC or NHWC images and learns only its element type at Discover.
class LayoutFamilySink final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.input(input, "image")
        .expects_tensor(TensorInputSpec{.alternatives = kForms})
        .lifecycle_tensor_requirement(LifecycleStage::kDiscover, TensorFact::kDtype);
    spec.lifecycle().stage(LifecycleStage::kDiscover, &LayoutFamilySink::discover);
  }

  LifecycleStatus discover(LifecycleContext& context) noexcept {
    const std::lock_guard lock(LifecycleFactProbe::mutex);
    auto bound = context.bind_tensor_requirement(
        input, TensorRepresentation{.dtype = LifecycleFactProbe::bound_dtype});
    if (!bound) {
      LifecycleFactProbe::bind_error = bound.error().code;
      return LifecycleStatus::kFatalFailure;
    }
    return LifecycleStatus::kOk;
  }

  [[nodiscard]] expected<void, Error> compute(ExecutionContext&) override {
    if (input.receive()) {
      LifecycleFactProbe::record_receive();
    }
    return {};
  }

  Input<Tensor> input;

 private:
  static constexpr std::array<TensorAlternative, 2U> kForms{
      TensorAlternative{.representation = {.memory_kind = MemoryKind::kHost,
                                           .axis_layout = TensorAxisLayout::kHWC}},
      TensorAlternative{.representation = {.memory_kind = MemoryKind::kHost,
                                           .axis_layout = TensorAxisLayout::kNHWC}},
  };
};

// Binding the element type keeps both layouts the consumer reads.
// REQ: LIFECYCLE-016
TEST(RunSessionTensorLifecycleFacts, AConsumerBindingKeepsTheLayoutsItReads) {
  LifecycleFactProbe::reset();
  Graph graph{"runtime-tensor-lifecycle-layout-family"};
  auto source = graph.op<ImageSource>("source");
  auto sink = graph.op<LayoutFamilySink>("sink");
  graph.add_flow(source->output, sink->input, ConnectionOptions{.queue_depth = 1U});
  graph.set_default_clock(graph.add_clock<RealtimeClock>("runtime-test-clock"));
  const ExecutionPlan plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();

  RunSession session = run_async(plan);
  const bool observed = LifecycleFactProbe::wait_for_receipts(1U);
  session.request_stop();
  session.wait();

  ASSERT_TRUE(observed) << tokens(session.diagnostics());
  EXPECT_EQ(session.termination(), RunTermination::kStopped) << tokens(session.diagnostics());
  const std::lock_guard lock(LifecycleFactProbe::mutex);
  EXPECT_FALSE(LifecycleFactProbe::bind_error.has_value());
  EXPECT_EQ(LifecycleFactProbe::received, 1U);
}

// A runner that binds whichever facts a test declares, to the values the test chooses.
class BindingRunner final : public Operator<> {
 public:
  struct Binding {
    TensorOutputSpec envelope;
    TensorFact facts{};
    TensorRepresentation representation;
    std::optional<TensorBounds> bounds;
    std::span<const std::int64_t> shape;
  };

  explicit BindingRunner(Binding binding) : binding_(binding) {}

  void setup(OperatorSpec& spec) override {
    spec.output(output, "scores")
        .max_emits_per_compute(1U)
        .produces_tensor(binding_.envelope)
        .lifecycle_tensor_facts(LifecycleStage::kDiscover, binding_.facts);
    spec.lifecycle().stage(LifecycleStage::kDiscover, &BindingRunner::discover);
  }

  [[nodiscard]] Contract contract() const override {
    Contract result;
    result.trigger(OnClock{.period = 1ms});
    return result;
  }

  LifecycleStatus discover(LifecycleContext& context) noexcept {
    const std::lock_guard lock(LifecycleFactProbe::mutex);
    auto representation = binding_.representation;
    if (contains_tensor_facts(binding_.facts, TensorFact::kDtype)) {
      representation.dtype = LifecycleFactProbe::bound_dtype;
    }
    auto bound = context.bind_tensor_facts(output, representation, binding_.bounds);
    if (!bound) {
      LifecycleFactProbe::bind_error = bound.error().code;
      return LifecycleStatus::kFatalFailure;
    }
    return LifecycleStatus::kOk;
  }

  [[nodiscard]] expected<void, Error> compute(ExecutionContext&) override {
    emit_once(output, emitted_, binding_.shape);
    return {};
  }

  Output<Tensor> output;

 private:
  Binding binding_;
  bool emitted_{};
};

const TensorOutputSpec kHostOutput{.representation = {.memory_kind = MemoryKind::kHost}};

// Forwards each Tensor it receives under the output contract a test declares, passing on only the
// facts the test names. With `reshape`, it emits a new float32 host Tensor of that shape instead.
class PartialRelay final : public Operator<> {
 public:
  struct Forwarding {
    std::optional<TensorFact> preserved;
    TensorOutputSpec declared = kHostOutput;
    std::span<const std::int64_t> reshape;
  };

  explicit PartialRelay(Forwarding forwarding) : forwarding_(forwarding) {}

  void setup(OperatorSpec& spec) override {
    spec.input(input, "in");
    auto& declaration =
        spec.output(output, "out").max_emits_per_compute(1U).produces_tensor(forwarding_.declared);
    if (forwarding_.preserved)
      declaration.preserves(input, *forwarding_.preserved);
    else
      declaration.preserves(input);
  }

  [[nodiscard]] expected<void, Error> compute(ExecutionContext&) override {
    auto sample = input.receive();
    if (!sample) {
      return {};
    }
    if (!forwarding_.reshape.empty()) {
      auto tensor = make_tensor(forwarding_.reshape,
                                kFloat32,
                                std::nullopt,
                                MemoryStorageType::kSystem,
                                std::make_shared<UnboundedAllocator>());
      if (!tensor) {
        LifecycleFactProbe::record_emit(tensor.error().code);
        return {};
      }
      *sample = Sample<Tensor>{std::move(*tensor), {}};
    }
    if (auto emitted = output.emit(std::move(*sample)); !emitted) {
      LifecycleFactProbe::record_emit(emitted.error().code);
    }
    return {};
  }

  Input<Tensor> input;
  Output<Tensor> output;

 private:
  Forwarding forwarding_;
  bool emitted_{};
};

// A consumer of whatever requirement a test states.
class RequirementSink final : public Operator<> {
 public:
  explicit RequirementSink(TensorInputSpec requirement) : requirement_(requirement) {}

  void setup(OperatorSpec& spec) override {
    spec.input(input, "scores").expects_tensor(requirement_);
  }

  [[nodiscard]] expected<void, Error> compute(ExecutionContext&) override {
    if (input.receive()) {
      LifecycleFactProbe::record_receive();
    }
    return {};
  }

  Input<Tensor> input;

 private:
  TensorInputSpec requirement_;
};

// runner [--> relay preserving `relayed`, declaring `relay_contract`] --> sink. An `assertion`
// is the application's claim about the relay's output.
[[nodiscard]] ExecutionPlan compile_binding(const BindingRunner::Binding& binding,
                                            const TensorInputSpec& requirement,
                                            std::optional<TensorFact> relayed,
                                            const TensorOutputSpec& relay_contract = kHostOutput,
                                            std::span<const std::int64_t> relay_reshape = {},
                                            std::optional<TensorOutputSpec> assertion = {}) {
  Graph graph{"runtime-tensor-lifecycle-binding"};
  auto runner = graph.op<BindingRunner>("runner", binding);
  auto sink = graph.op<RequirementSink>("sink", requirement);
  if (relayed) {
    auto relay = graph.op<PartialRelay>(
        "relay",
        PartialRelay::Forwarding{
            .preserved = relayed, .declared = relay_contract, .reshape = relay_reshape});
    if (assertion) {
      graph.configure(relay->output).produces_tensor(*assertion);
    }
    graph.add_flow(runner->output, relay->input, ConnectionOptions{.queue_depth = 1U});
    graph.add_flow(relay->output, sink->input, ConnectionOptions{.queue_depth = 1U});
  } else {
    graph.add_flow(runner->output, sink->input, ConnectionOptions{.queue_depth = 1U});
  }
  graph.set_default_clock(graph.add_clock<RealtimeClock>("runtime-test-clock"));
  return compile(graph);
}

// Run until the sink receives one Tensor and report whether it did.
void expect_delivery(const ExecutionPlan& plan) {
  RunSession session = run_async(plan);
  const bool observed = LifecycleFactProbe::wait_for_receipts(1U);
  session.request_stop();
  session.wait();

  ASSERT_TRUE(observed) << tokens(session.diagnostics());
  EXPECT_EQ(session.termination(), RunTermination::kStopped) << tokens(session.diagnostics());
  const std::lock_guard lock(LifecycleFactProbe::mutex);
  EXPECT_FALSE(LifecycleFactProbe::bind_error.has_value());
  EXPECT_FALSE(LifecycleFactProbe::emit_error.has_value());
  EXPECT_EQ(LifecycleFactProbe::received, 1U);
}

// float32 host scores of any rank up to 4, within the envelope's byte span.
[[nodiscard]] TensorOutputSpec rank_range_envelope() {
  return TensorOutputSpec{
      .representation = {.memory_kind = MemoryKind::kHost, .dtype = kFloat32},
      .bounds = TensorBounds{.max_rank = 4U, .max_byte_span = kEnvelopeBytes},
      .storage = TensorOutputStorage::kRuntimePool,
  };
}

constexpr std::array<std::int64_t, 3U> kRank3Shape{2, 4, 3};

// REQ: LIFECYCLE-016
// REQ: COMPILE-121
TEST(RunSessionTensorLifecycleFacts, DefaultRelayInheritsEveryBindableFact) {
  LifecycleFactProbe::reset();
  Graph graph{"default-lifecycle-facts"};
  const BindingRunner::Binding binding{
      .envelope = rank_range_envelope(),
      .facts = kLifecycleBindableTensorFacts,
      .representation = {.rank = 3U, .axis_layout = TensorAxisLayout::kHWC},
      .bounds = TensorBounds{.max_rank = 3U, .max_byte_span = kEnvelopeBytes},
      .shape = kRank3Shape};
  const auto source = graph.op<BindingRunner>("runner", binding);
  const auto relay = graph.op<PartialRelay>("relay", PartialRelay::Forwarding{});
  const auto sink = graph.op<RequirementSink>(
      "sink",
      TensorInputSpec{
          .representation = {.dtype = dtype::kFloat32, .axis_layout = TensorAxisLayout::kHWC},
          .bounds = TensorBounds{.max_byte_span = kEnvelopeBytes}});
  graph.add_flow(source->output, relay->input);
  graph.add_flow(relay->output, sink->input);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  ASSERT_EQ(plan.port_contract_derivations().size(), 1U);
  EXPECT_EQ(plan.port_contract_derivations().front().facts,
            static_cast<std::uint32_t>(kLifecycleBindableTensorFacts));
  expect_delivery(plan);
}

// A bound axis layout fixes the rank, so an HWC consumer of a rank-4 envelope waits for the binding
// instead of failing at add_flow(), directly or through a relay that preserves only the rank.
// REQ: LIFECYCLE-016
TEST(RunSessionTensorLifecycleFacts, ALayoutBindingSettlesTheRank) {
  const BindingRunner::Binding binding{
      .envelope = rank_range_envelope(),
      .facts = TensorFact::kAxisLayout,
      .representation = {.axis_layout = TensorAxisLayout::kHWC},
      .shape = kRank3Shape,
  };
  struct Route {
    std::optional<TensorFact> relayed;
    TensorInputSpec requirement;
  };
  const std::array<Route, 2U> routes{
      Route{.relayed = std::nullopt,
            .requirement = {.representation = {.memory_kind = MemoryKind::kHost,
                                               .axis_layout = TensorAxisLayout::kHWC}}},
      Route{.relayed = TensorFact::kRank,
            .requirement = {.representation = {.memory_kind = MemoryKind::kHost, .rank = 3U}}},
  };
  for (const auto& route : routes) {
    LifecycleFactProbe::reset();
    const ExecutionPlan plan = compile_binding(binding, route.requirement, route.relayed);
    ASSERT_TRUE(plan.ok()) << plan.json();
    ASSERT_EQ(plan.port_contract_obligations().size(), 1U) << plan.json();
    expect_delivery(plan);
  }
}

// Bound bounds may lower the maximum rank, so a rank-2 consumer of a rank-4 envelope waits for the
// binding, directly or through a relay that preserves only the rank.
// REQ: LIFECYCLE-016
TEST(RunSessionTensorLifecycleFacts, ABoundsBindingNarrowsTheRank) {
  const BindingRunner::Binding binding{
      .envelope = rank_range_envelope(),
      .facts = TensorFact::kBounds,
      .bounds = TensorBounds{.max_rank = 2U, .max_byte_span = kEnvelopeBytes},
      .shape = kRank2Shape,
  };
  const TensorInputSpec requirement{.representation = {.memory_kind = MemoryKind::kHost},
                                    .bounds = TensorBounds{.max_rank = 2U}};
  for (const auto relayed : {std::optional<TensorFact>{}, std::optional{TensorFact::kRank}}) {
    LifecycleFactProbe::reset();
    const ExecutionPlan plan = compile_binding(binding, requirement, relayed);
    ASSERT_TRUE(plan.ok()) << plan.json();
    ASSERT_EQ(plan.port_contract_obligations().size(), 1U) << plan.json();
    expect_delivery(plan);
  }
}

// REQ: LIFECYCLE-016
TEST(RunSessionTensorLifecycleFacts, ABoundsBindingIntersectsEveryAlternativeRank) {
  for (const bool mask : {false, true}) {
    SCOPED_TRACE(mask);
    const std::array forms{
        TensorAlternative{.representation = {.memory_kind = MemoryKind::kHost,
                                             .dtype = kFloat32,
                                             .rank = mask ? std::nullopt : std::optional{2U}},
                          .ranks = mask ? TensorRankSet{2U, 4U} : TensorRankSet{},
                          .bounds = tensor_bounds(kEnvelopeBytes)},
        TensorAlternative{
            .representation = {.memory_kind = MemoryKind::kHost, .dtype = kFloat32, .rank = 4U},
            .bounds = tensor_bounds(kEnvelopeBytes)}};
    const BindingRunner::Binding binding{
        .envelope = TensorOutputSpec{.storage = TensorOutputStorage::kRuntimePool,
                                     .alternatives = std::span{forms}.first(mask ? 1U : 2U)},
        .facts = TensorFact::kBounds,
        .bounds = TensorBounds{.max_rank = 2U, .max_byte_span = kEnvelopeBytes},
        .shape = kRank2Shape};
    const TensorInputSpec requirement{
        .representation = {.memory_kind = MemoryKind::kHost, .dtype = kFloat32},
        .bounds = TensorBounds{.max_rank = 2U}};
    for (const auto relay :
         {std::optional<TensorFact>{}, std::optional{TensorFact::kRank | TensorFact::kDtype}}) {
      LifecycleFactProbe::reset();
      const auto plan = compile_binding(binding, requirement, relay);
      ASSERT_TRUE(plan.ok()) << plan.json();
      ASSERT_EQ(plan.port_contract_obligations().size(), 1U);
      expect_delivery(plan);
    }
  }
}

// REQ: LIFECYCLE-016
TEST(RunSessionTensorLifecycleFacts, ABoundsBindingCannotEliminateEveryAlternative) {
  LifecycleFactProbe::reset();
  constexpr std::array forms{
      TensorAlternative{
          .representation = {.memory_kind = MemoryKind::kHost, .dtype = kFloat32, .rank = 4U},
          .bounds = tensor_bounds(kEnvelopeBytes)},
      TensorAlternative{
          .representation = {.memory_kind = MemoryKind::kHost, .dtype = kFloat32, .rank = 6U},
          .bounds = tensor_bounds(kEnvelopeBytes)}};
  const BindingRunner::Binding binding{
      .envelope =
          TensorOutputSpec{.storage = TensorOutputStorage::kRuntimePool, .alternatives = forms},
      .facts = TensorFact::kBounds,
      .bounds = TensorBounds{.max_rank = 2U, .max_byte_span = kEnvelopeBytes},
      .shape = kRank2Shape};
  const auto plan = compile_binding(
      binding, TensorInputSpec{.representation = {.memory_kind = MemoryKind::kHost}}, std::nullopt);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  const bool ended = session.wait_for(5s);
  session.request_stop();
  session.wait();
  ASSERT_TRUE(ended);
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  const auto diagnostics = session.diagnostics();
  const auto* invalid = find_token(diagnostics, "PORT_TENSOR_BINDING_INVALID");
  ASSERT_NE(invalid, nullptr) << tokens(diagnostics);
  EXPECT_NE(explanation(*invalid).find("eliminate every form"), std::string::npos);
  const std::lock_guard lock(LifecycleFactProbe::mutex);
  EXPECT_FALSE(LifecycleFactProbe::emitted);
}

// float32 at rank 2 or int32 at rank 3; binding the element type selects the rank.
constexpr std::array<TensorAlternative, 2U> kDtypeSelectsRank{
    TensorAlternative{
        .representation = {.memory_kind = MemoryKind::kHost, .dtype = kFloat32, .rank = 2U},
        .bounds = tensor_bounds(kEnvelopeBytes),
    },
    TensorAlternative{
        .representation = {.memory_kind = MemoryKind::kHost, .dtype = kInt32, .rank = 3U},
        .bounds = tensor_bounds(kEnvelopeBytes),
    },
};

// A relay that preserves only the rank still passes on the rank the element type selected: a
// float32 binding reaches the rank-2 sink, and an int32 binding fails at the barrier as the direct
// connection would.
// REQ: LIFECYCLE-016
TEST(RunSessionTensorLifecycleFacts, ARankOnlyRelayKeepsTheRankTheBindingSelected) {
  const BindingRunner::Binding binding{
      .envelope = TensorOutputSpec{.storage = TensorOutputStorage::kRuntimePool,
                                   .alternatives = kDtypeSelectsRank},
      .facts = TensorFact::kDtype,
      .shape = kRank2Shape,
  };
  const TensorInputSpec requirement{
      .representation = {.memory_kind = MemoryKind::kHost, .rank = 2U}};
  for (const auto relayed : {std::optional<TensorFact>{}, std::optional{TensorFact::kRank}}) {
    LifecycleFactProbe::reset();
    const ExecutionPlan plan = compile_binding(binding, requirement, relayed);
    ASSERT_TRUE(plan.ok()) << plan.json();
    if (relayed) {
      ASSERT_EQ(plan.port_contract_derivations().size(), 1U) << plan.json();
      EXPECT_EQ(plan.port_contract_derivations().front().facts,
                static_cast<std::uint32_t>(TensorFact::kRank));
    }
    expect_delivery(plan);
  }

  LifecycleFactProbe::reset();
  LifecycleFactProbe::bound_dtype = kInt32;
  const ExecutionPlan plan = compile_binding(binding, requirement, TensorFact::kRank);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto diagnostics = failed_startup(plan);
  const Diagnostic* mismatch = find_token(diagnostics, "PORT_CONTRACT_BINDING_MISMATCH");
  ASSERT_NE(mismatch, nullptr) << tokens(diagnostics);
  const std::string text = explanation(*mismatch);
  EXPECT_NE(text.find("relay.out -> sink.scores: rank provided 3, required 2"), std::string::npos)
      << text;
}

// float32 in HWC or int32 in CHW; binding the element type selects the layout.
constexpr std::array<TensorAlternative, 2U> kDtypeSelectsLayout{
    TensorAlternative{
        .representation = {.memory_kind = MemoryKind::kHost,
                           .dtype = kFloat32,
                           .axis_layout = TensorAxisLayout::kHWC},
        .bounds = tensor_bounds(kEnvelopeBytes),
    },
    TensorAlternative{
        .representation = {.memory_kind = MemoryKind::kHost,
                           .dtype = kInt32,
                           .axis_layout = TensorAxisLayout::kCHW},
        .bounds = tensor_bounds(kEnvelopeBytes),
    },
};

// A relay that may change the element type and preserves only the layout passes on the layout the
// float32 binding selected, so its HWC consumer receives the image.
// REQ: LIFECYCLE-016
TEST(RunSessionTensorLifecycleFacts, ALayoutOnlyRelayKeepsTheLayoutTheBindingSelected) {
  LifecycleFactProbe::reset();
  const BindingRunner::Binding binding{
      .envelope = TensorOutputSpec{.storage = TensorOutputStorage::kRuntimePool,
                                   .alternatives = kDtypeSelectsLayout},
      .facts = TensorFact::kDtype,
      .shape = kRank3Shape,
  };
  const ExecutionPlan plan =
      compile_binding(binding,
                      TensorInputSpec{.representation = {.memory_kind = MemoryKind::kHost,
                                                         .axis_layout = TensorAxisLayout::kHWC}},
                      TensorFact::kAxisLayout);
  ASSERT_TRUE(plan.ok()) << plan.json();
  ASSERT_EQ(plan.port_contract_derivations().size(), 1U) << plan.json();
  expect_delivery(plan);
}

// A relay's own rank limit, declared or asserted by the application, bounds the rank its source
// binds within a wider envelope: rank 3 fails at the barrier and rank 2 reaches the sink. A relay
// the application asserts emits float32 likewise refuses an int32 selection from a float32-or-int32
// family.
// REQ: LIFECYCLE-016
TEST(RunSessionTensorLifecycleFacts, ARelayKeepsItsOwnLimitsOverABoundFact) {
  const TensorOutputSpec rank_two{.representation = {.memory_kind = MemoryKind::kHost},
                                  .bounds = TensorBounds{.max_rank = 2U}};
  const TensorInputSpec host{.representation = {.memory_kind = MemoryKind::kHost}};
  struct Limit {
    TensorOutputSpec declared;
    std::optional<TensorOutputSpec> assertion;
  };
  const std::array<Limit, 2U> limits{
      Limit{.declared = rank_two, .assertion = std::nullopt},
      Limit{.declared = kHostOutput,
            .assertion = TensorOutputSpec{.bounds = TensorBounds{.max_rank = 2U}}},
  };
  for (const auto& limit : limits) {
    for (const std::uint32_t rank : {3U, 2U}) {
      LifecycleFactProbe::reset();
      const BindingRunner::Binding binding{
          .envelope = rank_range_envelope(),
          .facts = TensorFact::kRank,
          .representation = {.rank = rank},
          .shape = rank == 3U ? std::span<const std::int64_t>{kRank3Shape}
                              : std::span<const std::int64_t>{kRank2Shape},
      };
      const ExecutionPlan plan =
          compile_binding(binding, host, TensorFact::kRank, limit.declared, {}, limit.assertion);
      ASSERT_TRUE(plan.ok()) << plan.json();
      ASSERT_EQ(plan.port_contract_derivations().size(), 1U) << plan.json();
      if (rank == 2U) {
        expect_delivery(plan);
        continue;
      }
      const auto diagnostics = failed_startup(plan);
      const Diagnostic* mismatch = find_token(diagnostics, "PORT_CONTRACT_BINDING_MISMATCH");
      ASSERT_NE(mismatch, nullptr) << tokens(diagnostics);
      const std::string text = explanation(*mismatch);
      EXPECT_NE(text.find("relay.out: no form it declares agrees with the Tensor facts {rank} "
                          "passed through from runner.scores: runner.scores is bound to rank 3; "
                          "relay.out admits rank <= 2"),
                std::string::npos)
          << text;
    }
  }

  LifecycleFactProbe::reset();
  LifecycleFactProbe::bound_dtype = kInt32;
  const BindingRunner::Binding family{
      .envelope = TensorOutputSpec{.storage = TensorOutputStorage::kRuntimePool,
                                   .alternatives = kDtypeSelectsRank},
      .facts = TensorFact::kDtype,
      .shape = kRank3Shape,
  };
  const ExecutionPlan plan =
      compile_binding(family,
                      host,
                      TensorFact::kDtype,
                      kHostOutput,
                      {},
                      TensorOutputSpec{.representation = {.dtype = kFloat32}});
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto diagnostics = failed_startup(plan);
  const Diagnostic* mismatch = find_token(diagnostics, "PORT_CONTRACT_BINDING_MISMATCH");
  ASSERT_NE(mismatch, nullptr) << tokens(diagnostics);
  const std::string text = explanation(*mismatch);
  EXPECT_NE(text.find("runner.scores is bound to dtype int32; relay.out admits dtype float32"),
            std::string::npos)
      << text;
}

// float32 at rank 2 or 3, or int32 at rank 2: binding one fact may leave several values of another.
constexpr std::array<TensorAlternative, 3U> kPartlySelectingForms{
    TensorAlternative{
        .representation = {.memory_kind = MemoryKind::kHost, .dtype = kFloat32, .rank = 2U},
        .bounds = tensor_bounds(kEnvelopeBytes),
    },
    TensorAlternative{
        .representation = {.memory_kind = MemoryKind::kHost, .dtype = kFloat32, .rank = 3U},
        .bounds = tensor_bounds(kEnvelopeBytes),
    },
    TensorAlternative{
        .representation = {.memory_kind = MemoryKind::kHost, .dtype = kInt32, .rank = 2U},
        .bounds = tensor_bounds(kEnvelopeBytes),
    },
};

// A binding that leaves several forms leaves the producer free to emit any of them, so the relay's
// own limit must admit every one. A rank-2 relay accepts an int32 binding, which leaves only rank
// 2, and refuses a float32 binding, which leaves rank 3 too. A relay the application asserts emits
// float32 accepts a rank-3 binding and refuses a rank-2 one, which leaves int32 too. Each refusal
// happens at the barrier, before any compute callback runs.
// REQ: LIFECYCLE-016
TEST(RunSessionTensorLifecycleFacts, ARelayAdmitsEveryFormABindingLeaves) {
  const TensorInputSpec host{.representation = {.memory_kind = MemoryKind::kHost}};
  const TensorOutputSpec family{.storage = TensorOutputStorage::kRuntimePool,
                                .alternatives = kPartlySelectingForms};
  const TensorOutputSpec rank_two{.representation = {.memory_kind = MemoryKind::kHost},
                                  .bounds = TensorBounds{.max_rank = 2U}};
  const TensorOutputSpec float32{.representation = {.dtype = kFloat32}};
  struct Case {
    BindingRunner::Binding binding;
    DLDataType dtype;
    TensorFact relayed;
    TensorOutputSpec declared;
    std::optional<TensorOutputSpec> assertion;
    std::string_view refusal;  // Empty when every remaining form fits.
  };
  const std::array<Case, 4U> cases{
      Case{.binding = {.envelope = family, .facts = TensorFact::kDtype, .shape = kRank2Shape},
           .dtype = kInt32,
           .relayed = TensorFact::kRank,
           .declared = rank_two},
      Case{.binding = {.envelope = family, .facts = TensorFact::kDtype, .shape = kRank3Shape},
           .dtype = kFloat32,
           .relayed = TensorFact::kRank,
           .declared = rank_two,
           .refusal = "runner.scores is bound to rank 2 | rank 3; relay.out admits rank 2"},
      Case{.binding = {.envelope = family,
                       .facts = TensorFact::kRank,
                       .representation = {.rank = 3U},
                       .shape = kRank3Shape},
           .dtype = kFloat32,
           .relayed = TensorFact::kDtype,
           .declared = kHostOutput,
           .assertion = float32},
      Case{.binding = {.envelope = family,
                       .facts = TensorFact::kRank,
                       .representation = {.rank = 2U},
                       .shape = kRank2Shape},
           .dtype = kInt32,
           .relayed = TensorFact::kDtype,
           .declared = kHostOutput,
           .assertion = float32,
           .refusal = "runner.scores is bound to dtype float32 | dtype int32; relay.out admits "
                      "dtype float32"},
  };
  for (const auto& route : cases) {
    LifecycleFactProbe::reset();
    LifecycleFactProbe::bound_dtype = route.dtype;
    LifecycleFactProbe::emit_dtype = route.dtype;
    const ExecutionPlan plan =
        compile_binding(route.binding, host, route.relayed, route.declared, {}, route.assertion);
    ASSERT_TRUE(plan.ok()) << plan.json();
    if (route.refusal.empty()) {
      expect_delivery(plan);
      continue;
    }
    const auto diagnostics = failed_startup(plan);
    const Diagnostic* mismatch = find_token(diagnostics, "PORT_CONTRACT_BINDING_MISMATCH");
    ASSERT_NE(mismatch, nullptr) << tokens(diagnostics);
    const std::string text = explanation(*mismatch);
    EXPECT_NE(text.find(route.refusal), std::string::npos) << text;
    const std::lock_guard lock(LifecycleFactProbe::mutex);
    EXPECT_FALSE(LifecycleFactProbe::emitted);
  }
}

// A relay that preserves only the bounds passes on their rank limit, not the exact rank its source
// also states, so it may emit a rank-2 Tensor within the bound rank-4 limit.
// REQ: LIFECYCLE-016
TEST(RunSessionTensorLifecycleFacts, ABoundsOnlyRelayMayChangeTheRankWithinTheBounds) {
  LifecycleFactProbe::reset();
  const TensorBounds bounds{.max_rank = 4U, .max_byte_span = kEnvelopeBytes};
  const BindingRunner::Binding binding{
      .envelope =
          TensorOutputSpec{
              .representation = {.memory_kind = MemoryKind::kHost, .dtype = kFloat32, .rank = 3U},
              .bounds = bounds,
              .storage = TensorOutputStorage::kRuntimePool,
          },
      .facts = TensorFact::kBounds,
      .bounds = bounds,
      .shape = kRank3Shape,
  };
  const ExecutionPlan plan =
      compile_binding(binding,
                      TensorInputSpec{.representation = {.memory_kind = MemoryKind::kHost}},
                      TensorFact::kBounds,
                      kHostOutput,
                      kRank2Shape);
  ASSERT_TRUE(plan.ok()) << plan.json();
  ASSERT_EQ(plan.port_contract_derivations().size(), 1U) << plan.json();
  expect_delivery(plan);
}

// A consumer that declares no requirement at setup and binds one when its model loads.
class UnstatedSink final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.input(input, "scores")
        .lifecycle_tensor_requirement(LifecycleStage::kDiscover,
                                      TensorFact::kDtype | TensorFact::kRank);
    spec.lifecycle().stage(LifecycleStage::kDiscover, &UnstatedSink::discover);
  }

  LifecycleStatus discover(LifecycleContext& context) noexcept {
    const std::lock_guard lock(LifecycleFactProbe::mutex);
    auto bound = context.bind_tensor_requirement(
        input,
        TensorRepresentation{.dtype = LifecycleFactProbe::bound_dtype,
                             .rank = LifecycleFactProbe::bound_rank});
    if (!bound) {
      LifecycleFactProbe::bind_error = bound.error().code;
      return LifecycleStatus::kFatalFailure;
    }
    return LifecycleStatus::kOk;
  }

  [[nodiscard]] expected<void, Error> compute(ExecutionContext&) override {
    if (input.receive()) {
      LifecycleFactProbe::record_receive();
    }
    return {};
  }

  Input<Tensor> input;
};

// An input without a setup requirement accepts any Tensor until it binds one, which the barrier
// then checks like any other.
// REQ: LIFECYCLE-016
TEST(RunSessionTensorLifecycleFacts, AnInputWithoutASetupRequirementBindsOne) {
  const auto compile_unstated = [] {
    Graph graph{"runtime-tensor-lifecycle-unstated"};
    auto source = graph.op<ResolvedSource>("source");
    auto sink = graph.op<UnstatedSink>("sink");
    graph.add_flow(source->output, sink->input, ConnectionOptions{.queue_depth = 1U});
    graph.set_default_clock(graph.add_clock<RealtimeClock>("runtime-test-clock"));
    return compile(graph);
  };
  LifecycleFactProbe::reset();
  const ExecutionPlan plan = compile_unstated();
  ASSERT_TRUE(plan.ok()) << plan.json();
  ASSERT_EQ(plan.port_contract_obligations().size(), 1U) << plan.json();
  expect_delivery(plan);

  LifecycleFactProbe::reset();
  LifecycleFactProbe::bound_dtype = kInt32;
  const auto diagnostics = failed_startup(compile_unstated());
  const Diagnostic* mismatch = find_token(diagnostics, "PORT_CONTRACT_BINDING_MISMATCH");
  ASSERT_NE(mismatch, nullptr) << tokens(diagnostics);
  EXPECT_NE(explanation(*mismatch).find("dtype provided float32, required int32"),
            std::string::npos)
      << explanation(*mismatch);
}

// REQ: COMPILE-122
TEST(RunSessionTensorLifecycleFacts, ARankOnlyOutputBindingAcceptsLayoutEvidence) {
  LifecycleFactProbe::reset();
  const BindingRunner::Binding binding{
      .envelope = rank_range_envelope(),
      .facts = TensorFact::kRank,
      .representation = {.axis_layout = TensorAxisLayout::kHWC},
      .shape = kRank3Shape,
  };
  const auto plan = compile_binding(binding, {.representation = {.rank = 3U}}, {});
  ASSERT_TRUE(plan.ok()) << plan.json();
  expect_delivery(plan);
}

// REQ: COMPILE-122
TEST(RunSessionTensorLifecycleFacts, ARankOnlyBindingRejectsContradictoryLayoutEvidence) {
  for (const auto representation :
       {TensorRepresentation{.rank = 2U, .axis_layout = TensorAxisLayout::kHWC},
        TensorRepresentation{.axis_layout = static_cast<TensorAxisLayout>(255U)}}) {
    LifecycleFactProbe::reset();
    const BindingRunner::Binding binding{.envelope = rank_range_envelope(),
                                         .facts = TensorFact::kRank,
                                         .representation = representation,
                                         .shape = kRank3Shape};
    const auto plan = compile_binding(binding, {.representation = {.rank = 3U}}, {});
    ASSERT_TRUE(plan.ok()) << plan.json();
    const auto diagnostics = failed_startup(plan);
    EXPECT_NE(find_token(diagnostics, "PORT_TENSOR_BINDING_INVALID"), nullptr)
        << tokens(diagnostics);
  }
}

class RankOnlyDiscoveringSink final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.input(input, "scores")
        .expects_tensor(
            TensorInputSpec{.representation = {.memory_kind = MemoryKind::kHost, .dtype = kFloat32},
                            .bounds = TensorBounds{.max_rank = 4U}})
        .lifecycle_tensor_requirement(LifecycleStage::kDiscover, TensorFact::kRank);
    spec.lifecycle().stage(LifecycleStage::kDiscover, &RankOnlyDiscoveringSink::discover);
  }
  LifecycleStatus discover(LifecycleContext& context) noexcept {
    const auto result = context.bind_tensor_requirement(
        input, TensorRepresentation{.axis_layout = TensorAxisLayout::kHWC});
    return result ? LifecycleStatus::kOk : LifecycleStatus::kFatalFailure;
  }
  expected<void, Error> compute(ExecutionContext&) override {
    if (input.receive())
      LifecycleFactProbe::record_receive();
    return {};
  }
  Input<Tensor> input;
};

// REQ: COMPILE-122
TEST(RunSessionTensorLifecycleFacts, ARankOnlyInputBindingAcceptsLayoutEvidence) {
  LifecycleFactProbe::reset();
  Graph graph{"rank-only-input-layout-evidence"};
  const BindingRunner::Binding binding{.envelope = rank_range_envelope(),
                                       .facts = TensorFact::kRank,
                                       .representation = {.rank = 3U},
                                       .shape = kRank3Shape};
  const auto source = graph.op<BindingRunner>("runner", binding);
  const auto sink = graph.op<RankOnlyDiscoveringSink>("sink");
  graph.add_flow(source->output, sink->input);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  expect_delivery(plan);
}

class BoundsDiscoveringSink final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.input(input, "scores")
        .expects_tensor(TensorInputSpec{.representation = {.memory_kind = MemoryKind::kHost},
                                        .bounds = TensorBounds{.max_rank = 64U}})
        .lifecycle_tensor_requirement(LifecycleStage::kDiscover, TensorFact::kBounds);
    spec.lifecycle().stage(LifecycleStage::kDiscover, &BoundsDiscoveringSink::discover);
  }
  LifecycleStatus discover(LifecycleContext& context) noexcept {
    const auto result = context.bind_tensor_requirement(
        input, {}, TensorBounds{.max_rank = 32U, .max_byte_span = kEnvelopeBytes});
    return result ? LifecycleStatus::kOk : LifecycleStatus::kFatalFailure;
  }
  expected<void, Error> compute(ExecutionContext&) override {
    if (input.receive())
      LifecycleFactProbe::record_receive();
    return {};
  }
  Input<Tensor> input;
};

// REQ: COMPILE-122
TEST(RunSessionTensorLifecycleFacts, AHighRankBoundNarrowsThroughARelay) {
  LifecycleFactProbe::reset();
  const BindingRunner::Binding binding{
      .envelope =
          TensorOutputSpec{.representation = {.memory_kind = MemoryKind::kHost, .dtype = kFloat32},
                           .bounds = TensorBounds{.max_rank = 64U, .max_byte_span = kEnvelopeBytes},
                           .storage = TensorOutputStorage::kRuntimePool},
      .facts = TensorFact::kBounds,
      .bounds = TensorBounds{.max_rank = 32U, .max_byte_span = kEnvelopeBytes},
      .shape = kRank2Shape};
  Graph graph{"high-rank-bound-relay"};
  const auto source = graph.op<BindingRunner>("runner", binding);
  const auto relay =
      graph.op<PartialRelay>("relay", PartialRelay::Forwarding{.preserved = TensorFact::kBounds});
  graph.configure(relay->output)
      .produces_tensor(TensorOutputSpec{.bounds = TensorBounds{.max_rank = 64U}});
  const auto sink = graph.op<BoundsDiscoveringSink>("sink");
  graph.add_flow(source->output, relay->input);
  graph.add_flow(relay->output, sink->input);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  expect_delivery(plan);
}

class DtypeDiscoveringSink final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.input(input, "scores")
        .expects_tensor(TensorInputSpec{.representation = {.memory_kind = MemoryKind::kHost}})
        .lifecycle_tensor_requirement(LifecycleStage::kDiscover, TensorFact::kDtype);
    spec.lifecycle().stage(LifecycleStage::kDiscover, &DtypeDiscoveringSink::discover);
  }
  LifecycleStatus discover(LifecycleContext& context) noexcept {
    return context.bind_tensor_requirement(input, TensorRepresentation{.dtype = kFloat32})
               ? LifecycleStatus::kOk
               : LifecycleStatus::kFatalFailure;
  }
  expected<void, Error> compute(ExecutionContext&) override {
    if (input.receive())
      LifecycleFactProbe::record_receive();
    return {};
  }
  Input<Tensor> input;
};

// REQ: LIFECYCLE-016
TEST(RunSessionTensorLifecycleFacts, EquivalentFamiliesStayBoundedAcrossThreeDtypeRelays) {
  LifecycleFactProbe::reset();
  std::array<TensorAlternative, 16U> forms{};
  for (std::uint32_t i = 0; i < forms.size(); ++i) {
    forms[i] = TensorAlternative{
        .representation = {.memory_kind = MemoryKind::kHost, .dtype = kFloat32, .rank = i + 1U},
        .bounds = tensor_bounds(kEnvelopeBytes)};
  }
  const BindingRunner::Binding binding{
      .envelope = {.storage = TensorOutputStorage::kRuntimePool, .alternatives = forms},
      .facts = TensorFact::kDtype,
      .representation = {.dtype = kFloat32},
      .shape = kRank2Shape};
  Graph graph{"canonical-dtype-relays"};
  const auto source = graph.op<BindingRunner>("source", binding);
  const PartialRelay::Forwarding forwarding{.preserved = TensorFact::kDtype};
  const auto first = graph.op<PartialRelay>("first", forwarding);
  const auto second = graph.op<PartialRelay>("second", forwarding);
  const auto third = graph.op<PartialRelay>("third", forwarding);
  const auto sink = graph.op<DtypeDiscoveringSink>("sink");
  const ConnectionOptions connection{.queue_depth = 1U};
  graph.add_flow(source->output, first->input, connection);
  graph.add_flow(first->output, second->input, connection);
  graph.add_flow(second->output, third->input, connection);
  graph.add_flow(third->output, sink->input, connection);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  for (const auto& port : plan.ports()) {
    if (port.local_name == "out") {
      ASSERT_TRUE(port.tensor_contract);
      EXPECT_LE(port.tensor_contract->alternatives.size(), 1U);
    }
  }
  expect_delivery(plan);
}

// REQ: LIFECYCLE-016
// REQ: COMPILE-121
TEST(RunSessionTensorLifecycleFacts, HighRankIntervalsReachMatchingConsumersAndRejectLowerEmits) {
  std::vector<TensorAxisBounds> axes(40U, TensorAxisBounds{.max_extent = 1U});
  const std::array accepted{TensorAlternative{.representation = {.rank = 40U}},
                            TensorAlternative{.representation = {.rank = 41U}}};
  for (const auto emitted_rank : {40U, 39U}) {
    LifecycleFactProbe::reset();
    const std::vector<std::int64_t> shape(emitted_rank, 1);
    const std::vector<std::int64_t> source_shape(40U, 1);
    const BindingRunner::Binding binding{
        .envelope =
            TensorOutputSpec{
                .representation = {.memory_kind = MemoryKind::kHost, .dtype = kFloat32},
                .bounds = TensorBounds{.max_rank = 41U, .max_byte_span = kEnvelopeBytes},
                .storage = TensorOutputStorage::kRuntimePool},
        .facts = TensorFact::kBounds,
        .bounds = TensorBounds{.max_rank = 41U, .max_byte_span = kEnvelopeBytes, .axes = axes},
        .shape = source_shape};
    const auto plan = compile_binding(
        binding, TensorInputSpec{.alternatives = accepted}, TensorFact::kRank, kHostOutput, shape);
    ASSERT_TRUE(plan.ok()) << plan.json();
    if (emitted_rank == 40U) {
      expect_delivery(plan);
    } else {
      auto session = run_async(plan);
      bool emitted{};
      {
        std::unique_lock lock(LifecycleFactProbe::mutex);
        emitted = LifecycleFactProbe::cv.wait_for(
            lock, 5s, [] { return LifecycleFactProbe::emit_error.has_value(); });
      }
      session.request_stop();
      session.wait();
      ASSERT_TRUE(emitted);
      const std::lock_guard lock(LifecycleFactProbe::mutex);
      EXPECT_TRUE(LifecycleFactProbe::emit_error);
      EXPECT_EQ(LifecycleFactProbe::received, 0U);
    }
  }
}

// REQ: LIFECYCLE-016
// REQ: COMPILE-121
TEST(RunSessionTensorLifecycleFacts, RankOnlyProjectionRetainsCorrelatedAxisImpliedIntervals) {
  const std::array<TensorAxisBounds, 3> axes{TensorAxisBounds{.max_extent = 8U},
                                             TensorAxisBounds{.max_extent = 8U},
                                             TensorAxisBounds{.max_extent = 8U}};
  const std::array forms{
      TensorAlternative{
          .representation = {.memory_kind = MemoryKind::kHost, .dtype = kFloat32},
          .bounds = TensorBounds{.max_rank = 4U, .max_byte_span = kEnvelopeBytes, .axes = axes}},
      TensorAlternative{
          .representation = {.memory_kind = MemoryKind::kHost, .dtype = kInt32},
          .bounds = TensorBounds{.max_rank = 5U, .max_byte_span = kEnvelopeBytes, .axes = axes}}};
  for (const bool allowed : {true, false}) {
    LifecycleFactProbe::reset();
    LifecycleFactProbe::bound_dtype = allowed ? kFloat32 : kInt32;
    const std::array relay_forms{
        TensorAlternative{.representation = {.memory_kind = MemoryKind::kHost},
                          .ranks = allowed ? TensorRankSet{3U, 4U, 5U} : TensorRankSet{3U, 4U}}};
    const BindingRunner::Binding binding{
        .envelope =
            TensorOutputSpec{.storage = TensorOutputStorage::kRuntimePool, .alternatives = forms},
        .facts = TensorFact::kDtype,
        .shape = kRank3Shape};
    const auto plan =
        compile_binding(binding,
                        TensorInputSpec{.representation = {.memory_kind = MemoryKind::kHost}},
                        TensorFact::kRank,
                        kHostOutput,
                        {},
                        TensorOutputSpec{.alternatives = relay_forms});
    ASSERT_TRUE(plan.ok()) << plan.json();
    if (allowed) {
      expect_delivery(plan);
    } else {
      const auto diagnostics = failed_startup(plan);
      EXPECT_NE(find_token(diagnostics, "PORT_CONTRACT_BINDING_MISMATCH"), nullptr)
          << tokens(diagnostics);
      const std::lock_guard lock(LifecycleFactProbe::mutex);
      EXPECT_FALSE(LifecycleFactProbe::emitted);
    }
  }
}

// REQ: LIFECYCLE-016
// REQ: COMPILE-122
TEST(RunSessionTensorLifecycleFacts, DiscoverSelectsFamiliesBeyondTheDiagnosticDisplayLimit) {
  for (const auto count : {9U, 10U, 16U}) {
    LifecycleFactProbe::reset();
    std::vector<TensorAlternative> forms;
    for (std::uint32_t rank = 1U; rank <= count; ++rank) {
      forms.push_back(TensorAlternative{
          .representation = {.memory_kind = MemoryKind::kHost, .dtype = kFloat32, .rank = rank},
          .bounds = TensorBounds{.max_rank = rank, .max_byte_span = kEnvelopeBytes}});
    }
    constexpr std::array<std::int64_t, 1> shape{1};
    const BindingRunner::Binding binding{
        .envelope =
            TensorOutputSpec{.storage = TensorOutputStorage::kRuntimePool, .alternatives = forms},
        .facts = TensorFact::kDtype | TensorFact::kRank,
        .representation = {.rank = 1U},
        .shape = shape};
    const auto plan = compile_binding(
        binding, TensorInputSpec{.representation = {.dtype = kFloat32, .rank = 1U}}, std::nullopt);
    ASSERT_TRUE(plan.ok()) << plan.json();
    expect_delivery(plan);
  }
}

struct UndeclaredBindingProbe {
  std::mutex mutex;
  std::condition_variable changed;
  unsigned computes{};
  unsigned restored{};
  unsigned rejected{};
  bool sticky{true};
};

class UndeclaredBindingRunner final : public Operator<> {
 public:
  UndeclaredBindingRunner(std::shared_ptr<UndeclaredBindingProbe> probe, LifecycleStage stage,
                          bool startup, bool frontend)
      : probe_(std::move(probe)), stage_(stage), startup_(startup), frontend_(frontend) {}
  void setup(OperatorSpec& spec) override {
    spec.output(output, "output").produces_tensor(kHostOutput);
    spec.lifecycle().stage(LifecycleStage::kDiscover, &UndeclaredBindingRunner::discover);
    spec.lifecycle().stage(LifecycleStage::kStart, &UndeclaredBindingRunner::on_start);
  }
  Contract contract() const override {
    Contract result;
    result.trigger(OnClock{.period = 1ms});
    return result;
  }
  LifecycleStatus callback(LifecycleContext& context, LifecycleStage stage) noexcept {
    const auto phase = context.transition_phase();
    const bool restoring = phase == LifecycleTransitionPhase::kRestoreOld;
    if (stage == stage_ &&
        (restoring || phase == (startup_ ? LifecycleTransitionPhase::kStartupForward
                                         : LifecycleTransitionPhase::kRestartForward))) {
      const auto bind = [&]() {
        return frontend_
                   ? authoring::detail::PayloadRegistrationThunks<
                         std::uint32_t>::bind_lifecycle_tensor_facts(context, {}, {}, std::nullopt)
                   : context.bind_tensor_facts(output, TensorRepresentation{.dtype = kFloat32});
      };
      const auto first = bind();
      const auto second = bind();
      const std::lock_guard lock(probe_->mutex);
      ++probe_->rejected;
      probe_->sticky = probe_->sticky && !first && !second &&
                       first.error().code == (restoring && !frontend_
                                                  ? ErrorCode::kLifecycleInvalidCallingContext
                                                  : ErrorCode::kPermissionDenied) &&
                       second.error().code == first.error().code &&
                       second.error().message == first.error().message;
    }
    if (restoring && stage == LifecycleStage::kStart) {
      {
        const std::lock_guard lock(probe_->mutex);
        ++probe_->restored;
      }
      probe_->changed.notify_all();
    }
    // Ignoring a live forward error must still fail this callback. Restore errors remain inert.
    return LifecycleStatus::kOk;
  }
  LifecycleStatus discover(LifecycleContext& context) noexcept {
    return callback(context, LifecycleStage::kDiscover);
  }
  LifecycleStatus on_start(LifecycleContext& context) noexcept {
    return callback(context, LifecycleStage::kStart);
  }
  expected<void, Error> compute(ExecutionContext& context) override {
    if (!startup_ && !requested_) {
      requested_ = true;
      auto receipt =
          context.request_restart(LifecycleRestartOptions{.from_stage = LifecycleStage::kDiscover});
      if (!receipt)
        return make_unexpected(receipt.error());
    }
    {
      const std::lock_guard lock(probe_->mutex);
      ++probe_->computes;
    }
    probe_->changed.notify_all();
    return {};
  }
  Output<Tensor> output;

 private:
  std::shared_ptr<UndeclaredBindingProbe> probe_;
  LifecycleStage stage_;
  bool startup_;
  bool frontend_;
  bool requested_{};
};

// REQ: LIFECYCLE-016
// REQ: COMPILE-122
TEST(RunSessionTensorLifecycleFacts,
     ZeroDeclarationBindingErrorsRejectStartupAndRestoreOldRestart) {
  for (const auto stage : {LifecycleStage::kDiscover, LifecycleStage::kStart}) {
    for (const bool frontend : {false, true}) {
      for (const bool startup : {true, false}) {
        auto probe = std::make_shared<UndeclaredBindingProbe>();
        Graph graph{"zero-declaration-binding"};
        const auto runner =
            graph.op<UndeclaredBindingRunner>("runner", probe, stage, startup, frontend);
        graph.lifecycle().allow_self_restart(runner);
        graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
        CompileOptions options;
        options.lifecycle_transactions =
            LifecycleTransactionOptions{.max_pending_requests = 4U,
                                        .max_pending_transactions = 4U,
                                        .max_receipts = 8U,
                                        .max_fenced_operators = 8U,
                                        .max_candidate_generations = 8U,
                                        .max_events = 64U,
                                        .max_audit_records = 16U,
                                        .max_quiesce_records = 16U,
                                        .max_rollback_records = 32U};
        const auto baseline = compile(graph, options);
        ASSERT_TRUE(baseline.ok()) << baseline.json();
        const auto sink = std::make_shared<test::run_session::RecordingDiagnosticSink>();
        const auto plan = detail::RuntimeTestPlanAccess::with_diagnostic_sink(baseline, sink);
        auto session = run_async(plan);
        bool observed{};
        if (startup) {
          observed = session.wait_for(5s);
        } else {
          std::unique_lock lock(probe->mutex);
          observed = probe->changed.wait_for(
              lock, 5s, [&] { return probe->restored != 0U && probe->computes >= 2U; });
        }
        session.request_stop();
        session.wait();
        ASSERT_TRUE(observed) << tokens(session.diagnostics());
        EXPECT_EQ(session.termination(),
                  startup ? RunTermination::kFailed : RunTermination::kStopped);
        EXPECT_NE(find_token(session.diagnostics(), "PORT_TENSOR_BIND_NOT_AUTHORIZED"), nullptr)
            << tokens(session.diagnostics());
        const std::lock_guard lock(probe->mutex);
        EXPECT_TRUE(probe->sticky);
        EXPECT_GE(probe->rejected, startup ? 1U : 2U);
        if (startup) {
          EXPECT_EQ(probe->computes, 0U);
        } else {
          const auto receipts = sink->snapshot_lifecycle_receipts();
          ASSERT_EQ(receipts.size(), 1U);
          ASSERT_EQ(receipts.front().size(), 1U);
          EXPECT_EQ(receipts.front().front().state, LifecycleTransactionState::kRolledBack);
          EXPECT_EQ(receipts.front().front().effective_epoch, 1U);
        }
      }
    }
  }
}

// An unpooled producer: allocation must not provide the missing stride evidence.
class DtypeOnlyUnpooledSource final : public Operator<> {
 public:
  explicit DtypeOnlyUnpooledSource(DLDataType dtype) : dtype_(dtype) {}
  void setup(OperatorSpec& spec) override {
    spec.output(output, "scores")
        .produces_tensor(
            TensorOutputSpec{.representation = {.memory_kind = MemoryKind::kHost, .rank = 2U}})
        .lifecycle_tensor_facts(LifecycleStage::kDiscover, TensorFact::kDtype);
    spec.lifecycle().stage(LifecycleStage::kDiscover, &DtypeOnlyUnpooledSource::discover);
  }
  LifecycleStatus discover(LifecycleContext& context) noexcept {
    return context.bind_tensor_facts(output, TensorRepresentation{.dtype = dtype_})
               ? LifecycleStatus::kOk
               : LifecycleStatus::kFatalFailure;
  }
  Contract contract() const override {
    Contract result;
    result.trigger(OnClock{.period = 1ms});
    result.complete_after(ComputeCalls{.limit = 1U});
    return result;
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }
  Output<Tensor> output;

 private:
  DLDataType dtype_;
};

class AlternativeScoreSink final : public Operator<> {
 public:
  explicit AlternativeScoreSink(TensorInputSpec requirement) : requirement_(requirement) {}
  void setup(OperatorSpec& spec) override {
    spec.input(input, "scores").expects_tensor(requirement_);
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }
  Input<Tensor> input;

 private:
  TensorInputSpec requirement_;
};

// REQ: LIFECYCLE-016
// REQ: COMPILE-121
TEST(RunSessionTensorLifecycleFacts, DiscoverSelectsTheViableConsumerAlternativeInEitherOrder) {
  for (const bool reverse : {false, true}) {
    for (const bool accepted_dtype : {false, true}) {
      std::array forms{
          TensorAlternative{.representation = {.dtype = kFloat32,
                                               .rank = 2U,
                                               .strides = TensorStridePolicy::kContiguousOnly}},
          TensorAlternative{.representation = {.dtype = kInt32, .rank = 2U}}};
      if (reverse)
        std::ranges::reverse(forms);
      Graph graph{"discover-consumer-alternatives"};
      graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
      auto source = graph.op<DtypeOnlyUnpooledSource>("source", accepted_dtype ? kInt32 : kFloat32);
      auto sink = graph.op<AlternativeScoreSink>("sink", TensorInputSpec{.alternatives = forms});
      graph.add_flow(source->output, sink->input);
      const auto plan = compile(graph);
      ASSERT_TRUE(plan.ok()) << plan.json();
      if (accepted_dtype) {
        auto session = run_async(plan);
        session.wait();
        EXPECT_EQ(session.termination(), RunTermination::kCompleted);
      } else {
        const auto diagnostics = failed_startup(plan);
        EXPECT_NE(find_token(diagnostics, "PORT_CONTRACT_BINDING_MISMATCH"), nullptr);
      }
    }
  }
}

// Own host backing outside a Runtime pool so allocation cannot supply missing stride evidence.
// Representative tests: OverlappingRankBindingsUseOrdinaryMissingEvidencePolicy and
// OverlappingWildcardBindingsUseOrdinaryMissingEvidencePolicy.
class SelectionUnpooledSource final : public Operator<> {
 public:
  explicit SelectionUnpooledSource(TensorOutputSpec envelope, TensorFact facts = TensorFact::kRank,
                                   TensorRepresentation binding = {.rank = 2U},
                                   std::optional<TensorBounds> bounds = std::nullopt)
      : envelope_(std::move(envelope)), facts_(facts), binding_(binding), bounds_(bounds) {}
  void setup(OperatorSpec& spec) override {
    spec.output(output, "scores")
        .max_emits_per_compute(1U)
        .produces_tensor(envelope_)
        .lifecycle_tensor_facts(LifecycleStage::kDiscover, facts_);
    spec.lifecycle().stage(LifecycleStage::kDiscover, &SelectionUnpooledSource::discover);
  }
  LifecycleStatus discover(LifecycleContext& context) noexcept {
    auto bound = context.bind_tensor_facts(output, binding_, bounds_);
    if (!bound) {
      LifecycleFactProbe::bind_error = bound.error().code;
      return LifecycleStatus::kFatalFailure;
    }
    return LifecycleStatus::kOk;
  }
  Contract contract() const override {
    Contract result;
    result.trigger(OnClock{.period = 1ms});
    return result;
  }
  expected<void, Error> compute(ExecutionContext&) override {
    if (emitted_)
      return {};
    emitted_ = true;
    auto tensor = make_tensor(kRank2Shape,
                              kFloat32,
                              std::nullopt,
                              MemoryStorageType::kSystem,
                              std::make_shared<UnboundedAllocator>());
    if (!tensor) {
      LifecycleFactProbe::record_emit(tensor.error().code);
      return {};
    }
    auto published = output.emit(Sample<Tensor>{std::move(*tensor), {}});
    LifecycleFactProbe::record_emit(published ? std::nullopt
                                              : std::optional{published.error().code});
    return {};
  }
  Output<Tensor> output;

 private:
  TensorOutputSpec envelope_;
  TensorFact facts_;
  TensorRepresentation binding_;
  std::optional<TensorBounds> bounds_;
  bool emitted_{};
};

// REQ: COMPILE-121
// REQ: LIFECYCLE-016
TEST(RunSessionTensorLifecycleFacts, OverlappingRankBindingsUseOrdinaryMissingEvidencePolicy) {
  // source[range plus exact rank 2] -> sink[rank 2, contiguous]; Discover binds rank 2.
  for (const bool expanded : {false, true}) {
    for (const bool reverse : {false, true}) {
      for (const auto policy : {MissingEvidencePolicy::kWarn, MissingEvidencePolicy::kReject}) {
        LifecycleFactProbe::reset();
        std::vector<TensorAlternative> forms;
        if (expanded) {
          for (std::uint32_t rank = 0U; rank <= 4U; ++rank)
            forms.push_back(TensorAlternative{.representation = {.memory_kind = MemoryKind::kHost,
                                                                 .dtype = kFloat32,
                                                                 .rank = rank}});
        } else {
          forms.push_back(TensorAlternative{
              .representation = {.memory_kind = MemoryKind::kHost, .dtype = kFloat32},
              .bounds = TensorBounds{.max_rank = 4U}});
        }
        forms.push_back(
            TensorAlternative{.representation = {.memory_kind = MemoryKind::kHost,
                                                 .dtype = kFloat32,
                                                 .rank = 2U,
                                                 .strides = TensorStridePolicy::kContiguousOnly}});
        if (reverse)
          std::ranges::reverse(forms);
        Graph graph{"runtime-overlapping-rank-binding"};
        auto source =
            graph.op<SelectionUnpooledSource>("source", TensorOutputSpec{.alternatives = forms});
        auto sink = graph.op<RequirementSink>(
            "sink",
            TensorInputSpec{.representation = {.dtype = kFloat32,
                                               .rank = 2U,
                                               .strides = TensorStridePolicy::kContiguousOnly}});
        graph.add_flow(source->output, sink->input);
        graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
        const auto plan = compile(graph, CompileOptions{.missing_tensor_evidence = policy});
        // Key assertions: Warn has no impossible deferred proof and reaches actual delivery
        // after rank-2 refinement; Reject refuses the unbindable stride requirement at compile.
        EXPECT_EQ(plan.ok(), policy == MissingEvidencePolicy::kWarn) << plan.json();
        EXPECT_TRUE(plan.port_contract_obligations().empty()) << plan.json();
        if (policy == MissingEvidencePolicy::kWarn) {
          ASSERT_TRUE(plan.ok()) << plan.json();
          expect_delivery(plan);
          EXPECT_FALSE(LifecycleFactProbe::bind_error.has_value());
          EXPECT_FALSE(LifecycleFactProbe::emit_error.has_value());
        }
      }
    }
  }
}

// REQ: COMPILE-121
// REQ: LIFECYCLE-016
TEST(RunSessionTensorLifecycleFacts, OverlappingWildcardBindingsUseOrdinaryMissingEvidencePolicy) {
  for (unsigned selection : {0U, 1U, 2U, 3U}) {
    for (const bool reverse : {false, true}) {
      for (const auto policy : {MissingEvidencePolicy::kWarn, MissingEvidencePolicy::kReject}) {
        SCOPED_TRACE(::testing::Message()
                     << selection << ":" << reverse << ":" << static_cast<int>(policy));
        LifecycleFactProbe::reset();
        const bool dtype = selection == 0U || selection == 3U;
        const bool layout = selection == 1U || selection == 3U;
        // Key setup: the unpooled source retains the broad form after binding concrete facts.
        std::array forms{
            TensorAlternative{
                .representation = {.memory_kind = MemoryKind::kHost,
                                   .dtype = dtype ? std::nullopt : std::optional{kFloat32},
                                   .rank = selection == 2U ? std::nullopt : std::optional{2U}},
                .bounds = TensorBounds{.max_rank = 4U}},
            TensorAlternative{
                .representation = {
                    .memory_kind = MemoryKind::kHost,
                    .dtype = kFloat32,
                    .rank = 2U,
                    .strides = TensorStridePolicy::kContiguousOnly,
                    .axis_layout = layout ? std::optional{TensorAxisLayout::kHW} : std::nullopt}}};
        if (reverse)
          std::ranges::reverse(forms);
        const auto facts = selection == 0U   ? TensorFact::kDtype
                           : selection == 1U ? TensorFact::kAxisLayout
                           : selection == 2U ? TensorFact::kBounds
                                             : TensorFact::kDtype | TensorFact::kAxisLayout;
        const TensorRepresentation binding{
            .dtype = dtype ? std::optional{kFloat32} : std::nullopt,
            .axis_layout = layout ? std::optional{TensorAxisLayout::kHW} : std::nullopt};
        const std::array axes{TensorAxisBounds{.max_extent = 2U},
                              TensorAxisBounds{.max_extent = 4U}};
        const auto bounds = selection == 2U
                                ? std::optional{TensorBounds{.max_rank = 2U, .axes = axes}}
                                : std::nullopt;
        // Graph topology: source[overlapping family; binds only selected facts] -> sink.
        Graph graph{"runtime-overlapping-wildcard-binding"};
        auto source = graph.op<SelectionUnpooledSource>(
            "source", TensorOutputSpec{.alternatives = forms}, facts, binding, bounds);
        auto sink = graph.op<RequirementSink>(
            "sink",
            TensorInputSpec{
                .representation = {
                    .dtype = kFloat32,
                    .rank = 2U,
                    .strides = TensorStridePolicy::kContiguousOnly,
                    .axis_layout = layout ? std::optional{TensorAxisLayout::kHW} : std::nullopt}});
        graph.add_flow(source->output, sink->input);
        graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
        const auto plan = compile(graph, CompileOptions{.missing_tensor_evidence = policy});
        // Key assertions: Warn reaches actual delivery after refinement; Reject fails at
        // compile. Neither can replace ordinary stride validation with a Discover obligation.
        EXPECT_EQ(plan.ok(), policy == MissingEvidencePolicy::kWarn) << plan.json();
        EXPECT_TRUE(plan.port_contract_obligations().empty()) << plan.json();
        if (policy == MissingEvidencePolicy::kWarn) {
          ASSERT_TRUE(plan.ok()) << plan.json();
          expect_delivery(plan);
          EXPECT_FALSE(LifecycleFactProbe::bind_error.has_value());
        }
      }
    }
  }
}

// REQ: COMPILE-121
TEST(RunSessionTensorLifecycle, MissingLocalDerivationOriginFailsBeforePublishingFacts) {
  detail::ExecutionPlanState plan;
  plan.operator_parameters.resize(1U);
  plan.ports.push_back(
      PortPlanRecord{.id = PortId{1U},
                     .owner = VertexId{1U},
                     .direction = PortDirection::kOutput,
                     .tensor_contract = TensorContractRecord{.role = TensorContractRole::kOutput}});
  plan.port_contract_derivations.push_back(
      PortContractDerivationPlanRecord{.output = PortId{1U},
                                       .origin = PortId{2U},
                                       .stage = LifecycleStage::kDiscover,
                                       .facts = static_cast<std::uint32_t>(TensorFact::kDtype)});
  std::array<detail::RuntimeOperatorInstance, 1U> operators;
  operators[0].vertex = VertexId{1U};
  operators[0].operator_id = 1U;
  operators[0].replay_spec = std::make_unique<OperatorSpec>();
  auto created = detail::RuntimeTensorFactState::create(plan, operators);
  ASSERT_TRUE(created) << created.error().message;
  auto state = std::move(*created);
  ASSERT_NE(state, nullptr);
  EXPECT_TRUE(state->requires_barrier(LifecycleStage::kDiscover));
  state->begin_candidate({});
  std::string detail;
  const auto closed = state->close_stage_barrier(
      LifecycleStage::kDiscover, LifecycleTransitionPhase::kStartupForward, detail);
  ASSERT_FALSE(closed);
  EXPECT_EQ(closed.error().code, ErrorCode::kNotReady);
  EXPECT_EQ(closed.error().message, "PORT_CONTRACT_UNRESOLVED");
  EXPECT_NE(detail.find("could not derive"), std::string::npos);
  EXPECT_TRUE(state->published().empty());
}

}  // namespace
}  // namespace holoscan
