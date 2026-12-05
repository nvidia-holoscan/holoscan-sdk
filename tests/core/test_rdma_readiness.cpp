/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>

#include <gtest/gtest.h>
#include <holoscan/core/compile.hpp>
#include <holoscan/core/diagnostic.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/essential/rdma_readiness.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include "../runtime/continuation_readiness_test_support.hpp"
#include "../runtime/native_wait_probe.hpp"
#include "core/operator_spec_runtime_access.hpp"
#include "core/run_bindings_internal.hpp"
#include "core/source_selector_internal.hpp"
#include "essential/rdma_event_observation.hpp"
#include "essential/rdma_readiness_internal.hpp"
#include "runtime/runtime_test_access.hpp"

namespace holoscan {
namespace {
using namespace std::chrono_literals;
using essential::RDMACompletionBinding;
using essential::RDMACompletionOptions;
using essential::detail::RdmaBackend;
using essential::detail::RdmaBindingAccess;

class FakeRdma final : public RdmaBackend {
 public:
  FakeRdma() {
    if (::pipe2(fds_.data(), O_NONBLOCK | O_CLOEXEC) != 0)
      throw RuntimeError{Error{ErrorCode::kFailure}};
  }
  ~FakeRdma() override {
    ::close(fds_[0]);
    ::close(fds_[1]);
  }
  const void* channel_identity() const noexcept override {
    ++native_accesses;
    return this;
  }
  const void* cq_identity() const noexcept override {
    ++native_accesses;
    return &cq_;
  }
  int descriptor() const noexcept override {
    ++native_accesses;
    return invalid_descriptor ? std::numeric_limits<int>::max() : fds_[0];
  }
  expected<std::optional<const void*>, Error> next_event() noexcept override {
    observed_thread = std::this_thread::get_id();
    if (require_prepare && rearms == 0U)
      observed_before_prepare = true;
    {
      std::unique_lock lock{mutex};
      ++gets;
      changed.notify_all();
      if (hold_get)
        changed.wait(lock, [&] { return release_get; });
    }
    char value{};
    if (::read(fds_[0], &value, 1U) != 1)
      return std::optional<const void*>{};
    if (value == 's') {
      const std::lock_guard lock{mutex};
      ++completed_spurious_reads;
      changed.notify_all();
      return std::optional<const void*>{};
    }
    if (value == 'x')
      return make_unexpected(Error{ErrorCode::kReceiveError});
    ++obtained;
    return std::optional<const void*>{value == 'w' ? &wrong_cq_ : &cq_};
  }
  void acknowledge(const void* cq, std::uint32_t count) noexcept override {
    if (ack_calls < ack_batches.size())
      ack_batches[ack_calls++] = count;
    acknowledgments += count;
    if (cq == &wrong_cq_)
      wrong_acknowledgments += count;
  }
  expected<void, Error> rearm() noexcept override {
    ++rearms;
    if (fail_prepare || (fail_rearm_after_start && rearms > 1U))
      return make_unexpected(Error{ErrorCode::kProtocolError, prepare_failure_message});
    return {};
  }
  void emit(char event = 'e') { ASSERT_EQ(::write(fds_[1], &event, 1U), 1); }
  void close_writer() { ::close(std::exchange(fds_[1], -1)); }
  void close_reader() { ::close(std::exchange(fds_[0], -1)); }
  bool wait_computes(unsigned count) {
    std::unique_lock lock{mutex};
    return changed.wait_for(lock, 5s, [&] { return computes >= count; });
  }
  bool wait_spurious_read() {
    std::unique_lock lock{mutex};
    return changed.wait_for(lock, 5s, [&] { return completed_spurious_reads != 0U; });
  }
  bool wait_get() {
    std::unique_lock lock{mutex};
    return changed.wait_for(lock, 5s, [&] { return gets != 0U; });
  }
  std::atomic<unsigned> obtained{}, acknowledgments{}, wrong_acknowledgments{}, rearms{}, starts{};
  std::atomic<unsigned> application_cqe_polls{};
  mutable std::atomic<unsigned> native_accesses{};
  std::atomic<unsigned> arms{};
  bool require_prepare{};
  std::atomic_bool observed_before_prepare{};
  std::thread::id observed_thread, compute_thread;
  std::mutex mutex;
  std::condition_variable changed;
  unsigned computes{}, gets{}, completed_spurious_reads{};
  bool hold_get{}, release_get{};
  std::optional<LifecycleStage> restart;
  bool idle{}, wrong{}, spurious{}, fail_rearm_after_start{};
  bool ordered{true};
  bool fail_prepare{};
  bool invalid_descriptor{};
  std::string prepare_failure_message;
  std::string events;
  unsigned complete_after_events{1U};
  std::array<unsigned, 16> ack_batches{};
  unsigned ack_calls{};
  bool use_native{};
  bool hangup_after_start{};
  std::uint32_t batch{2U};

 private:
  std::array<int, 2> fds_{};
  int cq_{}, wrong_cq_{};
};

class RdmaConsumer final : public Operator<> {
 public:
  explicit RdmaConsumer(std::shared_ptr<FakeRdma> backend)
      : backend_(std::move(backend)),
        binding_(RDMACompletionOptions{.acknowledgement_batch_size = backend_->batch}) {}
  void setup(OperatorSpec& spec) override {
    spec.doorbell_source(ready_, "ready").capacity(2);
    binding_.declare(spec, ready_);
    spec.lifecycle().stage(LifecycleStage::kArm, &RdmaConsumer::arm);
  }
  Contract contract() const override { return Contract{}.trigger(OnDoorbell{ready_}); }
  void start() override {
    ++backend_->starts;
    backend_->ordered = backend_->ordered && backend_->rearms >= backend_->starts;
    if (!backend_->events.empty()) {
      for (const auto event : backend_->events)
        backend_->emit(event);
    } else if (backend_->spurious) {
      backend_->emit('s');
    } else {
      backend_->emit(backend_->wrong ? 'w' : 'e');
    }
    if (backend_->hangup_after_start) {
      backend_->close_writer();
    }
  }
  expected<void, Error> compute(ExecutionContext& context) override {
    backend_->compute_thread = std::this_thread::get_id();
    backend_->ordered = backend_->ordered && backend_->acknowledgments == backend_->obtained &&
                        backend_->rearms > backend_->starts;
    ++backend_->application_cqe_polls;
    {
      const std::lock_guard lock{backend_->mutex};
      ++backend_->computes;
      backend_->changed.notify_all();
    }
    const auto restart = backend_->restart;
    if (restart && backend_->computes == 1U) {
      auto result = context.request_restart(LifecycleRestartOptions{.from_stage = *restart});
      if (!result)
        return make_unexpected(std::move(result.error()));
    } else if (!backend_->idle && backend_->obtained >= backend_->complete_after_events) {
      context.request_completion();
    }
    return {};
  }

 private:
  LifecycleStatus arm(LifecycleContext& ctx) noexcept {
    const auto direct = ctx.binding_origin(ready_);
    const auto referenced = ctx.binding_origin(DoorbellSourceRef{ready_});
    if (!direct || !referenced || *direct != BindingOrigin::kOperator || *direct != *referenced)
      return LifecycleStatus::kFatalFailure;
    if (backend_->use_native)
      return binding_.bind(ctx, essential::borrow_rdma_completion(nullptr, nullptr));
    return RdmaBindingAccess::bind(binding_, ctx, backend_);
  }
  std::shared_ptr<FakeRdma> backend_;
  DoorbellSource ready_;
  RDMACompletionBinding binding_;
};

ExecutionPlan rdma_plan(const std::shared_ptr<FakeRdma>& backend, bool busy = false) {
  Graph graph{"rdma-source"};
  const auto consumer = graph.op<RdmaConsumer>("consumer", backend);
  graph.partition("worker").add(consumer);
  graph.lifecycle().allow_self_restart(consumer);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  CompileOptions options;
  options.lifecycle_transactions = LifecycleTransactionOptions{.max_pending_requests = 4U,
                                                               .max_pending_transactions = 4U,
                                                               .max_receipts = 8U,
                                                               .max_fenced_operators = 8U,
                                                               .max_candidate_generations = 8U,
                                                               .max_events = 64U,
                                                               .max_audit_records = 16U,
                                                               .max_quiesce_records = 16U,
                                                               .max_rollback_records = 32U};
  if (busy)
    options.deployment.bind_thread_placement("worker",
                                             ThreadPlacement{.wake_mode = WakeMode::kBusyPoll});
  return compile(graph, options);
}

// Application-owned finite CQE accounting, independent of completion-channel event counts.
// Every admitted operation produces exactly one CQE; two logical producer IDs share this CQ.
// The fixture controller submits their completions serially, without competing producer threads.
struct FiniteCompletionId {
  unsigned producer{};
  unsigned sequence{};
  bool operator==(const FiniteCompletionId&) const = default;
};

class FiniteCompletionLedger final {
 public:
  static constexpr unsigned kCapacity = 5U;
  struct Snapshot {
    unsigned admitted{}, pending{}, queued{}, processed{}, computes{}, empty_computes{};
    std::array<FiniteCompletionId, kCapacity> processed_ids{};
    bool closed{}, conserved{}, ordered{true};
  };
  bool admit(FiniteCompletionId id) {
    const std::lock_guard lock{mutex_};
    if (closed_ || admitted_ == kCapacity || find(id) != admitted_)
      return false;
    entries_[admitted_++] = Entry{id, State::kPending};
    return true;
  }
  void close_admission() {
    const std::lock_guard lock{mutex_};
    closed_ = true;
  }
  bool complete(FiniteCompletionId id) {
    const std::lock_guard lock{mutex_};
    const auto index = find(id);
    if (index == admitted_ || entries_[index].state != State::kPending)
      return false;
    entries_[index].state = State::kQueued;
    queued_indices_[queue_tail_++] = index;
    return true;
  }
  std::optional<FiniteCompletionId> poll() {
    const std::lock_guard lock{mutex_};
    if (queue_head_ == queue_tail_)
      return std::nullopt;
    auto& entry = entries_[queued_indices_[queue_head_++]];
    entry.state = State::kProcessed;
    processed_ids_[processed_++] = entry.id;
    return entry.id;
  }
  unsigned remaining() const {
    const std::lock_guard lock{mutex_};
    return admitted_ - processed_;
  }
  bool done() const {
    const std::lock_guard lock{mutex_};
    return closed_ && processed_ == admitted_;
  }
  void finished_compute(bool empty, bool ordered) {
    const std::lock_guard lock{mutex_};
    ++computes_;
    empty_computes_ += empty ? 1U : 0U;
    ordered_ = ordered_ && ordered;
    changed_.notify_all();
  }
  bool wait_compute(unsigned count, bool empty = false) {
    std::unique_lock lock{mutex_};
    return changed_.wait_for(
        lock, 5s, [&] { return (empty ? empty_computes_ : computes_) >= count; });
  }
  Snapshot snapshot() const {
    const std::lock_guard lock{mutex_};
    Snapshot result{.admitted = admitted_,
                    .processed = processed_,
                    .computes = computes_,
                    .empty_computes = empty_computes_,
                    .processed_ids = processed_ids_,
                    .closed = closed_,
                    .ordered = ordered_};
    unsigned processed_states{};
    for (unsigned i = 0; i < admitted_; ++i) {
      result.pending += entries_[i].state == State::kPending ? 1U : 0U;
      result.queued += entries_[i].state == State::kQueued ? 1U : 0U;
      processed_states += entries_[i].state == State::kProcessed ? 1U : 0U;
    }
    result.conserved = admitted_ <= kCapacity && processed_ == processed_states &&
                       result.queued == queue_tail_ - queue_head_ &&
                       admitted_ == result.pending + result.queued + processed_;
    return result;
  }

 private:
  enum class State { kPending, kQueued, kProcessed };
  struct Entry {
    FiniteCompletionId id{};
    State state{State::kPending};
  };
  unsigned find(FiniteCompletionId id) const {
    unsigned index{};
    while (index < admitted_ && entries_[index].id != id)
      ++index;
    return index;
  }
  mutable std::mutex mutex_;
  std::condition_variable changed_;
  std::array<Entry, kCapacity> entries_{};
  std::array<unsigned, kCapacity> queued_indices_{};
  std::array<FiniteCompletionId, kCapacity> processed_ids_{};
  unsigned admitted_{}, queue_head_{}, queue_tail_{}, processed_{};
  unsigned computes_{}, empty_computes_{};
  bool closed_{}, ordered_{true};
};

class FiniteRdmaConsumer final : public Operator<> {
 public:
  FiniteRdmaConsumer(std::shared_ptr<FakeRdma> backend,
                     std::shared_ptr<FiniteCompletionLedger> ledger, bool initially_spurious)
      : backend_(std::move(backend)),
        ledger_(std::move(ledger)),
        initially_spurious_(initially_spurious) {}
  void setup(OperatorSpec& spec) override {
    spec.doorbell_source(ready_, "ready").capacity(2);
    binding_.declare(spec, ready_);
    spec.lifecycle().stage(LifecycleStage::kArm, &FiniteRdmaConsumer::arm);
  }
  Contract contract() const override { return Contract{}.trigger(OnDoorbell{ready_}); }
  void start() override {
    ++backend_->starts;
    backend_->emit(initially_spurious_ ? 's' : 'e');
  }
  expected<void, Error> compute(ExecutionContext& context) override {
    backend_->compute_thread = std::this_thread::get_id();
    const bool ordered =
        backend_->acknowledgments == backend_->obtained && backend_->rearms > backend_->starts;
    // Admission is closed and never replenished: this bounds every producer's remaining CQEs.
    // Event acknowledgement_batch_size is deliberately two and does not bound CQE work.
    const auto remaining = ledger_->remaining();
    bool empty{};
    for (unsigned handled = 0; handled < remaining; ++handled) {
      if (!ledger_->poll()) {
        empty = true;
        break;
      }
    }
    const bool complete = ledger_->done();
    // Publish only after the application poll/processing is finished; no read-entry inference.
    ledger_->finished_compute(empty, ordered);
    if (complete)
      context.request_completion();
    return {};
  }

 private:
  LifecycleStatus arm(LifecycleContext& context) noexcept {
    return RdmaBindingAccess::bind(binding_, context, backend_);
  }
  std::shared_ptr<FakeRdma> backend_;
  std::shared_ptr<FiniteCompletionLedger> ledger_;
  bool initially_spurious_;
  DoorbellSource ready_;
  RDMACompletionBinding binding_{RDMACompletionOptions{.acknowledgement_batch_size = 2U}};
};

ExecutionPlan finite_rdma_plan(const std::shared_ptr<FakeRdma>& backend,
                               const std::shared_ptr<FiniteCompletionLedger>& ledger,
                               bool initially_spurious, bool busy) {
  Graph graph{"finite-rdma-cqes"};
  const auto consumer =
      graph.op<FiniteRdmaConsumer>("consumer", backend, ledger, initially_spurious);
  graph.partition("worker").add(consumer);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  CompileOptions options;
  if (busy)
    options.deployment.bind_thread_placement("worker",
                                             ThreadPlacement{.wake_mode = WakeMode::kBusyPoll});
  return compile(graph, options);
}

class ArmOnlyRdmaConsumer final : public Operator<> {
 public:
  ArmOnlyRdmaConsumer(std::shared_ptr<FakeRdma> backend, bool inactive, bool wrong_stage)
      : backend_(std::move(backend)), inactive_(inactive), wrong_stage_(wrong_stage) {}
  void setup(OperatorSpec& spec) override {
    spec.doorbell_source(ready_, "ready").capacity(2);
    binding_.declare(spec, ready_);
    spec.lifecycle().stage(wrong_stage_ ? LifecycleStage::kConfigure : LifecycleStage::kArm,
                           &ArmOnlyRdmaConsumer::arm);
  }
  Contract contract() const override {
    return inactive_ ? Contract{}.trigger(OnClock{1ms}) : Contract{}.trigger(OnDoorbell{ready_});
  }
  expected<void, Error> compute(ExecutionContext& context) override {
    unsigned count{};
    {
      const std::lock_guard lock{backend_->mutex};
      count = ++backend_->computes;
      backend_->changed.notify_all();
    }
    if (!backend_->restart || count == 2U)
      context.request_completion();
    return {};
  }

 private:
  LifecycleStatus arm(LifecycleContext& context) noexcept {
    ++backend_->arms;
    if (backend_->use_native)
      return binding_.bind(context, essential::borrow_rdma_completion(nullptr, nullptr));
    return RdmaBindingAccess::bind(binding_, context, backend_);
  }
  std::shared_ptr<FakeRdma> backend_;
  bool inactive_;
  bool wrong_stage_;
  DoorbellSource ready_;
  RDMACompletionBinding binding_{{.acknowledgement_batch_size = 2U}};
};

ExecutionPlan arm_only_rdma_plan(const std::shared_ptr<FakeRdma>& backend, bool inactive = false,
                                 bool wrong_stage = false) {
  Graph graph{"arm-only-rdma"};
  const auto consumer = graph.op<ArmOnlyRdmaConsumer>("consumer", backend, inactive, wrong_stage);
  graph.lifecycle().allow_external_restart(consumer);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  CompileOptions options;
  options.lifecycle_transactions = LifecycleTransactionOptions{.max_pending_requests = 4U,
                                                               .max_pending_transactions = 4U,
                                                               .max_receipts = 8U,
                                                               .max_fenced_operators = 8U,
                                                               .max_candidate_generations = 8U,
                                                               .max_events = 64U,
                                                               .max_audit_records = 16U,
                                                               .max_quiesce_records = 16U,
                                                               .max_rollback_records = 32U};
  return compile(graph, options);
}

void join_rdma(RunSession& session, RunTermination termination) {
  const bool finished = session.wait_for(5s);
  if (!finished)
    session.request_stop();
  session.wait();
  EXPECT_TRUE(finished);
  EXPECT_EQ(session.termination(), termination);
}

// REQ: OPERATOR-090
TEST(RdmaReadiness, InactiveBindingsSkipNativeBackendAccessAndStillValidateStage) {
  for (const bool native : {false, true}) {
    for (const bool wrong_stage : {false, true}) {
      SCOPED_TRACE(::testing::Message{} << native << ":" << wrong_stage);
      auto backend = std::make_shared<FakeRdma>();
      backend->use_native = native;
      const auto plan = arm_only_rdma_plan(backend, true, wrong_stage);
      ASSERT_TRUE(plan.ok()) << plan.json();
      auto session = run_async(plan);
      join_rdma(session,
                wrong_stage ? RunTermination::kFailed : RunTermination::kRequestedCompleted);
      EXPECT_EQ(backend->arms, 1U);
      EXPECT_EQ(backend->computes, wrong_stage ? 0U : 1U);
      EXPECT_EQ(backend->native_accesses, 0U);
      EXPECT_EQ(backend->gets, 0U);
      EXPECT_EQ(backend->rearms, 0U);
      EXPECT_EQ(backend->acknowledgments, 0U);
    }
  }
}

// REQ: OPERATOR-090
TEST(RdmaReadiness, ArmOnlyLifecyclePreparesBeforeFirstGetterWithoutUserStart) {
  auto backend = std::make_shared<FakeRdma>();
  backend->require_prepare = true;
  backend->emit();
  const auto plan = arm_only_rdma_plan(backend);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  join_rdma(session, RunTermination::kRequestedCompleted);
  EXPECT_EQ(backend->arms, 1U);
  EXPECT_EQ(backend->starts, 0U);
  EXPECT_EQ(backend->computes, 1U);
  EXPECT_EQ(backend->rearms, 2U);
  EXPECT_EQ(backend->acknowledgments, 1U);
  EXPECT_FALSE(backend->observed_before_prepare);
}

// REQ: OPERATOR-090
TEST(RdmaReadiness, ArmOnlyPreparationFailurePreventsGetterAndCompute) {
  auto backend = std::make_shared<FakeRdma>();
  backend->fail_prepare = true;
  backend->require_prepare = true;
  backend->emit();
  const auto plan = arm_only_rdma_plan(backend);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  join_rdma(session, RunTermination::kFailed);
  EXPECT_EQ(backend->arms, 1U);
  EXPECT_EQ(backend->starts, 0U);
  EXPECT_EQ(backend->computes, 0U);
  EXPECT_EQ(backend->rearms, 1U);
  EXPECT_EQ(backend->gets, 0U);
}

// REQ: OPERATOR-090
TEST(RdmaReadiness, ArmOnlyStartRestartRetainsAttachmentAndRepreparesWithoutUserStart) {
  auto backend = std::make_shared<FakeRdma>();
  backend->require_prepare = true;
  backend->restart = LifecycleStage::kStart;
  backend->emit();
  const auto plan = arm_only_rdma_plan(backend);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  ASSERT_TRUE(backend->wait_computes(1U));
  ASSERT_EQ(plan.readiness().size(), 1U);
  ASSERT_EQ(plan.operator_hosts().size(), 1U);
  EXPECT_EQ(plan.operator_hosts().front().vertex, plan.readiness().front().owner);
  auto owner = session.operator_ref(plan.operator_hosts().front().owner);
  ASSERT_TRUE(owner);
  const std::array targets{*owner};
  const std::array stages{LifecycleStage::kStart};
  auto control =
      session.lifecycle_control({.allowed_targets = targets, .allowed_from_stages = stages});
  ASSERT_TRUE(control);
  const auto initial_accesses = backend->native_accesses.load();
  auto receipt = control->request_restart(*owner, {.from_stage = LifecycleStage::kStart});
  ASSERT_TRUE(receipt);
  auto terminal = control->await(*receipt, 5s);
  ASSERT_TRUE(terminal);
  EXPECT_EQ(terminal->state, LifecycleTransactionState::kPublished);
  EXPECT_EQ(backend->arms, 1U);
  EXPECT_EQ(backend->native_accesses, initial_accesses);
  EXPECT_EQ(backend->rearms, 3U);
  backend->emit();
  join_rdma(session, RunTermination::kRequestedCompleted);
  EXPECT_EQ(backend->starts, 0U);
  EXPECT_EQ(backend->computes, 2U);
  EXPECT_EQ(backend->rearms, 4U);
  EXPECT_EQ(backend->acknowledgments, 2U);
  EXPECT_FALSE(backend->observed_before_prepare);
}

class RdmaFailureDiagnosticSink final : public detail::RuntimeStructuralDiagnosticSink {
 public:
  void publish(std::span<const Diagnostic>) override {}
  void publish_runtime_details(std::span<const detail::RuntimeDiagnosticDetail> details) override {
    for (const auto& value : details)
      if (value.operation == DiagnosticOperation::kLifecycle)
        source = value.source;
  }
  SourceId source{};
};

// REQ: OPERATOR-090
TEST(RdmaReadiness, NativeAdmissionAndPreparationFailuresKeepExactSourceAndCause) {
  for (const bool preparation : {false, true}) {
    auto backend = std::make_shared<FakeRdma>();
    backend->invalid_descriptor = !preparation;
    backend->fail_prepare = preparation;
    backend->prepare_failure_message = "fixture initial rearm rejected";
    auto plan = arm_only_rdma_plan(backend);
    ASSERT_TRUE(plan.ok()) << plan.json();
    ASSERT_EQ(plan.readiness().size(), 1U);
    const auto source = plan.readiness().front();
    auto sink = std::make_shared<RdmaFailureDiagnosticSink>();
    plan = detail::RuntimeTestPlanAccess::with_diagnostic_sink(plan, sink);
    auto session = run_async(plan);
    join_rdma(session, RunTermination::kFailed);
    EXPECT_EQ(backend->gets, 0U);
    EXPECT_EQ(backend->computes, 0U);
    EXPECT_EQ(sink->source, source.source_id);
    ASSERT_EQ(session.diagnostics().size(), 1U);
    const auto& diagnostic = session.diagnostics().front();
    EXPECT_EQ(diagnostic.source.vertex, source.owner);
    EXPECT_EQ(diagnostic.service, source.name);
    if (!diagnostic.detail.has_value()) {
      FAIL() << "Missing RDMA admission or preparation failure detail";
    }
    EXPECT_EQ(diagnostic.detail->operator_path, "consumer");
    EXPECT_EQ(diagnostic.detail->operation, DiagnosticOperation::kLifecycle);
    EXPECT_EQ(diagnostic.detail->phase, LifecycleTransitionPhase::kStartupForward);
    EXPECT_EQ(diagnostic.detail->stage,
              preparation ? LifecycleStage::kStart : LifecycleStage::kArm);
    if (preparation) {
      EXPECT_EQ(diagnostic.detail->error.code, ErrorCode::kProtocolError);
      EXPECT_EQ(diagnostic.detail->error.message, "fixture initial rearm rejected");
    } else {
      EXPECT_EQ(diagnostic.detail->error.code, ErrorCode::kInvalidArgument);
      EXPECT_NE(diagnostic.detail->error.message.find("F_GETFL"), std::string::npos);
      EXPECT_NE(diagnostic.detail->error.message.find("errno=" + std::to_string(EBADF)),
                std::string::npos);
      EXPECT_EQ(diagnostic.detail->error.message.find("RDMA_NONBLOCK_REQUIRED"), std::string::npos);
    }
    EXPECT_TRUE(diagnostic.detail->causes.empty());
  }
}

// REQ: OPERATOR-090
TEST(RdmaReadiness, ActiveOperatorSupplyWithoutArmRejectsBeforeNativeAccess) {
  auto backend = std::make_shared<FakeRdma>();
  const auto plan = arm_only_rdma_plan(backend, false, true);
  EXPECT_FALSE(plan.ok());
  EXPECT_TRUE(std::ranges::any_of(plan.diagnostics(), [](const auto& diagnostic) {
    return diagnostic.token == "TEMPORAL_CONTRACT_SETUP_FAILED" && diagnostic.detail &&
           diagnostic.detail->operator_path == "consumer" &&
           diagnostic.detail->operation == DiagnosticOperation::kSetup &&
           diagnostic.detail->error.message.find("BINDING_OPERATOR_PROVIDER_REQUIRED") !=
               std::string::npos;
  }));
  EXPECT_EQ(backend->arms, 0U);
  EXPECT_EQ(backend->native_accesses, 0U);
}

// REQ: OPERATOR-084
TEST(RdmaReadiness, QuietObservationUsesTheAdmittedNonblockingGetter) {
  FakeRdma backend;
  std::uint64_t progress = 42U;
  const auto observed =
      essential::detail::observe_rdma_completions(backend, backend.descriptor(), 8U, progress);
  ASSERT_TRUE(observed);
  EXPECT_EQ(*observed, 0U);
  EXPECT_EQ(progress, 42U);
  EXPECT_EQ(backend.gets, 1U);
  EXPECT_EQ(backend.obtained, 0U);
  EXPECT_EQ(backend.acknowledgments, 0U);
  EXPECT_EQ(backend.rearms, 0U);
}

// REQ: OPERATOR-084
TEST(RdmaReadiness, EmptyHangupAndInvalidDescriptorRemainFatal) {
  for (const bool invalid : {false, true}) {
    FakeRdma backend;
    const int descriptor = backend.descriptor();
    if (invalid) {
      backend.close_reader();
    } else {
      backend.close_writer();
    }
    std::uint64_t progress{};
    const auto observed =
        essential::detail::observe_rdma_completions(backend, descriptor, 8U, progress);
    ASSERT_FALSE(observed);
    EXPECT_EQ(observed.error().code, ErrorCode::kFailure);
    EXPECT_EQ(progress, 0U);
    EXPECT_EQ(backend.obtained, 0U);
    EXPECT_EQ(backend.acknowledgments, 0U);
  }
}

// REQ: OPERATOR-084
TEST(RdmaReadiness, ObtainedEventFollowedByHangupIsAcknowledgedWithoutAComputeWitness) {
  for (const bool busy : {false, true}) {
    const auto backend = std::make_shared<FakeRdma>();
    backend->hangup_after_start = true;
    const auto plan = rdma_plan(backend, busy);
    ASSERT_TRUE(plan.ok()) << plan.json();
    auto session = run_async(plan);
    const bool terminal = session.wait_for(5s);
    if (!terminal) {
      session.request_stop();
    }
    session.wait();
    EXPECT_TRUE(terminal);
    EXPECT_EQ(session.termination(), RunTermination::kFailed);
    EXPECT_EQ(backend->obtained, 1U);
    EXPECT_EQ(backend->acknowledgments, 1U);
    EXPECT_EQ(backend->computes, 0U);
    EXPECT_EQ(backend->application_cqe_polls, 0U);
  }
}

// REQ: OPERATOR-084
TEST(RdmaReadiness, CompletionTokenBoundaryAcknowledgesDebtWithoutWrapping) {
  for (const unsigned batch : {1U, 2U}) {
    FakeRdma backend;
    std::uint64_t progress = std::numeric_limits<std::uint64_t>::max() - 1U;
    backend.emit();
    if (batch == 2U)
      backend.emit();
    const auto observed =
        essential::detail::observe_rdma_completions(backend, backend.descriptor(), batch, progress);
    if (batch == 1U) {
      ASSERT_TRUE(observed);
      EXPECT_EQ(*observed, std::numeric_limits<std::uint64_t>::max());
      backend.emit();
      const auto exhausted = essential::detail::observe_rdma_completions(
          backend, backend.descriptor(), batch, progress);
      ASSERT_FALSE(exhausted);
      EXPECT_EQ(exhausted.error().code, ErrorCode::kResourceExhausted);
    } else {
      ASSERT_FALSE(observed);
      EXPECT_EQ(observed.error().code, ErrorCode::kResourceExhausted);
    }
    EXPECT_EQ(progress, std::numeric_limits<std::uint64_t>::max());
    EXPECT_EQ(backend.obtained, 2U);
    EXPECT_EQ(backend.acknowledgments, 2U);
    EXPECT_EQ(backend.rearms, 2U);
    EXPECT_EQ(backend.application_cqe_polls, 0U);
  }
}

// REQ: OPERATOR-084
TEST(RdmaReadiness, AcknowledgesAndRearmsBeforeOwnerThreadCompute) {
  for (const bool busy : {false, true}) {
    auto backend = std::make_shared<FakeRdma>();
    auto plan = rdma_plan(backend, busy);
    ASSERT_TRUE(plan.ok()) << plan.json();
    auto session = run_async(plan);
    ASSERT_TRUE(session.wait_for(5s));
    session.wait();
    EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
    EXPECT_TRUE(backend->ordered);
    EXPECT_EQ(backend->observed_thread, backend->compute_thread);
    EXPECT_EQ(backend->obtained, 1U);
    EXPECT_EQ(backend->acknowledgments, 1U);
    EXPECT_EQ(backend->application_cqe_polls, 1U);
  }
}

// REQ: OPERATOR-084
TEST(RdmaReadiness, FiniteBatchesBalanceEveryEventBeforeComputeAcrossObservations) {
  for (const bool busy : {false, true}) {
    auto backend = std::make_shared<FakeRdma>();
    backend->events = "eeeee";
    backend->complete_after_events = 5;
    auto plan = rdma_plan(backend, busy);
    ASSERT_TRUE(plan.ok()) << plan.json();
    auto session = run_async(plan);
    ASSERT_TRUE(session.wait_for(5s));
    session.wait();
    EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
    EXPECT_TRUE(backend->ordered);
    EXPECT_EQ(backend->obtained, 5U);
    EXPECT_EQ(backend->acknowledgments, 5U);
    EXPECT_EQ(backend->rearms, 6U);  // Initial arm, then rearm each obtained event.
    EXPECT_EQ(backend->ack_calls, 3U);
    EXPECT_EQ(backend->ack_batches[0], 2U);
    EXPECT_EQ(backend->ack_batches[1], 2U);
    EXPECT_EQ(backend->ack_batches[2], 1U);
    EXPECT_GT(backend->application_cqe_polls, 0U);
    EXPECT_EQ(backend->observed_thread, backend->compute_thread);
  }
}

// REQ: OPERATOR-084
TEST(RdmaReadiness, FiniteProducerLedgerDrainsMultipleCqesFromOneEvent) {
  constexpr std::array<FiniteCompletionId, 5> ids{{{0, 0}, {1, 0}, {0, 1}, {1, 1}, {0, 2}}};
  for (const bool busy : {false, true}) {
    auto ledger = std::make_shared<FiniteCompletionLedger>();
    ASSERT_TRUE(ledger->admit(ids[0]));
    EXPECT_FALSE(ledger->admit(ids[0]));
    for (unsigned i = 1; i < ids.size(); ++i)
      ASSERT_TRUE(ledger->admit(ids[i]));
    EXPECT_FALSE(ledger->admit({1, 2}));
    ledger->close_admission();
    for (const auto id : ids)
      ASSERT_TRUE(ledger->complete(id));
    EXPECT_FALSE(ledger->complete(ids[0]));
    EXPECT_FALSE(ledger->complete({9, 9}));
    const auto queued = ledger->snapshot();
    ASSERT_TRUE(queued.conserved);
    ASSERT_EQ(queued.queued, ids.size());
    auto backend = std::make_shared<FakeRdma>();
    const auto plan = finite_rdma_plan(backend, ledger, false, busy);
    ASSERT_TRUE(plan.ok()) << plan.json();
    auto session = run_async(plan);
    const bool computed = ledger->wait_compute(1U);
    const auto after_compute = ledger->snapshot();
    // A partial drain cannot hide behind waiting for a second event that is never produced.
    if (!computed || after_compute.processed != ids.size())
      session.request_stop();
    const bool terminal = session.wait_for(5s);
    if (!terminal)
      session.request_stop();
    session.wait();
    const auto final = ledger->snapshot();
    EXPECT_TRUE(computed);
    EXPECT_TRUE(terminal);
    EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
    EXPECT_TRUE(final.closed && final.conserved && final.ordered);
    EXPECT_TRUE(session.diagnostics().empty())
        << format_diagnostics(session.diagnostics(), plan.graph());
    EXPECT_EQ(final.admitted, ids.size());
    EXPECT_EQ(final.pending, 0U);
    EXPECT_EQ(final.queued, 0U);
    EXPECT_EQ(final.processed, ids.size());
    EXPECT_EQ(final.processed_ids, ids);
    EXPECT_EQ(final.computes, 1U);
    EXPECT_EQ(final.empty_computes, 0U);
    EXPECT_EQ(backend->obtained, 1U);
    EXPECT_EQ(backend->acknowledgments, 1U);
    EXPECT_EQ(backend->rearms, 2U);
    EXPECT_EQ(backend->observed_thread, backend->compute_thread);
    EXPECT_FALSE(ledger->complete(ids[0]));
    EXPECT_FALSE(ledger->admit({1, 2}));
    EXPECT_TRUE(ledger->snapshot().conserved);
  }
}

// REQ: OPERATOR-084
TEST(RdmaReadiness, EmptyEventPreservesPendingLedgerUntilLateCompletions) {
  constexpr std::array<FiniteCompletionId, 2> ids{{{0, 0}, {1, 0}}};
  for (const bool busy : {false, true}) {
    auto ledger = std::make_shared<FiniteCompletionLedger>();
    for (const auto id : ids)
      ASSERT_TRUE(ledger->admit(id));
    ledger->close_admission();
    EXPECT_FALSE(ledger->admit({0, 1}));  // Replenishment rejects even below physical capacity.
    auto backend = std::make_shared<FakeRdma>();
    const auto plan = finite_rdma_plan(backend, ledger, true, busy);
    ASSERT_TRUE(plan.ok()) << plan.json();
    auto session = run_async(plan);
    const bool spurious_read_finished = backend->wait_spurious_read();
    const auto after_spurious = ledger->snapshot();
    backend->emit('e');
    const bool empty_poll_finished = ledger->wait_compute(1U, true);
    const auto after_empty = ledger->snapshot();
    const bool still_running = session.termination() == RunTermination::kRunning;
    bool completed_all = true;
    for (const auto id : ids)
      completed_all = ledger->complete(id) && completed_all;
    backend->emit('e');
    const bool terminal = session.wait_for(5s);
    if (!terminal)
      session.request_stop();
    session.wait();
    const auto final = ledger->snapshot();
    EXPECT_TRUE(spurious_read_finished);
    EXPECT_EQ(after_spurious.computes, 0U);
    EXPECT_TRUE(empty_poll_finished);
    EXPECT_TRUE(still_running);
    EXPECT_TRUE(after_empty.conserved);
    EXPECT_EQ(after_empty.pending, ids.size());
    EXPECT_EQ(after_empty.queued, 0U);
    EXPECT_EQ(after_empty.processed, 0U);
    EXPECT_TRUE(completed_all);
    EXPECT_TRUE(terminal);
    EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
    EXPECT_TRUE(final.closed && final.conserved && final.ordered);
    EXPECT_TRUE(session.diagnostics().empty())
        << format_diagnostics(session.diagnostics(), plan.graph());
    EXPECT_EQ(final.pending, 0U);
    EXPECT_EQ(final.queued, 0U);
    EXPECT_EQ(final.processed, ids.size());
    EXPECT_EQ(final.processed_ids[0], ids[0]);
    EXPECT_EQ(final.processed_ids[1], ids[1]);
    EXPECT_EQ(final.computes, 2U);
    EXPECT_EQ(final.empty_computes, 1U);
    EXPECT_EQ(backend->obtained, 2U);
    EXPECT_EQ(backend->acknowledgments, 2U);
    EXPECT_EQ(backend->rearms, 3U);
    EXPECT_EQ(backend->observed_thread, backend->compute_thread);
  }
}

// REQ: OPERATOR-084
TEST(RdmaReadiness, RetrievalOrWrongCqFailureFlushesEarlierDebtWithoutPublishingProgress) {
  constexpr std::array failures{'x', 'w'};
  for (const char failure : failures) {
    auto backend = std::make_shared<FakeRdma>();
    backend->events = std::string("e") + failure;
    auto plan = rdma_plan(backend);
    ASSERT_TRUE(plan.ok()) << plan.json();
    auto session = run_async(plan);
    ASSERT_TRUE(session.wait_for(5s));
    session.wait();
    EXPECT_EQ(session.termination(), RunTermination::kFailed);
    EXPECT_EQ(backend->obtained, failure == 'x' ? 1U : 2U);
    EXPECT_EQ(backend->acknowledgments, backend->obtained);
    EXPECT_EQ(backend->wrong_acknowledgments, failure == 'x' ? 0U : 1U);
    EXPECT_EQ(backend->application_cqe_polls, 0U);
    EXPECT_EQ(backend->rearms, 2U);
  }
}

// REQ: OPERATOR-090
// REQ: OPERATOR-083
TEST(RdmaReadiness, FailedInitialPreparationReleasesChannelLeaseForFreshRun) {
  auto backend = std::make_shared<FakeRdma>();
  backend->fail_prepare = true;
  auto plan = rdma_plan(backend);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto failed = run_async(plan);
  ASSERT_TRUE(failed.wait_for(5s));
  failed.wait();
  EXPECT_EQ(failed.termination(), RunTermination::kFailed);
  EXPECT_EQ(backend->starts, 0U);
  EXPECT_EQ(backend->acknowledgments, 0U);
  backend->fail_prepare = false;
  auto next = run_async(plan);
  ASSERT_TRUE(next.wait_for(5s));
  next.wait();
  EXPECT_EQ(next.termination(), RunTermination::kRequestedCompleted);
  EXPECT_EQ(backend->starts, 1U);
  EXPECT_EQ(backend->acknowledgments, 1U);
}

// REQ: OPERATOR-084
TEST(RdmaReadiness, WrongCqIsAcknowledgedBeforeFailureWithoutCompute) {
  auto backend = std::make_shared<FakeRdma>();
  backend->wrong = true;
  auto plan = rdma_plan(backend);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  ASSERT_TRUE(session.wait_for(5s));
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  EXPECT_EQ(backend->wrong_acknowledgments, 1U);
  EXPECT_EQ(backend->acknowledgments, backend->obtained);
  EXPECT_EQ(backend->application_cqe_polls, 0U);
}

// REQ: OPERATOR-084
TEST(RdmaReadiness, RearmFailureBalancesObtainedEventWithoutCompute) {
  auto backend = std::make_shared<FakeRdma>();
  backend->fail_rearm_after_start = true;
  auto plan = rdma_plan(backend);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  ASSERT_TRUE(session.wait_for(5s));
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  EXPECT_EQ(backend->acknowledgments, 1U);
  EXPECT_EQ(backend->application_cqe_polls, 0U);
}

// REQ: OPERATOR-084
TEST(RdmaReadiness, SpuriousReadinessDoesNotFabricateProgressAndStopWakesIdleOwner) {
  auto backend = std::make_shared<FakeRdma>();
  backend->spurious = true;
  auto plan = rdma_plan(backend);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  ASSERT_TRUE(backend->wait_get());
  session.request_stop();
  ASSERT_TRUE(session.wait_for(5s));
  session.wait();
  EXPECT_NE(session.termination(), RunTermination::kFailed);
  EXPECT_EQ(backend->obtained, 0U);
  EXPECT_EQ(backend->application_cqe_polls, 0U);
}

// REQ: OPERATOR-084
TEST(RdmaReadiness, CancellationBetweenReadinessCheckAndNonblockingRetrieval) {
  auto backend = std::make_shared<FakeRdma>();
  backend->spurious = true;
  backend->hold_get = true;
  auto plan = rdma_plan(backend);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  EXPECT_TRUE(backend->wait_get());
  session.request_stop();
  {
    const std::lock_guard lock{backend->mutex};
    backend->release_get = true;
    backend->changed.notify_all();
  }
  ASSERT_TRUE(session.wait_for(5s));
  session.wait();
  EXPECT_EQ(backend->obtained, 0U);
  EXPECT_EQ(backend->application_cqe_polls, 0U);
  EXPECT_NE(session.termination(), RunTermination::kFailed);
}

// REQ: OPERATOR-090
TEST(RdmaReadiness, BlockingBorrowedChannelIsRejectedWithoutChangingStatusFlags) {
  auto backend = std::make_shared<FakeRdma>();
  const int fd = backend->descriptor();
  const int flags = ::fcntl(fd, F_GETFL) & ~O_NONBLOCK;
  ASSERT_EQ(::fcntl(fd, F_SETFL, flags), 0);
  auto plan = rdma_plan(backend);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  ASSERT_TRUE(session.wait_for(5s));
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  EXPECT_EQ(::fcntl(fd, F_GETFL), flags);
  EXPECT_EQ(backend->gets, 0U);
  EXPECT_EQ(backend->rearms, 0U);
  EXPECT_EQ(backend->starts, 0U);
}

// REQ: OPERATOR-090
TEST(RdmaReadiness, ExclusiveChannelLeaseRejectsConcurrentRunAndAllowsLaterReuse) {
  auto backend = std::make_shared<FakeRdma>();
  backend->idle = true;
  auto plan = rdma_plan(backend);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto first = run_async(plan);
  ASSERT_TRUE(backend->wait_computes(1U));
  auto second = run_async(plan);
  ASSERT_TRUE(second.wait_for(5s));
  second.wait();
  EXPECT_EQ(second.termination(), RunTermination::kFailed);
  EXPECT_EQ(backend->starts, 1U);
  first.request_stop();
  ASSERT_TRUE(first.wait_for(5s));
  first.wait();
  auto third = run_async(plan);
  ASSERT_TRUE(backend->wait_computes(2U));
  third.request_stop();
  ASSERT_TRUE(third.wait_for(5s));
  third.wait();
  EXPECT_EQ(backend->starts, 2U);
}

// REQ: OPERATOR-090
TEST(RdmaReadiness, AcknowledgmentBatchMustBePositive) {
  const RDMACompletionOptions omitted;
  EXPECT_THROW((RDMACompletionBinding{omitted}), RuntimeError);
  EXPECT_THROW((RDMACompletionBinding{RDMACompletionOptions{.acknowledgement_batch_size = 0U}}),
               RuntimeError);
}

// REQ: OPERATOR-090
TEST(RdmaReadiness, PublicNativeBackendReportsTypedUnavailableOrInvalidPair) {
  auto backend = std::make_shared<FakeRdma>();
  backend->use_native = true;
  auto plan = rdma_plan(backend);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  ASSERT_TRUE(session.wait_for(5s));
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  const auto summary = format_diagnostics(session.diagnostics(), plan.graph());
#if HOLOSCAN_TEST_RDMA_WITH_IBVERBS
  EXPECT_NE(summary.find("kInvalidArgument"), std::string::npos);
#else
  EXPECT_NE(summary.find("kNotSupported"), std::string::npos);
#endif
  EXPECT_EQ(backend->starts, 0U);
}

// REQ: OPERATOR-090
TEST(RdmaReadiness, AcknowledgmentBoundIsFrozenBeforeRunReconstruction) {
  auto backend = std::make_shared<FakeRdma>();
  auto plan = rdma_plan(backend);
  ASSERT_TRUE(plan.ok()) << plan.json();
  EXPECT_NE(plan.json().find("\"rdma_acknowledgement_batch_size\":2"), std::string::npos);
  backend->batch = 3U;
  auto session = run_async(plan);
  ASSERT_TRUE(session.wait_for(5s));
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  EXPECT_EQ(backend->starts, 0U);
}

// REQ: OPERATOR-090
TEST(RdmaReadiness, StartAndArmRestartRetainExclusiveIdentityAndPrepareBeforeProducerStart) {
  for (const auto stage : {LifecycleStage::kStart, LifecycleStage::kArm}) {
    auto backend = std::make_shared<FakeRdma>();
    backend->restart = stage;
    auto plan = rdma_plan(backend);
    ASSERT_TRUE(plan.ok()) << plan.json();
    auto session = run_async(plan);
    ASSERT_TRUE(session.wait_for(5s));
    session.wait();
    EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
    EXPECT_EQ(backend->starts, 2U);
    EXPECT_EQ(backend->computes, 2U);
    EXPECT_EQ(backend->obtained, 2U);
    EXPECT_EQ(backend->acknowledgments, 2U);
    EXPECT_EQ(backend->rearms, 4U);
    EXPECT_TRUE(backend->ordered);
  }
}
// REQ: OPERATOR-090
// REQ: OPERATOR-084
struct RestartProgress {
  std::shared_ptr<FakeRdma> backend{std::make_shared<FakeRdma>()};
  LifecycleStage stage{LifecycleStage::kStart};
  unsigned initial_events{2U};
  bool fail_forward{true};
  unsigned computes{}, restored{}, arms{};
};

class RestartProgressConsumer final : public Operator<> {
 public:
  explicit RestartProgressConsumer(std::shared_ptr<RestartProgress> state)
      : state_(std::move(state)) {}
  void setup(OperatorSpec& spec) override {
    spec.doorbell_source(ready_, "ready").capacity(2);
    binding_.declare(spec, ready_);
    spec.lifecycle()
        .stage(LifecycleStage::kArm, &RestartProgressConsumer::arm)
        .stage(LifecycleStage::kStart, &RestartProgressConsumer::begin);
  }
  Contract contract() const override { return Contract{}.trigger(OnDoorbell{ready_}); }
  expected<void, Error> compute(ExecutionContext& context) override {
    if (++state_->computes == 1U) {
      auto requested = context.request_restart({.from_stage = state_->stage});
      if (!requested)
        return make_unexpected(requested.error());
    } else {
      context.request_completion();
    }
    return {};
  }

 private:
  LifecycleStatus arm(LifecycleContext& context) noexcept {
    ++state_->arms;
    return RdmaBindingAccess::bind(binding_, context, state_->backend);
  }
  LifecycleStatus begin(LifecycleContext& context) noexcept {
    const auto phase = context.transition_phase();
    if (phase == LifecycleTransitionPhase::kRestartForward && state_->fail_forward)
      return LifecycleStatus::kFatalFailure;
    if (phase == LifecycleTransitionPhase::kRestoreOld)
      ++state_->restored;
    const auto count =
        phase == LifecycleTransitionPhase::kStartupForward ? state_->initial_events : 1U;
    for (unsigned event = 0; event < count; ++event)
      state_->backend->emit();
    return LifecycleStatus::kOk;
  }
  std::shared_ptr<RestartProgress> state_;
  DoorbellSource ready_;
  RDMACompletionBinding binding_{{.acknowledgement_batch_size = 2U}};
};

// REQ: OPERATOR-090
// REQ: OPERATOR-084
TEST(RdmaReadiness, RestartPublicationAndRestorationKeepProgressForRetainedAndReplacedAttachments) {
  for (const auto stage : {LifecycleStage::kStart, LifecycleStage::kArm}) {
    for (const bool fail_forward : {false, true}) {
      for (const unsigned initial_events : {1U, 2U}) {
        SCOPED_TRACE(::testing::Message{} << "stage=" << static_cast<unsigned>(stage) << " fail="
                                          << fail_forward << " initial=" << initial_events);
        auto state = std::make_shared<RestartProgress>();
        state->stage = stage;
        state->fail_forward = fail_forward;
        state->initial_events = initial_events;
        Graph graph{"rdma-restart-progress"};
        auto consumer = graph.op<RestartProgressConsumer>("consumer", state);
        graph.partition("worker").add(consumer);
        graph.lifecycle().allow_self_restart(consumer);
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
        const auto plan = compile(graph, options);
        ASSERT_TRUE(plan.ok()) << plan.json();
        auto session = run_async(plan);
        const bool finished = session.wait_for(2s);
        if (!finished)
          session.request_stop();
        session.wait();
        EXPECT_TRUE(finished);
        EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted)
            << format_diagnostics(session.diagnostics(), plan.graph());
        EXPECT_EQ(state->computes, 2U);
        EXPECT_EQ(state->restored, fail_forward ? 1U : 0U);
        EXPECT_EQ(state->backend->obtained, initial_events + 1U);
        EXPECT_EQ(state->backend->acknowledgments, initial_events + 1U);
        EXPECT_EQ(state->arms, stage == LifecycleStage::kStart ? 1U : (fail_forward ? 3U : 2U));
      }
    }
  }
}
// REQ: OPERATOR-090
// REQ: OPERATOR-084
// A cold lifecycle harness permits exact zero-event observations with no timed negative assertion.
// The full RunSession matrix above separately exercises publication/rollback and compute dispatch.
TEST(RdmaReadiness, EmptyObservationsAndFailedPreparationPreserveSourceProgressAcrossReplacement) {
  struct AttachmentOwner {
    std::shared_ptr<detail::RunReadinessIdentity> identity{
        std::make_shared<detail::RunReadinessIdentity>()};
    std::shared_ptr<detail::RunReadinessAttachment> attachment;
    const void* declaration{};
  };
  for (const bool replace : {false, true}) {
    for (const unsigned initial : {1U, 2U}) {
      AttachmentOwner owner;
      detail::LifecycleContextState state;
      state.service_state = &owner;
      state.preflight_readiness =
          [](void* opaque,
             const void* declaration,
             ReadinessBindingFamily family) noexcept -> expected<bool, Error> {
        const auto& owner = *static_cast<AttachmentOwner*>(opaque);
        if (declaration != owner.declaration || family != ReadinessBindingFamily::kRDMA)
          return make_unexpected(Error{ErrorCode::kLifecycleInvalidCallingContext});
        return true;
      };
      state.readiness_identity = [](void* opaque, const void*, ReadinessBindingFamily) noexcept
          -> expected<std::shared_ptr<detail::RunReadinessIdentity>, Error> {
        return static_cast<AttachmentOwner*>(opaque)->identity;
      };
      state.bind_readiness = [](void* opaque,
                                const void*,
                                ReadinessBindingFamily,
                                expected<std::shared_ptr<detail::RunReadinessAttachment>, Error>
                                    value) noexcept -> expected<void, Error> {
        if (!value)
          return make_unexpected(value.error());
        static_cast<AttachmentOwner*>(opaque)->attachment = std::move(*value);
        return {};
      };
      auto context = detail::LifecycleContextRuntimeAccess::make(state);
      OperatorSpec spec;
      DoorbellSource ready;
      RDMACompletionBinding binding{{.acknowledgement_batch_size = 2U}};
      spec.doorbell_source(ready, "ready").capacity(2);
      binding.declare(spec, ready);
      owner.declaration = &ready;
      auto backend = std::make_shared<FakeRdma>();
      ASSERT_EQ(RdmaBindingAccess::bind(binding, context, backend), LifecycleStatus::kOk);
      ASSERT_TRUE(owner.attachment->prepare_start());
      ASSERT_EQ(owner.attachment->observe_progress().value(), 0U);
      for (unsigned index = 0; index < initial; ++index)
        backend->emit();
      ASSERT_EQ(owner.attachment->observe_progress().value(), initial);
      ASSERT_EQ(owner.attachment->observe_progress().value(), 0U);
      backend->fail_prepare = true;
      EXPECT_FALSE(owner.attachment->prepare_start());
      backend->fail_prepare = false;
      auto old_backend = backend;
      if (replace) {
        backend = std::make_shared<FakeRdma>();
        ASSERT_EQ(RdmaBindingAccess::bind(binding, context, backend), LifecycleStatus::kOk);
      }
      ASSERT_TRUE(owner.attachment->prepare_start());
      EXPECT_EQ(owner.attachment->observe_progress().value(), 0U);
      backend->emit('s');
      EXPECT_EQ(owner.attachment->observe_progress().value(), 0U);
      EXPECT_EQ(old_backend->acknowledgments, initial);
      backend->emit();
      EXPECT_EQ(owner.attachment->observe_progress().value(), initial + 1U);
      EXPECT_EQ(owner.attachment->observe_progress().value(), 0U);
      EXPECT_EQ(backend->acknowledgments, replace ? 1U : initial + 1U);
    }
  }
}
struct PendingRdmaState {
  std::array<std::shared_ptr<FakeRdma>, 2U> backends{std::make_shared<FakeRdma>(),
                                                     std::make_shared<FakeRdma>()};
  std::array<unsigned, 5U> pending_before_close{};
  bool global_bound{};
};

std::array<unsigned, 5U> rdma_observation_counts(const FakeRdma& backend) {
  return {backend.gets,
          backend.obtained.load(),
          backend.acknowledgments.load(),
          backend.rearms.load(),
          backend.ack_calls};
}

class PendingRdmaConsumer final : public Operator<> {
 public:
  PendingRdmaConsumer(std::shared_ptr<PendingRdmaState> state, std::size_t index)
      : state_(std::move(state)), index_(index) {}
  void setup(OperatorSpec& spec) override {
    spec.doorbell_source(ready_, "ready").capacity(1U);
    binding_.declare(spec, ready_);
    spec.lifecycle().stage(LifecycleStage::kArm, &PendingRdmaConsumer::arm);
  }
  Contract contract() const override { return Contract{}.trigger(OnDoorbell{ready_}); }
  void start() override { state_->backends[index_]->emit(); }
  expected<void, Error> compute(ExecutionContext&) override {
    ++state_->backends[index_]->computes;
    if (index_ != 0U)
      return make_unexpected(Error{ErrorCode::kFailure, "pending RDMA source entered compute"});
    const auto& pending = state_->backends[1U];
    state_->pending_before_close = rdma_observation_counts(*pending);
    // Leave a second real event unread beside HUP. Health must inspect only channel status.
    pending->emit();
    if (state_->global_bound)
      state_->backends[0U]->emit();
    pending->close_writer();
    return {};
  }

 private:
  LifecycleStatus arm(LifecycleContext& context) noexcept {
    return RdmaBindingAccess::bind(binding_, context, state_->backends[index_]);
  }
  std::shared_ptr<PendingRdmaState> state_;
  std::size_t index_;
  DoorbellSource ready_;
  RDMACompletionBinding binding_{{.acknowledgement_batch_size = 1U}};
};

// REQ: OPERATOR-090
// REQ: RUNTIME-106
TEST(RdmaReadiness, HeldCreditHealthDoesNotRetrieveAcknowledgeOrRearmEvents) {
  // Key setup: first and pending share one owner; first closes the admitted pending channel.
  for (const bool global_bound : {false, true}) {
    SCOPED_TRACE(global_bound);
    const auto state = std::make_shared<PendingRdmaState>();
    state->global_bound = global_bound;
    Graph graph{"pending-rdma-health"};
    graph.op<PendingRdmaConsumer>("first", state, 0U);
    graph.op<PendingRdmaConsumer>("pending", state, 1U);
    graph.partition("owner").include_all();
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    auto plan = compile(graph);
    ASSERT_TRUE(plan.ok()) << plan.json();
    const auto counters = std::make_shared<detail::RuntimePhaseCounters>();
    plan = detail::RuntimeTestPlanAccess::with_phase_counters(plan, counters);
    // Start publishes both events before dispatch. First compute closes the peer while its
    // already accepted witness remains pending on the same unblocked Runtime owner.
    auto session = run_async(plan);
    const bool finished = session.wait_for(5s);
    if (!finished)
      session.request_stop();
    session.wait();
    ASSERT_TRUE(finished);
    EXPECT_EQ(session.termination(), RunTermination::kFailed);
    const auto& pending = *state->backends[1U];
    EXPECT_EQ(state->backends[0U]->computes, 1U);
    EXPECT_EQ(pending.computes, 0U);
    // Key assertion: health is counted independently of destructive event retrieval or rearm.
    EXPECT_GT(counters->snapshot()[detail::RuntimePhaseCounters::index(
                  detail::RuntimePhaseCounter::kHeldCreditNativeHealthVisits)],
              0U);
    EXPECT_EQ(state->pending_before_close, (std::array{1U, 1U, 1U, 2U, 1U}));
    EXPECT_EQ(rdma_observation_counts(pending), state->pending_before_close);
    EXPECT_EQ(pending.application_cqe_polls.load(), 0U);
    char unread{};
    EXPECT_EQ(::read(pending.descriptor(), &unread, 1U), 1);
    EXPECT_EQ(unread, 'e');
    EXPECT_TRUE(std::ranges::any_of(session.diagnostics(), [](const auto& diagnostic) {
      return diagnostic.token == "RUNTIME_READINESS_BINDING_UNAVAILABLE" &&
             diagnostic.service == "readiness_poll" && diagnostic.detail &&
             diagnostic.detail->operator_path == "pending" &&
             diagnostic.detail->error.message.find("POLLHUP") != std::string::npos;
    }));
    if (pending.computes != 0U) {
      const auto skipped =
          global_bound ? detail::RuntimePhaseCounter::kReadinessPollSkippedByCoordinatorBound
                       : detail::RuntimePhaseCounter::kReadinessPollSkippedBySourceCredit;
      EXPECT_GT(counters->snapshot()[detail::RuntimePhaseCounters::index(skipped)], 0U);
    }
  }
}

class CapacityHeldRdmaSource final : public Operator<> {
 public:
  CapacityHeldRdmaSource(std::shared_ptr<test::continuation_readiness::State> state,
                         std::shared_ptr<FakeRdma> backend)
      : state_(std::move(state)), backend_(std::move(backend)) {}
  Output<std::uint32_t> output;
  void setup(OperatorSpec& spec) override {
    spec.doorbell_source(ready_, "ready").capacity(1U);
    binding_.declare(spec, ready_);
    spec.output(output, "output");
    spec.lifecycle().stage(LifecycleStage::kArm, &CapacityHeldRdmaSource::arm);
  }
  Contract contract() const override { return Contract{}.trigger(OnDoorbell{ready_}); }
  void start() override { backend_->emit(); }
  expected<void, Error> compute(ExecutionContext&) override {
    return output.emit(state_->source_computes.fetch_add(1U, std::memory_order_release) + 1U);
  }

 private:
  LifecycleStatus arm(LifecycleContext& context) noexcept {
    return RdmaBindingAccess::bind(binding_, context, backend_);
  }
  std::shared_ptr<test::continuation_readiness::State> state_;
  std::shared_ptr<FakeRdma> backend_;
  DoorbellSource ready_;
  RDMACompletionBinding binding_{{.acknowledgement_batch_size = 1U}};
};

// REQ: OPERATOR-090
// REQ: RUNTIME-106
// REQ: RUNTIME-114
// REQ: RUNTIME-116
TEST(RdmaReadiness, FatalHealthWhileContinuationWaitsForCapacity) {
  namespace mixed = test::continuation_readiness;
  const auto backend = std::make_shared<FakeRdma>();
  const auto state = std::make_shared<mixed::State>();
  std::array<unsigned, 5U> observed{};
  // Plain fake-provider counters are read only by this same-owner callback, then after join.
  state->observe_on_owner = [&] { observed = rdma_observation_counts(*backend); };
  Graph graph{"continuation-rdma-health"};
  const auto owner = graph.embed<mixed::Owner<CapacityHeldRdmaSource, std::shared_ptr<FakeRdma>>>(
      "pipeline", state, backend);
  const auto sink = graph.op<mixed::Sink>("sink", state);
  graph.add_flow(owner->output, sink->input, ConnectionOptions{.queue_depth = 1U});
  graph.partition("owner").add(owner);
  graph.partition("sink").add(sink);
  const auto clock = graph.add_clock<RealtimeClock>("clock");
  graph.set_default_clock(clock);
  graph.bind_clock(owner, owner->clock, clock);
  auto plan = compile(graph, mixed::options());
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto waits = std::make_shared<test::NativeWaitProbe>();
  plan = detail::RuntimeTestPlanAccess::with_external_wait_observer(plan, waits);
  ASSERT_TRUE(owner->source);
  const auto selector = select_source<DoorbellSource>(*owner->source, "ready");
  const auto source_id = detail::SourceSelectorAccess::resolve(plan, selector);
  ASSERT_TRUE(source_id);
  const auto identifies_source = [&](const auto& row) {
    return row.name == "ready" && row.kind == ReadinessSourceKind::kDoorbell &&
           row.binding.family == ReadinessBindingFamily::kRDMA && row.source_id == *source_id;
  };
  ASSERT_EQ(std::ranges::count_if(plan.readiness(), identifies_source), 1);
  const auto source = std::ranges::find_if(plan.readiness(), identifies_source);
  ASSERT_NE(source, plan.readiness().end());
  ASSERT_FALSE(source->owner_path.empty());
  const auto retained = detail::ExecutionPlanAccess::retain(plan);
  ASSERT_TRUE(retained);
  const auto& factories = retained->executable_factories.operators;
  const auto source_factory =
      std::ranges::find(factories, source->owner, &detail::ExecutableOperatorFactoryRecord::vertex);
  ASSERT_NE(source_factory, factories.end());
  const auto diagnostic_owner = std::ranges::find_if(
      plan.operator_parameters(),
      [&](const auto& row) { return row.owner.id == source_factory->operator_id; });
  ASSERT_NE(diagnostic_owner, plan.operator_parameters().end());
  ASSERT_FALSE(diagnostic_owner->operator_path.empty());
  auto session = run_async(plan);
  const mixed::Cleanup cleanup(session, *state);
  ASSERT_TRUE(mixed::await([&] { return state->parked(); }));
  const auto authorized = [](const auto& row) { return row.external_control_allowed; };
  ASSERT_EQ(std::ranges::count_if(plan.lifecycle_restart_targets(), authorized), 1);
  const auto restart_target = std::ranges::find_if(plan.lifecycle_restart_targets(), authorized);
  ASSERT_NE(restart_target, plan.lifecycle_restart_targets().end());
  EXPECT_EQ(restart_target->disposition, LifecycleRestartTargetDisposition::kAdmitted);
  const auto worker = std::ranges::find(
      plan.operator_parameters(), restart_target->target, &OperatorParameterPlanRecord::owner);
  ASSERT_NE(worker, plan.operator_parameters().end());
  ASSERT_EQ(plan.operator_continuations().size(), 1U);
  EXPECT_EQ(worker->owner, plan.operator_continuations().front().owner);
  EXPECT_FALSE(worker->operator_path.empty());
  const auto target = session.operator_ref(restart_target->target);
  ASSERT_TRUE(target);
  const std::array targets{*target};
  constexpr std::array stages{LifecycleStage::kStart};
  auto control =
      session.lifecycle_control({.allowed_targets = targets, .allowed_from_stages = stages});
  ASSERT_TRUE(control);
  const auto receipt = control->request_restart_with_admission(
      *target,
      {.restart = {.from_stage = LifecycleStage::kStart},
       .admission = LifecycleRestartAdmission::kDrainThenRestart,
       .drain_timeout = 30s});
  ASSERT_TRUE(receipt);
  const auto admission = control->inspect_restart(*receipt);
  ASSERT_TRUE(admission);
  ASSERT_EQ(admission->receipt_view.state, LifecycleTransactionState::kWaitingForDrain);
  ASSERT_TRUE(state->scan());
  const auto withheld_waits = [&] {
    return waits->count_if([](const auto& record) {
      return !record.returned && record.count == 2U && record.descriptors[1].fd < 0;
    });
  };
  const auto before = withheld_waits();
  backend->emit();
  ASSERT_TRUE(state->scan());
  ASSERT_TRUE(mixed::await([&] { return withheld_waits() > before; }));
  ASSERT_TRUE(state->scan());
  std::array<unsigned, 5U> accepted{};
  {
    const std::lock_guard lock(state->mutex);
    accepted = observed;
  }
  // Two actual events were retrieved, acknowledged and rearmed; only the first computed.
  // Empty admitted polls may call next_event before the second witness holds credit.
  ASSERT_GE(accepted[0], 2U);
  ASSERT_EQ((std::array{accepted[1], accepted[2], accepted[3], accepted[4]}),
            (std::array{2U, 2U, 3U, 2U}));
  ASSERT_EQ(state->source_computes.load(), 1U);
  ASSERT_EQ(state->inputs.load(), 1U);
  const auto turns = state->turns.load();
  backend->emit();
  backend->close_writer();
  static_cast<void>(state->wake());
  const auto failed = [&] {
    return std::ranges::any_of(session.diagnostics(), [&](const auto& diagnostic) {
      return diagnostic.token == "RUNTIME_READINESS_BINDING_UNAVAILABLE" &&
             diagnostic.service == "readiness_poll" && diagnostic.source.vertex == source->owner &&
             diagnostic.detail &&
             diagnostic.detail->operator_path == diagnostic_owner->operator_path &&
             diagnostic.detail->error.message.find("POLLHUP") != std::string::npos;
    });
  };
  ASSERT_TRUE(mixed::await(failed));
  EXPECT_FALSE(state->released.load());
  EXPECT_EQ(state->source_computes.load(), 1U);
  EXPECT_EQ(state->inputs.load(), 1U);
  EXPECT_EQ(state->turns.load(), turns);
  EXPECT_EQ(state->starts.load(), 1U);
  state->release();
  ASSERT_TRUE(session.wait_for(5s));
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  EXPECT_EQ(rdma_observation_counts(*backend), accepted);
  EXPECT_EQ(backend->application_cqe_polls.load(), 0U);
  char unread{};
  EXPECT_EQ(::read(backend->descriptor(), &unread, 1U), 1);
  EXPECT_EQ(unread, 'e');
}

}  // namespace
}  // namespace holoscan
