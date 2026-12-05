/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/lifecycle_control.hpp>
#include <holoscan/core/run_session.hpp>
#include <holoscan/essential/callback_readiness.hpp>

namespace holoscan::test::continuation_readiness {
using namespace std::chrono_literals;

template <typename Predicate>
bool await(const Predicate& predicate) {
  const auto deadline = std::chrono::steady_clock::now() + 5s;
  while (!predicate() && std::chrono::steady_clock::now() < deadline)
    std::this_thread::yield();
  return predicate();
}

struct State {
  std::atomic<unsigned> source_computes{};
  std::atomic<unsigned> inputs{};
  std::atomic<unsigned> turns{};
  std::atomic<unsigned> starts{};
  std::atomic<unsigned> received{};
  std::atomic<bool> blocked{};
  std::atomic<bool> sink_held{};
  std::atomic<bool> released{};
  std::array<std::uint32_t, 8U> values{};
  std::mutex mutex;
  std::condition_variable changed;
  std::function<bool()> post_probe;
  unsigned probes{};
  // Installed before run; invoked only by the readiness owner's real probe callback.
  std::function<void()> observe_on_owner;

  bool parked() const noexcept {
    return blocked.load(std::memory_order_acquire) && sink_held.load(std::memory_order_acquire);
  }
  void release() noexcept {
    {
      // Pair the predicate change with the sink's wait mutex so notification cannot be lost.
      const std::lock_guard lock(mutex);
      released.store(true, std::memory_order_release);
    }
    changed.notify_all();
  }
  bool wake() {
    std::function<bool()> post;
    {
      const std::lock_guard lock(mutex);
      post = post_probe;
    }
    return post && post();
  }
  bool scan() {
    std::function<bool()> post;
    unsigned before{};
    {
      const std::lock_guard lock(mutex);
      post = post_probe;
      before = probes;
    }
    if (!post || !post())
      return false;
    std::unique_lock lock(mutex);
    return changed.wait_for(lock, 5s, [&] { return probes > before; });
  }
};

// Only this OnEach owner continues. Native readiness owners remain ordinary operators.
class Worker final : public Operator<> {
 public:
  explicit Worker(std::shared_ptr<State> state) : state_(std::move(state)) {}
  Input<std::uint32_t> input;
  Output<std::uint32_t> output;
  void setup(OperatorSpec& spec) override {
    spec.input(input, "input").queue_depth(2U);
    spec.output(output, "output").max_emits_per_compute(2U);
    spec.lifecycle().stage(LifecycleStage::kStart, &Worker::start_stage);
    spec.lifecycle().stage(LifecycleStage::kStop, &Worker::stop_stage);
  }
  Contract contract() const override {
    return Contract{}.trigger(OnEach{input}).allow_continuation();
  }
  LifecycleStatus start_stage(LifecycleContext&) noexcept {
    state_->starts.fetch_add(1U, std::memory_order_release);
    return LifecycleStatus::kOk;
  }
  LifecycleStatus stop_stage(LifecycleContext&) noexcept { return LifecycleStatus::kOk; }
  expected<void, Error> compute(ExecutionContext& context) override {
    const auto reason = context.activation_reason();
    if (!reason)
      return make_unexpected(reason.error());
    if (*reason != WorkActivationReason::kContinuation) {
      auto sample = input.receive();
      if (!sample)
        return make_unexpected(sample.error());
      job_ = sample->data;
      part_ = 1U;
      state_->inputs.fetch_add(1U, std::memory_order_release);
    }
    state_->turns.fetch_add(1U, std::memory_order_release);
    for (; part_ <= 2U; ++part_) {
      auto emitted = output.try_emit(job_ * 10U + part_);
      if (!emitted)
        return make_unexpected(emitted.error());
      if (emitted->blocked()) {
        const auto token = emitted->wait_token();
        if (!token)
          return make_unexpected(Error{ErrorCode::kFailure});
        auto requested = context.request_continuation_when_writable(*token);
        if (requested)
          state_->blocked.store(true, std::memory_order_release);
        return requested;
      }
      if (!emitted->accepted())
        return make_unexpected(Error{ErrorCode::kFailure});
    }
    return context.complete_work_item();
  }

 private:
  std::shared_ptr<State> state_;
  std::uint32_t job_{};
  std::uint32_t part_{};
};

// The selected first output stays held on another partition; the source owner never blocks.
class Sink final : public Operator<> {
 public:
  explicit Sink(std::shared_ptr<State> state) : state_(std::move(state)) {}
  Input<std::uint32_t> input;
  void setup(OperatorSpec& spec) override { spec.input(input, "input").queue_depth(1U); }
  Contract contract() const override { return Contract{}.trigger(OnEach{input}); }
  expected<void, Error> compute(ExecutionContext&) override {
    const auto sample = input.selected_sample();
    if (!sample)
      return make_unexpected(sample.error());
    const auto index = state_->received.load(std::memory_order_relaxed);
    if (index == state_->values.size())
      return make_unexpected(Error{ErrorCode::kFailure});
    state_->values[index] = sample->data();
    if (index == 0U) {
      state_->sink_held.store(true, std::memory_order_release);
      std::unique_lock lock(state_->mutex);
      if (!state_->changed.wait_for(lock, 30s, [&] { return state_->released.load(); }))
        return make_unexpected(Error{ErrorCode::kTimeout});
    }
    state_->received.store(index + 1U, std::memory_order_release);
    return {};
  }

 private:
  std::shared_ptr<State> state_;
};

class Probe final : public Operator<> {
 public:
  explicit Probe(std::shared_ptr<State> state) : state_(std::move(state)) {}
  void setup(OperatorSpec& spec) override {
    spec.notification_source(ready_, "ready").capacity(2U);
    binding_.declare(spec, ready_);
    spec.lifecycle().stage(LifecycleStage::kArm, &Probe::arm);
  }
  Contract contract() const override { return Contract{}.trigger(OnNotified{ready_}); }
  expected<void, Error> compute(ExecutionContext&) override {
    const std::lock_guard lock(state_->mutex);
    if (state_->observe_on_owner)
      state_->observe_on_owner();
    ++state_->probes;
    state_->changed.notify_all();
    return {};
  }

 private:
  struct Registration {
    void disconnect() noexcept {}
    void drain() noexcept {}
  };
  LifecycleStatus arm(LifecycleContext& context) noexcept {
    return binding_.bind(context, [state = state_](essential::CallbackEmitter emitter) {
      const std::lock_guard lock(state->mutex);
      state->post_probe = [emitter = std::move(emitter)] { return emitter.post().has_value(); };
      return essential::CallbackRegistration::own(std::make_shared<Registration>());
    });
  }
  std::shared_ptr<State> state_;
  NotificationSource ready_;
  essential::CallbackNotificationBinding binding_;
};

// Selecting the whole embedded graph admits its independent probe on the same owner.
template <typename Source, typename Argument, typename OwnerProbe = Probe>
class Owner final : public Graph {
 public:
  Owner(std::shared_ptr<State> state, Argument argument)
      : evidence_(std::move(state)), argument_(std::move(argument)) {}
  Output<std::uint32_t> output{"output"};
  ClockKey clock;
  std::optional<OperatorHandle<Source>> source;

 protected:
  void compose() override {
    source = op<Source>("source", evidence_, argument_);
    const auto worker = op<Worker>("worker", evidence_);
    op<OwnerProbe>("probe", evidence_);
    add_flow((*source)->output, worker->input, ConnectionOptions{.queue_depth = 2U});
    export_output(output, worker->output);
    lifecycle().allow_external_restart(worker);
    clock = import_clock("clock");
    set_default_clock(clock);
  }

 private:
  std::shared_ptr<State> evidence_;
  Argument argument_;
};

inline CompileOptions options() {
  CompileOptions result;
  result.profile = Profile::kStandard;
  result.lifecycle_transactions = LifecycleTransactionOptions{.max_pending_requests = 8U,
                                                              .max_pending_transactions = 8U,
                                                              .max_receipts = 16U,
                                                              .max_fenced_operators = 8U,
                                                              .max_candidate_generations = 8U,
                                                              .max_events = 256U,
                                                              .max_audit_records = 32U,
                                                              .max_quiesce_records = 32U,
                                                              .max_rollback_records = 64U};
  const ThreadPlacement sleeping{.wake_mode = WakeMode::kSleepingWaitset};
  result.deployment.bind_thread_placement("owner", sleeping)
      .bind_thread_placement("sink", sleeping);
  return result;
}

class Cleanup final {
 public:
  Cleanup(RunSession& session, State& state) : session_(session), state_(state) {}
  Cleanup(const Cleanup&) = delete;
  Cleanup& operator=(const Cleanup&) = delete;
  ~Cleanup() {
    state_.release();
    session_.request_stop();
    session_.wait();
  }

 private:
  RunSession& session_;
  State& state_;
};

}  // namespace holoscan::test::continuation_readiness
