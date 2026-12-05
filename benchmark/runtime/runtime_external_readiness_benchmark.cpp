/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <benchmark/benchmark.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include <utility>

#include <fcntl.h>
#include <unistd.h>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/condition.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/essential/fd_run_bindings.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include "managed_signal_benchmark.hpp"
#include "runtime/runtime_test_access.hpp"

namespace holoscan {
namespace {
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;
using Counters = detail::RuntimePhaseCounters;
using Counter = detail::RuntimePhaseCounter;
constexpr std::size_t kWarmup = 4U;
constexpr std::size_t kSamples = 64U;
constexpr auto kIdleObservation = 200ms;
constexpr auto kLivenessTimeout = 30s;
constexpr std::size_t kMixedClockSources = 32U;

enum class Mode { kFD, kNativeCondition, kClockPollingNoBinding, kLongConditionIdle };

std::int64_t now_ns() noexcept {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch())
      .count();
}

struct Probe {
  std::atomic<bool> pending{};
  std::atomic<bool> valid{true};
  std::atomic<std::size_t> completed{};
  std::atomic<std::uint64_t> activations{};
  std::atomic<std::uint64_t> evaluations{};
  std::atomic<std::int64_t> publication_ns{};
  // One outstanding request; the owner writes each slot before publishing completed with release.
  std::array<std::int64_t, kWarmup + kSamples> latency_ns{};
};

class Pipe final {
 public:
  Pipe() { valid_ = pipe2(descriptors_.data(), O_NONBLOCK | O_CLOEXEC) == 0; }
  ~Pipe() {
    if (valid_) {
      close(descriptors_[0]);
      close(descriptors_[1]);
    }
  }
  Pipe(const Pipe&) = delete;
  Pipe& operator=(const Pipe&) = delete;
  bool valid() const noexcept { return valid_; }
  int reader() const noexcept { return descriptors_[0]; }
  bool publish(Clock::time_point deadline) const noexcept {
    const char byte = 'r';
    ssize_t result{};
    do {
      result = write(descriptors_[1], &byte, 1U);
    } while (result < 0 && errno == EINTR && Clock::now() < deadline);
    return result == 1;
  }

 private:
  std::array<int, 2> descriptors_{-1, -1};
  bool valid_{};
};

class Observer final : public Operator<> {
 public:
  Observer(std::shared_ptr<Probe> probe, Mode mode, int fd)
      : probe_(std::move(probe)), mode_(mode), fd_(fd) {}
  void setup(OperatorSpec& spec) override {
    if (mode_ == Mode::kFD) {
      spec.readable_source(ready_, "ready").capacity(1U);
      binding_.declare(spec, ready_, BindingSupply::kExternalRequired);
    }
  }
  Contract contract() const override {
    if (mode_ == Mode::kFD)
      return Contract{}.trigger(OnReadable{ready_});
    if (mode_ == Mode::kClockPollingNoBinding)
      return Contract{}.trigger(OnClock{.period = 1ms});
    return Contract{}.trigger(OnCondition{
        condition("ready",
                  &Observer::ready,
                  ConditionOptions{.poll_period = mode_ == Mode::kLongConditionIdle ? 1h : 1ms,
                                   .invocation_budget = 30s}),
        ConditionFiring::kLevelTriggered});
  }
  bool ready() const noexcept {
    probe_->evaluations.fetch_add(1U, std::memory_order_relaxed);
    return probe_->pending.load(std::memory_order_acquire);
  }
  expected<void, Error> compute(ExecutionContext&) override {
    const auto entered = now_ns();
    probe_->activations.fetch_add(1U, std::memory_order_relaxed);
    if (!probe_->pending.load(std::memory_order_acquire))
      return {};
    const auto published = probe_->publication_ns.load(std::memory_order_relaxed);
    // A clock callback already entered before publication belongs to the preceding empty poll.
    if (entered < published)
      return {};
    if (mode_ == Mode::kFD) {
      char byte{};
      const auto received = read(fd_, &byte, 1U);
      if (received < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR))
        return {};
      if (received != 1 || byte != 'r') {
        probe_->valid.store(false, std::memory_order_release);
        return make_unexpected(Error{ErrorCode::kFailure, "BENCHMARK_FD_CONSUME_FAILED"});
      }
    }
    const auto index = probe_->completed.load(std::memory_order_relaxed);
    if (index >= probe_->latency_ns.size()) {
      probe_->valid.store(false, std::memory_order_release);
      return make_unexpected(Error{ErrorCode::kFailure, "BENCHMARK_EXTRA_DELIVERY"});
    }
    probe_->latency_ns[index] = entered - published;
    probe_->pending.store(false, std::memory_order_release);
    probe_->completed.store(index + 1U, std::memory_order_release);
    return {};
  }

 private:
  std::shared_ptr<Probe> probe_;
  Mode mode_;
  int fd_;
  ReadableSource ready_;
  essential::FDReadinessBinding binding_;
};

std::uint64_t delta(const Counters::Snapshot& before, const Counters::Snapshot& after,
                    Counter counter) noexcept {
  const auto index = Counters::index(counter);
  return after[index] - before[index];
}

template <typename Predicate>
bool await(Predicate predicate, Clock::time_point deadline, const Probe& probe,
           const RunSession& session) {
  while (!predicate()) {
    if (!probe.valid.load(std::memory_order_acquire) || Clock::now() >= deadline ||
        session.termination() != RunTermination::kRunning)
      return false;
    std::this_thread::sleep_for(50us);
  }
  return true;
}

struct ReadinessObservation {
  bool valid{};
  Counters::Snapshot idle_before{};
  Counters::Snapshot idle_after{};
  Counters::Snapshot active_before{};
  Counters::Snapshot active_after{};
  Clock::time_point idle_start{};
  Clock::time_point idle_end{};
  Clock::time_point active_start{};
  Clock::time_point active_end{};
  std::uint64_t idle_calls{};
  std::uint64_t idle_samples{};
  std::uint64_t active_calls{};
  std::size_t active_deliveries{};
};

ReadinessObservation observe_readiness_phases(Mode mode, Probe& probe, Counters& counters,
                                              const Pipe& pipe, const RunSession& session,
                                              Clock::time_point deadline) {
  const auto publish_and_wait = [&](std::size_t expected) {
    // Timestamp precedes byte publication/release-store. It is not a kernel wake timestamp.
    probe.publication_ns.store(now_ns(), std::memory_order_relaxed);
    probe.pending.store(true, std::memory_order_release);
    if (mode == Mode::kFD && !pipe.publish(deadline))
      return false;
    return await([&] { return probe.completed.load(std::memory_order_acquire) == expected; },
                 deadline,
                 probe,
                 session);
  };
  const bool idle_only = mode == Mode::kLongConditionIdle;
  bool valid = true;
  if (idle_only) {
    valid = await([&] { return probe.evaluations.load(std::memory_order_relaxed) != 0U; },
                  deadline,
                  probe,
                  session);
  } else {
    for (std::size_t sample = 0; valid && sample < kWarmup; ++sample)
      valid = publish_and_wait(sample + 1U);
  }
  // Enter the idle window only after the owner has reached a wait following warmup/evaluation.
  const auto waits = counters.snapshot()[Counters::index(Counter::kWaitCalls)];
  valid = valid &&
          await([&] { return counters.snapshot()[Counters::index(Counter::kWaitCalls)] > waits; },
                deadline,
                probe,
                session);
  const auto idle_start = Clock::now();
  const auto idle_before = counters.snapshot();
  const auto idle_activations = probe.activations.load(std::memory_order_relaxed);
  const auto idle_evaluations = probe.evaluations.load(std::memory_order_relaxed);
  const auto idle_completed = probe.completed.load(std::memory_order_acquire);
  if (valid)
    std::this_thread::sleep_for(kIdleObservation);
  const auto idle_after = counters.snapshot();
  const auto idle_end = Clock::now();
  const auto idle_calls = probe.activations.load(std::memory_order_relaxed) - idle_activations;
  const auto idle_samples = probe.evaluations.load(std::memory_order_relaxed) - idle_evaluations;
  valid = valid && probe.completed.load(std::memory_order_acquire) == idle_completed;
  const auto active_before = counters.snapshot();
  const auto active_calls_before = probe.activations.load(std::memory_order_relaxed);
  const auto active_deliveries_before = probe.completed.load(std::memory_order_acquire);
  const auto active_start = Clock::now();
  if (!idle_only) {
    for (std::size_t sample = 0; valid && sample < kSamples; ++sample)
      valid = publish_and_wait(kWarmup + sample + 1U);
  }
  const auto active_end = Clock::now();
  const auto active_after = counters.snapshot();
  const auto active_deliveries =
      probe.completed.load(std::memory_order_acquire) - active_deliveries_before;
  const auto active_calls = probe.activations.load(std::memory_order_relaxed) - active_calls_before;
  return {
      .valid = valid,
      .idle_before = idle_before,
      .idle_after = idle_after,
      .active_before = active_before,
      .active_after = active_after,
      .idle_start = idle_start,
      .idle_end = idle_end,
      .active_start = active_start,
      .active_end = active_end,
      .idle_calls = idle_calls,
      .idle_samples = idle_samples,
      .active_calls = active_calls,
      .active_deliveries = active_deliveries,
  };
}

void record_readiness_metrics(benchmark::State& state, Mode mode, Probe& probe,
                              const ReadinessObservation& observation) {
  const bool idle_only = mode == Mode::kLongConditionIdle;
  const auto idle_seconds =
      std::chrono::duration<double>(observation.idle_end - observation.idle_start).count();
  const auto active_seconds =
      std::chrono::duration<double>(observation.active_end - observation.active_start).count();
  const auto wake_returns =
      delta(observation.idle_before, observation.idle_after, Counter::kWakeReturns);
  const auto timeout_returns =
      delta(observation.idle_before, observation.idle_after, Counter::kTimeoutReturns);
  state.SetIterationTime(idle_only ? idle_seconds : active_seconds);
  state.counters["reference_period_ms"] = idle_only ? 3'600'000.0 : (mode == Mode::kFD ? 0.0 : 1.0);
  state.counters["idle_observed_seconds"] = idle_seconds;
  state.counters["idle_wake_returns"] = static_cast<double>(wake_returns);
  state.counters["idle_timeout_returns"] = static_cast<double>(timeout_returns);
  state.counters["idle_wait_returns_per_second"] =
      static_cast<double>(wake_returns + timeout_returns) / idle_seconds;
  state.counters["idle_compute_calls"] = static_cast<double>(observation.idle_calls);
  state.counters["idle_native_evaluations"] = static_cast<double>(observation.idle_samples);
  state.counters["active_observed_seconds"] = idle_only ? 0.0 : active_seconds;
  state.counters["active_compute_calls"] =
      idle_only ? 0.0 : static_cast<double>(observation.active_calls);
  state.counters["active_wait_calls"] =
      idle_only ? 0.0
                : static_cast<double>(delta(
                      observation.active_before, observation.active_after, Counter::kWaitCalls));
  state.counters["wait_calls_per_activation"] =
      idle_only || observation.active_calls == 0U
          ? 0.0
          : static_cast<double>(
                delta(observation.active_before, observation.active_after, Counter::kWaitCalls)) /
                static_cast<double>(observation.active_calls);
  state.counters["measured_deliveries"] = static_cast<double>(observation.active_deliveries);
  if (!idle_only) {
    auto first = probe.latency_ns.begin() + kWarmup;
    std::sort(first, probe.latency_ns.end());
    const auto p50_index = (observation.active_deliveries - 1U) / 2U;
    const auto p99_index = (99U * observation.active_deliveries + 99U) / 100U - 1U;
    state.counters["publication_to_compute_p50_ns"] = static_cast<double>(first[p50_index]);
    state.counters["publication_to_compute_p99_ns"] = static_cast<double>(first[p99_index]);
  }
}

void BM_ExternalReadiness(benchmark::State& state, Mode mode) {
  for (auto _ : state) {
    // Reuse existing managed-signal admission support; this does not change affinity or host
    // policy.
    const auto retired = benchmark_support::wait_for_single_thread(
        benchmark_support::read_process_thread_census, kLivenessTimeout);
    if (!retired) {
      state.SkipWithError(retired.error().message.c_str());
      break;
    }
    const Pipe pipe;
    if (mode == Mode::kFD && !pipe.valid()) {
      state.SkipWithError("nonblocking benchmark pipe creation failed");
      break;
    }
    auto probe = std::make_shared<Probe>();
    auto counters = std::make_shared<Counters>();
    Graph graph{"native-readiness-benchmark"};
    auto op = graph.op<Observer>("observer", probe, mode, pipe.reader());
    graph.partition("owner").add(op);
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    CompileOptions options;
    ThreadPlacement placement;
    placement.wake_mode = WakeMode::kSleepingWaitset;
    options.deployment.bind_thread_placement("owner", placement);
    auto plan = compile(graph, options);
    if (!plan.ok()) {
      state.SkipWithError("native readiness benchmark plan rejected");
      break;
    }
    // Counter attachment is the only private hook: no readiness/count/direct-execution injection.
    plan = detail::RuntimeTestPlanAccess::with_phase_counters(plan, counters);
    RunBindings bindings;
    if (mode == Mode::kFD) {
      const auto bound = essential::bind_fd(bindings,
                                            select_source<ReadableSource>(op, "ready"),
                                            essential::borrow_fd(pipe.reader()));
      if (!bound) {
        state.SkipWithError(bound.error().message.c_str());
        break;
      }
    }
    auto session = mode == Mode::kFD ? run_async(plan, std::move(bindings)) : run_async(plan);
    const auto deadline = Clock::now() + kLivenessTimeout;
    const auto observation =
        observe_readiness_phases(mode, *probe, *counters, pipe, session, deadline);
    const bool idle_only = mode == Mode::kLongConditionIdle;
    // Teardown is outside both observation intervals. The pipe remains open until after join.
    session.request_stop();
    session.wait();
    const bool valid =
        observation.valid && probe->valid.load(std::memory_order_acquire) &&
        session.termination() == RunTermination::kStopped &&
        probe->completed.load(std::memory_order_acquire) == (idle_only ? 0U : kWarmup + kSamples);
    if (!valid) {
      state.SkipWithError(
          "native readiness benchmark delivery, idle-work, or liveness check failed");
      break;
    }
    record_readiness_metrics(state, mode, *probe, observation);
  }
}

// All callbacks share one owner. Only the completion flag crosses to the benchmark thread;
// callback-owned observations are read after join.
struct HeldCreditProbe {
  std::size_t clock_calls{};
  std::int64_t first_compute_ns{};
  std::int64_t fd_compute_ns{};
  std::atomic<bool> completed{};
};

class MixedClockSource final : public Operator<> {
 public:
  explicit MixedClockSource(std::shared_ptr<HeldCreditProbe> probe) : probe_(std::move(probe)) {}
  Contract contract() const override {
    // The default phase is captured at successful Start, before FD observation. The period
    // exceeds this run's liveness bound, so each source contributes only its initial tick.
    return Contract{}.trigger(OnClock{.period = 1h});
  }
  expected<void, Error> compute(ExecutionContext&) override {
    if (probe_->clock_calls == 0U)
      probe_->first_compute_ns = now_ns();
    ++probe_->clock_calls;
    return {};
  }

 private:
  std::shared_ptr<HeldCreditProbe> probe_;
};

class HeldFDSource final : public Operator<> {
 public:
  HeldFDSource(std::shared_ptr<HeldCreditProbe> probe, int fd)
      : probe_(std::move(probe)), fd_(fd) {}
  void setup(OperatorSpec& spec) override {
    spec.readable_source(ready_, "ready").capacity(1U);
    binding_.declare(spec, ready_, BindingSupply::kExternalRequired);
  }
  Contract contract() const override { return Contract{}.trigger(OnReadable{ready_}); }
  expected<void, Error> compute(ExecutionContext& context) override {
    probe_->fd_compute_ns = now_ns();
    char byte{};
    if (probe_->clock_calls != kMixedClockSources || read(fd_, &byte, 1U) != 1 || byte != 'r')
      return make_unexpected(Error{ErrorCode::kFailure, "BENCHMARK_HELD_FD_ORDER_OR_READ_FAILED"});
    context.request_completion();
    probe_->completed.store(true, std::memory_order_release);
    return {};
  }

 private:
  std::shared_ptr<HeldCreditProbe> probe_;
  int fd_;
  ReadableSource ready_;
  essential::FDReadinessBinding binding_;
};

void BM_HeldFDCredit_MixedClockSources(benchmark::State& state) {
  for (auto _ : state) {
    const auto retired = benchmark_support::wait_for_single_thread(
        benchmark_support::read_process_thread_census, kLivenessTimeout);
    if (!retired) {
      state.SkipWithError(retired.error().message.c_str());
      break;
    }
    const Pipe pipe;
    if (!pipe.valid() || !pipe.publish(Clock::now() + kLivenessTimeout)) {
      state.SkipWithError("mixed-source benchmark pipe setup failed");
      break;
    }
    auto probe = std::make_shared<HeldCreditProbe>();
    auto counters = std::make_shared<Counters>();
    Graph graph{"held-fd-credit-mixed-clock-benchmark"};
    const auto clock = graph.add_clock<RealtimeClock>("clock");
    graph.set_default_clock(clock);
    for (std::size_t index = 0; index < kMixedClockSources; ++index)
      graph.op<MixedClockSource>("clock_" + std::to_string(index), probe);
    const auto fd = graph.op<HeldFDSource>("held_fd", probe, pipe.reader());
    graph.partition("owner").include_all();
    auto plan = compile(graph);
    if (!plan.ok()) {
      const auto diagnostics = plan.diagnostics();
      state.SkipWithError(diagnostics.empty() ? "mixed-source benchmark plan rejected"
                                              : diagnostics.front().token.c_str());
      break;
    }
    plan = detail::RuntimeTestPlanAccess::with_phase_counters(plan, counters);
    RunBindings bindings;
    const auto bound = essential::bind_fd(
        bindings, select_source<ReadableSource>(fd, "ready"), essential::borrow_fd(pipe.reader()));
    if (!bound) {
      state.SkipWithError(bound.error().message.c_str());
      break;
    }
    auto session = run_async(plan, std::move(bindings));
    const auto deadline = Clock::now() + kLivenessTimeout;
    while (!probe->completed.load(std::memory_order_acquire) &&
           session.termination() == RunTermination::kRunning && Clock::now() < deadline)
      std::this_thread::sleep_for(50us);
    if (!probe->completed.load(std::memory_order_acquire))
      session.request_stop();
    session.wait();
    const auto counts = counters->snapshot();
    const auto native_visits = counts[Counters::index(Counter::kHeldCreditNativeHealthVisits)];
    const auto condition_visits = counts[Counters::index(Counter::kHeldCreditConditionPollVisits)];
    if (session.termination() != RunTermination::kRequestedCompleted ||
        !probe->completed.load(std::memory_order_acquire) || native_visits < kMixedClockSources ||
        condition_visits != 0U) {
      state.SkipWithError("mixed-source benchmark did not hold FD credit across all clock work");
      break;
    }
    const auto active_ns = probe->fd_compute_ns - probe->first_compute_ns;
    state.SetIterationTime(static_cast<double>(active_ns) * 1e-9);
    state.counters["clock_compute_calls"] = static_cast<double>(probe->clock_calls);
    state.counters["fd_compute_calls"] = 1.0;
    state.counters["held_credit_native_health_visits"] = static_cast<double>(native_visits);
    state.counters["held_credit_condition_poll_visits"] = static_cast<double>(condition_visits);
    state.counters["first_clock_to_fd_compute_ns"] = static_cast<double>(active_ns);
  }
}

BENCHMARK_CAPTURE(BM_ExternalReadiness, FD_Nonblocking, Mode::kFD)->UseManualTime()->Iterations(1);
BENCHMARK_CAPTURE(BM_ExternalReadiness, NativeCondition_Period1ms, Mode::kNativeCondition)
    ->UseManualTime()
    ->Iterations(1);
BENCHMARK_CAPTURE(BM_ExternalReadiness, ClockPollingNoBinding_Period1ms,
                  Mode::kClockPollingNoBinding)
    ->UseManualTime()
    ->Iterations(1);
BENCHMARK_CAPTURE(BM_ExternalReadiness, NativeCondition_IdleOnly_Period1h, Mode::kLongConditionIdle)
    ->UseManualTime()
    ->Iterations(1);
BENCHMARK(BM_HeldFDCredit_MixedClockSources)->UseManualTime()->Iterations(1);

}  // namespace
}  // namespace holoscan
