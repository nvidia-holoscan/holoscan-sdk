/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <sys/socket.h>
#include <sys/stat.h>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <memory>
#include <system_error>
#include <thread>
#include <utility>

#include <fcntl.h>
#include <unistd.h>

#include <gtest/gtest.h>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/condition.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/lifecycle_control.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/run_bindings.hpp>
#include <holoscan/core/source_selector.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/essential/fd_run_bindings.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include "../runtime/continuation_readiness_test_support.hpp"
#include "../runtime/native_wait_probe.hpp"
#include "core/run_bindings_internal.hpp"
#include "core/source_selector_internal.hpp"
#include "essential/fd_readiness_internal.hpp"
#include "runtime/runtime_phase_counters.hpp"
#include "runtime/runtime_test_access.hpp"

namespace holoscan {
namespace {
using namespace std::chrono_literals;

class WaitPipe {
 public:
  WaitPipe() {
    if (pipe2(descriptors_.data(), O_CLOEXEC | O_NONBLOCK) != 0) {
      throw std::system_error(errno, std::generic_category());
    }
  }
  ~WaitPipe() {
    close(descriptors_[0]);
    close(descriptors_[1]);
  }
  WaitPipe(const WaitPipe&) = delete;
  WaitPipe& operator=(const WaitPipe&) = delete;
  int reader() const noexcept { return descriptors_[0]; }
  int writer() const noexcept { return descriptors_[1]; }
  void close_writer() { close(std::exchange(descriptors_[1], -1)); }

 private:
  std::array<int, 2U> descriptors_{};
};

struct WaitReadState {
  std::atomic<unsigned> computes{};
  unsigned complete_after{};
  std::array<char, 2U> values{};
};

class WaitReader final : public Operator<> {
 public:
  WaitReader(std::shared_ptr<WaitReadState> state, int descriptor, unsigned index)
      : state_(std::move(state)), descriptor_(descriptor), index_(index) {}
  void setup(OperatorSpec& spec) override {
    spec.readable_source(ready_, "ready");
    binding_.declare(spec, ready_, BindingSupply::kExternalRequired);
  }
  Contract contract() const override { return Contract{}.trigger(OnReadable{ready_}); }
  expected<void, Error> compute(ExecutionContext& context) override {
    if (read(descriptor_, &state_->values[index_], 1U) != 1) {
      return make_unexpected(Error{ErrorCode::kFailure});
    }
    if (state_->computes.fetch_add(1U, std::memory_order_relaxed) + 1U == state_->complete_after) {
      context.request_completion();
    }
    return {};
  }

 private:
  std::shared_ptr<WaitReadState> state_;
  int descriptor_;
  unsigned index_;
  ReadableSource ready_;
  essential::FDReadinessBinding binding_;
};

class IdleWaitCondition final : public Operator<> {
 public:
  explicit IdleWaitCondition(std::shared_ptr<std::atomic<unsigned>> observations,
                             std::chrono::nanoseconds period = 1h)
      : observations_(std::move(observations)), period_(period) {}
  Contract contract() const override {
    return Contract{}.trigger(
        OnCondition{condition("idle",
                              &IdleWaitCondition::ready,
                              {.poll_period = period_, .invocation_budget = 500ms}),
                    ConditionFiring::kRisingEdge});
  }
  expected<void, Error> compute(ExecutionContext&) override {
    return make_unexpected(Error{ErrorCode::kProtocolError});
  }

 private:
  bool ready() const noexcept {
    observations_->fetch_add(1U, std::memory_order_relaxed);
    return false;
  }
  std::shared_ptr<std::atomic<unsigned>> observations_;
  std::chrono::nanoseconds period_;
};

class MixedWaitProbe final : public test::NativeWaitProbe {
 public:
  std::array<int, 2U> captured{{-1, -1}};
  std::array<int, 2U> writers{{-1, -1}};
  std::array<std::atomic_bool, 2U> quiet{};
  std::array<std::atomic_bool, 2U> staged{};
  std::atomic_bool write_failed{};

 private:
  void before_wait(std::uint32_t, std::span<const pollfd> descriptors) noexcept override {
    for (std::size_t index = 0U; index < captured.size(); ++index) {
      if (std::ranges::any_of(descriptors.subspan(1U),
                              [&](const auto& slot) { return slot.fd == captured[index]; }) &&
          quiet[index].load(std::memory_order_acquire) &&
          !staged[index].exchange(true, std::memory_order_relaxed)) {
        // A single nonblocking write immediately before the real syscall removes the
        // main-thread timeout race. This is stimulus, never a fabricated wait result.
        const char value = index == 0U ? 'a' : 'b';
        if (write(writers[index], &value, 1U) != 1) {
          write_failed.store(true, std::memory_order_relaxed);
        }
      }
    }
  }
  void after_wait(std::uint32_t, std::span<const pollfd> descriptors, int result,
                  int) noexcept override {
    if (result != 0 || descriptors.size() < 2U) {
      return;
    }
    for (std::size_t index = 0U; index < captured.size(); ++index) {
      if (std::ranges::any_of(descriptors.subspan(1U),
                              [&](const auto& slot) { return slot.fd == captured[index]; })) {
        quiet[index].store(true, std::memory_order_release);
      }
    }
  }
};

void join_bounded(RunSession& session) {
  const bool completed = session.wait_for(5s);
  if (!completed) {
    session.request_stop();
  }
  session.wait();
  EXPECT_TRUE(completed);
}

// REQ: RUNTIME-106
// REQ: RUNTIME-104
// REQ: OPERATOR-077
// REQ: OPERATOR-089
// REQ: OPERATOR-079
// REQ: OPERATOR-086
TEST(NativeReadinessWait, MixedOwnersSubmitOnlyNativeDescriptorsAndReturnTheirReadiness) {
  for (const bool mixed_owner : {true, false}) {
    SCOPED_TRACE(mixed_owner);
    const WaitPipe first;
    const WaitPipe second;
    const auto state = std::make_shared<WaitReadState>();
    state->complete_after = 2U;
    const auto condition_samples = std::make_shared<std::atomic<unsigned>>();
    Graph graph{"mixed-native-wait"};
    const auto one = graph.op<WaitReader>("first", state, first.reader(), 0U);
    const auto two = graph.op<WaitReader>("second", state, second.reader(), 1U);
    if (mixed_owner) {
      graph.op<IdleWaitCondition>("idle", condition_samples);
      // A sole include_all partition explicitly admits multiple independent roots.
      graph.partition("mixed").include_all();
    } else {
      graph.partition("first").add(one);
      graph.partition("second").add(two);
    }
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    auto plan = compile(graph);
    ASSERT_TRUE(plan.ok()) << plan.json();
    RunBindings bindings;
    const auto first_selector = select_source<ReadableSource>(one, "ready");
    const auto second_selector = select_source<ReadableSource>(two, "ready");
    ASSERT_TRUE(essential::bind_fd(bindings, first_selector, essential::borrow_fd(first.reader())));
    ASSERT_TRUE(
        essential::bind_fd(bindings, second_selector, essential::borrow_fd(second.reader())));
    const auto waits = std::make_shared<MixedWaitProbe>();
    waits->captured = {
        essential::detail::FdReadinessTestAccess::descriptor(bindings, first_selector),
        essential::detail::FdReadinessTestAccess::descriptor(bindings, second_selector)};
    waits->writers = {first.writer(), second.writer()};
    const auto counters = std::make_shared<detail::RuntimePhaseCounters>();
    plan = detail::RuntimeTestPlanAccess::with_phase_counters(plan, counters);
    plan = detail::RuntimeTestPlanAccess::with_external_wait_observer(plan, waits);
    auto session = run_async(plan, std::move(bindings));
    join_bounded(session);
    EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
    EXPECT_TRUE(session.diagnostics().empty());
    EXPECT_EQ(state->computes.load(), 2U);
    EXPECT_EQ(state->values, (std::array{'a', 'b'}));
    EXPECT_EQ(condition_samples->load() > 0U, mixed_owner);
    EXPECT_FALSE(waits->overflowed());
    EXPECT_FALSE(waits->write_failed.load());
    const std::size_t expected_slots = mixed_owner ? 3U : 2U;
    EXPECT_EQ(waits->count_if([&](const auto& row) { return row.count != expected_slots; }), 0U);
    for (const int descriptor : waits->captured) {
      EXPECT_GT(waits->count_if([&](const auto& row) {
        return !row.returned && row.count == expected_slots && row.descriptors[0].fd >= 0 &&
               row.descriptors[0].fd != descriptor &&
               std::ranges::any_of(std::span{row.descriptors}.subspan(1U, row.count - 1U),
                                   [&](const auto& slot) {
                                     return slot.fd == descriptor && slot.events == POLLIN;
                                   });
      }),
                0U);
      EXPECT_GT(waits->count_if([&](const auto& row) {
        return row.returned && row.result > 0 && row.count == expected_slots &&
               std::ranges::any_of(std::span{row.descriptors}.subspan(1U, row.count - 1U),
                                   [&](const auto& slot) {
                                     return slot.fd == descriptor && (slot.revents & POLLIN) != 0;
                                   });
      }),
                0U);
    }
    const auto counts = counters->snapshot();
    EXPECT_EQ(counts[detail::RuntimePhaseCounters::index(
                  detail::RuntimePhaseCounter::kExternalWaitOwners)],
              mixed_owner ? 1U : 2U);
    EXPECT_GE(counts[detail::RuntimePhaseCounters::index(
                  detail::RuntimePhaseCounter::kNativeReadinessObservationElisions)],
              2U);
  }
}

struct BusyChannelState {
  std::atomic_bool enabled{};
  std::atomic_bool observed_ready{};
  std::atomic<unsigned> observations{};
  unsigned consumed{};
  bool readiness_seen_by_item32{};
  std::size_t waits_at_first{};
  std::size_t waits_at_last{};
  std::uint64_t scans_at_write{};
  std::uint64_t scans_at_last{};
  std::shared_ptr<detail::RuntimePhaseCounters> counters;
  int writer{-1};
};

class BusyChannelWaitProbe final : public test::NativeWaitProbe {
 public:
  explicit BusyChannelWaitProbe(std::shared_ptr<BusyChannelState> state)
      : state_(std::move(state)) {}

 private:
  void after_wait(std::uint32_t, std::span<const pollfd> descriptors, int result,
                  int) noexcept override {
    if (result == 0 && descriptors.size() == 2U && descriptors[1].fd >= 0) {
      state_->enabled.store(true, std::memory_order_release);
    }
  }
  std::shared_ptr<BusyChannelState> state_;
};

class BusyChannelSource final : public Operator<> {
 public:
  explicit BusyChannelSource(std::shared_ptr<BusyChannelState> state) : state_(std::move(state)) {}
  void setup(OperatorSpec& spec) override {
    spec.output(output, "output").max_emits_per_compute(64U);
  }
  Contract contract() const override {
    return Contract{}.trigger(OnCondition{
        condition(
            "enabled", &BusyChannelSource::ready, {.poll_period = 1ms, .invocation_budget = 500ms}),
        ConditionFiring::kRisingEdge});
  }
  expected<void, Error> compute(ExecutionContext&) override {
    emitted_ = true;
    for (unsigned value = 1U; value <= 64U; ++value) {
      auto emitted = output.emit(value);
      if (!emitted) {
        return emitted;
      }
    }
    return {};
  }
  Output<unsigned> output;

 private:
  bool ready() const noexcept {
    return !emitted_ && state_->enabled.load(std::memory_order_acquire);
  }
  std::shared_ptr<BusyChannelState> state_;
  bool emitted_{};
};

class BusyChannelConsumer final : public Operator<> {
 public:
  BusyChannelConsumer(std::shared_ptr<BusyChannelState> state,
                      std::shared_ptr<BusyChannelWaitProbe> waits)
      : state_(std::move(state)), waits_(std::move(waits)) {}
  void setup(OperatorSpec& spec) override { spec.input(input, "input").queue_depth(128U); }
  Contract contract() const override { return Contract{}.trigger(OnEach{input}); }
  expected<void, Error> compute(ExecutionContext& context) override {
    const unsigned item = ++state_->consumed;
    const auto sample = input.selected_sample();
    if (!sample || sample->data() != item) {
      return make_unexpected(Error{ErrorCode::kProtocolError});
    }
    if (item == 1U) {
      state_->waits_at_first = waits_->recorded();
    }
    if (item == 8U) {
      state_->scans_at_write = owner_scans();
      if (write(state_->writer, "x", 1U) != 1) {
        return make_unexpected(Error{ErrorCode::kFailure});
      }
    }
    if (item == 32U) {
      state_->waits_at_last = waits_->recorded();
      state_->scans_at_last = owner_scans();
      state_->readiness_seen_by_item32 = state_->observed_ready.load(std::memory_order_acquire);
      context.request_completion();
    }
    return {};
  }
  Input<unsigned> input;

 private:
  std::uint64_t owner_scans() const noexcept {
    return state_->counters->snapshot()[detail::RuntimePhaseCounters::index(
        detail::RuntimePhaseCounter::kReadinessScans)];
  }
  std::shared_ptr<BusyChannelState> state_;
  std::shared_ptr<BusyChannelWaitProbe> waits_;
};

class CountedNativeAttachment final : public detail::RunReadinessAttachment {
 public:
  CountedNativeAttachment(std::shared_ptr<detail::RunReadinessAttachment> inner,
                          std::shared_ptr<BusyChannelState> state)
      : inner_(std::move(inner)), state_(std::move(state)) {}
  expected<bool, Error> observe() const noexcept override {
    state_->observations.fetch_add(1U, std::memory_order_relaxed);
    auto result = inner_->observe();
    if (result && *result) {
      state_->observed_ready.store(true, std::memory_order_release);
    }
    return result;
  }
  int wait_descriptor() const noexcept override { return inner_->wait_descriptor(); }

 private:
  std::shared_ptr<detail::RunReadinessAttachment> inner_;
  std::shared_ptr<BusyChannelState> state_;
};

// REQ: RUNTIME-104
TEST(NativeReadinessWait, QuietCoverageExpiresWhileUnrelatedChannelTrafficKeepsOwnerBusy) {
  const WaitPipe pipe;
  const auto state = std::make_shared<BusyChannelState>();
  state->counters = std::make_shared<detail::RuntimePhaseCounters>();
  state->writer = pipe.writer();
  const auto waits = std::make_shared<BusyChannelWaitProbe>(state);
  const auto read_state = std::make_shared<WaitReadState>();
  Graph graph{"channel-busy-native-wait"};
  const auto reader = graph.op<WaitReader>("native", read_state, pipe.reader(), 0U);
  const auto producer = graph.op<BusyChannelSource>("producer", state);
  const auto consumer = graph.op<BusyChannelConsumer>("consumer", state, waits);
  graph.add_flow(producer->output, consumer->input, ConnectionOptions{.queue_depth = 128U});
  graph.partition("mixed").include_all();
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  RunBindings bindings;
  ASSERT_TRUE(essential::bind_fd(bindings,
                                 select_source<ReadableSource>(reader, "ready"),
                                 essential::borrow_fd(pipe.reader())));
  auto supplied = detail::RunBindingsAccess::consume(bindings);
  ASSERT_TRUE(supplied);
  ASSERT_EQ((*supplied)->sources.size(), 1U);
  const auto& original = (*supplied)->sources.front();
  auto attachment = std::make_shared<CountedNativeAttachment>(original.attachment, state);
  bindings = RunBindings{};
  ASSERT_TRUE(detail::RunBindingsAccess::stage(
      bindings, original.selection, attachment, ReadinessBindingFamily::kFD));
  plan = detail::RuntimeTestPlanAccess::with_external_wait_observer(plan, waits);
  plan = detail::RuntimeTestPlanAccess::with_phase_counters(plan, state->counters);
  auto session = run_async(plan, std::move(bindings));
  join_bounded(session);
  EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
  EXPECT_TRUE(session.diagnostics().empty());
  EXPECT_TRUE(state->enabled.load());
  EXPECT_EQ(state->consumed, 32U);
  EXPECT_TRUE(state->readiness_seen_by_item32);
  EXPECT_EQ(state->waits_at_last, state->waits_at_first);
  // This is a scan-eligibility assertion, not a callback fairness bound: the quiet native
  // source has free credit and is visited in an actual same-owner scan after the write.
  EXPECT_GT(state->scans_at_last, state->scans_at_write);
  EXPECT_GT(state->observations.load(), 1U);
  EXPECT_FALSE(waits->overflowed());
}

enum class WaitRestartMode { kReplace, kFailArm, kFailStart };

struct WaitRestartState {
  ~WaitRestartState() {
    if (alias >= 0) {
      close(alias);
    }
  }
  WaitRestartMode mode{};
  bool external_restart{};
  SourceSelector<ReadableSource> selector;
  std::array<int, 3U> captured{{-1, -1, -1}};
  std::array<int, 2U> readers{};
  std::array<int, 2U> writers{};
  std::array<struct stat, 2U> identities{};
  int alias{-1};
  std::atomic<unsigned> phase{};
  std::array<unsigned, 3U> arms{};
  std::array<unsigned, 3U> starts{};
  unsigned computes{};
  std::array<char, 2U> values{};
};

class RestartWaitReader final : public Operator<> {
 public:
  explicit RestartWaitReader(std::shared_ptr<WaitRestartState> state) : state_(std::move(state)) {}
  void setup(OperatorSpec& spec) override {
    spec.readable_source(ready_, "ready");
    binding_.declare(spec,
                     ready_,
                     state_->external_restart ? BindingSupply::kExternalOrOperatorDefault
                                              : BindingSupply::kOperator);
    spec.lifecycle()
        .stage(LifecycleStage::kArm, &RestartWaitReader::arm)
        .stage(LifecycleStage::kStart, &RestartWaitReader::begin);
  }
  Contract contract() const override { return Contract{}.trigger(OnReadable{ready_}); }
  expected<void, Error> compute(ExecutionContext& context) override {
    if (state_->computes >= state_->values.size() ||
        read(state_->alias, &state_->values[state_->computes], 1U) != 1) {
      return make_unexpected(Error{ErrorCode::kFailure});
    }
    if (++state_->computes == 1U && !state_->external_restart) {
      auto requested = context.request_restart({.from_stage = LifecycleStage::kArm});
      if (!requested) {
        return make_unexpected(std::move(requested.error()));
      }
    } else {
      context.request_completion();
    }
    return {};
  }

 private:
  static unsigned phase(LifecycleContext& context) noexcept {
    if (context.transition_phase() == LifecycleTransitionPhase::kRestartForward) {
      return 1U;
    }
    return context.transition_phase() == LifecycleTransitionPhase::kRestoreOld ? 2U : 0U;
  }
  LifecycleStatus arm(LifecycleContext& context) noexcept {
    const auto index = phase(context);
    ++state_->arms[index];
    // Reuse the exact application descriptor integer for a different open-file description.
    // The SDK must prepare a fresh duplicate and refresh its submitted inventory on restoration.
    const int selected = state_->readers[index == 1U ? 1U : 0U];
    if (dup2(selected, state_->alias) != state_->alias) {
      return LifecycleStatus::kFatalFailure;
    }
    const auto bound = state_->external_restart
                           ? capture_for_external_restart(context, index)
                           : binding_.bind(context, essential::borrow_fd(state_->alias));
    if (bound != LifecycleStatus::kOk) {
      return bound;
    }
    if (index == 1U && state_->mode == WaitRestartMode::kFailArm) {
      static_cast<void>(binding_.bind(context, essential::borrow_fd(-1)));
    }
    return LifecycleStatus::kOk;
  }
  LifecycleStatus capture_for_external_restart(LifecycleContext& context, unsigned index) noexcept {
    // Preserve the native capture and registry admission paths, inspecting only the captured
    // descriptor. No test closes or overwrites a descriptor owned by an attachment.
    try {
      RunBindings captured;
      if (!essential::bind_fd(captured, state_->selector, essential::borrow_fd(state_->alias))) {
        return LifecycleStatus::kFatalFailure;
      }
      auto supplied = detail::RunBindingsAccess::consume(captured);
      if (!supplied || (*supplied)->sources.size() != 1U) {
        return LifecycleStatus::kFatalFailure;
      }
      auto attachment = std::move((*supplied)->sources.front().attachment);
      state_->captured[index] = attachment->wait_descriptor();
      return detail::ReadinessLifecycleAccess::attach(
                 context, &ready_, ReadinessBindingFamily::kFD, std::move(attachment))
                 ? LifecycleStatus::kOk
                 : LifecycleStatus::kFatalFailure;
    } catch (const std::bad_alloc&) {
      return LifecycleStatus::kFatalFailure;
    }
  }
  LifecycleStatus begin(LifecycleContext& context) noexcept {
    const auto index = phase(context);
    ++state_->starts[index];
    if (index == 1U && state_->mode == WaitRestartMode::kFailStart) {
      return LifecycleStatus::kFatalFailure;
    }
    if (state_->external_restart && index == 2U) {
      const char restored = 'c';
      if (write(state_->writers[0], &restored, 1U) != 1) {
        return LifecycleStatus::kFatalFailure;
      }
    }
    state_->phase.store(index, std::memory_order_release);
    return LifecycleStatus::kOk;
  }
  std::shared_ptr<WaitRestartState> state_;
  ReadableSource ready_;
  essential::FDReadinessBinding binding_;
};

class RestartWaitProbe final : public test::NativeWaitProbe {
 public:
  explicit RestartWaitProbe(std::shared_ptr<WaitRestartState> state) : state_(std::move(state)) {}
  std::array<bool, 3U> quiet{};
  std::array<bool, 3U> staged{};
  std::array<bool, 3U> returned_ready{};
  std::array<int, 3U> submitted_fd{{-1, -1, -1}};
  bool invalid_inventory{};
  bool wrong_open_file{};
  bool write_failed{};

 private:
  // The single owner alone accesses these fields; the test reads them after full join.
  void before_wait(std::uint32_t, std::span<const pollfd> descriptors) noexcept override {
    const auto index = state_->phase.load(std::memory_order_acquire);
    if (descriptors.size() != 2U || descriptors[1].fd < 0 || index >= quiet.size()) {
      invalid_inventory = true;
      return;
    }
    if (!quiet[index] || staged[index]) {
      return;
    }
    staged[index] = true;
    submitted_fd[index] = descriptors[1].fd;
    struct stat actual{};
    const auto target = index == 1U ? 1U : 0U;
    const auto& expected = state_->identities[target];
    if (fstat(descriptors[1].fd, &actual) != 0 || actual.st_dev != expected.st_dev ||
        actual.st_ino != expected.st_ino) {
      wrong_open_file = true;
    }
    const char value = index == 0U ? 'a' : (index == 1U ? 'b' : 'c');
    if (write(state_->writers[target], &value, 1U) != 1) {
      write_failed = true;
    }
  }
  void after_wait(std::uint32_t, std::span<const pollfd> descriptors, int result,
                  int) noexcept override {
    const auto index = state_->phase.load(std::memory_order_acquire);
    if (descriptors.size() != 2U || index >= quiet.size()) {
      invalid_inventory = true;
      return;
    }
    quiet[index] = quiet[index] || result == 0;
    returned_ready[index] =
        returned_ready[index] || (result > 0 && (descriptors[1].revents & POLLIN) != 0);
  }
  std::shared_ptr<WaitRestartState> state_;
};

// REQ: RUNTIME-106
// REQ: OPERATOR-089
TEST(NativeReadinessWait, RefreshesActualWaitAfterReplacementAndFailedRestartRestoration) {
  for (const auto mode :
       {WaitRestartMode::kReplace, WaitRestartMode::kFailArm, WaitRestartMode::kFailStart}) {
    SCOPED_TRACE(static_cast<int>(mode));
    const WaitPipe original;
    const WaitPipe replacement;
    const auto state = std::make_shared<WaitRestartState>();
    state->mode = mode;
    state->readers = {original.reader(), replacement.reader()};
    state->writers = {original.writer(), replacement.writer()};
    state->alias = dup(original.reader());
    ASSERT_GE(state->alias, 0);
    ASSERT_EQ(fstat(original.reader(), &state->identities[0]), 0);
    ASSERT_EQ(fstat(replacement.reader(), &state->identities[1]), 0);
    Graph graph{"restarted-native-wait"};
    const auto reader = graph.op<RestartWaitReader>("reader", state);
    graph.lifecycle().allow_self_restart(reader);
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
    auto plan = compile(graph, options);
    ASSERT_TRUE(plan.ok()) << plan.json();
    const auto waits = std::make_shared<RestartWaitProbe>(state);
    plan = detail::RuntimeTestPlanAccess::with_external_wait_observer(plan, waits);
    auto session = run_async(plan);
    join_bounded(session);
    EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
    EXPECT_FALSE(waits->overflowed());
    EXPECT_FALSE(waits->invalid_inventory);
    EXPECT_FALSE(waits->wrong_open_file);
    EXPECT_FALSE(waits->write_failed);
    EXPECT_EQ(state->computes, 2U);
    const bool restored = mode != WaitRestartMode::kReplace;
    EXPECT_EQ(state->values, (std::array{'a', restored ? 'c' : 'b'}));
    const auto successor = restored ? 2U : 1U;
    for (const auto index : {0U, successor}) {
      EXPECT_TRUE(waits->quiet[index]);
      EXPECT_TRUE(waits->staged[index]);
      EXPECT_TRUE(waits->returned_ready[index]);
      EXPECT_GE(waits->submitted_fd[index], 0);
    }
    EXPECT_EQ(state->arms, (std::array{1U, 1U, restored ? 1U : 0U}));
    if (restored) {
      EXPECT_FALSE(waits->staged[1U]);
      ASSERT_EQ(session.diagnostics().size(), 1U);
      EXPECT_EQ(session.diagnostics().front().severity, DiagnosticSeverity::kWarning);
    } else {
      EXPECT_TRUE(session.diagnostics().empty());
    }
  }
}

class ParkedRestartProbe final : public test::NativeWaitProbe {
 public:
  ParkedRestartProbe(std::shared_ptr<WaitRestartState> state, int command)
      : state_(std::move(state)), command_(command) {}
  bool quiet{};
  bool requested{};
  bool returned_control_only{};
  bool waited_after_restore{};
  bool write_failed{};
  int submitted_fd{-1};

 private:
  // Owner-only fields are inspected by the test only after the unconditional join.
  void before_wait(std::uint32_t, std::span<const pollfd> descriptors) noexcept override {
    if (state_->phase.load(std::memory_order_acquire) == 2U) {
      waited_after_restore = true;
    }
    if (quiet && !requested && descriptors.size() == 2U) {
      requested = true;
      submitted_fd = descriptors[1].fd;
      const char command = 'r';
      write_failed = write(command_, &command, 1U) != 1;
    }
  }
  void after_wait(std::uint32_t, std::span<const pollfd> descriptors, int result,
                  int) noexcept override {
    quiet = quiet || result == 0;
    if (requested && state_->phase.load(std::memory_order_acquire) == 0U && result > 0 &&
        descriptors.size() == 2U && (descriptors[0].revents & POLLIN) != 0 &&
        descriptors[1].revents == 0) {
      returned_control_only = true;
    }
  }
  std::shared_ptr<WaitRestartState> state_;
  int command_;
};

// REQ: RUNTIME-104
// REQ: OPERATOR-089
TEST(NativeReadinessWait, FailedExternalRestartInvalidatesQuietCoverageBeforeNextScan) {
  const WaitPipe original;
  const WaitPipe replacement;
  const WaitPipe command;
  const auto state = std::make_shared<WaitRestartState>();
  state->mode = WaitRestartMode::kFailStart;
  state->external_restart = true;
  state->readers = {original.reader(), replacement.reader()};
  state->writers = {original.writer(), replacement.writer()};
  state->alias = dup(original.reader());
  ASSERT_GE(state->alias, 0);
  Graph graph{"parked-restart-native-wait"};
  const auto reader = graph.op<RestartWaitReader>("reader", state);
  state->selector = select_source<ReadableSource>(reader, "ready");
  graph.lifecycle().allow_external_restart(reader);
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
  auto plan = compile(graph, options);
  ASSERT_TRUE(plan.ok()) << plan.json();
  ASSERT_EQ(plan.lifecycle_restart_targets().size(), 1U);
  const auto waits = std::make_shared<ParkedRestartProbe>(state, command.writer());
  plan = detail::RuntimeTestPlanAccess::with_external_wait_observer(plan, waits);
  auto session = run_async(plan);
  const bool requested = [&] {
    const auto target = session.operator_ref(plan.lifecycle_restart_targets()[0].target);
    EXPECT_TRUE(target);
    if (!target)
      return false;
    const std::array targets{*target};
    constexpr std::array stages{LifecycleStage::kArm};
    auto control =
        session.lifecycle_control({.allowed_targets = targets, .allowed_from_stages = stages});
    EXPECT_TRUE(control);
    if (!control)
      return false;
    pollfd ready{command.reader(), POLLIN, 0};
    const int result = poll(&ready, 1U, 5000);
    EXPECT_EQ(result, 1);
    if (result != 1)
      return false;
    char value{};
    const auto count = read(command.reader(), &value, 1U);
    EXPECT_EQ(count, 1);
    EXPECT_EQ(value, 'r');
    if (count != 1 || value != 'r')
      return false;
    const auto receipt = control->request_restart(*target, {.from_stage = LifecycleStage::kArm});
    EXPECT_TRUE(receipt);
    if (!receipt)
      return false;
    const auto completed = control->await(*receipt, 5s);
    EXPECT_TRUE(completed);
    if (!completed)
      return false;
    EXPECT_EQ(completed->state, LifecycleTransactionState::kRolledBack);
    return completed->state == LifecycleTransactionState::kRolledBack;
  }();
  if (!requested)
    session.request_stop();
  join_bounded(session);
  EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
  EXPECT_FALSE(waits->overflowed());
  EXPECT_FALSE(waits->write_failed);
  EXPECT_TRUE(waits->quiet);
  EXPECT_TRUE(waits->requested);
  EXPECT_TRUE(waits->returned_control_only);
  // No witness existed before the restart. Failed publication preserves source generation;
  // the native capture naturally reuses its original SDK FD after the failed successor.
  EXPECT_EQ(state->captured[0], waits->submitted_fd);
  EXPECT_EQ(state->captured[2], waits->submitted_fd);
  EXPECT_FALSE(waits->waited_after_restore);
  EXPECT_EQ(state->computes, 1U);
  EXPECT_EQ(state->values[0], 'c');
  EXPECT_EQ(state->arms, (std::array{1U, 1U, 1U}));
  EXPECT_EQ(state->starts, (std::array{1U, 1U, 1U}));
  ASSERT_EQ(session.diagnostics().size(), 1U);
  EXPECT_EQ(session.diagnostics().front().severity, DiagnosticSeverity::kWarning);
}

// A finite producer and its consumer share one owner. The consumer can enter only after the
// producer's activation has retired, separating terminal descriptor suppression from held credit.
struct HeldNativeCredit {
  std::atomic<unsigned> produced{};
  std::atomic<unsigned> consumed{};
  std::atomic<std::int64_t> consumed_at{};
};

class HeldNativeSource final : public Operator<> {
 public:
  HeldNativeSource(std::shared_ptr<HeldNativeCredit> state, int descriptor, bool finite = false)
      : state_(std::move(state)), descriptor_(descriptor), finite_(finite) {}
  void setup(OperatorSpec& spec) override {
    spec.output(output, "output");
    spec.readable_source(ready_, "ready");
    binding_.declare(spec, ready_, BindingSupply::kExternalRequired);
  }
  Contract contract() const override {
    auto result = Contract{}.trigger(OnReadable{ready_});
    if (finite_)
      result.complete_after(ComputeCalls{1U});
    return result;
  }
  expected<void, Error> compute(ExecutionContext&) override {
    char value{};
    if (read(descriptor_, &value, 1U) != 1)
      return make_unexpected(Error{ErrorCode::kReceiveError});
    state_->produced.fetch_add(1U, std::memory_order_relaxed);
    return output.emit(static_cast<unsigned>(value));
  }
  Output<unsigned> output;

 private:
  std::shared_ptr<HeldNativeCredit> state_;
  int descriptor_;
  bool finite_{};
  ReadableSource ready_;
  essential::FDReadinessBinding binding_{{.hangup = essential::FDHangupPolicy::kFail}};
};

class HeldNativeConsumer final : public Operator<> {
 public:
  explicit HeldNativeConsumer(std::shared_ptr<HeldNativeCredit> state) : state_(std::move(state)) {}
  void setup(OperatorSpec& spec) override { spec.input(input, "input").queue_depth(1U); }
  Contract contract() const override { return Contract{}.trigger(OnEach{input}); }
  expected<void, Error> compute(ExecutionContext&) override {
    if (!input.selected_sample())
      return make_unexpected(Error{ErrorCode::kProtocolError});
    state_->consumed.fetch_add(1U, std::memory_order_relaxed);
    state_->consumed_at.store(std::chrono::steady_clock::now().time_since_epoch().count(),
                              std::memory_order_release);
    return {};
  }
  Input<unsigned> input;

 private:
  std::shared_ptr<HeldNativeCredit> state_;
};

template <class Predicate>
bool wait_for_native_test(const Predicate& predicate) {
  const auto deadline = std::chrono::steady_clock::now() + 5s;
  while (!predicate()) {
    if (std::chrono::steady_clock::now() >= deadline)
      return false;
    std::this_thread::sleep_for(1ms);
  }
  return true;
}

class ReadableSocket {
 public:
  ReadableSocket() {
    if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0, descriptors_.data()) !=
        0)
      throw std::system_error(errno, std::generic_category());
  }
  ~ReadableSocket() {
    close(descriptors_[0]);
    close(descriptors_[1]);
  }
  ReadableSocket(const ReadableSocket&) = delete;
  ReadableSocket& operator=(const ReadableSocket&) = delete;
  int reader() const noexcept { return descriptors_[0]; }
  int writer() const noexcept { return descriptors_[1]; }

 private:
  std::array<int, 2U> descriptors_{};
};

struct ReadablePressureState {
  static constexpr std::array<unsigned char, 4U> kValues{11U, 22U, 33U, 44U};
  std::atomic<unsigned> consumed{};
  std::atomic<unsigned> received{};
  std::atomic_bool sink_entered{};
  std::atomic_bool backpressured{};
  std::atomic_bool release{};
  std::array<unsigned, kValues.size()> values{};
};

// The source owns retry: it peeks one scalar and consumes it only after the single local
// publication succeeds. A rejected emit cannot consume this socket byte or spend its value.
class PeekUntilPublished final : public Operator<> {
 public:
  PeekUntilPublished(std::shared_ptr<ReadablePressureState> state, int descriptor)
      : state_(std::move(state)), descriptor_(descriptor) {}
  void setup(OperatorSpec& spec) override {
    spec.output(output, "output");
    spec.readable_source(ready_, "ready");
    binding_.declare(spec, ready_, BindingSupply::kExternalRequired);
  }
  Contract contract() const override { return Contract{}.trigger(OnReadable{ready_}); }
  expected<void, Error> compute(ExecutionContext&) override {
    unsigned char value{};
    if (recv(descriptor_, &value, 1U, MSG_PEEK | MSG_DONTWAIT) != 1)
      return make_unexpected(Error{ErrorCode::kReceiveError});
    auto emitted = output.emit(static_cast<unsigned>(value));
    if (!emitted) {
      if (emitted.error().code != ErrorCode::kBackpressured)
        return emitted;
      if (state_->sink_entered.load(std::memory_order_acquire))
        state_->backpressured.store(true, std::memory_order_release);
      return {};
    }
    unsigned char consumed{};
    if (recv(descriptor_, &consumed, 1U, MSG_DONTWAIT) != 1 || consumed != value)
      return make_unexpected(Error{ErrorCode::kProtocolError});
    state_->consumed.fetch_add(1U, std::memory_order_release);
    return {};
  }
  Output<unsigned> output;

 private:
  std::shared_ptr<ReadablePressureState> state_;
  int descriptor_;
  ReadableSource ready_;
  essential::FDReadinessBinding binding_;
};

// A separate owner holds its first selected sample, filling the source's only output route.
class GatedPressureSink final : public Operator<> {
 public:
  explicit GatedPressureSink(std::shared_ptr<ReadablePressureState> state)
      : state_(std::move(state)) {}
  void setup(OperatorSpec& spec) override { spec.input(input, "input").queue_depth(1U); }
  Contract contract() const override { return Contract{}.trigger(OnEach{input}); }
  expected<void, Error> compute(ExecutionContext&) override {
    const auto sample = input.selected_sample();
    if (!sample)
      return make_unexpected(Error{ErrorCode::kReceiveError});
    const auto index = state_->received.load(std::memory_order_relaxed);
    if (index >= state_->values.size())
      return make_unexpected(Error{ErrorCode::kProtocolError});
    state_->values[index] = sample->data();
    if (index == 0U) {
      state_->sink_entered.store(true, std::memory_order_release);
      while (!state_->release.load(std::memory_order_acquire))
        std::this_thread::yield();
    }
    state_->received.fetch_add(1U, std::memory_order_release);
    return {};
  }
  Input<unsigned> input;

 private:
  std::shared_ptr<ReadablePressureState> state_;
};

// REQ: OPERATOR-077
// REQ: RUNTIME-106
TEST(NativeReadinessWait, ReadableScalarRetainsInputAcrossAuthoredBackpressureRetry) {
  const ReadableSocket socket;
  const auto state = std::make_shared<ReadablePressureState>();
  Graph graph{"readable-scalar-pressure"};
  const auto source = graph.op<PeekUntilPublished>("source", state, socket.reader());
  const auto sink = graph.op<GatedPressureSink>("sink", state);
  graph.add_flow(source->output, sink->input, ConnectionOptions{.queue_depth = 1U});
  graph.partition("source-owner").add(source);
  graph.partition("sink-owner").add(sink);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  RunBindings bindings;
  ASSERT_TRUE(essential::bind_fd(bindings,
                                 select_source<ReadableSource>(source, "ready"),
                                 essential::borrow_fd(socket.reader())));
  ASSERT_EQ(send(socket.writer(), state->kValues.data(), state->kValues.size(), MSG_DONTWAIT),
            static_cast<ssize_t>(state->kValues.size()));
  auto session = run_async(plan, std::move(bindings));
  struct ReleaseBeforeJoin {
    ReadablePressureState& state;
    ~ReleaseBeforeJoin() { state.release.store(true, std::memory_order_release); }
  };
  const ReleaseBeforeJoin release_before_join{*state};
  ASSERT_TRUE(
      wait_for_native_test([&] { return state->backpressured.load(std::memory_order_acquire); }));
  const auto accepted = state->consumed.load(std::memory_order_acquire);
  ASSERT_GT(accepted, 0U);
  ASSERT_LT(accepted, state->kValues.size());
  unsigned char retained{};
  ASSERT_EQ(recv(socket.reader(), &retained, 1U, MSG_PEEK | MSG_DONTWAIT), 1);
  EXPECT_EQ(retained, state->kValues[accepted]);
  EXPECT_EQ(state->received.load(), 0U);
  state->release.store(true, std::memory_order_release);
  ASSERT_TRUE(wait_for_native_test(
      [&] { return state->received.load(std::memory_order_acquire) == state->kValues.size(); }));
  session.request_stop();
  join_bounded(session);
  EXPECT_EQ(session.termination(), RunTermination::kStopped);
  EXPECT_EQ(state->consumed.load(), state->kValues.size());
  EXPECT_TRUE(std::ranges::equal(state->values, state->kValues));
  EXPECT_EQ(recv(socket.reader(), &retained, 1U, MSG_DONTWAIT), -1);
  EXPECT_EQ(errno, EAGAIN);
}

struct PendingNativeState {
  std::array<unsigned, 2U> computes{};
  std::shared_ptr<WaitPipe> pending;
  bool close_after_pending_compute{};
};

class PendingNativeReader final : public Operator<> {
 public:
  PendingNativeReader(std::shared_ptr<PendingNativeState> state, int descriptor, std::size_t index)
      : state_(std::move(state)), descriptor_(descriptor), index_(index) {}
  void setup(OperatorSpec& spec) override {
    spec.readable_source(ready_, "ready");
    binding_.declare(spec, ready_, BindingSupply::kExternalRequired);
  }
  Contract contract() const override { return Contract{}.trigger(OnReadable{ready_}); }
  expected<void, Error> compute(ExecutionContext&) override {
    ++state_->computes[index_];
    char value{};
    if (read(descriptor_, &value, 1U) != 1)
      return make_unexpected(Error{ErrorCode::kReceiveError});
    if (index_ == 0U) {
      if (!state_->close_after_pending_compute)
        state_->pending->close_writer();
      return {};
    }
    if (state_->close_after_pending_compute) {
      state_->pending->close_writer();
      return {};
    }
    // Bound the failing-original run if health was skipped and this candidate was dispatched.
    return make_unexpected(Error{ErrorCode::kFailure, "pending native source entered compute"});
  }

 private:
  std::shared_ptr<PendingNativeState> state_;
  int descriptor_;
  std::size_t index_;
  ReadableSource ready_;
  essential::FDReadinessBinding binding_{{.hangup = essential::FDHangupPolicy::kFail}};
};

// REQ: OPERATOR-089
// REQ: RUNTIME-106
TEST(NativeReadinessWait, FatalHangupIsObservedWhileGlobalOrSourceCreditIsHeld) {
  // Key setup: one owner holds both witnesses; first compute closes pending's writer.
  // Owner order: first (read, close pending) -> pending (must not enter compute).
  for (const bool global_bound : {false, true}) {
    SCOPED_TRACE(global_bound);
    const WaitPipe first;
    const auto state = std::make_shared<PendingNativeState>();
    state->pending = std::make_shared<WaitPipe>();
    const auto& pending = *state->pending;
    const auto counters = std::make_shared<detail::RuntimePhaseCounters>();
    Graph graph{"pending-native-health"};
    const auto one = graph.op<PendingNativeReader>("first", state, first.reader(), 0U);
    const auto two = graph.op<PendingNativeReader>("pending", state, pending.reader(), 1U);
    graph.partition("owner").include_all();
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    auto plan = compile(graph);
    ASSERT_TRUE(plan.ok()) << plan.json();
    plan = detail::RuntimeTestPlanAccess::with_phase_counters(plan, counters);
    RunBindings bindings;
    ASSERT_TRUE(essential::bind_fd(bindings,
                                   select_source<ReadableSource>(one, "ready"),
                                   essential::borrow_fd(first.reader())));
    ASSERT_TRUE(essential::bind_fd(bindings,
                                   select_source<ReadableSource>(two, "ready"),
                                   essential::borrow_fd(pending.reader())));
    // Both witnesses enter the real coordinator before its oldest candidate computes. That
    // first compute closes the pending source's peer without blocking their common owner.
    const std::size_t bytes = global_bound ? 2U : 1U;
    ASSERT_EQ(write(first.writer(), "ab", bytes), static_cast<ssize_t>(bytes));
    ASSERT_EQ(write(pending.writer(), "p", 1U), 1);
    auto session = run_async(plan, std::move(bindings));
    join_bounded(session);
    EXPECT_EQ(session.termination(), RunTermination::kFailed);
    // Key assertion: fail-fast health preempts the admitted unread witness.
    EXPECT_EQ(state->computes, (std::array{1U, 0U}));
    EXPECT_GT(counters->snapshot()[detail::RuntimePhaseCounters::index(
                  detail::RuntimePhaseCounter::kHeldCreditNativeHealthVisits)],
              0U);
    EXPECT_EQ(counters->snapshot()[detail::RuntimePhaseCounters::index(
                  detail::RuntimePhaseCounter::kHeldCreditConditionPollVisits)],
              0U);
    EXPECT_TRUE(std::ranges::any_of(session.diagnostics(), [](const auto& diagnostic) {
      return diagnostic.token == "RUNTIME_READINESS_BINDING_UNAVAILABLE" &&
             diagnostic.service == "readiness_poll" && diagnostic.detail &&
             diagnostic.detail->operator_path == "pending" &&
             diagnostic.detail->error.code == ErrorCode::kClosed;
    }));
    // The failing-original run must reach the intended admission guard. A successful health
    // prepass terminates before either guard, so these counters are red-path evidence only.
    if (state->computes[1] != 0U) {
      const auto skipped =
          global_bound ? detail::RuntimePhaseCounter::kReadinessPollSkippedByCoordinatorBound
                       : detail::RuntimePhaseCounter::kReadinessPollSkippedBySourceCredit;
      EXPECT_GT(counters->snapshot()[detail::RuntimePhaseCounters::index(skipped)], 0U);
    }
  }
}

// REQ: OPERATOR-089
// REQ: RUNTIME-106
TEST(NativeReadinessWait, FatalHangupAfterDispatchPreservesTheCompletedRead) {
  // Key setup: the same owner order now closes the writer only after pending has read its byte.
  const WaitPipe first;
  const auto state = std::make_shared<PendingNativeState>();
  state->pending = std::make_shared<WaitPipe>();
  state->close_after_pending_compute = true;
  Graph graph{"native-hangup-after-dispatch"};
  const auto one = graph.op<PendingNativeReader>("first", state, first.reader(), 0U);
  const auto two = graph.op<PendingNativeReader>("pending", state, state->pending->reader(), 1U);
  graph.partition("owner").include_all();
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  RunBindings bindings;
  ASSERT_TRUE(essential::bind_fd(
      bindings, select_source<ReadableSource>(one, "ready"), essential::borrow_fd(first.reader())));
  ASSERT_TRUE(essential::bind_fd(bindings,
                                 select_source<ReadableSource>(two, "ready"),
                                 essential::borrow_fd(state->pending->reader())));
  ASSERT_EQ(write(first.writer(), "a", 1U), 1);
  ASSERT_EQ(write(state->pending->writer(), "p", 1U), 1);
  auto session = run_async(plan, std::move(bindings));
  join_bounded(session);
  // Key assertion: observed failure cannot undo a compute that completed before the hangup.
  EXPECT_EQ(state->computes, (std::array{1U, 1U}));
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  EXPECT_TRUE(std::ranges::any_of(session.diagnostics(), [](const auto& diagnostic) {
    return diagnostic.detail && diagnostic.detail->operator_path == "pending" &&
           diagnostic.detail->error.code == ErrorCode::kClosed;
  }));
}

class CapacityHeldFdSource final : public Operator<> {
 public:
  CapacityHeldFdSource(std::shared_ptr<test::continuation_readiness::State> state, int descriptor)
      : state_(std::move(state)), descriptor_(descriptor) {}
  Output<std::uint32_t> output;
  void setup(OperatorSpec& spec) override {
    spec.readable_source(ready_, "ready").capacity(1U);
    binding_.declare(spec, ready_, BindingSupply::kExternalRequired);
    spec.output(output, "output");
  }
  Contract contract() const override { return Contract{}.trigger(OnReadable{ready_}); }
  expected<void, Error> compute(ExecutionContext&) override {
    char byte{};
    if (read(descriptor_, &byte, 1U) != 1)
      return make_unexpected(Error{ErrorCode::kReceiveError});
    return output.emit(state_->source_computes.fetch_add(1U, std::memory_order_release) + 1U);
  }

 private:
  std::shared_ptr<test::continuation_readiness::State> state_;
  int descriptor_;
  ReadableSource ready_;
  essential::FDReadinessBinding binding_{{.hangup = essential::FDHangupPolicy::kFail}};
};

// REQ: OPERATOR-089
// REQ: RUNTIME-106
// REQ: RUNTIME-114
// REQ: RUNTIME-116
TEST(NativeReadinessWait, FatalHealthWhileContinuationWaitsForCapacity) {
  namespace mixed = test::continuation_readiness;
  WaitPipe pipe;
  const auto state = std::make_shared<mixed::State>();
  Graph graph{"continuation-fd-health"};
  const auto owner =
      graph.embed<mixed::Owner<CapacityHeldFdSource, int>>("pipeline", state, pipe.reader());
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
  const auto selector = select_source<ReadableSource>(*owner->source, "ready");
  const auto source_id = detail::SourceSelectorAccess::resolve(plan, selector);
  ASSERT_TRUE(source_id);
  const auto identifies_source = [&](const auto& row) {
    return row.name == "ready" && row.kind == ReadinessSourceKind::kReadable &&
           row.binding.family == ReadinessBindingFamily::kFD && row.source_id == *source_id;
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
  RunBindings bindings;
  ASSERT_TRUE(essential::bind_fd(bindings, selector, essential::borrow_fd(pipe.reader())));
  ASSERT_EQ(write(pipe.writer(), "a", 1U), 1);
  auto session = run_async(plan, std::move(bindings));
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
  ASSERT_EQ(write(pipe.writer(), "b", 1U), 1);
  ASSERT_TRUE(state->scan());
  // A real wait on the source owner with its active native FD withheld proves the second
  // witness holds its sole credit behind the drain fence. The sink is still on another owner.
  ASSERT_TRUE(mixed::await([&] { return withheld_waits() > before; }));
  ASSERT_EQ(state->source_computes.load(), 1U);
  ASSERT_EQ(state->inputs.load(), 1U);
  const auto turns = state->turns.load();
  pipe.close_writer();
  // Failure may close the probe before this post; either order must expose the same cause.
  static_cast<void>(state->wake());
  const auto failed = [&] {
    return std::ranges::any_of(session.diagnostics(), [&](const auto& diagnostic) {
      return diagnostic.token == "RUNTIME_READINESS_BINDING_UNAVAILABLE" &&
             diagnostic.service == "readiness_poll" && diagnostic.source.vertex == source->owner &&
             diagnostic.detail &&
             diagnostic.detail->operator_path == diagnostic_owner->operator_path &&
             diagnostic.detail->error.code == ErrorCode::kClosed;
    });
  };
  ASSERT_TRUE(mixed::await(failed));
  EXPECT_FALSE(state->released.load());
  EXPECT_EQ(state->source_computes.load(), 1U);
  EXPECT_EQ(state->inputs.load(), 1U);
  EXPECT_EQ(state->turns.load(), turns);
  EXPECT_EQ(state->starts.load(), 1U);
  state->release();
  join_bounded(session);
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  char unread{};
  EXPECT_EQ(read(pipe.reader(), &unread, 1U), 1);
  EXPECT_EQ(unread, 'b');
}

struct HeldConditionState {
  std::atomic<bool> value{true};
  std::atomic<unsigned> samples{};
  std::atomic<unsigned> computes{};
  unsigned samples_at_first_compute{};
};

class HeldConditionDriver final : public Operator<> {
 public:
  HeldConditionDriver(std::shared_ptr<HeldConditionState> state, int descriptor, bool value)
      : state_(std::move(state)), descriptor_(descriptor), value_(value) {}
  void setup(OperatorSpec& spec) override {
    spec.readable_source(ready_, "ready");
    binding_.declare(spec, ready_, BindingSupply::kExternalRequired);
  }
  Contract contract() const override { return Contract{}.trigger(OnReadable{ready_}); }
  expected<void, Error> compute(ExecutionContext&) override {
    char value{};
    if (read(descriptor_, &value, 1U) != 1)
      return make_unexpected(Error{ErrorCode::kReceiveError});
    state_->value.store(value_, std::memory_order_release);
    return {};
  }

 private:
  std::shared_ptr<HeldConditionState> state_;
  int descriptor_;
  bool value_;
  ReadableSource ready_;
  essential::FDReadinessBinding binding_;
};

class HeldConditionObserver final : public Operator<> {
 public:
  HeldConditionObserver(std::shared_ptr<HeldConditionState> state, ConditionFiring firing)
      : state_(std::move(state)), firing_(firing) {}
  Contract contract() const override {
    return Contract{}.trigger(
        OnCondition{condition("ready",
                              &HeldConditionObserver::ready,
                              {.poll_period = 1ns, .invocation_budget = 500ms}),
                    firing_});
  }
  expected<void, Error> compute(ExecutionContext& context) override {
    if (state_->computes.fetch_add(1U, std::memory_order_relaxed) == 0U)
      state_->samples_at_first_compute = state_->samples.load();
    else
      context.request_completion();
    state_->value.store(false, std::memory_order_release);
    return {};
  }

 private:
  bool ready() const noexcept {
    state_->samples.fetch_add(1U, std::memory_order_relaxed);
    return state_->value.load(std::memory_order_acquire);
  }
  std::shared_ptr<HeldConditionState> state_;
  ConditionFiring firing_;
};

// REQ: OPERATOR-086
TEST(NativeReadinessWait, RisingConditionRearmsWhileItsWitnessIsHeldButLevelDoesNotSample) {
  // Key setup: first -> second -> condition share one owner; the drivers toggle false/true.
  for (const auto firing : {ConditionFiring::kRisingEdge, ConditionFiring::kLevelTriggered}) {
    SCOPED_TRACE(static_cast<int>(firing));
    const WaitPipe first;
    const WaitPipe second;
    const auto state = std::make_shared<HeldConditionState>();
    Graph graph{"held-condition-edge"};
    const auto one = graph.op<HeldConditionDriver>("a_first", state, first.reader(), false);
    const auto two = graph.op<HeldConditionDriver>("b_second", state, second.reader(), true);
    graph.op<HeldConditionObserver>("z_condition", state, firing);
    graph.partition("owner").include_all();
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    auto plan = compile(graph);
    ASSERT_TRUE(plan.ok()) << plan.json();
    const auto counters = std::make_shared<detail::RuntimePhaseCounters>();
    plan = detail::RuntimeTestPlanAccess::with_phase_counters(plan, counters);
    RunBindings bindings;
    ASSERT_TRUE(essential::bind_fd(bindings,
                                   select_source<ReadableSource>(one, "ready"),
                                   essential::borrow_fd(first.reader())));
    ASSERT_TRUE(essential::bind_fd(bindings,
                                   select_source<ReadableSource>(two, "ready"),
                                   essential::borrow_fd(second.reader())));
    ASSERT_EQ(write(first.writer(), "a", 1U), 1);
    ASSERT_EQ(write(second.writer(), "b", 1U), 1);
    // All three witnesses enter together. The first two computes supply false then true while
    // the Condition witness remains pending, without blocking or adding a timed wake for it.
    auto session = run_async(plan, std::move(bindings));
    ASSERT_TRUE(wait_for_native_test(
        [&] { return state->computes.load() >= 2U || state->samples.load() >= 8U; }));
    if (state->computes.load() < 2U)
      session.request_stop();
    join_bounded(session);
    const bool rising = firing == ConditionFiring::kRisingEdge;
    // Key assertion: only rising Conditions receive held-credit poll visits; samples stay distinct.
    const auto visits = counters->snapshot()[detail::RuntimePhaseCounters::index(
        detail::RuntimePhaseCounter::kHeldCreditConditionPollVisits)];
    EXPECT_EQ(visits != 0U, rising);
    EXPECT_EQ(state->computes.load(), rising ? 2U : 1U);
    EXPECT_EQ(state->samples_at_first_compute, rising ? 3U : 1U);
    EXPECT_TRUE(session.diagnostics().empty());
  }
}

// REQ: OPERATOR-086
// REQ: RUNTIME-106
TEST(NativeReadinessWait, SleepingConditionKeepsLongParkAndItsSamplingDeadline) {
  for (const auto period :
       {25ms, 100ms, std::chrono::duration_cast<std::chrono::milliseconds>(1h)}) {
    SCOPED_TRACE(period.count());
    const WaitPipe pipe;
    const auto samples = std::make_shared<std::atomic<unsigned>>();
    Graph graph{"condition-native-long-park"};
    const auto reader =
        graph.op<WaitReader>("native", std::make_shared<WaitReadState>(), pipe.reader(), 0U);
    graph.op<IdleWaitCondition>("condition", samples, period);
    graph.partition("owner").include_all();
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    auto plan = compile(graph);
    ASSERT_TRUE(plan.ok()) << plan.json();
    RunBindings bindings;
    ASSERT_TRUE(essential::bind_fd(bindings,
                                   select_source<ReadableSource>(reader, "ready"),
                                   essential::borrow_fd(pipe.reader())));
    const auto waits = std::make_shared<test::NativeWaitProbe>();
    const auto counters = std::make_shared<detail::RuntimePhaseCounters>();
    plan = detail::RuntimeTestPlanAccess::with_external_wait_observer(plan, waits);
    plan = detail::RuntimeTestPlanAccess::with_phase_counters(plan, counters);
    auto session = run_async(plan, std::move(bindings));
    ASSERT_TRUE(wait_for_native_test(
        [&] { return waits->recorded() != 0U && (period != 25ms || samples->load() >= 2U); }));
    // Single-owner sessions use global phase counters, not partition-owner accounting slots.
    const auto before = counters->snapshot();
    const auto quiet_start = std::chrono::steady_clock::now();
    std::this_thread::sleep_for(210ms);
    const auto quiet_elapsed = std::chrono::steady_clock::now() - quiet_start;
    const auto after = counters->snapshot();
    const auto calls =
        after[detail::RuntimePhaseCounters::index(detail::RuntimePhaseCounter::kWaitCalls)] -
        before[detail::RuntimePhaseCounters::index(detail::RuntimePhaseCounter::kWaitCalls)];
    EXPECT_LE(calls, static_cast<std::uint64_t>(quiet_elapsed / 20ms) + 4U);
    session.request_stop();
    join_bounded(session);
    EXPECT_GE(samples->load(), 1U);
    EXPECT_EQ(counters->snapshot()[detail::RuntimePhaseCounters::index(
                  detail::RuntimePhaseCounter::kHeldCreditNativeHealthVisits)],
              0U);
    EXPECT_EQ(counters->snapshot()[detail::RuntimePhaseCounters::index(
                  detail::RuntimePhaseCounter::kHeldCreditConditionPollVisits)],
              0U);
    // The ordinary 100-ms maintenance cap remains; this excludes the erroneous 1-ms fallback.
    EXPECT_GT(waits->count_if([&](const auto& row) {
      return !row.returned && row.deadline - row.submitted_at > 10ms;
    }),
              0U);
    if (period == 25ms) {
      EXPECT_GT(waits->count_if([&](const auto& row) {
        const auto duration = row.deadline - row.submitted_at;
        return !row.returned && duration > 10ms && duration <= 25ms;
      }),
                0U);
    }
  }
}

// REQ: RUNTIME-106
TEST(NativeReadinessWait, ClosedNativeSourceDoesNotShortenAnotherSourcesIdleWait) {
  const WaitPipe finite;
  const WaitPipe quiet;
  const auto state = std::make_shared<HeldNativeCredit>();
  Graph graph{"closed-native-long-park"};
  const auto producer = graph.op<HeldNativeSource>("finite", state, finite.reader(), true);
  const auto consumer = graph.op<HeldNativeConsumer>("consumer", state);
  const auto idle =
      graph.op<WaitReader>("idle", std::make_shared<WaitReadState>(), quiet.reader(), 0U);
  graph.add_flow(producer->output, consumer->input, ConnectionOptions{.queue_depth = 1U});
  graph.partition("owner").include_all();
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  RunBindings bindings;
  ASSERT_TRUE(essential::bind_fd(bindings,
                                 select_source<ReadableSource>(producer, "ready"),
                                 essential::borrow_fd(finite.reader())));
  const auto idle_selector = select_source<ReadableSource>(idle, "ready");
  ASSERT_TRUE(essential::bind_fd(bindings, idle_selector, essential::borrow_fd(quiet.reader())));
  const int idle_fd = essential::detail::FdReadinessTestAccess::descriptor(bindings, idle_selector);
  const auto waits = std::make_shared<test::NativeWaitProbe>();
  plan = detail::RuntimeTestPlanAccess::with_external_wait_observer(plan, waits);
  ASSERT_EQ(write(finite.writer(), "a", 1U), 1);
  auto session = run_async(plan, std::move(bindings));
  const auto closed_inventory = [&](const auto& row) {
    const auto consumed_at = state->consumed_at.load(std::memory_order_acquire);
    if (row.returned || row.count != 3U || consumed_at == 0 ||
        row.submitted_at.time_since_epoch().count() <= consumed_at)
      return false;
    const auto native = std::span{row.descriptors}.subspan(1U, 2U);
    return std::ranges::any_of(native, [&](const auto& slot) { return slot.fd == idle_fd; }) &&
           std::ranges::any_of(native, [](const auto& slot) { return slot.fd < 0; });
  };
  ASSERT_TRUE(wait_for_native_test([&] {
    return waits->count_if([&](const auto& row) {
      return closed_inventory(row) && row.deadline - row.submitted_at > 10ms;
    }) != 0U ||
           waits->count_if(closed_inventory) >= 32U;
  }));
  session.request_stop();
  join_bounded(session);
  EXPECT_EQ(state->produced.load(), 1U);
  EXPECT_EQ(state->consumed.load(), 1U);
  EXPECT_GT(waits->count_if([&](const auto& row) {
    return closed_inventory(row) && row.deadline - row.submitted_at > 10ms;
  }),
            0U);
}

}  // namespace
}  // namespace holoscan
