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
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <system_error>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <holoscan/core/compile.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/essential/fd_run_bindings.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include "compiler/execution_plan_state.hpp"
#include "essential/fd_readiness_internal.hpp"
#include "native_wait_probe.hpp"
#include "runtime/runtime_channel_binding_test_access.hpp"
#include "runtime/runtime_phase_counters.hpp"
#include "runtime/runtime_test_access.hpp"
#include "runtime_test_graph.hpp"

namespace holoscan {
namespace {
using namespace std::chrono_literals;
using Phase = detail::RuntimePhaseCounter;
using Partition = detail::RuntimePartitionCounter;

class RegimePipe {
 public:
  RegimePipe() {
    if (::pipe2(fds_.data(), O_NONBLOCK | O_CLOEXEC) != 0)
      throw std::system_error(errno, std::generic_category());
  }
  ~RegimePipe() {
    ::close(fds_[0]);
    ::close(fds_[1]);
  }
  RegimePipe(const RegimePipe&) = delete;
  RegimePipe& operator=(const RegimePipe&) = delete;
  int reader() const noexcept { return fds_[0]; }
  bool publish() const noexcept {
    const char value = 'x';
    return ::write(fds_[1], &value, 1U) == 1;
  }

 private:
  std::array<int, 2U> fds_{};
};

struct RegimeReadState {
  std::atomic<unsigned> computes{};
  char value{};
  bool complete{};
};

// This fixture consumes only the pipe byte; the separate tests add their own Channel topology.
class RegimeReader final : public Operator<> {
 public:
  RegimeReader(int descriptor, std::shared_ptr<RegimeReadState> state)
      : descriptor_(descriptor), state_(std::move(state)) {}
  void setup(OperatorSpec& spec) override {
    spec.readable_source(ready_, "ready");
    binding_.declare(spec, ready_, BindingSupply::kExternalRequired);
  }
  Contract contract() const override { return Contract{}.trigger(OnReadable{ready_}); }
  expected<void, Error> compute(ExecutionContext& context) override {
    if (::read(descriptor_, &state_->value, 1U) != 1)
      return make_unexpected(Error{ErrorCode::kFailure});
    state_->computes.fetch_add(1U, std::memory_order_release);
    if (state_->complete)
      context.request_completion();
    return {};
  }

 private:
  int descriptor_;
  std::shared_ptr<RegimeReadState> state_;
  ReadableSource ready_;
  essential::FDReadinessBinding binding_;
};

// Observes real submissions/results only. Stimulus stays on the independent test thread.
class RegimeWaitProbe final : public test::NativeWaitProbe {
 public:
  explicit RegimeWaitProbe(int descriptor) : descriptor_(descriptor) {}
  std::atomic<std::uint32_t> owner{std::numeric_limits<std::uint32_t>::max()};
  std::atomic<unsigned> submissions{};
  std::atomic<unsigned> quiet_returns{};
  std::atomic<unsigned> readable_returns{};

  bool contains(std::span<const pollfd> descriptors) const noexcept {
    return descriptors.size() > 1U &&
           std::ranges::any_of(descriptors.subspan(1U),
                               [&](const auto& slot) { return slot.fd == descriptor_; });
  }
  std::size_t short_requests() const {
    return count_if([&](const auto& row) {
      return !row.returned && contains(std::span{row.descriptors}.first(row.count)) &&
             row.deadline - row.submitted_at <= 1ms;
    });
  }
  std::size_t long_requests() const {
    return count_if([&](const auto& row) {
      const auto requested = row.deadline - row.submitted_at;
      return !row.returned && contains(std::span{row.descriptors}.first(row.count)) &&
             requested > 10ms && requested <= 100ms;
    });
  }

 private:
  void before_wait(std::uint32_t index, std::span<const pollfd> descriptors) noexcept override {
    if (contains(descriptors)) {
      owner.store(index, std::memory_order_release);
      submissions.fetch_add(1U, std::memory_order_release);
    }
  }
  void after_wait(std::uint32_t, std::span<const pollfd> descriptors, int result,
                  int) noexcept override {
    if (!contains(descriptors))
      return;
    if (result == 0)
      quiet_returns.fetch_add(1U, std::memory_order_release);
    if (result > 0 && std::ranges::any_of(descriptors.subspan(1U), [&](const auto& slot) {
          return slot.fd == descriptor_ && (slot.revents & POLLIN) != 0;
        }))
      readable_returns.fetch_add(1U, std::memory_order_release);
  }
  int descriptor_;
};

template <class Predicate>
bool await_regime(RunSession& session, Predicate predicate) {
  const auto deadline = std::chrono::steady_clock::now() + 5s;
  while (!predicate() && session.is_running() && std::chrono::steady_clock::now() < deadline)
    std::this_thread::sleep_for(1ms);
  return predicate();
}

// Cleanup also runs after a fatal assertion; no fixture leaves a live owner behind.
struct StopRegimeSession {
  RunSession& session;
  ~StopRegimeSession() {
    session.request_stop();
    session.wait();
  }
};

std::uint64_t phase(const detail::RuntimePhaseCounters& counters, Phase counter) {
  return counters.snapshot()[detail::RuntimePhaseCounters::index(counter)];
}
std::uint64_t partition(const detail::RuntimePhaseCounters& counters, std::uint32_t owner,
                        Partition counter) {
  return owner < detail::kRuntimePartitionAccountingLimit
             ? counters.partition_snapshot()[owner][detail::RuntimePhaseCounters::index(counter)]
             : 0U;
}

// Check the frozen cover before using owner counters: one local owner has no accounting slot.
bool has_two_owner_cover(const ExecutionPlan& plan, const std::vector<std::string>& owner_members,
                         const std::string& other_name,
                         const std::vector<std::string>& other_members) {
  const auto state = detail::ExecutionPlanAccess::retain(plan);
  if (!state || state->partition_runners.size() != 2U || plan.execution_partitions().size() != 2U)
    return false;
  bool owner_seen = false;
  bool other_seen = false;
  for (const auto& part : plan.execution_partitions()) {
    if (part.authored_name == "owner") {
      owner_seen = std::ranges::is_permutation(part.operator_paths, owner_members);
    } else if (part.authored_name == other_name) {
      other_seen = std::ranges::is_permutation(part.operator_paths, other_members);
    } else {
      return false;
    }
  }
  return owner_seen && other_seen;
}

// REQ: RUNTIME-106
// REQ: RUNTIME-087
TEST(NativeWaitRegimes, QuietSleepingFdLongParksThenObservesControllerPipeWrite) {
  // Key setup: two independent sleeping FD owners give the target a partition accounting slot.
  // Neither pipe starts readable; the peer stays quiet throughout this test.
  const RegimePipe pipe;
  const RegimePipe peer_pipe;
  const auto state = std::make_shared<RegimeReadState>();
  const auto peer = std::make_shared<RegimeReadState>();
  state->complete = true;
  Graph graph{"native-quiet-wait-regime"};
  const auto reader = graph.op<RegimeReader>("reader", pipe.reader(), state);
  const auto other = graph.op<RegimeReader>("peer", peer_pipe.reader(), peer);
  graph.partition("owner").add(reader);
  graph.partition("peer").add(other);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  CompileOptions options;
  const ThreadPlacement sleeping{.wake_mode = WakeMode::kSleepingWaitset};
  options.deployment.bind_thread_placement("owner", sleeping)
      .bind_thread_placement("peer", sleeping);
  auto plan = compile(graph, options);
  ASSERT_TRUE(plan.ok()) << plan.json();
  ASSERT_TRUE(has_two_owner_cover(plan, {"reader"}, "peer", {"peer"})) << plan.json();
  RunBindings bindings;
  const auto selected = select_source<ReadableSource>(reader, "ready");
  ASSERT_TRUE(essential::bind_fd(bindings, selected, essential::borrow_fd(pipe.reader())));
  ASSERT_TRUE(essential::bind_fd(bindings,
                                 select_source<ReadableSource>(other, "ready"),
                                 essential::borrow_fd(peer_pipe.reader())));
  const auto waits = std::make_shared<RegimeWaitProbe>(
      essential::detail::FdReadinessTestAccess::descriptor(bindings, selected));
  const auto counters = std::make_shared<detail::RuntimePhaseCounters>();
  plan = detail::RuntimeTestPlanAccess::with_external_wait_observer(plan, waits);
  plan = detail::RuntimeTestPlanAccess::with_phase_counters(plan, counters);
  auto session = run_async(plan, std::move(bindings));
  const StopRegimeSession cleanup{session};
  ASSERT_TRUE(await_regime(session, [&] { return waits->quiet_returns.load() != 0U; }));
  const auto submitted = waits->submissions.load();
  ASSERT_TRUE(await_regime(session, [&] { return waits->submissions.load() > submitted; }));
  EXPECT_EQ(state->computes.load(), 0U);
  // Independent controller stimulus follows a quiet timeout and a later real wait submission.
  // The observer is not a scheduler/kernel-entry timestamp and performs no publication itself.
  ASSERT_TRUE(pipe.publish());
  ASSERT_TRUE(session.wait_for(5s));
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
  EXPECT_TRUE(session.diagnostics().empty());
  EXPECT_EQ(state->computes.load(), 1U);
  EXPECT_EQ(state->value, 'x');
  EXPECT_EQ(peer->computes.load(), 0U);
  EXPECT_GT(waits->readable_returns.load(), 0U);
  // Key assertion: owner accounting and broad submitted deadlines prove the long regime.
  // Cap returns here include the ordinary 100-ms maintenance watchdog; they are not 1-ms proof.
  const auto owner = waits->owner.load();
  ASSERT_LT(owner, detail::kRuntimePartitionAccountingLimit);
  EXPECT_GT(partition(*counters, owner, Partition::kLongParks), 0U);
  EXPECT_GT(partition(*counters, owner, Partition::kCapReturns), 0U);
  EXPECT_GT(waits->long_requests(), 0U);
  EXPECT_GT(phase(*counters, Phase::kWaitCalls), 0U);
  EXPECT_FALSE(waits->overflowed());
}

// Select this complete instance as one owner: its sink and quiet FD are independent roots.
// Keeping the producer outside it prevents the producer's clock from explaining short waits.
template <class Sink, class... Arguments>
class RegimeOwnerGraph final : public Graph {
 public:
  RegimeOwnerGraph(int descriptor, std::shared_ptr<RegimeReadState> quiet, Arguments... arguments)
      : descriptor_(descriptor), quiet_(std::move(quiet)), arguments_(std::move(arguments)...) {}
  const OperatorHandle<Sink>& sink() const { return sink_.value(); }
  const OperatorHandle<RegimeReader>& reader() const { return reader_.value(); }
  ClockKey timeline() const { return timeline_; }
  Input<std::uint32_t> anchor{"anchor_input"};
  Input<std::uint32_t> windowed{"windowed_input"};
  Input<std::uint64_t> data{"data_input"};

 protected:
  void compose() override {
    sink_ = std::apply([&](const auto&... arguments) { return op<Sink>("sink", arguments...); },
                       arguments_);
    // Parent flows use graph boundary aliases; inner Operator ports belong to this Graph.
    if constexpr (std::is_same_v<Sink, test::RuntimeWindowChannelSinkOperator>) {
      export_input(anchor, sink_.value()->anchor);
      export_input(windowed, sink_.value()->windowed);
    } else {
      export_input(data, sink_.value()->data);
    }
    reader_ = op<RegimeReader>("quiet", descriptor_, quiet_);
    timeline_ = import_clock("timeline");
    set_default_clock(timeline_);
  }

 private:
  int descriptor_;
  std::shared_ptr<RegimeReadState> quiet_;
  std::tuple<Arguments...> arguments_;
  std::optional<OperatorHandle<Sink>> sink_;
  std::optional<OperatorHandle<RegimeReader>> reader_;
  ClockKey timeline_;
};

// REQ: RUNTIME-106
// REQ: RUNTIME-087
TEST(NativeWaitRegimes, QuietFdDoesNotHideAnActualWindowTimeout) {
  // Topology: existing scripted Channel source -> bracketed-window sink; the sink shares its
  // sleeping owner with an empty FD. The source omits the final lookahead required to close it.
  test::RuntimeWindowChannelProbeState::reset(test::RuntimeWindowChannelScript::kTimeoutClose);
  const RegimePipe pipe;
  const auto quiet = std::make_shared<RegimeReadState>();
  Graph graph{"native-window-wait-regime"};
  const auto source = graph.op<test::RuntimeWindowChannelSourceOperator>("source");
  const auto owner_graph = graph.embed<RegimeOwnerGraph<test::RuntimeWindowChannelSinkOperator>>(
      "owner_graph", pipe.reader(), quiet);
  const auto& reader = owner_graph->reader();
  graph.add_flow(source->anchor, owner_graph->anchor, ConnectionOptions{.queue_depth = 8U});
  graph.add_flow(source->windowed, owner_graph->windowed, ConnectionOptions{.queue_depth = 16U});
  graph.partition("producer").add(source);
  graph.partition("owner").add(owner_graph);
  const auto clock = graph.add_clock<RealtimeClock>("clock");
  graph.set_default_clock(clock);
  graph.bind_clock(owner_graph, owner_graph->timeline(), clock);
  CompileOptions options;
  const ThreadPlacement sleeping{.wake_mode = WakeMode::kSleepingWaitset};
  options.deployment.bind_thread_placement("owner", sleeping)
      .bind_thread_placement("producer", sleeping);
  auto plan = compile(graph, options);
  ASSERT_TRUE(plan.ok()) << plan.json();
  ASSERT_TRUE(
      has_two_owner_cover(plan, {"owner_graph/sink", "owner_graph/quiet"}, "producer", {"source"}))
      << plan.json();
  RunBindings bindings;
  const auto selected = select_source<ReadableSource>(reader, "ready");
  ASSERT_TRUE(essential::bind_fd(bindings, selected, essential::borrow_fd(pipe.reader())));
  const auto waits = std::make_shared<RegimeWaitProbe>(
      essential::detail::FdReadinessTestAccess::descriptor(bindings, selected));
  const auto counters = std::make_shared<detail::RuntimePhaseCounters>();
  plan = detail::RuntimeTestPlanAccess::with_external_wait_observer(plan, waits);
  plan = detail::RuntimeTestPlanAccess::with_phase_counters(plan, counters);
  auto session = run_async(plan, std::move(bindings));
  const StopRegimeSession cleanup{session};
  ASSERT_TRUE(await_regime(session, [&] {
    return test::RuntimeWindowChannelProbeState::compute_count.load() != 0U &&
           waits->quiet_returns.load() >= 2U;
  }));
  session.request_stop();
  session.wait();
  // Key assertion: the real window closes through timeout/default without any FD event.
  EXPECT_TRUE(session.diagnostics().empty());
  EXPECT_EQ(test::RuntimeWindowChannelProbeState::selection_state.load(), InputState::kSafeDefault);
  EXPECT_EQ(test::RuntimeWindowChannelProbeState::selection_reason.load(),
            SelectionReason::kWindowTimeout);
  EXPECT_EQ(test::RuntimeWindowChannelProbeState::batch_size.load(), 0U);
  EXPECT_EQ(quiet->computes.load(), 0U);
  EXPECT_EQ(waits->readable_returns.load(), 0U);
  const auto owner = waits->owner.load();
  ASSERT_LT(owner, detail::kRuntimePartitionAccountingLimit);
  EXPECT_EQ(partition(*counters, owner, Partition::kLongParks), 0U);
  EXPECT_GT(partition(*counters, owner, Partition::kCapReturns), 0U);
  EXPECT_GT(waits->short_requests(), 0U);
}

struct RefillRegimeState {
  std::atomic<detail::RuntimeChannelSession*> channels{};
  std::atomic<unsigned> publish_limit{2U};
  std::atomic<unsigned> successful_publications{};
  std::atomic<bool> release_refill{};
  std::atomic<unsigned> computes{};
  PortId input;
  std::vector<std::uint64_t> selected;
};

// This existing test seam limits real freshness admission; it does not set owner wait flags.
class RefillRegimeControl final : public detail::RuntimeChannelSessionBindTestControl {
 public:
  explicit RefillRegimeControl(std::shared_ptr<RefillRegimeState> state)
      : state_(std::move(state)) {}
  expected<void, Error> bind(detail::RuntimeChannelSession& session) noexcept override {
    state_->channels.store(&session, std::memory_order_release);
    return {};
  }
  std::size_t freshness_refill_credit(std::size_t credit) noexcept override {
    return state_->release_refill.load(std::memory_order_acquire) ? credit : 0U;
  }

 private:
  std::shared_ptr<RefillRegimeState> state_;
};

class RefillRegimeSource final : public Operator<> {
 public:
  explicit RefillRegimeSource(std::shared_ptr<RefillRegimeState> state)
      : state_(std::move(state)) {}
  void setup(OperatorSpec& spec) override { spec.output(output, "output"); }
  Contract contract() const override { return Contract{}.trigger(OnClock{.period = 1ms}); }
  expected<void, Error> compute(ExecutionContext& context) override {
    if (published_ >= state_->publish_limit.load(std::memory_order_acquire))
      return {};
    ++published_;
    const auto emitted = output.emit(Sample<std::uint64_t>{
        published_,
        SampleMetadata{.capture_timestamp_ns = static_cast<std::int64_t>(published_),
                       .source_clock_id = context.activation_time().clock_id}});
    if (emitted)
      state_->successful_publications.store(static_cast<unsigned>(published_),
                                            std::memory_order_release);
    return emitted;
  }
  Output<std::uint64_t> output;

 private:
  std::shared_ptr<RefillRegimeState> state_;
  std::uint64_t published_{};
};

class RefillRegimeConsumer final : public Operator<> {
 public:
  RefillRegimeConsumer(int descriptor, std::shared_ptr<RefillRegimeState> state)
      : descriptor_(descriptor), state_(std::move(state)) {}
  void setup(OperatorSpec& spec) override {
    spec.input(data, "data").queue_depth(2U);
    spec.readable_source(ready_, "ready");
    binding_.declare(spec, ready_, BindingSupply::kExternalRequired);
  }
  Contract contract() const override {
    return Contract{}.trigger(OnReadable{ready_}).input(data, DrainAll{});
  }
  expected<void, Error> compute(ExecutionContext&) override {
    char value{};
    if (::read(descriptor_, &value, 1U) != 1 || value != 'x')
      return make_unexpected(Error{ErrorCode::kFailure});
    auto batch = data.selected_batch();
    if (!batch)
      return make_unexpected(batch.error());
    for (const auto& sample : *batch)
      state_->selected.push_back(sample.data);
    state_->computes.fetch_add(1U, std::memory_order_release);
    return {};
  }
  Input<std::uint64_t> data;

 private:
  int descriptor_;
  std::shared_ptr<RefillRegimeState> state_;
  ReadableSource ready_;
  essential::FDReadinessBinding binding_;
};

// REQ: RUNTIME-106
// REQ: RUNTIME-087
// REQ: CHAN-128
TEST(NativeWaitRegimes, QuietFdRetainsFallbackAcrossRealFreshnessDeferralAndIncompleteRecovery) {
  // Key setup: producer -> depth-two drop-oldest DrainAll consumer. A separate quiet FD shares
  // the consumer owner and remains waitable while the consumer's own readiness credit is held.
  const RegimePipe trigger;
  const RegimePipe quiet_pipe;
  const auto state = std::make_shared<RefillRegimeState>();
  const auto quiet = std::make_shared<RegimeReadState>();
  Graph graph{"native-freshness-wait-regime"};
  const auto source = graph.op<RefillRegimeSource>("source", state);
  const auto owner_graph =
      graph.embed<RegimeOwnerGraph<RefillRegimeConsumer, int, std::shared_ptr<RefillRegimeState>>>(
          "owner_graph", quiet_pipe.reader(), quiet, trigger.reader(), state);
  const auto& sink = owner_graph->sink();
  const auto& reader = owner_graph->reader();
  graph.add_flow(source->output,
                 owner_graph->data,
                 ConnectionOptions{.queue_policy = QueuePolicy::kDropOldest, .queue_depth = 2U});
  graph.partition("producer").add(source);
  graph.partition("owner").add(owner_graph);
  const auto clock = graph.add_clock<RealtimeClock>("clock");
  graph.set_default_clock(clock);
  graph.bind_clock(owner_graph, owner_graph->timeline(), clock);
  CompileOptions options;
  const ThreadPlacement sleeping{.wake_mode = WakeMode::kSleepingWaitset};
  options.deployment.bind_thread_placement("owner", sleeping)
      .bind_thread_placement("producer", sleeping);
  auto plan = compile(graph, options);
  ASSERT_TRUE(plan.ok()) << plan.json();
  ASSERT_TRUE(
      has_two_owner_cover(plan, {"owner_graph/sink", "owner_graph/quiet"}, "producer", {"source"}))
      << plan.json();
  const auto input = std::ranges::find_if(plan.ports(), [](const auto& port) {
    return port.owner_kind == PortOwnerKind::kOperator && port.local_name == "data" &&
           port.direction == PortDirection::kInput;
  });
  ASSERT_NE(input, plan.ports().end());
  state->input = input->id;
  RunBindings bindings;
  ASSERT_TRUE(essential::bind_fd(bindings,
                                 select_source<ReadableSource>(sink, "ready"),
                                 essential::borrow_fd(trigger.reader())));
  const auto selected = select_source<ReadableSource>(reader, "ready");
  ASSERT_TRUE(essential::bind_fd(bindings, selected, essential::borrow_fd(quiet_pipe.reader())));
  const auto waits = std::make_shared<RegimeWaitProbe>(
      essential::detail::FdReadinessTestAccess::descriptor(bindings, selected));
  const auto counters = std::make_shared<detail::RuntimePhaseCounters>();
  const auto incomplete = std::make_shared<detail::RuntimeChannelIncompletePollTestControl>(0U);
  plan = detail::RuntimeTestPlanAccess::with_channel_session_bind_test_control(
      plan, std::make_shared<RefillRegimeControl>(state));
  plan = detail::RuntimeTestPlanAccess::with_channel_incomplete_poll_test_control(plan, incomplete);
  plan = detail::RuntimeTestPlanAccess::with_external_wait_observer(plan, waits);
  plan = detail::RuntimeTestPlanAccess::with_phase_counters(plan, counters);
  auto session = run_async(plan, std::move(bindings));
  const StopRegimeSession cleanup{session};
  const auto inventory_matches = [&](auto predicate) {
    auto* channels = state->channels.load(std::memory_order_acquire);
    if (channels == nullptr)
      return false;
    const auto inventory =
        detail::RuntimeChannelSessionTestAccess::input_reset_state(*channels, state->input);
    return inventory && predicate(*inventory);
  };
  ASSERT_TRUE(await_regime(session, [&] {
    return inventory_matches([](const auto& row) { return row.retired_temporal_samples == 2U; });
  }));
  // With only three published records, this real deferred reservation can target only three.
  // Publishing four afterward must not enlarge that already accepted finite cut.
  state->publish_limit.store(3U, std::memory_order_release);
  ASSERT_TRUE(await_regime(session, [&] {
    return state->successful_publications.load(std::memory_order_acquire) == 3U &&
           inventory_matches(
               [](const auto& row) { return row.pending_direct_ingress_samples == 1U; }) &&
           phase(*counters, Phase::kTemporalRetentionDeferredForCredit) != 0U;
  }));
  state->publish_limit.store(4U, std::memory_order_release);
  ASSERT_TRUE(await_regime(session, [&] {
    return state->successful_publications.load(std::memory_order_acquire) == 4U &&
           inventory_matches(
               [](const auto& row) { return row.pending_direct_ingress_samples == 2U; });
  }));
  // Two real quiet returns prove the owner remains free to park after publication four, even
  // if the first wait was already in flight when the controller acknowledged that publication.
  const auto returns_after_publication = waits->quiet_returns.load(std::memory_order_acquire);
  ASSERT_TRUE(await_regime(session, [&] {
    return waits->quiet_returns.load(std::memory_order_acquire) >= returns_after_publication + 2U;
  }));
  ASSERT_TRUE(trigger.publish());
  ASSERT_TRUE(await_regime(
      session, [&] { return phase(*counters, Phase::kTemporalRetentionDeferredForCredit) != 0U; }));
  const auto submissions_before = waits->submissions.load();
  const auto quiet_before = waits->quiet_returns.load();
  ASSERT_TRUE(await_regime(session, [&] {
    return waits->submissions.load() > submissions_before &&
           waits->quiet_returns.load() >= quiet_before + 2U;
  }));
  EXPECT_EQ(state->computes.load(), 0U);
  // Startup, retention, staging and the deferred-cut waits must not consume this fault.
  // Arm only for recovery, immediately before allowing the real refill to proceed.
  ASSERT_EQ(incomplete->forced(), 0U);
  incomplete->arm(1U);
  state->release_refill.store(true, std::memory_order_release);
  ASSERT_TRUE(await_regime(session, [&] { return state->computes.load() == 1U; }));
  // The accepted cut ends at three. Four is staged for a separate genuine FD activation.
  ASSERT_EQ(state->selected, (std::vector<std::uint64_t>{2U, 3U}));
  ASSERT_TRUE(trigger.publish());
  ASSERT_TRUE(await_regime(session, [&] { return state->computes.load() == 2U; }));
  session.request_stop();
  session.wait();
  // Key assertion: the first finite cut recovers after one declined poll as {2,3}, then the
  // second delivers {4}. Only the intentionally superseded oldest record is absent.
  EXPECT_EQ(state->selected, (std::vector<std::uint64_t>{2U, 3U, 4U}));
  EXPECT_EQ(incomplete->forced(), 1U);
  EXPECT_GE(phase(*counters, Phase::kChannelPollIncomplete), 1U);
  EXPECT_GT(phase(*counters, Phase::kTemporalRetentionDeferredForCredit), 0U);
  EXPECT_TRUE(session.diagnostics().empty());
  EXPECT_EQ(quiet->computes.load(), 0U);
  EXPECT_EQ(waits->readable_returns.load(), 0U);
  const auto owner = waits->owner.load();
  ASSERT_LT(owner, detail::kRuntimePartitionAccountingLimit);
  EXPECT_EQ(partition(*counters, owner, Partition::kLongParks), 0U);
  EXPECT_GT(partition(*counters, owner, Partition::kCapReturns), 0U);
  EXPECT_GT(waits->short_requests(), 0U);
  // Non-tick freshness already forbids long parks. This proves combined fallback/liveness,
  // not that the refill fence or incomplete-poll guard independently chose the short regime.
}
}  // namespace
}  // namespace holoscan
