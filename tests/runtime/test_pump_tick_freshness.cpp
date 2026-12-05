/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/schema/sdk_schemas.hpp>
#include <holoscan/sensor_io/sensor_schema_package.hpp>
#include <holoscan/time/manual_clock.hpp>

#include "compiler/compile_internal.hpp"
#include "compiler/execution_plan_state.hpp"
#include "core/source_id_internal.hpp"
#include "runtime/clock_tick_retention.hpp"
#include "runtime/run_session_port_bindings.hpp"
#include "runtime/runtime_channel_binding.hpp"
#include "runtime/runtime_channel_binding_test_access.hpp"
#include "runtime/runtime_phase_counters.hpp"
#include "runtime/runtime_test_access.hpp"

namespace holoscan {
namespace {

using namespace std::chrono_literals;
constexpr DLDataType kByteType{kDLUInt, 8U, 1U};

struct TickSelection {
  std::int64_t activation_ns{};
  std::vector<std::uint64_t> values;
};

struct PumpTickProbe {
  std::atomic<std::uint64_t> requested{};
  // Clock time of the activation that must emit `requested`; stored before `requested`.
  std::atomic<std::int64_t> requested_at{};
  std::atomic<std::int64_t> capture_override{};
  std::atomic<std::uint64_t> published{};
  std::atomic<detail::RuntimeChannelSession*> channels{};
  std::mutex mutex;
  std::condition_variable cv;
  std::vector<TickSelection> selections;
  std::size_t released{};
  bool timed_out{};
};

template <typename Payload>
class SteppedTensorSource final : public Operator<> {
 public:
  SteppedTensorSource(std::shared_ptr<PumpTickProbe> probe, bool captured)
      : probe_(std::move(probe)), captured_(captured) {}

  void setup(OperatorSpec& spec) override {
    spec.output(output, "output")
        .produces_tensor(TensorOutputSpec{
            .representation = {.memory_kind = MemoryKind::kHost, .dtype = kByteType, .rank = 1U},
            .bounds = TensorBounds{.max_rank = 1U, .max_byte_span = sizeof(std::uint64_t)},
            .storage = TensorOutputStorage::kRuntimePool});
  }

  [[nodiscard]] Contract contract() const override {
    Contract result;
    result.trigger(OnClock{.period = 10us, .start_at = TimePoint{1000, ClockId{1U}}});
    return result;
  }

  [[nodiscard]] expected<void, Error> compute(ExecutionContext& context) override {
    // Under load, a tick that came due before the test's latest clock step can still be running.
    // Leave the value for the activation at the requested time, so its capture is the intended one.
    const auto value = probe_->requested.load(std::memory_order_acquire);
    if (value == 0U || context.activation_time().timestamp_ns <
                           probe_->requested_at.load(std::memory_order_relaxed)) {
      return {};
    }
    probe_->requested.store(0U, std::memory_order_relaxed);
    constexpr std::array<std::int64_t, 1U> kShape{static_cast<std::int64_t>(sizeof(value))};
    auto loan = output.allocate_tensor(TensorLoanRequest{.shape = kShape, .dtype = kByteType});
    if (!loan) {
      return make_unexpected(std::move(loan).error());
    }
    auto written = loan->write_host_and_commit(
        [value](const TensorOutputWriteGuard& guard) -> expected<void, Error> {
          std::memcpy(guard.data(), &value, sizeof(value));
          return {};
        });
    if (!written) {
      return written;
    }
    EmitOptions options{.capture_time = captured_ ? context.activation_time() : TimePoint{}};
    const auto capture_override = probe_->capture_override.exchange(0, std::memory_order_acq_rel);
    if (captured_ && capture_override != 0) {
      options.capture_time->timestamp_ns = capture_override;
    }
    auto emitted = [&]() -> expected<void, Error> {
      if constexpr (std::is_same_v<Payload, Tensor>) {
        return output.emit(std::move(*loan), options);
      } else {
        schema::ImageT image;
        image.height = 1;
        image.width = static_cast<std::int32_t>(sizeof(value));
        image.encoding = schema::ImageEncoding_CUSTOM;
        return output.emit_tensor(std::move(*loan), image, options);
      }
    }();
    if (emitted) {
      probe_->published.fetch_add(1U, std::memory_order_release);
    }
    return emitted;
  }

  Output<Payload> output;

 private:
  std::shared_ptr<PumpTickProbe> probe_;
  bool captured_;
};

// Holding compute delays the owner's next scan without changing Channel state. RunSession must
// publish its upcoming tick fence before dispatching this activation, including on successive
// ticks.
template <typename Payload>
class DelayedTensorConsumer final : public Operator<> {
 public:
  explicit DelayedTensorConsumer(std::shared_ptr<PumpTickProbe> probe, std::int64_t start = 1000,
                                 bool require_value = false)
      : probe_(std::move(probe)), start_(start), require_value_(require_value) {}

  void setup(OperatorSpec& spec) override {
    spec.input(input, "input").queue_depth(1U);
    if (require_value_) {
      spec.input(required, "required").queue_depth(1U);
    }
  }

  [[nodiscard]] Contract contract() const override {
    Contract result;
    result.trigger(OnClock{.period = 100us, .start_at = TimePoint{start_, ClockId{1U}}});
    if (require_value_) {
      result.input(required, LatestWithin{.max_age = 1s}).on_missing(required, Skip{});
    }
    result.input(input, DrainAll{});
    return result;
  }

  [[nodiscard]] expected<void, Error> compute(ExecutionContext& context) override {
    auto batch = input.selected_batch();
    if (!batch) {
      return make_unexpected(std::move(batch).error());
    }
    TickSelection selection{.activation_ns = context.activation_time().timestamp_ns};
    for (const auto& sample : *batch) {
      const Tensor& tensor = [&]() -> const Tensor& {
        if constexpr (std::is_same_v<Payload, Tensor>) {
          return sample.data;
        } else {
          return *sample.data.data;
        }
      }();
      std::uint64_t value{};
      std::memcpy(&value, tensor.data(), sizeof(value));
      selection.values.push_back(value);
    }
    std::unique_lock lock{probe_->mutex};
    probe_->selections.push_back(std::move(selection));
    const auto ordinal = probe_->selections.size();
    probe_->cv.notify_all();
    if (!probe_->cv.wait_for(lock, 5s, [&] { return probe_->released >= ordinal; })) {
      probe_->timed_out = true;
      return make_unexpected(Error{ErrorCode::kFailure, "delayed tick test timed out"});
    }
    return {};
  }

  Input<Payload> input;
  Input<Payload> required;

 private:
  std::shared_ptr<PumpTickProbe> probe_;
  std::int64_t start_;
  bool require_value_;
};

// Observe only receive completion. This hook never enables staging or sets a tick fence.
class PumpTickBindControl final : public detail::RuntimeChannelSessionBindTestControl {
 public:
  explicit PumpTickBindControl(std::shared_ptr<PumpTickProbe> probe) : probe_(std::move(probe)) {}

  [[nodiscard]] expected<void, Error> bind(
      detail::RuntimeChannelSession& channels) noexcept override {
    probe_->channels.store(&channels, std::memory_order_release);
    return {};
  }

 private:
  std::shared_ptr<PumpTickProbe> probe_;
};

template <typename Payload>
void expect_delayed_tick_selection(const bool transported, const bool captured,
                                   const bool coalesced = false, const bool frozen = false,
                                   const bool skip_first = false) {
  SCOPED_TRACE(testing::Message() << "transported=" << transported << " captured=" << captured);
  auto probe = std::make_shared<PumpTickProbe>();
  auto clock = std::make_shared<ManualClock>(0);
  Graph graph{"delayed-tensor-tick"};
  graph.set_default_clock(graph.bind_shared_clock("clock", clock));
  const auto source = graph.op<SteppedTensorSource<Payload>>("source", probe, captured);
  const auto consumer = graph.op<DelayedTensorConsumer<Payload>>(
      "consumer", probe, frozen ? 101000 : 1000, skip_first);
  graph.add_flow(source->output,
                 consumer->input,
                 ConnectionOptions{.queue_policy = QueuePolicy::kDropOldest, .queue_depth = 1U});
  if (skip_first) {
    graph.add_flow(source->output,
                   consumer->required,
                   ConnectionOptions{.queue_policy = QueuePolicy::kDropOldest, .queue_depth = 1U});
  }
  graph.partition("source").add(source);
  graph.partition("consumer").add(consumer);
  const auto compiled =
      transported ? detail::compile_with_process_local_pump_delivery(graph, CompileOptions{}, true)
                  : compile(graph);
  ASSERT_TRUE(compiled.ok()) << compiled.json();
  const auto state = detail::ExecutionPlanAccess::retain(compiled);
  ASSERT_TRUE(state);
  ASSERT_FALSE(state->process_local_channel_services.empty());
  ASSERT_EQ(state->process_local_channel_subscribers.size(), skip_first ? 2U : 1U);
  ASSERT_EQ(state->process_local_channel_services.front().event_wake, transported);
  auto plan = detail::RuntimeTestPlanAccess::with_channel_session_bind_test_control(
      compiled, std::make_shared<PumpTickBindControl>(probe));
  std::shared_ptr<detail::RuntimePreDispatchTestControl> freeze_control;
  if (frozen || skip_first) {
    const auto trigger = std::find_if(state->clock_triggers.begin(),
                                      state->clock_triggers.end(),
                                      [](const auto& tick) { return tick.period_ns == 100000; });
    ASSERT_NE(trigger, state->clock_triggers.end());
    freeze_control = std::make_shared<detail::RuntimePreDispatchTestControl>(trigger->owner.id);
    plan = detail::RuntimeTestPlanAccess::enable_pre_dispatch_interleaving(plan, freeze_control);
    ASSERT_TRUE(plan.ok()) << plan.json();
  }
  const auto wait_until = [](const auto& ready) {
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (!ready()) {
      if (std::chrono::steady_clock::now() >= deadline) {
        return false;
      }
      std::this_thread::sleep_for(100us);
    }
    return true;
  };
  const auto wait_for_consumer = [&](const std::size_t count) {
    std::unique_lock lock{probe->mutex};
    return probe->cv.wait_for(lock, 5s, [&] { return probe->selections.size() >= count; });
  };
  const auto release_consumer = [&](const std::size_t count) {
    const std::lock_guard lock{probe->mutex};
    probe->released = count;
    probe->cv.notify_all();
  };
  RunSession session = run_async(plan);
  clock->advance_to(1000);
  bool stepped = frozen || skip_first || wait_for_consumer(1U);
  std::uint64_t publications = 0U;
  const auto publish = [&](const std::uint64_t value, const std::int64_t at) {
    probe->requested_at.store(at, std::memory_order_relaxed);
    probe->requested.store(value, std::memory_order_release);
    clock->advance_to(at);
    const auto wanted = ++publications;
    return wait_until([&] {
      if (probe->published.load(std::memory_order_acquire) < wanted) {
        return false;
      }
      if (!transported) {
        return true;
      }
      const auto* channels = probe->channels.load(std::memory_order_acquire);
      if (channels == nullptr) {
        return false;
      }
      const auto progress =
          detail::RuntimeChannelSessionTestAccess::process_local_progress_state(*channels);
      return progress && progress->received_deliveries >= wanted;
    });
  };
  if (skip_first) {
    stepped = freeze_control->wait_until_paused(5s);
    stepped = stepped && publish(198U, 21000);
    freeze_control->release();
    clock->advance_to(111000);
    stepped = stepped && wait_for_consumer(1U);
  } else if (frozen) {
    stepped = stepped && publish(198U, 21000) && publish(199U, 111000);
    stepped = stepped && freeze_control->wait_until_paused(5s);
    stepped = stepped && publish(200U, 121000) && publish(201U, 131000) && publish(202U, 151000) &&
              publish(203U, 211000) && publish(204U, 221000) && publish(205U, 231000);
    freeze_control->release();
    stepped = stepped && wait_for_consumer(1U);
    release_consumer(1U);
    stepped = stepped && wait_for_consumer(2U);
  } else {
    stepped = stepped && publish(198U, 21000) && publish(199U, 111000) && publish(200U, 121000) &&
              publish(201U, 131000);
    if (!coalesced) {
      release_consumer(1U);
      stepped = stepped && wait_for_consumer(2U);
    }
    stepped = stepped && publish(202U, 151000) && publish(203U, 211000) && publish(204U, 221000) &&
              publish(205U, 231000);
    release_consumer(coalesced ? 1U : 2U);
    stepped = stepped && wait_for_consumer(coalesced ? 2U : 3U);
  }
  release_consumer(std::numeric_limits<std::size_t>::max());
  session.request_stop();
  session.wait();
  ASSERT_TRUE(stepped);
  EXPECT_FALSE(probe->timed_out);
  EXPECT_EQ(session.termination(), RunTermination::kStopped);
  EXPECT_TRUE(session.diagnostics().empty());
  if (skip_first) {
    ASSERT_GE(probe->selections.size(), 1U);
    EXPECT_EQ(probe->selections[0].activation_ns, 101000);
    EXPECT_EQ(probe->selections[0].values, (std::vector<std::uint64_t>{198U}));
    return;
  }
  if (frozen) {
    ASSERT_GE(probe->selections.size(), 2U);
    EXPECT_EQ(probe->selections[0].activation_ns, 101000);
    EXPECT_EQ(probe->selections[0].values, (std::vector<std::uint64_t>{198U}));
    EXPECT_EQ(probe->selections[1].activation_ns, 201000);
    EXPECT_EQ(probe->selections[1].values, (std::vector<std::uint64_t>{202U}));
    return;
  }
  if (coalesced) {
    ASSERT_GE(probe->selections.size(), 2U);
    EXPECT_EQ(probe->selections[1].activation_ns, 201000);
    EXPECT_EQ(probe->selections[1].values, (std::vector<std::uint64_t>{202U}));
    return;
  }
  ASSERT_GE(probe->selections.size(), 3U);
  EXPECT_EQ(probe->selections[1].activation_ns, 101000);
  EXPECT_EQ(probe->selections[1].values, (std::vector<std::uint64_t>{198U}));
  EXPECT_EQ(probe->selections[2].activation_ns, 201000);
  EXPECT_EQ(probe->selections[2].values, (std::vector<std::uint64_t>{202U}));
}

// REQ: CHAN-131
TEST(RuntimePumpTickFreshness, RestartRephasesBothCutsAndClearsThePinnedWitness) {
  detail::ClockRegistryBuilder clocks;
  const auto key = ClockKey::named("holoscan.test.coalesced-restart-clock");
  auto manual = std::make_shared<ManualClock>(231000);
  ASSERT_TRUE(clocks.add_clock(
      key, manual, detail::ClockCapabilityOptions{.can_read_now = true, .steady = true}));
  ASSERT_TRUE(clocks.set_default(key));
  auto registry = clocks.build();
  ASSERT_TRUE(registry);
  auto clock = registry->resolve(key);
  ASSERT_TRUE(clock);
  auto retained = detail::ClockRegistry::retain(*clock);
  ASSERT_TRUE(retained);
  detail::ClockTickRetention retention{*retained, TimePoint{1000, clock->id()}, 100us};
  {
    const auto lock = retention.lock_clock();
    retention.pin_locked(TimePoint{201000, clock->id()}, TimePoint{301000, clock->id()});
  }
  manual->advance_to(431000);
  {
    const auto guard = retention.protect();
    EXPECT_EQ(guard.fence_ns, 201000);
    ASSERT_TRUE(guard.next_fence_ns);
    EXPECT_EQ(*guard.next_fence_ns, 401000);
  }
  {
    const auto lock = retention.lock_clock();
    retention.restart_locked(TimePoint{701000, clock->id()});
  }
  {
    const auto guard = retention.protect();
    EXPECT_EQ(guard.fence_ns, 701000);
    EXPECT_FALSE(guard.next_fence_ns);
  }
  manual->advance_to(831000);
  {
    const auto guard = retention.protect();
    EXPECT_EQ(guard.fence_ns, 801000);
    EXPECT_FALSE(guard.next_fence_ns);
  }
}

// REQ: RUNTIME-089
TEST(RuntimePumpTickFreshness, ExhaustedClockCannotCreateRetentionWithoutAWake) {
  detail::ClockRegistryBuilder clocks;
  const auto key = ClockKey::named("holoscan.test.exhausted-retention-clock");
  constexpr auto last = std::numeric_limits<std::int64_t>::max();
  ASSERT_TRUE(clocks.add_clock(key,
                               std::make_shared<ManualClock>(last),
                               detail::ClockCapabilityOptions{.can_read_now = true}));
  ASSERT_TRUE(clocks.set_default(key));
  auto registry = clocks.build();
  ASSERT_TRUE(registry);
  auto clock = registry->resolve(key);
  ASSERT_TRUE(clock);
  auto binding = detail::ClockTriggerPortBinding::create(
      detail::RuntimePortBindingRequest{.plan_generation = 1U,
                                        .run_generation = 1U,
                                        .kind = detail::RuntimeEventKind::kClockTick,
                                        .source = detail::make_source_id(1U),
                                        .source_clock = clock->id(),
                                        .reference_clock = clock->id(),
                                        .capacity = 1U,
                                        .source_generation = 1U},
      *clock,
      TimePoint{last, clock->id()},
      1ns,
      false);
  ASSERT_TRUE(binding);
  std::array<detail::RuntimeEvent, 1U> events;
  auto drained = (*binding)->drain(events, nullptr);
  ASSERT_TRUE(drained);
  ASSERT_EQ(*drained, 1U);
  EXPECT_FALSE((*binding)->next_wake());
  auto retention = (*binding)->enable_tick_retention();
  ASSERT_FALSE(retention);
  EXPECT_EQ(retention.error().code, ErrorCode::kNotReady);
}

// Schedule the owner across the ordinary poll, freshness phase, and late clock drain.
// Pauses release all Channel locks. One optional zero-credit round exercises the production
// deferred-cut path without changing its retention or claim protocol.
class RefillPrefixBindControl final : public detail::RuntimeChannelSessionBindTestControl {
 public:
  explicit RefillPrefixBindControl(std::shared_ptr<PumpTickProbe> probe, bool freeze_prefix,
                                   bool defer_credit)
      : probe_(std::move(probe)), freeze_prefix_(freeze_prefix), defer_credit_(defer_credit) {}

  expected<void, Error> bind(detail::RuntimeChannelSession& channels) noexcept override {
    probe_->channels.store(&channels, std::memory_order_release);
    return {};
  }

  std::size_t freshness_refill_credit(std::size_t credit) noexcept override {
    if (defer_next.exchange(false, std::memory_order_acq_rel)) {
      credit_deferrals.fetch_add(1U, std::memory_order_relaxed);
      return 0U;
    }
    if (pause_next.exchange(false, std::memory_order_acq_rel)) {
      pause(rechecked, recheck_released);
      return credit;
    }
    if (!armed.exchange(false, std::memory_order_acq_rel)) {
      return credit;
    }
    pause(before_paused, before_released);
    if (!freeze_prefix_) {
      pause_next.store(true, std::memory_order_release);
      return credit;
    }
    const auto installed = detail::RuntimeChannelSessionTestAccess::set_poll_selection_observer(
        *probe_->channels.load(std::memory_order_acquire), this, [](void* state) noexcept {
          auto& self = *static_cast<RefillPrefixBindControl*>(state);
          self.pause(self.after_paused, self.after_released);
        });
    install_failed.store(!installed, std::memory_order_release);
    // The next call follows the late clock drain: hold its finite cut for one credit-starved
    // round before allowing the committed prefix to promote. The observer stays one-shot.
    defer_next.store(defer_credit_, std::memory_order_release);
    return credit;
  }

  bool wait_for(bool& paused) {
    std::unique_lock lock{mutex};
    return cv.wait_for(lock, 5s, [&] { return paused; });
  }

  void release(bool& released) {
    const std::lock_guard lock{mutex};
    released = true;
    cv.notify_all();
  }

  std::atomic<bool> armed{};
  std::atomic<bool> pause_next{};
  std::atomic<bool> defer_next{};
  std::atomic<std::size_t> credit_deferrals{};
  std::atomic<bool> timed_out{};
  std::atomic<bool> install_failed{};
  bool before_paused{};
  bool before_released{};
  bool rechecked{};
  bool recheck_released{};
  bool after_paused{};
  bool after_released{};
  std::mutex mutex;
  std::condition_variable cv;

 private:
  void pause(bool& paused, const bool& released) {
    std::unique_lock lock{mutex};
    paused = true;
    cv.notify_all();
    if (!cv.wait_for(lock, 5s, [&] { return released; })) {
      timed_out.store(true, std::memory_order_release);
    }
  }

  std::shared_ptr<PumpTickProbe> probe_;
  bool freeze_prefix_;
  bool defer_credit_;
};

template <typename Payload>
void expect_refill_uses_actual_clock_witness(bool transported, bool captured, bool freeze_prefix,
                                             bool defer_credit = false) {
  SCOPED_TRACE(testing::Message() << "transported=" << transported << " captured=" << captured
                                  << " freeze_prefix=" << freeze_prefix);
  auto probe = std::make_shared<PumpTickProbe>();
  auto clock = std::make_shared<ManualClock>(0);
  auto gate = std::make_shared<RefillPrefixBindControl>(probe, freeze_prefix, defer_credit);
  Graph graph{"refill-prefix-clock-coalescing"};
  graph.set_default_clock(graph.bind_shared_clock("clock", clock));
  const auto source = graph.op<SteppedTensorSource<Payload>>("source", probe, captured);
  const auto consumer = graph.op<DelayedTensorConsumer<Payload>>("consumer", probe, 101000);
  graph.add_flow(source->output,
                 consumer->input,
                 ConnectionOptions{.queue_policy = QueuePolicy::kDropOldest, .queue_depth = 1U});
  graph.partition("source").add(source);
  graph.partition("consumer").add(consumer);
  auto compiled =
      transported ? detail::compile_with_process_local_pump_delivery(graph, CompileOptions{}, true)
                  : compile(graph);
  ASSERT_TRUE(compiled.ok()) << compiled.json();
  const auto state = detail::ExecutionPlanAccess::retain(compiled);
  ASSERT_TRUE(state);
  ASSERT_EQ(state->process_local_channel_subscribers.size(), 1U);
  ASSERT_EQ(state->process_local_channel_services.front().event_wake, transported);
  const auto input = state->process_local_channel_subscribers.front().target;
  auto plan = detail::RuntimeTestPlanAccess::with_channel_session_bind_test_control(compiled, gate);
  std::shared_ptr<detail::RuntimePhaseCounters> counters;
  if (defer_credit) {
    counters = std::make_shared<detail::RuntimePhaseCounters>();
    plan = detail::RuntimeTestPlanAccess::with_phase_counters(plan, counters);
  }
  const auto wait_until = [](const auto& ready) {
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (!ready()) {
      if (std::chrono::steady_clock::now() >= deadline) {
        return false;
      }
      std::this_thread::sleep_for(100us);
    }
    return true;
  };
  RunSession session = run_async(plan);
  std::uint64_t publications = 0U;
  const auto publish = [&](std::uint64_t value, std::int64_t at, bool await_receive = true) {
    probe->requested_at.store(at, std::memory_order_relaxed);
    probe->requested.store(value, std::memory_order_release);
    clock->advance_to(at);
    const auto wanted = ++publications;
    return wait_until([&] {
      if (probe->published.load(std::memory_order_acquire) < wanted) {
        return false;
      }
      if (!transported || !await_receive) {
        return true;
      }
      auto* channels = probe->channels.load(std::memory_order_acquire);
      if (channels == nullptr) {
        return false;
      }
      const auto progress =
          detail::RuntimeChannelSessionTestAccess::process_local_progress_state(*channels);
      return progress && progress->received_deliveries >= wanted;
    });
  };
  const auto inventory = [&]() -> expected<detail::RuntimeChannelInputResetState, Error> {
    auto* channels = probe->channels.load(std::memory_order_acquire);
    if (channels == nullptr) {
      return make_unexpected(Error{ErrorCode::kInvalidArgument});
    }
    return detail::RuntimeChannelSessionTestAccess::input_reset_state(*channels, input);
  };
  bool stepped = publish(1U, 21000);
  stepped = stepped && wait_until([&] {
              const auto initial = inventory();
              return initial && initial->retired_temporal_samples == 1U;
            });
  gate->armed.store(true, std::memory_order_release);
  stepped = stepped && gate->wait_for(gate->before_paused);
  stepped = stepped && publish(2U, 31000) && publish(3U, 41000);
  if (freeze_prefix) {
    // The clock becomes due after the ordinary drain. The late drain must retain its exact
    // 101 us witness and return to freshness before freezing it against the old typed sample.
    clock->advance_to(111000);
  }
  gate->release(gate->before_released);
  stepped = stepped && gate->wait_for(freeze_prefix ? gate->after_paused : gate->rechecked);
  const auto prefix = inventory();
  // Without an actual clock witness, recovery must leave the retained record and both staged
  // successors untouched. With a witness, it may commit the finite ordered prefix to sample 3.
  const bool expected_prefix =
      prefix && prefix->occupied_samples == 1U &&
      prefix->pending_direct_ingress_samples == (freeze_prefix ? 1U : 2U) &&
      prefix->retired_temporal_samples == (freeze_prefix ? 0U : 1U);
  // An arrival after the committed cut can carry an older eligible capture coordinate. It must
  // not extend that already finite prefix, even while the owner is descheduled.
  if (freeze_prefix && captured) {
    probe->capture_override.store(81000, std::memory_order_release);
  }
  stepped = stepped && publish(4U, freeze_prefix ? 121000 : 111000) && publish(5U, 151000) &&
            publish(6U, 211000);
  const auto staged = inventory();
  const bool newer_received = staged && staged->occupied_samples == 1U &&
                              staged->pending_direct_ingress_samples == (freeze_prefix ? 4U : 3U);
  bool receive_continued = true;
  if (transported && freeze_prefix && stepped) {
    stepped = publish(7U, 231000, false);
    struct PumpScan {
      detail::RuntimeChannelSession* channels{};
      bool succeeded{};
    } scan{probe->channels.load(std::memory_order_acquire)};
    const auto forced = detail::RuntimeChannelSessionTestAccess::with_pump_scan_lock(
        *scan.channels, &scan, [](void* state) noexcept {
          auto& attempt = *static_cast<PumpScan*>(state);
          attempt.succeeded =
              detail::RuntimeChannelSessionTestAccess::receive_as_pump(*attempt.channels)
                  .has_value();
        });
    const auto progress =
        detail::RuntimeChannelSessionTestAccess::process_local_progress_state(*scan.channels);
    receive_continued = forced && scan.succeeded && progress &&
                        progress->published_deliveries == 7U && progress->received_deliveries == 7U;
  }
  gate->release(gate->after_released);
  gate->release(gate->recheck_released);
  if (stepped) {
    std::unique_lock lock{probe->mutex};
    stepped = probe->cv.wait_for(lock, 5s, [&] { return !probe->selections.empty(); });
    if (stepped && freeze_prefix) {
      probe->released = 1U;
      probe->cv.notify_all();
      stepped = probe->cv.wait_for(lock, 5s, [&] { return probe->selections.size() >= 2U; });
    }
  }
  gate->release(gate->before_released);
  gate->release(gate->after_released);
  gate->release(gate->recheck_released);
  {
    const std::lock_guard lock{probe->mutex};
    probe->released = std::numeric_limits<std::size_t>::max();
    probe->cv.notify_all();
  }
  session.request_stop();
  session.wait();
  ASSERT_TRUE(stepped);
  EXPECT_TRUE(expected_prefix) << "typed=" << (prefix ? prefix->occupied_samples : 999U)
                               << " staged="
                               << (prefix ? prefix->pending_direct_ingress_samples : 999U)
                               << " retained="
                               << (prefix ? prefix->retired_temporal_samples : 999U);
  EXPECT_TRUE(newer_received);
  EXPECT_TRUE(receive_continued);
  EXPECT_EQ(gate->credit_deferrals.load(std::memory_order_relaxed), defer_credit ? 1U : 0U);
  if (counters) {
    const auto snapshot = counters->snapshot();
    EXPECT_EQ(snapshot[detail::RuntimePhaseCounters::index(
                  detail::RuntimePhaseCounter::kTemporalRetentionDeferredForCredit)],
              1U);
  }
  EXPECT_FALSE(gate->timed_out.load(std::memory_order_acquire));
  EXPECT_FALSE(gate->install_failed.load(std::memory_order_acquire));
  EXPECT_FALSE(probe->timed_out);
  EXPECT_EQ(session.termination(), RunTermination::kStopped);
  EXPECT_TRUE(session.diagnostics().empty());
  ASSERT_GE(probe->selections.size(), freeze_prefix ? 2U : 1U);
  if (freeze_prefix) {
    EXPECT_EQ(probe->selections.front().activation_ns, 101000);
    EXPECT_EQ(probe->selections.front().values, (std::vector<std::uint64_t>{3U}));
  }
  const auto& coalesced = probe->selections[freeze_prefix ? 1U : 0U];
  EXPECT_EQ(coalesced.activation_ns, 201000);
  EXPECT_EQ(coalesced.values, (std::vector<std::uint64_t>{5U}));
}

struct TickFreshnessCase {
  bool transported;
  bool descriptor;
  bool captured;
};

std::string tick_freshness_case_name(const testing::TestParamInfo<TickFreshnessCase>& info) {
  return std::string(info.param.transported ? "Pump" : "Direct") +
         (info.param.descriptor ? "Image" : "Tensor") +
         (info.param.captured ? "Captured" : "Captureless");
}

class RuntimeTickFreshness : public testing::TestWithParam<TickFreshnessCase> {
 protected:
  void check_delayed(bool coalesced = false, bool frozen = false, bool skip_first = false) {
    const auto& param = GetParam();
    if (param.descriptor) {
      expect_delayed_tick_selection<schema::ImageT>(
          param.transported, param.captured, coalesced, frozen, skip_first);
    } else {
      expect_delayed_tick_selection<Tensor>(
          param.transported, param.captured, coalesced, frozen, skip_first);
    }
  }

  void check_refill(bool frozen, bool defer_credit = false) {
    const auto& param = GetParam();
    if (param.descriptor) {
      expect_refill_uses_actual_clock_witness<schema::ImageT>(
          param.transported, param.captured, frozen, defer_credit);
    } else {
      expect_refill_uses_actual_clock_witness<Tensor>(
          param.transported, param.captured, frozen, defer_credit);
    }
  }
};

// REQ: CHAN-131
TEST_P(RuntimeTickFreshness, KeepsPreTickSampleAcrossDelayedScans) {
  check_delayed();
}

// REQ: CHAN-131
TEST_P(RuntimeTickFreshness, KeepsPreTickSampleWhenClockCoalesces) {
  check_delayed(true);
}

// REQ: CHAN-131
TEST_P(RuntimeTickFreshness, ProtectsFrozenTickAndTheNextCoalescedTick) {
  check_delayed(false, true);
}

// REQ: CHAN-131
TEST_P(RuntimeTickFreshness, DefersRefillUntilActualClockWitness) {
  check_refill(false);
}

// REQ: CHAN-131
// REQ: TENSOR-STORAGE-016
TEST_P(RuntimeTickFreshness, ReceivesDuringFrozenClockRefill) {
  check_refill(true);
}

// REQ: CHAN-131
// REQ: TENSOR-STORAGE-016
TEST_P(RuntimeTickFreshness, KeepsActualWitnessAcrossRefillCreditDeferral) {
  check_refill(true, true);
}

INSTANTIATE_TEST_SUITE_P(
    DeliveryAndPayload, RuntimeTickFreshness,
    testing::Values(TickFreshnessCase{false, false, false}, TickFreshnessCase{false, false, true},
                    TickFreshnessCase{false, true, false}, TickFreshnessCase{false, true, true},
                    TickFreshnessCase{true, false, false}, TickFreshnessCase{true, false, true},
                    TickFreshnessCase{true, true, false}, TickFreshnessCase{true, true, true}),
    tick_freshness_case_name);

// The required LatestWithin input needs a capture coordinate; the DrainAll timestamp matrix
// above separately covers capture-less publication ordering. Exercise both payloads here.
class RuntimeTickMissingInput : public RuntimeTickFreshness {};

// REQ: CHAN-131
TEST_P(RuntimeTickMissingInput, SkipReleasesTheFrozenClockWitness) {
  check_delayed(false, false, true);
}

INSTANTIATE_TEST_SUITE_P(CapturedInputs, RuntimeTickMissingInput,
                         testing::Values(TickFreshnessCase{false, false, true},
                                         TickFreshnessCase{false, true, true},
                                         TickFreshnessCase{true, false, true},
                                         TickFreshnessCase{true, true, true}),
                         tick_freshness_case_name);

}  // namespace
}  // namespace holoscan
