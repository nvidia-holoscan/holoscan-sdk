/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>
#include <chrono>
#include <holoscan/core/condition.hpp>
#include <type_traits>

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <future>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/lifecycle_control.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/parameter_catalog.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/time/clock.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include "common/allocation_counter.hpp"
#include "runtime/lifecycle_control_state.hpp"
#include "runtime/runtime_callback_context.hpp"
#include "runtime/runtime_diagnostic_sink.hpp"
#include "runtime/runtime_test_access.hpp"
#include "support/direct_port_binding.hpp"

namespace holoscan {
namespace {

using namespace std::chrono_literals;

class RecordingLifecycleDiagnosticSink final : public detail::RuntimeStructuralDiagnosticSink {
 public:
  explicit RecordingLifecycleDiagnosticSink(bool fail = false) : fail_(fail) {}

  void publish(std::span<const Diagnostic>) override {}

  void publish_lifecycle_receipts(
      std::span<const detail::RuntimeLifecycleReceiptDiagnostic> diagnostics) override {
    if (fail_) {
      throw std::runtime_error("injected lifecycle diagnostic failure");
    }
    const std::lock_guard lock(mutex_);
    records_.assign(diagnostics.begin(), diagnostics.end());
  }

  [[nodiscard]] std::vector<detail::RuntimeLifecycleReceiptDiagnostic> snapshot() const {
    const std::lock_guard lock(mutex_);
    return records_;
  }

 private:
  bool fail_{};
  mutable std::mutex mutex_;
  std::vector<detail::RuntimeLifecycleReceiptDiagnostic> records_;
};

struct BlockingLifecycleWake {
  static void signal(void* state) noexcept {
    auto& wake = *static_cast<BlockingLifecycleWake*>(state);
    std::unique_lock lock(wake.mutex);
    wake.entered = true;
    wake.cv.notify_all();
    wake.cv.wait(lock, [&] { return wake.released; });
  }

  [[nodiscard]] bool wait_until_entered() {
    std::unique_lock lock(mutex);
    return cv.wait_for(lock, 5s, [&] { return entered; });
  }

  void release() {
    const std::lock_guard lock(mutex);
    released = true;
    cv.notify_all();
  }

  std::mutex mutex;
  std::condition_variable cv;
  bool entered{};
  bool released{};
};

constexpr std::array kForwardStages{
    LifecycleStage::kConfigure,
    LifecycleStage::kDiscover,
    LifecycleStage::kAllocate,
    LifecycleStage::kWarmUp,
    LifecycleStage::kArm,
    LifecycleStage::kStart,
};

template <typename ContextT>
concept HasLifecycleControlRequest =
    requires(ContextT& context, OperatorRef target) { context.request_restart(target); };

template <typename ContextT>
concept HasLifecycleControlAwait = requires(ContextT& context, LifecycleRestartReceipt receipt) {
  context.await(receipt, std::chrono::nanoseconds{0});
};

static_assert(!HasLifecycleControlRequest<LifecycleContext>);
static_assert(!HasLifecycleControlAwait<LifecycleContext>);
static_assert(sizeof(LifecycleControlHandle) == sizeof(void*));
static_assert(std::is_copy_constructible_v<LifecycleControlHandle>);
static_assert(std::is_nothrow_copy_constructible_v<LifecycleControlHandle>);
static_assert(std::is_copy_assignable_v<LifecycleControlHandle>);
static_assert(std::is_nothrow_copy_assignable_v<LifecycleControlHandle>);
static_assert(std::is_nothrow_move_constructible_v<LifecycleControlHandle>);
static_assert(std::is_nothrow_move_assignable_v<LifecycleControlHandle>);

enum class ProbeAction : std::uint8_t {
  kNone,
  kBlock,
  kRequestSelf,
  kRequestSelfThenFail,
  kRequestCross,
};

enum class StartStopRegistration : std::uint8_t {
  kRequired,
  kOptional,
  kAbsent,
};

enum class ProbeEventKind : std::uint8_t {
  kLifecycle,
  kComputeEntered,
  kRestartSubmitted,
  kComputeReturned,
};

struct ProbeEvent {
  ProbeEventKind kind{ProbeEventKind::kLifecycle};
  std::int32_t identity{};
  LifecycleStage stage{LifecycleStage::kConfigure};
  LifecycleTransitionPhase phase{LifecycleTransitionPhase::kNone};
  ParamGeneration params_generation{};
  Tag tag{};
  detail::RuntimeCallbackIdentity callback_identity{};
};

struct LifecycleFailurePoint {
  std::int32_t identity{};
  LifecycleStage stage{LifecycleStage::kConfigure};
  LifecycleTransitionPhase phase{LifecycleTransitionPhase::kNone};
};

struct LifecycleControlProbeState {
  static void reset() {
    const std::lock_guard lock(mutex);
    events.clear();
    cross_target = {};
    cross_target_ready = false;
    release_compute = false;
    request_finished = false;
    request_accepted = false;
    request_error = ErrorCode::kSuccess;
    request_receipt = {};
    lifecycle_block_enabled = false;
    lifecycle_block_entered = false;
    lifecycle_block_released = false;
    readiness_polled = false;
    lifecycle_failures.clear();
    clock_now_ns.store(0, std::memory_order_relaxed);
  }

  static void record(ProbeEvent event) {
    const std::lock_guard lock(mutex);
    events.push_back(event);
    cv.notify_all();
  }

  [[nodiscard]] static bool wait_for_event(ProbeEventKind kind, std::int32_t identity) {
    std::unique_lock lock(mutex);
    return cv.wait_for(lock, 5s, [=] {
      return std::any_of(events.begin(), events.end(), [=](const ProbeEvent& event) {
        return event.kind == kind && event.identity == identity;
      });
    });
  }

  [[nodiscard]] static bool wait_for_compute_generation(std::int32_t identity,
                                                        std::uint32_t generation) {
    std::unique_lock lock(mutex);
    return cv.wait_for(lock, 5s, [=] {
      return std::any_of(events.begin(), events.end(), [=](const ProbeEvent& event) {
        return event.kind == ProbeEventKind::kComputeEntered && event.identity == identity &&
               event.tag.generation == generation;
      });
    });
  }

  [[nodiscard]] static bool wait_for_lifecycle(std::int32_t identity, LifecycleStage stage,
                                               LifecycleTransitionPhase phase) {
    std::unique_lock lock(mutex);
    return cv.wait_for(lock, 5s, [=] {
      return std::any_of(events.begin(), events.end(), [=](const ProbeEvent& event) {
        return event.kind == ProbeEventKind::kLifecycle && event.identity == identity &&
               event.stage == stage && event.phase == phase;
      });
    });
  }

  [[nodiscard]] static bool wait_for_request() {
    std::unique_lock lock(mutex);
    return cv.wait_for(lock, 5s, [] { return request_finished; });
  }

  static void set_cross_target(OperatorRef target) {
    const std::lock_guard lock(mutex);
    cross_target = target;
    cross_target_ready = true;
    cv.notify_all();
  }

  [[nodiscard]] static OperatorRef wait_for_cross_target() {
    std::unique_lock lock(mutex);
    if (!cv.wait_for(lock, 5s, [] { return cross_target_ready; })) {
      return {};
    }
    return cross_target;
  }

  static void save_request(expected<LifecycleRestartReceipt, Error> result, std::int32_t identity) {
    const std::lock_guard lock(mutex);
    request_finished = true;
    request_accepted = result.has_value();
    if (result) {
      request_receipt = *result;
    } else {
      request_error = result.error().code;
    }
    events.push_back({.kind = ProbeEventKind::kRestartSubmitted, .identity = identity});
    cv.notify_all();
  }

  [[nodiscard]] static LifecycleRestartReceipt receipt() {
    const std::lock_guard lock(mutex);
    return request_receipt;
  }

  [[nodiscard]] static bool accepted() {
    const std::lock_guard lock(mutex);
    return request_accepted;
  }

  [[nodiscard]] static ErrorCode error() {
    const std::lock_guard lock(mutex);
    return request_error;
  }

  static void allow_compute_return() {
    const std::lock_guard lock(mutex);
    release_compute = true;
    cv.notify_all();
  }

  static void publish_readiness_poll() {
    const std::lock_guard lock(mutex);
    readiness_polled = true;
    cv.notify_all();
  }

  [[nodiscard]] static bool wait_for_readiness_poll() {
    std::unique_lock lock(mutex);
    return cv.wait_for(lock, 5s, [] { return readiness_polled; });
  }

  static void wait_until_released() {
    std::unique_lock lock(mutex);
    static_cast<void>(cv.wait_for(lock, 5s, [] { return release_compute; }));
  }

  static void block_lifecycle(std::int32_t identity, LifecycleStage stage,
                              LifecycleTransitionPhase phase) {
    const std::lock_guard lock(mutex);
    lifecycle_block_enabled = true;
    lifecycle_block_identity = identity;
    lifecycle_block_stage = stage;
    lifecycle_block_phase = phase;
    lifecycle_block_entered = false;
    lifecycle_block_released = false;
  }

  [[nodiscard]] static bool wait_for_lifecycle_block() {
    std::unique_lock lock(mutex);
    return cv.wait_for(lock, 5s, [] { return lifecycle_block_entered; });
  }

  static void release_lifecycle_block() {
    const std::lock_guard lock(mutex);
    lifecycle_block_released = true;
    cv.notify_all();
  }

  static void wait_if_lifecycle_blocked(std::int32_t identity, LifecycleStage stage,
                                        LifecycleTransitionPhase phase) {
    std::unique_lock lock(mutex);
    if (!lifecycle_block_enabled || lifecycle_block_identity != identity ||
        lifecycle_block_stage != stage || lifecycle_block_phase != phase) {
      return;
    }
    lifecycle_block_entered = true;
    cv.notify_all();
    static_cast<void>(cv.wait_for(lock, 5s, [] { return lifecycle_block_released; }));
  }

  static void fail_lifecycle_once(std::int32_t identity, LifecycleStage stage,
                                  LifecycleTransitionPhase phase) {
    const std::lock_guard lock(mutex);
    lifecycle_failures.push_back({.identity = identity, .stage = stage, .phase = phase});
  }

  [[nodiscard]] static bool consume_lifecycle_failure(std::int32_t identity, LifecycleStage stage,
                                                      LifecycleTransitionPhase phase) {
    const std::lock_guard lock(mutex);
    const auto failure = std::find_if(lifecycle_failures.begin(),
                                      lifecycle_failures.end(),
                                      [&](const LifecycleFailurePoint& candidate) {
                                        return candidate.identity == identity &&
                                               candidate.stage == stage && candidate.phase == phase;
                                      });
    if (failure == lifecycle_failures.end()) {
      return false;
    }
    lifecycle_failures.erase(failure);
    return true;
  }

  [[nodiscard]] static std::vector<ProbeEvent> snapshot() {
    const std::lock_guard lock(mutex);
    return events;
  }

  static inline std::mutex mutex;
  static inline std::condition_variable cv;
  static inline std::vector<ProbeEvent> events;
  static inline OperatorRef cross_target;
  static inline bool cross_target_ready{};
  static inline bool release_compute{};
  static inline bool request_finished{};
  static inline bool request_accepted{};
  static inline ErrorCode request_error{ErrorCode::kSuccess};
  static inline LifecycleRestartReceipt request_receipt;
  static inline bool lifecycle_block_enabled{};
  static inline std::int32_t lifecycle_block_identity{};
  static inline LifecycleStage lifecycle_block_stage{LifecycleStage::kConfigure};
  static inline LifecycleTransitionPhase lifecycle_block_phase{LifecycleTransitionPhase::kNone};
  static inline bool lifecycle_block_entered{};
  static inline bool lifecycle_block_released{};
  static inline bool readiness_polled{};
  static inline std::vector<LifecycleFailurePoint> lifecycle_failures;
  static inline std::atomic<std::int64_t> clock_now_ns{};
};

class LifecycleControlProbeClock final : public Clock {
 public:
  [[nodiscard]] double time() const override { return timestamp_to_time(timestamp()); }
  [[nodiscard]] std::int64_t timestamp() const override {
    return LifecycleControlProbeState::clock_now_ns.load(std::memory_order_relaxed);
  }
  [[nodiscard]] expected<void, Error> sleep_for(std::int64_t) override { return {}; }
  [[nodiscard]] expected<void, Error> sleep_until(std::int64_t) override { return {}; }
};

class SilentOpenPortBinding final : public detail::PortBinding {
 public:
  explicit SilentOpenPortBinding(const detail::RuntimePortBindingRequest& request) noexcept
      : source_(request.source),
        capacity_(request.capacity),
        source_generation_(request.source_generation) {}

  [[nodiscard]] expected<std::size_t, Error> drain(
      std::span<detail::RuntimeEvent>, detail::ReadinessErrorOrigin*) noexcept override {
    LifecycleControlProbeState::publish_readiness_poll();
    return 0U;
  }
  [[nodiscard]] std::size_t capacity() const noexcept override { return capacity_; }
  [[nodiscard]] bool closed() const noexcept override { return false; }
  [[nodiscard]] SourceId source() const noexcept override { return source_; }
  [[nodiscard]] expected<std::uint64_t, Error> advance_source_generation() noexcept override {
    if (source_generation_ == std::numeric_limits<std::uint64_t>::max()) {
      return make_unexpected(Error{ErrorCode::kResourceExhausted});
    }
    return ++source_generation_;
  }

 private:
  SourceId source_;
  std::size_t capacity_{};
  std::uint64_t source_generation_{};
};

class SilentOpenPortBindingFactory final : public detail::RuntimePortBindingFactory {
 public:
  [[nodiscard]] expected<std::unique_ptr<detail::PortBinding>, Error> bind(
      const detail::RuntimePortBindingRequest& request,
      TimePoint start_coordinate) noexcept override {
    if (!request.source || request.capacity == 0U || !request.reference_clock.valid() ||
        start_coordinate.clock_id != request.reference_clock) {
      return make_unexpected(
          Error{ErrorCode::kInvalidArgument, "RUNTIME_READINESS_BINDING_UNAVAILABLE"});
    }
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
    try {
#endif
      return std::unique_ptr<detail::PortBinding>{new SilentOpenPortBinding{request}};
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
    } catch (...) {
      return make_unexpected(
          Error{ErrorCode::kResourceExhausted, "RUNTIME_READINESS_BINDING_UNAVAILABLE"});
    }
#endif
  }
};

class LifecycleControlProbeOperator final : public Operator<> {
 public:
  LifecycleControlProbeOperator(
      std::int32_t identity, ProbeAction action,
      StartStopRegistration start_stop_registration = StartStopRegistration::kRequired,
      bool deadline_enabled = false)
      : identity_(identity),
        action_(action),
        start_stop_registration_(start_stop_registration),
        deadline_enabled_(deadline_enabled) {}

  void setup(OperatorSpec& spec) override {
    spin_ = holoscan::condition(
        "activation",
        &std::remove_cvref_t<decltype(*this)>::condition_ready,
        holoscan::ConditionOptions{.invocation_budget = std::chrono::milliseconds{500}});
    auto& lifecycle = spec.lifecycle();
    lifecycle.stage(LifecycleStage::kConfigure, &LifecycleControlProbeOperator::configure)
        .stage(LifecycleStage::kDiscover, &LifecycleControlProbeOperator::discover)
        .stage(LifecycleStage::kAllocate, &LifecycleControlProbeOperator::allocate)
        .stage(LifecycleStage::kWarmUp, &LifecycleControlProbeOperator::warm_up)
        .stage(LifecycleStage::kArm, &LifecycleControlProbeOperator::arm)
        .stage(LifecycleStage::kRelease, &LifecycleControlProbeOperator::release);
    if (start_stop_registration_ == StartStopRegistration::kRequired) {
      lifecycle.stage(LifecycleStage::kStart, &LifecycleControlProbeOperator::on_start)
          .stage(LifecycleStage::kStop, &LifecycleControlProbeOperator::on_stop);
    } else if (start_stop_registration_ == StartStopRegistration::kOptional) {
      lifecycle.optional(LifecycleStage::kStart, &LifecycleControlProbeOperator::on_start)
          .optional(LifecycleStage::kStop, &LifecycleControlProbeOperator::on_stop);
    }
  }

  [[nodiscard]] Contract contract() const override {
    Contract result;
    result.trigger(
        OnCondition{spin_, holoscan::ConditionFiring::kRisingEdge, spin_condition_clock_});
    if (deadline_enabled_) {
      result.max_start_delay(5ns).on_violation(OnViolation::kEmitWitness);
    }
    return result;
  }

  [[nodiscard]] expected<void, Error> compute(ExecutionContext& context) override {
    LifecycleControlProbeState::record(
        {.kind = ProbeEventKind::kComputeEntered, .identity = identity_, .tag = context.tag()});
    if (action_ == ProbeAction::kRequestSelf || action_ == ProbeAction::kRequestSelfThenFail) {
      LifecycleControlProbeState::save_request(context.request_restart(), identity_);
    } else if (action_ == ProbeAction::kRequestCross) {
      const OperatorRef target = LifecycleControlProbeState::wait_for_cross_target();
      LifecycleControlProbeState::save_request(context.request_restart(target), identity_);
    }
    if (action_ != ProbeAction::kNone) {
      LifecycleControlProbeState::wait_until_released();
    }
    LifecycleControlProbeState::record(
        {.kind = ProbeEventKind::kComputeReturned, .identity = identity_, .tag = context.tag()});
    if (action_ == ProbeAction::kRequestSelfThenFail) {
      return make_unexpected(
          Error{ErrorCode::kFailure, "compute failure after queued self restart"});
    }
    return {};
  }

  LifecycleStatus checkpoint(LifecycleContext& context, LifecycleStage stage) noexcept {
    LifecycleControlProbeState::record({
        .kind = ProbeEventKind::kLifecycle,
        .identity = identity_,
        .stage = stage,
        .phase = context.transition_phase(),
        .params_generation = context.params_generation(),
        .callback_identity = detail::runtime_callback_identity(),
    });
    LifecycleControlProbeState::wait_if_lifecycle_blocked(
        identity_, stage, context.transition_phase());
    if (LifecycleControlProbeState::consume_lifecycle_failure(
            identity_, stage, context.transition_phase())) {
      return LifecycleStatus::kFatalFailure;
    }
    return LifecycleStatus::kOk;
  }

  LifecycleStatus configure(LifecycleContext& context) noexcept {
    return checkpoint(context, LifecycleStage::kConfigure);
  }
  LifecycleStatus discover(LifecycleContext& context) noexcept {
    return checkpoint(context, LifecycleStage::kDiscover);
  }
  LifecycleStatus allocate(LifecycleContext& context) noexcept {
    return checkpoint(context, LifecycleStage::kAllocate);
  }
  LifecycleStatus warm_up(LifecycleContext& context) noexcept {
    return checkpoint(context, LifecycleStage::kWarmUp);
  }
  LifecycleStatus arm(LifecycleContext& context) noexcept {
    return checkpoint(context, LifecycleStage::kArm);
  }
  LifecycleStatus on_start(LifecycleContext& context) noexcept {
    return checkpoint(context, LifecycleStage::kStart);
  }
  LifecycleStatus on_stop(LifecycleContext& context) noexcept {
    return checkpoint(context, LifecycleStage::kStop);
  }
  LifecycleStatus release(LifecycleContext& context) noexcept {
    return checkpoint(context, LifecycleStage::kRelease);
  }

 private:
  holoscan::ConditionBinding spin_;
  holoscan::ClockKey spin_condition_clock_;
  bool condition_ready() const noexcept { return true; }
  std::int32_t identity_{};
  ProbeAction action_{ProbeAction::kNone};
  StartStopRegistration start_stop_registration_{StartStopRegistration::kRequired};
  bool deadline_enabled_{};
};

struct DiscoverPrefixProbe {
  std::atomic<unsigned> discoveries{};
  std::atomic<unsigned> releases{};
  std::atomic_bool complete_after_rollback{};
  std::atomic_bool retained_compute{};
};

// Only Discover creates state. Logical Allocate/Start checkpoints must not acquire a Release
// obligation when a later owner's partial restart fails.
class DiscoverPrefixOperator final : public Operator<> {
 public:
  explicit DiscoverPrefixOperator(std::shared_ptr<DiscoverPrefixProbe> probe)
      : probe_(std::move(probe)) {}
  void setup(OperatorSpec& spec) override {
    spec.lifecycle()
        .stage(LifecycleStage::kDiscover, &DiscoverPrefixOperator::discover)
        .stage(LifecycleStage::kRelease, &DiscoverPrefixOperator::release);
  }
  [[nodiscard]] Contract contract() const override { return Contract{}.trigger(OnClock{1ms}); }
  LifecycleStatus discover(LifecycleContext& context) noexcept {
    sentinel_ = std::make_unique<unsigned>(++probe_->discoveries);
    original_ = sentinel_.get();
    record(context, LifecycleStage::kDiscover);
    return LifecycleStatus::kOk;
  }
  LifecycleStatus release(LifecycleContext& context) noexcept {
    record(context, LifecycleStage::kRelease);
    if (context.transition_phase() == LifecycleTransitionPhase::kPreRestartTeardown)
      return LifecycleStatus::kOk;
    ++probe_->releases;
    sentinel_.reset();
    return LifecycleStatus::kOk;
  }
  [[nodiscard]] expected<void, Error> compute(ExecutionContext& context) override {
    LifecycleControlProbeState::record(
        {.kind = ProbeEventKind::kComputeEntered, .identity = 1, .tag = context.tag()});
    if (probe_->complete_after_rollback.load(std::memory_order_acquire)) {
      probe_->retained_compute = sentinel_ && sentinel_.get() == original_ && *sentinel_ == 1U;
      context.request_completion();
    }
    return {};
  }

 private:
  static void record(const LifecycleContext& context, LifecycleStage stage) {
    LifecycleControlProbeState::record({.kind = ProbeEventKind::kLifecycle,
                                        .identity = 1,
                                        .stage = stage,
                                        .phase = context.transition_phase()});
  }
  std::shared_ptr<DiscoverPrefixProbe> probe_;
  std::unique_ptr<unsigned> sentinel_;
  const unsigned* original_{};
};

class LifecycleClockRestartProbeOperator final : public Operator<> {
 public:
  LifecycleClockRestartProbeOperator(std::int32_t identity, ProbeAction action)
      : identity_(identity), action_(action) {}

  void setup(OperatorSpec& spec) override {
    spec.lifecycle()
        .stage(LifecycleStage::kConfigure, &LifecycleClockRestartProbeOperator::configure)
        .stage(LifecycleStage::kDiscover, &LifecycleClockRestartProbeOperator::discover)
        .stage(LifecycleStage::kAllocate, &LifecycleClockRestartProbeOperator::allocate)
        .stage(LifecycleStage::kWarmUp, &LifecycleClockRestartProbeOperator::warm_up)
        .stage(LifecycleStage::kArm, &LifecycleClockRestartProbeOperator::arm)
        .stage(LifecycleStage::kStart, &LifecycleClockRestartProbeOperator::on_start)
        .stage(LifecycleStage::kStop, &LifecycleClockRestartProbeOperator::on_stop)
        .stage(LifecycleStage::kRelease, &LifecycleClockRestartProbeOperator::release);
  }

  [[nodiscard]] Contract contract() const override {
    Contract result;
    result.trigger(OnClock{.period = 1ns});
    return result;
  }

  [[nodiscard]] expected<void, Error> compute(ExecutionContext& context) override {
    LifecycleControlProbeState::record(
        {.kind = ProbeEventKind::kComputeEntered, .identity = identity_, .tag = context.tag()});
    if (action_ == ProbeAction::kRequestSelf) {
      LifecycleControlProbeState::save_request(context.request_restart(), identity_);
      LifecycleControlProbeState::wait_until_released();
    } else if (action_ == ProbeAction::kRequestCross) {
      const OperatorRef target = LifecycleControlProbeState::wait_for_cross_target();
      LifecycleControlProbeState::save_request(context.request_restart(target), identity_);
      LifecycleControlProbeState::wait_until_released();
    }
    LifecycleControlProbeState::record(
        {.kind = ProbeEventKind::kComputeReturned, .identity = identity_, .tag = context.tag()});
    return {};
  }

  LifecycleStatus checkpoint(LifecycleContext& context, LifecycleStage stage) noexcept {
    LifecycleControlProbeState::record({
        .kind = ProbeEventKind::kLifecycle,
        .identity = identity_,
        .stage = stage,
        .phase = context.transition_phase(),
        .params_generation = context.params_generation(),
        .callback_identity = detail::runtime_callback_identity(),
    });
    if (LifecycleControlProbeState::consume_lifecycle_failure(
            identity_, stage, context.transition_phase())) {
      const auto phase = context.transition_phase();
      context.report_error(phase == LifecycleTransitionPhase::kRestartForward
                               ? ErrorCode::kInvalidArgument
                               : ErrorCode::kFailure,
                           phase == LifecycleTransitionPhase::kRestartForward
                               ? "candidate warm-up failure"
                               : (phase == LifecycleTransitionPhase::kForwardRollback
                                      ? "candidate rollback failure"
                                      : "previous lifecycle restoration failure"));
      return LifecycleStatus::kFatalFailure;
    }
    return LifecycleStatus::kOk;
  }

  LifecycleStatus configure(LifecycleContext& context) noexcept {
    return checkpoint(context, LifecycleStage::kConfigure);
  }
  LifecycleStatus discover(LifecycleContext& context) noexcept {
    return checkpoint(context, LifecycleStage::kDiscover);
  }
  LifecycleStatus allocate(LifecycleContext& context) noexcept {
    return checkpoint(context, LifecycleStage::kAllocate);
  }
  LifecycleStatus warm_up(LifecycleContext& context) noexcept {
    return checkpoint(context, LifecycleStage::kWarmUp);
  }
  LifecycleStatus arm(LifecycleContext& context) noexcept {
    return checkpoint(context, LifecycleStage::kArm);
  }
  LifecycleStatus on_start(LifecycleContext& context) noexcept {
    return checkpoint(context, LifecycleStage::kStart);
  }
  LifecycleStatus on_stop(LifecycleContext& context) noexcept {
    return checkpoint(context, LifecycleStage::kStop);
  }
  LifecycleStatus release(LifecycleContext& context) noexcept {
    return checkpoint(context, LifecycleStage::kRelease);
  }

 private:
  std::int32_t identity_{};
  ProbeAction action_{ProbeAction::kNone};
};

enum class TargetBindingCase : std::uint8_t {
  kSelf,
  kCrossRef,
  kCrossPath,
  kAlreadyRunBound,
  kForeignRun,
  kForeignPlan,
  kUnresolvedRef,
  kUnresolvedPath,
  kTargetNotAdmitted,
  kSelfNotAllowed,
  kCrossNotAllowed,
};

struct TargetBindingObservation {
  TargetBindingCase test_case{TargetBindingCase::kSelf};
  bool success{};
  OperatorRef target{};
  ErrorCode error{ErrorCode::kSuccess};
};

struct LifecycleTargetBindingProbeState {
  static void reset(OperatorRef first, OperatorRef second, OperatorRef third,
                    OperatorPath second_path, OperatorPath missing_path) {
    const std::lock_guard lock(mutex);
    first_target = first;
    second_target = second;
    third_target = third;
    authorized_path = std::move(second_path);
    unresolved_path = std::move(missing_path);
    observations.clear();
    completed_callbacks = 0U;
  }

  static void record(TargetBindingCase test_case, expected<OperatorRef, Error> result) {
    const std::lock_guard lock(mutex);
    observations.push_back({
        .test_case = test_case,
        .success = result.has_value(),
        .target = result ? *result : OperatorRef{},
        .error = result ? ErrorCode::kSuccess : result.error().code,
    });
  }

  static void exercise(std::int32_t identity, LifecycleContext& context) {
    if (identity == 1) {
      record(TargetBindingCase::kSelf, context.restart_target(first_target));
      const auto cross = context.restart_target(second_target);
      record(TargetBindingCase::kCrossRef, cross);
      record(TargetBindingCase::kCrossPath, context.restart_target(authorized_path));
      if (cross) {
        record(TargetBindingCase::kAlreadyRunBound, context.restart_target(*cross));
        OperatorRef foreign_run = *cross;
        ++foreign_run.run_generation;
        record(TargetBindingCase::kForeignRun, context.restart_target(foreign_run));
      }
      OperatorRef foreign_plan = second_target;
      ++foreign_plan.plan_generation;
      record(TargetBindingCase::kForeignPlan, context.restart_target(foreign_plan));
      OperatorRef unresolved = second_target;
      unresolved.id = std::numeric_limits<OperatorInstanceId>::max();
      record(TargetBindingCase::kUnresolvedRef, context.restart_target(unresolved));
      record(TargetBindingCase::kUnresolvedPath, context.restart_target(unresolved_path));
      record(TargetBindingCase::kTargetNotAdmitted, context.restart_target(third_target));
    } else if (identity == 2) {
      record(TargetBindingCase::kSelfNotAllowed, context.restart_target(second_target));
      record(TargetBindingCase::kCrossNotAllowed, context.restart_target(first_target));
    }
    {
      const std::lock_guard lock(mutex);
      ++completed_callbacks;
    }
    cv.notify_all();
  }

  [[nodiscard]] static bool wait_for_callbacks() {
    std::unique_lock lock(mutex);
    return cv.wait_for(lock, 5s, [] { return completed_callbacks == 3U; });
  }

  [[nodiscard]] static std::vector<TargetBindingObservation> snapshot() {
    const std::lock_guard lock(mutex);
    return observations;
  }

  static inline std::mutex mutex;
  static inline std::condition_variable cv;
  static inline OperatorRef first_target;
  static inline OperatorRef second_target;
  static inline OperatorRef third_target;
  static inline OperatorPath authorized_path;
  static inline OperatorPath unresolved_path;
  static inline std::vector<TargetBindingObservation> observations;
  static inline std::size_t completed_callbacks{};
};

class LifecycleTargetBindingProbeOperator final : public Operator<> {
 public:
  explicit LifecycleTargetBindingProbeOperator(std::int32_t identity) : identity_(identity) {}

  void setup(OperatorSpec& spec) override {
    spin_ = holoscan::condition(
        "activation",
        &std::remove_cvref_t<decltype(*this)>::condition_ready,
        holoscan::ConditionOptions{.invocation_budget = std::chrono::milliseconds{500}});
    spec.lifecycle().stage(LifecycleStage::kConfigure,
                           &LifecycleTargetBindingProbeOperator::configure);
  }

  [[nodiscard]] Contract contract() const override {
    Contract result;
    result.trigger(
        OnCondition{spin_, holoscan::ConditionFiring::kRisingEdge, spin_condition_clock_});
    return result;
  }

  [[nodiscard]] expected<void, Error> compute(ExecutionContext&) override { return {}; }

  LifecycleStatus configure(LifecycleContext& context) noexcept {
    LifecycleTargetBindingProbeState::exercise(identity_, context);
    return LifecycleStatus::kOk;
  }

 private:
  holoscan::ConditionBinding spin_;
  holoscan::ClockKey spin_condition_clock_;
  bool condition_ready() const noexcept { return true; }
  std::int32_t identity_{};
};

class ComputeReleaseGuard {
 public:
  ComputeReleaseGuard() = default;
  ComputeReleaseGuard(const ComputeReleaseGuard&) = delete;
  ComputeReleaseGuard& operator=(const ComputeReleaseGuard&) = delete;
  ~ComputeReleaseGuard() { LifecycleControlProbeState::allow_compute_return(); }
};

class PreDispatchReleaseGuard {
 public:
  explicit PreDispatchReleaseGuard(std::shared_ptr<detail::RuntimePreDispatchTestControl> control)
      : control_(std::move(control)) {}
  PreDispatchReleaseGuard(const PreDispatchReleaseGuard&) = delete;
  PreDispatchReleaseGuard& operator=(const PreDispatchReleaseGuard&) = delete;
  ~PreDispatchReleaseGuard() {
    if (control_ != nullptr) {
      control_->release();
    }
  }

 private:
  std::shared_ptr<detail::RuntimePreDispatchTestControl> control_;
};

[[nodiscard]] LifecycleTransactionOptions ample_lifecycle_capacity(
    std::uint32_t max_pending_requests = 64U) {
  return LifecycleTransactionOptions{
      .max_pending_requests = max_pending_requests,
      .max_pending_transactions = 64U,
      .max_receipts = 128U,
      .max_fenced_operators = 64U,
      .max_candidate_generations = 64U,
      .max_events = 1024U,
      .max_audit_records = 128U,
      .max_quiesce_records = 256U,
      .max_rollback_records = 256U,
  };
}

class AdvisoryRestartProbe final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.lifecycle().stage(LifecycleStage::kConfigure, &AdvisoryRestartProbe::configure);
  }
  Contract contract() const override {
    Contract result;
    result.trigger(OnClock{.period = 1ms});
    return result;
  }
  expected<void, Error> compute(ExecutionContext& context) override {
    if (requests_++ == 15U) {
      context.request_completion();
      return {};
    }
    auto requested = context.request_restart();
    if (!requested) {
      return make_unexpected(std::move(requested.error()));
    }
    return {};
  }
  LifecycleStatus configure(LifecycleContext& context) noexcept {
    if (context.transition_phase() != LifecycleTransitionPhase::kRestartForward) {
      return LifecycleStatus::kOk;
    }
    context.report_error(ErrorCode::kInvalidArgument, "recoverable restart failure");
    return LifecycleStatus::kFatalFailure;
  }

 private:
  std::size_t requests_{};
};

TEST(LifecycleControl, RecoveredRestartOverflowRemainsASuccessfulAdvisoryReport) {
  Graph graph{"advisory-restart-overflow"};
  const auto probe = graph.op<AdvisoryRestartProbe>("probe");
  graph.lifecycle().allow_self_restart(probe);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  CompileOptions options;
  options.lifecycle_transactions = ample_lifecycle_capacity();
  const auto plan = compile(graph, options);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
  ASSERT_EQ(session.diagnostics().size(), 15U);
  EXPECT_EQ(session.diagnostics().back().token, "RUNTIME_DIAGNOSTIC_CAPACITY_EXHAUSTED");
  for (const auto& diagnostic : session.diagnostics()) {
    EXPECT_EQ(diagnostic.severity, DiagnosticSeverity::kWarning);
  }
}

[[nodiscard]] LifecycleTransactionOptions exact_active_successor_capacity() {
  return LifecycleTransactionOptions{
      .max_pending_requests = 2U,
      .max_pending_transactions = 2U,
      .max_receipts = 4U,
      .max_fenced_operators = 2U,
      .max_candidate_generations = 2U,
      .max_events = 32U,
      .max_audit_records = 4U,
      .max_quiesce_records = 4U,
      .max_rollback_records = 4U,
  };
}

[[nodiscard]] bool same_capacity(const LifecycleTransactionCapacityValues& left,
                                 const LifecycleTransactionCapacityValues& right) {
  return left.max_pending_requests == right.max_pending_requests &&
         left.max_pending_transactions == right.max_pending_transactions &&
         left.max_receipts == right.max_receipts &&
         left.max_fenced_operators == right.max_fenced_operators &&
         left.max_candidate_generations == right.max_candidate_generations &&
         left.max_events == right.max_events && left.max_audit_records == right.max_audit_records &&
         left.max_quiesce_records == right.max_quiesce_records &&
         left.max_rollback_records == right.max_rollback_records;
}

struct LifecyclePlanOptions {
  ProbeAction first_action{ProbeAction::kBlock};
  bool lifecycle_transactions{true};
  bool allow_cross_request{true};
  std::uint32_t max_pending_requests{64U};
  bool exact_active_successor_capacity{};
  StartStopRegistration start_stop_registration{StartStopRegistration::kRequired};
  bool deadline_second{};
};

[[nodiscard]] ExecutionPlan make_lifecycle_control_plan(LifecyclePlanOptions requested = {}) {
  Graph graph{"lifecycle-control-runtime"};
  const auto first = graph.op<LifecycleControlProbeOperator>(
      "first", 1, requested.first_action, requested.start_stop_registration);
  const auto second = graph.op<LifecycleControlProbeOperator>("second",
                                                              2,
                                                              ProbeAction::kNone,
                                                              requested.start_stop_registration,
                                                              requested.deadline_second);
  graph.partition("first-spin-worker").add(first);
  graph.partition("second-spin-worker").add(second);
  graph.lifecycle().allow_self_restart(first).allow_external_restart(first).allow_external_restart(
      second);
  if (requested.allow_cross_request) {
    graph.lifecycle().allow_restart_request(first, second);
  }
  const ClockKey clock = graph.add_clock<LifecycleControlProbeClock>("control-clock");
  graph.set_default_clock(clock);

  CompileOptions options;
  options.deployment
      .bind_thread_placement("first-spin-worker", ThreadPlacement{.wake_mode = WakeMode::kBusyPoll})
      .bind_thread_placement("second-spin-worker",
                             ThreadPlacement{.wake_mode = WakeMode::kBusyPoll});
  if (requested.lifecycle_transactions) {
    options.lifecycle_transactions = requested.exact_active_successor_capacity
                                         ? exact_active_successor_capacity()
                                         : ample_lifecycle_capacity(requested.max_pending_requests);
  }
  return test::enable_direct_runtime(compile(graph, options));
}

[[nodiscard]] ExecutionPlan make_idle_lifecycle_control_plan() {
  const ExecutionPlan direct = make_lifecycle_control_plan({.first_action = ProbeAction::kNone});
  return detail::RuntimeTestPlanAccess::with_port_binding_factory(
      direct, std::make_shared<SilentOpenPortBindingFactory>());
}

[[nodiscard]] ExecutionPlan make_lifecycle_clock_restart_plan() {
  Graph graph{"lifecycle-clock-restart-runtime"};
  const auto first =
      graph.op<LifecycleClockRestartProbeOperator>("first", 1, ProbeAction::kRequestCross);
  const auto second = graph.op<LifecycleClockRestartProbeOperator>("second", 2, ProbeAction::kNone);
  graph.partition("first-clock-worker").add(first);
  graph.partition("second-clock-worker").add(second);
  graph.lifecycle().allow_external_restart(second).allow_restart_request(first, second);
  const ClockKey clock = graph.add_clock<LifecycleControlProbeClock>("control-clock");
  graph.set_default_clock(clock);

  CompileOptions options;
  options.deployment
      .bind_thread_placement("first-clock-worker",
                             ThreadPlacement{.wake_mode = WakeMode::kBusyPoll})
      .bind_thread_placement("second-clock-worker",
                             ThreadPlacement{.wake_mode = WakeMode::kBusyPoll});
  options.lifecycle_transactions = ample_lifecycle_capacity();
  return compile(graph, options);
}

[[nodiscard]] ExecutionPlan make_lifecycle_dependency_closure_restart_plan() {
  Graph graph{"lifecycle-dependency-closure-restart-runtime"};
  const auto requester =
      graph.op<LifecycleClockRestartProbeOperator>("a_requester", 1, ProbeAction::kRequestCross);
  const auto target =
      graph.op<LifecycleClockRestartProbeOperator>("b_target", 2, ProbeAction::kNone);
  const auto unrelated =
      graph.op<LifecycleClockRestartProbeOperator>("c_unrelated", 4, ProbeAction::kNone);
  const auto dependent =
      graph.op<LifecycleClockRestartProbeOperator>("d_dependent", 3, ProbeAction::kNone);
  graph.partition("requester-clock-worker").add(requester);
  graph.partition("target-clock-worker").add(target);
  graph.partition("unrelated-clock-worker").add(unrelated);
  graph.partition("dependent-clock-worker").add(dependent);
  graph.lifecycle()
      .before(target, dependent, LifecycleStage::kStart)
      .allow_external_restart(target)
      .allow_restart_request(requester, target);
  const ClockKey clock = graph.add_clock<LifecycleControlProbeClock>("control-clock");
  graph.set_default_clock(clock);

  CompileOptions options;
  options.deployment
      .bind_thread_placement("requester-clock-worker",
                             ThreadPlacement{.wake_mode = WakeMode::kBusyPoll})
      .bind_thread_placement("target-clock-worker",
                             ThreadPlacement{.wake_mode = WakeMode::kBusyPoll})
      .bind_thread_placement("unrelated-clock-worker",
                             ThreadPlacement{.wake_mode = WakeMode::kBusyPoll})
      .bind_thread_placement("dependent-clock-worker",
                             ThreadPlacement{.wake_mode = WakeMode::kBusyPoll});
  options.lifecycle_transactions = ample_lifecycle_capacity();
  return compile(graph, options);
}

[[nodiscard]] ExecutionPlan make_lifecycle_target_binding_plan() {
  Graph graph{"lifecycle-target-binding-runtime"};
  const auto first = graph.op<LifecycleTargetBindingProbeOperator>("first", 1);
  const auto second = graph.op<LifecycleTargetBindingProbeOperator>("second", 2);
  const auto third = graph.op<LifecycleTargetBindingProbeOperator>("third", 3);
  graph.partition("first-binding-worker").add(first);
  graph.partition("second-binding-worker").add(second);
  graph.partition("third-binding-worker").add(third);
  graph.lifecycle().allow_self_restart(first).allow_external_restart(second).allow_restart_request(
      first, second);
  const ClockKey clock = graph.add_clock<LifecycleControlProbeClock>("binding-clock");
  graph.set_default_clock(clock);

  CompileOptions options;
  options.deployment
      .bind_thread_placement("first-binding-worker",
                             ThreadPlacement{.wake_mode = WakeMode::kBusyPoll})
      .bind_thread_placement("second-binding-worker",
                             ThreadPlacement{.wake_mode = WakeMode::kBusyPoll})
      .bind_thread_placement("third-binding-worker",
                             ThreadPlacement{.wake_mode = WakeMode::kBusyPoll});
  options.lifecycle_transactions = ample_lifecycle_capacity();
  return test::enable_direct_runtime(compile(graph, options));
}

[[nodiscard]] OperatorRef plan_target(const ExecutionPlan& plan, std::size_t index) {
  return plan.lifecycle_restart_targets()[index].target;
}

[[nodiscard]] bool terminal(LifecycleTransactionState state) noexcept {
  return state == LifecycleTransactionState::kAcceptedNoChange ||
         state == LifecycleTransactionState::kPublished ||
         state == LifecycleTransactionState::kSuperseded ||
         state == LifecycleTransactionState::kCanceled ||
         state == LifecycleTransactionState::kRolledBack ||
         state == LifecycleTransactionState::kFailedStopped;
}

[[nodiscard]] std::size_t first_event_index(std::span<const ProbeEvent> events, ProbeEventKind kind,
                                            std::int32_t identity) {
  const auto found = std::find_if(events.begin(), events.end(), [=](const ProbeEvent& event) {
    return event.kind == kind && event.identity == identity;
  });
  return found == events.end() ? events.size()
                               : static_cast<std::size_t>(std::distance(events.begin(), found));
}

[[nodiscard]] std::size_t first_phase_index(std::span<const ProbeEvent> events,
                                            std::int32_t identity, LifecycleTransitionPhase phase) {
  const auto found = std::find_if(events.begin(), events.end(), [=](const ProbeEvent& event) {
    return event.kind == ProbeEventKind::kLifecycle && event.identity == identity &&
           event.phase == phase;
  });
  return found == events.end() ? events.size()
                               : static_cast<std::size_t>(std::distance(events.begin(), found));
}

[[nodiscard]] std::size_t event_count(std::span<const ProbeEvent> events, std::int32_t identity,
                                      LifecycleStage stage, LifecycleTransitionPhase phase) {
  return static_cast<std::size_t>(
      std::count_if(events.begin(), events.end(), [=](const ProbeEvent& event) {
        return event.kind == ProbeEventKind::kLifecycle && event.identity == identity &&
               event.stage == stage && event.phase == phase;
      }));
}

[[nodiscard]] bool all_lifecycle_generations_are_zero(std::span<const ProbeEvent> events) {
  return std::all_of(events.begin(), events.end(), [](const ProbeEvent& event) {
    return event.kind != ProbeEventKind::kLifecycle || event.params_generation == 0U;
  });
}

[[nodiscard]] std::string diagnostic_tokens(const RunSession& session) {
  std::string result;
  for (const Diagnostic& diagnostic : session.diagnostics()) {
    if (!result.empty()) {
      result += ',';
    }
    result += diagnostic.token;
  }
  return result;
}

void expect_lifecycle_failure(const detail::LifecycleExecutionFailure& failure,
                              detail::LifecycleNodeId node_id, LifecycleStage stage,
                              LifecycleTransitionPhase phase) {
  EXPECT_TRUE(failure.present);
  EXPECT_EQ(failure.node_id, node_id);
  EXPECT_EQ(failure.stage, stage);
  EXPECT_EQ(failure.phase, phase);
  EXPECT_EQ(failure.status, LifecycleStatus::kFatalFailure);
}

void expect_no_lifecycle_failure(const detail::LifecycleExecutionFailure& failure) {
  EXPECT_FALSE(failure.present);
}

void expect_public_lifecycle_cause(const RunSession& session, LifecycleTransactionId transaction,
                                   LifecycleStage stage, LifecycleTransitionPhase phase,
                                   DiagnosticFailureRole role) {
  const auto diagnostics = session.diagnostics();
  const auto found = std::find_if(diagnostics.begin(), diagnostics.end(), [&](const auto& row) {
    return row.detail && row.detail->stage == stage && row.detail->phase == phase;
  });
  ASSERT_NE(found, diagnostics.end());
  const auto& found_detail = found->detail;
  if (!found_detail.has_value()) {
    FAIL() << "Expected diagnostic detail";
  }
  EXPECT_EQ(found_detail->transaction_id, transaction);
  EXPECT_EQ(found_detail->role, role);
  EXPECT_FALSE(found_detail->operator_path.empty());
  EXPECT_EQ(found_detail->error.code, ErrorCode::kLifecycleStageFailed);
  EXPECT_FALSE(found_detail->error.message.empty());
  EXPECT_EQ(found_detail->primary_diagnostic_index, 0U);
}

// REQ: RUNTIME-008
TEST(LifecycleControl, ColdContextBindsOnlyAdmittedAuthorizedTargets) {
  const ExecutionPlan plan = make_lifecycle_target_binding_plan();
  ASSERT_TRUE(plan.ok()) << plan.json();
  ASSERT_EQ(plan.lifecycle_restart_targets().size(), 3U);
  ASSERT_EQ(plan.operator_parameters().size(), 3U);
  const OperatorRef first = plan_target(plan, 0U);
  const OperatorRef second = plan_target(plan, 1U);
  const OperatorRef third = plan_target(plan, 2U);
  auto second_path = OperatorPath::parse(plan.operator_parameters()[1].operator_path);
  auto missing_path = OperatorPath::parse("missing");
  ASSERT_TRUE(second_path);
  ASSERT_TRUE(missing_path);
  // Key setup: three operators with distinct authorization levels; first can self/cross restart,
  // second can only receive external restart, third has no authorization.
  LifecycleTargetBindingProbeState::reset(
      first, second, third, std::move(second_path).value(), std::move(missing_path).value());

  RunSession session = run_async(plan);
  ASSERT_TRUE(LifecycleTargetBindingProbeState::wait_for_callbacks()) << diagnostic_tokens(session);
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kCompleted) << diagnostic_tokens(session);

  const std::vector observations = LifecycleTargetBindingProbeState::snapshot();
  const auto find = [&](TargetBindingCase test_case) -> const TargetBindingObservation& {
    const auto found = std::find_if(observations.begin(),
                                    observations.end(),
                                    [&](const auto& item) { return item.test_case == test_case; });
    if (found == observations.end()) {
      ADD_FAILURE() << "missing target-binding observation "
                    << static_cast<std::uint32_t>(test_case);
      static const TargetBindingObservation missing;
      return missing;
    }
    return *found;
  };
  // Key assertion: self/cross-ref/cross-path all succeed and return run-bound refs;
  // every invalid or unauthorized case returns the expected error code.
  for (const TargetBindingCase test_case :
       {TargetBindingCase::kSelf, TargetBindingCase::kCrossRef, TargetBindingCase::kCrossPath}) {
    const auto& observation = find(test_case);
    EXPECT_TRUE(observation.success);
    EXPECT_TRUE(observation.target.run_bound());
    EXPECT_EQ(observation.target.plan_generation, first.plan_generation);
  }
  EXPECT_EQ(find(TargetBindingCase::kSelf).target.id, first.id);
  EXPECT_EQ(find(TargetBindingCase::kCrossRef).target.id, second.id);
  EXPECT_EQ(find(TargetBindingCase::kCrossPath).target, find(TargetBindingCase::kCrossRef).target);

  EXPECT_EQ(find(TargetBindingCase::kAlreadyRunBound).error, ErrorCode::kStaleOperatorRef);
  EXPECT_EQ(find(TargetBindingCase::kForeignRun).error, ErrorCode::kCrossSessionOperatorRef);
  EXPECT_EQ(find(TargetBindingCase::kForeignPlan).error, ErrorCode::kStaleOperatorRef);
  EXPECT_EQ(find(TargetBindingCase::kUnresolvedRef).error, ErrorCode::kStaleOperatorRef);
  EXPECT_EQ(find(TargetBindingCase::kUnresolvedPath).error, ErrorCode::kNotFound);
  EXPECT_EQ(find(TargetBindingCase::kTargetNotAdmitted).error,
            ErrorCode::kLifecycleRestartUnauthorized);
  EXPECT_EQ(find(TargetBindingCase::kSelfNotAllowed).error,
            ErrorCode::kLifecycleRestartUnauthorized);
  EXPECT_EQ(find(TargetBindingCase::kCrossNotAllowed).error,
            ErrorCode::kLifecycleRestartUnauthorized);
}

// REQ: RUNTIME-008
TEST(LifecycleControl, UnsupportedProfilesRejectBeforeRuntimeLifecycleStateOrCallbacksExist) {
  for (const Profile profile : {Profile::kRealTime, Profile::kRegulated}) {
    LifecycleControlProbeState::reset();
    Graph graph{"lifecycle-profile-rejection-runtime"};
    const auto target = graph.op<LifecycleControlProbeOperator>("target", 1, ProbeAction::kNone);
    graph.lifecycle().allow_self_restart(target);
    graph.region("restricted-region").add(target).profile(profile);
    const ClockKey clock = graph.add_clock<LifecycleControlProbeClock>("control-clock");
    graph.set_default_clock(clock);

    CompileOptions options;
    options.lifecycle_transactions = ample_lifecycle_capacity();
    const ExecutionPlan plan = compile(graph, options);
    ASSERT_FALSE(plan.ok());
    EXPECT_TRUE(std::any_of(
        plan.diagnostics().begin(), plan.diagnostics().end(), [](const Diagnostic& diagnostic) {
          return diagnostic.token == "LIFECYCLE_TRANSACTION_UNSUPPORTED_PROFILE";
        }));
    EXPECT_THROW(static_cast<void>(run_async(plan)), CompileError);
    EXPECT_TRUE(LifecycleControlProbeState::snapshot().empty());
  }
}

// REQ: RUNTIME-008
TEST(LifecycleControl, DisabledPlanHasNoActiveControlPathAndOperatorRefIsRunScoped) {
  LifecycleControlProbeState::reset();
  const ExecutionPlan plan = make_lifecycle_control_plan({.lifecycle_transactions = false});
  ASSERT_TRUE(plan.ok()) << plan.json();
  ASSERT_EQ(plan.lifecycle_restart_targets().size(), 2U);
  const OperatorRef target = plan_target(plan, 0U);

  RunSession session = run_async(plan);
  const ComputeReleaseGuard release_guard;
  ASSERT_TRUE(LifecycleControlProbeState::wait_for_event(ProbeEventKind::kComputeEntered, 1))
      << diagnostic_tokens(session);
  const auto run_target = session.operator_ref(target);
  ASSERT_TRUE(run_target);
  EXPECT_TRUE(run_target->run_bound());
  EXPECT_EQ(run_target->id, target.id);
  EXPECT_EQ(run_target->plan_generation, target.plan_generation);

  const std::array targets{*run_target};
  constexpr std::array stages{LifecycleStage::kConfigure};
  const auto handle = session.lifecycle_control({
      .allowed_targets = targets,
      .allowed_from_stages = stages,
  });
  ASSERT_FALSE(handle);
  EXPECT_EQ(handle.error().code, ErrorCode::kLifecycleTransactionsDisabled);

  const LifecycleControlHandle inert;
  EXPECT_FALSE(static_cast<bool>(inert));
  EXPECT_EQ(inert.request_restart(*run_target).error().code, ErrorCode::kClosed);

  LifecycleControlProbeState::allow_compute_return();
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kCompleted);
  EXPECT_EQ(session.operator_ref(target).error().code, ErrorCode::kStaleOperatorRef);
}

// Optional Start/Stop callbacks remain advanced-member callbacks during replay, while an omitted
// optional slot remains a skipped logical checkpoint rather than acquiring legacy requiredness.
// REQ: LIFECYCLE-002
// REQ: RUNTIME-002
TEST(LifecycleControl, ReplaysPresentAndAbsentOptionalStartStopCallbacksExactly) {
  for (const StartStopRegistration registration :
       {StartStopRegistration::kOptional, StartStopRegistration::kAbsent}) {
    SCOPED_TRACE(static_cast<unsigned>(registration));
    LifecycleControlProbeState::reset();
    const ExecutionPlan plan = make_lifecycle_control_plan({
        .first_action = ProbeAction::kNone,
        .lifecycle_transactions = false,
        .start_stop_registration = registration,
    });
    ASSERT_TRUE(plan.ok()) << plan.json();
    LifecycleControlProbeState::reset();

    RunSession session = run_async(plan);
    session.wait();

    ASSERT_EQ(session.termination(), RunTermination::kCompleted) << diagnostic_tokens(session);
    const std::vector events = LifecycleControlProbeState::snapshot();
    const std::size_t expected_callbacks =
        registration == StartStopRegistration::kOptional ? 1U : 0U;
    for (const std::int32_t identity : {1, 2}) {
      EXPECT_EQ(
          event_count(
              events, identity, LifecycleStage::kStart, LifecycleTransitionPhase::kStartupForward),
          expected_callbacks);
      EXPECT_EQ(
          event_count(
              events, identity, LifecycleStage::kStop, LifecycleTransitionPhase::kShutdownTeardown),
          expected_callbacks);
    }
  }
}

// A present optional callback is optional only as a binding: once invoked, its fatal result still
// owns the normal startup-failure and rollback semantics.
// REQ: LIFECYCLE-002
// REQ: RUNTIME-004
TEST(LifecycleControl, OptionalStartFailureRemainsFatalAfterReplay) {
  LifecycleControlProbeState::reset();
  const ExecutionPlan plan = make_lifecycle_control_plan({
      .first_action = ProbeAction::kNone,
      .lifecycle_transactions = false,
      .start_stop_registration = StartStopRegistration::kOptional,
  });
  ASSERT_TRUE(plan.ok()) << plan.json();
  LifecycleControlProbeState::reset();
  LifecycleControlProbeState::fail_lifecycle_once(
      1, LifecycleStage::kStart, LifecycleTransitionPhase::kStartupForward);

  RunSession session = run_async(plan);
  session.wait();

  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  const std::vector events = LifecycleControlProbeState::snapshot();
  EXPECT_EQ(
      event_count(events, 1, LifecycleStage::kStart, LifecycleTransitionPhase::kStartupForward),
      1U);
}

// REQ: LIFECYCLE-002
// REQ: RUNTIME-002
// REQ: RUNTIME-008
TEST(LifecycleControl, OptionalStartStopCallbacksSurviveSelfRestartReplay) {
  LifecycleControlProbeState::reset();
  const ExecutionPlan plan = make_lifecycle_control_plan({
      .first_action = ProbeAction::kRequestSelf,
      .start_stop_registration = StartStopRegistration::kOptional,
  });
  ASSERT_TRUE(plan.ok()) << plan.json();
  const OperatorRef first = plan_target(plan, 0U);

  RunSession session = run_async(plan);
  const ComputeReleaseGuard release_guard;
  ASSERT_TRUE(LifecycleControlProbeState::wait_for_request()) << diagnostic_tokens(session);
  ASSERT_TRUE(LifecycleControlProbeState::accepted());
  const auto first_run = session.operator_ref(first);
  ASSERT_TRUE(first_run);
  const std::array targets{*first_run};
  auto control = session.lifecycle_control({
      .allowed_targets = targets,
      .allowed_from_stages = kForwardStages,
  });
  ASSERT_TRUE(control);

  const LifecycleRestartReceipt receipt = LifecycleControlProbeState::receipt();
  LifecycleControlProbeState::allow_compute_return();
  const auto completed = control->await(receipt, 5s);
  ASSERT_TRUE(completed) << diagnostic_tokens(session);
  EXPECT_EQ(completed->state, LifecycleTransactionState::kPublished);
  session.wait();

  ASSERT_EQ(session.termination(), RunTermination::kCompleted) << diagnostic_tokens(session);
  const std::vector events = LifecycleControlProbeState::snapshot();
  EXPECT_EQ(
      event_count(events, 1, LifecycleStage::kStop, LifecycleTransitionPhase::kPreRestartTeardown),
      1U);
  EXPECT_EQ(
      event_count(events, 1, LifecycleStage::kStart, LifecycleTransitionPhase::kRestartForward),
      1U);
  EXPECT_EQ(
      event_count(events, 1, LifecycleStage::kStop, LifecycleTransitionPhase::kShutdownTeardown),
      1U);
}

// REQ: RUNTIME-008
// REQ: PARAM-021
TEST(LifecycleControl, ExternalRestartOfIdleTargetRunsBeforeAnyReadyCompute) {
  LifecycleControlProbeState::reset();
  const ExecutionPlan plan = make_idle_lifecycle_control_plan();
  ASSERT_TRUE(plan.ok()) << plan.json();
  const OperatorRef target = plan_target(plan, 0U);

  RunSession session = run_async(plan);
  ASSERT_TRUE(LifecycleControlProbeState::wait_for_readiness_poll());
  const auto run_target = session.operator_ref(target);
  ASSERT_TRUE(run_target);
  const std::array targets{*run_target};
  constexpr std::array stages{LifecycleStage::kConfigure};
  auto control = session.lifecycle_control({
      .allowed_targets = targets,
      .allowed_from_stages = stages,
  });
  ASSERT_TRUE(control);
  const auto receipt = control->request_restart(*run_target);
  ASSERT_TRUE(receipt);

  const auto completed = control->await(*receipt, 5s);
  ASSERT_TRUE(completed) << diagnostic_tokens(session);
  EXPECT_EQ(completed->state, LifecycleTransactionState::kPublished);
  const std::vector events = LifecycleControlProbeState::snapshot();
  EXPECT_NE(first_phase_index(events, 1, LifecycleTransitionPhase::kRestartForward), events.size());
  EXPECT_EQ(first_event_index(events, ProbeEventKind::kComputeEntered, 1), events.size());
  EXPECT_EQ(first_event_index(events, ProbeEventKind::kComputeEntered, 2), events.size());

  session.request_stop();
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kStopped);
}

// REQ: RUNTIME-008
TEST(LifecycleControl, RestartIngressStaysClosedUntilGlobalStartupBoundary) {
  LifecycleControlProbeState::reset();
  LifecycleControlProbeState::block_lifecycle(
      1, LifecycleStage::kStart, LifecycleTransitionPhase::kStartupForward);
  const ExecutionPlan plan = make_lifecycle_control_plan();
  ASSERT_TRUE(plan.ok()) << plan.json();
  const OperatorRef first = plan_target(plan, 0U);

  RunSession session = run_async(plan);
  const ComputeReleaseGuard release_guard;
  ASSERT_TRUE(LifecycleControlProbeState::wait_for_lifecycle_block());
  const auto first_run = session.operator_ref(first);
  ASSERT_TRUE(first_run);
  const std::array targets{*first_run};
  auto control = session.lifecycle_control({
      .allowed_targets = targets,
      .allowed_from_stages = kForwardStages,
  });
  ASSERT_TRUE(control);

  const auto starting = control->request_restart(*first_run);
  ASSERT_FALSE(starting);
  EXPECT_EQ(starting.error().code, ErrorCode::kLifecycleRunState);

  LifecycleControlProbeState::release_lifecycle_block();
  ASSERT_TRUE(LifecycleControlProbeState::wait_for_event(ProbeEventKind::kComputeEntered, 1));
  const auto accepted = control->request_restart(*first_run);
  ASSERT_TRUE(accepted);
  LifecycleControlProbeState::allow_compute_return();
  const auto completed = control->await(*accepted, 5s);
  ASSERT_TRUE(completed);
  EXPECT_EQ(completed->state, LifecycleTransactionState::kPublished);
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kCompleted);
}

// The lifecycle state can outlive RunSession through a retained public handle. Finalization must
// therefore wait for an accepted submitter to finish dereferencing the run-owned wake state.
// REQ: RUNTIME-008
TEST(LifecycleControl, FinalizationWaitsForAcceptedSubmissionWakeToReturn) {
  const ExecutionPlan plan = make_lifecycle_control_plan();
  ASSERT_TRUE(plan.ok()) << plan.json();
  constexpr RunGenerationId kRunGeneration = 101U;
  auto state = std::make_shared<detail::LifecycleControlState>(
      detail::ExecutionPlanAccess::retain(plan), kRunGeneration);
  ASSERT_TRUE(state->enabled());

  BlockingLifecycleWake wake;
  state->bind_wake(&wake, &BlockingLifecycleWake::signal);
  ASSERT_TRUE(state->open_ingress());

  OperatorRef target = plan_target(plan, 0U);
  target.run_generation = kRunGeneration;
  const std::array targets{target};
  constexpr std::array stages{LifecycleStage::kConfigure};
  auto control = state->make_handle({
      .allowed_targets = targets,
      .allowed_from_stages = stages,
  });
  ASSERT_TRUE(control);

  auto submitted = std::async(std::launch::async, [&] { return control->request_restart(target); });
  const bool wake_entered = wake.wait_until_entered();
  EXPECT_TRUE(wake_entered);
  if (!wake_entered) {
    wake.release();
    const auto receipt = submitted.get();
    ASSERT_TRUE(receipt);
    return;
  }

  std::promise<void> finalization_started;
  auto started = finalization_started.get_future();
  auto finalized = std::async(std::launch::async, [&] {
    finalization_started.set_value();
    state->finalize_close();
  });
  started.wait();

  EXPECT_EQ(finalized.wait_for(25ms), std::future_status::timeout);
  wake.release();

  const auto receipt = submitted.get();
  ASSERT_TRUE(receipt);
  EXPECT_EQ(finalized.wait_for(5s), std::future_status::ready);
  finalized.get();
}

// REQ: RUNTIME-008
TEST(LifecycleControl, ReceiptDiagnosticSinkFailureCannotChangeLifecycleOrRunOutcome) {
  LifecycleControlProbeState::reset();
  const auto diagnostic_sink = std::make_shared<RecordingLifecycleDiagnosticSink>(true);
  const ExecutionPlan plan = detail::RuntimeTestPlanAccess::with_diagnostic_sink(
      make_lifecycle_control_plan(), diagnostic_sink);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const OperatorRef target = plan_target(plan, 0U);

  RunSession session = run_async(plan);
  const ComputeReleaseGuard release_guard;
  ASSERT_TRUE(LifecycleControlProbeState::wait_for_event(ProbeEventKind::kComputeEntered, 1));
  const auto run_target = session.operator_ref(target);
  ASSERT_TRUE(run_target);
  const std::array targets{*run_target};
  auto control = session.lifecycle_control({
      .allowed_targets = targets,
      .allowed_from_stages = kForwardStages,
  });
  ASSERT_TRUE(control);
  const auto receipt = control->request_restart(*run_target);
  ASSERT_TRUE(receipt);

  LifecycleControlProbeState::allow_compute_return();
  const auto completed = control->await(*receipt, 5s);
  ASSERT_TRUE(completed);
  EXPECT_EQ(completed->state, LifecycleTransactionState::kPublished);
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kCompleted);
}

// REQ: RUNTIME-008
TEST(LifecycleControl, PolicyCopyIsBoundedAndMapsAllocationFailureWithoutChangingAuthority) {
  LifecycleControlProbeState::reset();
  const ExecutionPlan plan = make_lifecycle_control_plan();
  ASSERT_TRUE(plan.ok()) << plan.json();
  const OperatorRef first = plan_target(plan, 0U);
  const OperatorRef second = plan_target(plan, 1U);

  RunSession session = run_async(plan);
  const ComputeReleaseGuard release_guard;
  ASSERT_TRUE(LifecycleControlProbeState::wait_for_event(ProbeEventKind::kComputeEntered, 1));
  const auto first_run = session.operator_ref(first);
  const auto second_run = session.operator_ref(second);
  ASSERT_TRUE(first_run);
  ASSERT_TRUE(second_run);
  const std::array targets{*first_run, *second_run};

  expected<LifecycleControlHandle, Error> failed_mint;
  {
    const test::ScopedAllocationFailure fail_first_allocation{0U};
    failed_mint = session.lifecycle_control({
        .allowed_targets = targets,
        .allowed_from_stages = kForwardStages,
    });
  }
  ASSERT_FALSE(failed_mint);
  EXPECT_EQ(failed_mint.error().code, ErrorCode::kResourceExhausted);

  auto control = session.lifecycle_control({
      .allowed_targets = targets,
      .allowed_from_stages = kForwardStages,
  });
  ASSERT_TRUE(control);
  expected<LifecycleControlHandle, Error> failed_restriction;
  {
    const test::ScopedAllocationFailure fail_first_allocation{0U};
    failed_restriction = control->restrict({
        .allowed_targets = targets,
        .allowed_from_stages = kForwardStages,
    });
  }
  ASSERT_FALSE(failed_restriction);
  EXPECT_EQ(failed_restriction.error().code, ErrorCode::kResourceExhausted);

  const std::array oversized_targets{*first_run, *second_run, *first_run};
  const auto oversized_mint = session.lifecycle_control({
      .allowed_targets = oversized_targets,
      .allowed_from_stages = kForwardStages,
  });
  ASSERT_FALSE(oversized_mint);
  EXPECT_EQ(oversized_mint.error().code, ErrorCode::kLifecycleRestartUnauthorized);
  const auto oversized_restriction = control->restrict({
      .allowed_targets = oversized_targets,
      .allowed_from_stages = kForwardStages,
  });
  ASSERT_FALSE(oversized_restriction);
  EXPECT_EQ(oversized_restriction.error().code, ErrorCode::kLifecycleRestartUnauthorized);
  constexpr std::array oversized_stages{
      LifecycleStage::kConfigure,
      LifecycleStage::kDiscover,
      LifecycleStage::kAllocate,
      LifecycleStage::kWarmUp,
      LifecycleStage::kArm,
      LifecycleStage::kStart,
      LifecycleStage::kConfigure,
  };
  const auto oversized_stage_mint = session.lifecycle_control({
      .allowed_targets = targets,
      .allowed_from_stages = oversized_stages,
  });
  ASSERT_FALSE(oversized_stage_mint);
  EXPECT_EQ(oversized_stage_mint.error().code, ErrorCode::kLifecycleRestartUnauthorized);

  // Every failed copy is pre-acceptance and leaves the successfully minted capability usable.
  const auto accepted = control->request_restart(*first_run);
  ASSERT_TRUE(accepted);
  LifecycleControlProbeState::allow_compute_return();
  const auto completed = control->await(*accepted, 5s);
  ASSERT_TRUE(completed);
  EXPECT_EQ(completed->state, LifecycleTransactionState::kPublished);
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kCompleted);
}

// REQ: RUNTIME-008
TEST(LifecycleControl, MintCopiesPolicyAndRestrictionCannotBroadenAuthority) {
  LifecycleControlProbeState::reset();
  const auto diagnostic_sink = std::make_shared<RecordingLifecycleDiagnosticSink>();
  const ExecutionPlan plan = detail::RuntimeTestPlanAccess::with_diagnostic_sink(
      make_lifecycle_control_plan(), diagnostic_sink);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const OperatorRef first = plan_target(plan, 0U);
  const OperatorRef second = plan_target(plan, 1U);

  RunSession session = run_async(plan);
  const ComputeReleaseGuard release_guard;
  ASSERT_TRUE(LifecycleControlProbeState::wait_for_event(ProbeEventKind::kComputeEntered, 1))
      << diagnostic_tokens(session);
  const auto first_run = session.operator_ref(first);
  const auto second_run = session.operator_ref(second);
  ASSERT_TRUE(first_run);
  ASSERT_TRUE(second_run);

  std::array targets{*first_run, *second_run};
  std::array stages{LifecycleStage::kConfigure, LifecycleStage::kAllocate};
  auto full = session.lifecycle_control({
      .allowed_targets = targets,
      .allowed_from_stages = stages,
  });
  ASSERT_TRUE(full);
  EXPECT_TRUE(static_cast<bool>(*full));

  LifecycleControlHandle copied = *full;
  LifecycleControlHandle assigned;
  assigned = copied;
  const LifecycleControlHandle moved = std::move(copied);
  // The moved-from invalid state is part of the public handle contract under test.
  EXPECT_FALSE(static_cast<bool>(copied));  // NOLINT(bugprone-use-after-move)
  EXPECT_TRUE(static_cast<bool>(moved));
  EXPECT_TRUE(static_cast<bool>(assigned));

  LifecycleControlHandle allocation_free_copy;
  LifecycleControlHandle allocation_free_move;
  {
    const test::ScopedAllocationFailure fail_first_allocation{0U};
    allocation_free_copy = *full;
    allocation_free_move = std::move(allocation_free_copy);
    allocation_free_copy = allocation_free_move;
  }
  EXPECT_TRUE(static_cast<bool>(allocation_free_copy));
  EXPECT_TRUE(static_cast<bool>(allocation_free_move));

  // The capability owns normalized copies; later caller storage mutations do
  // not alter the admitted authority.
  targets[0] = {};
  stages[0] = LifecycleStage::kStop;
  const std::array restricted_targets{*first_run};
  constexpr std::array restricted_stages{LifecycleStage::kConfigure};
  auto restricted = full->restrict({
      .allowed_targets = restricted_targets,
      .allowed_from_stages = restricted_stages,
  });
  ASSERT_TRUE(restricted);

  const auto accepted = restricted->request_restart(*first_run);
  ASSERT_TRUE(accepted);
  EXPECT_NE(accepted->receipt_id, 0U);
  EXPECT_NE(accepted->acceptance_sequence, 0U);
  EXPECT_EQ(accepted->target, *first_run);
  EXPECT_EQ(accepted->requested_stage, LifecycleStage::kConfigure);

  EXPECT_EQ(restricted->request_restart(*second_run).error().code,
            ErrorCode::kLifecycleRestartUnauthorized);
  EXPECT_EQ(restricted
                ->request_restart(*first_run,
                                  LifecycleRestartOptions{.from_stage = LifecycleStage::kAllocate})
                .error()
                .code,
            ErrorCode::kLifecycleRestartUnauthorized);
  constexpr std::array broadened_stages{LifecycleStage::kConfigure, LifecycleStage::kAllocate};
  EXPECT_EQ(restricted
                ->restrict({
                    .allowed_targets = restricted_targets,
                    .allowed_from_stages = broadened_stages,
                })
                .error()
                .code,
            ErrorCode::kLifecycleRestartUnauthorized);

  EXPECT_EQ(full->request_restart(*first_run,
                                  LifecycleRestartOptions{.from_stage = LifecycleStage::kStop})
                .error()
                .code,
            ErrorCode::kLifecycleInvalidRestartStage);
  EXPECT_EQ(full->request_restart(*first_run,
                                  LifecycleRestartOptions{.from_stage = LifecycleStage::kRelease})
                .error()
                .code,
            ErrorCode::kLifecycleInvalidRestartStage);
  EXPECT_EQ(full->request_restart(first).error().code, ErrorCode::kStaleOperatorRef);
  OperatorRef foreign_run = *first_run;
  ++foreign_run.run_generation;
  EXPECT_EQ(full->request_restart(foreign_run).error().code, ErrorCode::kCrossSessionOperatorRef);
  OperatorRef unknown = *first_run;
  unknown.id = 999U;
  EXPECT_EQ(full->request_restart(unknown).error().code, ErrorCode::kLifecycleRestartUnauthorized);
  const std::array foreign_targets{foreign_run};
  EXPECT_EQ(session
                .lifecycle_control({
                    .allowed_targets = foreign_targets,
                    .allowed_from_stages = restricted_stages,
                })
                .error()
                .code,
            ErrorCode::kCrossSessionOperatorRef);

  const auto queued = full->inspect(*accepted);
  ASSERT_TRUE(queued);
  EXPECT_EQ(queued->state, LifecycleTransactionState::kQueued);
  EXPECT_EQ(queued->effective_stage, LifecycleStage::kConfigure);
  EXPECT_EQ(full->await(*accepted, -1ns).error().code, ErrorCode::kInvalidArgument);
  EXPECT_EQ(full->await(*accepted, 0ns).error().code, ErrorCode::kTimeout);

  LifecycleControlProbeState::allow_compute_return();
  const auto completed = full->await(*accepted, 5s);
  ASSERT_TRUE(completed);
  EXPECT_EQ(completed->state, LifecycleTransactionState::kPublished);
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kCompleted);

  const auto tombstone = full->inspect(*accepted);
  ASSERT_TRUE(tombstone);
  EXPECT_TRUE(terminal(tombstone->state));
  EXPECT_EQ(tombstone->receipt.receipt_id, accepted->receipt_id);
  EXPECT_EQ(tombstone->receipt.acceptance_sequence, accepted->acceptance_sequence);
  EXPECT_EQ(tombstone->receipt.target, accepted->target);
  EXPECT_EQ(tombstone->receipt.requested_stage, accepted->requested_stage);
  EXPECT_EQ(full->request_restart(*first_run).error().code, ErrorCode::kClosed);

  const auto receipt_diagnostics = diagnostic_sink->snapshot();
  ASSERT_EQ(receipt_diagnostics.size(), 1U);
  const auto& diagnostic = receipt_diagnostics.front();
  EXPECT_EQ(diagnostic.origin, detail::RuntimeLifecycleRequestOrigin::kExternal);
  EXPECT_FALSE(diagnostic.requester.valid());
  EXPECT_EQ(diagnostic.receipt.receipt_id, accepted->receipt_id);
  EXPECT_EQ(diagnostic.receipt.acceptance_sequence, accepted->acceptance_sequence);
  EXPECT_EQ(diagnostic.receipt.target, accepted->target);
  EXPECT_EQ(diagnostic.receipt.requested_stage, accepted->requested_stage);
  EXPECT_EQ(diagnostic.state, LifecycleTransactionState::kPublished);
  EXPECT_NE(diagnostic.transaction_id, 0U);
  EXPECT_NE(diagnostic.fence_id, 0U);
  EXPECT_EQ(diagnostic.effective_stage, LifecycleStage::kConfigure);
  EXPECT_EQ(diagnostic.previous_epoch, 1U);
  EXPECT_EQ(diagnostic.candidate_epoch, 2U);
  EXPECT_EQ(diagnostic.effective_epoch, 2U);
  EXPECT_EQ(diagnostic.recovery, detail::RuntimeLifecycleRecoveryDisposition::kPublished);
}

// REQ: RUNTIME-008
TEST(LifecycleControl, RetiredHandleKeepsReceiptButReleasesPlanOwnedDiagnosticSink) {
  LifecycleControlProbeState::reset();
  std::weak_ptr<RecordingLifecycleDiagnosticSink> weak_sink;
  std::weak_ptr<const detail::ExecutionPlanState> weak_plan;
  std::weak_ptr<detail::OperatorFactoryBase> weak_operator_factory;
  std::weak_ptr<detail::ClockFactoryBase> weak_clock_factory;
  LifecycleControlHandle retained;
  LifecycleRestartReceipt retained_receipt;

  {
    auto sink = std::make_shared<RecordingLifecycleDiagnosticSink>();
    weak_sink = sink;
    const ExecutionPlan plan =
        detail::RuntimeTestPlanAccess::with_diagnostic_sink(make_lifecycle_control_plan(), sink);
    ASSERT_TRUE(plan.ok()) << plan.json();
    auto plan_state = detail::ExecutionPlanAccess::retain(plan);
    ASSERT_TRUE(plan_state);
    ASSERT_FALSE(plan_state->executable_factories.operators.empty());
    ASSERT_FALSE(plan_state->executable_factories.clocks.empty());
    weak_plan = plan_state;
    weak_operator_factory = plan_state->executable_factories.operators.front().factory;
    weak_clock_factory = plan_state->executable_factories.clocks.front().factory;
    plan_state.reset();
    const OperatorRef target = plan_target(plan, 0U);

    RunSession session = run_async(plan);
    const ComputeReleaseGuard release_guard;
    ASSERT_TRUE(LifecycleControlProbeState::wait_for_event(ProbeEventKind::kComputeEntered, 1));
    const auto run_target = session.operator_ref(target);
    ASSERT_TRUE(run_target);
    const std::array targets{*run_target};
    auto control = session.lifecycle_control({
        .allowed_targets = targets,
        .allowed_from_stages = kForwardStages,
    });
    ASSERT_TRUE(control);
    retained = *control;
    const auto receipt = retained.request_restart(*run_target);
    ASSERT_TRUE(receipt);
    retained_receipt = *receipt;

    LifecycleControlProbeState::allow_compute_return();
    const auto completed = retained.await(retained_receipt, 5s);
    ASSERT_TRUE(completed);
    EXPECT_EQ(completed->state, LifecycleTransactionState::kPublished);
    session.wait();
    EXPECT_EQ(session.termination(), RunTermination::kCompleted);
  }

  EXPECT_TRUE(weak_sink.expired());
  EXPECT_TRUE(weak_plan.expired());
  EXPECT_TRUE(weak_operator_factory.expired());
  EXPECT_TRUE(weak_clock_factory.expired());
  const auto tombstone = retained.inspect(retained_receipt);
  ASSERT_TRUE(tombstone);
  EXPECT_TRUE(terminal(tombstone->state));
  EXPECT_EQ(retained.request_restart(retained_receipt.target).error().code, ErrorCode::kClosed);
}

// REQ: RUNTIME-008
TEST(LifecycleControl, EveryForwardRestartStageExecutesItsExactLifecycleSuffix) {
  for (const LifecycleStage requested_stage : kForwardStages) {
    LifecycleControlProbeState::reset();
    const ExecutionPlan plan = make_lifecycle_control_plan();
    ASSERT_TRUE(plan.ok()) << plan.json();
    const OperatorRef first = plan_target(plan, 0U);

    RunSession session = run_async(plan);
    const ComputeReleaseGuard release_guard;
    ASSERT_TRUE(LifecycleControlProbeState::wait_for_event(ProbeEventKind::kComputeEntered, 1))
        << diagnostic_tokens(session);
    const auto first_run = session.operator_ref(first);
    ASSERT_TRUE(first_run);
    const std::array targets{*first_run};
    auto control = session.lifecycle_control({
        .allowed_targets = targets,
        .allowed_from_stages = kForwardStages,
    });
    ASSERT_TRUE(control);
    const auto receipt = control->request_restart(
        *first_run, LifecycleRestartOptions{.from_stage = requested_stage});
    ASSERT_TRUE(receipt);

    LifecycleControlProbeState::allow_compute_return();
    const auto completed = control->await(*receipt, 5s);
    ASSERT_TRUE(completed);
    EXPECT_EQ(completed->state, LifecycleTransactionState::kPublished);
    EXPECT_EQ(completed->effective_stage, requested_stage);
    session.wait();
    ASSERT_EQ(session.termination(), RunTermination::kCompleted) << diagnostic_tokens(session);

    const std::vector events = LifecycleControlProbeState::snapshot();
    for (const auto& event : events) {
      if (event.kind != ProbeEventKind::kLifecycle) {
        continue;
      }
      EXPECT_EQ(event.callback_identity.context, detail::RuntimeCallbackContext::kLifecycle);
      EXPECT_EQ(event.callback_identity.operator_id,
                static_cast<OperatorInstanceId>(event.identity));
      EXPECT_EQ(event.callback_identity.lifecycle_stage, event.stage);
      EXPECT_EQ(event.callback_identity.lifecycle_phase, event.phase);
    }
    const std::size_t requested_index = static_cast<std::size_t>(requested_stage);
    EXPECT_EQ(event_count(
                  events, 1, LifecycleStage::kStop, LifecycleTransitionPhase::kPreRestartTeardown),
              1U);
    EXPECT_EQ(
        event_count(
            events, 1, LifecycleStage::kRelease, LifecycleTransitionPhase::kPreRestartTeardown),
        requested_index <= static_cast<std::size_t>(LifecycleStage::kAllocate) ? 1U : 0U);
    for (std::size_t stage_index = 0U; stage_index < kForwardStages.size(); ++stage_index) {
      EXPECT_EQ(
          event_count(
              events, 1, kForwardStages[stage_index], LifecycleTransitionPhase::kRestartForward),
          stage_index >= requested_index ? 1U : 0U)
          << "requested stage " << requested_index << ", observed stage " << stage_index;
    }
    EXPECT_TRUE(all_lifecycle_generations_are_zero(events));
  }
}

// REQ: RUNTIME-008
TEST(LifecycleControl, RejectsStaleOrTamperedCapacityEvidenceBeforeCallbacks) {
  using LifecycleMutation = detail::RuntimeTestPlanAccess::LifecycleMutation;
  constexpr std::array mutations{
      LifecycleMutation::kRestartStructuralEventCount,
      LifecycleMutation::kCapacityDerivationReason,
      LifecycleMutation::kRequiredCapacityUnderflow,
      LifecycleMutation::kRequiredCapacityOverflow,
  };

  const ExecutionPlan baseline = make_lifecycle_control_plan({.first_action = ProbeAction::kNone});
  ASSERT_TRUE(baseline.ok()) << baseline.json();
  for (const LifecycleMutation mutation : mutations) {
    SCOPED_TRACE(static_cast<unsigned>(mutation));
    const ExecutionPlan plan = detail::RuntimeTestPlanAccess::mutate_lifecycle(baseline, mutation);
    ASSERT_TRUE(plan.ok()) << plan.json();
    LifecycleControlProbeState::reset();

    RunSession session = run_async(plan);
    session.wait();

    EXPECT_EQ(session.termination(), RunTermination::kFailed);
    EXPECT_NE(diagnostic_tokens(session).find("RUNTIME_LIFECYCLE_PLAN_INVALID"), std::string::npos);
    EXPECT_TRUE(LifecycleControlProbeState::snapshot().empty());
  }
}

// REQ: RUNTIME-008
// REQ: PARAM-021
// REQ: PARAM-023
TEST(LifecycleControl, CapacityRejectionLeavesTheAcceptedTransactionUnchanged) {
  LifecycleControlProbeState::reset();
  const auto diagnostic_sink = std::make_shared<RecordingLifecycleDiagnosticSink>();
  const ExecutionPlan plan = detail::RuntimeTestPlanAccess::with_diagnostic_sink(
      make_lifecycle_control_plan({.max_pending_requests = 2U}), diagnostic_sink);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const OperatorRef first = plan_target(plan, 0U);

  RunSession session = run_async(plan);
  const ComputeReleaseGuard release_guard;
  ASSERT_TRUE(LifecycleControlProbeState::wait_for_event(ProbeEventKind::kComputeEntered, 1));
  const auto first_run = session.operator_ref(first);
  ASSERT_TRUE(first_run);
  const std::array targets{*first_run};
  auto control = session.lifecycle_control({
      .allowed_targets = targets,
      .allowed_from_stages = kForwardStages,
  });
  ASSERT_TRUE(control);
  const auto accepted = control->request_restart(*first_run);
  ASSERT_TRUE(accepted);
  const auto successor = control->request_restart(
      *first_run, LifecycleRestartOptions{.from_stage = LifecycleStage::kAllocate});
  ASSERT_TRUE(successor);
  const auto before = control->inspect(*accepted);
  ASSERT_TRUE(before);

  const auto rejected = control->request_restart(
      *first_run, LifecycleRestartOptions{.from_stage = LifecycleStage::kWarmUp});
  ASSERT_FALSE(rejected);
  EXPECT_EQ(rejected.error().code, ErrorCode::kLifecycleRestartQueueFull);
  const auto after = control->inspect(*accepted);
  ASSERT_TRUE(after);
  EXPECT_EQ(after->state, before->state);
  EXPECT_EQ(after->transaction_id, before->transaction_id);
  EXPECT_EQ(after->coalesced_into_transaction, before->coalesced_into_transaction);
  EXPECT_EQ(after->related_transaction_id, before->related_transaction_id);
  EXPECT_EQ(after->fence_id, before->fence_id);
  EXPECT_EQ(after->effective_stage, before->effective_stage);
  EXPECT_EQ(after->candidate_generation, before->candidate_generation);

  LifecycleControlProbeState::allow_compute_return();
  const auto completed = control->await(*accepted, 5s);
  ASSERT_TRUE(completed);
  EXPECT_EQ(completed->state, LifecycleTransactionState::kPublished);
  const auto successor_completed = control->await(*successor, 5s);
  ASSERT_TRUE(successor_completed);
  EXPECT_EQ(successor_completed->state, LifecycleTransactionState::kPublished);
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kCompleted);

  // The rejected request has no receipt or fence and cannot disturb either exact-minimum retained
  // slot. Closing the session must publish both accepted receipts rather than silently losing
  // either one when ingress reports full capacity.
  const auto receipt_diagnostics = diagnostic_sink->snapshot();
  ASSERT_EQ(receipt_diagnostics.size(), 2U);
  EXPECT_EQ(receipt_diagnostics.front().receipt.receipt_id, accepted->receipt_id);
  EXPECT_EQ(receipt_diagnostics.front().receipt.acceptance_sequence, accepted->acceptance_sequence);
  EXPECT_EQ(receipt_diagnostics.front().receipt.target.id, accepted->target.id);
  EXPECT_EQ(receipt_diagnostics.front().receipt.requested_stage, accepted->requested_stage);
  EXPECT_EQ(receipt_diagnostics.front().state, LifecycleTransactionState::kPublished);
  EXPECT_EQ(receipt_diagnostics.front().recovery,
            detail::RuntimeLifecycleRecoveryDisposition::kPublished);
  EXPECT_EQ(receipt_diagnostics.back().receipt.receipt_id, successor->receipt_id);
  EXPECT_EQ(receipt_diagnostics.back().state, LifecycleTransactionState::kPublished);
}

// REQ: RUNTIME-008
// REQ: PARAM-021
TEST(LifecycleControl, CompatiblePreCutoffRequestsCoalesceAndExecuteOnlyOnce) {
  LifecycleControlProbeState::reset();
  const ExecutionPlan plan = make_lifecycle_control_plan();
  ASSERT_TRUE(plan.ok()) << plan.json();
  const OperatorRef first = plan_target(plan, 0U);

  RunSession session = run_async(plan);
  const ComputeReleaseGuard release_guard;
  ASSERT_TRUE(LifecycleControlProbeState::wait_for_event(ProbeEventKind::kComputeEntered, 1));
  const auto first_run = session.operator_ref(first);
  ASSERT_TRUE(first_run);
  const std::array targets{*first_run};
  auto control = session.lifecycle_control({
      .allowed_targets = targets,
      .allowed_from_stages = kForwardStages,
  });
  ASSERT_TRUE(control);
  const auto first_receipt = control->request_restart(*first_run);
  const auto second_receipt = control->request_restart(*first_run);
  ASSERT_TRUE(first_receipt);
  ASSERT_TRUE(second_receipt);
  const auto first_queued = control->inspect(*first_receipt);
  const auto second_queued = control->inspect(*second_receipt);
  ASSERT_TRUE(first_queued);
  ASSERT_TRUE(second_queued);
  EXPECT_EQ(first_queued->transaction_id, second_queued->transaction_id);
  EXPECT_EQ(second_queued->coalesced_into_transaction, first_queued->transaction_id);
  EXPECT_EQ(first_queued->fence_id, second_queued->fence_id);
  EXPECT_EQ(first_queued->effective_stage, LifecycleStage::kConfigure);
  EXPECT_EQ(second_queued->effective_stage, LifecycleStage::kConfigure);

  LifecycleControlProbeState::allow_compute_return();
  const auto first_completed = control->await(*first_receipt, 5s);
  const auto second_completed = control->await(*second_receipt, 5s);
  ASSERT_TRUE(first_completed);
  ASSERT_TRUE(second_completed);
  EXPECT_EQ(first_completed->state, LifecycleTransactionState::kPublished);
  EXPECT_EQ(second_completed->state, LifecycleTransactionState::kPublished);
  session.wait();

  const std::vector events = LifecycleControlProbeState::snapshot();
  for (const LifecycleStage stage : kForwardStages) {
    EXPECT_EQ(event_count(events, 1, stage, LifecycleTransitionPhase::kRestartForward), 1U);
  }
}

// REQ: RUNTIME-008
// REQ: PARAM-021
// REQ: PARAM-023
// GoogleTest fatal assertions terminate this lifecycle test before optional access, but clang-tidy
// does not model the macro's control flow.
// NOLINTBEGIN(bugprone-unchecked-optional-access)
TEST(LifecycleControl, PostCutoffRequestCreatesOneFenceRetainingSuccessor) {
  LifecycleControlProbeState::reset();
  LifecycleControlProbeState::block_lifecycle(
      1, LifecycleStage::kStop, LifecycleTransitionPhase::kPreRestartTeardown);
  const auto diagnostic_sink = std::make_shared<RecordingLifecycleDiagnosticSink>();
  const ExecutionPlan plan = detail::RuntimeTestPlanAccess::with_diagnostic_sink(
      make_lifecycle_control_plan({.exact_active_successor_capacity = true}), diagnostic_sink);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto capacity = plan.lifecycle_transaction_capacity();
  ASSERT_TRUE(capacity.has_value());
  EXPECT_TRUE(same_capacity(capacity->configured, capacity->required_minimum));
  for (const auto& closure : plan.lifecycle_restart_closures()) {
    for (const auto& stage : closure.stage_resolutions) {
      EXPECT_EQ(stage.required_structural_event_records, 8U);
    }
  }
  const OperatorRef first = plan_target(plan, 0U);
  const OperatorRef second = plan_target(plan, 1U);

  RunSession session = run_async(plan);
  const ComputeReleaseGuard release_guard;
  ASSERT_TRUE(LifecycleControlProbeState::wait_for_event(ProbeEventKind::kComputeEntered, 1));
  const auto first_run = session.operator_ref(first);
  const auto second_run = session.operator_ref(second);
  ASSERT_TRUE(first_run);
  ASSERT_TRUE(second_run);
  const std::array targets{*first_run, *second_run};
  auto control = session.lifecycle_control({
      .allowed_targets = targets,
      .allowed_from_stages = kForwardStages,
  });
  ASSERT_TRUE(control);
  const auto predecessor = control->request_restart(
      *first_run, LifecycleRestartOptions{.from_stage = LifecycleStage::kStart});
  ASSERT_TRUE(predecessor);

  LifecycleControlProbeState::allow_compute_return();
  ASSERT_TRUE(LifecycleControlProbeState::wait_for_lifecycle_block());
  const auto predecessor_cutoff = control->inspect(*predecessor);
  ASSERT_TRUE(predecessor_cutoff);
  EXPECT_EQ(predecessor_cutoff->state, LifecycleTransactionState::kRestarting);

  const auto successor = control->request_restart(*first_run);
  ASSERT_TRUE(successor);
  const auto successor_queued = control->inspect(*successor);
  const auto predecessor_linked = control->inspect(*predecessor);
  ASSERT_TRUE(successor_queued);
  ASSERT_TRUE(predecessor_linked);
  EXPECT_NE(successor_queued->transaction_id, predecessor_linked->transaction_id);
  EXPECT_EQ(successor_queued->coalesced_into_transaction, 0U);
  EXPECT_EQ(successor_queued->related_transaction_id, predecessor_linked->transaction_id);
  EXPECT_EQ(predecessor_linked->related_transaction_id, successor_queued->transaction_id);
  EXPECT_NE(successor_queued->fence_id, 0U);
  EXPECT_NE(predecessor_linked->fence_id, 0U);
  EXPECT_EQ(control->request_restart(*second_run).error().code,
            ErrorCode::kLifecycleRestartQueueFull);
  const auto predecessor_after_rejection = control->inspect(*predecessor);
  const auto successor_after_rejection = control->inspect(*successor);
  ASSERT_TRUE(predecessor_after_rejection);
  ASSERT_TRUE(successor_after_rejection);
  EXPECT_EQ(predecessor_after_rejection->state, predecessor_linked->state);
  EXPECT_EQ(predecessor_after_rejection->transaction_id, predecessor_linked->transaction_id);
  EXPECT_EQ(predecessor_after_rejection->fence_id, predecessor_linked->fence_id);
  EXPECT_EQ(predecessor_after_rejection->related_transaction_id,
            predecessor_linked->related_transaction_id);
  EXPECT_EQ(successor_after_rejection->state, successor_queued->state);
  EXPECT_EQ(successor_after_rejection->transaction_id, successor_queued->transaction_id);
  EXPECT_EQ(successor_after_rejection->fence_id, successor_queued->fence_id);
  EXPECT_EQ(successor_after_rejection->related_transaction_id,
            successor_queued->related_transaction_id);

  LifecycleControlProbeState::release_lifecycle_block();
  const auto predecessor_done = control->await(*predecessor, 5s);
  const auto successor_done = control->await(*successor, 5s);
  ASSERT_TRUE(predecessor_done);
  ASSERT_TRUE(successor_done);
  EXPECT_EQ(predecessor_done->state, LifecycleTransactionState::kPublished);
  EXPECT_EQ(successor_done->state, LifecycleTransactionState::kPublished);
  session.wait();
  ASSERT_EQ(session.termination(), RunTermination::kCompleted) << diagnostic_tokens(session);

  const std::vector events = LifecycleControlProbeState::snapshot();
  EXPECT_EQ(
      event_count(events, 1, LifecycleStage::kStart, LifecycleTransitionPhase::kRestartForward),
      2U);
  for (const LifecycleStage stage : {LifecycleStage::kConfigure,
                                     LifecycleStage::kDiscover,
                                     LifecycleStage::kAllocate,
                                     LifecycleStage::kWarmUp,
                                     LifecycleStage::kArm}) {
    EXPECT_EQ(event_count(events, 1, stage, LifecycleTransitionPhase::kRestartForward), 1U);
  }

  const auto receipt_diagnostics = diagnostic_sink->snapshot();
  ASSERT_EQ(receipt_diagnostics.size(), 2U);
  EXPECT_EQ(receipt_diagnostics[0].transaction_id, predecessor_linked->transaction_id);
  EXPECT_EQ(receipt_diagnostics[1].transaction_id, successor_queued->transaction_id);
  EXPECT_EQ(receipt_diagnostics[0].related_transaction_id, receipt_diagnostics[1].transaction_id);
  EXPECT_EQ(receipt_diagnostics[1].related_transaction_id, receipt_diagnostics[0].transaction_id);
  EXPECT_NE(receipt_diagnostics[0].fence_id, receipt_diagnostics[1].fence_id);
  EXPECT_EQ(receipt_diagnostics[0].candidate_epoch, 2U);
  EXPECT_EQ(receipt_diagnostics[0].effective_epoch, 2U);
  EXPECT_EQ(receipt_diagnostics[1].previous_epoch, 2U);
  EXPECT_EQ(receipt_diagnostics[1].candidate_epoch, 3U);
  EXPECT_EQ(receipt_diagnostics[1].effective_epoch, 3U);
}

// REQ: RUNTIME-008
// NOLINTEND(bugprone-unchecked-optional-access)
TEST(LifecycleControl, ReceiptOwnershipRejectsForeignSessionsAndUnknownIdentities) {
  LifecycleControlProbeState::reset();
  const ExecutionPlan first_plan = make_lifecycle_control_plan();
  ASSERT_TRUE(first_plan.ok()) << first_plan.json();
  const OperatorRef first_target = plan_target(first_plan, 0U);
  RunSession first_session = run_async(first_plan);
  const ComputeReleaseGuard first_release_guard;
  ASSERT_TRUE(LifecycleControlProbeState::wait_for_event(ProbeEventKind::kComputeEntered, 1));
  const auto first_run = first_session.operator_ref(first_target);
  ASSERT_TRUE(first_run);
  const std::array first_targets{*first_run};
  auto first_control = first_session.lifecycle_control({
      .allowed_targets = first_targets,
      .allowed_from_stages = kForwardStages,
  });
  ASSERT_TRUE(first_control);
  const auto first_receipt = first_control->request_restart(*first_run);
  ASSERT_TRUE(first_receipt);
  LifecycleControlProbeState::allow_compute_return();
  ASSERT_TRUE(first_control->await(*first_receipt, 5s));
  first_session.wait();
  const auto retained_tombstone = first_control->inspect(*first_receipt);
  ASSERT_TRUE(retained_tombstone);
  EXPECT_TRUE(terminal(retained_tombstone->state));

  LifecycleControlProbeState::reset();
  const ExecutionPlan second_plan = make_lifecycle_control_plan();
  ASSERT_TRUE(second_plan.ok()) << second_plan.json();
  const OperatorRef second_target = plan_target(second_plan, 0U);
  RunSession second_session = run_async(second_plan);
  const ComputeReleaseGuard second_release_guard;
  ASSERT_TRUE(LifecycleControlProbeState::wait_for_event(ProbeEventKind::kComputeEntered, 1));
  const auto second_run = second_session.operator_ref(second_target);
  ASSERT_TRUE(second_run);
  const std::array second_targets{*second_run};
  auto second_control = second_session.lifecycle_control({
      .allowed_targets = second_targets,
      .allowed_from_stages = kForwardStages,
  });
  ASSERT_TRUE(second_control);
  EXPECT_EQ(second_control->inspect(*first_receipt).error().code,
            ErrorCode::kCrossSessionOperatorRef);
  EXPECT_EQ(second_control->await(*first_receipt, 0ns).error().code,
            ErrorCode::kCrossSessionOperatorRef);

  const auto second_receipt = second_control->request_restart(*second_run);
  ASSERT_TRUE(second_receipt);
  LifecycleRestartReceipt unknown = *second_receipt;
  unknown.receipt_id += 1000U;
  EXPECT_EQ(second_control->inspect(unknown).error().code, ErrorCode::kCrossSessionOperatorRef);
  LifecycleControlProbeState::allow_compute_return();
  ASSERT_TRUE(second_control->await(*second_receipt, 5s));
  second_session.wait();
}

// REQ: RUNTIME-008
TEST(LifecycleControl, ControlAndWaitIngressFailInsideRuntimeCallbackContexts) {
  LifecycleControlProbeState::reset();
  const ExecutionPlan plan = make_lifecycle_control_plan();
  ASSERT_TRUE(plan.ok()) << plan.json();
  const OperatorRef first = plan_target(plan, 0U);

  RunSession session = run_async(plan);
  const ComputeReleaseGuard release_guard;
  ASSERT_TRUE(LifecycleControlProbeState::wait_for_event(ProbeEventKind::kComputeEntered, 1));
  const auto first_run = session.operator_ref(first);
  ASSERT_TRUE(first_run);
  const std::array targets{*first_run};
  auto control = session.lifecycle_control({
      .allowed_targets = targets,
      .allowed_from_stages = kForwardStages,
  });
  ASSERT_TRUE(control);
  const auto receipt = control->request_restart(*first_run);
  ASSERT_TRUE(receipt);

  for (const detail::RuntimeCallbackContext context : {
           detail::RuntimeCallbackContext::kCompute,
           detail::RuntimeCallbackContext::kLifecycle,
           detail::RuntimeCallbackContext::kDispatcher,
       }) {
    const detail::RuntimeCallbackContextScope callback_scope{context};
    EXPECT_EQ(control->request_restart(*first_run).error().code,
              ErrorCode::kLifecycleInvalidCallingContext);
    EXPECT_EQ(control->await(*receipt, 0ns).error().code,
              ErrorCode::kLifecycleInvalidCallingContext);
    EXPECT_TRUE(control->inspect(*receipt));
    EXPECT_TRUE(control->restrict({
        .allowed_targets = targets,
        .allowed_from_stages = kForwardStages,
    }));
  }

  LifecycleControlProbeState::allow_compute_return();
  ASSERT_TRUE(control->await(*receipt, 5s));
  session.wait();
}

// REQ: RUNTIME-008
// REQ: PARAM-021
TEST(LifecycleControl, SelfRequestWaitsForCurrentComputeRetirementAndDefaultsToConfigure) {
  LifecycleControlProbeState::reset();
  const auto diagnostic_sink = std::make_shared<RecordingLifecycleDiagnosticSink>();
  const ExecutionPlan plan = detail::RuntimeTestPlanAccess::with_diagnostic_sink(
      make_lifecycle_control_plan({.first_action = ProbeAction::kRequestSelf}), diagnostic_sink);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const OperatorRef first = plan_target(plan, 0U);

  RunSession session = run_async(plan);
  const ComputeReleaseGuard release_guard;
  ASSERT_TRUE(LifecycleControlProbeState::wait_for_request()) << diagnostic_tokens(session);
  ASSERT_TRUE(LifecycleControlProbeState::accepted());
  const auto first_run = session.operator_ref(first);
  ASSERT_TRUE(first_run);
  const std::array targets{*first_run};
  constexpr std::array stages{LifecycleStage::kConfigure};
  auto control = session.lifecycle_control({
      .allowed_targets = targets,
      .allowed_from_stages = stages,
  });
  ASSERT_TRUE(control);

  const LifecycleRestartReceipt receipt = LifecycleControlProbeState::receipt();
  EXPECT_EQ(receipt.requested_stage, LifecycleStage::kConfigure);
  const auto queued = control->inspect(receipt);
  ASSERT_TRUE(queued);
  EXPECT_EQ(queued->state, LifecycleTransactionState::kQueued);
  const std::vector before_release = LifecycleControlProbeState::snapshot();
  EXPECT_EQ(first_phase_index(before_release, 1, LifecycleTransitionPhase::kRestartForward),
            before_release.size());

  LifecycleControlProbeState::allow_compute_return();
  const auto completed = control->await(receipt, 5s);
  ASSERT_TRUE(completed);
  EXPECT_EQ(completed->state, LifecycleTransactionState::kPublished);
  session.wait();

  const std::vector events = LifecycleControlProbeState::snapshot();
  const std::size_t compute_returned =
      first_event_index(events, ProbeEventKind::kComputeReturned, 1);
  const std::size_t restart_forward =
      first_phase_index(events, 1, LifecycleTransitionPhase::kRestartForward);
  ASSERT_LT(compute_returned, events.size());
  ASSERT_LT(restart_forward, events.size());
  EXPECT_LT(compute_returned, restart_forward);

  const auto receipt_diagnostics = diagnostic_sink->snapshot();
  ASSERT_EQ(receipt_diagnostics.size(), 1U);
  EXPECT_EQ(receipt_diagnostics.front().origin,
            detail::RuntimeLifecycleRequestOrigin::kComputeSelf);
  EXPECT_EQ(receipt_diagnostics.front().requester, *first_run);
  EXPECT_EQ(receipt_diagnostics.front().receipt.target, *first_run);
}

// REQ: RUNTIME-008
// REQ: RUNTIME-054
// REQ: RUNTIME-060
TEST(LifecycleControl, RestartForwardFailureRollsBackAndRestoresThePublishedLifecycle) {
  LifecycleControlProbeState::reset();
  LifecycleControlProbeState::fail_lifecycle_once(
      1, LifecycleStage::kWarmUp, LifecycleTransitionPhase::kRestartForward);
  const auto diagnostic_sink = std::make_shared<RecordingLifecycleDiagnosticSink>();
  const ExecutionPlan plan = detail::RuntimeTestPlanAccess::with_diagnostic_sink(
      make_lifecycle_control_plan(), diagnostic_sink);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const OperatorRef first = plan_target(plan, 0U);

  RunSession session = run_async(plan);
  const ComputeReleaseGuard release_guard;
  ASSERT_TRUE(LifecycleControlProbeState::wait_for_event(ProbeEventKind::kComputeEntered, 1));
  const auto first_run = session.operator_ref(first);
  ASSERT_TRUE(first_run);
  const std::array targets{*first_run};
  auto control = session.lifecycle_control({
      .allowed_targets = targets,
      .allowed_from_stages = kForwardStages,
  });
  ASSERT_TRUE(control);
  const auto receipt = control->request_restart(*first_run);
  ASSERT_TRUE(receipt);

  LifecycleControlProbeState::allow_compute_return();
  const auto completed = control->await(*receipt, 5s);
  ASSERT_TRUE(completed);
  EXPECT_EQ(completed->state, LifecycleTransactionState::kRolledBack);
  session.wait();
  ASSERT_EQ(session.termination(), RunTermination::kCompleted) << diagnostic_tokens(session);
  const auto failure = std::find_if(
      session.diagnostics().begin(), session.diagnostics().end(), [](const Diagnostic& diagnostic) {
        return diagnostic.detail && diagnostic.detail->stage == LifecycleStage::kWarmUp &&
               diagnostic.detail->phase == LifecycleTransitionPhase::kRestartForward;
      });
  ASSERT_NE(failure, session.diagnostics().end());
  const auto& failure_detail = failure->detail;
  if (!failure_detail.has_value()) {
    FAIL() << "Expected diagnostic detail";
  }
  EXPECT_EQ(failure->severity, DiagnosticSeverity::kWarning);
  EXPECT_EQ(failure_detail->transaction_id, completed->transaction_id);
  EXPECT_FALSE(failure_detail->operator_path.empty());
  EXPECT_TRUE(failure->source.vertex);

  const std::vector events = LifecycleControlProbeState::snapshot();
  EXPECT_NE(first_phase_index(events, 1, LifecycleTransitionPhase::kStartupForward), events.size());
  EXPECT_NE(first_phase_index(events, 1, LifecycleTransitionPhase::kPreRestartTeardown),
            events.size());
  EXPECT_NE(first_phase_index(events, 1, LifecycleTransitionPhase::kRestartForward), events.size());
  EXPECT_NE(first_phase_index(events, 1, LifecycleTransitionPhase::kForwardRollback),
            events.size());
  EXPECT_NE(first_phase_index(events, 1, LifecycleTransitionPhase::kRestoreOld), events.size());
  EXPECT_NE(first_phase_index(events, 1, LifecycleTransitionPhase::kShutdownTeardown),
            events.size());
  EXPECT_EQ(
      event_count(events, 1, LifecycleStage::kRelease, LifecycleTransitionPhase::kForwardRollback),
      1U);
  for (const LifecycleStage stage : kForwardStages) {
    EXPECT_EQ(event_count(events, 1, stage, LifecycleTransitionPhase::kRestoreOld), 1U);
  }
  EXPECT_TRUE(all_lifecycle_generations_are_zero(events));

  const auto receipt_diagnostics = diagnostic_sink->snapshot();
  ASSERT_EQ(receipt_diagnostics.size(), 1U);
  EXPECT_EQ(receipt_diagnostics.front().state, LifecycleTransactionState::kRolledBack);
  EXPECT_EQ(receipt_diagnostics.front().previous_epoch, 1U);
  EXPECT_EQ(receipt_diagnostics.front().candidate_epoch, 2U);
  EXPECT_EQ(receipt_diagnostics.front().effective_epoch, 1U);
  EXPECT_EQ(receipt_diagnostics.front().recovery,
            detail::RuntimeLifecycleRecoveryDisposition::kRestoredOldEpoch);
  expect_lifecycle_failure(receipt_diagnostics.front().primary_failure,
                           1U,
                           LifecycleStage::kWarmUp,
                           LifecycleTransitionPhase::kRestartForward);
  expect_no_lifecycle_failure(receipt_diagnostics.front().rollback_failure);
  expect_no_lifecycle_failure(receipt_diagnostics.front().restoration_failure);
  expect_no_lifecycle_failure(receipt_diagnostics.front().restoration_rollback_failure);
}

// REQ: RUNTIME-008
// REQ: RUNTIME-060
TEST(LifecycleControl, AllocateRollbackRetainsTheDiscoverOnlyPrefix) {
  LifecycleControlProbeState::reset();
  LifecycleControlProbeState::fail_lifecycle_once(
      2, LifecycleStage::kWarmUp, LifecycleTransitionPhase::kRestartForward);
  const auto probe = std::make_shared<DiscoverPrefixProbe>();
  Graph graph{"retained-discover-prefix"};
  const auto target = graph.op<DiscoverPrefixOperator>("prefix", probe);
  const auto peer = graph.op<LifecycleControlProbeOperator>("peer", 2, ProbeAction::kNone);
  graph.partition("prefix-worker").add(target);
  graph.partition("peer-worker").add(peer);
  graph.lifecycle().before(target, peer, LifecycleStage::kWarmUp).allow_external_restart(target);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  CompileOptions options;
  options.lifecycle_transactions = ample_lifecycle_capacity();
  options.deployment
      .bind_thread_placement("prefix-worker", ThreadPlacement{.wake_mode = WakeMode::kBusyPoll})
      .bind_thread_placement("peer-worker", ThreadPlacement{.wake_mode = WakeMode::kBusyPoll});
  const auto plan = compile(graph, options);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  ASSERT_TRUE(LifecycleControlProbeState::wait_for_event(ProbeEventKind::kComputeEntered, 1));
  const auto target_record =
      std::ranges::find_if(plan.lifecycle_restart_targets(),
                           [](const auto& row) { return row.external_control_allowed; });
  ASSERT_NE(target_record, plan.lifecycle_restart_targets().end());
  const auto target_run = session.operator_ref(target_record->target);
  ASSERT_TRUE(target_run);
  const std::array targets{*target_run};
  auto control = session.lifecycle_control(
      {.allowed_targets = targets, .allowed_from_stages = kForwardStages});
  ASSERT_TRUE(control);
  const auto receipt = control->request_restart(
      *target_run, LifecycleRestartOptions{.from_stage = LifecycleStage::kAllocate});
  ASSERT_TRUE(receipt);
  const auto completed = control->await(*receipt, 5s);
  ASSERT_TRUE(completed);
  EXPECT_EQ(completed->state, LifecycleTransactionState::kRolledBack);
  EXPECT_EQ(probe->discoveries, 1U);
  EXPECT_EQ(probe->releases, 0U);
  probe->complete_after_rollback.store(true, std::memory_order_release);
  const bool ended = session.wait_for(5s);
  if (!ended)
    session.request_stop();
  session.wait();
  ASSERT_TRUE(ended) << diagnostic_tokens(session);
  EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
  EXPECT_TRUE(probe->retained_compute);
  EXPECT_EQ(probe->discoveries, 1U);
  EXPECT_EQ(probe->releases, 1U);
  const auto events = LifecycleControlProbeState::snapshot();
  EXPECT_EQ(
      event_count(events, 1, LifecycleStage::kDiscover, LifecycleTransitionPhase::kStartupForward),
      1U);
  EXPECT_EQ(event_count(
                events, 1, LifecycleStage::kRelease, LifecycleTransitionPhase::kPreRestartTeardown),
            1U);
  EXPECT_EQ(
      event_count(events, 1, LifecycleStage::kRelease, LifecycleTransitionPhase::kForwardRollback),
      0U);
  EXPECT_EQ(
      event_count(events, 1, LifecycleStage::kDiscover, LifecycleTransitionPhase::kRestoreOld), 0U);
  EXPECT_EQ(
      event_count(events, 1, LifecycleStage::kRelease, LifecycleTransitionPhase::kShutdownTeardown),
      1U);
  EXPECT_EQ(
      event_count(events, 2, LifecycleStage::kWarmUp, LifecycleTransitionPhase::kRestartForward),
      1U);
}

// REQ: RUNTIME-008
TEST(LifecycleControl, RestartRollbackFailurePreservesTheCandidateFailureSeparately) {
  LifecycleControlProbeState::reset();
  LifecycleControlProbeState::fail_lifecycle_once(
      1, LifecycleStage::kWarmUp, LifecycleTransitionPhase::kRestartForward);
  LifecycleControlProbeState::fail_lifecycle_once(
      1, LifecycleStage::kRelease, LifecycleTransitionPhase::kForwardRollback);
  const auto diagnostic_sink = std::make_shared<RecordingLifecycleDiagnosticSink>();
  const ExecutionPlan plan = detail::RuntimeTestPlanAccess::with_diagnostic_sink(
      make_lifecycle_control_plan(), diagnostic_sink);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const OperatorRef first = plan_target(plan, 0U);

  RunSession session = run_async(plan);
  const ComputeReleaseGuard release_guard;
  ASSERT_TRUE(LifecycleControlProbeState::wait_for_event(ProbeEventKind::kComputeEntered, 1));
  const auto first_run = session.operator_ref(first);
  ASSERT_TRUE(first_run);
  const std::array targets{*first_run};
  auto control = session.lifecycle_control({
      .allowed_targets = targets,
      .allowed_from_stages = kForwardStages,
  });
  ASSERT_TRUE(control);
  const auto receipt = control->request_restart(*first_run);
  ASSERT_TRUE(receipt);

  LifecycleControlProbeState::allow_compute_return();
  const auto completed = control->await(*receipt, 5s);
  ASSERT_TRUE(completed);
  EXPECT_EQ(completed->state, LifecycleTransactionState::kFailedStopped);
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kFailed);

  const std::vector events = LifecycleControlProbeState::snapshot();
  EXPECT_EQ(first_phase_index(events, 1, LifecycleTransitionPhase::kRestoreOld), events.size());

  const auto receipt_diagnostics = diagnostic_sink->snapshot();
  ASSERT_EQ(receipt_diagnostics.size(), 1U);
  EXPECT_EQ(receipt_diagnostics.front().recovery,
            detail::RuntimeLifecycleRecoveryDisposition::kFailedStopped);
  expect_lifecycle_failure(receipt_diagnostics.front().primary_failure,
                           1U,
                           LifecycleStage::kWarmUp,
                           LifecycleTransitionPhase::kRestartForward);
  expect_lifecycle_failure(receipt_diagnostics.front().rollback_failure,
                           1U,
                           LifecycleStage::kRelease,
                           LifecycleTransitionPhase::kForwardRollback);
  expect_no_lifecycle_failure(receipt_diagnostics.front().restoration_failure);
  expect_no_lifecycle_failure(receipt_diagnostics.front().restoration_rollback_failure);
  expect_public_lifecycle_cause(session,
                                completed->transaction_id,
                                LifecycleStage::kRelease,
                                LifecycleTransitionPhase::kForwardRollback,
                                DiagnosticFailureRole::kRollback);
}

// REQ: RUNTIME-008
TEST(LifecycleControl, RestartRestorationFailureStopsTheRunAndMarksTheReceiptFailed) {
  LifecycleControlProbeState::reset();
  LifecycleControlProbeState::fail_lifecycle_once(
      1, LifecycleStage::kWarmUp, LifecycleTransitionPhase::kRestartForward);
  LifecycleControlProbeState::fail_lifecycle_once(
      1, LifecycleStage::kConfigure, LifecycleTransitionPhase::kRestoreOld);
  const auto diagnostic_sink = std::make_shared<RecordingLifecycleDiagnosticSink>();
  const ExecutionPlan plan = detail::RuntimeTestPlanAccess::with_diagnostic_sink(
      make_lifecycle_control_plan(), diagnostic_sink);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const OperatorRef first = plan_target(plan, 0U);

  RunSession session = run_async(plan);
  const ComputeReleaseGuard release_guard;
  ASSERT_TRUE(LifecycleControlProbeState::wait_for_event(ProbeEventKind::kComputeEntered, 1));
  const auto first_run = session.operator_ref(first);
  ASSERT_TRUE(first_run);
  const std::array targets{*first_run};
  auto control = session.lifecycle_control({
      .allowed_targets = targets,
      .allowed_from_stages = kForwardStages,
  });
  ASSERT_TRUE(control);
  const auto receipt = control->request_restart(*first_run);
  ASSERT_TRUE(receipt);

  LifecycleControlProbeState::allow_compute_return();
  const auto completed = control->await(*receipt, 5s);
  ASSERT_TRUE(completed);
  EXPECT_EQ(completed->state, LifecycleTransactionState::kFailedStopped);
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  const auto tokens = diagnostic_tokens(session);
  EXPECT_NE(tokens.find("RUNTIME_LIFECYCLE_CALLBACK_FAILED"), std::string::npos);

  const std::vector events = LifecycleControlProbeState::snapshot();
  EXPECT_NE(first_phase_index(events, 1, LifecycleTransitionPhase::kRestartForward), events.size());
  EXPECT_NE(first_phase_index(events, 1, LifecycleTransitionPhase::kForwardRollback),
            events.size());
  EXPECT_NE(first_phase_index(events, 1, LifecycleTransitionPhase::kRestoreOld), events.size());

  const auto receipt_diagnostics = diagnostic_sink->snapshot();
  ASSERT_EQ(receipt_diagnostics.size(), 1U);
  EXPECT_EQ(receipt_diagnostics.front().state, LifecycleTransactionState::kFailedStopped);
  EXPECT_EQ(receipt_diagnostics.front().effective_epoch, 0U);
  EXPECT_EQ(receipt_diagnostics.front().recovery,
            detail::RuntimeLifecycleRecoveryDisposition::kFailedStopped);
  expect_lifecycle_failure(receipt_diagnostics.front().primary_failure,
                           1U,
                           LifecycleStage::kWarmUp,
                           LifecycleTransitionPhase::kRestartForward);
  expect_no_lifecycle_failure(receipt_diagnostics.front().rollback_failure);
  expect_lifecycle_failure(receipt_diagnostics.front().restoration_failure,
                           1U,
                           LifecycleStage::kConfigure,
                           LifecycleTransitionPhase::kRestoreOld);
  expect_no_lifecycle_failure(receipt_diagnostics.front().restoration_rollback_failure);
  expect_public_lifecycle_cause(session,
                                completed->transaction_id,
                                LifecycleStage::kConfigure,
                                LifecycleTransitionPhase::kRestoreOld,
                                DiagnosticFailureRole::kRestoration);
}

// REQ: RUNTIME-008
TEST(LifecycleControl, RestorationRollbackFailurePreservesEveryFailureStageSeparately) {
  LifecycleControlProbeState::reset();
  LifecycleControlProbeState::fail_lifecycle_once(
      1, LifecycleStage::kConfigure, LifecycleTransitionPhase::kRestartForward);
  LifecycleControlProbeState::fail_lifecycle_once(
      1, LifecycleStage::kWarmUp, LifecycleTransitionPhase::kRestoreOld);
  LifecycleControlProbeState::fail_lifecycle_once(
      1, LifecycleStage::kRelease, LifecycleTransitionPhase::kForwardRollback);
  const auto diagnostic_sink = std::make_shared<RecordingLifecycleDiagnosticSink>();
  const ExecutionPlan plan = detail::RuntimeTestPlanAccess::with_diagnostic_sink(
      make_lifecycle_control_plan(), diagnostic_sink);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const OperatorRef first = plan_target(plan, 0U);

  RunSession session = run_async(plan);
  const ComputeReleaseGuard release_guard;
  ASSERT_TRUE(LifecycleControlProbeState::wait_for_event(ProbeEventKind::kComputeEntered, 1));
  const auto first_run = session.operator_ref(first);
  ASSERT_TRUE(first_run);
  const std::array targets{*first_run};
  auto control = session.lifecycle_control({
      .allowed_targets = targets,
      .allowed_from_stages = kForwardStages,
  });
  ASSERT_TRUE(control);
  const auto receipt = control->request_restart(*first_run);
  ASSERT_TRUE(receipt);

  LifecycleControlProbeState::allow_compute_return();
  const auto completed = control->await(*receipt, 5s);
  ASSERT_TRUE(completed);
  EXPECT_EQ(completed->state, LifecycleTransactionState::kFailedStopped);
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kFailed);

  const auto receipt_diagnostics = diagnostic_sink->snapshot();
  ASSERT_EQ(receipt_diagnostics.size(), 1U);
  EXPECT_EQ(receipt_diagnostics.front().recovery,
            detail::RuntimeLifecycleRecoveryDisposition::kFailedStopped);
  expect_lifecycle_failure(receipt_diagnostics.front().primary_failure,
                           1U,
                           LifecycleStage::kConfigure,
                           LifecycleTransitionPhase::kRestartForward);
  expect_no_lifecycle_failure(receipt_diagnostics.front().rollback_failure);
  expect_lifecycle_failure(receipt_diagnostics.front().restoration_failure,
                           1U,
                           LifecycleStage::kWarmUp,
                           LifecycleTransitionPhase::kRestoreOld);
  expect_lifecycle_failure(receipt_diagnostics.front().restoration_rollback_failure,
                           1U,
                           LifecycleStage::kRelease,
                           LifecycleTransitionPhase::kForwardRollback);
  expect_public_lifecycle_cause(session,
                                completed->transaction_id,
                                LifecycleStage::kWarmUp,
                                LifecycleTransitionPhase::kRestoreOld,
                                DiagnosticFailureRole::kRestoration);
  expect_public_lifecycle_cause(session,
                                completed->transaction_id,
                                LifecycleStage::kRelease,
                                LifecycleTransitionPhase::kForwardRollback,
                                DiagnosticFailureRole::kRollback);
}

// REQ: RUNTIME-008
TEST(LifecycleControl, StopDuringRestartCommitsTheExactExecutionOutcome) {
  enum class RestartOutcome : std::uint8_t {
    kPublished,
    kRolledBack,
    kFailedStopped,
  };
  constexpr std::array outcomes{
      RestartOutcome::kPublished,
      RestartOutcome::kRolledBack,
      RestartOutcome::kFailedStopped,
  };

  for (const RestartOutcome outcome : outcomes) {
    SCOPED_TRACE(static_cast<unsigned>(outcome));
    LifecycleControlProbeState::reset();
    if (outcome != RestartOutcome::kPublished) {
      LifecycleControlProbeState::fail_lifecycle_once(
          1, LifecycleStage::kWarmUp, LifecycleTransitionPhase::kRestartForward);
    }
    if (outcome == RestartOutcome::kFailedStopped) {
      LifecycleControlProbeState::fail_lifecycle_once(
          1, LifecycleStage::kRelease, LifecycleTransitionPhase::kForwardRollback);
    }
    LifecycleControlProbeState::block_lifecycle(
        1, LifecycleStage::kWarmUp, LifecycleTransitionPhase::kRestartForward);
    const auto diagnostic_sink = std::make_shared<RecordingLifecycleDiagnosticSink>();
    const ExecutionPlan plan = detail::RuntimeTestPlanAccess::with_diagnostic_sink(
        make_lifecycle_control_plan(), diagnostic_sink);
    ASSERT_TRUE(plan.ok()) << plan.json();
    const OperatorRef first = plan_target(plan, 0U);

    RunSession session = run_async(plan);
    const ComputeReleaseGuard release_guard;
    ASSERT_TRUE(LifecycleControlProbeState::wait_for_event(ProbeEventKind::kComputeEntered, 1));
    const auto first_run = session.operator_ref(first);
    ASSERT_TRUE(first_run);
    const std::array targets{*first_run};
    auto control = session.lifecycle_control({
        .allowed_targets = targets,
        .allowed_from_stages = kForwardStages,
    });
    ASSERT_TRUE(control);
    const auto receipt = control->request_restart(*first_run);
    ASSERT_TRUE(receipt);

    LifecycleControlProbeState::allow_compute_return();
    ASSERT_TRUE(LifecycleControlProbeState::wait_for_lifecycle_block());
    const auto restarting = control->inspect(*receipt);
    ASSERT_TRUE(restarting);
    EXPECT_EQ(restarting->state, LifecycleTransactionState::kRestarting);
    session.request_stop();
    LifecycleControlProbeState::release_lifecycle_block();

    const auto completed = control->await(*receipt, 5s);
    ASSERT_TRUE(completed);
    session.wait();
    const auto diagnostics = diagnostic_sink->snapshot();
    ASSERT_EQ(diagnostics.size(), 1U);
    const auto& diagnostic = diagnostics.front();

    switch (outcome) {
      case RestartOutcome::kPublished:
        EXPECT_EQ(completed->state, LifecycleTransactionState::kPublished);
        EXPECT_EQ(session.termination(), RunTermination::kStopped);
        EXPECT_EQ(diagnostic.state, LifecycleTransactionState::kPublished);
        EXPECT_EQ(diagnostic.recovery, detail::RuntimeLifecycleRecoveryDisposition::kPublished);
        EXPECT_EQ(diagnostic.effective_epoch, 2U);
        break;
      case RestartOutcome::kRolledBack:
        EXPECT_EQ(completed->state, LifecycleTransactionState::kRolledBack);
        EXPECT_EQ(session.termination(), RunTermination::kStopped);
        EXPECT_EQ(diagnostic.state, LifecycleTransactionState::kRolledBack);
        EXPECT_EQ(diagnostic.recovery,
                  detail::RuntimeLifecycleRecoveryDisposition::kRestoredOldEpoch);
        EXPECT_EQ(diagnostic.effective_epoch, 1U);
        break;
      case RestartOutcome::kFailedStopped:
        EXPECT_EQ(completed->state, LifecycleTransactionState::kFailedStopped);
        EXPECT_EQ(session.termination(), RunTermination::kFailed);
        EXPECT_EQ(diagnostic.state, LifecycleTransactionState::kFailedStopped);
        EXPECT_EQ(diagnostic.recovery, detail::RuntimeLifecycleRecoveryDisposition::kFailedStopped);
        EXPECT_EQ(diagnostic.effective_epoch, 0U);
        break;
    }
  }
}

// REQ: RUNTIME-008
TEST(LifecycleControl, StopCancelsQueuedRestartAndClosesFutureIngress) {
  LifecycleControlProbeState::reset();
  const auto diagnostic_sink = std::make_shared<RecordingLifecycleDiagnosticSink>();
  const ExecutionPlan plan = detail::RuntimeTestPlanAccess::with_diagnostic_sink(
      make_lifecycle_control_plan(), diagnostic_sink);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const OperatorRef first = plan_target(plan, 0U);

  RunSession session = run_async(plan);
  const ComputeReleaseGuard release_guard;
  ASSERT_TRUE(LifecycleControlProbeState::wait_for_event(ProbeEventKind::kComputeEntered, 1));
  const auto first_run = session.operator_ref(first);
  ASSERT_TRUE(first_run);
  const std::array targets{*first_run};
  auto control = session.lifecycle_control({
      .allowed_targets = targets,
      .allowed_from_stages = kForwardStages,
  });
  ASSERT_TRUE(control);
  const auto receipt = control->request_restart(*first_run);
  ASSERT_TRUE(receipt);

  session.request_stop();
  const auto queued = control->inspect(*receipt);
  ASSERT_TRUE(queued);
  EXPECT_EQ(queued->state, LifecycleTransactionState::kQueued);
  EXPECT_EQ(control->request_restart(*first_run).error().code, ErrorCode::kClosed);
  LifecycleControlProbeState::allow_compute_return();
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kStopped);
  const auto canceled = control->inspect(*receipt);
  ASSERT_TRUE(canceled);
  EXPECT_EQ(canceled->state, LifecycleTransactionState::kCanceled);

  const std::vector events = LifecycleControlProbeState::snapshot();
  EXPECT_EQ(first_phase_index(events, 1, LifecycleTransitionPhase::kRestartForward), events.size());

  const auto receipt_diagnostics = diagnostic_sink->snapshot();
  ASSERT_EQ(receipt_diagnostics.size(), 1U);
  EXPECT_EQ(receipt_diagnostics.front().state, LifecycleTransactionState::kCanceled);
  EXPECT_EQ(receipt_diagnostics.front().effective_epoch, 1U);
  EXPECT_EQ(receipt_diagnostics.front().recovery,
            detail::RuntimeLifecycleRecoveryDisposition::kCanceled);
}

// Both paths hold the first callback while the second Operator's source-time-zero candidate is
// frozen, then advance the deterministic clock beyond its five-nanosecond latest start. Stop and
// restart must cancel that candidate before the invocation gate, so neither path may publish the
// deadline miss that would be mandatory if the stale candidate reached the gate.
// REQ: RUNTIME-008
// REQ: RUNTIME-028
// REQ: RUNTIME-081
TEST(LifecycleControl, StopAndRestartFencesSuppressQueuedCandidateDeadlineGate) {
  {
    LifecycleControlProbeState::reset();
    const ExecutionPlan base = make_lifecycle_control_plan({.deadline_second = true});
    ASSERT_TRUE(base.ok()) << base.json();
    const OperatorRef second = plan_target(base, 1U);
    auto invocation_control = std::make_shared<detail::RuntimePreDispatchTestControl>(second.id);
    const PreDispatchReleaseGuard invocation_release{invocation_control};
    const ExecutionPlan plan =
        detail::RuntimeTestPlanAccess::enable_pre_dispatch_interleaving(base, invocation_control);
    ASSERT_TRUE(plan.ok()) << plan.json();
    ASSERT_EQ(plan.max_start_delays().size(), 1U);

    RunSession session = run_async(plan);
    const ComputeReleaseGuard release_guard;
    ASSERT_TRUE(LifecycleControlProbeState::wait_for_event(ProbeEventKind::kComputeEntered, 1))
        << diagnostic_tokens(session);
    ASSERT_TRUE(invocation_control->wait_until_paused()) << diagnostic_tokens(session);
    LifecycleControlProbeState::clock_now_ns.store(6, std::memory_order_relaxed);
    session.request_stop();
    invocation_control->release();
    LifecycleControlProbeState::allow_compute_return();
    session.wait();

    EXPECT_EQ(session.termination(), RunTermination::kStopped) << diagnostic_tokens(session);
    const std::vector events = LifecycleControlProbeState::snapshot();
    EXPECT_EQ(first_event_index(events, ProbeEventKind::kComputeEntered, 2), events.size());
    EXPECT_EQ(diagnostic_tokens(session).find("MAX_START_DELAY_MISS"), std::string::npos);
  }

  {
    LifecycleControlProbeState::reset();
    const ExecutionPlan base = make_lifecycle_control_plan({
        .first_action = ProbeAction::kRequestCross,
        .deadline_second = true,
    });
    ASSERT_TRUE(base.ok()) << base.json();
    const OperatorRef second = plan_target(base, 1U);
    auto invocation_control = std::make_shared<detail::RuntimePreDispatchTestControl>(second.id);
    const PreDispatchReleaseGuard invocation_release{invocation_control};
    const ExecutionPlan plan =
        detail::RuntimeTestPlanAccess::enable_pre_dispatch_interleaving(base, invocation_control);
    ASSERT_TRUE(plan.ok()) << plan.json();
    ASSERT_EQ(plan.max_start_delays().size(), 1U);

    RunSession session = run_async(plan);
    const ComputeReleaseGuard release_guard;
    ASSERT_TRUE(LifecycleControlProbeState::wait_for_event(ProbeEventKind::kComputeEntered, 1))
        << diagnostic_tokens(session);
    ASSERT_TRUE(invocation_control->wait_until_paused()) << diagnostic_tokens(session);
    const auto second_run = session.operator_ref(second);
    ASSERT_TRUE(second_run);
    LifecycleControlProbeState::set_cross_target(*second_run);
    ASSERT_TRUE(LifecycleControlProbeState::wait_for_request()) << diagnostic_tokens(session);
    ASSERT_TRUE(LifecycleControlProbeState::accepted());

    const std::array targets{*second_run};
    constexpr std::array stages{LifecycleStage::kConfigure};
    auto control = session.lifecycle_control({
        .allowed_targets = targets,
        .allowed_from_stages = stages,
    });
    ASSERT_TRUE(control);
    const LifecycleRestartReceipt receipt = LifecycleControlProbeState::receipt();

    LifecycleControlProbeState::clock_now_ns.store(6, std::memory_order_relaxed);
    invocation_control->release();
    LifecycleControlProbeState::allow_compute_return();
    const auto completed = control->await(receipt, 5s);
    ASSERT_TRUE(completed) << diagnostic_tokens(session);
    EXPECT_EQ(completed->state, LifecycleTransactionState::kPublished);
    session.wait();

    EXPECT_EQ(session.termination(), RunTermination::kCompleted) << diagnostic_tokens(session);
    const std::vector events = LifecycleControlProbeState::snapshot();
    EXPECT_EQ(first_event_index(events, ProbeEventKind::kComputeEntered, 2), events.size());
    EXPECT_EQ(diagnostic_tokens(session).find("MAX_START_DELAY_MISS"), std::string::npos);
  }
}

// REQ: RUNTIME-054
// REQ: RUNTIME-060
// REQ: LIFECYCLE-013
// REQ: LIFECYCLE-014
TEST(LifecycleControl, SingleOwnerFatalRestartPreservesPrimaryAndRecoveryContext) {
  struct RecoveryCase {
    LifecycleStage stage;
    LifecycleTransitionPhase phase;
    DiagnosticFailureRole role;
    const char* message;
  };
  constexpr std::array recoveries{
      RecoveryCase{LifecycleStage::kRelease,
                   LifecycleTransitionPhase::kForwardRollback,
                   DiagnosticFailureRole::kRollback,
                   "candidate rollback failure"},
      RecoveryCase{LifecycleStage::kConfigure,
                   LifecycleTransitionPhase::kRestoreOld,
                   DiagnosticFailureRole::kRestoration,
                   "previous lifecycle restoration failure"},
  };
  for (const bool cross_target : {false, true}) {
    for (const auto& recovery : recoveries) {
      SCOPED_TRACE(cross_target ? "cross target" : "self target");
      SCOPED_TRACE(recovery.message);
      LifecycleControlProbeState::reset();
      const std::int32_t target_identity = cross_target ? 2 : 1;
      LifecycleControlProbeState::fail_lifecycle_once(
          target_identity, LifecycleStage::kWarmUp, LifecycleTransitionPhase::kRestartForward);
      LifecycleControlProbeState::fail_lifecycle_once(
          target_identity, recovery.stage, recovery.phase);
      Graph graph{"single-owner-fatal-restart"};
      const auto first = graph.op<LifecycleClockRestartProbeOperator>(
          "first", 1, cross_target ? ProbeAction::kRequestCross : ProbeAction::kRequestSelf);
      const auto second =
          graph.op<LifecycleClockRestartProbeOperator>("second", 2, ProbeAction::kNone);
      graph.partition("shared-clock-worker").include_all();
      graph.lifecycle()
          .allow_self_restart(first)
          .allow_external_restart(first)
          .allow_external_restart(second)
          .allow_restart_request(first, second);
      graph.set_default_clock(graph.add_clock<LifecycleControlProbeClock>("control-clock"));
      CompileOptions options;
      options.deployment.bind_thread_placement("shared-clock-worker",
                                               ThreadPlacement{.wake_mode = WakeMode::kBusyPoll});
      options.lifecycle_transactions = ample_lifecycle_capacity();
      const auto sink = std::make_shared<RecordingLifecycleDiagnosticSink>();
      const ExecutionPlan plan =
          detail::RuntimeTestPlanAccess::with_diagnostic_sink(compile(graph, options), sink);
      ASSERT_TRUE(plan.ok()) << plan.json();
      ASSERT_EQ(plan.execution_partitions().size(), 1U);
      ASSERT_EQ(plan.execution_lanes().size(), 1U);
      RunSession session = run_async(plan);
      const ComputeReleaseGuard release_guard;
      ASSERT_TRUE(LifecycleControlProbeState::wait_for_event(ProbeEventKind::kComputeEntered, 1));
      const auto target = session.operator_ref(plan_target(plan, cross_target ? 1U : 0U));
      ASSERT_TRUE(target);
      if (cross_target) {
        LifecycleControlProbeState::set_cross_target(*target);
      }
      ASSERT_TRUE(LifecycleControlProbeState::wait_for_request());
      ASSERT_TRUE(LifecycleControlProbeState::accepted());
      const std::array targets{*target};
      auto control = session.lifecycle_control({
          .allowed_targets = targets,
          .allowed_from_stages = kForwardStages,
      });
      ASSERT_TRUE(control);
      const auto receipt = LifecycleControlProbeState::receipt();
      LifecycleControlProbeState::allow_compute_return();
      const auto completed = control->await(receipt, 5s);
      ASSERT_TRUE(completed);
      EXPECT_EQ(completed->state, LifecycleTransactionState::kFailedStopped);
      EXPECT_NE(completed->transaction_id, 0U);
      session.wait();
      EXPECT_EQ(session.termination(), RunTermination::kFailed);

      // Inspect after shutdown so borrowed executor captures cannot satisfy these checks.
      const auto diagnostics = session.diagnostics();
      const auto primary =
          std::find_if(diagnostics.begin(), diagnostics.end(), [](const auto& row) {
            return row.detail && row.detail->stage == LifecycleStage::kWarmUp &&
                   row.detail->phase == LifecycleTransitionPhase::kRestartForward;
          });
      const auto secondary =
          std::find_if(diagnostics.begin(), diagnostics.end(), [&](const auto& row) {
            return row.detail && row.detail->stage == recovery.stage &&
                   row.detail->phase == recovery.phase;
          });
      ASSERT_NE(primary, diagnostics.end());
      ASSERT_NE(secondary, diagnostics.end());
      EXPECT_NE(primary, secondary);
      for (const auto* record : {&*primary, &*secondary}) {
        const auto& record_detail = record->detail;
        if (!record_detail.has_value()) {
          FAIL() << "Expected diagnostic detail";
        }
        EXPECT_EQ(record->token, "RUNTIME_LIFECYCLE_CALLBACK_FAILED");
        EXPECT_EQ(record_detail->operation, DiagnosticOperation::kLifecycle);
        EXPECT_EQ(record_detail->operator_path, cross_target ? "second" : "first");
        EXPECT_EQ(record_detail->transaction_id, completed->transaction_id);
      }
      const auto& primary_detail = primary->detail;
      if (!primary_detail.has_value()) {
        FAIL() << "Expected diagnostic detail";
      }
      const auto& secondary_detail = secondary->detail;
      if (!secondary_detail.has_value()) {
        FAIL() << "Expected diagnostic detail";
      }
      EXPECT_EQ(primary_detail->error.code, ErrorCode::kInvalidArgument);
      EXPECT_EQ(primary_detail->error.message, "candidate warm-up failure");
      EXPECT_EQ(primary_detail->role, DiagnosticFailureRole::kPrimary);
      EXPECT_FALSE(primary_detail->primary_diagnostic_index);
      EXPECT_EQ(secondary_detail->error.code, ErrorCode::kFailure);
      EXPECT_EQ(secondary_detail->error.message, recovery.message);
      EXPECT_EQ(secondary_detail->role, recovery.role);
      EXPECT_EQ(secondary_detail->primary_diagnostic_index,
                static_cast<std::uint32_t>(std::distance(diagnostics.begin(), primary)));
      const auto receipts = sink->snapshot();
      ASSERT_EQ(receipts.size(), 1U);
      EXPECT_EQ(receipts.front().transaction_id, completed->transaction_id);
      EXPECT_EQ(receipts.front().state, LifecycleTransactionState::kFailedStopped);
      EXPECT_EQ(receipts.front().recovery,
                detail::RuntimeLifecycleRecoveryDisposition::kFailedStopped);
      EXPECT_EQ(receipts.front().effective_epoch, 0U);
    }
  }
}

// REQ: RUNTIME-008
// REQ: RUNTIME-054
// REQ: RUNTIME-060
TEST(LifecycleControl, ComputeFailureCancelsItsQueuedSelfRestartBeforeLifecycleEntry) {
  LifecycleControlProbeState::reset();
  const ExecutionPlan plan =
      make_lifecycle_control_plan({.first_action = ProbeAction::kRequestSelfThenFail});
  ASSERT_TRUE(plan.ok()) << plan.json();
  ASSERT_EQ(plan.execution_partitions().size(), 2U);
  ASSERT_EQ(plan.execution_lanes().size(), 2U);
  const OperatorRef first = plan_target(plan, 0U);

  RunSession session = run_async(plan);
  const ComputeReleaseGuard release_guard;
  ASSERT_TRUE(LifecycleControlProbeState::wait_for_request());
  ASSERT_TRUE(LifecycleControlProbeState::accepted());
  const auto first_run = session.operator_ref(first);
  ASSERT_TRUE(first_run);
  const std::array targets{*first_run};
  auto control = session.lifecycle_control({
      .allowed_targets = targets,
      .allowed_from_stages = kForwardStages,
  });
  ASSERT_TRUE(control);
  const LifecycleRestartReceipt receipt = LifecycleControlProbeState::receipt();

  LifecycleControlProbeState::allow_compute_return();
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  EXPECT_EQ(diagnostic_tokens(session).find("RUNTIME_EXECUTION_LANE_PLAN_INVALID"),
            std::string::npos);
  const auto diagnostics = session.diagnostics();
  const auto failure = std::find_if(diagnostics.begin(), diagnostics.end(), [](const auto& row) {
    return row.token == "RUNTIME_OPERATOR_CALLBACK_FAILED";
  });
  ASSERT_NE(failure, diagnostics.end());
  const auto& failure_detail = failure->detail;
  if (!failure_detail.has_value()) {
    FAIL() << "Expected diagnostic detail";
  }
  EXPECT_EQ(failure_detail->operation, DiagnosticOperation::kCompute);
  EXPECT_EQ(failure_detail->operator_path, "first");
  EXPECT_EQ(failure_detail->error.code, ErrorCode::kFailure);
  EXPECT_EQ(failure_detail->error.message, "compute failure after queued self restart");
  const auto canceled = control->inspect(receipt);
  ASSERT_TRUE(canceled);
  EXPECT_EQ(canceled->state, LifecycleTransactionState::kCanceled);
  const std::vector events = LifecycleControlProbeState::snapshot();
  EXPECT_EQ(first_phase_index(events, 1, LifecycleTransitionPhase::kRestartForward), events.size());
}

// REQ: RUNTIME-008
// REQ: PARAM-021
TEST(LifecycleControl, AuthorizedCrossTargetRequestFencesIdleTargetsPreRestartCandidate) {
  LifecycleControlProbeState::reset();
  const auto diagnostic_sink = std::make_shared<RecordingLifecycleDiagnosticSink>();
  const ExecutionPlan base = detail::RuntimeTestPlanAccess::with_diagnostic_sink(
      make_lifecycle_control_plan({.first_action = ProbeAction::kRequestCross}), diagnostic_sink);
  ASSERT_TRUE(base.ok()) << base.json();
  const OperatorRef second = plan_target(base, 1U);
  auto invocation_control = std::make_shared<detail::RuntimePreDispatchTestControl>(second.id);
  const PreDispatchReleaseGuard invocation_release{invocation_control};
  const ExecutionPlan plan =
      detail::RuntimeTestPlanAccess::enable_pre_dispatch_interleaving(base, invocation_control);
  ASSERT_TRUE(plan.ok()) << plan.json();

  RunSession session = run_async(plan);
  const ComputeReleaseGuard release_guard;
  ASSERT_TRUE(LifecycleControlProbeState::wait_for_event(ProbeEventKind::kComputeEntered, 1))
      << diagnostic_tokens(session);
  ASSERT_TRUE(invocation_control->wait_until_paused()) << diagnostic_tokens(session);
  const auto second_run = session.operator_ref(second);
  ASSERT_TRUE(second_run);
  LifecycleControlProbeState::set_cross_target(*second_run);
  ASSERT_TRUE(LifecycleControlProbeState::wait_for_request());
  ASSERT_TRUE(LifecycleControlProbeState::accepted());

  const std::array targets{*second_run};
  constexpr std::array stages{LifecycleStage::kConfigure};
  auto control = session.lifecycle_control({
      .allowed_targets = targets,
      .allowed_from_stages = stages,
  });
  ASSERT_TRUE(control);
  const LifecycleRestartReceipt receipt = LifecycleControlProbeState::receipt();
  ASSERT_EQ(receipt.target, *second_run);

  invocation_control->release();
  LifecycleControlProbeState::allow_compute_return();
  const auto completed = control->await(receipt, 5s);
  ASSERT_TRUE(completed);
  EXPECT_EQ(completed->state, LifecycleTransactionState::kPublished);
  session.wait();

  const std::vector events = LifecycleControlProbeState::snapshot();
  const std::size_t first_compute_return =
      first_event_index(events, ProbeEventKind::kComputeReturned, 1);
  const std::size_t target_restart =
      first_phase_index(events, 2, LifecycleTransitionPhase::kRestartForward);
  const std::size_t target_compute = first_event_index(events, ProbeEventKind::kComputeEntered, 2);
  ASSERT_LT(first_compute_return, events.size());
  ASSERT_LT(target_restart, events.size());
  EXPECT_LT(first_compute_return, target_restart);
  EXPECT_EQ(target_compute, events.size());

  const auto receipt_diagnostics = diagnostic_sink->snapshot();
  ASSERT_EQ(receipt_diagnostics.size(), 1U);
  EXPECT_EQ(receipt_diagnostics.front().origin,
            detail::RuntimeLifecycleRequestOrigin::kComputeCrossTarget);
  EXPECT_EQ(receipt_diagnostics.front().requester.id, plan_target(plan, 0U).id);
  EXPECT_EQ(receipt_diagnostics.front().receipt.target, *second_run);
}

// Compare published and rolled-back clock candidates with the target paused before compute.
void expect_cross_target_frozen_restart(bool rollback) {
  LifecycleControlProbeState::reset();
  if (rollback) {
    LifecycleControlProbeState::fail_lifecycle_once(
        2, LifecycleStage::kConfigure, LifecycleTransitionPhase::kRestartForward);
  }
  const ExecutionPlan base = make_lifecycle_clock_restart_plan();
  ASSERT_TRUE(base.ok()) << base.json();
  const OperatorRef second = plan_target(base, 1U);
  auto invocation_control = std::make_shared<detail::RuntimePreDispatchTestControl>(second.id);
  const ExecutionPlan plan =
      detail::RuntimeTestPlanAccess::enable_pre_dispatch_interleaving(base, invocation_control);
  ASSERT_TRUE(plan.ok()) << plan.json();

  RunSession session = run_async(plan);
  const PreDispatchReleaseGuard invocation_release{invocation_control};
  const ComputeReleaseGuard release_guard;
  ASSERT_TRUE(LifecycleControlProbeState::wait_for_event(ProbeEventKind::kComputeEntered, 1));
  ASSERT_TRUE(invocation_control->wait_until_paused()) << diagnostic_tokens(session);
  const auto second_run = session.operator_ref(second);
  ASSERT_TRUE(second_run);
  // Key setup: the target's old clock candidate is frozen before the running requester
  // submits restart; neither owner is released until acceptance is observed.
  LifecycleControlProbeState::set_cross_target(*second_run);
  ASSERT_TRUE(LifecycleControlProbeState::wait_for_request());
  ASSERT_TRUE(LifecycleControlProbeState::accepted());

  const std::array targets{*second_run};
  constexpr std::array stages{LifecycleStage::kConfigure};
  auto control = session.lifecycle_control({
      .allowed_targets = targets,
      .allowed_from_stages = stages,
  });
  ASSERT_TRUE(control);
  const LifecycleRestartReceipt receipt = LifecycleControlProbeState::receipt();

  invocation_control->release();
  LifecycleControlProbeState::allow_compute_return();
  const auto completed = control->await(receipt, 5s);
  ASSERT_TRUE(completed);
  EXPECT_EQ(
      completed->state,
      rollback ? LifecycleTransactionState::kRolledBack : LifecycleTransactionState::kPublished);
  ASSERT_TRUE(LifecycleControlProbeState::wait_for_event(ProbeEventKind::kComputeEntered, 2));
  session.request_stop();
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kStopped);

  const std::vector events = LifecycleControlProbeState::snapshot();
  std::vector<Tag> target_tags;
  for (const auto& event : events) {
    if (event.kind == ProbeEventKind::kComputeEntered && event.identity == 2) {
      target_tags.push_back(event.tag);
    }
  }
  // Key assertion: one target activation keeps the original Tag on rollback, or uses
  // the newly published generation after the old frozen candidate is retired.
  ASSERT_EQ(target_tags.size(), 1U);
  EXPECT_EQ(target_tags.front(), (Tag{1U, rollback ? 1U : 2U, 0U}));

  const std::size_t requester_return =
      first_event_index(events, ProbeEventKind::kComputeReturned, 1);
  const std::size_t target_restart =
      first_phase_index(events, 2, LifecycleTransitionPhase::kRestartForward);
  const std::size_t target_compute = first_event_index(events, ProbeEventKind::kComputeEntered, 2);
  ASSERT_LT(requester_return, events.size());
  ASSERT_LT(target_restart, events.size());
  ASSERT_LT(target_compute, events.size());
  EXPECT_LT(requester_return, target_restart);
  EXPECT_LT(target_restart, target_compute);
}

// REQ: RUNTIME-008
// REQ: RUNTIME-012
// REQ: RUNTIME-024
TEST(LifecycleControl, CrossTargetRestartFencesFrozenCandidateBeforePublishingNewGeneration) {
  expect_cross_target_frozen_restart(false);
}

// REQ: RUNTIME-008
// REQ: RUNTIME-012
// REQ: RUNTIME-024
TEST(LifecycleControl, CrossTargetRollbackPreservesFrozenClockCandidate) {
  expect_cross_target_frozen_restart(true);
}

// REQ: RUNTIME-004
// REQ: RUNTIME-008
// REQ: RUNTIME-012
// REQ: RUNTIME-021
TEST(LifecycleControl, DependencyClosureRestartFencesEveryMemberAndPreservesUnrelatedGeneration) {
  LifecycleControlProbeState::reset();
  const ExecutionPlan plan = make_lifecycle_dependency_closure_restart_plan();
  ASSERT_TRUE(plan.ok()) << plan.json();
  const OperatorRef target = plan_target(plan, 1U);
  const OperatorRef unrelated = plan_target(plan, 2U);
  const OperatorRef dependent = plan_target(plan, 3U);
  const auto closure = std::find_if(
      plan.lifecycle_restart_closures().begin(),
      plan.lifecycle_restart_closures().end(),
      [&](const LifecycleRestartClosurePlanRecord& record) { return record.target == target; });
  ASSERT_NE(closure, plan.lifecycle_restart_closures().end());
  ASSERT_EQ(closure->closure.size(), 2U);
  EXPECT_NE(std::find(closure->closure.begin(), closure->closure.end(), target),
            closure->closure.end());
  EXPECT_NE(std::find(closure->closure.begin(), closure->closure.end(), dependent),
            closure->closure.end());
  EXPECT_EQ(std::find(closure->closure.begin(), closure->closure.end(), unrelated),
            closure->closure.end());

  RunSession session = run_async(plan);
  const ComputeReleaseGuard release_guard;
  ASSERT_TRUE(LifecycleControlProbeState::wait_for_event(ProbeEventKind::kComputeEntered, 1))
      << diagnostic_tokens(session);
  const auto target_run = session.operator_ref(target);
  ASSERT_TRUE(target_run);
  LifecycleControlProbeState::set_cross_target(*target_run);
  ASSERT_TRUE(LifecycleControlProbeState::wait_for_request());
  ASSERT_TRUE(LifecycleControlProbeState::accepted());

  const std::array targets{*target_run};
  constexpr std::array stages{LifecycleStage::kConfigure};
  auto control = session.lifecycle_control({
      .allowed_targets = targets,
      .allowed_from_stages = stages,
  });
  ASSERT_TRUE(control);
  const LifecycleRestartReceipt receipt = LifecycleControlProbeState::receipt();

  LifecycleControlProbeState::allow_compute_return();
  const auto completed = control->await(receipt, 5s);
  ASSERT_TRUE(completed);
  EXPECT_EQ(completed->state, LifecycleTransactionState::kPublished);
  ASSERT_TRUE(LifecycleControlProbeState::wait_for_compute_generation(2, 2U));
  ASSERT_TRUE(LifecycleControlProbeState::wait_for_compute_generation(3, 2U));
  ASSERT_TRUE(LifecycleControlProbeState::wait_for_event(ProbeEventKind::kComputeEntered, 4));
  session.request_stop();
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kStopped);

  const std::vector events = LifecycleControlProbeState::snapshot();
  std::vector<std::pair<std::int32_t, std::uint32_t>> compute_generations;
  const auto compute_generation_index = [&](std::int32_t identity, std::uint32_t generation) {
    const auto found = std::find_if(events.begin(), events.end(), [=](const ProbeEvent& candidate) {
      return candidate.kind == ProbeEventKind::kComputeEntered && candidate.identity == identity &&
             candidate.tag.generation == generation;
    });
    return found == events.end() ? events.size()
                                 : static_cast<std::size_t>(std::distance(events.begin(), found));
  };
  for (const ProbeEvent& event : events) {
    if (event.kind != ProbeEventKind::kComputeEntered) {
      continue;
    }
    ASSERT_TRUE(event.tag.valid());
    if (event.identity == 2 || event.identity == 3 || event.identity == 4) {
      const std::pair observed{event.identity, event.tag.generation};
      if (std::find(compute_generations.begin(), compute_generations.end(), observed) ==
          compute_generations.end()) {
        compute_generations.push_back(observed);
      }
    }
    if (event.identity == 2 || event.identity == 3) {
      EXPECT_TRUE(event.tag.generation == 1U || event.tag.generation == 2U)
          << "closure member " << event.identity << " computed in unexpected generation "
          << event.tag.generation;
    }
    if (event.identity == 4) {
      EXPECT_EQ(event.tag.generation, 1U);
    }
  }
  // The requester can publish the restart before either independent closure-member lane performs
  // its first activation. Generation one is therefore optional; generation two proves that both
  // closure members crossed the fence, while the unrelated Operator must remain in generation one.
  constexpr std::array required_compute_generations{
      std::pair{2, 2U}, std::pair{3, 2U}, std::pair{4, 1U}};
  for (const auto& required : required_compute_generations) {
    EXPECT_NE(std::find(compute_generations.begin(), compute_generations.end(), required),
              compute_generations.end());
  }
  EXPECT_EQ(std::count_if(compute_generations.begin(),
                          compute_generations.end(),
                          [](const auto& observed) { return observed.first == 4; }),
            1);
  const std::size_t target_restart =
      first_phase_index(events, 2, LifecycleTransitionPhase::kRestartForward);
  const std::size_t dependent_restart =
      first_phase_index(events, 3, LifecycleTransitionPhase::kRestartForward);
  const std::size_t target_generation_two = compute_generation_index(2, 2U);
  const std::size_t dependent_generation_two = compute_generation_index(3, 2U);
  ASSERT_LT(target_restart, events.size());
  ASSERT_LT(dependent_restart, events.size());
  ASSERT_LT(target_generation_two, events.size());
  ASSERT_LT(dependent_generation_two, events.size());
  EXPECT_LT(target_restart, target_generation_two);
  EXPECT_LT(dependent_restart, dependent_generation_two);
  EXPECT_EQ(
      event_count(events, 2, LifecycleStage::kStart, LifecycleTransitionPhase::kRestartForward),
      1U);
  EXPECT_EQ(
      event_count(events, 3, LifecycleStage::kStart, LifecycleTransitionPhase::kRestartForward),
      1U);
  EXPECT_EQ(
      event_count(events, 4, LifecycleStage::kStart, LifecycleTransitionPhase::kRestartForward),
      0U);
}

// REQ: RUNTIME-008
TEST(LifecycleControl, UndeclaredCrossTargetRequestFailsWithoutCreatingReceipt) {
  LifecycleControlProbeState::reset();
  // Key setup: allow_cross_request=false removes the allow_restart_request(first, second)
  // declaration so the cross-target request from first's compute is unauthorized.
  const ExecutionPlan plan = make_lifecycle_control_plan({
      .first_action = ProbeAction::kRequestCross,
      .allow_cross_request = false,
  });
  ASSERT_TRUE(plan.ok()) << plan.json();
  const OperatorRef second = plan_target(plan, 1U);

  RunSession session = run_async(plan);
  const ComputeReleaseGuard release_guard;
  ASSERT_TRUE(LifecycleControlProbeState::wait_for_event(ProbeEventKind::kComputeEntered, 1))
      << diagnostic_tokens(session);
  const auto second_run = session.operator_ref(second);
  ASSERT_TRUE(second_run);
  LifecycleControlProbeState::set_cross_target(*second_run);
  ASSERT_TRUE(LifecycleControlProbeState::wait_for_request());
  // Key assertion: request rejected with kLifecycleRestartUnauthorized and no receipt allocated.
  EXPECT_FALSE(LifecycleControlProbeState::accepted());
  EXPECT_EQ(LifecycleControlProbeState::error(), ErrorCode::kLifecycleRestartUnauthorized);
  EXPECT_EQ(LifecycleControlProbeState::receipt().receipt_id, 0U);

  LifecycleControlProbeState::allow_compute_return();
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kCompleted);
}

class ContinuationAdmissionSource final : public Operator<> {
 public:
  Output<std::uint32_t> output;
  void setup(OperatorSpec& spec) override {
    spec.output(output, "out");
    spec.notification_source(source_, "source").capacity(2U).sender_reference_capacity(2U);
    spec.lifecycle().stage(LifecycleStage::kConfigure, &ContinuationAdmissionSource::configure);
  }
  Contract contract() const override {
    Contract result;
    result.trigger(OnNotified{source_}).allow_continuation();
    return result;
  }
  LifecycleStatus configure(LifecycleContext&) noexcept { return LifecycleStatus::kOk; }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }

 private:
  NotificationSource source_;
};

class ContinuationAdmissionSink final : public Operator<> {
 public:
  Input<std::uint32_t> input;
  void setup(OperatorSpec& spec) override { spec.input(input, "in"); }
  Contract contract() const override {
    Contract result;
    result.trigger(OnEach{input}).allow_continuation();
    return result;
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }
};

class OrdinaryAdmissionSink final : public Operator<> {
 public:
  Input<std::uint32_t> input;
  void setup(OperatorSpec& spec) override { spec.input(input, "in"); }
  Contract contract() const override {
    Contract result;
    result.trigger(OnEach{input});
    return result;
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }
};

ExecutionPlan continuation_admission_plan(bool allow_self_restart = false) {
  Graph graph{"continuation-admission"};
  const auto source = graph.op<ContinuationAdmissionSource>("source");
  const auto sink = graph.op<ContinuationAdmissionSink>("sink");
  graph.add_flow(source->output, sink->input, ConnectionOptions{.queue_depth = 1U});
  graph.partition("both").add(source).add(sink);
  graph.lifecycle().allow_external_restart(source);
  if (allow_self_restart)
    graph.lifecycle().allow_self_restart(source);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  CompileOptions options;
  options.lifecycle_transactions = ample_lifecycle_capacity();
  return compile(graph, options);
}

class OrdinaryAdmissionSource final : public Operator<> {
 public:
  Output<std::uint32_t> output;
  void setup(OperatorSpec& spec) override {
    spec.output(output, "out");
    spec.notification_source(source_, "source").capacity(1U);
  }
  Contract contract() const override {
    Contract result;
    result.trigger(OnNotified{source_});
    return result;
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }

 private:
  NotificationSource source_;
};

class ContinuationAdmissionRelay final : public Operator<> {
 public:
  Input<std::uint32_t> input;
  Output<std::uint32_t> output;
  void setup(OperatorSpec& spec) override {
    spec.input(input, "in");
    spec.output(output, "out");
    spec.lifecycle().stage(LifecycleStage::kConfigure, &ContinuationAdmissionRelay::configure);
  }
  Contract contract() const override {
    Contract result;
    result.trigger(OnEach{input}).allow_continuation();
    return result;
  }
  LifecycleStatus configure(LifecycleContext&) noexcept { return LifecycleStatus::kOk; }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }
};

ExecutionPlan mixed_admission_plan() {
  Graph graph{"mixed-admission"};
  const auto upstream = graph.op<OrdinaryAdmissionSource>("upstream");
  const auto relay = graph.op<ContinuationAdmissionRelay>("relay");
  const auto sink = graph.op<OrdinaryAdmissionSink>("sink");
  const auto unrelated = graph.op<ContinuationAdmissionSource>("unrelated");
  const auto unrelated_sink = graph.op<OrdinaryAdmissionSink>("unrelated_sink");
  graph.add_flow(upstream->output, relay->input, ConnectionOptions{.queue_depth = 1U});
  graph.add_flow(relay->output, sink->input, ConnectionOptions{.queue_depth = 1U});
  graph.add_flow(unrelated->output, unrelated_sink->input, ConnectionOptions{.queue_depth = 1U});
  graph.partition("upstream").add(upstream);
  graph.partition("target").add(relay).add(sink);
  graph.partition("unrelated").add(unrelated).add(unrelated_sink);
  graph.lifecycle().allow_external_restart(relay);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  CompileOptions options;
  options.lifecycle_transactions = ample_lifecycle_capacity();
  return compile(graph, options);
}

VertexId admission_vertex(const detail::ExecutionPlanState& plan, std::string_view path) {
  const auto parameter = std::ranges::find_if(
      plan.operator_parameters, [&](const auto& row) { return row.operator_path == path; });
  if (parameter == plan.operator_parameters.end())
    return {};
  const auto factory =
      std::ranges::find_if(plan.executable_factories.operators,
                           [&](const auto& row) { return row.operator_id == parameter->owner.id; });
  return factory == plan.executable_factories.operators.end() ? VertexId{} : factory->vertex;
}

// REQ: RUNTIME-116
// CONDITIONS: The ordinary upstream and downstream participate in an admitted continuation
// restart. A second continuation component has no admitted restart target and stays unrelated.
TEST(LifecycleContinuationAdmission, RelevanceIncludesOrdinaryDrainDomainButNotUnadmittedClosures) {
  const auto plan = mixed_admission_plan();
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto retained = detail::ExecutionPlanAccess::retain(plan);
  detail::LifecycleControlState state{retained, 120U};
  for (const auto path : {"upstream", "relay", "sink", "unrelated", "unrelated_sink"}) {
    SCOPED_TRACE(path);
    const auto owner = admission_vertex(*retained, path);
    ASSERT_NE(owner, VertexId{});
    const std::string_view name = path;
    const bool relevant = name == "upstream" || name == "relay" || name == "sink";
    EXPECT_EQ(state.requires_work_admission(owner), relevant);
    auto lock = state.lock_work_admission();
    ASSERT_TRUE(lock.owns_lock());
    EXPECT_TRUE(state.claim_work_locked(owner));
    // Relevant work retains a single live claim; unrelated work never creates a claim.
    EXPECT_EQ(state.claim_work_locked(owner), !relevant);
  }
  EXPECT_FALSE(state.requires_work_admission(VertexId{}));
  {
    auto lock = state.lock_work_admission();
    EXPECT_FALSE(state.claim_work_locked(VertexId{}));
  }
  for (const auto path : {"upstream", "relay", "sink", "unrelated", "unrelated_sink"})
    state.release_work(admission_vertex(*retained, path));
}

struct ComputeSelfWorkEvidence {
  bool exhaust_restart_error{};
  std::mutex mutex;
  std::condition_variable condition;
  bool requested{};
  bool release{};
  bool callback_returned{};
  std::optional<LifecycleRestartReceipt> receipt;
  Error error{ErrorCode::kSuccess};
  LifecycleTransactionState inside_state{LifecycleTransactionState::kRejected};
  std::atomic_size_t restart_calls{};
  std::atomic_size_t compute_calls{};
  bool restart_before_callback_return{};
};

// A real seeded callback holds its own live work claim while submitting a self restart.
// Configure records whether publication crossed that callback's retirement boundary.
class ComputeSelfWork final : public Operator<> {
 public:
  ComputeSelfWork(std::shared_ptr<ComputeSelfWorkEvidence> evidence, bool drain, bool end_source)
      : evidence_(std::move(evidence)), drain_(drain), end_source_(end_source) {}
  void setup(OperatorSpec& spec) override {
    spec.notification_source(source_, "source").capacity(1U);
    spec.lifecycle().stage(LifecycleStage::kConfigure, &ComputeSelfWork::configure);
  }
  Contract contract() const override {
    Contract result;
    result.trigger(OnNotified{source_}).allow_continuation().seed_on_run_start();
    return result;
  }
  LifecycleStatus configure(LifecycleContext& context) noexcept {
    if (context.transition_phase() == LifecycleTransitionPhase::kRestartForward) {
      const std::lock_guard lock{evidence_->mutex};
      evidence_->restart_before_callback_return = !evidence_->callback_returned;
      evidence_->restart_calls.fetch_add(1U, std::memory_order_release);
    }
    return LifecycleStatus::kOk;
  }
  expected<void, Error> compute(ExecutionContext& context) override {
    evidence_->compute_calls.fetch_add(1U, std::memory_order_relaxed);
    const auto submit = [&] {
      return drain_ ? context.request_restart_with_admission(
                          {.restart = {.from_stage = LifecycleStage::kConfigure},
                           .admission = LifecycleRestartAdmission::kDrainThenRestart,
                           .drain_timeout = 5s})
                    : context.request_restart();
    };
    auto requested = [&] {
      if (evidence_->exhaust_restart_error) {
        test::ScopedAllocationExhaustion exhaustion{0U};
        return submit();
      }
      return submit();
    }();
    std::unique_lock lock{evidence_->mutex};
    if (requested) {
      evidence_->receipt = *requested;
      const auto view = context.inspect_restart(*requested);
      if (!view)
        return make_unexpected(view.error());
      evidence_->inside_state = view->receipt_view.state;
    } else {
      evidence_->error = std::move(requested).error();
    }
    evidence_->requested = true;
    evidence_->condition.notify_all();
    if (!evidence_->condition.wait_for(lock, 5s, [&] { return evidence_->release; }))
      return make_unexpected(Error{ErrorCode::kTimeout});
    auto action =
        end_source_ ? context.request_source_end_of_stream() : context.complete_work_item();
    evidence_->callback_returned = true;
    return action;
  }

 private:
  std::shared_ptr<ComputeSelfWorkEvidence> evidence_;
  bool drain_{};
  bool end_source_{};
  NotificationSource source_;
};

// Key setup: one authorized continuation owner, real notification drain resources, and an
// externally released callback. No synthetic claim or lifecycle execution is injected.
void check_compute_self_work_restart(bool drain, bool end_source, bool exhaust_error = false) {
  auto evidence = std::make_shared<ComputeSelfWorkEvidence>();
  evidence->exhaust_restart_error = exhaust_error;
  Graph graph{"compute-self-work-restart"};
  const auto work = graph.op<ComputeSelfWork>("work", evidence, drain, end_source);
  graph.lifecycle().allow_self_restart(work);
  graph.lifecycle().allow_external_restart(work);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  CompileOptions options;
  options.lifecycle_transactions = ample_lifecycle_capacity();
  const auto plan = compile(graph, options);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  struct Cleanup {
    RunSession& session;
    ComputeSelfWorkEvidence& evidence;
    ~Cleanup() {
      {
        const std::lock_guard lock{evidence.mutex};
        evidence.release = true;
      }
      evidence.condition.notify_all();
      session.request_stop();
      session.wait();
    }
  };
  const Cleanup cleanup{session, *evidence};
  std::optional<LifecycleRestartReceipt> receipt;
  {
    std::unique_lock lock{evidence->mutex};
    ASSERT_TRUE(evidence->condition.wait_for(lock, 2s, [&] { return evidence->requested; }));
    receipt = evidence->receipt;
    EXPECT_FALSE(evidence->callback_returned);
    EXPECT_EQ(evidence->restart_calls.load(std::memory_order_acquire), 0U);
    if (drain) {
      ASSERT_TRUE(receipt.has_value());
      EXPECT_EQ(evidence->inside_state, LifecycleTransactionState::kWaitingForDrain);
      EXPECT_EQ(evidence->error.code, ErrorCode::kSuccess);
    } else {
      EXPECT_FALSE(receipt.has_value());
      EXPECT_EQ(evidence->error.code, ErrorCode::kLifecycleRunState);
      if (!exhaust_error)
        EXPECT_NE(evidence->error.message.find("LIFECYCLE_RESTART_WORK_BUSY"), std::string::npos);
    }
  }
  const auto records = plan.lifecycle_restart_targets();
  const auto record = std::find_if(
      records.begin(), records.end(), [](const auto& row) { return row.external_control_allowed; });
  ASSERT_NE(record, records.end());
  if (!drain && !exhaust_error) {
    const auto retained = detail::ExecutionPlanAccess::retain(plan);
    ASSERT_NE(retained, nullptr);
    const auto parameters =
        std::find_if(retained->operator_parameters.begin(),
                     retained->operator_parameters.end(),
                     [&](const auto& row) { return row.owner.id == record->target.id; });
    ASSERT_NE(parameters, retained->operator_parameters.end());
    ASSERT_FALSE(parameters->operator_path.empty());
    EXPECT_NE(evidence->error.message.find("operator=" + parameters->operator_path),
              std::string::npos);
  }
  const auto target = session.operator_ref(record->target);
  ASSERT_TRUE(target);
  const std::array targets{*target};
  auto control = session.lifecycle_control(
      {.allowed_targets = targets, .allowed_from_stages = kForwardStages});
  ASSERT_TRUE(control);
  if (receipt) {
    const auto held = control->inspect(*receipt);
    ASSERT_TRUE(held);
    EXPECT_EQ(held->state, LifecycleTransactionState::kWaitingForDrain);
  }
  {
    const std::lock_guard lock{evidence->mutex};
    evidence->release = true;
  }
  evidence->condition.notify_all();
  if (receipt) {
    // Key assertion: settle the compute-owned receipt before test cleanup can request Stop.
    // Drain publishes only after retirement; EOS cancels that same cut without restart entry.
    const auto finished = control->await(*receipt, 3s);
    ASSERT_TRUE(finished);
    EXPECT_EQ(
        finished->state,
        end_source ? LifecycleTransactionState::kCanceled : LifecycleTransactionState::kPublished);
  }
  session.request_stop();
  ASSERT_TRUE(session.wait_for(3s));
  session.wait();
  EXPECT_TRUE(session.diagnostics().empty());
  EXPECT_NE(session.termination(), RunTermination::kFailed);
  EXPECT_EQ(evidence->compute_calls.load(std::memory_order_relaxed), 1U);
  EXPECT_EQ(evidence->restart_calls.load(std::memory_order_acquire),
            drain && !end_source ? 1U : 0U);
  EXPECT_FALSE(evidence->restart_before_callback_return);
}

// REQ: RUNTIME-116
TEST(LifecycleContinuationAdmission, ComputeSelfDefaultRejectsItsOwnLiveWork) {
  for (const bool exhaust_error : {false, true}) {
    SCOPED_TRACE(exhaust_error);
    check_compute_self_work_restart(false, false, exhaust_error);
  }
}

// REQ: RUNTIME-116
TEST(LifecycleContinuationAdmission, ComputeSelfDrainRestartsAfterItsCallbackRetires) {
  check_compute_self_work_restart(true, false);
}

// REQ: RUNTIME-116
TEST(LifecycleContinuationAdmission, ComputeSelfDrainThenSourceEndCancelsWithoutRestart) {
  check_compute_self_work_restart(true, true);
}

// REQ: RUNTIME-116
// CONDITIONS: Work admission and default restart share one mutex; downstream persistent work is
// busy, while merely queued data is deliberately outside this control-level busy accounting.
TEST(LifecycleContinuationAdmission, DefaultBusyCoversAffectedDownstreamAndFencePrecedesNewWork) {
  const auto plan = continuation_admission_plan();
  ASSERT_TRUE(plan.ok()) << plan.json();
  constexpr RunGenerationId run = 102U;
  const auto retained = detail::ExecutionPlanAccess::retain(plan);
  auto state = std::make_shared<detail::LifecycleControlState>(retained, run);
  ASSERT_TRUE(state->work_admission_enabled());
  ASSERT_TRUE(state->open_ingress());
  const auto targets_plan = plan.lifecycle_restart_targets();
  const auto admitted =
      std::find_if(targets_plan.begin(), targets_plan.end(), [](const auto& record) {
        return record.external_control_allowed;
      });
  ASSERT_NE(admitted, targets_plan.end());
  auto target = admitted->target;
  target.run_generation = run;
  const auto input =
      std::find_if(retained->ports.begin(), retained->ports.end(), [](const auto& port) {
        return port.direction == PortDirection::kInput;
      });
  ASSERT_NE(input, retained->ports.end());
  const std::array targets{target};
  auto handle = state->make_handle({targets, kForwardStages});
  ASSERT_TRUE(handle) << static_cast<int>(handle.error().code);
  {
    auto admission = state->lock_work_admission();
    ASSERT_TRUE(admission.owns_lock());
    ASSERT_FALSE(state->work_blocked_locked(input->owner));
    ASSERT_TRUE(state->claim_work_locked(input->owner));
  }
  auto busy = handle->request_restart(target, {});  // Existing {} source call stays unambiguous.
  ASSERT_FALSE(busy);
  EXPECT_EQ(busy.error().code, ErrorCode::kLifecycleRunState);
  EXPECT_NE(busy.error().message.find("target_operator=source "), std::string::npos);
  EXPECT_NE(busy.error().message.find("blocking_operator=sink "), std::string::npos);
  EXPECT_NE(busy.error().message.find("blocking_role=affected_member "), std::string::npos);
  EXPECT_FALSE(state->has_pending());
  state->release_work(input->owner);
  const auto accepted = handle->request_restart(target, {});
  ASSERT_TRUE(accepted);
  {
    auto admission = state->lock_work_admission();
    EXPECT_TRUE(state->work_blocked_locked(input->owner));
    EXPECT_FALSE(state->claim_work_locked(input->owner));
  }
  state->finalize_close();
}

// REQ: RUNTIME-116
TEST(LifecycleContinuationAdmission, OrdinaryGraphDoesNotAcquireContinuationAdmissionLock) {
  const auto plan = make_lifecycle_control_plan();
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto state = std::make_shared<detail::LifecycleControlState>(
      detail::ExecutionPlanAccess::retain(plan), 103U);
  EXPECT_FALSE(state->work_admission_enabled());
  EXPECT_FALSE(state->lock_work_admission().owns_lock());
}

// REQ: RUNTIME-116
TEST(LifecycleContinuationAdmission, CommittedSourceEndRejectsBeforeRestartAcceptance) {
  const auto plan = continuation_admission_plan();
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto retained = detail::ExecutionPlanAccess::retain(plan);
  auto state = std::make_shared<detail::LifecycleControlState>(retained, 104U);
  ASSERT_TRUE(state->open_ingress());
  const auto targets_plan = plan.lifecycle_restart_targets();
  const auto admitted =
      std::find_if(targets_plan.begin(), targets_plan.end(), [](const auto& record) {
        return record.external_control_allowed;
      });
  ASSERT_NE(admitted, targets_plan.end());
  auto target = admitted->target;
  target.run_generation = 104U;
  const auto output =
      std::find_if(retained->ports.begin(), retained->ports.end(), [](const auto& port) {
        return port.direction == PortDirection::kOutput;
      });
  ASSERT_NE(output, retained->ports.end());
  state->mark_source_ended(output->owner);
  const std::array targets{target};
  auto handle = state->make_handle({targets, kForwardStages});
  ASSERT_TRUE(handle) << static_cast<int>(handle.error().code);
  auto rejected = handle->request_restart(target);
  ASSERT_FALSE(rejected);
  EXPECT_EQ(rejected.error().code, ErrorCode::kClosed);
  EXPECT_FALSE(state->has_pending());
  state->finalize_close();
}

struct ContinuationDrainProbe {
  std::size_t cuts{};
  std::size_t releases{};
  bool ready{};
  detail::LifecycleDrainBinding binding() {
    return {
        .state = this,
        .cut = [](void* state,
                  std::span<const VertexId>,
                  LifecycleFenceId) noexcept -> expected<void, Error> {
          ++static_cast<ContinuationDrainProbe*>(state)->cuts;
          return {};
        },
        .drained = [](void* state, std::span<const VertexId>, LifecycleFenceId) noexcept
            -> expected<bool, Error> { return static_cast<ContinuationDrainProbe*>(state)->ready; },
        .release =
            [](void* state, std::span<const VertexId>, LifecycleFenceId) noexcept {
              ++static_cast<ContinuationDrainProbe*>(state)->releases;
            },
    };
  }
};

// REQ: RUNTIME-116
// CONDITIONS: An ordinary upstream callback holds the queued cut outside its entered phase.
// The same relevance map must cover both the upstream gate and the later complete drain domain.
TEST(LifecycleContinuationAdmission, MixedDomainRetainsQueuedAndEnteredDrainGates) {
  const auto plan = mixed_admission_plan();
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto retained = detail::ExecutionPlanAccess::retain(plan);
  auto state = std::make_shared<detail::LifecycleControlState>(retained, 121U);
  ContinuationDrainProbe probe;
  state->bind_drain_resources(probe.binding());
  ASSERT_TRUE(state->open_ingress());
  const auto records = plan.lifecycle_restart_targets();
  const auto record =
      std::ranges::find_if(records, [](const auto& row) { return row.external_control_allowed; });
  ASSERT_NE(record, records.end());
  auto target = record->target;
  target.run_generation = 121U;
  const auto closures = plan.lifecycle_restart_closures();
  const auto closure =
      std::ranges::find_if(closures, [&](const auto& row) { return row.target.id == target.id; });
  ASSERT_NE(closure, closures.end());
  ASSERT_EQ(closure->closure.size(), 1U);
  const std::array targets{target};
  auto handle = state->make_handle({targets, kForwardStages});
  ASSERT_TRUE(handle);
  const auto upstream = admission_vertex(*retained, "upstream");
  const auto unrelated = admission_vertex(*retained, "unrelated");
  {
    auto lock = state->lock_work_admission();
    ASSERT_TRUE(state->claim_work_locked(upstream));
    ASSERT_TRUE(state->claim_work_locked(unrelated));
  }
  const auto receipt = handle->request_restart_with_admission(
      target,
      {.restart = {.from_stage = LifecycleStage::kConfigure},
       .admission = LifecycleRestartAdmission::kDrainThenRestart,
       .drain_timeout = 5s});
  ASSERT_TRUE(receipt) << receipt.error().message;
  {
    auto lock = state->lock_work_admission();
    EXPECT_TRUE(state->work_blocked_locked(upstream));
    EXPECT_FALSE(state->work_blocked_locked(admission_vertex(*retained, "sink")));
    EXPECT_FALSE(state->work_blocked_locked(unrelated));
  }
  EXPECT_EQ(probe.cuts, 1U);
  EXPECT_FALSE(state->has_pending());
  probe.ready = true;
  state->progress_drains();
  EXPECT_FALSE(state->has_pending());  // A live ordinary upstream claim still holds the cut.
  state->release_work(upstream);
  state->progress_drains();
  EXPECT_TRUE(state->has_pending());
  EXPECT_EQ(probe.cuts, 1U);
  EXPECT_EQ(probe.releases, 0U);
  {
    auto lock = state->lock_work_admission();
    for (const auto path : {"upstream", "relay", "sink"}) {
      const auto owner = admission_vertex(*retained, path);
      EXPECT_TRUE(state->requires_work_admission(owner));
      EXPECT_TRUE(state->work_blocked_locked(owner));
      EXPECT_FALSE(state->claim_work_locked(owner));
    }
    EXPECT_FALSE(state->work_blocked_locked(unrelated));
    EXPECT_TRUE(state->claim_work_locked(unrelated));
  }
  state->release_work(unrelated);
  state->clear_drain_resources();
  state->finalize_close();
}

// REQ: RUNTIME-116
// CONDITIONS: Fake resource binding isolates bounded receipt/admission semantics; actual channel
// and notification cut/drain integration has separate end-to-end controls.
TEST(LifecycleContinuationAdmission, QueuedContributionsShareDeadlineAndKeepWithdrawalAuthority) {
  const auto plan = continuation_admission_plan();
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto retained = detail::ExecutionPlanAccess::retain(plan);
  auto state = std::make_shared<detail::LifecycleControlState>(retained, 105U);
  ContinuationDrainProbe probe;
  state->bind_drain_resources(probe.binding());
  ASSERT_TRUE(state->open_ingress());
  const auto targets_plan = plan.lifecycle_restart_targets();
  const auto target_record =
      std::find_if(targets_plan.begin(), targets_plan.end(), [](const auto& record) {
        return record.external_control_allowed;
      });
  ASSERT_NE(target_record, targets_plan.end());
  auto target = target_record->target;
  target.run_generation = 105U;
  const std::array targets{target};
  auto first = state->make_handle({targets, kForwardStages});
  auto second = state->make_handle({targets, kForwardStages});
  ASSERT_TRUE(first);
  ASSERT_TRUE(second);
  const LifecycleRestartAdmissionOptions options{
      .restart = {.from_stage = LifecycleStage::kConfigure},
      .admission = LifecycleRestartAdmission::kDrainThenRestart,
      .drain_timeout = 5s,
  };
  const auto one = first->request_restart_with_admission(target, options);
  ASSERT_TRUE(one);
  auto different_reason = options;
  different_reason.restart.reason.stable_id = 83U;
  const auto two = second->request_restart_with_admission(target, different_reason);
  ASSERT_TRUE(two);
  const auto view1 = first->inspect_restart(*one);
  const auto view2 = second->inspect_restart(*two);
  ASSERT_TRUE(view1);
  ASSERT_TRUE(view2);
  EXPECT_EQ(view1->receipt_view.state, LifecycleTransactionState::kWaitingForDrain);
  EXPECT_EQ(view1->receipt_view.transaction_id, view2->receipt_view.transaction_id);
  EXPECT_EQ(view1->effective_deadline, view2->effective_deadline);
  EXPECT_EQ(probe.cuts, 1U);
  EXPECT_FALSE(state->has_pending());
  const auto forbidden = first->withdraw_restart(*two);
  ASSERT_FALSE(forbidden);
  EXPECT_EQ(forbidden.error().code, ErrorCode::kLifecycleRestartUnauthorized);
  auto copy = *first;
  ASSERT_TRUE(copy.withdraw_restart(*one));
  EXPECT_EQ(probe.releases, 0U);
  ASSERT_TRUE(second->withdraw_restart(*two));
  EXPECT_EQ(probe.releases, 1U);
  EXPECT_EQ(first->inspect(*one)->state, LifecycleTransactionState::kWithdrawn);
  EXPECT_EQ(second->inspect(*two)->state, LifecycleTransactionState::kWithdrawn);
  std::array<detail::RuntimeLifecycleReceiptDiagnostic, 8> diagnostics{};
  ASSERT_EQ(state->copy_diagnostic_records(diagnostics), 2U);
  EXPECT_EQ(diagnostics[0].reason.stable_id, 0U);
  EXPECT_EQ(diagnostics[1].reason.stable_id, 83U);
  state->clear_drain_resources();
  state->finalize_close();
}

void check_continuation_survivor_gate(bool external_first, bool withdraw_external) {
  const auto plan = continuation_admission_plan(true);
  ASSERT_TRUE(plan.ok()) << plan.json();
  ContinuationDrainProbe probe;
  auto state = std::make_shared<detail::LifecycleControlState>(
      detail::ExecutionPlanAccess::retain(plan), 107U);
  struct Cleanup {
    std::shared_ptr<detail::LifecycleControlState> control;
    ~Cleanup() {
      control->clear_drain_resources();
      control->finalize_close();
    }
  };
  const Cleanup cleanup{state};
  state->bind_drain_resources(probe.binding());
  ASSERT_TRUE(state->open_ingress());
  const auto records = plan.lifecycle_restart_targets();
  const auto admitted = std::find_if(records.begin(), records.end(), [](const auto& record) {
    return record.external_control_allowed;
  });
  ASSERT_NE(admitted, records.end());
  auto target = admitted->target;
  target.run_generation = 107U;
  const std::array targets{target};
  auto control = state->make_handle({targets, kForwardStages});
  ASSERT_TRUE(control);
  const LifecycleRestartAdmissionOptions options{
      .restart = {.from_stage = LifecycleStage::kConfigure},
      .admission = LifecycleRestartAdmission::kDrainThenRestart,
      .drain_timeout = 5s,
  };
  const auto admit = [&](bool external) -> expected<LifecycleRestartReceipt, Error> {
    return external ? control->request_restart_with_admission(target, options)
                    : state->submit_admission(detail::LifecycleRuntimeRequestOrigin::kComputeSelf,
                                              target,
                                              target,
                                              options,
                                              nullptr);
  };
  const auto first = admit(external_first);
  ASSERT_TRUE(first);
  const auto second = admit(!external_first);
  ASSERT_TRUE(second);
  const auto first_view = control->inspect_restart(*first);
  const auto second_view = control->inspect_restart(*second);
  ASSERT_TRUE(first_view);
  ASSERT_TRUE(second_view);
  ASSERT_TRUE(first_view->effective_deadline.has_value());
  EXPECT_EQ(first_view->effective_deadline, second_view->effective_deadline);
  EXPECT_EQ(first_view->receipt_view.transaction_id, second_view->receipt_view.transaction_id);
  EXPECT_EQ(first_view->receipt_view.fence_id, second_view->receipt_view.fence_id);
  EXPECT_EQ(probe.cuts, 1U);
  const auto withdrawn = external_first == withdraw_external ? *first : *second;
  const auto survivor = external_first == withdraw_external ? *second : *first;
  ASSERT_TRUE(withdraw_external ? control->withdraw_restart(withdrawn)
                                : state->withdraw_compute(withdrawn, target));
  const auto waiting = control->inspect_restart(survivor);
  ASSERT_TRUE(waiting);
  EXPECT_EQ(waiting->receipt_view.state, LifecycleTransactionState::kWaitingForDrain);
  EXPECT_EQ(waiting->effective_deadline, first_view->effective_deadline);
  EXPECT_EQ(waiting->receipt_view.fence_id, first_view->receipt_view.fence_id);
  EXPECT_EQ(probe.releases, 0U);
  EXPECT_FALSE(state->has_pending());
  probe.ready = true;
  state->progress_drains();
  ASSERT_TRUE(state->has_pending());
  struct ExecutionProbe {
    std::size_t calls{};
    LifecycleTransactionId transaction{};
    OperatorRef target{};
  } executed;
  const std::atomic_bool stopped{false};
  ASSERT_TRUE(state->process_pending(
      [](void* opaque, const detail::LifecycleRestartExecutionRequest& request) noexcept {
        auto& result = *static_cast<ExecutionProbe*>(opaque);
        ++result.calls;
        result.transaction = request.transaction;
        result.target = request.target;
        return detail::LifecycleRestartExecutionOutcome{
            .disposition = detail::LifecycleRestartExecutionDisposition::kPublished};
      },
      &executed,
      stopped));
  EXPECT_EQ(executed.calls, 1U);
  EXPECT_EQ(executed.transaction, first_view->receipt_view.transaction_id);
  EXPECT_EQ(executed.target.id, target.id);
  EXPECT_EQ(executed.target.run_generation, target.run_generation);
  const auto completed = control->inspect_restart(survivor);
  const auto tombstone = control->inspect_restart(withdrawn);
  ASSERT_TRUE(completed);
  ASSERT_TRUE(tombstone);
  EXPECT_EQ(completed->receipt_view.state, LifecycleTransactionState::kPublished);
  EXPECT_EQ(tombstone->receipt_view.state, LifecycleTransactionState::kWithdrawn);
  EXPECT_EQ(completed->effective_deadline, first_view->effective_deadline);
  EXPECT_EQ(tombstone->effective_deadline, first_view->effective_deadline);
  EXPECT_EQ(completed->receipt_view.fence_id, first_view->receipt_view.fence_id);
  EXPECT_EQ(probe.cuts, 1U);
  EXPECT_EQ(probe.releases, 1U);
  EXPECT_FALSE(state->has_pending());
  state->clear_drain_resources();
  EXPECT_EQ(probe.releases, 1U);  // A published drain has already released its cut.
}

// REQ: RUNTIME-116
// CONDITIONS: Fake drain resources; real control admission, kernel gates and executor publication.
TEST(LifecycleContinuationSurvivorGate, ExternalFirstWithdrawExternal) {
  check_continuation_survivor_gate(true, true);
}

// REQ: RUNTIME-116
TEST(LifecycleContinuationSurvivorGate, ExternalFirstWithdrawCompute) {
  check_continuation_survivor_gate(true, false);
}

// REQ: RUNTIME-116
TEST(LifecycleContinuationSurvivorGate, ComputeFirstWithdrawExternal) {
  check_continuation_survivor_gate(false, true);
}

// REQ: RUNTIME-116
TEST(LifecycleContinuationSurvivorGate, ComputeFirstWithdrawCompute) {
  check_continuation_survivor_gate(false, false);
}

// REQ: RUNTIME-116
TEST(LifecycleContinuationAdmission, InvalidDrainTimeoutCreatesNoCutOrReceipt) {
  const auto plan = continuation_admission_plan();
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto state = std::make_shared<detail::LifecycleControlState>(
      detail::ExecutionPlanAccess::retain(plan), 106U);
  ContinuationDrainProbe probe;
  state->bind_drain_resources(probe.binding());
  ASSERT_TRUE(state->open_ingress());
  const auto records = plan.lifecycle_restart_targets();
  const auto target_record = std::find_if(records.begin(), records.end(), [](const auto& record) {
    return record.external_control_allowed;
  });
  ASSERT_NE(target_record, records.end());
  auto target = target_record->target;
  target.run_generation = 106U;
  const std::array targets{target};
  auto handle = state->make_handle({targets, kForwardStages});
  ASSERT_TRUE(handle);
  for (const auto timeout : {0ns, -1ns, std::chrono::nanoseconds::max()}) {
    const auto rejected = handle->request_restart_with_admission(
        target,
        {.admission = LifecycleRestartAdmission::kDrainThenRestart, .drain_timeout = timeout});
    EXPECT_FALSE(rejected);
  }
  EXPECT_EQ(probe.cuts, 0U);
  EXPECT_FALSE(state->has_pending());
  state->clear_drain_resources();
  state->finalize_close();
}

// REQ: RUNTIME-116
TEST(LifecycleContinuationAdmission, WithdrawalDistinguishesOrdinaryUnknownAndForeignReceipts) {
  const auto plan = continuation_admission_plan();
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto state = std::make_shared<detail::LifecycleControlState>(
      detail::ExecutionPlanAccess::retain(plan), 107U);
  ASSERT_TRUE(state->open_ingress());
  const auto records = plan.lifecycle_restart_targets();
  const auto record =
      std::ranges::find_if(records, [](const auto& item) { return item.external_control_allowed; });
  ASSERT_NE(record, records.end());
  auto target = record->target;
  target.run_generation = 107U;
  const std::array targets{target};
  auto handle = state->make_handle({targets, kForwardStages});
  ASSERT_TRUE(handle);
  const auto ordinary = handle->request_restart(target);
  ASSERT_TRUE(ordinary);
  const auto rejected = handle->withdraw_restart(*ordinary);
  ASSERT_FALSE(rejected);
  EXPECT_EQ(rejected.error().code, ErrorCode::kInvalidArgument);
  EXPECT_NE(rejected.error().message.find("cause=ordinary_restart_receipt "), std::string::npos);
  // Permit the formatter's owning message, then exhaust allocation. Propagation through the
  // noexcept control/handle chain must move it rather than allocate another Error copy.
  expected<void, Error> constrained;
  {
    const test::ScopedAllocationExhaustion exhaustion{1U};
    constrained = handle->withdraw_restart(*ordinary);
  }
  ASSERT_FALSE(constrained);
  EXPECT_EQ(constrained.error().code, ErrorCode::kInvalidArgument);
  EXPECT_NE(constrained.error().message.find("cause=ordinary_restart_receipt "), std::string::npos);
  auto unknown = *ordinary;
  unknown.receipt_id = std::numeric_limits<decltype(unknown.receipt_id)>::max();
  const auto absent = handle->withdraw_restart(unknown);
  ASSERT_FALSE(absent);
  EXPECT_EQ(absent.error().code, ErrorCode::kNotFound);
  EXPECT_NE(absent.error().message.find("cause=unknown_receipt "), std::string::npos);
  // A receipt ID alone is insufficient: all existing identity fields still have to match.
  for (unsigned field = 0U; field < 3U; ++field) {
    auto tampered = *ordinary;
    if (field == 0U)
      ++tampered.acceptance_sequence;
    else if (field == 1U)
      ++tampered.target.id;
    else
      tampered.requested_stage = LifecycleStage::kStart;
    const auto refused = handle->withdraw_restart(tampered);
    ASSERT_FALSE(refused);
    EXPECT_EQ(refused.error().code, ErrorCode::kNotFound);
  }
  const auto inspected = handle->inspect(unknown);
  ASSERT_FALSE(inspected);
  EXPECT_EQ(inspected.error().code, ErrorCode::kCrossSessionOperatorRef);
  auto foreign = *ordinary;
  ++foreign.target.run_generation;
  const auto outside = handle->withdraw_restart(foreign);
  ASSERT_FALSE(outside);
  EXPECT_EQ(outside.error().code, ErrorCode::kCrossSessionOperatorRef);
  state->finalize_close();
}

// REQ: RUNTIME-116
TEST(LifecycleContinuationAdmission, OrdinaryBlockerIdentityOutlivesPlanAndBoundsUtf8) {
  std::shared_ptr<detail::LifecycleControlState> state;
  std::optional<LifecycleControlHandle> handle;
  OperatorRef target;
  VertexId blocker;
  {
    Graph graph{"ordinary-admission-blocker"};
    const auto source = graph.op<ContinuationAdmissionSource>("producer");
    const auto sink = graph.op<OrdinaryAdmissionSink>("ordinary");
    graph.add_flow(source->output, sink->input, ConnectionOptions{.queue_depth = 1U});
    graph.partition("both").add(source).add(sink);
    graph.lifecycle().allow_external_restart(source);
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    CompileOptions options;
    options.lifecycle_transactions = ample_lifecycle_capacity();
    const auto plan = compile(graph, options);
    ASSERT_TRUE(plan.ok()) << plan.json();
    auto retained =
        std::make_shared<detail::ExecutionPlanState>(*detail::ExecutionPlanAccess::retain(plan));
    const auto input = std::ranges::find_if(
        retained->ports, [](const auto& port) { return port.direction == PortDirection::kInput; });
    ASSERT_NE(input, retained->ports.end());
    blocker = input->owner;
    const auto factory =
        std::ranges::find_if(retained->executable_factories.operators,
                             [&](const auto& item) { return item.vertex == blocker; });
    ASSERT_NE(factory, retained->executable_factories.operators.end());
    ASSERT_TRUE(std::ranges::none_of(retained->operator_continuations, [&](const auto& item) {
      return item.owner.id == factory->operator_id;
    }));
    const auto catalog = std::ranges::find_if(
        retained->lifecycle_restart_targets,
        [&](const auto& item) { return item.target.id == factory->operator_id; });
    ASSERT_NE(catalog, retained->lifecycle_restart_targets.end());
    ASSERT_EQ(catalog->disposition, LifecycleRestartTargetDisposition::kNotRequested);
    ASSERT_FALSE(catalog->external_control_allowed);
    ASSERT_FALSE(catalog->self_allowed);
    for (auto& parameter : retained->operator_parameters)
      if (parameter.owner.id == factory->operator_id)
        parameter.operator_path = std::string(127U, 'b') + "\xc3\xa9-tail";
    const auto record =
        std::ranges::find_if(retained->lifecycle_restart_targets,
                             [](const auto& item) { return item.external_control_allowed; });
    ASSERT_NE(record, retained->lifecycle_restart_targets.end());
    target = record->target;
    target.run_generation = 109U;
    state = std::make_shared<detail::LifecycleControlState>(retained, 109U);
    ASSERT_TRUE(state->open_ingress());
    const std::array targets{target};
    auto created = state->make_handle({targets, kForwardStages});
    ASSERT_TRUE(created);
    handle.emplace(std::move(*created));
    auto lock = state->lock_work_admission();
    ASSERT_TRUE(lock.owns_lock());
    ASSERT_TRUE(state->claim_work_locked(blocker));
  }
  // Graph, ExecutionPlan and its copied backing have all been destroyed.
  const auto rejected = handle->request_restart(target);
  ASSERT_FALSE(rejected);
  EXPECT_EQ(rejected.error().code, ErrorCode::kLifecycleRunState);
  EXPECT_NE(rejected.error().message.find("target_operator=producer "), std::string::npos);
  EXPECT_NE(rejected.error().message.find("blocking_operator=" + std::string(127U, 'b') + " "),
            std::string::npos);
  EXPECT_NE(rejected.error().message.find("blocking_operator_path_truncated=true "),
            std::string::npos);
  EXPECT_EQ(rejected.error().message.find('\xc3'), std::string::npos);
  expected<LifecycleRestartReceipt, Error> exhausted = make_unexpected(Error{ErrorCode::kFailure});
  {
    const test::ScopedAllocationExhaustion exhaustion{0U};
    exhausted = handle->request_restart(target);
  }
  ASSERT_FALSE(exhausted);
  EXPECT_EQ(exhausted.error().code, ErrorCode::kLifecycleRunState);
  EXPECT_TRUE(exhausted.error().message.empty());
  state->release_work(blocker);
  state->finalize_close();
}

// REQ: RUNTIME-116
TEST(LifecycleContinuationAdmission, AcceptedOverlapIdentifiesConflictingRestartTarget) {
  const auto plan = continuation_admission_plan();
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto state = std::make_shared<detail::LifecycleControlState>(
      detail::ExecutionPlanAccess::retain(plan), 110U);
  ContinuationDrainProbe probe;
  state->bind_drain_resources(probe.binding());
  ASSERT_TRUE(state->open_ingress());
  const auto records = plan.lifecycle_restart_targets();
  const auto record =
      std::ranges::find_if(records, [](const auto& item) { return item.external_control_allowed; });
  ASSERT_NE(record, records.end());
  auto target = record->target;
  target.run_generation = 110U;
  const std::array targets{target};
  auto handle = state->make_handle({targets, kForwardStages});
  ASSERT_TRUE(handle);
  ASSERT_TRUE(handle->request_restart(target));
  const auto rejected = handle->request_restart_with_admission(
      target, {.admission = LifecycleRestartAdmission::kDrainThenRestart, .drain_timeout = 1s});
  ASSERT_FALSE(rejected);
  EXPECT_EQ(rejected.error().code, ErrorCode::kLifecycleRunState);
  EXPECT_NE(rejected.error().message.find("LIFECYCLE_RESTART_ACCEPTED_OVERLAP"), std::string::npos);
  EXPECT_NE(rejected.error().message.find("blocking_role=conflicting_restart_target "),
            std::string::npos);
  EXPECT_NE(rejected.error().message.find("blocking_operator=source "), std::string::npos);
  EXPECT_EQ(probe.cuts, 0U);
  state->clear_drain_resources();
  state->finalize_close();
}

// REQ: RUNTIME-116
TEST(LifecycleContinuationAdmission, DrainRejectionNamesMissingResourceBinding) {
  const auto plan = continuation_admission_plan();
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto state = std::make_shared<detail::LifecycleControlState>(
      detail::ExecutionPlanAccess::retain(plan), 108U);
  ASSERT_TRUE(state->open_ingress());
  const auto records = plan.lifecycle_restart_targets();
  const auto record =
      std::ranges::find_if(records, [](const auto& item) { return item.external_control_allowed; });
  ASSERT_NE(record, records.end());
  auto target = record->target;
  target.run_generation = 108U;
  const std::array targets{target};
  auto handle = state->make_handle({targets, kForwardStages});
  ASSERT_TRUE(handle);
  const auto rejected = handle->request_restart_with_admission(
      target, {.admission = LifecycleRestartAdmission::kDrainThenRestart, .drain_timeout = 1s});
  ASSERT_FALSE(rejected);
  EXPECT_EQ(rejected.error().code, ErrorCode::kNotSupported);
  EXPECT_NE(rejected.error().message.find("cause=drain_resource_binding_unavailable "),
            std::string::npos);
  EXPECT_FALSE(state->has_pending());
  state->finalize_close();
}

// REQ: RUNTIME-116
TEST(LifecycleContinuationAdmission, DrainRejectionNamesConcreteChannelCause) {
  for (const bool connected : {false, true}) {
    SCOPED_TRACE(connected);
    Graph graph{"unsupported-drain-route"};
    const auto source = graph.op<ContinuationAdmissionSource>("source");
    if (connected) {
      const auto sink = graph.op<OrdinaryAdmissionSink>("sink");
      graph.add_flow(
          source->output,
          sink->input,
          ConnectionOptions{.queue_policy = QueuePolicy::kDropOldest, .queue_depth = 1U});
      graph.partition("both").add(source).add(sink);
    } else {
      graph.partition("source").add(source);
    }
    graph.lifecycle().allow_external_restart(source);
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    CompileOptions options;
    options.lifecycle_transactions = ample_lifecycle_capacity();
    const auto plan = compile(graph, options);
    ASSERT_TRUE(plan.ok()) << plan.json();
    auto state = std::make_shared<detail::LifecycleControlState>(
        detail::ExecutionPlanAccess::retain(plan), 111U);
    ContinuationDrainProbe probe;
    state->bind_drain_resources(probe.binding());
    ASSERT_TRUE(state->open_ingress());
    const auto records = plan.lifecycle_restart_targets();
    const auto record = std::ranges::find_if(
        records, [](const auto& item) { return item.external_control_allowed; });
    ASSERT_NE(record, records.end());
    auto target = record->target;
    target.run_generation = 111U;
    const std::array targets{target};
    auto handle = state->make_handle({targets, kForwardStages});
    ASSERT_TRUE(handle);
    const auto rejected = handle->request_restart_with_admission(
        target, {.admission = LifecycleRestartAdmission::kDrainThenRestart, .drain_timeout = 1s});
    ASSERT_FALSE(rejected);
    EXPECT_EQ(rejected.error().code, ErrorCode::kNotSupported);
    EXPECT_NE(rejected.error().message.find(connected ? "cause=channel_queue_not_blocking "
                                                      : "cause=output_recipient_count_not_one "),
              std::string::npos);
    EXPECT_FALSE(state->has_pending());
    EXPECT_EQ(probe.cuts, 0U);
    state->clear_drain_resources();
    state->finalize_close();
  }
}

// REQ: RUNTIME-116
TEST(LifecycleContinuationAdmission, EnteredDrainPreservesWithdrawalAuthorityPrecedence) {
  const auto plan = continuation_admission_plan();
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto state = std::make_shared<detail::LifecycleControlState>(
      detail::ExecutionPlanAccess::retain(plan), 112U);
  ContinuationDrainProbe probe;
  state->bind_drain_resources(probe.binding());
  ASSERT_TRUE(state->open_ingress());
  const auto records = plan.lifecycle_restart_targets();
  const auto record =
      std::ranges::find_if(records, [](const auto& item) { return item.external_control_allowed; });
  ASSERT_NE(record, records.end());
  auto target = record->target;
  target.run_generation = 112U;
  const std::array targets{target};
  auto owner = state->make_handle({targets, kForwardStages});
  auto observer = state->make_handle({targets, kForwardStages});
  ASSERT_TRUE(owner);
  ASSERT_TRUE(observer);
  const auto receipt = owner->request_restart_with_admission(
      target, {.admission = LifecycleRestartAdmission::kDrainThenRestart, .drain_timeout = 1s});
  ASSERT_TRUE(receipt);
  probe.ready = true;
  state->progress_drains();
  ASSERT_TRUE(state->has_pending());
  const auto unauthorized = observer->withdraw_restart(*receipt);
  ASSERT_FALSE(unauthorized);
  EXPECT_EQ(unauthorized.error().code, ErrorCode::kLifecycleRestartUnauthorized);
  const auto entered = owner->withdraw_restart(*receipt);
  ASSERT_FALSE(entered);
  EXPECT_EQ(entered.error().code, ErrorCode::kLifecycleRunState);
  EXPECT_EQ(probe.releases, 0U);
  state->request_stop_ingress();
  state->clear_drain_resources();
  EXPECT_EQ(probe.cuts, 1U);
  EXPECT_EQ(probe.releases, 1U);
  state->finalize_close();
  const auto canceled = owner->inspect_restart(*receipt);
  ASSERT_TRUE(canceled);
  EXPECT_EQ(canceled->receipt_view.state, LifecycleTransactionState::kCanceled);
  state->clear_drain_resources();
  state->progress_drains();
  static_cast<void>(state->has_pending());
  EXPECT_EQ(probe.cuts, 1U);
  EXPECT_EQ(probe.releases, 1U);  // Teardown is idempotent and no callback survives the binding.
}

}  // namespace
}  // namespace holoscan
