/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/diagnostic.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/essential/callback_readiness.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include "../common/allocation_counter.hpp"
#include "runtime/runtime_test_access.hpp"

namespace holoscan {
namespace {
using namespace std::chrono_literals;
using essential::CallbackEmitter;
using essential::CallbackNotificationBinding;
using essential::CallbackRegistration;

static_assert(!std::is_copy_constructible_v<CallbackRegistration>);
static_assert(std::is_nothrow_move_constructible_v<CallbackRegistration>);
static_assert(std::is_nothrow_destructible_v<CallbackRegistration>);

struct CopyOnlyInstaller {
  CopyOnlyInstaller() = default;
  CopyOnlyInstaller(const CopyOnlyInstaller&) = default;
  CopyOnlyInstaller(CopyOnlyInstaller&&) = delete;
  CallbackRegistration operator()(const CallbackEmitter&) { return {}; }
};
static_assert(std::is_copy_constructible_v<CopyOnlyInstaller>);
static_assert(!std::is_move_constructible_v<CopyOnlyInstaller>);

// Instantiates bind, including std::function construction; a requires-expression alone would not.
[[maybe_unused]] void check_installer_source_forms(CallbackNotificationBinding& binding,
                                                   LifecycleContext& context) {
  const CopyOnlyInstaller copy_only;
  static_cast<void>(binding.bind(context, copy_only));
  auto mutable_installer = [calls = 0](const CallbackEmitter&) mutable {
    ++calls;
    return CallbackRegistration{};
  };
  static_cast<void>(binding.bind(context, mutable_installer));
}

enum class CallbackCase { kStartupPosts, kWarmThenIdle, kStartupFailure, kRestart };
enum class InstallerException { kNone, kAllocation, kStandard, kNonStandard };

struct CallbackProbe {
  CallbackCase mode{CallbackCase::kStartupPosts};
  std::mutex mutex;
  std::condition_variable cv;
  std::optional<CallbackEmitter> emitter;
  std::array<ErrorCode, 3> posted{};
  std::string first_failure_message{"first fatal"};
  ErrorCode first_failure{ErrorCode::kFailure};
  ErrorCode second_failure{ErrorCode::kFailure};
  std::thread::id producer_thread;
  std::thread::id compute_thread;
  unsigned computes{};
  std::atomic<unsigned> installs{};
  std::atomic<unsigned> disconnects{};
  std::atomic<unsigned> drains{};
  std::atomic<unsigned> stops_after_drain{};
  std::atomic<unsigned> arms{};
  std::atomic<unsigned> restart_arms{};
  std::atomic<unsigned> restart_starts{};
  LifecycleStage restart_stage{LifecycleStage::kStart};
  std::uint32_t sender_capacity{4U};
  bool reject_restart_start{};
  unsigned fatal_install{};
  bool fail_during_restart_request{};
  bool release_failed_emitter{};
  bool acquire_legacy_on_restart{};
  bool acquire_legacy_on_startup{};
  bool installer_returns_error{};
  InstallerException installer_exception{InstallerException::kNone};
  bool fail_installer_diagnostic_allocation{};
  std::optional<NotificationSender> legacy_sender;
  ErrorCode legacy_admission{ErrorCode::kFailure};
  ErrorCode restored_failure{ErrorCode::kNotReady};
  std::atomic<unsigned> restored_starts{};
  ErrorCode old_post{ErrorCode::kSuccess};
  ErrorCode old_fail{ErrorCode::kSuccess};
  bool hold_drain{};
  bool drain_entered{};
  bool release_drain{};

  bool wait_for_compute(unsigned count) {
    std::unique_lock lock{mutex};
    return cv.wait_for(lock, 5s, [&] { return computes >= count; });
  }
};

// This native backend's producer is joined before installation returns. Later tests exercise
// a callback already entered at the disconnect/drain boundary.
struct NativeSubscription {
  std::shared_ptr<CallbackProbe> probe;
  void disconnect() noexcept { ++probe->disconnects; }
  void drain() noexcept {
    if (probe->hold_drain) {
      std::unique_lock lock{probe->mutex};
      probe->drain_entered = true;
      probe->cv.notify_all();
      probe->cv.wait(lock, [&] { return probe->release_drain; });
    }
    ++probe->drains;
  }
};

ErrorCode outcome(const expected<void, Error>& result) {
  return result ? ErrorCode::kSuccess : result.error().code;
}

CallbackEmitter retained_emitter(const std::optional<CallbackEmitter>& value) {
  if (!value.has_value())
    throw RuntimeError{Error{ErrorCode::kNotReady, "test callback emitter was not installed"}};
  return *value;
}

class CallbackConsumer final : public Operator<> {
 public:
  explicit CallbackConsumer(std::shared_ptr<CallbackProbe> probe) : probe_(std::move(probe)) {}
  void setup(OperatorSpec& spec) override {
    spec.notification_source(ready_, "ready")
        .capacity(2)
        .sender_reference_capacity(probe_->sender_capacity);
    binding_.declare(spec, ready_);
    spec.lifecycle().stage(LifecycleStage::kArm, &CallbackConsumer::arm);
    spec.lifecycle().stage(LifecycleStage::kStart, &CallbackConsumer::begin);
  }
  Contract contract() const override { return Contract{}.trigger(OnNotified{ready_}); }
  expected<void, Error> compute(ExecutionContext& context) override {
    unsigned count{};
    {
      const std::lock_guard lock{probe_->mutex};
      probe_->compute_thread = std::this_thread::get_id();
      count = ++probe_->computes;
      probe_->cv.notify_all();
    }
    if (probe_->mode == CallbackCase::kStartupPosts && count == 2U) {
      context.request_completion();
    }
    if (probe_->mode == CallbackCase::kRestart) {
      if (count == 1U) {
        auto restart =
            context.request_restart(LifecycleRestartOptions{.from_stage = probe_->restart_stage});
        if (!restart)
          return make_unexpected(std::move(restart.error()));
        if (probe_->fail_during_restart_request) {
          probe_->first_failure =
              outcome(retained_emitter(probe_->emitter)
                          .fail(Error{ErrorCode::kTimeout, probe_->first_failure_message}));
          if (probe_->release_failed_emitter)
            probe_->emitter.reset();
        }
      } else {
        context.request_completion();
      }
    }
    return {};
  }
  void stop() override {
    if (probe_->disconnects.load() == probe_->installs.load() &&
        probe_->drains.load() == probe_->installs.load()) {
      ++probe_->stops_after_drain;
    }
  }

 private:
  LifecycleStatus begin(LifecycleContext& context) noexcept {
    if (context.transition_phase() == LifecycleTransitionPhase::kRestartForward)
      ++probe_->restart_starts;
    if (probe_->reject_restart_start &&
        context.transition_phase() == LifecycleTransitionPhase::kRestartForward)
      return LifecycleStatus::kFatalFailure;
    if (context.transition_phase() == LifecycleTransitionPhase::kRestoreOld) {
      ++probe_->restored_starts;
      if (probe_->installs != 1U)
        return LifecycleStatus::kFatalFailure;
    }
    return LifecycleStatus::kOk;
  }
  LifecycleStatus arm(LifecycleContext& context) noexcept {
    const auto direct = context.binding_origin(ready_);
    const auto referenced = context.binding_origin(NotificationSourceRef{ready_});
    if (!direct || !referenced || *direct != BindingOrigin::kOperator || *direct != *referenced)
      return LifecycleStatus::kFatalFailure;
    ++probe_->arms;
    if (context.transition_phase() == LifecycleTransitionPhase::kRestartForward)
      ++probe_->restart_arms;
    if ((probe_->acquire_legacy_on_restart &&
         context.transition_phase() == LifecycleTransitionPhase::kRestartForward) ||
        (probe_->acquire_legacy_on_startup &&
         context.transition_phase() == LifecycleTransitionPhase::kStartupForward)) {
      auto sender = context.notification_sender(ready_);
      probe_->legacy_admission = sender ? ErrorCode::kSuccess : sender.error().code;
      if (sender)
        probe_->legacy_sender = std::move(*sender);
    }
    return binding_.bind(
        context,
        [probe = probe_](CallbackEmitter emitter) -> expected<CallbackRegistration, Error> {
          ++probe->installs;
          if (probe->fail_installer_diagnostic_allocation)
            test::fail_allocation_on_current_thread(0);
          switch (probe->installer_exception) {
            case InstallerException::kAllocation:
              throw std::bad_alloc{};
            case InstallerException::kStandard:
              throw std::exception{};
            case InstallerException::kNonStandard:
              throw 1;
            case InstallerException::kNone:
              break;
          }
          {
            const std::lock_guard lock{probe->mutex};
            if (probe->emitter) {
              probe->old_post = outcome(retained_emitter(probe->emitter).post());
              probe->old_fail =
                  outcome(retained_emitter(probe->emitter)
                              .fail(Error{ErrorCode::kProtocolError, "old generation failure"}));
            }
            probe->emitter = emitter;
          }
          std::thread producer{[&] {
            probe->producer_thread = std::this_thread::get_id();
            if (probe->fail_during_restart_request && probe->installs > 1U) {
              probe->restored_failure =
                  outcome(emitter.fail(Error{ErrorCode::kProtocolError, "restored replacement"}));
              probe->posted[0] = outcome(emitter.post());
            } else if (probe->mode == CallbackCase::kStartupFailure ||
                       probe->installs == probe->fatal_install) {
              probe->first_failure =
                  outcome(emitter.fail(Error{ErrorCode::kTimeout, probe->first_failure_message}));
              probe->second_failure =
                  outcome(emitter.fail(Error{ErrorCode::kProtocolError, "later"}));
              probe->posted[0] = outcome(emitter.post());
            } else {
              const unsigned count = probe->mode == CallbackCase::kStartupPosts ? 3U : 1U;
              for (unsigned index = 0; index < count; ++index) {
                probe->posted[index] = outcome(emitter.post());
              }
            }
          }};
          producer.join();
          if (probe->installer_returns_error)
            return make_unexpected(Error{ErrorCode::kProtocolError, "competing installer return"});
          return CallbackRegistration::own(std::make_shared<NativeSubscription>(probe));
        });
  }
  std::shared_ptr<CallbackProbe> probe_;
  NotificationSource ready_;
  CallbackNotificationBinding binding_;
};

ExecutionPlan callback_plan(const std::shared_ptr<CallbackProbe>& probe) {
  // Topology: one notification consumer, no graph edges; its joined vendor-thread installer
  // supplies ingress, and compute may request a lifecycle restart of that same consumer.
  Graph graph{"callback-source"};
  const auto consumer = graph.op<CallbackConsumer>("consumer", probe);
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
  return compile(graph, options);
}

void expect_installer_exception(InstallerException exception, bool fail_diagnostic_allocation,
                                ErrorCode expected_code, std::string_view expected_message) {
  // Key setup: fail installation before a registration exists, optionally exhausting diagnostics.
  // Key assertion: startup fails without compute or teardown of an uncreated registration;
  // the located error code survives even when its message cannot be allocated.
  const auto probe = std::make_shared<CallbackProbe>();
  probe->installer_exception = exception;
  probe->fail_installer_diagnostic_allocation = fail_diagnostic_allocation;
  const auto plan = callback_plan(probe);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  const bool joined = session.wait_for(5s);
  session.request_stop();
  session.wait();
  ASSERT_TRUE(joined);
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  EXPECT_EQ(probe->installs, 1U);
  EXPECT_EQ(probe->computes, 0U);
  EXPECT_EQ(probe->disconnects, 0U);
  EXPECT_EQ(probe->drains, 0U);
  ASSERT_EQ(session.diagnostics().size(), 1U)
      << format_diagnostics(session.diagnostics(), plan.graph());
  const auto& diagnostic = session.diagnostics().front();
  if (!diagnostic.detail) {
    FAIL() << "Missing installer exception detail";
    return;
  }
  EXPECT_EQ(diagnostic.token, "RUNTIME_READINESS_BINDING_UNAVAILABLE");
  EXPECT_EQ(diagnostic.service, "ready");
  EXPECT_EQ(diagnostic.detail->operator_path, "consumer");
  EXPECT_EQ(diagnostic.detail->error.code, expected_code);
  EXPECT_EQ(diagnostic.detail->error.message, expected_message);
  EXPECT_EQ(diagnostic.detail->phase, LifecycleTransitionPhase::kStartupForward);
}

// REQ: OPERATOR-081
TEST(CallbackReadiness, InstallerStandardExceptionRetainsFailureDiagnostic) {
  expect_installer_exception(
      InstallerException::kStandard, false, ErrorCode::kFailure, "CALLBACK_INSTALLER_EXCEPTION");
}

// REQ: OPERATOR-081
TEST(CallbackReadiness, InstallerNonStandardExceptionRetainsFailureDiagnostic) {
  expect_installer_exception(
      InstallerException::kNonStandard, false, ErrorCode::kFailure, "CALLBACK_INSTALLER_EXCEPTION");
}

// REQ: OPERATOR-081
TEST(CallbackReadiness, InstallerStandardExceptionRetainsCodeWhenDiagnosticAllocationFails) {
  expect_installer_exception(InstallerException::kStandard, true, ErrorCode::kFailure, "");
}

// REQ: OPERATOR-081
TEST(CallbackReadiness, InstallerNonStandardExceptionRetainsCodeWhenDiagnosticAllocationFails) {
  expect_installer_exception(InstallerException::kNonStandard, true, ErrorCode::kFailure, "");
}

// REQ: OPERATOR-081
TEST(CallbackReadiness, InstallerAllocationFailureRetainsResourceExhausted) {
  expect_installer_exception(
      InstallerException::kAllocation, false, ErrorCode::kResourceExhausted, "");
}

// REQ: OPERATOR-081
TEST(CallbackReadiness, InstallationPostsRetainExactCreditsAndComputeOffProducerThread) {
  // Key setup: one consumer owns a capacity-two notification source. Its installer joins a
  // simulated vendor producer after three posts, before Runtime publishes compute ingress.
  const auto probe = std::make_shared<CallbackProbe>();
  auto plan = callback_plan(probe);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  ASSERT_TRUE(session.wait_for(5s));
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
  // Key assertion: two retained installation-time credits produce exactly two callbacks; the
  // third post is rejected. Thread evidence proves compute is not on the vendor producer thread;
  // this fixture does not independently identify the Runtime partition-owner thread.
  EXPECT_EQ(probe->posted,
            (std::array{ErrorCode::kSuccess, ErrorCode::kSuccess, ErrorCode::kBackpressured}));
  EXPECT_EQ(probe->computes, 2U);
  EXPECT_NE(probe->producer_thread, probe->compute_thread);
  EXPECT_EQ(probe->disconnects, 1U);
  EXPECT_EQ(probe->drains, 1U);
  EXPECT_EQ(probe->stops_after_drain, 1U);
  ASSERT_TRUE(probe->emitter);
  EXPECT_EQ(outcome(retained_emitter(probe->emitter).post()), ErrorCode::kClosed);
}

// REQ: OPERATOR-081
TEST(CallbackReadiness, FatalFailureWithoutAnotherEventStopsAndRetainsFirstCause) {
  // Key setup: after one startup post computes, fail the retained emitter without posting again.
  // Key assertion: failure alone stops the run; the first located cause survives and compute stays
  // at one.
  const auto probe = std::make_shared<CallbackProbe>();
  probe->mode = CallbackCase::kWarmThenIdle;
  auto plan = callback_plan(probe);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  ASSERT_TRUE(probe->wait_for_compute(1));
  std::optional<CallbackEmitter> emitter;
  {
    const std::lock_guard lock{probe->mutex};
    emitter = probe->emitter;
  }
  ASSERT_TRUE(emitter);
  ASSERT_TRUE(retained_emitter(emitter).fail(Error{ErrorCode::kTimeout, "backend unplugged"}));
  EXPECT_EQ(outcome(retained_emitter(emitter).fail(
                Error{ErrorCode::kProtocolError, "replacement cause"})),
            ErrorCode::kClosed);
  ASSERT_TRUE(session.wait_for(5s));
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  EXPECT_EQ(probe->computes, 1U);
  EXPECT_EQ(probe->stops_after_drain, 1U);
  const auto report = format_diagnostics(session.diagnostics(), plan.graph());
  EXPECT_NE(report.find("backend unplugged"), std::string::npos);
  EXPECT_EQ(report.find("replacement cause"), std::string::npos);
  unsigned causes{};
  for (const auto& diagnostic : session.diagnostics()) {
    if (diagnostic.detail && diagnostic.detail->error.message == "backend unplugged") {
      ++causes;
      EXPECT_TRUE(diagnostic.source.vertex);
      EXPECT_EQ(diagnostic.detail->operator_path, "consumer");
      EXPECT_EQ(diagnostic.service, "ready");
      EXPECT_EQ(diagnostic.detail->role, DiagnosticFailureRole::kPrimary);
      EXPECT_EQ(diagnostic.detail->phase, LifecycleTransitionPhase::kNone);
    }
  }
  EXPECT_EQ(causes, 1U);
  EXPECT_EQ(session.diagnostics().size(), 1U) << report;
}

// REQ: OPERATOR-081
TEST(CallbackReadiness, ConcurrentFailuresAcceptExactlyOneCauseAndNeverFabricateData) {
  // Key setup: eight threads cross one barrier and fail the same idle source with distinct
  // messages. Key assertion: exactly one fail succeeds and appears in diagnostics; no failure adds
  // a data activation.
  const auto probe = std::make_shared<CallbackProbe>();
  probe->mode = CallbackCase::kWarmThenIdle;
  auto plan = callback_plan(probe);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  ASSERT_TRUE(probe->wait_for_compute(1));
  std::optional<CallbackEmitter> emitter;
  {
    const std::lock_guard lock{probe->mutex};
    emitter = probe->emitter;
  }
  ASSERT_TRUE(emitter);
  constexpr unsigned kRacers = 8;
  std::barrier start{kRacers};
  std::array<std::thread, kRacers> racers;
  std::array<ErrorCode, kRacers> outcomes{};
  std::array<std::string, kRacers> messages;
  for (unsigned index = 0; index < kRacers; ++index) {
    messages[index] = "native failure racer=" + std::to_string(index) + ";";
    racers[index] = std::thread{[&, index] {
      start.arrive_and_wait();
      outcomes[index] = outcome(
          retained_emitter(emitter).fail(Error{ErrorCode::kProtocolError, messages[index]}));
    }};
  }
  for (auto& racer : racers)
    racer.join();
  ASSERT_TRUE(session.wait_for(5s));
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  EXPECT_EQ(probe->computes, 1U);
  EXPECT_EQ(probe->disconnects, 1U);
  EXPECT_EQ(probe->drains, 1U);
  const auto report = format_diagnostics(session.diagnostics(), plan.graph());
  unsigned accepted = 0;
  for (unsigned index = 0; index < kRacers; ++index) {
    if (outcomes[index] == ErrorCode::kSuccess) {
      ++accepted;
      EXPECT_NE(report.find(messages[index]), std::string::npos);
    } else {
      EXPECT_EQ(outcomes[index], ErrorCode::kClosed);
      EXPECT_EQ(report.find(messages[index]), std::string::npos);
    }
  }
  EXPECT_EQ(accepted, 1U);
  EXPECT_EQ(session.diagnostics().size(), 1U) << report;
  EXPECT_EQ(outcome(retained_emitter(emitter).post()), ErrorCode::kClosed);
}

// REQ: OPERATOR-081
TEST(CallbackReadiness, FatalMessageIsOwnedAndTruncatedAtTheDeclaredNativeBound) {
  const auto probe = std::make_shared<CallbackProbe>();
  probe->mode = CallbackCase::kWarmThenIdle;
  auto plan = callback_plan(probe);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  ASSERT_TRUE(probe->wait_for_compute(1));
  std::string message(4096, 'a');
  {
    const std::lock_guard lock{probe->mutex};
    ASSERT_TRUE(probe->emitter);
    ASSERT_TRUE(retained_emitter(probe->emitter).fail(Error{ErrorCode::kTimeout, message}));
  }
  message.assign(4096, 'z');
  ASSERT_TRUE(session.wait_for(5s));
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  EXPECT_EQ(probe->computes, 1U);
  const auto report = format_diagnostics(session.diagnostics(), plan.graph());
  EXPECT_NE(report.find(std::string(511, 'a')), std::string::npos);
  EXPECT_EQ(report.find(std::string(512, 'a')), std::string::npos);
  EXPECT_EQ(report.find(std::string(32, 'z')), std::string::npos);
}

// REQ: OPERATOR-081
TEST(CallbackReadiness, UnicodeFailurePreservesWholeCharactersAndFirstCauseWithinNativeBound) {
  const auto probe = std::make_shared<CallbackProbe>();
  probe->mode = CallbackCase::kStartupFailure;
  const std::string character = "\xF0\x9F\x92\xA5";
  probe->first_failure_message.clear();
  for (unsigned index = 0; index < 200U; ++index)
    probe->first_failure_message += character;
  std::string expected_message;
  for (unsigned index = 0; index < 127U; ++index)
    expected_message += character;
  const auto plan = callback_plan(probe);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  const bool terminal = session.wait_for(5s);
  if (!terminal)
    session.request_stop();
  session.wait();
  ASSERT_TRUE(terminal);
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  EXPECT_EQ(probe->computes, 0U);
  EXPECT_EQ(probe->first_failure, ErrorCode::kSuccess);
  EXPECT_EQ(probe->second_failure, ErrorCode::kClosed);
  EXPECT_EQ(probe->posted[0], ErrorCode::kClosed);
  EXPECT_EQ(probe->disconnects, 1U);
  EXPECT_EQ(probe->drains, 1U);
  unsigned causes = 0U;
  for (const auto& diagnostic : session.diagnostics()) {
    const auto detail = diagnostic.detail;
    if (detail && detail->error.code == ErrorCode::kTimeout) {
      ++causes;
      EXPECT_EQ(detail->error.message, expected_message);
    }
  }
  EXPECT_EQ(causes, 1U);
  const auto report = format_diagnostics(session.diagnostics(), plan.graph());
  EXPECT_NE(report.find(expected_message), std::string::npos);
  EXPECT_EQ(report.find(expected_message + character), std::string::npos);
  EXPECT_EQ(report.find("later"), std::string::npos);
}

// REQ: OPERATOR-081
TEST(CallbackReadiness, StartupFailureRollsBackRegistrationWithoutCompute) {
  // Key setup: the installer reports two failures, then attempts a post before startup publication.
  // Key assertion: only the first failure is accepted; registration drains once and compute never
  // starts.
  const auto probe = std::make_shared<CallbackProbe>();
  probe->mode = CallbackCase::kStartupFailure;
  auto plan = callback_plan(probe);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  ASSERT_TRUE(session.wait_for(5s));
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  EXPECT_EQ(probe->first_failure, ErrorCode::kSuccess);
  EXPECT_EQ(probe->second_failure, ErrorCode::kClosed);
  EXPECT_EQ(probe->posted[0], ErrorCode::kClosed);
  EXPECT_EQ(probe->computes, 0U);
  EXPECT_EQ(probe->disconnects, 1U);
  EXPECT_EQ(probe->drains, 1U);
  EXPECT_EQ(probe->stops_after_drain, 1U);
}

// REQ: OPERATOR-081
TEST(CallbackReadiness, StartAndArmRestartInstallFreshAuthorityAndFenceOldFailure) {
  // Key setup: the first compute requests Start or Arm restart; installation probes the old
  // emitter. Key assertion: both paths install fresh authority, while old post/fail attempts return
  // stale endpoint.
  for (auto stage : {LifecycleStage::kStart, LifecycleStage::kArm}) {
    SCOPED_TRACE(static_cast<int>(stage));
    const auto probe = std::make_shared<CallbackProbe>();
    probe->mode = CallbackCase::kRestart;
    probe->restart_stage = stage;
    auto plan = callback_plan(probe);
    ASSERT_TRUE(plan.ok()) << plan.json();
    auto session = run_async(plan);
    const bool terminal = session.wait_for(5s);
    if (!terminal)
      session.request_stop();
    session.wait();
    EXPECT_TRUE(terminal);
    EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
    EXPECT_EQ(probe->computes, 2U);
    EXPECT_EQ(probe->installs, 2U);
    EXPECT_EQ(probe->arms, stage == LifecycleStage::kArm ? 2U : 1U);
    EXPECT_EQ(probe->disconnects, 2U);
    EXPECT_EQ(probe->drains, 2U);
    EXPECT_EQ(probe->stops_after_drain, 2U);
    EXPECT_EQ(probe->old_post, ErrorCode::kStaleEndpoint);
    EXPECT_EQ(probe->old_fail, ErrorCode::kStaleEndpoint);
  }
}

// REQ: OPERATOR-081
TEST(CallbackReadiness, StopClosesIngressBeforeNativeDrainAndOperatorStop) {
  // Key setup: hold native drain at a condition-variable checkpoint after requesting idle stop.
  // Key assertion: post/fail are already closed while drain and operator Stop are still incomplete.
  const auto probe = std::make_shared<CallbackProbe>();
  probe->mode = CallbackCase::kWarmThenIdle;
  probe->hold_drain = true;
  auto plan = callback_plan(probe);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  const bool computed = probe->wait_for_compute(1U);
  session.request_stop();
  bool entered{};
  {
    std::unique_lock lock{probe->mutex};
    entered = probe->cv.wait_for(lock, 5s, [&] { return probe->drain_entered; });
    EXPECT_EQ(probe->stops_after_drain, 0U);
    EXPECT_EQ(probe->drains, 0U);
    if (probe->emitter) {
      EXPECT_EQ(outcome(retained_emitter(probe->emitter).post()), ErrorCode::kClosed);
      EXPECT_EQ(outcome(retained_emitter(probe->emitter).fail(Error{ErrorCode::kFailure})),
                ErrorCode::kClosed);
    }
    probe->release_drain = true;
    probe->cv.notify_all();
  }
  session.wait();
  EXPECT_TRUE(computed);
  EXPECT_TRUE(entered);
  EXPECT_EQ(session.termination(), RunTermination::kStopped);
  EXPECT_EQ(probe->disconnects, 1U);
  EXPECT_EQ(probe->drains, 1U);
  EXPECT_EQ(probe->stops_after_drain, 1U);
}

// REQ: OPERATOR-081
TEST(CallbackReadiness, RetainedEmitterExhaustionStopsRestartWithoutReopeningOldAuthority) {
  // Key setup: retain the sole allowed emitter reference across the first restart request.
  // Key assertion: renewal fails with resource exhaustion; no second install or reopened old
  // ingress occurs.
  const auto probe = std::make_shared<CallbackProbe>();
  probe->mode = CallbackCase::kRestart;
  probe->sender_capacity = 1U;
  auto plan = callback_plan(probe);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  const bool terminal = session.wait_for(5s);
  if (!terminal)
    session.request_stop();
  session.wait();
  EXPECT_TRUE(terminal);
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  EXPECT_EQ(probe->computes, 1U);
  EXPECT_EQ(probe->installs, 1U);
  EXPECT_EQ(probe->disconnects, 1U);
  EXPECT_EQ(probe->drains, 1U);
  ASSERT_TRUE(probe->emitter);
  EXPECT_EQ(outcome(retained_emitter(probe->emitter).post()), ErrorCode::kClosed);
  EXPECT_NE(format_diagnostics(session.diagnostics(), plan.graph()).find("kResourceExhausted"),
            std::string::npos);
}

// REQ: OPERATOR-081
TEST(CallbackReadiness, RolledBackStartAndArmRestartRenewWithoutReopeningOldEmitter) {
  // Key setup: reject forward Start after requesting each restart stage, forcing restoration.
  // Key assertion: restoration resumes compute with a fresh registration; the old emitter remains
  // stale.
  for (auto stage : {LifecycleStage::kStart, LifecycleStage::kArm}) {
    SCOPED_TRACE(static_cast<int>(stage));
    const auto probe = std::make_shared<CallbackProbe>();
    probe->mode = CallbackCase::kRestart;
    probe->restart_stage = stage;
    probe->reject_restart_start = true;
    auto plan = callback_plan(probe);
    ASSERT_TRUE(plan.ok()) << plan.json();
    auto session = run_async(plan);
    const bool terminal = session.wait_for(5s);
    if (!terminal)
      session.request_stop();
    session.wait();
    EXPECT_TRUE(terminal);
    EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
    EXPECT_EQ(probe->computes, 2U);
    EXPECT_EQ(probe->restored_starts, 1U);
    EXPECT_EQ(probe->installs, 2U);
    EXPECT_EQ(probe->arms, stage == LifecycleStage::kArm ? 3U : 1U);
    EXPECT_EQ(probe->disconnects, 2U);
    EXPECT_EQ(probe->drains, 2U);
    EXPECT_EQ(probe->old_post, ErrorCode::kStaleEndpoint);
    EXPECT_EQ(probe->old_fail, ErrorCode::kStaleEndpoint);
    ASSERT_EQ(session.diagnostics().size(), 1U);
    EXPECT_EQ(session.diagnostics()[0].severity, DiagnosticSeverity::kWarning);
  }
}
// REQ: OPERATOR-081
// REQ: RUNTIME-060
TEST(CallbackReadiness, EverySourceRetainsItsLocatedFirstCauseWithinDiagnosticCapacity) {
  // Key setup: give each failing consumer its own partition; vary source count below/above
  // capacity. Key assertion: retained causes have distinct source context; overflow is explicit and
  // the report bounded.
  for (const unsigned count : {1U, 2U, 20U}) {
    SCOPED_TRACE(count);
    Graph graph{"callback-failure-origins"};
    std::vector<std::shared_ptr<CallbackProbe>> probes;
    for (unsigned index = 0; index < count; ++index) {
      auto probe = std::make_shared<CallbackProbe>();
      probe->mode = CallbackCase::kStartupFailure;
      probe->first_failure_message = "device fatal " + std::to_string(index);
      auto consumer = graph.op<CallbackConsumer>("device" + std::to_string(index), probe);
      graph.partition("owner" + std::to_string(index)).add(consumer);
      probes.push_back(std::move(probe));
    }
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    auto plan = compile(graph);
    ASSERT_TRUE(plan.ok()) << plan.json();
    auto session = run_async(plan);
    ASSERT_TRUE(session.wait_for(5s));
    session.wait();
    EXPECT_EQ(session.termination(), RunTermination::kFailed);
    unsigned causes{}, overflows{};
    std::vector<bool> seen(count);
    for (const auto& diagnostic : session.diagnostics()) {
      if (diagnostic.token == "RUNTIME_DIAGNOSTIC_CAPACITY_EXHAUSTED") {
        ++overflows;
        continue;
      }
      ASSERT_TRUE(diagnostic.detail);
      const auto& detail = *diagnostic.detail;
      ASSERT_TRUE(diagnostic.source.vertex);
      EXPECT_EQ(detail.operation, DiagnosticOperation::kRuntime);
      EXPECT_EQ(detail.role, DiagnosticFailureRole::kPrimary);
      EXPECT_EQ(detail.error.code, ErrorCode::kTimeout);
      EXPECT_EQ(diagnostic.service, "ready");
      bool found{};
      for (unsigned index = 0; index < count; ++index) {
        if (detail.error.message != probes[index]->first_failure_message)
          continue;
        EXPECT_FALSE(seen[index]);
        seen[index] = true;
        EXPECT_EQ(detail.operator_path, "device" + std::to_string(index));
        found = true;
      }
      EXPECT_TRUE(found) << detail.error.message;
      ++causes;
    }
    EXPECT_EQ(causes, std::min(count, 15U));
    EXPECT_EQ(overflows, count > 15U ? 1U : 0U);
    EXPECT_LE(session.diagnostics().size(), 16U);
    for (const auto& probe : probes) {
      EXPECT_EQ(probe->first_failure, ErrorCode::kSuccess);
      EXPECT_EQ(probe->second_failure, ErrorCode::kClosed);
      EXPECT_EQ(probe->computes, 0U);
      EXPECT_EQ(probe->drains, 1U);
    }
  }
}
// REQ: OPERATOR-081
// REQ: RUNTIME-060
TEST(CallbackReadiness, RestartAndRestorationFatalCausesKeepOriginAndLifecyclePrecedence) {
  // Key setup: fail the second installation in forward restart or after forced restoration.
  // Key assertion: one located cause has the correct phase/role and restoration links to its
  // primary error.
  for (const auto stage : {LifecycleStage::kStart, LifecycleStage::kArm}) {
    for (const bool restore : {false, true}) {
      SCOPED_TRACE(::testing::Message{} << "stage=" << static_cast<unsigned>(stage)
                                        << " restore=" << restore);
      auto probe = std::make_shared<CallbackProbe>();
      probe->mode = CallbackCase::kRestart;
      probe->restart_stage = stage;
      probe->reject_restart_start = restore;
      probe->fatal_install = 2U;
      auto plan = callback_plan(probe);
      ASSERT_TRUE(plan.ok()) << plan.json();
      auto session = run_async(plan);
      ASSERT_TRUE(session.wait_for(5s));
      session.wait();
      EXPECT_EQ(session.termination(), RunTermination::kFailed);
      EXPECT_EQ(probe->computes, 1U);
      EXPECT_EQ(probe->installs, 2U);
      EXPECT_EQ(probe->drains, 2U);
      EXPECT_EQ(probe->old_fail, ErrorCode::kStaleEndpoint);
      unsigned causes{};
      for (const auto& diagnostic : session.diagnostics()) {
        if (!diagnostic.detail || diagnostic.detail->error.message != probe->first_failure_message)
          continue;
        ++causes;
        const auto& detail = *diagnostic.detail;
        EXPECT_TRUE(diagnostic.source.vertex);
        EXPECT_EQ(detail.operator_path, "consumer");
        EXPECT_EQ(diagnostic.service, "ready");
        EXPECT_EQ(detail.error.code, ErrorCode::kTimeout);
        EXPECT_EQ(detail.phase,
                  restore ? LifecycleTransitionPhase::kRestoreOld
                          : LifecycleTransitionPhase::kRestartForward);
        EXPECT_EQ(detail.role,
                  restore ? DiagnosticFailureRole::kRestoration : DiagnosticFailureRole::kPrimary);
        if (restore) {
          if (!detail.primary_diagnostic_index.has_value()) {
            FAIL() << "The restoration diagnostic must identify its primary diagnostic";
          }
          const auto& primary = session.diagnostics()[*detail.primary_diagnostic_index];
          const auto& primary_detail = primary.detail;
          if (!primary_detail.has_value()) {
            FAIL() << "The primary lifecycle diagnostic must contain detail";
          }
          EXPECT_EQ(primary_detail->operation, DiagnosticOperation::kLifecycle);
          EXPECT_EQ(primary_detail->phase, LifecycleTransitionPhase::kRestartForward);
          EXPECT_EQ(primary_detail->role, DiagnosticFailureRole::kPrimary);
        }
      }
      EXPECT_EQ(causes, 1U);
      const auto report = format_diagnostics(session.diagnostics(), plan.graph());
      EXPECT_EQ(report.find("old generation failure"), std::string::npos);
      EXPECT_EQ(report.find("later"), std::string::npos);
    }
  }
}
// REQ: OPERATOR-081
// REQ: RUNTIME-060
TEST(CallbackReadiness, FailedSourceRejectsRestoredEmitterWithoutAcceptingAnotherCause) {
  // Key setup: fail during restart request, then restore with the old emitter retained or released.
  // Key assertion: restored ingress stays closed and cannot replace the already accepted first
  // cause.
  for (const auto stage : {LifecycleStage::kStart, LifecycleStage::kArm}) {
    for (const bool release : {false, true}) {
      SCOPED_TRACE(::testing::Message{} << "stage=" << static_cast<unsigned>(stage)
                                        << " release=" << release);
      auto probe = std::make_shared<CallbackProbe>();
      probe->release_failed_emitter = release;
      probe->mode = CallbackCase::kRestart;
      probe->restart_stage = stage;
      probe->reject_restart_start = true;
      probe->fail_during_restart_request = true;
      const auto plan = callback_plan(probe);
      ASSERT_TRUE(plan.ok()) << plan.json();
      auto session = run_async(plan);
      ASSERT_TRUE(session.wait_for(5s));
      session.wait();
      EXPECT_EQ(session.termination(), RunTermination::kFailed);
      EXPECT_EQ(probe->installs, 2U);
      EXPECT_EQ(probe->restored_starts, 1U);
      EXPECT_EQ(probe->computes, 1U);
      EXPECT_EQ(probe->first_failure, ErrorCode::kSuccess);
      EXPECT_EQ(probe->restored_failure, ErrorCode::kClosed);
      EXPECT_EQ(probe->posted[0], ErrorCode::kClosed);
      EXPECT_EQ(probe->drains, 2U);
      unsigned first_causes{};
      for (const auto& diagnostic : session.diagnostics()) {
        if (diagnostic.detail && diagnostic.detail->error.message == probe->first_failure_message)
          ++first_causes;
      }
      EXPECT_EQ(first_causes, 1U);
      const auto report = format_diagnostics(session.diagnostics(), plan.graph());
      EXPECT_EQ(report.find("restored replacement"), std::string::npos);
    }
  }
}
// REQ: OPERATOR-081
// REQ: RUNTIME-060
TEST(CallbackReadiness, LegacySenderCannotEraseReleasedCallbackFailure) {
  auto probe = std::make_shared<CallbackProbe>();
  probe->mode = CallbackCase::kRestart;
  probe->restart_stage = LifecycleStage::kArm;
  probe->reject_restart_start = true;
  probe->fail_during_restart_request = true;
  probe->release_failed_emitter = true;
  probe->acquire_legacy_on_restart = true;
  const auto plan = callback_plan(probe);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  ASSERT_TRUE(session.wait_for(5s));
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  EXPECT_EQ(probe->legacy_admission, ErrorCode::kSuccess);
  EXPECT_EQ(probe->installs, 2U);
  EXPECT_EQ(probe->restored_starts, 1U);
  EXPECT_EQ(probe->computes, 1U);
  EXPECT_EQ(probe->first_failure, ErrorCode::kSuccess);
  EXPECT_EQ(probe->restored_failure, ErrorCode::kClosed);
  EXPECT_EQ(probe->drains, 2U);
  unsigned causes{};
  for (const auto& diagnostic : session.diagnostics()) {
    if (diagnostic.detail && diagnostic.detail->error.message == probe->first_failure_message)
      ++causes;
  }
  EXPECT_EQ(causes, 1U);
  EXPECT_EQ(format_diagnostics(session.diagnostics(), plan.graph()).find("restored replacement"),
            std::string::npos);
}
// REQ: OPERATOR-081
TEST(CallbackReadiness, AcceptedFailureDoesNotHideAnotherSourcesInstallerAdmissionFailure) {
  const auto first_probe = std::make_shared<CallbackProbe>();
  const auto second_probe = std::make_shared<CallbackProbe>();
  first_probe->sender_capacity = 1U;
  second_probe->sender_capacity = 1U;
  Graph graph{"two-callback-failures"};
  const auto first = graph.op<CallbackConsumer>("first", first_probe);
  const auto second = graph.op<CallbackConsumer>("second", second_probe);
  graph.partition("first-owner").add(first);
  graph.partition("second-owner").add(second);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto state = detail::ExecutionPlanAccess::retain(plan);
  ASSERT_EQ(state->readiness.size(), 2U);
  const auto first_owner =
      std::ranges::find(plan.graph().vertices(), state->readiness.front().owner, &VertexRecord::id);
  ASSERT_NE(first_owner, plan.graph().vertices().end());
  // Registry construction preserves plan.readiness order and installation walks those slots.
  // Select only runtime behavior from that order; both frozen declarations keep capacity one.
  const bool first_installs_first = first_owner->name == "first";
  const auto failed = first_installs_first ? first_probe : second_probe;
  const auto exhausted = first_installs_first ? second_probe : first_probe;
  const std::string failed_name = first_installs_first ? "first" : "second";
  const std::string exhausted_name = first_installs_first ? "second" : "first";
  failed->mode = CallbackCase::kStartupFailure;
  failed->first_failure_message = "first source accepted failure";
  exhausted->acquire_legacy_on_startup = true;
  auto session = run_async(plan);
  EXPECT_TRUE(session.wait_for(5s));
  session.request_stop();
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  EXPECT_EQ(failed->first_failure, ErrorCode::kSuccess);
  EXPECT_EQ(exhausted->legacy_admission, ErrorCode::kSuccess);
  EXPECT_EQ(failed->installs, 1U);
  EXPECT_EQ(exhausted->installs, 0U);
  EXPECT_EQ(failed->computes, 0U);
  EXPECT_EQ(exhausted->computes, 0U);
  EXPECT_EQ(failed->disconnects, 1U);
  EXPECT_EQ(failed->drains, 1U);
  unsigned accepted{}, admission{};
  for (const auto& diagnostic : session.diagnostics()) {
    if (!diagnostic.detail.has_value()) {
      FAIL() << "Missing callback failure detail";
    }
    EXPECT_EQ(diagnostic.token, "RUNTIME_READINESS_BINDING_UNAVAILABLE");
    EXPECT_EQ(diagnostic.service, "ready");
    EXPECT_EQ(diagnostic.detail->phase, LifecycleTransitionPhase::kStartupForward);
    EXPECT_TRUE(diagnostic.source.vertex);
    if (diagnostic.detail->operator_path == failed_name) {
      ++accepted;
      EXPECT_EQ(diagnostic.detail->error.code, ErrorCode::kTimeout);
      EXPECT_EQ(diagnostic.detail->error.message, failed->first_failure_message);
    } else if (diagnostic.detail->operator_path == exhausted_name) {
      ++admission;
      EXPECT_EQ(diagnostic.detail->error.code, ErrorCode::kResourceExhausted);
    } else {
      ADD_FAILURE() << diagnostic.detail->operator_path;
    }
  }
  EXPECT_EQ(accepted, 1U);
  EXPECT_EQ(admission, 1U);
  EXPECT_EQ(session.diagnostics().size(), 2U);
}

// REQ: OPERATOR-081
TEST(CallbackReadiness, AcceptedEmitterFailureWinsOverCompetingInstallerReturn) {
  const auto probe = std::make_shared<CallbackProbe>();
  probe->mode = CallbackCase::kStartupFailure;
  probe->installer_returns_error = true;
  const auto plan = callback_plan(probe);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  const bool joined = session.wait_for(5s);
  session.request_stop();
  session.wait();
  ASSERT_TRUE(joined);
  EXPECT_EQ(probe->first_failure, ErrorCode::kSuccess);
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  ASSERT_EQ(session.diagnostics().size(), 1U)
      << format_diagnostics(session.diagnostics(), plan.graph());
  const auto& diagnostic = session.diagnostics().front();
  if (!diagnostic.detail.has_value()) {
    FAIL() << "Missing installer failure detail";
  }
  EXPECT_EQ(diagnostic.service, "ready");
  EXPECT_EQ(diagnostic.detail->operator_path, "consumer");
  EXPECT_EQ(diagnostic.detail->error.code, ErrorCode::kTimeout);
  EXPECT_EQ(diagnostic.detail->error.message, probe->first_failure_message);
  EXPECT_EQ(diagnostic.detail->phase, LifecycleTransitionPhase::kStartupForward);
}

// REQ: OPERATOR-081
TEST(CallbackReadiness, OwnerObservesPhysicalFailureBeforeManagedCauseAndReportsItOnce) {
  const auto target = std::make_shared<CallbackProbe>();
  const auto peer = std::make_shared<CallbackProbe>();
  target->mode = CallbackCase::kWarmThenIdle;
  peer->mode = CallbackCase::kWarmThenIdle;
  Graph graph{"callback-publication-gap"};
  const auto target_op = graph.op<CallbackConsumer>("target", target);
  const auto peer_op = graph.op<CallbackConsumer>("peer", peer);
  graph.partition("target-owner").add(target_op);
  graph.partition("peer-owner").add(peer_op);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto state = detail::ExecutionPlanAccess::retain(plan);
  const auto owner = std::ranges::find(plan.graph().vertices(), "target", &VertexRecord::name);
  ASSERT_NE(owner, plan.graph().vertices().end());
  const auto source = std::ranges::find(state->readiness, owner->id, &ReadinessPlanRecord::owner);
  ASSERT_NE(source, state->readiness.end());
  const auto late_drain = std::make_shared<detail::RuntimeLateReadinessDrainTestControl>();
  const auto failure =
      std::make_shared<detail::RuntimeCallbackFailureTestControl>(source->source_id);
  late_drain->arm(source->source_id);
  plan = detail::RuntimeTestPlanAccess::with_late_readiness_drain_test_control(plan, late_drain);
  plan = detail::RuntimeTestPlanAccess::with_callback_failure_test_control(plan, failure);
  auto session = run_async(plan);
  const bool paused = late_drain->wait_until_paused();
  std::optional<CallbackEmitter> emitter;
  {
    const std::lock_guard lock{target->mutex};
    emitter = target->emitter;
  }
  ErrorCode accepted{ErrorCode::kNotReady};
  std::thread producer;
  if (paused && emitter) {
    producer = std::thread{[&] {
      accepted = outcome(retained_emitter(emitter).fail(
          Error{ErrorCode::kProtocolError, "accepted after ordinary owner scan"}));
    }};
  }
  const bool claimed = producer.joinable() && failure->wait_until_claimed();
  late_drain->release();
  const bool observed = claimed && failure->wait_until_observed();
  // Release both gates before any assertion or join, including a failed checkpoint wait.
  failure->release();
  if (producer.joinable())
    producer.join();
  const bool joined = session.wait_for(5s);
  session.request_stop();
  session.wait();
  ASSERT_TRUE(paused);
  ASSERT_TRUE(claimed);
  ASSERT_TRUE(observed);
  ASSERT_TRUE(joined);
  EXPECT_EQ(accepted, ErrorCode::kSuccess);
  const auto observation = failure->observation();
  if (!observation.has_value()) {
    FAIL() << "Missing owner failure observation";
  }
  // The idle late drain is elided; the same owner next audits its closed source.
  EXPECT_EQ(observation->site,
            detail::RuntimeCallbackFailureTestControl::ObservationSite::kTerminalStatus);
  EXPECT_EQ(observation->thread, target->compute_thread);
  EXPECT_EQ(observation->generation, 1U);
  EXPECT_EQ(target->computes, 1U);
  EXPECT_EQ(target->disconnects, 1U);
  EXPECT_EQ(target->drains, 1U);
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  ASSERT_EQ(session.diagnostics().size(), 1U)
      << format_diagnostics(session.diagnostics(), plan.graph());
  const auto& diagnostic = session.diagnostics().front();
  if (!diagnostic.detail.has_value()) {
    FAIL() << "Missing owner failure detail";
  }
  EXPECT_EQ(diagnostic.token, "RUNTIME_READINESS_BINDING_UNAVAILABLE");
  EXPECT_EQ(diagnostic.source.vertex, owner->id);
  EXPECT_EQ(diagnostic.service, "ready");
  EXPECT_EQ(diagnostic.detail->operator_path, "target");
  EXPECT_EQ(diagnostic.detail->error.code, ErrorCode::kProtocolError);
  EXPECT_EQ(diagnostic.detail->error.message, "accepted after ordinary owner scan");
  EXPECT_EQ(diagnostic.detail->phase, LifecycleTransitionPhase::kNone);
}

// REQ: OPERATOR-081
// REQ: RUNTIME-060
TEST(CallbackReadiness, AcceptedOldFailurePreventsPublicationAfterSuccessfulCandidateLifecycle) {
  for (const auto stage : {LifecycleStage::kStart, LifecycleStage::kArm}) {
    SCOPED_TRACE(static_cast<unsigned>(stage));
    const auto probe = std::make_shared<CallbackProbe>();
    probe->mode = CallbackCase::kRestart;
    probe->restart_stage = stage;
    probe->fail_during_restart_request = true;
    const auto plan = callback_plan(probe);
    ASSERT_TRUE(plan.ok()) << plan.json();
    auto session = run_async(plan);
    const bool joined = session.wait_for(5s);
    session.request_stop();
    session.wait();
    ASSERT_TRUE(joined);
    EXPECT_EQ(probe->first_failure, ErrorCode::kSuccess);
    EXPECT_EQ(probe->computes, 1U);
    EXPECT_EQ(probe->restart_starts, 1U);
    EXPECT_EQ(probe->restart_arms, stage == LifecycleStage::kArm ? 1U : 0U);
    EXPECT_EQ(probe->restored_starts, 0U);
    // Candidate lifecycle succeeded, but the accepted old physical failure blocks generation
    // advancement before a successor notification control or callback installer is published.
    EXPECT_EQ(probe->installs, 1U);
    EXPECT_EQ(probe->disconnects, 1U);
    EXPECT_EQ(probe->drains, 1U);
    EXPECT_EQ(session.termination(), RunTermination::kFailed);
    unsigned causes{};
    for (const auto& diagnostic : session.diagnostics()) {
      if (diagnostic.detail && diagnostic.detail->error.message == probe->first_failure_message) {
        ++causes;
        EXPECT_EQ(diagnostic.service, "ready");
        EXPECT_EQ(diagnostic.detail->operator_path, "consumer");
        EXPECT_EQ(diagnostic.detail->phase, LifecycleTransitionPhase::kNone);
      }
    }
    EXPECT_EQ(causes, 1U);
    const auto report = format_diagnostics(session.diagnostics(), plan.graph());
    EXPECT_EQ(report.find("old generation failure"), std::string::npos);
    EXPECT_EQ(report.find("restored replacement"), std::string::npos);
  }
}
}  // namespace
}  // namespace holoscan
