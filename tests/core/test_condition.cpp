/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <type_traits>
#include <utility>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/condition.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/readiness_source.hpp>
#include <holoscan/core/resource_selector.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/time/realtime_clock.hpp>
#include "../common/enum_test_utils.hpp"
#include "compiler/execution_plan_state.hpp"
#include "core/condition_internal.hpp"
#include "runtime/runtime_phase_counters.hpp"
#include "runtime/runtime_test_access.hpp"

namespace holoscan {
namespace condition_test {
class Backend final : public NativeResource {
 public:
  mutable unsigned samples{};
  mutable std::thread::id observed_thread;
  bool ready() const noexcept {
    ++samples;
    observed_thread = std::this_thread::get_id();
    return true;
  }
};
}  // namespace condition_test
template <>
struct ResourceTraits<condition_test::Backend> {
  static constexpr std::string_view name = "condition_test.backend.v1";
};
namespace {
using namespace std::chrono_literals;

static_assert(!std::is_default_constructible_v<OnCondition>);
static_assert(!std::is_constructible_v<OnCondition, ConditionBinding>);
static_assert(std::is_constructible_v<OnCondition, ConditionBinding, ConditionFiring>);

class NativeReceiverPrefix {
 public:
  virtual ~NativeReceiverPrefix() = default;
  std::array<std::uint64_t, 4> padding{3U, 5U, 7U, 11U};
};
class InheritedConditionBase : public NativeReceiverPrefix, public Operator<> {
 public:
  static inline unsigned samples{};
  static inline unsigned computes{};
  static inline const void* observed_receiver{};
  static inline const void* observed_operator{};
  static inline const void* computed_receiver{};
  Contract contract() const override {
    return Contract{}.trigger(
        OnCondition{condition("ready",
                              &InheritedConditionBase::ready,
                              ConditionOptions{.poll_period = 1ms, .invocation_budget = 500ms}),
                    ConditionFiring::kLevelTriggered});
  }
  bool ready() const noexcept {
    ++samples;
    observed_receiver = this;
    observed_operator = static_cast<const OperatorBase*>(this);
    return marker_ == 41U && padding[3] == 11U;
  }
  expected<void, Error> compute(ExecutionContext& context) override {
    ++computes;
    computed_receiver = this;
    context.request_completion();
    return {};
  }

 private:
  std::uint64_t marker_{41U};
};
class InheritedCondition final : public InheritedConditionBase {};

template <typename T>
constexpr bool has_direct_condition =
    requires(ConditionOptions options) { condition("ready", &T::ready, options); };

// REQ: OPERATOR-086
TEST(Condition, DirectMemberAuthoringAcceptsSafelyInvocableInheritedMethods) {
  EXPECT_TRUE(has_direct_condition<InheritedConditionBase>);
  EXPECT_TRUE(has_direct_condition<InheritedCondition>);
  EXPECT_TRUE((
      detail::NativeConditionMethod<InheritedCondition, decltype(&InheritedConditionBase::ready)>));
}

// REQ: OPERATOR-086
TEST(Condition, InheritedMemberInvokesTheAdjustedNativeReceiverOnTheComputeOwner) {
  InheritedConditionBase::samples = 0;
  InheritedConditionBase::computes = 0;
  InheritedConditionBase::observed_receiver = nullptr;
  InheritedConditionBase::observed_operator = nullptr;
  InheritedConditionBase::computed_receiver = nullptr;
  Graph graph{"inherited-native-condition"};
  graph.op<InheritedCondition>("condition");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  const bool joined = session.wait_for(5s);
  if (!joined)
    session.request_stop();
  session.wait();
  EXPECT_TRUE(joined);
  EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
  EXPECT_TRUE(session.diagnostics().empty());
  EXPECT_EQ(InheritedConditionBase::samples, 1U);
  EXPECT_EQ(InheritedConditionBase::computes, 1U);
  EXPECT_NE(InheritedConditionBase::observed_receiver, nullptr);
  EXPECT_NE(InheritedConditionBase::observed_receiver, InheritedConditionBase::observed_operator);
  EXPECT_EQ(InheritedConditionBase::observed_receiver, InheritedConditionBase::computed_receiver);
}

class PlainConditionMixin {
 public:
  static inline unsigned samples{};
  static inline const void* observed{};
  bool ready() const noexcept {
    ++samples;
    observed = this;
    return marker == 97U;
  }
  std::uint64_t marker{97U};
};
static_assert(!std::is_polymorphic_v<PlainConditionMixin>);

template <typename Mixin>
class MixinConditionOperator final : public Operator<>, public Mixin {
 public:
  static inline unsigned computes{};
  static inline const void* computed_mixin{};
  static inline const void* computed_operator{};
  Contract contract() const override {
    if constexpr (has_direct_condition<Mixin>) {
      return Contract{}.trigger(
          OnCondition{condition("ready",
                                &Mixin::ready,
                                ConditionOptions{.poll_period = 1ms, .invocation_budget = 500ms}),
                      ConditionFiring::kLevelTriggered});
    } else {
      throw RuntimeError{Error{ErrorCode::kNotSupported}};
    }
  }
  expected<void, Error> compute(ExecutionContext& context) override {
    ++computes;
    computed_mixin = static_cast<const Mixin*>(this);
    computed_operator = static_cast<const OperatorBase*>(this);
    context.request_completion();
    return {};
  }
};

template <typename Mixin>
class UnrelatedMixinConditionOperator final : public Operator<> {
 public:
  Contract contract() const override {
    if constexpr (has_direct_condition<Mixin>) {
      return Contract{}.trigger(
          OnCondition{condition("ready",
                                &Mixin::ready,
                                ConditionOptions{.poll_period = 1ms, .invocation_budget = 500ms}),
                      ConditionFiring::kLevelTriggered});
    } else {
      throw RuntimeError{Error{ErrorCode::kNotSupported}};
    }
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }
};

template <typename Mixin>
void check_native_mixin_receiver(bool related) {
  if constexpr (has_direct_condition<Mixin>) {
    using Op = MixinConditionOperator<Mixin>;
    Mixin::samples = 0;
    Mixin::observed = nullptr;
    Op::computes = 0;
    Op::computed_mixin = nullptr;
    Op::computed_operator = nullptr;
    Graph graph{"plain-mixin-condition"};
    if (related)
      graph.op<Op>("condition");
    else
      graph.op<UnrelatedMixinConditionOperator<Mixin>>("condition");
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    const auto plan = compile(graph);
    if (!related) {
      EXPECT_FALSE(plan.ok());
      const auto diagnostic = std::ranges::find_if(plan.diagnostics(), [](const auto& value) {
        return value.token == "TEMPORAL_CONTRACT_INVALID";
      });
      ASSERT_NE(diagnostic, plan.diagnostics().end()) << plan.json();
      if (!diagnostic->detail.has_value()) {
        FAIL() << "Missing receiver mismatch detail";
      }
      EXPECT_EQ(diagnostic->detail->operation, DiagnosticOperation::kContract);
      EXPECT_EQ(diagnostic->detail->operator_path, "condition");
      EXPECT_EQ(diagnostic->detail->error.code, ErrorCode::kIncompatible);
      EXPECT_EQ(diagnostic->detail->error.message, "CONDITION_RECEIVER_MISMATCH");
      EXPECT_FALSE(std::ranges::any_of(plan.diagnostics(), [](const auto& value) {
        return value.token == "COMPILER_DIAGNOSTIC_TOKEN_UNREGISTERED";
      }));
      EXPECT_EQ(Mixin::samples, 0U);
      return;
    }
    ASSERT_TRUE(plan.ok()) << plan.json();
    auto session = run_async(plan);
    const bool joined = session.wait_for(5s);
    if (!joined)
      session.request_stop();
    session.wait();
    EXPECT_TRUE(joined);
    EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
    EXPECT_TRUE(session.diagnostics().empty());
    EXPECT_EQ(Mixin::samples, 1U);
    EXPECT_EQ(Op::computes, 1U);
    EXPECT_NE(Mixin::observed, nullptr);
    EXPECT_EQ(Mixin::observed, Op::computed_mixin);
    EXPECT_NE(Mixin::observed, Op::computed_operator);
  } else {
    ADD_FAILURE() << "plain native mixin Condition authoring is unavailable";
  }
}

// REQ: OPERATOR-086
TEST(Condition, PlainMixinMemberUsesTheAdjustedRunReceiver) {
  check_native_mixin_receiver<PlainConditionMixin>(true);
}

// REQ: OPERATOR-086
TEST(Condition, UnrelatedPlainMixinMemberIsRejectedBeforeEvaluation) {
  check_native_mixin_receiver<PlainConditionMixin>(false);
}

class NullMemberCondition final : public Operator<> {
 public:
  static inline unsigned samples{};
  bool ready() const noexcept {
    ++samples;
    return true;
  }
  Contract contract() const override {
    return Contract{}.trigger(
        OnCondition{condition("ready",
                              static_cast<decltype(&NullMemberCondition::ready)>(nullptr),
                              ConditionOptions{.poll_period = 1ms, .invocation_budget = 500ms}),
                    ConditionFiring::kLevelTriggered});
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }
};

template <typename Factory>
void expect_null_member_rejection(Factory make_binding) {
  try {
    static_cast<void>(make_binding());
    ADD_FAILURE() << "null native member was retained instead of rejected";
  } catch (const RuntimeError& error) {
    EXPECT_EQ(error.code(), ErrorCode::kInvalidArgument);
    EXPECT_EQ(make_error(error).message, "CONDITION_MEMBER_REQUIRED");
  }
}

// REQ: OPERATOR-086
TEST(Condition, NullOperatorMemberIsRejectedBeforeEvaluatorStorage) {
  NullMemberCondition::samples = 0;
  expect_null_member_rejection([] {
    return condition("ready",
                     static_cast<decltype(&NullMemberCondition::ready)>(nullptr),
                     ConditionOptions{.poll_period = 1ms});
  });
  EXPECT_EQ(NullMemberCondition::samples, 0U);
}

// REQ: OPERATOR-086
TEST(Condition, NullResourceMemberIsRejectedBeforeEvaluatorStorage) {
  ResourceSlot<condition_test::Backend> slot;
  expect_null_member_rejection([&] {
    return condition("ready",
                     slot,
                     static_cast<decltype(&condition_test::Backend::ready)>(nullptr),
                     ConditionOptions{.poll_period = 1ms});
  });
}

// REQ: OPERATOR-086
TEST(Condition, NullMemberContractRetainsLocatedAuthoringCauseWithoutEvaluation) {
  NullMemberCondition::samples = 0;
  Graph graph{"null-member-condition"};
  graph.op<NullMemberCondition>("condition");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  EXPECT_FALSE(plan.ok());
  const auto diagnostic = std::ranges::find_if(plan.diagnostics(), [](const auto& value) {
    return value.token == "TEMPORAL_CONTRACT_REPLAY_FAILED";
  });
  ASSERT_NE(diagnostic, plan.diagnostics().end()) << plan.json();
  if (!diagnostic->detail.has_value()) {
    FAIL() << "Missing null-member contract detail";
  }
  EXPECT_EQ(diagnostic->detail->operation, DiagnosticOperation::kContract);
  EXPECT_EQ(diagnostic->detail->operator_path, "condition");
  EXPECT_EQ(diagnostic->detail->error.code, ErrorCode::kInvalidArgument);
  EXPECT_EQ(diagnostic->detail->error.message, "CONDITION_MEMBER_REQUIRED");
  EXPECT_EQ(NullMemberCondition::samples, 0U);
}

class NativeCondition final : public Operator<> {
 public:
  static inline ConditionFiring firing{ConditionFiring::kRisingEdge};
  static inline ConditionOptions options{.poll_period = 1ms, .invocation_budget = 500ms};
  static inline bool return_error{};
  static inline bool alternate_method{};
  static inline std::atomic<unsigned> samples{};
  static inline std::atomic<unsigned> computes{};
  static inline std::thread::id observed_thread;
  static inline std::thread::id compute_thread;

  void setup(OperatorSpec& spec) override {
    spec.lifecycle().stage(LifecycleStage::kConfigure, &NativeCondition::configure);
  }
  Contract contract() const override {
    return Contract{}.trigger(OnCondition{
        condition("ready",
                  alternate_method ? &NativeCondition::other_ready : &NativeCondition::ready,
                  options),
        firing});
  }
  expected<void, Error> compute(ExecutionContext& context) override {
    compute_thread = std::this_thread::get_id();
    const unsigned calls = ++computes;
    if (calls == (firing == ConditionFiring::kRisingEdge ? 2U : 3U)) {
      context.request_completion();
    }
    return {};
  }

 private:
  LifecycleStatus configure(LifecycleContext&) noexcept {
    configured_ = true;
    return LifecycleStatus::kOk;
  }
  expected<bool, Error> ready() const noexcept {
    observed_thread = std::this_thread::get_id();
    const unsigned sample = ++samples;
    if (return_error) {
      return make_unexpected(Error{ErrorCode::kNotSupported});
    }
    // Only the materialized receiver runs Configure. A retained prototype cannot become ready.
    return configured_ && (firing == ConditionFiring::kLevelTriggered || sample != 5U);
  }
  expected<bool, Error> other_ready() const noexcept { return ready(); }
  bool configured_{};
};

void reset_condition() {
  NativeCondition::options = {.poll_period = 1ms, .invocation_budget = 500ms};
  NativeCondition::return_error = false;
  NativeCondition::alternate_method = false;
  NativeCondition::samples = 0;
  NativeCondition::computes = 0;
}

// REQ: OPERATOR-079
// REQ: OPERATOR-086
TEST(Condition, RisingRearmsOnlyAfterObservedFalseAndUsesMaterializedReceiver) {
  reset_condition();
  NativeCondition::firing = ConditionFiring::kRisingEdge;
  Graph graph{"rising"};
  graph.op<NativeCondition>("condition");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  for (unsigned iteration = 0; iteration < 2U; ++iteration) {
    NativeCondition::samples = 0;
    NativeCondition::computes = 0;
    auto session = run_async(plan);
    ASSERT_TRUE(session.wait_for(5s));
    session.wait();
    EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
    EXPECT_EQ(NativeCondition::computes, 2U);
    EXPECT_EQ(NativeCondition::samples, 6U);
    EXPECT_EQ(NativeCondition::observed_thread, NativeCondition::compute_thread);
  }
}

// REQ: OPERATOR-079
// REQ: OPERATOR-086
TEST(Condition, LevelSamplesAgainOnlyAfterEachFullActivationRetirement) {
  reset_condition();
  NativeCondition::firing = ConditionFiring::kLevelTriggered;
  Graph graph{"level"};
  graph.op<NativeCondition>("condition");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  ASSERT_TRUE(session.wait_for(5s));
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
  EXPECT_EQ(NativeCondition::computes, 3U);
  EXPECT_EQ(NativeCondition::samples, 3U);
  EXPECT_EQ(NativeCondition::observed_thread, NativeCondition::compute_thread);
}

// REQ: OPERATOR-079
// REQ: OPERATOR-086
TEST(Condition, NativeErrorFailsWithoutFabricatingCompute) {
  reset_condition();
  NativeCondition::return_error = true;
  Graph graph{"error"};
  graph.op<NativeCondition>("condition");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  ASSERT_TRUE(session.wait_for(5s));
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  EXPECT_EQ(NativeCondition::computes, 0U);
  EXPECT_EQ(NativeCondition::samples, 1U);
}

// REQ: OPERATOR-079
// REQ: OPERATOR-086
TEST(Condition, InvalidOptionsAndSleepingWithoutExplicitPeriodReject) {
  reset_condition();
  for (const auto options :
       {ConditionOptions{.poll_period = 0ns, .invocation_budget = 500ms},
        ConditionOptions{.poll_period = -1ns, .invocation_budget = 500ms},
        ConditionOptions{.poll_period = 1ms, .invocation_budget = 0ns},
        ConditionOptions{
            .poll_period = 1ms, .invocation_budget = 500ms, .max_consecutive_overruns = 0},
        ConditionOptions{.invocation_budget = 500ms}}) {
    NativeCondition::options = options;
    Graph graph{"invalid-condition"};
    graph.op<NativeCondition>("condition");
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    auto plan = compile(graph);
    EXPECT_FALSE(plan.ok());
  }
}

// REQ: OPERATOR-086
// REQ: COMPILE-132
TEST(Condition, InvalidOptionsRejectEvenUnderExplicitBusyPlacement) {
  reset_condition();
  for (const auto options :
       {ConditionOptions{.poll_period = 0ns, .invocation_budget = 500ms},
        ConditionOptions{.poll_period = -1ns, .invocation_budget = 500ms},
        ConditionOptions{.poll_period = std::chrono::nanoseconds::max(),
                         .invocation_budget = 500ms},
        ConditionOptions{.invocation_budget = 0ns},
        ConditionOptions{.invocation_budget = -1ns},
        ConditionOptions{.invocation_budget = std::chrono::nanoseconds::max()},
        ConditionOptions{.invocation_budget = 500ms, .max_consecutive_overruns = 0}}) {
    NativeCondition::options = options;
    Graph graph{"invalid-busy-condition"};
    const auto op = graph.op<NativeCondition>("condition");
    graph.partition("worker").add(op);
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    CompileOptions placement;
    placement.deployment.bind_thread_placement("worker",
                                               ThreadPlacement{.wake_mode = WakeMode::kBusyPoll});
    EXPECT_FALSE(compile(graph, placement).ok());
  }
}

// REQ: OPERATOR-086
// REQ: COMPILE-132
TEST(Condition, OneDeclaredPeriodSupportsSleepingAndBusyPlansWithoutChangingTheRecord) {
  reset_condition();
  NativeCondition::firing = ConditionFiring::kLevelTriggered;
  const ConditionOptions declared = NativeCondition::options;
  Graph graph{"reusable-condition"};
  const auto op = graph.op<NativeCondition>("condition");
  graph.partition("worker").add(op);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  for (const auto mode : {WakeMode::kSleepingWaitset, WakeMode::kBusyPoll}) {
    SCOPED_TRACE(static_cast<unsigned>(mode));
    CompileOptions placement;
    placement.deployment.bind_thread_placement("worker", ThreadPlacement{.wake_mode = mode});
    const auto plan = compile(graph, placement);
    ASSERT_TRUE(plan.ok()) << plan.json();
    const auto state = detail::ExecutionPlanAccess::retain(plan);
    ASSERT_EQ(state->readiness.size(), 1U);
    if (!state->readiness.front().condition.has_value()) {
      FAIL() << "Missing declared Condition record";
    }
    EXPECT_EQ(state->readiness.front().condition->options, declared);
    NativeCondition::samples = 0;
    NativeCondition::computes = 0;
    auto session = run_async(plan);
    const bool joined = session.wait_for(5s);
    if (!joined)
      session.request_stop();
    session.wait();
    ASSERT_TRUE(joined);
    EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
    EXPECT_EQ(NativeCondition::computes, 3U);
    EXPECT_EQ(NativeCondition::samples, 3U);
    EXPECT_EQ(NativeCondition::observed_thread, NativeCondition::compute_thread);
  }
}

// REQ: OPERATOR-079
// REQ: OPERATOR-086
TEST(Condition, ChangedNativeMemberRejectsBeforeLifecycleAndEvaluation) {
  reset_condition();
  NativeCondition::firing = ConditionFiring::kLevelTriggered;
  Graph graph{"changed-method"};
  graph.op<NativeCondition>("condition");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  NativeCondition::alternate_method = true;
  auto session = run_async(plan);
  ASSERT_TRUE(session.wait_for(5s));
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  EXPECT_EQ(NativeCondition::samples, 0U);
  EXPECT_EQ(NativeCondition::computes, 0U);
  NativeCondition::alternate_method = false;
}

// REQ: OPERATOR-079
// REQ: OPERATOR-086
TEST(Condition, BusyPlacementAcceptsOmittedPeriodAndSamplesOnComputeThread) {
  reset_condition();
  NativeCondition::firing = ConditionFiring::kLevelTriggered;
  NativeCondition::options.poll_period.reset();
  Graph graph{"busy-condition"};
  auto op = graph.op<NativeCondition>("condition");
  graph.partition("worker").add(op);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  CompileOptions options;
  options.deployment.bind_thread_placement("worker",
                                           ThreadPlacement{.wake_mode = WakeMode::kBusyPoll});
  auto plan = compile(graph, options);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  ASSERT_TRUE(session.wait_for(5s));
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
  EXPECT_EQ(NativeCondition::samples, 3U);
  EXPECT_EQ(NativeCondition::observed_thread, NativeCondition::compute_thread);
}

class OverrunCondition final : public Operator<> {
 public:
  static inline std::atomic<unsigned> samples{};
  static inline std::atomic<unsigned> computes{};

  Contract contract() const override {
    return Contract{}.trigger(OnCondition{
        condition(
            "budgeted-ready",
            &OverrunCondition::ready,
            ConditionOptions{
                .poll_period = 1ms, .invocation_budget = 1ns, .max_consecutive_overruns = 3U}),
        ConditionFiring::kLevelTriggered});
  }
  expected<void, Error> compute(ExecutionContext&) override {
    ++computes;
    return {};
  }

 private:
  bool ready() const noexcept {
    ++samples;
    // Deliberately violate the evaluator's wall-time bound; this tests reporting after return,
    // not preemption or a CPU-time budget.
    std::this_thread::sleep_for(1ms);
    return false;
  }
};

// REQ: OPERATOR-086
TEST(Condition, BudgetFailureRetainsConditionOwnerAndWallTimeDetailAfterJoin) {
  OverrunCondition::samples = 0;
  OverrunCondition::computes = 0;
  Graph graph{"condition-budget"};
  graph.op<OverrunCondition>("budget-owner");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  const bool joined = session.wait_for(5s);
  if (!joined)
    session.request_stop();
  session.wait();
  ASSERT_TRUE(joined);
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  EXPECT_EQ(OverrunCondition::samples, 3U);
  EXPECT_EQ(OverrunCondition::computes, 0U);
  bool located{};
  for (const auto& diagnostic : session.diagnostics()) {
    if (diagnostic.service != "readiness_poll" || !diagnostic.detail)
      continue;
    located = true;
    EXPECT_EQ(diagnostic.detail->operator_path, "budget-owner");
    EXPECT_EQ(diagnostic.detail->error.code, ErrorCode::kTimeout);
    const auto& message = diagnostic.detail->error.message;
    EXPECT_NE(message.find("Condition 'budgeted-ready'"), std::string::npos);
    EXPECT_NE(message.find("wall-time"), std::string::npos);
    EXPECT_NE(message.find("elapsed_ns="), std::string::npos);
    EXPECT_NE(message.find("budget_ns=1"), std::string::npos);
    EXPECT_NE(message.find("consecutive_overruns=3"), std::string::npos);
    EXPECT_NE(message.find("limit=3"), std::string::npos);
  }
  EXPECT_TRUE(located);
}

class WaitingCondition final : public Operator<> {
 public:
  static inline std::mutex mutex;
  static inline std::condition_variable changed;
  static inline unsigned observations{};
  static inline ConditionOptions options{.poll_period = 1h, .invocation_budget = 500ms};
  Contract contract() const override {
    return Contract{}.trigger(OnCondition{condition("idle", &WaitingCondition::ready, options),
                                          ConditionFiring::kRisingEdge});
  }
  expected<void, Error> compute(ExecutionContext&) override {
    ADD_FAILURE() << "false condition must never fabricate compute";
    return {};
  }

 private:
  bool ready() const noexcept {
    const std::lock_guard lock(mutex);
    ++observations;
    changed.notify_all();
    return false;
  }
};

// REQ: OPERATOR-079
// REQ: OPERATOR-086
TEST(Condition, StopInterruptsLongSamplingDeadlineAfterFirstObservation) {
  WaitingCondition::observations = 0;
  WaitingCondition::options = ConditionOptions{.poll_period = 1h, .invocation_budget = 500ms};
  Graph graph{"sleeping-condition-stop"};
  graph.op<WaitingCondition>("condition");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  {
    std::unique_lock lock(WaitingCondition::mutex);
    ASSERT_TRUE(WaitingCondition::changed.wait_for(
        lock, 5s, [] { return WaitingCondition::observations == 1U; }));
  }
  session.request_stop();
  ASSERT_TRUE(session.wait_for(5s));
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kStopped);
  EXPECT_EQ(WaitingCondition::observations, 1U);
}

// A native Condition has a sampling deadline but no descriptor interest. Its owner must retain
// the normal timed/futex path rather than allocate an otherwise unused control eventfd.
// REQ: OPERATOR-079
// REQ: OPERATOR-086
// REQ: RUNTIME-106
TEST(Condition, SleepingConditionDoesNotAllocateExternalDescriptorWait) {
  WaitingCondition::observations = 0;
  WaitingCondition::options = ConditionOptions{.poll_period = 1h, .invocation_budget = 500ms};
  Graph graph{"condition-futex-wait"};
  graph.op<WaitingCondition>("condition");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto counters = std::make_shared<detail::RuntimePhaseCounters>();
  auto session = run_async(detail::RuntimeTestPlanAccess::with_phase_counters(plan, counters));
  bool observed{};
  {
    std::unique_lock lock{WaitingCondition::mutex};
    observed = WaitingCondition::changed.wait_for(
        lock, 5s, [] { return WaitingCondition::observations == 1U; });
  }
  session.request_stop();
  ASSERT_TRUE(session.wait_for(5s));
  session.wait();
  EXPECT_TRUE(observed);
  EXPECT_EQ(session.termination(), RunTermination::kStopped);
  EXPECT_EQ(WaitingCondition::observations, 1U);
  EXPECT_EQ(counters->snapshot()[detail::RuntimePhaseCounters::index(
                detail::RuntimePhaseCounter::kExternalWaitOwners)],
            0U);
}

// REQ: OPERATOR-079
// REQ: OPERATOR-086
TEST(Condition, ContinuouslyFalseBusyConditionStopsAfterNativeObservationWithoutCompute) {
  WaitingCondition::observations = 0;
  WaitingCondition::options = ConditionOptions{.invocation_budget = 500ms};
  Graph graph{"busy-condition-stop"};
  const auto op = graph.op<WaitingCondition>("condition");
  graph.partition("worker").add(op);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  CompileOptions options;
  options.deployment.bind_thread_placement("worker",
                                           ThreadPlacement{.wake_mode = WakeMode::kBusyPoll});
  const auto plan = compile(graph, options);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  bool observed{};
  {
    std::unique_lock lock{WaitingCondition::mutex};
    observed = WaitingCondition::changed.wait_for(
        lock, 5s, [] { return WaitingCondition::observations >= 1U; });
  }
  session.request_stop();
  const bool terminal = session.wait_for(5s);
  session.wait();
  EXPECT_TRUE(observed);
  EXPECT_TRUE(terminal);
  EXPECT_EQ(session.termination(), RunTermination::kStopped);
  EXPECT_GE(WaitingCondition::observations, 1U);
}

class ResourceCondition final : public Operator<> {
 public:
  static inline bool foreign_slot{};
  static inline std::thread::id compute_thread;
  void setup(OperatorSpec& spec) override {
    spec.resource(backend_, "backend");
    // Same name/type is insufficient: another setup's slot is not this operator's declaration.
    if (foreign_slot) {
      OperatorSpec other;
      other.resource(foreign_, "backend");
    }
  }
  Contract contract() const override {
    return Contract{}.trigger(
        OnCondition{condition("ready",
                              foreign_slot ? foreign_ : backend_,
                              &condition_test::Backend::ready,
                              ConditionOptions{.poll_period = 1ms, .invocation_budget = 500ms}),
                    ConditionFiring::kLevelTriggered});
  }
  expected<void, Error> compute(ExecutionContext& context) override {
    compute_thread = std::this_thread::get_id();
    context.request_completion();
    return {};
  }

 private:
  ResourceSlot<condition_test::Backend> backend_;
  ResourceSlot<condition_test::Backend> foreign_;
};

// REQ: OPERATOR-079
// REQ: OPERATOR-086
TEST(Condition, ResourceMemberUsesTheAdmittedNativeOwnerForEveryRun) {
  ResourceCondition::foreign_slot = false;
  Graph graph{"resource-condition"};
  auto op = graph.op<ResourceCondition>("consumer");
  auto selected = select_resource<condition_test::Backend>(op, "backend");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  for (unsigned iteration = 0; iteration < 2U; ++iteration) {
    auto backend = std::make_shared<condition_test::Backend>();
    const std::weak_ptr<condition_test::Backend> weak = backend;
    RunBindings bindings;
    ASSERT_TRUE(bind_resource(bindings, selected, backend));
    auto session = run_async(plan, std::move(bindings));
    ASSERT_TRUE(session.wait_for(5s));
    session.wait();
    EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
    EXPECT_EQ(backend->samples, 1U);
    EXPECT_EQ(backend->observed_thread, ResourceCondition::compute_thread);
    EXPECT_FALSE(backend->in_use());
    backend.reset();
    EXPECT_TRUE(weak.expired());
  }
}

// REQ: OPERATOR-079
// REQ: OPERATOR-086
TEST(Condition, ResourceMemberRejectsUnrelatedSlotWithIdenticalNameAndType) {
  ResourceCondition::foreign_slot = true;
  Graph graph{"foreign-resource-condition"};
  graph.op<ResourceCondition>("consumer");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  EXPECT_FALSE(compile(graph).ok());
  ResourceCondition::foreign_slot = false;
}
// REQ: OPERATOR-079
// REQ: OPERATOR-086
// REQ: OPERATOR-086
// REQ: RUNTIME-108
TEST(Condition, CrossedSpinSourceRejectsBeforeCallbacksWithoutAConditionAlias) {
  reset_condition();
  Graph graph{"crossed-condition-spin"};
  graph.op<NativeCondition>("condition");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto state =
      std::make_shared<detail::ExecutionPlanState>(*detail::ExecutionPlanAccess::retain(plan));
  ASSERT_EQ(state->readiness.size(), 1U);
  // Source3 remains Spin; a Condition payload and trigger cannot give it Condition meaning.
  state->readiness.front().kind = ReadinessSourceKind::kSpin;
  auto legacy = detail::ExecutionPlanAccess::make(std::move(state));
  auto session = run_async(legacy);
  ASSERT_TRUE(session.wait_for(5s));
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  EXPECT_EQ(NativeCondition::samples, 0U);
  EXPECT_EQ(NativeCondition::computes, 0U);
  const auto rendered = format_diagnostics(session.diagnostics(), {});
  EXPECT_NE(rendered.find("RUNTIME_OPERATOR_REPLAY_MISMATCH"), std::string::npos) << rendered;
}

// A shipped Spin declaration has no Condition evaluator or sampling policy.
class LegacySpin final : public Operator<> {
 public:
  static inline std::atomic<unsigned> configured{};
  static inline std::atomic<unsigned> started{};
  static inline std::atomic<unsigned> computed{};

  void setup(OperatorSpec& spec) override {
    spec.spin_source(source_, "activation").capacity(1U);
    spec.lifecycle().stage(LifecycleStage::kConfigure, &LegacySpin::configure);
  }
  Contract contract() const override { return Contract{}.trigger(OnSpin{.event = source_}); }
  void start() override { ++started; }
  expected<void, Error> compute(ExecutionContext&) override {
    ++computed;
    return {};
  }

 private:
  LifecycleStatus configure(LifecycleContext&) noexcept {
    ++configured;
    return LifecycleStatus::kOk;
  }
  SpinSource source_;
};

ExecutionPlan legacy_spin_plan(std::optional<WakeMode> wake) {
  LegacySpin::configured = 0U;
  LegacySpin::started = 0U;
  LegacySpin::computed = 0U;
  Graph graph{"legacy-spin"};
  const auto op = graph.op<LegacySpin>("spin");
  graph.partition("owner").add(op);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  CompileOptions options;
  if (wake.has_value()) {
    options.deployment.bind_thread_placement("owner", ThreadPlacement{.wake_mode = *wake});
  }
  return compile(graph, std::move(options));
}

void expect_spin_cold_failure(const ExecutionPlan& plan, std::string_view token) {
  auto session = run_async(plan);
  const bool joined = session.wait_for(5s);
  if (!joined)
    session.request_stop();
  session.wait();
  EXPECT_TRUE(joined);
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  const auto rendered = format_diagnostics(session.diagnostics(), {});
  EXPECT_NE(rendered.find(token), std::string::npos) << rendered;
  EXPECT_EQ(LegacySpin::configured, 0U);
  EXPECT_EQ(LegacySpin::started, 0U);
  EXPECT_EQ(LegacySpin::computed, 0U);
}

// REQ: RUNTIME-108
TEST(SpinCompatibility, PreservesWireIdentityAndFailsUnboundBeforeCallbacks) {
  const auto plan = legacy_spin_plan(WakeMode::kBusyPoll);
  ASSERT_TRUE(plan.ok()) << plan.json();
  ASSERT_EQ(plan.readiness().size(), 1U);
  const auto& source = plan.readiness().front();
  EXPECT_EQ(source.kind, ReadinessSourceKind::kSpin);
  EXPECT_EQ(static_cast<std::uint8_t>(source.kind), 3U);
  EXPECT_EQ(source.accepted_capacity, 1U);
  EXPECT_TRUE(source.referenced);
  EXPECT_TRUE(source.materialized);
  EXPECT_FALSE(source.condition.has_value());
  EXPECT_EQ(source.binding.family, ReadinessBindingFamily::kNone);
  EXPECT_TRUE(source.resolved_clock.valid());
  ASSERT_EQ(plan.temporal_triggers().size(), 1U);
  const auto& trigger = plan.temporal_triggers().front();
  EXPECT_EQ(trigger.kind, TemporalRecordTriggerKind::kSpin);
  EXPECT_EQ(static_cast<std::uint8_t>(trigger.kind), 6U);
  EXPECT_EQ(trigger.readiness_source, source.source_id);
  EXPECT_EQ(trigger.reference_clock, source.resolved_clock);
  expect_spin_cold_failure(plan, "RUNTIME_READINESS_BINDING_UNAVAILABLE");
}

// REQ: COMPILE-133
// REQ: EXPECTED-038
// REQ: EXPECTED-037
TEST(SpinCompatibility, MissingOrSleepingPlacementKeepsShippedDiagnostic) {
  for (const auto wake :
       {std::optional<WakeMode>{}, std::optional<WakeMode>{WakeMode::kSleepingWaitset}}) {
    const auto plan = legacy_spin_plan(wake);
    EXPECT_FALSE(plan.ok());
    EXPECT_NE(plan.json().find("SPIN_UNPLACED"), std::string_view::npos) << plan.json();
    EXPECT_EQ(LegacySpin::configured, 0U);
    EXPECT_EQ(LegacySpin::started, 0U);
    EXPECT_EQ(LegacySpin::computed, 0U);
  }
}

// REQ: RUNTIME-108
TEST(SpinCompatibility, UnknownAndCrossedFamiliesRejectBeforeBackendAdmission) {
  const auto plan = legacy_spin_plan(WakeMode::kBusyPoll);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto valid = detail::ExecutionPlanAccess::retain(plan);
  ASSERT_EQ(valid->readiness.size(), 1U);
  ASSERT_EQ(valid->temporal_triggers.size(), 1U);
  struct Mutation {
    const char* name;
    void (*apply)(detail::ExecutionPlanState&);
  };
  const std::array mutations{
      Mutation{"unknown source",
               [](detail::ExecutionPlanState& state) {
                 state.readiness.front().kind = test::enum_from_underlying<ReadinessSourceKind>(
                     std::numeric_limits<std::uint8_t>::max());
               }},
      Mutation{"unknown trigger",
               [](detail::ExecutionPlanState& state) {
                 state.temporal_triggers.front().kind =
                     test::enum_from_underlying<TemporalRecordTriggerKind>(
                         std::numeric_limits<std::uint8_t>::max());
               }},
      Mutation{"readable trigger for Spin",
               [](detail::ExecutionPlanState& state) {
                 state.temporal_triggers.front().kind = TemporalRecordTriggerKind::kReadable;
               }},
      Mutation{"notification trigger for Spin",
               [](detail::ExecutionPlanState& state) {
                 state.temporal_triggers.front().kind = TemporalRecordTriggerKind::kNotified;
               }},
      Mutation{"doorbell trigger for Spin",
               [](detail::ExecutionPlanState& state) {
                 state.temporal_triggers.front().kind = TemporalRecordTriggerKind::kDoorbell;
               }},
      Mutation{"Condition trigger for Spin",
               [](detail::ExecutionPlanState& state) {
                 state.temporal_triggers.front().kind = TemporalRecordTriggerKind::kCondition;
               }},
      Mutation{"readable source for Spin trigger",
               [](detail::ExecutionPlanState& state) {
                 state.readiness.front().kind = ReadinessSourceKind::kReadable;
               }},
      Mutation{"Condition payload on Spin",
               [](detail::ExecutionPlanState& state) {
                 state.readiness.front().condition = ConditionRecord{
                     .name = "forged", .options = {.poll_period = 1ms, .invocation_budget = 500ms}};
               }},
      Mutation{"Condition binding on Spin",
               [](detail::ExecutionPlanState& state) {
                 state.readiness.front().binding.family = ReadinessBindingFamily::kCondition;
               }},
  };
  for (const auto& mutation : mutations) {
    SCOPED_TRACE(mutation.name);
    auto changed = std::make_shared<detail::ExecutionPlanState>(*valid);
    mutation.apply(*changed);
    const auto malformed = detail::ExecutionPlanAccess::make(std::move(changed));
    // The unavailable-backend diagnostic from the genuine control must not mask corruption.
    expect_spin_cold_failure(malformed, "RUNTIME_OPERATOR_REPLAY_MISMATCH");
  }
}

// REQ: OPERATOR-086
// REQ: RUNTIME-108
TEST(Condition, MissingPayloadAndOrphanConditionFamilyRejectBeforeEvaluation) {
  reset_condition();
  Graph graph{"condition-closed-shape"};
  graph.op<NativeCondition>("condition");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto valid = detail::ExecutionPlanAccess::retain(plan);
  ASSERT_EQ(valid->readiness.size(), 1U);
  ASSERT_TRUE(valid->readiness.front().condition.has_value());
  for (unsigned mutation = 0U; mutation < 3U; ++mutation) {
    SCOPED_TRACE(mutation);
    auto changed = std::make_shared<detail::ExecutionPlanState>(*valid);
    auto& source = changed->readiness.front();
    if (mutation == 0U) {
      source.condition.reset();
    } else if (mutation == 1U) {
      source.binding.family = ReadinessBindingFamily::kNone;
    } else {
      source.kind = ReadinessSourceKind::kReadable;
      source.condition.reset();
    }
    const auto malformed = detail::ExecutionPlanAccess::make(std::move(changed));
    auto session = run_async(malformed);
    const bool joined = session.wait_for(5s);
    if (!joined)
      session.request_stop();
    session.wait();
    EXPECT_TRUE(joined);
    EXPECT_EQ(session.termination(), RunTermination::kFailed);
    EXPECT_EQ(NativeCondition::samples, 0U);
    EXPECT_EQ(NativeCondition::computes, 0U);
    const auto rendered = format_diagnostics(session.diagnostics(), {});
    EXPECT_NE(rendered.find("RUNTIME_OPERATOR_REPLAY_MISMATCH"), std::string::npos) << rendered;
  }
}

class PlacementCondition final : public Operator<> {
 public:
  explicit PlacementCondition(ConditionOptions options) : options_(options) {}
  void setup(OperatorSpec&) override {}
  bool ready() const noexcept { return false; }
  Contract contract() const override {
    return Contract{}.trigger(OnCondition{condition("ready", &PlacementCondition::ready, options_),
                                          ConditionFiring::kLevelTriggered});
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }

 private:
  ConditionOptions options_;
};

class ClockDiagnosticCondition final : public Operator<> {
 public:
  ClockDiagnosticCondition(ClockKey clock, bool collision)
      : clock_(std::move(clock)), collision_(collision) {}
  void setup(OperatorSpec& spec) override {
    if (collision_)
      spec.notification_source(other_, "ready").capacity(1U).clock(clock_);
  }
  bool ready() const noexcept { return false; }
  Contract contract() const override {
    return Contract{}.trigger(
        OnCondition{condition("ready",
                              &ClockDiagnosticCondition::ready,
                              {.poll_period = 1ms, .invocation_budget = 500ms}),
                    ConditionFiring::kLevelTriggered,
                    clock_});
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }

 private:
  ClockKey clock_;
  bool collision_{};
  NotificationSource other_;
};

class AutomaticClockCondition final : public Operator<> {
 public:
  static inline std::atomic<unsigned> constructed{};
  static inline std::atomic<unsigned> contracts{};
  static inline std::atomic<unsigned> computes{};

  AutomaticClockCondition() { ++constructed; }
  void setup(OperatorSpec& spec) override {
    spec.lifecycle().stage(LifecycleStage::kConfigure, &AutomaticClockCondition::configure);
  }
  Contract contract() const override {
    ++contracts;
    return Contract{}.trigger(
        OnCondition{condition("ready",
                              &AutomaticClockCondition::ready,
                              {.poll_period = 1ms, .invocation_budget = 500ms}),
                    ConditionFiring::kLevelTriggered});
  }
  expected<void, Error> compute(ExecutionContext& context) override {
    ++computes;
    context.request_completion();
    return {};
  }

 private:
  LifecycleStatus configure(LifecycleContext&) noexcept {
    configured_ = true;
    return LifecycleStatus::kOk;
  }
  bool ready() const noexcept { return configured_; }
  bool configured_{};
};

// REQ: COMPILE-138
TEST(Condition, DefaultClockAfterReplayRetainsOneOwnedClockAndFreshReceivers) {
  ExecutionPlan plan;
  {
    Graph graph{"automatic-condition-clock"};
    graph.op<AutomaticClockCondition>("condition");
    AutomaticClockCondition::constructed = 0U;
    AutomaticClockCondition::contracts = 0U;
    AutomaticClockCondition::computes = 0U;
    plan = compile(graph);
    ASSERT_TRUE(plan.ok()) << plan.json();
    EXPECT_EQ(AutomaticClockCondition::constructed.load(), 1U);
    EXPECT_EQ(AutomaticClockCondition::contracts.load(), 1U);
    EXPECT_TRUE(graph.view().clocks().empty());
    EXPECT_TRUE(graph.default_clock().is_default());
    const auto repeated = compile(graph);
    ASSERT_TRUE(repeated.ok()) << repeated.json();
    EXPECT_EQ(plan.digest(), repeated.digest());
    EXPECT_EQ(AutomaticClockCondition::constructed.load(), 2U);
    EXPECT_EQ(AutomaticClockCondition::contracts.load(), 2U);
    EXPECT_TRUE(graph.view().clocks().empty());
  }
  // The second lowering replaces the snapshot; it must not append a duplicate clock or source.
  const auto clocks = plan.clock_catalog();
  ASSERT_EQ(clocks.clocks.size(), 1U);
  EXPECT_EQ(clocks.clocks.front().origin, ClockOrigin::kCoreSynthesized);
  EXPECT_TRUE(clocks.clocks.front().is_default);
  ASSERT_EQ(plan.readiness().size(), 1U);
  const auto& source = plan.readiness().front();
  EXPECT_EQ(source.kind, ReadinessSourceKind::kCondition);
  EXPECT_EQ(source.resolved_clock, clocks.clocks.front().id);
  ASSERT_EQ(plan.temporal_triggers().size(), 1U);
  EXPECT_EQ(plan.temporal_triggers().front().reference_clock, source.resolved_clock);
  for (unsigned run = 0U; run < 2U; ++run) {
    const auto prior_constructions = AutomaticClockCondition::constructed.load();
    auto session = run_async(plan);
    const bool completed = session.wait_for(5s);
    if (!completed)
      session.request_stop();
    session.wait();
    EXPECT_TRUE(completed);
    EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
    EXPECT_TRUE(session.diagnostics().empty());
    // Only the freshly materialized receiver runs Configure and can report readiness.
    EXPECT_EQ(AutomaticClockCondition::constructed.load(), prior_constructions + 1U);
    EXPECT_EQ(AutomaticClockCondition::computes.load(), run + 1U);
  }
}

// REQ: COMPILE-138
TEST(Condition, DefaultClockRespectsExplicitNamedAuthoredAndStrictPolicies) {
  for (const unsigned mode : {0U, 1U, 2U, 3U, 4U}) {
    SCOPED_TRACE(mode);
    Graph graph{"condition-clock-policy"};
    const auto op = graph.op<ClockDiagnosticCondition>(
        "condition", mode == 1U ? ClockKey::named("missing") : ClockKey{}, false);
    CompileOptions options;
    if (mode == 0U)
      options.require_explicit_clock = true;
    if (mode == 2U)
      (void)graph.add_clock<RealtimeClock>("unselected");
    if (mode == 3U)
      options.profile = Profile::kRealTime;
    if (mode == 4U)
      graph.region("strict").add(op).profile(Profile::kRealTime);
    const auto plan = compile(graph, options);
    EXPECT_FALSE(plan.ok()) << plan.json();
    for (const auto& clock : plan.clock_catalog().clocks)
      EXPECT_NE(clock.origin, ClockOrigin::kCoreSynthesized);
    const auto diagnostic = std::ranges::find_if(plan.diagnostics(), [](const auto& row) {
      return row.token == "TEMPORAL_TRIGGER_SOURCE_UNRESOLVED" && row.detail &&
             row.detail->operator_path == "condition";
    });
    ASSERT_NE(diagnostic, plan.diagnostics().end()) << plan.json();
    const auto& detail = diagnostic->detail;
    if (!detail) {
      FAIL() << plan.json();
    }
    EXPECT_EQ(detail->error.code, ErrorCode::kNotFound);
    EXPECT_NE(detail->error.message.find("CONDITION_CLOCK_UNRESOLVED"), std::string::npos);
  }
}

// REQ: COMPILE-132
TEST(Condition, UnresolvedTriggerDistinguishesClockAndNameCollisionWithOwnerContext) {
  for (const unsigned mode : {0U, 1U, 2U}) {
    SCOPED_TRACE(mode);
    Graph graph{"condition-trigger-context"};
    const auto clock = graph.add_clock<RealtimeClock>("present");
    graph.op<ClockDiagnosticCondition>("first", clock, false);
    graph.op<ClockDiagnosticCondition>("second",
                                       mode == 2U   ? clock
                                       : mode == 1U ? ClockKey{}
                                                    : ClockKey::named("missing"),
                                       mode == 2U);
    // Key assertion: the same Condition name on another owner is valid; only second is rejected.
    const auto plan = compile(graph);
    ASSERT_FALSE(plan.ok());
    const auto diagnostic = std::ranges::find_if(plan.diagnostics(), [](const auto& row) {
      return row.token == "TEMPORAL_TRIGGER_SOURCE_UNRESOLVED";
    });
    ASSERT_NE(diagnostic, plan.diagnostics().end());
    ASSERT_TRUE(diagnostic->detail);
    EXPECT_EQ(diagnostic->detail->operator_path, "second");
    EXPECT_EQ(diagnostic->detail->error.code,
              mode == 2U ? ErrorCode::kDuplicateName : ErrorCode::kNotFound);
    for (const auto field :
         {"condition=ready",
          "required=",
          "provided=",
          "remedy=",
          mode == 2U ? "CONDITION_NAME_COLLISION" : "CONDITION_CLOCK_UNRESOLVED"})
      EXPECT_NE(diagnostic->detail->error.message.find(field), std::string::npos) << field;
  }
}

// REQ: COMPILE-132
TEST(Condition, PlacementFailureDistinguishesMissingLaneFromMissingSleepingPeriod) {
  for (const bool rejected_lane : {false, true}) {
    Graph graph{"condition-placement-context"};
    const auto first = graph.op<PlacementCondition>(
        "first", ConditionOptions{.poll_period = 1ms, .invocation_budget = 500ms});
    const auto second =
        graph.op<PlacementCondition>("second", ConditionOptions{.invocation_budget = 500ms});
    graph.partition("first-owner").add(first);
    graph.partition("second-owner").add(second);
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    CompileOptions options;
    options.deployment.bind_thread_placement(
        "first-owner", ThreadPlacement{.wake_mode = WakeMode::kSleepingWaitset});
    options.deployment.bind_thread_placement(
        "second-owner",
        ThreadPlacement{.wake_mode = rejected_lane ? static_cast<WakeMode>(255U)
                                                   : WakeMode::kSleepingWaitset});
    const auto plan = compile(graph, options);
    EXPECT_FALSE(plan.ok());
    const auto found = std::ranges::find_if(plan.diagnostics(), [](const auto& diagnostic) {
      return diagnostic.token == "CONDITION_POLL_PLACEMENT_INVALID" && diagnostic.detail &&
             diagnostic.detail->operator_path == "second";
    });
    ASSERT_NE(found, plan.diagnostics().end()) << plan.json();
    EXPECT_EQ(found->detail->error.code,
              rejected_lane ? ErrorCode::kNotFound : ErrorCode::kInvalidArgument);
    EXPECT_NE(found->detail->error.message.find(rejected_lane ? "CONDITION_EXECUTION_LANE_REQUIRED"
                                                              : "CONDITION_POLL_PERIOD_REQUIRED"),
              std::string::npos);
    for (const auto field : {"condition=ready", "required=", "provided=", "remedy="})
      EXPECT_NE(found->detail->error.message.find(field), std::string::npos) << field;
  }
}

// REQ: OPERATOR-086
TEST(Condition, InvalidOptionNamesTheConditionAndRejectedField) {
  for (const bool period : {false, true}) {
    Graph graph{"condition-option-context"};
    graph.op<PlacementCondition>("second",
                                 ConditionOptions{.poll_period = period ? 0ns : 1ms,
                                                  .invocation_budget = period ? 500ms : 0ns});
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    const auto plan = compile(graph);
    EXPECT_FALSE(plan.ok());
    const auto rendered = format_diagnostics(plan.diagnostics(), {});
    for (const auto field : {"CONDITION_OPTIONS_INVALID",
                             "condition=ready",
                             period ? "field=poll_period" : "field=invocation_budget"})
      EXPECT_NE(rendered.find(field), std::string::npos) << rendered;
  }
}

// Cold tests intentionally use a host function with the exact signature. Only CUDA startup
// resolves executable device entry points; graph composition never launches or queries CUDA.
void cold_cuda_condition(CUDAConditionResult*) {}

// REQ: OPERATOR-095
TEST(Condition, CUDAKernelBindingPreservesTheResultOnlyPublicAPI) {
  auto binding = bind_condition(&cold_cuda_condition);
  auto ready = condition("cuda-ready", binding, ConditionOptions{});
  EXPECT_EQ(ready.name(), "cuda-ready");
  EXPECT_EQ(ready.options().invocation_budget.count(), 0);
  EXPECT_EQ(ready.options().max_consecutive_overruns, 3U);
  EXPECT_NO_THROW(Contract{}.trigger(OnCondition{ready, ConditionFiring::kLevelTriggered}));
  EXPECT_THROW(static_cast<void>(condition("invalid", bind_condition(nullptr))), RuntimeError);
}

// REQ: OPERATOR-095
TEST(Condition, CUDAOptionsRejectHostBudgetsAndEdgeFiring) {
  const auto kernel = bind_condition(&cold_cuda_condition);
  auto valid = [&](ConditionOptions options, ConditionFiring firing) {
    return detail::valid_condition_record(
        detail::condition_record(condition("cuda-ready", kernel, options), firing));
  };
  EXPECT_FALSE(valid(ConditionOptions{.invocation_budget = 1us}, ConditionFiring::kLevelTriggered));
  EXPECT_TRUE(valid(ConditionOptions{}, ConditionFiring::kLevelTriggered));
  for (const auto limit : {0U, 1U, 2U, 4U}) {
    EXPECT_FALSE(valid(ConditionOptions{.max_consecutive_overruns = limit},
                       ConditionFiring::kLevelTriggered));
  }
  EXPECT_FALSE(valid(ConditionOptions{}, ConditionFiring::kRisingEdge));
}

}  // namespace
}  // namespace holoscan
