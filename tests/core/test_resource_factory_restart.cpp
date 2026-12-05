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
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <holoscan/core/condition.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/lifecycle_control.hpp>
#include <holoscan/core/parameter_control.hpp>
#include <holoscan/core/parameter_schema.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include "runtime/runtime_callback_context.hpp"

namespace holoscan::resource_restart_test {
using namespace std::chrono_literals;

enum class Mode { kDiscoverFailure, kCleanupFailure, kSequentialArmFailure, kRestoreFailure };
enum class Kind { kCreate, kUser, kRelease };
struct Event {
  Kind kind{};
  std::int32_t identity{};
  LifecycleStage stage{};
  LifecycleTransitionPhase phase{};
  std::int32_t scope_value{};
  std::int32_t created_value{};
  unsigned serial{};
  bool leased{};
};
class Device;
struct Probe {
  Mode mode{};
  std::atomic_bool fail_arm{};
  std::array<std::atomic<unsigned>, 2> computes{};
  std::mutex mutex;
  std::condition_variable changed;
  std::array<Event, 128> events{};
  std::size_t size{};
  bool overflow{};
  unsigned next_serial{};
  std::array<std::weak_ptr<Device>, 16> owners{};

  void record(Event event) noexcept {
    const std::lock_guard lock(mutex);
    if (size == events.size())
      overflow = true;
    else
      events[size++] = event;
    changed.notify_all();
  }
  std::vector<Event> snapshot() {
    const std::lock_guard lock(mutex);
    return {events.begin(), events.begin() + size};
  }
  bool wait_for_compute(unsigned count) {
    std::unique_lock lock(mutex);
    return changed.wait_for(lock, 5s, [&] {
      return computes[0].load() != 0U && (count == 1U || computes[1].load() != 0U);
    });
  }
};
class Device final : public NativeResource {
 public:
  Device(std::shared_ptr<Probe> state, std::int32_t identity, std::int32_t value, unsigned serial,
         LifecycleTransitionPhase phase)
      : probe(std::move(state)),
        identity(identity),
        value(value),
        serial(serial),
        created_phase(phase) {}
  bool ready() const noexcept {
    return !closed.load() && probe->computes[identity - 1].load() == 0U;
  }
  std::shared_ptr<Probe> probe;
  std::int32_t identity;
  std::int32_t value;
  unsigned serial;
  LifecycleTransitionPhase created_phase;
  std::atomic_bool closed{};
};
}  // namespace holoscan::resource_restart_test

namespace holoscan {
template <>
struct ResourceTraits<resource_restart_test::Device> {
  static constexpr std::string_view name = "holoscan.test.resource_restart.Device.v1";
};
namespace {
using namespace std::chrono_literals;
using namespace resource_restart_test;

struct RestartFactoryParams {
  std::int32_t identity{1};
  std::int32_t value{7};
};
HOLOSCAN_PARAM_SCHEMA(
    RestartFactoryParams, param_schema("holoscan.test.RestartFactoryParams", 1),
    field<&RestartFactoryParams::identity>("identity"),
    field<&RestartFactoryParams::value>("value").lifecycle_mutable(LifecycleStage::kConfigure));

std::shared_ptr<Probe>& active_restart_probe() {
  static std::shared_ptr<Probe> probe;
  return probe;
}
expected<std::shared_ptr<Device>, Error> create_restart_device(LifecycleContext& context) {
  const auto& params = context.params<RestartFactoryParams>();
  auto probe = active_restart_probe();
  unsigned serial{};
  {
    const std::lock_guard lock(probe->mutex);
    serial = ++probe->next_serial;
  }
  auto owner = std::make_shared<Device>(
      probe, params.identity, params.value, serial, context.transition_phase());
  if (serial >= probe->owners.size())
    return make_unexpected(Error{ErrorCode::kResourceExhausted, "fixture owner capacity"});
  {
    const std::lock_guard lock(probe->mutex);
    probe->owners[serial] = owner;
  }
  probe->record({Kind::kCreate,
                 params.identity,
                 detail::runtime_callback_identity().lifecycle_stage,
                 context.transition_phase(),
                 params.value,
                 params.value,
                 serial,
                 false});
  return owner;
}
expected<void, Error> release_restart_device(Device& owner) noexcept {
  auto& probe = *owner.probe;
  const auto callback = detail::runtime_callback_identity();
  // release(T&) has no public lifecycle Parameter accessor. Its recorded scope_value is absent;
  // user Release below observes LifecycleContext directly, independently of T's creation value.
  probe.record({Kind::kRelease,
                owner.identity,
                callback.lifecycle_stage,
                callback.lifecycle_phase,
                -1,
                owner.value,
                owner.serial,
                owner.in_use()});
  if (probe.mode == Mode::kCleanupFailure &&
      owner.created_phase == LifecycleTransitionPhase::kRestartForward && owner.identity == 2)
    return make_unexpected(Error{ErrorCode::kNotReady, "candidate native release failure"});
  owner.closed.store(true);
  return {};
}

class RestartFactoryOperator final : public Operator<RestartFactoryParams> {
 public:
  explicit RestartFactoryOperator(std::shared_ptr<Probe> probe) : probe_(std::move(probe)) {}
  void setup(OperatorSpec& spec) override {
    spec.resource(resource_,
                  "device",
                  BindingSupply::kOperator,
                  ResourceFactory<Device>{
                      create_restart_device, release_restart_device, LifecycleStage::kConfigure});
    spec.lifecycle()
        .stage(LifecycleStage::kConfigure, &RestartFactoryOperator::stage)
        .stage(LifecycleStage::kDiscover, &RestartFactoryOperator::stage)
        .stage(LifecycleStage::kAllocate, &RestartFactoryOperator::stage)
        .stage(LifecycleStage::kWarmUp, &RestartFactoryOperator::stage)
        .stage(LifecycleStage::kArm, &RestartFactoryOperator::stage)
        .stage(LifecycleStage::kStart, &RestartFactoryOperator::stage)
        .stage(LifecycleStage::kStop, &RestartFactoryOperator::stage)
        .stage(LifecycleStage::kRelease, &RestartFactoryOperator::stage);
  }
  Contract contract() const override {
    return Contract{}.trigger(
        OnCondition{condition("ready",
                              resource_,
                              &Device::ready,
                              ConditionOptions{.poll_period = 1ms, .invocation_budget = 500ms}),
                    ConditionFiring::kLevelTriggered});
  }
  expected<void, Error> compute(ExecutionContext& context) override {
    const std::lock_guard lock(probe_->mutex);
    ++probe_->computes[context.params<RestartFactoryParams>().identity - 1];
    probe_->changed.notify_all();
    return {};
  }

 private:
  LifecycleStatus stage(LifecycleContext& context) noexcept {
    const auto& value = context.params<RestartFactoryParams>();
    auto selected = context.resource(resource_);
    if (!selected)
      return LifecycleStatus::kFatalFailure;
    if (!*selected) {
      // A completed rollback can already have released this attempt before final shutdown.
      const auto current_stage = detail::runtime_callback_identity().lifecycle_stage;
      return current_stage == LifecycleStage::kStop || current_stage == LifecycleStage::kRelease
                 ? LifecycleStatus::kOk
                 : LifecycleStatus::kFatalFailure;
    }
    owner_ = *selected;
    probe_->record({Kind::kUser,
                    value.identity,
                    detail::runtime_callback_identity().lifecycle_stage,
                    context.transition_phase(),
                    value.value,
                    owner_->value,
                    owner_->serial,
                    owner_->in_use()});
    if (context.transition_phase() == LifecycleTransitionPhase::kRestartForward) {
      if (probe_->mode != Mode::kSequentialArmFailure &&
          detail::runtime_callback_identity().lifecycle_stage == LifecycleStage::kDiscover &&
          value.identity == 2) {
        context.report_error(ErrorCode::kFailure, "candidate Discover failure");
        return LifecycleStatus::kFatalFailure;
      }
      if (detail::runtime_callback_identity().lifecycle_stage == LifecycleStage::kArm &&
          probe_->fail_arm.exchange(false)) {
        context.report_error(ErrorCode::kFailure, "second Arm failure");
        return LifecycleStatus::kFatalFailure;
      }
    }
    if (probe_->mode == Mode::kRestoreFailure && value.identity == 2 &&
        context.transition_phase() == LifecycleTransitionPhase::kRestoreOld &&
        detail::runtime_callback_identity().lifecycle_stage == LifecycleStage::kWarmUp) {
      context.report_error(ErrorCode::kFailure, "old restoration WarmUp failure");
      return LifecycleStatus::kFatalFailure;
    }
    return LifecycleStatus::kOk;
  }
  std::shared_ptr<Probe> probe_;
  std::shared_ptr<Device> owner_;
  ResourceSlot<Device> resource_;
};

class ResourceFactoryRestart : public ::testing::Test {
 protected:
  void SetUp() override { active_restart_probe() = probe_ = std::make_shared<Probe>(); }
  void TearDown() override {
    stop();
    EXPECT_FALSE(probe_->overflow);
    active_restart_probe().reset();
  }
  void stop() {
    if (!session_)
      return;
    session_->request_stop();
    EXPECT_TRUE(session_->wait_for(5s));
    session_->wait();
  }
  bool start(Mode mode, unsigned count = 2U) {
    probe_->mode = mode;
    Graph graph{"native-factory-restart"};
    auto first = graph.op<RestartFactoryOperator>("first", probe_);
    first.set_params(RestartFactoryParams{1, 7});
    graph.partition("first").add(first);
    graph.lifecycle().allow_self_restart(first).allow_external_restart(first);
    if (count == 2U) {
      auto second = graph.op<RestartFactoryOperator>("second", probe_);
      second.set_params(RestartFactoryParams{2, 7});
      graph.partition("second").add(second);
      graph.lifecycle().before(first, second, LifecycleStage::kConfigure);
    }
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    CompileOptions options;
    options.parameters.runtime_updates = ParamRuntimeUpdatePolicy::kEnabledIfAdmitted;
    options.lifecycle_transactions = LifecycleTransactionOptions{.max_pending_requests = 8U,
                                                                 .max_pending_transactions = 8U,
                                                                 .max_receipts = 16U,
                                                                 .max_fenced_operators = 16U,
                                                                 .max_candidate_generations = 16U,
                                                                 .max_events = 128U,
                                                                 .max_audit_records = 32U,
                                                                 .max_quiesce_records = 32U,
                                                                 .max_rollback_records = 64U};
    plan_ = compile(graph, options);
    if (!plan_.ok()) {
      ADD_FAILURE() << plan_.json();
      return false;
    }
    session_.emplace(run_async(plan_));
    return probe_->wait_for_compute(count);
  }
  std::optional<ParamUpdateResult> update() {
    if (!session_.has_value()) {
      ADD_FAILURE() << "Missing session for parameter update";
      return {};
    }
    auto control = session_->parameter_control({.origin = ParamControlOrigin::kLocalApplication,
                                                .permissions = ParamPermission::kRead |
                                                               ParamPermission::kUpdate |
                                                               ParamPermission::kAwait});
    if (!control) {
      ADD_FAILURE() << "parameter control";
      return {};
    }
    std::vector<ParamPatch> patches;
    for (const auto& field : plan_.parameter_fields()) {
      if (field.canonical_name != "value")
        continue;
      auto owner = session_->operator_ref(field.owner);
      if (!owner) {
        ADD_FAILURE() << "run owner";
        return {};
      }
      patches.push_back({.target = {.operator_instance = *owner, .field = field.field},
                         .value = ParamValue::from(std::int32_t{42})});
      break;  // One same-operator batch; the declared Configure dependency includes the peer.
    }
    auto accepted = control->submit(patches);
    if (!accepted.committed) {
      ADD_FAILURE() << "update rejected";
      return {};
    }
    auto terminal = control->await(accepted.update_sequence, 5s);
    if (!terminal) {
      ADD_FAILURE() << "update did not terminate";
      return {};
    }
    return *terminal;
  }
  std::shared_ptr<Probe> probe_;
  ExecutionPlan plan_;
  std::optional<RunSession> session_;
};

// REQ: OPERATOR-087
TEST_F(ResourceFactoryRestart, EveryCandidateClosesBeforeAnyOldFactoryOrCallback) {
  ASSERT_TRUE(start(Mode::kDiscoverFailure));
  auto result = update();
  if (!result.has_value()) {
    FAIL() << "Missing rollback update result";
  }
  EXPECT_EQ(result->state, ParamUpdateState::kRolledBack);
  stop();
  const auto events = probe_->snapshot();
  const auto restore = std::find_if(events.begin(), events.end(), [](const auto& event) {
    return event.phase == LifecycleTransitionPhase::kRestoreOld &&
           (event.kind == Kind::kCreate || event.kind == Kind::kUser);
  });
  ASSERT_NE(restore, events.end());
  unsigned released{};
  for (auto current = events.begin(); current != events.end(); ++current) {
    if (current->kind != Kind::kRelease)
      continue;
    const bool candidate = std::any_of(events.begin(), events.end(), [&](const auto& event) {
      return event.kind == Kind::kCreate && event.serial == current->serial &&
             event.phase == LifecycleTransitionPhase::kRestartForward;
    });
    if (!candidate)
      continue;
    ++released;
    EXPECT_LT(current - events.begin(), restore - events.begin());
    EXPECT_EQ(current->phase, LifecycleTransitionPhase::kForwardRollback);
    EXPECT_TRUE(current->leased);
  }
  EXPECT_EQ(released, 2U);
}

// REQ: OPERATOR-087
TEST_F(ResourceFactoryRestart, CandidateCleanupFailurePreventsEveryOldCreationAndRetainsPrimary) {
  ASSERT_TRUE(start(Mode::kCleanupFailure));
  auto result = update();
  if (!result.has_value()) {
    FAIL() << "Missing cleanup failure update result";
  }
  EXPECT_EQ(result->state, ParamUpdateState::kFailedStopped);
  stop();
  const auto events = probe_->snapshot();
  EXPECT_FALSE(std::any_of(events.begin(), events.end(), [](const auto& event) {
    return event.phase == LifecycleTransitionPhase::kRestoreOld &&
           (event.kind == Kind::kCreate || event.kind == Kind::kUser);
  }));
  const auto candidate = std::find_if(events.begin(), events.end(), [](const auto& event) {
    return event.kind == Kind::kCreate && event.identity == 2 &&
           event.phase == LifecycleTransitionPhase::kRestartForward;
  });
  ASSERT_NE(candidate, events.end());
  const auto failed = std::find_if(events.begin(), events.end(), [&](const auto& event) {
    return event.kind == Kind::kRelease && event.serial == candidate->serial;
  });
  ASSERT_NE(failed, events.end());
  const auto weak = probe_->owners[failed->serial];
  if (!session_.has_value()) {
    FAIL() << "Missing session for cleanup diagnostics";
  }
  EXPECT_TRUE(std::any_of(
      session_->diagnostics().begin(), session_->diagnostics().end(), [](const auto& diagnostic) {
        return diagnostic.detail && diagnostic.detail->stage == LifecycleStage::kDiscover &&
               diagnostic.detail->phase == LifecycleTransitionPhase::kRestartForward &&
               diagnostic.detail->error.message == "candidate Discover failure";
      }));
  EXPECT_TRUE(std::any_of(
      session_->diagnostics().begin(), session_->diagnostics().end(), [](const auto& diagnostic) {
        return diagnostic.detail &&
               (diagnostic.detail->error.message == "candidate native release failure" ||
                std::any_of(diagnostic.detail->causes.begin(),
                            diagnostic.detail->causes.end(),
                            [](const auto& cause) {
                              return cause.message == "candidate native release failure";
                            }));
      }));
  session_.reset();
  auto retained = weak.lock();
  ASSERT_TRUE(retained);
  EXPECT_TRUE(retained->in_use());
  EXPECT_FALSE(retained->closed.load());
}

// REQ: OPERATOR-087
TEST_F(ResourceFactoryRestart, LaterArmFailureRetainsTheSuccessfulConfigureReplacement) {
  ASSERT_TRUE(start(Mode::kSequentialArmFailure, 1U));
  auto first = update();
  if (!first.has_value()) {
    FAIL() << "Missing Configure update result";
  }
  EXPECT_TRUE(first->state == ParamUpdateState::kPublished ||
              first->state == ParamUpdateState::kObserved);
  const auto before = probe_->snapshot();
  const auto created = std::find_if(before.begin(), before.end(), [](const auto& event) {
    return event.kind == Kind::kCreate && event.created_value == 42;
  });
  ASSERT_NE(created, before.end());
  auto retained = probe_->owners[created->serial].lock();
  ASSERT_TRUE(retained);
  const auto creates = std::count_if(
      before.begin(), before.end(), [](const auto& e) { return e.kind == Kind::kCreate; });
  const auto releases = std::count_if(
      before.begin(), before.end(), [](const auto& e) { return e.kind == Kind::kRelease; });
  const auto field = std::find_if(plan_.parameter_fields().begin(),
                                  plan_.parameter_fields().end(),
                                  [](const auto& f) { return f.canonical_name == "value"; });
  ASSERT_NE(field, plan_.parameter_fields().end());
  if (!session_.has_value()) {
    FAIL() << "Missing session for Arm restart";
  }
  auto owner = session_->operator_ref(field->owner);
  ASSERT_TRUE(owner);
  const std::array targets{*owner};
  const std::array stages{LifecycleStage::kArm};
  auto control =
      session_->lifecycle_control({.allowed_targets = targets, .allowed_from_stages = stages});
  ASSERT_TRUE(control);
  probe_->fail_arm.store(true);
  auto receipt =
      control->request_restart(*owner, LifecycleRestartOptions{.from_stage = LifecycleStage::kArm});
  ASSERT_TRUE(receipt);
  auto terminal = control->await(*receipt, 5s);
  ASSERT_TRUE(terminal);
  EXPECT_EQ(terminal->state, LifecycleTransactionState::kRolledBack);
  const auto after = probe_->snapshot();
  EXPECT_EQ(std::count_if(
                after.begin(), after.end(), [](const auto& e) { return e.kind == Kind::kCreate; }),
            creates);
  EXPECT_EQ(std::count_if(
                after.begin(), after.end(), [](const auto& e) { return e.kind == Kind::kRelease; }),
            releases);
  EXPECT_EQ(probe_->owners[created->serial].lock().get(), retained.get());
  EXPECT_TRUE(retained->in_use());
  EXPECT_FALSE(retained->closed.load());
  stop();
}

// REQ: OPERATOR-087
TEST_F(ResourceFactoryRestart, FailedOldRestorationRollsBackWithTheOldParameterView) {
  ASSERT_TRUE(start(Mode::kRestoreFailure));
  auto result = update();
  if (!result.has_value()) {
    FAIL() << "Missing old restoration update result";
  }
  EXPECT_EQ(result->state, ParamUpdateState::kFailedStopped);
  stop();
  const auto events = probe_->snapshot();
  unsigned restored_releases{};
  for (const auto& event : events) {
    if (event.kind != Kind::kUser || event.stage != LifecycleStage::kRelease ||
        event.phase != LifecycleTransitionPhase::kForwardRollback || event.created_value != 7)
      continue;
    ++restored_releases;
    EXPECT_EQ(event.scope_value, 7);
    EXPECT_TRUE(event.leased);
  }
  EXPECT_EQ(restored_releases, 2U);
}
}  // namespace
}  // namespace holoscan
