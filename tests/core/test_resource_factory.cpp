/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <sys/eventfd.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>

#include <holoscan/core/condition.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/parameter_schema.hpp>
#include <holoscan/core/resource_selector.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/essential/fd_run_bindings.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include "core/resource_binding_internal.hpp"
#include "runtime/runtime_callback_context.hpp"
#include "runtime/runtime_lifecycle_progress.hpp"
#include "runtime/runtime_test_access.hpp"

namespace holoscan::resource_factory_test {
struct ProgressGate {
  void arrive() {
    std::unique_lock lock(mutex);
    entered = true;
    changed.notify_all();
    timed_out = !changed.wait_for(lock, std::chrono::seconds{5}, [this] { return released; });
  }
  bool wait() {
    std::unique_lock lock(mutex);
    return changed.wait_for(lock, std::chrono::seconds{5}, [this] { return entered; });
  }
  void release() {
    const std::lock_guard lock(mutex);
    released = true;
    changed.notify_all();
  }
  std::mutex mutex;
  std::condition_variable changed;
  bool entered{};
  bool released{};
  bool timed_out{};
};

struct Probe {
  std::shared_ptr<ProgressGate> create_gate;
  std::shared_ptr<ProgressGate> user_gate;
  std::shared_ptr<ProgressGate> release_gate;
  std::atomic<unsigned> creates{};
  std::atomic<unsigned> releases{};
  std::atomic<unsigned> validations{};
  std::atomic<unsigned> samples{};
  std::atomic<unsigned> computes{};
  std::atomic<unsigned> user_stages{};
  std::atomic_bool released_while_leased{};
  std::atomic<std::int32_t> configured_value{};
  std::atomic<unsigned> user_releases{};
  std::atomic<unsigned> user_stops{};
  LifecycleStatus ignored_inverse_bind{LifecycleStatus::kOk};
  std::atomic<unsigned> fd_getters{};
  std::atomic_bool compute_owner_matches{};
  std::thread::id create_thread;
  std::thread::id release_thread;
  detail::RuntimeCallbackIdentity release_identity;
  void* params_owner{};
  std::int32_t (*read_params)(void*) noexcept {};
  std::int32_t release_value{};
  bool invalid{};
  bool blocking_fd{};
  bool fail_release{};
};

class Device final : public NativeResource {
 public:
  explicit Device(std::shared_ptr<Probe> probe) : probe(std::move(probe)) {
    fd = ::eventfd(1U, EFD_CLOEXEC | (this->probe->blocking_fd ? 0 : EFD_NONBLOCK));
    if (fd < 0)
      throw RuntimeError{Error{ErrorCode::kFailure, "fixture eventfd creation failed"}};
  }
  ~Device() override { close_native(); }
  expected<void, Error> validate_run_use() const noexcept override {
    ++probe->validations;
    if (probe->invalid)
      return make_unexpected(Error{ErrorCode::kInvalidArgument, "fixture native validation"});
    return {};
  }
  bool ready() const noexcept {
    ++probe->samples;
    return !closed.load();
  }
  void close_native() noexcept {
    if (!closed.exchange(true)) {
      ::close(fd);
      fd = -1;
    }
  }
  std::shared_ptr<Probe> probe;
  std::atomic_bool closed{};
  int fd{-1};
};
}  // namespace holoscan::resource_factory_test

namespace holoscan {
template <>
struct ResourceTraits<resource_factory_test::Device> {
  static constexpr std::string_view name = "holoscan.test.resource_factory.Device.v1";
  static int readable_fd(const resource_factory_test::Device& owner) noexcept {
    ++owner.probe->fd_getters;
    return owner.fd;
  }
};

// Keep the preimplementation red executable: an absent public recipe is a specific assertion,
// while the same bodies become real run/lease/cleanup witnesses when the type is implemented.
template <RegisteredNativeResource T>
struct ResourceFactory;

namespace {
using namespace std::chrono_literals;
using resource_factory_test::Device;
using resource_factory_test::Probe;

struct FactoryParams {
  std::int32_t value{37};
};
HOLOSCAN_PARAM_SCHEMA(FactoryParams, holoscan::param_schema("holoscan.test.FactoryParams", 1),
                      holoscan::field<&FactoryParams::value>("value"));

enum class Creation { kSuccess, kError, kThrow, kNull, kExisting };
struct FactoryControl {
  std::shared_ptr<Probe> probe = std::make_shared<Probe>();
  // This deliberately independent caller reference proves release closes a retained default.
  // Probe never owns Device, so no cycle hides the ownership assertions.
  std::shared_ptr<Device> retained;
  Creation creation{Creation::kSuccess};
  LifecycleStage stage{LifecycleStage::kConfigure};
  bool enabled{true};
  BindingSupply manual_supply{BindingSupply::kExternalRequired};
  bool fail_user_stage{};
  std::optional<LifecycleStage> user_stage;
  bool inverse_only{};
  std::optional<LifecycleStage> ignored_inverse_bind_stage;
  bool alternate_create{};
  bool alternate_release{};
  unsigned exception_first_cause{};
  essential::FDReadinessBinding* failing_binding{};  // Current replay instance; create-only borrow.
};

FactoryControl& factory_control() {
  static FactoryControl control;
  return control;
}

class ResourceFactoryTest : public ::testing::Test {
 protected:
  void SetUp() override { factory_control() = FactoryControl{}; }
  void TearDown() override { factory_control() = FactoryControl{}; }
};

template <typename T>
expected<std::shared_ptr<T>, Error> create_device(LifecycleContext& context) {
  auto& control = factory_control();
  ++control.probe->creates;
  if (control.probe->create_gate)
    control.probe->create_gate->arrive();
  control.probe->create_thread = std::this_thread::get_id();
  control.probe->configured_value = context.params<FactoryParams>().value;
  if (control.creation == Creation::kError)
    return make_unexpected(Error{ErrorCode::kNotSupported, "fixture native create"});
  if (control.creation == Creation::kThrow) {
    if (control.exception_first_cause == 1U)
      static_cast<void>(control.failing_binding->bind(context, essential::borrow_fd(-1)));
    if (control.exception_first_cause == 2U)
      context.report_error(ErrorCode::kProtocolError, "earlier explicit user cause");
    throw RuntimeError{Error{ErrorCode::kNotSupported, "fixture native create exception"}};
  }
  if (control.creation == Creation::kNull)
    return std::shared_ptr<T>{};
  if (control.creation == Creation::kExisting)
    return control.retained;
  auto owner = std::make_shared<T>(control.probe);
  {
    // A native provider can perform managed setup before returning the owner. Admission must
    // capture the resulting revision instead of assuming every new default has revision zero.
    auto lease = owner->try_acquire_use();
    if (!lease)
      return make_unexpected(std::move(lease.error()));
  }
  control.retained = owner;
  return owner;
}

template <typename T>
expected<void, Error> release_device(T& owner) noexcept {
  ++owner.probe->releases;
  if (owner.probe->release_gate)
    owner.probe->release_gate->arrive();
  owner.probe->release_thread = std::this_thread::get_id();
  owner.probe->release_identity = detail::runtime_callback_identity();
  if (owner.probe->read_params)
    owner.probe->release_value = owner.probe->read_params(owner.probe->params_owner);
  owner.probe->released_while_leased = owner.in_use();
  if (owner.probe->fail_release)
    return make_unexpected(Error{ErrorCode::kNotReady, "fixture native release"});
  // Runtime already owns the lease; the provider uses its authorized native teardown path.
  owner.close_native();
  return {};
}

template <typename T>
expected<std::shared_ptr<T>, Error> alternate_create(LifecycleContext&) {
  ++factory_control().probe->creates;
  return make_unexpected(Error{ErrorCode::kFailure, "unexpected alternate creation"});
}

template <typename T>
expected<void, Error> alternate_release(T& owner) noexcept {
  ++owner.probe->releases;
  return make_unexpected(Error{ErrorCode::kFailure, "unexpected alternate release"});
}

template <typename T, bool GroupedFD = false, bool MissingArm = false>
class FactoryOperator final : public Operator<FactoryParams> {
 public:
  void setup(OperatorSpec& spec) override {
    auto& control = factory_control();
    if constexpr (requires { sizeof(ResourceFactory<T>); }) {
      if (control.enabled) {
        spec.resource(resource_,
                      "device",
                      BindingSupply::kExternalOrOperatorDefault,
                      ResourceFactory<T>{
                          control.alternate_create ? &alternate_create<T> : &create_device<T>,
                          control.alternate_release ? &alternate_release<T> : &release_device<T>,
                          control.stage});
      } else {
        spec.resource(resource_, "device", control.manual_supply);
      }
    } else {
      spec.resource(resource_, "device", control.manual_supply);
    }
    if constexpr (GroupedFD)
      binding_.declare(spec, ready_, "ready", resource_);
    if constexpr (MissingArm) {
      spec.readable_source(ready_, "ready");
      binding_.declare(spec, ready_, BindingSupply::kOperator);
      control.failing_binding = &binding_;
      spec.lifecycle().stage(LifecycleStage::kArm, &FactoryOperator::missing_arm);
    }
    if (control.fail_user_stage)
      spec.lifecycle().stage(control.user_stage.value_or(control.stage),
                             &FactoryOperator::user_stage);
    if (control.ignored_inverse_bind_stage == LifecycleStage::kStop)
      spec.lifecycle().stage(LifecycleStage::kStop, &FactoryOperator::stop_stage);
    if (control.inverse_only || control.user_stage ||
        control.ignored_inverse_bind_stage == LifecycleStage::kRelease)
      spec.lifecycle().stage(LifecycleStage::kRelease, &FactoryOperator::release_stage);
  }
  Contract contract() const override {
    if constexpr (GroupedFD || MissingArm) {
      return Contract{}.trigger(OnReadable{ready_});
    } else {
      return Contract{}.trigger(
          OnCondition{condition("ready",
                                resource_,
                                &T::ready,
                                ConditionOptions{.poll_period = 1ms, .invocation_budget = 500ms}),
                      ConditionFiring::kLevelTriggered});
    }
  }
  expected<void, Error> compute(ExecutionContext& context) override {
    ++factory_control().probe->computes;
    context.request_completion();
    return {};
  }

 private:
  LifecycleStatus user_stage(LifecycleContext& context) noexcept {
    auto& probe = *factory_control().probe;
    ++probe.user_stages;
    if (probe.user_gate)
      probe.user_gate->arrive();
    probe.params_owner = this;
    probe.read_params = [](void* state) noexcept {
      return static_cast<FactoryOperator*>(state)->params().value;
    };
    auto selected = context.resource(resource_);
    if (!selected || !*selected)
      return LifecycleStatus::kFatalFailure;
    return LifecycleStatus::kFatalFailure;
  }
  LifecycleStatus missing_arm(LifecycleContext&) noexcept { return LifecycleStatus::kOk; }
  void ignored_inverse_bind(LifecycleContext& context) noexcept {
    const auto bound = binding_.bind(context, essential::borrow_fd(-1));
    factory_control().probe->ignored_inverse_bind = bound;
  }
  LifecycleStatus stop_stage(LifecycleContext& context) noexcept {
    ++factory_control().probe->user_stops;
    ignored_inverse_bind(context);
    return LifecycleStatus::kOk;
  }
  LifecycleStatus release_stage(LifecycleContext& context) noexcept {
    ++factory_control().probe->user_releases;
    if (factory_control().ignored_inverse_bind_stage == LifecycleStage::kRelease)
      ignored_inverse_bind(context);
    return LifecycleStatus::kOk;
  }
  ResourceSlot<T> resource_;
  ReadableSource ready_;
  essential::FDReadinessBinding binding_;
};

class FailArmOperator final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.lifecycle().stage(LifecycleStage::kArm, &FailArmOperator::arm);
  }
  Contract contract() const override {
    return Contract{}.trigger(
        OnCondition{condition("idle",
                              &FailArmOperator::ready,
                              ConditionOptions{.poll_period = 1ms, .invocation_budget = 500ms}),
                    ConditionFiring::kLevelTriggered});
  }
  bool ready() const noexcept { return false; }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }

 private:
  LifecycleStatus arm(LifecycleContext&) noexcept { return LifecycleStatus::kFatalFailure; }
};

template <typename T, typename Body>
void with_factory(Body body) {
  if constexpr (requires { sizeof(ResourceFactory<T>); }) {
    body.template operator()<T>();
  } else {
    ADD_FAILURE() << "native ResourceFactory create/release/stage recipe is unavailable";
  }
}

class GroupedVariantOperator final : public Operator<FactoryParams> {
 public:
  void setup(OperatorSpec& spec) override {
    const auto& control = factory_control();
    if (control.enabled)
      spec.resource(resource_,
                    "device",
                    BindingSupply::kExternalOrOperatorDefault,
                    ResourceFactory<Device>{
                        &create_device<Device>, &release_device<Device>, LifecycleStage::kArm});
    else
      spec.resource(resource_, "device", control.manual_supply);
    binding_.declare(spec, ready_, "ready", resource_);
    spec.lifecycle().stage(LifecycleStage::kArm, &GroupedVariantOperator::arm);
  }
  Contract contract() const override {
    return params().value < 0 ? Contract{}.trigger(OnClock{1ms})
                              : Contract{}.trigger(OnReadable{ready_});
  }
  expected<void, Error> compute(ExecutionContext& context) override {
    auto& control = factory_control();
    ++control.probe->computes;
    control.probe->compute_owner_matches =
        selected_ && selected_ == control.retained && selected_->in_use();
    context.request_completion();
    return {};
  }

 private:
  LifecycleStatus arm(LifecycleContext& context) noexcept {
    auto owner = context.resource(resource_);
    if (!owner || !*owner)
      return LifecycleStatus::kFatalFailure;
    selected_ = std::move(*owner);
    return LifecycleStatus::kOk;
  }
  ResourceSlot<Device> resource_;
  ReadableSource ready_;
  essential::FDReadinessBinding binding_;
  std::shared_ptr<Device> selected_;
};

void expect_join(RunSession& session, RunTermination expected) {
  const bool joined = session.wait_for(5s);
  if (!joined)
    session.request_stop();
  session.wait();
  EXPECT_TRUE(joined);
  EXPECT_EQ(session.termination(), expected);
}

template <typename T, bool GroupedFD = false>
void run_default(bool succeeds) {
  Graph graph{"factory"};
  graph.op<FactoryOperator<T, GroupedFD>>("device").set_params(FactoryParams{53});
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  expect_join(session, succeeds ? RunTermination::kRequestedCompleted : RunTermination::kFailed);
  EXPECT_EQ(session.diagnostics().empty(), succeeds);
  EXPECT_EQ(factory_control().probe->computes, succeeds ? 1U : 0U);
  EXPECT_EQ(factory_control().probe->configured_value, 53);
}

// REQ: OPERATOR-087
TEST_F(ResourceFactoryTest, LaterCreateExceptionPreservesNativeOrExplicitUserFirstCause) {
  for (const unsigned order : {1U, 2U}) {
    SCOPED_TRACE(order);
    factory_control() = FactoryControl{};
    auto& control = factory_control();
    control.stage = LifecycleStage::kArm;
    control.creation = Creation::kThrow;
    control.exception_first_cause = order;
    Graph graph{"native-create-exception-order"};
    graph.op<FactoryOperator<Device, false, true>>("device");
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    auto plan = compile(graph);
    ASSERT_TRUE(plan.ok()) << plan.json();
    auto session = run_async(plan);
    const bool terminal = session.wait_for(5s);
    if (!terminal)
      session.request_stop();
    session.wait();
    EXPECT_TRUE(terminal);
    EXPECT_EQ(session.termination(), RunTermination::kFailed);
    EXPECT_EQ(control.probe->creates, 1U);
    EXPECT_EQ(control.probe->releases, 0U);
    EXPECT_EQ(control.probe->computes, 0U);
    const auto diagnostics = session.diagnostics();
    ASSERT_EQ(diagnostics.size(), 1U);
    if (!diagnostics.front().detail.has_value()) {
      FAIL() << "Missing factory failure detail";
    }
    const auto& detail = *diagnostics.front().detail;
    EXPECT_EQ(detail.error.code,
              order == 1U ? ErrorCode::kInvalidArgument : ErrorCode::kProtocolError);
    EXPECT_EQ(detail.error.message,
              order == 1U ? "FD_DESCRIPTOR_INVALID" : "earlier explicit user cause");
    EXPECT_EQ(detail.causes.size(), 1U);
    if (detail.causes.size() == 1U) {
      EXPECT_EQ(detail.causes.front().code, ErrorCode::kNotSupported);
      EXPECT_EQ(detail.causes.front().message, "fixture native create exception");
    }
    EXPECT_EQ(diagnostics.front().service, order == 1U ? "ready" : "lifecycle");
  }
}

// REQ: OPERATOR-087
TEST_F(ResourceFactoryTest, EveryForwardFactoryStageResolvesConditionWithoutUserStart) {
  with_factory<Device>([]<typename T>() {
    for (const auto stage : {LifecycleStage::kConfigure,
                             LifecycleStage::kDiscover,
                             LifecycleStage::kAllocate,
                             LifecycleStage::kWarmUp,
                             LifecycleStage::kArm}) {
      SCOPED_TRACE(static_cast<unsigned>(stage));
      factory_control() = FactoryControl{};
      factory_control().stage = stage;
      run_default<T>(true);
      const auto& control = factory_control();
      ASSERT_NE(control.retained, nullptr);
      EXPECT_EQ(control.probe->creates, 1U);
      EXPECT_EQ(control.probe->releases, 1U);
      EXPECT_EQ(control.probe->validations, 1U);
      EXPECT_EQ(control.probe->samples, 1U);
      EXPECT_TRUE(control.probe->released_while_leased);
      EXPECT_TRUE(control.retained->closed);
      EXPECT_FALSE(control.retained->in_use());
      EXPECT_FALSE(control.retained->ready());
    }
  });
}

// REQ: OPERATOR-087
TEST_F(ResourceFactoryTest, GroupedArmDefaultPreparesFDWithoutAnyUserLifecycleCallback) {
  with_factory<Device>([]<typename T>() {
    factory_control().stage = LifecycleStage::kArm;
    run_default<T, true>(true);
    EXPECT_EQ(factory_control().probe->creates, 1U);
    EXPECT_EQ(factory_control().probe->releases, 1U);
    ASSERT_NE(factory_control().retained, nullptr);
    EXPECT_TRUE(factory_control().retained->closed);
  });
}

// REQ: OPERATOR-087
// REQ: OPERATOR-089
TEST_F(ResourceFactoryTest, GroupedDefaultRejectsBlockingFdAndReleasesLeasedOwner) {
  factory_control().probe->blocking_fd = true;
  factory_control().stage = LifecycleStage::kArm;
  Graph graph{"blocking-factory-fd"};
  graph.op<FactoryOperator<Device, true>>("device");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  const bool finished = session.wait_for(5s);
  if (!finished)
    session.request_stop();
  session.wait();
  ASSERT_TRUE(finished);
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  EXPECT_EQ(factory_control().probe->computes, 0U);
  EXPECT_EQ(factory_control().probe->creates, 1U);
  EXPECT_EQ(factory_control().probe->releases, 1U);
  EXPECT_FALSE(factory_control().retained->in_use());
  EXPECT_TRUE(std::ranges::any_of(session.diagnostics(), [](const auto& diagnostic) {
    return diagnostic.detail && diagnostic.detail->operator_path == "device" &&
           diagnostic.detail->error.message.find("FD_NONBLOCK_REQUIRED") != std::string::npos;
  }));
}

// REQ: OPERATOR-087
// REQ: OPERATOR-088
TEST_F(ResourceFactoryTest, InactiveGroupedDefaultRetainsComputeOwnerButSkipsFDGetter) {
  for (const bool inactive : {false, true}) {
    SCOPED_TRACE(inactive);
    factory_control() = FactoryControl{};
    Graph graph{"grouped-variant"};
    graph.op<GroupedVariantOperator>("device").set_params(FactoryParams{inactive ? -1 : 53});
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    const auto plan = compile(graph);
    ASSERT_TRUE(plan.ok()) << plan.json();
    auto session = run_async(plan);
    expect_join(session, RunTermination::kRequestedCompleted);
    const auto& control = factory_control();
    EXPECT_EQ(control.probe->creates, 1U);
    EXPECT_EQ(control.probe->releases, 1U);
    EXPECT_EQ(control.probe->validations, 1U);
    EXPECT_EQ(control.probe->fd_getters, inactive ? 0U : 1U);
    EXPECT_EQ(control.probe->computes, 1U);
    EXPECT_TRUE(control.probe->compute_owner_matches);
    EXPECT_TRUE(control.probe->released_while_leased);
    ASSERT_NE(control.retained, nullptr);
    EXPECT_TRUE(control.retained->closed);
    EXPECT_FALSE(control.retained->in_use());
  }
}

// REQ: OPERATOR-087
// REQ: OPERATOR-088
TEST_F(ResourceFactoryTest, InactiveGroupedExternalRetainsOwnerAdmissionAndSuppressesDefault) {
  for (const bool inactive : {false, true}) {
    SCOPED_TRACE(inactive);
    factory_control() = FactoryControl{};
    auto& control = factory_control();
    control.retained = std::make_shared<Device>(control.probe);
    Graph graph{"grouped-external-variant"};
    auto op = graph.op<GroupedVariantOperator>("device");
    op.set_params(FactoryParams{inactive ? -1 : 53});
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    const auto plan = compile(graph);
    ASSERT_TRUE(plan.ok()) << plan.json();
    RunBindings bindings;
    ASSERT_TRUE(essential::bind_resource_fd(
        bindings, select_resource<Device>(op, "device"), control.retained));
    // Application staging precedes Plan admission and captures the grouped FD exactly once.
    EXPECT_EQ(control.probe->fd_getters, 1U);
    auto session = run_async(plan, std::move(bindings));
    expect_join(session, RunTermination::kRequestedCompleted);
    EXPECT_EQ(control.probe->creates, 0U);
    EXPECT_EQ(control.probe->releases, 0U);
    EXPECT_EQ(control.probe->validations, 1U);
    EXPECT_EQ(control.probe->fd_getters, 1U);
    EXPECT_EQ(control.probe->computes, 1U);
    EXPECT_TRUE(control.probe->compute_owner_matches);
    EXPECT_FALSE(control.retained->closed);
    EXPECT_FALSE(control.retained->in_use());
  }
}

// REQ: OPERATOR-087
// REQ: OPERATOR-088
TEST_F(ResourceFactoryTest, InactiveGroupedExternalRequirementStillNeedsItsComputeOwner) {
  factory_control().enabled = false;
  Graph graph{"grouped-required-inactive"};
  graph.op<GroupedVariantOperator>("device").set_params(FactoryParams{-1});
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  expect_join(session, RunTermination::kFailed);
  EXPECT_EQ(factory_control().probe->creates, 0U);
  EXPECT_EQ(factory_control().probe->fd_getters, 0U);
  EXPECT_EQ(factory_control().probe->computes, 0U);
  EXPECT_TRUE(std::ranges::any_of(session.diagnostics(), [](const auto& diagnostic) {
    return diagnostic.detail &&
           diagnostic.detail->error.message.find("RESOURCE_EXTERNAL_REQUIRED") != std::string::npos;
  }));
}

class UnsuppliedResourceCondition final : public Operator<> {
 public:
  explicit UnsuppliedResourceCondition(BindingSupply supply) : supply_(supply) {}
  void setup(OperatorSpec& spec) override { spec.resource(resource_, "device", supply_); }
  Contract contract() const override {
    return Contract{}.trigger(
        OnCondition{condition("ready",
                              resource_,
                              &Device::ready,
                              ConditionOptions{.poll_period = 1ms, .invocation_budget = 500ms}),
                    ConditionFiring::kLevelTriggered});
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }

 private:
  BindingSupply supply_;
  ResourceSlot<Device> resource_;
};

// REQ: OPERATOR-087
TEST_F(ResourceFactoryTest, ActiveResourceConditionRequiresEveryDeclaredDefaultFactory) {
  for (const auto supply : {BindingSupply::kOperator,
                            BindingSupply::kExternalRequired,
                            BindingSupply::kExternalOrOperatorDefault}) {
    Graph graph{"unsupplied-condition"};
    graph.op<UnsuppliedResourceCondition>("device", supply);
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    const auto plan = compile(graph);
    if (supply == BindingSupply::kExternalRequired) {
      EXPECT_TRUE(plan.ok()) << plan.json();
      continue;
    }
    EXPECT_FALSE(plan.ok());
    EXPECT_TRUE(std::ranges::any_of(plan.diagnostics(), [](const auto& diagnostic) {
      return diagnostic.token == "TEMPORAL_CONTRACT_SETUP_FAILED" && diagnostic.detail &&
             diagnostic.detail->operator_path == "device" &&
             diagnostic.detail->operation == DiagnosticOperation::kSetup &&
             diagnostic.detail->error.code == ErrorCode::kNotFound &&
             diagnostic.detail->error.message.find("CONDITION_RESOURCE_PROVIDER_REQUIRED") !=
                 std::string::npos &&
             diagnostic.detail->error.message.find("resource=device") != std::string::npos;
    }));
    EXPECT_EQ(factory_control().probe->creates, 0U);
    EXPECT_EQ(factory_control().probe->samples, 0U);
  }
}

class UnrelatedDefaultSource final : public Operator<FactoryParams> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.resource(resource_,
                  "unrelated",
                  BindingSupply::kOperator,
                  ResourceFactory<Device>{
                      &create_device<Device>, &release_device<Device>, LifecycleStage::kArm});
    spec.readable_source(ready_, "ready");
    binding_.declare(spec, ready_, BindingSupply::kOperator);
  }
  Contract contract() const override { return Contract{}.trigger(OnReadable{ready_}); }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }

 private:
  ResourceSlot<Device> resource_;
  ReadableSource ready_;
  essential::FDReadinessBinding binding_;
};

// REQ: OPERATOR-087
TEST_F(ResourceFactoryTest, StaticProviderRequiresExactGroupAndAcceptsEarlierFactoryStages) {
  Graph unrelated{"unrelated-factory"};
  unrelated.op<UnrelatedDefaultSource>("device");
  unrelated.set_default_clock(unrelated.add_clock<RealtimeClock>("clock"));
  const auto rejected = compile(unrelated);
  EXPECT_FALSE(rejected.ok());
  EXPECT_TRUE(std::ranges::any_of(rejected.diagnostics(), [](const auto& diagnostic) {
    return diagnostic.token == "TEMPORAL_CONTRACT_SETUP_FAILED" && diagnostic.detail &&
           diagnostic.detail->error.message.find("BINDING_OPERATOR_PROVIDER_REQUIRED") !=
               std::string::npos;
  }));
  for (const auto stage : {LifecycleStage::kConfigure, LifecycleStage::kArm}) {
    factory_control().stage = stage;
    Graph grouped{"grouped-factory"};
    grouped.op<FactoryOperator<Device, true>>("device");
    grouped.set_default_clock(grouped.add_clock<RealtimeClock>("clock"));
    const auto accepted = compile(grouped);
    EXPECT_TRUE(accepted.ok()) << accepted.json();
  }
  EXPECT_EQ(factory_control().probe->creates, 0U);
  EXPECT_EQ(factory_control().probe->releases, 0U);
  EXPECT_EQ(factory_control().probe->fd_getters, 0U);
}

// REQ: OPERATOR-087
TEST_F(ResourceFactoryTest, CreateErrorsExceptionsAndNullNeverInvokeNativeRelease) {
  with_factory<Device>([]<typename T>() {
    for (const auto creation : {Creation::kError, Creation::kThrow, Creation::kNull}) {
      SCOPED_TRACE(static_cast<unsigned>(creation));
      factory_control() = FactoryControl{};
      factory_control().creation = creation;
      run_default<T>(false);
      EXPECT_EQ(factory_control().probe->creates, 1U);
      EXPECT_EQ(factory_control().probe->releases, 0U);
      EXPECT_EQ(factory_control().probe->samples, 0U);
    }
  });
}

// REQ: OPERATOR-087
TEST_F(ResourceFactoryTest, FailedAdmissionReleasesAnAcquiredDefaultExactlyOnce) {
  with_factory<Device>([]<typename T>() {
    factory_control().probe->invalid = true;
    run_default<T>(false);
    ASSERT_NE(factory_control().retained, nullptr);
    EXPECT_EQ(factory_control().probe->releases, 1U);
    EXPECT_TRUE(factory_control().probe->released_while_leased);
    ASSERT_NE(factory_control().retained, nullptr);
    EXPECT_TRUE(factory_control().retained->closed);
    EXPECT_FALSE(factory_control().retained->in_use());
    EXPECT_EQ(factory_control().probe->samples, 0U);
  });
}

// REQ: OPERATOR-087
TEST_F(ResourceFactoryTest, FailedAcquisitionDoesNotReleaseAnotherUsersOwner) {
  with_factory<Device>([]<typename T>() {
    auto& control = factory_control();
    control.creation = Creation::kExisting;
    control.retained = std::make_shared<T>(control.probe);
    auto other_lease = control.retained->try_acquire_use();
    ASSERT_TRUE(other_lease);
    run_default<T>(false);
    EXPECT_EQ(control.probe->releases, 0U);
    EXPECT_EQ(control.probe->validations, 0U);
    EXPECT_FALSE(control.retained->closed);
    EXPECT_TRUE(control.retained->in_use());
  });
}

// REQ: OPERATOR-087
TEST_F(ResourceFactoryTest, FailedConfigureAndArmCleanTheAttemptBeforeKernelCompletion) {
  with_factory<Device>([]<typename T>() {
    for (const auto stage : {LifecycleStage::kConfigure, LifecycleStage::kArm}) {
      factory_control() = FactoryControl{};
      factory_control().stage = stage;
      factory_control().fail_user_stage = true;
      run_default<T>(false);
      EXPECT_EQ(factory_control().probe->user_stages, 1U);
      EXPECT_EQ(factory_control().probe->releases, 1U);
      ASSERT_NE(factory_control().retained, nullptr);
      EXPECT_TRUE(factory_control().retained->closed);
      EXPECT_FALSE(factory_control().retained->in_use());
      EXPECT_EQ(factory_control().probe->samples, 0U);
    }
  });
}

// REQ: OPERATOR-087
TEST_F(ResourceFactoryTest, ForwardFailureRemainsPrimaryWhenNativeCleanupAlsoFails) {
  factory_control().fail_user_stage = true;
  factory_control().probe->fail_release = true;
  Graph graph{"forward-and-cleanup-fail"};
  graph.op<FactoryOperator<Device>>("device");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  expect_join(session, RunTermination::kFailed);
  EXPECT_EQ(factory_control().probe->releases, 1U);
  ASSERT_NE(factory_control().retained, nullptr);
  EXPECT_TRUE(factory_control().retained->in_use());
  EXPECT_TRUE(std::ranges::any_of(session.diagnostics(), [](const auto& diagnostic) {
    return diagnostic.detail && diagnostic.detail->operator_path == "device" &&
           diagnostic.detail->operation == DiagnosticOperation::kLifecycle &&
           diagnostic.detail->stage == LifecycleStage::kConfigure &&
           diagnostic.detail->error.code == ErrorCode::kLifecycleStageFailed &&
           std::ranges::any_of(diagnostic.detail->causes, [](const auto& cause) {
             return cause.code == ErrorCode::kNotReady && cause.message == "fixture native release";
           });
  }));
}

// REQ: OPERATOR-087
TEST_F(ResourceFactoryTest, ArmValidationRemainsPrimaryWhenNativeCleanupAlsoFails) {
  factory_control().stage = LifecycleStage::kArm;
  factory_control().probe->fail_release = true;
  Graph graph{"arm-and-cleanup-fail"};
  graph.op<FactoryOperator<Device, false, true>>("device");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  expect_join(session, RunTermination::kFailed);
  EXPECT_EQ(factory_control().probe->releases, 1U);
  EXPECT_EQ(factory_control().probe->computes, 0U);
  EXPECT_TRUE(std::ranges::any_of(session.diagnostics(), [](const auto& diagnostic) {
    return diagnostic.detail && diagnostic.detail->operator_path == "device" &&
           diagnostic.detail->stage == LifecycleStage::kArm &&
           diagnostic.detail->error.code == ErrorCode::kNotFound &&
           std::ranges::any_of(diagnostic.detail->causes, [](const auto& cause) {
             return cause.code == ErrorCode::kNotReady && cause.message == "fixture native release";
           });
  }));
}

// REQ: OPERATOR-087
TEST_F(ResourceFactoryTest, LaterDiscoverFailureCleansConfigureAttemptWithoutUserRelease) {
  factory_control().fail_user_stage = true;
  factory_control().user_stage = LifecycleStage::kDiscover;
  run_default<Device>(false);
  const auto& control = factory_control();
  ASSERT_NE(control.retained, nullptr);
  EXPECT_EQ(control.probe->creates, 1U);
  EXPECT_EQ(control.probe->releases, 1U);
  EXPECT_EQ(control.probe->user_stages, 1U);
  EXPECT_EQ(control.probe->user_releases, 0U);
  EXPECT_EQ(control.probe->create_thread, control.probe->release_thread);
  EXPECT_EQ(control.probe->release_value, 53);
  EXPECT_EQ(control.probe->release_identity.context, detail::RuntimeCallbackContext::kLifecycle);
  EXPECT_EQ(control.probe->release_identity.lifecycle_stage, LifecycleStage::kRelease);
  EXPECT_EQ(control.probe->release_identity.lifecycle_phase,
            LifecycleTransitionPhase::kForwardRollback);
  EXPECT_TRUE(control.retained->closed);
  EXPECT_FALSE(control.retained->in_use());
}

// REQ: OPERATOR-087
// REQ: PY-API-046
TEST_F(ResourceFactoryTest, ExceptionAfterStartupRetainsUnreleasedDefaultAfterFrontDeletion) {
  const auto control = std::make_shared<detail::RuntimeResourceLifecycleTestControl>(true);
  const auto probe = factory_control().probe;
  std::weak_ptr<Device> weak;
  std::weak_ptr<detail::RuntimeLifecycleProgress> weak_progress;
  {
    Graph graph{"startup-exception"};
    graph.op<FactoryOperator<Device>>("device");
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    auto plan = compile(graph);
    ASSERT_TRUE(plan.ok()) << plan.json();
    plan = detail::RuntimeTestPlanAccess::with_resource_lifecycle_test_control(plan, control);
    auto session = run_async(plan);
    weak_progress = detail::session_lifecycle_progress(session);
    expect_join(session, RunTermination::kFailed);
    ASSERT_NE(factory_control().retained, nullptr);
    weak = factory_control().retained;
    EXPECT_EQ(probe->creates, 1U);
    EXPECT_EQ(probe->releases, 0U);
    EXPECT_EQ(probe->computes, 0U);
    EXPECT_TRUE(factory_control().retained->in_use());
    EXPECT_FALSE(factory_control().retained->closed);
    EXPECT_TRUE(std::ranges::any_of(session.diagnostics(), [](const auto& diagnostic) {
      return diagnostic.detail && diagnostic.detail->operator_path == "device" &&
             diagnostic.detail->error.code == ErrorCode::kResourceExhausted &&
             diagnostic.detail->error.message == "fixture post-lifecycle exception" &&
             std::ranges::any_of(diagnostic.detail->causes, [](const auto& cause) {
               return cause.message == "RESOURCE_CLEANUP_INCOMPLETE";
             });
    }));
  }
  factory_control().retained.reset();
  const auto retained_progress = weak_progress.lock();
  ASSERT_NE(retained_progress, nullptr);
  const auto progress_snapshot = retained_progress->snapshot();
  if (!progress_snapshot.has_value()) {
    FAIL() << "Missing retained lifecycle progress";
  }
  EXPECT_EQ(progress_snapshot->kind, detail::RuntimeLifecycleProgressKind::kIdle);
  auto owner = weak.lock();
  ASSERT_NE(owner, nullptr);
  EXPECT_TRUE(owner->in_use());
  EXPECT_FALSE(owner->try_acquire_use());
  EXPECT_FALSE(owner->closed);
}

// REQ: OPERATOR-087
TEST_F(ResourceFactoryTest, ExceptionAfterStartupRetainsSelectedExternalLeaseAndOwner) {
  const auto control = std::make_shared<detail::RuntimeResourceLifecycleTestControl>(true);
  auto owner = std::make_shared<Device>(factory_control().probe);
  const std::weak_ptr<Device> weak = owner;
  {
    Graph graph{"external-startup-exception"};
    const auto op = graph.op<FactoryOperator<Device>>("device");
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    auto plan = compile(graph);
    ASSERT_TRUE(plan.ok()) << plan.json();
    plan = detail::RuntimeTestPlanAccess::with_resource_lifecycle_test_control(plan, control);
    RunBindings bindings;
    ASSERT_TRUE(bind_resource(bindings, select_resource<Device>(op, "device"), owner));
    auto session = run_async(plan, std::move(bindings));
    expect_join(session, RunTermination::kFailed);
    EXPECT_EQ(factory_control().probe->creates, 0U);
    EXPECT_EQ(factory_control().probe->releases, 0U);
    EXPECT_EQ(factory_control().probe->computes, 0U);
    EXPECT_TRUE(owner->in_use());
    EXPECT_FALSE(owner->closed);
  }
  owner.reset();
  owner = weak.lock();
  ASSERT_NE(owner, nullptr);
  EXPECT_TRUE(owner->in_use());
  EXPECT_FALSE(owner->try_acquire_use());
}

// REQ: OPERATOR-087
TEST_F(ResourceFactoryTest, SyntheticStartRequiresBarrierWithoutAuthoredForwardCallback) {
  const auto control = std::make_shared<detail::RuntimeResourceLifecycleTestControl>(false);
  Graph graph{"synthetic-start-barrier"};
  graph.op<FactoryOperator<Device>>("device");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  plan = detail::RuntimeTestPlanAccess::with_resource_lifecycle_test_control(plan, control);
  auto session = run_async(plan);
  expect_join(session, RunTermination::kRequestedCompleted);
  EXPECT_TRUE(session.diagnostics().empty());
  EXPECT_EQ(factory_control().probe->computes, 1U);
  EXPECT_EQ(factory_control().probe->user_stages, 0U);
  EXPECT_EQ(control->barrier_calls.load(), 1U);
  EXPECT_EQ(control->stage, LifecycleStage::kRelease);
  EXPECT_EQ(control->phase, LifecycleTransitionPhase::kShutdownTeardown);
}

class ResourceDiagnosticSink final : public detail::RuntimeStructuralDiagnosticSink {
 public:
  explicit ResourceDiagnosticSink(ErrorCode code = ErrorCode::kNotReady) : code_(code) {}
  void publish(std::span<const Diagnostic>) override {}
  void publish_runtime_details(std::span<const detail::RuntimeDiagnosticDetail> details) override {
    for (const auto& value : details) {
      if (!source && value.source && value.operation == DiagnosticOperation::kRuntime &&
          value.role == DiagnosticFailureRole::kTeardown && value.capture &&
          value.capture->count != 0U && value.capture->causes[0].code == code_) {
        source = value.source;
      }
    }
  }
  SourceId source{};

 private:
  ErrorCode code_;
};

// REQ: OPERATOR-087
TEST_F(ResourceFactoryTest, SyntheticRetirementFailureRetainsExactSourceAndNativeCause) {
  const auto control = std::make_shared<detail::RuntimeResourceLifecycleTestControl>(false);
  const auto sink = std::make_shared<ResourceDiagnosticSink>();
  Graph graph{"retirement-projection"};
  graph.op<FactoryOperator<Device>>("device");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto state = detail::ExecutionPlanAccess::retain(plan);
  const auto source =
      std::ranges::find(state->readiness, std::string{"ready"}, &ReadinessPlanRecord::name);
  ASSERT_NE(source, state->readiness.end());
  control->retirement_failure = source->source_id;
  plan = detail::RuntimeTestPlanAccess::with_resource_lifecycle_test_control(plan, control);
  plan = detail::RuntimeTestPlanAccess::with_diagnostic_sink(plan, sink);
  auto session = run_async(plan);
  expect_join(session, RunTermination::kFailed);
  EXPECT_EQ(sink->source, source->source_id);
  EXPECT_EQ(factory_control().probe->computes, 1U);
  EXPECT_EQ(factory_control().probe->releases, 0U);
  ASSERT_NE(factory_control().retained, nullptr);
  EXPECT_TRUE(factory_control().retained->in_use());
  EXPECT_TRUE(std::ranges::any_of(session.diagnostics(), [&](const auto& diagnostic) {
    return diagnostic.source.vertex == source->owner && diagnostic.service == source->name &&
           diagnostic.detail && diagnostic.detail->operator_path == "device" &&
           diagnostic.detail->operation == DiagnosticOperation::kRuntime &&
           diagnostic.detail->stage == LifecycleStage::kStop &&
           diagnostic.detail->phase == LifecycleTransitionPhase::kNone &&
           diagnostic.detail->role == DiagnosticFailureRole::kTeardown &&
           diagnostic.detail->error.code == ErrorCode::kNotReady &&
           diagnostic.detail->error.message == "fixture native retirement";
  }));
}

// REQ: OPERATOR-087
TEST_F(ResourceFactoryTest, IgnoredInverseBindingFailureRetainsDefaultBeforeAnyNativeRelease) {
  for (const auto inverse : {LifecycleStage::kStop, LifecycleStage::kRelease}) {
    for (const bool rollback : {false, true}) {
      SCOPED_TRACE(::testing::Message{} << "inverse=" << static_cast<unsigned>(inverse)
                                        << " rollback=" << rollback);
      factory_control() = FactoryControl{};
      auto& control = factory_control();
      control.stage =
          inverse == LifecycleStage::kStop ? LifecycleStage::kArm : LifecycleStage::kConfigure;
      control.ignored_inverse_bind_stage = inverse;
      control.fail_user_stage = rollback;
      if (rollback)
        control.user_stage = LifecycleStage::kStart;
      const auto probe = control.probe;
      std::weak_ptr<Device> weak;
      {
        Graph graph{"ignored-inverse-bind"};
        graph.op<FactoryOperator<Device, true>>("device");
        graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
        auto plan = compile(graph);
        ASSERT_TRUE(plan.ok()) << plan.json();
        const auto state = detail::ExecutionPlanAccess::retain(plan);
        const auto source =
            std::ranges::find(state->readiness, std::string{"ready"}, &ReadinessPlanRecord::name);
        ASSERT_NE(source, state->readiness.end());
        const auto sink =
            std::make_shared<ResourceDiagnosticSink>(ErrorCode::kLifecycleInvalidCallingContext);
        plan = detail::RuntimeTestPlanAccess::with_diagnostic_sink(plan, sink);
        auto session = run_async(plan);
        expect_join(session, RunTermination::kFailed);
        EXPECT_EQ(probe->creates, 1U);
        EXPECT_EQ(probe->computes, rollback ? 0U : 1U);
        EXPECT_EQ(inverse == LifecycleStage::kStop ? probe->user_stops.load()
                                                   : probe->user_releases.load(),
                  1U);
        EXPECT_EQ(probe->ignored_inverse_bind, LifecycleStatus::kFatalFailure);
        EXPECT_EQ(probe->releases, 0U);
        EXPECT_EQ(sink->source, source->source_id);
        EXPECT_TRUE(std::ranges::any_of(session.diagnostics(), [&](const auto& diagnostic) {
          return diagnostic.detail && diagnostic.detail->operator_path == "device" &&
                 diagnostic.source.vertex == source->owner && diagnostic.service == "ready" &&
                 diagnostic.detail->stage == inverse &&
                 diagnostic.detail->phase == (rollback
                                                  ? LifecycleTransitionPhase::kForwardRollback
                                                  : LifecycleTransitionPhase::kShutdownTeardown) &&
                 diagnostic.detail->error.code == ErrorCode::kLifecycleInvalidCallingContext &&
                 diagnostic.detail->error.message == "READINESS_BINDING_CONTEXT_INVALID";
        }));
        ASSERT_NE(control.retained, nullptr);
        weak = control.retained;
        EXPECT_FALSE(control.retained->closed);
        EXPECT_TRUE(control.retained->in_use());
      }
      // Physical join and all Graph/Plan/session fronts have gone. Only the quarantined native
      // closure may retain the owner after this independent caller reference is dropped.
      control.retained.reset();
      auto retained = weak.lock();
      EXPECT_NE(retained, nullptr);
      if (retained) {
        EXPECT_FALSE(retained->closed);
        EXPECT_TRUE(retained->in_use());
        EXPECT_FALSE(retained->try_acquire_use());
      }
      EXPECT_EQ(probe->releases, 0U);
    }
  }
}

// REQ: OPERATOR-087
TEST_F(ResourceFactoryTest, RuntimeOnlyAllocateFactoryRollsBackWithoutUserCallbacks) {
  factory_control().stage = LifecycleStage::kAllocate;
  factory_control().inverse_only = false;
  Graph graph{"runtime-only-factory-rollback"};
  graph.op<FactoryOperator<Device>>("device");
  graph.op<FailArmOperator>("failure");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  expect_join(session, RunTermination::kFailed);
  const auto& control = factory_control();
  ASSERT_NE(control.retained, nullptr);
  EXPECT_EQ(control.probe->creates, 1U);
  EXPECT_EQ(control.probe->releases, 1U);
  EXPECT_EQ(control.probe->user_stages, 0U);
  EXPECT_EQ(control.probe->user_stops, 0U);
  EXPECT_EQ(control.probe->user_releases, 0U);
  EXPECT_EQ(control.probe->computes, 0U);
  EXPECT_EQ(control.probe->release_identity.lifecycle_stage, LifecycleStage::kRelease);
  EXPECT_EQ(control.probe->release_identity.lifecycle_phase,
            LifecycleTransitionPhase::kForwardRollback);
  EXPECT_TRUE(control.probe->released_while_leased);
  EXPECT_TRUE(control.retained->closed);
  EXPECT_FALSE(control.retained->in_use());
}

// REQ: OPERATOR-087
TEST_F(ResourceFactoryTest, InverseBeforeStartStillRequiresNativeCleanupBarrier) {
  // A different owner's Arm fails before synthetic Start. This resource owner has no forward
  // user callback, but its authored inverse nevertheless may submit native work.
  factory_control().stage = LifecycleStage::kAllocate;
  factory_control().inverse_only = true;
  const auto control = std::make_shared<detail::RuntimeResourceLifecycleTestControl>(false);
  Graph graph{"inverse-before-start"};
  graph.op<FactoryOperator<Device>>("device");
  graph.op<FailArmOperator>("failure");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  plan = detail::RuntimeTestPlanAccess::with_resource_lifecycle_test_control(plan, control);
  auto session = run_async(plan);
  expect_join(session, RunTermination::kFailed);
  EXPECT_EQ(factory_control().probe->user_releases, 1U);
  EXPECT_EQ(factory_control().probe->releases, 1U);
  EXPECT_EQ(control->barrier_calls.load(), 1U);
  EXPECT_EQ(control->stage, LifecycleStage::kRelease);
  EXPECT_EQ(control->phase, LifecycleTransitionPhase::kForwardRollback);
}

// REQ: OPERATOR-087
TEST_F(ResourceFactoryTest, FailedNativeReleaseIsNotRetriedAndKeepsExclusiveOwner) {
  with_factory<Device>([]<typename T>() {
    factory_control().probe->fail_release = true;
    Graph graph{"release-failure"};
    graph.op<FactoryOperator<T>>("device");
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    const auto plan = compile(graph);
    ASSERT_TRUE(plan.ok()) << plan.json();
    auto session = run_async(plan);
    expect_join(session, RunTermination::kFailed);
    EXPECT_EQ(factory_control().probe->computes, 1U);
    EXPECT_EQ(factory_control().probe->releases, 1U);
    ASSERT_NE(factory_control().retained, nullptr);
    EXPECT_TRUE(factory_control().retained->in_use());
    EXPECT_FALSE(factory_control().retained->closed);
    EXPECT_TRUE(std::ranges::any_of(session.diagnostics(), [](const auto& diagnostic) {
      return diagnostic.detail && diagnostic.detail->operator_path == "device" &&
             diagnostic.detail->error.code == ErrorCode::kNotReady &&
             diagnostic.detail->error.message == "fixture native release";
    }));
  });
}

// REQ: OPERATOR-087
TEST_F(ResourceFactoryTest, ExternalSelectionSuppressesFactoryAndItsReleaseEvenOnFailure) {
  with_factory<Device>([]<typename T>() {
    for (const bool invalid : {false, true}) {
      factory_control() = FactoryControl{};
      auto& control = factory_control();
      control.probe->invalid = invalid;
      auto owner = std::make_shared<T>(control.probe);
      Graph graph{"external"};
      const auto op = graph.op<FactoryOperator<T>>("device");
      graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
      const auto plan = compile(graph);
      ASSERT_TRUE(plan.ok()) << plan.json();
      RunBindings bindings;
      ASSERT_TRUE(bind_resource(bindings, select_resource<T>(op, "device"), owner));
      auto session = run_async(plan, std::move(bindings));
      expect_join(session, invalid ? RunTermination::kFailed : RunTermination::kRequestedCompleted);
      EXPECT_EQ(control.probe->creates, 0U);
      EXPECT_EQ(control.probe->releases, 0U);
      EXPECT_FALSE(owner->closed);
      EXPECT_FALSE(owner->in_use());
    }
  });
}

// REQ: OPERATOR-087
TEST_F(ResourceFactoryTest, InvalidRecipeIsRejectedBeforeDeclarationMutation) {
  with_factory<Device>([]<typename T>() {
    EXPECT_FALSE(std::is_default_constructible_v<ResourceFactory<T>>);
    const auto reject = [](auto create, auto release, LifecycleStage stage, BindingSupply supply) {
      OperatorSpec spec;
      ResourceSlot<T> slot;
      EXPECT_THROW(
          spec.resource(slot, "device", supply, ResourceFactory<T>{create, release, stage}),
          RuntimeError);
      EXPECT_NO_THROW(spec.resource(slot, "device", BindingSupply::kExternalRequired));
    };
    using Create = decltype(&create_device<T>);
    using Release = decltype(&release_device<T>);
    reject(Create{},
           &release_device<T>,
           LifecycleStage::kConfigure,
           BindingSupply::kExternalOrOperatorDefault);
    reject(&create_device<T>,
           Release{},
           LifecycleStage::kConfigure,
           BindingSupply::kExternalOrOperatorDefault);
    for (const auto stage : {LifecycleStage::kStart,
                             LifecycleStage::kStop,
                             LifecycleStage::kRelease,
                             static_cast<LifecycleStage>(255)})
      reject(
          &create_device<T>, &release_device<T>, stage, BindingSupply::kExternalOrOperatorDefault);
    reject(&create_device<T>,
           &release_device<T>,
           LifecycleStage::kConfigure,
           BindingSupply::kExternalRequired);
  });
}

// REQ: OPERATOR-087
TEST_F(ResourceFactoryTest, ChangedFactoryStageIsRejectedBeforeCreate) {
  with_factory<Device>([]<typename T>() {
    Graph graph{"replay"};
    graph.op<FactoryOperator<T>>("device");
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    const auto plan = compile(graph);
    ASSERT_TRUE(plan.ok()) << plan.json();
    factory_control().stage = LifecycleStage::kArm;
    auto session = run_async(plan);
    expect_join(session, RunTermination::kFailed);
    EXPECT_EQ(factory_control().probe->creates, 0U);
    EXPECT_EQ(factory_control().probe->releases, 0U);
    EXPECT_EQ(factory_control().probe->samples, 0U);
  });
}

// REQ: OPERATOR-087
TEST_F(ResourceFactoryTest, ChangedNativeCreateOrReleaseIsRejectedBeforeAcquisition) {
  for (const bool change_create : {true, false}) {
    SCOPED_TRACE(change_create);
    factory_control() = FactoryControl{};
    Graph graph{"native-function-replay"};
    graph.op<FactoryOperator<Device>>("device");
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    const auto plan = compile(graph);
    ASSERT_TRUE(plan.ok()) << plan.json();
    factory_control().alternate_create = change_create;
    factory_control().alternate_release = !change_create;
    auto session = run_async(plan);
    expect_join(session, RunTermination::kFailed);
    EXPECT_EQ(factory_control().probe->creates, 0U);
    EXPECT_EQ(factory_control().probe->releases, 0U);
    EXPECT_EQ(factory_control().probe->computes, 0U);
    EXPECT_TRUE(std::ranges::any_of(session.diagnostics(), [](const auto& diagnostic) {
      return diagnostic.token == "RUNTIME_OPERATOR_REPLAY_FINGERPRINT_MISMATCH" &&
             diagnostic.detail && diagnostic.detail->operator_path == "device" &&
             diagnostic.detail->error.message == "RUNTIME_OPERATOR_REPLAY_MISMATCH";
    }));
  }
}

// REQ: OPERATOR-087
TEST_F(ResourceFactoryTest, PortableStageAndNativeRecipeMustRemainConsistent) {
  for (unsigned mutation = 0; mutation != 4; ++mutation) {
    SCOPED_TRACE(mutation);
    factory_control() = FactoryControl{};
    Graph graph{"factory-record-replay"};
    graph.op<FactoryOperator<Device>>("device");
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    auto plan = compile(graph);
    ASSERT_TRUE(plan.ok()) << plan.json();
    auto state =
        std::make_shared<detail::ExecutionPlanState>(*detail::ExecutionPlanAccess::retain(plan));
    ASSERT_EQ(state->executable_factories.operators.size(), 1U);
    auto& records = state->executable_factories.operators.front().resource_bindings;
    ASSERT_EQ(records.size(), 1U);
    auto changed = std::make_shared<detail::ResourceDeclarationDescriptor>(*records.front());
    if (mutation == 0)
      changed->factory.reset();
    else if (mutation == 1)
      changed->facts.default_stage.reset();
    else if (mutation == 2)
      changed->facts.default_stage = LifecycleStage::kArm;
    else
      changed->factory =
          std::make_shared<detail::ResourceFactoryStorageModel<Device>>(ResourceFactory<Device>{
              &create_device<Device>, &release_device<Device>, LifecycleStage::kArm});
    records.front() = std::move(changed);
    plan = detail::ExecutionPlanAccess::make(std::move(state));
    auto session = run_async(plan);
    expect_join(session, RunTermination::kFailed);
    EXPECT_EQ(factory_control().probe->creates, 0U);
    EXPECT_EQ(factory_control().probe->releases, 0U);
    EXPECT_EQ(factory_control().probe->computes, 0U);
    EXPECT_TRUE(std::ranges::any_of(session.diagnostics(), [](const auto& diagnostic) {
      return diagnostic.token == "RUNTIME_OPERATOR_REPLAY_FINGERPRINT_MISMATCH" &&
             diagnostic.detail && diagnostic.detail->operator_path == "device";
    }));
  }
}

// REQ: OPERATOR-087
TEST_F(ResourceFactoryTest, NoFactoryArtifactRetainsItsOriginalHashAndResourceRecord) {
  // Captured by f2b-artifact-baseline-01 before ResourceFactory implementation, including the
  // existing manual Operator and external-or-manual-default declarations.
  constexpr std::array<std::string_view, 3> expected_hashes{
      "c9157edf0044afde964735d3e1d07138873b8095d74f7ac5c8018a90b2ee4f43",
      "61638699bd2b7b61731dbc84e3dab634918971b23c805129c6935793f13da52e",
      "bd2d1ccb4e68a060f821828a462f618a3ca846cba1f27f2ff2541e646860ff7f"};
  for (const auto supply : {BindingSupply::kExternalRequired,
                            BindingSupply::kOperator,
                            BindingSupply::kExternalOrOperatorDefault}) {
    factory_control().enabled = false;
    factory_control().manual_supply = supply;
    Graph graph{"no-factory"};
    graph.op<FactoryOperator<Device>>("device");
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    const auto plan = compile(graph);
    // The graph hash and resource record stay identical. An active resource Condition with a
    // declared default now rejects when that factory is absent, including an overridable default.
    if (supply != BindingSupply::kExternalRequired) {
      EXPECT_FALSE(plan.ok());
      EXPECT_TRUE(std::ranges::any_of(plan.diagnostics(), [](const auto& diagnostic) {
        return diagnostic.token == "TEMPORAL_CONTRACT_SETUP_FAILED" && diagnostic.detail &&
               diagnostic.detail->operator_path == "device" &&
               diagnostic.detail->operation == DiagnosticOperation::kSetup &&
               diagnostic.detail->error.code == ErrorCode::kNotFound &&
               diagnostic.detail->error.message.find("CONDITION_RESOURCE_PROVIDER_REQUIRED") !=
                   std::string::npos;
      }));
    } else {
      EXPECT_TRUE(plan.ok()) << plan.json();
    }
    std::string hash;
    constexpr std::string_view digits = "0123456789abcdef";
    for (const auto value : plan.graph_hash().value) {
      const auto byte = static_cast<unsigned>(value);
      hash += digits[byte >> 4U];
      hash += digits[byte & 15U];
    }
    const std::string suffix = std::to_string(static_cast<unsigned>(supply));
    RecordProperty("no_factory_graph_hash_" + suffix, hash);
    RecordProperty("no_factory_plan_" + suffix, std::string{plan.json()});
    EXPECT_EQ(hash, expected_hashes[static_cast<unsigned>(supply)]);
    const std::string resource_record =
        "\"native_resources\":[{\"owner\":1,\"slots\":[{\"name\":\"device\","
        "\"type\":\"holoscan.test.resource_factory.Device.v1\",\"supply\":" +
        suffix + ",\"source\":\"\"}]}]";
    EXPECT_NE(plan.json().find(resource_record), std::string_view::npos);
    EXPECT_EQ(plan.json().find("default_stage"), std::string_view::npos);
    EXPECT_NE(plan.json().find("holoscan.test.resource_factory.Device.v1"), std::string_view::npos);
  }
}
}  // namespace
}  // namespace holoscan

namespace holoscan {
namespace {

// The controller releases every gate before assertions or joining. This fallback also releases
// them before the native session unwinds if a fixture operation unexpectedly throws.
struct ReleaseProgressGates {
  resource_factory_test::Probe& probe;
  ~ReleaseProgressGates() {
    for (const auto& gate : {probe.create_gate, probe.user_gate, probe.release_gate}) {
      if (gate)
        gate->release();
    }
  }
};

// REQ: PY-API-046
TEST_F(ResourceFactoryTest, ProgressNamesActualFactoryAndUserStageAcrossCleanupHistories) {
  using detail::RuntimeLifecycleProgressKind;
  enum class History { kNormal, kValidationFailure, kConfigureFailure, kDiscoverFailure };
  for (const auto history : {History::kNormal,
                             History::kValidationFailure,
                             History::kConfigureFailure,
                             History::kDiscoverFailure}) {
    SCOPED_TRACE(static_cast<int>(history));
    factory_control() = FactoryControl{};
    auto& control = factory_control();
    auto& probe = *control.probe;
    probe.create_gate = std::make_shared<resource_factory_test::ProgressGate>();
    probe.release_gate = std::make_shared<resource_factory_test::ProgressGate>();
    probe.invalid = history == History::kValidationFailure;
    control.fail_user_stage =
        history == History::kConfigureFailure || history == History::kDiscoverFailure;
    if (control.fail_user_stage) {
      control.user_stage = history == History::kDiscoverFailure ? LifecycleStage::kDiscover
                                                                : LifecycleStage::kConfigure;
      probe.user_gate = std::make_shared<resource_factory_test::ProgressGate>();
    }
    Graph graph{"actual-factory-progress"};
    graph.op<FactoryOperator<Device>>("device");
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    const auto plan = compile(graph);
    ASSERT_TRUE(plan.ok()) << plan.json();
    auto session = run_async(plan);
    const ReleaseProgressGates release_on_unwind{probe};
    const auto progress = detail::session_lifecycle_progress(session);
    const bool create_entered = probe.create_gate->wait();
    const auto creating = progress ? progress->snapshot() : std::nullopt;
    probe.create_gate->release();
    bool user_entered{};
    std::optional<detail::RuntimeLifecycleProgressSnapshot> user;
    if (probe.user_gate) {
      user_entered = probe.user_gate->wait();
      user = progress ? progress->snapshot() : std::nullopt;
      probe.user_gate->release();
    }
    const bool release_entered = probe.release_gate->wait();
    const auto releasing = progress ? progress->snapshot() : std::nullopt;
    probe.release_gate->release();
    session.wait();

    ASSERT_NE(progress, nullptr);
    ASSERT_TRUE(create_entered);
    ASSERT_TRUE(release_entered);
    if (!creating.has_value()) {
      FAIL() << "Missing factory create progress";
    }
    if (!releasing.has_value()) {
      FAIL() << "Missing factory release progress";
    }
    EXPECT_FALSE(probe.create_gate->timed_out);
    EXPECT_FALSE(probe.release_gate->timed_out);
    EXPECT_NE(creating->run_generation, 0U);
    EXPECT_EQ(creating->kind, RuntimeLifecycleProgressKind::kFactoryCreate);
    EXPECT_EQ(creating->stage, LifecycleStage::kConfigure);
    EXPECT_EQ(creating->phase, LifecycleTransitionPhase::kStartupForward);
    EXPECT_EQ(creating->resource_index, 0U);
    EXPECT_EQ(releasing->kind, RuntimeLifecycleProgressKind::kFactoryRelease);
    EXPECT_EQ(releasing->resource_index, 0U);
    EXPECT_EQ(releasing->owner, creating->owner);
    EXPECT_EQ(releasing->run_generation, creating->run_generation);
    EXPECT_EQ(releasing->stage,
              history == History::kNormal || history == History::kDiscoverFailure
                  ? LifecycleStage::kRelease
                  : LifecycleStage::kConfigure);
    EXPECT_EQ(releasing->phase,
              history == History::kNormal            ? LifecycleTransitionPhase::kShutdownTeardown
              : history == History::kDiscoverFailure ? LifecycleTransitionPhase::kForwardRollback
                                                     : LifecycleTransitionPhase::kStartupForward);
    if (probe.user_gate) {
      ASSERT_TRUE(user_entered);
      if (!user.has_value()) {
        FAIL() << "Missing user lifecycle progress";
      }
      EXPECT_FALSE(probe.user_gate->timed_out);
      EXPECT_EQ(user->kind, RuntimeLifecycleProgressKind::kUserCallback);
      EXPECT_EQ(user->stage, control.user_stage);
      EXPECT_EQ(user->phase, LifecycleTransitionPhase::kStartupForward);
      EXPECT_FALSE(user->resource_index);
    }
    const auto idle = progress->snapshot();
    if (!idle.has_value()) {
      FAIL() << "Missing idle lifecycle progress";
    }
    EXPECT_EQ(idle->kind, RuntimeLifecycleProgressKind::kIdle);
    EXPECT_FALSE(idle->stage);
    EXPECT_EQ(probe.user_releases, 0U);
    EXPECT_EQ(session.termination(),
              history == History::kNormal ? RunTermination::kRequestedCompleted
                                          : RunTermination::kFailed);
  }
}

}  // namespace
}  // namespace holoscan
