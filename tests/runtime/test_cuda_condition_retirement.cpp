// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <future>
#include <memory>
#include <mutex>
#include <utility>

#include <gtest/gtest.h>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/condition.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include "compiler/execution_plan_state.hpp"
#include "core/operator_spec_runtime_access.hpp"
#include "runtime/execution_lane.hpp"
#include "runtime/graph_exec.hpp"
#include "runtime/runtime_readiness_registry.hpp"

namespace holoscan::detail {
namespace {
using namespace std::chrono_literals;

struct RetirementProbe {
  std::atomic<unsigned> stopped{};
  std::atomic<unsigned> released{};
  std::atomic_bool retired{};
  std::atomic_bool premature{};
  std::weak_ptr<NativeResource> native;
};
class NativeOwner final : public NativeResource {
 public:
  explicit NativeOwner(std::shared_ptr<RetirementProbe> value) : probe(std::move(value)) {}
  std::shared_ptr<RetirementProbe> probe;
};
std::shared_ptr<RetirementProbe> factory_probe;
expected<std::shared_ptr<NativeOwner>, Error> create_owner(LifecycleContext&) {
  auto owner = std::make_shared<NativeOwner>(factory_probe);
  factory_probe->native = owner;
  return owner;
}
expected<void, Error> release_owner(NativeOwner& owner) noexcept {
  if (!owner.probe->retired) {
    owner.probe->premature = true;
  }
  ++owner.probe->released;
  return {};
}
}  // namespace
}  // namespace holoscan::detail
namespace holoscan {
template <>
struct ResourceTraits<detail::NativeOwner> {
  static constexpr std::string_view name = "holoscan.test.cuda_condition_retirement.NativeOwner";
};
}  // namespace holoscan
namespace holoscan::detail {
namespace {
class RetirementSource final : public Operator<> {
 public:
  RetirementSource(std::shared_ptr<RetirementProbe> probe, bool managed)
      : probe_(std::move(probe)), managed_(managed) {
    if (!managed_) {
      native_ = std::make_shared<NativeOwner>(probe_);
      probe_->native = native_;
    }
  }
  void setup(OperatorSpec& spec) override {
    if (managed_) {
      spec.resource(
          resource_,
          "native",
          BindingSupply::kOperator,
          ResourceFactory<NativeOwner>{create_owner, release_owner, LifecycleStage::kArm});
    }
    spec.lifecycle().stage(LifecycleStage::kStop, &RetirementSource::stop_stage);
  }
  Contract contract() const override {
    return Contract{}.trigger(
        OnCondition{condition_flag("ready", {.poll_period = 1ms, .invocation_budget = 500ms}),
                    ConditionFiring::kLevelTriggered});
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }

 private:
  LifecycleStatus stop_stage(LifecycleContext&) noexcept {
    if (!probe_->retired) {
      probe_->premature = true;
    }
    ++probe_->stopped;
    native_.reset();
    return LifecycleStatus::kOk;
  }
  std::shared_ptr<RetirementProbe> probe_;
  bool managed_{};
  std::shared_ptr<NativeOwner> native_;
  ResourceSlot<NativeOwner> resource_;
};

// Model a submitted bounded CUDA check without requiring CUDA hardware. The inverse must remain
// outside user/native code until this attachment proves completion; failure is terminal
// uncertainty.
class HeldCondition final : public RunReadinessAttachment {
 public:
  explicit HeldCondition(std::shared_ptr<RetirementProbe> probe) : probe_(std::move(probe)) {}
  expected<bool, Error> observe() const noexcept override { return false; }
  expected<std::optional<bool>, Error> observe_condition() const noexcept override {
    pending_ = true;
    return std::optional<bool>{};
  }
  int wait_descriptor() const noexcept override { return -1; }
  expected<void, Error> retire_condition() noexcept override {
    if (!pending_) {
      return {};
    }
    std::unique_lock lock(mutex_);
    entered_ = true;
    changed_.notify_all();
    if (fail) {
      return make_unexpected(Error{ErrorCode::kNotReady, "held CUDA check cannot retire"});
    }
    changed_.wait(lock, [&] { return released_; });
    pending_ = false;
    probe_->retired = true;
    return {};
  }
  expected<void, Error> retire_condition_until(
      std::chrono::steady_clock::time_point value) noexcept override {
    deadline = value;
    return make_unexpected(Error{ErrorCode::kTimeout});
  }
  std::optional<std::chrono::steady_clock::time_point> deadline;
  bool await_retirement() {
    std::unique_lock lock(mutex_);
    return changed_.wait_for(lock, 5s, [&] { return entered_; });
  }
  void complete() {
    const std::lock_guard lock(mutex_);
    released_ = true;
    changed_.notify_all();
  }
  bool fail{};

 private:
  std::shared_ptr<RetirementProbe> probe_;
  mutable bool pending_{};
  std::mutex mutex_;
  std::condition_variable changed_;
  bool entered_{};
  bool released_{};
};
class CUDAConditionRetirement : public testing::Test {
 protected:
  void initialize(bool managed) {
    factory_probe = probe;
    Graph composition{"condition-retirement"};
    composition.set_default_clock(composition.add_clock<RealtimeClock>("clock"));
    static_cast<void>(composition.op<RetirementSource>("source", probe, managed));
    auto plan = compile(composition);
    ASSERT_TRUE(plan.ok()) << plan.json();
    const auto state = ExecutionPlanAccess::retain(plan);
    // A registry binds only one real process-group worker, not the all-operators reconstruction.
    ASSERT_FALSE(state->vertex_process_placements.empty());
    auto reconstructed =
        GraphExec::reconstruct(state, 17U, state->vertex_process_placements.front().process_group);
    ASSERT_TRUE(reconstructed) << reconstructed.error().message;
    graph = std::move(*reconstructed);
    auto registry_state = *state;
    ASSERT_EQ(registry_state.readiness.size(), 1U);
    auto& condition = registry_state.readiness.front();
    // Keep the external-flag reconstruction seam, while exercising the CUDA native-owner safety
    // policy. This models pending GPU work only; real event/partial-enqueue tests live in CUDA
    // tests.
    ASSERT_TRUE(condition.condition.has_value());
    condition.condition->cuda_kernel = true;
    source = condition.source_id;
    owner = condition.owner;
    RunBindingState supplied;
    supplied.sources.push_back({.attachment = held, .source = source});
    auto created_registry = RuntimeReadinessRegistry::create(
        registry_state, graph->process_group(), graph->operators(), &supplied);
    ASSERT_TRUE(created_registry) << created_registry.error().message;
    registry = std::move(*created_registry);
    auto created_lanes = ExecutionLaneSet::create(state->scheduler_plan, state->execution_lanes);
    ASSERT_TRUE(created_lanes);
    lanes = std::move(*created_lanes);
    ASSERT_TRUE(lanes->start());
    ASSERT_TRUE(
        graph->initialize_lifecycle(17U, nullptr, lanes.get(), nullptr, nullptr, {}, registry));
    ASSERT_TRUE(graph->lifecycle_startup());
    auto* attachment = registry->find(source);
    ASSERT_NE(attachment, nullptr)
        << "source_valid=" << bool(source) << " referenced=" << condition.referenced
        << " materialized=" << condition.materialized;
    auto observed = attachment->observe_condition();
    ASSERT_TRUE(observed);
    ASSERT_FALSE(observed->has_value());
    registry->set_cleanup_barrier(
        {.invoke = [](void*, VertexId, LifecycleStage, LifecycleTransitionPhase) noexcept
             -> expected<void, Error> { return {}; }});
  }
  void TearDown() override {
    held->complete();
    if (lanes) {
      lanes->request_stop();
      EXPECT_TRUE(lanes->join());
    }
    factory_probe.reset();
  }
  std::shared_ptr<RetirementProbe> probe = std::make_shared<RetirementProbe>();
  std::shared_ptr<HeldCondition> held = std::make_shared<HeldCondition>(probe);
  std::unique_ptr<GraphExec> graph;
  std::shared_ptr<RuntimeReadinessRegistry> registry;
  std::unique_ptr<ExecutionLaneSet> lanes;
  SourceId source{};
  VertexId owner{};
};

// REQ: RUNTIME-110
TEST_F(CUDAConditionRetirement, TerminalDeadlineReachesAttachmentAndPoisonsNativeCleanup) {
  initialize(false);
  const auto deadline = std::chrono::steady_clock::time_point{};
  const auto result = registry->retire_conditions({}, deadline);
  ASSERT_FALSE(result);
  EXPECT_EQ(result.error().code, ErrorCode::kTimeout);
  EXPECT_EQ(held->deadline, deadline);
  EXPECT_TRUE(registry->unsafe(owner));
  EXPECT_EQ(probe->stopped, 0U);
  EXPECT_EQ(probe->released, 0U);
}

// REQ: RUNTIME-110
TEST_F(CUDAConditionRetirement, InverseWaitsBeforeDirectAndManagedNativeStop) {
  for (bool managed : {false, true}) {
    ASSERT_NO_FATAL_FAILURE(initialize(managed));
    auto shutdown = std::async(std::launch::async, [&] { return graph->lifecycle_shutdown(); });
    const bool entered = held->await_retirement();
    EXPECT_TRUE(entered);
    EXPECT_EQ(probe->stopped, 0U);
    EXPECT_EQ(probe->released, 0U);
    EXPECT_EQ(shutdown.wait_for(0ms), std::future_status::timeout);
    held->complete();
    EXPECT_TRUE(shutdown.get());
    EXPECT_EQ(probe->stopped, 1U);
    EXPECT_EQ(probe->released, managed ? 1U : 0U);
    EXPECT_FALSE(probe->premature);
    EXPECT_TRUE(probe->native.expired());
    lanes->request_stop();
    EXPECT_TRUE(lanes->join());
    graph.reset();
    registry.reset();
    lanes.reset();
    probe = std::make_shared<RetirementProbe>();
    held = std::make_shared<HeldCondition>(probe);
  }
}

// REQ: RUNTIME-110
TEST_F(CUDAConditionRetirement, FailedRetirementSuppressesDirectAndManagedNativeInverses) {
  for (bool managed : {false, true}) {
    ASSERT_NO_FATAL_FAILURE(initialize(managed));
    held->fail = true;
    EXPECT_FALSE(graph->lifecycle_shutdown());
    EXPECT_TRUE(registry->unsafe(owner));
    EXPECT_EQ(probe->stopped, 0U);
    EXPECT_EQ(probe->released, 0U);
    EXPECT_FALSE(probe->native.expired());
    ASSERT_TRUE(registry->safety_failure());
    EXPECT_EQ(registry->safety_failure()->source, source);
    lanes->request_stop();
    EXPECT_TRUE(lanes->join());
    graph.reset();
    registry.reset();
    lanes.reset();
    probe = std::make_shared<RetirementProbe>();
    held = std::make_shared<HeldCondition>(probe);
  }
}

// REQ: RUNTIME-110
TEST_F(CUDAConditionRetirement, RestartAndRollbackFenceBeforeUserInverse) {
  for (const auto phase : {LifecycleTransitionPhase::kPreRestartTeardown,
                           LifecycleTransitionPhase::kForwardRollback}) {
    for (const auto stage : {LifecycleStage::kStop, LifecycleStage::kRelease}) {
      ASSERT_NO_FATAL_FAILURE(initialize(false));
      held->fail = true;
      LifecycleContextState state;
      auto context = LifecycleContextRuntimeAccess::make(state);
      auto entered = registry->enter_callback(owner, stage, phase, context);
      EXPECT_FALSE(entered);
      EXPECT_TRUE(registry->unsafe(owner));
      lanes->request_stop();
      EXPECT_TRUE(lanes->join());
      graph.reset();
      registry.reset();
      lanes.reset();
      probe = std::make_shared<RetirementProbe>();
      held = std::make_shared<HeldCondition>(probe);
    }
  }
}

// REQ: RUNTIME-110
TEST_F(CUDAConditionRetirement, WholeSessionFenceFailsBeforeAnyNativeInverse) {
  ASSERT_NO_FATAL_FAILURE(initialize(true));
  held->fail = true;
  const auto retired = registry->retire_conditions();
  ASSERT_FALSE(retired);
  EXPECT_TRUE(registry->unsafe());
  EXPECT_EQ(probe->stopped, 0U);
  EXPECT_EQ(probe->released, 0U);
  DiagnosticCapture cause;
  EXPECT_FALSE(registry->cleanup_defaults(owner,
                                          LifecycleStage::kRelease,
                                          LifecycleTransitionPhase::kForwardRollback,
                                          cause,
                                          LifecycleTransitionPhase::kStartupForward));
  EXPECT_EQ(probe->released, 0U);
}
}  // namespace
}  // namespace holoscan::detail
