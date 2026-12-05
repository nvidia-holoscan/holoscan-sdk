/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <memory>
#include <string_view>
#include <utility>

#include <holoscan/core/condition.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/resource_selector.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/time/realtime_clock.hpp>

namespace holoscan::resource_lifecycle_test {
struct CleanupProbe {
  std::atomic<unsigned> computes{};
  std::atomic<unsigned> stops{};
  std::atomic<unsigned> releases{};
  std::atomic<unsigned> runtime_operators_destroyed{};
  std::atomic<unsigned> resources_destroyed{};
  bool fail_stop{};
  bool fail_release{};
};

class CountedResource final : public NativeResource {
 public:
  explicit CountedResource(std::shared_ptr<CleanupProbe> probe) : probe_(std::move(probe)) {}
  ~CountedResource() override { ++probe_->resources_destroyed; }

 private:
  std::shared_ptr<CleanupProbe> probe_;
};
}  // namespace holoscan::resource_lifecycle_test

namespace holoscan {
template <>
struct ResourceTraits<resource_lifecycle_test::CountedResource> {
  static constexpr std::string_view name = "holoscan.test.resource_lifecycle.CountedResource.v1";
};

namespace {
using namespace std::chrono_literals;
using resource_lifecycle_test::CleanupProbe;
using resource_lifecycle_test::CountedResource;

class ResourceCleanupOperator final : public Operator<> {
 public:
  explicit ResourceCleanupOperator(std::shared_ptr<CleanupProbe> probe)
      : probe_(std::move(probe)) {}
  ~ResourceCleanupOperator() override {
    if (configured_)
      ++probe_->runtime_operators_destroyed;
  }
  void setup(OperatorSpec& spec) override {
    spec.resource(resource_, "resource");
    spec.lifecycle()
        .stage(LifecycleStage::kConfigure, &ResourceCleanupOperator::configure)
        .stage(LifecycleStage::kStop, &ResourceCleanupOperator::stop_resource)
        .stage(LifecycleStage::kRelease, &ResourceCleanupOperator::release_resource);
  }
  Contract contract() const override {
    return Contract{}.trigger(
        OnCondition{condition("ready",
                              &ResourceCleanupOperator::ready,
                              ConditionOptions{.poll_period = 1ms, .invocation_budget = 500ms}),
                    ConditionFiring::kLevelTriggered});
  }
  bool ready() const noexcept { return true; }
  expected<void, Error> compute(ExecutionContext& context) override {
    ++probe_->computes;
    context.request_completion();
    return {};
  }

 private:
  LifecycleStatus configure(LifecycleContext& context) noexcept {
    auto selected = context.resource(resource_);
    if (!selected || !*selected)
      return LifecycleStatus::kFatalFailure;
    owner_ = std::move(*selected);
    configured_ = true;
    return LifecycleStatus::kOk;
  }
  LifecycleStatus stop_resource(LifecycleContext&) noexcept {
    ++probe_->stops;
    return probe_->fail_stop ? LifecycleStatus::kFatalFailure : LifecycleStatus::kOk;
  }
  LifecycleStatus release_resource(LifecycleContext&) noexcept {
    ++probe_->releases;
    return probe_->fail_release ? LifecycleStatus::kFatalFailure : LifecycleStatus::kOk;
  }
  std::shared_ptr<CleanupProbe> probe_;
  ResourceSlot<CountedResource> resource_;
  std::shared_ptr<CountedResource> owner_;
  bool configured_{};
};

void check_cpu_cleanup(bool fail_stop, bool fail_release) {
  auto probe = std::make_shared<CleanupProbe>();
  probe->fail_stop = fail_stop;
  probe->fail_release = fail_release;
  auto owner = std::make_shared<CountedResource>(probe);
  const std::weak_ptr<CountedResource> weak_owner = owner;
  const bool uncertain = fail_stop || fail_release;
  {
    Graph graph{"resource-cleanup"};
    const auto op = graph.op<ResourceCleanupOperator>("resource", probe);
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    const auto plan = compile(graph);
    ASSERT_TRUE(plan.ok()) << plan.json();
    RunBindings bindings;
    ASSERT_TRUE(bind_resource(bindings, select_resource<CountedResource>(op, "resource"), owner));
    auto session = run_async(plan, std::move(bindings));
    const bool joined = session.wait_for(5s);
    if (!joined)
      session.request_stop();
    session.wait();
    EXPECT_TRUE(joined);
    EXPECT_EQ(session.termination(),
              uncertain ? RunTermination::kFailed : RunTermination::kRequestedCompleted);
    EXPECT_EQ(session.diagnostics().empty(), !uncertain);
    EXPECT_EQ(probe->computes, 1U);
    EXPECT_EQ(probe->stops, 1U);
    EXPECT_EQ(probe->releases, fail_stop ? 0U : 1U);
    EXPECT_EQ(owner->in_use(), uncertain);
    // A joined front does not prove uncertain teardown released exclusive device ownership.
    auto second_use = owner->try_acquire_use();
    EXPECT_EQ(second_use.has_value(), !uncertain);
  }
  owner.reset();
  EXPECT_EQ(weak_owner.expired(), !uncertain);
  EXPECT_EQ(probe->resources_destroyed, uncertain ? 0U : 1U);
  EXPECT_EQ(probe->runtime_operators_destroyed, uncertain ? 0U : 1U);
}

// REQ: OPERATOR-087
TEST(NativeResourceLifecycle, SuccessfulCPUCleanupReleasesTheLeaseAndCompleteOwnerClosure) {
  check_cpu_cleanup(false, false);
}

// REQ: OPERATOR-087
TEST(NativeResourceLifecycle, FailedStopRetainsCPUOwnersAndLeaseBeforeLaterRelease) {
  check_cpu_cleanup(true, false);
}

// REQ: OPERATOR-087
TEST(NativeResourceLifecycle, FailedReleaseRetainsCPUOwnersAndLeaseAfterJoinAndFrontDeletion) {
  check_cpu_cleanup(false, true);
}
}  // namespace
}  // namespace holoscan
