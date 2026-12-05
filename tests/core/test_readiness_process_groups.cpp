/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <fcntl.h>
#include <unistd.h>
#include <array>
#include <chrono>
#include <memory>
#include <string>
#include <utility>

#include <gtest/gtest.h>
#include <holoscan/core/compile.hpp>
#include <holoscan/core/condition.hpp>
#include <holoscan/core/diagnostic.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/resource.hpp>
#include <holoscan/core/resource_selector.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/essential/callback_readiness.hpp>
#include <holoscan/essential/fd_run_bindings.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include "compiler/compile_internal.hpp"
#include "compiler/process_placement_internal.hpp"
#include "runtime/runtime_worker.hpp"

namespace holoscan {
namespace group_test {
class Resource final : public NativeResource {};
}  // namespace group_test
template <>
struct ResourceTraits<group_test::Resource> {
  static constexpr std::string_view name = "task056.group_resource.v1";
};
namespace {
using namespace std::chrono_literals;
enum class GroupSource { kClock, kExternalFd, kCondition, kResource, kCallback };
struct GroupObservation {
  unsigned starts{}, computes{}, installs{}, drains{};
};
struct GroupRegistration {
  std::shared_ptr<GroupObservation> observation;
  void disconnect() noexcept {}
  void drain() noexcept { ++observation->drains; }
};
class GroupConsumer final : public Operator<> {
 public:
  GroupConsumer(GroupSource mode, std::shared_ptr<GroupObservation> observation)
      : mode_(mode), observation_(std::move(observation)) {}
  void setup(OperatorSpec& spec) override {
    if (mode_ == GroupSource::kExternalFd) {
      spec.readable_source(ready_, "ready");
      fd_.declare(spec, ready_, BindingSupply::kExternalRequired);
    } else if (mode_ == GroupSource::kCondition) {
      condition_ = holoscan::condition(
          "ready", &GroupConsumer::ready, {.poll_period = 1ms, .invocation_budget = 1s});
    } else if (mode_ == GroupSource::kResource) {
      spec.resource(resource_, "resource", BindingSupply::kExternalRequired);
    } else if (mode_ == GroupSource::kCallback) {
      spec.notification_source(notification_, "ready").capacity(2).sender_reference_capacity(2);
      callback_.declare(spec, notification_);
      spec.lifecycle().stage(LifecycleStage::kArm, &GroupConsumer::arm);
    }
  }
  Contract contract() const override {
    if (mode_ == GroupSource::kExternalFd)
      return Contract{}.trigger(OnReadable{ready_});
    if (mode_ == GroupSource::kCondition)
      return Contract{}.trigger(OnCondition{condition_, ConditionFiring::kLevelTriggered});
    if (mode_ == GroupSource::kCallback)
      return Contract{}.trigger(OnNotified{notification_});
    return Contract{}.trigger(OnClock{1ms});
  }
  void start() override { ++observation_->starts; }
  bool ready() const noexcept { return true; }
  expected<void, Error> compute(ExecutionContext& context) override {
    ++observation_->computes;
    context.request_completion();
    return {};
  }

 private:
  LifecycleStatus arm(LifecycleContext& context) noexcept {
    return callback_.bind(
        context,
        [state = observation_](const essential::CallbackEmitter& emitter)
            -> expected<essential::CallbackRegistration, Error> {
          ++state->installs;
          auto posted = emitter.post();
          if (!posted)
            return make_unexpected(posted.error());
          return essential::CallbackRegistration::own(std::make_shared<GroupRegistration>(state));
        });
  }
  ResourceSlot<group_test::Resource> resource_;
  NotificationSource notification_;
  essential::CallbackNotificationBinding callback_;
  GroupSource mode_;
  std::shared_ptr<GroupObservation> observation_;
  ReadableSource ready_;
  essential::FDReadinessBinding fd_;
  ConditionBinding condition_;
};
struct GroupPlan {
  std::shared_ptr<GroupObservation> first{std::make_shared<GroupObservation>()};
  std::shared_ptr<GroupObservation> second{std::make_shared<GroupObservation>()};
  ExecutionPlan plan;
  std::array<std::optional<SourceSelector<ReadableSource>>, 2> sources;
  std::array<std::optional<ResourceSelector<group_test::Resource>>, 2> resources;
  GroupPlan(GroupSource a, GroupSource b) {
    Graph graph{"readiness-worker-scope"};
    auto first_op = graph.op<GroupConsumer>("first", a, first);
    auto second_op = graph.op<GroupConsumer>("second", b, second);
    if (a == GroupSource::kExternalFd)
      sources[0] = select_source<ReadableSource>(first_op, "ready");
    if (b == GroupSource::kExternalFd)
      sources[1] = select_source<ReadableSource>(second_op, "ready");
    if (a == GroupSource::kResource)
      resources[0] = select_resource<group_test::Resource>(first_op, "resource");
    if (b == GroupSource::kResource)
      resources[1] = select_resource<group_test::Resource>(second_op, "resource");
    graph.partition("first-thread").add(first_op);
    graph.partition("second-thread").add(second_op);
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    constexpr std::array first_selector{detail::GraphObjectSelector{.graph_path = "first"}};
    constexpr std::array second_selector{detail::GraphObjectSelector{.graph_path = "second"}};
    detail::ProcessPlacementBinding placement;
    placement.bind_process_role("first", {.members = first_selector, .launch_group = "first"})
        .bind_process_role("second", {.members = second_selector, .launch_group = "second"});
    plan = detail::compile_with_process_placement(graph, {}, std::move(placement));
  }
  ProcessGroupId group(const std::string& name) const {
    for (const auto& row : detail::ProcessPlacementPlanAccess::vertex_process_placements(plan))
      if (row.launch_group == name)
        return row.process_group;
    return {};
  }
};

// REQ: OPERATOR-077
// REQ: OPERATOR-089
// REQ: OPERATOR-079
// REQ: OPERATOR-081
TEST(ReadinessProcessGroups, UnselectedSourcesDoNotEnterAdmissionOrMaterialization) {
  for (const auto remote : {GroupSource::kClock,
                            GroupSource::kExternalFd,
                            GroupSource::kCondition,
                            GroupSource::kResource,
                            GroupSource::kCallback}) {
    for (const bool select_first : {true, false}) {
      SCOPED_TRACE(::testing::Message{} << "remote=" << static_cast<unsigned>(remote)
                                        << " first=" << select_first);
      const GroupPlan fixture{select_first ? GroupSource::kClock : remote,
                              select_first ? remote : GroupSource::kClock};
      ASSERT_TRUE(fixture.plan.ok()) << fixture.plan.json();
      auto session =
          detail::run_async_worker(fixture.plan, fixture.group(select_first ? "first" : "second"));
      ASSERT_TRUE(session.wait_for(5s));
      session.wait();
      EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted)
          << format_diagnostics(session.diagnostics(), fixture.plan.graph());
      EXPECT_EQ((select_first ? fixture.first : fixture.second)->computes, 1U);
      EXPECT_EQ((select_first ? fixture.second : fixture.first)->starts, 0U);
    }
  }
}

// REQ: OPERATOR-089
// REQ: OPERATOR-079
// REQ: OPERATOR-081
TEST(ReadinessProcessGroups, SelectedConditionRunsAndLocalMissingFdStillFails) {
  for (const auto local : {GroupSource::kExternalFd,
                           GroupSource::kCondition,
                           GroupSource::kResource,
                           GroupSource::kCallback}) {
    const GroupPlan fixture{local, GroupSource::kClock};
    ASSERT_TRUE(fixture.plan.ok()) << fixture.plan.json();
    auto session = detail::run_async_worker(fixture.plan, fixture.group("first"));
    ASSERT_TRUE(session.wait_for(5s));
    session.wait();
    const bool supplied = local == GroupSource::kCondition || local == GroupSource::kCallback;
    EXPECT_EQ(session.termination(),
              supplied ? RunTermination::kRequestedCompleted : RunTermination::kFailed);
    EXPECT_EQ(fixture.first->computes, supplied ? 1U : 0U);
    if (local == GroupSource::kCallback) {
      EXPECT_EQ(fixture.first->installs, 1U);
      EXPECT_EQ(fixture.first->drains, 1U);
    }
    if (local == GroupSource::kResource)
      EXPECT_NE(format_diagnostics(session.diagnostics(), fixture.plan.graph())
                    .find("RESOURCE_EXTERNAL_REQUIRED"),
                std::string::npos);
    EXPECT_EQ(fixture.second->starts, 0U);
    if (local == GroupSource::kExternalFd)
      EXPECT_NE(format_diagnostics(session.diagnostics(), fixture.plan.graph())
                    .find("BINDING_EXTERNAL_REQUIRED"),
                std::string::npos);
  }
}
// REQ: OPERATOR-089
// REQ: OPERATOR-078
// REQ: OPERATOR-087
TEST(ReadinessProcessGroups, WorkerBindingsRejectForeignEntriesBeforeAnyLifecycle) {
  for (const bool resource : {false, true}) {
    for (const bool foreign : {false, true}) {
      for (const unsigned selected : {0U, 1U}) {
        SCOPED_TRACE(::testing::Message{} << "resource=" << resource << " foreign=" << foreign
                                          << " selected=" << selected);
        const auto mode = resource ? GroupSource::kResource : GroupSource::kExternalFd;
        GroupPlan fixture{mode, mode};
        ASSERT_TRUE(fixture.plan.ok()) << fixture.plan.json();
        const unsigned supplied = foreign ? 1U - selected : selected;
        RunBindings bindings;
        std::array<int, 2> pipe{};
        ASSERT_EQ(::pipe2(pipe.data(), O_NONBLOCK | O_CLOEXEC), 0);
        auto owner = std::make_shared<group_test::Resource>();
        if (resource) {
          const auto& selection = fixture.resources[supplied];
          if (!selection.has_value()) {
            FAIL() << "The resource fixture must declare the selected slot";
          }
          ASSERT_TRUE(bind_resource(bindings, *selection, owner));
        } else {
          const auto& selection = fixture.sources[supplied];
          if (!selection.has_value()) {
            FAIL() << "The FD fixture must declare the selected source";
          }
          ASSERT_TRUE(essential::bind_fd(bindings, *selection, essential::borrow_fd(pipe[0])));
          ASSERT_EQ(::write(pipe[1], "x", 1), 1);
        }
        auto session = detail::run_async_worker(
            fixture.plan, fixture.group(selected == 0U ? "first" : "second"), std::move(bindings));
        const bool finished = session.wait_for(5s);
        if (!finished)
          session.request_stop();
        session.wait();
        ::close(pipe[0]);
        ::close(pipe[1]);
        ASSERT_TRUE(finished);
        EXPECT_EQ(session.termination(),
                  foreign ? RunTermination::kFailed : RunTermination::kRequestedCompleted);
        EXPECT_EQ((selected == 0U ? fixture.first : fixture.second)->computes, foreign ? 0U : 1U);
        EXPECT_EQ((selected == 0U ? fixture.second : fixture.first)->starts, 0U);
        if (foreign) {
          EXPECT_EQ(fixture.first->starts + fixture.second->starts, 0U);
          EXPECT_NE(format_diagnostics(session.diagnostics(), fixture.plan.graph())
                        .find("FOREIGN_PROCESS_GROUP"),
                    std::string::npos);
        }
        // Both failed admission and completed teardown release exclusive resource ownership.
        EXPECT_TRUE(owner->try_acquire_use());
      }
    }
  }
}
}  // namespace
}  // namespace holoscan
