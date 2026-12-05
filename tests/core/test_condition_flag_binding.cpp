/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <gtest/gtest.h>
#include <chrono>
#include <holoscan/core/compile.hpp>
#include <holoscan/core/condition_selector.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/time/realtime_clock.hpp>
#include <utility>

namespace holoscan {
namespace {
using namespace std::chrono_literals;
class FlagConsumer final : public Operator<> {
 public:
  static inline unsigned computes{};
  Contract contract() const override {
    return Contract{}.trigger(
        OnCondition{condition_flag("ready", {.poll_period = 1ms, .invocation_budget = 500ms}),
                    ConditionFiring::kRisingEdge});
  }
  expected<void, Error> compute(ExecutionContext& context) override {
    ++computes;
    context.request_completion();
    return {};
  }
};

// REQ: OPERATOR-079
// REQ: OPERATOR-086
TEST(ConditionFlagBinding, SelectionAndNativeStateSurviveGraphAndWrapperDestruction) {
  ExecutionPlan plan;
  ConditionSelector selected;
  {
    Graph graph{"flag"};
    auto op = graph.op<FlagConsumer>("flag");
    selected = select_condition(op, "ready");
    EXPECT_THROW(static_cast<void>(select_condition(op, "wrong")), RuntimeError);
    op.set_params(NoParams{});
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    plan = compile(graph);
    ASSERT_TRUE(plan.ok()) << plan.json();
  }
  FlagConsumer::computes = 0;
  for (unsigned run = 0; run < 2U; ++run) {
    RunBindings bindings;
    {
      const ConditionFlag flag{true};
      ASSERT_TRUE(bind_condition_flag(bindings, selected, flag));
      EXPECT_FALSE(bind_condition_flag(bindings, selected, flag));
    }
    auto session = run_async(plan, std::move(bindings));
    ASSERT_TRUE(session.wait_for(5s));
    session.wait();
    EXPECT_EQ(session.termination(), RunTermination::kRequestedCompleted);
  }
  EXPECT_EQ(FlagConsumer::computes, 2U);
}

// REQ: OPERATOR-079
// REQ: OPERATOR-086
TEST(ConditionFlagBinding, MissingAndForeignFlagRejectBeforeCompute) {
  Graph graph{"flag"};
  graph.op<FlagConsumer>("flag");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok());
  FlagConsumer::computes = 0;
  auto missing = run_async(plan);
  missing.wait();
  EXPECT_EQ(missing.termination(), RunTermination::kFailed);
  Graph other{"flag"};
  const auto foreign = other.op<FlagConsumer>("flag");
  RunBindings wrong;
  ASSERT_TRUE(bind_condition_flag(wrong, select_condition(foreign, "ready"), ConditionFlag{true}));
  auto rejected = run_async(plan, std::move(wrong));
  rejected.wait();
  EXPECT_EQ(rejected.termination(), RunTermination::kFailed);
  EXPECT_EQ(FlagConsumer::computes, 0U);
}
}  // namespace
}  // namespace holoscan
