/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/readiness_source.hpp>
#include <holoscan/time/manual_clock.hpp>

#include "compiler/execution_plan_state.hpp"
#include "compiler/plan_artifact_serialization.hpp"

namespace holoscan::test {
namespace {
using namespace std::chrono_literals;

class ContinuationSource final : public Operator<> {
 public:
  ContinuationSource(bool enabled, bool seed) : enabled_(enabled), seed_(seed) {}
  void setup(OperatorSpec& spec) override {
    spec.output(output, "output");
    spec.notification_source(notified, "notified").capacity(2U).sender_reference_capacity(1U);
  }
  Contract contract() const override {
    Contract result;
    result.trigger(OnNotified{notified});
    if (enabled_) {
      result.allow_continuation();
    }
    if (seed_) {
      result.seed_on_run_start();
    }
    return result;
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }
  Output<std::uint32_t> output;
  NotificationSource notified;

 private:
  bool enabled_;
  bool seed_;
};

class OptionalNotificationContinuation final : public Operator<> {
 public:
  OptionalNotificationContinuation(bool enabled, bool seed) : enabled_(enabled), seed_(seed) {}
  void setup(OperatorSpec& spec) override {
    spec.input(input, "input").optional();
    spec.notification_source(notified, "notified").capacity(2U).sender_reference_capacity(1U);
  }
  Contract contract() const override {
    Contract result;
    result.trigger(OnNotified{notified}).input(input, Exact{}).on_missing(input, SafeDefault{});
    if (enabled_) {
      result.allow_continuation();
    }
    if (seed_) {
      result.seed_on_run_start();
    }
    return result;
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }
  Input<std::uint32_t> input;
  NotificationSource notified;

 private:
  bool enabled_;
  bool seed_;
};

class ContinuationConsumer final : public Operator<> {
 public:
  explicit ContinuationConsumer(bool each) : each_(each) {}
  void setup(OperatorSpec& spec) override { spec.input(input, "input"); }
  Contract contract() const override {
    Contract result;
    if (each_) {
      result.trigger(OnEach{input});
    } else {
      result.trigger(OnAnyInput{});
    }
    result.allow_continuation();
    return result;
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }
  Input<std::uint32_t> input;

 private:
  bool each_;
};

ExecutionPlan source_pair(bool enabled, bool seed, bool reverse = false) {
  Graph graph{"continuation-pair"};
  auto add = [&](const char* name) {
    auto source = graph.op<ContinuationSource>(name, enabled, seed);
    graph.partition(name).add(source);
  };
  if (reverse) {
    add("z-source");
    add("a-source");
  } else {
    add("a-source");
    add("z-source");
  }
  graph.set_default_clock(graph.add_clock<ManualClock>("clock", std::int64_t{0}));
  return compile(graph);
}

// REQ: CONTRACT-035
TEST(CompileContinuation, OrdinaryContractsOmitContinuationPolicy) {
  const auto plan = source_pair(false, false);
  ASSERT_TRUE(plan.ok()) << plan.json();
  EXPECT_TRUE(plan.operator_continuations().empty());
  EXPECT_EQ(plan.json().find("\"operator_continuations\""), std::string_view::npos);
}

// REQ: CONTRACT-035
TEST(CompileContinuation, CanonicalizesAndHashesOptInAndSeedPolicy) {
  const auto ordinary = source_pair(false, false);
  const auto opted = source_pair(true, false);
  const auto seeded = source_pair(true, true);
  const auto reversed = source_pair(true, true, true);
  ASSERT_TRUE(ordinary.ok()) << ordinary.json();
  ASSERT_TRUE(opted.ok()) << opted.json();
  ASSERT_TRUE(seeded.ok()) << seeded.json();
  ASSERT_TRUE(reversed.ok()) << reversed.json();
  ASSERT_EQ(seeded.operator_continuations().size(), 2U);
  EXPECT_EQ(seeded.json(), reversed.json());
  EXPECT_EQ(seeded.digest(), reversed.digest());
  EXPECT_NE(ordinary.digest(), opted.digest());
  EXPECT_NE(opted.digest(), seeded.digest());
  EXPECT_LT(seeded.operator_continuations()[0].owner.id,
            seeded.operator_continuations()[1].owner.id);
  for (std::size_t index = 0; index < 2U; ++index) {
    const auto& record = seeded.operator_continuations()[index];
    EXPECT_TRUE(record.owner.plan_bound());
    EXPECT_TRUE(record.seed_on_run_start);
    EXPECT_FALSE(opted.operator_continuations()[index].seed_on_run_start);
    EXPECT_EQ(record.owner, seeded.temporal_triggers()[index].owner);
    EXPECT_NE(record.owner.plan_generation,
              opted.operator_continuations()[index].owner.plan_generation);
  }
}

// Both original input-trigger forms must lower in same- and split-partition graphs.
// REQ: CONTRACT-035
TEST(CompileContinuation, AcceptsInputTriggersInSameAndSplitPartitions) {
  for (const bool each : {false, true}) {
    for (const bool split : {false, true}) {
      SCOPED_TRACE(each);
      SCOPED_TRACE(split);
      Graph graph{"continuation-input"};
      auto source = graph.op<ContinuationSource>("source", false, false);
      auto sink = graph.op<ContinuationConsumer>("sink", each);
      graph.add_flow(source->output, sink->input, ConnectionOptions{.queue_depth = 1U});
      if (split) {
        graph.partition("source").add(source);
        graph.partition("sink").add(sink);
      } else {
        graph.partition("source").add(source).add(sink);
      }
      graph.set_default_clock(graph.add_clock<ManualClock>("clock", std::int64_t{0}));
      const auto plan = compile(graph);
      ASSERT_TRUE(plan.ok()) << plan.json();
      ASSERT_EQ(plan.operator_continuations().size(), 1U);
      const auto& policy = plan.operator_continuations().front();
      EXPECT_FALSE(policy.seed_on_run_start);
      const auto triggers = plan.temporal_triggers();
      const auto found = std::find_if(triggers.begin(), triggers.end(), [&](const auto& row) {
        return row.owner == policy.owner;
      });
      ASSERT_NE(found, triggers.end());
      EXPECT_EQ(found->kind,
                each ? TemporalRecordTriggerKind::kEach : TemporalRecordTriggerKind::kAnyInput);
    }
  }
}

// REQ: CONTRACT-035
TEST(CompileContinuation, RejectsSeedWithoutOptInWithCauseAndOwner) {
  // Key setup: The source has a valid notification trigger but seeds without continuation opt-in.
  Graph graph{"seed-without-continuation"};
  const auto source = graph.op<ContinuationSource>("source", false, true);
  graph.partition("source").add(source);
  graph.set_default_clock(graph.add_clock<ManualClock>("clock", std::int64_t{0}));
  const auto plan = compile(graph);
  ASSERT_FALSE(plan.ok());
  const auto diagnostic = std::ranges::find_if(
      plan.diagnostics(), [](const auto& row) { return row.token == "TEMPORAL_CONTRACT_INVALID"; });
  // Key assertion: The outer contract diagnostic preserves both the actionable cause and owner.
  ASSERT_NE(diagnostic, plan.diagnostics().end()) << plan.json();
  ASSERT_TRUE(diagnostic->detail);
  EXPECT_EQ(diagnostic->detail->operator_path, "source");
  EXPECT_EQ(diagnostic->detail->operation, DiagnosticOperation::kContract);
  EXPECT_EQ(diagnostic->detail->error.code, ErrorCode::kInvalidArgument);
  EXPECT_NE(diagnostic->detail->error.message.find("CONTINUATION_SEED:"), std::string::npos);
}

// REQ: CONTRACT-035
TEST(CompileContinuation, RejectsNotificationContinuationWithUnconnectedOptionalInput) {
  for (const auto [enabled, seed] : {std::pair{false, false}, {true, false}, {true, true}}) {
    SCOPED_TRACE(enabled);
    SCOPED_TRACE(seed);
    Graph graph{"optional-notification-continuation"};
    auto op = graph.op<OptionalNotificationContinuation>("source", enabled, seed);
    graph.partition("source").add(op);
    graph.set_default_clock(graph.add_clock<ManualClock>("clock", std::int64_t{0}));
    // Key setup: The optional declared input is disconnected, so connected-count validation alone
    // cannot identify this unsupported notification continuation.
    const auto plan = compile(graph);
    EXPECT_EQ(plan.ok(), !enabled) << plan.json();
    EXPECT_TRUE(plan.operator_continuations().empty());
    if (enabled) {
      const auto diagnostic = std::ranges::find_if(plan.diagnostics(), [](const auto& row) {
        return row.token == "TEMPORAL_CONTRACT_INVALID";
      });
      // Key assertion: Both seeded and unseeded rejection retain the trigger cause and this owner.
      ASSERT_NE(diagnostic, plan.diagnostics().end()) << plan.json();
      ASSERT_TRUE(diagnostic->detail);
      EXPECT_EQ(diagnostic->detail->operator_path, "source");
      EXPECT_EQ(diagnostic->detail->operation, DiagnosticOperation::kContract);
      EXPECT_EQ(diagnostic->detail->error.code, ErrorCode::kInvalidArgument);
      EXPECT_NE(diagnostic->detail->error.message.find("CONTINUATION_TRIGGER:"), std::string::npos);
      EXPECT_NE(diagnostic->detail->error.message.find("zero declared input ports"),
                std::string::npos);
    }
  }
}

// Do not accept stale, duplicate or non-admitted policy records merely because their JSON is valid.
// REQ: CONTRACT-035
TEST(CompileContinuation, RejectsMalformedOwnerAndTriggerPolicies) {
  const auto plan = source_pair(true, true);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto retained = detail::ExecutionPlanAccess::retain(plan);
  const std::vector<std::function<void(detail::ExecutionPlanState&)>> mutations{
      [](auto& state) { state.operator_continuations.push_back(state.operator_continuations[0]); },
      [](auto& state) { state.operator_continuations[0].owner = {}; },
      [](auto& state) { state.operator_continuations[0].owner.plan_generation = {}; },
      [](auto& state) {
        state.temporal_triggers[0].origin = TemporalRecordOrigin::kCoreSynthesized;
      },
      [](auto& state) { state.temporal_triggers[0].kind = TemporalRecordTriggerKind::kClock; },
      [](auto& state) { state.temporal_triggers[0].readiness_source = {}; },
      [](auto& state) {
        state.operator_completion_rules.push_back({.owner = state.operator_continuations[0].owner});
      },
  };
  for (std::size_t index = 0; index < mutations.size(); ++index) {
    SCOPED_TRACE(index);
    auto changed = *retained;
    mutations[index](changed);
    EXPECT_FALSE(detail::finalize_plan_artifact(changed));
  }
}

}  // namespace
}  // namespace holoscan::test
