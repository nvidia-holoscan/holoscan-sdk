/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <holoscan/channel/pod_type.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include "compile_test_graph.hpp"
#include "compiler/execution_plan_state.hpp"

namespace holoscan {

struct DefaultContractPayload {
  std::uint32_t value{};
};

template <>
struct ChannelTypeIdentity<DefaultContractPayload> {
  static constexpr std::string_view name = "holoscan.test.DefaultContractPayload";
  static constexpr std::uint32_t version = 1U;
};

template <>
struct ChannelPodLayout<DefaultContractPayload> {
  static constexpr auto fields = pod_fields(
      pod_field("value", &DefaultContractPayload::value, offsetof(DefaultContractPayload, value)));
};

namespace {

enum class DefaultContractMode { kOmitted, kEach, kAny, kPartial };

class DefaultContractSource : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override { spec.output(out).nominal_rate(Rate::hz(1000U)); }
  Contract contract() const override {
    Contract result;
    result.trigger(OnClock{.period = std::chrono::milliseconds{1}})
        .complete_after(ComputeCalls{.limit = 10U});
    return result;
  }
  expected<void, Error> compute(ExecutionContext&) override {
    return out.emit(DefaultContractPayload{++next_});
  }
  Output<DefaultContractPayload> out{"out"};

 private:
  std::uint32_t next_{};
};

class DefaultContractSink : public Operator<> {
 public:
  DefaultContractSink(DefaultContractMode mode, std::shared_ptr<std::vector<std::uint32_t>> values,
                      bool extra_input = false)
      : mode_(mode), values_(std::move(values)), extra_input_(extra_input) {}
  void setup(OperatorSpec& spec) override {
    // The connected port deliberately has neither the first declaration nor a conventional name.
    if (extra_input_) {
      spec.input(unwired);
    }
    spec.input(arrivals);
  }
  Contract contract() const override {
    Contract result;
    if (mode_ == DefaultContractMode::kEach) {
      result.trigger(OnEach{arrivals});
    } else if (mode_ == DefaultContractMode::kAny) {
      result.trigger(OnAnyInput{});
    } else if (mode_ == DefaultContractMode::kPartial) {
      result.input(arrivals, Exact{}).on_missing(arrivals, Skip{});
    }
    return result;
  }
  expected<void, Error> compute(ExecutionContext&) override {
    HOLOSCAN_TRY(const auto value, arrivals.receive_data());
    values_->push_back(value.value);
    return {};
  }
  Input<DefaultContractPayload> unwired{"a_unwired"};
  Input<DefaultContractPayload> arrivals{"z_actual_connected"};

 private:
  DefaultContractMode mode_;
  std::shared_ptr<std::vector<std::uint32_t>> values_;
  bool extra_input_{};
};

class DefaultContractRelay : public Operator<> {
 public:
  explicit DefaultContractRelay(DefaultContractMode mode) : mode_(mode) {}
  void setup(OperatorSpec& spec) override {
    spec.input(in);
    spec.output(out).follows(in);
  }
  Contract contract() const override {
    Contract result;
    if (mode_ == DefaultContractMode::kEach) {
      result.trigger(OnEach{in});
    }
    return result;
  }
  expected<void, Error> compute(ExecutionContext&) override {
    HOLOSCAN_TRY(const auto value, in.receive_data());
    return out.emit(value);
  }
  Input<DefaultContractPayload> in{"in"};
  Output<DefaultContractPayload> out{"out"};

 private:
  DefaultContractMode mode_;
};

ExecutionPlan default_contract_plan(DefaultContractMode mode,
                                    std::shared_ptr<std::vector<std::uint32_t>> values,
                                    bool pinned_depth = false, bool extra_input = false,
                                    bool with_relay = false, std::uint32_t pinned_value = 4U) {
  Graph graph{"default-contract"};
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto source = graph.op<DefaultContractSource>("source");
  const auto sink = graph.op<DefaultContractSink>("sink", mode, std::move(values), extra_input);
  const auto add = [&](const auto& out, const auto& in) {
    graph.add_flow(out,
                   in,
                   ConnectionOptions{.queue_depth = pinned_depth ? std::optional{pinned_value}
                                                                 : std::nullopt});
  };
  if (with_relay) {
    const auto relay = graph.op<DefaultContractRelay>("relay", mode);
    add(source->out, relay->in);
    add(relay->out, sink->arrivals);
  } else {
    add(source->out, sink->arrivals);
  }
  return compile(graph);
}

// REQ: CONTRACT-026
TEST(CompileDefaultContract, OmissionMatchesEachGeometryEligibilityAndDelivery) {
  for (const bool with_relay : {false, true}) {
    for (const bool pinned : {false, true}) {
      auto explicit_values = std::make_shared<std::vector<std::uint32_t>>();
      auto omitted_values = std::make_shared<std::vector<std::uint32_t>>();
      const auto authored = default_contract_plan(
          DefaultContractMode::kEach, explicit_values, pinned, false, with_relay);
      const auto omitted = default_contract_plan(
          DefaultContractMode::kOmitted, omitted_values, pinned, false, with_relay);
      ASSERT_TRUE(authored.ok()) << authored.json();
      ASSERT_TRUE(omitted.ok()) << omitted.json();
      ASSERT_EQ(authored.temporal_triggers().size(), with_relay ? 3U : 2U);
      ASSERT_EQ(omitted.temporal_triggers().size(), with_relay ? 3U : 2U);
      const auto sink_trigger = [](const ExecutionPlan& plan) -> const TemporalTriggerPlanRecord& {
        return *std::find_if(
            plan.temporal_triggers().begin(),
            plan.temporal_triggers().end(),
            [](const auto& trigger) { return trigger.kind != TemporalRecordTriggerKind::kClock; });
      };
      const auto& expected = sink_trigger(authored);
      const auto& actual = sink_trigger(omitted);
      EXPECT_EQ(actual.kind, TemporalRecordTriggerKind::kEach);
      EXPECT_EQ(actual.trigger_input, expected.trigger_input);
      EXPECT_EQ(actual.presence_guaranteed_inputs, expected.presence_guaranteed_inputs);
      EXPECT_EQ(actual.bounded_state_capacity, expected.bounded_state_capacity);
      EXPECT_EQ(actual.origin, TemporalRecordOrigin::kCoreSynthesized);
      EXPECT_EQ(expected.origin, TemporalRecordOrigin::kAuthored);
      ASSERT_EQ(omitted.payload_edges().size(), with_relay ? 2U : 1U);
      EXPECT_EQ(omitted.payload_edges().front().queue_depth,
                authored.payload_edges().front().queue_depth);
      ASSERT_EQ(omitted.queue_sizing_recipes().size(), with_relay ? 2U : 1U);
      EXPECT_EQ(omitted.queue_sizing_recipes().front().origin,
                authored.queue_sizing_recipes().front().origin);
      EXPECT_EQ(omitted.accumulation_horizons().size(), authored.accumulation_horizons().size());
      const auto* authored_state = detail::ExecutionPlanAccess::state(authored);
      const auto* omitted_state = detail::ExecutionPlanAccess::state(omitted);
      ASSERT_NE(authored_state, nullptr);
      ASSERT_NE(omitted_state, nullptr);
      EXPECT_EQ(omitted_state->inline_partition_execution.has_value(),
                authored_state->inline_partition_execution.has_value());
      EXPECT_EQ(omitted_state->closed_island_activations.size(),
                authored_state->closed_island_activations.size());
      if (with_relay) {
        ASSERT_TRUE(authored_state->inline_partition_execution.has_value());
      }
      if (pinned) {
        EXPECT_EQ(omitted.payload_edges().front().queue_depth, 4U);
      } else {
        EXPECT_EQ(omitted.queue_sizing_recipes().front().origin,
                  QueueDepthOrigin::kRateAndContractDerived);
      }
      for (const auto* plan : {&authored, &omitted}) {
        auto session = run_async(*plan);
        session.wait();
        EXPECT_EQ(session.termination(), RunTermination::kCompleted);
        EXPECT_TRUE(session.diagnostics().empty());
      }
      EXPECT_EQ(*omitted_values, *explicit_values);
      EXPECT_EQ(*omitted_values, (std::vector<std::uint32_t>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}));
    }
  }
}

// REQ: CONTRACT-026
TEST(CompileDefaultContract, OmissionPreservesEligibleClosedIslandAtExactDepthOne) {
  const auto authored = default_contract_plan(DefaultContractMode::kEach,
                                              std::make_shared<std::vector<std::uint32_t>>(),
                                              true,
                                              false,
                                              false,
                                              1U);
  const auto omitted = default_contract_plan(DefaultContractMode::kOmitted,
                                             std::make_shared<std::vector<std::uint32_t>>(),
                                             true,
                                             false,
                                             false,
                                             1U);
  ASSERT_TRUE(authored.ok()) << authored.json();
  ASSERT_TRUE(omitted.ok()) << omitted.json();
  const auto* a = detail::ExecutionPlanAccess::state(authored);
  const auto* b = detail::ExecutionPlanAccess::state(omitted);
  ASSERT_NE(a, nullptr);
  ASSERT_NE(b, nullptr);
  ASSERT_EQ(a->closed_island_activations.size(), 1U);
  EXPECT_EQ(b->closed_island_activations.size(), a->closed_island_activations.size());
}

// REQ: CONTRACT-026
TEST(CompileDefaultContract, PreservesAuthoredAnyPartialErrorsAndUnselectedInputs) {
  auto values = std::make_shared<std::vector<std::uint32_t>>();
  const auto any = default_contract_plan(DefaultContractMode::kAny, values);
  ASSERT_TRUE(any.ok()) << any.json();
  EXPECT_EQ(any.temporal_triggers().front().kind, TemporalRecordTriggerKind::kAnyInput);
  EXPECT_EQ(any.temporal_triggers().front().origin, TemporalRecordOrigin::kAuthored);
  EXPECT_FALSE(default_contract_plan(DefaultContractMode::kPartial, values).ok());
  const auto extra = default_contract_plan(DefaultContractMode::kOmitted, values, false, true);
  const auto explicit_extra =
      default_contract_plan(DefaultContractMode::kEach, values, false, true);
  EXPECT_EQ(extra.ok(), explicit_extra.ok());
  ASSERT_TRUE(extra.ok()) << extra.json();
  EXPECT_EQ(extra.temporal_triggers().front().trigger_input,
            explicit_extra.temporal_triggers().front().trigger_input);
}

// REQ: CONTRACT-026
TEST(CompileDefaultContract, MultipleConnectedInputsKeepAnyInputDefault) {
  Graph graph{"multiple-connected"};
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto first = graph.op<DefaultContractSource>("first");
  const auto second = graph.op<DefaultContractSource>("second");
  const auto sink = graph.op<DefaultContractSink>(
      "sink", DefaultContractMode::kOmitted, std::make_shared<std::vector<std::uint32_t>>(), true);
  graph.add_flow(first->out, sink->unwired);
  graph.add_flow(second->out, sink->arrivals);
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto trigger = std::find_if(
      plan.temporal_triggers().begin(), plan.temporal_triggers().end(), [](const auto& t) {
        return t.origin == TemporalRecordOrigin::kCoreSynthesized;
      });
  ASSERT_NE(trigger, plan.temporal_triggers().end());
  EXPECT_EQ(trigger->kind, TemporalRecordTriggerKind::kAnyInput);
}

// REQ: CONTRACT-026
TEST(CompileDefaultContract, AConnectedInputHasOneProducerAndResolvesOnce) {
  Graph graph{"one-connected-port"};
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto first = graph.op<DefaultContractSource>("first");
  const auto second = graph.op<DefaultContractSource>("second");
  const auto sink = graph.op<DefaultContractSink>(
      "sink", DefaultContractMode::kOmitted, std::make_shared<std::vector<std::uint32_t>>());
  graph.add_flow(first->out, sink->arrivals);
  try {
    graph.add_flow(second->out, sink->arrivals);
    FAIL() << "a second producer must not be admitted on one input";
  } catch (const RuntimeError& error) {
    EXPECT_NE(std::string{error.what()}.find("GRAPH_INPUT_FANIN_UNSUPPORTED"), std::string::npos);
  }
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto trigger = std::find_if(
      plan.temporal_triggers().begin(), plan.temporal_triggers().end(), [](const auto& row) {
        return row.origin == TemporalRecordOrigin::kCoreSynthesized;
      });
  ASSERT_NE(trigger, plan.temporal_triggers().end());
  EXPECT_EQ(trigger->kind, TemporalRecordTriggerKind::kEach);
}

// REQ: CONTRACT-026
TEST(CompileDefaultContract, DisconnectedEmptyContractRemainsInert) {
  Graph graph{"inert"};
  (void)graph.op<DefaultContractSink>(
      "sink", DefaultContractMode::kOmitted, std::make_shared<std::vector<std::uint32_t>>());
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  EXPECT_TRUE(plan.temporal_triggers().empty());
}

}  // namespace
}  // namespace holoscan
