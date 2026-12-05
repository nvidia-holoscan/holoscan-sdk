/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <concepts>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/condition_selector.hpp>
#include <holoscan/core/diagnostic.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/lifecycle.hpp>
#include <holoscan/core/parameter_schema.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/source_selector.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include "core/source_selector_internal.hpp"

namespace holoscan {
namespace {

template <typename Source>
constexpr bool has_direct_binding_origin =
    requires(const LifecycleContext& context, const Source& source) {
      { context.binding_origin(source) } -> std::same_as<expected<BindingOrigin, Error>>;
    };

// REQ: OPERATOR-089
TEST(SourceSelector, LifecycleOriginAcceptsDirectDeclaredSourceObjects) {
  EXPECT_TRUE(has_direct_binding_origin<ReadableSource>);
  EXPECT_TRUE(has_direct_binding_origin<NotificationSource>);
  EXPECT_TRUE(has_direct_binding_origin<DoorbellSource>);
  EXPECT_FALSE(has_direct_binding_origin<ConditionBinding>);
  EXPECT_FALSE(has_direct_binding_origin<ConditionSelector>);
}

struct SelectedConditionParams {
  std::int64_t budget_ms{500};
};
HOLOSCAN_PARAM_SCHEMA(SelectedConditionParams,
                      holoscan::param_schema("holoscan.test.SelectedConditionParams", 1),
                      holoscan::field<&SelectedConditionParams::budget_ms>("budget_ms"));

class SelectedCondition final : public Operator<SelectedConditionParams> {
 public:
  Contract contract() const override {
    return Contract{}.trigger(OnCondition{
        condition_flag("ready",
                       {.poll_period = std::chrono::milliseconds{1},
                        .invocation_budget = std::chrono::milliseconds{params().budget_ms}}),
        ConditionFiring::kRisingEdge});
  }
  expected<void, Error> compute(ExecutionContext& context) override {
    context.request_completion();
    return {};
  }
};

// REQ: OPERATOR-086
TEST(SourceSelector, ConditionSelectionPreservesNormalizationFailureBeforeNameLookup) {
  Graph graph{"condition-selection"};
  auto op = graph.op<SelectedCondition>("selected-condition");
  op.set_params(SelectedConditionParams{.budget_ms = 0});
  try {
    static_cast<void>(select_condition(op, "ready"));
    FAIL() << "invalid Condition options were accepted";
  } catch (const RuntimeError& error) {
    EXPECT_EQ(error.code(), ErrorCode::kInvalidArgument) << error.what();
    const std::string message{error.what()};
    EXPECT_NE(message.find("CONDITION_OPTIONS_INVALID"), std::string::npos) << message;
    EXPECT_NE(message.find("selected-condition"), std::string::npos) << message;
    EXPECT_NE(message.find("ready"), std::string::npos) << message;
  }
  op.set_params(SelectedConditionParams{});
  EXPECT_TRUE(select_condition(op, "ready"));
  try {
    static_cast<void>(select_condition(op, "missing"));
    FAIL() << "valid but absent Condition was accepted";
  } catch (const RuntimeError& error) {
    EXPECT_EQ(error.code(), ErrorCode::kNotFound);
    EXPECT_NE(std::string{error.what()}.find("CONDITION_NOT_FOUND"), std::string::npos);
  }
}

// REQ: OPERATOR-086
TEST(SourceSelector, NormalizationContextTruncatesOnlyCompleteUtf8Characters) {
  const std::string prefix(95U, 'a');
  const std::string name = prefix + "é-long-name";
  Graph graph{"condition-utf8"};
  auto op = graph.op<SelectedCondition>(name);
  op.set_params(SelectedConditionParams{.budget_ms = 0});
  try {
    static_cast<void>(select_condition(op, name));
    FAIL() << "invalid Condition options were accepted";
  } catch (const RuntimeError& error) {
    const std::string message{error.what()};
    EXPECT_EQ(error.code(), ErrorCode::kInvalidArgument);
    EXPECT_TRUE(detail::valid_utf8(message));
    EXPECT_NE(message.find("CONDITION_OPTIONS_INVALID"), std::string::npos);
    EXPECT_NE(message.find(" operator=" + prefix + "... condition=" + prefix + "..."),
              std::string::npos);
    EXPECT_EQ(message.find("é"), std::string::npos);
  }
}

// REQ: OPERATOR-086
TEST(SourceSelector, ConditionSelectionBeforeParameterChangeStaysStale) {
  Graph graph{"condition-params"};
  auto op = graph.op<SelectedCondition>("condition");
  const auto old_selection = select_condition(op, "ready");
  op.set_params(SelectedConditionParams{.budget_ms = 250});
  const auto current_selection = select_condition(op, "ready");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();

  RunBindings old_bindings;
  ASSERT_TRUE(bind_condition_flag(old_bindings, old_selection, ConditionFlag{true}));
  auto rejected = run_async(plan, std::move(old_bindings));
  rejected.wait();
  EXPECT_EQ(rejected.termination(), RunTermination::kFailed);
  EXPECT_TRUE(std::ranges::any_of(rejected.diagnostics(), [](const Diagnostic& diagnostic) {
    return diagnostic.detail && diagnostic.source.vertex.value != 0U &&
           diagnostic.detail->operator_path == "condition" &&
           diagnostic.detail->error.message.find("BINDING_SOURCE_CHANGED") != std::string::npos;
  }));

  RunBindings current_bindings;
  ASSERT_TRUE(bind_condition_flag(current_bindings, current_selection, ConditionFlag{true}));
  auto accepted = run_async(plan, std::move(current_bindings));
  ASSERT_TRUE(accepted.wait_for(std::chrono::seconds{5}));
  accepted.wait();
  EXPECT_EQ(accepted.termination(), RunTermination::kRequestedCompleted);
  EXPECT_TRUE(accepted.diagnostics().empty());
}

class SelectedReadable final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.readable_source(ready_, "ready");
    spec.readable_source(unused_, "unused");
  }
  Contract contract() const override {
    Contract value;
    value.trigger(OnReadable{ready_});
    return value;
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }

 private:
  ReadableSource ready_;
  ReadableSource unused_;
};

class SelectedChild final : public Graph {
 public:
  const OperatorHandle<SelectedReadable>& source() const {
    if (!source_.has_value())
      throw RuntimeError{Error{ErrorCode::kNotReady}};
    return *source_;
  }
  ClockKey timeline() const { return timeline_; }

 protected:
  void compose() override {
    source_ = op<SelectedReadable>("same-local-name");
    timeline_ = import_clock("timeline");
    set_default_clock(timeline_);
  }

 private:
  std::optional<OperatorHandle<SelectedReadable>> source_;
  ClockKey timeline_;
};

static_assert(std::copy_constructible<SourceSelector<ReadableSource>>);
static_assert(
    !std::is_convertible_v<SourceSelector<ReadableSource>, SourceSelector<NotificationSource>>);

// REQ: OPERATOR-093
// REQ: OPERATOR-088
TEST(SourceSelector, ChecksNameAndKindWithoutExposingPrivateMembers) {
  Graph graph{"selection"};
  const auto op = graph.op<SelectedReadable>("source");
  EXPECT_TRUE(select_source<ReadableSource>(op, "ready"));
  EXPECT_THROW(static_cast<void>(select_source<ReadableSource>(op, "misspelled")), RuntimeError);
  EXPECT_THROW(static_cast<void>(select_source<NotificationSource>(op, "ready")), RuntimeError);
}

// REQ: OPERATOR-088
TEST(SourceSelector, PreservesRegistrationAcrossReconstructionAndGraphDestruction) {
  SourceSelector<ReadableSource> selector;
  ExecutionPlan plan;
  {
    Graph graph{"selection"};
    auto op = graph.op<SelectedReadable>("source");
    selector = select_source<ReadableSource>(op, "ready");
    op.set_params(NoParams{});
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    plan = compile(graph);
    ASSERT_TRUE(plan.ok()) << plan.json();
  }
  const auto resolved = detail::SourceSelectorAccess::resolve(plan, selector);
  ASSERT_TRUE(resolved);
  EXPECT_TRUE(static_cast<bool>(*resolved));

  Graph foreign{"selection"};
  foreign.op<SelectedReadable>("source");
  foreign.set_default_clock(foreign.add_clock<RealtimeClock>("clock"));
  const auto other = compile(foreign);
  ASSERT_TRUE(other.ok()) << other.json();
  EXPECT_FALSE(detail::SourceSelectorAccess::resolve(other, selector));
}

// REQ: OPERATOR-088
TEST(SourceSelector, SeparatesIdenticallyNamedEmbeddedRegistrationsAndRejectsUnusedSources) {
  Graph root{"root"};
  const auto clock = root.add_clock<RealtimeClock>("clock");
  const auto left = root.embed<SelectedChild>("left");
  const auto right = root.embed<SelectedChild>("right");
  root.bind_clock(left, left->timeline(), clock);
  root.bind_clock(right, right->timeline(), clock);
  const auto left_ready = select_source<ReadableSource>(left->source(), "ready");
  const auto right_ready = select_source<ReadableSource>(right->source(), "ready");
  const auto unused = select_source<ReadableSource>(left->source(), "unused");
  const auto plan = compile(root);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto first = detail::SourceSelectorAccess::resolve(plan, left_ready);
  const auto second = detail::SourceSelectorAccess::resolve(plan, right_ready);
  ASSERT_TRUE(first);
  ASSERT_TRUE(second);
  EXPECT_NE(*first, *second);
  EXPECT_FALSE(detail::SourceSelectorAccess::resolve(plan, unused));
  EXPECT_FALSE(detail::SourceSelectorAccess::resolve(plan, SourceSelector<ReadableSource>{}));
}

}  // namespace
}  // namespace holoscan
