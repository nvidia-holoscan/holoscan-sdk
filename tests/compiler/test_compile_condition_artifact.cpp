/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include <holoscan/core/compile.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include "artifact_test_support.hpp"
#include "compiler/execution_plan_state.hpp"
#include "compiler/plan_artifact_serialization.hpp"
#include "compiler/plan_generation.hpp"
#include "core/graph_compiler_access.hpp"

namespace holoscan::condition_artifact_test {
struct Effects {
  unsigned creates{}, releases{}, stages{}, evaluations{}, computes{};
};
Effects& effects() {
  static Effects value;
  return value;
}
class Backend final : public NativeResource {
 public:
  bool ready() const noexcept {
    ++effects().evaluations;
    return true;
  }
};
}  // namespace holoscan::condition_artifact_test

namespace holoscan {
template <>
struct ResourceTraits<condition_artifact_test::Backend> {
  static constexpr std::string_view name = "holoscan.test.artifact.ConditionBackend.v1";
};
namespace {
using namespace std::chrono_literals;
using condition_artifact_test::Backend;
using condition_artifact_test::effects;

expected<std::shared_ptr<Backend>, Error> create_backend(LifecycleContext&) {
  ++effects().creates;
  return std::make_shared<Backend>();
}
expected<void, Error> release_backend(Backend&) noexcept {
  ++effects().releases;
  return {};
}
class ArtifactMemberCondition final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.lifecycle().stage(LifecycleStage::kConfigure, &ArtifactMemberCondition::configure);
  }
  Contract contract() const override {
    return Contract{}.trigger(OnCondition{
        condition(
            "member-ready",
            &ArtifactMemberCondition::ready,
            ConditionOptions{
                .poll_period = 2ms, .invocation_budget = 1us, .max_consecutive_overruns = 2U}),
        ConditionFiring::kRisingEdge});
  }
  expected<void, Error> compute(ExecutionContext&) override {
    ++effects().computes;
    return {};
  }

 private:
  LifecycleStatus configure(LifecycleContext&) noexcept {
    ++effects().stages;
    return LifecycleStatus::kOk;
  }
  bool ready() const noexcept {
    ++effects().evaluations;
    return true;
  }
};
class ArtifactResourceCondition final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.resource(
        backend_,
        "backend",
        BindingSupply::kExternalOrOperatorDefault,
        ResourceFactory<Backend>{&create_backend, &release_backend, LifecycleStage::kConfigure});
  }
  Contract contract() const override {
    return Contract{}.trigger(OnCondition{
        condition(
            "resource-ready",
            backend_,
            &Backend::ready,
            ConditionOptions{
                .poll_period = 3ms, .invocation_budget = 2us, .max_consecutive_overruns = 3U}),
        ConditionFiring::kLevelTriggered});
  }
  expected<void, Error> compute(ExecutionContext&) override {
    ++effects().computes;
    return {};
  }

 private:
  ResourceSlot<Backend> backend_;
};
class ArtifactFlagCondition final : public Operator<> {
 public:
  Contract contract() const override {
    return Contract{}.trigger(OnCondition{
        condition_flag("flag-ready",
                       ConditionOptions{.invocation_budget = 3us, .max_consecutive_overruns = 4U}),
        ConditionFiring::kLevelTriggered});
  }
  expected<void, Error> compute(ExecutionContext&) override {
    ++effects().computes;
    return {};
  }
};

// REQ: COMPILE-128
// REQ: COMPILE-132
// REQ: COMPILE-009
// REQ: COMPILE-135
TEST(CompileConditionArtifact, ReceiverFormsMatchNormalizedBaseline) {
  effects() = {};
  Graph graph{"condition-artifact"};
  const auto member = graph.op<ArtifactMemberCondition>("member");
  const auto resource = graph.op<ArtifactResourceCondition>("resource");
  const auto flag = graph.op<ArtifactFlagCondition>("flag");
  graph.partition("member-worker").add(member);
  graph.partition("resource-worker").add(resource);
  graph.partition("flag-worker").add(flag);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  CompileOptions placement;
  placement.deployment.bind_thread_placement("flag-worker",
                                             ThreadPlacement{.wake_mode = WakeMode::kBusyPoll});
  std::optional<std::string> first;
  for (unsigned iteration = 0; iteration < 2U; ++iteration) {
    const auto plan = compile(graph, placement);
    ASSERT_TRUE(plan.ok()) << plan.json();
    const auto state = detail::ExecutionPlanAccess::retain(plan);
    ASSERT_TRUE(state);
    ASSERT_EQ(state->readiness.size(), 3U);
    ASSERT_EQ(state->temporal_triggers.size(), 3U);
    const std::array<std::string_view, 3> owners{"member", "resource", "flag"};
    const std::array<std::string_view, 3> names{"member-ready", "resource-ready", "flag-ready"};
    for (std::size_t index = 0; index < state->readiness.size(); ++index) {
      const auto found =
          std::ranges::find(state->readiness, names[index], &ReadinessPlanRecord::name);
      ASSERT_NE(found, state->readiness.end());
      const auto& row = *found;
      ASSERT_TRUE(row.condition);
      const auto& condition = row.condition.value();
      EXPECT_EQ(row.kind, ReadinessSourceKind::kCondition);
      EXPECT_EQ(row.binding.family, ReadinessBindingFamily::kCondition);
      EXPECT_EQ(row.owner_path, owners[index]);
      EXPECT_EQ(row.name, names[index]);
      EXPECT_EQ(condition.name, row.name);
      EXPECT_EQ(row.plan_generation, state->plan_generation);
      EXPECT_EQ(row.requested_capacity, 1U);
      EXPECT_EQ(row.accepted_capacity, 1U);
      EXPECT_TRUE(row.referenced);
      EXPECT_TRUE(row.materialized);
      EXPECT_TRUE(row.resolved_clock.valid());
      EXPECT_EQ(row.initial_source_generation, 1U);
      EXPECT_EQ(row.initial_source_sequence, 0U);
      EXPECT_EQ(condition.options.invocation_budget, std::chrono::microseconds{index + 1U});
      EXPECT_EQ(condition.options.max_consecutive_overruns, index + 2U);
      const auto trigger = std::ranges::find(
          state->temporal_triggers, row.source_id, &TemporalTriggerPlanRecord::readiness_source);
      ASSERT_NE(trigger, state->temporal_triggers.end());
      EXPECT_EQ(trigger->reference_clock, row.resolved_clock);
      EXPECT_EQ(trigger->kind, TemporalRecordTriggerKind::kCondition);
    }
    const auto member_record =
        std::ranges::find(state->readiness, "member-ready", &ReadinessPlanRecord::name);
    const auto resource_record =
        std::ranges::find(state->readiness, "resource-ready", &ReadinessPlanRecord::name);
    const auto flag_record =
        std::ranges::find(state->readiness, "flag-ready", &ReadinessPlanRecord::name);
    ASSERT_NE(member_record, state->readiness.end());
    ASSERT_NE(resource_record, state->readiness.end());
    ASSERT_NE(flag_record, state->readiness.end());
    const auto& member_row = *member_record;
    const auto& resource_row = *resource_record;
    const auto& flag_row = *flag_record;
    EXPECT_EQ(static_cast<unsigned>(member_row.condition.value().firing), 0U);
    EXPECT_EQ(member_row.condition.value().options.poll_period, 2ms);
    EXPECT_TRUE(member_row.condition.value().resource.empty());
    EXPECT_TRUE(member_row.condition.value().resource_type.empty());
    EXPECT_FALSE(member_row.condition.value().external_flag);
    EXPECT_EQ(member_row.binding.supply, BindingSupply::kOperator);
    EXPECT_EQ(static_cast<unsigned>(resource_row.condition.value().firing), 1U);
    EXPECT_EQ(resource_row.condition.value().options.poll_period, 3ms);
    EXPECT_EQ(resource_row.condition.value().resource, "backend");
    EXPECT_EQ(resource_row.condition.value().resource_type, ResourceTraits<Backend>::name);
    EXPECT_FALSE(resource_row.condition.value().external_flag);
    EXPECT_EQ(resource_row.binding.supply, BindingSupply::kOperator);
    EXPECT_EQ(static_cast<unsigned>(flag_row.condition.value().firing), 1U);
    EXPECT_FALSE(flag_row.condition.value().options.poll_period);
    EXPECT_TRUE(flag_row.condition.value().resource.empty());
    EXPECT_TRUE(flag_row.condition.value().resource_type.empty());
    EXPECT_TRUE(flag_row.condition.value().external_flag);
    EXPECT_EQ(flag_row.binding.supply, BindingSupply::kExternalRequired);
    auto normalized = *state;
    detail::rebind_plan_generation(normalized, PlanGenerationId{1U});
    normalized.profile_manifest.target_triple = "normalized-target-triple";
    const auto finalized = detail::finalize_plan_artifact(normalized);
    ASSERT_TRUE(finalized) << finalized.error().message;
    const auto json = detail::artifact_test::normalized_artifact_json(normalized.json);
    if (first)
      EXPECT_EQ(json, *first);
    else
      first = json;
    auto changed = normalized;
    changed.json.clear();
    const auto changed_member =
        std::ranges::find(changed.readiness, "member-ready", &ReadinessPlanRecord::name);
    ASSERT_NE(changed_member, changed.readiness.end());
    ASSERT_TRUE(changed_member->condition);
    changed_member->condition.value().options.invocation_budget = 4us;
    const auto changed_result = detail::finalize_plan_artifact(changed);
    ASSERT_TRUE(changed_result) << changed_result.error().message;
    EXPECT_NE(changed.json, normalized.json);
    EXPECT_NE(changed.digest, normalized.digest);
  }
  EXPECT_EQ(effects().creates, 0U);
  EXPECT_EQ(effects().releases, 0U);
  EXPECT_EQ(effects().stages, 0U);
  EXPECT_EQ(effects().evaluations, 0U);
  EXPECT_EQ(effects().computes, 0U);
  ASSERT_TRUE(first);
  RecordProperty("normalized_artifact_json", *first);
  const auto path = std::string(HOLOSCAN_COMPILER_TEST_DATA_DIR) +
                    "/condition_receiver_forms.v14.normalized.json";
  std::ifstream input{path, std::ios::binary};
  ASSERT_TRUE(input.is_open()) << path;
  const std::string golden{std::istreambuf_iterator<char>{input}, std::istreambuf_iterator<char>{}};
  ASSERT_TRUE(input.good() || input.eof());
  EXPECT_EQ(*first, golden) << "review every artifact field before updating " << path;
}

// REQ: CONTRACT-025
// REQ: COMPILE-133
TEST(CompileConditionArtifact, RejectsC1IdentitiesBeforeCanonicalSerialization) {
  Graph graph{"condition-identity"};
  graph.op<ArtifactResourceCondition>("resource");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto state = detail::ExecutionPlanAccess::retain(plan);
  ASSERT_TRUE(state);
  ASSERT_EQ(state->readiness.size(), 1U);
  ASSERT_TRUE(state->readiness.front().condition);
  auto baseline = *state;
  ASSERT_TRUE(detail::finalize_plan_artifact(baseline));
  constexpr std::array fields{
      &ConditionRecord::name, &ConditionRecord::resource, &ConditionRecord::resource_type};
  for (unsigned code_point = 0x80U; code_point <= 0x9fU; ++code_point) {
    SCOPED_TRACE(code_point);
    for (std::size_t field = 0; field < fields.size(); ++field) {
      SCOPED_TRACE(field);
      auto invalid = baseline;
      auto& row = invalid.readiness.front();
      if (!row.condition) {
        FAIL() << "resource baseline lost its Condition record";
        return;
      }
      row.condition.value().*fields[field] = std::string("before-") + static_cast<char>(0xc2U) +
                                             static_cast<char>(code_point) + "-after";
      // Keep the duplicate name coherent so the text rule alone rejects the record.
      row.name = row.condition.value().name;
      const auto serialized = detail::finalize_plan_artifact(invalid);
      EXPECT_FALSE(serialized);
      if (!serialized) {
        EXPECT_EQ(serialized.error().code, ErrorCode::kInvalidArgument);
        EXPECT_EQ(serialized.error().message, "CONDITION_PLAN_RECORD_INVALID");
      }
    }
  }
  for (const std::string_view identity : {"ready-~",
                                          "ready-\xc2\xa0",
                                          "ready-\xc3\xa9",
                                          "ready-\xe2\x82\xac",
                                          "ready-\xf0\x9f\x98\x80"}) {
    for (const auto field : fields) {
      auto valid = baseline;
      auto& row = valid.readiness.front();
      if (!row.condition) {
        FAIL() << "resource baseline lost its Condition record";
        return;
      }
      row.condition.value().*field = identity;
      row.name = row.condition.value().name;
      // Keep the native receiver declaration coherent; this positive control isolates text
      // validity.
      auto snapshot = std::make_shared<detail::GraphSnapshotData>(
          *detail::GraphCompilerAccess::retain_snapshot(valid.graph));
      auto owner = std::ranges::find(snapshot->vertices, row.owner, &VertexRecord::id);
      ASSERT_NE(owner, snapshot->vertices.end());
      ASSERT_EQ(owner->resources.size(), 1U);
      owner->resources.front().name = row.condition->resource;
      owner->resources.front().type_name = row.condition->resource_type;
      valid.graph = detail::GraphCompilerAccess::canonical_view(std::move(snapshot));
      const auto serialized = detail::finalize_plan_artifact(valid);
      ASSERT_TRUE(serialized) << serialized.error().message;
      EXPECT_NE(valid.json.find(identity), std::string::npos);
    }
  }
  auto recovered = *state;
  ASSERT_TRUE(detail::finalize_plan_artifact(recovered));
  EXPECT_EQ(recovered.json, baseline.json);
  EXPECT_EQ(recovered.digest, baseline.digest);
}
// REQ: COMPILE-002
// REQ: OPERATOR-086
// REQ: OPERATOR-087
TEST(CompileConditionArtifact, RejectsBrokenResourceReceiverReferencesBeforePublication) {
  Graph graph{"condition-resource-references"};
  graph.op<ArtifactResourceCondition>("resource");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto baseline = detail::ExecutionPlanAccess::retain(plan);
  ASSERT_TRUE(baseline);
  ASSERT_EQ(baseline->readiness.size(), 1U);
  ASSERT_TRUE(baseline->readiness.front().condition);
  const auto reject = [&](auto mutate) {
    auto invalid = *baseline;
    invalid.json.clear();
    invalid.digest = {};
    mutate(invalid.readiness.front());
    const auto result = detail::finalize_plan_artifact(invalid);
    ASSERT_FALSE(result);
    EXPECT_EQ(result.error().message, "READINESS_BINDING_PLAN_RECORD_INVALID");
    EXPECT_TRUE(invalid.json.empty());
    EXPECT_EQ(invalid.digest, PlanDigest{});
  };
  reject([](auto& row) { row.condition->resource = "missing"; });
  reject([](auto& row) { row.condition->resource_type = "wrong.native.Type.v1"; });
  reject([](auto& row) { row.owner = VertexId{}; });
  reject([](auto& row) { row.binding.resource = row.condition->resource; });
}

}  // namespace
}  // namespace holoscan
