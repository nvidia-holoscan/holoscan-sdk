/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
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
#include <holoscan/essential/callback_readiness.hpp>
#include <holoscan/essential/fd_readiness.hpp>
#include <holoscan/essential/rdma_readiness.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include "artifact_test_support.hpp"
#include "compiler/execution_plan_state.hpp"
#include "compiler/plan_artifact_serialization.hpp"
#include "compiler/plan_generation.hpp"
#include "core/graph_compiler_access.hpp"
#include "core/source_id_internal.hpp"

namespace holoscan::readiness_artifact_test {
struct Effects {
  unsigned creates{}, releases{}, getters{}, stages{}, installs{}, disconnects{}, drains{},
      computes{};
};
Effects& effects() {
  static Effects value;
  return value;
}
class Device final : public NativeResource {};
}  // namespace holoscan::readiness_artifact_test

namespace holoscan {
template <>
struct ResourceTraits<readiness_artifact_test::Device> {
  static constexpr std::string_view name = "holoscan.test.artifact.Device.v1";
  static int readable_fd(const readiness_artifact_test::Device&) noexcept {
    ++readiness_artifact_test::effects().getters;
    return -1;
  }
};
namespace {
using readiness_artifact_test::Device;
using readiness_artifact_test::effects;

expected<std::shared_ptr<Device>, Error> create_device(LifecycleContext&) {
  ++effects().creates;
  return std::make_shared<Device>();
}
expected<void, Error> release_device(Device&) noexcept {
  ++effects().releases;
  return {};
}
class ArtifactFD final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.resource(device_,
                  "device",
                  BindingSupply::kExternalOrOperatorDefault,
                  ResourceFactory<Device>{&create_device, &release_device, LifecycleStage::kArm});
    binding_.declare(spec, ready_, "ready", device_);
    spec.lifecycle().stage(LifecycleStage::kArm, &ArtifactFD::arm);
  }
  Contract contract() const override { return Contract{}.trigger(OnReadable{ready_}); }
  expected<void, Error> compute(ExecutionContext&) override {
    ++effects().computes;
    return {};
  }

 private:
  LifecycleStatus arm(LifecycleContext&) noexcept {
    ++effects().stages;
    return LifecycleStatus::kOk;
  }
  ResourceSlot<Device> device_;
  ReadableSource ready_;
  essential::FDReadinessBinding binding_{{.hangup = essential::FDHangupPolicy::kFail}};
};
struct Subscription {
  void disconnect() noexcept { ++effects().disconnects; }
  void drain() noexcept { ++effects().drains; }
};
class ArtifactCallback final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.notification_source(ready_, "ready").capacity(3).sender_reference_capacity(4);
    binding_.declare(spec, ready_);
    spec.lifecycle().stage(LifecycleStage::kArm, &ArtifactCallback::arm);
  }
  Contract contract() const override { return Contract{}.trigger(OnNotified{ready_}); }
  expected<void, Error> compute(ExecutionContext&) override {
    ++effects().computes;
    return {};
  }

 private:
  LifecycleStatus arm(LifecycleContext& context) noexcept {
    ++effects().stages;
    return binding_.bind(
        context,
        [](const essential::CallbackEmitter&) -> expected<essential::CallbackRegistration, Error> {
          ++effects().installs;
          return essential::CallbackRegistration::own(std::make_shared<Subscription>());
        });
  }
  NotificationSource ready_;
  essential::CallbackNotificationBinding binding_;
};
class ArtifactRDMA final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.doorbell_source(ready_, "ready").capacity(2);
    binding_.declare(spec, ready_);
    spec.lifecycle().stage(LifecycleStage::kArm, &ArtifactRDMA::arm);
  }
  Contract contract() const override { return Contract{}.trigger(OnDoorbell{ready_}); }
  expected<void, Error> compute(ExecutionContext&) override {
    ++effects().computes;
    return {};
  }

 private:
  LifecycleStatus arm(LifecycleContext& context) noexcept {
    ++effects().stages;
    // Compile-only fixture: reaching this callback would fail rather than access hardware.
    return binding_.bind(context, essential::borrow_rdma_completion(nullptr, nullptr));
  }
  DoorbellSource ready_;
  essential::RDMACompletionBinding binding_{{.acknowledgement_batch_size = 2}};
};

// REQ: COMPILE-128
// REQ: COMPILE-009
// REQ: COMPILE-002
// REQ: COMPILE-095
// REQ: COMPILE-135
TEST(CompileReadinessArtifact, PopulatedProviderBindingsMatchNormalizedBaseline) {
  effects() = {};
  Graph graph{"readiness-artifact"};
  graph.op<ArtifactFD>("fd");
  graph.op<ArtifactCallback>("callback");
  graph.op<ArtifactRDMA>("rdma");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  std::optional<std::string> first;
  for (unsigned iteration = 0; iteration < 2U; ++iteration) {
    const auto plan = compile(graph);
    ASSERT_TRUE(plan.ok()) << plan.json();
    const auto state = detail::ExecutionPlanAccess::retain(plan);
    ASSERT_TRUE(state);
    ASSERT_EQ(state->readiness.size(), 3U);
    ASSERT_EQ(state->temporal_triggers.size(), 3U);
    // Setup sources use canonical owner-name order, independent of graph insertion order.
    const std::array families{ReadinessBindingFamily::kCallback,
                              ReadinessBindingFamily::kFD,
                              ReadinessBindingFamily::kRDMA};
    const std::array kinds{ReadinessSourceKind::kNotification,
                           ReadinessSourceKind::kReadable,
                           ReadinessSourceKind::kDoorbell};
    const std::array<std::string_view, 3> owners{
        "%root/operator/callback", "%root/operator/fd", "%root/operator/rdma"};
    const std::array<std::uint32_t, 3> capacities{3U, 1U, 2U};
    for (std::size_t index = 0; index < state->readiness.size(); ++index) {
      const auto& row = state->readiness[index];
      EXPECT_EQ(row.kind, kinds[index]);
      EXPECT_EQ(row.binding.family, families[index]);
      EXPECT_EQ(row.owner_path, owners[index]);
      EXPECT_EQ(row.name, "ready");
      EXPECT_EQ(row.declaration_ordinal, 0U);
      EXPECT_EQ(row.plan_generation, state->plan_generation);
      EXPECT_EQ(detail::source_id_value(row.source_id), index + 1U);
      EXPECT_EQ(row.requested_capacity, capacities[index]);
      EXPECT_EQ(row.accepted_capacity, capacities[index]);
      EXPECT_TRUE(row.resolved_clock.valid());
      EXPECT_TRUE(row.referenced);
      EXPECT_TRUE(row.materialized);
      EXPECT_EQ(row.disposition_reason, DiagnosticId{});
      EXPECT_FALSE(row.condition);
      EXPECT_EQ(row.initial_source_generation, 1U);
      EXPECT_EQ(row.initial_source_sequence, 0U);
      EXPECT_EQ(row.wake_requirement, ReadinessWakeRequirement::kDeploymentSelected);
      const auto trigger = std::ranges::find(
          state->temporal_triggers, row.source_id, &TemporalTriggerPlanRecord::readiness_source);
      ASSERT_NE(trigger, state->temporal_triggers.end());
      EXPECT_EQ(trigger->reference_clock, row.resolved_clock);
    }
    EXPECT_EQ(state->readiness[1].binding.supply, BindingSupply::kExternalOrOperatorDefault);
    EXPECT_TRUE(state->readiness[1].binding.fail_on_hangup);
    EXPECT_EQ(state->readiness[1].binding.resource, "device");
    EXPECT_EQ(state->readiness[0].binding.supply, BindingSupply::kOperator);
    EXPECT_EQ(state->readiness[0].requested_sender_reference_capacity, 4U);
    EXPECT_EQ(state->readiness[0].accepted_sender_reference_capacity, 4U);
    EXPECT_EQ(state->readiness[2].binding.supply, BindingSupply::kOperator);
    EXPECT_EQ(state->readiness[2].binding.rdma_acknowledgement_batch_size, 2U);
    const auto vertices = state->graph.vertices();
    const auto owner = std::ranges::find(vertices, std::string{"fd"}, &VertexRecord::name);
    ASSERT_NE(owner, vertices.end());
    ASSERT_EQ(owner->resources.size(), 1U);
    const auto& resource = owner->resources.front();
    EXPECT_EQ(resource.name, "device");
    EXPECT_EQ(resource.type_name, ResourceTraits<Device>::name);
    EXPECT_EQ(resource.supply, BindingSupply::kExternalOrOperatorDefault);
    EXPECT_EQ(resource.source, "ready");
    EXPECT_EQ(resource.default_stage, LifecycleStage::kArm);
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
  }
  EXPECT_EQ(effects().creates, 0U);
  EXPECT_EQ(effects().releases, 0U);
  EXPECT_EQ(effects().getters, 0U);
  EXPECT_EQ(effects().stages, 0U);
  EXPECT_EQ(effects().installs, 0U);
  EXPECT_EQ(effects().disconnects, 0U);
  EXPECT_EQ(effects().drains, 0U);
  EXPECT_EQ(effects().computes, 0U);
  ASSERT_TRUE(first);
  // Only portable identities and declarations may enter artifacts. Native objects remain cold.
  for (const auto key : {"fd",
                         "descriptor",
                         "cq",
                         "completion_channel",
                         "native_handle",
                         "callback_address",
                         "receiver_address",
                         "pointer",
                         "address",
                         "create",
                         "release"}) {
    std::string field = "\"";
    field.append(key);
    field += "\":";
    EXPECT_EQ(first->find(field), std::string::npos) << key;
  }
  RecordProperty("normalized_artifact_json", *first);
  const auto path = std::string(HOLOSCAN_COMPILER_TEST_DATA_DIR) +
                    "/external_readiness_bindings.v14.normalized.json";
  std::ifstream input{path, std::ios::binary};
  ASSERT_TRUE(input.is_open()) << path;
  const std::string golden{std::istreambuf_iterator<char>{input}, std::istreambuf_iterator<char>{}};
  ASSERT_TRUE(input.good() || input.eof());
  EXPECT_EQ(*first, golden) << "review every artifact field before updating " << path;
}

// REQ: COMPILE-002
// REQ: OPERATOR-080
// REQ: OPERATOR-081
// REQ: OPERATOR-087
// REQ: OPERATOR-090
TEST(CompileReadinessArtifact, RejectsMalformedBindingAndResourceRecordsBeforePublication) {
  Graph graph{"readiness-artifact-invalid"};
  graph.op<ArtifactFD>("fd");
  graph.op<ArtifactCallback>("callback");
  graph.op<ArtifactRDMA>("rdma");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto baseline = detail::ExecutionPlanAccess::retain(plan);
  ASSERT_TRUE(baseline);
  ASSERT_EQ(baseline->readiness.size(), 3U);
  ASSERT_EQ(baseline->readiness[0].binding.family, ReadinessBindingFamily::kCallback);
  ASSERT_EQ(baseline->readiness[1].binding.family, ReadinessBindingFamily::kFD);
  ASSERT_EQ(baseline->readiness[2].binding.family, ReadinessBindingFamily::kRDMA);
  const auto expect_rejection = [&](std::string_view label, auto mutate) {
    SCOPED_TRACE(label);
    auto candidate = *baseline;
    candidate.json.clear();
    candidate.digest = {};
    mutate(candidate);
    const auto result = detail::finalize_plan_artifact(candidate);
    ASSERT_FALSE(result);
    EXPECT_EQ(result.error().code, ErrorCode::kInvalidArgument);
    EXPECT_EQ(result.error().message, "READINESS_BINDING_PLAN_RECORD_INVALID");
    EXPECT_TRUE(candidate.json.empty());
    EXPECT_EQ(candidate.digest, PlanDigest{});
  };
  const auto mutate_row = [&](std::string_view label, std::size_t index, auto mutate) {
    expect_rejection(label, [&](auto& state) { mutate(state.readiness[index]); });
  };
  // Canonical order is callback, FD, RDMA; each mutation starts from an accepted populated plan.
  mutate_row("unknown family", 1U, [](auto& row) {
    row.binding.family = static_cast<ReadinessBindingFamily>(255U);
  });
  mutate_row(
      "unknown kind", 1U, [](auto& row) { row.kind = static_cast<ReadinessSourceKind>(255U); });
  mutate_row("unknown supply", 1U, [](auto& row) {
    row.binding.supply = static_cast<BindingSupply>(255U);
  });
  mutate_row("unknown wake requirement", 1U, [](auto& row) {
    row.wake_requirement = static_cast<ReadinessWakeRequirement>(255U);
  });
  mutate_row("Spin requires busy polling", 0U, [](auto& row) {
    row.binding = {};
    row.kind = ReadinessSourceKind::kSpin;
    row.wake_requirement = ReadinessWakeRequirement::kDeploymentSelected;
  });
  mutate_row("FD wrong kind", 1U, [](auto& row) { row.kind = ReadinessSourceKind::kDoorbell; });
  mutate_row(
      "callback wrong kind", 0U, [](auto& row) { row.kind = ReadinessSourceKind::kReadable; });
  mutate_row(
      "RDMA wrong kind", 2U, [](auto& row) { row.kind = ReadinessSourceKind::kNotification; });
  for (const auto index : {0U, 2U}) {
    mutate_row("operator-only supply", index, [](auto& row) {
      row.binding.supply = BindingSupply::kExternalRequired;
    });
    mutate_row("FD-only hangup", index, [](auto& row) { row.binding.fail_on_hangup = true; });
    mutate_row("FD-only nonblocking promise", index, [](auto& row) {
      row.binding.fd_nonblocking_operations = true;
    });
    mutate_row("FD-only resource", index, [](auto& row) { row.binding.resource = "device"; });
  }
  mutate_row("RDMA batch required", 2U, [](auto& row) {
    row.binding.rdma_acknowledgement_batch_size = 0U;
  });
  for (const auto index : {0U, 1U}) {
    mutate_row("RDMA-only batch", index, [](auto& row) {
      row.binding.rdma_acknowledgement_batch_size = 1U;
    });
  }
  mutate_row("removed reciprocal resource", 1U, [](auto& row) { row.binding.resource.clear(); });
  mutate_row("missing resource", 1U, [](auto& row) { row.binding.resource = "missing"; });
  mutate_row(
      "resource wrong owner", 1U, [&](auto& row) { row.owner = baseline->readiness[0].owner; });
  mutate_row("resource wrong supply", 1U, [](auto& row) {
    row.binding.supply = BindingSupply::kOperator;
  });
  const auto mutate_resource = [&](std::string_view label, auto mutate) {
    expect_rejection(label, [&](auto& state) {
      auto snapshot = std::make_shared<detail::GraphSnapshotData>(
          *detail::GraphCompilerAccess::retain_snapshot(state.graph));
      auto owner =
          std::ranges::find(snapshot->vertices, state.readiness[1].owner, &VertexRecord::id);
      ASSERT_NE(owner, snapshot->vertices.end());
      ASSERT_EQ(owner->resources.size(), 1U);
      mutate(owner->resources);
      state.graph = detail::GraphCompilerAccess::canonical_view(std::move(snapshot));
    });
  };
  mutate_resource("missing resource name", [](auto& rows) { rows.front().name.clear(); });
  mutate_resource("missing resource type", [](auto& rows) { rows.front().type_name.clear(); });
  mutate_resource("duplicate resource", [](auto& rows) { rows.push_back(rows.front()); });
  mutate_resource("resource reciprocal source", [](auto& rows) { rows.front().source = "other"; });
  mutate_resource("unknown resource supply",
                  [](auto& rows) { rows.front().supply = static_cast<BindingSupply>(255U); });
  mutate_resource("invalid default stage",
                  [](auto& rows) { rows.front().default_stage = LifecycleStage::kStart; });
  mutate_resource("external-only factory",
                  [](auto& rows) { rows.front().supply = BindingSupply::kExternalRequired; });
}

// REQ: COMPILE-002
TEST(CompileReadinessArtifact, NonblockingOperationPromiseChangesOnlyOptedInArtifactIdentity) {
  Graph graph{"readiness-artifact-fd-policy"};
  graph.op<ArtifactFD>("fd");
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto baseline = detail::ExecutionPlanAccess::retain(plan);
  ASSERT_TRUE(baseline);
  ASSERT_EQ(baseline->readiness.size(), 1U);
  auto strict = *baseline;
  ASSERT_TRUE(detail::finalize_plan_artifact(strict));
  EXPECT_EQ(strict.json.find("\"fd_nonblocking_operations\""), std::string::npos);
  auto explicit_nonblocking = strict;
  explicit_nonblocking.readiness.front().binding.fd_nonblocking_operations = true;
  ASSERT_TRUE(detail::finalize_plan_artifact(explicit_nonblocking));
  EXPECT_NE(explicit_nonblocking.json.find("\"fd_nonblocking_operations\":true"),
            std::string::npos);
  EXPECT_NE(strict.digest, explicit_nonblocking.digest);
  explicit_nonblocking.readiness.front().binding.fd_nonblocking_operations = false;
  ASSERT_TRUE(detail::finalize_plan_artifact(explicit_nonblocking));
  EXPECT_EQ(strict.json, explicit_nonblocking.json);
  EXPECT_EQ(strict.digest, explicit_nonblocking.digest);
}

}  // namespace
}  // namespace holoscan
