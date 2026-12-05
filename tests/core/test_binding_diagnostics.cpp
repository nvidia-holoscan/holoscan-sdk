/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <memory>
#include <string>
#include <string_view>
#include <typeinfo>

#include <holoscan/core/condition_selector.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/resource_selector.hpp>
#include <holoscan/core/source_selector.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/essential/fd_readiness.hpp>

#include "../common/allocation_counter.hpp"
#include "core/run_bindings_internal.hpp"

namespace holoscan::binding_diagnostic_test {
class Device final : public NativeResource {};
class OtherDevice final : public NativeResource {};
}  // namespace holoscan::binding_diagnostic_test
namespace holoscan {
template <>
struct ResourceTraits<binding_diagnostic_test::Device> {
  static constexpr std::string_view name = "holoscan.test.binding_diagnostic.Device.v1";
};
template <>
struct ResourceTraits<binding_diagnostic_test::OtherDevice> {
  static constexpr std::string_view name = "holoscan.test.binding_diagnostic.OtherDevice.v1";
};
namespace {
using binding_diagnostic_test::Device;
using binding_diagnostic_test::OtherDevice;

// Repeated local names make the owning Operator the only useful discriminator.
// Each Operator has device --(optional resource association)--> ready; no native IO is opened.
class DiagnosticBindingOperator final : public Operator<> {
 public:
  DiagnosticBindingOperator(BindingSupply supply, bool grouped)
      : supply_(supply), grouped_(grouped) {}
  void setup(OperatorSpec& spec) override {
    spec.resource(device_, "device", supply_);
    spec.readable_source(ready_, "ready");
    binding_.declare(spec, ready_, supply_);
    if (grouped_)
      spec.resource_source(device_, ready_);
  }
  Contract contract() const override { return Contract{}.trigger(OnReadable{ready_}); }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }

 private:
  BindingSupply supply_;
  bool grouped_;
  ResourceSlot<Device> device_;
  ReadableSource ready_;
  essential::FDReadinessBinding binding_;
};

class DiagnosticConditionOperator final : public Operator<> {
 public:
  Contract contract() const override {
    return Contract{}.trigger(
        OnCondition{condition_flag("ready",
                                   {.poll_period = std::chrono::milliseconds{1},
                                    .invocation_budget = std::chrono::milliseconds{500}}),
                    ConditionFiring::kRisingEdge});
  }
  expected<void, Error> compute(ExecutionContext&) override { return {}; }
};

// Cold staging needs an owned attachment, but never observes it or starts a Runtime session.
class StagingAttachment final : public detail::RunReadinessAttachment {
 public:
  expected<bool, Error> observe() const noexcept override { return false; }
  int wait_descriptor() const noexcept override { return -1; }
};

void expect_context(const std::string& message, std::string_view token, std::string_view owner,
                    std::string_view identity) {
  EXPECT_TRUE(message.starts_with(token)) << message;
  EXPECT_NE(message.find("operator=" + std::string{owner}), std::string::npos) << message;
  EXPECT_NE(message.find(identity), std::string::npos) << message;
  EXPECT_NE(message.find("remedy="), std::string::npos) << message;
}

template <typename Action>
void expect_selection_error(Action action, ErrorCode code, std::string_view token,
                            std::string_view owner, std::string_view identity,
                            std::string_view detail = {}) {
  try {
    action();
    FAIL() << "invalid selection accepted";
  } catch (const RuntimeError& error) {
    EXPECT_EQ(error.code(), code);
    // RuntimeError::what may prefix the stable error code; inspect its cause token separately.
    const std::string message{error.what()};
    const auto start = message.find(token);
    ASSERT_NE(start, std::string::npos) << message;
    expect_context(message.substr(start), token, owner, identity);
    if (!detail.empty())
      EXPECT_NE(message.find(detail), std::string::npos) << message;
  }
}

// REQ: OPERATOR-088
// REQ: OPERATOR-087
TEST(BindingDiagnostics, SelectionErrorsDisambiguateRepeatedSourceAndSlotNames) {
  Graph graph{"selection-context"};
  // Key setup: both Operators expose exactly the same source/slot names and native type.
  for (const std::string name : {"left", "right"}) {
    const auto op =
        graph.op<DiagnosticBindingOperator>(name, BindingSupply::kExternalRequired, true);
    expect_selection_error(
        [&] { static_cast<void>(select_source<NotificationSource>(op, "ready")); },
        ErrorCode::kIncompatible,
        "BINDING_SOURCE_KIND_MISMATCH",
        name,
        "source=ready",
        "required=Readable provided=Notification");
    expect_selection_error([&] { static_cast<void>(select_source<ReadableSource>(op, "missing")); },
                           ErrorCode::kNotFound,
                           "BINDING_SOURCE_NOT_FOUND",
                           name,
                           "source=missing");
    expect_selection_error([&] { static_cast<void>(select_resource<OtherDevice>(op, "device")); },
                           ErrorCode::kIncompatible,
                           "RESOURCE_TYPE_MISMATCH",
                           name,
                           "slot=device",
                           "required=holoscan.test.binding_diagnostic.Device.v1 "
                           "provided=holoscan.test.binding_diagnostic.OtherDevice.v1");
    expect_selection_error([&] { static_cast<void>(select_resource<Device>(op, "missing")); },
                           ErrorCode::kNotFound,
                           "RESOURCE_SLOT_NOT_FOUND",
                           name,
                           "slot=missing");
    // Key assertion: failed lookups did not alter either authored declaration.
    EXPECT_TRUE(select_source<ReadableSource>(op, "ready"));
    EXPECT_TRUE(select_resource<Device>(op, "device"));
  }
}

// REQ: OPERATOR-086
TEST(BindingDiagnostics, AbsentConditionNamesIdentifyTheRequestedOperator) {
  Graph graph{"condition-context"};
  for (const std::string name : {"left", "right"}) {
    const auto op = graph.op<DiagnosticConditionOperator>(name);
    expect_selection_error([&] { static_cast<void>(select_condition(op, "missing")); },
                           ErrorCode::kNotFound,
                           "CONDITION_NOT_FOUND",
                           name,
                           "condition=missing");
    EXPECT_TRUE(select_condition(op, "ready"));
  }
}

// REQ: OPERATOR-087
// REQ: OPERATOR-088
TEST(BindingDiagnostics, RejectedGroupedStagingRetainsAtomicRetryForBothOwners) {
  Graph graph{"grouped-context"};
  RunBindings bindings;
  std::array<std::shared_ptr<Device>, 2> owners;
  unsigned index{};
  for (const std::string name : {"left", "right"}) {
    const auto op =
        graph.op<DiagnosticBindingOperator>(name, BindingSupply::kExternalRequired, true);
    const auto source =
        detail::SourceSelectorAccess::state(select_source<ReadableSource>(op, "ready"));
    const auto resource =
        detail::ResourceSelectorAccess::state(select_resource<Device>(op, "device"));
    owners[index] = std::make_shared<Device>();
    // Key setup: reject both half-group routes before retrying the coherent pair.
    const auto source_only = detail::RunBindingsAccess::stage(
        bindings, source, std::make_shared<StagingAttachment>(), ReadinessBindingFamily::kFD);
    ASSERT_FALSE(source_only);
    EXPECT_EQ(source_only.error().code, ErrorCode::kInvalidArgument);
    expect_context(
        source_only.error().message, "BINDING_RESOURCE_GROUP_REQUIRED", name, "slot=device");
    const auto owner_only =
        detail::RunBindingsAccess::stage_resource(bindings, resource, owners[index]);
    ASSERT_FALSE(owner_only);
    EXPECT_EQ(owner_only.error().code, ErrorCode::kInvalidArgument);
    expect_context(
        owner_only.error().message, "RESOURCE_COHERENT_BINDING_REQUIRED", name, "source=ready");
    EXPECT_NE(
        owner_only.error().message.find("required_attachment=present provided=attachment absent"),
        std::string::npos);
    EXPECT_EQ(detail::RunBindingsAccess::find(bindings, source), nullptr);
    EXPECT_FALSE(owners[index]->in_use());
    ASSERT_TRUE(detail::RunBindingsAccess::stage_resource(
        bindings, resource, owners[index], std::make_shared<StagingAttachment>()));
    ++index;
  }
  // Key assertion: the same unconsumed set contains only the two complete successful groups.
  auto staged = detail::RunBindingsAccess::consume(bindings);
  ASSERT_TRUE(staged);
  ASSERT_EQ((*staged)->resources.size(), 2U);
  ASSERT_EQ((*staged)->sources.size(), 2U);
  for (unsigned i = 0; i < 2U; ++i) {
    EXPECT_EQ((*staged)->resources[i].owner, owners[i]);
    EXPECT_EQ((*staged)->resources[i].selection->operator_name,
              (*staged)->sources[i].selection->operator_name);
  }
}

// REQ: OPERATOR-087
// REQ: OPERATOR-088
TEST(BindingDiagnostics, WrongFamilyAndOperatorOverridesLeaveStagingReusable) {
  Graph graph{"override-context"};
  RunBindings bindings;
  for (const std::string name : {"left", "right"}) {
    const auto op = graph.op<DiagnosticBindingOperator>(name, BindingSupply::kOperator, false);
    const auto source =
        detail::SourceSelectorAccess::state(select_source<ReadableSource>(op, "ready"));
    const auto resource =
        detail::ResourceSelectorAccess::state(select_resource<Device>(op, "device"));
    const auto wrong_family = detail::RunBindingsAccess::stage(
        bindings, source, std::make_shared<StagingAttachment>(), ReadinessBindingFamily::kCallback);
    ASSERT_FALSE(wrong_family);
    EXPECT_EQ(wrong_family.error().code, ErrorCode::kIncompatible);
    expect_context(wrong_family.error().message, "BINDING_FAMILY_MISMATCH", name, "source=ready");
    EXPECT_NE(wrong_family.error().message.find("required_family=FD"), std::string::npos);
    EXPECT_NE(wrong_family.error().message.find("provided_family=callback"), std::string::npos);
    const auto override = detail::RunBindingsAccess::stage(
        bindings, source, std::make_shared<StagingAttachment>(), ReadinessBindingFamily::kFD);
    ASSERT_FALSE(override);
    EXPECT_EQ(override.error().code, ErrorCode::kPermissionDenied);
    expect_context(override.error().message, "BINDING_OVERRIDE_NOT_ALLOWED", name, "source=ready");
    const auto resource_override =
        detail::RunBindingsAccess::stage_resource(bindings, resource, std::make_shared<Device>());
    ASSERT_FALSE(resource_override);
    EXPECT_EQ(resource_override.error().code, ErrorCode::kPermissionDenied);
    expect_context(
        resource_override.error().message, "RESOURCE_OVERRIDE_NOT_ALLOWED", name, "slot=device");
  }
  const auto external =
      graph.op<DiagnosticBindingOperator>("external", BindingSupply::kExternalRequired, false);
  const auto source =
      detail::SourceSelectorAccess::state(select_source<ReadableSource>(external, "ready"));
  ASSERT_TRUE(detail::RunBindingsAccess::stage(
      bindings, source, std::make_shared<StagingAttachment>(), ReadinessBindingFamily::kFD));
  auto staged = detail::RunBindingsAccess::consume(bindings);
  ASSERT_TRUE(staged);
  EXPECT_TRUE((*staged)->resources.empty());
  ASSERT_EQ((*staged)->sources.size(), 1U);
  EXPECT_EQ((*staged)->sources.front().selection->operator_name, "external");
}
// REQ: OPERATOR-087
// REQ: OPERATOR-088
TEST(BindingDiagnostics, FailedContextExpansionPreservesTheOriginalTypedFailure) {
  Graph graph{"allocation-context"};
  const auto op = graph.op<DiagnosticBindingOperator>("owner", BindingSupply::kOperator, false);
  const auto source =
      detail::SourceSelectorAccess::state(select_source<ReadableSource>(op, "ready"));
  const auto resource =
      detail::ResourceSelectorAccess::state(select_resource<Device>(op, "device"));
  const auto attachment = std::make_shared<StagingAttachment>();
  const auto owner = std::make_shared<Device>();
  RunBindings bindings;
  expected<void, Error> source_failure;
  expected<void, Error> resource_failure;
  // Key setup: the original long token allocates first; reject only added context allocation.
  {
    const test::ScopedAllocationFailure failure{1U};
    source_failure =
        detail::RunBindingsAccess::stage(bindings, source, attachment, ReadinessBindingFamily::kFD);
  }
  {
    const test::ScopedAllocationFailure failure{1U};
    resource_failure = detail::RunBindingsAccess::stage_resource(bindings, resource, owner);
  }
  ASSERT_FALSE(source_failure);
  ASSERT_FALSE(resource_failure);
  EXPECT_EQ(source_failure.error().code, ErrorCode::kPermissionDenied);
  EXPECT_EQ(source_failure.error().message, "BINDING_OVERRIDE_NOT_ALLOWED");
  EXPECT_EQ(resource_failure.error().code, ErrorCode::kPermissionDenied);
  EXPECT_EQ(resource_failure.error().message, "RESOURCE_OVERRIDE_NOT_ALLOWED");
  auto staged = detail::RunBindingsAccess::consume(bindings);
  ASSERT_TRUE(staged);
  EXPECT_TRUE((*staged)->sources.empty());
  EXPECT_TRUE((*staged)->resources.empty());
}

}  // namespace
}  // namespace holoscan
