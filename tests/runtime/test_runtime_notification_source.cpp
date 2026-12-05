/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <string_view>
#include <utility>

#include <gtest/gtest.h>

#include <holoscan/time/manual_clock.hpp>

#include "core/readiness_source_internal.hpp"
#include "core/source_id_internal.hpp"
#include "runtime/runtime_notification_source.hpp"
#include "runtime/source_wait.hpp"
#include "time/clock_registry_internal.hpp"

namespace holoscan {
namespace {

// Owns the ManualClock generation for the complete test so ClockRef remains live while senders
// post.
struct NotificationRegistryFixture {
  std::shared_ptr<ManualClock> clock;
  detail::ClockRegistry clock_registry;
  ClockRef clock_ref;
  std::uint32_t wakes{};
};

// Builds one readable, waitable, steady clock and returns both its owner and resolved reference.
[[nodiscard]] NotificationRegistryFixture make_fixture() {
  NotificationRegistryFixture fixture;
  fixture.clock = std::make_shared<ManualClock>(17);
  const ClockKey clock_key = ClockKey::named("notification-clock");
  detail::ClockRegistryBuilder builder;
  EXPECT_TRUE(builder.add_clock(clock_key,
                                fixture.clock,
                                detail::ClockCapabilityOptions{
                                    .can_read_now = true,
                                    .can_wait_until = true,
                                    .steady = true,
                                }));
  EXPECT_TRUE(builder.set_default(clock_key));
  auto registry = builder.build();
  EXPECT_TRUE(registry);
  if (!registry) {
    return fixture;
  }
  fixture.clock_registry = std::move(*registry);
  auto clock = fixture.clock_registry.resolve(clock_key);
  EXPECT_TRUE(clock);
  if (clock) {
    fixture.clock_ref = *clock;
  }
  return fixture;
}

// REQ: LIFECYCLE-005
// REQ: RUNTIME-025
// REQ: RUNTIME-105
TEST(RuntimeNotificationSourceRegistry, PublishesAndRollsBackBoundedSenderGenerations) {
  constexpr VertexId kOwner{1U};
  constexpr PlanGenerationId kPlanGeneration{3U};
  constexpr RunGenerationId kRunGeneration{5U};
  constexpr SourceId kSource = detail::make_source_id(1U);

  // Key setup: one capacity-1 physical source with two admitted sender records permits old and
  // candidate authority to coexist across a restart transaction.
  auto fixture = make_fixture();
  std::uint32_t publication_wakes{};
  ASSERT_TRUE(fixture.clock_ref.id().valid());
  const detail::RuntimePortBindingRequest request{
      .plan_generation = kPlanGeneration,
      .run_generation = kRunGeneration,
      .kind = detail::RuntimeEventKind::kNotification,
      .source = kSource,
      .source_clock = fixture.clock_ref.id(),
      .reference_clock = fixture.clock_ref.id(),
      .execution_lane = 1U,
      .capacity = 1U,
      .source_generation = 1U,
  };
  const detail::RuntimeNotificationSourceDescriptor descriptor{
      .owner = kOwner,
      .request = request,
      .wake_requirement = ReadinessWakeRequirement::kDeploymentSelected,
      .wake_mode = WakeMode::kSleepingWaitset,
      .sender_reference_capacity = 2U,
      .clock = fixture.clock_ref,
      .wake_state = &fixture.wakes,
      .wake = [](void* opaque) noexcept { ++*static_cast<std::uint32_t*>(opaque); },
      .publication_wake_state = &publication_wakes,
      .publication_wake = [](void* opaque) noexcept { ++*static_cast<std::uint32_t*>(opaque); },
  };
  auto registry = detail::RuntimeNotificationSourceRegistry::create(
      std::span<const detail::RuntimeNotificationSourceDescriptor>{&descriptor, 1U});
  ASSERT_TRUE(registry);
  auto binding = (*registry)->bind(request, fixture.clock_ref.at_ns(17));
  ASSERT_TRUE(binding);

  NotificationSource source;
  detail::ReadinessSourceAccess::bind(
      source,
      detail::ReadinessSourceAccess::make_ref<ReadinessSourceKind::kNotification>(kSource,
                                                                                  kPlanGeneration));
  auto first = (*registry)->acquire_sender(
      kOwner, source, LifecycleStage::kArm, LifecycleTransitionPhase::kStartupForward);
  ASSERT_TRUE(first);
  // Key assertion: startup authority is inert before arm_startup(), then publishes one witness.
  const auto before_start = first->post();
  ASSERT_FALSE(before_start);
  EXPECT_EQ(before_start.error().code, ErrorCode::kNotReady);
  EXPECT_EQ(publication_wakes, 0U);
  ASSERT_TRUE((*registry)->arm_startup());
  ASSERT_TRUE(first->post());
  EXPECT_EQ(publication_wakes, 1U);

  detail::RuntimeEvent event;
  auto drained = (*binding)->drain(std::span<detail::RuntimeEvent>{&event, 1U}, nullptr);
  ASSERT_TRUE(drained);
  ASSERT_EQ(*drained, 1U);
  ASSERT_TRUE((*binding)->retire(event.source_sequence));

  const std::array owners{kOwner};
  // Key setup: fence ingress, mint the candidate in restart-forward Arm, and advance the physical
  // binding before atomically publishing matching sender generation 2.
  (*registry)->begin_restart(owners);
  const auto fenced_first = first->post();
  ASSERT_FALSE(fenced_first);
  EXPECT_EQ(fenced_first.error().code, ErrorCode::kNotReady);
  auto second = (*registry)->acquire_sender(
      kOwner, source, LifecycleStage::kArm, LifecycleTransitionPhase::kRestartForward);
  ASSERT_TRUE(second);
  const auto unpublished_second = second->post();
  ASSERT_FALSE(unpublished_second);
  EXPECT_EQ(unpublished_second.error().code, ErrorCode::kNotReady);
  auto generation = (*binding)->advance_source_generation();
  ASSERT_TRUE(generation);
  ASSERT_EQ(*generation, 2U);
  ASSERT_TRUE((*registry)->publish_restart(owners));
  const auto stale_first = first->post();
  ASSERT_FALSE(stale_first);
  EXPECT_EQ(stale_first.error().code, ErrorCode::kStaleEndpoint);
  EXPECT_EQ(publication_wakes, 1U);
  *first = NotificationSender{};
  ASSERT_TRUE(second->post());

  drained = (*binding)->drain(std::span<detail::RuntimeEvent>{&event, 1U}, nullptr);
  ASSERT_TRUE(drained);
  ASSERT_EQ(*drained, 1U);
  ASSERT_TRUE((*binding)->retire(event.source_sequence));

  // Key assertion: rollback reactivates generation 2 and stales the unpublished candidate.
  (*registry)->begin_restart(owners);
  auto rolled_back = (*registry)->acquire_sender(
      kOwner, source, LifecycleStage::kArm, LifecycleTransitionPhase::kRestartForward);
  ASSERT_TRUE(rolled_back);
  (*registry)->rollback_restart(owners);
  ASSERT_TRUE(second->post());
  const auto stale_candidate = rolled_back->post();
  ASSERT_FALSE(stale_candidate);
  EXPECT_EQ(stale_candidate.error().code, ErrorCode::kStaleEndpoint);
  EXPECT_EQ(publication_wakes, 3U);

  // Key assertion: terminal close wins over both active and already-stale sender states.
  (*registry)->close();
  const auto closed_second = second->post();
  ASSERT_FALSE(closed_second);
  EXPECT_EQ(closed_second.error().code, ErrorCode::kClosed);
  const auto closed_candidate = rolled_back->post();
  ASSERT_FALSE(closed_candidate);
  EXPECT_EQ(closed_candidate.error().code, ErrorCode::kClosed);
  EXPECT_EQ(publication_wakes, 3U);
}

// REQ: LIFECYCLE-005
// REQ: RUNTIME-025
// REQ: RUNTIME-105
TEST(RuntimeNotificationSourceRegistry, StartupArmIsAtomicAcrossEverySource) {
  constexpr VertexId kFirstOwner{1U};
  constexpr VertexId kSecondOwner{2U};
  constexpr PlanGenerationId kPlanGeneration{3U};
  constexpr RunGenerationId kRunGeneration{5U};
  constexpr SourceId kFirstSource = detail::make_source_id(1U);
  constexpr SourceId kSecondSource = detail::make_source_id(2U);

  auto fixture = make_fixture();
  ASSERT_TRUE(fixture.clock_ref.id().valid());
  const auto make_request = [&](const SourceId source) {
    return detail::RuntimePortBindingRequest{
        .plan_generation = kPlanGeneration,
        .run_generation = kRunGeneration,
        .kind = detail::RuntimeEventKind::kNotification,
        .source = source,
        .source_clock = fixture.clock_ref.id(),
        .reference_clock = fixture.clock_ref.id(),
        .execution_lane = 1U,
        .capacity = 1U,
        .source_generation = 1U,
    };
  };
  const auto make_descriptor = [&](const VertexId owner,
                                   const detail::RuntimePortBindingRequest& request) {
    return detail::RuntimeNotificationSourceDescriptor{
        .owner = owner,
        .request = request,
        .wake_requirement = ReadinessWakeRequirement::kDeploymentSelected,
        .wake_mode = WakeMode::kSleepingWaitset,
        .sender_reference_capacity = 2U,
        .clock = fixture.clock_ref,
        .wake_state = &fixture.wakes,
        .wake = [](void* opaque) noexcept { ++*static_cast<std::uint32_t*>(opaque); },
    };
  };
  const auto first_request = make_request(kFirstSource);
  const auto second_request = make_request(kSecondSource);
  const std::array descriptors{make_descriptor(kFirstOwner, first_request),
                               make_descriptor(kSecondOwner, second_request)};
  auto registry = detail::RuntimeNotificationSourceRegistry::create(descriptors);
  ASSERT_TRUE(registry);

  // Key setup: bind and acquire the first source while leaving the second source unbound.
  auto first_binding = (*registry)->bind(first_request, fixture.clock_ref.at_ns(17));
  ASSERT_TRUE(first_binding);
  NotificationSource first_source;
  detail::ReadinessSourceAccess::bind(
      first_source,
      detail::ReadinessSourceAccess::make_ref<ReadinessSourceKind::kNotification>(kFirstSource,
                                                                                  kPlanGeneration));
  auto first_sender = (*registry)->acquire_sender(
      kFirstOwner, first_source, LifecycleStage::kArm, LifecycleTransitionPhase::kStartupForward);
  ASSERT_TRUE(first_sender);

  const auto incomplete_arm = (*registry)->arm_startup();
  ASSERT_FALSE(incomplete_arm);
  EXPECT_EQ(incomplete_arm.error().code, ErrorCode::kNotReady);
  const auto first_after_failure = first_sender->post();
  ASSERT_FALSE(first_after_failure);
  // Key assertion: failure on the later source does not activate the earlier sender.
  EXPECT_EQ(first_after_failure.error().code, ErrorCode::kNotReady);

  auto second_binding = (*registry)->bind(second_request, fixture.clock_ref.at_ns(17));
  ASSERT_TRUE(second_binding);
  NotificationSource second_source;
  detail::ReadinessSourceAccess::bind(
      second_source,
      detail::ReadinessSourceAccess::make_ref<ReadinessSourceKind::kNotification>(kSecondSource,
                                                                                  kPlanGeneration));
  auto second_sender = (*registry)->acquire_sender(
      kSecondOwner, second_source, LifecycleStage::kArm, LifecycleTransitionPhase::kStartupForward);
  ASSERT_TRUE(second_sender);
  ASSERT_TRUE((*registry)->arm_startup());
  EXPECT_TRUE(first_sender->post());
  EXPECT_TRUE(second_sender->post());
}

// REQ: LIFECYCLE-005
// REQ: RUNTIME-025
// REQ: RUNTIME-105
TEST(RuntimeNotificationSourceRegistry, RestartPublicationIsAtomicAcrossEverySource) {
  constexpr VertexId kFirstOwner{1U};
  constexpr VertexId kSecondOwner{2U};
  constexpr PlanGenerationId kPlanGeneration{3U};
  constexpr RunGenerationId kRunGeneration{5U};
  constexpr SourceId kFirstSource = detail::make_source_id(1U);
  constexpr SourceId kSecondSource = detail::make_source_id(2U);

  auto fixture = make_fixture();
  ASSERT_TRUE(fixture.clock_ref.id().valid());
  const auto make_request = [&](const SourceId source) {
    return detail::RuntimePortBindingRequest{
        .plan_generation = kPlanGeneration,
        .run_generation = kRunGeneration,
        .kind = detail::RuntimeEventKind::kNotification,
        .source = source,
        .source_clock = fixture.clock_ref.id(),
        .reference_clock = fixture.clock_ref.id(),
        .execution_lane = 1U,
        .capacity = 1U,
        .source_generation = 1U,
    };
  };
  const auto make_descriptor = [&](const VertexId owner,
                                   const detail::RuntimePortBindingRequest& request) {
    return detail::RuntimeNotificationSourceDescriptor{
        .owner = owner,
        .request = request,
        .wake_requirement = ReadinessWakeRequirement::kDeploymentSelected,
        .wake_mode = WakeMode::kSleepingWaitset,
        .sender_reference_capacity = 2U,
        .clock = fixture.clock_ref,
        .wake_state = &fixture.wakes,
        .wake = [](void* opaque) noexcept { ++*static_cast<std::uint32_t*>(opaque); },
    };
  };
  const auto first_request = make_request(kFirstSource);
  const auto second_request = make_request(kSecondSource);
  const std::array descriptors{make_descriptor(kFirstOwner, first_request),
                               make_descriptor(kSecondOwner, second_request)};
  auto registry = detail::RuntimeNotificationSourceRegistry::create(descriptors);
  ASSERT_TRUE(registry);
  auto first_binding = (*registry)->bind(first_request, fixture.clock_ref.at_ns(17));
  auto second_binding = (*registry)->bind(second_request, fixture.clock_ref.at_ns(17));
  ASSERT_TRUE(first_binding);
  ASSERT_TRUE(second_binding);

  NotificationSource first_source;
  NotificationSource second_source;
  detail::ReadinessSourceAccess::bind(
      first_source,
      detail::ReadinessSourceAccess::make_ref<ReadinessSourceKind::kNotification>(kFirstSource,
                                                                                  kPlanGeneration));
  detail::ReadinessSourceAccess::bind(
      second_source,
      detail::ReadinessSourceAccess::make_ref<ReadinessSourceKind::kNotification>(kSecondSource,
                                                                                  kPlanGeneration));
  auto first_sender = (*registry)->acquire_sender(
      kFirstOwner, first_source, LifecycleStage::kArm, LifecycleTransitionPhase::kStartupForward);
  auto second_sender = (*registry)->acquire_sender(
      kSecondOwner, second_source, LifecycleStage::kArm, LifecycleTransitionPhase::kStartupForward);
  ASSERT_TRUE(first_sender);
  ASSERT_TRUE(second_sender);
  ASSERT_TRUE((*registry)->arm_startup());

  const std::array owners{kFirstOwner, kSecondOwner};
  (*registry)->begin_restart(owners);
  auto first_candidate = (*registry)->acquire_sender(
      kFirstOwner, first_source, LifecycleStage::kArm, LifecycleTransitionPhase::kRestartForward);
  auto second_candidate = (*registry)->acquire_sender(
      kSecondOwner, second_source, LifecycleStage::kArm, LifecycleTransitionPhase::kRestartForward);
  ASSERT_TRUE(first_candidate);
  ASSERT_TRUE(second_candidate);

  // Key setup: only the first physical source advances, making the second preflight fail.
  auto first_generation = (*first_binding)->advance_source_generation();
  ASSERT_TRUE(first_generation);
  ASSERT_EQ(*first_generation, 2U);
  const auto incomplete_restart = (*registry)->publish_restart(owners);
  ASSERT_FALSE(incomplete_restart);
  EXPECT_EQ(incomplete_restart.error().code, ErrorCode::kStaleEndpoint);
  const auto first_after_failure = first_candidate->post();
  const auto second_after_failure = second_candidate->post();
  ASSERT_FALSE(first_after_failure);
  ASSERT_FALSE(second_after_failure);
  // Key assertion: the viable first candidate remains unpublished when the batch preflight fails.
  EXPECT_EQ(first_after_failure.error().code, ErrorCode::kNotReady);
  EXPECT_EQ(second_after_failure.error().code, ErrorCode::kNotReady);

  (*registry)->rollback_restart(owners);
  const auto stale_first_candidate = first_candidate->post();
  const auto stale_second_candidate = second_candidate->post();
  ASSERT_FALSE(stale_first_candidate);
  ASSERT_FALSE(stale_second_candidate);
  EXPECT_EQ(stale_first_candidate.error().code, ErrorCode::kStaleEndpoint);
  EXPECT_EQ(stale_second_candidate.error().code, ErrorCode::kStaleEndpoint);
  EXPECT_TRUE(second_sender->post());
}

// REQ: RUNTIME-025
TEST(RuntimeNotificationSourceRegistry, RejectsStaleBindingIdentityWithoutConsumingTheSource) {
  constexpr VertexId kOwner{1U};
  constexpr PlanGenerationId kPlanGeneration{3U};
  constexpr RunGenerationId kRunGeneration{5U};
  constexpr SourceId kSource = detail::make_source_id(1U);

  // Key setup: retain one exact generation tuple, then probe each stale identity dimension before
  // attempting the valid cold bind.
  auto fixture = make_fixture();
  ASSERT_TRUE(fixture.clock_ref.id().valid());
  const detail::RuntimePortBindingRequest request{
      .plan_generation = kPlanGeneration,
      .run_generation = kRunGeneration,
      .kind = detail::RuntimeEventKind::kNotification,
      .source = kSource,
      .source_clock = fixture.clock_ref.id(),
      .reference_clock = fixture.clock_ref.id(),
      .execution_lane = 1U,
      .capacity = 1U,
      .source_generation = 1U,
  };
  const detail::RuntimeNotificationSourceDescriptor descriptor{
      .owner = kOwner,
      .request = request,
      .wake_requirement = ReadinessWakeRequirement::kDeploymentSelected,
      .wake_mode = WakeMode::kSleepingWaitset,
      .sender_reference_capacity = 1U,
      .clock = fixture.clock_ref,
      .wake_state = &fixture.wakes,
      .wake = [](void* opaque) noexcept { ++*static_cast<std::uint32_t*>(opaque); },
  };
  auto registry = detail::RuntimeNotificationSourceRegistry::create(
      std::span<const detail::RuntimeNotificationSourceDescriptor>{&descriptor, 1U});
  ASSERT_TRUE(registry);

  std::array stale_requests{request, request, request};
  stale_requests[0].plan_generation = kPlanGeneration + 1U;
  stale_requests[1].run_generation = kRunGeneration + 1U;
  stale_requests[2].source_generation = request.source_generation + 1U;
  for (std::size_t index = 0U; index < stale_requests.size(); ++index) {
    SCOPED_TRACE(index);
    const auto rejected = (*registry)->bind(stale_requests[index], fixture.clock_ref.at_ns(17));
    ASSERT_FALSE(rejected);
    EXPECT_EQ(rejected.error().code, ErrorCode::kStaleEndpoint);
  }

  // Key assertion: stale requests never consume or cache authority; the exact request still binds
  // once, and the ordinary duplicate-binding outcome remains unchanged afterward.
  ASSERT_TRUE((*registry)->bind(request, fixture.clock_ref.at_ns(17)));
  const auto duplicate = (*registry)->bind(request, fixture.clock_ref.at_ns(17));
  ASSERT_FALSE(duplicate);
  EXPECT_EQ(duplicate.error().code, ErrorCode::kDuplicateName);
}

// REQ: OPERATOR-081
// REQ: RUNTIME-060
TEST(RuntimeNotificationSourceRegistry, FailureOriginSurvivesInstallationCompletionAtWake) {
  auto fixture = make_fixture();
  const auto source = detail::make_source_id(91U);
  const detail::RuntimePortBindingRequest request{
      .plan_generation = 3U,
      .run_generation = 5U,
      .kind = detail::RuntimeEventKind::kNotification,
      .source = source,
      .source_clock = fixture.clock_ref.id(),
      .reference_clock = fixture.clock_ref.id(),
      .execution_lane = 1U,
      .capacity = 1U,
      .source_generation = 1U,
  };
  struct FinishOnWake {
    detail::RuntimeNotificationSourceRegistry* registry{};
    SourceId source;
    bool finish{};
  } wake{.source = source};
  const detail::RuntimeNotificationSourceDescriptor descriptor{
      .owner = VertexId{1U},
      .request = request,
      .wake_requirement = ReadinessWakeRequirement::kDeploymentSelected,
      .wake_mode = WakeMode::kSleepingWaitset,
      .sender_reference_capacity = 2U,
      .clock = fixture.clock_ref,
      .wake_state = &wake,
      .wake =
          [](void* opaque) noexcept {
            auto& state = *static_cast<FinishOnWake*>(opaque);
            if (state.finish)
              state.registry->finish_callback_install(state.source);
          },
      .callback_family = true,
  };
  auto registry = detail::RuntimeNotificationSourceRegistry::create(
      std::span<const detail::RuntimeNotificationSourceDescriptor>{&descriptor, 1U});
  ASSERT_TRUE(registry);
  wake.registry = registry->get();
  auto binding = (*registry)->bind(request, fixture.clock_ref.at_ns(17));
  ASSERT_TRUE(binding);
  auto callback = (*registry)->acquire_callback(source, LifecycleTransitionPhase::kRestoreOld);
  ASSERT_TRUE(callback);
  // The physical failure wake permits the owner to finish installation before the producer
  // copies its diagnostic. That later boundary must not rewrite the accepted call's origin.
  wake.finish = true;
  ASSERT_TRUE(callback->fail(callback->state, Error{ErrorCode::kTimeout, "original"}));
  (*registry)->close();
  LifecycleTransitionPhase origin{LifecycleTransitionPhase::kNone};
  EXPECT_TRUE((*registry)->visit_callback_failures(&origin,
                                                   [](void* out,
                                                      VertexId,
                                                      SourceId,
                                                      ErrorCode,
                                                      std::string_view,
                                                      LifecycleTransitionPhase phase) noexcept {
                                                     *static_cast<LifecycleTransitionPhase*>(out) =
                                                         phase;
                                                   }));
  EXPECT_EQ(origin, LifecycleTransitionPhase::kRestoreOld);
  wake.finish = false;
}

// REQ: OPERATOR-081
// REQ: RUNTIME-105
TEST(RuntimeNotificationSourceRegistry, PhysicalWinnerAndIndependentAdmissionAreAuditedOnce) {
  using Origin = detail::RuntimeNotificationSourceRegistry::InstallFailureOrigin;
  for (const auto origin : {Origin::kTerminalOffer, Origin::kAdmission}) {
    SCOPED_TRACE(static_cast<int>(origin));
    auto fixture = make_fixture();
    const auto source = detail::make_source_id(93U);
    const detail::RuntimePortBindingRequest request{
        .plan_generation = 3U,
        .run_generation = 5U,
        .kind = detail::RuntimeEventKind::kNotification,
        .source = source,
        .source_clock = fixture.clock_ref.id(),
        .reference_clock = fixture.clock_ref.id(),
        .execution_lane = 1U,
        .capacity = 1U,
        .source_generation = 1U,
        .initial_source_sequence = std::numeric_limits<std::uint64_t>::max() - 1U,
    };
    const detail::RuntimeNotificationSourceDescriptor descriptor{
        .owner = VertexId{1U},
        .request = request,
        .sender_reference_capacity = 1U,
        .clock = fixture.clock_ref,
        .callback_family = true,
    };
    auto registry = detail::RuntimeNotificationSourceRegistry::create({&descriptor, 1U});
    ASSERT_TRUE(registry);
    auto binding = (*registry)->bind(request, fixture.clock_ref.at_ns(17));
    ASSERT_TRUE(binding);
    auto callback = (*registry)->acquire_callback(source);
    ASSERT_TRUE(callback);
    ASSERT_TRUE(callback->sender.post());
    std::array<detail::RuntimeEvent, 1U> events;
    ASSERT_EQ((*binding)->drain(events, nullptr).value(), 1U);
    ASSERT_TRUE((*binding)->retire(events.front().source_sequence));
    // Sequence exhaustion claims the physical terminal without publishing a managed cause.
    const auto exhausted = callback->sender.post();
    ASSERT_FALSE(exhausted);
    ASSERT_EQ(exhausted.error().code, ErrorCode::kResourceExhausted);
    EXPECT_FALSE(callback->fail(callback->state, Error{ErrorCode::kTimeout, "losing offer"}));
    (*registry)->record_callback_install_failure(
        source,
        Error{ErrorCode::kProtocolError, "installer evidence"},
        LifecycleTransitionPhase::kStartupForward,
        origin);
    EXPECT_TRUE((*registry)->has_callback_failure());
    (*registry)->close();
    struct Audit {
      unsigned count{};
      std::array<ErrorCode, 2U> codes{};
      std::array<std::string_view, 2U> messages{};
      std::array<LifecycleTransitionPhase, 2U> phases{};
    } audit;
    const auto visitor = [](void* out,
                            VertexId,
                            SourceId,
                            ErrorCode code,
                            std::string_view message,
                            LifecycleTransitionPhase phase) noexcept {
      auto& result = *static_cast<Audit*>(out);
      if (result.count < result.codes.size()) {
        result.codes[result.count] = code;
        result.messages[result.count] = message;
        result.phases[result.count] = phase;
      }
      ++result.count;
    };
    EXPECT_TRUE((*registry)->visit_callback_failures(&audit, visitor));
    const auto expected_count = origin == Origin::kAdmission ? 2U : 1U;
    EXPECT_EQ(audit.count, expected_count);
    EXPECT_EQ(audit.codes[0], ErrorCode::kResourceExhausted);
    EXPECT_TRUE(audit.messages[0].empty());
    EXPECT_EQ(audit.phases[0], LifecycleTransitionPhase::kNone);
    if (origin == Origin::kAdmission) {
      EXPECT_EQ(audit.codes[1], ErrorCode::kProtocolError);
      EXPECT_EQ(audit.messages[1], "installer evidence");
      EXPECT_EQ(audit.phases[1], LifecycleTransitionPhase::kStartupForward);
    }
    // Failed verdict is stable, while evidence is emitted at most once.
    EXPECT_TRUE((*registry)->visit_callback_failures(&audit, visitor));
    EXPECT_EQ(audit.count, expected_count);
  }
}

// REQ: OPERATOR-081
// REQ: LIFECYCLE-005
TEST(RuntimeNotificationSourceRegistry, RetainsPrimaryAdmissionBeforeRestorationWinner) {
  auto fixture = make_fixture();
  const auto source = detail::make_source_id(94U);
  const detail::RuntimePortBindingRequest request{
      .plan_generation = 3U,
      .run_generation = 5U,
      .kind = detail::RuntimeEventKind::kNotification,
      .source = source,
      .source_clock = fixture.clock_ref.id(),
      .reference_clock = fixture.clock_ref.id(),
      .execution_lane = 1U,
      .capacity = 1U,
      .source_generation = 1U,
  };
  const detail::RuntimeNotificationSourceDescriptor descriptor{
      .owner = VertexId{1U},
      .request = request,
      .sender_reference_capacity = 1U,
      .clock = fixture.clock_ref,
      .callback_family = true,
  };
  auto registry = detail::RuntimeNotificationSourceRegistry::create({&descriptor, 1U});
  ASSERT_TRUE(registry);
  auto binding = (*registry)->bind(request, fixture.clock_ref.at_ns(17));
  ASSERT_TRUE(binding);
  using Origin = detail::RuntimeNotificationSourceRegistry::InstallFailureOrigin;
  (*registry)->record_callback_install_failure(source,
                                               Error{ErrorCode::kNotFound, "primary admission"},
                                               LifecycleTransitionPhase::kRestartForward,
                                               Origin::kAdmission);
  // A repeated report must retain the first failure in this phase slot.
  (*registry)->record_callback_install_failure(source,
                                               Error{ErrorCode::kProtocolError, "replacement"},
                                               LifecycleTransitionPhase::kRestartForward,
                                               Origin::kAdmission);
  auto callback = (*registry)->acquire_callback(source, LifecycleTransitionPhase::kRestoreOld);
  ASSERT_TRUE(callback);
  ASSERT_TRUE(callback->fail(callback->state, Error{ErrorCode::kTimeout, "restore winner"}));
  (*registry)->record_callback_install_failure(source,
                                               Error{ErrorCode::kTimeout, "restore winner"},
                                               LifecycleTransitionPhase::kRestoreOld,
                                               Origin::kTerminalOffer);
  (*registry)->close();
  struct Audit {
    unsigned count{};
    std::array<std::string_view, 2U> messages{};
    std::array<LifecycleTransitionPhase, 2U> phases{};
  } audit;
  const auto visitor = [](void* out,
                          VertexId,
                          SourceId,
                          ErrorCode,
                          std::string_view message,
                          LifecycleTransitionPhase phase) noexcept {
    auto& result = *static_cast<Audit*>(out);
    if (result.count < result.messages.size()) {
      result.messages[result.count] = message;
      result.phases[result.count] = phase;
    }
    ++result.count;
  };
  EXPECT_TRUE((*registry)->visit_callback_failures(&audit, visitor));
  EXPECT_EQ(audit.count, 2U);
  EXPECT_EQ(audit.messages[0], "primary admission");
  EXPECT_EQ(audit.phases[0], LifecycleTransitionPhase::kRestartForward);
  EXPECT_EQ(audit.messages[1], "restore winner");
  EXPECT_EQ(audit.phases[1], LifecycleTransitionPhase::kRestoreOld);
  EXPECT_TRUE((*registry)->visit_callback_failures(&audit, visitor));
  EXPECT_EQ(audit.count, 2U);
}

struct NotificationWakeRoutes {
  detail::RuntimeWakeState destination;
  detail::RuntimeWakeState unrelated;
  unsigned publications{};
  unsigned controls{};
  unsigned late_calls{};
  bool retired{};

  static void publish(void* opaque) noexcept {
    auto& self = *static_cast<NotificationWakeRoutes*>(opaque);
    if (self.retired)
      ++self.late_calls;
    ++self.publications;
    static_cast<void>(self.destination.signal_coalesced());
  }
  static void control(void* opaque) noexcept {
    auto& self = *static_cast<NotificationWakeRoutes*>(opaque);
    if (self.retired)
      ++self.late_calls;
    ++self.controls;
    self.destination.signal();
    self.unrelated.signal();
  }
};

// REQ: RUNTIME-025
// REQ: OPERATOR-081
// REQ: RUNTIME-105
TEST(RuntimeNotificationSourceRegistry, AcceptedPostsUseOwnerRouteAndFailureKeepsBroadcast) {
  using namespace std::chrono_literals;
  auto fixture = make_fixture();
  NotificationWakeRoutes wakes;
  constexpr VertexId kOwner{1U};
  constexpr PlanGenerationId kPlanGeneration{3U};
  const auto source_id = detail::make_source_id(92U);
  const detail::RuntimePortBindingRequest request{.plan_generation = kPlanGeneration,
                                                  .run_generation = 5U,
                                                  .kind = detail::RuntimeEventKind::kNotification,
                                                  .source = source_id,
                                                  .source_clock = fixture.clock_ref.id(),
                                                  .reference_clock = fixture.clock_ref.id(),
                                                  .execution_lane = 1U,
                                                  .capacity = 3U,
                                                  .source_generation = 1U};
  const detail::RuntimeNotificationSourceDescriptor descriptor{
      .owner = kOwner,
      .request = request,
      .wake_requirement = ReadinessWakeRequirement::kDeploymentSelected,
      .wake_mode = WakeMode::kSleepingWaitset,
      .sender_reference_capacity = 2U,
      .clock = fixture.clock_ref,
      .wake_state = &wakes,
      .wake = &NotificationWakeRoutes::control,
      .publication_wake_state = &wakes,
      .publication_wake = &NotificationWakeRoutes::publish,
      .callback_family = true};
  auto registry = detail::RuntimeNotificationSourceRegistry::create({&descriptor, 1U});
  ASSERT_TRUE(registry);
  auto binding = (*registry)->bind(request, fixture.clock_ref.at_ns(17));
  ASSERT_TRUE(binding);
  NotificationSource source;
  detail::ReadinessSourceAccess::bind(
      source,
      detail::ReadinessSourceAccess::make_ref<ReadinessSourceKind::kNotification>(source_id,
                                                                                  kPlanGeneration));
  auto sender = (*registry)->acquire_sender(
      kOwner, source, LifecycleStage::kArm, LifecycleTransitionPhase::kStartupForward);
  ASSERT_TRUE(sender);
  const auto not_ready = sender->post();
  ASSERT_FALSE(not_ready);
  EXPECT_EQ(not_ready.error().code, ErrorCode::kNotReady);
  EXPECT_EQ(wakes.publications, 0U);
  EXPECT_EQ(wakes.controls, 0U);
  auto callback = (*registry)->acquire_callback(source_id);
  ASSERT_TRUE(callback);
  // Managed installation can publish before ordinary sender ingress opens.
  ASSERT_TRUE(callback->sender.post());
  ASSERT_TRUE((*registry)->arm_startup());
  ASSERT_TRUE(sender->post());
  ASSERT_TRUE(callback->sender.post());
  EXPECT_EQ(wakes.publications, 3U);
  EXPECT_EQ(wakes.controls, 0U);
  EXPECT_TRUE(wakes.destination.wait_for(0ns));
  EXPECT_FALSE(wakes.destination.wait_for(0ns));  // Three witnesses, one coalesced hint.
  EXPECT_FALSE(wakes.unrelated.wait_for(0ns));
  const auto backpressured = sender->post();
  ASSERT_FALSE(backpressured);
  EXPECT_EQ(backpressured.error().code, ErrorCode::kBackpressured);
  EXPECT_EQ(wakes.publications, 3U);
  EXPECT_EQ(wakes.controls, 0U);
  std::array<detail::RuntimeEvent, 3U> events;
  const auto drained = (*binding)->drain(events, nullptr);
  ASSERT_TRUE(drained);
  ASSERT_EQ(*drained, events.size());
  for (std::size_t index = 0U; index < events.size(); ++index) {
    EXPECT_EQ(events[index].source_sequence, index + 1U);
    ASSERT_TRUE((*binding)->retire(events[index].source_sequence));
  }
  ASSERT_TRUE(callback->fail(callback->state, Error{ErrorCode::kFailure, "native failure"}));
  EXPECT_EQ(wakes.controls, 1U);
  EXPECT_EQ(wakes.publications, 3U);
  EXPECT_TRUE(wakes.destination.wait_for(0ns));
  EXPECT_TRUE(wakes.unrelated.wait_for(0ns));
  const auto no_witness = (*binding)->drain(events, nullptr);
  ASSERT_FALSE(no_witness);
  EXPECT_EQ(no_witness.error().code, ErrorCode::kFailure);
  (*registry)->close();
  registry->reset();
  binding->reset();
  wakes.retired = true;
  const auto ordinary_closed = sender->post();
  const auto managed_closed = callback->sender.post();
  ASSERT_FALSE(ordinary_closed);
  ASSERT_FALSE(managed_closed);
  EXPECT_EQ(ordinary_closed.error().code, ErrorCode::kClosed);
  EXPECT_EQ(managed_closed.error().code, ErrorCode::kClosed);
  EXPECT_EQ(wakes.late_calls, 0U);
}

// A real managed callback can fail after an accepted drain cut. Cleanup must consume its
// bookkeeping without reopening physical admission or replacing the winning typed failure.
// REQ: RUNTIME-116
TEST(RuntimeNotificationSourceRegistry, FailedOrClosedDrainCutReleasesWithoutReopeningAdmission) {
  for (const bool fail_source : {true, false}) {
    SCOPED_TRACE(fail_source ? "callback failure" : "normal close");
    auto fixture = make_fixture();
    constexpr VertexId kOwner{1U};
    constexpr PlanGenerationId kPlanGeneration{3U};
    const auto source = detail::make_source_id(93U);
    const detail::RuntimePortBindingRequest request{.plan_generation = kPlanGeneration,
                                                    .run_generation = 5U,
                                                    .kind = detail::RuntimeEventKind::kNotification,
                                                    .source = source,
                                                    .source_clock = fixture.clock_ref.id(),
                                                    .reference_clock = fixture.clock_ref.id(),
                                                    .execution_lane = 1U,
                                                    .capacity = 1U,
                                                    .source_generation = 1U};
    const detail::RuntimeNotificationSourceDescriptor descriptor{
        .owner = kOwner,
        .request = request,
        .wake_requirement = ReadinessWakeRequirement::kDeploymentSelected,
        .wake_mode = WakeMode::kSleepingWaitset,
        .sender_reference_capacity = 1U,
        .clock = fixture.clock_ref,
        .callback_family = true};
    auto registry = detail::RuntimeNotificationSourceRegistry::create({&descriptor, 1U});
    ASSERT_TRUE(registry);
    auto binding = (*registry)->bind(request, fixture.clock_ref.at_ns(17));
    ASSERT_TRUE(binding);
    auto callback = (*registry)->acquire_callback(source);
    ASSERT_TRUE(callback);
    ASSERT_TRUE((*registry)->arm_startup());
    ASSERT_TRUE(callback->sender.post());
    const std::array owners{kOwner};
    ASSERT_TRUE((*registry)->cut_notifications(owners, 17U));
    const auto pending = (*registry)->notification_cut_drained(owners, 17U);
    ASSERT_TRUE(pending);
    ASSERT_FALSE(*pending);
    if (fail_source) {
      ASSERT_TRUE(callback->fail(callback->state, Error{ErrorCode::kTimeout}));
      const auto failed = (*registry)->notification_cut_drained(owners, 17U);
      ASSERT_FALSE(failed);
      EXPECT_EQ(failed.error().code, ErrorCode::kTimeout);
    } else {
      (*registry)->close();
    }
    (*registry)->release_notification_cut(owners, 17U);
    (*registry)->release_notification_cut(owners, 17U);  // Bookkeeping release is idempotent.
    const auto post = callback->sender.post();
    ASSERT_FALSE(post);
    EXPECT_EQ(post.error().code, ErrorCode::kClosed);
    const auto terminal = (*binding)->terminal_status();
    if (fail_source) {
      ASSERT_FALSE(terminal);
      EXPECT_EQ(terminal.error().code, ErrorCode::kTimeout);
    } else {
      EXPECT_TRUE(terminal);
      EXPECT_TRUE((*binding)->closed());
    }
  }
}

}  // namespace
}  // namespace holoscan
