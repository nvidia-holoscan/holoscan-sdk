/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#endif

#include "../common/allocation_counter.hpp"
#include "core/diagnostic_registry.hpp"
#include "core/source_id_internal.hpp"
#include "runtime/native_readiness_wait.hpp"
#include "runtime/physical_readiness_binding.hpp"
#include "runtime/runtime_diagnostic_sink.hpp"
#include "runtime/runtime_test_access.hpp"
#include "runtime/source_wait.hpp"
#include "runtime_test_graph.hpp"

namespace holoscan {
namespace {

constexpr ClockId kClock{17U};

// Wraps a nanosecond timestamp into a TimePoint on the shared test clock (kClock = 17).
[[nodiscard]] TimePoint at(std::int64_t timestamp_ns) {
  return TimePoint{timestamp_ns, kClock};
}

// Tracks poll/wake/assertion counts for the poll_asserted and wake callbacks injected into
// a PhysicalReadinessBinding under test. In alternate mode, asserts on odd polls up to
// max_assertions. Representative test: HoldsReadableCreditUntilRetirementAndRearmsLevel.
struct CallbackState {
  std::atomic_bool asserted{};
  std::atomic<std::uint32_t> polls{};
  std::atomic<std::uint32_t> wakes{};
  std::atomic<std::size_t> poll_thread_hash{};
  std::atomic<std::uint32_t> assertions{};
  bool alternate{};
  std::uint32_t max_assertions{};
};

// Suspends a publisher mid-flight at a specific PhysicalReadinessPublicationCheckpoint so
// a concurrent terminal action (close/fail/invalidate) can race the publication path.
// Representative test: TerminalTransitionOwnsPublicationCreditExactlyOnce.
class PublicationBarrier {
 public:
  explicit PublicationBarrier(detail::PhysicalReadinessPublicationCheckpoint checkpoint)
      : checkpoint_(checkpoint) {}

  [[nodiscard]] bool wait_until_entered() {
    std::unique_lock lock(mutex_);
    return cv_.wait_for(lock, std::chrono::seconds{5}, [this] { return entered_; });
  }

  void release() {
    const std::lock_guard lock(mutex_);
    released_ = true;
    cv_.notify_all();
  }

  void checkpoint(detail::PhysicalReadinessPublicationCheckpoint checkpoint) noexcept {
    if (checkpoint != checkpoint_) {
      return;
    }
    std::unique_lock lock(mutex_);
    entered_ = true;
    cv_.notify_all();
    cv_.wait(lock, [this] { return released_; });
  }

 private:
  detail::PhysicalReadinessPublicationCheckpoint checkpoint_;
  std::mutex mutex_;
  std::condition_variable cv_;
  bool entered_{};
  bool released_{};
};

// Free-function shim that forwards checkpoint callbacks to the owning PublicationBarrier.
void publication_checkpoint(void* state,
                            detail::PhysicalReadinessPublicationCheckpoint checkpoint) noexcept {
  static_cast<PublicationBarrier*>(state)->checkpoint(checkpoint);
}

// Busy-poll predicate callback: returns whether the bound source is considered "ready".
// In alternate mode, returns true only on odd-numbered polls, up to max_assertions times.
[[nodiscard]] expected<bool, Error> poll_asserted(void* state) noexcept {
  auto& callbacks = *static_cast<CallbackState*>(state);
  const std::uint32_t poll = callbacks.polls.fetch_add(1U, std::memory_order_relaxed) + 1U;
  callbacks.poll_thread_hash.store(std::hash<std::thread::id>{}(std::this_thread::get_id()),
                                   std::memory_order_release);
  if (callbacks.alternate) {
    if ((poll & 1U) == 0U) {
      return false;
    }
    const std::uint32_t assertion = callbacks.assertions.fetch_add(1U, std::memory_order_relaxed);
    return assertion < callbacks.max_assertions;
  }
  return callbacks.asserted.load(std::memory_order_acquire);
}

[[nodiscard]] expected<bool, Error> poll_clock_binding_failure(void*) noexcept {
  return make_unexpected(
      Error{ErrorCode::kProtocolError,
            "RUNTIME_CLOCK_BINDING_UNAVAILABLE: injected readiness clock failure"});
}

// Wake callback: increments the wake count each time the binding signals the executor.
void wake(void* state) noexcept {
  static_cast<CallbackState*>(state)->wakes.fetch_add(1U, std::memory_order_relaxed);
}

// Factory helper that builds a PhysicalReadinessBindingDescriptor with sensible defaults.
// Wires poll/wake callbacks when provided; sets wake mode based on Condition timing options.
[[nodiscard]] detail::PhysicalReadinessBindingDescriptor descriptor(
    std::uint32_t source, detail::RuntimeEventKind kind, std::uint32_t capacity,
    CallbackState* callbacks = nullptr) {
  return detail::PhysicalReadinessBindingDescriptor{
      .request =
          detail::RuntimePortBindingRequest{
              .plan_generation = 1U,
              .run_generation = 1U,
              .kind = kind,
              .source = detail::make_source_id(source),
              .source_clock = kClock,
              .reference_clock = kClock,
              .execution_lane = source - 1U,
              .capacity = capacity,
              .source_generation = 1U,
          },
      .wake_requirement = kind == detail::RuntimeEventKind::kCondition
                              ? ReadinessWakeRequirement::kBusyPollRequired
                              : ReadinessWakeRequirement::kDeploymentSelected,
      .wake_mode = kind == detail::RuntimeEventKind::kCondition ? WakeMode::kBusyPoll
                                                                : WakeMode::kSleepingWaitset,
      .execution_lane = source - 1U,
      .poll_state = callbacks,
      .poll_asserted = callbacks == nullptr ? nullptr : &poll_asserted,
      .wake_state = callbacks,
      .wake = callbacks == nullptr ? nullptr : &wake,
      .condition = kind == detail::RuntimeEventKind::kCondition
                       ? std::optional<ConditionRecord>{ConditionRecord{
                             .name = "predicate",
                             .options = {.invocation_budget = std::chrono::milliseconds{500}},
                             .firing = ConditionFiring::kRisingEdge}}
                       : std::nullopt,
  };
}

// Groups a PhysicalReadinessBindingFactory, one bound PortBinding, and a control handle
// into a single object for concise per-test setup via the bind() helper below.
struct BoundSource {
  std::shared_ptr<detail::PhysicalReadinessBindingFactory> factory;
  std::unique_ptr<detail::PortBinding> binding;
  detail::PhysicalReadinessControl control;
};

// RuntimePortBindingFactory adapter that creates a busy-poll PhysicalReadinessBinding
// backed by CallbackState; exposes the outstanding credit count for post-run assertions.
// Used by: RunSessionPollsOnSelectedLane..., RunSessionRejectsUnaccepted...,
//          RunSessionReturnsCreditOnCallbackFailureAndCooperativeStop.
class PollingPhysicalFactory final : public detail::RuntimePortBindingFactory {
 public:
  PollingPhysicalFactory(CallbackState& callbacks, std::uint32_t execution_lane,
                         expected<bool, Error> (*poll)(void*) noexcept = &poll_asserted)
      : callbacks_(&callbacks), execution_lane_(execution_lane), poll_(poll) {}

  [[nodiscard]] expected<std::unique_ptr<detail::PortBinding>, Error> bind(
      const detail::RuntimePortBindingRequest& request,
      TimePoint start_coordinate) noexcept override {
    detail::PhysicalReadinessBindingDescriptor source{
        .request = request,
        .wake_requirement = ReadinessWakeRequirement::kBusyPollRequired,
        .wake_mode = WakeMode::kBusyPoll,
        .execution_lane = execution_lane_,
        .poll_state = callbacks_,
        .poll_asserted = poll_,
    };
    if (request.kind == detail::RuntimeEventKind::kCondition) {
      source.condition =
          ConditionRecord{.name = "activation",
                          .options = {.invocation_budget = std::chrono::milliseconds{500}},
                          .firing = ConditionFiring::kRisingEdge};
    }
    auto created = detail::PhysicalReadinessBindingFactory::create(
        std::span<const detail::PhysicalReadinessBindingDescriptor>{&source, 1U});
    if (!created) {
      return make_unexpected(std::move(created.error()));
    }
    auto binding = (*created)->bind(request, start_coordinate);
    if (!binding) {
      return make_unexpected(std::move(binding.error()));
    }
    auto control = (*created)->control(
        request.source, request.plan_generation, request.run_generation, request.source_generation);
    if (!control) {
      return make_unexpected(std::move(control.error()));
    }
    physical_ = std::move(*created);
    control_ = std::move(*control);
    return binding;
  }

  [[nodiscard]] std::size_t outstanding() const noexcept { return control_.outstanding(); }

 private:
  CallbackState* callbacks_{};
  std::uint32_t execution_lane_{};
  expected<bool, Error> (*poll_)(void*) noexcept {};
  std::shared_ptr<detail::PhysicalReadinessBindingFactory> physical_;
  detail::PhysicalReadinessControl control_;
};

class RejectingPhysicalFactory final : public detail::RuntimePortBindingFactory {
 public:
  explicit RejectingPhysicalFactory(Error error = Error{ErrorCode::kIncompatible,
                                                        "driver-specific readiness failure"})
      : error_(std::move(error)) {}

  [[nodiscard]] expected<std::unique_ptr<detail::PortBinding>, Error> bind(
      const detail::RuntimePortBindingRequest&, TimePoint) noexcept override {
    return make_unexpected(error_);
  }

 private:
  Error error_;
};

struct TerminalSummarySnapshot {
  DiagnosticId first_diagnostic{};
  std::string first_token;
};

class RecordingTerminalSummarySink final : public detail::RuntimeTerminalSummarySink {
 public:
  void publish(const detail::RuntimeTerminalSummary& summary) override {
    const std::lock_guard lock(mutex_);
    snapshots_.push_back(TerminalSummarySnapshot{
        .first_diagnostic = summary.first_diagnostic,
        .first_token = std::string{summary.first_token},
    });
  }

  [[nodiscard]] std::vector<TerminalSummarySnapshot> snapshot() const {
    const std::lock_guard lock(mutex_);
    return snapshots_;
  }

 private:
  mutable std::mutex mutex_;
  std::vector<TerminalSummarySnapshot> snapshots_;
};

// Test helper: creates a PhysicalReadinessBindingFactory, calls bind(), and acquires
// the control handle; panics via EXPECT macros on any failure.
[[nodiscard]] BoundSource bind(detail::PhysicalReadinessBindingDescriptor source) {
  auto created = detail::PhysicalReadinessBindingFactory::create(
      std::span<const detail::PhysicalReadinessBindingDescriptor>{&source, 1U});
  EXPECT_TRUE(created.has_value());
  auto bound = (*created)->bind(source.request, at(1));
  EXPECT_TRUE(bound.has_value());
  auto control = (*created)->control(source.request.source,
                                     source.request.plan_generation,
                                     source.request.run_generation,
                                     source.request.source_generation);
  EXPECT_TRUE(control.has_value());
  return BoundSource{
      .factory = std::move(*created),
      .binding = std::move(*bound),
      .control = std::move(*control),
  };
}

// REQ: RUNTIME-007
// REQ: OPERATOR-081
TEST(PhysicalReadinessBinding, ErrorOriginComesFromFailedBranchRatherThanLaterSourceStatus) {
  auto source = bind(descriptor(1U, detail::RuntimeEventKind::kNotification, 1U));
  ASSERT_TRUE(source.control.try_fail(ErrorCode::kInvalidArgument));
  detail::ReadinessErrorOrigin origin{detail::ReadinessErrorOrigin::kOperation};
  const auto invalid = source.binding->poll(TimePoint{}, &origin);
  ASSERT_FALSE(invalid);
  EXPECT_EQ(invalid.error().code, ErrorCode::kInvalidArgument);
  EXPECT_EQ(origin, detail::ReadinessErrorOrigin::kOperation);
  const auto terminal = source.binding->poll(at(2), &origin);
  ASSERT_FALSE(terminal);
  EXPECT_EQ(terminal.error().code, ErrorCode::kInvalidArgument);
  EXPECT_EQ(origin, detail::ReadinessErrorOrigin::kTerminalFailure);
  origin = detail::ReadinessErrorOrigin::kOperation;
  std::array<detail::RuntimeEvent, 1> events;
  const auto drained = source.binding->drain(events, &origin);
  ASSERT_FALSE(drained);
  EXPECT_EQ(drained.error().code, ErrorCode::kInvalidArgument);
  EXPECT_EQ(origin, detail::ReadinessErrorOrigin::kTerminalFailure);
}

// REQ: RUNTIME-007
// REQ: LIFECYCLE-005
// REQ: OPERATOR-081
TEST(PhysicalReadinessBinding, FailureSnapshotUsesActualGenerationAfterControlBecomesStale) {
  const auto specification = descriptor(1U, detail::RuntimeEventKind::kNotification, 1U);
  auto source = bind(specification);
  const auto generation = source.binding->advance_source_generation();
  ASSERT_TRUE(generation);
  ASSERT_EQ(*generation, 2U);
  auto current = source.factory->control(specification.request.source,
                                         specification.request.plan_generation,
                                         specification.request.run_generation,
                                         *generation);
  ASSERT_TRUE(current);
  ASSERT_TRUE(current->try_fail(ErrorCode::kTimeout));
  // Registry controls can retain the old stamp after restart; the terminal audit needs the
  // physical generation that actually accepted failure, not that stale authority stamp.
  const auto snapshot = source.control.failure_snapshot();
  EXPECT_EQ(snapshot.generation, 2U);
  EXPECT_EQ(snapshot.code, ErrorCode::kTimeout);
  EXPECT_FALSE(source.binding->advance_source_generation());
}

// REQ: RUNTIME-007
// REQ: RUNTIME-102
TEST(PhysicalReadinessBinding, RejectsDuplicateMissingAndUnmonitoredDescriptorsBeforeBind) {
  // Key setup: same descriptor used twice; also tests monitored_health_required without _bound.
  auto source = descriptor(1U, detail::RuntimeEventKind::kNotification, 2U);
  const std::array duplicates{source, source};
  auto duplicate = detail::PhysicalReadinessBindingFactory::create(duplicates);
  ASSERT_FALSE(duplicate.has_value());
  EXPECT_EQ(duplicate.error().code, ErrorCode::kDuplicateName);

  source.monitored_health_required = true;
  source.monitored_health_disposition = EndpointClockHealthDisposition::kFailRun;
  auto unavailable = detail::PhysicalReadinessBindingFactory::create(
      std::span<const detail::PhysicalReadinessBindingDescriptor>{&source, 1U});
  ASSERT_FALSE(unavailable.has_value());
  EXPECT_EQ(unavailable.error().code, ErrorCode::kNotSupported);

  source.monitored_health_bound = true;
  auto created = detail::PhysicalReadinessBindingFactory::create(
      std::span<const detail::PhysicalReadinessBindingDescriptor>{&source, 1U});
  ASSERT_TRUE(created.has_value());
  auto missing_request = source.request;
  missing_request.source = detail::make_source_id(77U);
  auto missing = (*created)->bind(missing_request, at(1));
  ASSERT_FALSE(missing.has_value());
  EXPECT_EQ(missing.error().code, ErrorCode::kNotFound);

  auto mismatched = source.request;
  mismatched.capacity = 3U;
  auto wrong = (*created)->bind(mismatched, at(1));
  ASSERT_FALSE(wrong.has_value());
  EXPECT_EQ(wrong.error().code, ErrorCode::kIncompatible);

  auto foreign_plan = source.request;
  ++foreign_plan.plan_generation;
  wrong = (*created)->bind(foreign_plan, at(1));
  ASSERT_FALSE(wrong.has_value());
  EXPECT_EQ(wrong.error().code, ErrorCode::kIncompatible);
  auto foreign_control = (*created)->control(source.request.source,
                                             foreign_plan.plan_generation,
                                             source.request.run_generation,
                                             source.request.source_generation);
  // Key assertion: each violation returns a distinct error code without corrupting state.
  ASSERT_FALSE(foreign_control.has_value());
  EXPECT_EQ(foreign_control.error().code, ErrorCode::kStaleEndpoint);

  auto stale_run = source.request;
  ++stale_run.run_generation;
  wrong = (*created)->bind(stale_run, at(1));
  ASSERT_FALSE(wrong.has_value());
  EXPECT_EQ(wrong.error().code, ErrorCode::kIncompatible);
  foreign_control = (*created)->control(source.request.source,
                                        source.request.plan_generation,
                                        stale_run.run_generation,
                                        source.request.source_generation);
  ASSERT_FALSE(foreign_control.has_value());
  EXPECT_EQ(foreign_control.error().code, ErrorCode::kStaleEndpoint);

  auto foreign_clock = source.request;
  foreign_clock.reference_clock = ClockId{18U};
  wrong = (*created)->bind(foreign_clock, TimePoint{1, foreign_clock.reference_clock});
  ASSERT_FALSE(wrong.has_value());
  EXPECT_EQ(wrong.error().code, ErrorCode::kIncompatible);

  auto foreign_lane = source.request;
  ++foreign_lane.execution_lane;
  wrong = (*created)->bind(foreign_lane, at(1));
  ASSERT_FALSE(wrong.has_value());
  EXPECT_EQ(wrong.error().code, ErrorCode::kIncompatible);

  auto mismatched_lane = source;
  ++mismatched_lane.execution_lane;
  auto mismatched_lane_factory = detail::PhysicalReadinessBindingFactory::create(
      std::span<const detail::PhysicalReadinessBindingDescriptor>{&mismatched_lane, 1U});
  ASSERT_FALSE(mismatched_lane_factory.has_value());
  EXPECT_EQ(mismatched_lane_factory.error().code, ErrorCode::kInvalidArgument);

  auto invalid_lane = source;
  invalid_lane.execution_lane = std::numeric_limits<std::uint32_t>::max();
  auto invalid_lane_factory = detail::PhysicalReadinessBindingFactory::create(
      std::span<const detail::PhysicalReadinessBindingDescriptor>{&invalid_lane, 1U});
  ASSERT_FALSE(invalid_lane_factory.has_value());
  EXPECT_EQ(invalid_lane_factory.error().code, ErrorCode::kInvalidArgument);
}

// REQ: RUNTIME-007
// REQ: RUNTIME-102
TEST(PhysicalReadinessBinding, HoldsReadableCreditUntilRetirementAndRearmsLevel) {
  // Key setup: kReadable kind with capacity=1; credit is held from accept through retire.
  CallbackState callbacks;
  auto source = bind(descriptor(1U, detail::RuntimeEventKind::kReadable, 1U, &callbacks));

  ASSERT_TRUE(source.control.observe_readable(true, at(10)).has_value());
  ASSERT_TRUE(source.control.observe_readable(true, at(11)).has_value());
  EXPECT_EQ(source.control.outstanding(), 1U);

  detail::RuntimeEvent event;
  auto drained = source.binding->drain(std::span<detail::RuntimeEvent>{&event, 1U}, nullptr);
  ASSERT_TRUE(drained.has_value());
  ASSERT_EQ(*drained, 1U);
  EXPECT_EQ(event.kind, detail::RuntimeEventKind::kReadable);
  EXPECT_EQ(event.source_sequence, 1U);
  EXPECT_EQ(event.reference_time, at(10));

  // Dequeue is not retirement; the accepted-through-retirement credit remains charged.
  EXPECT_EQ(source.control.outstanding(), 1U);
  ASSERT_TRUE(source.control.observe_readable(true, at(12)).has_value());
  drained = source.binding->drain(std::span<detail::RuntimeEvent>{&event, 1U}, nullptr);
  ASSERT_TRUE(drained.has_value());
  EXPECT_EQ(*drained, 0U);

  ASSERT_TRUE(source.control.retire(1U).has_value());
  EXPECT_EQ(source.control.outstanding(), 0U);
  ASSERT_TRUE(source.control.observe_readable(true, at(13)).has_value());
  drained = source.binding->drain(std::span<detail::RuntimeEvent>{&event, 1U}, nullptr);
  ASSERT_TRUE(drained.has_value());
  // Key assertion: after retire(), the next observe_readable arms a fresh event (seq 2).
  ASSERT_EQ(*drained, 1U);
  EXPECT_EQ(event.source_sequence, 2U);
  EXPECT_EQ(event.reference_time, at(13));
  EXPECT_GE(callbacks.wakes.load(std::memory_order_relaxed), 3U);
}

// REQ: RUNTIME-007
// REQ: RUNTIME-102
TEST(PhysicalReadinessBinding, OrdersConcurrentNotificationsAndDoesNotReturnCreditOnDrain) {
  // Key setup: capacity-4 binding; 8 concurrent producers race to post — only 4 accepted.
  auto source = bind(descriptor(2U, detail::RuntimeEventKind::kNotification, 4U));

  std::atomic<std::uint32_t> accepted{};
  std::vector<std::thread> producers;
  producers.reserve(8U);
  for (std::uint32_t index = 0U; index < 8U; ++index) {
    producers.emplace_back([&, index] {
      auto posted = source.control.post_notification(at(20 + index));
      if (posted) {
        accepted.fetch_add(1U, std::memory_order_relaxed);
      } else {
        EXPECT_EQ(posted.error().code, ErrorCode::kBackpressured);
      }
    });
  }
  for (auto& producer : producers) {
    producer.join();
  }
  EXPECT_EQ(accepted.load(std::memory_order_relaxed), 4U);
  EXPECT_EQ(source.control.outstanding(), 4U);

  std::array<detail::RuntimeEvent, 4U> events;
  auto drained = source.binding->drain(events, nullptr);
  ASSERT_TRUE(drained.has_value());
  ASSERT_EQ(*drained, events.size());
  for (std::size_t index = 0U; index < events.size(); ++index) {
    EXPECT_EQ(events[index].source_sequence, index + 1U);
  }
  auto still_full = source.control.post_notification(at(40));
  ASSERT_FALSE(still_full.has_value());
  EXPECT_EQ(still_full.error().code, ErrorCode::kBackpressured);

  for (const auto& event : events) {
    ASSERT_TRUE(source.control.retire(event.source_sequence).has_value());
  }
  // Key assertion: capacity restores only after explicit retire; next post gets sequence 5.
  ASSERT_TRUE(source.control.post_notification(at(41)).has_value());
  detail::RuntimeEvent next;
  drained = source.binding->drain(std::span<detail::RuntimeEvent>{&next, 1U}, nullptr);
  ASSERT_TRUE(drained.has_value());
  ASSERT_EQ(*drained, 1U);
  EXPECT_EQ(next.source_sequence, 5U);
}

// REQ: RUNTIME-025
// REQ: RUNTIME-105
TEST(PhysicalReadinessBinding, CapacityOneConcurrentReusePreservesEveryNotification) {
  // Key setup: a producer continuously reuses one notification cell while a consumer drains and
  // retires it, repeatedly exercising the release-to-publish handoff at the same ring index.
  constexpr std::uint64_t kNotificationCount = 20'000U;
  auto source = bind(descriptor(18U, detail::RuntimeEventKind::kNotification, 1U));
  std::atomic_bool stop{};
  std::atomic<ErrorCode> first_error{ErrorCode::kSuccess};
  std::atomic<std::uint64_t> accepted{};
  std::atomic<std::uint64_t> retired{};

  std::thread producer([&] {
    while (!stop.load(std::memory_order_acquire) &&
           accepted.load(std::memory_order_relaxed) < kNotificationCount) {
      const auto posted = source.control.post_notification(at(100));
      if (posted) {
        accepted.fetch_add(1U, std::memory_order_relaxed);
      } else if (posted.error().code == ErrorCode::kBackpressured) {
        std::this_thread::yield();
      } else {
        first_error.store(posted.error().code, std::memory_order_release);
        stop.store(true, std::memory_order_release);
      }
    }
  });

  std::thread consumer([&] {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds{5};
    std::uint64_t expected_sequence = 1U;
    while (!stop.load(std::memory_order_acquire) && expected_sequence <= kNotificationCount &&
           std::chrono::steady_clock::now() < deadline) {
      detail::RuntimeEvent event;
      const auto drained =
          source.binding->drain(std::span<detail::RuntimeEvent>{&event, 1U}, nullptr);
      if (!drained) {
        first_error.store(drained.error().code, std::memory_order_release);
        stop.store(true, std::memory_order_release);
        break;
      }
      if (*drained == 0U) {
        std::this_thread::yield();
        continue;
      }
      if (event.source_sequence != expected_sequence) {
        first_error.store(ErrorCode::kProtocolError, std::memory_order_release);
        stop.store(true, std::memory_order_release);
        break;
      }
      const auto released = source.control.retire(event.source_sequence);
      if (!released) {
        first_error.store(released.error().code, std::memory_order_release);
        stop.store(true, std::memory_order_release);
        break;
      }
      retired.fetch_add(1U, std::memory_order_relaxed);
      ++expected_sequence;
    }
    if (expected_sequence <= kNotificationCount) {
      stop.store(true, std::memory_order_release);
    }
  });

  consumer.join();
  stop.store(true, std::memory_order_release);
  producer.join();

  // Key assertion: no accepted cell disappears across repeated capacity-one retirement/reuse.
  EXPECT_EQ(first_error.load(std::memory_order_acquire), ErrorCode::kSuccess);
  EXPECT_EQ(accepted.load(std::memory_order_relaxed), kNotificationCount);
  EXPECT_EQ(retired.load(std::memory_order_relaxed), kNotificationCount);
  EXPECT_EQ(source.control.outstanding(), 0U);
}

// REQ: RUNTIME-007
// REQ: RUNTIME-102
TEST(PhysicalReadinessBinding, DoorbellCoalescesEqualRejectsLowerAndPreservesTokenOnPressure) {
  // Key setup: kDoorbell with capacity=1; equal witness coalesces, lower is kProtocolError.
  auto source = bind(descriptor(3U, detail::RuntimeEventKind::kDoorbell, 1U));

  auto first = source.control.ring_doorbell(3U, at(30));
  ASSERT_TRUE(first.has_value());
  EXPECT_TRUE(first->witness_accepted);
  EXPECT_EQ(first->missed_count, 2U);

  auto equal = source.control.ring_doorbell(3U, at(31));
  ASSERT_TRUE(equal.has_value());
  EXPECT_TRUE(equal->coalesced);
  auto lower = source.control.ring_doorbell(2U, at(32));
  ASSERT_FALSE(lower.has_value());
  EXPECT_EQ(lower.error().code, ErrorCode::kProtocolError);

  auto full = source.control.ring_doorbell(4U, at(33));
  ASSERT_FALSE(full.has_value());
  EXPECT_EQ(full.error().code, ErrorCode::kBackpressured);

  detail::RuntimeEvent event;
  auto drained = source.binding->drain(std::span<detail::RuntimeEvent>{&event, 1U}, nullptr);
  ASSERT_TRUE(drained.has_value());
  ASSERT_EQ(*drained, 1U);
  ASSERT_TRUE(source.control.retire(event.source_sequence).has_value());

  // Key assertion: after retire, higher-witness doorbell succeeds and exposes previous_token.
  auto retried = source.control.ring_doorbell(4U, at(34));
  ASSERT_TRUE(retried.has_value());
  EXPECT_TRUE(retried->witness_accepted);
  EXPECT_EQ(retried->previous_token, 3U);
  EXPECT_EQ(retried->missed_count, 0U);
}

// REQ: RUNTIME-007
// REQ: RUNTIME-102
TEST(PhysicalReadinessBinding, PollsUntimedConditionOnlyOnBusyLaneAndRequiresFalseRearm) {
  // Key setup: An omitted Condition poll_period requires busy polling.
  // Rearm requires a false->true transition; continuous true does not rearm after retire.
  CallbackState callbacks;
  auto source_descriptor = descriptor(4U, detail::RuntimeEventKind::kCondition, 1U, &callbacks);

  auto missing_record = source_descriptor;
  missing_record.condition.reset();
  auto missing_rejected = detail::PhysicalReadinessBindingFactory::create(
      std::span<const detail::PhysicalReadinessBindingDescriptor>{&missing_record, 1U});
  ASSERT_FALSE(missing_rejected.has_value());
  EXPECT_EQ(missing_rejected.error().code, ErrorCode::kInvalidArgument);

  auto invalid = source_descriptor;
  invalid.wake_mode = WakeMode::kSleepingWaitset;
  auto rejected = detail::PhysicalReadinessBindingFactory::create(
      std::span<const detail::PhysicalReadinessBindingDescriptor>{&invalid, 1U});
  ASSERT_FALSE(rejected.has_value());
  EXPECT_EQ(rejected.error().code, ErrorCode::kInvalidArgument);

  auto source = bind(source_descriptor);
  EXPECT_EQ(source.control.execution_lane(), 3U);
  EXPECT_EQ(source.control.wake_mode(), WakeMode::kBusyPoll);

  callbacks.asserted.store(false, std::memory_order_release);
  ASSERT_TRUE(source.binding->poll(at(50), nullptr).has_value());
  callbacks.asserted.store(true, std::memory_order_release);
  ASSERT_TRUE(source.binding->poll(at(51), nullptr).has_value());
  ASSERT_TRUE(source.binding->poll(at(52), nullptr).has_value());

  detail::RuntimeEvent event;
  auto drained = source.binding->drain(std::span<detail::RuntimeEvent>{&event, 1U}, nullptr);
  ASSERT_TRUE(drained.has_value());
  ASSERT_EQ(*drained, 1U);
  EXPECT_EQ(event.reference_time, at(51));
  ASSERT_TRUE(source.control.retire(event.source_sequence).has_value());

  // Continuous true does not rearm even after retirement.
  ASSERT_TRUE(source.binding->poll(at(53), nullptr).has_value());
  drained = source.binding->drain(std::span<detail::RuntimeEvent>{&event, 1U}, nullptr);
  ASSERT_TRUE(drained.has_value());
  EXPECT_EQ(*drained, 0U);

  callbacks.asserted.store(false, std::memory_order_release);
  ASSERT_TRUE(source.binding->poll(at(54), nullptr).has_value());
  callbacks.asserted.store(true, std::memory_order_release);
  ASSERT_TRUE(source.binding->poll(at(55), nullptr).has_value());
  drained = source.binding->drain(std::span<detail::RuntimeEvent>{&event, 1U}, nullptr);
  ASSERT_TRUE(drained.has_value());
  ASSERT_EQ(*drained, 1U);
  // Key assertion: exactly 6 total polls consumed; false->true transition fires once per cycle.
  EXPECT_EQ(event.source_sequence, 2U);
  EXPECT_EQ(callbacks.polls.load(std::memory_order_relaxed), 6U);
}

// REQ: RUNTIME-007
// REQ: RUNTIME-102
TEST(PhysicalReadinessBinding, WarmedNotificationAndConditionPathsDoNotAllocate) {
  auto notification = bind(descriptor(8U, detail::RuntimeEventKind::kNotification, 1U));
  CallbackState callbacks;
  auto spin = bind(descriptor(9U, detail::RuntimeEventKind::kCondition, 1U, &callbacks));

  detail::RuntimeEvent notification_event;
  detail::RuntimeEvent spin_event;

  // Key setup: hot paths warmed through one full post->drain->retire cycle before measuring;
  // ScopedAllocationCounter then verifies zero heap activity on the measured second cycle.
  // Warm the exact accepted-through-retirement paths before measuring them.
  ASSERT_TRUE(notification.control.post_notification(at(70)).has_value());
  auto drained = notification.binding->drain(
      std::span<detail::RuntimeEvent>{&notification_event, 1U}, nullptr);
  ASSERT_TRUE(drained.has_value());
  ASSERT_EQ(*drained, 1U);
  ASSERT_TRUE(notification.control.retire(notification_event.source_sequence).has_value());
  callbacks.asserted.store(false, std::memory_order_release);
  ASSERT_TRUE(spin.binding->poll(at(71), nullptr).has_value());
  callbacks.asserted.store(true, std::memory_order_release);
  ASSERT_TRUE(spin.binding->poll(at(72), nullptr).has_value());
  drained = spin.binding->drain(std::span<detail::RuntimeEvent>{&spin_event, 1U}, nullptr);
  ASSERT_TRUE(drained.has_value());
  ASSERT_EQ(*drained, 1U);
  ASSERT_TRUE(spin.control.retire(spin_event.source_sequence).has_value());
  callbacks.asserted.store(false, std::memory_order_release);
  ASSERT_TRUE(spin.binding->poll(at(73), nullptr).has_value());

  bool operations_succeeded = false;
  std::size_t notification_count = 0U;
  std::size_t spin_count = 0U;
  std::size_t allocation_count = 0U;
  {
    const test::ScopedAllocationCounter allocations;
    const auto posted = notification.control.post_notification(at(74));
    const auto notification_drained = notification.binding->drain(
        std::span<detail::RuntimeEvent>{&notification_event, 1U}, nullptr);
    const auto notification_retired =
        notification.control.retire(notification_event.source_sequence);

    callbacks.asserted.store(true, std::memory_order_release);
    const auto spin_polled = spin.binding->poll(at(75), nullptr);
    const auto spin_drained =
        spin.binding->drain(std::span<detail::RuntimeEvent>{&spin_event, 1U}, nullptr);
    const auto spin_retired = spin.control.retire(spin_event.source_sequence);

    notification_count = notification_drained ? *notification_drained : 0U;
    spin_count = spin_drained ? *spin_drained : 0U;
    operations_succeeded = posted.has_value() && notification_drained.has_value() &&
                           notification_retired.has_value() && spin_polled.has_value() &&
                           spin_drained.has_value() && spin_retired.has_value();
    allocation_count = allocations.count();
  }
  EXPECT_TRUE(operations_succeeded);
  EXPECT_EQ(notification_count, 1U);
  EXPECT_EQ(spin_count, 1U);
  // Key assertion: zero allocations across both notification and Condition accept-retire paths.
  EXPECT_EQ(allocation_count, 0U);
}

// REQ: RUNTIME-007
// REQ: RUNTIME-102
TEST(PhysicalReadinessBinding, RunSessionPollsOnSelectedLaneRetiresAndStopsCooperatively) {
  // Key setup: PollingPhysicalFactory injects busy-poll on the plan's execution lane;
  // alternate=true fires compute on every other poll, up to max_assertions=3 times.
  test::RuntimeProbeState::reset();
  CallbackState callbacks;
  callbacks.alternate = true;
  callbacks.max_assertions = 3U;
  const ExecutionPlan baseline = test::make_runtime_test_plan();
  ASSERT_FALSE(baseline.execution_partitions().empty());
  auto factory = std::make_shared<PollingPhysicalFactory>(
      callbacks, baseline.execution_partitions().front().execution_lane);
  const ExecutionPlan plan =
      detail::RuntimeTestPlanAccess::with_port_binding_factory(baseline, factory);

  RunSession session = run_async(plan);
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds{5};
  std::vector<std::int32_t> events;
  std::vector<std::thread::id> event_threads;
  do {
    events = test::RuntimeProbeState::snapshot();
    event_threads = test::RuntimeProbeState::snapshot_threads();
    if (std::count(events.begin(), events.end(), 12) >= 3) {
      break;
    }
    std::this_thread::yield();
  } while (std::chrono::steady_clock::now() < deadline && session.is_running());

  session.request_stop();
  session.wait();
  ASSERT_GE(std::count(events.begin(), events.end(), 12), 3);
  ASSERT_EQ(events.size(), event_threads.size());
  const auto compute = std::find(events.begin(), events.end(), 12);
  ASSERT_NE(compute, events.end());
  const std::size_t compute_index =
      static_cast<std::size_t>(std::distance(events.begin(), compute));
  // Key assertion: poll_thread_hash matches the compute event's thread (busy poll on same lane).
  EXPECT_EQ(callbacks.poll_thread_hash.load(std::memory_order_acquire),
            std::hash<std::thread::id>{}(event_threads[compute_index]));
  EXPECT_EQ(session.termination(), RunTermination::kStopped);
  EXPECT_EQ(factory->outstanding(), 0U);
}

// REQ: RUNTIME-007
// REQ: RUNTIME-102
TEST(PhysicalReadinessBinding, RunSessionRejectsUnacceptedPollingLaneBeforeActivation) {
  // Key setup: factory substitutes lane 99 for the frozen request lane. Materialization must
  // reject that mismatch before the source can poll or enter user compute.
  test::RuntimeProbeState::reset();
  CallbackState callbacks;
  callbacks.asserted.store(true, std::memory_order_release);
  auto factory = std::make_shared<PollingPhysicalFactory>(callbacks, 99U);
  const ExecutionPlan plan = detail::RuntimeTestPlanAccess::with_port_binding_factory(
      test::make_runtime_test_plan(), factory);

  RunSession session = run_async(plan);
  session.wait();
  // Key assertion: session fails before compute with RUNTIME_READINESS_BINDING_UNAVAILABLE.
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  ASSERT_FALSE(session.diagnostics().empty());
  EXPECT_EQ(session.diagnostics().front().token, "RUNTIME_READINESS_BINDING_UNAVAILABLE");
  const auto owner =
      std::ranges::find(plan.graph().vertices(), VertexKind::kOperator, &VertexRecord::kind);
  ASSERT_NE(owner, plan.graph().vertices().end());
  EXPECT_EQ(session.diagnostics().front().source.graph_generation, plan.graph().generation());
  EXPECT_EQ(session.diagnostics().front().source.vertex, owner->id);
  EXPECT_FALSE(test::RuntimeProbeState::compute_entered.load(std::memory_order_acquire));
  EXPECT_EQ(callbacks.polls.load(std::memory_order_acquire), 0U);
  EXPECT_EQ(factory->outstanding(), 0U);
}

// REQ: RUNTIME-007
// REQ: RUNTIME-102
// REQ: RUNTIME-035
TEST(PhysicalReadinessBinding, PollClockFailurePreservesRegisteredClockDiagnostic) {
  test::RuntimeProbeState::reset();
  CallbackState callbacks;
  const ExecutionPlan baseline = test::make_runtime_test_plan();
  ASSERT_FALSE(baseline.execution_partitions().empty());
  // Key setup: inject a polling readiness binding whose clock lookup fails with the registered
  // clock-specific diagnostic before the operator can enter compute.
  auto factory = std::make_shared<PollingPhysicalFactory>(
      callbacks,
      baseline.execution_partitions().front().execution_lane,
      &poll_clock_binding_failure);
  const ExecutionPlan plan =
      detail::RuntimeTestPlanAccess::with_port_binding_factory(baseline, factory);

  RunSession session = run_async(plan);
  session.wait();

  // Key assertion: Runtime publishes the precise clock-binding diagnostic, performs no compute,
  // and releases the failed physical binding.
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  ASSERT_FALSE(session.diagnostics().empty());
  EXPECT_EQ(session.diagnostics().front().token, "RUNTIME_CLOCK_BINDING_UNAVAILABLE");
  EXPECT_FALSE(test::RuntimeProbeState::compute_entered.load(std::memory_order_acquire));
  EXPECT_EQ(factory->outstanding(), 0U);
}

// REQ: RUNTIME-035
// REQ: RUNTIME-054
// REQ: RUNTIME-060
TEST(PhysicalReadinessBinding, FreeFormBindingFailurePublishesRegisteredBoundedIdentity) {
  test::RuntimeProbeState::reset();
  const ExecutionPlan baseline = test::make_runtime_test_plan();
  auto factory = std::make_shared<RejectingPhysicalFactory>();
  auto summary_sink = std::make_shared<RecordingTerminalSummarySink>();
  const ExecutionPlan with_factory =
      detail::RuntimeTestPlanAccess::with_port_binding_factory(baseline, factory);
  const ExecutionPlan plan =
      detail::RuntimeTestPlanAccess::with_terminal_summary_sink(with_factory, summary_sink);

  RunSession session = run_async(plan);
  session.wait();

  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  ASSERT_EQ(session.diagnostics().size(), 1U);
  const DiagnosticId expected_id = detail::diagnostic_id("RUNTIME_READINESS_BINDING_UNAVAILABLE");
  ASSERT_TRUE(expected_id);
  EXPECT_EQ(session.diagnostics().front().id, expected_id);
  EXPECT_EQ(session.diagnostics().front().token, "RUNTIME_READINESS_BINDING_UNAVAILABLE");
  ASSERT_TRUE(session.diagnostics().front().detail.has_value());
  EXPECT_EQ(session.diagnostics().front().detail->operation, DiagnosticOperation::kRuntime);
  EXPECT_EQ(session.diagnostics().front().detail->error.code, ErrorCode::kIncompatible);
  EXPECT_EQ(session.diagnostics().front().detail->error.message,
            "driver-specific readiness failure");
  EXPECT_FALSE(test::RuntimeProbeState::compute_entered.load(std::memory_order_acquire));
  const auto owner =
      std::ranges::find(plan.graph().vertices(), VertexKind::kOperator, &VertexRecord::kind);
  ASSERT_NE(owner, plan.graph().vertices().end());
  EXPECT_EQ(session.diagnostics().front().source.vertex, owner->id);

  const auto summaries = summary_sink->snapshot();
  ASSERT_EQ(summaries.size(), 1U);
  EXPECT_EQ(summaries.front().first_diagnostic, expected_id);
  EXPECT_EQ(summaries.front().first_token, "RUNTIME_READINESS_BINDING_UNAVAILABLE");
}

// REQ: RUNTIME-035
// REQ: RUNTIME-054
TEST(PhysicalReadinessBinding, BindingFailurePreservesUnsupportedAndRegisteredCauses) {
  for (const auto& error :
       {Error{ErrorCode::kNotSupported, "native readiness adapter unavailable"},
        Error{ErrorCode::kProtocolError,
              "RUNTIME_CLOCK_BINDING_UNAVAILABLE: readiness clock unavailable"}}) {
    SCOPED_TRACE(error.message);
    test::RuntimeProbeState::reset();
    const ExecutionPlan baseline = test::make_runtime_test_plan();
    const ExecutionPlan plan = detail::RuntimeTestPlanAccess::with_port_binding_factory(
        baseline, std::make_shared<RejectingPhysicalFactory>(error));

    RunSession session = run_async(plan);
    session.wait();

    EXPECT_EQ(session.termination(), RunTermination::kFailed);
    ASSERT_EQ(session.diagnostics().size(), 1U);
    const auto& diagnostic = session.diagnostics().front();
    EXPECT_EQ(diagnostic.token,
              error.code == ErrorCode::kNotSupported ? "RUNTIME_READINESS_BINDING_UNAVAILABLE"
                                                     : "RUNTIME_CLOCK_BINDING_UNAVAILABLE");
    ASSERT_TRUE(diagnostic.detail.has_value());
    EXPECT_EQ(diagnostic.detail->operation, DiagnosticOperation::kRuntime);
    EXPECT_EQ(diagnostic.detail->error.code, error.code);
    EXPECT_EQ(diagnostic.detail->error.message, error.message);
    EXPECT_FALSE(test::RuntimeProbeState::compute_entered.load(std::memory_order_acquire));
    const auto owner =
        std::ranges::find(plan.graph().vertices(), VertexKind::kOperator, &VertexRecord::kind);
    ASSERT_NE(owner, plan.graph().vertices().end());
    EXPECT_EQ(diagnostic.source.vertex, owner->id);
    EXPECT_EQ(diagnostic.source.graph_generation, plan.graph().generation());
  }
}

// REQ: RUNTIME-007
// REQ: RUNTIME-102
TEST(PhysicalReadinessBinding, RunSessionReturnsCreditOnCallbackFailureAndCooperativeStop) {
  // Key setup: parametrized over kFail (compute returns error) and kWaitForStop (cooperative).
  for (const auto [mode, expected_termination] :
       {std::pair{test::RuntimeProbeMode::kFail, RunTermination::kFailed},
        std::pair{test::RuntimeProbeMode::kWaitForStop, RunTermination::kStopped}}) {
    test::RuntimeProbeState::reset(mode);
    CallbackState callbacks;
    callbacks.alternate = true;
    callbacks.max_assertions = 1U;
    const ExecutionPlan baseline = test::make_runtime_test_plan();
    ASSERT_FALSE(baseline.execution_partitions().empty());
    auto factory = std::make_shared<PollingPhysicalFactory>(
        callbacks, baseline.execution_partitions().front().execution_lane);
    const ExecutionPlan plan =
        detail::RuntimeTestPlanAccess::with_port_binding_factory(baseline, factory);

    RunSession session = run_async(plan);
    ASSERT_TRUE(test::RuntimeProbeState::wait_until_compute_enters());
    if (mode == test::RuntimeProbeMode::kWaitForStop) {
      session.request_stop();
    }
    session.wait();
    EXPECT_EQ(session.termination(), expected_termination);
    // Key assertion: outstanding credit returns to 0 in both termination modes.
    EXPECT_EQ(factory->outstanding(), 0U);
  }
}

// REQ: RUNTIME-007
// REQ: RUNTIME-102
TEST(PhysicalReadinessBinding, TerminalCancellationReleasesDrainedCreditExactlyOnce) {
  // Key setup: notification drained but not retired; cancel() is then called twice.
  auto source = bind(descriptor(10U, detail::RuntimeEventKind::kNotification, 1U));
  ASSERT_TRUE(source.control.post_notification(at(80)).has_value());
  detail::RuntimeEvent event;
  auto drained = source.binding->drain(std::span<detail::RuntimeEvent>{&event, 1U}, nullptr);
  ASSERT_TRUE(drained.has_value());
  ASSERT_EQ(*drained, 1U);
  ASSERT_EQ(source.control.outstanding(), 1U);

  source.binding->cancel();
  source.binding->cancel();
  // Key assertion: idempotent cancel() drops outstanding to 0; retire() returns kStaleEndpoint.
  EXPECT_EQ(source.control.outstanding(), 0U);
  auto retired_again = source.control.retire(event.source_sequence);
  ASSERT_FALSE(retired_again.has_value());
  EXPECT_EQ(retired_again.error().code, ErrorCode::kStaleEndpoint);
}

// REQ: RUNTIME-115
TEST(PhysicalReadinessBinding, NotificationSealPreservesAcceptedPrefixUntilRetirement) {
  auto source = bind(descriptor(81U, detail::RuntimeEventKind::kNotification, 2U));
  ASSERT_TRUE(source.control.post_notification(at(10)));
  ASSERT_TRUE(source.control.post_notification(at(20)));
  ASSERT_TRUE(source.control.seal_notifications());
  EXPECT_EQ(source.control.generation(), 1U);
  EXPECT_FALSE(source.binding->closed());
  auto pending = source.control.notifications_drained();
  ASSERT_TRUE(pending);
  EXPECT_FALSE(*pending);
  auto late = source.control.post_notification(at(30));
  ASSERT_FALSE(late);
  EXPECT_EQ(late.error().code, ErrorCode::kClosed);
  std::array<detail::RuntimeEvent, 2U> events;
  auto observed = source.binding->drain(events, nullptr);
  ASSERT_TRUE(observed);
  ASSERT_EQ(*observed, 2U);
  EXPECT_EQ(events[0].source_sequence, 1U);
  EXPECT_EQ(events[1].source_sequence, 2U);
  auto observed_again = source.binding->drain(events, nullptr);
  ASSERT_TRUE(observed_again);
  EXPECT_EQ(*observed_again, 0U);
  ASSERT_TRUE(source.control.retire(events[0].source_sequence));
  auto one_remaining = source.control.notifications_drained();
  ASSERT_TRUE(one_remaining);
  EXPECT_FALSE(*one_remaining);
  const auto before_retirement = source.control.wake_epoch();
  ASSERT_TRUE(source.control.retire(events[1].source_sequence));
  EXPECT_GT(source.control.wake_epoch(), before_retirement);
  auto complete = source.control.notifications_drained();
  ASSERT_TRUE(complete);
  EXPECT_TRUE(*complete);
  EXPECT_FALSE(source.control.retire(events[1].source_sequence));
  EXPECT_EQ(source.control.outstanding(), 0U);
}

// REQ: RUNTIME-115
TEST(PhysicalReadinessBinding, NotificationSealIsIdempotentAndUnsealedDrainIsNotReady) {
  auto source = bind(descriptor(82U, detail::RuntimeEventKind::kNotification, 1U));
  auto unsealed = source.control.notifications_drained();
  ASSERT_FALSE(unsealed);
  EXPECT_EQ(unsealed.error().code, ErrorCode::kNotReady);
  // Ordinary admission and retirement remain reusable before the seal.
  for (std::uint64_t sequence = 1U; sequence <= 2U; ++sequence) {
    ASSERT_TRUE(source.control.post_notification(at(10)));
    detail::RuntimeEvent event;
    auto observed = source.binding->drain(std::span{&event, 1U}, nullptr);
    ASSERT_TRUE(observed);
    ASSERT_EQ(*observed, 1U);
    EXPECT_EQ(event.source_sequence, sequence);
    ASSERT_TRUE(source.control.retire(event.source_sequence));
  }
  const auto copy = source.control;
  ASSERT_TRUE(source.control.seal_notifications());
  ASSERT_TRUE(copy.seal_notifications());
  auto complete = copy.notifications_drained();
  ASSERT_TRUE(complete);
  EXPECT_TRUE(*complete);
  auto late = copy.post_notification(at(20));
  ASSERT_FALSE(late);
  EXPECT_EQ(late.error().code, ErrorCode::kClosed);
}

// REQ: RUNTIME-115
TEST(PhysicalReadinessBinding, NotificationSealRejectsClaimsBeforeFinalAcceptance) {
  constexpr std::array checkpoints{
      detail::PhysicalReadinessPublicationCheckpoint::kPublisherEntered,
      detail::PhysicalReadinessPublicationCheckpoint::kPositionClaimed,
      detail::PhysicalReadinessPublicationCheckpoint::kCreditReserved,
      detail::PhysicalReadinessPublicationCheckpoint::kReadyPublished};
  for (const auto checkpoint : checkpoints) {
    SCOPED_TRACE(static_cast<unsigned>(checkpoint));
    PublicationBarrier barrier{checkpoint};
    struct CheckpointState {
      PublicationBarrier* barrier{};
      std::atomic_bool enabled{};
    } checkpoint_state{&barrier};
    auto requested = descriptor(83U, detail::RuntimeEventKind::kNotification, 2U);
    requested.test_publish_state = &checkpoint_state;
    requested.test_publish_checkpoint =
        [](void* opaque, detail::PhysicalReadinessPublicationCheckpoint point) noexcept {
          auto& state = *static_cast<CheckpointState*>(opaque);
          if (state.enabled.load(std::memory_order_acquire))
            state.barrier->checkpoint(point);
        };
    auto source = bind(requested);
    ASSERT_TRUE(source.control.post_notification(at(5)));
    checkpoint_state.enabled.store(true, std::memory_order_release);
    ErrorCode result{ErrorCode::kFailure};
    std::thread producer([&] {
      auto posted = source.control.post_notification(at(10));
      result = posted ? ErrorCode::kSuccess : posted.error().code;
    });
    if (!barrier.wait_until_entered()) {
      barrier.release();
      producer.join();
      FAIL() << "publisher did not reach seal checkpoint";
    }
    // Seal does not wait for the paused claim and cannot discard an accepted witness.
    EXPECT_TRUE(source.control.seal_notifications());
    auto in_flight = source.control.notifications_drained();
    EXPECT_TRUE(in_flight);
    if (in_flight)
      EXPECT_FALSE(*in_flight);
    barrier.release();
    producer.join();
    EXPECT_EQ(result, ErrorCode::kClosed);
    detail::RuntimeEvent event;
    auto observed = source.binding->drain(std::span{&event, 1U}, nullptr);
    ASSERT_TRUE(observed);
    ASSERT_EQ(*observed, 1U);
    EXPECT_EQ(event.source_sequence, 1U);
    EXPECT_EQ(event.reference_time, at(5));
    EXPECT_EQ(source.control.outstanding(), 1U);
    auto canceled_tail = source.binding->drain(std::span{&event, 1U}, nullptr);
    ASSERT_TRUE(canceled_tail);
    EXPECT_EQ(*canceled_tail, 0U);
    auto not_retired = source.control.notifications_drained();
    ASSERT_TRUE(not_retired);
    EXPECT_FALSE(*not_retired);
    ASSERT_TRUE(source.control.retire(1U));
    auto complete = source.control.notifications_drained();
    ASSERT_TRUE(complete);
    EXPECT_TRUE(*complete);
  }
}

// REQ: RUNTIME-115
TEST(PhysicalReadinessBinding, NotificationSealWakesAfterLastPublisherLeaves) {
  PublicationBarrier barrier{detail::PhysicalReadinessPublicationCheckpoint::kReadyPublished};
  struct WakeProbe {
    const detail::PhysicalReadinessControl* control{};
    std::atomic_bool observed_drained{};
  } probe;
  auto requested = descriptor(88U, detail::RuntimeEventKind::kNotification, 1U);
  requested.test_publish_state = &barrier;
  requested.test_publish_checkpoint = &publication_checkpoint;
  requested.wake_state = &probe;
  requested.wake = [](void* opaque) noexcept {
    auto& state = *static_cast<WakeProbe*>(opaque);
    if (state.control != nullptr) {
      auto drained = state.control->notifications_drained();
      if (drained && *drained)
        state.observed_drained.store(true, std::memory_order_release);
    }
  };
  auto source = bind(requested);
  probe.control = &source.control;
  ErrorCode result{ErrorCode::kFailure};
  std::thread producer([&] {
    auto posted = source.control.post_notification(at(10));
    result = posted ? ErrorCode::kSuccess : posted.error().code;
  });
  if (!barrier.wait_until_entered()) {
    barrier.release();
    producer.join();
    probe.control = nullptr;
    FAIL() << "publisher did not reach final admission checkpoint";
  }
  EXPECT_TRUE(source.control.seal_notifications());
  EXPECT_FALSE(probe.observed_drained.load(std::memory_order_acquire));
  barrier.release();
  producer.join();
  EXPECT_EQ(result, ErrorCode::kClosed);
  EXPECT_TRUE(probe.observed_drained.load(std::memory_order_acquire));
  // The factory may wake during destruction, after the control member is gone.
  probe.control = nullptr;
}

// REQ: RUNTIME-115
TEST(PhysicalReadinessBinding, NotificationSealRejectsStaleControlWithoutSealingSuccessor) {
  auto source = bind(descriptor(84U, detail::RuntimeEventKind::kNotification, 1U));
  auto next = source.binding->advance_source_generation();
  ASSERT_TRUE(next);
  ASSERT_EQ(*next, 2U);
  auto stale_seal = source.control.seal_notifications();
  ASSERT_FALSE(stale_seal);
  EXPECT_EQ(stale_seal.error().code, ErrorCode::kStaleEndpoint);
  auto stale_drain = source.control.notifications_drained();
  ASSERT_FALSE(stale_drain);
  EXPECT_EQ(stale_drain.error().code, ErrorCode::kStaleEndpoint);
  auto current = source.factory->control(detail::make_source_id(84U), 1U, 1U, 2U);
  ASSERT_TRUE(current);
  ASSERT_TRUE(current->post_notification(at(20)));
  ASSERT_TRUE(current->seal_notifications());
  detail::RuntimeEvent event;
  auto observed = source.binding->drain(std::span{&event, 1U}, nullptr);
  ASSERT_TRUE(observed);
  ASSERT_EQ(*observed, 1U);
  EXPECT_EQ(event.source_generation, 2U);
  ASSERT_TRUE(current->retire(event.source_sequence));
  auto complete = current->notifications_drained();
  ASSERT_TRUE(complete);
  EXPECT_TRUE(*complete);
}

// REQ: RUNTIME-115
TEST(PhysicalReadinessBinding, NotificationSealPreservesTypedAndTerminalErrors) {
  const detail::PhysicalReadinessControl empty;
  EXPECT_EQ(empty.seal_notifications().error().code, ErrorCode::kInvalidArgument);
  EXPECT_EQ(empty.notifications_drained().error().code, ErrorCode::kInvalidArgument);
  auto wrong_kind = bind(descriptor(85U, detail::RuntimeEventKind::kReadable, 1U));
  EXPECT_EQ(wrong_kind.control.seal_notifications().error().code, ErrorCode::kInvalidArgument);
  EXPECT_EQ(wrong_kind.control.notifications_drained().error().code, ErrorCode::kInvalidArgument);
  auto closed = bind(descriptor(86U, detail::RuntimeEventKind::kNotification, 1U));
  ASSERT_TRUE(closed.control.seal_notifications());
  closed.control.close();
  EXPECT_EQ(closed.control.seal_notifications().error().code, ErrorCode::kClosed);
  EXPECT_EQ(closed.control.notifications_drained().error().code, ErrorCode::kClosed);
  auto failed = bind(descriptor(87U, detail::RuntimeEventKind::kNotification, 1U));
  ASSERT_TRUE(failed.control.seal_notifications());
  ASSERT_TRUE(failed.control.try_fail(ErrorCode::kProtocolError));
  failed.control.close();
  EXPECT_EQ(failed.control.seal_notifications().error().code, ErrorCode::kProtocolError);
  EXPECT_EQ(failed.control.notifications_drained().error().code, ErrorCode::kProtocolError);
}

// REQ: RUNTIME-116
TEST(PhysicalReadinessBinding, NotificationCutPreservesPrefixAndReleaseRestoresAdmission) {
  auto source = bind(descriptor(89U, detail::RuntimeEventKind::kNotification, 2U));
  ASSERT_TRUE(source.control.post_notification(at(10)));
  ASSERT_TRUE(source.control.post_notification(at(20)));
  ASSERT_TRUE(source.control.cut_notifications(101U));
  auto refused_restart = source.binding->advance_source_generation();
  ASSERT_FALSE(refused_restart);
  EXPECT_EQ(refused_restart.error().code, ErrorCode::kNotReady);
  auto late = source.control.post_notification(at(30));
  ASSERT_FALSE(late);
  EXPECT_EQ(late.error().code, ErrorCode::kBackpressured);
  auto pending = source.control.notification_cut_drained(101U);
  ASSERT_TRUE(pending);
  EXPECT_FALSE(*pending);
  std::array<detail::RuntimeEvent, 2U> events;
  auto observed = source.binding->drain(events, nullptr);
  ASSERT_TRUE(observed);
  ASSERT_EQ(*observed, 2U);
  EXPECT_EQ(events[0].source_sequence, 1U);
  EXPECT_EQ(events[1].source_sequence, 2U);
  ASSERT_TRUE(source.control.retire(events[0].source_sequence));
  auto remaining = source.control.notification_cut_drained(101U);
  ASSERT_TRUE(remaining);
  EXPECT_FALSE(*remaining);
  const auto before_retirement = source.control.wake_epoch();
  ASSERT_TRUE(source.control.retire(events[1].source_sequence));
  EXPECT_GT(source.control.wake_epoch(), before_retirement);
  auto complete = source.control.notification_cut_drained(101U);
  ASSERT_TRUE(complete);
  EXPECT_TRUE(*complete);
  ASSERT_TRUE(source.control.release_notification_cut(101U));
  ASSERT_TRUE(source.control.post_notification(at(30)));
  auto resumed = source.binding->drain(events, nullptr);
  ASSERT_TRUE(resumed);
  ASSERT_EQ(*resumed, 1U);
  EXPECT_EQ(events[0].source_sequence, 3U);
  ASSERT_TRUE(source.control.retire(events[0].source_sequence));
}

// REQ: RUNTIME-116
TEST(PhysicalReadinessBinding, NotificationCutRefusesInFlightPublisherWithoutInstalling) {
  constexpr std::array checkpoints{
      detail::PhysicalReadinessPublicationCheckpoint::kPublisherEntered,
      detail::PhysicalReadinessPublicationCheckpoint::kReadyPublished};
  for (const auto checkpoint : checkpoints) {
    PublicationBarrier barrier{checkpoint};
    auto requested = descriptor(90U, detail::RuntimeEventKind::kNotification, 2U);
    requested.test_publish_state = &barrier;
    requested.test_publish_checkpoint = &publication_checkpoint;
    auto source = bind(requested);
    ErrorCode result{ErrorCode::kFailure};
    std::thread producer([&] {
      auto posted = source.control.post_notification(at(10));
      result = posted ? ErrorCode::kSuccess : posted.error().code;
    });
    if (!barrier.wait_until_entered()) {
      barrier.release();
      producer.join();
      FAIL() << "publisher did not reach cut checkpoint";
    }
    auto cut = source.control.cut_notifications(102U);
    EXPECT_FALSE(cut);
    if (!cut)
      EXPECT_EQ(cut.error().code, ErrorCode::kNotReady);
    barrier.release();
    producer.join();
    EXPECT_EQ(result, ErrorCode::kSuccess);
    auto absent = source.control.notification_cut_drained(102U);
    ASSERT_FALSE(absent);
    EXPECT_EQ(absent.error().code, ErrorCode::kNotReady);
    // The refused cut did not mutate admission or consume the next position.
    ASSERT_TRUE(source.control.post_notification(at(20)));
    ASSERT_TRUE(source.control.cut_notifications(102U));
    std::array<detail::RuntimeEvent, 2U> events;
    auto observed = source.binding->drain(events, nullptr);
    ASSERT_TRUE(observed);
    ASSERT_EQ(*observed, 2U);
    EXPECT_EQ(events[0].source_sequence, 1U);
    EXPECT_EQ(events[1].source_sequence, 2U);
    for (const auto& event : events)
      ASSERT_TRUE(source.control.retire(event.source_sequence));
    ASSERT_TRUE(source.control.release_notification_cut(102U));
  }
}

// REQ: RUNTIME-116
TEST(PhysicalReadinessBinding, NotificationCutRequiresExactIdentityForReleaseAndDrain) {
  auto source = bind(descriptor(91U, detail::RuntimeEventKind::kNotification, 1U));
  auto absent = source.control.release_notification_cut(103U);
  ASSERT_FALSE(absent);
  EXPECT_EQ(absent.error().code, ErrorCode::kNotReady);
  ASSERT_TRUE(source.control.cut_notifications(103U));
  ASSERT_TRUE(source.control.cut_notifications(103U));
  auto conflict = source.control.cut_notifications(104U);
  ASSERT_FALSE(conflict);
  EXPECT_EQ(conflict.error().code, ErrorCode::kInvalidArgument);
  auto wrong_release = source.control.release_notification_cut(104U);
  ASSERT_FALSE(wrong_release);
  EXPECT_EQ(wrong_release.error().code, ErrorCode::kInvalidArgument);
  auto wrong_drain = source.control.notification_cut_drained(104U);
  ASSERT_FALSE(wrong_drain);
  EXPECT_EQ(wrong_drain.error().code, ErrorCode::kInvalidArgument);
  ASSERT_TRUE(source.control.release_notification_cut(103U));
  ASSERT_TRUE(source.control.cut_notifications(104U));
  auto previous_release = source.control.release_notification_cut(103U);
  ASSERT_FALSE(previous_release);
  EXPECT_EQ(previous_release.error().code, ErrorCode::kInvalidArgument);
  auto still_cut = source.control.post_notification(at(10));
  ASSERT_FALSE(still_cut);
  EXPECT_EQ(still_cut.error().code, ErrorCode::kBackpressured);
  ASSERT_TRUE(source.control.release_notification_cut(104U));
  ASSERT_TRUE(source.control.post_notification(at(10)));
}

// REQ: RUNTIME-116
TEST(PhysicalReadinessBinding, NotificationCutCannotReleaseSuccessorGeneration) {
  auto source = bind(descriptor(92U, detail::RuntimeEventKind::kNotification, 1U));
  ASSERT_TRUE(source.control.cut_notifications(105U));
  auto advanced = source.binding->advance_source_generation();
  ASSERT_TRUE(advanced);
  ASSERT_EQ(*advanced, 2U);
  auto current = source.factory->control(detail::make_source_id(92U), 1U, 1U, 2U);
  ASSERT_TRUE(current);
  auto absent = current->notification_cut_drained(105U);
  ASSERT_FALSE(absent);
  EXPECT_EQ(absent.error().code, ErrorCode::kNotReady);
  ASSERT_TRUE(current->cut_notifications(106U));
  auto stale_release = source.control.release_notification_cut(105U);
  ASSERT_FALSE(stale_release);
  EXPECT_EQ(stale_release.error().code, ErrorCode::kStaleEndpoint);
  auto stale_cut = source.control.cut_notifications(107U);
  ASSERT_FALSE(stale_cut);
  EXPECT_EQ(stale_cut.error().code, ErrorCode::kStaleEndpoint);
  auto stale_drain = source.control.notification_cut_drained(105U);
  ASSERT_FALSE(stale_drain);
  EXPECT_EQ(stale_drain.error().code, ErrorCode::kStaleEndpoint);
  auto blocked = current->post_notification(at(10));
  ASSERT_FALSE(blocked);
  EXPECT_EQ(blocked.error().code, ErrorCode::kBackpressured);
  ASSERT_TRUE(current->release_notification_cut(106U));
  ASSERT_TRUE(current->post_notification(at(10)));
}

// REQ: RUNTIME-116
TEST(PhysicalReadinessBinding, NotificationCutRetryCannotAcceptSuccessorCutIdentity) {
  PublicationBarrier barrier{
      detail::PhysicalReadinessPublicationCheckpoint::kNotificationCutValidated};
  auto requested = descriptor(97U, detail::RuntimeEventKind::kNotification, 1U);
  requested.test_publish_state = &barrier;
  requested.test_publish_checkpoint = &publication_checkpoint;
  auto source = bind(requested);
  ASSERT_TRUE(source.control.cut_notifications(201U));
  ErrorCode old_result{ErrorCode::kFailure};
  std::thread retry([&] {
    auto cut = source.control.cut_notifications(202U);
    old_result = cut ? ErrorCode::kSuccess : cut.error().code;
  });
  if (!barrier.wait_until_entered()) {
    barrier.release();
    retry.join();
    FAIL() << "cut retry did not reach its validated-generation checkpoint";
  }
  auto advanced = source.binding->advance_source_generation();
  if (!advanced) {
    barrier.release();
    retry.join();
    FAIL() << "empty cut could not advance generation";
  }
  auto current = source.factory->control(detail::make_source_id(97U), 1U, 1U, *advanced);
  if (!current) {
    barrier.release();
    retry.join();
    FAIL() << "successor control was unavailable";
  }
  EXPECT_EQ(*advanced, 2U);
  // Reusing this ID across generations is valid, but cannot satisfy the old control's retry.
  EXPECT_TRUE(current->cut_notifications(202U));
  barrier.release();
  retry.join();
  EXPECT_EQ(old_result, ErrorCode::kStaleEndpoint);
  auto blocked = current->post_notification(at(10));
  ASSERT_FALSE(blocked);
  EXPECT_EQ(blocked.error().code, ErrorCode::kBackpressured);
  ASSERT_TRUE(current->release_notification_cut(202U));
  ASSERT_TRUE(current->post_notification(at(10)));
}

// REQ: RUNTIME-116
TEST(PhysicalReadinessBinding, NotificationCutReleaseNeverReopensPermanentSeal) {
  auto source = bind(descriptor(93U, detail::RuntimeEventKind::kNotification, 1U));
  ASSERT_TRUE(source.control.cut_notifications(108U));
  ASSERT_TRUE(source.control.seal_notifications());
  ASSERT_TRUE(source.control.release_notification_cut(108U));
  auto late = source.control.post_notification(at(10));
  ASSERT_FALSE(late);
  EXPECT_EQ(late.error().code, ErrorCode::kClosed);
  auto new_cut = source.control.cut_notifications(109U);
  ASSERT_FALSE(new_cut);
  EXPECT_EQ(new_cut.error().code, ErrorCode::kClosed);
  auto drained = source.control.notifications_drained();
  ASSERT_TRUE(drained);
  EXPECT_TRUE(*drained);
}

// REQ: RUNTIME-116
TEST(PhysicalReadinessBinding, NotificationCutPreservesInvalidAndTerminalErrors) {
  detail::PhysicalReadinessControl empty;
  EXPECT_EQ(empty.cut_notifications(1U).error().code, ErrorCode::kInvalidArgument);
  auto wrong_kind = bind(descriptor(94U, detail::RuntimeEventKind::kReadable, 1U));
  EXPECT_EQ(wrong_kind.control.cut_notifications(1U).error().code, ErrorCode::kInvalidArgument);
  auto source = bind(descriptor(95U, detail::RuntimeEventKind::kNotification, 1U));
  EXPECT_EQ(source.control.cut_notifications(0U).error().code, ErrorCode::kInvalidArgument);
  EXPECT_EQ(source.control.release_notification_cut(0U).error().code, ErrorCode::kInvalidArgument);
  EXPECT_EQ(source.control.notification_cut_drained(0U).error().code, ErrorCode::kInvalidArgument);
  ASSERT_TRUE(source.control.cut_notifications(110U));
  ASSERT_TRUE(source.control.try_fail(ErrorCode::kTimeout));
  source.control.close();
  EXPECT_EQ(source.control.post_notification(at(10)).error().code, ErrorCode::kTimeout);
  EXPECT_EQ(source.control.release_notification_cut(110U).error().code, ErrorCode::kTimeout);
  EXPECT_EQ(source.control.notification_cut_drained(110U).error().code, ErrorCode::kTimeout);
  EXPECT_EQ(source.control.cut_notifications(110U).error().code, ErrorCode::kTimeout);
  auto closed = bind(descriptor(96U, detail::RuntimeEventKind::kNotification, 1U));
  ASSERT_TRUE(closed.control.cut_notifications(111U));
  closed.control.close();
  EXPECT_EQ(closed.control.post_notification(at(10)).error().code, ErrorCode::kClosed);
  EXPECT_EQ(closed.control.release_notification_cut(111U).error().code, ErrorCode::kClosed);
}

// REQ: RUNTIME-007
// REQ: RUNTIME-102
TEST(PhysicalReadinessBinding, TerminalTransitionOwnsPublicationCreditExactlyOnce) {
  // Key setup: three race cases where a terminal action races an in-flight publisher
  // paused at a different PhysicalReadinessPublicationCheckpoint each time.
  enum class TerminalAction : std::uint8_t {
    kClose,
    kFail,
    kInvalidate,
  };
  struct RaceCase {
    detail::PhysicalReadinessPublicationCheckpoint checkpoint;
    TerminalAction action;
    ErrorCode expected_error;
  };
  constexpr std::array cases{
      RaceCase{detail::PhysicalReadinessPublicationCheckpoint::kPositionClaimed,
               TerminalAction::kClose,
               ErrorCode::kClosed},
      RaceCase{detail::PhysicalReadinessPublicationCheckpoint::kCreditReserved,
               TerminalAction::kFail,
               ErrorCode::kProtocolError},
      RaceCase{detail::PhysicalReadinessPublicationCheckpoint::kReadyPublished,
               TerminalAction::kInvalidate,
               ErrorCode::kStaleEndpoint},
  };

  for (const RaceCase& race : cases) {
    SCOPED_TRACE(static_cast<unsigned>(race.checkpoint));
    PublicationBarrier barrier{race.checkpoint};
    auto requested = descriptor(12U, detail::RuntimeEventKind::kNotification, 1U);
    requested.test_publish_state = &barrier;
    requested.test_publish_checkpoint = &publication_checkpoint;
    auto source = bind(requested);
    ErrorCode producer_error{ErrorCode::kSuccess};
    std::thread producer([&] {
      auto published = source.control.post_notification(at(100));
      producer_error = published ? ErrorCode::kSuccess : published.error().code;
    });
    const bool entered = barrier.wait_until_entered();
    if (!entered) {
      barrier.release();
      producer.join();
      FAIL() << "publisher did not reach the requested checkpoint";
    }

    switch (race.action) {
      case TerminalAction::kClose:
        source.control.close();
        break;
      case TerminalAction::kFail:
        source.control.fail(ErrorCode::kProtocolError);
        break;
      case TerminalAction::kInvalidate:
        source.control.invalidate_stale();
        break;
    }
    barrier.release();
    producer.join();

    // Key assertion: producer gets the action-specific error code; credit is 0 afterwards.
    EXPECT_EQ(producer_error, race.expected_error);
    EXPECT_EQ(source.control.outstanding(), 0U);
    EXPECT_TRUE(source.binding->closed());
  }
}

// REQ: RUNTIME-007
// REQ: RUNTIME-102
TEST(PhysicalReadinessBinding, GenerationAdvanceRejectsAnInFlightPublisherWithoutLeakingState) {
  // Key setup: producer paused at kPublisherEntered; advance_source_generation() attempted
  // concurrently while the producer holds an in-flight position.
  PublicationBarrier barrier{detail::PhysicalReadinessPublicationCheckpoint::kPublisherEntered};
  auto requested = descriptor(13U, detail::RuntimeEventKind::kNotification, 1U);
  requested.test_publish_state = &barrier;
  requested.test_publish_checkpoint = &publication_checkpoint;
  auto source = bind(requested);
  ErrorCode producer_error{ErrorCode::kFailure};
  std::thread producer([&] {
    auto published = source.control.post_notification(at(110));
    producer_error = published ? ErrorCode::kSuccess : published.error().code;
  });
  const bool entered = barrier.wait_until_entered();
  if (!entered) {
    barrier.release();
    producer.join();
    FAIL() << "publisher did not reach the requested checkpoint";
  }

  auto blocked = source.binding->advance_source_generation();
  ASSERT_FALSE(blocked.has_value());
  EXPECT_EQ(blocked.error().code, ErrorCode::kNotReady);
  barrier.release();
  producer.join();
  ASSERT_EQ(producer_error, ErrorCode::kSuccess);

  detail::RuntimeEvent event;
  auto drained = source.binding->drain(std::span<detail::RuntimeEvent>{&event, 1U}, nullptr);
  ASSERT_TRUE(drained.has_value());
  ASSERT_EQ(*drained, 1U);
  ASSERT_TRUE(source.control.retire(event.source_sequence).has_value());
  EXPECT_EQ(source.control.outstanding(), 0U);

  // Key assertion: advance succeeds after quiescence and returns generation 2; no leaked credit.
  auto advanced = source.binding->advance_source_generation();
  ASSERT_TRUE(advanced.has_value());
  EXPECT_EQ(*advanced, 2U);
}

// REQ: RUNTIME-007
// REQ: RUNTIME-102
TEST(PhysicalReadinessBinding, RestartRequiresQuiescenceAndAdvancesExactSourceGeneration) {
  // Key setup: advance_source_generation() blocked by a drained-but-unretired event;
  // advances only after retire(), at which point old control handle is kStaleEndpoint.
  auto source = bind(descriptor(11U, detail::RuntimeEventKind::kNotification, 1U));
  ASSERT_TRUE(source.control.post_notification(at(90)).has_value());
  detail::RuntimeEvent event;
  auto drained = source.binding->drain(std::span<detail::RuntimeEvent>{&event, 1U}, nullptr);
  ASSERT_TRUE(drained.has_value());
  ASSERT_EQ(*drained, 1U);
  ASSERT_EQ(event.source_generation, 1U);

  auto blocked = source.binding->advance_source_generation();
  ASSERT_FALSE(blocked.has_value());
  EXPECT_EQ(blocked.error().code, ErrorCode::kNotReady);
  ASSERT_TRUE(source.control.retire(event.source_sequence).has_value());

  auto advanced = source.binding->advance_source_generation();
  ASSERT_TRUE(advanced.has_value());
  ASSERT_EQ(*advanced, 2U);
  auto old_post = source.control.post_notification(at(91));
  ASSERT_FALSE(old_post.has_value());
  EXPECT_EQ(old_post.error().code, ErrorCode::kStaleEndpoint);
  auto old_lookup = source.factory->control(detail::make_source_id(11U), 1U, 1U, 1U);
  ASSERT_FALSE(old_lookup.has_value());
  EXPECT_EQ(old_lookup.error().code, ErrorCode::kStaleEndpoint);

  auto current = source.factory->control(detail::make_source_id(11U), 1U, 1U, 2U);
  ASSERT_TRUE(current.has_value());
  ASSERT_TRUE(current->post_notification(at(92)).has_value());
  drained = source.binding->drain(std::span<detail::RuntimeEvent>{&event, 1U}, nullptr);
  ASSERT_TRUE(drained.has_value());
  ASSERT_EQ(*drained, 1U);
  // Key assertion: new generation drain sees source_generation=2 with sequence restarting at 1.
  EXPECT_EQ(event.source_generation, 2U);
  EXPECT_EQ(event.source_sequence, 1U);
  ASSERT_TRUE(current->retire(event.source_sequence).has_value());
  EXPECT_EQ(current->outstanding(), 0U);
}

// REQ: RUNTIME-007
// REQ: RUNTIME-102
TEST(PhysicalReadinessBinding, DistinguishesFatalFailureStaleGenerationAndNormalClose) {
  // Key setup: three bindings closed via fail(), invalidate_stale(), and close() respectively;
  // each produces a distinct error code on the next publish or drain attempt.
  auto failed = bind(descriptor(5U, detail::RuntimeEventKind::kNotification, 1U));
  failed.control.fail(ErrorCode::kProtocolError);
  detail::RuntimeEvent event;
  auto drained = failed.binding->drain(std::span<detail::RuntimeEvent>{&event, 1U}, nullptr);
  ASSERT_FALSE(drained.has_value());
  EXPECT_EQ(drained.error().code, ErrorCode::kProtocolError);
  EXPECT_TRUE(failed.binding->closed());

  auto stale = bind(descriptor(6U, detail::RuntimeEventKind::kNotification, 1U));
  stale.control.invalidate_stale();
  auto post = stale.control.post_notification(at(60));
  ASSERT_FALSE(post.has_value());
  EXPECT_EQ(post.error().code, ErrorCode::kStaleEndpoint);

  auto closed = bind(descriptor(7U, detail::RuntimeEventKind::kNotification, 1U));
  const std::uint64_t epoch = closed.control.wake_epoch();
  closed.control.close();
  post = closed.control.post_notification(at(61));
  ASSERT_FALSE(post.has_value());
  // Key assertion: close() returns kClosed (not kStaleEndpoint/kProtocolError) and bumps epoch.
  EXPECT_EQ(post.error().code, ErrorCode::kClosed);
  EXPECT_GT(closed.control.wake_epoch(), epoch);
}

// REQ: RUNTIME-007
// REQ: RUNTIME-102
TEST(PhysicalReadinessBinding, FirstFatalCauseSurvivesLaterFailureAndClose) {
  auto source = bind(descriptor(73U, detail::RuntimeEventKind::kNotification, 2U));
  ASSERT_TRUE(source.binding);
  ASSERT_TRUE(source.control.post_notification(at(1)));
  source.control.fail(ErrorCode::kTimeout);
  source.control.fail(ErrorCode::kProtocolError);
  source.control.close();
  auto status = source.binding->terminal_status();
  ASSERT_FALSE(status);
  EXPECT_EQ(status.error().code, ErrorCode::kTimeout);
  EXPECT_EQ(source.control.outstanding(), 0U);
  EXPECT_FALSE(source.control.post_notification(at(2)));
}

// REQ: RUNTIME-007
// REQ: RUNTIME-102
TEST(PhysicalReadinessBinding, FailureValidatedBeforeRestartCannotPoisonSuccessorGeneration) {
  PublicationBarrier barrier{detail::PhysicalReadinessPublicationCheckpoint::kFailureValidated};
  auto requested = descriptor(74U, detail::RuntimeEventKind::kNotification, 1U);
  requested.test_publish_state = &barrier;
  requested.test_publish_checkpoint = &publication_checkpoint;
  auto source = bind(requested);
  std::thread failure([&] { source.control.fail(ErrorCode::kProtocolError); });
  const bool entered = barrier.wait_until_entered();
  if (!entered) {
    barrier.release();
    failure.join();
    FAIL() << "failure did not reach the validation checkpoint";
  }
  const auto next_generation = source.binding->advance_source_generation();
  barrier.release();
  failure.join();
  ASSERT_TRUE(next_generation);
  ASSERT_EQ(*next_generation, 2U);
  auto current = source.factory->control(detail::make_source_id(74U), 1U, 1U, 2U);
  ASSERT_TRUE(current);
  EXPECT_TRUE(source.binding->terminal_status());
  ASSERT_TRUE(current->post_notification(at(3)));
  std::array<detail::RuntimeEvent, 1> events;
  ASSERT_EQ(source.binding->drain(events, nullptr).value(), 1U);
  EXPECT_EQ(events.front().source_generation, 2U);
  ASSERT_TRUE(current->retire(events.front().source_sequence));
}

// REQ: RUNTIME-102
// REQ: OPERATOR-081
TEST(PhysicalReadinessBinding, FatalAdmissionArbitratesAcrossControlCopiesAndClosure) {
  for (const bool close_race : {false, true}) {
    auto source = bind(descriptor(75U, detail::RuntimeEventKind::kNotification, 1U));
    const auto other = source.control;
    std::barrier start{3};
    std::array<ErrorCode, 2> outcomes{ErrorCode::kNotReady, ErrorCode::kNotReady};
    std::thread first([&] {
      start.arrive_and_wait();
      const auto result = source.control.try_fail(ErrorCode::kTimeout);
      outcomes[0] = result ? ErrorCode::kSuccess : result.error().code;
    });
    std::thread second([&] {
      start.arrive_and_wait();
      if (close_race) {
        other.close();
      } else {
        const auto result = other.try_fail(ErrorCode::kProtocolError);
        outcomes[1] = result ? ErrorCode::kSuccess : result.error().code;
      }
    });
    start.arrive_and_wait();
    first.join();
    second.join();
    if (close_race) {
      EXPECT_TRUE(outcomes[0] == ErrorCode::kSuccess || outcomes[0] == ErrorCode::kClosed);
    } else {
      EXPECT_EQ(std::count(outcomes.begin(), outcomes.end(), ErrorCode::kSuccess), 1);
      EXPECT_EQ(std::count(outcomes.begin(), outcomes.end(), ErrorCode::kClosed), 1);
    }
    const auto status = source.binding->terminal_status();
    if (outcomes[0] == ErrorCode::kSuccess || (!close_race && outcomes[1] == ErrorCode::kSuccess)) {
      ASSERT_FALSE(status);
      EXPECT_EQ(
          status.error().code,
          outcomes[0] == ErrorCode::kSuccess ? ErrorCode::kTimeout : ErrorCode::kProtocolError);
    } else {
      EXPECT_TRUE(status);
    }
    const auto late = other.try_fail(ErrorCode::kFailure);
    ASSERT_FALSE(late);
    EXPECT_EQ(late.error().code, ErrorCode::kClosed);
  }
}

// REQ: RUNTIME-102
// REQ: OPERATOR-081
TEST(PhysicalReadinessBinding, FatalAdmissionRechecksGenerationAfterItsValidationCheckpoint) {
  PublicationBarrier barrier{detail::PhysicalReadinessPublicationCheckpoint::kFailureValidated};
  auto requested = descriptor(76U, detail::RuntimeEventKind::kNotification, 1U);
  requested.test_publish_state = &barrier;
  requested.test_publish_checkpoint = &publication_checkpoint;
  auto source = bind(requested);
  ErrorCode result{ErrorCode::kSuccess};
  std::thread failure([&] {
    const auto accepted = source.control.try_fail(ErrorCode::kProtocolError);
    result = accepted ? ErrorCode::kSuccess : accepted.error().code;
  });
  const bool entered = barrier.wait_until_entered();
  if (!entered) {
    barrier.release();
    failure.join();
    FAIL() << "failure admission did not enter checkpoint";
  }
  const auto generation = source.binding->advance_source_generation();
  barrier.release();
  failure.join();
  ASSERT_TRUE(generation);
  EXPECT_EQ(result, ErrorCode::kStaleEndpoint);
  EXPECT_TRUE(source.binding->terminal_status());
}

// REQ: RUNTIME-102
// REQ: OPERATOR-081
TEST(PhysicalReadinessBinding, EnteredFatalAdmissionPreventsGenerationPublication) {
  PublicationBarrier barrier{detail::PhysicalReadinessPublicationCheckpoint::kPublisherEntered};
  auto requested = descriptor(77U, detail::RuntimeEventKind::kNotification, 1U);
  requested.test_publish_state = &barrier;
  requested.test_publish_checkpoint = &publication_checkpoint;
  auto source = bind(requested);
  bool accepted{};
  std::thread failure([&] { accepted = source.control.try_fail(ErrorCode::kTimeout).has_value(); });
  const bool entered = barrier.wait_until_entered();
  if (!entered) {
    barrier.release();
    failure.join();
    FAIL() << "failure admission did not enter publisher checkpoint";
  }
  const auto generation = source.binding->advance_source_generation();
  barrier.release();
  failure.join();
  ASSERT_FALSE(generation);
  EXPECT_EQ(generation.error().code, ErrorCode::kNotReady);
  EXPECT_TRUE(accepted);
  const auto status = source.binding->terminal_status();
  ASSERT_FALSE(status);
  EXPECT_EQ(status.error().code, ErrorCode::kTimeout);
}

struct ConditionClockFixture {
  std::chrono::steady_clock::time_point now{};
  std::chrono::steady_clock::time_point last_start{};
  std::chrono::steady_clock::time_point last_end{};
  std::optional<std::chrono::steady_clock::time_point> sample_end;
  std::chrono::nanoseconds duration{};
  ErrorCode error{ErrorCode::kSuccess};
  unsigned calls{};
  bool value{true};
  static std::chrono::steady_clock::time_point clock(const void* state) noexcept {
    return static_cast<const ConditionClockFixture*>(state)->now;
  }
  static expected<bool, Error> sample(void* state) noexcept {
    auto& self = *static_cast<ConditionClockFixture*>(state);
    ++self.calls;
    self.last_start = self.now;
    self.now = self.sample_end.value_or(self.now) +
               (self.sample_end ? std::chrono::nanoseconds{} : self.duration);
    self.last_end = self.now;
    if (self.error != ErrorCode::kSuccess)
      return make_unexpected(Error{self.error});
    return self.value;
  }
};

detail::PhysicalReadinessBindingDescriptor condition_descriptor(ConditionClockFixture& fixture,
                                                                ConditionFiring firing) {
  using namespace std::chrono_literals;
  auto result = descriptor(71U, detail::RuntimeEventKind::kCondition, 1U);
  result.wake_requirement = ReadinessWakeRequirement::kDeploymentSelected;
  result.wake_mode = WakeMode::kSleepingWaitset;
  result.poll_state = &fixture;
  result.poll_asserted = &ConditionClockFixture::sample;
  result.condition = ConditionRecord{
      "ready",
      {.poll_period = 10ns, .invocation_budget = 5ns, .max_consecutive_overruns = 2},
      firing,
      {},
      {},
      false};
  result.monotonic_state = &fixture;
  result.monotonic_now = &ConditionClockFixture::clock;
  return result;
}

// Capability survives a temporarily absent descriptor and a retained source credit, while the
// live descriptor value is resolved again after retirement instead of being frozen at startup.
// REQ: RUNTIME-106
TEST(PhysicalReadinessBinding, NativeDescriptorCapabilitySurvivesHiddenInterestAndRetirement) {
  struct DescriptorState {
    int descriptor{-1};
  } state;
  auto value = descriptor(72U, detail::RuntimeEventKind::kReadable, 1U);
  value.poll_state = &state;
  value.poll_asserted = [](void*) noexcept -> expected<bool, Error> { return true; };
  value.native_descriptor_wait = true;
  value.wait_descriptor = [](const void* state) noexcept {
    return static_cast<const DescriptorState*>(state)->descriptor;
  };
  auto source = bind(value);
  ASSERT_TRUE(source.binding);
  EXPECT_TRUE(source.binding->uses_native_descriptor_wait());
  EXPECT_EQ(source.binding->wait_descriptor(), -1);
  state.descriptor = 42;
  EXPECT_EQ(source.binding->wait_descriptor(), 42);
  ASSERT_TRUE(source.control.poll_once(at(0)));
  std::array<detail::RuntimeEvent, 1> events;
  ASSERT_EQ(source.binding->drain(events, nullptr).value(), 1U);
  EXPECT_TRUE(source.binding->uses_native_descriptor_wait());
  EXPECT_EQ(source.binding->wait_descriptor(), -1);
  state.descriptor = 43;
  ASSERT_TRUE(source.binding->retire(events.front().source_sequence));
  EXPECT_EQ(source.binding->wait_descriptor(), 43);
  source.control.close();
  EXPECT_TRUE(source.binding->uses_native_descriptor_wait());
  EXPECT_EQ(source.binding->wait_descriptor(), -1);
}

// REQ: RUNTIME-104
TEST(PhysicalReadinessBinding, NativeWaitIdentityTracksRetirementInstallationAndGeneration) {
  struct DescriptorState {
    int descriptor{42};
    std::uint64_t installation{9U};
  } state;
  auto value = descriptor(76U, detail::RuntimeEventKind::kReadable, 1U);
  value.poll_state = &state;
  value.poll_asserted = [](void*) noexcept -> expected<bool, Error> { return true; };
  value.native_descriptor_wait = true;
  value.wait_descriptor = [](const void* state) noexcept {
    return static_cast<const DescriptorState*>(state)->descriptor;
  };
  value.wait_installation_epoch = [](const void* state) noexcept {
    return static_cast<const DescriptorState*>(state)->installation;
  };
  auto source = bind(value);
  ASSERT_TRUE(source.binding);
  const auto initial = source.binding->native_wait_identity();
  ASSERT_TRUE(initial.reusable());
  EXPECT_EQ(initial.descriptor, 42);
  EXPECT_EQ(initial.source_generation, 1U);
  EXPECT_EQ(initial.installation_epoch, 9U);
  EXPECT_TRUE(initial.covers_negative(initial, 0));
  for (const short returned : {short{1}, short{4}, short{8}, short{16}, short{32}}) {
    EXPECT_FALSE(initial.covers_negative(initial, returned));
  }
  EXPECT_FALSE(source.binding->retire(1U));
  EXPECT_EQ(source.binding->native_wait_identity(), initial);

  ASSERT_TRUE(source.control.poll_once(at(1)));
  std::array<detail::RuntimeEvent, 1> events;
  ASSERT_EQ(source.binding->drain(events, nullptr).value(), 1U);
  EXPECT_FALSE(source.binding->native_wait_identity().reusable());
  ASSERT_TRUE(source.control.retire(events.front().source_sequence));
  const auto retired = source.binding->native_wait_identity();
  EXPECT_TRUE(retired.reusable());
  EXPECT_NE(retired.retirement_epoch, initial.retirement_epoch);
  EXPECT_EQ(retired.descriptor, initial.descriptor);

  // An attachment can change while the operating system reuses the exact same descriptor.
  ++state.installation;
  const auto replaced = source.binding->native_wait_identity();
  EXPECT_TRUE(replaced.reusable());
  EXPECT_NE(replaced, retired);
  EXPECT_EQ(replaced.descriptor, retired.descriptor);
  ASSERT_EQ(source.binding->advance_source_generation().value(), 2U);
  const auto restarted = source.binding->native_wait_identity();
  EXPECT_TRUE(restarted.reusable());
  EXPECT_EQ(restarted.source_generation, 2U);
  EXPECT_EQ(restarted.retirement_epoch, replaced.retirement_epoch);
  state.installation = 0U;
  EXPECT_FALSE(source.binding->native_wait_identity().reusable());
  source.binding->cancel();
  EXPECT_FALSE(source.binding->native_wait_identity().reusable());
}

// REQ: RUNTIME-104
TEST(PhysicalReadinessBinding, UnknownNativeIdentityStillSuppliesDescriptorWithoutCoverage) {
  auto value = descriptor(77U, detail::RuntimeEventKind::kReadable, 1U);
  value.native_descriptor_wait = true;
  value.wait_descriptor = [](const void*) noexcept { return 42; };
  auto source = bind(value);
  ASSERT_TRUE(source.binding);
  EXPECT_EQ(source.binding->native_wait_identity().descriptor, 42);
  EXPECT_FALSE(source.binding->native_wait_identity().reusable());
}

// Sleeping samples retain the first sample start as their phase until generation reset.
// A late wake or retained credit coalesces missed slots without moving that phase.
// REQ: OPERATOR-086
TEST(PhysicalReadinessBinding,
     ConditionGridRetainsPhaseAcrossLateWakeAndRetirementUntilGenerationReset) {
  using namespace std::chrono_literals;
  using Clock = std::chrono::steady_clock;
  ConditionClockFixture fixture;
  fixture.duration = 2ns;
  fixture.value = false;
  auto source = bind(condition_descriptor(fixture, ConditionFiring::kLevelTriggered));
  ASSERT_TRUE(source.binding);
  const auto record = [&](const std::string& phase) {
    const auto next = source.binding->next_monotonic_wake();
    RecordProperty(
        phase,
        "now=" + std::to_string(fixture.now.time_since_epoch().count()) +
            ",start=" + std::to_string(fixture.last_start.time_since_epoch().count()) +
            ",end=" + std::to_string(fixture.last_end.time_since_epoch().count()) + ",next=" +
            (next ? std::to_string(next->time_since_epoch().count()) : std::string{"none"}) +
            ",calls=" + std::to_string(fixture.calls));
  };
  for (const auto start : {0ns, 10ns, 20ns}) {
    fixture.now = Clock::time_point{start};
    ASSERT_TRUE(source.binding->poll(at(start.count()), nullptr));
    EXPECT_EQ(fixture.last_start, Clock::time_point{start});
    EXPECT_EQ(fixture.last_end, Clock::time_point{start + 2ns});
    EXPECT_EQ(source.binding->next_monotonic_wake(), Clock::time_point{start + 10ns});
    record("due_" + std::to_string(fixture.calls));
  }
  fixture.now = Clock::time_point{75ns};
  ASSERT_TRUE(source.binding->poll(at(75), nullptr));
  EXPECT_EQ(fixture.calls, 4U);
  EXPECT_EQ(source.binding->next_monotonic_wake(), Clock::time_point{80ns});
  record("late");

  fixture.value = true;
  fixture.now = Clock::time_point{87ns};
  ASSERT_TRUE(source.binding->poll(at(87), nullptr));
  std::array<detail::RuntimeEvent, 1> events;
  ASSERT_EQ(source.binding->drain(events, nullptr).value(), 1U);
  record("accepted");
  fixture.now = Clock::time_point{189ns};
  ASSERT_TRUE(source.binding->poll(at(189), nullptr));
  EXPECT_EQ(fixture.calls, 5U);
  EXPECT_FALSE(source.binding->next_monotonic_wake());
  record("held_credit");
  ASSERT_TRUE(source.binding->retire(events.front().source_sequence));
  EXPECT_EQ(source.binding->next_monotonic_wake(), Clock::time_point{90ns});
  record("retired");
  fixture.value = false;
  ASSERT_TRUE(source.binding->poll(at(189), nullptr));
  EXPECT_EQ(fixture.calls, 6U);
  EXPECT_EQ(source.binding->next_monotonic_wake(), Clock::time_point{200ns});
  record("after_retirement");

  ASSERT_EQ(source.binding->advance_source_generation().value(), 2U);
  EXPECT_EQ(source.binding->next_monotonic_wake(), Clock::time_point{});
  record("generation_reset");
  ASSERT_TRUE(source.binding->poll(at(191), nullptr));
  EXPECT_EQ(fixture.calls, 7U);
  EXPECT_EQ(source.binding->next_monotonic_wake(), Clock::time_point{201ns});
  record("new_generation");

  fixture.now = Clock::time_point::max() - 5ns;
  ASSERT_TRUE(source.binding->poll(at(193), nullptr));
  EXPECT_EQ(fixture.last_end, Clock::time_point::max() - 3ns);
  EXPECT_EQ(source.binding->next_monotonic_wake(), Clock::time_point::max());
  record("saturated");
}

// REQ: OPERATOR-086
TEST(PhysicalReadinessBinding, ConditionGridSkipsEverySlotThroughEvaluationCompletion) {
  using namespace std::chrono_literals;
  using Clock = std::chrono::steady_clock;
  ConditionClockFixture fixture;
  fixture.value = false;
  fixture.duration = 10ns;
  auto requested = condition_descriptor(fixture, ConditionFiring::kLevelTriggered);
  ASSERT_TRUE(requested.condition);
  requested.condition->options.invocation_budget = 100ns;
  auto source = bind(requested);
  ASSERT_TRUE(source.binding->poll(at(0), nullptr));
  EXPECT_EQ(source.binding->next_monotonic_wake(), Clock::time_point{20ns});
  fixture.now = Clock::time_point{20ns};
  fixture.duration = 25ns;
  ASSERT_TRUE(source.binding->poll(at(20), nullptr));
  EXPECT_EQ(source.binding->next_monotonic_wake(), Clock::time_point{50ns});
  fixture.now = Clock::time_point{49ns};
  ASSERT_TRUE(source.binding->poll(at(49), nullptr));
  EXPECT_EQ(fixture.calls, 2U);
  fixture.now = Clock::time_point{50ns};
  fixture.duration = 0ns;
  ASSERT_TRUE(source.binding->poll(at(50), nullptr));
  EXPECT_EQ(fixture.calls, 3U);
  EXPECT_EQ(source.binding->next_monotonic_wake(), Clock::time_point{60ns});
}

// REQ: OPERATOR-086
TEST(PhysicalReadinessBinding, ConditionGridCoalescesAcrossTheSignedClockSpan) {
  using namespace std::chrono_literals;
  using Clock = std::chrono::steady_clock;
  ConditionClockFixture fixture;
  fixture.now = Clock::time_point::min() + 1ns;
  fixture.duration = 2ns;
  fixture.value = false;
  auto source = bind(condition_descriptor(fixture, ConditionFiring::kLevelTriggered));
  ASSERT_TRUE(source.binding->poll(at(0), nullptr));
  EXPECT_EQ(source.binding->next_monotonic_wake(), Clock::time_point::min() + 11ns);
  fixture.now = Clock::time_point::max() - 20ns;
  ASSERT_TRUE(source.binding->poll(at(1), nullptr));
  EXPECT_EQ(fixture.calls, 2U);
  EXPECT_EQ(source.binding->next_monotonic_wake(), Clock::time_point::max() - 14ns);
}

// REQ: OPERATOR-086
TEST(PhysicalReadinessBinding, ConditionClockExhaustionPreservesEvaluatorAndBudgetFirstCause) {
  using namespace std::chrono_literals;
  using Clock = std::chrono::steady_clock;
  for (const auto cause :
       {ErrorCode::kResourceExhausted, ErrorCode::kNotSupported, ErrorCode::kTimeout}) {
    SCOPED_TRACE(static_cast<unsigned>(cause));
    ConditionClockFixture fixture;
    fixture.value = true;
    fixture.now =
        cause == ErrorCode::kTimeout ? Clock::time_point::max() - 6ns : Clock::time_point::max();
    fixture.sample_end = Clock::time_point::max();  // Assignment cannot overflow fixture time.
    if (cause == ErrorCode::kNotSupported)
      fixture.error = cause;
    auto requested = condition_descriptor(fixture, ConditionFiring::kLevelTriggered);
    ASSERT_TRUE(requested.condition);
    requested.condition->options.max_consecutive_overruns = 1U;
    auto source = bind(requested);
    const auto failed = source.binding->poll(at(0), nullptr);
    ASSERT_FALSE(failed);
    EXPECT_EQ(failed.error().code, cause);
    if (cause == ErrorCode::kTimeout) {
      EXPECT_NE(failed.error().message.find("elapsed_ns=6"), std::string::npos);
    }
    const auto terminal = source.binding->terminal_status();
    ASSERT_FALSE(terminal);
    EXPECT_EQ(terminal.error().code, cause);
    EXPECT_FALSE(source.binding->next_monotonic_wake());
    EXPECT_EQ(source.control.outstanding(), 0U);
    EXPECT_EQ(fixture.calls, 1U);
  }
}

// The clock's two signed endpoints span more than a signed duration can represent. Assigning
// the endpoint in the evaluator avoids undefined behavior in the fixture itself.
// REQ: OPERATOR-086
TEST(PhysicalReadinessBinding, ConditionBudgetMeasuresTheFullSignedClockSpanWithoutOverflow) {
  using Clock = std::chrono::steady_clock;
  ConditionClockFixture fixture;
  fixture.now = Clock::time_point::min();
  fixture.sample_end = Clock::time_point::max();
  auto requested = condition_descriptor(fixture, ConditionFiring::kLevelTriggered);
  ASSERT_TRUE(requested.condition);
  requested.condition->options.max_consecutive_overruns = 1U;
  auto source = bind(requested);
  const auto failed = source.binding->poll(at(0), nullptr);
  ASSERT_FALSE(failed);
  EXPECT_EQ(failed.error().code, ErrorCode::kTimeout);
  EXPECT_NE(failed.error().message.find("elapsed_ns=18446744073709551615"), std::string::npos);
  EXPECT_EQ(source.control.outstanding(), 0U);
}

// REQ: OPERATOR-079
// REQ: OPERATOR-086
TEST(PhysicalReadinessBinding, ConditionTimedLevelRequiresDueTimeAndFullRetirement) {
  using namespace std::chrono_literals;
  ConditionClockFixture fixture;
  auto source = bind(condition_descriptor(fixture, ConditionFiring::kLevelTriggered));
  ASSERT_TRUE(source.binding);
  ASSERT_TRUE(source.control.poll_once(at(0)));
  EXPECT_EQ(fixture.calls, 1U);
  std::array<detail::RuntimeEvent, 1> events;
  ASSERT_EQ(source.binding->drain(events, nullptr).value(), 1U);
  fixture.now += 100ns;
  ASSERT_TRUE(source.control.poll_once(at(100)));
  EXPECT_EQ(fixture.calls, 1U);  // Drained is not retired.
  ASSERT_TRUE(source.binding->retire(events.front().source_sequence));
  ASSERT_TRUE(source.control.poll_once(at(101)));
  EXPECT_EQ(fixture.calls, 2U);  // Missed intervals coalesce to one sample.
  ASSERT_EQ(source.binding->drain(events, nullptr).value(), 1U);
  ASSERT_TRUE(source.binding->retire(events.front().source_sequence));
  ASSERT_TRUE(source.control.poll_once(at(102)));
  EXPECT_EQ(fixture.calls, 2U);
  fixture.now += 10ns;
  ASSERT_TRUE(source.control.poll_once(at(110)));
  EXPECT_EQ(fixture.calls, 3U);
}

// A retained activation must not advertise a timed wake just to sample again. A due rising
// Condition may still sample during other owner scans; level waits for full retirement.
// REQ: OPERATOR-079
// REQ: OPERATOR-086
TEST(PhysicalReadinessBinding, ConditionHeldCreditSuppressesDeadlineForBothFiringModes) {
  using namespace std::chrono_literals;
  for (const auto firing : {ConditionFiring::kRisingEdge, ConditionFiring::kLevelTriggered}) {
    SCOPED_TRACE(static_cast<int>(firing));
    ConditionClockFixture fixture;
    auto source = bind(condition_descriptor(fixture, firing));
    ASSERT_TRUE(source.binding);
    ASSERT_TRUE(source.control.poll_once(at(0)));
    std::array<detail::RuntimeEvent, 1> events;
    ASSERT_EQ(source.binding->drain(events, nullptr).value(), 1U);
    fixture.now += 100ns;
    EXPECT_FALSE(source.binding->next_monotonic_wake());
    EXPECT_EQ(source.control.outstanding(), 1U);
    ASSERT_TRUE(source.binding->retire(events.front().source_sequence));
    const auto next_wake = source.binding->next_monotonic_wake();
    ASSERT_TRUE(next_wake);
    EXPECT_LE(*next_wake, fixture.now);
    ASSERT_TRUE(source.control.poll_once(at(100)));
    EXPECT_EQ(fixture.calls, 2U);
    const auto count = source.binding->drain(events, nullptr);
    ASSERT_TRUE(count);
    EXPECT_EQ(*count, firing == ConditionFiring::kLevelTriggered ? 1U : 0U);
    if (*count != 0U)
      ASSERT_TRUE(source.binding->retire(events.front().source_sequence));
  }
}

// REQ: OPERATOR-079
// REQ: OPERATOR-086
TEST(PhysicalReadinessBinding, ConditionOverrunCounterResetsAndFailsWithoutFinalWitness) {
  using namespace std::chrono_literals;
  ConditionClockFixture fixture;
  fixture.value = false;
  auto source = bind(condition_descriptor(fixture, ConditionFiring::kRisingEdge));
  ASSERT_TRUE(source.binding);
  fixture.duration = 6ns;
  ASSERT_TRUE(source.control.poll_once(at(0)));  // One overrun below threshold.
  fixture.now += 10ns;
  fixture.duration = 1ns;
  ASSERT_TRUE(source.control.poll_once(at(20)));  // Resets consecutive overrun count.
  fixture.now += 10ns;
  fixture.duration = 6ns;
  ASSERT_TRUE(source.control.poll_once(at(40)));
  fixture.now += 10ns;
  fixture.value = true;
  auto failed = source.control.poll_once(at(60));
  ASSERT_FALSE(failed);
  EXPECT_EQ(failed.error().code, ErrorCode::kTimeout);
  EXPECT_NE(failed.error().message.find("Condition 'ready'"), std::string::npos);
  EXPECT_NE(failed.error().message.find("wall-time"), std::string::npos);
  EXPECT_NE(failed.error().message.find("elapsed_ns=6"), std::string::npos);
  EXPECT_NE(failed.error().message.find("budget_ns=5"), std::string::npos);
  EXPECT_NE(failed.error().message.find("consecutive_overruns=2"), std::string::npos);
  EXPECT_NE(failed.error().message.find("limit=2"), std::string::npos);
  EXPECT_EQ(source.control.outstanding(), 0U);
  const auto terminal = source.binding->terminal_status();
  ASSERT_FALSE(terminal);
  EXPECT_EQ(terminal.error().message, failed.error().message);
  EXPECT_FALSE(source.control.try_fail(ErrorCode::kProtocolError));
  const auto after_losing_failure = source.binding->terminal_status();
  ASSERT_FALSE(after_losing_failure);
  EXPECT_EQ(after_losing_failure.error().code, ErrorCode::kTimeout);
  EXPECT_EQ(after_losing_failure.error().message, failed.error().message);
}

// REQ: OPERATOR-086
TEST(PhysicalReadinessBinding, ConditionDefaultBudgetLimitAllowsTwoOverrunsAndFailsOnThird) {
  using namespace std::chrono_literals;
  ConditionClockFixture fixture;
  fixture.value = false;
  fixture.duration = 6ns;
  auto requested = condition_descriptor(fixture, ConditionFiring::kRisingEdge);
  ASSERT_TRUE(requested.condition);
  requested.condition->options = {.poll_period = 10ns, .invocation_budget = 5ns};
  EXPECT_EQ(requested.condition->options.max_consecutive_overruns, 3U);
  auto source = bind(requested);
  ASSERT_TRUE(source.binding);
  for (unsigned sample = 0; sample < 2U; ++sample) {
    ASSERT_TRUE(source.binding->poll(at(sample), nullptr));
    fixture.now += 10ns;
  }
  const auto failed = source.binding->poll(at(2), nullptr);
  ASSERT_FALSE(failed);
  EXPECT_EQ(failed.error().code, ErrorCode::kTimeout);
  EXPECT_NE(failed.error().message.find("consecutive_overruns=3"), std::string::npos);
  EXPECT_NE(failed.error().message.find("limit=3"), std::string::npos);
  EXPECT_EQ(fixture.calls, 3U);
  EXPECT_EQ(source.control.outstanding(), 0U);
}

// REQ: OPERATOR-086
TEST(PhysicalReadinessBinding, BusyConditionIgnoresDeclaredPeriodAndAdvertisesNoDeadline) {
  ConditionClockFixture fixture;
  fixture.value = false;
  auto requested = condition_descriptor(fixture, ConditionFiring::kRisingEdge);
  requested.wake_mode = WakeMode::kBusyPoll;
  auto factory = detail::PhysicalReadinessBindingFactory::create(
      std::span<const detail::PhysicalReadinessBindingDescriptor>{&requested, 1U});
  ASSERT_TRUE(factory);
  auto source = (*factory)->bind(requested.request, at(0));
  ASSERT_TRUE(source);
  for (unsigned sample = 0; sample < 3U; ++sample) {
    ASSERT_TRUE((*source)->poll(at(sample), nullptr));
    EXPECT_FALSE((*source)->next_monotonic_wake());
  }
  EXPECT_EQ(fixture.calls, 3U);  // The fake clock did not advance between calls.
}

// REQ: OPERATOR-079
// REQ: OPERATOR-086
TEST(PhysicalReadinessBinding, ConditionRetainsFirstPendingEdgeCoordinateUnderPressure) {
  using namespace std::chrono_literals;
  ConditionClockFixture fixture;
  auto source = bind(condition_descriptor(fixture, ConditionFiring::kRisingEdge));
  ASSERT_TRUE(source.binding);
  ASSERT_TRUE(source.control.poll_once(at(0)));
  std::array<detail::RuntimeEvent, 1> events;
  ASSERT_EQ(source.binding->drain(events, nullptr).value(), 1U);
  const auto first_sequence = events.front().source_sequence;
  fixture.value = false;
  fixture.now += 10ns;
  ASSERT_TRUE(source.control.poll_once(at(10)));
  fixture.value = true;
  fixture.now += 10ns;
  ASSERT_TRUE(source.control.poll_once(at(20)));
  fixture.value = false;
  fixture.now += 10ns;
  ASSERT_TRUE(source.control.poll_once(at(30)));
  fixture.value = true;
  fixture.now += 10ns;
  ASSERT_TRUE(source.control.poll_once(at(40)));
  EXPECT_EQ(source.control.outstanding(), 1U);
  ASSERT_TRUE(source.binding->retire(first_sequence));
  ASSERT_TRUE(source.control.poll_once(at(41)));
  ASSERT_EQ(source.binding->drain(events, nullptr).value(), 1U);
  EXPECT_EQ(events.front().reference_time, at(20));
  ASSERT_TRUE(source.binding->retire(events.front().source_sequence));
  ASSERT_TRUE(source.control.poll_once(at(42)));
  EXPECT_EQ(source.binding->drain(events, nullptr).value(), 0U);
}

// REQ: OPERATOR-082
TEST(PhysicalReadinessBinding, NativePollingDoesNotCallBackendAfterClose) {
  for (auto kind : {detail::RuntimeEventKind::kReadable, detail::RuntimeEventKind::kCondition}) {
    CallbackState calls;
    auto source = bind(descriptor(1U, kind, 1U, &calls));
    source.control.close();
    auto closed = source.control.poll_once(at(10));
    ASSERT_FALSE(closed);
    EXPECT_EQ(closed.error().code, ErrorCode::kClosed);
    EXPECT_EQ(calls.polls, 0U);
  }
}

// REQ: OPERATOR-082
TEST(PhysicalReadinessBinding, EqualDoorbellAfterCloseHasNoRemainingAuthority) {
  auto source = bind(descriptor(1U, detail::RuntimeEventKind::kDoorbell, 1U));
  ASSERT_TRUE(source.control.ring_doorbell(3U, at(1)));
  source.control.close();
  auto closed = source.control.ring_doorbell(3U, at(2));
  ASSERT_FALSE(closed);
  EXPECT_EQ(closed.error().code, ErrorCode::kClosed);
}

// REQ: OPERATOR-082
TEST(PhysicalReadinessBinding, NativeDoorbellKeepsGreatestProgressUntilFullRetirement) {
  for (auto mode : {WakeMode::kSleepingWaitset, WakeMode::kBusyPoll}) {
    std::uint64_t progress = 1U;
    auto row = descriptor(1U, detail::RuntimeEventKind::kDoorbell, 1U);
    row.wake_mode = mode;
    row.poll_state = &progress;
    row.poll_progress = [](void* state) noexcept -> expected<std::uint64_t, Error> {
      return *static_cast<std::uint64_t*>(state);
    };
    row.native_descriptor_wait = true;
    row.wait_descriptor = [](const void*) noexcept { return 42; };
    row.wait_installation_epoch = [](const void*) noexcept { return std::uint64_t{1U}; };
    auto source = bind(row);
    ASSERT_TRUE(source.binding);
    EXPECT_TRUE(source.binding->native_wait_identity().reusable());
    const auto poll_target = source.binding->poll_target();
    if (!poll_target.has_value()) {
      FAIL() << "Native doorbell observation must expose a polling target";
    }
    EXPECT_EQ(poll_target->busy_poll, mode == WakeMode::kBusyPoll);
    ASSERT_TRUE(source.control.poll_once(at(10)));
    std::array<detail::RuntimeEvent, 1> events;
    ASSERT_EQ(source.binding->drain(events, nullptr).value(), 1U);
    const auto first = events[0].source_sequence;
    progress = 2U;
    ASSERT_TRUE(source.control.poll_once(at(20)));
    progress = 4U;
    ASSERT_TRUE(source.control.poll_once(at(30)));
    EXPECT_EQ(source.control.outstanding(), 1U);
    EXPECT_EQ(source.binding->drain(events, nullptr).value(), 0U);
    ASSERT_TRUE(source.binding->retire(first));
    // Pending native progress requires a local retry even though the descriptor is quiet.
    EXPECT_FALSE(source.binding->native_wait_identity().reusable());
    // No new backend event arrives. The greatest already-observed cumulative token survives.
    progress = 0U;
    ASSERT_TRUE(source.control.poll_once(at(40)));
    ASSERT_EQ(source.binding->drain(events, nullptr).value(), 1U);
    EXPECT_EQ(events[0].reference_time, at(30));
    auto same = source.control.ring_doorbell(4U, at(41));
    ASSERT_TRUE(same);
    EXPECT_TRUE(same->coalesced);
    EXPECT_EQ(same->accepted_token, 4U);
    ASSERT_TRUE(source.binding->retire(events[0].source_sequence));
    ASSERT_TRUE(source.control.poll_once(at(42)));
    EXPECT_EQ(source.binding->drain(events, nullptr).value(), 0U);
    EXPECT_TRUE(source.binding->native_wait_identity().reusable());
  }
}

// REQ: RUNTIME-104
TEST(PhysicalReadinessBinding, NativeEpochExhaustionDisablesReuseWithoutWrapping) {
  constexpr auto maximum = std::numeric_limits<std::uint64_t>::max();
  EXPECT_EQ(detail::next_native_wait_epoch(1U), 2U);
  EXPECT_EQ(detail::next_native_wait_epoch(maximum - 1U), maximum);
  EXPECT_EQ(detail::next_native_wait_epoch(maximum), 0U);
  EXPECT_EQ(detail::next_native_wait_epoch(0U), 0U);
  std::atomic<std::uint64_t> epoch{maximum - 1U};
  detail::advance_native_wait_epoch(epoch);
  EXPECT_EQ(epoch.load(), maximum);
  detail::advance_native_wait_epoch(epoch);
  EXPECT_EQ(epoch.load(), 0U);
  detail::advance_native_wait_epoch(epoch);
  EXPECT_EQ(epoch.load(), 0U);
  const detail::NativeReadinessWaitIdentity disabled{42, 1U, 0U, 1U};
  EXPECT_FALSE(disabled.covers_negative(disabled, 0));
}

#if defined(__linux__)
// REQ: RUNTIME-104
// REQ: OPERATOR-082
TEST(PhysicalReadinessBinding, QuietNativeWaitCannotCoverRetainedDoorbellPublication) {
  struct Pipe {
    std::array<int, 2> descriptors{-1, -1};
    ~Pipe() {
      for (const auto fd : descriptors) {
        if (fd >= 0) {
          close(fd);
        }
      }
    }
  } pipe;
  ASSERT_EQ(pipe2(pipe.descriptors.data(), O_NONBLOCK | O_CLOEXEC), 0);
  struct NativeState {
    int descriptor;
    std::uint64_t progress{1U};
  } native{pipe.descriptors[0]};
  auto row = descriptor(78U, detail::RuntimeEventKind::kDoorbell, 1U);
  row.poll_state = &native;
  row.poll_progress = [](void* state) noexcept -> expected<std::uint64_t, Error> {
    return static_cast<NativeState*>(state)->progress;
  };
  row.native_descriptor_wait = true;
  row.wait_descriptor = [](const void* state) noexcept {
    return static_cast<const NativeState*>(state)->descriptor;
  };
  row.wait_installation_epoch = [](const void*) noexcept { return std::uint64_t{1U}; };
  auto source = bind(row);
  ASSERT_TRUE(source.control.poll_once(at(10)));
  std::array<detail::RuntimeEvent, 1> events;
  ASSERT_EQ(source.binding->drain(events, nullptr).value(), 1U);
  const auto first = events[0].source_sequence;
  native.progress = 4U;
  ASSERT_TRUE(source.control.poll_once(at(30)));
  ASSERT_TRUE(source.control.retire(first));
  native.progress = 0U;
  // Retirement precedes the wait snapshot, so the new epoch alone cannot invalidate this wait.
  const auto submitted = source.binding->native_wait_identity();
  EXPECT_EQ(submitted.descriptor, pipe.descriptors[0]);
  detail::RuntimeWakeState wake;
  ASSERT_TRUE(wake.prepare_external_wait());
  std::array<pollfd, 2> inventory{
      {{wake.external_control_descriptor(), POLLIN, 0}, {submitted.descriptor, POLLIN, 0}}};
  const auto waited = wake.wait_until_external(
      inventory, std::chrono::steady_clock::now() + std::chrono::milliseconds{1});
  ASSERT_TRUE(waited.descriptors_observed);
  ASSERT_FALSE(waited.awakened);
  const bool elided =
      submitted.covers_negative(source.binding->native_wait_identity(), inventory[1].revents);
  EXPECT_FALSE(elided);
  if (!elided) {
    ASSERT_TRUE(source.binding->poll(at(40), nullptr));
  }
  ASSERT_EQ(source.binding->drain(events, nullptr).value(), 1U);
  EXPECT_EQ(events[0].reference_time, at(30));
  ASSERT_TRUE(source.binding->retire(events[0].source_sequence));
  EXPECT_TRUE(source.binding->native_wait_identity().reusable());
}
#endif

// REQ: OPERATOR-082
TEST(PhysicalReadinessBinding, NativeDoorbellRejectsRegressionAgainstUnpublishedProgress) {
  std::uint64_t progress = 1U;
  auto row = descriptor(1U, detail::RuntimeEventKind::kDoorbell, 1U);
  row.poll_state = &progress;
  row.poll_progress = [](void* state) noexcept -> expected<std::uint64_t, Error> {
    return *static_cast<std::uint64_t*>(state);
  };
  auto source = bind(row);
  ASSERT_TRUE(source.control.poll_once(at(10)));
  progress = 5U;
  ASSERT_TRUE(source.control.poll_once(at(20)));
  progress = 3U;
  auto regressed = source.control.poll_once(at(30));
  ASSERT_FALSE(regressed);
  EXPECT_EQ(regressed.error().code, ErrorCode::kProtocolError);
  std::array<detail::RuntimeEvent, 1> events;
  auto drained = source.binding->drain(events, nullptr);
  ASSERT_FALSE(drained);
  EXPECT_EQ(drained.error().code, ErrorCode::kProtocolError);
}

// Legacy Spin observes edges without Condition periods or budgets.
// REQ: RUNTIME-108
TEST(PhysicalReadinessBinding, SpinRetainsDistinctEdgeCreditAndGenerationSemantics) {
  CallbackState callbacks;
  auto desc = descriptor(4U, detail::RuntimeEventKind::kSpin, 1U, &callbacks);
  desc.wake_requirement = ReadinessWakeRequirement::kBusyPollRequired;
  desc.wake_mode = WakeMode::kBusyPoll;
  ASSERT_FALSE(desc.condition.has_value());
  auto made = detail::PhysicalReadinessBindingFactory::create(
      std::span<const detail::PhysicalReadinessBindingDescriptor>{&desc, 1U});
  ASSERT_TRUE(made);
  auto binding = (*made)->bind(desc.request, at(1));
  ASSERT_TRUE(binding);
  auto control = (*made)->control(desc.request.source, 1U, 1U, 1U);
  ASSERT_TRUE(control);
  callbacks.asserted.store(true, std::memory_order_release);
  ASSERT_TRUE((*binding)->poll(at(2), nullptr));
  detail::RuntimeEvent event;
  auto drained = (*binding)->drain({&event, 1U}, nullptr);
  ASSERT_TRUE(drained);
  ASSERT_EQ(*drained, 1U);
  EXPECT_EQ(event.kind, detail::RuntimeEventKind::kSpin);
  EXPECT_EQ(event.source_sequence, 1U);
  EXPECT_EQ(event.source_generation, 1U);
  EXPECT_EQ(control->outstanding(), 1U);

  // Unlike the pure seam, the shipped physical adapter retries an unaccepted edge.
  callbacks.asserted.store(false, std::memory_order_release);
  ASSERT_TRUE((*binding)->poll(at(3), nullptr));
  callbacks.asserted.store(true, std::memory_order_release);
  const auto full = (*binding)->poll(at(4), nullptr);
  ASSERT_FALSE(full);
  EXPECT_EQ(full.error().code, ErrorCode::kBackpressured);
  ASSERT_TRUE(control->retire(event.source_sequence));
  ASSERT_TRUE((*binding)->poll(at(5), nullptr));
  drained = (*binding)->drain({&event, 1U}, nullptr);
  ASSERT_TRUE(drained);
  ASSERT_EQ(*drained, 1U);
  EXPECT_EQ(event.source_sequence, 2U);
  ASSERT_TRUE(control->retire(event.source_sequence));
  ASSERT_TRUE((*binding)->poll(at(5), nullptr));
  drained = (*binding)->drain({&event, 1U}, nullptr);
  ASSERT_TRUE(drained);
  EXPECT_EQ(*drained, 0U);
  callbacks.asserted.store(false, std::memory_order_release);
  ASSERT_TRUE((*binding)->poll(at(6), nullptr));
  callbacks.asserted.store(true, std::memory_order_release);
  ASSERT_TRUE((*binding)->poll(at(7), nullptr));
  drained = (*binding)->drain({&event, 1U}, nullptr);
  ASSERT_TRUE(drained);
  ASSERT_EQ(*drained, 1U);
  EXPECT_EQ(event.source_sequence, 3U);
  ASSERT_TRUE(control->retire(event.source_sequence));

  const auto generation = (*binding)->advance_source_generation();
  ASSERT_TRUE(generation);
  EXPECT_EQ(*generation, 2U);
  const auto polls_before_stale = callbacks.polls.load(std::memory_order_acquire);
  const auto stale = control->poll_once(at(8));
  ASSERT_FALSE(stale);
  EXPECT_EQ(stale.error().code, ErrorCode::kStaleEndpoint);
  EXPECT_EQ(callbacks.polls.load(std::memory_order_acquire), polls_before_stale);
  auto current = (*made)->control(desc.request.source, 1U, 1U, 2U);
  ASSERT_TRUE(current);
  ASSERT_TRUE(current->poll_once(at(9)));
  drained = (*binding)->drain({&event, 1U}, nullptr);
  ASSERT_TRUE(drained);
  ASSERT_EQ(*drained, 1U);
  EXPECT_EQ(event.source_generation, 2U);
  EXPECT_EQ(event.source_sequence, 1U);
  ASSERT_TRUE(current->retire(event.source_sequence));
  const auto polls_before_close = callbacks.polls.load(std::memory_order_acquire);
  current->close();
  EXPECT_TRUE((*binding)->closed());
  const auto closed = current->poll_once(at(10));
  ASSERT_FALSE(closed);
  EXPECT_EQ(closed.error().code, ErrorCode::kClosed);
  ASSERT_TRUE((*binding)->poll(at(10), nullptr));
  drained = (*binding)->drain({&event, 1U}, nullptr);
  ASSERT_TRUE(drained);
  EXPECT_EQ(*drained, 0U);
  EXPECT_EQ(callbacks.polls.load(std::memory_order_acquire), polls_before_close);
  EXPECT_EQ(current->outstanding(), 0U);
}

// REQ: RUNTIME-108
TEST(PhysicalReadinessBinding, SpinRejectsConditionPayloadAndNonBusyOrNonUnitDescriptors) {
  CallbackState callbacks;
  auto desc = descriptor(4U, detail::RuntimeEventKind::kSpin, 1U, &callbacks);
  desc.wake_requirement = ReadinessWakeRequirement::kBusyPollRequired;
  desc.wake_mode = WakeMode::kBusyPoll;
  const auto reject = [](const detail::PhysicalReadinessBindingDescriptor& row) {
    const auto created = detail::PhysicalReadinessBindingFactory::create(
        std::span<const detail::PhysicalReadinessBindingDescriptor>{&row, 1U});
    ASSERT_FALSE(created);
    EXPECT_EQ(created.error().code, ErrorCode::kInvalidArgument);
  };
  auto invalid = desc;
  invalid.wake_mode = WakeMode::kSleepingWaitset;
  reject(invalid);
  invalid = desc;
  invalid.request.capacity = 2U;
  reject(invalid);
  invalid = desc;
  invalid.condition =
      descriptor(4U, detail::RuntimeEventKind::kCondition, 1U, &callbacks).condition;
  reject(invalid);
  invalid = desc;
  invalid.poll_asserted = nullptr;
  reject(invalid);
}

// REQ: OPERATOR-095
TEST(PhysicalReadinessBinding, CUDAConditionKeepsPendingDistinctFromIdleAndRetirement) {
  ConditionClockFixture clock;
  struct Observation {
    unsigned calls{};
    std::optional<bool> result;
    ErrorCode error{ErrorCode::kSuccess};
  } observation;
  auto requested = condition_descriptor(clock, ConditionFiring::kLevelTriggered);
  requested.wake_mode = WakeMode::kBusyPoll;
  requested.condition->cuda_kernel = true;
  requested.condition->options = {};
  requested.poll_state = &observation;
  requested.poll_asserted = nullptr;
  requested.poll_condition = +[](void* state) noexcept -> expected<std::optional<bool>, Error> {
    auto& value = *static_cast<Observation*>(state);
    ++value.calls;
    if (value.error != ErrorCode::kSuccess) {
      return make_unexpected(Error{value.error});
    }
    return value.result;
  };
  auto source = bind(requested);
  ASSERT_TRUE(source.binding);
  ASSERT_TRUE(source.binding->poll_target());
  std::array<detail::RuntimeEvent, 1> events;
  for (unsigned i = 0; i < 3U; ++i) {
    ASSERT_TRUE(source.binding->poll(at(i), nullptr));
    ASSERT_EQ(source.binding->drain(events, nullptr).value(), 0U);
    EXPECT_EQ(source.control.outstanding(), 0U);
  }
  observation.result = false;
  ASSERT_TRUE(source.binding->poll(at(4), nullptr));
  EXPECT_EQ(source.binding->drain(events, nullptr).value(), 0U);
  observation.result = true;
  ASSERT_TRUE(source.binding->poll(at(5), nullptr));
  ASSERT_EQ(source.binding->drain(events, nullptr).value(), 1U);
  const auto calls = observation.calls;
  ASSERT_TRUE(source.binding->poll(at(6), nullptr));
  EXPECT_EQ(observation.calls, calls);
  ASSERT_TRUE(source.binding->retire(events.front().source_sequence));
  ASSERT_TRUE(source.binding->poll(at(7), nullptr));
  ASSERT_EQ(source.binding->drain(events, nullptr).value(), 1U);
  ASSERT_TRUE(source.binding->retire(events.front().source_sequence));
  observation.error = ErrorCode::kFailure;
  auto failed = source.binding->poll(at(8), nullptr);
  ASSERT_FALSE(failed);
  EXPECT_EQ(failed.error().code, ErrorCode::kFailure);
  EXPECT_FALSE(source.binding->terminal_status());
}

// REQ: OPERATOR-095
TEST(PhysicalReadinessBinding, CUDAConditionPeriodStartsAtCompletedObservation) {
  using namespace std::chrono_literals;
  using Clock = std::chrono::steady_clock;
  ConditionClockFixture clock;
  auto requested = condition_descriptor(clock, ConditionFiring::kLevelTriggered);
  requested.condition->cuda_kernel = true;
  requested.condition->options = {.poll_period = 10ns};
  requested.poll_asserted = nullptr;
  requested.poll_condition = +[](void* state) noexcept -> expected<std::optional<bool>, Error> {
    auto& value = *static_cast<ConditionClockFixture*>(state);
    ++value.calls;
    if (value.calls == 1U) {
      return std::optional<bool>{};
    }
    value.now += 3ns;
    return std::optional<bool>{false};
  };
  auto source = bind(requested);
  ASSERT_TRUE(source.binding);
  ASSERT_TRUE(source.binding->poll(at(0), nullptr));
  EXPECT_EQ(source.binding->next_monotonic_wake(), Clock::time_point{10ns});
  clock.now = Clock::time_point{27ns};
  ASSERT_TRUE(source.binding->poll(at(27), nullptr));
  EXPECT_EQ(source.binding->next_monotonic_wake(), Clock::time_point{40ns});
  clock.now = Clock::time_point{39ns};
  ASSERT_TRUE(source.binding->poll(at(39), nullptr));
  EXPECT_EQ(clock.calls, 2U);
}

// REQ: OPERATOR-095
TEST(PhysicalReadinessBinding, PendingCUDAConditionRechecksAtSubMillisecondPeriod) {
  using namespace std::chrono_literals;
  using Clock = std::chrono::steady_clock;
  ConditionClockFixture clock;
  auto requested = condition_descriptor(clock, ConditionFiring::kLevelTriggered);
  requested.condition->cuda_kernel = true;
  requested.condition->options = {.poll_period = 50us};
  requested.poll_asserted = nullptr;
  requested.poll_condition = +[](void* state) noexcept -> expected<std::optional<bool>, Error> {
    ++static_cast<ConditionClockFixture*>(state)->calls;
    return std::optional<bool>{};
  };
  auto source = bind(requested);
  ASSERT_TRUE(source.binding);
  ASSERT_TRUE(source.binding->poll(at(0), nullptr));
  EXPECT_EQ(source.binding->next_monotonic_wake(), Clock::time_point{50us});
  clock.now = Clock::time_point{49us};
  ASSERT_TRUE(source.binding->poll(at(49'000), nullptr));
  EXPECT_EQ(clock.calls, 1U);
  clock.now = Clock::time_point{50us};
  ASSERT_TRUE(source.binding->poll(at(50'000), nullptr));
  EXPECT_EQ(clock.calls, 2U);
  EXPECT_EQ(source.binding->next_monotonic_wake(), Clock::time_point{100us});
}

// REQ: OPERATOR-095
TEST(PhysicalReadinessBinding, LongCUDAConditionPeriodDoesNotDelayCompletionByAnotherFullPeriod) {
  using namespace std::chrono_literals;
  using Clock = std::chrono::steady_clock;
  ConditionClockFixture clock;
  auto requested = condition_descriptor(clock, ConditionFiring::kLevelTriggered);
  requested.condition->cuda_kernel = true;
  requested.condition->options = {.poll_period = 10ms};
  requested.poll_asserted = nullptr;
  requested.poll_condition = +[](void* state) noexcept -> expected<std::optional<bool>, Error> {
    auto& value = *static_cast<ConditionClockFixture*>(state);
    ++value.calls;
    return value.calls % 2U != 0U ? std::optional<bool>{} : std::optional<bool>{false};
  };
  auto source = bind(requested);
  ASSERT_TRUE(source.binding);
  ASSERT_TRUE(source.binding->poll(at(0), nullptr));
  EXPECT_EQ(source.binding->next_monotonic_wake(), Clock::time_point{1ms});
  clock.now = Clock::time_point{1ms};
  ASSERT_TRUE(source.binding->poll(at(1'000'000), nullptr));
  EXPECT_EQ(clock.calls, 2U);
  EXPECT_EQ(source.binding->next_monotonic_wake(), Clock::time_point{11ms});
  clock.now = Clock::time_point{11ms};
  ASSERT_TRUE(source.binding->poll(at(11'000'000), nullptr));
  EXPECT_EQ(clock.calls, 3U);
  EXPECT_EQ(source.binding->next_monotonic_wake(), Clock::time_point{12ms});
}

}  // namespace
}  // namespace holoscan
