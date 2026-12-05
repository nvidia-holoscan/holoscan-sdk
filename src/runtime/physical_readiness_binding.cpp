/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "physical_readiness_binding.hpp"

#include "../core/condition_internal.hpp"
#include "native_readiness_wait.hpp"
#include "runtime_test_controls.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <limits>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>

#include <fmt/format.h>

namespace holoscan::detail {
namespace {

using MonotonicDuration = std::chrono::steady_clock::duration;
using UnsignedMonotonicRep = std::make_unsigned_t<MonotonicDuration::rep>;
using UnsignedMonotonicDuration =
    std::chrono::duration<UnsignedMonotonicRep, MonotonicDuration::period>;

// Ordered signed clock coordinates may span the complete unsigned duration range.
[[nodiscard]] UnsignedMonotonicDuration monotonic_elapsed(
    std::chrono::steady_clock::time_point before,
    std::chrono::steady_clock::time_point after) noexcept {
  return UnsignedMonotonicDuration{
      static_cast<UnsignedMonotonicRep>(after.time_since_epoch().count()) -
      static_cast<UnsignedMonotonicRep>(before.time_since_epoch().count())};
}

enum class PhysicalReadinessTerminal : std::uint8_t {
  kActive = 0,
  kClosed = 1,
  kStale = 2,
  kFailed = 3,
  kRestarting = 4,
  kFailing = 5,
};

enum class PhysicalReadinessCellPhase : std::uint8_t {
  kFree = 0,
  kClaimed = 1,
  kReady = 2,
  kDrained = 3,
  kReleasing = 4,
  kCanceled = 5,
};

// Publisher admission and terminal transition form two-atomic handshakes.
// One sequentially consistent order prevents either side from missing the
// other's active-publisher or credit-owning cell-phase publication.
constexpr std::memory_order kAdmissionMemoryOrder = std::memory_order_seq_cst;
// One word arbitrates a reversible notification gate against publisher/control admission.
// The gate is not a publisher: every lifetime/quiescence reader masks the low count bits.
constexpr std::size_t kNotificationCutGate = std::size_t{1U}
                                             << (std::numeric_limits<std::size_t>::digits - 1U);
constexpr std::size_t kPublisherCountMask = kNotificationCutGate - 1U;

[[nodiscard]] bool is_physical_kind(RuntimeEventKind kind) noexcept {
  return kind == RuntimeEventKind::kReadable || kind == RuntimeEventKind::kNotification ||
         kind == RuntimeEventKind::kDoorbell || kind == RuntimeEventKind::kSpin ||
         kind == RuntimeEventKind::kCondition;
}

[[nodiscard]] bool health_disposition_valid(EndpointClockHealthDisposition disposition) noexcept {
  return disposition == EndpointClockHealthDisposition::kSkip ||
         disposition == EndpointClockHealthDisposition::kDegraded ||
         disposition == EndpointClockHealthDisposition::kFailRun;
}

[[nodiscard]] Error terminal_error(PhysicalReadinessTerminal terminal, ErrorCode failure) noexcept {
  switch (terminal) {
    case PhysicalReadinessTerminal::kActive:
      return Error{ErrorCode::kSuccess};
    case PhysicalReadinessTerminal::kFailing:
    case PhysicalReadinessTerminal::kClosed:
      return Error{ErrorCode::kClosed};
    case PhysicalReadinessTerminal::kStale:
      return Error{ErrorCode::kStaleEndpoint};
    case PhysicalReadinessTerminal::kFailed:
      return Error{failure == ErrorCode::kSuccess ? ErrorCode::kFailure : failure};
    case PhysicalReadinessTerminal::kRestarting:
      return Error{ErrorCode::kNotReady};
  }
  return Error{ErrorCode::kFailure};
}

[[nodiscard]] bool request_equal(const RuntimePortBindingRequest& lhs,
                                 const RuntimePortBindingRequest& rhs) noexcept {
  return lhs.plan_generation == rhs.plan_generation && lhs.run_generation == rhs.run_generation &&
         lhs.kind == rhs.kind && lhs.source == rhs.source && lhs.port == rhs.port &&
         lhs.source_clock == rhs.source_clock && lhs.reference_clock == rhs.reference_clock &&
         lhs.source_to_reference_conversion_id == rhs.source_to_reference_conversion_id &&
         lhs.execution_lane == rhs.execution_lane && lhs.capacity == rhs.capacity &&
         lhs.source_generation == rhs.source_generation &&
         lhs.initial_source_sequence == rhs.initial_source_sequence;
}

[[nodiscard]] bool condition_descriptor_valid(
    const PhysicalReadinessBindingDescriptor& descriptor) noexcept {
  const auto& request = descriptor.request;
  if (request.kind == RuntimeEventKind::kCondition) {
    if (!descriptor.condition || !valid_condition_record(*descriptor.condition) ||
        (descriptor.condition->firing != ConditionFiring::kRisingEdge &&
         descriptor.condition->firing != ConditionFiring::kLevelTriggered) ||
        (descriptor.wake_mode != WakeMode::kBusyPoll &&
         !descriptor.condition->options.poll_period.has_value()) ||
        descriptor.poll_state == nullptr ||
        (descriptor.poll_asserted == nullptr && descriptor.poll_condition == nullptr)) {
      return false;
    }
  } else if (descriptor.condition) {
    return false;
  }
  return true;
}

[[nodiscard]] bool descriptor_valid(const PhysicalReadinessBindingDescriptor& descriptor) noexcept {
  const auto& request = descriptor.request;
  if (request.plan_generation == 0U || request.run_generation == 0U ||
      !is_physical_kind(request.kind) || !request.source || request.port ||
      !request.source_clock.valid() || !request.reference_clock.valid() ||
      request.source_clock != request.reference_clock ||
      request.source_to_reference_conversion_id != 0U || request.capacity == 0U ||
      request.source_generation == 0U ||
      request.initial_source_sequence == std::numeric_limits<std::uint64_t>::max() ||
      descriptor.execution_lane != request.execution_lane ||
      descriptor.execution_lane == std::numeric_limits<std::uint32_t>::max()) {
    return false;
  }
  if ((request.kind == RuntimeEventKind::kReadable || request.kind == RuntimeEventKind::kSpin ||
       request.kind == RuntimeEventKind::kCondition) &&
      request.capacity != 1U) {
    return false;
  }
  const bool busy_poll_required =
      request.kind == RuntimeEventKind::kSpin ||
      descriptor.wake_requirement == ReadinessWakeRequirement::kBusyPollRequired;
  if (busy_poll_required && descriptor.wake_mode != WakeMode::kBusyPoll) {
    return false;
  }
  if (request.kind == RuntimeEventKind::kSpin &&
      (descriptor.poll_state == nullptr || descriptor.poll_asserted == nullptr)) {
    return false;
  }
  if (!condition_descriptor_valid(descriptor))
    return false;
  if (descriptor.poll_asserted != nullptr && descriptor.poll_state == nullptr) {
    return false;
  }
  if (descriptor.poll_progress != nullptr &&
      (descriptor.poll_state == nullptr || request.kind != RuntimeEventKind::kDoorbell ||
       descriptor.poll_asserted != nullptr))
    return false;
  if (descriptor.wake != nullptr && descriptor.wake_state == nullptr) {
    return false;
  }
  if (descriptor.publication_wake != nullptr && descriptor.publication_wake_state == nullptr) {
    return false;
  }
  if (descriptor.test_publish_checkpoint != nullptr && descriptor.test_publish_state == nullptr) {
    return false;
  }
  if (descriptor.monitored_health_required) {
    return descriptor.monitored_health_bound &&
           health_disposition_valid(descriptor.monitored_health_disposition);
  }
  return !descriptor.monitored_health_bound &&
         descriptor.monitored_health_disposition == EndpointClockHealthDisposition::kNotApplicable;
}

}  // namespace

struct PhysicalReadinessState {
  struct ConditionOverrunFailure {
    UnsignedMonotonicDuration elapsed{};
    std::chrono::nanoseconds budget{};
    std::uint32_t count{};
    std::uint32_t limit{};
  };

  struct Cell {
    std::atomic<std::size_t> ring_sequence{};
    std::atomic<PhysicalReadinessCellPhase> phase{PhysicalReadinessCellPhase::kFree};
    RuntimeEvent event;
  };

  // Cells contain non-movable atomics and require stable, plan-bounded indices.
  using CellStorage = std::unique_ptr<Cell[]>;  // NOLINT(cppcoreguidelines-avoid-c-arrays)

  explicit PhysicalReadinessState(PhysicalReadinessBindingDescriptor source)
      : descriptor(std::move(source)),
        cells(new Cell[descriptor.request.capacity]),
        source_generation(descriptor.request.source_generation) {
    for (std::size_t index = 0U; index < descriptor.request.capacity; ++index) {
      cells[index].ring_sequence.store(index, std::memory_order_relaxed);
    }
  }

  [[nodiscard]] Error current_terminal_error() const noexcept {
    const auto status = terminal.load(std::memory_order_acquire);
    const auto code = fatal_error.load(std::memory_order_acquire);
    // The winning failure publishes these scalars before kFailed. No formatting or allocation
    // occurs on ordinary samples; allocation failure cannot escape this noexcept error path.
    if (status == PhysicalReadinessTerminal::kFailed && condition_failure && descriptor.condition) {
      try {
        return Error{
            code,
            fmt::format("Condition '{}' exceeded wall-time invocation budget: "
                        "elapsed_ns={}, budget_ns={}, consecutive_overruns={}, limit={}",
                        descriptor.condition->name,
                        std::chrono::duration_cast<std::chrono::duration<std::uint64_t, std::nano>>(
                            condition_failure->elapsed)
                            .count(),
                        condition_failure->budget.count(),
                        condition_failure->count,
                        condition_failure->limit)};
      } catch (...) {
        return Error{code};
      }
    }
    return terminal_error(status, code);
  }

  void notify_wake(bool publication = false) noexcept {
    std::uint64_t epoch = wake_epoch.load(std::memory_order_relaxed);
    while (epoch != std::numeric_limits<std::uint64_t>::max() &&
           !wake_epoch.compare_exchange_weak(
               epoch, epoch + 1U, std::memory_order_release, std::memory_order_relaxed)) {
    }
    if (publication && descriptor.publication_wake != nullptr) {
      descriptor.publication_wake(descriptor.publication_wake_state);
    } else if (descriptor.wake != nullptr) {
      descriptor.wake(descriptor.wake_state);
    }
  }

  void publication_checkpoint(PhysicalReadinessPublicationCheckpoint checkpoint) const noexcept {
    if (descriptor.test_publish_checkpoint != nullptr) {
      descriptor.test_publish_checkpoint(descriptor.test_publish_state, checkpoint);
    }
  }

  [[nodiscard]] ErrorCode enter_publisher(bool control = false) noexcept {
    std::size_t admission = active_publishers.load(std::memory_order_acquire);
    for (;;) {
      if (!control && (admission & kNotificationCutGate) != 0U)
        return ErrorCode::kBackpressured;
      if ((admission & kPublisherCountMask) == kPublisherCountMask)
        return ErrorCode::kResourceExhausted;
      if (active_publishers.compare_exchange_weak(
              admission, admission + 1U, kAdmissionMemoryOrder, std::memory_order_acquire)) {
        return ErrorCode::kSuccess;
      }
    }
  }

  [[nodiscard]] bool notifications_sealed(std::uint64_t generation) const noexcept {
    return descriptor.request.kind == RuntimeEventKind::kNotification &&
           notification_seal_generation.load(kAdmissionMemoryOrder) == generation;
  }

  void leave_publisher() noexcept {
    const auto previous = active_publishers.fetch_sub(1U, std::memory_order_release);
    if ((previous & kPublisherCountMask) == 1U &&
        descriptor.request.kind == RuntimeEventKind::kNotification &&
        ((previous & kNotificationCutGate) != 0U ||
         notifications_sealed(source_generation.load(std::memory_order_acquire)))) {
      // Earlier publication/rejection wakes run while this publisher is still counted. A
      // parked seal/cut waiter also needs the transition that makes drain authoritative.
      notify_wake();
    }
  }

  [[nodiscard]] Error publication_rejection(std::uint64_t expected_generation,
                                            ErrorCode refusal = ErrorCode::kClosed) const noexcept {
    if (source_generation.load(std::memory_order_acquire) != expected_generation)
      return Error{ErrorCode::kStaleEndpoint};
    auto error = current_terminal_error();
    if (error.code != ErrorCode::kSuccess)
      return error;
    // Permanent EOS remains stronger than the reversible admission gate.
    return Error{notifications_sealed(expected_generation) ? ErrorCode::kClosed : refusal};
  }

  [[nodiscard]] expected<void, Error> check_notification_cut(
      std::uint64_t cut_id, std::uint64_t generation) const noexcept {
    if (terminal.load(kAdmissionMemoryOrder) != PhysicalReadinessTerminal::kActive)
      return make_unexpected(current_terminal_error());
    if (source_generation.load(std::memory_order_acquire) != generation)
      return make_unexpected(Error{ErrorCode::kStaleEndpoint});
    publication_checkpoint(PhysicalReadinessPublicationCheckpoint::kNotificationCutValidated);
    if ((active_publishers.load(kAdmissionMemoryOrder) & kNotificationCutGate) == 0U)
      return make_unexpected(Error{ErrorCode::kNotReady});
    const auto current = notification_cut_id.load(std::memory_order_acquire);
    if (current == 0U)
      return make_unexpected(Error{ErrorCode::kNotReady});
    if (current != cut_id)
      return make_unexpected(Error{ErrorCode::kInvalidArgument});
    // An existing-cut retry owns no publisher guard. Its ID snapshot can come from a successor
    // generation; acquire of that ID orders the replacement before this trailing validation.
    if (source_generation.load(std::memory_order_acquire) != generation)
      return make_unexpected(Error{ErrorCode::kStaleEndpoint});
    if (terminal.load(kAdmissionMemoryOrder) != PhysicalReadinessTerminal::kActive)
      return make_unexpected(current_terminal_error());
    return {};
  }

  void clear_notification_cut() noexcept {
    notification_cut_id.store(0U, std::memory_order_release);
    // Preserve controls that entered during Restarting or while release held its guard.
    active_publishers.fetch_and(kPublisherCountMask, kAdmissionMemoryOrder);
  }

  [[nodiscard]] bool release_outstanding_credit() noexcept {
    std::size_t count = outstanding.load(std::memory_order_acquire);
    while (count != 0U) {
      if (outstanding.compare_exchange_weak(
              count, count - 1U, std::memory_order_acq_rel, std::memory_order_acquire)) {
        return true;
      }
    }
    return false;
  }

  [[nodiscard]] bool cancel_credit(Cell& cell, bool include_drained) noexcept {
    auto phase = cell.phase.load(kAdmissionMemoryOrder);
    while (phase == PhysicalReadinessCellPhase::kClaimed ||
           phase == PhysicalReadinessCellPhase::kReady ||
           (include_drained && phase == PhysicalReadinessCellPhase::kDrained)) {
      if (cell.phase.compare_exchange_weak(phase,
                                           PhysicalReadinessCellPhase::kCanceled,
                                           kAdmissionMemoryOrder,
                                           kAdmissionMemoryOrder)) {
        if (!release_outstanding_credit()) {
          fail(ErrorCode::kProtocolError);
        }
        return true;
      }
    }
    return false;
  }

  // Keep admission, bounded-ring publication, and rollback adjacent so each claimed credit has
  // one auditable terminal path.
  // NOLINTNEXTLINE(readability-function-cognitive-complexity)
  [[nodiscard]] expected<std::uint64_t, Error> publish(RuntimeEventKind kind,
                                                       TimePoint reference_time,
                                                       std::uint64_t expected_generation) noexcept {
    if (!reference_time.valid() || reference_time.clock_id != descriptor.request.reference_clock ||
        kind != descriptor.request.kind || expected_generation == 0U) {
      return make_unexpected(Error{ErrorCode::kInvalidArgument});
    }
    if (const auto admitted = enter_publisher(); admitted != ErrorCode::kSuccess) {
      return make_unexpected(publication_rejection(expected_generation, admitted));
    }
    struct PublisherGuard {
      PhysicalReadinessState* state;
      ~PublisherGuard() { state->leave_publisher(); }
    };
    const PublisherGuard publisher_guard{this};
    if (source_generation.load(std::memory_order_acquire) != expected_generation) {
      return make_unexpected(Error{ErrorCode::kStaleEndpoint});
    }
    if (terminal.load(kAdmissionMemoryOrder) != PhysicalReadinessTerminal::kActive) {
      return make_unexpected(current_terminal_error());
    }
    if (notifications_sealed(expected_generation)) {
      return make_unexpected(Error{ErrorCode::kClosed});
    }
    publication_checkpoint(PhysicalReadinessPublicationCheckpoint::kPublisherEntered);

    std::size_t position = enqueue_position.load(std::memory_order_relaxed);
    Cell* cell = nullptr;
    for (;;) {
      if (position == std::numeric_limits<std::size_t>::max() ||
          position > std::numeric_limits<std::uint64_t>::max() -
                         descriptor.request.initial_source_sequence - 1U) {
        fail(ErrorCode::kResourceExhausted);
        return make_unexpected(Error{ErrorCode::kResourceExhausted});
      }
      cell = &cells[position % descriptor.request.capacity];
      const std::size_t sequence = cell->ring_sequence.load(std::memory_order_acquire);
      if (sequence == position) {
        // A one-cell ring publishes the same sequence that the next producer
        // position expects. The phase therefore remains the authoritative
        // accepted-through-retirement credit check for capacity one.
        if (cell->phase.load(std::memory_order_acquire) != PhysicalReadinessCellPhase::kFree) {
          return make_unexpected(Error{ErrorCode::kBackpressured});
        }
        if (enqueue_position.compare_exchange_weak(
                position, position + 1U, std::memory_order_relaxed, std::memory_order_relaxed)) {
          break;
        }
        continue;
      }
      if (sequence < position) {
        return make_unexpected(Error{ErrorCode::kBackpressured});
      }
      position = enqueue_position.load(std::memory_order_relaxed);
    }

    publication_checkpoint(PhysicalReadinessPublicationCheckpoint::kPositionClaimed);
    outstanding.fetch_add(1U, std::memory_order_acq_rel);
    auto free_phase = PhysicalReadinessCellPhase::kFree;
    if (!cell->phase.compare_exchange_strong(free_phase,
                                             PhysicalReadinessCellPhase::kClaimed,
                                             kAdmissionMemoryOrder,
                                             std::memory_order_acquire)) {
      static_cast<void>(release_outstanding_credit());
      cell->phase.store(PhysicalReadinessCellPhase::kCanceled, std::memory_order_relaxed);
      cell->ring_sequence.store(position + 1U, std::memory_order_release);
      fail(ErrorCode::kProtocolError);
      notify_wake();
      return make_unexpected(Error{ErrorCode::kProtocolError});
    }
    publication_checkpoint(PhysicalReadinessPublicationCheckpoint::kCreditReserved);
    if (terminal.load(kAdmissionMemoryOrder) != PhysicalReadinessTerminal::kActive ||
        source_generation.load(std::memory_order_acquire) != expected_generation ||
        notifications_sealed(expected_generation)) {
      static_cast<void>(cancel_credit(*cell, false));
      // Publish the canceled position too: Active drain skips it and preserves ring order.
      cell->ring_sequence.store(position + 1U, std::memory_order_release);
      notify_wake();
      return make_unexpected(publication_rejection(expected_generation));
    }

    const std::uint64_t source_sequence =
        descriptor.request.initial_source_sequence + static_cast<std::uint64_t>(position) + 1U;
    cell->event = RuntimeEvent{
        .kind = kind,
        .source = descriptor.request.source,
        .port = descriptor.request.port,
        .source_decision_time = reference_time,
        .reference_time = reference_time,
        .source_generation = expected_generation,
        .source_sequence = source_sequence,
    };
    auto claimed = PhysicalReadinessCellPhase::kClaimed;
    if (!cell->phase.compare_exchange_strong(claimed,
                                             PhysicalReadinessCellPhase::kReady,
                                             kAdmissionMemoryOrder,
                                             std::memory_order_acquire)) {
      cell->ring_sequence.store(position + 1U, std::memory_order_release);
      notify_wake();
      return make_unexpected(current_terminal_error());
    }
    publication_checkpoint(PhysicalReadinessPublicationCheckpoint::kReadyPublished);
    // This final seq_cst seal load is the notification admission cut. A pre-cut success owns
    // its prefix credit even when ring publication follows seal_notifications() returning.
    if (terminal.load(kAdmissionMemoryOrder) != PhysicalReadinessTerminal::kActive ||
        source_generation.load(std::memory_order_acquire) != expected_generation ||
        notifications_sealed(expected_generation)) {
      static_cast<void>(cancel_credit(*cell, false));
      // Publish the canceled position too: Active drain skips it and preserves ring order.
      cell->ring_sequence.store(position + 1U, std::memory_order_release);
      notify_wake();
      return make_unexpected(publication_rejection(expected_generation));
    }
    cell->ring_sequence.store(position + 1U, std::memory_order_release);
    notify_wake(true);
    return source_sequence;
  }

  [[nodiscard]] expected<void, Error> observe_readable(bool readable, TimePoint observed_at,
                                                       std::uint64_t expected_generation) noexcept {
    if (source_generation.load(std::memory_order_acquire) != expected_generation) {
      return make_unexpected(Error{ErrorCode::kStaleEndpoint});
    }
    if (terminal.load(std::memory_order_acquire) != PhysicalReadinessTerminal::kActive) {
      return make_unexpected(current_terminal_error());
    }
    readable_level.store(readable, std::memory_order_release);
    if (!readable) {
      return {};
    }
    bool expected = false;
    if (!readable_outstanding.compare_exchange_strong(
            expected, true, std::memory_order_acq_rel, std::memory_order_acquire)) {
      return {};
    }
    auto published = publish(RuntimeEventKind::kReadable, observed_at, expected_generation);
    if (!published) {
      readable_outstanding.store(false, std::memory_order_release);
      return make_unexpected(std::move(published.error()));
    }
    return {};
  }

  [[nodiscard]] std::chrono::steady_clock::time_point monotonic_now() const noexcept {
    return descriptor.monotonic_now != nullptr
               ? descriptor.monotonic_now(descriptor.monotonic_state)
               : std::chrono::steady_clock::now();
  }

  [[nodiscard]] expected<void, Error> observe_spin(bool asserted, TimePoint observed_at,
                                                   std::uint64_t expected_generation) noexcept {
    if (source_generation.load(std::memory_order_acquire) != expected_generation) {
      return make_unexpected(Error{ErrorCode::kStaleEndpoint});
    }
    if (terminal.load(std::memory_order_acquire) != PhysicalReadinessTerminal::kActive) {
      return make_unexpected(current_terminal_error());
    }
    if (!asserted) {
      spin_asserted.store(false, std::memory_order_release);
      spin_armed.store(true, std::memory_order_release);
      return {};
    }
    if (spin_asserted.exchange(true, std::memory_order_acq_rel)) {
      return {};
    }
    bool armed = true;
    if (!spin_armed.compare_exchange_strong(
            armed, false, std::memory_order_acq_rel, std::memory_order_acquire)) {
      return {};
    }
    auto published = publish(RuntimeEventKind::kSpin, observed_at, expected_generation);
    if (!published) {
      // Preserve a retryable unaccepted edge under finite backpressure.
      spin_asserted.store(false, std::memory_order_release);
      spin_armed.store(true, std::memory_order_release);
      return make_unexpected(std::move(published.error()));
    }
    return {};
  }

  [[nodiscard]] expected<void, Error> publish_condition_pending(
      TimePoint observed_at, std::uint64_t expected_generation) noexcept {
    if (!condition_pending || outstanding.load(std::memory_order_acquire) != 0U)
      return {};
    auto published =
        publish(RuntimeEventKind::kCondition, condition_pending_time, expected_generation);
    if (!published) {
      if (published.error().code == ErrorCode::kBackpressured)
        return {};
      return make_unexpected(std::move(published.error()));
    }
    condition_pending = false;
    return {};
  }

  [[nodiscard]] expected<void, Error> poll_condition(TimePoint observed_at,
                                                     std::uint64_t expected_generation) noexcept {
    if (terminal.load(std::memory_order_acquire) != PhysicalReadinessTerminal::kActive)
      return make_unexpected(current_terminal_error());
    auto pending = publish_condition_pending(observed_at, expected_generation);
    if (!pending)
      return pending;
    // Factory admission calls descriptor_valid before constructing this private state;
    // every Condition source has an immutable record throughout its run generation.
    assert(descriptor.condition.has_value());
    // NOLINTNEXTLINE(bugprone-unchecked-optional-access)
    const auto& condition = *descriptor.condition;
    if (condition.firing == ConditionFiring::kLevelTriggered &&
        outstanding.load(std::memory_order_acquire) != 0U)
      return {};
    const auto before = monotonic_now();
    if (condition_next_sample && before < *condition_next_sample)
      return {};
    expected<std::optional<bool>, Error> observation;
    if (descriptor.poll_condition != nullptr) {
      observation = descriptor.poll_condition(descriptor.poll_state);
    } else {
      auto value = descriptor.poll_asserted(descriptor.poll_state);
      if (!value) {
        observation = make_unexpected(std::move(value.error()));
      } else {
        observation = std::optional<bool>{*value};
      }
    }
    const auto after = monotonic_now();
    if (!observation) {
      fail(observation.error().code);
      return make_unexpected(std::move(observation.error()));
    }
    condition_observation_pending = !observation->has_value();
    if (condition_observation_pending) {
      // A native CUDA event has no wake descriptor. Revisit its completion within the declared
      // poll period for sub-ms sampling, capped at 1 ms for longer periods. Completion polling
      // adds at most min(poll_period, 1 ms) before the next sampling interval starts.
      if (descriptor.wake_mode != WakeMode::kBusyPoll && condition.options.poll_period) {
        const auto maximum = std::chrono::steady_clock::time_point::max();
        const auto period =
            std::min(std::chrono::duration_cast<MonotonicDuration>(*condition.options.poll_period),
                     std::chrono::duration_cast<MonotonicDuration>(std::chrono::milliseconds{1}));
        condition_next_sample = after > maximum - period ? maximum : after + period;
      }
      return {};
    }
    const bool value = **observation;
    const auto elapsed = monotonic_elapsed(before, after);
    if (!condition.cuda_kernel && elapsed > std::chrono::duration_cast<UnsignedMonotonicDuration>(
                                                condition.options.invocation_budget)) {
      if (++condition_overruns >= condition.options.max_consecutive_overruns) {
        static_cast<void>(
            try_fail(ErrorCode::kTimeout,
                     ConditionOverrunFailure{elapsed,
                                             condition.options.invocation_budget,
                                             condition_overruns,
                                             condition.options.max_consecutive_overruns}));
        return make_unexpected(current_terminal_error());
      }
    } else {
      condition_overruns = 0U;
    }
    if (descriptor.wake_mode != WakeMode::kBusyPoll && condition.options.poll_period) {
      // The first start anchors the grid. Later samples advance from the previous grid point,
      // skipping all slots through completion rather than replaying missed samples.
      const auto maximum = std::chrono::steady_clock::time_point::max();
      if (after == maximum) {
        fail(ErrorCode::kResourceExhausted);
        return make_unexpected(current_terminal_error());
      }
      const auto period =
          std::chrono::duration_cast<MonotonicDuration>(*condition.options.poll_period);
      const auto period_count = static_cast<UnsignedMonotonicRep>(period.count());
      const auto phase = condition.cuda_kernel ? after : condition_next_sample.value_or(before);
      const auto delta = monotonic_elapsed(phase, after).count();
      const auto remaining = period_count - delta % period_count;
      const MonotonicDuration offset{static_cast<MonotonicDuration::rep>(remaining)};
      // Preserve the existing near-limit clamp as the sole grid exception. A sample at that
      // maximum fails above instead of leaving an eternally due deadline.
      condition_next_sample = after > maximum - offset ? maximum : after + offset;
    }
    if (value && !condition_pending &&
        (condition.firing == ConditionFiring::kLevelTriggered || !condition_previous)) {
      condition_pending = true;
      condition_pending_time = observed_at;
    }
    condition_previous = value;
    return publish_condition_pending(observed_at, expected_generation);
  }

  [[nodiscard]] expected<PhysicalDoorbellAcceptance, Error> ring_doorbell(
      std::uint64_t token, TimePoint accepted_at, std::uint64_t expected_generation) noexcept;

  [[nodiscard]] expected<void, Error> publish_doorbell_pending(
      std::uint64_t expected_generation) noexcept {
    if (doorbell_pending == 0U)
      return {};
    auto result = ring_doorbell(doorbell_pending, doorbell_pending_time, expected_generation);
    if (!result) {
      if (result.error().code == ErrorCode::kBackpressured)
        return {};
      return make_unexpected(std::move(result.error()));
    }
    doorbell_pending = 0U;
    return {};
  }

  [[nodiscard]] expected<void, Error> poll_doorbell(TimePoint observed_at,
                                                    std::uint64_t expected_generation) noexcept {
    if (descriptor.poll_progress == nullptr)
      return {};
    auto pending = publish_doorbell_pending(expected_generation);
    if (!pending)
      return pending;
    auto observed = descriptor.poll_progress(descriptor.poll_state);
    if (!observed) {
      fail(observed.error().code);
      return make_unexpected(std::move(observed.error()));
    }
    if (*observed == 0U)
      return {};
    if (*observed < doorbell_observed) {
      fail(ErrorCode::kProtocolError);
      return make_unexpected(Error{ErrorCode::kProtocolError});
    }
    if (*observed > doorbell_observed) {
      doorbell_observed = *observed;
      doorbell_pending = *observed;
      doorbell_pending_time = observed_at;
    }
    return publish_doorbell_pending(expected_generation);
  }

  [[nodiscard]] expected<void, Error> poll(TimePoint observed_at, std::uint64_t expected_generation,
                                           ReadinessErrorOrigin* error_origin = nullptr) noexcept {
    if (!observed_at.valid() || observed_at.clock_id != descriptor.request.reference_clock) {
      return make_unexpected(Error{ErrorCode::kInvalidArgument});
    }
    if (source_generation.load(std::memory_order_acquire) != expected_generation) {
      return make_unexpected(Error{ErrorCode::kStaleEndpoint});
    }
    const auto status = terminal.load(std::memory_order_acquire);
    if (status != PhysicalReadinessTerminal::kActive) {
      if (status == PhysicalReadinessTerminal::kFailed) {
        if (error_origin != nullptr)
          *error_origin = ReadinessErrorOrigin::kTerminalFailure;
        observe_terminal_for_test(RuntimeCallbackFailureTestControl::ObservationSite::kPoll);
      }
      return make_unexpected(current_terminal_error());
    }
    const RuntimeEventKind kind = descriptor.request.kind;
    if (kind == RuntimeEventKind::kDoorbell)
      return poll_doorbell(observed_at, expected_generation);
    if (kind == RuntimeEventKind::kCondition)
      return poll_condition(observed_at, expected_generation);
    if (kind != RuntimeEventKind::kReadable && kind != RuntimeEventKind::kSpin) {
      return {};
    }
    if (descriptor.poll_asserted == nullptr) {
      // A readable source may be driven exclusively by its event callback.
      if (kind == RuntimeEventKind::kReadable) {
        return {};
      }
      return make_unexpected(Error{ErrorCode::kNotSupported});
    }
    auto observed = descriptor.poll_asserted(descriptor.poll_state);
    if (!observed) {
      fail(observed.error().code);
      return make_unexpected(std::move(observed.error()));
    }
    return kind == RuntimeEventKind::kSpin
               ? observe_spin(*observed, observed_at, expected_generation)
               : observe_readable(*observed, observed_at, expected_generation);
  }

  void observe_terminal_for_test(RuntimeCallbackFailureTestControl::ObservationSite site) {
    if (descriptor.test_callback_failure_control != nullptr)
      descriptor.test_callback_failure_control->terminal_observed(
          descriptor.request.source, source_generation.load(std::memory_order_acquire), site);
  }

  [[nodiscard]] expected<std::size_t, Error> drain(
      std::span<RuntimeEvent> destination, ReadinessErrorOrigin* error_origin = nullptr) noexcept {
    if (terminal.load(std::memory_order_acquire) == PhysicalReadinessTerminal::kFailed) {
      if (error_origin != nullptr)
        *error_origin = ReadinessErrorOrigin::kTerminalFailure;
      observe_terminal_for_test(RuntimeCallbackFailureTestControl::ObservationSite::kDrain);
      cancel_ready();
      return make_unexpected(current_terminal_error());
    }
    if (terminal.load(std::memory_order_acquire) != PhysicalReadinessTerminal::kActive) {
      cancel_ready();
      return std::size_t{0U};
    }

    std::size_t count = 0U;
    while (count < destination.size()) {
      const std::size_t position = dequeue_position.load(std::memory_order_relaxed);
      Cell& cell = cells[position % descriptor.request.capacity];
      if (cell.ring_sequence.load(std::memory_order_acquire) != position + 1U) {
        break;
      }
      auto expected = PhysicalReadinessCellPhase::kReady;
      if (cell.phase.compare_exchange_strong(expected,
                                             PhysicalReadinessCellPhase::kDrained,
                                             std::memory_order_acq_rel,
                                             std::memory_order_acquire)) {
        destination[count++] = cell.event;
      } else if (expected == PhysicalReadinessCellPhase::kCanceled) {
        auto canceled = PhysicalReadinessCellPhase::kCanceled;
        if (!cell.phase.compare_exchange_strong(canceled,
                                                PhysicalReadinessCellPhase::kFree,
                                                std::memory_order_acq_rel,
                                                std::memory_order_acquire)) {
          return make_unexpected(Error{ErrorCode::kProtocolError});
        }
        cell.ring_sequence.store(position + descriptor.request.capacity, std::memory_order_release);
      } else {
        return make_unexpected(Error{ErrorCode::kProtocolError});
      }
      dequeue_position.store(position + 1U, std::memory_order_relaxed);
    }
    return count;
  }

  [[nodiscard]] expected<void, Error> retire(std::uint64_t source_sequence,
                                             std::uint64_t expected_generation) noexcept {
    if (source_generation.load(std::memory_order_acquire) != expected_generation) {
      return make_unexpected(Error{ErrorCode::kStaleEndpoint});
    }
    if (source_sequence <= descriptor.request.initial_source_sequence) {
      return make_unexpected(Error{ErrorCode::kStaleEndpoint});
    }
    const std::uint64_t relative =
        source_sequence - descriptor.request.initial_source_sequence - 1U;
    if (relative > std::numeric_limits<std::size_t>::max()) {
      return make_unexpected(Error{ErrorCode::kStaleEndpoint});
    }
    const std::size_t position = static_cast<std::size_t>(relative);
    Cell& cell = cells[position % descriptor.request.capacity];
    if (cell.event.source_generation != expected_generation ||
        cell.event.source_sequence != source_sequence) {
      return make_unexpected(Error{ErrorCode::kStaleEndpoint});
    }
    auto expected = PhysicalReadinessCellPhase::kDrained;
    if (!cell.phase.compare_exchange_strong(expected,
                                            PhysicalReadinessCellPhase::kReleasing,
                                            std::memory_order_acq_rel,
                                            std::memory_order_acquire)) {
      return make_unexpected(Error{ErrorCode::kStaleEndpoint});
    }
    // Invalidate before returned credit is visible. This epoch is not a retirement-completion
    // fence: ring phase and credit retain their existing release/acquire ownership protocol.
    if (descriptor.native_descriptor_wait) {
      advance_native_wait_epoch(retirement_epoch);
    }
    cell.ring_sequence.store(position + descriptor.request.capacity, std::memory_order_release);
    if (!release_outstanding_credit()) {
      fail(ErrorCode::kProtocolError);
      return make_unexpected(Error{ErrorCode::kProtocolError});
    }
    // Publish the reusable phase only after the ring handoff and credit return. In a one-cell
    // ring, the old ready sequence is also the next producer sequence, so releasing kFree first
    // would let a new publication race and have its final sequence overwritten here.
    cell.phase.store(PhysicalReadinessCellPhase::kFree, std::memory_order_release);
    if (descriptor.request.kind == RuntimeEventKind::kNotification &&
        (notifications_sealed(expected_generation) ||
         (active_publishers.load(kAdmissionMemoryOrder) & kNotificationCutGate) != 0U) &&
        outstanding.load(std::memory_order_acquire) == 0U) {
      notify_wake();
    }
    if (descriptor.request.kind == RuntimeEventKind::kReadable) {
      readable_outstanding.store(false, std::memory_order_release);
      if (readable_level.load(std::memory_order_acquire)) {
        notify_wake();
      }
    }
    return {};
  }

  void cancel_ready() noexcept {
    for (std::size_t index = 0U; index < descriptor.request.capacity; ++index) {
      static_cast<void>(cancel_credit(cells[index], false));
    }
  }

  void cancel_all_credits() noexcept {
    for (std::size_t index = 0U; index < descriptor.request.capacity; ++index) {
      static_cast<void>(cancel_credit(cells[index], true));
    }
    readable_outstanding.store(false, std::memory_order_release);
  }

  [[nodiscard]] bool try_fail(
      ErrorCode error,
      std::optional<ConditionOverrunFailure> condition_detail = std::nullopt) noexcept {
    auto expected = PhysicalReadinessTerminal::kActive;
    // One terminal CAS owns both admission and the error value. A transient closed state keeps
    // losing failures/close/restart from replacing the winning cause before it is published.
    if (!terminal.compare_exchange_strong(expected,
                                          PhysicalReadinessTerminal::kFailing,
                                          kAdmissionMemoryOrder,
                                          std::memory_order_acquire))
      return false;
    fatal_error.store(error == ErrorCode::kSuccess ? ErrorCode::kFailure : error,
                      std::memory_order_relaxed);
    condition_failure = condition_detail;
    terminal.store(PhysicalReadinessTerminal::kFailed, std::memory_order_release);
    cancel_ready();
    notify_wake();
    return true;
  }

  void transition(PhysicalReadinessTerminal next, ErrorCode error = ErrorCode::kSuccess) noexcept {
    if (next == PhysicalReadinessTerminal::kFailed) {
      static_cast<void>(try_fail(error));
      return;
    }
    auto expected = PhysicalReadinessTerminal::kActive;
    if (terminal.compare_exchange_strong(
            expected, next, kAdmissionMemoryOrder, std::memory_order_acquire)) {
      cancel_ready();
      notify_wake();
    }
  }

  void fail(ErrorCode error) noexcept { transition(PhysicalReadinessTerminal::kFailed, error); }

  [[nodiscard]] expected<std::uint64_t, Error> advance_generation() noexcept {
    auto expected_terminal = PhysicalReadinessTerminal::kActive;
    if (!terminal.compare_exchange_strong(expected_terminal,
                                          PhysicalReadinessTerminal::kRestarting,
                                          kAdmissionMemoryOrder,
                                          std::memory_order_acquire)) {
      return make_unexpected(current_terminal_error());
    }
    const auto restore_active = [this]() noexcept {
      terminal.store(PhysicalReadinessTerminal::kActive, std::memory_order_release);
    };
    if ((active_publishers.load(kAdmissionMemoryOrder) & kPublisherCountMask) != 0U ||
        outstanding.load(std::memory_order_acquire) != 0U ||
        enqueue_position.load(std::memory_order_acquire) !=
            dequeue_position.load(std::memory_order_acquire)) {
      restore_active();
      return make_unexpected(Error{ErrorCode::kNotReady});
    }
    for (std::size_t index = 0U; index < descriptor.request.capacity; ++index) {
      if (cells[index].phase.load(std::memory_order_acquire) != PhysicalReadinessCellPhase::kFree) {
        restore_active();
        return make_unexpected(Error{ErrorCode::kNotReady});
      }
    }
    if (doorbell_serial.test_and_set(std::memory_order_acquire)) {
      restore_active();
      return make_unexpected(Error{ErrorCode::kNotReady});
    }
    const std::uint64_t previous = source_generation.load(std::memory_order_relaxed);
    if (previous == std::numeric_limits<std::uint64_t>::max()) {
      doorbell_serial.clear(std::memory_order_release);
      fatal_error.store(ErrorCode::kResourceExhausted, std::memory_order_release);
      terminal.store(PhysicalReadinessTerminal::kFailed, std::memory_order_release);
      notify_wake();
      return make_unexpected(Error{ErrorCode::kResourceExhausted});
    }
    enqueue_position.store(0U, std::memory_order_relaxed);
    dequeue_position.store(0U, std::memory_order_relaxed);
    for (std::size_t index = 0U; index < descriptor.request.capacity; ++index) {
      cells[index].event = RuntimeEvent{};
      cells[index].ring_sequence.store(index, std::memory_order_relaxed);
    }
    readable_level.store(false, std::memory_order_relaxed);
    readable_outstanding.store(false, std::memory_order_relaxed);
    spin_asserted.store(false, std::memory_order_relaxed);
    spin_armed.store(true, std::memory_order_relaxed);
    condition_previous = false;
    condition_observation_pending = false;
    condition_pending = false;
    condition_overruns = 0U;
    condition_next_sample.reset();
    doorbell_watermark = 0U;
    doorbell_observed = 0U;
    doorbell_pending = 0U;
    // Failed/reverted restart paths above preserve the old cut. Only committed replacement
    // consumes its capability; terminal remains Restarting until old admission is discarded.
    source_generation.store(previous + 1U, std::memory_order_release);
    clear_notification_cut();
    doorbell_serial.clear(std::memory_order_release);
    terminal.store(PhysicalReadinessTerminal::kActive, std::memory_order_release);
    notify_wake();
    return previous + 1U;
  }

  PhysicalReadinessBindingDescriptor descriptor;
  CellStorage cells;
  std::atomic<std::size_t> enqueue_position{};
  std::atomic<std::size_t> dequeue_position{};
  // High bit: reversible notification gate. Low bits: admitted publishers/control guards.
  std::atomic<std::size_t> active_publishers{};
  std::atomic<std::uint64_t> notification_cut_id{};
  std::atomic<std::size_t> outstanding{};
  std::atomic<std::uint64_t> wake_epoch{};
  std::atomic<PhysicalReadinessTerminal> terminal{PhysicalReadinessTerminal::kActive};
  std::atomic<ErrorCode> fatal_error{ErrorCode::kSuccess};
  // Written only by the winning failure; immutable after its terminal release publication.
  std::optional<ConditionOverrunFailure> condition_failure;
  std::atomic<std::uint64_t> source_generation{};
  // A generation stamp needs no reopening/reset path when ordinary restart advances generation.
  std::atomic<std::uint64_t> notification_seal_generation{};
  // Only native descriptor sources update this; private controls may retire off-owner.
  std::atomic<std::uint64_t> retirement_epoch{1U};
  std::atomic_bool bound{};

  std::atomic_bool readable_level{};
  std::atomic_bool readable_outstanding{};
  std::atomic_bool spin_asserted{};
  std::atomic_bool spin_armed{true};
  // Condition fields are touched only by the owning partition or quiescent lifecycle boundary.
  bool condition_previous{};
  bool condition_observation_pending{};
  bool condition_pending{};
  TimePoint condition_pending_time;
  std::uint32_t condition_overruns{};
  std::optional<std::chrono::steady_clock::time_point> condition_next_sample;
  std::atomic_flag doorbell_serial = ATOMIC_FLAG_INIT;
  std::uint64_t doorbell_watermark{};
  // Native progress is confined to the owner partition and its quiescent lifecycle boundary.
  std::uint64_t doorbell_observed{};
  std::uint64_t doorbell_pending{};
  TimePoint doorbell_pending_time;
};

namespace {

class PhysicalReadinessPortBinding final : public PortBinding {
 public:
  explicit PhysicalReadinessPortBinding(std::shared_ptr<PhysicalReadinessState> state)
      : state_(std::move(state)) {}

  ~PhysicalReadinessPortBinding() override {
    if (state_ != nullptr) {
      state_->transition(PhysicalReadinessTerminal::kClosed);
    }
  }

  [[nodiscard]] expected<void, Error> poll(
      TimePoint observed_at, detail::ReadinessErrorOrigin* error_origin) noexcept override {
    const auto terminal = state_->terminal.load(std::memory_order_acquire);
    if (terminal == PhysicalReadinessTerminal::kClosed ||
        terminal == PhysicalReadinessTerminal::kStale)
      return {};
    return state_->poll(
        observed_at, state_->source_generation.load(std::memory_order_acquire), error_origin);
  }

  [[nodiscard]] expected<void, Error> poll_health(
      ReadinessErrorOrigin* error_origin) noexcept override {
    const auto terminal = state_->terminal.load(std::memory_order_acquire);
    if (terminal == PhysicalReadinessTerminal::kFailed) {
      if (error_origin != nullptr)
        *error_origin = ReadinessErrorOrigin::kTerminalFailure;
      return make_unexpected(state_->current_terminal_error());
    }
    if (terminal != PhysicalReadinessTerminal::kActive || state_->descriptor.poll_health == nullptr)
      return {};
    auto health = state_->descriptor.poll_health(state_->descriptor.poll_state);
    if (!health)
      state_->fail(health.error().code);
    return health;
  }

  [[nodiscard]] std::optional<PortBindingPollTarget> poll_target() const noexcept override {
    const auto& descriptor = state_->descriptor;
    const bool boolean =
        (descriptor.request.kind == RuntimeEventKind::kReadable ||
         descriptor.request.kind == RuntimeEventKind::kSpin ||
         descriptor.request.kind == RuntimeEventKind::kCondition) &&
        (descriptor.poll_asserted != nullptr || descriptor.poll_condition != nullptr);
    const bool progress = descriptor.request.kind == RuntimeEventKind::kDoorbell &&
                          descriptor.poll_progress != nullptr;
    if (!boolean && !progress) {
      return std::nullopt;
    }
    return PortBindingPollTarget{
        .execution_lane = descriptor.execution_lane,
        .reference_clock = descriptor.request.reference_clock,
        .busy_poll = descriptor.wake_mode == WakeMode::kBusyPoll,
    };
  }

  [[nodiscard]] std::optional<std::chrono::steady_clock::time_point> next_monotonic_wake()
      const noexcept override {
    const auto& condition = state_->descriptor.condition;
    if (!condition || !condition->options.poll_period ||
        state_->descriptor.wake_mode == WakeMode::kBusyPoll ||
        state_->terminal.load(std::memory_order_acquire) != PhysicalReadinessTerminal::kActive ||
        state_->outstanding.load(std::memory_order_acquire) != 0U)
      return std::nullopt;
    return state_->condition_next_sample.value_or(std::chrono::steady_clock::time_point{});
  }

  [[nodiscard]] bool uses_native_descriptor_wait() const noexcept override {
    return state_->descriptor.native_descriptor_wait;
  }

  [[nodiscard]] int wait_descriptor() const noexcept override {
    const auto& descriptor = state_->descriptor;
    if (descriptor.wait_descriptor == nullptr ||
        state_->terminal.load(std::memory_order_acquire) != PhysicalReadinessTerminal::kActive ||
        state_->outstanding.load(std::memory_order_acquire) >= descriptor.request.capacity) {
      return -1;
    }
    return descriptor.wait_descriptor(descriptor.poll_state);
  }

  [[nodiscard]] NativeReadinessWaitIdentity native_wait_identity() const noexcept override {
    const auto& descriptor = state_->descriptor;
    const auto before = state_->retirement_epoch.load(std::memory_order_relaxed);
    const int fd = wait_descriptor();
    const auto installation = descriptor.wait_installation_epoch != nullptr
                                  ? descriptor.wait_installation_epoch(descriptor.poll_state)
                                  : 0U;
    const auto generation = state_->source_generation.load(std::memory_order_acquire);
    const auto after = state_->retirement_epoch.load(std::memory_order_relaxed);
    // Pending Doorbell progress is owner-confined local work. A quiet descriptor says nothing
    // about this already-observed token, which must be republished after credit returns.
    const bool reusable =
        descriptor.native_descriptor_wait && before == after && state_->doorbell_pending == 0U;
    return {.descriptor = fd,
            .source_generation = generation,
            .retirement_epoch = reusable ? after : 0U,
            .installation_epoch = installation};
  }

  [[nodiscard]] SourceId source() const noexcept override {
    return state_->descriptor.request.source;
  }

  [[nodiscard]] expected<void, Error> retire(std::uint64_t source_sequence) noexcept override {
    return state_->retire(source_sequence,
                          state_->source_generation.load(std::memory_order_acquire));
  }

  void cancel() noexcept override {
    state_->transition(PhysicalReadinessTerminal::kClosed);
    state_->cancel_all_credits();
  }

  [[nodiscard]] expected<std::uint64_t, Error> advance_source_generation() noexcept override {
    return state_->advance_generation();
  }

  [[nodiscard]] expected<std::size_t, Error> drain(
      std::span<RuntimeEvent> destination,
      detail::ReadinessErrorOrigin* error_origin) noexcept override {
    return state_->drain(destination, error_origin);
  }

  [[nodiscard]] std::size_t capacity() const noexcept override {
    return state_->descriptor.request.capacity;
  }

  [[nodiscard]] bool closed() const noexcept override {
    return state_->terminal.load(std::memory_order_acquire) != PhysicalReadinessTerminal::kActive;
  }

  [[nodiscard]] expected<void, Error> terminal_status() const noexcept override {
    if (state_->terminal.load(std::memory_order_acquire) == PhysicalReadinessTerminal::kFailed) {
      state_->observe_terminal_for_test(
          RuntimeCallbackFailureTestControl::ObservationSite::kTerminalStatus);
      return make_unexpected(state_->current_terminal_error());
    }
    return {};
  }

  // Every publication and terminal transition notifies the owner's wake; polled readable and spin
  // sources do not.
  [[nodiscard]] bool progress_announced() const noexcept override {
    return !poll_target().has_value();
  }

 private:
  std::shared_ptr<PhysicalReadinessState> state_;
};

class DoorbellSerialGuard {
 public:
  explicit DoorbellSerialGuard(std::atomic_flag& flag) noexcept : flag_(&flag) {}
  DoorbellSerialGuard(const DoorbellSerialGuard&) = delete;
  DoorbellSerialGuard& operator=(const DoorbellSerialGuard&) = delete;
  ~DoorbellSerialGuard() { flag_->clear(std::memory_order_release); }

 private:
  std::atomic_flag* flag_;
};

}  // namespace

PhysicalReadinessControl::PhysicalReadinessControl(std::shared_ptr<PhysicalReadinessState> state,
                                                   PlanGenerationId plan_generation,
                                                   RunGenerationId run_generation,
                                                   std::uint64_t source_generation) noexcept
    : state_(std::move(state)),
      plan_generation_(plan_generation),
      run_generation_(run_generation),
      source_generation_(source_generation) {}

PhysicalReadinessFailureSnapshot PhysicalReadinessControl::failure_snapshot() const noexcept {
  if (!state_)
    return {};
  const auto terminal = state_->terminal.load(std::memory_order_acquire);
  // An accepted Failed state cannot advance. After callback drain this captures the actual
  // physical winner even when a failed restart advanced only the coordinator's generation.
  return {.generation = state_->source_generation.load(std::memory_order_acquire),
          .code = terminal == PhysicalReadinessTerminal::kFailed
                      ? state_->fatal_error.load(std::memory_order_acquire)
                      : ErrorCode::kSuccess,
          .terminal = terminal == PhysicalReadinessTerminal::kClosed ||
                      terminal == PhysicalReadinessTerminal::kFailed};
}

expected<std::shared_ptr<PhysicalReadinessState>, Error> PhysicalReadinessControl::checked_state(
    RuntimeEventKind expected_kind) const noexcept {
  if (state_ == nullptr) {
    return make_unexpected(Error{ErrorCode::kInvalidArgument});
  }
  if (plan_generation_ != state_->descriptor.request.plan_generation ||
      run_generation_ != state_->descriptor.request.run_generation ||
      source_generation_ != state_->source_generation.load(std::memory_order_acquire)) {
    return make_unexpected(Error{ErrorCode::kStaleEndpoint});
  }
  if (state_->descriptor.request.kind != expected_kind) {
    return make_unexpected(Error{ErrorCode::kInvalidArgument});
  }
  return state_;
}

expected<void, Error> PhysicalReadinessControl::observe_readable(
    bool readable, TimePoint observed_at) const noexcept {
  auto checked = checked_state(RuntimeEventKind::kReadable);
  if (!checked) {
    return make_unexpected(std::move(checked.error()));
  }
  auto& state = **checked;
  return state.observe_readable(readable, observed_at, source_generation_);
}

expected<void, Error> PhysicalReadinessControl::post_notification(
    TimePoint accepted_at) const noexcept {
  auto checked = checked_state(RuntimeEventKind::kNotification);
  if (!checked) {
    return make_unexpected(std::move(checked.error()));
  }
  auto published =
      (*checked)->publish(RuntimeEventKind::kNotification, accepted_at, source_generation_);
  if (!published) {
    return make_unexpected(std::move(published.error()));
  }
  return {};
}

expected<void, Error> PhysicalReadinessControl::seal_notifications() const noexcept {
  auto checked = checked_state(RuntimeEventKind::kNotification);
  if (!checked)
    return make_unexpected(checked.error());
  auto& state = **checked;
  if (const auto admitted = state.enter_publisher(true); admitted != ErrorCode::kSuccess)
    return make_unexpected(Error{admitted});
  struct AdmissionGuard {
    PhysicalReadinessState& state;
    ~AdmissionGuard() { state.leave_publisher(); }
  };
  const AdmissionGuard guard{state};
  // Match try_fail's publisher/restart handshake: read terminal before generation. Restart
  // either sees this admission and refuses advancement, or this call sees its transition.
  if (state.terminal.load(kAdmissionMemoryOrder) != PhysicalReadinessTerminal::kActive)
    return make_unexpected(state.current_terminal_error());
  if (state.source_generation.load(std::memory_order_acquire) != source_generation_)
    return make_unexpected(Error{ErrorCode::kStaleEndpoint});
  const auto previous =
      state.notification_seal_generation.exchange(source_generation_, kAdmissionMemoryOrder);
  if (state.terminal.load(kAdmissionMemoryOrder) != PhysicalReadinessTerminal::kActive)
    return make_unexpected(state.current_terminal_error());
  if (previous != source_generation_)
    state.notify_wake();
  return {};
}

expected<bool, Error> PhysicalReadinessControl::notifications_drained() const noexcept {
  auto checked = checked_state(RuntimeEventKind::kNotification);
  if (!checked)
    return make_unexpected(checked.error());
  const auto& state = **checked;
  if (state.terminal.load(kAdmissionMemoryOrder) != PhysicalReadinessTerminal::kActive)
    return make_unexpected(state.current_terminal_error());
  if (!state.notifications_sealed(source_generation_))
    return make_unexpected(Error{ErrorCode::kNotReady});
  // Admission first: outstanding read before this could miss a pre-cut publisher adding its
  // credit and exiting between the two reads. No post-cut publisher can accept a new witness.
  const bool drained =
      (state.active_publishers.load(kAdmissionMemoryOrder) & kPublisherCountMask) == 0U &&
      state.outstanding.load(std::memory_order_acquire) == 0U;
  if (state.source_generation.load(std::memory_order_acquire) != source_generation_)
    return make_unexpected(Error{ErrorCode::kStaleEndpoint});
  if (state.terminal.load(kAdmissionMemoryOrder) != PhysicalReadinessTerminal::kActive)
    return make_unexpected(state.current_terminal_error());
  return drained;
}

expected<void, Error> PhysicalReadinessControl::cut_notifications(std::uint64_t cut_id) noexcept {
  if (cut_id == 0U)
    return make_unexpected(Error{ErrorCode::kInvalidArgument});
  auto checked = checked_state(RuntimeEventKind::kNotification);
  if (!checked)
    return make_unexpected(checked.error());
  auto& state = **checked;
  if (state.terminal.load(kAdmissionMemoryOrder) != PhysicalReadinessTerminal::kActive)
    return make_unexpected(state.current_terminal_error());
  if (state.notifications_sealed(source_generation_))
    return make_unexpected(Error{ErrorCode::kClosed});
  std::size_t empty = 0U;
  // One CAS installs the gate and a temporary control guard together. A failed attempt neither
  // waits for a publisher nor changes its authority. The guard also fences generation advance.
  if (!state.active_publishers.compare_exchange_strong(
          empty, kNotificationCutGate | 1U, kAdmissionMemoryOrder, std::memory_order_acquire)) {
    if (state.terminal.load(kAdmissionMemoryOrder) != PhysicalReadinessTerminal::kActive)
      return make_unexpected(state.current_terminal_error());
    if (state.source_generation.load(std::memory_order_acquire) != source_generation_)
      return make_unexpected(Error{ErrorCode::kStaleEndpoint});
    if (state.notifications_sealed(source_generation_))
      return make_unexpected(Error{ErrorCode::kClosed});
    if ((empty & kNotificationCutGate) == 0U)
      return make_unexpected(Error{ErrorCode::kNotReady});
    return state.check_notification_cut(cut_id, source_generation_);
  }
  struct CutGuard {
    PhysicalReadinessState& state;
    bool installed{};
    ~CutGuard() {
      if (!installed)
        state.clear_notification_cut();
      state.leave_publisher();
    }
  } guard{state};
  if (state.terminal.load(kAdmissionMemoryOrder) != PhysicalReadinessTerminal::kActive)
    return make_unexpected(state.current_terminal_error());
  if (state.source_generation.load(std::memory_order_acquire) != source_generation_)
    return make_unexpected(Error{ErrorCode::kStaleEndpoint});
  if (state.notifications_sealed(source_generation_))
    return make_unexpected(Error{ErrorCode::kClosed});
  state.notification_cut_id.store(cut_id, std::memory_order_release);
  guard.installed = true;
  state.notify_wake();
  return {};
}

expected<void, Error> PhysicalReadinessControl::release_notification_cut(
    std::uint64_t cut_id) noexcept {
  if (cut_id == 0U)
    return make_unexpected(Error{ErrorCode::kInvalidArgument});
  auto checked = checked_state(RuntimeEventKind::kNotification);
  if (!checked)
    return make_unexpected(checked.error());
  auto& state = **checked;
  if (const auto admitted = state.enter_publisher(true); admitted != ErrorCode::kSuccess)
    return make_unexpected(Error{admitted});
  struct AdmissionGuard {
    PhysicalReadinessState& state;
    ~AdmissionGuard() { state.leave_publisher(); }
  };
  const AdmissionGuard guard{state};
  auto exact = state.check_notification_cut(cut_id, source_generation_);
  if (!exact)
    return make_unexpected(exact.error());
  state.clear_notification_cut();
  state.notify_wake();
  return {};
}

expected<bool, Error> PhysicalReadinessControl::notification_cut_drained(
    std::uint64_t cut_id) const noexcept {
  if (cut_id == 0U)
    return make_unexpected(Error{ErrorCode::kInvalidArgument});
  auto checked = checked_state(RuntimeEventKind::kNotification);
  if (!checked)
    return make_unexpected(checked.error());
  const auto& state = **checked;
  auto exact = state.check_notification_cut(cut_id, source_generation_);
  if (!exact)
    return make_unexpected(exact.error());
  const bool drained =
      (state.active_publishers.load(kAdmissionMemoryOrder) & kPublisherCountMask) == 0U &&
      state.outstanding.load(std::memory_order_acquire) == 0U;
  exact = state.check_notification_cut(cut_id, source_generation_);
  if (!exact)
    return make_unexpected(exact.error());
  return drained;
}

expected<PhysicalDoorbellAcceptance, Error> PhysicalReadinessState::ring_doorbell(
    std::uint64_t token, TimePoint accepted_at, std::uint64_t expected_generation) noexcept {
  if (token == 0U) {
    return make_unexpected(Error{ErrorCode::kInvalidArgument});
  }
  if (doorbell_serial.test_and_set(std::memory_order_acquire)) {
    return make_unexpected(Error{ErrorCode::kBackpressured});
  }
  const DoorbellSerialGuard guard{doorbell_serial};
  if (source_generation.load(std::memory_order_acquire) != expected_generation)
    return make_unexpected(Error{ErrorCode::kStaleEndpoint});
  if (terminal.load(std::memory_order_acquire) != PhysicalReadinessTerminal::kActive)
    return make_unexpected(current_terminal_error());
  const std::uint64_t previous = doorbell_watermark;
  if (token < previous) {
    return make_unexpected(Error{ErrorCode::kProtocolError});
  }
  if (token == previous) {
    return PhysicalDoorbellAcceptance{
        .coalesced = true,
        .previous_token = previous,
        .accepted_token = token,
    };
  }
  auto published = publish(RuntimeEventKind::kDoorbell, accepted_at, expected_generation);
  if (!published) {
    return make_unexpected(std::move(published.error()));
  }
  doorbell_watermark = token;
  return PhysicalDoorbellAcceptance{
      .witness_accepted = true,
      .previous_token = previous,
      .accepted_token = token,
      .missed_count = token - previous - 1U,
  };
}

expected<PhysicalDoorbellAcceptance, Error> PhysicalReadinessControl::ring_doorbell(
    std::uint64_t token, TimePoint accepted_at) const noexcept {
  auto checked = checked_state(RuntimeEventKind::kDoorbell);
  if (!checked)
    return make_unexpected(std::move(checked.error()));
  return (*checked)->ring_doorbell(token, accepted_at, source_generation_);
}

expected<void, Error> PhysicalReadinessControl::poll_once(TimePoint observed_at) const noexcept {
  if (state_ == nullptr) {
    return make_unexpected(Error{ErrorCode::kInvalidArgument});
  }
  const RuntimeEventKind kind = state_->descriptor.request.kind;
  if (kind != RuntimeEventKind::kReadable && kind != RuntimeEventKind::kSpin &&
      kind != RuntimeEventKind::kCondition && kind != RuntimeEventKind::kDoorbell) {
    return make_unexpected(Error{ErrorCode::kNotSupported});
  }
  if (plan_generation_ != state_->descriptor.request.plan_generation ||
      run_generation_ != state_->descriptor.request.run_generation ||
      source_generation_ != state_->source_generation.load(std::memory_order_acquire)) {
    return make_unexpected(Error{ErrorCode::kStaleEndpoint});
  }
  return state_->poll(observed_at, source_generation_);
}

expected<void, Error> PhysicalReadinessControl::retire(
    std::uint64_t source_sequence) const noexcept {
  if (state_ == nullptr) {
    return make_unexpected(Error{ErrorCode::kInvalidArgument});
  }
  if (plan_generation_ != state_->descriptor.request.plan_generation ||
      run_generation_ != state_->descriptor.request.run_generation ||
      source_generation_ != state_->source_generation.load(std::memory_order_acquire)) {
    return make_unexpected(Error{ErrorCode::kStaleEndpoint});
  }
  return state_->retire(source_sequence, source_generation_);
}

void PhysicalReadinessControl::close() const noexcept {
  if (state_ != nullptr && plan_generation_ == state_->descriptor.request.plan_generation &&
      run_generation_ == state_->descriptor.request.run_generation &&
      source_generation_ == state_->source_generation.load(std::memory_order_acquire)) {
    state_->transition(PhysicalReadinessTerminal::kClosed);
  }
}

void PhysicalReadinessControl::invalidate_stale() const noexcept {
  if (state_ != nullptr && plan_generation_ == state_->descriptor.request.plan_generation &&
      run_generation_ == state_->descriptor.request.run_generation &&
      source_generation_ == state_->source_generation.load(std::memory_order_acquire)) {
    state_->transition(PhysicalReadinessTerminal::kStale);
  }
}

expected<void, Error> PhysicalReadinessControl::try_fail(ErrorCode error) const noexcept {
  if (state_ == nullptr || error == ErrorCode::kSuccess)
    return make_unexpected(Error{ErrorCode::kInvalidArgument});
  if (plan_generation_ != state_->descriptor.request.plan_generation ||
      run_generation_ != state_->descriptor.request.run_generation ||
      source_generation_ != state_->source_generation.load(std::memory_order_acquire))
    return make_unexpected(Error{ErrorCode::kStaleEndpoint});
  state_->publication_checkpoint(PhysicalReadinessPublicationCheckpoint::kFailureValidated);
  // The existing publisher/restart handshake prevents a checked failure crossing generations.
  if (const auto admitted = state_->enter_publisher(true); admitted != ErrorCode::kSuccess)
    return make_unexpected(Error{admitted});
  state_->publication_checkpoint(PhysicalReadinessPublicationCheckpoint::kPublisherEntered);
  ErrorCode result = ErrorCode::kClosed;
  // Read admission before generation: the seq_cst publisher/terminal handshake prevents an
  // Active -> Restarting -> Active ABA from racing this generation check and fatal claim.
  if (state_->terminal.load(kAdmissionMemoryOrder) == PhysicalReadinessTerminal::kActive) {
    if (source_generation_ != state_->source_generation.load(std::memory_order_acquire))
      result = ErrorCode::kStaleEndpoint;
    else if (state_->try_fail(error))
      result = ErrorCode::kSuccess;
  }
  state_->leave_publisher();
  return result == ErrorCode::kSuccess ? expected<void, Error>{}
                                       : expected<void, Error>{make_unexpected(Error{result})};
}

void PhysicalReadinessControl::fail(ErrorCode error) const noexcept {
  static_cast<void>(try_fail(error));
}

std::uint32_t PhysicalReadinessControl::execution_lane() const noexcept {
  return state_ == nullptr ? 0U : state_->descriptor.execution_lane;
}

WakeMode PhysicalReadinessControl::wake_mode() const noexcept {
  return state_ == nullptr ? WakeMode::kSleepingWaitset : state_->descriptor.wake_mode;
}

std::uint64_t PhysicalReadinessControl::wake_epoch() const noexcept {
  return state_ == nullptr ||
                 source_generation_ != state_->source_generation.load(std::memory_order_acquire)
             ? 0U
             : state_->wake_epoch.load(std::memory_order_acquire);
}

std::size_t PhysicalReadinessControl::outstanding() const noexcept {
  return state_ == nullptr ||
                 source_generation_ != state_->source_generation.load(std::memory_order_acquire)
             ? 0U
             : state_->outstanding.load(std::memory_order_acquire);
}

struct PhysicalReadinessBindingFactory::Slot {
  PhysicalReadinessBindingDescriptor descriptor;
  std::shared_ptr<PhysicalReadinessState> state;
};

PhysicalReadinessBindingFactory::PhysicalReadinessBindingFactory(SlotStorage slots,
                                                                 std::size_t slot_count) noexcept
    : slots_(std::move(slots)), slot_count_(slot_count) {}

PhysicalReadinessBindingFactory::~PhysicalReadinessBindingFactory() {
  close_all();
}

expected<std::shared_ptr<PhysicalReadinessBindingFactory>, Error>
PhysicalReadinessBindingFactory::create(
    std::span<const PhysicalReadinessBindingDescriptor> descriptors) {
  if (descriptors.empty()) {
    return make_unexpected(Error{ErrorCode::kInvalidArgument});
  }
  // Validate the complete set before allocating any receiver state. This is
  // what makes missing required monitoring a startup/materialization failure
  // rather than a partially constructed receiver.
  for (std::size_t index = 0U; index < descriptors.size(); ++index) {
    if (!descriptor_valid(descriptors[index])) {
      const ErrorCode code =
          descriptors[index].monitored_health_required && !descriptors[index].monitored_health_bound
              ? ErrorCode::kNotSupported
              : ErrorCode::kInvalidArgument;
      return make_unexpected(Error{code});
    }
    for (std::size_t prior = 0U; prior < index; ++prior) {
      if (descriptors[prior].request.source == descriptors[index].request.source) {
        return make_unexpected(Error{ErrorCode::kDuplicateName});
      }
    }
  }

#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
  try {
#endif
    SlotStorage slots{new Slot[descriptors.size()]};
    for (std::size_t index = 0U; index < descriptors.size(); ++index) {
      slots[index].descriptor = descriptors[index];
      slots[index].state = std::make_shared<PhysicalReadinessState>(descriptors[index]);
    }
    return std::shared_ptr<PhysicalReadinessBindingFactory>(
        new PhysicalReadinessBindingFactory(std::move(slots), descriptors.size()));
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
  } catch (const std::bad_alloc&) {
    return make_unexpected(Error{ErrorCode::kResourceExhausted});
  }
#endif
}

expected<std::unique_ptr<PortBinding>, Error> PhysicalReadinessBindingFactory::bind(
    const RuntimePortBindingRequest& request, TimePoint start_coordinate) noexcept {
  Slot* slot = nullptr;
  for (std::size_t index = 0U; index < slot_count_; ++index) {
    if (slots_[index].descriptor.request.source == request.source) {
      slot = &slots_[index];
      break;
    }
  }
  if (slot == nullptr) {
    return make_unexpected(Error{ErrorCode::kNotFound});
  }
  if (!request_equal(slot->descriptor.request, request) || !start_coordinate.valid() ||
      start_coordinate.clock_id != request.reference_clock) {
    return make_unexpected(Error{ErrorCode::kIncompatible});
  }
  bool expected = false;
  if (!slot->state->bound.compare_exchange_strong(
          expected, true, std::memory_order_acq_rel, std::memory_order_acquire)) {
    return make_unexpected(Error{ErrorCode::kDuplicateName});
  }
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
  try {
#endif
    return std::unique_ptr<PortBinding>{new PhysicalReadinessPortBinding(slot->state)};
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
  } catch (const std::bad_alloc&) {
    slot->state->bound.store(false, std::memory_order_release);
    return make_unexpected(Error{ErrorCode::kResourceExhausted});
  }
#endif
}

expected<PhysicalReadinessControl, Error> PhysicalReadinessBindingFactory::control(
    SourceId source, PlanGenerationId plan_generation, RunGenerationId run_generation,
    std::uint64_t source_generation) const noexcept {
  for (std::size_t index = 0U; index < slot_count_; ++index) {
    const auto& slot = slots_[index];
    if (slot.descriptor.request.source != source) {
      continue;
    }
    if (plan_generation != slot.descriptor.request.plan_generation ||
        run_generation != slot.descriptor.request.run_generation ||
        source_generation != slot.state->source_generation.load(std::memory_order_acquire)) {
      return make_unexpected(Error{ErrorCode::kStaleEndpoint});
    }
    if (!slot.state->bound.load(std::memory_order_acquire)) {
      return make_unexpected(Error{ErrorCode::kNotReady});
    }
    return PhysicalReadinessControl{slot.state, plan_generation, run_generation, source_generation};
  }
  return make_unexpected(Error{ErrorCode::kNotFound});
}

void PhysicalReadinessBindingFactory::close_all() noexcept {
  for (std::size_t index = 0U; index < slot_count_; ++index) {
    if (slots_[index].state != nullptr) {
      slots_[index].state->transition(PhysicalReadinessTerminal::kClosed);
    }
  }
}

}  // namespace holoscan::detail
