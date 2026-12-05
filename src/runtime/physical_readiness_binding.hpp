/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>

#include <holoscan/core/execution_plan.hpp>
#include <holoscan/core/expected.hpp>
#include <holoscan/threading/thread_placement.hpp>

#include "port_binding.hpp"

namespace holoscan::detail {

struct PhysicalReadinessState;
class RuntimeCallbackFailureTestControl;

/// Identify source-tree checkpoints in the physical readiness publication protocol.
enum class PhysicalReadinessPublicationCheckpoint : std::uint8_t {
  kPublisherEntered,
  kPositionClaimed,
  kCreditReserved,
  kReadyPublished,
  kFailureValidated,
  kNotificationCutValidated,
};

/// Describe one cold, transport-neutral physical readiness binding.
///
/// The descriptor copies immutable plan facts and borrows only optional poll
/// and wake callbacks. It owns no file descriptor, CUDA object, HoloMQ object,
/// wait set, or other backend resource. The embedding adapter must keep
/// callback state alive until the binding has been closed and destroyed.
struct PhysicalReadinessBindingDescriptor {
  RuntimePortBindingRequest request;
  ReadinessWakeRequirement wake_requirement{ReadinessWakeRequirement::kDeploymentSelected};
  WakeMode wake_mode{WakeMode::kSleepingWaitset};
  std::uint32_t execution_lane{};

  /// Whether this source requires an admitted monitored-health binding.
  bool monitored_health_required{};
  /// Whether the immutable plan supplied that monitored-health binding.
  bool monitored_health_bound{};
  /// Frozen action for absent/stale monitored evidence when monitoring is required.
  EndpointClockHealthDisposition monitored_health_disposition{
      EndpointClockHealthDisposition::kNotApplicable};

  /// Borrowed polling state used only by readable, Spin, or native Condition adapters.
  void* poll_state{};
  /// Observe the current readable level, Spin value, or native Boolean condition without blocking.
  expected<bool, Error> (*poll_asserted)(void*) noexcept {};
  /// Complete a Condition observation or return an empty value while CUDA work is pending.
  expected<std::optional<bool>, Error> (*poll_condition)(void*) noexcept {};
  /// Observe cumulative native Doorbell progress, or zero for no event, without consuming CQEs.
  expected<std::uint64_t, Error> (*poll_progress)(void*) noexcept {};
  /// Inspect native terminal status without consuming events or publishing witnesses.
  expected<void, Error> (*poll_health)(void*) noexcept {};
  /// Stable descriptor capability of the admitted concrete family, not a current FD value.
  bool native_descriptor_wait{};
  /// Optional native descriptor observed by the same partition owner while sleeping.
  int (*wait_descriptor)(const void*) noexcept {};
  /// Quiescent registry installation identity; zero/absent disables negative-result reuse.
  std::uint64_t (*wait_installation_epoch)(const void*) noexcept {};

  /// Borrowed wake state notified after accepted ingress, close, or fatal failure.
  void* wake_state{};
  /// Wake the Runtime controller without transferring backend ownership.
  void (*wake)(void*) noexcept {};
  /// Optional destination-only wake for successful publication; absent uses the control wake.
  void* publication_wake_state{};
  void (*publication_wake)(void*) noexcept {};

  /// Closed native Condition semantics; absent for other physical source families.
  std::optional<ConditionRecord> condition;
  /// Source-private monotonic clock injection for deterministic deadline and duration tests.
  const void* monotonic_state{};
  std::chrono::steady_clock::time_point (*monotonic_now)(const void*) noexcept {};

  /// Source-tree-only state for deterministic publication interleaving tests.
  void* test_publish_state{};
  /// Source-tree-only publication checkpoint callback; production descriptors leave this null.
  void (*test_publish_checkpoint)(void*, PhysicalReadinessPublicationCheckpoint) noexcept {};
  // Borrowed error-only observation control; production descriptors leave this null.
  RuntimeCallbackFailureTestControl* test_callback_failure_control{};
};

/// Report one doorbell observation without exposing a device handle.
struct PhysicalDoorbellAcceptance {
  bool witness_accepted{};
  bool coalesced{};
  std::uint64_t previous_token{};
  std::uint64_t accepted_token{};
  std::uint64_t missed_count{};
};

/// Read the actual physical generation and its winning terminal failure, if any.
struct PhysicalReadinessFailureSnapshot {
  std::uint64_t generation{};
  ErrorCode code{ErrorCode::kSuccess};
  bool terminal{};  ///< Closed or failed; excludes active and restarting generations.
};

/// Control one current-generation physical readiness adapter.
///
/// This private value owns only bounded Core ingress state. It may be handed to
/// backend glue, but no method blocks, allocates, invokes user code, or grants
/// ownership of a backend object. Controls are generation-scoped; a normal
/// close and successful restart invalidation remain distinct.
class PhysicalReadinessControl {
 public:
  PhysicalReadinessControl() noexcept = default;

  [[nodiscard]] expected<void, Error> observe_readable(bool readable,
                                                       TimePoint observed_at) const noexcept;
  [[nodiscard]] expected<void, Error> post_notification(TimePoint accepted_at) const noexcept;

  /// Seal current-generation notification admission without canceling accepted witnesses.
  /// Idempotent while that sealed generation remains active; never advances its generation.
  /// A post authorized by its final admission check before the seal remains in the prefix,
  /// even if its queue publication or return follows the seal.
  [[nodiscard]] expected<void, Error> seal_notifications() const noexcept;
  /// Report physical accepted-through-retirement drain for a valid sealed notification source.
  /// Returns kNotReady before sealing; this never establishes continuation-work completion.
  /// Both seal operations preserve normal invalid/stale/closed/first-failure control errors.
  [[nodiscard]] expected<bool, Error> notifications_drained() const noexcept;

  /// Install a reversible notification admission cut only with no publisher in flight.
  /// Nonzero cut IDs identify one caller-owned lifecycle fence within this generation and must
  /// not be recycled for another fence in that generation. Same active cut retries coalesce.
  /// Returns kNotReady without installing when admission is busy; later posts are backpressured.
  [[nodiscard]] expected<void, Error> cut_notifications(std::uint64_t cut_id) noexcept;
  /// Release only the exact current temporary cut; never clear permanent EOS or terminal state.
  [[nodiscard]] expected<void, Error> release_notification_cut(std::uint64_t cut_id) noexcept;
  /// Report accepted-through-retirement physical drain for the exact active temporary cut.
  /// Returns kNotReady without a cut; this is not a continuation-work completion predicate.
  [[nodiscard]] expected<bool, Error> notification_cut_drained(std::uint64_t cut_id) const noexcept;
  [[nodiscard]] expected<PhysicalDoorbellAcceptance, Error> ring_doorbell(
      std::uint64_t token, TimePoint accepted_at) const noexcept;

  /// Poll one admitted readable source or native Condition on its compiler-selected lane.
  [[nodiscard]] expected<void, Error> poll_once(TimePoint observed_at) const noexcept;

  /// Return one accepted-through-retirement credit after Dispatcher retirement.
  [[nodiscard]] expected<void, Error> retire(std::uint64_t source_sequence) const noexcept;

  /// Close normal acceptance and cancel queued, not-yet-drained witnesses.
  void close() const noexcept;
  /// Invalidate this generation after a successful lifecycle restart.
  void invalidate_stale() const noexcept;
  /// Close the source with one typed fatal backend error and wake Runtime.
  void fail(ErrorCode error) const noexcept;
  /// Atomically accept the first failure for this source generation, or reject closed/stale.
  [[nodiscard]] expected<void, Error> try_fail(ErrorCode error) const noexcept;

  [[nodiscard]] explicit operator bool() const noexcept { return state_ != nullptr; }
  [[nodiscard]] std::uint64_t generation() const noexcept { return source_generation_; }
  // Cold terminal audit deliberately bypasses this control's possibly stale generation stamp.
  [[nodiscard]] PhysicalReadinessFailureSnapshot failure_snapshot() const noexcept;
  [[nodiscard]] std::uint32_t execution_lane() const noexcept;
  [[nodiscard]] WakeMode wake_mode() const noexcept;
  [[nodiscard]] std::uint64_t wake_epoch() const noexcept;
  [[nodiscard]] std::size_t outstanding() const noexcept;

 private:
  PhysicalReadinessControl(std::shared_ptr<PhysicalReadinessState> state,
                           PlanGenerationId plan_generation, RunGenerationId run_generation,
                           std::uint64_t source_generation) noexcept;

  [[nodiscard]] expected<std::shared_ptr<PhysicalReadinessState>, Error> checked_state(
      RuntimeEventKind expected_kind) const noexcept;

  std::shared_ptr<PhysicalReadinessState> state_;
  PlanGenerationId plan_generation_{};
  RunGenerationId run_generation_{};
  std::uint64_t source_generation_{};

  friend class PhysicalReadinessBindingFactory;
};

/// Bind fixed immutable-plan readiness descriptors to bounded Core adapters.
///
/// Creation validates every descriptor, duplicate source, monitored-health
/// requirement, and busy-poll placement before allocating receiver state.
/// `bind()` then requires an exact request match and permits one binding per
/// descriptor. Missing or mismatched descriptors fail closed.
class PhysicalReadinessBindingFactory final : public RuntimePortBindingFactory {
 public:
  PhysicalReadinessBindingFactory(const PhysicalReadinessBindingFactory&) = delete;
  PhysicalReadinessBindingFactory& operator=(const PhysicalReadinessBindingFactory&) = delete;
  PhysicalReadinessBindingFactory(PhysicalReadinessBindingFactory&&) = delete;
  PhysicalReadinessBindingFactory& operator=(PhysicalReadinessBindingFactory&&) = delete;
  ~PhysicalReadinessBindingFactory() override;

  [[nodiscard]] static expected<std::shared_ptr<PhysicalReadinessBindingFactory>, Error> create(
      std::span<const PhysicalReadinessBindingDescriptor> descriptors);

  [[nodiscard]] expected<std::unique_ptr<PortBinding>, Error> bind(
      const RuntimePortBindingRequest& request, TimePoint start_coordinate) noexcept override;

  /// Resolve the control only after the exact plan, run, and source generation is bound.
  [[nodiscard]] expected<PhysicalReadinessControl, Error> control(
      SourceId source, PlanGenerationId plan_generation, RunGenerationId run_generation,
      std::uint64_t source_generation) const noexcept;

  /// Close every bound generation without touching backend ownership.
  void close_all() noexcept;

 private:
  struct Slot;
  // Slots are frozen at compile admission and retain stable addresses for the complete run.
  using SlotStorage = std::unique_ptr<Slot[]>;  // NOLINT(cppcoreguidelines-avoid-c-arrays)

  explicit PhysicalReadinessBindingFactory(SlotStorage slots, std::size_t slot_count) noexcept;

  SlotStorage slots_;
  std::size_t slot_count_{};
};

}  // namespace holoscan::detail
