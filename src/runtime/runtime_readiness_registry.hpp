/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <memory>
#include <span>
#include <vector>

#include "../core/diagnostic_context.hpp"
#include "../core/run_bindings_internal.hpp"

namespace holoscan {
struct ReadinessPlanRecord;
}  // namespace holoscan

namespace holoscan::detail {
class RuntimeLifecycleProgress;
class RuntimeCudaExecutionTestControl;
struct ExecutionPlanState;
struct RuntimeOperatorInstance;
class RuntimeNotificationSourceRegistry;

struct RuntimeReadinessSafetyFailure {
  VertexId owner{};
  SourceId source{};
  LifecycleStage stage{LifecycleStage::kStop};
  LifecycleTransitionPhase phase{LifecycleTransitionPhase::kNone};
  DiagnosticCapture cause;
};

struct RuntimeResourceCleanupBarrier {
  void* state{};
  expected<void, Error> (*invoke)(void*, VertexId, LifecycleStage,
                                  LifecycleTransitionPhase) noexcept {};
};

// One native run registry owns both external selections and Operator Arm transactions. The
// lifecycle executor serializes cold mutation while the relevant Runtime owners are quiescent.
// Stable slot addresses let physical bindings observe the current attachment without a lock,
// allocation, shared_ptr increment, or logical-name lookup on the partition thread.
class RuntimeReadinessRegistry {
 public:
  ~RuntimeReadinessRegistry();
  [[nodiscard]] static expected<std::unique_ptr<RuntimeReadinessRegistry>, Error> create(
      const ExecutionPlanState& plan, ProcessGroupId process_group,
      std::span<RuntimeOperatorInstance> operators, RunBindingState* supplied,
      std::shared_ptr<RuntimeLifecycleProgress> progress = {}, VertexId* failure_owner = nullptr);
  [[nodiscard]] RunReadinessAttachment* find(SourceId source) const noexcept;
  [[nodiscard]] expected<BindingOrigin, Error> origin(VertexId owner, SourceId source,
                                                      ReadinessSourceKind kind,
                                                      std::uint64_t provenance) const noexcept;
  [[nodiscard]] expected<void, Error> enter_callback(VertexId owner, LifecycleStage stage,
                                                     LifecycleTransitionPhase phase,
                                                     LifecycleContext& context);
  [[nodiscard]] expected<std::shared_ptr<RunReadinessIdentity>, Error> identity(
      VertexId, const void*, ReadinessBindingFamily) const noexcept;
  [[nodiscard]] expected<void, Error> attach(
      VertexId owner, const void* declaration, ReadinessBindingFamily family,
      expected<std::shared_ptr<RunReadinessAttachment>, Error> attachment) noexcept;
  [[nodiscard]] expected<bool, Error> preflight(VertexId, const void*,
                                                ReadinessBindingFamily) noexcept;
  [[nodiscard]] expected<void, Error> leave_callback(VertexId owner, LifecycleStage,
                                                     LifecycleTransitionPhase, bool success,
                                                     bool user_entered,
                                                     DiagnosticCapture&) noexcept;
  [[nodiscard]] bool requires_callback(VertexId, LifecycleStage) const noexcept;
  void set_cleanup_barrier(RuntimeResourceCleanupBarrier barrier) noexcept {
    cleanup_barrier_ = barrier;
  }
  void set_restart_stage(std::optional<LifecycleStage> stage,
                         LifecycleTransactionId transaction = 0U) noexcept {
    restart_stage_ = stage;
    restart_transaction_ = transaction;
  }
  [[nodiscard]] bool has_pending_default(
      VertexId,
      LifecycleTransitionPhase created_phase = LifecycleTransitionPhase::kNone) const noexcept;
  [[nodiscard]] expected<void, Error> cleanup_defaults(
      VertexId, LifecycleStage, LifecycleTransitionPhase, const DiagnosticCapture&,
      LifecycleTransitionPhase created_phase) noexcept;
  // Cold terminal proof after callbacks/lanes stop; never invokes provider or user callbacks.
  void finalize_terminal_cleanup(const DiagnosticCapture& prior = {}) noexcept;
  void mark_lifecycle_shutdown_complete() noexcept { lifecycle_shutdown_complete_ = true; }
  // Kernel callbacks and lane dispatch are synchronous. Reset before every dispatch, including
  // callbacks that never enter the readiness transaction; borrow the executor capture until finish.
  void begin_callback(DiagnosticCapture& capture) noexcept {
    callback_capture_ = &capture;
    callback_failure_ = ErrorCode::kSuccess;
    callback_source_ = {};
  }
  void end_callback() noexcept { callback_capture_ = nullptr; }
  [[nodiscard]] bool callback_failed() const noexcept {
    return callback_failure_ != ErrorCode::kSuccess;
  }
  [[nodiscard]] SourceId callback_source() const noexcept { return callback_source_; }
  void publish_restart(std::span<const VertexId> owners) noexcept;
  [[nodiscard]] expected<void, Error> install_callbacks(RuntimeNotificationSourceRegistry&,
                                                        std::span<const VertexId> owners,
                                                        LifecycleTransitionPhase phase) noexcept;
  void fence_callbacks(std::span<const VertexId> owners = {}) noexcept;
  // The relevant partition owners must already be paused or joined. Failure poisons native cleanup.
  [[nodiscard]] expected<void, Error> retire_conditions(
      std::span<const VertexId> owners = {},
      std::optional<std::chrono::steady_clock::time_point> deadline = {}) noexcept;
  [[nodiscard]] expected<std::shared_ptr<NativeResource>, Error> resource(
      VertexId, const void*, const std::type_info&) const noexcept;
  [[nodiscard]] bool unsafe(VertexId owner = {}) const noexcept;
  void latch_lifecycle_failure(VertexId, LifecycleStage, LifecycleTransitionPhase,
                               const DiagnosticCapture&, SourceId source = {}) noexcept;
  void latch_retirement_failure(SourceId, const Error&) noexcept;
  // Called only after owner/lane join; publication is still checked before copying the cause.
  [[nodiscard]] std::optional<RuntimeReadinessSafetyFailure> safety_failure() const noexcept;

 private:
  struct Slot;
  struct Resource;
  struct Safety;
  RuntimeReadinessRegistry() = default;
  expected<void, Error> add_resources(const RuntimeOperatorInstance&, RunBindingState*);
  expected<void, Error> admit_resource(Resource&, RunBindingState*);
  expected<void, Error> add_source(const ExecutionPlanState&, const ReadinessPlanRecord&,
                                   std::span<RuntimeOperatorInstance>, RunBindingState*);
  expected<void, Error> bind_condition(Slot&, const ReadinessPlanRecord&,
                                       const RuntimeOperatorInstance&, RunBindingState*);
  expected<void, Error> bind_source(Slot&, const ReadinessPlanRecord&,
                                    const RuntimeOperatorInstance&, RunBindingState*);
  expected<void, Error> acquire_default_resources(VertexId owner, LifecycleStage stage,
                                                  LifecycleTransitionPhase phase,
                                                  LifecycleContext& context);
  expected<void, Error> attach_default_arm_sources(VertexId owner);
  expected<void, Error> prepare_start_sources(VertexId owner, bool forward);
  ErrorCode validate_callback_transaction(VertexId owner, bool success) noexcept;
  void commit_callback_candidates(VertexId owner, bool success, ErrorCode failure) noexcept;
  expected<void, Error> release_callback_resources(VertexId owner, LifecycleStage stage,
                                                   LifecycleTransitionPhase phase, bool success,
                                                   bool user_entered, bool forward,
                                                   ErrorCode failure,
                                                   DiagnosticCapture& cause) noexcept;
  void finish_callback_attachments(VertexId owner, LifecycleStage stage,
                                   LifecycleTransitionPhase phase, bool success) noexcept;
  void record_attachment_failure(VertexId owner, SourceId source, ErrorCode code,
                                 std::string_view message) noexcept;
  expected<void, Error> release_default(Resource&, LifecycleStage, LifecycleTransitionPhase,
                                        bool require_barrier, const DiagnosticCapture&) noexcept;
  expected<void, Error> prepare_condition(Slot&);
  [[nodiscard]] bool pending_default(const Resource&, VertexId,
                                     LifecycleTransitionPhase created_phase) const noexcept;
  std::shared_ptr<RuntimeCudaExecutionTestControl> cuda_test_control_;
  std::uint64_t provenance_{};
  // First native attachment/preparation failure, distinct from owner-wide transaction poison.
  // Cause bytes live only in the executor's authoritative bounded capture, in occurrence order.
  DiagnosticCapture* callback_capture_{};
  ErrorCode callback_failure_{ErrorCode::kSuccess};
  SourceId callback_source_{};
  RuntimeResourceCleanupBarrier cleanup_barrier_;
  bool lifecycle_shutdown_complete_{};
  std::optional<LifecycleStage> restart_stage_;
  LifecycleTransactionId restart_transaction_{};
  std::shared_ptr<RuntimeLifecycleProgress> progress_;
  std::vector<std::unique_ptr<Safety>> safety_;
  // Reverse destruction detaches every FD before dropping any exclusive lease or resource owner.
  std::vector<std::unique_ptr<Resource>> resources_;
  std::vector<std::unique_ptr<Slot>> slots_;
};
}  // namespace holoscan::detail
