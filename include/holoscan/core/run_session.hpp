/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <chrono>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <system_error>
#include <utility>

#include <holoscan/holoscan_core_export.h>
#include <holoscan/core/diagnostic.hpp>
#include <holoscan/core/errors.hpp>
#include <holoscan/core/execution_plan.hpp>
#include <holoscan/core/expected.hpp>
#include <holoscan/core/lifecycle_control.hpp>
#include <holoscan/core/operator_ref.hpp>
#include <holoscan/core/parameter_control.hpp>
#include <holoscan/core/parameter_snapshot.hpp>
#include <holoscan/core/parameter_update.hpp>
#include <holoscan/core/rate_generation.hpp>
#include <holoscan/core/temporal_plan.hpp>

namespace holoscan {

namespace detail {
class RunSessionState;
class RunSessionAccess;
class GPUResidentRunState;
class GPUResidentStatusAccess;
}  // namespace detail

/// @brief Observe GPU-resident execution of one partition in one run attempt.
/// @note Copies retain status independently of the session wrapper. Observation never requests
/// GPU-resident execution or changes backend selection. A status snapshot does not reserve a
/// running graph against a concurrent stop or failure.
class HOLOSCAN_CORE_EXPORT GPUResidentStatus {
 public:
  /// @brief Return whether startup succeeded and the GPU-resident launch was submitted.
  /// @return False during startup, for CPU-driven execution, and after observed partition
  /// completion or shutdown.
  /// @note Launch submission does not prove that a device kernel has begun execution.
  [[nodiscard]] bool is_running() const noexcept;

  /// @brief Wait for successful startup and GPU-resident launch submission.
  /// @return Success while the partition is running; otherwise a typed error.
  /// @retval ErrorCode::kNotSupported This partition uses CPU-driven execution, including fallback,
  /// or belongs to another process group.
  /// @retval ErrorCode::kFailure Startup or execution failure was the first observed terminal
  /// result. Its message retains the first available session failure, which may originate
  /// in another partition.
  /// @retval ErrorCode::kClosed Stop or completion was the first observed terminal result.
  /// @retval ErrorCode::kInvalidArgument The caller is a Runtime-owned thread or callback.
  /// @note The call never waits for a frame or graph completion. It may wait indefinitely if
  /// application startup code does not return. The application enables camera production only
  /// after a successful result and remains responsible for native device lifetime and shutdown.
  /// Preload producer/receiver CUDA kernels before launch, or set CUDA_MODULE_LOADING=EAGER
  /// before CUDA initialization: lazy loading after this wait can stall until the graph stops.
  [[nodiscard]] expected<void, Error> wait_until_running() const;

 private:
  GPUResidentStatus(std::shared_ptr<detail::GPUResidentRunState> state,
                    ExecutionPartitionId partition) noexcept
      : state_(std::move(state)), partition_(partition) {}
  std::shared_ptr<detail::GPUResidentRunState> state_;
  ExecutionPartitionId partition_{};
  friend class RunPartitionView;
  friend class detail::GPUResidentStatusAccess;
  friend class detail::RunSessionState;
};

/// @brief Retain run-specific execution status for one accepted partition.
class HOLOSCAN_CORE_EXPORT RunPartitionView {
 public:
  /// @brief Return the accepted execution partition identity.
  [[nodiscard]] ExecutionPartitionId id() const noexcept { return gpu_resident_.partition_; }
  /// @brief Return this partition's automatically selected GPU-resident execution status.
  [[nodiscard]] GPUResidentStatus gpu_resident() const noexcept { return gpu_resident_; }

 private:
  explicit RunPartitionView(GPUResidentStatus status) noexcept : gpu_resident_(std::move(status)) {}
  GPUResidentStatus gpu_resident_;
  friend class detail::RunSessionState;
};

/// @brief Summarize one run session's coarse execution outcome.
enum class RunTermination : std::uint8_t {
  kRunning = 0,    ///< Startup, execution, a termination request, or cleanup still owns work.
  kCompleted = 1,  ///< Natural finite execution and mandatory cleanup completed successfully.
  /// An explicit immediate whole-run success request and mandatory cleanup completed successfully.
  kRequestedCompleted = 2,
  kStopped = 3,  ///< Cooperative stop completed successfully, or this wrapper is moved-from.
  kFailed = 4,   ///< Startup, execution, or mandatory cleanup failed.
};

/// @brief Report terminal progress for one session-local planned Operator completion rule.
///
/// Records are immutable, bounded by the selected process group's canonical
/// plan subsequence, and available only after the RunSession outcome has
/// frozen. They are inspection state, not a mutable counter or a run-control
/// surface.
struct OperatorCompletionProgressRecord {
  OperatorRef owner{};  ///< Run-bound logical Operator identity.
  OperatorCompletionRuleKind kind{
      OperatorCompletionRuleKind::kComputeCalls};  ///< Closed completion-rule discriminator.
  std::uint64_t configured_limit{};                ///< Exact configured unsigned limit.
  std::uint64_t successful_compute_calls{};        ///< Successful calls committed by this session.
  bool limit_reached{};  ///< True exactly when progress reached the limit.

  friend constexpr bool operator==(const OperatorCompletionProgressRecord&,
                                   const OperatorCompletionProgressRecord&) noexcept = default;
};

/// @brief Own one accepted-plan attempt and every runtime activity it starts.
///
/// The source Graph and caller's ExecutionPlan wrapper may be destroyed after
/// construction. A live wrapper is strict RAII: destruction requests
/// cooperative stop and joins all session-owned work. Moving transfers the
/// complete owner and leaves the source in a defined inert state.
/// Plan admission does not imply that every required runtime binding is
/// available; startup may fail closed before invoking user callbacks.
/// Query, stop, wait, diagnostic, identity-binding, Parameter-capability minting, and Parameter-
/// ingress closure calls may be concurrent. Parameter-capability operations synchronize through
/// their own run-scoped state and remain valid until the session publishes its terminal fence.
/// Moving or destroying the wrapper requires external exclusion from every
/// other operation on that wrapper.
class HOLOSCAN_CORE_EXPORT RunSession {
 public:
  /// @brief Prohibit construction without an accepted run attempt.
  RunSession() = delete;

  /// @brief Transfer sole ownership of the complete runtime generation.
  /// @param other Live or inert session wrapper to consume.
  /// @note The source becomes inert and reports `RunTermination::kStopped`.
  RunSession(RunSession&& other) noexcept;

  /// @brief Prohibit shared wrapper ownership.
  RunSession(const RunSession&) = delete;

  /// @brief Prohibit copied ownership.
  RunSession& operator=(const RunSession&) = delete;

  /// @brief Prohibit replacement of a destination that may own a live run.
  RunSession& operator=(RunSession&&) = delete;

  /// @brief Request stop, join every owned activity, and destroy the session.
  /// @note Destruction never detaches, throws, or force-kills user code.
  /// @warning Destruction from a Runtime compute, lifecycle, Dispatcher, or transport-maintenance
  /// callback (including a publication-owner finalizer) is a fatal contract violation and
  /// terminates the process.
  /// @warning Destruction may block indefinitely when user code ignores the
  /// cooperative cancellation view and does not return.
  ~RunSession() noexcept;

  /// @brief Return whether any run-owned work remains outstanding.
  /// @return True during startup, execution, stop-requested, or cleanup state.
  [[nodiscard]] bool is_running() const noexcept;

  /// @brief Look up a partition's status within this run by its exact authored name.
  /// @param authored_name Exact name supplied to Graph::partition().
  /// @return An independently retained run-bound partition view.
  /// @throws RuntimeError with kInvalidArgument if the name is unknown, or kClosed when no
  /// plan/status is retained (including after move or an allocation-safe shared startup failure).
  [[nodiscard]] RunPartitionView partition(std::string_view authored_name) const;

  /// @brief Look up a partition's status within this run by its accepted dense identity.
  /// @param id Nonzero identity from this run's accepted execution plan.
  /// @return An independently retained run-bound partition view.
  /// @throws RuntimeError with kInvalidArgument if the ID is unknown, or kClosed when no
  /// plan/status is retained (including after move or an allocation-safe shared startup failure).
  [[nodiscard]] RunPartitionView partition(ExecutionPartitionId id) const;

  /// @brief Return the current coarse session outcome.
  /// @return Running while work remains, then one stable terminal outcome.
  [[nodiscard]] RunTermination termination() const noexcept;

  /// @brief Request cooperative stop without waiting for completion.
  /// @note This operation is thread-safe, idempotent, nonblocking, and a no-op
  /// for a moved-from wrapper. It closes lifecycle-control ingress, publishes
  /// the cancellation latch, and wakes the worker; receipt finalization,
  /// diagnostic publication, callback cleanup, and lane cleanup remain
  /// worker-owned.
  /// @note Once the stop is accepted, a blocking publication to a full recipient
  /// returns its publication-pressure error at once instead of waiting out the
  /// graph blocking budget. Its message begins with
  /// \c RUNTIME_PUBLICATION_STOPPED. A callback that returns that error unchanged
  /// still leaves the run \c RunTermination::kStopped, with a warning-level
  /// \c RUNTIME_OPERATOR_PUBLICATION_STOPPED diagnostic. A callback that returns
  /// any other error, including one rebuilt from that error's code and message,
  /// fails the run.
  void request_stop() noexcept;

  /// @brief Join every run-owned activity.
  /// @note Concurrent external callers share one physical join operation;
  /// repeated calls after completion return immediately. Calling from the
  /// run-owned worker or any Runtime compute, lifecycle, Dispatcher, or transport-maintenance
  /// callback (including a publication-owner finalizer) is a fatal contract violation and
  /// terminates the process.
  /// @throws std::system_error if the platform thread join operation fails.
  /// @warning This call may block indefinitely when user code ignores the
  /// cooperative cancellation view and does not return.
  /// @warning Completion includes quiescing every runtime-owned CUDA stream. A
  /// CUDA kernel that does not terminate can therefore block this call indefinitely.
  void wait();

  /// @brief Wait up to one relative duration for terminal state publication.
  /// @param timeout Maximum relative duration. A nonpositive value performs a nonblocking query.
  /// @return \c true when the session is terminal, including an inert moved-from wrapper;
  /// otherwise \c false after the duration expires.
  /// @note This call does not request stop. A \c true result means diagnostics and termination are
  /// frozen, but does not transfer or weaken this wrapper's strict ownership of the worker thread.
  /// @warning The same callback and run-owned-thread restrictions as \ref wait apply. Call
  /// \ref wait_admission first when the calling context may be Runtime-owned.
  [[nodiscard]] bool wait_for(std::chrono::nanoseconds timeout);

  /// @brief Check whether the current thread may call a blocking session wait.
  /// @return Success for an external thread or inert wrapper; otherwise a typed nonfatal error.
  /// @retval ErrorCode::kInvalidArgument The caller is the run-owned worker or is executing a
  /// Runtime compute, lifecycle, Dispatcher, or transport-maintenance callback, including a
  /// publication-owner finalizer. The error message begins with
  /// `RUNTIME_SELF_JOIN_FORBIDDEN`.
  /// @note This query does not wait, request stop, mutate diagnostics, or reserve future admission.
  /// The result is intended for language bindings and other callers that must reject instead of
  /// invoking the fatal \ref wait contract from a forbidden context.
  [[nodiscard]] expected<void, Error> wait_admission() const noexcept;

  /// @brief Return bounded structural diagnostics retained by this session.
  /// @return Borrowed prefix of currently published records.
  /// @note The returned storage and observed prefix remain valid until this wrapper is moved or
  /// destroyed. Later calls may expose a longer append-only prefix. Before terminal completion,
  /// callers must not treat the observed prefix as complete.
  [[nodiscard]] std::span<const Diagnostic> diagnostics() const noexcept;

  /// @brief Return bounded terminal progress for planned Operator completion rules.
  /// @return Empty before terminal outcome freeze, after move, for an
  /// unselected multi-process attempt, or when cold startup fails before
  /// session-local progress storage exists; otherwise one immutable record per rule
  /// owned by this session's selected process group, in canonical plan order.
  /// @note The borrowed span remains valid until this wrapper is moved or destroyed.
  /// A remote rule is absent rather than represented by a zero-valued record.
  [[nodiscard]] std::span<const OperatorCompletionProgressRecord> operator_completion_progress()
      const noexcept;

  /// @brief Bind a plan-only Operator identity to this run generation.
  /// @param plan_ref Valid zero-run-generation reference from this session's plan.
  /// @return Current-run identity, or a typed stale/foreign reference error.
  /// @retval ErrorCode::kStaleOperatorRef The reference is invalid, foreign,
  /// already run-bound, unresolved, terminal, or the wrapper is moved-from.
  /// @note Identity binding grants no lifecycle or parameter authority.
  [[nodiscard]] expected<OperatorRef, Error> operator_ref(OperatorRef plan_ref) const noexcept;

  /// @brief Mint a restriction-only lifecycle control capability for this run.
  /// @param policy Run-bound target and stage subset to copy into the handle.
  /// @return Bounded handle, or a typed error without changing run state.
  /// @retval ErrorCode::kClosed This wrapper is moved-from, startup failed, or lifecycle ingress
  /// has begun stopping.
  /// @retval ErrorCode::kLifecycleTransactionsDisabled The accepted plan disabled transactions.
  /// @retval ErrorCode::kCrossSessionOperatorRef A policy target is not bound to this run.
  /// @retval ErrorCode::kLifecycleInvalidRestartStage A policy stage is not a forward stage.
  /// @retval ErrorCode::kLifecycleRestartUnauthorized The policy exceeds plan-authorized external
  /// targets or stages.
  /// @retval ErrorCode::kResourceExhausted The bounded policy or handle state could not be
  /// allocated.
  /// @note The plan must explicitly enable lifecycle transactions and external
  /// authority for every target. The policy can remove but never add authority.
  /// This cold control-path operation may allocate the bounded normalized policy, briefly
  /// serializes with lifecycle-control ingress and cleanup, and never waits for a transaction to
  /// execute.
  [[nodiscard]] expected<LifecycleControlHandle, Error> lifecycle_control(
      const LifecycleAccessPolicy& policy);

  /// @brief Mint a restricted capability for this run's admitted Parameter control surface.
  /// @param policy Requested origin and permissions; the session may only remove authority.
  /// @return Shared run-scoped capability, or a typed closed, unsupported, or policy error.
  /// @retval ErrorCode::kInvalidArgument The policy has an invalid enum, scope shape, or foreign
  /// run/plan/field identity, or the call occurs from a Runtime callback context.
  /// @retval ErrorCode::kResourceExhausted The capability state or immutable catalog projection
  /// could not be allocated.
  /// @retval ErrorCode::kClosed Startup retired the run before attachment completed.
  /// @note This cold operation may block without a timeout until asynchronous startup attaches the
  /// Parameter coordinator or retires the run, and may allocate the capability and immutable
  /// catalog projection. The returned handle does not keep execution alive and remains safe to
  /// destroy or query after session teardown. Its prepared catalog remains available; live
  /// operations return \ref ErrorCode::kClosed. The call is forbidden from Runtime compute,
  /// lifecycle, Dispatcher, and transport-maintenance callbacks, including publication-owner
  /// finalizers.
  [[nodiscard]] expected<ParamControlHandle, Error> parameter_control(
      const ParamAccessPolicy& policy);

  /// @brief Irreversibly close every Parameter-update ingress for this run.
  /// @return Stable terminal accepted sequence and whether an earlier call already closed ingress.
  /// @retval ErrorCode::kInvalidArgument The call occurs from a Runtime callback context.
  /// @retval ErrorCode::kClosed This wrapper is moved-from or startup retired before attaching the
  /// Parameter coordinator.
  /// @note The operation is idempotent. It does not stop execution; accepted updates through the
  /// returned sequence remain awaitable to a terminal state. During asynchronous startup this call
  /// may block without a timeout until coordinator attachment or startup retirement.
  [[nodiscard]] expected<ParamStopFenceResult, Error> close_parameter_update_ingress();

  /// @brief Capture owning Parameter state using privileged local session authority.
  /// @param options Published stopped capture by default, or an explicit live-per-Operator mode.
  /// @return Owning value-safe snapshot that survives this session wrapper.
  /// @retval ErrorCode::kInvalidArgument The call occurs from a Runtime callback context.
  /// @retval ErrorCode::kNotReady Stopped capture was requested while callbacks may still run or an
  /// explicit stopped frontier has not completed.
  /// @retval ErrorCode::kNotSupported A reserved consistency/view or unsupported strict value was
  /// requested.
  /// @retval ErrorCode::kResourceExhausted Owning snapshot storage could not be allocated.
  /// @retval ErrorCode::kClosed This wrapper is moved-from or startup retired before attaching the
  /// Parameter coordinator.
  /// @note Ordinary snapshot projection still excludes transient, sensitive, internal, and
  /// unsupported values; privileged session authority does not bypass redaction policy. During
  /// asynchronous startup this call may block without a timeout until coordinator attachment or
  /// startup retirement. The call is forbidden from Runtime callbacks.
  [[nodiscard]] expected<ParamSnapshot, Error> capture_params(ParamCaptureOptions options = {});

  /// @brief Capture owning evidence for the active and latest rejected rate generations.
  /// @return A coherent value snapshot that remains valid after this session wrapper.
  /// @retval ErrorCode::kInvalidArgument The call occurs from a Runtime callback context.
  /// @retval ErrorCode::kClosed This wrapper is moved-from or startup retired before attaching
  /// rate-generation state.
  /// @retval ErrorCode::kNotReady No rate generation has reached a terminal published or rejected
  /// state.
  /// @retval ErrorCode::kResourceExhausted Owning snapshot storage could not be allocated.
  /// @note During asynchronous startup this cold operation may wait until rate state attaches or
  /// the run retires. It never changes the active rate, queue, or provider generation.
  [[nodiscard]] expected<RateGenerationSnapshot, Error> capture_rate_generations();

 private:
  explicit RunSession(detail::RunSessionState* state) noexcept;

  // One opaque pointer keeps the installed ABI independent of the standard
  // library's shared_ptr layout. Strict RAII guarantees the worker is joined
  // before this state is deleted.
  detail::RunSessionState* state_{};

  friend class detail::RunSessionAccess;
};

static_assert(sizeof(RunSession) == sizeof(void*));

}  // namespace holoscan
