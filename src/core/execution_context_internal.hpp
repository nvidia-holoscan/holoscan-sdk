/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <memory>
#include <string_view>

#include "diagnostic_text.hpp"

#include <holoscan/core/activation.hpp>
#include <holoscan/core/emit_attempt.hpp>
#include <holoscan/core/errors.hpp>
#include <holoscan/core/expected.hpp>
#include <holoscan/core/lifecycle.hpp>
#include <holoscan/core/lifecycle_control.hpp>
#include <holoscan/core/lifecycle_types.hpp>
#include <holoscan/core/operator_ref.hpp>
#include <holoscan/core/parameter_compute_control.hpp>
#include <holoscan/core/parameter_schema_types.hpp>
#include <holoscan/core/rate.hpp>
#include <holoscan/core/tag.hpp>
#include <holoscan/time/clock_registry.hpp>
#include <holoscan/time/time_point.hpp>

namespace holomq::cuda {
class StreamLifetime;
}  // namespace holomq::cuda

namespace holoscan::detail {

using RestartRequestFunction = expected<LifecycleRestartReceipt, Error> (*)(
    void*, OperatorRef, LifecycleRestartOptions) noexcept;

enum class TerminationRequest : std::uint8_t {
  kNone = 0,
  kCompletion = 1,
  kStop = 2,
};

using TerminationRequestFunction = void (*)(void*, TerminationRequest) noexcept;
enum class WorkAction : std::uint8_t {
  kNone,
  kContinue,
  kWhenWritable,
  kComplete,
  kSourceEndOfStream,
};

// Error-only facts; no successful callback performs formatting or owns an extra name.
enum class WorkFailureReason : std::uint8_t {
  kNone,
  kInactive,
  kPublicationAfterBlocked,
  kInvalidAttempt,
  kInvalidWaitToken,
  kBlockedWithoutWait,
  kConflictingAction,
  kInputfulSourceEnd,
};

[[nodiscard]] inline Error describe_work_error(Error error, WorkFailureReason reason,
                                               OperatorRef owner, std::string_view operator_path,
                                               std::uint64_t output = 0U,
                                               std::string_view output_name = {},
                                               bool operator_path_was_truncated = false,
                                               bool output_name_was_truncated = false) noexcept {
  if (reason == WorkFailureReason::kNone)
    return error;
  const char* token = "RUNTIME_CONTINUATION_INVALID_ACTION";
  const char* remedy = "choose one compatible work action per callback";
  switch (reason) {
    case WorkFailureReason::kInactive:
      token = "RUNTIME_CONTINUATION_NOT_ACTIVE";
      remedy = "allow_continuation and call only in its active compute callback";
      break;
    case WorkFailureReason::kPublicationAfterBlocked:
      token = "RUNTIME_CONTINUATION_PUBLICATION_AFTER_BLOCKED";
      remedy = "retain the payload, request_continuation_when_writable, and return";
      break;
    case WorkFailureReason::kInvalidAttempt:
      token = "RUNTIME_CONTINUATION_INVALID_ATTEMPT";
      break;
    case WorkFailureReason::kInvalidWaitToken:
      token = "RUNTIME_CONTINUATION_INVALID_WAIT_TOKEN";
      remedy = "use this callback's latest blocked attempt token";
      break;
    case WorkFailureReason::kBlockedWithoutWait:
      token = "RUNTIME_CONTINUATION_BLOCKED_WITHOUT_WAIT";
      remedy = "request_continuation_when_writable with the blocked attempt token";
      break;
    case WorkFailureReason::kInputfulSourceEnd:
      token = "RUNTIME_CONTINUATION_SOURCE_END_REQUIRES_SOURCE";
      remedy = "complete this input work item; only a zero-input source may request EOS";
      break;
    case WorkFailureReason::kConflictingAction:
      token = "RUNTIME_CONTINUATION_CONFLICTING_ACTION";
      break;
    case WorkFailureReason::kNone:
      break;
  }
  const auto path = bounded_diagnostic_text(operator_path, 128U);
  const auto name = bounded_diagnostic_text(output_name, 96U);
  const auto shown_path = path.empty() ? std::string_view{"<unavailable>"} : path;
  const auto shown_name = name.empty() ? std::string_view{"<unavailable>"} : name;
  std::array<char, 768U> text{};
  std::snprintf(
      text.data(),
      text.size(),
      "%s operator=%.*s operator_path_truncated=%s operator_id=%u output=%.*s "
      "output_name_truncated=%s output_id=%llu remedy=%s",
      token,
      static_cast<int>(shown_path.size()),
      shown_path.data(),
      operator_path_was_truncated || path.size() < operator_path.size() ? "true" : "false",
      owner.id,
      static_cast<int>(shown_name.size()),
      shown_name.data(),
      output_name_was_truncated || name.size() < output_name.size() ? "true" : "false",
      static_cast<unsigned long long>(output),
      remedy);
  try {
    error.message.assign(text.data());
  } catch (...) {
    // Preserve the original typed error/message when diagnostic storage is unavailable.
  }
  return error;
}

/// Borrowed only during an opted-in callback; the Runtime retains no public facade.
struct ExecutionWorkBinding {
  WorkActivationReason reason{WorkActivationReason::kInput};
  Tag origin{};
  void* state{};
  expected<void, Error> (*request_action)(void*, WorkAction) noexcept {};
  expected<void, Error> (*request_capacity)(void*, const CapacityWaitToken&) noexcept {};
  expected<EmitAttempt, Error> (*record_blocked)(void*, std::uint32_t) noexcept {};
  ErrorCode (*validate_publication)(void*) noexcept {};
  ErrorCode (*finish_action)(void*) noexcept {};
  bool active{};
  ErrorCode action_error{ErrorCode::kSuccess};
  WorkFailureReason failure_reason{WorkFailureReason::kNone};
  std::uint32_t failure_output{};
};

using ExecutionPortRateResolver = expected<PortRateView, Error> (*)(void*, const void*,
                                                                    bool) noexcept;

/// @brief Couple every callback-visible Parameter fact in one immutable publication record.
///
/// Runtime pins this exact record before invoking a callback and retains its owning slot through
/// callback return. The legacy scalar fields in `ExecutionContextState` remain only for focused
/// synthetic fixtures until they migrate to the same production pin owner.
struct PinnedParameterHeader {
  const void* value{};             ///< Exact immutable aggregate address.
  const void* local_type_token{};  ///< Process-local defining-module type token.
  ParamGeneration generation{};    ///< Complete aggregate generation.
  ParamSchemaHash schema_hash{};   ///< Declared contract hash, or zero for opaque mode.
  std::uint32_t slot{};            ///< Bounded store slot, or zero for static `NoParams`.
};

[[nodiscard]] inline expected<void, Error> validate_restart_target(
    const OperatorRef self, const OperatorRef target) noexcept {
  if (!target.run_bound() || !self.run_bound() || target.plan_generation != self.plan_generation) {
    return make_unexpected(Error{ErrorCode::kStaleOperatorRef});
  }
  if (target.run_generation != self.run_generation) {
    return make_unexpected(Error{ErrorCode::kCrossSessionOperatorRef});
  }
  return {};
}

// Runtime and the private conformance fixture populate this bounded callback-lifetime record. The
// public facade retains only its address. Process-local parameter type tokens never enter a plan,
// diagnostic identity, schema, or transport record.
struct ExecutionContextState {
  Tag tag{};
  ExecutionWorkBinding* work{};
  TagTime tag_time{};
  TimePoint activation_time{};
  // Borrowed from the owner of the activation, which outlives this record. Copying a ClockRef
  // would update the clock's shared reference count on every activation.
  const ClockRef* clock{};
  cudaStream_t cuda_stream{};
  const std::shared_ptr<const holomq::cuda::StreamLifetime>* cuda_stream_lifetime{};
  bool cuda_stream_capturing{};
  TraceContext trace{};
  ActivationStatus activation{ActivationReason::kNominal, OnViolation::kEmitWitness};
  std::atomic_bool cancellation_requested{false};
  const std::atomic_bool* cancellation_source{};
  const void* params{};
  const void* params_type{};
  ParamGeneration params_generation{};
  const PinnedParameterHeader* pinned_params{};
  void* param_control_state{};
  ParamComputeSubmitFunction submit_param_update{};
  void* restart_state{};
  RestartRequestFunction request_restart{};
  expected<LifecycleRestartReceipt, Error> (*request_restart_admission)(
      void*, OperatorRef, LifecycleRestartAdmissionOptions) noexcept {};
  expected<LifecycleRestartAdmissionView, Error> (*inspect_restart)(
      void*, LifecycleRestartReceipt) noexcept {};
  expected<void, Error> (*withdraw_restart)(void*, LifecycleRestartReceipt) noexcept {};
  void* termination_request_state{};
  TerminationRequestFunction request_termination{};
  OperatorRef self{};
  std::string_view operator_path{};
  void* rate_state{};
  ExecutionPortRateResolver resolve_rate{};
};

}  // namespace holoscan::detail
