/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <array>
#include <cstdio>
#include <utility>

#include "../channel/pod_codec.hpp"
#include "../core/emit_attempt_internal.hpp"
#include "../core/execution_context_internal.hpp"
#include "runtime_channel_session_impl.hpp"

namespace holoscan::detail {

RuntimeChannelSession::Impl::OutputState::AttemptDiagnosticLocation
RuntimeChannelSession::Impl::OutputState::attempt_diagnostic_location() const noexcept {
  if (direct_attempt_operator_id != 0U) {
    return {.operator_id = direct_attempt_operator_id,
            .operator_path = direct_attempt_operator_path(),
            .output_name = direct_attempt_output_name(),
            .operator_path_truncated = direct_attempt_path_truncated,
            .output_name_truncated = direct_attempt_name_truncated};
  }
  AttemptDiagnosticLocation result;
  if (session == nullptr || session->diagnostic_plan_ == nullptr)
    return result;
  // Ordinary owners have no prepared continuation state. Resolve their borrowed names only
  // after rejection, without allocating or retaining a per-output copy of plan metadata.
  const auto& plan = *session->diagnostic_plan_;
  const auto factory = std::ranges::find_if(plan.executable_factories.operators,
                                            [&](const auto& item) { return item.vertex == owner; });
  if (factory != plan.executable_factories.operators.end()) {
    result.operator_id = factory->operator_id;
    const auto parameter = std::ranges::find_if(plan.operator_parameters, [&](const auto& item) {
      return item.owner.id == factory->operator_id;
    });
    if (parameter != plan.operator_parameters.end()) {
      result.operator_path = bounded_diagnostic_text(parameter->operator_path, 128U);
      result.operator_path_truncated =
          result.operator_path.size() < parameter->operator_path.size();
    }
  }
  const auto planned_port = std::ranges::find(plan.ports, port, &PortPlanRecord::id);
  if (planned_port != plan.ports.end()) {
    result.output_name = bounded_diagnostic_text(planned_port->local_name, 96U);
    result.output_name_truncated = result.output_name.size() < planned_port->local_name.size();
  }
  return result;
}

Error RuntimeChannelSession::Impl::OutputState::direct_attempt_unsupported_error(
    const char* cause, const char* remedy) const noexcept {
  Error error{ErrorCode::kNotSupported};
  const auto location = attempt_diagnostic_location();
  const auto path = location.operator_path;
  const auto name = location.output_name;
  const auto shown_path = path.empty() ? std::string_view{"<unavailable>"} : path;
  const auto shown_name = name.empty() ? std::string_view{"<unavailable>"} : name;
  std::array<char, 768U> text{};
  std::snprintf(text.data(),
                text.size(),
                "RUNTIME_TRY_EMIT_UNSUPPORTED operator=%.*s operator_path_truncated=%s "
                "operator_id=%u output=%.*s output_name_truncated=%s output_id=%llu "
                "owner_vertex=%llu cause=%s "
                "remedy=%s",
                static_cast<int>(shown_path.size()),
                shown_path.data(),
                location.operator_path_truncated ? "true" : "false",
                location.operator_id,
                static_cast<int>(shown_name.size()),
                shown_name.data(),
                location.output_name_truncated ? "true" : "false",
                static_cast<unsigned long long>(port.value()),
                static_cast<unsigned long long>(owner.value),
                cause != nullptr ? cause : direct_attempt_unsupported_reason,
                remedy != nullptr
                    ? remedy
                    : "use ordinary emit or a supported direct blocking try_emit route");
  try {
    error.message.assign(text.data());
  } catch (...) {
    // Diagnostic allocation must not turn a typed, non-consuming rejection into termination.
  }
  return error;
}

expected<void, Error> RuntimeChannelSession::bind_continuation_work(
    VertexId owner, ExecutionWorkBinding* work) noexcept {
  if (!impl_ || work == nullptr || work->state == nullptr ||
      work->validate_publication == nullptr || work->record_blocked == nullptr)
    return make_unexpected(Error{ErrorCode::kInvalidArgument});
  for (const auto& output : impl_->outputs_) {
    if (output->owner != owner)
      continue;
    output->direct_attempt_failure_sink = {
        .state = work, .poison = [](void* opaque, ErrorCode error) noexcept {
          auto& binding = *static_cast<ExecutionWorkBinding*>(opaque);
          if (binding.action_error == ErrorCode::kSuccess)
            binding.action_error = error;
        }};
    output->validate_work_publication = [](void* opaque) noexcept {
      auto& binding = *static_cast<ExecutionWorkBinding*>(opaque);
      return binding.validate_publication(binding.state);
    };
  }
  return {};
}

void RuntimeChannelSession::clear_continuation_work(VertexId owner) noexcept {
  if (!impl_)
    return;
  for (const auto& output : impl_->outputs_) {
    if (output->owner == owner) {
      output->validate_work_publication = nullptr;
      output->direct_attempt_failure_sink = {};
    }
  }
}

expected<bool, Error> RuntimeChannelSession::cooperative_output_writable(
    PortId output, bool* publication_stopped) const noexcept {
  if (publication_stopped != nullptr)
    *publication_stopped = false;
  if (!impl_)
    return make_unexpected(Error{ErrorCode::kInvalidArgument});
  auto* state = impl_->find_output(output);
  if (state == nullptr)
    return make_unexpected(Error{ErrorCode::kNotFound});
  return impl_->direct_capacity_ready(*state, publication_stopped);
}

expected<EmitAttempt, Error> RuntimeChannelSession::Impl::OutputState::try_value(
    void* opaque, const void* value, EmitOptions options) noexcept {
  auto& state = *static_cast<OutputState*>(opaque);
  return state.try_publication(value, metadata_from_options(options, 0U));
}

expected<EmitAttempt, Error> RuntimeChannelSession::Impl::OutputState::try_sample(
    void* opaque, const void* sample) noexcept {
  auto& state = *static_cast<OutputState*>(opaque);
  if (sample == nullptr)
    return make_unexpected(Error{ErrorCode::kInvalidArgument});
  return state.try_publication(state.type_ops->sample_payload(sample),
                               *state.type_ops->sample_metadata(sample));
}

expected<RuntimeChannelSession::Impl::DirectAttemptOutcome, Error>
RuntimeChannelSession::Impl::OutputState::try_typed_publication(const void* value,
                                                                SampleMetadata metadata) noexcept {
  if (tensor_payload())
    return try_emit_tensor_value(*this, *static_cast<const Tensor*>(value), metadata);
  if (type_ops->codec_family == RuntimePayloadCodecFamily::kProcessLocalObject)
    return try_emit_process_local_object(*this, value, metadata);
  if (type_ops->codec_family == RuntimePayloadCodecFamily::kGeneratedSchema) {
    if (encode_scratch.data() == nullptr)
      return make_unexpected(Error{ErrorCode::kProtocolError});
    auto fields = validate_schema_fields(*this, value);
    if (!fields)
      return make_unexpected(std::move(fields).error());
    GeneratedSchemaEncodeContext context{
        .output = this, .payload = value, .sequence = next_sequence};
    const std::span<std::byte> destination{static_cast<std::byte*>(encode_scratch.data()),
                                           type_ops->wire_capacity};
    auto encoded = encode_generated_schema(&context, destination);
    if (!encoded)
      return make_unexpected(std::move(encoded).error());
    return try_emit_payload(destination.first(*encoded), metadata);
  }
  if (type_ops->codec_family == RuntimePayloadCodecFamily::kCustomPod) {
    if (!pod_identity || encode_scratch.data() == nullptr)
      return make_unexpected(Error{ErrorCode::kProtocolError});
    const std::span<const std::byte> source{static_cast<const std::byte*>(value),
                                            type_ops->payload_size};
    const std::span<std::byte> destination{static_cast<std::byte*>(encode_scratch.data()),
                                           type_ops->wire_capacity};
    auto encoded = channel_internal::PodFieldwiseCodec::encode_prevalidated(
        *pod_identity, source, destination);
    if (!encoded)
      return make_unexpected(std::move(encoded).error());
    return try_emit_payload(destination, metadata);
  }
  return try_emit_payload({static_cast<const std::byte*>(value), type_ops->wire_capacity},
                          metadata);
}

expected<EmitAttempt, Error> RuntimeChannelSession::Impl::OutputState::try_publication(
    const void* value, SampleMetadata metadata) noexcept {
  if (!active)
    return make_unexpected(Error{ErrorCode::kStaleEndpoint});
  auto* work = static_cast<ExecutionWorkBinding*>(direct_attempt_failure_sink.state);
  if (work == nullptr || !work->active || work->record_blocked == nullptr ||
      validate_work_publication == nullptr) {
    const auto location = attempt_diagnostic_location();
    return make_unexpected(describe_work_error(Error{ErrorCode::kInvalidArgument},
                                               WorkFailureReason::kInactive,
                                               OperatorRef{.id = location.operator_id},
                                               location.operator_path,
                                               port.value(),
                                               location.output_name,
                                               location.operator_path_truncated,
                                               location.output_name_truncated));
  }
  if (const ErrorCode refused = emit_authority_refusal(*this); refused != ErrorCode::kSuccess)
    return make_unexpected(describe_work_error(Error{refused},
                                               work->failure_reason,
                                               OperatorRef{.id = direct_attempt_operator_id},
                                               direct_attempt_operator_path(),
                                               port.value(),
                                               direct_attempt_output_name(),
                                               direct_attempt_path_truncated,
                                               direct_attempt_name_truncated));
  if (value == nullptr)
    return make_unexpected(Error{ErrorCode::kInvalidArgument});
  // A missing cold route proof is an invocation error before any encoding or ownership transfer.
  if (direct_attempt_claims.empty() || has_endpoints() || tensor_schema_payload())
    return make_unexpected(direct_attempt_unsupported_error());
  auto attempted = try_typed_publication(value, metadata);
  if (!attempted)
    return make_unexpected(std::move(attempted).error());
  if (*attempted == DirectAttemptOutcome::kBlocked) {
    auto blocked = work->record_blocked(work->state, port.value());
    if (!blocked)
      return make_unexpected(describe_work_error(std::move(blocked).error(),
                                                 work->failure_reason,
                                                 OperatorRef{.id = direct_attempt_operator_id},
                                                 direct_attempt_operator_path(),
                                                 port.value(),
                                                 direct_attempt_output_name(),
                                                 direct_attempt_path_truncated,
                                                 direct_attempt_name_truncated));
    return blocked;
  }
  return EmitAttemptAccess::accepted();
}

}  // namespace holoscan::detail
