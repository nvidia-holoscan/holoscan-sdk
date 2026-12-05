/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <holoscan/core/lifecycle.hpp>

#include <holoscan/core/hosted_parameter_snapshot.hpp>
#include <utility>

#include "diagnostic_context.hpp"
#include "lifecycle_context_internal.hpp"

namespace holoscan {

expected<std::shared_ptr<NativeResource>, Error> LifecycleContext::resource_slot(
    const void* slot, const std::type_info& type) const noexcept {
  if (state_ == nullptr || state_->resource == nullptr) {
    return make_unexpected(Error{ErrorCode::kLifecycleInvalidCallingContext});
  }
  return state_->resource(state_->service_state, slot, type);
}

void LifecycleContext::report_error(ErrorCode code, std::string_view message) noexcept {
  if (state_ != nullptr && state_->diagnostic_capture != nullptr &&
      state_->diagnostic_capture->count == 0U) {
    state_->diagnostic_capture->append(code, message);
  }
}

CancellationView LifecycleContext::cancellation() const noexcept {
  if (state_ == nullptr) {
    return CancellationView{};
  }
  return CancellationView{state_->cancellation_source != nullptr ? state_->cancellation_source
                                                                 : &state_->cancellation_requested};
}

const void* LifecycleContext::parameter_address(const void* exact_type) const noexcept {
  if (state_ == nullptr || state_->params == nullptr || state_->params_type != exact_type) {
    return nullptr;
  }
  return state_->params;
}

ParamGeneration LifecycleContext::params_generation() const noexcept {
  return state_ != nullptr ? state_->params_generation : ParamGeneration{};
}

LifecycleTransitionPhase LifecycleContext::transition_phase() const noexcept {
  return state_ != nullptr ? state_->phase : LifecycleTransitionPhase::kNone;
}

expected<ClockRef, Error> LifecycleContext::resolve_clock(
    ClockKey key) const noexcept {  // NOLINT(performance-unnecessary-value-param)
  if (state_ == nullptr || state_->resolve_clock == nullptr) {
    return make_unexpected(Error{ErrorCode::kLifecycleInvalidCallingContext});
  }
  return state_->resolve_clock(state_->service_state, key);
}

expected<BindingOrigin, Error> LifecycleContext::binding_origin_source(
    SourceId source, ReadinessSourceKind kind, std::uint64_t provenance) const noexcept {
  if (state_ == nullptr || state_->binding_origin == nullptr) {
    return make_unexpected(Error{ErrorCode::kLifecycleInvalidCallingContext});
  }
  return state_->binding_origin(state_->service_state, source, kind, provenance);
}

expected<NotificationSender, Error> LifecycleContext::notification_sender(
    NotificationSource& source) const noexcept {
  if (state_ == nullptr || state_->notification_sender == nullptr) {
    return make_unexpected(Error{ErrorCode::kLifecycleInvalidCallingContext});
  }
  return state_->notification_sender(state_->service_state, source);
}

expected<OperatorRef, Error> LifecycleContext::restart_target(OperatorRef plan_ref) const noexcept {
  if (state_ == nullptr || state_->restart_target == nullptr) {
    return make_unexpected(Error{ErrorCode::kLifecycleInvalidCallingContext});
  }
  return state_->restart_target(state_->service_state, plan_ref);
}

expected<OperatorRef, Error> LifecycleContext::restart_target(
    const OperatorPath& path) const noexcept {
  if (state_ == nullptr || state_->restart_path == nullptr) {
    return make_unexpected(Error{ErrorCode::kLifecycleInvalidCallingContext});
  }
  return state_->restart_path(state_->service_state, path);
}

void LifecycleContext::record_callback_failure(Error error) noexcept {
  if (state_ != nullptr && state_->report_failure != nullptr) {
    state_->report_failure(state_->service_state, std::move(error));
  }
}

expected<void, Error> LifecycleContext::bind_nominal_rate_port(const void* output,
                                                               Rate value) noexcept {
  if (state_ == nullptr || state_->bind_nominal_rate == nullptr) {
    return make_unexpected(
        Error{ErrorCode::kLifecycleInvalidCallingContext, "PORT_RATE_BIND_NOT_AUTHORIZED"});
  }
  if (output == nullptr) {
    return make_unexpected(Error{ErrorCode::kInvalidArgument, "PORT_RATE_BIND_NOT_AUTHORIZED"});
  }
  return state_->bind_nominal_rate(state_->rate_state, output, value);
}

expected<PortRateView, Error> LifecycleContext::rate_port(const void* declaration,
                                                          bool output) const noexcept {
  if (state_ == nullptr || state_->resolve_rate == nullptr) {
    return make_unexpected(
        Error{ErrorCode::kLifecycleInvalidCallingContext, "PORT_RATE_VIEW_INVALID"});
  }
  if (declaration == nullptr) {
    return make_unexpected(Error{ErrorCode::kInvalidArgument, "PORT_RATE_VIEW_INVALID"});
  }
  return state_->resolve_rate(state_->rate_state, declaration, output);
}

expected<void, Error> LifecycleContext::reject_tensor_binding(Error error) noexcept {
  if (state_ == nullptr || state_->reject_tensor_binding == nullptr) {
    return make_unexpected(std::move(error));
  }
  return state_->reject_tensor_binding(state_->service_state, std::move(error));
}

expected<void, Error> LifecycleContext::bind_tensor_facts_port(
    const void* declaration, bool output, const TensorRepresentation& representation,
    const std::optional<TensorBounds>& bounds) noexcept {
  if (state_ == nullptr || state_->bind_tensor_facts == nullptr) {
    return make_unexpected(
        Error{ErrorCode::kLifecycleInvalidCallingContext, "PORT_TENSOR_BIND_NOT_AUTHORIZED"});
  }
  if (declaration == nullptr) {
    return reject_tensor_binding(
        Error{ErrorCode::kInvalidArgument, "PORT_TENSOR_BIND_NOT_AUTHORIZED"});
  }
  return state_->bind_tensor_facts(
      state_->service_state, declaration, output, representation, bounds);
}

}  // namespace holoscan

namespace holoscan::detail {
expected<const HostedParameterSnapshot*, Error> HostedResourceFactoryAccess::params(
    const LifecycleContext& context) noexcept {
  if (context.state_ == nullptr || context.state_->params == nullptr)
    return make_unexpected(Error{ErrorCode::kLifecycleInvalidCallingContext});
  const auto* descriptor = context.state_->params_descriptor;
  // The selected generation store and defining Operator share this local token. Compare it
  // before using the descriptor's cross-DSO C++ identity; Core's own token may be different.
  if (descriptor == nullptr || descriptor->local_type_token == nullptr ||
      descriptor->local_type_token != context.state_->params_type ||
      descriptor->local_type_info == nullptr)
    return make_unexpected(Error{ErrorCode::kIncompatible});
  const auto matches = [&](const ParamTypeDescriptor& expected) noexcept {
    return *descriptor->local_type_info == *expected.local_type_info &&
           descriptor->object_size == expected.object_size &&
           descriptor->object_alignment == expected.object_alignment;
  };
  if (matches(param_type_descriptor<NoParams>()))
    return static_cast<const HostedParameterSnapshot*>(nullptr);
  if (matches(param_type_descriptor<HostedParameterSnapshot>()))
    return static_cast<const HostedParameterSnapshot*>(context.state_->params);
  return make_unexpected(Error{ErrorCode::kIncompatible});
}
}  // namespace holoscan::detail
