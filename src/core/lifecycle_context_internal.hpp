/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <atomic>
#include <memory>
#include <optional>

#include <holoscan/core/lifecycle.hpp>

namespace holoscan::detail {

struct DiagnosticCapture;
struct RunReadinessAttachment;
struct RunReadinessIdentity;

using LifecycleClockResolver = expected<ClockRef, Error> (*)(void*, const ClockKey&) noexcept;
using LifecycleNotificationResolver =
    expected<NotificationSender, Error> (*)(void*, NotificationSource&) noexcept;
using LifecycleTargetResolver = expected<OperatorRef, Error> (*)(void*, OperatorRef) noexcept;
using LifecyclePathResolver = expected<OperatorRef, Error> (*)(void*, const OperatorPath&) noexcept;
using LifecycleRateBinder = expected<void, Error> (*)(void*, const void*, Rate) noexcept;
using PortRateResolver = expected<PortRateView, Error> (*)(void*, const void*, bool) noexcept;
using LifecycleTensorFactBinder =
    expected<void, Error> (*)(void*, const void*, bool, const TensorRepresentation&,
                              const std::optional<TensorBounds>&) noexcept;
using LifecycleTensorBindingRejector = expected<void, Error> (*)(void*, Error) noexcept;
using LifecycleFailureReporter = void (*)(void*, Error) noexcept;

/// Callback-lifetime state populated by the lifecycle executor or private conformance fixture.
/// Process-local type tokens and operation pointers never enter a Graph snapshot or plan record.
struct LifecycleContextState {
  std::atomic_bool cancellation_requested{false};
  const std::atomic_bool* cancellation_source{};
  const void* params{};
  const void* params_type{};
  // Defining descriptor for the selected pin; borrowed only through this callback.
  const ParamTypeDescriptor* params_descriptor{};
  ParamGeneration params_generation{};
  LifecycleTransitionPhase phase{LifecycleTransitionPhase::kNone};
  void* service_state{};
  LifecycleClockResolver resolve_clock{};
  LifecycleNotificationResolver notification_sender{};
  LifecycleTargetResolver restart_target{};
  LifecyclePathResolver restart_path{};
  LifecycleFailureReporter report_failure{};
  void* rate_state{};
  LifecycleRateBinder bind_nominal_rate{};
  PortRateResolver resolve_rate{};
  LifecycleTensorFactBinder bind_tensor_facts{};
  LifecycleTensorBindingRejector reject_tensor_binding{};
  DiagnosticCapture* diagnostic_capture{};
  expected<std::shared_ptr<NativeResource>, Error> (*resource)(void*, const void*,
                                                               const std::type_info&) noexcept {};
  expected<BindingOrigin, Error> (*binding_origin)(void*, SourceId, ReadinessSourceKind,
                                                   std::uint64_t) noexcept {};
  expected<void, Error> (*bind_readiness)(
      void*, const void*, ReadinessBindingFamily,
      expected<std::shared_ptr<RunReadinessAttachment>, Error>) noexcept {};
  expected<bool, Error> (*preflight_readiness)(void*, const void*,
                                               ReadinessBindingFamily) noexcept {};
  expected<std::shared_ptr<RunReadinessIdentity>, Error> (*readiness_identity)(
      void*, const void*, ReadinessBindingFamily) noexcept {};
};

}  // namespace holoscan::detail
