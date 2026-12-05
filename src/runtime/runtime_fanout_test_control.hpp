/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <chrono>
#include <cstdint>
#include <optional>

#include <holoscan/core/port_types.hpp>

namespace holoscan::detail {

enum class RuntimeFanoutObservationPoint : std::uint8_t {
  kAdmissionCompleted,
  kReadyHintStarted,
  kReadyHintReturned,
};

/// Private, attempt-owned attribution. Callbacks must not block, allocate, or call Runtime. The
/// observation callback runs after the attributed receive has released its locks, and reports the
/// sequence that receive admitted. Callbacks may run concurrently on different threads (concurrent
/// admission runs without the channel scan lock). The control and context outlive the joined
/// session.
struct RuntimeFanoutTestControl {
  // Turn off the default publication credit check, for A/B runs and for tests of the HoloMQ
  // partial and indeterminate outcomes it otherwise prevents.
  bool disable_publication_credits{};
  // Leave a pump-served subscriber whose staged transport head is blocked visible to the pump's
  // wait, without the readiness mask or the release wake, for A/B runs.
  bool disable_blocked_head_wake{};
  // Replace the pump's spin before it hides a blocked head, for tests and tuning runs.
  std::optional<std::chrono::nanoseconds> blocked_head_spin;
  /// Supply optional monotonic nanoseconds for deterministic blocked-head transitions.
  /// The callback shares context below, starts above the zero sentinel, and must not block,
  /// allocate, or call Runtime. It changes the observed time only, never the configured spin
  /// duration; a null callback selects the steady clock. Keep context alive through session join.
  std::int64_t (*blocked_head_now_ns)(void*) noexcept {};
  void* context{};
  void (*observe)(void*, PortId, std::uint64_t, RuntimeFanoutObservationPoint) noexcept {};
};

}  // namespace holoscan::detail
