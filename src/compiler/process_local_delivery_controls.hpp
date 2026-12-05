/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>

#include "process_local_fanout_experiment.hpp"

namespace holoscan::detail {

/// Which process-local HoloMQ services a plan delivers inside the producer's emit().
enum class ProcessLocalEmitAdmissionScope : std::uint8_t {
  /// Every HoloMQ service keeps event wake or pump delivery.
  kNone,
  /// Inline and serialized-schema payloads, either queue policy, and drop-oldest host-memory Tensor
  /// and descriptor payloads (default).
  kInlinePayloads,
  /// Also blocking and device Tensor and descriptor payloads (private experiment).
  kAllSupported,
};

/// Source-private controls over how compilation realizes process-local delivery, for exact A/B
/// comparisons. compile() uses the defaults; each compile_with_process_local_*() wrapper selects
/// one preset below. The presets encode the implications between controls, so a caller sets one
/// preset rather than individual flags.
struct ProcessLocalDeliveryControls {
  /// Route direct-retention edges through HoloMQ, as before direct retention existed.
  bool force_holomq_inline{};
  /// Keep event attachment on every HoloMQ service: no delivery inside emit().
  bool force_holomq_event_wake{};
  /// Keep drop-oldest fanout families on HoloMQ, as before direct fanout existed, while fanout-one
  /// edges keep direct retention.
  bool force_holomq_fanout{};
  /// Serve every process-local HoloMQ service from the pump, as before delivery inside emit().
  bool force_pump_delivery{};
  /// Restricted fanout experiment; production plans keep it disabled.
  ProcessLocalFanoutExperiment fanout_experiment{ProcessLocalFanoutExperiment::kDisabled};

  /// Which services are delivered inside emit(): none under pump delivery or a forced event wake,
  /// every supported one under the emit-recipients experiment, and inline payloads otherwise.
  [[nodiscard]] constexpr ProcessLocalEmitAdmissionScope emit_admission_scope() const noexcept {
    if (force_pump_delivery || force_holomq_event_wake) {
      return ProcessLocalEmitAdmissionScope::kNone;
    }
    return fanout_experiment == ProcessLocalFanoutExperiment::kEmitRecipients
               ? ProcessLocalEmitAdmissionScope::kAllSupported
               : ProcessLocalEmitAdmissionScope::kInlinePayloads;
  }

  /// Whether drop-oldest fanout families may be stored directly into every recipient.
  [[nodiscard]] constexpr bool direct_fanout_allowed() const noexcept {
    return !force_holomq_inline && !force_holomq_fanout;
  }

  /// compile_with_process_local_holomq(): every process-local edge on HoloMQ.
  [[nodiscard]] static constexpr ProcessLocalDeliveryControls holomq() noexcept {
    return {.force_holomq_inline = true};
  }

  /// compile_with_process_local_holomq_fanout(): fanout families on HoloMQ.
  [[nodiscard]] static constexpr ProcessLocalDeliveryControls holomq_fanout() noexcept {
    return {.force_holomq_fanout = true};
  }

  /// compile_with_process_local_holomq_event_wake(): every edge on HoloMQ with event wake, which
  /// needs HoloMQ inline delivery.
  [[nodiscard]] static constexpr ProcessLocalDeliveryControls holomq_event_wake() noexcept {
    return {.force_holomq_inline = true, .force_holomq_event_wake = true};
  }

  /// compile_with_process_local_pump_delivery(): pump delivery compares HoloMQ realizations, so
  /// fanout families stay on HoloMQ; `holomq_inline` also moves fanout-one edges there.
  [[nodiscard]] static constexpr ProcessLocalDeliveryControls pump_delivery(
      const bool holomq_inline = false) noexcept {
    return {.force_holomq_inline = holomq_inline,
            .force_holomq_fanout = true,
            .force_pump_delivery = true};
  }

  /// compile_with_process_local_fanout_experiment(): the experiment measures HoloMQ fanout, so
  /// fanout families stay on HoloMQ.
  [[nodiscard]] static constexpr ProcessLocalDeliveryControls fanout_experiment_arm(
      const ProcessLocalFanoutExperiment experiment) noexcept {
    return {.force_holomq_fanout = true, .fanout_experiment = experiment};
  }
};

}  // namespace holoscan::detail
