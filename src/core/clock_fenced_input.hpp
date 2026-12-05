/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <cstdint>
#include <span>

#include <holoscan/core/temporal_plan.hpp>

namespace holoscan::detail {

// Shared cold predicate for pool budgeting, Channel materialization, and startup enablement.
// A normalized clock trigger has no input driver; input-triggered drains need no tick survivors.
[[nodiscard]] inline bool clock_fences_drain_input(
    PortId input, std::uint64_t owner, std::span<const InputSelectionPlanRecord> selections,
    std::span<const TemporalTriggerPlanRecord> triggers) noexcept {
  return std::any_of(selections.begin(),
                     selections.end(),
                     [&](const auto& selection) {
                       return selection.input == input &&
                              selection.selector == InputSelectorKind::kDrainAll;
                     }) &&
         std::any_of(triggers.begin(), triggers.end(), [&](const auto& trigger) {
           return trigger.owner.id == owner && trigger.kind == TemporalRecordTriggerKind::kClock &&
                  trigger.trigger_input != input;
         });
}

}  // namespace holoscan::detail
