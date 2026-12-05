/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <string_view>

#include <holoscan/core/lifecycle_types.hpp>

namespace holoscan::detail {

/// Return the stage name that runtime diagnostics print, such as "WarmUp" for \c kWarmUp.
[[nodiscard]] constexpr std::string_view lifecycle_stage_name(LifecycleStage stage) noexcept {
  switch (stage) {
    case LifecycleStage::kConfigure:
      return "Configure";
    case LifecycleStage::kDiscover:
      return "Discover";
    case LifecycleStage::kAllocate:
      return "Allocate";
    case LifecycleStage::kWarmUp:
      return "WarmUp";
    case LifecycleStage::kArm:
      return "Arm";
    case LifecycleStage::kStart:
      return "Start";
    case LifecycleStage::kStop:
      return "Stop";
    case LifecycleStage::kRelease:
      return "Release";
  }
  return "unknown";
}

}  // namespace holoscan::detail
