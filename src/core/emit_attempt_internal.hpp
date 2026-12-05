/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <holoscan/core/emit_attempt.hpp>

namespace holoscan::detail {

struct EmitAttemptAccess {
  [[nodiscard]] static EmitAttempt accepted() noexcept { return EmitAttempt{std::nullopt}; }
  [[nodiscard]] static CapacityWaitToken token(OperatorRef owner, Tag origin, Tag turn,
                                               std::uint32_t output,
                                               std::uint64_t attempt) noexcept {
    CapacityWaitToken result;
    result.owner_ = owner;
    result.origin_ = origin;
    result.turn_ = turn;
    result.output_ = output;
    result.attempt_ = attempt;
    return result;
  }
  [[nodiscard]] static EmitAttempt blocked(const CapacityWaitToken& token) noexcept {
    return EmitAttempt{token};
  }
  [[nodiscard]] static std::uint32_t output(const CapacityWaitToken& token) noexcept {
    return token.output_;
  }
};

}  // namespace holoscan::detail
