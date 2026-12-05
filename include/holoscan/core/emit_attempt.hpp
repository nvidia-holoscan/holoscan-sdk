/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <optional>

#include <holoscan/core/operator_ref.hpp>
#include <holoscan/core/tag.hpp>

namespace holoscan {
namespace detail {
struct EmitAttemptAccess;
}  // namespace detail

/// @brief Name the capacity condition of one unaccepted cooperative publication attempt.
///
/// This owning, fixed-size value retains no payload, callback facade, reservation, or waiter.
/// Register it only on its creating live work turn with
/// ExecutionContext::request_continuation_when_writable(). Copies grant no authority in another
/// turn, Operator, or RunSession. Destroying a token does not resolve the blocked obligation.
class CapacityWaitToken {
 public:
  /// @brief Copy the same bounded attempt identity without registering another wait.
  CapacityWaitToken(const CapacityWaitToken&) noexcept = default;
  /// @brief Replace this value with the same bounded attempt identity as another token.
  CapacityWaitToken& operator=(const CapacityWaitToken&) noexcept = default;

  /// @brief Compare complete attempt identities without acquiring scheduling authority.
  /// @param lhs First token.
  /// @param rhs Second token.
  /// @return Whether both values name the same attempt.
  friend bool operator==(const CapacityWaitToken& lhs,
                         const CapacityWaitToken& rhs) noexcept = default;

 private:
  CapacityWaitToken() = default;
  OperatorRef owner_{};
  Tag origin_{};
  Tag turn_{};
  std::uint32_t output_{};
  std::uint64_t attempt_{};
  friend struct detail::EmitAttemptAccess;
};

/// @brief Report accepted publication or proven capacity pressure with nothing accepted.
///
/// A blocked result leaves the supplied owner usable and carries the only matching wait token.
/// The application owns that payload across turns. Partial or indeterminate publication is a
/// typed terminal error, never a blocked result or permission to retry.
class EmitAttempt {
 public:
  /// @brief Return whether the complete supported route accepted the publication.
  /// @return True only after successful publication.
  [[nodiscard]] bool accepted() const noexcept { return !token_.has_value(); }
  /// @brief Return whether the attempt accepted nothing because capacity was unavailable.
  /// @return True only after all reservations have been released without publication.
  [[nodiscard]] bool blocked() const noexcept { return token_.has_value(); }
  /// @brief Return the capacity token when this attempt was blocked.
  /// @return An owning token copy for a blocked attempt, otherwise no value.
  [[nodiscard]] std::optional<CapacityWaitToken> wait_token() const noexcept { return token_; }

 private:
  explicit EmitAttempt(std::optional<CapacityWaitToken> token) noexcept : token_(token) {}
  std::optional<CapacityWaitToken> token_;
  friend struct detail::EmitAttemptAccess;
};

}  // namespace holoscan
