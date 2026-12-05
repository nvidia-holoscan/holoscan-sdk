/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <holoscan/core/errors.hpp>
#include <holoscan/core/expected.hpp>

namespace holoscan::detail {

/// @brief Reserve the process registry shared with explicit and transient managed domains.
/// @return Success, resource exhaustion if ownership is unavailable, or not supported on an
/// unsupported platform or when the registry was inherited across fork.
[[nodiscard]] expected<void, Error> claim_late_shutdown_signals();
/// @brief Make a late-owned registry available to subsequent signal owners.
/// @pre The caller owns the reservation and has successfully restored all changed signal state.
/// @note Do nothing on unsupported platforms or with an inherited registry.
void release_late_shutdown_signals() noexcept;
/// @brief Permanently reject subsequent late and managed signal ownership after cleanup failure.
/// @pre The caller owns the late reservation.
/// @note This contains ownership conflicts; it does not restore process signal state. The
/// application must exit or restart. Inherited registries and unsupported platforms are untouched.
void poison_late_shutdown_signals() noexcept;

}  // namespace holoscan::detail
