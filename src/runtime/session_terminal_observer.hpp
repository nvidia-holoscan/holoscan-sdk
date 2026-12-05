/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <memory>

#include <holoscan/holoscan_core_export.h>
#include <holoscan/core/errors.hpp>
#include <holoscan/core/expected.hpp>
#include <holoscan/core/run_session.hpp>

namespace holoscan::detail {

/// Source-private language-adapter notification. Terminal readiness is not physical join.
/// The observer must only enqueue native control work; it must not join or enter Python here.
class RunSessionTerminalObserver {
 public:
  virtual ~RunSessionTerminalObserver() = default;
  virtual void terminal_ready() noexcept = 0;
};

/// Install one native observer, or notify it immediately if terminal state was already published.
/// Duplicate registration rejects without replacing the first observer. Runtime releases its
/// retained observer before notification, so the adapter may safely queue the sole join owner.
[[nodiscard]] HOLOSCAN_CORE_EXPORT expected<void, Error> observe_session_terminal(
    const RunSession& session, std::shared_ptr<RunSessionTerminalObserver> observer);

}  // namespace holoscan::detail
