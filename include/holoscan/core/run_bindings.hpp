/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <memory>

#include <holoscan/holoscan_core_export.h>

namespace holoscan {
namespace detail {
struct RunBindingState;
struct RunBindingsAccess;
}  // namespace detail

/// @brief Stage live native attachments for exactly one run.
///
/// Module attachment helpers capture their resources immediately. Moving transfers ownership;
/// destruction of an unused set releases its captures. Run admission consumes the set, and its
/// session retains those captures through observer/callback cleanup. A moved or consumed set
/// rejects attachment and cannot be used for another run. Construct a fresh set for Plan reuse.
/// @note Calls that stage, move, consume or destroy the same set require external synchronization.
/// Independent sets may be prepared separately; copying a selector does not share staging state.
class HOLOSCAN_CORE_EXPORT RunBindings {
 public:
  RunBindings();
  ~RunBindings();
  RunBindings(RunBindings&&) noexcept;
  RunBindings& operator=(RunBindings&&) noexcept;
  RunBindings(const RunBindings&) = delete;
  RunBindings& operator=(const RunBindings&) = delete;

 private:
  std::unique_ptr<detail::RunBindingState> state_;
  friend struct detail::RunBindingsAccess;
};

}  // namespace holoscan
