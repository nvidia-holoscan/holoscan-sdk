/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <holoscan/core/readiness_source.hpp>

namespace holoscan::detail {
// Closed Core/Essential bridge. The sender retains the finite record addressed by state;
// neither this value nor its copies retain a Runtime session or extend admission.
struct NativeCallbackIngress {
  NotificationSender sender;
  void* state{};
  expected<void, Error> (*fail)(void*, const Error&) noexcept {};
};
}  // namespace holoscan::detail
