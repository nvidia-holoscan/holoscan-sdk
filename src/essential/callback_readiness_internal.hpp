/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <holoscan/essential/callback_readiness.hpp>

namespace holoscan::detail {
struct NativeCallbackIngress;
}  // namespace holoscan::detail

namespace holoscan::essential::detail {
// Matched-build language adapters validate before acquiring their callable capture.
struct CallbackBindingAccess {
  static HOLOSCAN_ESSENTIAL_EXPORT expected<bool, Error> preflight(CallbackNotificationBinding&,
                                                                   LifecycleContext&) noexcept;
  static CallbackEmitter make(holoscan::detail::NativeCallbackIngress);
  static bool valid(const CallbackRegistration&) noexcept;
};
}  // namespace holoscan::essential::detail
