/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// REQ: OPERATOR-081
#include <holoscan/essential/callback_readiness.hpp>

using namespace holoscan;
using namespace holoscan::essential;

void reject_result(CallbackNotificationBinding& binding, LifecycleContext& context) {
  static_cast<void>(binding.bind(context, [](CallbackEmitter) { return 42; }));
}
