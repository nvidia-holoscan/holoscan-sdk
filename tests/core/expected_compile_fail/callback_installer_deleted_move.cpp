/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// REQ: OPERATOR-081
#include <holoscan/essential/callback_readiness.hpp>

using namespace holoscan;
using namespace holoscan::essential;

struct Installer {
  Installer() = default;
  Installer(const Installer&) = default;
  Installer(Installer&&) = delete;
  CallbackRegistration operator()(CallbackEmitter) { return {}; }
};
void reject_rvalue(CallbackNotificationBinding& binding, LifecycleContext& context) {
  static_cast<void>(binding.bind(context, Installer{}));
}
