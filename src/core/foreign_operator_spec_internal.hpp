/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <holoscan/core/foreign_operator.hpp>

namespace holoscan::detail {
// The language adapter must hold its checked callback borrow throughout the visitor call.
struct ForeignOperatorSpecAccess {
  static OperatorSpec& native(ForeignOperatorSpec& spec) noexcept { return *spec.spec_; }
};
}  // namespace holoscan::detail
