/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <string_view>

namespace holoscan::detail {
// v14 combines v13 continuation owner/seed policy with GPU-resident selection/reason
// and CUDA condition-kernel records from the independently published GPU v12 shape.
// Earlier main/readiness v10, continuation v11, parent/GPU v12 and continuation v13
// artifacts are distinct incompatible shapes; none is an alias for this schema.
// Artifact production, profile admission and package support must agree on this identity.
inline constexpr std::string_view kExecutionPlanSchema = "holoscan.execution_plan.private.v14";
}  // namespace holoscan::detail
