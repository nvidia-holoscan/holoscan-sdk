// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Sanctioned test seam for the process-wide ImGui boundary (imgui/detail/context_guard.hpp,
// ContextLock): lets a concurrency test observe, without timing, that the boundary is held
// while another thread runs a render_ui() callback. Production code never calls it. ImGui- and
// GLFW-header-free so test targets can include it directly.

#pragma once

#include <holoviz/holoviz_export.h>

namespace holoviz::imgui::detail {

/// Return true when the calling thread can acquire the ImGui boundary right now (it is then
/// released again), false when another thread holds it. The boundary is recursive, so a call
/// from the holding thread itself returns true.
[[nodiscard]] HOLOVIZ_EXPORT bool context_lock_available_for_test();

}  // namespace holoviz::imgui::detail
