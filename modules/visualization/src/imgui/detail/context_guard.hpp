/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <mutex>

#include <holoviz/imgui/vendor/imgui.h>

namespace holoviz::glfw {
// Defined in window_systems/glfw_window.cpp; declared here so this header stays GLFW-free.
std::recursive_mutex& window_system_mutex();
}  // namespace holoviz::glfw

namespace holoviz::imgui::detail {

/// The process-wide ImGui boundary. ImGui's current context is one process-global pointer in
/// libholoviz, shared by every renderer, text renderer, and operator DSO, and the input
/// callbacks install_input_callbacks() registers write a renderer's context from whichever
/// thread runs poll_window_events(). Hold this lock across every switch of the current context
/// and every use of a context: creation, frame building (including the caller's render_ui()
/// callback), input delivery, and destruction. Construct it before any ContextGuard, so the
/// guard restores the previous context while the lock is still held.
///
/// It is the window-system lock itself, not a separate mutex: poll_window_events() already
/// holds that lock while it runs the input callbacks, and a render_ui() callback may call
/// window APIs that take it. One lock keeps a single order. It is recursive, so nested
/// HoloViz calls on the holding thread proceed.
class ContextLock {
 public:
  ContextLock() : lock_(glfw::window_system_mutex()) {}
  ContextLock(const ContextLock&) = delete;
  ContextLock& operator=(const ContextLock&) = delete;
  ContextLock(ContextLock&&) = delete;
  ContextLock& operator=(ContextLock&&) = delete;
  ~ContextLock() = default;

 private:
  std::lock_guard<std::recursive_mutex> lock_;
};

/// Restores the previously current ImGui context on scope exit. Pair it with a ContextLock
/// constructed first; the restore is only meaningful while that lock is held. Every imgui-module
/// entry point that switches the process-global current context takes one of these
/// right after its ContextLock, so the caller's own ImGui context (if any) is unchanged
/// on return. Guards nest safely (LIFO restore). Do NOT use around
/// ImGui::DestroyContext of the guarded context — restoring a destroyed context
/// would leave a dangling current pointer; destroy() handles that case explicitly.
class ContextGuard {
 public:
  ContextGuard() : previous_(ImGui::GetCurrentContext()) {}
  ContextGuard(const ContextGuard&) = delete;
  ContextGuard& operator=(const ContextGuard&) = delete;
  ContextGuard(ContextGuard&&) = delete;
  ContextGuard& operator=(ContextGuard&&) = delete;
  ~ContextGuard() { ImGui::SetCurrentContext(previous_); }

 private:
  ImGuiContext* previous_;
};

}  // namespace holoviz::imgui::detail
