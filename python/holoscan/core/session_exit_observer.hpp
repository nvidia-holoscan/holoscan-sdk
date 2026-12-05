/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <memory>

namespace holoscan::python::detail {
class ProcessRunRegistry;

// Exit-only native worker. Its guard always settles reporting before registry pins can move.
class SessionExitObserver final {
 public:
  explicit SessionExitObserver(ProcessRunRegistry& registry);
  ~SessionExitObserver() noexcept;
  SessionExitObserver(const SessionExitObserver&) = delete;
  SessionExitObserver& operator=(const SessionExitObserver&) = delete;
  void stop();

 private:
  struct State;
  std::unique_ptr<State> state_;
};
}  // namespace holoscan::python::detail
