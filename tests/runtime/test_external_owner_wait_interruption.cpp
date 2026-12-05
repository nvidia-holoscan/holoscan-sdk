/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <array>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstddef>

#include <gtest/gtest.h>

#include "runtime/source_wait.hpp"

namespace {
using namespace std::chrono_literals;
using holoscan::detail::RuntimeWakeState;

enum class WaitScript { kInterruptThenTimeout, kInterruptAndToken, kError, kInvalidControl };

// This target links the production wait translation unit with a syscall wrapper. It never
// installs an alternate syscall implementation in the SDK library or changes ordinary tests.
struct WaitScriptState {
  WaitScript script{WaitScript::kInterruptThenTimeout};
  RuntimeWakeState* wake{};
  std::size_t calls{};
  std::array<std::chrono::nanoseconds, 2> timeouts{};
};

WaitScriptState& script_state() {
  static constinit WaitScriptState state;
  return state;
}
}  // namespace

extern "C" int __wrap_ppoll(pollfd* descriptors, nfds_t count, const timespec* timeout,
                            const sigset_t*) {
  auto& state = script_state();
  const auto call = state.calls++;
  if (call < state.timeouts.size() && timeout != nullptr) {
    state.timeouts[call] =
        std::chrono::seconds{timeout->tv_sec} + std::chrono::nanoseconds{timeout->tv_nsec};
  }
  if (call != 0U && state.script == WaitScript::kInterruptThenTimeout) {
    for (nfds_t index = 0U; index < count; ++index) {
      descriptors[index].revents = 0;
    }
    return 0;
  }
  for (nfds_t index = 0U; index < count; ++index) {
    descriptors[index].revents = POLLNVAL;
  }
  if (state.script == WaitScript::kInvalidControl) {
    return 1;
  }
  if (state.script == WaitScript::kInterruptAndToken && state.wake != nullptr) {
    state.wake->signal();
  }
  errno = state.script == WaitScript::kError ? EIO : EINTR;
  return -1;
}

namespace {

// REQ: RUNTIME-104
TEST(ExternalOwnerWaitInterruption, PoisonedInterruptedReventsDoNotFailOrExtendDeadline) {
  RuntimeWakeState wake;
  ASSERT_TRUE(wake.prepare_external_wait());
  script_state() = {};
  std::array<pollfd, 1> descriptors{{{wake.external_control_descriptor(), POLLIN, 0}}};
  const auto waited = wake.wait_until_external(descriptors, std::chrono::steady_clock::now() + 5s);
  EXPECT_FALSE(waited.awakened);
  EXPECT_TRUE(waited.descriptors_observed);
  EXPECT_FALSE(wake.failed());
  EXPECT_EQ(descriptors.front().revents, 0);
  ASSERT_EQ(script_state().calls, 2U);
  EXPECT_GT(script_state().timeouts[1], 0ns);
  EXPECT_LE(script_state().timeouts[1], script_state().timeouts[0]);
  EXPECT_LE(script_state().timeouts[0], 5s);
}

// REQ: RUNTIME-104
TEST(ExternalOwnerWaitInterruption, TokenAfterInterruptHasNoDescriptorCoverage) {
  RuntimeWakeState wake;
  ASSERT_TRUE(wake.prepare_external_wait());
  script_state() = {.script = WaitScript::kInterruptAndToken, .wake = &wake};
  std::array<pollfd, 1> descriptors{{{wake.external_control_descriptor(), POLLIN, 0}}};
  const auto waited = wake.wait_until_external(descriptors, std::chrono::steady_clock::now() + 5s);
  EXPECT_TRUE(waited.awakened);
  EXPECT_FALSE(waited.descriptors_observed);
  EXPECT_FALSE(wake.failed());
  EXPECT_EQ(descriptors.front().revents, 0);
  EXPECT_EQ(script_state().calls, 1U);
}

// REQ: RUNTIME-104
TEST(ExternalOwnerWaitInterruption, SyscallAndControlErrorsDiscardCoverageAndRevents) {
  for (const auto script : {WaitScript::kError, WaitScript::kInvalidControl}) {
    RuntimeWakeState wake;
    ASSERT_TRUE(wake.prepare_external_wait());
    script_state() = {.script = script};
    std::array<pollfd, 1> descriptors{{{wake.external_control_descriptor(), POLLIN, 0}}};
    const auto waited =
        wake.wait_until_external(descriptors, std::chrono::steady_clock::now() + 5s);
    EXPECT_FALSE(waited.awakened);
    EXPECT_FALSE(waited.descriptors_observed);
    EXPECT_TRUE(wake.failed());
    EXPECT_EQ(descriptors.front().revents, 0);
    EXPECT_EQ(script_state().calls, 1U);
  }
}

}  // namespace
