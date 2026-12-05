/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <fcntl.h>
#include <poll.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <chrono>
#include <future>
#include <thread>

#include "runtime/source_wait.hpp"

namespace holoscan::detail {
namespace {
using namespace std::chrono_literals;

struct Pipe {
  std::array<int, 2> fds{-1, -1};
  Pipe() {
    if (pipe2(fds.data(), O_NONBLOCK | O_CLOEXEC) != 0) {
      throw std::runtime_error("pipe2");
    }
  }
  ~Pipe() {
    close(fds[0]);
    close(fds[1]);
  }
};

// Native wait tests synchronize on the existing parked state, not a timing-based idle inference.
bool wait_for_park(RuntimeWakeState& wake) {
  const auto limit = std::chrono::steady_clock::now() + 5s;
  while (!wake.parked() && std::chrono::steady_clock::now() < limit) {
    std::this_thread::yield();
  }
  return wake.parked();
}

// REQ: RUNTIME-106
TEST(ExternalOwnerWait, DescriptorWakesTheParkedOwnerWithoutConsumingPayload) {
  RuntimeWakeState wake;
  ASSERT_TRUE(wake.prepare_external_wait());
  Pipe pipe;
  std::array<pollfd, 2> descriptors{
      {{wake.external_control_descriptor(), POLLIN, 0}, {pipe.fds[0], POLLIN, 0}}};
  auto waiting = std::async(std::launch::async, [&] {
    return wake.wait_until_external(descriptors, std::chrono::steady_clock::now() + 5s).awakened;
  });
  EXPECT_TRUE(wait_for_park(wake));
  const char sent = 'x';
  EXPECT_EQ(write(pipe.fds[1], &sent, 1), 1);
  EXPECT_TRUE(waiting.get());
  EXPECT_FALSE(wake.failed());
  char received{};
  ASSERT_EQ(read(pipe.fds[0], &received, 1), 1);
  EXPECT_EQ(received, sent);
}

// REQ: RUNTIME-106
TEST(ExternalOwnerWait, ControlSignalClosesBothScanAndParkRaces) {
  RuntimeWakeState wake;
  ASSERT_TRUE(wake.prepare_external_wait());
  std::array<pollfd, 1> descriptors{{{wake.external_control_descriptor(), POLLIN, 0}}};
  for (int iteration = 0; iteration < 8; ++iteration) {
    // A signal between the last scan and the kernel park remains a durable token.
    wake.signal();
    EXPECT_TRUE(
        wake.wait_until_external(descriptors, std::chrono::steady_clock::now() + 5s).awakened);
    auto waiting = std::async(std::launch::async, [&] {
      return wake.wait_until_external(descriptors, std::chrono::steady_clock::now() + 5s).awakened;
    });
    EXPECT_TRUE(wait_for_park(wake));
    EXPECT_TRUE(wake.signal_observed());
    EXPECT_TRUE(waiting.get());
    EXPECT_FALSE(wake.failed());
    EXPECT_FALSE(wake.parked());
    EXPECT_FALSE(wake.pending());
  }
}

// REQ: RUNTIME-106
TEST(ExternalOwnerWait, SimultaneousControlAndReadabilityPreserveBothObservations) {
  RuntimeWakeState wake;
  ASSERT_TRUE(wake.prepare_external_wait());
  Pipe pipe;
  std::array<pollfd, 2> descriptors{
      {{wake.external_control_descriptor(), POLLIN, 0}, {pipe.fds[0], POLLIN, 0}}};
  const char sent = 'x';
  ASSERT_EQ(write(pipe.fds[1], &sent, 1), 1);
  wake.signal();
  EXPECT_TRUE(
      wake.wait_until_external(descriptors, std::chrono::steady_clock::now() + 5s).awakened);
  EXPECT_TRUE(
      wake.wait_until_external(descriptors, std::chrono::steady_clock::now() + 5s).awakened);
  EXPECT_NE(descriptors[1].revents & POLLIN, 0);
  char received{};
  ASSERT_EQ(read(pipe.fds[0], &received, 1), 1);
  EXPECT_FALSE(wake.wait_until_external(descriptors, std::chrono::steady_clock::now()).awakened);
  EXPECT_FALSE(wake.failed());
}

// REQ: RUNTIME-104
TEST(ExternalOwnerWait, OnlyCompletedWaitProvidesDescriptorCoverage) {
  RuntimeWakeState wake;
  ASSERT_TRUE(wake.prepare_external_wait());
  Pipe pipe;
  std::array<pollfd, 2> descriptors{
      {{wake.external_control_descriptor(), POLLIN, 0}, {pipe.fds[0], POLLIN, 0}}};
  const auto empty = wake.wait_until_external(descriptors, std::chrono::steady_clock::now() + 1ms);
  EXPECT_FALSE(empty.awakened);
  EXPECT_TRUE(empty.descriptors_observed);
  EXPECT_EQ(descriptors[1].revents, 0);

  const char sent = 'x';
  ASSERT_EQ(write(pipe.fds[1], &sent, 1), 1);
  const auto ready = wake.wait_until_external(descriptors, std::chrono::steady_clock::now() + 5s);
  EXPECT_TRUE(ready.awakened);
  EXPECT_TRUE(ready.descriptors_observed);
  EXPECT_NE(descriptors[1].revents & POLLIN, 0);
  char received{};
  EXPECT_EQ(read(pipe.fds[0], &received, 1), 1);
  EXPECT_EQ(received, sent);
}

// REQ: RUNTIME-104
TEST(ExternalOwnerWait, EarlyTokenAndExpiredDeadlineDiscardOldRevents) {
  RuntimeWakeState wake;
  ASSERT_TRUE(wake.prepare_external_wait());
  Pipe pipe;
  std::array<pollfd, 2> descriptors{
      {{wake.external_control_descriptor(), POLLIN, POLLERR}, {pipe.fds[0], POLLIN, POLLIN}}};
  wake.signal();
  const auto token = wake.wait_until_external(descriptors, std::chrono::steady_clock::now() + 5s);
  EXPECT_TRUE(token.awakened);
  EXPECT_FALSE(token.descriptors_observed);
  EXPECT_EQ(descriptors[0].revents, 0);
  EXPECT_EQ(descriptors[1].revents, 0);
  descriptors[0].revents = POLLNVAL;
  descriptors[1].revents = POLLHUP;
  const auto expired = wake.wait_until_external(descriptors, std::chrono::steady_clock::now());
  EXPECT_FALSE(expired.awakened);
  EXPECT_FALSE(expired.descriptors_observed);
  EXPECT_EQ(descriptors[0].revents, 0);
  EXPECT_EQ(descriptors[1].revents, 0);
  EXPECT_FALSE(wake.failed());
}

// REQ: RUNTIME-104
TEST(ExternalOwnerWait, InvalidWaitHasNeitherCoverageNorStaleRevents) {
  RuntimeWakeState wake;
  Pipe pipe;
  std::array<pollfd, 1> descriptors{{{pipe.fds[0], POLLIN, POLLERR}}};
  const auto invalid = wake.wait_until_external(descriptors, std::chrono::steady_clock::now() + 5s);
  EXPECT_FALSE(invalid.awakened);
  EXPECT_FALSE(invalid.descriptors_observed);
  EXPECT_EQ(descriptors[0].revents, 0);
  EXPECT_TRUE(wake.failed());
}

}  // namespace
}  // namespace holoscan::detail
