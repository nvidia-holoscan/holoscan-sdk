/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <pthread.h>
#include <signal.h>

#include <atomic>
#include <thread>
#include <utility>

#include <gtest/gtest.h>

#include <holoscan/core/late_shutdown_signals.hpp>

#include "common/allocation_counter.hpp"

namespace holoscan {
namespace {

// REQ: RUNTIME-095
/// @brief Verify signal observation after a peer thread already exists.
TEST(LateShutdownSignals, AcceptsAnExistingProcessThread) {
  std::atomic<bool> ready{false};
  std::jthread peer([&ready](std::stop_token stop) {
    ready.store(true);
    while (!stop.stop_requested()) {
      std::this_thread::yield();
    }
  });
  while (!ready.load()) {
    std::this_thread::yield();
  }

  auto signals = LateShutdownSignals::create();
  ASSERT_TRUE(signals.has_value());
  ASSERT_EQ(raise(SIGINT), 0);
  EXPECT_TRUE(signals->stop_requested());
  EXPECT_TRUE(signals->close().has_value());
}

// REQ: RUNTIME-095
/// @brief Verify a second late owner cannot replace installed dispositions.
TEST(LateShutdownSignals, RejectsACompetingOwner) {
  auto owner = LateShutdownSignals::create();
  ASSERT_TRUE(owner.has_value());
  const auto competing = LateShutdownSignals::create();
  EXPECT_FALSE(competing.has_value());
  EXPECT_EQ(competing.error().code, ErrorCode::kResourceExhausted);
  EXPECT_TRUE(owner->close().has_value());
}

// REQ: RUNTIME-095
/// @brief Verify close restores a saved host disposition and shutdown mask membership.
TEST(LateShutdownSignals, RestoresDispositionsAndShutdownMask) {
  struct sigaction original_interrupt{};
  sigset_t original_mask;
  ASSERT_EQ(sigaction(SIGINT, nullptr, &original_interrupt), 0);
  ASSERT_EQ(pthread_sigmask(SIG_BLOCK, nullptr, &original_mask), 0);

  struct sigaction ignored{};
  ignored.sa_handler = SIG_IGN;
  sigemptyset(&ignored.sa_mask);
  ASSERT_EQ(sigaction(SIGINT, &ignored, nullptr), 0);

  sigset_t blocked;
  sigemptyset(&blocked);
  sigaddset(&blocked, SIGTERM);
  ASSERT_EQ(pthread_sigmask(SIG_BLOCK, &blocked, nullptr), 0);

  auto signals = LateShutdownSignals::create();
  ASSERT_TRUE(signals.has_value());
  ASSERT_TRUE(signals->close().has_value());

  struct sigaction restored{};
  sigset_t restored_mask;
  ASSERT_EQ(sigaction(SIGINT, nullptr, &restored), 0);
  ASSERT_EQ(pthread_sigmask(SIG_BLOCK, nullptr, &restored_mask), 0);
  EXPECT_EQ(restored.sa_handler, SIG_IGN);
  EXPECT_EQ(sigismember(&restored_mask, SIGTERM), 1);

  ASSERT_EQ(sigaction(SIGINT, &original_interrupt, nullptr), 0);
  ASSERT_EQ(pthread_sigmask(SIG_SETMASK, &original_mask, nullptr), 0);
}

// REQ: RUNTIME-095
/// @brief Verify close preserves host mask changes to signals outside SIGINT and SIGTERM.
TEST(LateShutdownSignals, PreservesUnrelatedMaskChanges) {
  sigset_t original_mask{};
  ASSERT_EQ(pthread_sigmask(SIG_BLOCK, nullptr, &original_mask), 0);
  sigset_t unrelated{};
  sigemptyset(&unrelated);
  sigaddset(&unrelated, SIGUSR1);
  sigaddset(&unrelated, SIGUSR2);
  ASSERT_EQ(pthread_sigmask(SIG_UNBLOCK, &unrelated, nullptr), 0);

  sigset_t initially_blocked{};
  sigemptyset(&initially_blocked);
  sigaddset(&initially_blocked, SIGUSR2);
  ASSERT_EQ(pthread_sigmask(SIG_BLOCK, &initially_blocked, nullptr), 0);

  auto signals = LateShutdownSignals::create();
  ASSERT_TRUE(signals.has_value());
  ASSERT_EQ(pthread_sigmask(SIG_UNBLOCK, &initially_blocked, nullptr), 0);
  sigset_t changed{};
  sigemptyset(&changed);
  sigaddset(&changed, SIGUSR1);
  ASSERT_EQ(pthread_sigmask(SIG_BLOCK, &changed, nullptr), 0);
  EXPECT_TRUE(signals->close().has_value());

  sigset_t restored{};
  ASSERT_EQ(pthread_sigmask(SIG_BLOCK, nullptr, &restored), 0);
  EXPECT_EQ(sigismember(&restored, SIGUSR1), 1);
  EXPECT_EQ(sigismember(&restored, SIGUSR2), 0);
  ASSERT_EQ(pthread_sigmask(SIG_SETMASK, &original_mask, nullptr), 0);
}

// REQ: RUNTIME-095
/// @brief Verify allocation failure leaves host state unchanged and permits a later owner.
TEST(LateShutdownSignals, AllocationFailureLeavesStateAndOwnershipUnchanged) {
  struct sigaction before{};
  sigset_t mask_before{};
  ASSERT_EQ(sigaction(SIGINT, nullptr, &before), 0);
  ASSERT_EQ(pthread_sigmask(SIG_BLOCK, nullptr, &mask_before), 0);
  const auto failed = [] {
    test::ScopedAllocationExhaustion exhausted{0U};
    return LateShutdownSignals::create();
  }();
  ASSERT_FALSE(failed.has_value());
  EXPECT_EQ(failed.error().code, ErrorCode::kResourceExhausted);
  struct sigaction after{};
  sigset_t mask_after{};
  ASSERT_EQ(sigaction(SIGINT, nullptr, &after), 0);
  ASSERT_EQ(pthread_sigmask(SIG_BLOCK, nullptr, &mask_after), 0);
  EXPECT_EQ(before.sa_handler, after.sa_handler);
  EXPECT_EQ(sigismember(&mask_before, SIGINT), sigismember(&mask_after, SIGINT));
  EXPECT_EQ(sigismember(&mask_before, SIGTERM), sigismember(&mask_after, SIGTERM));
  auto retry = LateShutdownSignals::create();
  ASSERT_TRUE(retry.has_value());
  EXPECT_TRUE(retry->close().has_value());
}

// REQ: RUNTIME-096
/// @brief Verify wrong-thread close retains ownership until a creator-thread retry succeeds.
TEST(LateShutdownSignals, WrongThreadCloseCanBeRetriedOnCreator) {
  auto owner = LateShutdownSignals::create();
  ASSERT_TRUE(owner.has_value());
  bool rejected{};
  std::thread peer([&] {
    const auto closed = owner->close();
    rejected = !closed && closed.error().code == ErrorCode::kInvalidArgument;
  });
  peer.join();
  EXPECT_TRUE(rejected);
  EXPECT_FALSE(LateShutdownSignals::create().has_value());
  EXPECT_TRUE(owner->close().has_value());
  auto fresh = LateShutdownSignals::create();
  ASSERT_TRUE(fresh.has_value());
  EXPECT_TRUE(fresh->close().has_value());
}

// REQ: RUNTIME-095
/// @brief Verify moving closes the source and retains exclusive ownership until close.
TEST(LateShutdownSignals, MovePreservesOwnershipUntilClose) {
  auto created = LateShutdownSignals::create();
  ASSERT_TRUE(created.has_value());
  auto moved = std::move(created).value();
  EXPECT_FALSE(created->stop_requested());
  EXPECT_FALSE(created->close().has_value());
  EXPECT_FALSE(LateShutdownSignals::create().has_value());
  EXPECT_TRUE(moved.close().has_value());
  auto fresh = LateShutdownSignals::create();
  ASSERT_TRUE(fresh.has_value());
  EXPECT_TRUE(fresh->close().has_value());
}

}  // namespace
}  // namespace holoscan
