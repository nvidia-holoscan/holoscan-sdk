/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#if defined(HOLOMQ_TRANSPORT_IOX2)

#include "transport/iox2/reusable_wake.hpp"

#include <gtest/gtest.h>
#include <iox2/callback_progression.hpp>
#include <iox2/signal_handling_mode.hpp>
#include <iox2/waitset.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <future>
#include <memory>
#include <thread>
#include <utility>
#include <vector>

namespace {

using holomq::detail::transport::CoalescedWakeState;
using holomq::detail::transport::Iox2ReusableWake;

std::atomic<std::uint64_t> g_wake_id{1};

class Iox2ReusableWakeTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto node_or = std::move(iox2::NodeBuilder())
                       .signal_handling_mode(iox2::SignalHandlingMode::Disabled)
                       .create<iox2::ServiceType::Ipc>();
    ASSERT_TRUE(node_or.has_value());
    node_ = std::make_unique<Iox2ReusableWake::Node>(std::move(node_or).value());
  }

  [[nodiscard]] auto create_wake() {
    return Iox2ReusableWake::create(*node_, g_wake_id.fetch_add(1U));
  }

  std::unique_ptr<Iox2ReusableWake::Node> node_;
};

// A producer waiting behind a failed publication must perform its own notification instead of
// returning success for a pending bit whose notification was never delivered.
// REQ: RUNTIME-090
TEST_F(Iox2ReusableWakeTest, FailedPostDoesNotCoalesceAnotherProducer) {
  CoalescedWakeState state;
  std::promise<void> first_entered;
  std::promise<void> release_first;
  auto release = release_first.get_future();
  bool first_result = true;
  bool second_result = false;
  std::atomic<unsigned int> notifications{0};
  std::thread first([&] {
    first_result = state.post([&] {
      notifications.fetch_add(1U);
      first_entered.set_value();
      release.wait();
      return false;
    });
  });
  first_entered.get_future().wait();
  std::thread second([&] {
    second_result = state.post([&] {
      notifications.fetch_add(1U);
      return true;
    });
  });
  release_first.set_value();
  first.join();
  second.join();
  EXPECT_FALSE(first_result);
  EXPECT_TRUE(second_result);
  EXPECT_EQ(notifications.load(), 2U);
}

// REQ: RUNTIME-090
TEST_F(Iox2ReusableWakeTest, DrainFailureRemainsAnError) {
  CoalescedWakeState state;
  ASSERT_TRUE(state.post([] { return true; }));
  EXPECT_FALSE(state.drain([] { return false; }));
  EXPECT_FALSE(state.post([] {
    ADD_FAILURE() << "a failed wake must not publish again";
    return true;
  }));
  EXPECT_FALSE(state.drain([] {
    ADD_FAILURE() << "a failed drain must not be hidden by a later drain";
    return true;
  }));
}

// REQ: RUNTIME-090
TEST_F(Iox2ReusableWakeTest, ConcurrentPostsCoalesceAndRearm) {
  CoalescedWakeState state;
  std::atomic<unsigned int> notifications{0};
  std::atomic<bool> failed{false};
  std::vector<std::thread> posters;
  for (unsigned int index = 0U; index < 8U; ++index) {
    posters.emplace_back([&] {
      for (unsigned int post = 0U; post < 1000U; ++post) {
        if (!state.post([&] {
              notifications.fetch_add(1U);
              return true;
            })) {
          failed.store(true);
        }
      }
    });
  }
  for (auto& poster : posters) {
    poster.join();
  }
  EXPECT_FALSE(failed.load());
  EXPECT_EQ(notifications.load(), 1U);
  ASSERT_TRUE(state.drain([] { return true; }));
  ASSERT_TRUE(state.post([&] {
    notifications.fetch_add(1U);
    return true;
  }));
  EXPECT_EQ(notifications.load(), 2U);
}

// Exercise the real descriptor accepted by the dependency's reactor. The guard and descriptor
// are intentionally declared after the owner, so both are dropped before its listener.
// REQ: RUNTIME-090
TEST_F(Iox2ReusableWakeTest, NativeNotificationDrainsAndPostsAgain) {
  auto wake_or = create_wake();
  ASSERT_TRUE(wake_or.has_value()) << wake_or.error().message;
  auto wake = std::move(wake_or).value();
  auto waitset_or = std::move(iox2::WaitSetBuilder())
                        .signal_handling_mode(iox2::SignalHandlingMode::Disabled)
                        .create<iox2::ServiceType::Ipc>();
  ASSERT_TRUE(waitset_or.has_value());
  auto waitset = std::move(waitset_or).value();
  auto descriptor_or = iox2::FileDescriptor::create_non_owning(wake->descriptor());
  ASSERT_TRUE(descriptor_or.has_value());
  auto descriptor = std::move(descriptor_or).value();
  auto guard_or = waitset.attach_notification(descriptor.as_view());
  ASSERT_TRUE(guard_or.has_value());
  auto guard = std::move(guard_or).value();

  unsigned int notifications = 0U;
  bool drain_failed = false;
  const auto callback = iox2::bb::StaticFunction<iox2::CallbackProgression(
      iox2::WaitSetAttachmentId<iox2::ServiceType::Ipc>)>(
      [&](const iox2::WaitSetAttachmentId<iox2::ServiceType::Ipc>& id) {
        if (id.has_event_from(guard)) {
          ++notifications;
          drain_failed = drain_failed || !wake->drain().has_value();
        }
        return iox2::CallbackProgression::Continue;
      });

  for (unsigned int cycle = 0U; cycle < 20U; ++cycle) {
    std::atomic<bool> post_failed{false};
    std::jthread poster;
    if (cycle % 2U == 0U) {
      ASSERT_TRUE(wake->post().has_value());
      ASSERT_TRUE(wake->post().has_value());
    } else {
      poster = std::jthread([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        post_failed.store(!wake->post().has_value());
      });
    }
    const auto before = notifications;
    const auto started = std::chrono::steady_clock::now();
    ASSERT_TRUE(
        waitset.wait_and_process_once_with_timeout(callback, iox2::bb::Duration::from_secs(2))
            .has_value());
    if (poster.joinable()) {
      poster.join();
    }
    ASSERT_FALSE(post_failed.load());
    EXPECT_LT(std::chrono::steady_clock::now() - started, std::chrono::milliseconds(1500));
    ASSERT_EQ(notifications, before + 1U);
    ASSERT_FALSE(drain_failed);
    ASSERT_TRUE(
        waitset.wait_and_process_once_with_timeout(callback, iox2::bb::Duration::from_millis(2))
            .has_value());
    ASSERT_EQ(notifications, before + 1U);
  }
}

// REQ: RUNTIME-090
TEST_F(Iox2ReusableWakeTest, NativePostsRaceWithDraining) {
  auto wake_or = create_wake();
  ASSERT_TRUE(wake_or.has_value()) << wake_or.error().message;
  auto wake = std::move(wake_or).value();
  std::atomic<bool> failed{false};
  std::atomic<unsigned int> remaining{4U};
  std::vector<std::thread> posters;
  for (unsigned int index = 0U; index < 4U; ++index) {
    posters.emplace_back([&] {
      for (unsigned int post = 0U; post < 1000U; ++post) {
        if (!wake->post().has_value()) {
          failed.store(true);
        }
      }
      remaining.fetch_sub(1U);
    });
  }
  do {
    if (!wake->drain().has_value()) {
      failed.store(true);
    }
  } while (remaining.load() != 0U);
  for (auto& poster : posters) {
    poster.join();
  }
  EXPECT_FALSE(failed.load());
  ASSERT_TRUE(wake->drain().has_value());
  EXPECT_TRUE(wake->post().has_value());
  EXPECT_TRUE(wake->drain().has_value());
}

// REQ: RUNTIME-090
TEST_F(Iox2ReusableWakeTest, NativeConcurrentPostsDoNotFillNotificationQueue) {
  auto wake_or = create_wake();
  ASSERT_TRUE(wake_or.has_value()) << wake_or.error().message;
  auto wake = std::move(wake_or).value();
  std::atomic<bool> failed{false};
  std::vector<std::thread> posters;
  for (unsigned int index = 0U; index < 8U; ++index) {
    posters.emplace_back([&] {
      for (unsigned int post = 0U; post < 1000U; ++post) {
        if (!wake->post().has_value()) {
          failed.store(true);
        }
      }
    });
  }
  for (auto& poster : posters) {
    poster.join();
  }
  EXPECT_FALSE(failed.load());
  ASSERT_TRUE(wake->drain().has_value());
  EXPECT_TRUE(wake->post().has_value());
  EXPECT_TRUE(wake->drain().has_value());
}

// REQ: RUNTIME-090
TEST_F(Iox2ReusableWakeTest, ExclusiveServiceCanBeDestroyedAndRecreated) {
  const auto id = g_wake_id.fetch_add(1U);
  for (unsigned int cycle = 0U; cycle < 20U; ++cycle) {
    auto wake_or = Iox2ReusableWake::create(*node_, id);
    ASSERT_TRUE(wake_or.has_value()) << wake_or.error().message;
    auto collision = Iox2ReusableWake::create(*node_, id);
    EXPECT_FALSE(collision.has_value());
    ASSERT_TRUE(wake_or.value()->post().has_value());
    ASSERT_TRUE(wake_or.value()->drain().has_value());
  }
}

}  // namespace

#endif  // defined(HOLOMQ_TRANSPORT_IOX2)
