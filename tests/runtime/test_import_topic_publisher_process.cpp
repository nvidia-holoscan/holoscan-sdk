/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "import_topic_publication.hpp"
#include "import_topic_publisher_process.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <gtest/gtest.h>

namespace holoscan::benchmark_support {
namespace {
using namespace std::chrono_literals;

pid_t spawn(const std::string& command) {
  std::array<std::string, 3U> arguments{"/bin/sh", "-c", command};
  std::array<char*, 4U> child_arguments{};
  for (std::size_t index = 0U; index < arguments.size(); ++index) {
    child_arguments[index] = arguments[index].data();
  }
  pid_t child{};
  return posix_spawn(&child, "/bin/sh", nullptr, nullptr, child_arguments.data(), environ) == 0
             ? child
             : -1;
}

bool wait_for_event(const pid_t child, const int events, const int expected_code) {
  const auto deadline = std::chrono::steady_clock::now() + 2s;
  while (std::chrono::steady_clock::now() < deadline) {
    siginfo_t status{};
    if (waitid(P_PID, child, &status, events | WNOHANG | WNOWAIT) != 0) {
      return false;
    }
    if (status.si_pid == child && status.si_code == expected_code) {
      return true;
    }
    std::this_thread::sleep_for(1ms);
  }
  return false;
}

bool is_reaped(const pid_t child) {
  int status{};
  return waitpid(child, &status, WNOHANG) == -1 && errno == ECHILD;
}

TEST(ImportTopicPublisherProcess, PreservesNormalAndFailureExitCodes) {
  for (const int expected : std::array{0, 7}) {
    const pid_t child = spawn("exit " + std::to_string(expected));
    ASSERT_GT(child, 0);
    std::ostringstream diagnostics;
    PublisherProcess publisher{child, diagnostics};
    EXPECT_EQ(publisher.join(), expected);
    EXPECT_TRUE(is_reaped(child));
    EXPECT_TRUE(diagnostics.str().empty());
  }
}

TEST(ImportTopicPublisherProcess, StopPreservesAlreadyExitedPublisherStatus) {
  for (const int expected : std::array{0, 1, 2, 3, 7}) {
    const pid_t child = spawn("exit " + std::to_string(expected));
    ASSERT_GT(child, 0);
    std::ostringstream diagnostics;
    PublisherProcess publisher{child, diagnostics};
    ASSERT_TRUE(wait_for_event(child, WEXITED, CLD_EXITED));
    EXPECT_EQ(publisher.stop(), expected);
    EXPECT_TRUE(is_reaped(child));
    EXPECT_TRUE(diagnostics.str().empty());
  }
}

TEST(ImportTopicPublisherProcess, StopReturnsStatusAfterTermination) {
  const pid_t child = spawn("trap 'exit 7' TERM; kill -STOP $$; while :; do :; done");
  ASSERT_GT(child, 0);
  std::ostringstream diagnostics;
  PublisherProcess publisher{child, diagnostics};
  ASSERT_TRUE(wait_for_event(child, WSTOPPED, CLD_STOPPED));
  ASSERT_EQ(kill(child, SIGCONT), 0);
  EXPECT_EQ(publisher.stop(), 7);
  EXPECT_TRUE(is_reaped(child));
  EXPECT_TRUE(diagnostics.str().empty());
}

TEST(ImportTopicPublisherProcess, DeadlineKillsAndReapsStalledPublisher) {
  const pid_t child = spawn("trap '' TERM; kill -STOP $$; exec sleep 30");
  ASSERT_GT(child, 0);
  std::ostringstream diagnostics;
  PublisherProcess publisher{child, diagnostics};
  ASSERT_TRUE(wait_for_event(child, WSTOPPED, CLD_STOPPED));
  ASSERT_EQ(kill(child, SIGCONT), 0);
  const auto started = std::chrono::steady_clock::now();
  EXPECT_EQ(publisher.join(20ms), -1);
  EXPECT_LT(std::chrono::steady_clock::now() - started, 4s);
  EXPECT_NE(diagnostics.str().find("publisher did not exit; sending SIGKILL"), std::string::npos);
  EXPECT_TRUE(is_reaped(child));
}

TEST(ImportTopicPublisherProcess, DestructorKillsAndReapsStalledPublisher) {
  const pid_t child = spawn("trap '' TERM; kill -STOP $$; exec sleep 30");
  ASSERT_GT(child, 0);
  std::ostringstream diagnostics;
  std::chrono::steady_clock::time_point started;
  {
    PublisherProcess publisher{child, diagnostics};
    ASSERT_TRUE(wait_for_event(child, WSTOPPED, CLD_STOPPED));
    ASSERT_EQ(kill(child, SIGCONT), 0);
    started = std::chrono::steady_clock::now();
  }
  EXPECT_LT(std::chrono::steady_clock::now() - started, 4s);
  EXPECT_NE(diagnostics.str().find("publisher did not exit; sending SIGKILL"), std::string::npos);
  EXPECT_TRUE(is_reaped(child));
}

TEST(ImportTopicPublication, RetriesTransientRejectionsWithTheOriginalTimestamp) {
  std::chrono::steady_clock::time_point now{};
  const auto deadline = now + 1ms;
  constexpr std::uint64_t kTimestamp = 123456789U;
  std::vector<std::uint64_t> attempts;
  std::size_t backoffs = 0U;
  const auto result = publish_timestamp_until(
      kTimestamp,
      deadline,
      [&](const std::uint64_t value) -> expected<std::uint32_t, Error> {
        attempts.push_back(value);
        if (attempts.size() == 1U) {
          return make_unexpected(Error{ErrorCode::kNotReady});
        }
        if (attempts.size() == 2U) {
          return make_unexpected(Error{ErrorCode::kBackpressured});
        }
        return 1U;
      },
      [&] { return now; },
      [&](const auto limit) {
        EXPECT_EQ(limit, deadline);
        now += 100us;
        ++backoffs;
      });
  ASSERT_TRUE(result);
  EXPECT_EQ(*result, 1U);
  EXPECT_EQ(attempts, (std::vector<std::uint64_t>{kTimestamp, kTimestamp, kTimestamp}));
  EXPECT_EQ(backoffs, 2U);
}

TEST(ImportTopicPublication, SharesDeadlineAcrossFramesWithoutAdvancingRejectedFrame) {
  std::chrono::steady_clock::time_point now{};
  const auto deadline = now + 250us;
  const std::array<std::uint64_t, 2U> timestamps{11U, 22U};
  std::vector<std::uint64_t> attempts;
  std::vector<std::size_t> attempted_frames;
  std::size_t frame = 0U;
  for (; frame < timestamps.size(); ++frame) {
    const auto result = publish_timestamp_until(
        timestamps[frame],
        deadline,
        [&](const std::uint64_t value) -> expected<std::uint32_t, Error> {
          attempts.push_back(value);
          attempted_frames.push_back(frame);
          if (attempts.size() == 3U) {
            return 1U;
          }
          return make_unexpected(Error{ErrorCode::kBackpressured});
        },
        [&] { return now; },
        [&](const auto limit) { now = std::min(limit, now + 100us); });
    if (!result) {
      EXPECT_EQ(result.error().code, ErrorCode::kTimeout);
      break;
    }
  }
  EXPECT_EQ(frame, 1U);
  EXPECT_EQ(now, deadline);
  EXPECT_EQ(attempts, (std::vector<std::uint64_t>{11U, 11U, 11U, 22U}));
  EXPECT_EQ(attempted_frames, (std::vector<std::size_t>{0U, 0U, 0U, 1U}));
}

TEST(ImportTopicPublication, ExpiredRetryDeadlineStillAllowsTheFirstAttempt) {
  // Key setup: scheduling the next paced message has consumed the shared retry budget.
  const std::chrono::steady_clock::time_point deadline{};
  std::size_t attempts = 0U;
  std::size_t backoffs = 0U;
  const auto result = publish_timestamp_until(
      42U,
      deadline,
      [&](std::uint64_t) -> expected<std::uint32_t, Error> {
        ++attempts;
        return 1U;
      },
      [&] { return deadline; },
      [&](auto) { ++backoffs; });
  // Key assertion: a healthy first send is not rejected by a retry-only budget.
  ASSERT_TRUE(result);
  EXPECT_EQ(*result, 1U);
  EXPECT_EQ(attempts, 1U);
  EXPECT_EQ(backoffs, 0U);
}

TEST(ImportTopicPublication, ExpiredRetryDeadlineRejectsRetryWithoutBackoff) {
  const std::chrono::steady_clock::time_point deadline{};
  std::size_t attempts = 0U;
  std::size_t backoffs = 0U;
  const auto result = publish_timestamp_until(
      42U,
      deadline,
      [&](std::uint64_t) -> expected<std::uint32_t, Error> {
        ++attempts;
        return make_unexpected(Error{ErrorCode::kNotReady});
      },
      [&] { return deadline; },
      [&](auto) { ++backoffs; });
  ASSERT_FALSE(result);
  EXPECT_EQ(result.error().code, ErrorCode::kTimeout);
  EXPECT_EQ(attempts, 1U);
  EXPECT_EQ(backoffs, 0U);
}

TEST(ImportTopicPublication, BackoffReachingDeadlineDoesNotStartAnotherAttempt) {
  std::chrono::steady_clock::time_point now{};
  const auto deadline = now + 1ms;
  std::size_t attempts = 0U;
  std::size_t backoffs = 0U;
  const auto result = publish_timestamp_until(
      42U,
      deadline,
      [&](std::uint64_t) -> expected<std::uint32_t, Error> {
        ++attempts;
        return make_unexpected(Error{ErrorCode::kBackpressured});
      },
      [&] { return now; },
      [&](auto limit) {
        now = limit;
        ++backoffs;
      });
  ASSERT_FALSE(result);
  EXPECT_EQ(result.error().code, ErrorCode::kTimeout);
  EXPECT_EQ(attempts, 1U);
  EXPECT_EQ(backoffs, 1U);
}

TEST(ImportTopicPublication, PreservesTerminalPartialAndIndeterminateErrorsWithoutRetry) {
  for (const ErrorCode code : std::array{ErrorCode::kClosed,
                                         ErrorCode::kInvalidArgument,
                                         ErrorCode::kTimeout,
                                         ErrorCode::kFailure,
                                         ErrorCode::kPublicationPartial,
                                         ErrorCode::kPublicationIndeterminate}) {
    SCOPED_TRACE(static_cast<unsigned>(code));
    const std::chrono::steady_clock::time_point now{};
    std::size_t attempts = 0U;
    std::size_t backoffs = 0U;
    const auto result = publish_timestamp_until(
        42U,
        now + 1ms,
        [&](std::uint64_t) -> expected<std::uint32_t, Error> {
          ++attempts;
          return make_unexpected(Error{code, "original publication error"});
        },
        [&] { return now; },
        [&](auto) { ++backoffs; });
    ASSERT_FALSE(result);
    EXPECT_EQ(result.error().code, code);
    EXPECT_EQ(result.error().message, "original publication error");
    EXPECT_EQ(attempts, 1U);
    EXPECT_EQ(backoffs, 0U);
  }
}

TEST(ImportTopicPublication, PreservesAcceptedRecipientCountsWithoutNormalization) {
  for (const std::uint32_t recipients : std::array{0U, 1U, 2U}) {
    const std::chrono::steady_clock::time_point now{};
    std::size_t attempts = 0U;
    std::size_t backoffs = 0U;
    const auto result = publish_timestamp_until(
        42U,
        now + 1ms,
        [&](std::uint64_t) -> expected<std::uint32_t, Error> {
          ++attempts;
          return recipients;
        },
        [&] { return now; },
        [&](auto) { ++backoffs; });
    ASSERT_TRUE(result);
    EXPECT_EQ(*result, recipients);
    EXPECT_EQ(attempts, 1U);
    EXPECT_EQ(backoffs, 0U);
  }
}

TEST(ImportTopicPublication, DoesNotRetractPublicationThatReturnsAfterTheDeadline) {
  std::chrono::steady_clock::time_point now{};
  const auto deadline = now + 1ms;
  std::size_t backoffs = 0U;
  const auto result = publish_timestamp_until(
      42U,
      deadline,
      [&](std::uint64_t) -> expected<std::uint32_t, Error> {
        now = deadline + 1ms;
        return 1U;
      },
      [&] { return now; },
      [&](auto) { ++backoffs; });
  ASSERT_TRUE(result);
  EXPECT_EQ(*result, 1U);
  EXPECT_EQ(backoffs, 0U);
}

}  // namespace
}  // namespace holoscan::benchmark_support
