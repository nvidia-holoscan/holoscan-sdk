/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "close_matrix_publisher.hpp"

#include <chrono>
#include <cstddef>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>
#include <holoscan/core/expected.hpp>

namespace holoscan::test {
namespace {

struct ScriptedPublisher {
  std::vector<ErrorCode> results;
  std::size_t calls{};
  std::size_t refreshes{};
  std::chrono::milliseconds refresh_delay{};
  holoscan::expected<void, Error> close() {
    const auto code = results.at(calls++);
    if (code == ErrorCode::kSuccess) {
      return {};
    }
    return make_unexpected(Error{code});
  }
  holoscan::expected<void, Error> update_connections() {
    ++refreshes;
    std::this_thread::sleep_for(refresh_delay);
    return {};
  }
};

TEST(MatrixPublisherClose, RetriesOnlyBeforeSubmissionAndChecksRepeatedClose) {
  for (const auto code : {ErrorCode::kNotReady, ErrorCode::kBackpressured}) {
    ScriptedPublisher publisher{{code, ErrorCode::kSuccess, ErrorCode::kClosed}};
    std::ostringstream diagnostics;
    EXPECT_TRUE(close_matrix_publisher(publisher, "test", diagnostics));
    EXPECT_EQ(publisher.calls, 3U);
    EXPECT_EQ(publisher.refreshes, 1U);
    EXPECT_NE(diagnostics.str().find("recovered for test after 2 attempts"), std::string::npos);
  }
}

TEST(MatrixPublisherClose, DeadlineRetainsOriginalErrorAndDoesNotCloseAgain) {
  ScriptedPublisher publisher{{ErrorCode::kBackpressured}};
  std::ostringstream diagnostics;
  EXPECT_FALSE(close_matrix_publisher(
      publisher, "test", diagnostics, std::chrono::steady_clock::duration::zero()));
  EXPECT_EQ(publisher.calls, 1U);
  EXPECT_EQ(publisher.refreshes, 0U);
  const auto original_error =
      "code=" + std::to_string(static_cast<int>(ErrorCode::kBackpressured)) + ", kBackpressured";
  EXPECT_NE(diagnostics.str().find(original_error), std::string::npos);
  EXPECT_NE(diagnostics.str().find("deadline exhausted"), std::string::npos);
}

TEST(MatrixPublisherClose, DoesNotRetryAfterPollingConsumesTheDeadline) {
  ScriptedPublisher publisher{{ErrorCode::kNotReady, ErrorCode::kSuccess}};
  publisher.refresh_delay = std::chrono::milliseconds(60);
  std::ostringstream diagnostics;
  EXPECT_FALSE(
      close_matrix_publisher(publisher, "test", diagnostics, std::chrono::milliseconds(50)));
  EXPECT_EQ(publisher.calls, 1U);
  EXPECT_EQ(publisher.refreshes, 1U);
  EXPECT_NE(diagnostics.str().find("deadline exhausted"), std::string::npos);
}

TEST(MatrixPublisherClose, UncertainAndTerminalErrorsAreNeverRetried) {
  for (const auto code : {ErrorCode::kPublicationPartial,
                          ErrorCode::kPublicationIndeterminate,
                          ErrorCode::kProtocolError,
                          ErrorCode::kClosed}) {
    ScriptedPublisher publisher{{code}};
    std::ostringstream diagnostics;
    EXPECT_FALSE(close_matrix_publisher(publisher, "test", diagnostics));
    EXPECT_EQ(publisher.calls, 1U);
    EXPECT_EQ(publisher.refreshes, 0U);
    EXPECT_NE(diagnostics.str().find("not retryable"), std::string::npos);
  }
}

TEST(MatrixPublisherClose, RejectsUnexpectedRepeatedCloseSuccess) {
  ScriptedPublisher publisher{{ErrorCode::kSuccess, ErrorCode::kSuccess}};
  std::ostringstream diagnostics;
  EXPECT_FALSE(close_matrix_publisher(publisher, "test", diagnostics));
  EXPECT_EQ(publisher.calls, 2U);
  EXPECT_NE(diagnostics.str().find("unexpected success"), std::string::npos);
}

}  // namespace
}  // namespace holoscan::test
