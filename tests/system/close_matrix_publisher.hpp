/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <chrono>
#include <cstddef>
#include <iostream>
#include <ostream>
#include <string_view>
#include <thread>

#include <holoscan/core/errors.hpp>

namespace holoscan::test {

// External publishers can reject a close before submission without consuming authority.
// Never retry a partial or uncertain publication: that could publish EOS twice.
template <typename Publisher>
[[nodiscard]] bool close_matrix_publisher(
    Publisher& publisher, std::string_view endpoint, std::ostream& diagnostics = std::cerr,
    std::chrono::steady_clock::duration timeout = std::chrono::seconds(10)) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  std::size_t attempts = 0;
  Error last_error{};
  while (true) {
    ++attempts;
    auto closed = publisher.close();
    if (closed) {
      if (attempts > 1U) {
        diagnostics << "matrix producer close recovered for " << endpoint << " after " << attempts
                    << " attempts: code=" << static_cast<int>(last_error.code) << ", "
                    << runtime_error_message(last_error) << '\n';
      }
      auto repeated = publisher.close();
      if (!repeated && repeated.error().code == ErrorCode::kClosed) {
        return true;
      }
      diagnostics << "matrix repeated producer close failed for " << endpoint << ": "
                  << (repeated ? "unexpected success" : runtime_error_message(repeated.error()))
                  << '\n';
      return false;
    }
    const auto code = closed.error().code;
    last_error = closed.error();
    const bool retryable = code == ErrorCode::kNotReady || code == ErrorCode::kBackpressured;
    if (!retryable || std::chrono::steady_clock::now() >= deadline) {
      diagnostics << "matrix producer close failed for " << endpoint << " after " << attempts
                  << " attempts: code=" << static_cast<int>(code) << ", "
                  << runtime_error_message(closed.error())
                  << (retryable ? " (deadline exhausted)" : " (not retryable)") << '\n';
      return false;
    }
    auto refreshed = publisher.update_connections();
    if (!refreshed) {
      diagnostics << "matrix producer close refresh failed for " << endpoint
                  << ": code=" << static_cast<int>(refreshed.error().code) << ", "
                  << runtime_error_message(refreshed.error()) << '\n';
      return false;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    if (std::chrono::steady_clock::now() >= deadline) {
      diagnostics << "matrix producer close failed for " << endpoint << " after " << attempts
                  << " attempts: code=" << static_cast<int>(last_error.code) << ", "
                  << runtime_error_message(last_error) << " (deadline exhausted)\n";
      return false;
    }
  }
}

}  // namespace holoscan::test
