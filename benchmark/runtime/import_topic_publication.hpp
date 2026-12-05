/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <chrono>
#include <cstdint>

#include <holoscan/core/errors.hpp>
#include <holoscan/core/expected.hpp>

namespace holoscan::benchmark_support {

// Always attempt the message once, keeping its original timestamp through proven-undelivered
// retries. The deadline bounds retries, not the first attempt or a blocking transport call;
// the publisher process's parent bound remains necessary.
// Pacing belongs to the caller, once per logical message rather than once per attempt.
template <typename Emit, typename Now, typename Backoff>
[[nodiscard]] expected<std::uint32_t, Error> publish_timestamp_until(
    const std::uint64_t timestamp, const std::chrono::steady_clock::time_point deadline,
    Emit&& emit, Now&& now, Backoff&& backoff) {
  for (;;) {
    auto published = emit(timestamp);
    if (published || (published.error().code != ErrorCode::kNotReady &&
                      published.error().code != ErrorCode::kBackpressured)) {
      return published;
    }
    if (now() >= deadline)
      break;
    backoff(deadline);
    if (now() >= deadline)
      break;
  }
  return make_unexpected(
      Error{ErrorCode::kTimeout, "import benchmark publication retry deadline expired"});
}

}  // namespace holoscan::benchmark_support
