/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <chrono>
#include <cstdint>
#include <string>

#include <holomq/detail/transport/iox2/setup_error.hpp>

namespace holomq::detail::transport {

constexpr std::uint32_t kEventServiceSetupAttemptLimit = 5U;
constexpr std::chrono::milliseconds kEventServiceSetupRetryDelay{1};

[[nodiscard]] inline holomq::Error map_event_service_setup_error(
    const iox2::EventOpenOrCreateError error, const std::uint32_t attempts) {
  auto result = map_event_open_or_create_error(error);
  result.message += is_retryable_event_open_or_create_error(error)
                        ? "; setup retries exhausted after "
                        : "; setup failed after ";
  result.message += std::to_string(attempts) + (attempts == 1U ? " attempt" : " attempts");
  return result;
}

// Keep the backend operation and delay injectable so exhaustion and permanent failures can be
// tested without relying on thread scheduling or waiting for multiple backend creation timeouts.
template <typename Open, typename Pause>
[[nodiscard]] auto open_event_service_with_retry(Open&& open, Pause&& pause) {
  for (std::uint32_t attempt = 1U;; ++attempt) {
    auto result = open(attempt);
    if (result.has_value() || attempt == kEventServiceSetupAttemptLimit ||
        !is_retryable_event_open_or_create_error(result.error())) {
      return result;
    }
    pause();
  }
}

}  // namespace holomq::detail::transport
