// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <chrono>
#include <optional>
#include <utility>

#include <holoscan/core/errors.hpp>
#include <holoscan/core/expected.hpp>

namespace holoscan::channel_internal {

[[nodiscard]] inline std::chrono::nanoseconds effective_tensor_attach_bound(
    const std::chrono::nanoseconds catalog_bound,
    const std::optional<std::chrono::nanoseconds> caller_bound) noexcept {
  return std::min(caller_bound.value_or(catalog_bound), catalog_bound);
}

// Endpoint construction precedes this loop. Inject time and pause operations so tests can
// qualify its peer-wait budget independently of transport startup and scheduler delays.
template <typename DataPublisher, typename HealthPublisher, typename Now, typename Pause>
[[nodiscard]] expected<void, Error> wait_for_required_tensor_peers(
    const std::chrono::nanoseconds catalog_bound,
    const std::optional<std::chrono::nanoseconds> caller_bound, DataPublisher& data,
    HealthPublisher* health, Now&& now, Pause&& pause) noexcept {
  constexpr std::chrono::nanoseconds kPollInterval = std::chrono::milliseconds{1};
  const auto bound = effective_tensor_attach_bound(catalog_bound, caller_bound);
  const auto started = now();
  while (true) {
    if (health != nullptr) {
      auto refreshed_health = health->update_connections();
      if (!refreshed_health) {
        return make_unexpected(std::move(refreshed_health).error());
      }
    }
    auto refreshed_data = data.update_connections();
    if (!refreshed_data) {
      return make_unexpected(std::move(refreshed_data).error());
    }
    if (data.has_subscribers() && (health == nullptr || health->has_subscribers())) {
      return {};
    }

    const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(now() - started);
    if (elapsed >= bound) {
      const bool data_missing = !data.has_subscribers();
      const bool health_missing = health != nullptr && !health->has_subscribers();
      return make_unexpected(Error{
          ErrorCode::kTimeout,
          data_missing ? (health_missing ? "ENDPOINT_REQUIRED_PEER_TIMEOUT|missing="
                                           "data_subscriber,clock_health_subscriber"
                                         : "ENDPOINT_REQUIRED_PEER_TIMEOUT|missing=data_subscriber")
                       : "ENDPOINT_REQUIRED_PEER_TIMEOUT|missing=clock_health_subscriber"});
    }
    pause(std::min(kPollInterval, bound - elapsed));
  }
}

}  // namespace holoscan::channel_internal
