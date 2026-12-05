/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <poll.h>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <utility>

#include "rdma_readiness_internal.hpp"

namespace holoscan::essential::detail {
inline Error rdma_channel_failure(const char* cause, int status) noexcept {
  std::array<char, 96U> message{};
  static_cast<void>(std::snprintf(
      message.data(), message.size(), "RDMA completion channel %s=%d", cause, status));
  try {
    return Error{ErrorCode::kFailure, message.data()};
  } catch (const std::bad_alloc&) {
    return Error{ErrorCode::kFailure};
  }
}

// A credit-independent health check never retrieves an event, acknowledges debt, or rearms.
inline expected<void, Error> observe_rdma_health(int descriptor) noexcept {
  pollfd status{descriptor, POLLIN, 0};
  const int checked = ::poll(&status, 1U, 0);
  const int poll_error = checked < 0 ? errno : 0;
  if (checked < 0 && poll_error != EINTR) {
    return make_unexpected(rdma_channel_failure("poll errno", poll_error));
  }
  if (checked > 0 && (status.revents & (POLLERR | POLLNVAL | POLLHUP)) != 0) {
    const char* cause = (status.revents & POLLNVAL) != 0  ? "POLLNVAL revents"
                        : (status.revents & POLLERR) != 0 ? "POLLERR revents"
                                                          : "POLLHUP revents";
    return make_unexpected(rdma_channel_failure(cause, status.revents));
  }
  // EINTR proves no terminal flag; a later owner scan retries without inventing failure.
  return {};
}

// Observe a bounded native event batch. The caller owns the generation-local counter;
// every obtained event is acknowledged before returning either progress or failure.
inline expected<std::uint64_t, Error> observe_rdma_completions(RdmaBackend& backend, int descriptor,
                                                               std::uint32_t batch,
                                                               std::uint64_t& progress) noexcept {
  struct AckDebt {
    RdmaBackend& backend;
    std::uint32_t count{};
    ~AckDebt() {
      if (count != 0U)
        backend.acknowledge(backend.cq_identity(), count);
    }
  } debt{backend};
  bool advanced = false;
  for (std::uint32_t index = 0; index < batch; ++index) {
    // Admission proves a nonblocking getter. Its empty result ends the batch without another
    // per-event descriptor probe; neither readiness nor a wait hint promises an event exists.
    auto event = backend.next_event();
    if (!event)
      return make_unexpected(std::move(event.error()));
    const auto& completion = *event;
    if (!completion.has_value())
      break;
    if (*completion != backend.cq_identity()) {
      backend.acknowledge(*completion, 1U);
      return make_unexpected(Error{ErrorCode::kProtocolError});
    }
    ++debt.count;
    auto armed = backend.rearm();
    if (!armed)
      return make_unexpected(std::move(armed.error()));
    if (progress == std::numeric_limits<std::uint64_t>::max())
      return make_unexpected(Error{ErrorCode::kResourceExhausted});
    ++progress;
    advanced = true;
  }
  // One post-batch diagnostic poll retains fatal channel detection even for a backend whose
  // EOF maps to empty, including busy owners. It never gates nonblocking retrieval. Earlier
  // getter/rearm/protocol failures return above unchanged, with all obtained debt discharged.
  auto health = observe_rdma_health(descriptor);
  if (!health)
    return make_unexpected(std::move(health.error()));
  return advanced ? progress : 0U;
}
}  // namespace holoscan::essential::detail
