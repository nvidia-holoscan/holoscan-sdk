/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "source_wait.hpp"

#include <algorithm>

#if defined(__linux__)
#include <sys/eventfd.h>
#endif

namespace holoscan::detail {

RuntimeWakeState::~RuntimeWakeState() {
#if defined(__linux__)
  const int descriptor = external_control_fd_.load(std::memory_order_relaxed);
  if (descriptor >= 0) {
    static_cast<void>(close(descriptor));
  }
#endif
}

#if defined(__linux__)
namespace {
void clear_external_revents(std::span<pollfd> descriptors) noexcept {
  for (auto& descriptor : descriptors) {
    descriptor.revents = 0;
  }
}

bool valid_external_wait_inventory(std::span<const pollfd> descriptors, int control) noexcept {
  return control >= 0 && !descriptors.empty() && descriptors.front().fd == control &&
         descriptors.front().events == POLLIN;
}

struct ExternalPollAttempt {
  int result;
  int error;
};

ExternalPollAttempt poll_external_descriptors(std::span<pollfd> descriptors,
                                              const timespec& timeout,
                                              std::chrono::steady_clock::time_point deadline,
                                              RuntimeExternalWaitObserver* observer,
                                              const std::uint32_t& accounting_partition) noexcept {
  if (observer != nullptr) {
    observer->submitted(accounting_partition, descriptors, deadline);
  }
  const int result = ppoll(descriptors.data(), descriptors.size(), &timeout, nullptr);
  const int error = result < 0 ? errno : 0;
  if (result < 0) {
    clear_external_revents(descriptors);
  }
  if (observer != nullptr) {
    observer->returned(accounting_partition, descriptors, result, error);
  }
  return {.result = result, .error = error};
}

bool consume_control_readiness(const pollfd& control, int poll_result) noexcept {
  if ((control.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0)
    return false;
  if (poll_result <= 0 || (control.revents & POLLIN) == 0)
    return true;
  std::uint64_t tokens{};
  ssize_t drained{};
  do {
    drained = read(control.fd, &tokens, sizeof(tokens));
  } while (drained < 0 && errno == EINTR);
  return drained >= 0 || errno == EAGAIN;
}
}  // namespace

bool RuntimeWakeState::prepare_external_wait() noexcept {
  if (external_control_descriptor() >= 0) {
    return true;
  }
  const int descriptor = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  if (descriptor < 0) {
    failed_.store(true, std::memory_order_relaxed);
    return false;
  }
  int absent = -1;
  if (!external_control_fd_.compare_exchange_strong(
          absent, descriptor, std::memory_order_relaxed)) {
    static_cast<void>(close(descriptor));
  }
  return true;
}

ExternalWaitResult RuntimeWakeState::wait_until_external(
    std::span<pollfd> descriptors, std::chrono::steady_clock::time_point deadline,
    RuntimeExternalWaitObserver* observer) noexcept {
  const int control = external_control_descriptor();
  if (!valid_external_wait_inventory(descriptors, control)) {
    clear_external_revents(descriptors);
    failed_.store(true, std::memory_order_relaxed);
    return {};
  }
  std::uint32_t observed = word_.load(std::memory_order_acquire);
  for (;;) {
    // Reused inventories never turn an early token, expired deadline or interrupted attempt
    // into fabricated descriptor evidence from a preceding wait.
    clear_external_revents(descriptors);
    if (take_token(observed)) {
      return {.awakened = true};
    }
    if (observed == 0U &&
        !word_.compare_exchange_weak(
            observed, kParked, std::memory_order_acquire, std::memory_order_acquire)) {
      continue;
    }
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) {
      observed = word_.fetch_and(~kParked, std::memory_order_acquire) & ~kParked;
      return {.awakened = take_token(observed)};
    }
    const auto remaining = std::chrono::duration_cast<std::chrono::nanoseconds>(deadline - now);
    const auto seconds = std::chrono::duration_cast<std::chrono::seconds>(remaining);
    const timespec timeout{.tv_sec = static_cast<time_t>(seconds.count()),
                           .tv_nsec = static_cast<long>((remaining - seconds).count())};
    const auto [result, error] =
        poll_external_descriptors(descriptors, timeout, deadline, observer, accounting_partition);
    // The absolute deadline survives EINTR and spurious control-FD hints.
    observed = word_.fetch_and(~kParked, std::memory_order_acquire) & ~kParked;
    if (result < 0) {
      if (error != EINTR) {
        failed_.store(true, std::memory_order_relaxed);
        return {};
      }
      if (take_token(observed)) {
        return {.awakened = true};
      }
      observed = word_.load(std::memory_order_acquire);
      continue;
    }
    if (!consume_control_readiness(descriptors.front(), result)) {
      clear_external_revents(descriptors);
      failed_.store(true, std::memory_order_relaxed);
      return {};
    }
    const bool signalled = take_token(observed);
    const bool external =
        result > 0 && std::ranges::any_of(descriptors.subspan(1), [](const pollfd& descriptor) {
          return descriptor.revents != 0;
        });
    if (signalled || external) {
      return {.awakened = true, .descriptors_observed = true};
    }
    if (result == 0) {
      return {.descriptors_observed = true};
    }
    observed = word_.load(std::memory_order_acquire);
  }
}
#endif

}  // namespace holoscan::detail
