/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <chrono>
#include <cstdint>
#include <string>
#include <type_traits>

#include <holomq/detail/transport/iox2/setup_error.hpp>

namespace holomq::detail::transport {

constexpr std::uint32_t kPubSubServiceSetupAttemptLimit = 5U;
// Initial opens stop after two full backend timeouts; other transitions keep the call budget.
constexpr std::uint32_t kPubSubServiceCreationTimeoutLimit = 2U;
constexpr std::chrono::milliseconds kPubSubServiceSetupRetryDelay{1};

// The last owner of a publish-subscribe service removes its dynamic segment before its static
// configuration. An open between those steps finds the configuration without the segment and
// reports a corrupted service; an open of a service marked for removal reports that instead.
// Removal can also change permissions on a static inode already held by the opener, which then
// reports HangsInCreation after the backend timeout. Retry with a fresh pathname lookup; genuinely
// corrupted or unfinished services still fail after the bounded attempts.
[[nodiscard]] inline bool is_retryable_publish_subscribe_setup_error(
    const iox2::PublishSubscribeOpenError error) noexcept {
  return error == iox2::PublishSubscribeOpenError::ServiceInCorruptedState ||
         error == iox2::PublishSubscribeOpenError::IsMarkedForDestruction ||
         error == iox2::PublishSubscribeOpenError::HangsInCreation;
}

[[nodiscard]] inline bool is_retryable_publish_subscribe_setup_error(
    const iox2::PublishSubscribeOpenOrCreateError error) noexcept {
  using IoxError = iox2::PublishSubscribeOpenOrCreateError;
  switch (error) {
    case IoxError::OpenDoesNotExist:
    case IoxError::OpenServiceInCorruptedState:
    case IoxError::OpenIsMarkedForDestruction:
    case IoxError::OpenHangsInCreation:
    case IoxError::CreateServiceInCorruptedState:
    case IoxError::CreateOldConnectionsStillActive:
    case IoxError::CreateAlreadyExists:
    case IoxError::CreateIsBeingCreatedByAnotherInstance:
    case IoxError::CreateHangsInCreation:
    case IoxError::SystemInFlux:
      return true;
    default:
      return false;
  }
}

[[nodiscard]] inline holomq::Error map_publish_subscribe_setup_error(
    const iox2::PublishSubscribeOpenError error, const std::uint32_t attempts) {
  auto result = map_publish_subscribe_open_error(error);
  if (is_retryable_publish_subscribe_setup_error(error)) {
    result.message += "; open retries exhausted after " + std::to_string(attempts) + " attempts";
  }
  return result;
}

[[nodiscard]] inline holomq::Error map_publish_subscribe_setup_error(
    const iox2::PublishSubscribeOpenOrCreateError error, const std::uint32_t attempts) {
  auto result = map_publish_subscribe_open_or_create_error(error);
  if (is_retryable_publish_subscribe_setup_error(error)) {
    result.message +=
        "; open-or-create retries exhausted after " + std::to_string(attempts) + " attempts";
  }
  return result;
}

// Keep the backend operation and delay injectable so the removal window can be tested
// deterministically without relying on thread scheduling.
template <typename Open, typename Pause>
[[nodiscard]] auto setup_pub_sub_service_with_retry(Open&& open, Pause&& pause) {
  std::uint32_t creation_timeouts = 0U;
  for (std::uint32_t attempt = 1U;; ++attempt) {
    auto result = open(attempt);
    if (result.has_value() || attempt == kPubSubServiceSetupAttemptLimit ||
        !is_retryable_publish_subscribe_setup_error(result.error())) {
      return result;
    }
    if constexpr (std::is_same_v<std::decay_t<decltype(result.error())>,
                                 iox2::PublishSubscribeOpenError>) {
      if (result.error() == iox2::PublishSubscribeOpenError::HangsInCreation &&
          ++creation_timeouts == kPubSubServiceCreationTimeoutLimit) {
        return result;
      }
    }
    pause();
  }
}

}  // namespace holomq::detail::transport
