/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <future>
#include <initializer_list>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <holomq/detail/transport/iox2/event_service_setup.hpp>
#include <holomq/detail/transport/iox2/pubsub_service_setup.hpp>
#include <holomq/detail/transport/iox2/setup_error.hpp>
#include <holomq/errors.hpp>
#include <holomq/expected.hpp>
#include <holomq/logger.hpp>

#if !defined(_WIN32)
#include <holomq/detail/transport/iox2/runtime.hpp>

#include <iox2/node.hpp>
#include <iox2/service_name.hpp>

#include <unistd.h>
#endif

namespace {

template <typename IoxError>
struct MappingCase {
  IoxError input;
  holomq::ErrorCode expected;
};

template <typename IoxError, typename Mapper>
void expect_mappings(const std::initializer_list<MappingCase<IoxError>> cases, Mapper mapper) {
  for (const auto& [input, expected] : cases) {
    const holomq::Error mapped = mapper(input);
    EXPECT_EQ(mapped.code, expected);
    EXPECT_FALSE(mapped.message.empty());
  }
}

TEST(Iox2SetupErrorTest, MapsServiceNameAndNodeErrors) {
  using holomq::ErrorCode;
  using holomq::detail::transport::map_node_creation_error;
  using holomq::detail::transport::map_service_name_error;

  expect_mappings<iox2::bb::SemanticStringError>(
      {{iox2::bb::SemanticStringError::InvalidContent, ErrorCode::kInvalidArgument},
       {iox2::bb::SemanticStringError::ExceedsMaximumLength, ErrorCode::kInvalidArgument}},
      map_service_name_error);
  expect_mappings<iox2::NodeCreationFailure>(
      {{iox2::NodeCreationFailure::InsufficientPermissions, ErrorCode::kPermissionDenied},
       {iox2::NodeCreationFailure::InternalError, ErrorCode::kFailure},
       {iox2::NodeCreationFailure::SystemCorrupted, ErrorCode::kFailure}},
      map_node_creation_error);
}

TEST(Iox2SetupErrorTest, MapsOpenErrorsAndOnlyCreatesWhenServiceIsMissing) {
  using IoxError = iox2::PublishSubscribeOpenError;
  using holomq::ErrorCode;
  using holomq::detail::transport::is_missing_publish_subscribe_service;
  using holomq::detail::transport::map_publish_subscribe_open_error;

  const std::initializer_list<MappingCase<IoxError>> cases = {
      {IoxError::DoesNotExist, ErrorCode::kNotFound},
      {IoxError::InternalFailure, ErrorCode::kFailure},
      {IoxError::IncompatibleTypes, ErrorCode::kIncompatible},
      {IoxError::IncompatibleMessagingPattern, ErrorCode::kIncompatible},
      {IoxError::IncompatibleAttributes, ErrorCode::kIncompatible},
      {IoxError::DoesNotSupportRequestedMinBufferSize, ErrorCode::kIncompatible},
      {IoxError::DoesNotSupportRequestedMinHistorySize, ErrorCode::kIncompatible},
      {IoxError::DoesNotSupportRequestedMinSubscriberBorrowedSamples, ErrorCode::kIncompatible},
      {IoxError::DoesNotSupportRequestedAmountOfPublishers, ErrorCode::kIncompatible},
      {IoxError::DoesNotSupportRequestedAmountOfSubscribers, ErrorCode::kIncompatible},
      {IoxError::DoesNotSupportRequestedAmountOfNodes, ErrorCode::kIncompatible},
      {IoxError::IncompatibleOverflowBehavior, ErrorCode::kIncompatible},
      {IoxError::InsufficientPermissions, ErrorCode::kPermissionDenied},
      {IoxError::ServiceInCorruptedState, ErrorCode::kStaleEndpoint},
      {IoxError::HangsInCreation, ErrorCode::kNotReady},
      {IoxError::ExceedsMaxNumberOfNodes, ErrorCode::kResourceExhausted},
      {IoxError::IsMarkedForDestruction, ErrorCode::kNotReady},
  };

  expect_mappings<IoxError>(cases, map_publish_subscribe_open_error);
  for (const auto& mapping : cases) {
    EXPECT_EQ(is_missing_publish_subscribe_service(mapping.input),
              mapping.input == IoxError::DoesNotExist);
  }
}

TEST(Iox2SetupErrorTest, MapsPublishSubscribeServiceErrors) {
  using IoxError = iox2::PublishSubscribeOpenOrCreateError;
  using holomq::ErrorCode;
  using holomq::detail::transport::map_publish_subscribe_open_or_create_error;

  expect_mappings<IoxError>(
      {{IoxError::OpenDoesNotExist, ErrorCode::kNotFound},
       {IoxError::OpenInternalFailure, ErrorCode::kFailure},
       {IoxError::OpenIncompatibleTypes, ErrorCode::kIncompatible},
       {IoxError::OpenIncompatibleMessagingPattern, ErrorCode::kIncompatible},
       {IoxError::OpenIncompatibleAttributes, ErrorCode::kIncompatible},
       {IoxError::OpenDoesNotSupportRequestedMinBufferSize, ErrorCode::kIncompatible},
       {IoxError::OpenDoesNotSupportRequestedMinHistorySize, ErrorCode::kIncompatible},
       {IoxError::OpenDoesNotSupportRequestedMinSubscriberBorrowedSamples,
        ErrorCode::kIncompatible},
       {IoxError::OpenDoesNotSupportRequestedAmountOfPublishers, ErrorCode::kIncompatible},
       {IoxError::OpenDoesNotSupportRequestedAmountOfSubscribers, ErrorCode::kIncompatible},
       {IoxError::OpenDoesNotSupportRequestedAmountOfNodes, ErrorCode::kIncompatible},
       {IoxError::OpenIncompatibleOverflowBehavior, ErrorCode::kIncompatible},
       {IoxError::OpenInsufficientPermissions, ErrorCode::kPermissionDenied},
       {IoxError::OpenServiceInCorruptedState, ErrorCode::kStaleEndpoint},
       {IoxError::OpenHangsInCreation, ErrorCode::kNotReady},
       {IoxError::OpenExceedsMaxNumberOfNodes, ErrorCode::kResourceExhausted},
       {IoxError::OpenIsMarkedForDestruction, ErrorCode::kNotReady},
       {IoxError::CreateServiceInCorruptedState, ErrorCode::kStaleEndpoint},
       {IoxError::CreateSubscriberBufferMustBeLargerThanHistorySize, ErrorCode::kInvalidArgument},
       {IoxError::CreateAlreadyExists, ErrorCode::kNotReady},
       {IoxError::CreateInsufficientPermissions, ErrorCode::kPermissionDenied},
       {IoxError::CreateInternalFailure, ErrorCode::kFailure},
       {IoxError::CreateIsBeingCreatedByAnotherInstance, ErrorCode::kNotReady},
       {IoxError::CreateOldConnectionsStillActive, ErrorCode::kStaleEndpoint},
       {IoxError::CreateHangsInCreation, ErrorCode::kNotReady},
       {IoxError::SystemInFlux, ErrorCode::kNotReady}},
      map_publish_subscribe_open_or_create_error);
}

TEST(Iox2SetupErrorTest, MapsEventServiceErrors) {
  using IoxError = iox2::EventOpenOrCreateError;
  using holomq::ErrorCode;
  using holomq::detail::transport::map_event_open_or_create_error;

  expect_mappings<IoxError>(
      {{IoxError::OpenDoesNotExist, ErrorCode::kNotFound},
       {IoxError::OpenInsufficientPermissions, ErrorCode::kPermissionDenied},
       {IoxError::OpenServiceInCorruptedState, ErrorCode::kStaleEndpoint},
       {IoxError::OpenIncompatibleDeadline, ErrorCode::kIncompatible},
       {IoxError::OpenIncompatibleMessagingPattern, ErrorCode::kIncompatible},
       {IoxError::OpenIncompatibleAttributes, ErrorCode::kIncompatible},
       {IoxError::OpenIncompatibleNotifierCreatedEvent, ErrorCode::kIncompatible},
       {IoxError::OpenIncompatibleNotifierDroppedEvent, ErrorCode::kIncompatible},
       {IoxError::OpenIncompatibleNotifierDeadEvent, ErrorCode::kIncompatible},
       {IoxError::OpenInternalFailure, ErrorCode::kFailure},
       {IoxError::OpenHangsInCreation, ErrorCode::kNotReady},
       {IoxError::OpenDoesNotSupportRequestedAmountOfNotifiers, ErrorCode::kIncompatible},
       {IoxError::OpenDoesNotSupportRequestedAmountOfListeners, ErrorCode::kIncompatible},
       {IoxError::OpenDoesNotSupportRequestedMaxEventId, ErrorCode::kIncompatible},
       {IoxError::OpenDoesNotSupportRequestedAmountOfNodes, ErrorCode::kIncompatible},
       {IoxError::OpenExceedsMaxNumberOfNodes, ErrorCode::kResourceExhausted},
       {IoxError::OpenIsMarkedForDestruction, ErrorCode::kNotReady},
       {IoxError::CreateServiceInCorruptedState, ErrorCode::kStaleEndpoint},
       {IoxError::CreateInternalFailure, ErrorCode::kFailure},
       {IoxError::CreateIsBeingCreatedByAnotherInstance, ErrorCode::kNotReady},
       {IoxError::CreateAlreadyExists, ErrorCode::kNotReady},
       {IoxError::CreateHangsInCreation, ErrorCode::kNotReady},
       {IoxError::CreateInsufficientPermissions, ErrorCode::kPermissionDenied},
       {IoxError::CreateOldConnectionsStillActive, ErrorCode::kStaleEndpoint},
       {IoxError::SystemInFlux, ErrorCode::kNotReady}},
      map_event_open_or_create_error);
}

// REQ: CHAN-174
TEST(Iox2SetupErrorTest, RetriesOnlyTransientEventServiceCleanupErrors) {
  using IoxError = iox2::EventOpenOrCreateError;
  using holomq::detail::transport::is_retryable_event_open_or_create_error;

  EXPECT_TRUE(is_retryable_event_open_or_create_error(IoxError::OpenDoesNotExist));
  EXPECT_TRUE(is_retryable_event_open_or_create_error(IoxError::OpenServiceInCorruptedState));
  EXPECT_TRUE(is_retryable_event_open_or_create_error(IoxError::OpenIsMarkedForDestruction));
  EXPECT_TRUE(is_retryable_event_open_or_create_error(IoxError::OpenHangsInCreation));
  EXPECT_TRUE(is_retryable_event_open_or_create_error(IoxError::CreateServiceInCorruptedState));
  EXPECT_TRUE(is_retryable_event_open_or_create_error(IoxError::CreateOldConnectionsStillActive));

  EXPECT_FALSE(is_retryable_event_open_or_create_error(IoxError::OpenIncompatibleAttributes));
  EXPECT_FALSE(is_retryable_event_open_or_create_error(IoxError::OpenInsufficientPermissions));
  EXPECT_FALSE(is_retryable_event_open_or_create_error(IoxError::CreateInternalFailure));
  EXPECT_FALSE(is_retryable_event_open_or_create_error(IoxError::SystemInFlux));
  EXPECT_FALSE(is_retryable_event_open_or_create_error(IoxError::CreateHangsInCreation));
}

// REQ: CHAN-175
TEST(Iox2SetupErrorTest, NamesCreationOrRetirementAndTheExhaustedAttemptCount) {
  using namespace holomq::detail::transport;
  using IoxError = iox2::EventOpenOrCreateError;
  const auto mapped = map_event_open_or_create_error(IoxError::OpenHangsInCreation);
  EXPECT_EQ(mapped.code, holomq::ErrorCode::kNotReady);
  EXPECT_EQ(mapped.message,
            "event service stayed in creation or retirement past the backend creation timeout "
            "(iceoryx2 OpenHangsInCreation)");
  const auto exhausted = map_event_service_setup_error(IoxError::OpenHangsInCreation, 5U);
  EXPECT_EQ(exhausted.code, holomq::ErrorCode::kNotReady);
  EXPECT_EQ(exhausted.message,
            "event service stayed in creation or retirement past the backend creation timeout "
            "(iceoryx2 OpenHangsInCreation); setup retries exhausted after 5 attempts");
  const auto permanent = map_event_service_setup_error(IoxError::OpenInsufficientPermissions, 1U);
  EXPECT_EQ(permanent.code, holomq::ErrorCode::kPermissionDenied);
  EXPECT_EQ(
      permanent.message,
      "insufficient permission to open or create event service; setup failed after 1 attempt");
}

// REQ: CHAN-174
TEST(Iox2SetupErrorTest, RecoversFromEventOpenCreationTimeoutWithinTheAttemptLimit) {
  using namespace holomq::detail::transport;
  using IoxError = iox2::EventOpenOrCreateError;
  std::uint32_t calls = 0U;
  std::uint32_t pauses = 0U;
  auto result = open_event_service_with_retry(
      [&](std::uint32_t attempt) -> holomq::expected<int, IoxError> {
        ++calls;
        if (attempt < kEventServiceSetupAttemptLimit) {
          return holomq::make_unexpected(IoxError::OpenHangsInCreation);
        }
        return 17;
      },
      [&] { ++pauses; });
  ASSERT_TRUE(result);
  EXPECT_EQ(*result, 17);
  EXPECT_EQ(calls, kEventServiceSetupAttemptLimit);
  EXPECT_EQ(pauses, calls - 1U);
}

// REQ: CHAN-174
TEST(Iox2SetupErrorTest, BoundsRepeatedEventOpenCreationTimeouts) {
  using namespace holomq::detail::transport;
  using IoxError = iox2::EventOpenOrCreateError;
  std::uint32_t calls = 0U;
  std::uint32_t pauses = 0U;
  auto result = open_event_service_with_retry(
      [&](std::uint32_t) -> holomq::expected<int, IoxError> {
        ++calls;
        return holomq::make_unexpected(IoxError::OpenHangsInCreation);
      },
      [&] { ++pauses; });
  ASSERT_FALSE(result);
  EXPECT_EQ(result.error(), IoxError::OpenHangsInCreation);
  EXPECT_EQ(calls, kEventServiceSetupAttemptLimit);
  EXPECT_EQ(pauses, calls - 1U);
}

// REQ: CHAN-174
TEST(Iox2SetupErrorTest, StopsEventSetupImmediatelyOnNonRetryableErrors) {
  using IoxError = iox2::EventOpenOrCreateError;
  for (const auto error : {IoxError::OpenIncompatibleAttributes,
                           IoxError::OpenInsufficientPermissions,
                           IoxError::CreateInternalFailure,
                           IoxError::SystemInFlux,
                           IoxError::CreateHangsInCreation}) {
    std::uint32_t calls = 0U;
    std::uint32_t pauses = 0U;
    auto result = holomq::detail::transport::open_event_service_with_retry(
        [&](std::uint32_t) -> holomq::expected<int, IoxError> {
          ++calls;
          return holomq::make_unexpected(error);
        },
        [&] { ++pauses; });
    ASSERT_FALSE(result);
    EXPECT_EQ(result.error(), error);
    EXPECT_EQ(calls, 1U);
    EXPECT_EQ(pauses, 0U);
  }
}

// REQ: CHAN-180
TEST(Iox2SetupErrorTest, RetriesOnlyPublishSubscribeRemovalTransitions) {
  using IoxError = iox2::PublishSubscribeOpenError;
  using holomq::detail::transport::is_retryable_publish_subscribe_setup_error;

  EXPECT_TRUE(is_retryable_publish_subscribe_setup_error(IoxError::ServiceInCorruptedState));
  EXPECT_TRUE(is_retryable_publish_subscribe_setup_error(IoxError::IsMarkedForDestruction));
  EXPECT_TRUE(is_retryable_publish_subscribe_setup_error(IoxError::HangsInCreation));

  EXPECT_FALSE(is_retryable_publish_subscribe_setup_error(IoxError::DoesNotExist));
  EXPECT_FALSE(is_retryable_publish_subscribe_setup_error(IoxError::IncompatibleAttributes));
  EXPECT_FALSE(is_retryable_publish_subscribe_setup_error(IoxError::InsufficientPermissions));
  EXPECT_FALSE(is_retryable_publish_subscribe_setup_error(IoxError::InternalFailure));
}

// REQ: CHAN-180
TEST(Iox2SetupErrorTest, BoundsPublishSubscribeRemovalRetriesAndKeepsTheStaleCategory) {
  using namespace holomq::detail::transport;
  using IoxError = iox2::PublishSubscribeOpenError;
  std::uint32_t calls = 0U;
  std::uint32_t pauses = 0U;
  auto result = setup_pub_sub_service_with_retry(
      [&](std::uint32_t) -> holomq::expected<int, IoxError> {
        ++calls;
        return holomq::make_unexpected(IoxError::ServiceInCorruptedState);
      },
      [&] { ++pauses; });
  ASSERT_FALSE(result);
  EXPECT_EQ(result.error(), IoxError::ServiceInCorruptedState);
  EXPECT_EQ(calls, kPubSubServiceSetupAttemptLimit);
  EXPECT_EQ(pauses, calls - 1U);
  const auto exhausted = map_publish_subscribe_setup_error(result.error(), calls);
  EXPECT_EQ(exhausted.code, holomq::ErrorCode::kStaleEndpoint);
  EXPECT_EQ(exhausted.message,
            "publish-subscribe service resources are stale or corrupted; open retries exhausted "
            "after 5 attempts");
  // Errors that are not removal transitions keep their existing diagnostics.
  const auto incompatible = map_publish_subscribe_setup_error(IoxError::IncompatibleAttributes, 1U);
  EXPECT_EQ(incompatible.code, holomq::ErrorCode::kIncompatible);
  EXPECT_EQ(incompatible.message, "publish-subscribe service attributes are incompatible");
}

// REQ: CHAN-180
TEST(Iox2SetupErrorTest, StopsPublishSubscribeOpenImmediatelyOutsideRemoval) {
  using IoxError = iox2::PublishSubscribeOpenError;
  for (const auto error : {IoxError::DoesNotExist,
                           IoxError::IncompatibleAttributes,
                           IoxError::InsufficientPermissions,
                           IoxError::InternalFailure}) {
    std::uint32_t calls = 0U;
    std::uint32_t pauses = 0U;
    auto result = holomq::detail::transport::setup_pub_sub_service_with_retry(
        [&](std::uint32_t) -> holomq::expected<int, IoxError> {
          ++calls;
          return holomq::make_unexpected(error);
        },
        [&] { ++pauses; });
    ASSERT_FALSE(result);
    EXPECT_EQ(result.error(), error);
    EXPECT_EQ(calls, 1U);
    EXPECT_EQ(pauses, 0U);
  }
}

// REQ: CHAN-180
TEST(Iox2SetupErrorTest, RecoversPublishSubscribeCreationTransitionsWithFreshAttempts) {
  using IoxError = iox2::PublishSubscribeOpenOrCreateError;
  for (const auto error : {IoxError::OpenDoesNotExist,
                           IoxError::OpenServiceInCorruptedState,
                           IoxError::OpenIsMarkedForDestruction,
                           IoxError::OpenHangsInCreation,
                           IoxError::CreateServiceInCorruptedState,
                           IoxError::CreateOldConnectionsStillActive,
                           IoxError::CreateAlreadyExists,
                           IoxError::CreateIsBeingCreatedByAnotherInstance,
                           IoxError::CreateHangsInCreation,
                           IoxError::SystemInFlux}) {
    SCOPED_TRACE(static_cast<unsigned>(error));
    std::uint32_t calls = 0U;
    std::uint32_t pauses = 0U;
    // Key setup: inject each transient creation error once, then let the next attempt succeed.
    auto result = holomq::detail::transport::setup_pub_sub_service_with_retry(
        [&](std::uint32_t) -> holomq::expected<int, IoxError> {
          return ++calls == 1U ? holomq::expected<int, IoxError>{holomq::make_unexpected(error)}
                               : holomq::expected<int, IoxError>{42};
        },
        [&] { ++pauses; });
    // Key assertion: recovery returns the successful value after exactly one pause and retry.
    ASSERT_TRUE(result);
    EXPECT_EQ(*result, 42);
    EXPECT_EQ(calls, 2U);
    EXPECT_EQ(pauses, 1U);
  }
}

// REQ: CHAN-180
TEST(Iox2SetupErrorTest, BoundsPublishSubscribeCreationRetriesAndPreservesErrors) {
  using namespace holomq::detail::transport;
  using IoxError = iox2::PublishSubscribeOpenOrCreateError;
  // Key setup: keep returning each transient or permanent creation error on every attempt.
  const std::initializer_list<std::pair<IoxError, bool>> cases{
      {IoxError::OpenHangsInCreation, true},
      {IoxError::OpenServiceInCorruptedState, true},
      {IoxError::SystemInFlux, true},
      {IoxError::OpenIncompatibleAttributes, false},
      {IoxError::OpenInsufficientPermissions, false},
      {IoxError::CreateInsufficientPermissions, false},
      {IoxError::OpenExceedsMaxNumberOfNodes, false},
      {IoxError::CreateSubscriberBufferMustBeLargerThanHistorySize, false},
      {IoxError::CreateInternalFailure, false},
  };
  for (const auto& [error, retryable] : cases) {
    SCOPED_TRACE(static_cast<unsigned>(error));
    std::uint32_t calls = 0U;
    std::uint32_t pauses = 0U;
    auto result = setup_pub_sub_service_with_retry(
        [&](std::uint32_t) -> holomq::expected<int, IoxError> {
          ++calls;
          return holomq::make_unexpected(error);
        },
        [&] { ++pauses; });
    // Key assertion: transient errors exhaust the retry bound; permanent errors stop immediately.
    // Both preserve their error category, with exhaustion context added only after retries.
    ASSERT_FALSE(result);
    EXPECT_EQ(result.error(), error);
    EXPECT_EQ(calls, retryable ? kPubSubServiceSetupAttemptLimit : 1U);
    EXPECT_EQ(pauses, calls - 1U);
    const auto mapped = map_publish_subscribe_setup_error(result.error(), calls);
    const auto original = map_publish_subscribe_open_or_create_error(error);
    EXPECT_EQ(mapped.code, original.code);
    EXPECT_EQ(mapped.message,
              original.message +
                  (retryable ? "; open-or-create retries exhausted after 5 attempts" : ""));
  }
}

// REQ: CHAN-180
TEST(Iox2SetupErrorTest, BoundsCreationTimeoutRetriesAndRecoversWithFreshOpen) {
  using namespace holomq::detail::transport;
  using IoxError = iox2::PublishSubscribeOpenError;
  for (const bool persistent : {false, true}) {
    unsigned calls = 0U;
    unsigned pauses = 0U;
    auto result = setup_pub_sub_service_with_retry(
        [&](std::uint32_t) -> holomq::expected<int, IoxError> {
          ++calls;
          if (persistent || calls == 1U) {
            return holomq::make_unexpected(IoxError::HangsInCreation);
          }
          return 42;
        },
        [&] { ++pauses; });
    EXPECT_EQ(calls, 2U);
    EXPECT_EQ(pauses, 1U);
    if (persistent) {
      ASSERT_FALSE(result);
      EXPECT_EQ(result.error(), IoxError::HangsInCreation);
      const auto mapped = map_publish_subscribe_setup_error(result.error(), calls);
      EXPECT_EQ(mapped.code, holomq::ErrorCode::kNotReady);
      EXPECT_EQ(
          mapped.message,
          "publish-subscribe service stayed in creation or retirement past the backend "
          "creation timeout (iceoryx2 HangsInCreation); open retries exhausted after 2 attempts");
    } else {
      ASSERT_TRUE(result);
      EXPECT_EQ(*result, 42);
    }
  }

  // Removal transitions do not consume the creation-timeout limit.
  unsigned calls = 0U;
  unsigned pauses = 0U;
  auto result = setup_pub_sub_service_with_retry(
      [&](std::uint32_t) -> holomq::expected<int, IoxError> {
        ++calls;
        return holomq::make_unexpected(calls == 1U ? IoxError::ServiceInCorruptedState
                                                   : IoxError::HangsInCreation);
      },
      [&] { ++pauses; });
  ASSERT_FALSE(result);
  EXPECT_EQ(result.error(), IoxError::HangsInCreation);
  EXPECT_EQ(calls, 3U);
  EXPECT_EQ(pauses, 2U);
}

#if !defined(_WIN32)
// These barriers exercise POSIX unlink-while-open behavior and its backend trace.
struct ServiceOpenRemovalGate {
  std::mutex mutex;
  std::condition_variable ready;
  bool armed{};
  bool opened{};
  bool released{};
  bool released_before_timeout{};
  unsigned opens{};
  std::string service_hash;

  static void log(holomq::LogLevel, const char*, int, const char*, const char* message,
                  void* data) noexcept {
    const std::string_view text{message};
    // The pinned backend traces file acquisition before inspecting its permissions. The first
    // open probes existence; the second acquires the descriptor used by StaticStorage::open.
    if (!text.starts_with("[iox2][FileBuilder") || text.find("/services/") == text.npos ||
        text.find("}] opened") == text.npos) {
      return;
    }
    auto& gate = *static_cast<ServiceOpenRemovalGate*>(data);
    std::unique_lock lock{gate.mutex};
    if (!gate.service_hash.empty() && text.find(gate.service_hash) == text.npos) {
      return;
    }
    if (!gate.armed || ++gate.opens != 2U) {
      return;
    }
    gate.opened = true;
    gate.ready.notify_all();
    gate.released_before_timeout =
        gate.ready.wait_for(lock, std::chrono::seconds(5), [&] { return gate.released; });
  }
};

// Route backend trace output to one gate for the lifetime of a test.
struct SetupTraceLogging {
  holomq::LogLevel previous_level{holomq::log_level()};
  std::optional<std::string> previous_env;
  template <typename Gate>
  explicit SetupTraceLogging(Gate& gate) {
    if (const char* level = std::getenv("HOLOMQ_LOG_LEVEL")) {
      previous_env = level;
    }
    unsetenv("HOLOMQ_LOG_LEVEL");
    holomq::set_log_handler(Gate::log, &gate);
    holomq::enable_transport_logging(holomq::LogLevel::Trace);
  }
  ~SetupTraceLogging() {
    holomq::disable_transport_logging();
    holomq::reset_log_handler();
    if (previous_env) {
      setenv("HOLOMQ_LOG_LEVEL", previous_env->c_str(), 1);
    }
    holomq::set_log_level(previous_level);
  }
};

// REQ: CHAN-174
TEST(Iox2SetupErrorTest, ReopensEventServiceRemovedAfterItsStaticFileWasOpened) {
  ServiceOpenRemovalGate gate;
  const SetupTraceLogging logging{gate};
  auto owner = std::move(iox2::NodeBuilder()).create<iox2::ServiceType::Ipc>();
  auto opener = std::move(iox2::NodeBuilder()).create<iox2::ServiceType::Ipc>();
  ASSERT_TRUE(owner.has_value());
  ASSERT_TRUE(opener.has_value());
  const auto text = "holomq_event_removal_" + std::to_string(getpid());
  auto name = iox2::ServiceName::create(text.c_str());
  ASSERT_TRUE(name.has_value());
  auto initial = owner.value().service_builder(name.value()).event().open_or_create();
  ASSERT_TRUE(initial.has_value());
  std::optional<iox2::PortFactoryEvent<iox2::ServiceType::Ipc>> factory{std::move(initial).value()};
  {
    const std::lock_guard lock{gate.mutex};
    gate.service_hash = factory->service_hash().c_str();
    gate.armed = true;
  }
  unsigned attempts = 0U;
  std::optional<iox2::EventOpenOrCreateError> first_error;
  auto task = std::async(std::launch::async, [&] {
    return holomq::detail::transport::open_event_service_with_retry(
        [&](std::uint32_t) {
          ++attempts;
          auto result = opener.value().service_builder(name.value()).event().open_or_create();
          if (!result.has_value() && !first_error) {
            first_error = result.error();
          }
          return result;
        },
        [] {});
  });
  bool opened = false;
  {
    std::unique_lock lock{gate.mutex};
    opened = gate.ready.wait_for(lock, std::chrono::seconds(5), [&] { return gate.opened; });
  }
  factory.reset();
  {
    const std::lock_guard lock{gate.mutex};
    gate.released = true;
  }
  gate.ready.notify_all();
  auto result = task.get();
  ASSERT_TRUE(opened) << "backend open trace hook did not fire; recheck the iceoryx2 FileBuilder "
                         "trace text and open sequence";
  ASSERT_TRUE(gate.released_before_timeout) << "backend open barrier expired before retirement";
  RecordProperty("holomq_setup_attempts", static_cast<int>(attempts));
  RecordProperty("backend_error_seen", first_error.has_value() ? 1 : 0);
  // The backend may recover internally, as 0.10 does, without returning a transient error.
  // When it exposes the pending-creation error, HoloMQ must still reopen in one bounded retry.
  if (first_error) {
    EXPECT_EQ(*first_error, iox2::EventOpenOrCreateError::OpenHangsInCreation);
    EXPECT_EQ(attempts, 2U);
  } else {
    EXPECT_EQ(attempts, 1U);
  }
  ASSERT_TRUE(result.has_value());
  auto listener = result.value().listener_builder().create();
  EXPECT_TRUE(listener.has_value());
}

// REQ: CHAN-180
TEST(Iox2SetupErrorTest, ReopensPublishSubscribeServiceRemovedAfterItsStaticFileWasOpened) {
  ServiceOpenRemovalGate gate;
  const SetupTraceLogging logging{gate};
  auto owner = std::move(iox2::NodeBuilder()).create<iox2::ServiceType::Ipc>();
  auto opener = std::move(iox2::NodeBuilder()).create<iox2::ServiceType::Ipc>();
  ASSERT_TRUE(owner.has_value());
  ASSERT_TRUE(opener.has_value());
  const auto text = "holomq_pubsub_static_removal_" + std::to_string(getpid());
  auto name = iox2::ServiceName::create(text.c_str());
  ASSERT_TRUE(name.has_value());
  auto initial = owner.value()
                     .service_builder(name.value())
                     .publish_subscribe<std::uint64_t>()
                     .open_or_create();
  ASSERT_TRUE(initial.has_value());
  std::optional<iox2::PortFactoryPublishSubscribe<iox2::ServiceType::Ipc, std::uint64_t, void>>
      factory{std::move(initial).value()};
  gate.armed = true;
  unsigned attempts = 0U;
  std::optional<iox2::PublishSubscribeOpenError> first_error;
  auto task = std::async(std::launch::async, [&] {
    return holomq::detail::transport::setup_pub_sub_service_with_retry(
        [&](std::uint32_t) {
          ++attempts;
          auto result = opener.value()
                            .service_builder(name.value())
                            .publish_subscribe<std::uint64_t>()
                            .open();
          if (!result.has_value() && !first_error) {
            first_error = result.error();
          }
          return result;
        },
        [] {});
  });
  bool opened = false;
  {
    std::unique_lock lock{gate.mutex};
    opened = gate.ready.wait_for(lock, std::chrono::seconds(5), [&] { return gate.opened; });
  }
  factory.reset();
  {
    const std::lock_guard lock{gate.mutex};
    gate.released = true;
  }
  gate.ready.notify_all();
  auto result = task.get();
  ASSERT_TRUE(opened) << "backend open trace hook did not fire; recheck the iceoryx2 FileBuilder "
                         "trace text and open sequence";
  ASSERT_TRUE(first_error);
  EXPECT_EQ(*first_error, iox2::PublishSubscribeOpenError::HangsInCreation);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error(), iox2::PublishSubscribeOpenError::DoesNotExist);
  EXPECT_EQ(attempts, 2U);
  auto recreated = holomq::detail::transport::open_or_create_pub_sub_service<std::uint64_t>(
      opener.value(), name.value(), text, "publisher", holomq::PubSubServiceOptions{});
  ASSERT_TRUE(recreated.has_value());
  EXPECT_TRUE(recreated.value().publisher_builder().create().has_value());
}

// REQ: CHAN-180
TEST(Iox2SetupErrorTest, RecreatesPublisherWhenItsOpenedStaticStorageIsRemoved) {
  ServiceOpenRemovalGate gate;
  const SetupTraceLogging logging{gate};
  auto owner = std::move(iox2::NodeBuilder()).create<iox2::ServiceType::Ipc>();
  auto runtime = holomq::detail::transport::create_runtime();
  ASSERT_TRUE(owner.has_value());
  ASSERT_TRUE(runtime);
  const auto text = "holomq_pubsub_static_removal_" + std::to_string(getpid());
  auto name = iox2::ServiceName::create(text.c_str());
  ASSERT_TRUE(name.has_value());
  auto initial = owner.value()
                     .service_builder(name.value())
                     .publish_subscribe<std::uint64_t>()
                     .open_or_create();
  ASSERT_TRUE(initial.has_value());
  auto factory = std::make_optional(std::move(initial).value());
  gate.service_hash = factory->service_hash().c_str();
  gate.armed = true;
  holomq::PublisherPubSubOptions publisher_options;
  publisher_options.enable_sample_release_callbacks = false;
  auto task = std::async(std::launch::async, [&] {
    return runtime->create_publisher<std::uint64_t>(text, nullptr, {}, {}, publisher_options);
  });
  bool opened = false;
  {
    std::unique_lock lock{gate.mutex};
    opened = gate.ready.wait_for(lock, std::chrono::seconds(5), [&] { return gate.opened; });
  }
  // Key setup: remove the last service owner after the publisher opens its static storage.
  // Removal changes permissions on the held inode, causing HangsInCreation until a fresh open.
  factory.reset();
  {
    const std::lock_guard lock{gate.mutex};
    gate.released = true;
  }
  gate.ready.notify_all();
  auto publisher = task.get();
  // Key assertion: the open barrier was reached and publisher creation recovers from the removal.
  ASSERT_TRUE(opened) << "backend static-storage open trace hook did not fire";
  ASSERT_TRUE(gate.released_before_timeout);
  ASSERT_TRUE(publisher) << publisher.error().message;
}

// Holds the last owner of a publish-subscribe service after it unlinks the dynamic segment and
// before it removes the static configuration, the window an asynchronous teardown leaves open.
struct PubSubRemovalGate {
  std::mutex mutex;
  std::condition_variable ready;
  bool armed{};
  bool paused{};
  bool released{};
  bool released_before_timeout{};
  std::thread::id removal_thread;
  std::vector<std::string> service_traces;

  static void log(holomq::LogLevel, const char*, int, const char*, const char* message,
                  void* data) noexcept {
    const std::string_view text{message};
    auto& gate = *static_cast<PubSubRemovalGate*>(data);
    std::unique_lock lock{gate.mutex};
    if (!gate.armed || gate.paused || std::this_thread::get_id() != gate.removal_thread) {
      return;
    }
    // Version 0.9 names the dynamic segment by service hash; 0.10 uses a unique ID.
    // Isolate this factory's teardown thread instead of inferring its segment name.
    if (!text.starts_with("[iox2][\"SharedMemory::remove()\"]") ||
        text.find(".dynamic") == text.npos) {
      // Keep the service's other traces to diagnose a changed backend trace text.
      if (gate.service_traces.size() < 32U) {
        gate.service_traces.emplace_back(text);
      }
      return;
    }
    gate.paused = true;
    gate.ready.notify_all();
    gate.released_before_timeout =
        gate.ready.wait_for(lock, std::chrono::seconds(5), [&] { return gate.released; });
  }
};

// REQ: CHAN-180
TEST(Iox2SetupErrorTest, ReopensPublishSubscribeServiceRemovedBetweenItsSegments) {
  PubSubRemovalGate gate;
  const SetupTraceLogging logging{gate};
  auto owner = std::move(iox2::NodeBuilder()).create<iox2::ServiceType::Ipc>();
  auto opener = std::move(iox2::NodeBuilder()).create<iox2::ServiceType::Ipc>();
  ASSERT_TRUE(owner.has_value());
  ASSERT_TRUE(opener.has_value());
  const auto text = "holomq_pubsub_removal_" + std::to_string(getpid());
  auto name = iox2::ServiceName::create(text.c_str());
  ASSERT_TRUE(name.has_value());
  auto initial = owner.value()
                     .service_builder(name.value())
                     .publish_subscribe<std::uint64_t>()
                     .open_or_create();
  ASSERT_TRUE(initial.has_value());
  auto factory = std::make_optional(std::move(initial).value());
  {
    const std::lock_guard lock{gate.mutex};
    gate.armed = true;
  }
  const auto release_owner = [&] {
    {
      const std::lock_guard lock{gate.mutex};
      gate.released = true;
    }
    gate.ready.notify_all();
  };

  // Key setup: the last owner stops with the dynamic segment unlinked and the static
  // configuration still present, as when the reclaimer frees a publisher during reattachment.
  auto removal = std::async(std::launch::async, [&] {
    {
      const std::lock_guard lock{gate.mutex};
      gate.removal_thread = std::this_thread::get_id();
    }
    factory.reset();
  });
  bool paused = false;
  {
    std::unique_lock lock{gate.mutex};
    paused = gate.ready.wait_for(lock, std::chrono::seconds(5), [&] { return gate.paused; });
  }
  if (!paused) {
    release_owner();
    removal.wait();
    std::string traces;
    for (const auto& trace : gate.service_traces) {
      traces += "\n  " + trace;
    }
    FAIL() << "backend removal trace did not fire; recheck the iceoryx2 SharedMemory::remove() "
              "trace text and service teardown order. Service traces:"
           << traces;
  }
  std::vector<iox2::PublishSubscribeOpenError> errors;
  std::uint32_t pauses = 0U;
  auto result = holomq::detail::transport::setup_pub_sub_service_with_retry(
      [&](std::uint32_t) {
        auto opened =
            opener.value().service_builder(name.value()).publish_subscribe<std::uint64_t>().open();
        if (!opened.has_value()) {
          errors.push_back(opened.error());
        }
        return opened;
      },
      [&] {
        ++pauses;
        // Let the last owner finish removing the static configuration before the next open.
        release_owner();
        removal.wait();
      });
  release_owner();
  removal.wait();
  ASSERT_TRUE(gate.released_before_timeout) << "backend removal barrier expired before reopening";

  // Key assertion: the half-removed service is reopened rather than reported stale, and the next
  // open finds no service, so the caller creates a fresh one.
  ASSERT_FALSE(result.has_value());
  ASSERT_EQ(errors.size(), 2U);
  // Version 0.9 reports missing dynamic storage as corrupted; 0.10 waits for initialization
  // and reports its creation timeout instead. Both describe the staged retirement window.
  RecordProperty("initial_retirement_error", static_cast<int>(errors[0]));
  EXPECT_TRUE(errors[0] == iox2::PublishSubscribeOpenError::ServiceInCorruptedState ||
              errors[0] == iox2::PublishSubscribeOpenError::HangsInCreation);
  EXPECT_EQ(errors[1], iox2::PublishSubscribeOpenError::DoesNotExist);
  EXPECT_EQ(pauses, 1U);
  auto recreated = opener.value()
                       .service_builder(name.value())
                       .publish_subscribe<std::uint64_t>()
                       .open_or_create();
  ASSERT_TRUE(recreated.has_value());
  EXPECT_TRUE(recreated.value().publisher_builder().create().has_value());
}

// REQ: CHAN-176
TEST(Iox2SetupErrorTest, KeepsDataSubscriberHiddenUntilItsWakeListenerCanBeCreated) {
  using holomq::detail::transport::create_runtime;
  ServiceOpenRemovalGate gate;
  const SetupTraceLogging logging{gate};
  auto producer = create_runtime();
  auto consumer = create_runtime();
  ASSERT_TRUE(producer);
  ASSERT_TRUE(consumer);
  const auto text = "holomq_subscriber_setup_" + std::to_string(getpid());
  holomq::PublisherPubSubOptions publisher_options;
  publisher_options.enable_sample_release_callbacks = false;
  auto publisher =
      producer->create_publisher<std::uint64_t>(text, nullptr, {}, {}, publisher_options);
  ASSERT_TRUE(publisher) << publisher.error().message;
  auto observer = std::move(iox2::NodeBuilder()).create<iox2::ServiceType::Ipc>();
  ASSERT_TRUE(observer.has_value());
  auto name = iox2::ServiceName::create(text.c_str());
  ASSERT_TRUE(name.has_value());
  auto event = observer.value().service_builder(name.value()).event().open_or_create();
  ASSERT_TRUE(event.has_value());
  gate.service_hash = event.value().service_hash().c_str();
  gate.armed = true;
  auto task = std::async(std::launch::async,
                         [&] { return consumer->create_subscriber<std::uint64_t>(text); });
  bool opened = false;
  {
    std::unique_lock lock{gate.mutex};
    opened = gate.ready.wait_for(lock, std::chrono::seconds(5), [&] { return gate.opened; });
  }
  // A discover-then-close producer cannot retire its notifier while wake setup is blocked.
  EXPECT_EQ(publisher->number_of_subscribers(), 0U);
  {
    const std::lock_guard lock{gate.mutex};
    gate.released = true;
  }
  gate.ready.notify_all();
  auto subscriber = task.get();
  ASSERT_TRUE(opened) << "backend open trace hook did not fire; recheck the iceoryx2 FileBuilder "
                         "trace text and open sequence";
  ASSERT_TRUE(gate.released_before_timeout) << "wake setup barrier expired before subscriber check";
  ASSERT_TRUE(subscriber) << subscriber.error().message;
  EXPECT_TRUE(subscriber->is_event_wake_enabled());
  EXPECT_EQ(publisher->number_of_subscribers(), 1U);
  EXPECT_EQ(event.value().dynamic_config().number_of_listeners(), 1U);
}

// REQ: CHAN-176
TEST(Iox2SetupErrorTest, DropsProvisionalWakeListenerWhenDataSubscriberCapacityIsExhausted) {
  using holomq::detail::transport::create_runtime;
  auto runtime = create_runtime();
  ASSERT_TRUE(runtime);
  auto observer = std::move(iox2::NodeBuilder()).create<iox2::ServiceType::Ipc>();
  ASSERT_TRUE(observer.has_value());
  const auto text = "holomq_subscriber_rollback_" + std::to_string(getpid());
  auto name = iox2::ServiceName::create(text.c_str());
  ASSERT_TRUE(name.has_value());
  auto event = std::move(observer.value().service_builder(name.value()).event())
                   .max_listeners(2U)
                   .open_or_create();
  ASSERT_TRUE(event.has_value());
  holomq::PubSubServiceOptions options;
  options.max_subscribers = 1U;
  holomq::PublisherPubSubOptions publisher_options;
  publisher_options.enable_sample_release_callbacks = false;
  auto publisher =
      runtime->create_publisher<std::uint64_t>(text, nullptr, {}, options, publisher_options);
  ASSERT_TRUE(publisher) << publisher.error().message;
  auto first = runtime->create_subscriber<std::uint64_t>(text, options);
  ASSERT_TRUE(first) << first.error().message;
  EXPECT_EQ(event.value().dynamic_config().number_of_listeners(), 1U);
  auto rejected = runtime->create_subscriber<std::uint64_t>(text, options);
  ASSERT_FALSE(rejected);
  EXPECT_EQ(rejected.error().code, holomq::ErrorCode::kResourceExhausted);
  EXPECT_EQ(event.value().dynamic_config().number_of_listeners(), 1U);
  EXPECT_EQ(publisher->number_of_subscribers(), 1U);
}

// REQ: CHAN-176
TEST(Iox2SetupErrorTest, EqualWakeAndDataLimitsPreserveTheResourceExhaustedCode) {
  auto runtime = holomq::detail::transport::create_runtime();
  ASSERT_TRUE(runtime);
  const auto text = "holomq_subscriber_capacity_" + std::to_string(getpid());
  holomq::PubSubServiceOptions options;
  options.max_subscribers = 1U;
  holomq::PublisherPubSubOptions publisher_options;
  publisher_options.enable_sample_release_callbacks = false;
  auto publisher =
      runtime->create_publisher<std::uint64_t>(text, nullptr, {}, options, publisher_options);
  ASSERT_TRUE(publisher) << publisher.error().message;
  auto first = runtime->create_subscriber<std::uint64_t>(text, options);
  ASSERT_TRUE(first) << first.error().message;
  auto rejected = runtime->create_subscriber<std::uint64_t>(text, options);
  ASSERT_FALSE(rejected);
  EXPECT_EQ(rejected.error().code, holomq::ErrorCode::kResourceExhausted);
  EXPECT_EQ(publisher->number_of_subscribers(), 1U);
}
#endif

TEST(Iox2SetupErrorTest, MapsEndpointCreationErrors) {
  using holomq::ErrorCode;
  using namespace holomq::detail::transport;

  expect_mappings<iox2::PublisherCreateError>(
      {{iox2::PublisherCreateError::ExceedsMaxSupportedPublishers, ErrorCode::kResourceExhausted},
       {iox2::PublisherCreateError::UnableToCreateDataSegment, ErrorCode::kResourceExhausted},
       {iox2::PublisherCreateError::FailedToDeployThreadsafetyPolicy, ErrorCode::kFailure},
       {iox2::PublisherCreateError::UnableToCreatePortTag, ErrorCode::kFailure}},
      map_publisher_create_error);
  expect_mappings<iox2::SubscriberCreateError>(
      {{iox2::SubscriberCreateError::ExceedsMaxSupportedSubscribers, ErrorCode::kResourceExhausted},
       {iox2::SubscriberCreateError::BufferSizeExceedsMaxSupportedBufferSizeOfService,
        ErrorCode::kIncompatible},
       {iox2::SubscriberCreateError::FailedToDeployThreadsafetyPolicy, ErrorCode::kFailure},
       {iox2::SubscriberCreateError::UnableToCreatePortTag, ErrorCode::kFailure}},
      map_subscriber_create_error);
  expect_mappings<iox2::NotifierCreateError>(
      {{iox2::NotifierCreateError::ExceedsMaxSupportedNotifiers, ErrorCode::kResourceExhausted},
       {iox2::NotifierCreateError::FailedToDeployThreadsafetyPolicy, ErrorCode::kFailure},
       {iox2::NotifierCreateError::UnableToCreatePortTag, ErrorCode::kFailure}},
      map_notifier_create_error);
  expect_mappings<iox2::ListenerCreateError>(
      {{iox2::ListenerCreateError::ExceedsMaxSupportedListeners, ErrorCode::kResourceExhausted},
       {iox2::ListenerCreateError::ResourceCreationFailed, ErrorCode::kResourceExhausted},
       {iox2::ListenerCreateError::FailedToDeployThreadsafetyPolicy, ErrorCode::kFailure},
       {iox2::ListenerCreateError::UnableToCreatePortTag, ErrorCode::kFailure}},
      map_listener_create_error);
}

TEST(Iox2SetupErrorTest, MapsWaitSetErrors) {
  using holomq::ErrorCode;
  using holomq::detail::transport::map_wait_set_attachment_error;
  using holomq::detail::transport::map_wait_set_create_error;
  using holomq::detail::transport::map_wait_set_run_error_code;

  expect_mappings<iox2::WaitSetCreateError>(
      {{iox2::WaitSetCreateError::InsufficientResources, ErrorCode::kResourceExhausted},
       {iox2::WaitSetCreateError::InternalError, ErrorCode::kFailure}},
      map_wait_set_create_error);
  expect_mappings<iox2::WaitSetAttachmentError>(
      {{iox2::WaitSetAttachmentError::InsufficientCapacity, ErrorCode::kResourceExhausted},
       {iox2::WaitSetAttachmentError::AlreadyAttached, ErrorCode::kInvalidArgument},
       {iox2::WaitSetAttachmentError::InternalError, ErrorCode::kFailure},
       {iox2::WaitSetAttachmentError::InsufficientResources, ErrorCode::kResourceExhausted}},
      map_wait_set_attachment_error);

  EXPECT_EQ(map_wait_set_run_error_code(iox2::WaitSetRunError::InsufficientPermissions),
            ErrorCode::kPermissionDenied);
  EXPECT_EQ(map_wait_set_run_error_code(iox2::WaitSetRunError::InternalError), ErrorCode::kFailure);
  EXPECT_EQ(map_wait_set_run_error_code(iox2::WaitSetRunError::NoAttachments),
            ErrorCode::kInvalidArgument);
  EXPECT_EQ(map_wait_set_run_error_code(iox2::WaitSetRunError::TerminationRequest),
            ErrorCode::kClosed);
  EXPECT_EQ(map_wait_set_run_error_code(iox2::WaitSetRunError::Interrupt), ErrorCode::kInterrupted);
}

TEST(Iox2SetupErrorTest, PrependsSetupContext) {
  holomq::Error error{holomq::ErrorCode::kIncompatible, "incompatible service"};
  error = holomq::detail::transport::prepend_error_context(std::move(error), "publisher 'video'");

  EXPECT_EQ(error.code, holomq::ErrorCode::kIncompatible);
  EXPECT_EQ(error.message, "publisher 'video': incompatible service");
}

}  // namespace
