/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <holomq/context.hpp>
#include <holomq/context_builder.hpp>
#include <holomq/host_buffer_import.hpp>

#include <gtest/gtest.h>

#if !defined(_WIN32)
#include "fd_pass/client.hpp"
#include "fd_pass/sockaddr.hpp"
#endif

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <string>
#include <thread>
#include <utility>

#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace external_api {

struct Payload {};

// Models an application namespace that defines the same helper name. HoloMQ templates must qualify
// their helper calls so argument-dependent lookup cannot make them ambiguous for external payloads.
template <typename T, typename E>
holomq::unexpected<E> forward_error(const holomq::expected<T, E>& expected_value);

}  // namespace external_api

namespace {

struct EmptyPayload {};

#if !defined(_WIN32)
[[nodiscard]] std::string make_fd_pass_socket_path() {
  return "/tmp/holomq_context_lifecycle_" + std::to_string(static_cast<long>(::getpid())) + ".sock";
}

void cleanup_fd_pass_socket_path(const std::string& socket_path) {
  if (holomq::fd_pass::endpoint_uses_filesystem_path()) {
    static_cast<void>(::unlink(socket_path.c_str()));
  }
}
#endif

}  // namespace

#if !defined(_WIN32)
TEST(ContextTest, DestroyingContextStopsFdPassServer) {
  const std::string socket_path = make_fd_pass_socket_path();
  struct SocketPathCleanup {
    const std::string& path;
    ~SocketPathCleanup() { cleanup_fd_pass_socket_path(path); }
  } cleanup{socket_path};

  ASSERT_LE(socket_path.size(), holomq::fd_pass::endpoint_max_length());

  {
    auto context_or =
        holomq::ContextBuilder().with_vmm_fd_export(true).with_fd_pass_socket(socket_path).create();
    ASSERT_TRUE(context_or.has_value());
  }

  EXPECT_FALSE(holomq::fd_pass::Client::create(socket_path).has_value());
}

TEST(ContextTest, DefaultFdPassSocketPathsAreUniqueForOverlappingContexts) {
  auto first = holomq::ContextBuilder().with_vmm_fd_export(true).create();
  ASSERT_TRUE(first.has_value());
  auto second = holomq::ContextBuilder().with_vmm_fd_export(true).create();
  ASSERT_TRUE(second.has_value());

  EXPECT_FALSE(first->fd_pass_socket_path().empty());
  EXPECT_FALSE(second->fd_pass_socket_path().empty());
  EXPECT_NE(first->fd_pass_socket_path(), second->fd_pass_socket_path());
}

TEST(ContextTest, DefaultFdPassSocketUsesPrivateLifecycleBoundEndpoint) {
  std::filesystem::path socket_path;
  std::filesystem::path private_directory;
  {
    auto context = holomq::ContextBuilder().with_vmm_fd_export(true).create();
    ASSERT_TRUE(context.has_value());

    socket_path = context->fd_pass_socket_path();
    ASSERT_FALSE(socket_path.empty());
    if (!holomq::fd_pass::endpoint_uses_filesystem_path()) {
      EXPECT_FALSE(socket_path.is_absolute());
      return;
    }

    private_directory = socket_path.parent_path();
    ASSERT_TRUE(std::filesystem::exists(private_directory));
    const auto permissions = std::filesystem::status(private_directory).permissions();
    EXPECT_EQ(
        permissions & (std::filesystem::perms::group_all | std::filesystem::perms::others_all),
        std::filesystem::perms::none);
  }

  EXPECT_FALSE(std::filesystem::exists(socket_path));
  EXPECT_FALSE(std::filesystem::exists(private_directory));
}
#endif

// REQ: MQ-CTX-001
TEST(ContextTest, VmmDisabledContextsDeliverInlinePayloadsAcrossLifetimes) {
  struct Payload {
    std::uint64_t sequence{};
  };
  static std::atomic<std::uint64_t> ordinal{};
  for (std::uint64_t sequence = 1U; sequence <= 3U; ++sequence) {
    auto context = holomq::ContextBuilder().with_vmm_fd_export(false).create();
    ASSERT_TRUE(context.has_value());
    EXPECT_FALSE(context->vmm_fd_export_enabled());
#if defined(_WIN32)
    EXPECT_TRUE(context->fd_pass_socket_path().empty());
#endif
    const auto topic = "holomq_context_inline_" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
                       "_" + std::to_string(ordinal.fetch_add(1U));
    auto publisher = context->publisher_builder(topic).payload_type<Payload>().create();
    ASSERT_TRUE(publisher.has_value());
    auto subscriber = context->subscriber_builder(topic).payload_type<Payload>().create();
    ASSERT_TRUE(subscriber.has_value());
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!publisher->has_subscribers() && std::chrono::steady_clock::now() < deadline) {
      ASSERT_TRUE(publisher->update_connections().has_value());
      std::this_thread::yield();
    }
    ASSERT_TRUE(publisher->has_subscribers());
    auto message = publisher->loan();
    ASSERT_TRUE(message.has_value());
    message->payload().sequence = sequence;
    ASSERT_TRUE(publisher->send(std::move(*message)).has_value());
    auto sample = subscriber->try_take();
    ASSERT_TRUE(sample.has_value());
    EXPECT_EQ(sample->payload().sequence, sequence);
  }
}

// REQ: MQ-CTX-002
TEST(ContextTest, DisabledVmmExportRejectsExplicitFdEndpoint) {
  auto context = holomq::ContextBuilder()
                     .with_vmm_fd_export(false)
                     .with_fd_pass_socket("explicit-fd-endpoint")
                     .create();
  ASSERT_FALSE(context.has_value());
  EXPECT_EQ(context.error().code, holomq::ErrorCode::kInvalidArgument);
}

#if defined(_WIN32)
// REQ: MQ-CTX-003
TEST(ContextTest, WindowsVmmExportReportsUnsupportedBeforeTransportSetup) {
  for (const auto explicit_enable : {false, true}) {
    holomq::ContextBuilder builder;
    if (explicit_enable) {
      builder.with_vmm_fd_export(true).with_fd_pass_socket("explicit-fd-endpoint");
    }
    auto context = builder.create();
    ASSERT_FALSE(context.has_value());
    EXPECT_EQ(context.error().code, holomq::ErrorCode::kNotSupported);
    EXPECT_NE(context.error().message.find("with_vmm_fd_export(false)"), std::string::npos);
  }
}

// REQ: MQ-CTX-004
TEST(ContextTest, WindowsVmmPoolRequestsReportUnsupportedWithoutCudaInitialization) {
  auto context = holomq::ContextBuilder().with_vmm_fd_export(false).create();
  ASSERT_TRUE(context.has_value());
  const auto device = context->create_device_buffer_pool(256U, 1U);
  ASSERT_FALSE(device.has_value());
  EXPECT_EQ(device.error().code, holomq::ErrorCode::kNotSupported);
  const auto pageable = context->create_host_buffer_pool(256U, 1U);
  ASSERT_FALSE(pageable.has_value());
  EXPECT_EQ(pageable.error().code, holomq::ErrorCode::kNotSupported);
  const auto pinned = context->create_host_pinned_buffer_pool(256U, 1U, 0U);
  ASSERT_FALSE(pinned.has_value());
  EXPECT_EQ(pinned.error().code, holomq::ErrorCode::kNotSupported);
  const auto invalid = context->create_device_buffer_pool(0U, 1U);
  ASSERT_FALSE(invalid.has_value());
  EXPECT_EQ(invalid.error().code, holomq::ErrorCode::kInvalidArgument);
}

// REQ: MQ-CTX-005
TEST(ContextTest, WindowsVmmImportsAndRebindsReportUnsupportedBeforeMapping) {
  auto context = holomq::ContextBuilder().with_vmm_fd_export(false).create();
  ASSERT_TRUE(context.has_value());
  holomq::detail::device::BufferHandleData device{};
  device.pool_cookie = 1U;
  device.owner_pid = 1U;
  device.shm_ref_count_id = 1U;
  device.slot_stride_bytes = 512U;
  device.buffer_bytes = 256U;
  device.pool_total_bytes = 512U;
  device.cuda_device_ordinal = 0;
  device.fd_pass_socket_path[0] = '/';
  const auto device_handle = holomq::detail::make_device_buffer_handle(device, 0U);
  ASSERT_TRUE(device_handle);

  holomq::detail::host::BufferHandleData host{};
  host.owner_pid = 1U;
  host.shm_pool_id = 1U;
  host.shm_ref_count_id = 1U;
  host.slot_stride_bytes = 256U;
  host.buffer_bytes = 256U;
  host.pool_total_bytes = 256U;
  host.gen_pool_cookie = 1U;
  host.gen_slot_stride_bytes = 512U;
  host.gen_pool_total_bytes = 512U;
  host.fd_pass_socket_path[0] = '/';
  for (const auto pinned : {false, true}) {
    host.payload_pinned = pinned ? 1U : 0U;
    const auto host_handle = holomq::detail::make_host_buffer_handle(host, 0U);
    ASSERT_TRUE(host_handle);
    for (const auto& handle : {device_handle, host_handle}) {
      const auto imported = context->import_buffer_unsynchronized(handle);
      ASSERT_FALSE(imported.has_value());
      EXPECT_EQ(imported.error().code, holomq::ErrorCode::kNotSupported);
      const auto synchronized = context->import_buffer(handle, nullptr);
      ASSERT_FALSE(synchronized.has_value());
      EXPECT_EQ(synchronized.error().code, holomq::ErrorCode::kNotSupported);
      holomq::ConstBuffer reusable;
      const auto rebound = context->rebind_buffer_unsynchronized(handle, reusable);
      ASSERT_FALSE(rebound.has_value());
      EXPECT_EQ(rebound.error().code, holomq::ErrorCode::kNotSupported);
    }
    holomq::HostBufferImport reusable;
    const auto imported = context->import_host_buffer_unsynchronized(host_handle, reusable);
    ASSERT_FALSE(imported.has_value());
    EXPECT_EQ(imported.error().code, holomq::ErrorCode::kNotSupported);
    const auto rebound = context->rebind_host_buffer_unsynchronized(host_handle, reusable);
    ASSERT_FALSE(rebound.has_value());
    EXPECT_EQ(rebound.error().code, holomq::ErrorCode::kNotSupported);
    const auto slotted = context->import_host_buffer_unsynchronized(
        host_handle, std::span<holomq::HostBufferImport>(&reusable, 1U));
    ASSERT_FALSE(slotted.has_value());
    EXPECT_EQ(slotted.error().code, holomq::ErrorCode::kNotSupported);
  }
  const auto invalid = context->import_buffer_unsynchronized(holomq::BufferHandle{});
  ASSERT_FALSE(invalid.has_value());
  EXPECT_EQ(invalid.error().code, holomq::ErrorCode::kInvalidArgument);

  auto malformed = device_handle;
  // Model a wire payload that bypasses the checked handle factory.
  auto& wire = const_cast<holomq::detail::device::BufferHandleData&>(
      holomq::detail::BufferHandleWireAccess::device_wire(malformed));
  wire.pool_cookie = 0U;
  const auto rejected = context->import_buffer_unsynchronized(malformed);
  ASSERT_FALSE(rejected.has_value());
  EXPECT_EQ(rejected.error().code, holomq::ErrorCode::kNotFound);
}
#endif

TEST(ContextTest, SubscriberSupportsPayloadNamespaceWithForwardErrorHelper) {
  auto context_or = holomq::ContextBuilder().with_vmm_fd_export(false).create();
  ASSERT_TRUE(context_or.has_value());
  auto& context = context_or.value();

  auto subscriber_or = context.subscriber_builder("external_payload_adl_test")
                           .payload_type<external_api::Payload>()
                           .create();
  ASSERT_TRUE(subscriber_or.has_value());

  const auto sample_or = subscriber_or->try_take();
  ASSERT_FALSE(sample_or.has_value());
  EXPECT_EQ(sample_or.error().code, holomq::ErrorCode::kNotReady);
}

TEST(ContextTest, EndpointBuildersPreserveInvalidServiceNameError) {
  auto context_or = holomq::ContextBuilder().with_vmm_fd_export(false).create();
  ASSERT_TRUE(context_or.has_value());
  auto& context = context_or.value();

  auto publisher_or = context.publisher_builder("").payload_type<EmptyPayload>().create();
  ASSERT_FALSE(publisher_or.has_value());
  EXPECT_EQ(publisher_or.error().code, holomq::ErrorCode::kInvalidArgument);
  EXPECT_NE(publisher_or.error().message.find("service name"), std::string::npos);

  auto subscriber_or = context.subscriber_builder("").payload_type<EmptyPayload>().create();
  ASSERT_FALSE(subscriber_or.has_value());
  EXPECT_EQ(subscriber_or.error().code, holomq::ErrorCode::kInvalidArgument);
  EXPECT_NE(subscriber_or.error().message.find("service name"), std::string::npos);
}

TEST(ContextTest, MovedFromContextQueriesDoNotCrash) {
  auto context_or = holomq::ContextBuilder().with_vmm_fd_export(false).create();
  ASSERT_TRUE(context_or.has_value());

  holomq::Context active = std::move(context_or).value();
  ASSERT_TRUE(context_or.has_value());

  holomq::Context& moved_from = context_or.value();
  EXPECT_FALSE(moved_from.vmm_fd_export_enabled());
  EXPECT_TRUE(moved_from.fd_pass_socket_path().empty());
  EXPECT_FALSE(moved_from.import_buffer_unsynchronized(holomq::BufferHandle{}).has_value());
  EXPECT_FALSE(moved_from.create_waitset().has_value());
  EXPECT_FALSE(moved_from.create_device_buffer_pool(256U, 1U).has_value());

  const auto publisher_or =
      moved_from.publisher_builder("moved_from_test").payload_type<EmptyPayload>().create();
  EXPECT_FALSE(publisher_or.has_value());

  const auto subscriber_or =
      moved_from.subscriber_builder("moved_from_test").payload_type<EmptyPayload>().create();
  EXPECT_FALSE(subscriber_or.has_value());

  // Keep the moved-to context alive so the test only exercises the moved-from shell.
  EXPECT_FALSE(active.vmm_fd_export_enabled());
}
