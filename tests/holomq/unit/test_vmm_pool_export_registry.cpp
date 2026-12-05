/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "vmm_pool_export_registry.hpp"

#include <gtest/gtest.h>

#include <fcntl.h>
#include <chrono>
#include <future>
#include <thread>
#if defined(_WIN32)
#include <io.h>
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace {

[[nodiscard]] int make_pipe(int (&fds)[2]) noexcept {
#if defined(_WIN32)
  return ::_pipe(fds, 256, _O_BINARY | _O_NOINHERIT);
#else
  return ::pipe(fds);
#endif
}

[[nodiscard]] int duplicate_fd(int fd) noexcept {
#if defined(_WIN32)
  return ::_dup(fd);
#else
  return ::dup(fd);
#endif
}

void close_fd(int fd) noexcept {
#if defined(_WIN32)
  static_cast<void>(::_close(fd));
#else
  static_cast<void>(::close(fd));
#endif
}

[[nodiscard]] int write_marker(int fd) noexcept {
#if defined(_WIN32)
  return ::_write(fd, "x", 1);
#else
  return static_cast<int>(::write(fd, "x", 1));
#endif
}

[[nodiscard]] int read_marker(int fd, char* byte) noexcept {
#if defined(_WIN32)
  return ::_read(fd, byte, 1);
#else
  return static_cast<int>(::read(fd, byte, 1));
#endif
}

}  // namespace

// REQ: MQ-RESOURCE-002
TEST(VmmPoolExportRegistryTest, DupAfterRegisterReturnsDistinctFd) {
  int fds[2] = {-1, -1};
  ASSERT_EQ(make_pipe(fds), 0);

  holomq::VmmPoolExportRegistry registry;
  constexpr std::uint64_t kCookie = 42U;
  registry.register_vmm_fd_export(kCookie, [read_fd = fds[0]]() {
    const int dup_fd = duplicate_fd(read_fd);
    return holomq::ScopedFileDescriptor(dup_fd >= 0 ? dup_fd : -1);
  });

  holomq::ScopedFileDescriptor exported = registry.dup_exported_fd(kCookie);
  ASSERT_TRUE(exported);
  EXPECT_NE(exported.get(), fds[0]);
#if defined(_WIN32)
  DWORD flags = 0U;
  const auto handle = reinterpret_cast<HANDLE>(::_get_osfhandle(exported.get()));
  ASSERT_NE(handle, INVALID_HANDLE_VALUE);
  ASSERT_NE(::GetHandleInformation(handle, &flags), 0);
  EXPECT_NE(handle, reinterpret_cast<HANDLE>(::_get_osfhandle(fds[0])));
#else
  EXPECT_EQ(::fcntl(exported.get(), F_GETFD), 0);
#endif

  close_fd(fds[1]);
}

// REQ: MQ-RESOURCE-002
TEST(VmmPoolExportRegistryTest, MissReturnsEmpty) {
  holomq::VmmPoolExportRegistry registry;
  EXPECT_FALSE(registry.dup_exported_fd(99U));
}

// REQ: MQ-RESOURCE-002
TEST(VmmPoolExportRegistryTest, UnregisterRemovesEntry) {
  int fds[2] = {-1, -1};
  ASSERT_EQ(make_pipe(fds), 0);

  holomq::VmmPoolExportRegistry registry;
  constexpr std::uint64_t kCookie = 7U;
  registry.register_vmm_fd_export(kCookie, [read_fd = fds[0]]() {
    const int dup_fd = duplicate_fd(read_fd);
    return holomq::ScopedFileDescriptor(dup_fd >= 0 ? dup_fd : -1);
  });
  registry.unregister_vmm_fd_export(kCookie);

  EXPECT_FALSE(registry.dup_exported_fd(kCookie));

  close_fd(fds[1]);
}

// REQ: MQ-RESOURCE-002
TEST(VmmPoolExportRegistryTest, EmptyCallbackIsIgnored) {
  holomq::VmmPoolExportRegistry registry;
  registry.register_vmm_fd_export(1U, {});
  EXPECT_FALSE(registry.dup_exported_fd(1U));
}

// REQ: MQ-RESOURCE-002
TEST(VmmPoolExportRegistryTest, RegisterReplacesPriorCallback) {
  int first_pipe[2] = {-1, -1};
  int second_pipe[2] = {-1, -1};
  ASSERT_EQ(make_pipe(first_pipe), 0);
  ASSERT_EQ(make_pipe(second_pipe), 0);

  holomq::VmmPoolExportRegistry registry;
  constexpr std::uint64_t kCookie = 3U;
  registry.register_vmm_fd_export(kCookie, [read_fd = first_pipe[0]]() {
    const int dup_fd = duplicate_fd(read_fd);
    return holomq::ScopedFileDescriptor(dup_fd >= 0 ? dup_fd : -1);
  });
  registry.register_vmm_fd_export(kCookie, [read_fd = second_pipe[0]]() {
    const int dup_fd = duplicate_fd(read_fd);
    return holomq::ScopedFileDescriptor(dup_fd >= 0 ? dup_fd : -1);
  });

  holomq::ScopedFileDescriptor exported = registry.dup_exported_fd(kCookie);
  ASSERT_TRUE(exported);

  char byte = 0;
  ASSERT_EQ(write_marker(second_pipe[1]), 1);
  ASSERT_EQ(read_marker(exported.get(), &byte), 1);
  EXPECT_EQ(byte, 'x');

  close_fd(first_pipe[1]);
  close_fd(second_pipe[1]);
}

// REQ: MQ-RESOURCE-002
// Pool teardown unregisters the export before it closes the fd. If a dup is still invoking the
// callback, unregister must wait for it; otherwise the fd can be closed mid-dup and its number
// reused.
TEST(VmmPoolExportRegistryTest, UnregisterWaitsForInFlightDup) {
  holomq::VmmPoolExportRegistry registry;
  constexpr std::uint64_t kCookie = 9U;

  std::promise<void> callback_entered;
  auto callback_entered_future = callback_entered.get_future();
  std::promise<void> release_callback;
  const std::shared_future<void> release = release_callback.get_future().share();
  registry.register_vmm_fd_export(kCookie, [&callback_entered, release]() {
    callback_entered.set_value();
    release.wait();
    return holomq::ScopedFileDescriptor{};
  });

  std::thread dup_thread([&registry]() { static_cast<void>(registry.dup_exported_fd(kCookie)); });
  callback_entered_future.wait();

  std::promise<void> unregister_started;
  std::promise<void> unregistered;
  std::thread unregister_thread([&]() {
    unregister_started.set_value();
    registry.unregister_vmm_fd_export(kCookie);
    unregistered.set_value();
  });
  unregister_started.get_future().wait();
  const auto status = unregistered.get_future().wait_for(std::chrono::milliseconds(100));

  release_callback.set_value();
  dup_thread.join();
  unregister_thread.join();

  EXPECT_EQ(status, std::future_status::timeout)
      << "unregister completed while a dup was still invoking the export callback";
}
