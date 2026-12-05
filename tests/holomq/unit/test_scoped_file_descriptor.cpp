/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "scoped_file_descriptor.hpp"

#include <gtest/gtest.h>

#include <utility>

#include <fcntl.h>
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

void close_fd(int fd) noexcept {
#if defined(_WIN32)
  static_cast<void>(::_close(fd));
#else
  static_cast<void>(::close(fd));
#endif
}

#if defined(_WIN32)
using DescriptorObservation = HANDLE;
#else
using DescriptorObservation = int;
#endif

// Capture while the descriptor is valid. Querying a closed CRT fd would invoke
// its invalid-parameter handler rather than observe the owned kernel resource.
[[nodiscard]] DescriptorObservation observe_open_fd(int fd) noexcept {
#if defined(_WIN32)
  return reinterpret_cast<HANDLE>(::_get_osfhandle(fd));
#else
  return fd;
#endif
}

[[nodiscard]] bool fd_is_open(DescriptorObservation observed) noexcept {
#if defined(_WIN32)
  DWORD flags = 0U;
  return observed != INVALID_HANDLE_VALUE && ::GetHandleInformation(observed, &flags) != 0;
#else
  return observed >= 0 && ::fcntl(observed, F_GETFD) != -1;
#endif
}

}  // namespace

// REQ: MQ-RESOURCE-001
TEST(ScopedFileDescriptorTest, DefaultIsEmpty) {
  const holomq::ScopedFileDescriptor guard;
  EXPECT_FALSE(guard);
  EXPECT_EQ(guard.get(), -1);
}

// REQ: MQ-RESOURCE-001
TEST(ScopedFileDescriptorTest, DestructorClosesOwnedFd) {
  int fds[2] = {-1, -1};
  ASSERT_EQ(make_pipe(fds), 0);
  const auto observed = observe_open_fd(fds[0]);
  EXPECT_TRUE(fd_is_open(observed));
  {
    const holomq::ScopedFileDescriptor guard(fds[0]);
    EXPECT_EQ(guard.get(), fds[0]);
  }
  EXPECT_FALSE(fd_is_open(observed));
  close_fd(fds[1]);
}

// REQ: MQ-RESOURCE-001
TEST(ScopedFileDescriptorTest, MoveTransfersOwnership) {
  int fds[2] = {-1, -1};
  ASSERT_EQ(make_pipe(fds), 0);
  const auto observed = observe_open_fd(fds[0]);
  holomq::ScopedFileDescriptor source(fds[0]);
  holomq::ScopedFileDescriptor destination = std::move(source);
  EXPECT_FALSE(source);
  EXPECT_TRUE(destination);
  EXPECT_EQ(destination.get(), fds[0]);
  EXPECT_TRUE(fd_is_open(observed));
  close_fd(fds[1]);
}

// REQ: MQ-RESOURCE-001
TEST(ScopedFileDescriptorTest, MoveAssignClosesPreviousFd) {
  int first_pipe[2] = {-1, -1};
  int second_pipe[2] = {-1, -1};
  ASSERT_EQ(make_pipe(first_pipe), 0);
  ASSERT_EQ(make_pipe(second_pipe), 0);

  holomq::ScopedFileDescriptor first_guard(first_pipe[0]);
  holomq::ScopedFileDescriptor second_guard(second_pipe[0]);
  const auto replaced = observe_open_fd(second_pipe[0]);

  second_guard = std::move(first_guard);
  EXPECT_FALSE(fd_is_open(replaced));
  EXPECT_EQ(second_guard.get(), first_pipe[0]);

  close_fd(first_pipe[1]);
  close_fd(second_pipe[1]);
}

// REQ: MQ-RESOURCE-001
TEST(ScopedFileDescriptorTest, ReleaseTransfersWithoutClosing) {
  int fds[2] = {-1, -1};
  ASSERT_EQ(make_pipe(fds), 0);
  const auto observed = observe_open_fd(fds[0]);

  holomq::ScopedFileDescriptor guard(fds[0]);
  const int released = guard.release();
  EXPECT_FALSE(guard);
  EXPECT_EQ(released, fds[0]);
  EXPECT_TRUE(fd_is_open(observed));

  close_fd(released);
  close_fd(fds[1]);
}

// REQ: MQ-RESOURCE-001
TEST(ScopedFileDescriptorTest, ResetClosesAndClears) {
  int fds[2] = {-1, -1};
  ASSERT_EQ(make_pipe(fds), 0);
  const auto observed = observe_open_fd(fds[0]);

  holomq::ScopedFileDescriptor guard(fds[0]);
  guard.reset();
  EXPECT_FALSE(guard);
  EXPECT_FALSE(fd_is_open(observed));

  close_fd(fds[1]);
}

// REQ: MQ-RESOURCE-001
TEST(ScopedFileDescriptorTest, SwapExchangesOwnership) {
  int first_pipe[2] = {-1, -1};
  int second_pipe[2] = {-1, -1};
  ASSERT_EQ(make_pipe(first_pipe), 0);
  ASSERT_EQ(make_pipe(second_pipe), 0);

  holomq::ScopedFileDescriptor first_guard(first_pipe[0]);
  holomq::ScopedFileDescriptor second_guard(second_pipe[0]);
  const int first_fd = first_guard.get();
  const int second_fd = second_guard.get();

  first_guard.swap(second_guard);
  EXPECT_EQ(first_guard.get(), second_fd);
  EXPECT_EQ(second_guard.get(), first_fd);

  close_fd(first_pipe[1]);
  close_fd(second_pipe[1]);
}

// REQ: MQ-RESOURCE-001
TEST(ScopedFileDescriptorTest, NegativeFdIsNoOp) {
  const holomq::ScopedFileDescriptor guard(-1);
  EXPECT_FALSE(guard);
  EXPECT_EQ(guard.get(), -1);
}
