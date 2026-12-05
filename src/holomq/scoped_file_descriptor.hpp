/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cerrno>
#include <utility>

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

namespace holomq {

/// Own a POSIX or Windows CRT file descriptor until \ref release or destruction.
///
/// Windows kernel handles and Winsock sockets require their own ownership guards.
/// An empty guard holds \c fd == -1; \c explicit operator bool() is \c false. Windows closes
/// the descriptor with \c _close. POSIX closes with \c ::close when \c fd >= 0.
/// The POSIX path retains its existing retry-on-\c EINTR behavior.
class ScopedFileDescriptor {
 public:
  ScopedFileDescriptor() noexcept = default;

  explicit ScopedFileDescriptor(int fd) noexcept : fd_(fd) {}

  ScopedFileDescriptor(const ScopedFileDescriptor&) = delete;
  ScopedFileDescriptor& operator=(const ScopedFileDescriptor&) = delete;

  ScopedFileDescriptor(ScopedFileDescriptor&& o) noexcept : fd_(o.fd_) { o.fd_ = -1; }

  ScopedFileDescriptor& operator=(ScopedFileDescriptor&& o) noexcept {
    if (this != &o) {
      reset();
      fd_ = o.fd_;
      o.fd_ = -1;
    }
    return *this;
  }

  ~ScopedFileDescriptor() { reset(); }

  [[nodiscard]] explicit operator bool() const noexcept { return fd_ >= 0; }

  [[nodiscard]] int get() const noexcept { return fd_; }

  /// Transfers ownership to the caller; this guard no longer closes the fd.
  [[nodiscard]] int release() noexcept {
    const int out = fd_;
    fd_ = -1;
    return out;
  }

  /// Exchanges owned fds with \p other.
  void swap(ScopedFileDescriptor& other) noexcept {
    const int tmp = fd_;
    fd_ = other.fd_;
    other.fd_ = tmp;
  }

  /// Closes the descriptor if owned; leaves this guard empty (\c fd == -1).
  ///
  /// Clear \c fd_ before closing so this guard cannot double-close. Windows attempts \c _close
  /// once. POSIX retries when \c errno is \c EINTR; any other error (including \c EBADF if
  /// the fd was already closed) ends the loop.
  void reset() noexcept {
    const int fd = fd_;
    fd_ = -1;
    if (fd < 0) {
      return;
    }
#ifdef _WIN32
    ::_close(fd);
#else
    // Retain the existing POSIX retry-on-EINTR behavior.
    while (::close(fd) != 0) {
      if (errno != EINTR) {
        break;
      }
    }
#endif
  }

 private:
  int fd_{-1};
};

}  // namespace holomq
