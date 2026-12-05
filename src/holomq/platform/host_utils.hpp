/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <limits>

// The Windows CRT requires sys/types.h before sys/stat.h.
#include <sys/types.h>

#include <sys/stat.h>

#ifdef _WIN32
#include <io.h>
#include <process.h>

#if !defined(NOMINMAX)
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace holomq::platform {

/// Return the current process ID used in host-segment identities.
[[nodiscard]] inline std::uint32_t process_id() noexcept {
#ifdef _WIN32
  return static_cast<std::uint32_t>(::_getpid());
#else
  return static_cast<std::uint32_t>(::getpid());
#endif
}

/// Return the system memory page size, or zero when it cannot be queried.
/// Windows mapping-offset alignment uses a separate allocation granularity.
[[nodiscard]] inline std::size_t page_size() noexcept {
#ifdef _WIN32
  ::SYSTEM_INFO info{};
  ::GetSystemInfo(&info);
  return static_cast<std::size_t>(info.dwPageSize);
#else
  const long size = ::sysconf(_SC_PAGESIZE);
  return size > 0 ? static_cast<std::size_t>(size) : 0U;
#endif
}

/// Resize the file owned by the CRT/POSIX descriptor \p fd to \p size bytes.
/// Return true on success; on failure return false and preserve an errno diagnostic.
/// Windows kernel handles and Winsock sockets are not file descriptors for this API.
/// On Windows, a nonnegative \p fd must remain a live CRT descriptor during this call;
/// violating that precondition can invoke the application's CRT invalid-parameter handler.
[[nodiscard]] inline bool truncate_file(int fd, std::uint64_t size) noexcept {
  if (fd < 0) {
    errno = EBADF;
    return false;
  }
#ifdef _WIN32
  if (size > static_cast<std::uint64_t>((std::numeric_limits<__int64>::max)())) {
    errno = EINVAL;
    return false;
  }
  return ::_chsize_s(fd, static_cast<__int64>(size)) == 0;
#else
  if (size > static_cast<std::uint64_t>((std::numeric_limits<off_t>::max)())) {
    errno = EINVAL;
    return false;
  }
  return ::ftruncate(fd, static_cast<off_t>(size)) == 0;
#endif
}

/// Report the positive byte size of the file owned by CRT/POSIX descriptor \p fd.
/// Leave \p out_size unchanged and return false on an operational error or for an empty file.
/// On Windows, a nonnegative \p fd must remain a live CRT descriptor during this call;
/// violating that precondition can invoke the application's CRT invalid-parameter handler.
[[nodiscard]] inline bool file_size(int fd, std::uint64_t* out_size) noexcept {
  if (out_size == nullptr) {
    errno = EINVAL;
    return false;
  }
  if (fd < 0) {
    errno = EBADF;
    return false;
  }
#ifdef _WIN32
  struct ::_stat64 st{};
  if (::_fstat64(fd, &st) != 0 || st.st_size <= 0) {
    return false;
  }
#else
  struct ::stat st{};
  if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
    return false;
  }
#endif
  *out_size = static_cast<std::uint64_t>(st.st_size);
  return true;
}

}  // namespace holomq::platform
