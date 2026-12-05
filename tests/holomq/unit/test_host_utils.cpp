/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "platform/host_utils.hpp"
#include "scoped_file_descriptor.hpp"

#include <gtest/gtest.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <limits>

#ifndef _WIN32
#include <fcntl.h>
#endif

namespace {

class HostUtilsTest : public ::testing::Test {
 protected:
  void SetUp() override {
#ifdef _WIN32
    // The Windows CRT tmpfile() uses the drive root, which may require administrator rights.
    wchar_t directory[MAX_PATH]{};
    const ::DWORD directory_length = ::GetTempPathW(MAX_PATH, directory);
    ASSERT_GT(directory_length, 0U);
    ASSERT_LT(directory_length, static_cast<::DWORD>(MAX_PATH));
    wchar_t path[MAX_PATH]{};
    ASSERT_NE(::GetTempFileNameW(directory, L"hmu", 0, path), 0U);
    const int error = ::_wfopen_s(&file_, path, L"w+bD");
    if (error != 0) {
      ::DeleteFileW(path);
    }
    ASSERT_EQ(error, 0);
#else
    file_ = std::tmpfile();
#endif
    ASSERT_NE(file_, nullptr);
#ifdef _WIN32
    fd_ = ::_fileno(file_);
#else
    fd_ = ::fileno(file_);
#endif
    ASSERT_GE(fd_, 0);
  }

  void TearDown() override {
    if (file_ != nullptr) {
      std::fclose(file_);
    }
  }

  std::FILE* file_{nullptr};
  int fd_{-1};
};

// REQ: MQ-HOST-001
TEST_F(HostUtilsTest, ProcessIdAndPageSizeMatchTheHost) {
#ifdef _WIN32
  EXPECT_EQ(holomq::platform::process_id(), ::GetCurrentProcessId());
  ::SYSTEM_INFO info{};
  ::GetSystemInfo(&info);
  EXPECT_EQ(holomq::platform::page_size(), info.dwPageSize);
#else
  EXPECT_EQ(holomq::platform::process_id(), static_cast<std::uint32_t>(::getpid()));
  EXPECT_EQ(holomq::platform::page_size(), static_cast<std::size_t>(::sysconf(_SC_PAGESIZE)));
#endif
  EXPECT_GT(holomq::platform::page_size(), 0U);
}

// REQ: MQ-HOST-002
TEST_F(HostUtilsTest, FileSizeRejectsAnEmptyFileWithoutChangingOutput) {
  std::uint64_t size = 123;
  EXPECT_FALSE(holomq::platform::file_size(fd_, &size));
  EXPECT_EQ(size, 123U);
}

// REQ: MQ-HOST-003
TEST_F(HostUtilsTest, ResizeGrowsShrinksAndPreservesTheRetainedContents) {
  ASSERT_GE(std::fputs("host", file_), 0);
  ASSERT_EQ(std::fflush(file_), 0);
  const std::uint64_t grown_size = holomq::platform::page_size() + 257;
  ASSERT_TRUE(holomq::platform::truncate_file(fd_, grown_size));
  std::uint64_t size = 0;
  ASSERT_TRUE(holomq::platform::file_size(fd_, &size));
  EXPECT_EQ(size, grown_size);

  ASSERT_TRUE(holomq::platform::truncate_file(fd_, 2));
  ASSERT_TRUE(holomq::platform::file_size(fd_, &size));
  EXPECT_EQ(size, 2U);
  ASSERT_EQ(std::fseek(file_, 0, SEEK_SET), 0);
  EXPECT_EQ(std::fgetc(file_), 'h');
  EXPECT_EQ(std::fgetc(file_), 'o');
  EXPECT_EQ(std::fgetc(file_), EOF);

  ASSERT_TRUE(holomq::platform::truncate_file(fd_, 0));
  EXPECT_FALSE(holomq::platform::file_size(fd_, &size));
  EXPECT_EQ(size, 2U);
}

// REQ: MQ-HOST-004
TEST_F(HostUtilsTest, ResizeRejectsUnrepresentableLengthsWithoutChangingTheFile) {
  ASSERT_TRUE(holomq::platform::truncate_file(fd_, 17));
  errno = 0;
  EXPECT_FALSE(holomq::platform::truncate_file(fd_, (std::numeric_limits<std::uint64_t>::max)()));
  EXPECT_EQ(errno, EINVAL);
  std::uint64_t size = 0;
  ASSERT_TRUE(holomq::platform::file_size(fd_, &size));
  EXPECT_EQ(size, 17U);
}

// REQ: MQ-HOST-005
TEST_F(HostUtilsTest, InvalidArgumentsReportErrorsWithoutChangingOutput) {
  errno = 0;
  EXPECT_FALSE(holomq::platform::truncate_file(-1, 1));
  EXPECT_EQ(errno, EBADF);
  std::uint64_t size = 123;
  errno = 0;
  EXPECT_FALSE(holomq::platform::file_size(-1, &size));
  EXPECT_EQ(errno, EBADF);
  EXPECT_EQ(size, 123U);
  errno = 0;
  EXPECT_FALSE(holomq::platform::file_size(fd_, nullptr));
  EXPECT_EQ(errno, EINVAL);
}

// REQ: MQ-HOST-006
TEST_F(HostUtilsTest, DescriptorGuardClosesTheOwnedFileDescriptor) {
#ifdef _WIN32
  const int duplicate = ::_dup(fd_);
#else
  const int duplicate = ::dup(fd_);
#endif
  ASSERT_GE(duplicate, 0);
#ifdef _WIN32
  const auto handle = reinterpret_cast<::HANDLE>(::_get_osfhandle(duplicate));
#endif
  {
    const holomq::ScopedFileDescriptor guard(duplicate);
    EXPECT_EQ(guard.get(), duplicate);
  }
#ifdef _WIN32
  // Observe the closed kernel handle without passing a closed descriptor to the CRT's
  // invalid-parameter handler. The guard owns the CRT descriptor and closes its handle too.
  ::BY_HANDLE_FILE_INFORMATION info{};
  EXPECT_FALSE(::GetFileInformationByHandle(handle, &info));
  EXPECT_EQ(::GetLastError(), static_cast<::DWORD>(ERROR_INVALID_HANDLE));
#else
  errno = 0;
  EXPECT_EQ(::fcntl(duplicate, F_GETFD), -1);
  EXPECT_EQ(errno, EBADF);
#endif
}

}  // namespace
