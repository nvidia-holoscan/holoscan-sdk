/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <sys/types.h>
#endif

namespace holoscan::test::subprocess {

#if defined(_WIN32)
using PipeHandle = std::uintptr_t;
using ProcessHandle = std::uintptr_t;
inline constexpr PipeHandle kInvalidPipe = 0U;
inline constexpr ProcessHandle kInvalidProcess = std::numeric_limits<ProcessHandle>::max();
#else
using PipeHandle = int;
using ProcessHandle = pid_t;
inline constexpr PipeHandle kInvalidPipe = -1;
inline constexpr ProcessHandle kInvalidProcess = -1;
#endif

using Deadline = std::chrono::steady_clock::time_point;
using Environment = std::vector<std::pair<std::string, std::string>>;
inline constexpr std::uint32_t kForcedTerminationExitCode = 0x4853444BU;

struct ExitStatus {
  bool exited{};
  std::uint32_t exit_code{};
  int signal{};
  // An owner termination request was accepted; it need not have caused the observed exit.
  bool terminated_by_owner{};
};

[[nodiscard]] std::uint64_t process_id() noexcept;
[[nodiscard]] std::optional<std::chrono::microseconds> process_cpu_time() noexcept;
#if defined(_WIN32)
[[nodiscard]] std::optional<std::size_t> process_handle_count() noexcept;
#endif
[[nodiscard]] bool valid_pipe(PipeHandle handle) noexcept;
[[nodiscard]] PipeHandle pipe_from_environment(const char* name) noexcept;
void close_pipe(PipeHandle handle) noexcept;
/// A failed transfer may consume a partial prefix; discard the pipe after failure.
[[nodiscard]] bool read_exact(PipeHandle handle, void* buffer, std::size_t length,
                              Deadline deadline = Deadline::max()) noexcept;
/// A failed transfer may emit a partial prefix; discard the pipe after failure.
[[nodiscard]] bool write_exact(PipeHandle handle, const void* buffer, std::size_t length,
                               Deadline deadline = Deadline::max()) noexcept;

/// Own a fresh executable and its two directed handshake pipes.
/// Used by ChannelInlinePayloadTest.BlockingPublishesControlPayloadToChildProcess.
class ChildProcess {
 public:
  ChildProcess() noexcept = default;
  ChildProcess(const ChildProcess&) = delete;
  ChildProcess& operator=(const ChildProcess&) = delete;
  ChildProcess(ChildProcess&& other) noexcept;
  ChildProcess& operator=(ChildProcess&& other) noexcept;
  ~ChildProcess() noexcept;

  /// Launch with child-only overrides and only the required pipe ends inherited.
  [[nodiscard]] static ChildProcess spawn(const std::string& executable,
                                          const Environment& overrides,
                                          const std::string& result_variable,
                                          const std::string& start_variable);

  [[nodiscard]] explicit operator bool() const noexcept {
    return child_ != kInvalidProcess && child_ != 0;
  }
  [[nodiscard]] ProcessHandle child() const noexcept { return child_; }
  [[nodiscard]] PipeHandle result_fd() const noexcept { return result_; }
  [[nodiscard]] PipeHandle start_fd() const noexcept { return start_; }
  [[nodiscard]] unsigned long error() const noexcept { return error_; }

  void close_result() noexcept;
  void close_start() noexcept;
  /// Return the child identity, zero while running, or the invalid identity on error.
  [[nodiscard]] ProcessHandle poll(ExitStatus* status) noexcept;
  /// Return the reaped identity, or kInvalidProcess on timeout or a wait error.
  /// A timeout preserves ownership and error(); error() does not distinguish every wait failure.
  [[nodiscard]] ProcessHandle wait(ExitStatus* status,
                                   Deadline deadline = Deadline::max()) noexcept;
  /// Request forced termination of only this owned process; wait() collects its actual status.
  /// An accepted request can race natural exit, including a POSIX child awaiting reaping.
  [[nodiscard]] bool terminate() noexcept;

 private:
  void cleanup() noexcept;
  void release_process() noexcept;

  ProcessHandle child_{kInvalidProcess};
  PipeHandle result_{kInvalidPipe};
  PipeHandle start_{kInvalidPipe};
  unsigned long error_{};
  bool terminated_by_owner_{};
};

}  // namespace holoscan::test::subprocess
