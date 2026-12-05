/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <array>
#include <cerrno>
#include <exception>
#include <iostream>
#include <string_view>
#include <system_error>
#include <utility>

#include "demo_resources.hpp"

namespace readiness_demo {
// The example keeps this callable/descriptor access private; no SDK provider hook is added.
struct PipeBurstTestAccess {
  template <typename Read>
  static std::optional<unsigned> consume(PipeBurst& pipe, Read&& read_once) {
    return pipe.consume_read(std::forward<Read>(read_once));
  }
  static void send_partial_and_close(PipeBurst& pipe) {
    constexpr std::array<unsigned char, 2> records{0, 1};
    require(::write(pipe.fds_[1], records.data(), records.size()) == 2,
            "partial pipe write failed");
    require(::close(std::exchange(pipe.fds_[1], -1)) == 0, "closing pipe writer failed");
  }
};
}  // namespace readiness_demo

namespace {
using readiness_demo::PipeBurst;
using readiness_demo::PipeBurstTestAccess;
using readiness_demo::require;

void empty_then_ordered_burst() {
  PipeBurst pipe{false};
  require(!pipe.consume(), "empty read fabricated a record");
  require(pipe.consumed() == 0U, "empty read changed record count");
  require(pipe.compute_thread() == std::thread::id{}, "empty read published a compute thread");
  pipe.send_burst();
  for (unsigned expected = 1; expected <= PipeBurst::kRecords; ++expected)
    require(pipe.consume() == expected, "finite burst order changed");
  require(!pipe.consume(), "empty read after burst fabricated a record");
  require(pipe.consumed() == PipeBurst::kRecords, "finite burst count changed");
  require(pipe.compute_thread() == std::this_thread::get_id(), "compute thread was not retained");
}

void transient_reads_make_exactly_one_attempt() {
  PipeBurst pipe;
  for (const int transient : {EINTR, EAGAIN, EWOULDBLOCK}) {
    unsigned calls{};
    const auto result = PipeBurstTestAccess::consume(pipe, [&](int, void*, std::size_t) {
      ++calls;
      errno = transient;
      return -1;
    });
    require(!result && calls == 1U, "transient read retried or fabricated work");
    require(pipe.consumed() == 0U && pipe.compute_thread() == std::thread::id{},
            "transient read changed record state");
  }
  unsigned calls{};
  const auto first = PipeBurstTestAccess::consume(pipe, [&](int fd, void* data, std::size_t size) {
    ++calls;
    return ::read(fd, data, size);
  });
  require(first == 1U && calls == 1U, "successful read did not perform exactly one attempt");
  for (unsigned expected = 2; expected <= PipeBurst::kRecords; ++expected)
    require(pipe.consume() == expected, "transient no-work lost an ordered byte");
}

void partial_burst_has_explicit_eof_failure() {
  PipeBurst pipe{false};
  PipeBurstTestAccess::send_partial_and_close(pipe);
  require(pipe.consume() == 1U && pipe.consume() == 2U, "partial burst order changed");
  bool eof{};
  try {
    (void)pipe.consume();
  } catch (const std::runtime_error& error) {
    const std::string_view message{error.what()};
    eof = message == "pipe reached EOF before the finite burst completed";
  }
  require(eof, "partial EOF did not preserve the explicit finite-burst failure");
  require(pipe.consumed() == 2U, "EOF fabricated a record");
}

void other_read_errors_remain_failures() {
  PipeBurst pipe{false};
  unsigned calls{};
  bool failed{};
  try {
    (void)PipeBurstTestAccess::consume(pipe, [&](int, void*, std::size_t) {
      ++calls;
      errno = EBADF;
      return -1;
    });
  } catch (const std::system_error& error) {
    failed = error.code() == std::error_code{EBADF, std::generic_category()};
  }
  require(failed && calls == 1U, "fatal read error was hidden or retried");
  require(pipe.consumed() == 0U && pipe.compute_thread() == std::thread::id{},
          "fatal read fabricated work");
}
}  // namespace

int main() {
  try {
    empty_then_ordered_burst();
    transient_reads_make_exactly_one_attempt();
    partial_burst_has_explicit_eof_failure();
    other_read_errors_remain_failures();
    std::cout << "pipe_burst_test: empty=1 transient_one_attempt=1 ordered=8 eof=1 fatal=1\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "pipe_burst_test: " << error.what() << '\n';
    return 1;
  }
}
