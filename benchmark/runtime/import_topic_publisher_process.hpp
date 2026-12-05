/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cerrno>
#include <chrono>
#include <iostream>
#include <ostream>
#include <thread>

#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

namespace holoscan::benchmark_support {

class PublisherProcess {
 public:
  explicit PublisherProcess(const pid_t pid, std::ostream& diagnostics = std::cerr) noexcept
      : pid_(pid), diagnostics_(diagnostics) {}
  PublisherProcess(const PublisherProcess&) = delete;
  PublisherProcess& operator=(const PublisherProcess&) = delete;
  ~PublisherProcess() { static_cast<void>(stop()); }

  int stop() noexcept {
    if (pid_ <= 0) {
      return -1;
    }
    int status{};
    if (wait_until(std::chrono::steady_clock::now(), status)) {
      return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    }
    if (pid_ <= 0) {
      return -1;
    }
    static_cast<void>(kill(pid_, SIGTERM));
    return join(std::chrono::milliseconds{250});
  }

  int join(const std::chrono::steady_clock::duration timeout = std::chrono::seconds{2}) noexcept {
    if (pid_ <= 0) {
      return -1;
    }
    int status{};
    if (wait_until(std::chrono::steady_clock::now() + timeout, status)) {
      return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    }
    if (pid_ > 0) {
      diagnostics_ << "import benchmark: publisher did not exit; sending SIGKILL\n" << std::flush;
      static_cast<void>(kill(pid_, SIGKILL));
      if (!wait_until(std::chrono::steady_clock::now() + std::chrono::seconds{1}, status) &&
          pid_ > 0) {
        diagnostics_ << "import benchmark: publisher was not reaped after SIGKILL\n" << std::flush;
        pid_ = -1;
      }
    }
    return -1;
  }

 private:
  bool wait_until(const std::chrono::steady_clock::time_point deadline, int& status) noexcept {
    while (true) {
      const pid_t waited = waitpid(pid_, &status, WNOHANG);
      if (waited == pid_) {
        pid_ = -1;
        return true;
      }
      if (waited < 0 && errno != EINTR) {
        const int wait_error = errno;
        diagnostics_ << "import benchmark: publisher wait failed, errno=" << wait_error << '\n'
                     << std::flush;
        pid_ = -1;
        return false;
      }
      if (std::chrono::steady_clock::now() >= deadline) {
        return false;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds{1});
    }
  }

  pid_t pid_;
  std::ostream& diagnostics_;
};

}  // namespace holoscan::benchmark_support
