/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "support/subprocess.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#else
#include <signal.h>
#include <sys/wait.h>
#endif

namespace {
namespace subprocess = holoscan::test::subprocess;
constexpr std::size_t kPayloadBytes = 4U * 1024U * 1024U;
constexpr std::uint8_t kPayloadValue = 90U;
constexpr std::uint8_t kReady = 127U;
constexpr std::uint8_t kStart = 91U;
constexpr std::uint32_t kExitCode = 37U;
using namespace std::chrono_literals;  // NOLINT(build/namespaces)

bool expect(const bool condition, const char* const diagnostic) {
  if (!condition) {
    std::cerr << diagnostic << '\n';
  }
  return condition;
}

subprocess::ChildProcess spawn(const std::string& executable, const std::string& mode) {
  return subprocess::ChildProcess::spawn(
      executable,
      {{"HOLOSCAN_SUBPROCESS_DEADLINE_CHILD", mode},
       {"HOLOSCAN_SUBPROCESS_CHILD_VALUE", "child-only-\xCE\xBB"},
       {"HOLOSCAN_SUBPROCESS_EXPECTED_EXECUTABLE", executable}},
      "HOLOSCAN_SUBPROCESS_RESULT",
      "HOLOSCAN_SUBPROCESS_START");
}

bool ready(subprocess::ChildProcess& child) {
  std::uint8_t value{};
  return child &&
         subprocess::read_exact(
             child.result_fd(), &value, sizeof(value), std::chrono::steady_clock::now() + 2s) &&
         value == kReady;
}

int run_child(const std::string_view mode, const int argc, char** const argv) {
  const auto result = subprocess::pipe_from_environment("HOLOSCAN_SUBPROCESS_RESULT");
  const auto start = subprocess::pipe_from_environment("HOLOSCAN_SUBPROCESS_START");
  if (!subprocess::valid_pipe(result) || !subprocess::valid_pipe(start)) {
    return 2;
  }
  if (mode == "consumer") {
    const char* const expected = std::getenv("HOLOSCAN_SUBPROCESS_EXPECTED_EXECUTABLE");
    if (!expect(argc == 1 && expected != nullptr &&
                    std::filesystem::path(argv[0]) == std::filesystem::path(expected),
                "child argv must contain exactly the complete executable path")) {
      return 10;
    }
#if defined(_WIN32)
    const wchar_t* const value = _wgetenv(L"HOLOSCAN_SUBPROCESS_CHILD_VALUE");
    const bool isolated = value != nullptr && std::wstring_view(value) == L"child-only-\u03BB";
#else
    const char* const value = std::getenv("HOLOSCAN_SUBPROCESS_CHILD_VALUE");
    const bool isolated = value != nullptr && std::string_view(value) == "child-only-\xCE\xBB";
#endif
    if (!expect(isolated, "child must receive its Unicode environment override")) {
      return 11;
    }
    std::uint8_t command{};
    return subprocess::write_exact(result, &kReady, sizeof(kReady)) &&
                   subprocess::read_exact(
                       start, &command, sizeof(command), std::chrono::steady_clock::now() + 2s) &&
                   command == kStart
               ? static_cast<int>(kExitCode)
               : 12;
  }
  subprocess::close_pipe(start);
  if (!subprocess::write_exact(result, &kReady, sizeof(kReady))) {
    return 3;
  }
  if (mode == "linger") {
    for (;;) {
      std::this_thread::sleep_for(1s);
    }
  }
  const bool timed = mode == "timed";
  const std::vector<std::uint8_t> payload(kPayloadBytes, kPayloadValue);
  const auto deadline =
      timed ? std::chrono::steady_clock::now() + 50ms : subprocess::Deadline::max();
  const bool written = subprocess::write_exact(result, payload.data(), payload.size(), deadline);
  const auto completed_at = std::chrono::steady_clock::now();
  // The undrained timed write must fail only after reaching its deadline.
  if (timed) {
    return !written && completed_at >= deadline ? 0 : 4;
  }
  return written ? 0 : 4;
}

int test_write_deadlines(const std::string& executable) {
  for (const std::string mode : {"timed", "untimed"}) {
    auto child = subprocess::ChildProcess::spawn(executable,
                                                 {{"HOLOSCAN_SUBPROCESS_DEADLINE_CHILD", mode}},
                                                 "HOLOSCAN_SUBPROCESS_RESULT",
                                                 "HOLOSCAN_SUBPROCESS_START");
    if (!child) {
      return 6;
    }
    child.close_start();
    std::uint8_t ready = 0U;
    if (!subprocess::read_exact(
            child.result_fd(), &ready, sizeof(ready), std::chrono::steady_clock::now() + 2s) ||
        ready != kReady) {
      return 7;
    }
    if (mode == "untimed") {
      std::vector<std::uint8_t> payload(kPayloadBytes);
      if (!subprocess::read_exact(child.result_fd(),
                                  payload.data(),
                                  payload.size(),
                                  std::chrono::steady_clock::now() + 2s) ||
          !std::all_of(payload.begin(), payload.end(), [](const auto value) {
            return value == kPayloadValue;
          })) {
        return 8;
      }
    }
    subprocess::ExitStatus status{};
    const auto child_id = child.wait(&status, std::chrono::steady_clock::now() + 1s);
    if (child_id == 0 || child_id == subprocess::kInvalidProcess || !status.exited ||
        status.exit_code != 0U) {
      // ChildProcess owns termination/reaping even when the old blocking writer misses its bound.
      std::cerr << mode << " subprocess write did not satisfy its deadline/transfer contract\n";
      return 9;
    }
  }
  return 0;
}

bool test_consumer(const std::string& executable) {
  const char* const inherited = std::getenv("HOLOSCAN_SUBPROCESS_CHILD_VALUE");
  const auto before = inherited ? std::optional<std::string>(inherited) : std::nullopt;
  auto child = spawn(executable, "consumer");
  if (!expect(ready(child), "consumer child must announce readiness") ||
      !expect(subprocess::write_exact(
                  child.start_fd(), &kStart, sizeof(kStart), std::chrono::steady_clock::now() + 2s),
              "parent must deliver the start handshake")) {
    return false;
  }
  subprocess::ExitStatus status{};
  const auto identity = child.wait(&status, std::chrono::steady_clock::now() + 2s);
  const char* const current = std::getenv("HOLOSCAN_SUBPROCESS_CHILD_VALUE");
  const auto after = current ? std::optional<std::string>(current) : std::nullopt;
  return expect(identity != subprocess::kInvalidProcess && identity != 0 && status.exited &&
                    status.exit_code == kExitCode && !status.terminated_by_owner,
                "consumer must preserve its natural exit status") &&
         expect(before == after, "child overrides must leave the parent environment unchanged");
}

bool test_timeout_and_termination(const std::string& executable) {
  auto child = spawn(executable, "linger");
  if (!expect(ready(child), "lingering child must announce readiness")) {
    return false;
  }
  subprocess::ExitStatus status{};
  const auto error = child.error();
  if (!expect(child.wait(&status, std::chrono::steady_clock::now() + 20ms) ==
                      subprocess::kInvalidProcess &&
                  child && child.error() == error && child.poll(&status) == 0,
              "a wait timeout must preserve the running child and its error") ||
      !expect(child.terminate(), "owner termination request must succeed")) {
    return false;
  }
  const auto identity = child.wait(&status, std::chrono::steady_clock::now() + 2s);
#if defined(_WIN32)
  const bool terminated =
      status.exited && status.exit_code == subprocess::kForcedTerminationExitCode;
#else
  const bool terminated = !status.exited && status.signal == SIGKILL;
#endif
  return expect(identity != subprocess::kInvalidProcess && identity != 0 && !child &&
                    status.terminated_by_owner && terminated,
                "wait must collect the forced termination status and relinquish ownership");
}

class ProcessObservation {
 public:
  ProcessObservation() = default;
  ProcessObservation(const ProcessObservation&) = delete;
  ProcessObservation& operator=(const ProcessObservation&) = delete;
  ~ProcessObservation() {
#if defined(_WIN32)
    if (observation_ != nullptr) {
      CloseHandle(observation_);
    }
#endif
  }
  bool attach(const subprocess::ProcessHandle process) {
    process_ = process;
#if defined(_WIN32)
    return DuplicateHandle(GetCurrentProcess(),
                           reinterpret_cast<HANDLE>(process),
                           GetCurrentProcess(),
                           &observation_,
                           0U,
                           FALSE,
                           DUPLICATE_SAME_ACCESS) != FALSE;
#else
    return true;
#endif
  }
  bool reaped() const {
#if defined(_WIN32)
    DWORD code{};
    DWORD flags{};
    return WaitForSingleObject(observation_, 0U) == WAIT_OBJECT_0 &&
           GetExitCodeProcess(observation_, &code) &&
           code == subprocess::kForcedTerminationExitCode &&
           !GetHandleInformation(reinterpret_cast<HANDLE>(process_), &flags) &&
           GetLastError() == ERROR_INVALID_HANDLE;
#else
    int status{};
    errno = 0;
    return ::waitpid(process_, &status, WNOHANG) == -1 && errno == ECHILD;
#endif
  }

 private:
  subprocess::ProcessHandle process_{subprocess::kInvalidProcess};
#if defined(_WIN32)
  HANDLE observation_{};
#endif
};

bool test_scoped_cleanup(const std::string& executable) {
  ProcessObservation observation;
  {
    auto child = spawn(executable, "linger");
    if (!expect(ready(child) && observation.attach(child.child()),
                "observe a running child before scoped cleanup")) {
      return false;
    }
  }
  return expect(observation.reaped(), "destruction must terminate and reap the owned process");
}

int test_lifetime(const std::string& executable) {
  const auto directory = std::filesystem::temp_directory_path() /
                         ("holoscan subprocess " + std::to_string(subprocess::process_id()));
  if (!expect(std::filesystem::create_directory(directory),
              "create a private space-path directory")) {
    return 13;
  }
  struct DirectoryCleanup {
    std::filesystem::path path;
    ~DirectoryCleanup() {
      std::error_code error;
      std::filesystem::remove_all(path, error);
    }
  } cleanup{directory};
  const auto copy =
      directory / ("child consumer" + std::filesystem::path(executable).extension().string());
  std::filesystem::copy_file(executable, copy);
  if (!test_consumer(copy.string()) || !test_timeout_and_termination(executable) ||
      !test_scoped_cleanup(executable)) {
    return 14;
  }
  auto missing = spawn((directory / "missing executable").string(), "consumer");
  return expect(!missing && missing.error() != 0UL, "a failed spawn must report an error") ? 0 : 15;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 1) {
    return 5;
  }
  if (const char* const mode = std::getenv("HOLOSCAN_SUBPROCESS_DEADLINE_CHILD")) {
    return run_child(mode, argc, argv);
  }
  const auto executable = std::filesystem::absolute(argv[0]).string();
  return argc == 2 && std::string_view(argv[1]) == "--lifetime" ? test_lifetime(executable)
                                                                : test_write_deadlines(executable);
}
