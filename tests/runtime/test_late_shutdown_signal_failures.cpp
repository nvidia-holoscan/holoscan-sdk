/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <dlfcn.h>
#include <pthread.h>
#include <signal.h>

#include <array>
#include <cerrno>
#include <cstdio>
#include <string>
#include <string_view>
#include <system_error>

#include <holoscan/core/late_shutdown_signals.hpp>
#include <holoscan/core/managed_shutdown_signals.hpp>

namespace {

/// @brief Configure thread-local, executable-only interposition without production test hooks.
struct Faults {
  bool armed{};
  std::array<int, 2> actions{};
  int mask{};
  int action_calls{};
  int mask_calls{};
};
thread_local Faults faults;

/// @brief Specify injected failures and the required cleanup, error, and ownership outcomes.
struct Scenario {
  std::string_view name;
  bool close;
  std::array<int, 2> action_failures;
  int mask_failure;
  bool poison;
  int action_calls;
  int mask_calls;
  std::string_view error_operation;
  int error;
};

// REQ: RUNTIME-097
constexpr std::array kScenarios{
    Scenario{"install-int", false, {1, 0}, 0, false, 1, 0, "Unable to handle SIGINT", EACCES},
    Scenario{"install-term", false, {2, 0}, 0, false, 3, 0, "Unable to handle SIGTERM", EACCES},
    Scenario{
        "install-term-rollback", false, {2, 3}, 0, true, 3, 0, "Unable to handle SIGTERM", EACCES},
    Scenario{
        "install-mask", false, {}, 1, false, 4, 1, "Unable to receive shutdown signals", EAGAIN},
    Scenario{"rollback-term",
             false,
             {3, 0},
             1,
             true,
             4,
             1,
             "Unable to receive shutdown signals",
             EAGAIN},
    Scenario{
        "rollback-int", false, {4, 0}, 1, true, 4, 1, "Unable to receive shutdown signals", EAGAIN},
    Scenario{"close-term",
             true,
             {1, 0},
             0,
             true,
             2,
             2,
             "Unable to restore shutdown signal state",
             EACCES},
    Scenario{"close-int",
             true,
             {2, 0},
             0,
             true,
             2,
             2,
             "Unable to restore shutdown signal state",
             EACCES},
    Scenario{
        "close-block", true, {}, 1, true, 2, 2, "Unable to restore shutdown signal state", EAGAIN},
    Scenario{"close-unblock",
             true,
             {},
             2,
             true,
             2,
             2,
             "Unable to restore shutdown signal state",
             EAGAIN},
    Scenario{"close-success", true, {}, 0, false, 2, 2, {}, 0},
};

/// @brief Check whether both signal factories honor the expected registry state.
/// @param poisoned Whether cleanup failed and subsequent ownership must remain blocked.
/// @return True if both factories reject poisoned ownership or can create and close healthy owners.
[[nodiscard]] bool admission_matches(const bool poisoned) {
  auto late = holoscan::LateShutdownSignals::create();
  if (poisoned) {
    if (late || late.error().code != holoscan::ErrorCode::kResourceExhausted) {
      return false;
    }
  } else if (!late || !late->close()) {
    return false;
  }
  auto managed = holoscan::ManagedShutdownSignals::create();
  return poisoned ? (!managed && managed.error().code == holoscan::ErrorCode::kResourceExhausted)
                  : (managed && managed->close().has_value());
}

// REQ: RUNTIME-097
/// @brief Inject setup or cleanup faults and verify restoration and primary-error preservation.
/// @param scenario Failure points and expected cleanup calls, error, and registry state.
/// @return Zero if every expected cleanup attempt occurs and subsequent admission is correct.
[[nodiscard]] int run(const Scenario& scenario) {
  struct sigaction ignored{};
  ignored.sa_handler = SIG_IGN;
  sigemptyset(&ignored.sa_mask);
  sigset_t interrupt{};
  sigset_t terminate{};
  sigemptyset(&interrupt);
  sigemptyset(&terminate);
  sigaddset(&interrupt, SIGINT);
  sigaddset(&terminate, SIGTERM);
  if (sigaction(SIGINT, &ignored, nullptr) != 0 || sigaction(SIGTERM, &ignored, nullptr) != 0 ||
      pthread_sigmask(SIG_BLOCK, &interrupt, nullptr) != 0 ||
      pthread_sigmask(SIG_UNBLOCK, &terminate, nullptr) != 0) {
    return 1;
  }

  holoscan::Error error{};
  bool succeeded{};
  if (scenario.close) {
    auto owner = holoscan::LateShutdownSignals::create();
    if (!owner || pthread_sigmask(SIG_BLOCK, &terminate, nullptr) != 0) {
      return 1;
    }
    faults = {true, scenario.action_failures, scenario.mask_failure};
    const auto closed = owner->close();
    faults.armed = false;
    succeeded = closed.has_value();
    if (!closed) {
      error = closed.error();
    }
    // A failed restoration consumes the handle; destruction must not release the poison.
  } else {
    faults = {true, scenario.action_failures, scenario.mask_failure};
    const auto created = holoscan::LateShutdownSignals::create();
    faults.armed = false;
    succeeded = created.has_value();
    if (!created) {
      error = created.error();
    }
  }

  if (faults.action_calls != scenario.action_calls || faults.mask_calls != scenario.mask_calls) {
    std::fprintf(stderr,
                 "Incomplete cleanup: actions=%d masks=%d\n",
                 faults.action_calls,
                 faults.mask_calls);
    return 1;
  }
  if (succeeded != (scenario.error == 0) ||
      (!succeeded && (error.code != holoscan::ErrorCode::kFailure ||
                      !error.message.starts_with(scenario.error_operation) ||
                      error.message.find(std::generic_category().message(scenario.error)) ==
                          std::string::npos))) {
    std::fprintf(stderr, "Primary error was lost: %s\n", error.message.c_str());
    return 1;
  }
  if (!scenario.poison) {
    struct sigaction restored_interrupt{};
    struct sigaction restored_terminate{};
    sigset_t mask{};
    if (sigaction(SIGINT, nullptr, &restored_interrupt) != 0 ||
        sigaction(SIGTERM, nullptr, &restored_terminate) != 0 ||
        pthread_sigmask(SIG_BLOCK, nullptr, &mask) != 0 ||
        restored_interrupt.sa_handler != SIG_IGN || restored_terminate.sa_handler != SIG_IGN ||
        sigismember(&mask, SIGINT) != 1 || sigismember(&mask, SIGTERM) != 0) {
      return 1;
    }
  }
  return admission_matches(scenario.poison) ? 0 : 1;
}

}  // namespace

/// @brief Interpose disposition changes to inject selected failures in this test executable.
/// @param signal Signal whose disposition is queried or changed.
/// @param action New disposition, or null for a query that bypasses fault injection.
/// @param previous Output for the prior disposition, or null.
/// @return The real result, or -1 with errno set for an injected or lookup failure.
extern "C" int sigaction(int signal, const struct sigaction* action,
                         struct sigaction* previous) noexcept {
  static const auto real = reinterpret_cast<decltype(&::sigaction)>(dlsym(RTLD_NEXT, "sigaction"));
  if (faults.armed && action != nullptr) {
    ++faults.action_calls;
    if (faults.action_calls == faults.actions[0] || faults.action_calls == faults.actions[1]) {
      errno = faults.action_calls == faults.actions[1] ? EIO : EACCES;
      return -1;
    }
  }
  if (real == nullptr) {
    errno = ENOSYS;
    return -1;
  }
  return real(signal, action, previous);
}

/// @brief Interpose mask changes while preserving pthread direct-error return semantics.
/// @param how Mask operation forwarded to the real function.
/// @param mask Requested change, or null for a query that bypasses fault injection.
/// @param previous Output for the prior mask, or null.
/// @return The real result, EAGAIN for the selected injected failure, or ENOSYS on lookup failure.
extern "C" int pthread_sigmask(int how, const sigset_t* mask, sigset_t* previous) noexcept {
  static const auto real =
      reinterpret_cast<decltype(&::pthread_sigmask)>(dlsym(RTLD_NEXT, "pthread_sigmask"));
  if (faults.armed && mask != nullptr && ++faults.mask_calls == faults.mask) {
    return EAGAIN;
  }
  return real != nullptr ? real(how, mask, previous) : ENOSYS;
}

/// @brief Run one fault scenario in a fresh process so poisoned ownership cannot leak between
/// tests.
/// @param argc Argument count; exactly one scenario name is required.
/// @param argv Executable name followed by a scenario from the scenario table.
/// @return The scenario result, or 64 for an unknown scenario or invalid argument count.
int main(int argc, char** argv) {
  if (argc != 2) {
    return 64;
  }
  for (const auto& scenario : kScenarios) {
    if (scenario.name == argv[1]) {
      return run(scenario);
    }
  }
  return 64;
}
