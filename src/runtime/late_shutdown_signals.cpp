/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <holoscan/core/late_shutdown_signals.hpp>

#include <pthread.h>
#include <signal.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <exception>
#include <memory>
#include <new>
#include <string>
#include <system_error>
#include <utility>

#include <holoscan/core/run_session.hpp>
#include <holoscan/logger/logger.hpp>

#include "shutdown_signal_ownership.hpp"

namespace holoscan {
namespace {

/// @brief Keep the lock-free signal latch private to this translation unit.
class ShutdownSignalState final {
 public:
  /// @brief Publish a stop request from a SIGINT or SIGTERM handler without allocation or locks.
  /// @note The signal number is unused because both signals share one stop latch.
  static void request_shutdown(int) noexcept {
    shutdown_requested_.store(true, std::memory_order_relaxed);
  }

  /// @brief Clear the latch after acquiring exclusive process signal ownership.
  static void reset_shutdown() noexcept {
    shutdown_requested_.store(false, std::memory_order_relaxed);
  }

  /// @brief Observe the latch from ordinary thread context.
  /// @return True after either installed handler publishes a stop request.
  [[nodiscard]] static bool stop_requested() noexcept {
    return shutdown_requested_.load(std::memory_order_relaxed);
  }

 private:
  inline static constinit std::atomic<bool> shutdown_requested_{false};
  static_assert(std::atomic<bool>::is_always_lock_free);
};

/// @brief Describe a system failure without letting diagnostic allocation failure escape.
/// @param operation Description of the failed operation.
/// @param error Saved errno value or direct pthread error code.
/// @return A failure with context when allocation succeeds, or a bare failure otherwise.
Error system_error(const char* operation, int error) noexcept {
  try {
    return Error{ErrorCode::kFailure,
                 std::string(operation) + ": " + std::generic_category().message(error)};
  } catch (...) {
    return Error{ErrorCode::kFailure};
  }
}

/// @brief Guard registry ownership until setup transfers it to a live adapter.
struct SignalReservation {
  bool owned{true};
  bool restoration_failed{};
  /// @brief Release an untransferred reservation only if rollback restored signal state.
  /// @note Failed rollback permanently blocks subsequent late and managed owners.
  ~SignalReservation() noexcept {
    if (owned) {
      if (restoration_failed) {
        detail::poison_late_shutdown_signals();
      } else {
        detail::release_late_shutdown_signals();
      }
    }
  }
};

}  // namespace

/// @brief Retain creator-thread identity and the signal state needed for restoration.
class LateShutdownSignals::Impl {
 public:
  pthread_t creator{};
  struct sigaction previous_interrupt{};
  struct sigaction previous_terminate{};
  sigset_t previous_mask{};
};

/// @brief Adopt an already installed adapter without repeating signal setup.
/// @param impl Exclusively owned restoration state from a successful factory call.
LateShutdownSignals::LateShutdownSignals(std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}

/// @brief Transfer restoration state while leaving the source handle closed.
LateShutdownSignals::LateShutdownSignals(LateShutdownSignals&&) noexcept = default;

/// @brief Close an open adapter or contain wrong-thread destruction by poisoning ownership.
/// @note Wrong-thread destruction cannot restore the creator thread's signal mask.
LateShutdownSignals::~LateShutdownSignals() noexcept {
  if (impl_) {
    if (pthread_equal(impl_->creator, pthread_self()) == 0) {
      detail::poison_late_shutdown_signals();
      try {
        HOLOSCAN_LOG_ERROR(
            "LATE_SHUTDOWN_SIGNAL_WRONG_THREAD_DESTRUCTION: Destroy late shutdown signals on "
            "the creator thread. Further late and managed signal ownership is blocked; "
            "the original process signal state is not restored. Exit or restart the application.");
      } catch (...) {
        // Logging failure must not bypass containment or escape the destructor.
        return;
      }
      return;
    }
    static_cast<void>(close());
  }
}

/// @brief Reserve process ownership before installing one-shot shutdown handlers.
/// @return An open Linux adapter, or a setup, ownership, allocation, or platform error.
/// @note Preserve the primary setup error even when rollback also fails.
expected<LateShutdownSignals, Error> LateShutdownSignals::create() noexcept {
#if defined(__linux__)
  try {
    auto impl = std::make_unique<Impl>();
    auto claimed = detail::claim_late_shutdown_signals();
    if (!claimed) {
      return make_unexpected(std::move(claimed).error());
    }
    SignalReservation reservation;
    ShutdownSignalState::reset_shutdown();
    impl->creator = pthread_self();
    struct sigaction action{};
    action.sa_handler = &ShutdownSignalState::request_shutdown;
    sigemptyset(&action.sa_mask);
    sigaddset(&action.sa_mask, SIGINT);
    sigaddset(&action.sa_mask, SIGTERM);
    action.sa_flags = SA_RESTART | SA_RESETHAND;

    if (sigaction(SIGINT, &action, &impl->previous_interrupt) != 0) {
      const int error = errno;
      return make_unexpected(system_error("Unable to handle SIGINT", error));
    }
    if (sigaction(SIGTERM, &action, &impl->previous_terminate) != 0) {
      const int error = errno;
      reservation.restoration_failed = sigaction(SIGINT, &impl->previous_interrupt, nullptr) != 0;
      return make_unexpected(system_error("Unable to handle SIGTERM", error));
    }
    const int mask_error = pthread_sigmask(SIG_UNBLOCK, &action.sa_mask, &impl->previous_mask);
    if (mask_error != 0) {
      const int terminate_restored = sigaction(SIGTERM, &impl->previous_terminate, nullptr);
      const int interrupt_restored = sigaction(SIGINT, &impl->previous_interrupt, nullptr);
      reservation.restoration_failed = terminate_restored != 0 || interrupt_restored != 0;
      return make_unexpected(system_error("Unable to receive shutdown signals", mask_error));
    }
    reservation.owned = false;
    return LateShutdownSignals{std::move(impl)};
  } catch (const std::bad_alloc&) {
    return make_unexpected(Error{ErrorCode::kResourceExhausted});
  } catch (...) {
    return make_unexpected(Error{ErrorCode::kFailure});
  }
#else
  return make_unexpected(Error{ErrorCode::kNotSupported, "Late shutdown signals require Linux"});
#endif
}

/// @brief Read the shared stop latch only while this handle owns its restoration state.
/// @return False for a closed or moved-from handle; otherwise the latched signal state.
bool LateShutdownSignals::stop_requested() const noexcept {
  return impl_ && ShutdownSignalState::stop_requested();
}

/// @brief Poll completion and translate a latched signal into a cooperative session stop.
/// @param session Session to stop if signaled and join before returning successfully.
/// @return Success after joining, a closed-handle error, or a join failure.
/// @note Inspect the session termination and diagnostics separately for execution failures.
expected<void, Error> LateShutdownSignals::wait(RunSession& session) const noexcept {
  if (!impl_) {
    return make_unexpected(Error{ErrorCode::kClosed, "Late shutdown signal handle is closed"});
  }
  try {
    while (!session.wait_for(std::chrono::milliseconds{10})) {
      if (stop_requested()) {
        session.request_stop();
        break;
      }
    }
    session.wait();
    return {};
  } catch (const std::system_error& error) {
    return make_unexpected(
        Error{ErrorCode::kFailure, "Unable to join run session: " + std::string(error.what())});
  } catch (...) {
    return make_unexpected(Error{ErrorCode::kFailure, "Unable to join run session"});
  }
}

/// @brief Attempt all restorations and release ownership only after complete success.
/// @return The first restoration error, a closed/wrong-thread error, or success.
/// @note Wrong-thread calls preserve the handle for retry on its creator; restoration failures
/// consume it and poison ownership. Mask changes for unrelated signals are preserved.
expected<void, Error> LateShutdownSignals::close() noexcept {
  if (!impl_) {
    return make_unexpected(Error{ErrorCode::kClosed, "Late shutdown signal handle is closed"});
  }
  if (pthread_equal(impl_->creator, pthread_self()) == 0) {
    return make_unexpected(
        Error{ErrorCode::kInvalidArgument, "Close late shutdown signals on the creator thread"});
  }

  int first_error = 0;
  if (sigaction(SIGTERM, &impl_->previous_terminate, nullptr) != 0) {
    first_error = errno;
  }
  if (sigaction(SIGINT, &impl_->previous_interrupt, nullptr) != 0 && first_error == 0) {
    first_error = errno;
  }
  sigset_t block_mask{};
  sigset_t unblock_mask{};
  sigemptyset(&block_mask);
  sigemptyset(&unblock_mask);
  for (const int signal : {SIGINT, SIGTERM}) {
    sigaddset(sigismember(&impl_->previous_mask, signal) == 1 ? &block_mask : &unblock_mask,
              signal);
  }
  const int block_error = pthread_sigmask(SIG_BLOCK, &block_mask, nullptr);
  const int unblock_error = pthread_sigmask(SIG_UNBLOCK, &unblock_mask, nullptr);
  const int mask_error = block_error != 0 ? block_error : unblock_error;
  if (mask_error != 0 && first_error == 0) {
    first_error = mask_error;
  }
  impl_.reset();
  if (first_error != 0) {
    detail::poison_late_shutdown_signals();
    return make_unexpected(system_error("Unable to restore shutdown signal state", first_error));
  }
  detail::release_late_shutdown_signals();
  return {};
}

}  // namespace holoscan
