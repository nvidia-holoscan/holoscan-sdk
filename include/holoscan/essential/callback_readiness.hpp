/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <concepts>
#include <functional>
#include <memory>
#include <type_traits>
#include <utility>

#include <holoscan/holoscan_essential_export.h>
#include <holoscan/core/operator_spec.hpp>

namespace holoscan::essential {
namespace detail {
struct CallbackBindingAccess;
struct CallbackEmitterState;
}  // namespace detail

/// @brief Bounded event and fatal-error authority for one native registration generation.
/// @note Copies retain a finite tombstone, never a running session. Installation callbacks may
/// post immediately. Backpressure accepts no event; callers must apply their backend's policy.
/// Concurrent post/fail calls are supported. Mutating or destroying the same emitter value while
/// another thread uses that value requires synchronization; give each producer its own copy.
class HOLOSCAN_ESSENTIAL_EXPORT CallbackEmitter {
 public:
  CallbackEmitter(const CallbackEmitter&) noexcept = default;
  CallbackEmitter& operator=(const CallbackEmitter&) noexcept = default;
  CallbackEmitter(CallbackEmitter&&) noexcept = default;
  CallbackEmitter& operator=(CallbackEmitter&&) noexcept = default;
  /// @brief Accept one event if a full-retirement credit is available.
  [[nodiscard]] expected<void, Error> post() const noexcept;
  /// @brief Close posting and report the first failure without producing a data event.
  /// @note Copies a valid UTF-8 prefix of at most 511 message bytes. Later calls return closed or
  /// stale and cannot replace the first cause. No exception object or traceback is retained.
  [[nodiscard]] expected<void, Error> fail(const Error& error) const noexcept;

 private:
  explicit CallbackEmitter(std::shared_ptr<const detail::CallbackEmitterState> state) noexcept;
  std::shared_ptr<const detail::CallbackEmitterState> state_;
  friend struct detail::CallbackBindingAccess;
};

/// @brief Own a native subscription's disconnect-then-drain obligation.
/// @note A supported backend prevents new entry at disconnect and waits for every entered
/// callback at drain. Destruction releases its native owner only after both operations return.
/// This move-only owner requires external synchronization for move, assignment and destruction;
/// those operations may wait for backend drain and must not run on an entered callback itself.
class HOLOSCAN_ESSENTIAL_EXPORT CallbackRegistration {
 public:
  CallbackRegistration() noexcept = default;
  CallbackRegistration(const CallbackRegistration&) = delete;
  CallbackRegistration& operator=(const CallbackRegistration&) = delete;
  CallbackRegistration(CallbackRegistration&&) noexcept = default;
  CallbackRegistration& operator=(CallbackRegistration&& other) noexcept;
  ~CallbackRegistration();

  /// @brief Take ownership of a typed native backend implementing the reliable drain contract.
  /// @param backend Native subscription. An empty owner is rejected.
  /// @return A move-only registration whose destructor disconnects and drains once.
  /// @throws RuntimeError with ErrorCode::kInvalidArgument if backend is empty.
  template <typename T>
    requires requires(T& backend) {
      { backend.disconnect() } noexcept -> std::same_as<void>;
      { backend.drain() } noexcept -> std::same_as<void>;
    }
  [[nodiscard]] static CallbackRegistration own(std::shared_ptr<T> backend) {
    if (!backend) {
      throw RuntimeError{Error{ErrorCode::kInvalidArgument, "CALLBACK_REGISTRATION_EMPTY"}};
    }
    CallbackRegistration result;
    result.owner_ = std::move(backend);
    result.disconnect_ = [](void* state) noexcept { static_cast<T*>(state)->disconnect(); };
    result.drain_ = [](void* state) noexcept { static_cast<T*>(state)->drain(); };
    return result;
  }

 private:
  void reset() noexcept;
  std::shared_ptr<void> owner_;
  void (*disconnect_)(void*) noexcept {};
  void (*drain_)(void*) noexcept {};
  friend struct detail::CallbackBindingAccess;
};

/// @brief Bind a declared NotificationSource to a managed native callback registration.
/// @note Neither copyable nor movable. Declare during setup and stage only in the owning
/// Operator's active Arm callback; the retained installer is invoked on the lifecycle owner.
class HOLOSCAN_ESSENTIAL_EXPORT CallbackNotificationBinding {
 public:
  CallbackNotificationBinding() = default;
  CallbackNotificationBinding(const CallbackNotificationBinding&) = delete;
  CallbackNotificationBinding& operator=(const CallbackNotificationBinding&) = delete;
  /// @brief Declare the exact callback family during Operator setup.
  void declare(OperatorSpec& spec, NotificationSource& source);
  /// @brief Stage an installer in the active Arm transaction.
  /// @note The SDK invokes the retained installer after Start and before ingress publication,
  /// once per generation. It receives a fresh emitter and returns a typed registration. No backend
  /// may silently discard events before installation; use a paused or retained-event backend.
  /// The retained callable must be copy constructible and constructible from the supplied
  /// argument. Its mutable lvalue call must return a value convertible to
  /// expected<CallbackRegistration, Error>. Copy/move failures become lifecycle binding errors.
  template <typename Installer>
  [[nodiscard]] LifecycleStatus bind(LifecycleContext& context, Installer&& installer) noexcept {
    using Stored = std::decay_t<Installer>;
    constexpr bool kSupported =
        std::is_copy_constructible_v<Stored> && std::is_constructible_v<Stored, Installer&&> &&
        std::is_invocable_r_v<expected<CallbackRegistration, Error>, Stored&, CallbackEmitter>;
    static_assert(
        kSupported,
        "callback installer must be copy constructible, constructible from the supplied "
        "argument, and callable as expected<CallbackRegistration, Error>(CallbackEmitter)");
    if constexpr (kSupported) {
      const auto admitted = preflight(context);
      if (!admitted)
        return LifecycleStatus::kFatalFailure;
      if (!*admitted)
        return LifecycleStatus::kOk;
      try {
        return bind_impl(context, InstallFunction{std::forward<Installer>(installer)});
      } catch (const std::bad_alloc&) {
        return bind_impl(context, make_unexpected(Error{ErrorCode::kResourceExhausted}));
      } catch (...) {
        return bind_impl(context, make_unexpected(Error{ErrorCode::kFailure}));
      }
    } else {
      return LifecycleStatus::kFatalFailure;  // Unreachable: unsupported types fail above.
    }
  }

 private:
  using InstallFunction = std::function<expected<CallbackRegistration, Error>(CallbackEmitter)>;
  [[nodiscard]] expected<bool, Error> preflight(LifecycleContext&) noexcept;
  [[nodiscard]] LifecycleStatus bind_impl(LifecycleContext&,
                                          expected<InstallFunction, Error>) noexcept;
  NotificationSource* source_{};
  friend struct detail::CallbackBindingAccess;
};
}  // namespace holoscan::essential
