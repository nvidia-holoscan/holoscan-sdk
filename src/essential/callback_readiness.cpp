/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <holoscan/essential/callback_readiness.hpp>

#include <exception>
#include <memory>
#include <optional>
#include <utility>

#include "callback_readiness_internal.hpp"
#include "core/run_bindings_internal.hpp"

namespace holoscan::essential {
namespace detail {
struct CallbackEmitterState {
  holoscan::detail::NativeCallbackIngress ingress;
};
CallbackEmitter CallbackBindingAccess::make(holoscan::detail::NativeCallbackIngress ingress) {
  return CallbackEmitter{std::make_shared<CallbackEmitterState>(std::move(ingress))};
}
bool CallbackBindingAccess::valid(const CallbackRegistration& registration) noexcept {
  return registration.owner_ != nullptr;
}
expected<bool, Error> CallbackBindingAccess::preflight(CallbackNotificationBinding& binding,
                                                       LifecycleContext& context) noexcept {
  return binding.preflight(context);
}
}  // namespace detail

CallbackEmitter::CallbackEmitter(std::shared_ptr<const detail::CallbackEmitterState> state) noexcept
    : state_(std::move(state)) {}
expected<void, Error> CallbackEmitter::post() const noexcept {
  return state_ ? state_->ingress.sender.post()
                : expected<void, Error>{make_unexpected(Error{ErrorCode::kClosed})};
}
expected<void, Error> CallbackEmitter::fail(const Error& error) const noexcept {
  return state_ && state_->ingress.fail != nullptr
             ? state_->ingress.fail(state_->ingress.state, error)
             : expected<void, Error>{make_unexpected(Error{ErrorCode::kClosed})};
}
CallbackRegistration::~CallbackRegistration() {
  reset();
}
CallbackRegistration& CallbackRegistration::operator=(CallbackRegistration&& other) noexcept {
  if (this != &other) {
    reset();
    owner_ = std::move(other.owner_);
    disconnect_ = other.disconnect_;
    drain_ = other.drain_;
  }
  return *this;
}
void CallbackRegistration::reset() noexcept {
  if (owner_) {
    disconnect_(owner_.get());
    drain_(owner_.get());
    owner_.reset();
  }
}

namespace {
Error callback_installer_exception() noexcept {
  try {
    return Error{ErrorCode::kFailure, "CALLBACK_INSTALLER_EXCEPTION"};
  } catch (...) {
    return Error{ErrorCode::kFailure};
  }
}

class CallbackAttachment final : public holoscan::detail::RunReadinessAttachment {
 public:
  using Installer = std::function<expected<CallbackRegistration, Error>(CallbackEmitter)>;
  explicit CallbackAttachment(Installer install) : install_(std::move(install)) {}
  expected<bool, Error> observe() const noexcept override {
    return make_unexpected(Error{ErrorCode::kNotSupported});
  }
  int wait_descriptor() const noexcept override { return -1; }
  expected<void, Error> install_callback(
      holoscan::detail::NativeCallbackIngress&& ingress) noexcept override {
    if (registration_)
      return make_unexpected(Error{ErrorCode::kDuplicateName});
    try {
      auto result = install_(detail::CallbackBindingAccess::make(std::move(ingress)));
      if (!result)
        return make_unexpected(std::move(result.error()));
      if (!detail::CallbackBindingAccess::valid(*result))
        return make_unexpected(Error{ErrorCode::kInvalidArgument, "CALLBACK_REGISTRATION_EMPTY"});
      registration_.emplace(std::move(*result));
      return {};
    } catch (const std::bad_alloc&) {
      return make_unexpected(Error{ErrorCode::kResourceExhausted});
    } catch (const std::exception&) {
      return make_unexpected(callback_installer_exception());
    } catch (...) {
      return make_unexpected(callback_installer_exception());
    }
  }
  void fence_callback() noexcept override { registration_.reset(); }

 private:
  Installer install_;
  std::optional<CallbackRegistration> registration_;
};
}  // namespace

void CallbackNotificationBinding::declare(OperatorSpec& spec, NotificationSource& source) {
  if (source_ != nullptr)
    throw RuntimeError{Error{ErrorCode::kDuplicateName, "BINDING_ALREADY_DECLARED"}};
  holoscan::detail::ReadinessDeclarationAccess::declare(
      spec,
      &source,
      ReadinessSourceKind::kNotification,
      {.family = ReadinessBindingFamily::kCallback});
  source_ = &source;
}
expected<bool, Error> CallbackNotificationBinding::preflight(LifecycleContext& context) noexcept {
  return holoscan::detail::ReadinessLifecycleAccess::preflight(
      context, source_, ReadinessBindingFamily::kCallback);
}

LifecycleStatus CallbackNotificationBinding::bind_impl(
    LifecycleContext& context, expected<InstallFunction, Error> install) noexcept {
  auto attachment =
      [&]() -> expected<std::shared_ptr<holoscan::detail::RunReadinessAttachment>, Error> {
    if (!install)
      return make_unexpected(std::move(install.error()));
    if (!*install)
      return make_unexpected(Error{ErrorCode::kInvalidArgument});
    try {
      return std::make_shared<CallbackAttachment>(std::move(*install));
    } catch (const std::bad_alloc&) {
      return make_unexpected(Error{ErrorCode::kResourceExhausted});
    }
  }();
  auto result = holoscan::detail::ReadinessLifecycleAccess::attach(
      context, source_, ReadinessBindingFamily::kCallback, std::move(attachment));
  return result ? LifecycleStatus::kOk : LifecycleStatus::kFatalFailure;
}
}  // namespace holoscan::essential
