/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <holomq/errors.hpp>
#include <holomq/expected.hpp>

#include <iox2/node.hpp>

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <utility>

namespace holomq::detail::transport {

// Serialize notification publication with draining. At most one notification is queued, so a
// producer cannot fill the socket while the waiting thread drains it. In particular, another
// producer must not report successful coalescing before the first producer's notify succeeds.
class CoalescedWakeState {
 public:
  template <typename Notify>
  [[nodiscard]] bool post(Notify&& notify) noexcept {
    const std::lock_guard lock{mutex_};
    if (failed_) {
      return false;
    }
    if (!pending_) {
      if (!notify()) {
        return false;
      }
      pending_ = true;
    }
    return true;
  }

  template <typename Drain>
  [[nodiscard]] bool drain(Drain&& drain_notification) noexcept {
    const std::lock_guard lock{mutex_};
    if (failed_) {
      return false;
    }
    if (!drain_notification()) {
      // A failed drain may leave the descriptor readable. Do not hide that failure or report a
      // later post as successful while no subsequent notification can be guaranteed.
      failed_ = true;
      return false;
    }
    pending_ = false;
    return true;
  }

 private:
  std::mutex mutex_;
  bool pending_{false};
  bool failed_{false};
};

// A reusable event, unlike WaitTrigger's monotonic cancellation latch. Its descriptor belongs to
// iceoryx2's native descriptor table on Windows and can therefore be attached to its WaitSet.
class Iox2ReusableWake {
 public:
  using Node = ::iox2::Node<::iox2::ServiceType::Ipc>;
  using Service = ::iox2::PortFactoryEvent<::iox2::ServiceType::Ipc>;
  using Listener = ::iox2::Listener<::iox2::ServiceType::Ipc>;
  using Notifier = ::iox2::Notifier<::iox2::ServiceType::Ipc>;

  [[nodiscard]] static expected<std::shared_ptr<Iox2ReusableWake>, Error> create(
      Node& node, std::uint64_t wait_set_id) {
    const auto id = node.id();
    const auto name = ::iox2::ServiceName::create(
        ("holomq/wait-set-wake/" + std::to_string(id.value_high()) + "/" +
         std::to_string(id.value_low()) + "/" + std::to_string(wait_set_id))
            .c_str());
    if (!name.has_value()) {
      return make_unexpected(Error{ErrorCode::kFailure, "invalid wait set wake service name"});
    }
    // Create exclusively rather than joining a colliding service. Keep exactly one live listener
    // before constructing its notifier, so posting does not discover new peers or allocate ports.
    auto service_or = node.service_builder(name.value())
                          .event()
                          .max_nodes(1)
                          .max_listeners(1)
                          .max_notifiers(1)
                          .disable_notifier_created_event()
                          .disable_notifier_dropped_event()
                          .disable_notifier_dead_event()
                          .disable_deadline()
                          .create();
    if (!service_or.has_value()) {
      return make_unexpected(Error{ErrorCode::kFailure, "failed to create wait set wake service"});
    }
    auto service = std::move(service_or).value();
    auto listener_or = service.listener_builder().create();
    if (!listener_or.has_value()) {
      return make_unexpected(Error{ErrorCode::kFailure, "failed to create wait set wake listener"});
    }
    auto notifier_or = service.notifier_builder().create();
    if (!notifier_or.has_value()) {
      return make_unexpected(Error{ErrorCode::kFailure, "failed to create wait set wake notifier"});
    }
    return std::shared_ptr<Iox2ReusableWake>(new Iox2ReusableWake(
        std::move(service), std::move(listener_or).value(), std::move(notifier_or).value()));
  }

  [[nodiscard]] int descriptor() const noexcept {
    return listener_.file_descriptor().unsafe_native_handle();
  }

  [[nodiscard]] expected<void, ErrorCode> post() noexcept {
    if (!state_.post([this] {
          const auto notified = notifier_.notify();
          return notified.has_value() && notified.value() == 1U;
        })) {
      return make_unexpected(ErrorCode::kFailure);
    }
    return {};
  }

  [[nodiscard]] expected<bool, ErrorCode> drain() noexcept {
    if (!state_.drain([this] {
          return [](auto& listener) {
            const auto discard = [](const auto&) {};
            if constexpr (requires { listener.try_wait(discard); }) {
              return listener.try_wait(discard).has_value();
            } else {
              return listener.try_wait_all(discard).has_value();
            }
          }(listener_);
        })) {
      return make_unexpected(ErrorCode::kFailure);
    }
    return false;
  }

 private:
  Iox2ReusableWake(Service service, Listener listener, Notifier notifier) noexcept
      : service_(std::move(service)),
        listener_(std::move(listener)),
        notifier_(std::move(notifier)) {}

  // Ports die before their service. The backend's context keeps the node alive, matching all its
  // subscriber attachments. Attachment ownership keeps this object alive until its guard and
  // descriptor view have both been destroyed. Destruction is externally serialized with posting.
  Service service_;
  Listener listener_;
  Notifier notifier_;
  CoalescedWakeState state_;
};

}  // namespace holomq::detail::transport
