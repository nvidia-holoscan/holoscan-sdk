/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <memory>
#include <string>
#include <utility>

#include <iox2/node.hpp>
#include <iox2/signal_handling_mode.hpp>

#include <holomq/wait_trigger.hpp>

namespace holomq {

// Windows iceoryx2 descriptors index its own socket table. An event service supplies a descriptor
// accepted by its wait set; a CRT descriptor or a cast Windows HANDLE would not be interchangeable.
class WaitTrigger::Impl {
 public:
  using Node = iox2::Node<iox2::ServiceType::Ipc>;
  using Service = iox2::PortFactoryEvent<iox2::ServiceType::Ipc>;
  using Listener = iox2::Listener<iox2::ServiceType::Ipc>;
  using Notifier = iox2::Notifier<iox2::ServiceType::Ipc>;

  Impl(Node node, Service service, Listener listener, Notifier notifier) noexcept
      : node_(std::move(node)),
        service_(std::move(service)),
        listener_(std::move(listener)),
        notifier_(std::move(notifier)) {}

  [[nodiscard]] int descriptor() const noexcept {
    return listener_.file_descriptor().unsafe_native_handle();
  }

  [[nodiscard]] expected<void, Error> post() noexcept {
    const auto notified = notifier_.notify();
    if (!notified.has_value() || notified.value() != 1U) {
      return make_unexpected(Error{ErrorCode::kFailure});
    }
    return {};
  }

  void drain() noexcept {
    // Cancellation lives in the monotonic latch. Drain only the notification, never reset it.
    (void)[](auto& listener) {
      const auto discard = [](const auto&) {};
      if constexpr (requires { listener.try_wait(discard); }) {
        return listener.try_wait(discard).has_value();
      } else {
        return listener.try_wait_all(discard).has_value();
      }
    }
    (listener_);
  }

 private:
  // Ports must die before their service and node. Retained trigger ownership also keeps the wake
  // source valid after its WaitSet attachment is detached.
  Node node_;
  Service service_;
  Listener listener_;
  Notifier notifier_;
};

WaitTrigger::WaitTrigger(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

WaitTrigger::~WaitTrigger() = default;

expected<std::shared_ptr<WaitTrigger>, Error> WaitTrigger::create() {
  auto node_or = std::move(iox2::NodeBuilder())
                     .signal_handling_mode(iox2::SignalHandlingMode::Disabled)
                     .create<iox2::ServiceType::Ipc>();
  if (!node_or.has_value()) {
    return make_unexpected(Error{ErrorCode::kFailure, "failed to create wait trigger node"});
  }
  auto node = std::move(node_or).value();
  const auto id = node.id();
  const auto service_name = "holomq/wait-trigger/" + std::to_string(id.value_high()) + "/" +
                            std::to_string(id.value_low());
  const auto name = iox2::ServiceName::create(service_name.c_str());
  if (!name.has_value()) {
    return make_unexpected(Error{ErrorCode::kFailure, "invalid wait trigger service name"});
  }
  // Create exclusively: collisions must fail rather than attach to another trigger. One live
  // listener and one node also keep the notifier's connection table fixed after construction.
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
    return make_unexpected(Error{ErrorCode::kFailure, "failed to create wait trigger service"});
  }
  auto service = std::move(service_or).value();
  auto listener_or = service.listener_builder().create();
  if (!listener_or.has_value()) {
    return make_unexpected(Error{ErrorCode::kFailure, "failed to create wait trigger listener"});
  }
  // Create the notifier last so its connection to the listener is established during setup.
  auto notifier_or = service.notifier_builder().create();
  if (!notifier_or.has_value()) {
    return make_unexpected(Error{ErrorCode::kFailure, "failed to create wait trigger notifier"});
  }
  auto impl = std::make_unique<Impl>(std::move(node),
                                     std::move(service),
                                     std::move(listener_or).value(),
                                     std::move(notifier_or).value());
  return std::shared_ptr<WaitTrigger>(new WaitTrigger(std::move(impl)));
}

int WaitTrigger::descriptor() const noexcept {
  return impl_ == nullptr ? -1 : impl_->descriptor();
}

expected<void, Error> WaitTrigger::fire() noexcept {
  if (latched_.exchange(true, std::memory_order_acq_rel)) {
    return {};
  }
  // Publish before posting, matching Linux: a failed kernel post degrades wake latency without
  // undoing cancellation. Only the first firing thread accesses the notifier.
  return impl_ == nullptr ? make_unexpected(Error{ErrorCode::kFailure}) : impl_->post();
}

void WaitTrigger::drain() noexcept {
  if (impl_ != nullptr) {
    impl_->drain();
  }
}

}  // namespace holomq
