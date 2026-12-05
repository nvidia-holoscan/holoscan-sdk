/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <memory>
#include <mutex>
#include <type_traits>
#include <utility>

#include "channel/channel_tensor_publisher_maintenance.hpp"

namespace holoscan::detail {

template <typename Publisher>
class RuntimeTensorPublisher;

// Borrowed by the frozen session inventory. Its concrete owner also holds the backend; the worker
// is joined before that owner can be destroyed. There is no callback registry or public interface.
class RuntimePublisherMaintenance {
 public:
  [[nodiscard]] expected<bool, Error> try_reclaim() noexcept {
    const std::unique_lock lock{gate_, std::try_to_lock};
    if (!lock.owns_lock()) {
      return false;
    }
    auto attempted = capability_.attempt(capability_.state);
    if (!attempted) {
      return make_unexpected(std::move(attempted).error());
    }
    return true;
  }

  [[nodiscard]] bool needs_cuda_context() const noexcept { return capability_.needs_cuda_context; }

 private:
  template <typename Publisher>
  friend class RuntimeTensorPublisher;
  // A publisher operation can synchronously release an application owner. Preserve same-thread
  // callback access to the endpoint while excluding concurrent maintenance and publication.
  std::recursive_mutex gate_;
  channel_internal::TensorPublisherMaintenance capability_;
};

// Only the Runtime's transported Tensor endpoint families use this owner. Scalar, direct-retained,
// standalone and import publishers keep their existing representation and operation paths.
template <typename Publisher>
class RuntimeTensorPublisher {
 private:
  [[nodiscard]] static auto pointer(Publisher& publisher) noexcept {
    if constexpr (requires { publisher.get(); }) {
      return publisher.get();
    } else {
      return std::addressof(publisher);
    }
  }

  using Endpoint = std::remove_pointer_t<decltype(pointer(std::declval<Publisher&>()))>;

  struct State : RuntimePublisherMaintenance {
    explicit State(Publisher value) : publisher(std::move(value)) {
      this->capability_ = channel_internal::bind_tensor_publisher_maintenance(*pointer(publisher));
    }
    Publisher publisher;
  };

 public:
  class Locked {
   public:
    explicit Locked(State& state)
        : lock_(state.gate_, std::defer_lock), publisher_(pointer(state.publisher)) {
      if (state.capability_) {
        lock_.lock();
      }
    }
    [[nodiscard]] Endpoint* operator->() const noexcept { return publisher_; }
    [[nodiscard]] Endpoint& operator*() const noexcept { return *publisher_; }
    [[nodiscard]] bool owns_gate() const noexcept { return lock_.owns_lock(); }

   private:
    std::unique_lock<std::recursive_mutex> lock_;
    Endpoint* publisher_;
  };

  RuntimeTensorPublisher() = default;
  // Implicit conversion keeps cold endpoint aggregate construction at its existing ownership seam.
  RuntimeTensorPublisher(Publisher publisher)  // NOLINT(runtime/explicit)
      : state_(std::make_unique<State>(std::move(publisher))) {}
  RuntimeTensorPublisher(RuntimeTensorPublisher&&) noexcept = default;
  RuntimeTensorPublisher& operator=(RuntimeTensorPublisher&&) noexcept = default;

  // A temporary token lives through its full expression. Recursion preserves existing callback
  // reachability; it does not extend the activation authority or semantics of nested emissions.
  [[nodiscard]] Locked lock() const { return Locked{*state_}; }
  [[nodiscard]] RuntimePublisherMaintenance* maintenance() const noexcept {
    return state_ != nullptr && state_->capability_ ? state_.get() : nullptr;
  }

 private:
  std::unique_ptr<State> state_;
};

}  // namespace holoscan::detail
