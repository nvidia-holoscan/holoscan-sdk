/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <atomic>
#include <memory>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>

#include <holoscan/essential/callback_readiness.hpp>

namespace readiness_demo {
// A finite stand-in for a vendor callback source. This producer thread belongs to the backend;
// Runtime still observes and computes on its own partition. No Python code runs on this producer.
class CallbackBackend {
 public:
  ~CallbackBackend() {
    if (worker_.joinable())
      worker_.join();
  }
  static holoscan::essential::CallbackRegistration install(
      const std::shared_ptr<CallbackBackend>& owner, holoscan::essential::CallbackEmitter emitter) {
    if (owner->worker_.joinable())
      throw std::runtime_error("callback already installed");
    owner->emitter_.emplace(std::move(emitter));
    owner->worker_ = std::thread{[owner] {
      owner->producer_thread_ = std::this_thread::get_id();
      for (unsigned index = 0; index < 2U; ++index) {
        if (owner->emitter_->post())
          ++owner->accepted_;
        else
          static_cast<void>(owner->emitter_->fail(
              holoscan::Error{holoscan::ErrorCode::kFailure, "demo callback post failed"}));
      }
    }};
    return holoscan::essential::CallbackRegistration::own(owner);
  }
  void disconnect() noexcept { disconnected_ = true; }
  void drain() noexcept {
    if (worker_.joinable())
      worker_.join();
    if (!emitter_)
      return;
    auto late = emitter_->post();
    stale_closed_ = !late && late.error().code == holoscan::ErrorCode::kClosed;
    joined_ = true;
  }
  unsigned activate() noexcept {
    compute_thread_ = std::this_thread::get_id();
    return ++activations_;
  }
  void verify() const {
    if (!disconnected_ || !joined_ || !stale_closed_ || accepted_ != 2U || activations_ != 2U ||
        compute_thread_ == producer_thread_) {
      throw std::runtime_error("callback delivery, thread identity or teardown violated");
    }
  }

 private:
  std::optional<holoscan::essential::CallbackEmitter> emitter_;
  std::atomic<unsigned> accepted_{};
  unsigned activations_{};
  std::thread::id producer_thread_, compute_thread_;
  bool disconnected_{}, joined_{}, stale_closed_{};
  std::thread worker_;
};
}  // namespace readiness_demo
