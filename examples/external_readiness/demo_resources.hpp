/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <fcntl.h>
#include <unistd.h>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <optional>
#include <semaphore>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>

#include <holoscan/core/resource.hpp>

namespace readiness_demo {

inline void require(bool value, const char* message) {
  if (!value)
    throw std::runtime_error(message);
}

// Example-owned data, deliberately independent of the SDK's observation state.
class PipeBurst final : public holoscan::NativeResource {
 public:
  static constexpr unsigned kRecords = 8;
  explicit PipeBurst(bool preload = true) {
    require(::pipe2(fds_.data(), O_NONBLOCK | O_CLOEXEC) == 0, "pipe2 failed");
    if (preload) {
      try {
        send_burst();
      } catch (...) {
        ::close(fds_[0]);
        ::close(fds_[1]);
        throw;
      }
    }
  }
  void send_burst() {
    std::array<unsigned char, kRecords> records{};
    for (unsigned i = 0; i < kRecords; ++i)
      records[i] = static_cast<unsigned char>(i);
    if (std::cmp_not_equal(::write(fds_[1], records.data(), records.size()), records.size())) {
      throw std::runtime_error("preloading the pipe failed");
    }
  }
  ~PipeBurst() override {
    ::close(fds_[0]);
    ::close(fds_[1]);
  }
  int fileno() const noexcept { return fds_[0]; }
  std::optional<unsigned> consume() { return consume_read(::read); }
  unsigned consumed() const noexcept { return consumed_; }
  std::thread::id compute_thread() const noexcept { return compute_thread_; }

 private:
  friend struct PipeBurstTestAccess;

  template <typename Read>
  std::optional<unsigned> consume_read(Read&& read_once) {
    unsigned char value{};
    const auto count = std::forward<Read>(read_once)(fds_[0], &value, 1);
    if (count < 0) {
      const auto error = errno;
      if (error == EAGAIN || error == EWOULDBLOCK || error == EINTR)
        return std::nullopt;
      throw std::system_error(error, std::generic_category(), "reading the pipe failed");
    }
    require(count != 0, "pipe reached EOF before the finite burst completed");
    require(count == 1, "pipe read returned an invalid byte count");
    require(value == consumed_, "record order changed");
    if (consumed_ == 0)
      compute_thread_ = std::this_thread::get_id();
    require(compute_thread_ == std::this_thread::get_id(), "compute changed partition thread");
    return ++consumed_;
  }

  std::array<int, 2> fds_{-1, -1};
  unsigned consumed_{};
  std::thread::id compute_thread_;
};

// Native status/backlog with controller checkpoints. These are example instrumentation,
// not public ConditionFlag counters. No Python callback participates in ready().
class SampledWork final : public holoscan::NativeResource {
 public:
  explicit SampledWork(bool backlog) : backlog_(backlog) {}
  bool ready() noexcept {
    observer_thread_ = std::this_thread::get_id();
    evaluations_.fetch_add(1, std::memory_order_relaxed);
    const bool value = backlog_ ? remaining_.load() != 0 : status_.load();
    if (value && activations_.load() != 0 && !held_signalled_.exchange(true)) {
      held_.release();
    }
    if (!value && !false_signalled_.exchange(true))
      false_.release();
    return value;
  }
  unsigned activate() {
    require(observer_thread_ == std::this_thread::get_id(),
            "native evaluation and compute must share the partition thread");
    if (backlog_)
      require(remaining_.fetch_sub(1) > 0, "backlog underflow");
    return activations_.fetch_add(1) + 1;
  }
  void set_status(bool value) noexcept { status_.store(value); }
  bool wait_held() { return held_.try_acquire_for(std::chrono::seconds(5)); }
  bool wait_false() { return false_.try_acquire_for(std::chrono::seconds(5)); }
  unsigned remaining() const noexcept { return remaining_.load(); }
  unsigned evaluations() const noexcept { return evaluations_.load(); }
  unsigned activations() const noexcept { return activations_.load(); }

 private:
  bool backlog_;
  std::atomic_bool status_{true};
  std::atomic<unsigned> remaining_{3};
  std::atomic<unsigned> evaluations_{};
  std::atomic<unsigned> activations_{};
  std::atomic_bool held_signalled_{};
  std::atomic_bool false_signalled_{};
  std::binary_semaphore held_{0};
  std::binary_semaphore false_{0};
  std::thread::id observer_thread_;
};
}  // namespace readiness_demo

namespace holoscan {
template <>
struct ResourceTraits<readiness_demo::PipeBurst> {
  static constexpr std::string_view name = "holoscan.example.pipe_burst.v1";
  static int readable_fd(const readiness_demo::PipeBurst& pipe) noexcept { return pipe.fileno(); }
};
template <>
struct ResourceTraits<readiness_demo::SampledWork> {
  static constexpr std::string_view name = "holoscan.example.sampled_work.v1";
};
}  // namespace holoscan
