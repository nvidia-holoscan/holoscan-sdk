/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <fcntl.h>
#include <unistd.h>
#include <array>
#include <cstdint>
#include <holoscan/core/resource.hpp>
#include <optional>
#include <utility>

namespace readiness_demo::capture {
using holoscan::Error;
using holoscan::ErrorCode;
using holoscan::expected;
using holoscan::make_unexpected;
using holoscan::NativeResource;
using holoscan::ResourceLease;
using holoscan::RuntimeError;
struct Configuration {
  unsigned width{8}, height{2}, stride{8}, format{1}, fps_numerator{30}, fps_denominator{1};
  unsigned buffers{3};
  friend bool operator==(const Configuration&, const Configuration&) = default;
};
struct Frame {
  unsigned sequence{}, stream_epoch{};
  std::uint64_t capture_time_ns{};
  Configuration configuration;
  std::array<std::uint8_t, 16> pixels{};
};

// This is a synthetic capture backend, not an implementation of the Camera module or V4L2.
// Its fixed host frames make configuration, ownership and sequence errors observable without a NIC
// or capture device. The module owns all device configuration and frame semantics.
class CaptureSession final : public NativeResource {
 public:
  explicit CaptureSession(Configuration config = {}) : configuration(config) {
    if (::pipe2(fds_.data(), O_NONBLOCK | O_CLOEXEC) != 0)
      throw RuntimeError{Error{ErrorCode::kFailure}};
  }
  ~CaptureSession() override {
    if (fds_[0] >= 0)
      ::close(fds_[0]);
    if (fds_[1] >= 0)
      ::close(fds_[1]);
  }
  expected<void, Error> validate_run_use() const noexcept override {
    if (fds_[0] < 0 || streaming || configuration.buffers < 2U)
      return make_unexpected(Error{ErrorCode::kNotReady, "CAPTURE_NOT_CONFIGURED_IDLE"});
    return {};
  }
  int fd() const noexcept { return fds_[0]; }
  void close() {
    auto lease = try_acquire_use();
    if (!lease)
      throw RuntimeError{lease.error()};
    ::close(fds_[0]);
    ::close(fds_[1]);
    fds_ = {-1, -1};
  }
  expected<void, Error> start() noexcept {
    if (!in_use() || streaming)
      return make_unexpected(Error{ErrorCode::kPermissionDenied});
    streaming = true;
    ++starts;
    for (unsigned sequence = 0; sequence < 3U; ++sequence) {
      Frame frame{.sequence = sequence,
                  .stream_epoch = starts,
                  .capture_time_ns = 1000000ULL * starts + sequence * 1000ULL,
                  .configuration = configuration};
      for (unsigned pixel = 0; pixel < frame.pixels.size(); ++pixel)
        frame.pixels[pixel] = static_cast<std::uint8_t>(sequence * 16U + pixel);
      if (std::cmp_not_equal(::write(fds_[1], &frame, sizeof(frame)), sizeof(frame)))
        return make_unexpected(Error{ErrorCode::kFailure});
    }
    return {};
  }
  void stop() noexcept {
    if (!streaming)
      return;
    streaming = false;
    ++stops;
    // A device stream stop returns queued buffers; do not expose a prior stream's queued frame.
    Frame discarded;
    while (std::cmp_equal(::read(fds_[0], &discarded, sizeof(discarded)), sizeof(discarded))) {
    }
  }
  expected<Frame, Error> dequeue() noexcept {
    Frame result;
    if (!streaming || std::cmp_not_equal(::read(fds_[0], &result, sizeof(result)), sizeof(result)))
      return make_unexpected(Error{ErrorCode::kFailure});
    ++dequeues;
    return result;
  }
  Configuration configuration;
  bool streaming{};
  unsigned starts{}, stops{}, dequeues{};
  std::optional<ResourceLease> default_lease;

 private:
  std::array<int, 2> fds_{-1, -1};
};
}  // namespace readiness_demo::capture

namespace holoscan {
template <>
struct ResourceTraits<::readiness_demo::capture::CaptureSession> {
  static constexpr std::string_view name = "holoscan.example.configured_capture.v1";
  static int readable_fd(const ::readiness_demo::capture::CaptureSession& capture) noexcept {
    return capture.fd();
  }
};
}  // namespace holoscan
