/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <string_view>
#include <utility>

#include <unistd.h>

#include <holoscan/core/condition.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/resource.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/essential/fd_readiness.hpp>

namespace installed_two_dso {

struct State {
  std::atomic<unsigned> creates{};
  std::atomic<unsigned> releases{};
  std::atomic<unsigned> destroys{};
  std::atomic<unsigned> samples{};
  std::atomic<unsigned> computes{};
  std::atomic<unsigned> consumes{};
  std::atomic<unsigned> fd_getters{};
  std::atomic<bool> released_while_leased{};
  std::atomic<std::uintptr_t> complete_receiver{};
  std::atomic<std::uintptr_t> evaluated_receiver{};
  std::atomic<std::uintptr_t> computed_receiver{};
  std::atomic<std::uint64_t> evaluated_sentinel{};
  std::atomic<std::uint64_t> computed_sentinel{};
  const std::uint64_t sentinel;

  explicit State(std::uint64_t value) : sentinel(value) {}
};

// Both DSOs compile this exact ODR definition. The nonempty primary base prevents the plain
// mixin from being an empty-base optimization; tests still assert the actual address adjustment.
class ResourcePrefix : public holoscan::NativeResource {
 public:
  std::array<std::uint64_t, 4> prefix{3U, 5U, 7U, 11U};
};

class ReadinessMixin {
 public:
  explicit ReadinessMixin(std::shared_ptr<State> state)
      : state_(std::move(state)), sentinel_(state_->sentinel) {}

  bool ready() const noexcept {
    ++state_->samples;
    state_->evaluated_receiver = reinterpret_cast<std::uintptr_t>(this);
    state_->evaluated_sentinel = sentinel_;
    return sentinel_ == state_->sentinel;
  }
  // A different actual member value, despite equivalent behavior, must reject at replay.
  bool other_ready() const noexcept { return ready(); }
  std::uint64_t sentinel() const noexcept { return sentinel_; }
  const std::shared_ptr<State>& state() const noexcept { return state_; }

 private:
  std::shared_ptr<State> state_;
  const std::uint64_t sentinel_;
};

class Device final : public ResourcePrefix, public ReadinessMixin {
 public:
  Device(std::shared_ptr<State> state, int read_fd, int write_fd)
      : ReadinessMixin(std::move(state)), read_fd_(read_fd), write_fd_(write_fd) {
    ++this->state()->creates;
    this->state()->complete_receiver = reinterpret_cast<std::uintptr_t>(this);
  }
  ~Device() override {
    close_native();
    ++state()->destroys;
  }
  int readable_fd() const noexcept {
    ++state()->fd_getters;
    return read_fd_;
  }
  bool closed() const noexcept { return read_fd_ == -1 && write_fd_ == -1; }
  holoscan::expected<void, holoscan::Error> consume() noexcept {
    unsigned char value{};
    if (::read(read_fd_, &value, sizeof(value)) != sizeof(value) || value != 37U)
      return holoscan::make_unexpected(
          holoscan::Error{holoscan::ErrorCode::kProtocolError, "F2D_FIXTURE_BYTE"});
    ++state()->consumes;
    return {};
  }
  void close_native() noexcept {
    if (read_fd_ != -1) {
      ::close(read_fd_);
      read_fd_ = -1;
    }
    if (write_fd_ != -1) {
      ::close(write_fd_);
      write_fd_ = -1;
    }
  }

 private:
  int read_fd_;
  int write_fd_;
};

}  // namespace installed_two_dso

namespace holoscan {
template <>
struct ResourceTraits<installed_two_dso::Device> {
  static constexpr std::string_view name = "holoscan.test.installed_two_dso.Device.v1";
  static int readable_fd(const installed_two_dso::Device& owner) noexcept {
    return owner.readable_fd();
  }
};
}  // namespace holoscan

namespace installed_two_dso {

enum class Mode { kGroupedFD, kCondition };
using Method = bool (ReadinessMixin::*)() const noexcept;
struct Recipe {
  holoscan::ResourceFactory<Device>::Create create{};
  holoscan::ResourceFactory<Device>::Release release{};
  Method ready{};
};

struct Declarations {
  void (*setup)(holoscan::OperatorSpec&, holoscan::ResourceSlot<Device>&, holoscan::ReadableSource&,
                holoscan::essential::FDReadinessBinding&, const Recipe&, Mode) = nullptr;
  holoscan::Contract (*contract)(holoscan::ResourceSlot<Device>&, holoscan::ReadableSource&,
                                 const Recipe&, Mode) = nullptr;
  unsigned (*setup_count)() noexcept = nullptr;
  unsigned (*contract_count)() noexcept = nullptr;
};

// A exports only this fixture-owned typed table. No SDK descriptor is cast or exposed.
struct Provider {
  Recipe canonical;
  Recipe different_create;
  Recipe different_release;
  Recipe different_member;
  Declarations declarations;
  void (*select_state)(std::shared_ptr<State>) = nullptr;
};
inline constexpr auto kProviderCapsule = "holoscan.test.installed_two_dso.provider.v1";

}  // namespace installed_two_dso
