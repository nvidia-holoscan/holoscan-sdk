/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <holoscan/core/resource.hpp>
#include <limits>
#include <memory>
#include <mutex>
#include <utility>
#include "resource_internal.hpp"

namespace holoscan {
ResourceLease::~ResourceLease() {
  if (state_) {
    const std::lock_guard lock(state_->mutex);
    state_->run = false;
    state_->leased.store(false, std::memory_order_release);
  }
}
ResourceLease& ResourceLease::operator=(ResourceLease&& other) noexcept {
  if (this != &other) {
    const ResourceLease previous{std::move(state_)};
    state_ = std::move(other.state_);
  }
  return *this;
}
NativeResource::NativeResource() : use_(std::make_shared<detail::NativeResourceState>()) {}
NativeResource::~NativeResource() = default;
bool NativeResource::in_use() const noexcept {
  return use_->leased.load(std::memory_order_acquire);
}
expected<ResourceLease, Error> NativeResource::try_acquire_use() noexcept {
  const std::lock_guard lock(use_->mutex);
  if (use_->leased.load(std::memory_order_relaxed)) {
    return make_unexpected(Error{ErrorCode::kNotReady});
  }
  if (use_->revision == std::numeric_limits<std::uint64_t>::max()) {
    return make_unexpected(Error{ErrorCode::kResourceExhausted});
  }
  // A managed operation may change the device/configuration. Retire prior staging snapshots
  // before handing the module its mutation capability, including on a later operation failure.
  ++use_->revision;
  use_->leased.store(true, std::memory_order_release);
  use_->run = false;
  return ResourceLease{use_};
}
expected<detail::ResourceSnapshot, Error> detail::NativeResourceAccess::snapshot(
    const NativeResource& owner) {
  ResourceSnapshot snapshot{owner.use_, std::unique_lock{owner.use_->mutex}, owner.use_->revision};
  if (owner.use_->leased.load(std::memory_order_relaxed) && !owner.use_->run) {
    return make_unexpected(Error{ErrorCode::kNotReady, "RESOURCE_MANAGED_OPERATION_ACTIVE"});
  }
  return snapshot;
}
expected<ResourceLease, Error> detail::NativeResourceAccess::acquire_run(NativeResource& owner,
                                                                         std::uint64_t revision) {
  const std::lock_guard lock(owner.use_->mutex);
  if (owner.use_->leased.load(std::memory_order_relaxed)) {
    return make_unexpected(Error{ErrorCode::kNotReady, "RESOURCE_EXCLUSIVE_USE_CONFLICT"});
  }
  if (owner.use_->revision != revision) {
    return make_unexpected(Error{ErrorCode::kStaleEndpoint, "RESOURCE_CHANGED_AFTER_STAGING"});
  }
  owner.use_->leased.store(true, std::memory_order_release);
  owner.use_->run = true;
  return ResourceLease{owner.use_};
}
expected<detail::ResourceCapture, Error> detail::NativeResourceAccess::acquire_capture(
    NativeResource& owner) {
  const std::lock_guard lock(owner.use_->mutex);
  if (owner.use_->leased.load(std::memory_order_relaxed)) {
    return make_unexpected(Error{ErrorCode::kNotReady, "RESOURCE_EXCLUSIVE_USE_CONFLICT"});
  }
  // Capture observes a stable device; unlike managed mutation, it must not invalidate other
  // idle staged bundles. The lease protects the unlocked provider getter and FD duplication.
  owner.use_->leased.store(true, std::memory_order_release);
  owner.use_->run = false;
  return ResourceCapture{ResourceLease{owner.use_}, owner.use_->revision};
}
expected<void, Error> detail::NativeResourceAccess::validate_capture(
    const NativeResource& owner, const ResourceCapture& capture) {
  const std::lock_guard lock(owner.use_->mutex);
  if (capture.lease.state_ != owner.use_ || !owner.use_->leased.load(std::memory_order_relaxed) ||
      owner.use_->run || owner.use_->revision != capture.revision) {
    return make_unexpected(Error{ErrorCode::kStaleEndpoint, "RESOURCE_CHANGED_DURING_CAPTURE"});
  }
  return {};
}
}  // namespace holoscan
