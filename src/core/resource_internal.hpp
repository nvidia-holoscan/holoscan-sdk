/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <atomic>
#include <cstdint>
#include <holoscan/core/resource.hpp>
#include <memory>
#include <mutex>
namespace holoscan::detail {
struct NativeResourceState {
  std::mutex mutex;
  std::atomic_bool leased{};
  bool run{};
  std::uint64_t revision{};
};
struct ResourceSnapshot {
  std::shared_ptr<NativeResourceState> state;
  std::unique_lock<std::mutex> lock;
  std::uint64_t revision{};
};
struct ResourceCapture {
  ResourceLease lease;
  std::uint64_t revision{};
};
struct HOLOSCAN_CORE_EXPORT NativeResourceAccess {
  [[nodiscard]] static expected<ResourceSnapshot, Error> snapshot(const NativeResource&);
  [[nodiscard]] static expected<ResourceCapture, Error> acquire_capture(NativeResource&);
  [[nodiscard]] static expected<void, Error> validate_capture(const NativeResource&,
                                                              const ResourceCapture&);
  [[nodiscard]] static expected<ResourceLease, Error> acquire_run(NativeResource&, std::uint64_t);
};
}  // namespace holoscan::detail
