/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <cstdint>
#include <holoscan/essential/rdma_readiness.hpp>
#include <memory>
#include <optional>
#include <utility>

namespace holoscan::essential::detail {
// Closed source-private native backend contract. No generic public readiness provider SPI.
struct RdmaBackend {
  virtual ~RdmaBackend() = default;
  virtual const void* channel_identity() const noexcept = 0;
  virtual const void* cq_identity() const noexcept = 0;
  virtual int descriptor() const noexcept = 0;
  virtual expected<std::optional<const void*>, Error> next_event() noexcept = 0;
  virtual void acknowledge(const void* cq, std::uint32_t count) noexcept = 0;
  virtual expected<void, Error> rearm() noexcept = 0;
};
// The acquired library also covers the last native-owner drop caused by the SDK. Assignment
// would release the old pin before its owner, so replacement uses whole-object destruction.
struct RDMAResourceOwner {
  RDMAResourceOwner() = default;
  explicit RDMAResourceOwner(std::shared_ptr<void> value) : owner(std::move(value)) {}
  RDMAResourceOwner(const RDMAResourceOwner&) = default;
  RDMAResourceOwner(RDMAResourceOwner&&) noexcept = default;
  RDMAResourceOwner& operator=(const RDMAResourceOwner&) = delete;
  RDMAResourceOwner& operator=(RDMAResourceOwner&&) = delete;
  std::shared_ptr<void> library_pin;
  std::shared_ptr<void> owner;
};
struct HOLOSCAN_RDMA_READINESS_EXPORT RdmaBindingAccess {
  static LifecycleStatus bind(RDMACompletionBinding&, LifecycleContext&,
                              expected<std::shared_ptr<RdmaBackend>, Error>,
                              RDMAResourceOwner owner = {}) noexcept;
  static LifecycleStatus bind_owned(RDMACompletionBinding&, LifecycleContext&,
                                    BorrowedRDMACompletion, RDMAResourceOwner&) noexcept;
};
expected<std::shared_ptr<RdmaBackend>, Error> make_verbs_backend(
    ibv_comp_channel*, ibv_cq*, std::shared_ptr<void>* library_pin = nullptr);
}  // namespace holoscan::essential::detail
