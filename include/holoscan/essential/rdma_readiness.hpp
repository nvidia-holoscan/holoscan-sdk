/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <holoscan/holoscan_rdma_readiness_export.h>
#include <cstdint>
#include <holoscan/core/operator_spec.hpp>

struct ibv_comp_channel;
struct ibv_cq;

namespace holoscan::essential {
namespace detail {
struct RdmaBindingAccess;
}  // namespace detail

/// @brief Non-owning typed completion-channel/CQ view. Both objects must outlive the run
/// attachment.
/// @note The channel must be nonblocking and remain so through teardown. The SDK never changes
/// borrowed status flags; no caller may clear O_NONBLOCK while the run uses this view.
/// The caller owns the provider/library dependencies of these borrowed objects through their
/// destruction; an SDK attachment does not extend the lifetime of independent caller aliases.
/// Copying or moving this view copies pointers only and performs no device work.
class BorrowedRDMACompletion {
 public:
  BorrowedRDMACompletion(const BorrowedRDMACompletion&) noexcept = default;
  BorrowedRDMACompletion& operator=(const BorrowedRDMACompletion&) noexcept = default;

 private:
  BorrowedRDMACompletion(ibv_comp_channel* channel, ibv_cq* cq) noexcept
      : channel_(channel), cq_(cq) {}
  ibv_comp_channel* channel_{};
  ibv_cq* cq_{};
  friend class RDMACompletionBinding;
  friend struct detail::RdmaBindingAccess;
  friend BorrowedRDMACompletion borrow_rdma_completion(ibv_comp_channel*, ibv_cq*) noexcept;
};

/// @brief Construct a borrowed view; no device access, lease or reference is acquired here.
[[nodiscard]] inline BorrowedRDMACompletion borrow_rdma_completion(ibv_comp_channel* channel,
                                                                   ibv_cq* cq) noexcept {
  return {channel, cq};
}

/// @brief Finite native completion-event retrieval and acknowledgment batch bound.
struct RDMACompletionOptions {
  std::uint32_t acknowledgement_batch_size{};  ///< Positive event bound; zero rejects.
};

/// @brief Essential completion-event adapter; Runtime never retrieves application CQEs.
/// @note Own the channel/CQ in an Operator or a typed run resource. Its lifecycle must preserve
/// both through observation shutdown. No other notification consumer may use that channel during a
/// run. The binding is neither copyable nor movable; declaration and binding belong to the
/// owning Operator's setup and active Arm callback, respectively.
class HOLOSCAN_RDMA_READINESS_EXPORT RDMACompletionBinding {
 public:
  explicit RDMACompletionBinding(RDMACompletionOptions options);
  RDMACompletionBinding(const RDMACompletionBinding&) = delete;
  RDMACompletionBinding& operator=(const RDMACompletionBinding&) = delete;
  /// @brief Declare this binding family for an existing finite-capacity DoorbellSource in setup.
  void declare(OperatorSpec&, DoorbellSource&);
  /// @brief Attach a borrowed pair in the Operator's Arm transaction, acquiring the exclusive
  /// notification-consumer lease. The library is loaded lazily here; missing libraries/symbols or
  /// builds without verbs headers report kNotSupported before observation.
  [[nodiscard]] LifecycleStatus bind(LifecycleContext&, BorrowedRDMACompletion) noexcept;

 private:
  RDMACompletionOptions options_;
  DoorbellSource* source_{};
  friend struct detail::RdmaBindingAccess;
};
}  // namespace holoscan::essential
