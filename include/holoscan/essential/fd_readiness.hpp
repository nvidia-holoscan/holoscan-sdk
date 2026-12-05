/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <holoscan/holoscan_essential_export.h>
#include <concepts>
#include <cstdint>
#include <holoscan/core/expected.hpp>
#include <holoscan/core/lifecycle_types.hpp>
#include <holoscan/core/readiness_binding.hpp>
#include <holoscan/core/resource.hpp>
#include <string_view>
#include <typeinfo>

namespace holoscan {
class LifecycleContext;
class OperatorSpec;
class ReadableSource;
}  // namespace holoscan

namespace holoscan::essential {
namespace detail {
struct FdReadinessAccess;
/// @cond INTERNAL_GRAPH_BRIDGES
using NativeResourceFdAccessor = int (*)(const NativeResource&) noexcept;
/// @endcond
}  // namespace detail

/// @brief Non-owning descriptor view. Constructing it does not duplicate or observe the descriptor.
/// @note Copying or moving the view copies only the descriptor value; it never extends ownership.
/// Keep the original valid until bind captures its duplicate, and synchronize concurrent close.
class BorrowedFD {
 public:
  BorrowedFD(const BorrowedFD&) noexcept = default;
  BorrowedFD& operator=(const BorrowedFD&) noexcept = default;

 private:
  explicit BorrowedFD(int value) noexcept : value_(value) {}
  int value_;
  friend class FDReadinessBinding;
  friend BorrowedFD borrow_fd(int fd) noexcept;
  friend struct detail::FdReadinessAccess;
};

/// @brief Make a typed borrowed view without taking ownership or accessing the device.
[[nodiscard]] inline BorrowedFD borrow_fd(int fd) noexcept {
  return BorrowedFD{fd};
}

/// @brief Choose how an observed descriptor hangup affects a readable source.
/// @note kFail gives observed failure precedence over pending work. It can cancel an admitted
/// activation before compute reads queued data, including when POLLIN and POLLHUP coexist.
/// Use kReadable when compute must drain a finite stream and consume EOF.
enum class FDHangupPolicy : std::uint8_t {
  kReadable = 0,  ///< Publish readability so compute can consume EOF.
  kFail = 1,      ///< Fail the source immediately, preempting pending data activations.
};

/// @brief Declare how every data consumption avoids waiting on descriptor readiness.
enum class FDConsumptionPolicy : std::uint8_t {
  kNonblockingDescriptor = 0,  ///< Require O_NONBLOCK at capture; keep it set during the run.
  kNonblockingOperations = 1,  ///< Require each consumption to be independently nonblocking.
};

/// @brief Cold FD observation policy; interest is readable data only.
struct FDReadinessOptions {
  FDHangupPolicy hangup{FDHangupPolicy::kReadable};  ///< Permit EOF consumption or fail the source.
  /// Default capture checks O_NONBLOCK without changing descriptor flags. The advanced policy
  /// permits a blocking descriptor only when every consumption independently avoids waiting,
  /// for example recv with MSG_DONTWAIT. Neither policy permits blocking compute or guarantees
  /// that unrelated work in compute is bounded. Readiness can become stale before consumption.
  FDConsumptionPolicy consumption{FDConsumptionPolicy::kNonblockingDescriptor};
};

/// @brief Declare one native readable observer owned by its Operator instance.
/// @note The binding is neither copyable nor movable. Declare it during setup and bind only in
/// its owner's live Arm callback; it supplies no cross-thread lifecycle authority.
class HOLOSCAN_ESSENTIAL_EXPORT FDReadinessBinding {
 public:
  explicit FDReadinessBinding(FDReadinessOptions options = {});
  FDReadinessBinding(const FDReadinessBinding&) = delete;
  FDReadinessBinding& operator=(const FDReadinessBinding&) = delete;

  /// @brief Associate this family with an already-declared readable source during setup.
  /// @param spec Active setup specification.
  /// @param source Stable source owned by the same Operator instance.
  /// @param supply External requirement or explicitly overridable Operator default.
  void declare(OperatorSpec& spec, ReadableSource& source,
               BindingSupply supply = BindingSupply::kExternalRequired);

  /// @brief Atomically declare a readable source coupled to an already-declared resource slot.
  /// @param spec Active setup specification containing the resource slot.
  /// @param source Stable source owned by this Operator.
  /// @param name Source name, copied into the declaration.
  /// @param resource Declared slot; its supply policy governs both owner and source.
  /// @note This records native metadata only; it never calls the registered FD getter. The
  /// registered type's ResourceTraits must be identical across matched-build provider DSOs.
  template <RegisteredNativeResource T>
    requires requires(const T& owner) {
      { ResourceTraits<T>::readable_fd(owner) } noexcept -> std::same_as<int>;
    }
  void declare(OperatorSpec& spec, ReadableSource& source, std::string_view name,
               ResourceSlot<T>& resource) {
    declare_resource_source(
        spec, source, name, &resource, typeid(T), [](const NativeResource& value) noexcept {
          return ResourceTraits<T>::readable_fd(dynamic_cast<const T&>(value));
        });
  }

  /// @brief Stage a captured duplicate in this Operator's active Arm transaction.
  /// @param context Current callback-scoped lifecycle context.
  /// @param fd Borrowed original; duplication happens immediately without changing status flags.
  /// @return kOk after staging, or kFatalFailure. Any failure poisons the active transaction even
  /// if the Operator ignores this return value. Successful callback return commits the attachment.
  [[nodiscard]] LifecycleStatus bind(LifecycleContext& context, BorrowedFD fd) noexcept;

 private:
  void declare_resource_source(OperatorSpec&, ReadableSource&, std::string_view, const void*,
                               const std::type_info&, detail::NativeResourceFdAccessor);
  FDReadinessOptions options_;
  ReadableSource* source_{};
  friend struct detail::FdReadinessAccess;
};

}  // namespace holoscan::essential
