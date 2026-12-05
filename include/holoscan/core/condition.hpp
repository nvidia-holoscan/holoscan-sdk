/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <atomic>
#include <chrono>
#include <concepts>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <typeinfo>
#include <utility>

#include <holoscan/holoscan_core_export.h>
#include <holoscan/core/condition_types.hpp>
#include <holoscan/core/errors.hpp>
#include <holoscan/core/expected.hpp>
#include <holoscan/core/resource.hpp>
#include <holoscan/time/clock_registry.hpp>
#include <memory>

namespace holoscan {

class OperatorBase;
class ConditionSelector;

/// @brief Retain a typed CUDA readiness kernel without launching it.
/// The application owns the device data read by the kernel and keeps it valid until GPU work
/// and external DMA have stopped. Runtime supplies only the result argument.
struct CUDAConditionBinding {
  CUDAConditionKernel kernel{};  ///< CUDA entry point with the exact result-only signature.
};

/// @brief Bind a CUDA readiness kernel for use with condition() and OnCondition.
/// @param kernel Non-blocking CUDA kernel; Runtime initializes its result before every check.
/// @return Cold typed kernel binding. Null entry points are rejected by condition().
[[nodiscard]] inline CUDAConditionBinding bind_condition(CUDAConditionKernel kernel) noexcept {
  return {kernel};
}
namespace authoring {
class OpaqueOperatorRef;
}  // namespace authoring
namespace detail {
struct ConditionBindingAccess;
}  // namespace detail

/// @brief Share a native Boolean status between application control and Condition observation.
///
/// This Core value owns its state. Copies keep the same state alive independently of the original
/// wrapper. Writes are status updates, not counted notifications: sampling can miss a short pulse,
/// and repeated writes of true do not represent separate events. No Python evaluator is involved.
class ConditionFlag {
 public:
  /// @brief Create native state with an explicitly selected initial value.
  /// @param initial Initial sampled status.
  explicit ConditionFlag(bool initial) : state_(std::make_shared<std::atomic_bool>(initial)) {}

  /// @brief Retain the same native status as another flag.
  /// @param other Flag whose shared state is retained.
  ConditionFlag(const ConditionFlag& other) noexcept = default;

  /// @brief Replace this flag's state with another flag's retained state.
  /// @param other Flag whose state will be shared.
  /// @return This flag.
  ConditionFlag& operator=(const ConditionFlag& other) noexcept = default;

  /// @brief Release this reference to the native state.
  ~ConditionFlag() = default;

  /// @brief Acquire the current native status.
  /// @return The latest value visible to this read.
  [[nodiscard]] bool get() const noexcept { return state_->load(std::memory_order_acquire); }

  /// @brief Publish a new native status with release ordering.
  /// @param value Status to publish; repeated equal values remain one status.
  void set(bool value) noexcept { state_->store(value, std::memory_order_release); }

 private:
  std::shared_ptr<std::atomic_bool> state_;
  friend struct detail::ConditionBindingAccess;
};

namespace detail {
// Installed implementation machinery for the closed native member binding templates. Applications
// use condition(), never instantiate a provider or register an arbitrary callback.
struct ConditionEvaluatorStorage {
  virtual ~ConditionEvaluatorStorage() = default;
  [[nodiscard]] virtual void* receiver(OperatorBase&) const noexcept { return nullptr; }
  [[nodiscard]] virtual void* receiver(NativeResource&) const noexcept { return nullptr; }
  [[nodiscard]] virtual const ResourceSlotIdentity* resource_slot() const noexcept {
    return nullptr;
  }
  [[nodiscard]] virtual const std::type_info* resource_type() const noexcept { return nullptr; }
  [[nodiscard]] virtual std::string_view resource_type_name() const noexcept { return {}; }
  [[nodiscard]] virtual expected<bool, Error> invoke(void*) const noexcept = 0;
  [[nodiscard]] virtual bool matches(const ConditionEvaluatorStorage&) const noexcept = 0;
};
struct ConditionDescriptor;
template <typename Method>
struct ConditionMemberOwner;
template <typename Owner, typename Result>
struct ConditionMemberOwner<Result (Owner::*)() noexcept> {
  using type = Owner;
};
template <typename Owner, typename Result>
struct ConditionMemberOwner<Result (Owner::*)() const noexcept> {
  using type = Owner;
};
template <typename Object, typename Method>
concept NativeConditionMethod = requires {
  typename ConditionMemberOwner<Method>::type;
  requires std::derived_from<Object, typename ConditionMemberOwner<Method>::type>;
  requires std::is_nothrow_invocable_v<Method, Object&>;
  requires(std::same_as<std::invoke_result_t<Method, Object&>, bool> ||
           std::same_as<std::invoke_result_t<Method, Object&>, expected<bool, Error>>);
};
template <typename Object, typename Method>
struct ConditionMemberStorage final : ConditionEvaluatorStorage {
  explicit ConditionMemberStorage(Method value) : method(value) {}
  void* receiver(OperatorBase& value) const noexcept override {
    return dynamic_cast<Object*>(&value);
  }
  expected<bool, Error> invoke(void* value) const noexcept override {
    return std::invoke(method, *static_cast<Object*>(value));
  }
  bool matches(const ConditionEvaluatorStorage& other) const noexcept override {
    const auto* value = dynamic_cast<const ConditionMemberStorage*>(&other);
    return value && method == value->method;
  }
  Method method;
};
template <RegisteredNativeResource Object, typename Method>
struct ConditionResourceStorage final : ConditionEvaluatorStorage {
  ConditionResourceStorage(std::shared_ptr<const ResourceSlotIdentity> slot, Method value)
      : identity(std::move(slot)), method(value) {}
  void* receiver(NativeResource& value) const noexcept override {
    return dynamic_cast<Object*>(&value);
  }
  const ResourceSlotIdentity* resource_slot() const noexcept override { return identity.get(); }
  const std::type_info* resource_type() const noexcept override { return &typeid(Object); }
  std::string_view resource_type_name() const noexcept override {
    return ResourceTraits<Object>::name;
  }
  expected<bool, Error> invoke(void* value) const noexcept override {
    return std::invoke(method, *static_cast<Object*>(value));
  }
  bool matches(const ConditionEvaluatorStorage& other) const noexcept override {
    const auto* value = dynamic_cast<const ConditionResourceStorage*>(&other);
    return value && method == value->method;
  }
  std::shared_ptr<const ResourceSlotIdentity> identity;
  Method method;
};
}  // namespace detail

/// @brief Own an immutable native Condition descriptor, without a live receiver or flag.
class HOLOSCAN_CORE_EXPORT ConditionBinding {
 public:
  ConditionBinding() = default;
  [[nodiscard]] explicit operator bool() const noexcept { return descriptor_ != nullptr; }
  [[nodiscard]] std::string_view name() const noexcept;
  [[nodiscard]] ConditionOptions options() const noexcept;

 private:
  explicit ConditionBinding(std::shared_ptr<const detail::ConditionDescriptor> descriptor)
      : descriptor_(std::move(descriptor)) {}
  std::shared_ptr<const detail::ConditionDescriptor> descriptor_;
  friend struct detail::ConditionBindingAccess;
};

namespace detail {
/// @cond INTERNAL_GRAPH_BRIDGES
struct ConditionBindingAccess {
  [[nodiscard]] static HOLOSCAN_CORE_EXPORT ConditionSelector
  select(const authoring::OpaqueOperatorRef&, std::string_view);
  [[nodiscard]] static HOLOSCAN_CORE_EXPORT ConditionBinding
      member(std::string_view, ConditionOptions, std::shared_ptr<const ConditionEvaluatorStorage>);
  [[nodiscard]] static HOLOSCAN_CORE_EXPORT ConditionBinding cuda(std::string_view,
                                                                  ConditionOptions,
                                                                  CUDAConditionKernel);
  [[nodiscard]] static const std::shared_ptr<const ConditionDescriptor>& state(
      const ConditionBinding& value) noexcept {
    return value.descriptor_;
  }
  [[nodiscard]] static const std::shared_ptr<std::atomic_bool>& state(
      const ConditionFlag& value) noexcept {
    return value.state_;
  }
};
/// @endcond
}  // namespace detail

/// @brief Declare a named CUDA-kernel readiness check.
/// @param name Operator-local identity; fresh runs resolve the kernel through the Operator factory.
/// @param binding Typed CUDA kernel binding from bind_condition().
/// @param options Sampling policy. CUDA requires a zero invocation budget, the default overrun
/// threshold and level-triggered firing. A poll period selects host-driven observation.
/// @return Cold binding. Composition does not launch the kernel or retain device allocations.
/// @throws RuntimeError with kInvalidArgument for a null kernel.
[[nodiscard]] HOLOSCAN_CORE_EXPORT ConditionBinding condition(std::string_view name,
                                                              CUDAConditionBinding binding,
                                                              ConditionOptions options = {});

/// @brief Make a native Operator Condition from an exact zero-argument noexcept member.
/// @param name Operator-local identity, copied into the immutable declaration.
/// @param method Native bool or expected<bool, Error> member; no live receiver is retained.
/// @param options Explicit sampling and wall-time invocation bounds.
/// @return Owning cold binding; Runtime safely casts each fresh Operator to the member's owner.
/// @throws RuntimeError with kInvalidArgument when the member pointer is null.
/// @note Public unambiguous inherited members, including plain native mixins, are supported.
/// Cold validation rejects a receiver that cannot be safely cast to the member's owner. Exact
/// native member identity is checked during replay.
template <typename Method>
  requires requires {
    typename detail::ConditionMemberOwner<Method>::type;
  } && detail::NativeConditionMethod<typename detail::ConditionMemberOwner<Method>::type, Method>
[[nodiscard]] ConditionBinding condition(std::string_view name, Method method,
                                         ConditionOptions options) {
  if (method == nullptr) {
    throw RuntimeError{Error{ErrorCode::kInvalidArgument, "CONDITION_MEMBER_REQUIRED"}};
  }
  using Object = typename detail::ConditionMemberOwner<Method>::type;
  return detail::ConditionBindingAccess::member(
      name,
      options,
      std::make_shared<const detail::ConditionMemberStorage<Object, Method>>(method));
}

/// @brief Make a native Condition on the authoritative owner of a declared resource slot.
/// @param name Operator-local identity, copied into the immutable declaration.
/// @param slot Exact per-instance typed declaration; no live resource owner is retained.
/// @param method Native bool or expected<bool, Error> member, including an invocable base member.
/// @param options Explicit sampling and wall-time invocation bounds.
/// @return Owning cold binding, safely rebound to the admitted resource on the consuming thread.
/// @throws RuntimeError with kInvalidArgument when the member pointer is null.
template <RegisteredNativeResource Object, typename Method>
  requires detail::NativeConditionMethod<Object, Method>
[[nodiscard]] ConditionBinding condition(std::string_view name, const ResourceSlot<Object>& slot,
                                         Method method, ConditionOptions options) {
  if (method == nullptr) {
    throw RuntimeError{Error{ErrorCode::kInvalidArgument, "CONDITION_MEMBER_REQUIRED"}};
  }
  return detail::ConditionBindingAccess::member(
      name,
      options,
      std::make_shared<const detail::ConditionResourceStorage<Object, Method>>(
          detail::ResourceSlotAccess::identity(slot), method));
}

/// @brief Declare a named native flag requirement; attach its live state through RunBindings.
[[nodiscard]] HOLOSCAN_CORE_EXPORT ConditionBinding condition_flag(std::string_view name,
                                                                   ConditionOptions options);

/// @brief Trigger from a native Condition, always with an explicit firing mode.
struct OnCondition {
  OnCondition(ConditionBinding value, ConditionFiring mode, ClockKey source_clock = {})
      : condition(std::move(value)), firing(mode), clock(std::move(source_clock)) {}
  ConditionBinding condition;  ///< Owning cold binding.
  ConditionFiring firing;      ///< Required mode, independent of placement.
  ClockKey clock;              ///< Source timestamp clock; sampling uses monotonic time.
};

}  // namespace holoscan
