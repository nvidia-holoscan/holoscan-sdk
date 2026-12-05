/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>
#include <typeinfo>
#include <utility>

#include <holoscan/core/condition.hpp>
#include <holoscan/core/hosted_parameter_snapshot.hpp>
#include <holoscan/core/lifecycle.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/resource.hpp>
#include <holoscan/python/binding_services_compatibility.hpp>
#include <holoscan/python/bridge_capsule.hpp>

namespace holoscan::python {
namespace detail {
/// @cond INTERNAL_GRAPH_BRIDGES
// Keep the prefix, attribute, and capsule identity on one family-version source.
#define HOLOSCAN_PYTHON_RESOURCECONDITION_BRIDGE_ABI 2
#define HOLOSCAN_PYTHON_BRIDGE_STRINGIFY_IMPL(value) #value
#define HOLOSCAN_PYTHON_BRIDGE_STRINGIFY(value) HOLOSCAN_PYTHON_BRIDGE_STRINGIFY_IMPL(value)
inline constexpr std::uint32_t kResourceConditionBridgeAbi =
    HOLOSCAN_PYTHON_RESOURCECONDITION_BRIDGE_ABI;
inline constexpr const char* kResourceConditionBridgeName =
    "holoscan.native_resource.condition.v" HOLOSCAN_PYTHON_BRIDGE_STRINGIFY(
        HOLOSCAN_PYTHON_RESOURCECONDITION_BRIDGE_ABI);
inline constexpr const char* kResourceConditionBridgeAttribute =
    "_resource_condition_bridge_v" HOLOSCAN_PYTHON_BRIDGE_STRINGIFY(
        HOLOSCAN_PYTHON_RESOURCECONDITION_BRIDGE_ABI);
#undef HOLOSCAN_PYTHON_BRIDGE_STRINGIFY
#undef HOLOSCAN_PYTHON_BRIDGE_STRINGIFY_IMPL
#undef HOLOSCAN_PYTHON_RESOURCECONDITION_BRIDGE_ABI
struct ResourceConditionBridge {
  std::uint32_t abi_version;
  std::size_t size;
  const char* sdk_version;
  const char* compatibility_id;
  const void* (*declared_slot)(nanobind::handle, const std::type_info&);
};
inline constexpr BridgeIdentity kResourceConditionBridgeIdentity{
    kResourceConditionBridgeAbi,
    "holoscan._core",
    kResourceConditionBridgeAttribute,
    kResourceConditionBridgeName,
    "RESOURCE_CONDITION_BRIDGE_INVALID: requires a complete bridge from the matching SDK and "
    "Python binding build"};
inline bool resource_condition_bridge_complete(const ResourceConditionBridge& table) noexcept {
  return table.declared_slot != nullptr;
}
inline constexpr const char* kResourceTypeAttribute = "_holoscan_native_resource_v3";
inline constexpr const char* kResourceTypeCapsule = "holoscan.native_resource.v3";
inline constexpr std::uint32_t kNativeResourceAbi = 3;
inline constexpr const char* kResourceSupplierAttribute = "_holoscan_native_resource_supplier";
struct NativeResourceDescriptor {
  std::uint32_t abi_version;
  std::size_t size;
  const char* sdk_version;
  const char* compatibility_id;
  std::string_view name;
  const std::type_info* type;
  nanobind::handle (*python_type)();
  std::shared_ptr<void> (*make_slot)();
  std::shared_ptr<holoscan::detail::ResourceSlotIdentity> (*slot_identity)(void*);
  bool (*accepts)(const NativeResource&) noexcept;
  void (*associate)(OperatorSpec&, void*, ReadableSource&);
  expected<std::shared_ptr<NativeResource>, Error> (*external)(LifecycleContext&, void*);
  std::shared_ptr<NativeResource> (*retain)(nanobind::handle);
  nanobind::object (*wrap)(std::shared_ptr<NativeResource>);
  using FdAccessor = int (*)(const NativeResource&) noexcept;
  FdAccessor readable_fd;  // Null for resources without a native readable descriptor.
  std::shared_ptr<const holoscan::detail::ResourceFactoryStorage> factory;
};
/// @endcond
}  // namespace detail

/// @brief Build a native resource member Condition from a checked Python ResourceSlot.
/// @tparam T Registered native resource type declared by the provider.
/// @param slot The per-Operator Python slot view, already declared by setup.
/// @param name Operator-local Condition name.
/// @param method Exact zero-argument noexcept native method; never a Python evaluator.
/// @param options Explicit native sampling bounds.
/// @note Providers call this in their own cold Python factory with the GIL held. The result
/// retains declaration identity, not a Python slot or a live resource. Runtime resolves the
/// admitted resource and evaluates entirely in native code on the consuming partition.
template <RegisteredNativeResource T, typename Method>
  requires holoscan::detail::NativeConditionMethod<T, Method>
[[nodiscard]] ConditionBinding resource_condition(nanobind::handle slot, std::string_view name,
                                                  Method method, ConditionOptions options) {
  detail::BridgeCapsule<detail::ResourceConditionBridge> bridge;
  bridge.load(detail::kResourceConditionBridgeIdentity, detail::resource_condition_bridge_complete);
  const auto* declared =
      static_cast<const ResourceSlot<T>*>(bridge->declared_slot(slot, typeid(T)));
  return condition(name, *declared, method, options);
}

/// @brief Read the current native factory's checked hosted Parameter view.
/// @param context Live lifecycle context supplied to the native create function.
/// @return Borrowed snapshot, null success for NoParams, or a typed invalid-context/type error.
/// @note Resolve fields from this snapshot on every invocation. Field tokens are snapshot-local;
/// never retain them across runs or phase-selected contexts. An empty HostedParameterSnapshot is
/// a nonnull snapshot with no schema, distinct from NoParams. Current hosted Python fields remain
/// compile-time or recompile-required; this helper grants no live mutation capability. Validate
/// required field presence, shape, width and range before I/O, including declared empty sequences.
/// This helper executes no Python code and does not acquire the GIL.
[[nodiscard]] inline expected<const HostedParameterSnapshot*, Error> resource_factory_params(
    const LifecycleContext& context) noexcept {
  return holoscan::detail::HostedResourceFactoryAccess::params(context);
}

namespace detail {
template <RegisteredNativeResource T>
NativeResourceDescriptor resource_descriptor(
    std::shared_ptr<const holoscan::detail::ResourceFactoryStorage> factory = {}) {
  namespace nb = nanobind;
  return NativeResourceDescriptor{
      kNativeResourceAbi,
      sizeof(NativeResourceDescriptor),
      kBindingServicesSdkVersion,
      kBindingServicesCompatibility,
      ResourceTraits<T>::name,
      &typeid(T),
      []() -> nb::handle { return nb::type<T>(); },
      []() -> std::shared_ptr<void> { return std::make_shared<ResourceSlot<T>>(); },
      [](void* slot) {
        return holoscan::detail::ResourceSlotAccess::identity(*static_cast<ResourceSlot<T>*>(slot));
      },
      [](const NativeResource& owner) noexcept {
        return dynamic_cast<const T*>(&owner) != nullptr;
      },
      [](OperatorSpec& spec, void* slot, ReadableSource& source) {
        spec.resource_source(*static_cast<ResourceSlot<T>*>(slot), source);
      },
      [](LifecycleContext& context,
         void* slot) -> expected<std::shared_ptr<NativeResource>, Error> {
        auto owner = context.resource(*static_cast<ResourceSlot<T>*>(slot));
        if (!owner)
          return make_unexpected(std::move(owner.error()));
        return std::shared_ptr<NativeResource>{std::move(*owner)};
      },
      [](nb::handle value) -> std::shared_ptr<NativeResource> {
        if (!nb::isinstance<T>(value))
          throw nb::type_error("RESOURCE_NATIVE_OWNER_REQUIRED");
        return nb::cast<std::shared_ptr<T>>(value);
      },
      [](std::shared_ptr<NativeResource> owner) -> nb::object {
        return nb::cast(std::static_pointer_cast<T>(std::move(owner)));
      },
      []() -> NativeResourceDescriptor::FdAccessor {
        if constexpr (requires(const T& value) {
                        { ResourceTraits<T>::readable_fd(value) } noexcept -> std::same_as<int>;
                      }) {
          return [](const NativeResource& owner) noexcept -> int {
            return ResourceTraits<T>::readable_fd(static_cast<const T&>(owner));
          };
        } else {
          return nullptr;
        }
      }(),
      std::move(factory)};
}
}  // namespace detail

/// @brief Register a bound native resource class without implicitly selecting any default.
/// @tparam T Exact registered C++ owner; validation and FD access remain native.
/// @param bound_type The nanobind class for T, owned by the declaring extension.
/// @note Call once during ordinary CPython extension initialization. The native descriptor has
/// static image lifetime and owns no Python references. This is not an unloadable-plugin API.
template <RegisteredNativeResource T>
void register_resource_type(nanobind::handle bound_type) {
  namespace nb = nanobind;
  if (!bound_type.is(nb::type<T>()))
    throw nb::type_error("RESOURCE_NATIVE_CLASS_REQUIRED");
  static const auto descriptor = detail::resource_descriptor<T>();
  bound_type.attr(detail::kResourceTypeAttribute) =
      nb::capsule(&descriptor, detail::kResourceTypeCapsule);
}

/// @brief Register one explicit native factory recipe for an exact resource type.
/// @param bound_type The canonical nanobind class for T.
/// @param factory Required native create, noexcept release, and Configure-through-Arm stage.
/// @param supplier_module Ordinary imported extension module supplying the native recipe.
/// @note Registration stores a weak supplier reference visible to Python GC. Each resource
/// declaration must explicitly select the recipe. Configuration belongs in declared Params;
/// current Python hosted Params are compile-time or recompile-required, without live mutation.
/// Neither the descriptor nor native factory captures Python objects or callbacks.
/// Core validates the matched SDK/build envelope before invoking descriptor functions. A live
/// declaration retains supplier/type ownership through execution and uncertain cleanup; successful
/// cleanup releases it through ordinary deferred interpreter retirement. The supported route is
/// normal CPython extension import, not manual image unloading or a general provider registration
/// SPI.
template <RegisteredNativeResource T>
void register_resource_type(nanobind::handle bound_type, ResourceFactory<T> factory,
                            nanobind::handle supplier_module) {
  namespace nb = nanobind;
  if (!bound_type.is(nb::type<T>()) || !PyModule_Check(supplier_module.ptr()))
    throw nb::type_error("RESOURCE_NATIVE_PROVIDER_REQUIRED");
  auto storage = std::make_shared<const holoscan::detail::ResourceFactoryStorageModel<T>>(factory);
  if (!storage->valid())
    throw RuntimeError{Error{ErrorCode::kInvalidArgument, "RESOURCE_FACTORY_INVALID"}};
  static const auto descriptor = detail::resource_descriptor<T>(storage);
  if (!descriptor.factory->matches(*storage))
    throw nb::type_error("RESOURCE_FACTORY_REGISTRATION_CHANGED");
  const auto supplier = nb::module_::import_("weakref").attr("ref")(supplier_module);
  bound_type.attr(detail::kResourceSupplierAttribute) = supplier;
  bound_type.attr(detail::kResourceTypeAttribute) =
      nb::capsule(&descriptor, detail::kResourceTypeCapsule);
}
}  // namespace holoscan::python
