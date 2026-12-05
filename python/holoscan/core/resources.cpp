/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "resources.hpp"

#include <nanobind/stl/string.h>
#include <array>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include "../../../src/channel/process_identity.hpp"
#include "core/operator_spec_compiler_access.hpp"
#include "core/resource_binding_internal.hpp"
#include "graph.hpp"
#include "module_name.hpp"
#include "session_reaper.hpp"

namespace holoscan {
namespace nb = nanobind;
namespace {
const NativeResourceDescriptor* resource_descriptor(nb::handle type) {
  PyObject* attribute = PyObject_GetAttrString(type.ptr(), python::detail::kResourceTypeAttribute);
  if (attribute == nullptr) {
    if (PyErr_ExceptionMatches(PyExc_AttributeError) == 0)
      throw nb::python_error{};
    PyErr_Clear();
    throw nb::type_error("RESOURCE_REGISTERED_NATIVE_TYPE_REQUIRED");
  }
  const nb::object value = nb::steal<nb::object>(attribute);
  if (!nb::isinstance<nb::capsule>(value))
    throw nb::type_error("RESOURCE_NATIVE_TYPE_REQUIRED");
  const auto* descriptor = static_cast<const NativeResourceDescriptor*>(
      nb::cast<nb::capsule>(value).data(python::detail::kResourceTypeCapsule));
  // The prefix is the only part read until the matched-build envelope is validated.
  if (descriptor == nullptr || descriptor->abi_version != python::detail::kNativeResourceAbi ||
      descriptor->size != sizeof(NativeResourceDescriptor) || descriptor->sdk_version == nullptr ||
      descriptor->compatibility_id == nullptr ||
      std::string_view(descriptor->sdk_version) != python::kBindingServicesSdkVersion ||
      std::string_view(descriptor->compatibility_id) != python::kBindingServicesCompatibility)
    throw nb::type_error("RESOURCE_PROVIDER_ABI_MISMATCH");
  if (descriptor->type == nullptr || descriptor->python_type == nullptr ||
      descriptor->make_slot == nullptr || descriptor->slot_identity == nullptr ||
      descriptor->accepts == nullptr || descriptor->associate == nullptr ||
      descriptor->external == nullptr || descriptor->retain == nullptr ||
      descriptor->wrap == nullptr || descriptor->name.empty())
    throw nb::type_error("RESOURCE_PROVIDER_DESCRIPTOR_INVALID");
  if (!type.is(descriptor->python_type())) {
    throw nb::type_error("RESOURCE_EXACT_NATIVE_TYPE_REQUIRED");
  }
  return descriptor;
}

nb::object supplier_for(nb::handle type, const NativeResourceDescriptor& descriptor) {
  if (!descriptor.factory)
    return nb::none();
  const auto reference = type.attr(python::detail::kResourceSupplierAttribute);
  if (PyWeakref_CheckRef(reference.ptr()) == 0)
    throw nb::type_error("RESOURCE_PROVIDER_SUPPLIER_INVALID");
  // Read the actual weak reference under the GIL, without invoking a Python __call__ override.
  const auto supplier = nb::borrow<nb::object>(PyWeakref_GetObject(reference.ptr()));
  if (supplier.is_none())
    throw RuntimeError{Error{ErrorCode::kNotReady, "RESOURCE_PROVIDER_RELEASED"}};
  if (PyModule_Check(supplier.ptr()) == 0)
    throw nb::type_error("RESOURCE_PROVIDER_SUPPLIER_INVALID");
  return supplier;
}

struct ProviderRetirement final : python::detail::RunSessionReaper::Retirement {
  PythonCallbackOwners owners;
  void request_stop() noexcept override {}
  void join() override {}
};
expected<std::shared_ptr<void>, Error> acquire_provider_pin(
    const std::shared_ptr<const void>& erased) noexcept {
  try {
    if (!nb::is_alive())
      return make_unexpected(Error{ErrorCode::kNotReady});
    const nb::gil_scoped_acquire gil;
    if (!gil.is_valid())
      return make_unexpected(Error{ErrorCode::kNotReady});
    auto state = std::const_pointer_cast<PythonObjectState>(
        std::static_pointer_cast<const PythonObjectState>(erased));
    static_cast<void>(state->value());
    auto& reaper = python::detail::RunSessionReaper::instance();
    auto ticket = std::make_unique<ProviderRetirement>();
    ticket->owners.reserve_objects(1);
    ticket->owners.adopt(state);
    const auto pid = channel_internal::current_process_identity();
    return std::shared_ptr<void>{
        ticket.release(), [&reaper, pid](void* value) noexcept {
          // A fork child has no parent Runtime/reaper worker. Preserve inherited ownership.
          if (channel_internal::current_process_identity() != pid)
            return;
          // Never DECREF on the Runtime worker or under a lifecycle/registry lock. enqueue's
          // allocation-failure policy retains the preallocated ticket rather than destroying it.
          reaper.enqueue(std::unique_ptr<python::detail::RunSessionReaper::Retirement>{
              static_cast<ProviderRetirement*>(value)});
        }};
  } catch (const RuntimeError& error) {
    return make_unexpected(Error{error.code()});
  } catch (...) {
    return make_unexpected(Error{ErrorCode::kResourceExhausted});
  }
}

template <typename T>
int resource_traverse(PyObject* self, visitproc visit, void* arg) {
  // NOLINTNEXTLINE(misc-const-correctness)
  Py_VISIT(Py_TYPE(self));
  if (nb::inst_ready(self)) {
    // Visit the actual ResourceSlot/Selector reference, not a duplicate sidecar reference.
    // NOLINTNEXTLINE(misc-const-correctness)
    Py_VISIT(nb::inst_ptr<T>(self)->python_type.ptr());
  }
  return 0;
}
template <typename T>
int resource_clear(PyObject* self) {
  if (nb::inst_ready(self)) {
    auto& value = *nb::inst_ptr<T>(self);
    auto owner = std::exchange(value.python_type, {});
    value.descriptor = nullptr;
    if constexpr (std::same_as<T, PyResourceSlot>)
      value.state.reset();
    else
      value.selection.reset();
  }
  return 0;
}
template <typename T>
const std::array<PyType_Slot, 3> resource_slots{{
    {Py_tp_traverse, reinterpret_cast<void*>(resource_traverse<T>)},
    {Py_tp_clear, reinterpret_cast<void*>(resource_clear<T>)},
    {0, nullptr},
}};
}  // namespace
const NativeResourceDescriptor& PyResourceSelector::checked_descriptor() const {
  if (!selection || descriptor == nullptr || !python_type)
    throw nb::type_error("RESOURCE_SELECTOR_CLEARED_OR_INVALID");
  return *descriptor;
}

void* PyResourceSlot::declared_slot() const {
  if (!state || !state->declared)
    throw RuntimeError{Error{ErrorCode::kNotReady, "RESOURCE_NOT_DECLARED"}};
  return state->slot.get();
}
NativeResourceDeclarations::NativeResourceDeclarations(
    const std::vector<NativeResourceDefinition>& definitions) {
  for (const auto& item : definitions) {
    auto state = std::make_shared<NativeResourceState>();
    state->slot = item.descriptor->make_slot();
    if (!slots_.emplace(item.name, Declaration{item.descriptor, item.provider, std::move(state)})
             .second)
      throw RuntimeError{Error{ErrorCode::kDuplicateName, "RESOURCE_SLOT_DUPLICATE"}};
  }
}
PyResourceSlot NativeResourceDeclarations::view(const std::string& name) const {
  const auto found = slots_.find(name);
  if (found == slots_.end())
    throw RuntimeError{Error{ErrorCode::kNotFound, "RESOURCE_SLOT_CHANGED"}};
  const auto& value = found->second;
  const auto tuple = nb::borrow<nb::tuple>(value.provider->value());
  return PyResourceSlot{name, value.descriptor, GilSafeObject{tuple[1]}, value.state};
}
const NativeResourceDeclarations::Declaration& NativeResourceDeclarations::checked(
    const PyResourceSlot& slot) const {
  const auto found = slots_.find(slot.name);
  if (found == slots_.end() || !slot.state || found->second.state != slot.state ||
      found->second.descriptor != slot.descriptor)
    throw RuntimeError{Error{ErrorCode::kInvalidArgument, "RESOURCE_OWNER_MISMATCH"}};
  return found->second;
}
void NativeResourceDeclarations::declare(OperatorSpec& spec, const PyResourceSlot& slot,
                                         BindingSupply supply, const PyResourceFactory* factory) {
  const auto& value = checked(slot);
  if (value.state->declared)
    throw RuntimeError{Error{ErrorCode::kDuplicateName, "RESOURCE_ALREADY_DECLARED"}};
  if (factory != nullptr && (factory->descriptor != value.descriptor || !value.descriptor->factory))
    throw RuntimeError{Error{ErrorCode::kIncompatible, "RESOURCE_FACTORY_TYPE_MISMATCH"}};
  auto provider = std::make_shared<const detail::ResourceProviderLifetime>(
      detail::ResourceProviderLifetime{value.provider, &acquire_provider_pin});
  detail::OperatorSpecCompilerAccess::declare_hosted_resource(
      spec,
      value.state->slot.get(),
      slot.name,
      value.descriptor->name,
      *value.descriptor->type,
      supply,
      value.descriptor->slot_identity(value.state->slot.get()),
      value.descriptor->accepts,
      factory != nullptr ? value.descriptor->factory : nullptr,
      std::move(provider));
  value.state->declared = true;
}
void NativeResourceDeclarations::associate(OperatorSpec& spec, const PyResourceSlot& slot,
                                           ReadableSource& source) {
  const auto& value = checked(slot);
  value.descriptor->associate(spec, slot.declared_slot(), source);
}
const NativeResourceDescriptor& NativeResourceDeclarations::readable_descriptor(
    const PyResourceSlot& slot) const {
  const auto& value = checked(slot);
  static_cast<void>(slot.declared_slot());
  if (value.descriptor->readable_fd == nullptr)
    throw RuntimeError{Error{ErrorCode::kIncompatible, "RESOURCE_FD_CAPABILITY_REQUIRED"}};
  return *value.descriptor;
}
std::optional<NativeResourceDefinition> native_resource_definition(nb::handle value,
                                                                   std::string attribute,
                                                                   PythonCallbackOwners& owners) {
  if (!nb::isinstance<PyResourceSlot>(value))
    return std::nullopt;
  const auto& slot = nb::cast<const PyResourceSlot&>(value);
  if (slot.state)
    throw RuntimeError{Error{ErrorCode::kInvalidArgument, "RESOURCE_BOUND_DESCRIPTOR_CAPTURE"}};
  if (slot.descriptor == nullptr || !slot.python_type)
    throw RuntimeError{Error{ErrorCode::kNotReady, "RESOURCE_DESCRIPTOR_RELEASED"}};
  const auto type = slot.python_type.borrow();
  const auto tuple = nb::make_tuple(supplier_for(type, *slot.descriptor), type);
  auto state = std::make_shared<PythonObjectState>(tuple);
  owners.reserve_objects(1);
  owners.adopt(state);
  return NativeResourceDefinition{
      std::move(attribute), slot.name, slot.descriptor, std::move(state)};
}
nb::object python_resource(LifecycleContext& context, const PyResourceSlot& slot) {
  auto owner = slot.descriptor->external(context, slot.declared_slot());
  if (!owner)
    throw RuntimeError{owner.error()};
  return *owner ? slot.descriptor->wrap(std::move(*owner)) : nb::none();
}
void init_resources(nb::module_& module) {
  static const python::detail::ResourceConditionBridge condition_bridge{
      python::detail::kResourceConditionBridgeAbi,
      sizeof(python::detail::ResourceConditionBridge),
      python::kBindingServicesSdkVersion,
      python::kBindingServicesCompatibility,
      [](nb::handle value, const std::type_info& type) -> const void* {
        if (!nb::isinstance<PyResourceSlot>(value))
          throw nb::type_error("RESOURCE_NATIVE_SLOT_REQUIRED");
        const auto& slot = nb::cast<const PyResourceSlot&>(value);
        if (slot.descriptor == nullptr || slot.descriptor->type == nullptr ||
            *slot.descriptor->type != type)
          throw nb::type_error("RESOURCE_SLOT_TYPE_MISMATCH");
        return slot.declared_slot();
      }};
  module.attr(python::detail::kResourceConditionBridgeAttribute) =
      nb::capsule(&condition_bridge, python::detail::kResourceConditionBridgeName);
  python::bind_class_in_module<PyResourceFactory>(module, "holoscan", "ResourceFactory")
      .def(
          "__init__",
          [](PyResourceFactory* self, nb::handle type) {
            const auto* descriptor = resource_descriptor(type);
            if (!descriptor->factory)
              throw nb::type_error("RESOURCE_NATIVE_FACTORY_REQUIRED");
            static_cast<void>(supplier_for(type, *descriptor));
            new (self) PyResourceFactory{descriptor};
          },
          nb::kw_only(),
          nb::arg("resource_type"));
  python::bind_class_in_module<PyResourceSlot>(
      module,
      "holoscan",
      "ResourceSlot",
      nb::is_generic(),
      nb::type_slots(resource_slots<PyResourceSlot>.data()))
      .def(
          "__init__",
          [](PyResourceSlot* self, std::string name, nb::handle type) {
            const auto* descriptor = resource_descriptor(type);
            new (self) PyResourceSlot{std::move(name), descriptor, GilSafeObject{type}, {}};
          },
          nb::arg("name"),
          nb::kw_only(),
          nb::arg("resource_type"))
      .def_prop_ro("name", [](const PyResourceSlot& self) { return self.name; })
      .def(
          "__get__",
          [](const PyResourceSlot& self, nb::handle instance, nb::handle) {
            return instance.is_none() ? self : python_operator_resources(instance).view(self.name);
          },
          nb::arg("instance").none(),
          nb::arg("owner"),
          nb::sig("def __get__(self, instance: holoscan.Operator | None, owner: type[object]) -> "
                  "typing.Self"));
  python::bind_class_in_module<PyResourceSelector>(
      module,
      "holoscan",
      "ResourceSelector",
      nb::is_generic(),
      nb::type_slots(resource_slots<PyResourceSelector>.data()))
      .def("__bool__", [](const PyResourceSelector& self) { return self.selection != nullptr; });
  python::bind_functions_in_module(module, "holoscan", [&] {
    module.def(
        "select_resource",
        [](nb::handle op, const std::string& name, nb::handle type) {
          const auto* descriptor = resource_descriptor(type);
          return PyResourceSelector{
              detail::ResourceSelectionHandleAccess::select(
                  python_operator_reference(op), name, descriptor->name, *descriptor->type),
              descriptor,
              GilSafeObject{type}};
        },
        nb::arg("op"),
        nb::arg("name"),
        nb::kw_only(),
        nb::arg("resource_type"),
        nb::sig("def select_resource[T](op: holoscan.Operator, name: str, *, resource_type: "
                "type[T]) -> holoscan.ResourceSelector[T]"));
    module.def(
        "bind_resource",
        [](RunBindings& bindings, const PyResourceSelector& selector, nb::handle owner) {
          auto result = detail::stage_resource(
              bindings, selector.selection, selector.checked_descriptor().retain(owner));
          if (!result)
            throw RuntimeError{result.error()};
        },
        nb::arg("bindings"),
        nb::arg("resource"),
        nb::arg("owner"),
        nb::sig("def bind_resource[T](bindings: holoscan.RunBindings, "
                "resource: holoscan.ResourceSelector[T], owner: T) -> None"));
  });
}
}  // namespace holoscan
