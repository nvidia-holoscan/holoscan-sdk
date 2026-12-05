/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <nanobind/nanobind.h>
#include <memory>
#include <utility>

#include <holoscan/essential/fd_run_bindings.hpp>
#include "essential/fd_readiness_internal.hpp"
#include "module_name.hpp"
#include "native_operator.hpp"
#include "readiness_bridge.hpp"

namespace nb = nanobind;
namespace hs = holoscan;
namespace readiness = hs::essential;

void init_callback_readiness(nb::module_&);

namespace {
struct CapturedInput {
  int fd{};
  std::shared_ptr<void> owner;
};

CapturedInput convert_fd(nb::handle value) {
  nb::object descriptor;
  std::shared_ptr<void> owner;
  if (PyLong_Check(value.ptr()) && !PyBool_Check(value.ptr())) {
    descriptor = nb::borrow<nb::object>(value);
  } else {
    if (PyBool_Check(value.ptr())) {
      throw nb::type_error("FD_INTEGER_OR_FILENO_REQUIRED");
    }
    PyObject* attribute = PyObject_GetAttrString(value.ptr(), "fileno");
    if (attribute == nullptr) {
      if (PyErr_ExceptionMatches(PyExc_AttributeError) == 0) {
        throw nb::python_error{};
      }
      PyErr_Clear();
      throw nb::type_error("FD_INTEGER_OR_FILENO_REQUIRED");
    }
    const nb::object fileno = nb::steal<nb::object>(attribute);
    if (PyCallable_Check(fileno.ptr()) == 0) {
      throw nb::type_error("FD_INTEGER_OR_FILENO_REQUIRED");
    }
    // Inspect exactly once under the GIL. Observation only sees the immediately captured native FD.
    descriptor = fileno();
    owner = std::make_shared<hs::GilSafeObject>(value);
  }
  if (!PyLong_Check(descriptor.ptr()) || PyBool_Check(descriptor.ptr())) {
    throw nb::type_error("FD_FILENO_INTEGER_REQUIRED");
  }
  int fd{};
  if (!nb::try_cast(descriptor, fd)) {
    throw nb::type_error("FD_INTEGER_OUT_OF_RANGE");
  }
  return {fd, std::move(owner)};
}

void poison_failed_fd_conversion(
    const hs::python::detail::BridgeCapsule<hs::python::ReadinessBridge>& bridge,
    nb::handle context, readiness::FDReadinessBinding& binding) noexcept {
  try {
    bridge->with_lifecycle(context, &binding, [](void* state, hs::LifecycleContext& native) {
      auto& value = *static_cast<readiness::FDReadinessBinding*>(state);
      // Preserve Arm poisoning even if Python catches the conversion error.
      static_cast<void>(readiness::detail::FdReadinessAccess::bind(value, native, -1));
    });
  } catch (...) {
    // A now-expired context must not replace the initiating conversion error.
    return;
  }
}

}  // namespace

NB_MODULE(_readiness, module) {
  init_callback_readiness(module);
  hs::python::bind_enum_in_module<readiness::FDConsumptionPolicy>(
      module, "holoscan.readiness", "FDConsumptionPolicy")
      .value("NONBLOCKING_DESCRIPTOR", readiness::FDConsumptionPolicy::kNonblockingDescriptor)
      .value("NONBLOCKING_OPERATIONS", readiness::FDConsumptionPolicy::kNonblockingOperations);
  hs::python::bind_enum_in_module<readiness::FDHangupPolicy>(
      module, "holoscan.readiness", "FDHangupPolicy")
      .value("READABLE", readiness::FDHangupPolicy::kReadable)
      .value("FAIL", readiness::FDHangupPolicy::kFail);
  hs::python::bind_class_in_module<readiness::FDReadinessOptions>(
      module, "holoscan.readiness", "FDReadinessOptions")
      .def(nb::init<readiness::FDHangupPolicy, readiness::FDConsumptionPolicy>(),
           nb::kw_only(),
           nb::arg("hangup") = readiness::FDHangupPolicy::kReadable,
           nb::arg("consumption") = readiness::FDConsumptionPolicy::kNonblockingDescriptor)
      .def_rw("hangup", &readiness::FDReadinessOptions::hangup)
      .def_rw("consumption", &readiness::FDReadinessOptions::consumption);
  hs::python::bind_class_in_module<readiness::FDReadinessBinding>(
      module, "holoscan.readiness", "FDReadinessBinding")
      .def(nb::init<readiness::FDReadinessOptions>(),
           nb::arg("options") = readiness::FDReadinessOptions{})
      .def(
          "declare",
          [](readiness::FDReadinessBinding& self,
             nb::handle spec,
             nb::handle source,
             hs::BindingSupply supply) {
            hs::python::detail::BridgeCapsule<hs::python::ReadinessBridge> bridge;
            bridge.load(hs::python::kReadinessBridgeIdentity,
                        hs::python::readiness_bridge_complete);
            struct Declaration {
              readiness::FDReadinessBinding& binding;
              hs::ReadableSource& source;
              hs::BindingSupply supply;
            } declaration{self, bridge->readable(source), supply};
            bridge->with_spec(spec, &declaration, [](void* state, hs::OperatorSpec& native) {
              auto& value = *static_cast<Declaration*>(state);
              value.binding.declare(native, value.source, value.supply);
            });
          },
          nb::arg("spec"),
          nb::arg("source"),
          nb::kw_only(),
          nb::arg("supply") = hs::BindingSupply::kExternalRequired,
          nb::sig("def declare(self, spec: holoscan.OperatorSpec, source: holoscan.ReadableSource, "
                  "*, supply: holoscan.BindingSupply = holoscan.BindingSupply.EXTERNAL_REQUIRED) "
                  "-> None"))
      .def(
          "declare",
          [](readiness::FDReadinessBinding& self,
             nb::handle spec,
             nb::handle source,
             nb::handle resource) {
            hs::python::detail::BridgeCapsule<hs::python::ReadinessBridge> bridge;
            bridge.load(hs::python::kReadinessBridgeIdentity,
                        hs::python::readiness_bridge_complete);
            bridge->with_grouped_readable(
                spec,
                source,
                resource,
                &self,
                [](void* state,
                   hs::OperatorSpec& native,
                   hs::ReadableSource& ready,
                   std::string_view name,
                   const void* slot,
                   const std::type_info& type,
                   hs::python::ReadinessBridge::ResourceFdAccessor getter) {
                  readiness::detail::FdReadinessAccess::declare_resource(
                      *static_cast<readiness::FDReadinessBinding*>(state),
                      native,
                      ready,
                      name,
                      slot,
                      type,
                      getter);
                });
          },
          nb::arg("spec"),
          nb::arg("source"),
          nb::kw_only(),
          nb::arg("resource"),
          nb::sig("def declare(self, spec: holoscan.OperatorSpec, source: holoscan.ReadableSource, "
                  "*, resource: holoscan.ResourceSlot) -> None"))
      .def(
          "bind",
          [](readiness::FDReadinessBinding& self, nb::handle context, nb::handle fd) {
            hs::python::detail::BridgeCapsule<hs::python::ReadinessBridge> bridge;
            bridge.load(hs::python::kReadinessBridgeIdentity,
                        hs::python::readiness_bridge_complete);
            struct Attachment {
              readiness::FDReadinessBinding& binding;
              bool active{};
              CapturedInput input{};
            } attachment{self};
            bridge->with_lifecycle(
                context, &attachment, [](void* state, hs::LifecycleContext& native) {
                  auto& value = *static_cast<Attachment*>(state);
                  auto admitted =
                      readiness::detail::FdReadinessAccess::preflight(value.binding, native);
                  if (!admitted)
                    throw hs::RuntimeError{admitted.error()};
                  value.active = *admitted;
                });
            if (!attachment.active)
              return;
            try {
              // Attribute lookup, fileno and temporary decrefs may reenter the context.
              attachment.input = convert_fd(fd);
            } catch (...) {
              poison_failed_fd_conversion(bridge, context, attachment.binding);
              throw;
            }
            bridge->with_lifecycle(
                context, &attachment, [](void* state, hs::LifecycleContext& native) {
                  auto& value = *static_cast<Attachment*>(state);
                  // Revalidate before capture; retain an outer owner through borrowed cleanup.
                  auto result = readiness::detail::FdReadinessAccess::bind(
                      value.binding, native, value.input.fd, value.input.owner);
                  if (!result) {
                    throw hs::RuntimeError{result.error()};
                  }
                });
          },
          nb::arg("context"),
          nb::kw_only(),
          nb::arg("fd").none(),
          nb::sig("def bind(self, context: holoscan.lifecycle.LifecycleContext, *, "
                  "fd: int | holoscan.readiness.HasFileno) -> None"));
  hs::python::bind_functions_in_module(module, "holoscan.readiness", [&] {
    module.def(
        "bind_resource_fd",
        [](hs::RunBindings& bindings, nb::handle selector, nb::handle value) {
          hs::python::detail::BridgeCapsule<hs::python::ReadinessBridge> bridge;
          bridge.load(hs::python::kReadinessBridgeIdentity, hs::python::readiness_bridge_complete);
          auto selection = bridge->resource_selection(selector);
          auto owner = bridge->resource_owner(selector, value);
          const auto fd = bridge->resource_fd(selector);
          auto result = readiness::detail::stage_resource_fd(
              bindings, std::move(selection), std::move(owner), fd);
          if (!result)
            throw hs::RuntimeError{result.error()};
        },
        nb::arg("bindings"),
        nb::arg("resource"),
        nb::arg("owner"),
        nb::sig("def bind_resource_fd[T](bindings: holoscan.RunBindings, resource: "
                "holoscan.ResourceSelector[T], owner: T) -> None"));
    module.def(
        "bind_fd",
        [](hs::RunBindings& bindings, nb::handle source, nb::handle fd) {
          hs::python::detail::BridgeCapsule<hs::python::ReadinessBridge> bridge;
          bridge.load(hs::python::kReadinessBridgeIdentity, hs::python::readiness_bridge_complete);
          auto selection = bridge->selection(source);
          auto input = convert_fd(fd);
          auto result = readiness::detail::FdReadinessAccess::stage(
              bindings, std::move(selection), input.fd, std::move(input.owner));
          if (!result) {
            throw hs::RuntimeError{result.error()};
          }
        },
        nb::arg("bindings"),
        nb::arg("source"),
        nb::kw_only(),
        nb::arg("fd").none(),
        nb::sig("def bind_fd(bindings: holoscan.RunBindings, source: holoscan.SourceSelector, "
                "*, fd: int | holoscan.readiness.HasFileno) -> None"));
  });
}
