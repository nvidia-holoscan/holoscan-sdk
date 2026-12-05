/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "readiness.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "resources.hpp"

#include <holoscan/core/condition.hpp>
#include <holoscan/core/condition_selector.hpp>
#include <holoscan/core/readiness_binding.hpp>
#include <holoscan/core/run_bindings.hpp>

#include <nanobind/stl/string.h>

#include "../../../src/channel/process_identity.hpp"
#include "core/run_bindings_internal.hpp"
#include "graph.hpp"
#include "readiness_bridge.hpp"

#include "module_name.hpp"

namespace holoscan {

namespace nb = nanobind;

namespace {

template <typename Source>
void bind_source(nb::module_& module, const char* name) {
  using PythonSource = PyReadinessSource<Source>;
  python::bind_class_in_module<PythonSource>(module, "holoscan", name)
      .def(nb::init<std::string>(), nb::arg("name"))
      .def_prop_ro("name", &PythonSource::name)
      .def(
          "__get__",
          [](const PythonSource& self, nb::handle instance, nb::handle) {
            if (instance.is_none()) {
              return self;
            }
            return python_operator_readiness(instance).view<Source>(self.name());
          },
          nb::arg("instance").none(),
          nb::arg("owner"),
          nb::sig("def __get__(self, instance: holoscan.Operator | None, owner: type[object]) -> "
                  "typing.Self"));
}

}  // namespace

void require_notification_sender_owner(std::uint64_t owner_pid) {
  if (owner_pid != channel_internal::current_process_identity()) {
    throw RuntimeError{
        Error{ErrorCode::kInvalidArgument, "PYTHON_NOTIFICATION_SENDER_FORKED_PROCESS"}};
  }
}

void PyNotificationSender::post() const {
  require_notification_sender_owner(owner_pid_);
  auto result = sender_.post();
  if (!result) {
    throw RuntimeError{result.error()};
  }
}

NativeReadinessDeclarations::NativeReadinessDeclarations(
    const std::vector<NativeSourceDefinition>& definitions) {
  for (const auto& definition : definitions) {
    SourceState state;
    switch (definition.kind) {
      case ReadinessSourceKind::kReadable:
        state = std::make_shared<NativeSourceState<ReadableSource>>();
        break;
      case ReadinessSourceKind::kNotification:
        state = std::make_shared<NativeSourceState<NotificationSource>>();
        break;
      case ReadinessSourceKind::kDoorbell:
        state = std::make_shared<NativeSourceState<DoorbellSource>>();
        break;
      default:
        throw RuntimeError{Error{ErrorCode::kInvalidArgument, "SOURCE_DESCRIPTOR_KIND_INVALID"}};
    }
    if (!sources_.emplace(definition.name, std::move(state)).second) {
      throw RuntimeError{Error{ErrorCode::kDuplicateName, "SOURCE_NAME_DUPLICATE"}};
    }
  }
}

std::optional<NativeSourceDefinition> native_source_definition(nb::handle value,
                                                               std::string attribute_name) {
  const auto definition =
      [&]<typename Source>(ReadinessSourceKind kind) -> std::optional<NativeSourceDefinition> {
    if (!nb::isinstance<PyReadinessSource<Source>>(value)) {
      return std::nullopt;
    }
    const auto& descriptor = nb::cast<const PyReadinessSource<Source>&>(value);
    if (descriptor.bound()) {
      throw RuntimeError{Error{ErrorCode::kInvalidArgument, "SOURCE_BOUND_DESCRIPTOR_CAPTURE"}};
    }
    return NativeSourceDefinition{std::move(attribute_name), descriptor.name(), kind};
  };
  if (auto result = definition.operator()<ReadableSource>(ReadinessSourceKind::kReadable)) {
    return result;
  }
  if (auto result = definition.operator()<NotificationSource>(ReadinessSourceKind::kNotification)) {
    return result;
  }
  return definition.operator()<DoorbellSource>(ReadinessSourceKind::kDoorbell);
}

void init_readiness(nb::module_& module) {
  python::bind_class_in_module<RunBindings>(module, "holoscan", "RunBindings")
      .def(nb::init<>(), "Create one native, single-run attachment set.")
      .def("close",
           &detail::RunBindingsAccess::close,
           "Release unconsumed attachments. Transferred run state is unaffected.")
      .def(
          "__enter__",
          [](RunBindings& self) -> RunBindings& { return self; },
          nb::rv_policy::reference_internal)
      .def(
          "__exit__",
          [](RunBindings& self, nb::handle, nb::handle, nb::handle) {
            detail::RunBindingsAccess::close(self);
          },
          nb::arg("exc_type").none(),
          nb::arg("exc_value").none(),
          nb::arg("traceback").none());
  static const python::ReadinessBridge bridge{
      python::kReadinessBridgeAbi,
      sizeof(python::ReadinessBridge),
      python::kBindingServicesSdkVersion,
      python::kBindingServicesCompatibility,
      python::visit_readiness_spec,
      python::visit_readiness_lifecycle,
      [](nb::handle source) -> ReadableSource& {
        return nb::cast<const PyReadinessSource<ReadableSource>&>(source).native();
      },
      [](nb::handle source) -> NotificationSource& {
        return nb::cast<const PyReadinessSource<NotificationSource>&>(source).native();
      },
      [](nb::handle source) -> DoorbellSource& {
        return nb::cast<const PyReadinessSource<DoorbellSource>&>(source).native();
      },
      [](nb::handle source) { return nb::cast<const PySourceSelector&>(source).selection; },
      [](nb::handle selector) {
        const auto& value = nb::cast<const PyResourceSelector&>(selector);
        static_cast<void>(value.checked_descriptor());
        return value.selection;
      },
      [](nb::handle selector, nb::handle owner) {
        return nb::cast<const PyResourceSelector&>(selector).checked_descriptor().retain(owner);
      },
      [](nb::handle selector) {
        return nb::cast<const PyResourceSelector&>(selector).checked_descriptor().readable_fd;
      },
      python::visit_grouped_readable};
  module.attr(python::kReadinessBridgeAttribute) =
      nb::capsule(&bridge, python::kReadinessBridgeName);
  python::bind_enum_in_module<BindingSupply>(module, "holoscan", "BindingSupply")
      .value("EXTERNAL_REQUIRED", BindingSupply::kExternalRequired)
      .value("OPERATOR", BindingSupply::kOperator)
      .value("EXTERNAL_OR_OPERATOR_DEFAULT", BindingSupply::kExternalOrOperatorDefault);
  python::bind_enum_in_module<BindingOrigin>(module, "holoscan", "BindingOrigin")
      .value("EXTERNAL", BindingOrigin::kExternal)
      .value("OPERATOR", BindingOrigin::kOperator);
  bind_source<ReadableSource>(module, "ReadableSource");
  bind_source<NotificationSource>(module, "NotificationSource");
  bind_source<DoorbellSource>(module, "DoorbellSource");
  python::bind_class_in_module<PyNotificationSender>(
      module,
      "holoscan",
      "NotificationSender",
      "Native generation-bound notification authority acquired in an Arm callback.")
      .def("post",
           &PyNotificationSender::post,
           "Accept one counted notification or raise a typed error without accepting it. "
           "Returns None on success; credit remains occupied through activation retirement.");
  python::bind_class_in_module<PySourceSelector>(module, "holoscan", "SourceSelector")
      .def("__bool__", [](const PySourceSelector& self) { return self.selection != nullptr; });
  python::bind_functions_in_module(module, "holoscan", [&] {
    module.def(
        "select_source",
        [](nb::handle op, const std::string& name, nb::handle source_type) {
          ReadinessSourceKind kind{};
          if (source_type.is(nb::type<PyReadinessSource<ReadableSource>>())) {
            kind = ReadinessSourceKind::kReadable;
          } else if (source_type.is(nb::type<PyReadinessSource<NotificationSource>>())) {
            kind = ReadinessSourceKind::kNotification;
          } else if (source_type.is(nb::type<PyReadinessSource<DoorbellSource>>())) {
            kind = ReadinessSourceKind::kDoorbell;
          } else {
            throw nb::type_error("BINDING_SOURCE_TYPE_REQUIRED");
          }
          return PySourceSelector{detail::SourceSelectionHandleAccess::select(
              python_operator_reference(op), name, kind)};
        },
        nb::arg("op"),
        nb::arg("name"),
        nb::kw_only(),
        nb::arg("source_type"),
        nb::sig("def select_source(op: holoscan.Operator, name: str, *, "
                "source_type: type[holoscan.ReadableSource] | type[holoscan.NotificationSource] | "
                "type[holoscan.DoorbellSource]) -> holoscan.SourceSelector"));
  });
  python::bind_class_in_module<ConditionFlag>(
      module,
      "holoscan",
      "ConditionFlag",
      "Shared native Boolean status. Writes are sampled state, not counted notifications.")
      .def(nb::init<bool>(),
           nb::arg("initial").noconvert(),
           "Create native state with an explicit Boolean value.")
      .def("get", &ConditionFlag::get, "Read the native status with acquire ordering.")
      .def("set",
           &ConditionFlag::set,
           nb::arg("value").noconvert(),
           "Publish native status with release ordering; short pulses can be missed.");
  python::bind_class_in_module<ConditionSelector>(module, "holoscan", "ConditionSelector")
      .def("__bool__", [](const ConditionSelector& self) { return static_cast<bool>(self); });
  python::bind_functions_in_module(module, "holoscan", [&] {
    module.def(
        "select_condition",
        [](nb::handle op, const std::string& name) {
          return detail::ConditionBindingAccess::select(python_operator_reference(op), name);
        },
        nb::arg("op"),
        nb::arg("name"),
        nb::sig("def select_condition(op: holoscan.Operator, name: str) -> "
                "holoscan.ConditionSelector"));
    module.def(
        "bind_condition_flag",
        [](RunBindings& bindings, ConditionSelector selector, const ConditionFlag& flag) {
          auto result = bind_condition_flag(bindings, std::move(selector), flag);
          if (!result)
            throw RuntimeError{result.error()};
        },
        nb::arg("bindings"),
        nb::arg("condition"),
        nb::arg("flag"));
  });
}

}  // namespace holoscan
