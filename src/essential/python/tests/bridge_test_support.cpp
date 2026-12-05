/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <nanobind/nanobind.h>
#include <nanobind/stl/string_view.h>

#include <atomic>
#include <memory>
#include <stdexcept>
#include <string_view>

#include <holoscan/python/callback_binding.hpp>
#include <holoscan/python/rdma_binding.hpp>
#include <holoscan/python/resource_binding.hpp>

#include "bridge_resource.hpp"
#include "readiness_bridge.hpp"

bool bridge_test_gil_held() noexcept;

namespace nb = nanobind;
namespace hs = holoscan;
namespace py = holoscan::python;
namespace {
struct Counts {
  std::atomic<unsigned> callbacks{};
  std::atomic<unsigned> destroyed{};
  std::atomic<unsigned> destroyed_without_gil{};
};
Counts& counts() noexcept {
  static constinit Counts value{};
  return value;
}

template <typename T>
[[noreturn]] T callback_entered() {
  ++counts().callbacks;
  throw std::runtime_error("BRIDGE_TEST_CALLBACK_ENTERED");
}

py::ReadinessBridge readiness_table() {
  return {
      py::kReadinessBridgeAbi,
      sizeof(py::ReadinessBridge),
      py::kBindingServicesSdkVersion,
      py::kBindingServicesCompatibility,
      [](nb::handle, void*, py::ReadinessBridge::SpecVisitor) { callback_entered<void>(); },
      [](nb::handle probe, void*, py::ReadinessBridge::LifecycleVisitor) {
        ++counts().callbacks;
        nb::borrow<nb::object>(probe)();
      },
      [](nb::handle) -> hs::ReadableSource& { return callback_entered<hs::ReadableSource&>(); },
      [](nb::handle) -> hs::NotificationSource& {
        return callback_entered<hs::NotificationSource&>();
      },
      [](nb::handle) -> hs::DoorbellSource& { return callback_entered<hs::DoorbellSource&>(); },
      [](nb::handle) {
        return callback_entered<std::shared_ptr<const hs::detail::SourceSelection>>();
      },
      [](nb::handle) {
        return callback_entered<std::shared_ptr<const hs::detail::ResourceSelection>>();
      },
      [](nb::handle, nb::handle) {
        return callback_entered<std::shared_ptr<hs::NativeResource>>();
      },
      [](nb::handle) { return callback_entered<py::ReadinessBridge::ResourceFdAccessor>(); },
      [](nb::handle, nb::handle, nb::handle, void*, py::ReadinessBridge::GroupedReadableVisitor) {
        callback_entered<void>();
      }};
}
py::detail::CallbackPythonBridge callback_table() {
  return {py::detail::kCallbackBridgeAbi,
          sizeof(py::detail::CallbackPythonBridge),
          py::kBindingServicesSdkVersion,
          py::kBindingServicesCompatibility,
          [](hs::essential::CallbackRegistration&&) -> nb::object {
            ++counts().callbacks;
            return nb::none();
          },
          [](nb::handle probe) -> hs::essential::CallbackEmitter {
            ++counts().callbacks;
            if (PyCallable_Check(probe.ptr()) != 0)
              nb::borrow<nb::object>(probe)();
            throw std::runtime_error("BRIDGE_TEST_CALLBACK_ENTERED");
          }};
}
py::detail::RdmaPythonBridge rdma_table() {
  return {py::detail::kRdmaBridgeAbi,
          sizeof(py::detail::RdmaPythonBridge),
          py::kBindingServicesSdkVersion,
          py::kBindingServicesCompatibility,
          [](const std::shared_ptr<void>&, hs::essential::BorrowedRDMACompletion) -> nb::object {
            ++counts().callbacks;
            return nb::none();
          }};
}
py::detail::ResourceConditionBridge condition_table() {
  return {py::detail::kResourceConditionBridgeAbi,
          sizeof(py::detail::ResourceConditionBridge),
          py::kBindingServicesSdkVersion,
          py::kBindingServicesCompatibility,
          [](nb::handle, const std::type_info&) { return callback_entered<const void*>(); }};
}

// Every negative has full backing storage. Names and prefix strings have static lifetime; a
// claimed short size never creates a physically short object or an invalid function address.
template <typename Table>
nb::object capsule(Table table, const char* name, std::string_view defect) {
  if (defect == "abi")
    ++table.abi_version;
  else if (defect == "small-size")
    --table.size;
  else if (defect == "large-size")
    ++table.size;
  else if (defect == "null-sdk")
    table.sdk_version = nullptr;
  else if (defect == "sdk")
    table.sdk_version = "different-sdk";
  else if (defect == "null-build")
    table.compatibility_id = nullptr;
  else if (defect == "build")
    table.compatibility_id = "different-build";
  else if (defect == "wrong-tag")
    name = "holoscan.test.wrong_bridge.v1";
  auto owner = std::make_unique<Table>(table);
  auto result = nb::steal<nb::object>(PyCapsule_New(owner.get(), name, [](PyObject* object) {
    auto retained = std::unique_ptr<Table>{static_cast<Table*>(PyCapsule_GetContext(object))};
    ++counts().destroyed;
    if (!bridge_test_gil_held())
      ++counts().destroyed_without_gil;
  }));
  if (!result.is_valid())
    throw nb::python_error{};
  if (PyCapsule_SetContext(result.ptr(), owner.get()) != 0)
    throw nb::python_error{};
  static_cast<void>(owner.release());
  return result;
}

nb::object make_readiness_capsule(std::string_view defect) {
  auto table = readiness_table();
  if (defect == "with_spec")
    table.with_spec = nullptr;
  else if (defect == "with_lifecycle")
    table.with_lifecycle = nullptr;
  else if (defect == "readable")
    table.readable = nullptr;
  else if (defect == "notification")
    table.notification = nullptr;
  else if (defect == "doorbell")
    table.doorbell = nullptr;
  else if (defect == "selection")
    table.selection = nullptr;
  else if (defect == "resource_selection")
    table.resource_selection = nullptr;
  else if (defect == "resource_owner")
    table.resource_owner = nullptr;
  else if (defect == "resource_fd")
    table.resource_fd = nullptr;
  else if (defect == "with_grouped_readable")
    table.with_grouped_readable = nullptr;
  return capsule(table,
                 defect == "old-tag" ? "holoscan._core.readiness.v5" : py::kReadinessBridgeName,
                 defect);
}
nb::object make_capsule(std::string_view family, std::string_view defect) {
  if (family == "readiness")
    return make_readiness_capsule(defect);
  if (family == "callback") {
    auto table = callback_table();
    if (defect == "registration")
      table.registration = nullptr;
    else if (defect == "emitter")
      table.emitter = nullptr;
    return capsule(
        table,
        defect == "old-tag" ? "holoscan.essential.callback.v1" : py::detail::kCallbackBridgeName,
        defect);
  }
  if (family == "rdma") {
    auto table = rdma_table();
    if (defect == "resource")
      table.resource = nullptr;
    return capsule(table,
                   defect == "old-tag" ? "holoscan.essential.rdma.v1" : py::detail::kRdmaBridgeName,
                   defect);
  }
  if (family == "condition") {
    auto table = condition_table();
    if (defect == "declared_slot")
      table.declared_slot = nullptr;
    return capsule(table,
                   defect == "old-tag" ? "holoscan.native_resource.condition.v1"
                                       : py::detail::kResourceConditionBridgeName,
                   defect);
  }
  throw nb::value_error("unknown fixture family");
}
using DeclaredSlot = const void* (*)(nb::handle, const std::type_info&);
DeclaredSlot& declared_slot_callback() noexcept {
  static constinit DeclaredSlot value{};
  return value;
}
}  // namespace

NB_MODULE(_bridge_test_support, module) {
  auto resource = nb::class_<py::test::BridgeResource>(module, "BridgeResource").def(nb::init<>());
  py::register_resource_type<py::test::BridgeResource>(resource);
  module.def("condition", [](nb::handle slot, std::string_view name, hs::ConditionOptions options) {
    return py::resource_condition<py::test::BridgeResource>(
        slot, name, &py::test::BridgeResource::ready, options);
  });
  module.def("counted_condition_capsule", [] {
    py::detail::BridgeCapsule<py::detail::ResourceConditionBridge> bridge;
    bridge.load(py::detail::kResourceConditionBridgeIdentity,
                py::detail::resource_condition_bridge_complete);
    auto table = *bridge.operator->();
    declared_slot_callback() = table.declared_slot;
    table.declared_slot = [](nb::handle slot, const std::type_info& type) {
      ++counts().callbacks;
      return declared_slot_callback()(slot, type);
    };
    return capsule(table, py::detail::kResourceConditionBridgeName, "valid");
  });
  module.def("gil_probe_calibration", [] {
    const bool held = bridge_test_gil_held();
    bool released{};
    {
      const nb::gil_scoped_release release;
      released = bridge_test_gil_held();
    }
    return nb::make_tuple(held, released);
  });
  module.def("make_capsule", &make_capsule);
  module.def("reset_counts", [] {
    counts().callbacks = 0U;
    counts().destroyed = 0U;
    counts().destroyed_without_gil = 0U;
  });
  module.def("counts", [] {
    return nb::make_tuple(counts().callbacks.load(),
                          counts().destroyed.load(),
                          counts().destroyed_without_gil.load());
  });
  module.def("callback_emitter",
             [](nb::handle probe) { static_cast<void>(py::callback_emitter(probe)); });
  module.def("callback_registration",
             [] { return py::callback_registration(hs::essential::CallbackRegistration{}); });
  module.def("rdma_resource", [] {
    return py::rdma_completion_resource(std::make_shared<int>(0),
                                        hs::essential::borrow_rdma_completion(nullptr, nullptr));
  });
  module.def("load_twice", [](nb::handle between) {
    py::detail::BridgeCapsule<py::ReadinessBridge> bridge;
    bridge.load(py::kReadinessBridgeIdentity, py::readiness_bridge_complete);
    nb::borrow<nb::object>(between)();
    bridge.load(py::kReadinessBridgeIdentity, py::readiness_bridge_complete);
  });
}
