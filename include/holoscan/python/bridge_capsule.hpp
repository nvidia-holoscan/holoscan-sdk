/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>
#include <string_view>

#include <nanobind/nanobind.h>

#include <holoscan/python/binding_services_compatibility.hpp>

namespace holoscan::python::detail {
/// @cond INTERNAL_GRAPH_BRIDGES
struct BridgeIdentity {
  std::uint32_t abi_version;
  const char* module;
  const char* attribute;
  const char* capsule;
  const char* error;
};

// One cold call owns its exporter and exact capsule until all table use and native error cleanup
// finish. Resolve into the caller's existing holder so a validation exception cannot retire those
// owners before the caller's catch. A holder permits exactly one load attempt, including failed
// imports. Construct, resolve, and destroy with the GIL held.
template <typename Table>
class BridgeCapsule {
 public:
  BridgeCapsule() = default;
  BridgeCapsule(const BridgeCapsule&) = delete;
  BridgeCapsule& operator=(const BridgeCapsule&) = delete;

  void load(const BridgeIdentity& identity, bool (*has_callbacks)(const Table&) noexcept) {
    namespace nb = nanobind;
    if (load_attempted_)
      throw nb::type_error(identity.error);
    load_attempted_ = true;
    module_ = nb::module_::import_(identity.module);
    PyObject* attribute = PyObject_GetAttrString(module_.ptr(), identity.attribute);
    if (attribute == nullptr) {
      if (PyErr_ExceptionMatches(PyExc_AttributeError) == 0)
        throw nb::python_error{};
      PyErr_Clear();
      throw nb::type_error(identity.error);
    }
    capsule_ = nb::steal<nb::object>(attribute);
    if (PyCapsule_IsValid(capsule_.ptr(), identity.capsule) == 0)
      throw nb::type_error(identity.error);
    const auto* table =
        static_cast<const Table*>(PyCapsule_GetPointer(capsule_.ptr(), identity.capsule));
    // New family identity precedes layout access; size precedes all later prefix/tail fields.
    if (table == nullptr || table->abi_version != identity.abi_version)
      throw nb::type_error(identity.error);
    if (table->size != sizeof(Table))
      throw nb::type_error(identity.error);
    if (table->sdk_version == nullptr || table->compatibility_id == nullptr ||
        std::string_view(table->sdk_version) != kBindingServicesSdkVersion ||
        std::string_view(table->compatibility_id) != kBindingServicesCompatibility)
      throw nb::type_error(identity.error);
    if (!has_callbacks(*table))
      throw nb::type_error(identity.error);
    table_ = table;
  }

  [[nodiscard]] const Table* operator->() const noexcept { return table_; }

 private:
  // Declaration order keeps the exporter alive through exact-capsule destruction.
  nanobind::object module_;
  nanobind::object capsule_;
  const Table* table_{};
  bool load_attempted_{};
};
/// @endcond
}  // namespace holoscan::python::detail
