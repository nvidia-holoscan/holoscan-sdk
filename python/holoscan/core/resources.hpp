/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <functional>
#include <holoscan/core/resource_selector.hpp>
#include <holoscan/python/resource_binding.hpp>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>
#include "callback_ownership.hpp"
#include "native_operator.hpp"

namespace holoscan {
using NativeResourceDescriptor = python::detail::NativeResourceDescriptor;
struct NativeResourceDefinition {
  std::string attribute_name;
  std::string name;
  const NativeResourceDescriptor* descriptor{};
  std::shared_ptr<PythonObjectState> provider;
};
struct NativeResourceState {
  std::shared_ptr<void> slot;
  bool declared{};
};
struct PyResourceSlot {
  std::string name;
  const NativeResourceDescriptor* descriptor{};
  GilSafeObject python_type;
  std::shared_ptr<NativeResourceState> state;
  [[nodiscard]] void* declared_slot() const;
};
struct PyResourceSelector {
  std::shared_ptr<const detail::ResourceSelection> selection;
  const NativeResourceDescriptor* descriptor{};
  GilSafeObject python_type;
  [[nodiscard]] const NativeResourceDescriptor& checked_descriptor() const;
};
struct PyResourceFactory {
  const NativeResourceDescriptor* descriptor{};
};
class NativeResourceDeclarations {
 public:
  explicit NativeResourceDeclarations(const std::vector<NativeResourceDefinition>&);
  [[nodiscard]] PyResourceSlot view(const std::string&) const;
  void declare(OperatorSpec&, const PyResourceSlot&, BindingSupply, const PyResourceFactory*);
  void associate(OperatorSpec&, const PyResourceSlot&, ReadableSource&);
  [[nodiscard]] const NativeResourceDescriptor& readable_descriptor(const PyResourceSlot&) const;

 private:
  struct Declaration {
    const NativeResourceDescriptor* descriptor{};
    std::shared_ptr<PythonObjectState> provider;
    std::shared_ptr<NativeResourceState> state;
  };
  [[nodiscard]] const Declaration& checked(const PyResourceSlot&) const;
  std::map<std::string, Declaration, std::less<>> slots_;
};
[[nodiscard]] std::optional<NativeResourceDefinition> native_resource_definition(
    nanobind::handle, std::string, PythonCallbackOwners&);
[[nodiscard]] const NativeResourceDeclarations& python_operator_resources(nanobind::handle);
[[nodiscard]] nanobind::object python_resource(LifecycleContext&, const PyResourceSlot&);
void init_resources(nanobind::module_&);
}  // namespace holoscan
