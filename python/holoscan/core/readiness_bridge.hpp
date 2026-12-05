/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <nanobind/nanobind.h>
#include <cstddef>
#include <cstdint>
#include <holoscan/core/lifecycle.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/resource_selector.hpp>
#include <holoscan/core/source_selector.hpp>
#include <holoscan/python/bridge_capsule.hpp>
#include <memory>

namespace holoscan::python {
// SDK-private capsule shared only by extensions from this build. No Python wrapper ABI is exported,
// and Core never loads Essential. Visitors preserve the checked callback borrow for the entire
// call.
// Keep the prefix, attribute, and capsule identity on one family-version source.
#define HOLOSCAN_PYTHON_READINESS_BRIDGE_ABI 6
#define HOLOSCAN_PYTHON_BRIDGE_STRINGIFY_IMPL(value) #value
#define HOLOSCAN_PYTHON_BRIDGE_STRINGIFY(value) HOLOSCAN_PYTHON_BRIDGE_STRINGIFY_IMPL(value)
inline constexpr std::uint32_t kReadinessBridgeAbi = HOLOSCAN_PYTHON_READINESS_BRIDGE_ABI;
inline constexpr const char* kReadinessBridgeName =
    "holoscan._core.readiness.v" HOLOSCAN_PYTHON_BRIDGE_STRINGIFY(
        HOLOSCAN_PYTHON_READINESS_BRIDGE_ABI);
inline constexpr const char* kReadinessBridgeAttribute =
    "_readiness_bridge_v" HOLOSCAN_PYTHON_BRIDGE_STRINGIFY(HOLOSCAN_PYTHON_READINESS_BRIDGE_ABI);
#undef HOLOSCAN_PYTHON_BRIDGE_STRINGIFY
#undef HOLOSCAN_PYTHON_BRIDGE_STRINGIFY_IMPL
#undef HOLOSCAN_PYTHON_READINESS_BRIDGE_ABI
struct ReadinessBridge {
  std::uint32_t abi_version;
  std::size_t size;
  const char* sdk_version;
  const char* compatibility_id;
  using SpecVisitor = void (*)(void*, OperatorSpec&);
  using LifecycleVisitor = void (*)(void*, LifecycleContext&);
  void (*with_spec)(nanobind::handle, void*, SpecVisitor);
  void (*with_lifecycle)(nanobind::handle, void*, LifecycleVisitor);
  ReadableSource& (*readable)(nanobind::handle);
  NotificationSource& (*notification)(nanobind::handle);
  DoorbellSource& (*doorbell)(nanobind::handle);
  std::shared_ptr<const holoscan::detail::SourceSelection> (*selection)(nanobind::handle);
  std::shared_ptr<const holoscan::detail::ResourceSelection> (*resource_selection)(
      nanobind::handle);
  std::shared_ptr<NativeResource> (*resource_owner)(nanobind::handle, nanobind::handle);
  using ResourceFdAccessor = int (*)(const NativeResource&) noexcept;
  ResourceFdAccessor (*resource_fd)(nanobind::handle);
  using GroupedReadableVisitor = void (*)(void*, OperatorSpec&, ReadableSource&, std::string_view,
                                          const void*, const std::type_info&, ResourceFdAccessor);
  void (*with_grouped_readable)(nanobind::handle, nanobind::handle, nanobind::handle, void*,
                                GroupedReadableVisitor);
};
inline constexpr detail::BridgeIdentity kReadinessBridgeIdentity{
    kReadinessBridgeAbi,
    "holoscan._core",
    kReadinessBridgeAttribute,
    kReadinessBridgeName,
    "READINESS_BRIDGE_INVALID: requires a complete bridge from the matching SDK and Python binding "
    "build"};
inline bool readiness_bridge_complete(const ReadinessBridge& table) noexcept {
  return table.with_spec != nullptr && table.with_lifecycle != nullptr &&
         table.readable != nullptr && table.notification != nullptr && table.doorbell != nullptr &&
         table.selection != nullptr && table.resource_selection != nullptr &&
         table.resource_owner != nullptr && table.resource_fd != nullptr &&
         table.with_grouped_readable != nullptr;
}
void visit_readiness_spec(nanobind::handle, void*, ReadinessBridge::SpecVisitor);
void visit_readiness_lifecycle(nanobind::handle, void*, ReadinessBridge::LifecycleVisitor);
void visit_grouped_readable(nanobind::handle, nanobind::handle, nanobind::handle, void*,
                            ReadinessBridge::GroupedReadableVisitor);
}  // namespace holoscan::python
