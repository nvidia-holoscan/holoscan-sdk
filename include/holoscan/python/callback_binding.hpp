/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <nanobind/nanobind.h>
#include <cstddef>
#include <cstdint>
#include <utility>

#include <holoscan/essential/callback_readiness.hpp>
#include <holoscan/python/bridge_capsule.hpp>

namespace holoscan::python {
namespace detail {
/// @cond INTERNAL_GRAPH_BRIDGES
// Keep the prefix, attribute, and capsule identity on one family-version source.
#define HOLOSCAN_PYTHON_CALLBACK_BRIDGE_ABI 2
#define HOLOSCAN_PYTHON_BRIDGE_STRINGIFY_IMPL(value) #value
#define HOLOSCAN_PYTHON_BRIDGE_STRINGIFY(value) HOLOSCAN_PYTHON_BRIDGE_STRINGIFY_IMPL(value)
inline constexpr std::uint32_t kCallbackBridgeAbi = HOLOSCAN_PYTHON_CALLBACK_BRIDGE_ABI;
inline constexpr const char* kCallbackBridgeName =
    "holoscan.essential.callback.v" HOLOSCAN_PYTHON_BRIDGE_STRINGIFY(
        HOLOSCAN_PYTHON_CALLBACK_BRIDGE_ABI);
inline constexpr const char* kCallbackBridgeAttribute =
    "_callback_bridge_v" HOLOSCAN_PYTHON_BRIDGE_STRINGIFY(HOLOSCAN_PYTHON_CALLBACK_BRIDGE_ABI);
#undef HOLOSCAN_PYTHON_BRIDGE_STRINGIFY
#undef HOLOSCAN_PYTHON_BRIDGE_STRINGIFY_IMPL
#undef HOLOSCAN_PYTHON_CALLBACK_BRIDGE_ABI
struct CallbackPythonBridge {
  std::uint32_t abi_version;
  std::size_t size;
  const char* sdk_version;
  const char* compatibility_id;
  nanobind::object (*registration)(essential::CallbackRegistration&&);
  essential::CallbackEmitter (*emitter)(nanobind::handle);
};
inline constexpr BridgeIdentity kCallbackBridgeIdentity{
    kCallbackBridgeAbi,
    "holoscan.readiness._readiness",
    kCallbackBridgeAttribute,
    kCallbackBridgeName,
    "CALLBACK_BRIDGE_INVALID: requires a complete bridge from the matching SDK and Python binding "
    "build"};
inline bool callback_bridge_complete(const CallbackPythonBridge& table) noexcept {
  return table.registration != nullptr && table.emitter != nullptr;
}
/// @endcond
}  // namespace detail

/// @brief Move a native subscription into the typed Python registration wrapper.
/// @note Call with the GIL held. Unconsumed wrapper destruction releases the GIL before native
/// disconnect/drain. This helper accepts no Python teardown closure.
[[nodiscard]] inline nanobind::object callback_registration(
    essential::CallbackRegistration registration) {
  detail::BridgeCapsule<detail::CallbackPythonBridge> bridge;
  try {
    bridge.load(detail::kCallbackBridgeIdentity, detail::callback_bridge_complete);
    return bridge->registration(std::move(registration));
  } catch (...) {
    const nanobind::gil_scoped_release release;
    registration = essential::CallbackRegistration{};
    throw;
  }
}

/// @brief Obtain a typed native copy of a Python emitter for a provider's callback backend.
/// @note Call on the control path with the GIL held. The copy grants only its original generation.
[[nodiscard]] inline essential::CallbackEmitter callback_emitter(nanobind::handle value) {
  detail::BridgeCapsule<detail::CallbackPythonBridge> bridge;
  bridge.load(detail::kCallbackBridgeIdentity, detail::callback_bridge_complete);
  return bridge->emitter(value);
}
}  // namespace holoscan::python
