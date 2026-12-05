/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <nanobind/nanobind.h>
#include <cstddef>
#include <cstdint>
#include <holoscan/essential/rdma_readiness.hpp>
#include <holoscan/python/bridge_capsule.hpp>
#include <memory>
#include <type_traits>
#include <utility>

namespace holoscan::python {
namespace detail {
/// @cond INTERNAL_GRAPH_BRIDGES
// Keep the prefix, attribute, and capsule identity on one family-version source.
#define HOLOSCAN_PYTHON_RDMA_BRIDGE_ABI 2
#define HOLOSCAN_PYTHON_BRIDGE_STRINGIFY_IMPL(value) #value
#define HOLOSCAN_PYTHON_BRIDGE_STRINGIFY(value) HOLOSCAN_PYTHON_BRIDGE_STRINGIFY_IMPL(value)
inline constexpr std::uint32_t kRdmaBridgeAbi = HOLOSCAN_PYTHON_RDMA_BRIDGE_ABI;
inline constexpr const char* kRdmaBridgeName =
    "holoscan.essential.rdma.v" HOLOSCAN_PYTHON_BRIDGE_STRINGIFY(HOLOSCAN_PYTHON_RDMA_BRIDGE_ABI);
inline constexpr const char* kRdmaBridgeAttribute =
    "_rdma_bridge_v" HOLOSCAN_PYTHON_BRIDGE_STRINGIFY(HOLOSCAN_PYTHON_RDMA_BRIDGE_ABI);
#undef HOLOSCAN_PYTHON_BRIDGE_STRINGIFY
#undef HOLOSCAN_PYTHON_BRIDGE_STRINGIFY_IMPL
#undef HOLOSCAN_PYTHON_RDMA_BRIDGE_ABI
struct RdmaPythonBridge {
  std::uint32_t abi_version;
  std::size_t size;
  const char* sdk_version;
  const char* compatibility_id;
  nanobind::object (*resource)(const std::shared_ptr<void>&, essential::BorrowedRDMACompletion);
};
inline constexpr BridgeIdentity kRdmaBridgeIdentity{
    kRdmaBridgeAbi,
    "holoscan.rdma_readiness._rdma_readiness",
    kRdmaBridgeAttribute,
    kRdmaBridgeName,
    "RDMA_BRIDGE_INVALID: requires a complete bridge from the matching SDK and Python binding "
    "build"};
inline bool rdma_bridge_complete(const RdmaPythonBridge& table) noexcept {
  return table.resource != nullptr;
}
/// @endcond
}  // namespace detail

/// @brief Retain a native owning provider as a typed Python RDMA completion resource.
/// @note Call with the GIL held. The provider must keep the borrowed channel/CQ stable through
/// native teardown and must not let another consumer retrieve completion events. Python receives
/// no pointer value, ctypes adapter, or arbitrary event evaluator. Native provider code remains
/// responsible for configuring the channel nonblocking and controlling producer lifetime. The
/// provider must retain its own DSO dependencies through native-owner destruction, including
/// before first bind and for independently held aliases. The SDK pin covers only its acquired
/// verbs library. After binding, the SDK retains its acquired verbs library through every
/// native-owner drop caused by the wrapper or attachment, including failed attachment cleanup.
template <typename T>
  requires(!std::is_void_v<T>)
[[nodiscard]] nanobind::object rdma_completion_resource(std::shared_ptr<T> owner,
                                                        essential::BorrowedRDMACompletion view) {
  namespace nb = nanobind;
  if (!owner)
    throw RuntimeError{Error{ErrorCode::kInvalidArgument, "RDMA_NATIVE_OWNER_REQUIRED"}};
  std::shared_ptr<void> retained = std::move(owner);
  detail::BridgeCapsule<detail::RdmaPythonBridge> bridge;
  try {
    bridge.load(detail::kRdmaBridgeIdentity, detail::rdma_bridge_complete);
    return bridge->resource(retained, view);
  } catch (...) {
    const nb::gil_scoped_release release;
    retained.reset();
    throw;
  }
}
}  // namespace holoscan::python
