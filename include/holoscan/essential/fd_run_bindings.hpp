/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <concepts>
#include <memory>
#include <utility>

#include <holoscan/holoscan_essential_export.h>
#include <holoscan/core/expected.hpp>
#include <holoscan/core/resource_selector.hpp>
#include <holoscan/core/run_bindings.hpp>
#include <holoscan/core/source_selector.hpp>
#include <holoscan/essential/fd_readiness.hpp>

namespace holoscan::essential {
namespace detail {
/// @cond INTERNAL_GRAPH_BRIDGES
[[nodiscard]] HOLOSCAN_ESSENTIAL_EXPORT expected<void, Error> stage_resource_fd(
    RunBindings&, std::shared_ptr<const holoscan::detail::ResourceSelection>,
    std::shared_ptr<NativeResource>, NativeResourceFdAccessor);
/// @endcond
}  // namespace detail

/// @brief Capture a close-on-exec duplicate immediately and stage it for one run.
/// @param bindings Unconsumed destination set.
/// @param source Exact typed source selection whose declaration permits an external attachment.
/// @param fd Caller-owned original, which is never closed or changed by the SDK.
/// @return Success after ownership is retained, or a typed failure with no partial staging.
/// @note The duplicate observes the same open file description. This function does not alter file
/// status flags, read data, arm observation, or acquire the resource used by compute.
[[nodiscard]] HOLOSCAN_ESSENTIAL_EXPORT expected<void, Error> bind_fd(
    RunBindings& bindings, const SourceSelector<ReadableSource>& source, BorrowedFD fd);

/// @brief Atomically stage a native owner and a duplicate derived from its registered FD accessor.
/// @note Only a declared resource/source group is accepted. Both entries roll back on failure.
template <RegisteredNativeResource T>
  requires requires(const T& owner) {
    { ResourceTraits<T>::readable_fd(owner) } noexcept -> std::same_as<int>;
  }
[[nodiscard]] expected<void, Error> bind_resource_fd(RunBindings& bindings,
                                                     ResourceSelector<T> resource,
                                                     std::shared_ptr<T> owner) {
  return detail::stage_resource_fd(
      bindings,
      holoscan::detail::ResourceSelectorAccess::state(resource),
      std::move(owner),
      [](const NativeResource& value) noexcept {
        return ResourceTraits<T>::readable_fd(dynamic_cast<const T&>(value));
      });
}

}  // namespace holoscan::essential
