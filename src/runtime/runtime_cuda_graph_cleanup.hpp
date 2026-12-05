/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <memory>
#include <optional>
#include <utility>

#include <holoscan/core/errors.hpp>
#include <holoscan/core/expected.hpp>
#include <holoscan/core/graph_ids.hpp>

namespace holoscan::detail {

// Select the cold cleanup fence independently of native CUDA handles. A GPU-resident partition
// has no external connections and cannot restart. Preserve host-driven dependency fences while
// leaving another partition's persistent graph live. An empty owner denotes terminal shutdown.
template <typename Regions, typename Fence>
[[nodiscard]] expected<void, Error> quiesce_cuda_graph_regions(
    Regions& regions, std::optional<VertexId> cleanup_owner, Fence&& fence) noexcept {
  std::optional<Error> failure;
  for (auto& region : regions) {
    if (region.gpu_resident && cleanup_owner &&
        std::ranges::none_of(
            region.members, [&](const auto* member) { return member->vertex == *cleanup_owner; })) {
      continue;
    }
    if (!region.submitted_work) {
      continue;
    }
    auto synchronized = fence(region);
    if (!synchronized) {
      if (!failure) {
        failure.emplace(std::move(synchronized.error()));
      }
      // Terminal teardown must attempt every region. Owner-scoped cleanup retains its original
      // first-failure behavior because later host fences may depend on the failed owner.
      if (cleanup_owner) {
        break;
      }
    } else {
      region.submitted_work = false;
    }
  }
  return failure ? expected<void, Error>{make_unexpected(std::move(*failure))}
                 : expected<void, Error>{};
}

// A failed standalone proof must detach borrowed session state and retain the complete owner.
// The caller has already established that persistent work was submitted.
template <typename Owner, typename Quiesce, typename Detach>
void retain_unproven_cuda_graph_owner(std::unique_ptr<Owner>& owner, Quiesce&& quiesce,
                                      Detach&& detach) noexcept {
  if (!quiesce()) {
    detach();
    static_cast<void>(owner.release());
  }
}

// Publish stop before any operation that can fail. Proof is attempted even after readiness
// retirement fails, while the first owning error retains precedence for quarantine.
template <typename Stop, typename Retire, typename Quiesce>
[[nodiscard]] expected<void, Error> terminal_cuda_graph_fence(
    Stop&& stop, Retire&& retire, Quiesce&& quiesce,
    std::optional<Error>* secondary = nullptr) noexcept {
  stop();
  auto retired = retire();
  auto fenced = quiesce();
  if (!retired) {
    if (!fenced && secondary) {
      secondary->emplace(std::move(fenced.error()));
    }
    return retired;
  }
  return fenced;
}

}  // namespace holoscan::detail
