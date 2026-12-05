/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <holomq/buffer_handle.hpp>

#include <cstdint>
#include <optional>

namespace holomq {

struct RefCountKey {
  std::uint64_t owner_pid{0U};
  std::uint32_t shm_ref_count_id{0U};
};

/// Builds a \ref RefCountKey from already-snapshotted wire fields (\c owner_pid, \c
/// shm_ref_count_id), rejecting either-zero as invalid. Prefer this over \ref ref_count_key when
/// the caller has already taken a local copy of the handle's wire data for validation: re-deriving
/// the key from a live \c BufferHandle a second time would re-read the same publisher-writable
/// memory the snapshot was meant to fix in place (TOCTOU).
[[nodiscard]] std::optional<RefCountKey> ref_count_key_from_ids(
    std::uint32_t owner_pid, std::uint32_t shm_ref_count_id) noexcept;

[[nodiscard]] std::optional<RefCountKey> ref_count_key(const BufferHandle& handle) noexcept;

}  // namespace holomq
