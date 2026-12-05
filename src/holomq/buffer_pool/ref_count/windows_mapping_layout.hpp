/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

namespace holomq::detail {

/// Private native-Windows backing format; not part of a serialized HoloMQ BufferHandle.
struct WindowsMappingHeader {
  std::uint64_t magic;
  std::uint32_t version;
  std::uint32_t reserved;
  std::uint64_t prefix_bytes;
  std::uint64_t payload_bytes;
};

inline constexpr std::uint64_t kWindowsMappingMagic = 0x48514D5153484D31ULL;
inline constexpr std::uint32_t kWindowsMappingVersion = 1U;

static_assert(sizeof(WindowsMappingHeader) == 32U);

/// Validate a single captured header against independent physical mapping bounds.
/// Return the publisher's logical size, never allocation padding. A peer able to remap the
/// object can change this private prefix; it does not create a same-user security boundary.
[[nodiscard]] inline std::optional<std::size_t> windows_mapping_logical_size(
    const WindowsMappingHeader& header, std::size_t physical_extent,
    std::size_t allocation_granularity) noexcept {
  if (header.magic != kWindowsMappingMagic || header.version != kWindowsMappingVersion ||
      header.reserved != 0U || allocation_granularity < sizeof(WindowsMappingHeader) ||
      header.prefix_bytes != allocation_granularity || header.payload_bytes == 0U ||
      header.payload_bytes > (std::numeric_limits<std::size_t>::max)() ||
      header.prefix_bytes > physical_extent ||
      header.payload_bytes > physical_extent - header.prefix_bytes) {
    return std::nullopt;
  }
  return static_cast<std::size_t>(header.payload_bytes);
}

}  // namespace holomq::detail
