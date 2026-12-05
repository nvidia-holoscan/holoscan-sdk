/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <string_view>

namespace holoscan::detail {

/// Bound diagnostic text without splitting a UTF-8 code point at the byte limit.
[[nodiscard]] inline std::string_view bounded_diagnostic_text(std::string_view value,
                                                              std::size_t limit) noexcept {
  auto size = std::min(value.size(), limit);
  while (size < value.size() && size != 0U &&
         (static_cast<unsigned char>(value[size]) & 0xc0U) == 0x80U)
    --size;
  return value.substr(0U, size);
}

}  // namespace holoscan::detail
