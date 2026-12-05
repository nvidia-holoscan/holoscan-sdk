/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <limits>
#include <optional>
#include <span>

#include <dlpack/dlpack.h>

namespace holoscan::ops::detail {

/// The outcome of measuring one model output's byte span from its element type and dimensions.
struct OutputByteSpan {
  std::optional<std::uint64_t> bytes;  ///< The span, or none when an extent is open.
  bool overflows{};                    ///< The span exceeds what 64 bits count.
};

/// Measure the bytes one model output spans. A non-positive extent is open, as a dynamic model
/// reports it, so the span is unknown until the output is produced.
[[nodiscard]] inline OutputByteSpan output_byte_span(DLDataType dtype,
                                                     std::span<const std::int64_t> shape) noexcept {
  std::uint64_t bytes = (static_cast<std::uint64_t>(dtype.bits) * dtype.lanes + 7U) / 8U;
  bool overflows = false;
  for (const std::int64_t extent : shape) {
    if (extent <= 0) {
      return {};
    }
    const auto factor = static_cast<std::uint64_t>(extent);
    overflows = overflows || bytes > std::numeric_limits<std::uint64_t>::max() / factor;
    bytes = overflows ? bytes : bytes * factor;
  }
  return overflows ? OutputByteSpan{.overflows = true} : OutputByteSpan{.bytes = bytes};
}

}  // namespace holoscan::ops::detail
