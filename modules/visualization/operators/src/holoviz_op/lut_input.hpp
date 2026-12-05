// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>

#include <cuda.h>
#include <fmt/format.h>

#include <holoscan/core/domain/tensor.hpp>
#include <holoscan/core/expected.hpp>
#include <holoscan/time/time_point.hpp>
#include <holoscan/visualization/holoviz_op.hpp>

#include "holoviz_op/backends/frame_data.hpp"
#include "holoviz_op/backends/lut_index_type.hpp"

namespace holoscan::visualization {

/// Why a LUT layer sample (an index mask or a color table) was not admitted. The operator logs a
/// rejection once per reason, so the reason must not depend on sample sizes.
enum class LutRejectReason : uint8_t {
  kResidency,    ///< The mask is not in CUDA device or managed memory.
  kElementType,  ///< The element type is not supported.
  kShape,        ///< The rank or the shape is not supported.
  kExtent,       ///< The extent is empty or larger than the declared maximum or capacity.
  kLayout,       ///< The memory layout is strided or padded where it must be packed.
  kNullData,     ///< The tensor has no data pointer.
  kSynchronize,  ///< The color table could not be made readable on the host.
  kRange,        ///< A color component is outside [0, 1].
};

/// Return a short name for \p reason, for log messages.
[[nodiscard]] constexpr std::string_view lut_reject_reason_name(LutRejectReason reason) noexcept {
  switch (reason) {
    case LutRejectReason::kResidency:
      return "residency";
    case LutRejectReason::kElementType:
      return "element type";
    case LutRejectReason::kShape:
      return "shape";
    case LutRejectReason::kExtent:
      return "extent";
    case LutRejectReason::kLayout:
      return "layout";
    case LutRejectReason::kNullData:
      return "null data";
    case LutRejectReason::kSynchronize:
      return "host synchronization";
    case LutRejectReason::kRange:
      return "component range";
  }
  return "unknown";
}

/// One rejected LUT layer sample: the stable reason and a message describing this sample.
struct LutRejection {
  LutRejectReason reason;
  std::string detail;
};

/// Validate one LUT layer index mask against \p desc and describe it for the backend, or return
/// why it is rejected. The mask port is unconstrained, like an image port, so every property is
/// checked here. A stride on an extent-1 axis never reaches an address and is ignored.
inline holoscan::expected<backends::LutFrameData, LutRejection> lut_mask_frame(
    const holoscan::Tensor& tensor, const LUTLayerDesc& desc) {
  const auto reject = [](LutRejectReason reason, std::string detail) {
    return holoscan::make_unexpected(LutRejection{reason, std::move(detail)});
  };
  const DLDeviceType device = tensor.device().device_type;
  if (device != kDLCUDA && device != kDLCUDAManaged) {
    return reject(LutRejectReason::kResidency, "the index tensor is not in CUDA memory");
  }
  const DLDataType dtype = tensor.dtype();
  std::optional<backends::LutIndexType> type;
  if (dtype.lanes == 1U) {
    if (dtype.code == kDLUInt) {
      type = dtype.bits == 8U    ? std::optional{backends::LutIndexType::kUint8}
             : dtype.bits == 16U ? std::optional{backends::LutIndexType::kUint16}
             : dtype.bits == 32U ? std::optional{backends::LutIndexType::kUint32}
                                 : std::nullopt;
    } else if (dtype.code == kDLInt) {
      type = dtype.bits == 8U    ? std::optional{backends::LutIndexType::kInt8}
             : dtype.bits == 16U ? std::optional{backends::LutIndexType::kInt16}
             : dtype.bits == 32U ? std::optional{backends::LutIndexType::kInt32}
                                 : std::nullopt;
    } else if (dtype.code == kDLFloat && dtype.bits == 32U) {
      type = backends::LutIndexType::kFloat32;
    }
  }
  if (!type) {
    return reject(LutRejectReason::kElementType,
                  fmt::format("element type code {} with {} bits and {} lanes is not "
                              "uint8/16/32, int8/16/32, or float32",
                              dtype.code,
                              dtype.bits,
                              dtype.lanes));
  }
  const auto shape = tensor.shape_span();
  if (!(shape.size() == 2U || (shape.size() == 3U && shape[2] == 1))) {
    return reject(LutRejectReason::kShape,
                  fmt::format("shape has rank {}; expected {{H, W}} or {{H, W, 1}}", shape.size()));
  }
  if (shape[0] <= 0 || shape[1] <= 0 || shape[0] > static_cast<int64_t>(desc.max_height) ||
      shape[1] > static_cast<int64_t>(desc.max_width)) {
    return reject(LutRejectReason::kExtent,
                  fmt::format("extent {}x{} is empty or exceeds the declared maximum {}x{}",
                              shape[1],
                              shape[0],
                              desc.max_width,
                              desc.max_height));
  }
  const auto element = static_cast<int64_t>(backends::lut_index_bytes(*type));
  int64_t row_pitch = shape[1] * element;
  if (const auto strides = tensor.dlpack_strides_span(); !strides.empty()) {
    // DLPack strides are in elements. Rows may be padded; texels within a row may not.
    if (shape[1] > 1 && strides[1] != 1) {
      return reject(LutRejectReason::kLayout, "texels within a row are not packed");
    }
    if (shape[0] > 1) {
      if (strides[0] < shape[1]) {
        return reject(LutRejectReason::kLayout, "rows overlap");
      }
      row_pitch = strides[0] * element;
    }
  }
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
  const auto ptr = static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(tensor.data()));
  if (ptr == 0U) {
    return reject(LutRejectReason::kNullData, "the index tensor has a null data pointer");
  }
  return backends::LutFrameData{
      .width = static_cast<uint32_t>(shape[1]),
      .height = static_cast<uint32_t>(shape[0]),
      .mask = {ptr, static_cast<std::size_t>(row_pitch)},
      .index_type = *type,
  };
}

/// Validate one color table sample of a LUT layer whose table holds at most \p capacity entries,
/// and return its packed RGBA values, or return why it is rejected. The tensor must already be
/// readable on the host. The port contract fixes host memory, float32, and rank 2; this checks
/// the rest: shape `{K, 4}` with `1 <= K <= capacity`, a packed layout, and components in [0, 1].
/// The returned span borrows the tensor's data.
inline holoscan::expected<std::span<const float>, LutRejection> lut_color_table(
    const holoscan::Tensor& tensor, std::size_t capacity) {
  const auto reject = [](LutRejectReason reason, std::string detail) {
    return holoscan::make_unexpected(LutRejection{reason, std::move(detail)});
  };
  const float* values = tensor.data_as<float>();
  if (values == nullptr) {
    return reject(LutRejectReason::kNullData, "the color table has a null data pointer");
  }
  const auto shape = tensor.shape_span();
  if (shape.size() != 2U || shape[1] != 4) {
    return reject(LutRejectReason::kShape,
                  fmt::format("expected shape {{K, 4}}, got rank {}", shape.size()));
  }
  if (shape[0] < 1 || static_cast<std::size_t>(shape[0]) > capacity) {
    return reject(LutRejectReason::kExtent,
                  fmt::format("expected 1 to {} entries, got {}", capacity, shape[0]));
  }
  // The table is read as packed rows, so a strided or padded layout is rejected rather than
  // misread.
  const std::size_t count = static_cast<std::size_t>(shape[0]) * 4U;
  if (!tensor.is_contiguous() || tensor.nbytes() != count * sizeof(float)) {
    return reject(LutRejectReason::kLayout, "the color table is strided or padded");
  }
  const std::span<const float> table{values, count};
  for (const float v : table) {
    if (!(v >= 0.0F && v <= 1.0F)) {  // NaN fails both comparisons
      return reject(LutRejectReason::kRange, "a color component is outside [0, 1]");
    }
  }
  return table;
}

/// Capture coordinate of one LUT layer sample; an invalid clock means the sample has none.
struct LutCaptureStamp {
  ClockId clock{};
  std::int64_t timestamp_ns = 0;
};

/// True when \p a and \p b carry capture times on the same clock, so their times can be compared.
[[nodiscard]] inline bool comparable(const LutCaptureStamp& a, const LutCaptureStamp& b) noexcept {
  return a.clock.valid() && b.clock.valid() && a.clock == b.clock;
}

/// Take the color table that a mask captured at \p mask draws with from \p pending, which holds
/// tables in arrival order, and return it. Return nothing when the mask keeps the current table.
///
/// A table applies to the mask when it was captured no later than the mask. The newest such
/// capture wins, so a producer that emits a table and a mask with one capture time colors that
/// mask with that table, whichever sample arrives first. A table captured after the mask stays
/// pending for its own mask, even when it arrived before older tables. A table or mask without a
/// capture time, or with a different clock, cannot be compared: such a table applies to the next
/// mask, and among these tables the latest arrival wins.
///
/// Every applicable table leaves \p pending. \p applied is the stamp of the table in use. A table
/// captured before it is retired without being applied, so a late table never rolls the colors
/// back. \p stamp_of projects a pending entry to its LutCaptureStamp.
template <typename Table, typename StampOf>
[[nodiscard]] std::optional<Table> take_color_table(std::deque<Table>& pending,
                                                    const LutCaptureStamp& mask,
                                                    std::optional<LutCaptureStamp>& applied,
                                                    StampOf stamp_of) {
  const auto applies = [&](const Table& table) {
    const LutCaptureStamp& stamp = stamp_of(table);
    return !comparable(stamp, mask) || stamp.timestamp_ns <= mask.timestamp_ns;
  };
  std::optional<std::size_t> chosen;
  for (std::size_t i = 0; i < pending.size(); ++i) {
    if (!applies(pending[i])) {
      continue;
    }
    if (chosen) {
      const LutCaptureStamp& best = stamp_of(pending[*chosen]);
      const LutCaptureStamp& stamp = stamp_of(pending[i]);
      // Among comparable captures the newest wins; otherwise the later arrival does.
      if (comparable(best, mask) && comparable(stamp, mask) &&
          stamp.timestamp_ns < best.timestamp_ns) {
        continue;
      }
    }
    chosen = i;
  }
  if (!chosen) {
    return std::nullopt;
  }
  std::optional<Table> taken{std::move(pending[*chosen])};
  const LutCaptureStamp stamp = stamp_of(*taken);
  // Erase by position: the moved-from entry no longer carries a meaningful stamp.
  std::size_t index = 0;
  std::erase_if(pending, [&](const Table& table) {
    const bool retire = index == *chosen || applies(table);
    ++index;
    return retire;
  });
  if (applied && comparable(*applied, stamp) && stamp.timestamp_ns < applied->timestamp_ns) {
    return std::nullopt;  // older than the table in use
  }
  applied = stamp;
  return taken;
}

}  // namespace holoscan::visualization
