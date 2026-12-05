// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The image presenter's per-frame admission (DirectDisplayOp, WindowDisplayOp): turn one wire
// schema::ImageT into everything the frame loop needs (cache key, texture formats and extents,
// CUDA copy sources, shader state), or say why it cannot be shown. Pure and GPU-free, so every
// accept/reject decision is unit-testable.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>

#include <cuda.h>

#include <holoscan/sensor_io/sensor_schema_package.hpp>
#include <holoviz/common.hpp>

#include "image_presenter/image_presenter_interface.hpp"

namespace holoscan::visualization::image_presenter {

/// Why plan_frame() rejected a frame, or kAccepted. The operator logs a rejection only when the
/// reason changes.
enum class FrameRejectReason : std::uint8_t {
  kAccepted = 0,
  kNoData,                  ///< ImageT::data is null
  kUnsupportedEncoding,     ///< encoding has no rendering path in this operator
  kColorSpaceIncompatible,  ///< HDR transfer function on an SDR scanout
  kUnsupportedMemory,       ///< backing Tensor is not CUDA device memory
  kGeometryMismatch,        ///< ImageT/Tensor geometry disagree, or the extent is out of range
  kPlaneLayoutsInvalid,     ///< NV12 plane records missing or not contained in the Tensor
};

[[nodiscard]] const char* reject_reason_name(FrameRejectReason reason) noexcept;

/// Identity of one cached set of textures: frames with equal keys reuse the same GPU images.
struct CacheKey {
  schema::ImageEncoding encoding = schema::ImageEncoding_CUSTOM;
  std::uint32_t width = 0;
  std::uint32_t height = 0;

  friend bool operator==(const CacheKey&, const CacheKey&) = default;
};

struct CacheKeyHash {
  std::size_t operator()(const CacheKey& key) const noexcept {
    const std::uint64_t packed = (static_cast<std::uint64_t>(key.width) << 32U) | key.height;
    return std::hash<std::uint64_t>{}(packed) ^
           (static_cast<std::size_t>(key.encoding) * 0x9E3779B97F4A7C15ULL);
  }
};

/// One texture of a cached entry and the CUDA copy that fills it each frame.
struct PlanePlan {
  holoviz::Format format = holoviz::Format::kUnknown;
  holoviz::Extent2D extent{};    ///< texture extent in texels
  CUdeviceptr source = 0;        ///< first byte of the plane in the producer's tensor
  std::size_t source_pitch = 0;  ///< producer row stride in bytes
  std::size_t row_bytes = 0;     ///< bytes copied per row
  std::size_t rows = 0;          ///< rows copied
};

/// Everything the frame loop needs for one admitted frame.
struct FramePlan {
  CacheKey key;
  std::uint32_t plane_count = 1;
  std::array<PlanePlan, 2> planes{};
  /// RGB8: planes[0] is expanded to RGBA8 by a CUDA kernel into a surface-writable texture
  /// instead of copied (Vulkan has no sampleable three-channel 8-bit format).
  bool expand_rgb = false;
  detail::shader::PushConstants push{};
};

/// Why a frame was rejected, with the specifics for the log line.
struct FrameRejection {
  FrameRejectReason reason = FrameRejectReason::kAccepted;
  std::string detail;
};

/// Plan \p image for display, or return why it cannot be shown.
///
/// Accepted encodings: MONO8, MONO16, RGB8, RGBA8, BGRA8, RGBA16, NV12, YUYV. The backing Tensor
/// must be CUDA device (or managed) memory on CUDA device \p cuda_device. Single-plane frames take
/// their layout from the Tensor (HWC, packed pixels, row pitch from the row stride) and must agree
/// with ImageT::width/height; NV12 takes its geometry from ImageT::width/height and its planes from
/// ImageT::plane_layouts. Frames wider or taller than \p max_extent texels are rejected.
///
/// YUV frames are decoded with the matrix named by ImageT::color_space (REC601, REC709, REC2020;
/// anything else non-HDR falls back to BT.709) and limited (video) range. The HDR transfer
/// functions (REC2020_PQ, REC2020_HLG) are rejected for every encoding: scanout is SDR.
[[nodiscard]] std::optional<FrameRejection> plan_frame(const schema::ImageT& image, int cuda_device,
                                                       std::uint32_t max_extent, FramePlan& out);

}  // namespace holoscan::visualization::image_presenter
