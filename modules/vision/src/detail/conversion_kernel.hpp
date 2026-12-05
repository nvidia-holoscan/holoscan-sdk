// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include <cuda_runtime_api.h>

#include <holoscan/vision/pixel_format.hpp>

namespace holoscan::vision::detail {

// POD launch arguments: no device-side ownership and no retained per-submit workspace.
struct ConversionImage {
  const void* data{};
  std::uint64_t offsets[3]{};
  std::uint64_t strides[3]{};
  int width{};
  int height{};
  PixelLayout layout{};
  PixelElementType type{};
  int bits{};
  schema::ColorRange range{};
  schema::ChromaLocation chroma{};
};

struct ColorTransform {
  bool enabled{};
  // SDR/HDR pairs only: decode REC709/REC2020 sources with the BT.1886 EOTF and encode those
  // destinations with its inverse instead of the BT.709/BT.2020 OETF pair.
  bool display_referred_sdr{};
  schema::ColorSpace source{};
  schema::ColorSpace destination{};
  float matrix[9]{1.F, 0.F, 0.F, 0.F, 1.F, 0.F, 0.F, 0.F, 1.F};
  float matrix_residual[9]{};
  float reference_white{1.F};
  float hlg_peak{};
  float hlg_gamma{};
};

// Which instantiation of the fused kernel a launch uses. kDispatch selects the first compile-time
// specialization whose fixed descriptor fields match and otherwise the generic instantiation;
// kGeneric always launches the generic instantiation so tests can require that a specialization
// produces identical bytes.
enum class ConversionKernelSelection : std::uint8_t { kDispatch, kGeneric };

[[nodiscard]] cudaError_t launch_conversion(
    ConversionImage source, ConversionImage destination, void* output, float alpha, float kr,
    float kb, ColorTransform color, cudaStream_t stream,
    ConversionKernelSelection selection = ConversionKernelSelection::kDispatch);

// Report whether kDispatch would select a compile-time specialization for this conversion.
[[nodiscard]] bool conversion_specialized(const ConversionImage& source,
                                          const ConversionImage& destination,
                                          const ColorTransform& color);

}  // namespace holoscan::vision::detail
