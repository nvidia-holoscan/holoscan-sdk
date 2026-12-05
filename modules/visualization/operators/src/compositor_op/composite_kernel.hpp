// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime_api.h>

namespace holoscan::visualization::compositor::detail {

/// Upper bound on layers per launch; the table travels by value in the kernel parameter block.
inline constexpr std::size_t kMaxCompositeLayers = 32;

/// One composite launch: \c layer_count RGBA8 images of \c width x \c height, bottom first.
struct CompositeArgs {
  const std::uint8_t* layers[kMaxCompositeLayers]{};  ///< device base address of each layer
  std::int64_t layer_pitches[kMaxCompositeLayers]{};  ///< row pitch of each layer, in bytes
  std::uint8_t* output{};                             ///< device base address of the result
  std::int64_t output_pitch{};                        ///< row pitch of the result, in bytes
  std::int32_t width{};
  std::int32_t height{};
  std::int32_t layer_count{};
};

/// Blend the layers bottom-to-top with straight-alpha "over" into \c args.output on \p stream.
///
/// Every layer pixel is read exactly once and every output pixel written exactly once. Any base
/// address and row pitch is accepted. When all base addresses and pitches are 16-byte aligned and
/// the width is a multiple of four, each thread moves four pixels per 16-byte access; otherwise,
/// when they are all 4-byte aligned, one pixel per 4-byte access; otherwise one pixel per four
/// 1-byte accesses.
/// @return The launch status (\c cudaSuccess for an empty image).
cudaError_t launch_composite(const CompositeArgs& args, cudaStream_t stream);

}  // namespace holoscan::visualization::compositor::detail
