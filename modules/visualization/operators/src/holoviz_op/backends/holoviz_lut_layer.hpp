// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The LUT layer of HolovizRenderBackend: a device index mask colorized through an RGBA float
// palette. lut_index.cu converts each frame's mask, of any LutIndexType, into clamped palette
// indices in a per-slot R32Uint texture through a CUDA surface. The palette holds up to the
// declared capacity (lut_size, or the size of color_lut) and starts as the declared color_lut.
// A frame may replace it with a palette of any size up to the capacity (LutFrameData::lut); an
// empty span keeps it. Until the layer has a palette it draws nothing. The host copy is
// authoritative, and each slot's device copy is re-staged only when it is older than the host
// copy.

#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <cuda.h>

#include <holoscan/visualization/holoviz_op.hpp>
#include <holoviz/buffer.hpp>
#include <holoviz/command_list.hpp>
#include <holoviz/common.hpp>
#include <holoviz/descriptor.hpp>
#include <holoviz/device.hpp>
#include <holoviz/expected.hpp>
#include <holoviz/image.hpp>
#include <holoviz/pipeline.hpp>
#include "holoviz_op/backends/cuda_surface.hpp"
#include "holoviz_op/backends/frame_data.hpp"
#include "holoviz_op/types.hpp"

namespace holoscan::visualization::backends {

struct HolovizLUTLayerState {
  LUTLayerDesc desc;

  struct Slot {
    holoviz::Image mask;      ///< kR32Uint, kExported | kSampled, declared max extent
    CUarray array = nullptr;  ///< mip 0 of the mask
    CudaSurface surface;      ///< over array; destroyed before the mask
    /// palette_generation this slot's device palette holds; 0 = never staged.
    uint64_t palette_generation = 0;
  };
  std::vector<Slot> slots;

  holoviz::Buffer palette_pool;  ///< kExported; 4 floats per entry of capacity, per slot
  CUdeviceptr palette_ptr = 0;
  size_t palette_stride_bytes = 0;
  /// Pinned staging, one palette region per frame slot (palette_stride_bytes each):
  /// slot N-1's async HtoD may still be pending (behind a producer-stream event or a
  /// backlogged stream) while frame N stages, so the regions must not be shared. Reuse
  /// of slot s's region is fenced by begin_frame()'s command-list reset().
  float* palette_staging = nullptr;
  size_t palette_slot_floats = 0;   ///< palette_stride_bytes / sizeof(float): per-slot stride
  size_t palette_capacity = 0;      ///< most entries the palette may hold
  std::vector<float> palette_host;  ///< authoritative palette (4 floats per current entry)
  /// Incremented on each palette change; 0 = no palette yet.
  uint64_t palette_generation = 0;

  CUevent producer_ready = nullptr;

  // build()-time:
  holoviz::Pipeline pipeline;
  std::vector<holoviz::Descriptor> per_slot_descriptors;
};

[[nodiscard]] expected<HolovizLUTLayerState> allocate_holoviz_lut_layer(holoviz::Device& device,
                                                                        const LUTLayerDesc& desc,
                                                                        uint32_t frames_in_flight);

[[nodiscard]] expected<void> build_holoviz_lut_layer(holoviz::Device& device,
                                                     HolovizLUTLayerState& state,
                                                     uint32_t frames_in_flight);

[[nodiscard]] expected<void> warm_holoviz_lut_layer(HolovizLUTLayerState& state,
                                                    holoviz::CommandList& cmd);

[[nodiscard]] expected<void> record_holoviz_lut_layer(
    HolovizLUTLayerState& state, holoviz::CommandList& cmd, uint32_t slot,
    holoviz::SubmitSyncToken slot_last_use, const LutFrameData& frame, CUstream stream,
    holoviz::ExternalSemaphore& semaphore, std::vector<holoviz::ExternalSyncToken>& waits);

[[nodiscard]] expected<void> destroy_holoviz_lut_layer(HolovizLUTLayerState& state,
                                                       std::chrono::nanoseconds timeout);

}  // namespace holoscan::visualization::backends
