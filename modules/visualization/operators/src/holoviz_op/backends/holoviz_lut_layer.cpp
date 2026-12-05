// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "holoviz_op/backends/holoviz_lut_layer.hpp"

#include <algorithm>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include <holoviz/adapter.hpp>
#include "holoviz_op/types.hpp"

#include <holoscan/visualization/holoviz_op.hpp>
#include "cuda/cu_errors.hpp"
#include "holoviz_op/backends/holoviz_lut_interface.hpp"
#include "holoviz_op/backends/layer_blend.hpp"
#include "holoviz_op/backends/lut_index.hpp"

#include "backends/holoviz_lut.slang.hpp"  // generated from holoviz_lut.slang

namespace holoscan::visualization::backends {

namespace {

namespace shader = detail::holoviz_lut;

// The push block and the palette limit come from holoviz_lut_interface.hpp, the header the shader
// compiles from too; the generated holoviz_lut.slang.hpp asserts the block's layout.

}  // namespace

expected<HolovizLUTLayerState> allocate_holoviz_lut_layer(holoviz::Device& device,
                                                          const LUTLayerDesc& desc,
                                                          uint32_t frames_in_flight) {
  // The table holds up to `capacity` entries; the declared color_lut is its first content.
  const size_t capacity = desc.lut_size != 0 ? desc.lut_size : desc.color_lut.size();
  if (capacity == 0 || capacity > kMaxLUTSize || desc.color_lut.size() > capacity ||
      desc.max_width == 0 || desc.max_height == 0) {
    return make_unexpected(
        Error{.code = ErrorCode::kInvalidArgument,
              .message = "[holoviz] LUTLayerDesc needs a capacity (lut_size, or the size of "
                         "color_lut) of 1 to " +
                         std::to_string(kMaxLUTSize) +
                         " entries, a color_lut no larger than it, and nonzero "
                         "max_width/max_height."});
  }
  for (const auto& entry : desc.color_lut) {
    if (!std::all_of(entry.begin(), entry.end(), is_unit_interval)) {
      return make_unexpected(Error{.code = ErrorCode::kInvalidArgument,
                                   .message = "[holoviz] LUTLayerDesc::color_lut components must "
                                              "be in [0, 1]."});
    }
  }
  if (!is_unit_interval(desc.opacity)) {
    return make_unexpected(Error{.code = ErrorCode::kInvalidArgument,
                                 .message = "[holoviz] LUTLayerDesc::opacity must be in [0, 1]."});
  }

  HolovizLUTLayerState state;
  state.desc = desc;

  state.slots.reserve(frames_in_flight);
  for (uint32_t i = 0; i < frames_in_flight; ++i) {
    HolovizLUTLayerState::Slot slot;
    auto mask = device.create_image(holoviz::ImageDesc{
        .extent = {desc.max_width, desc.max_height},
        .format = holoviz::Format::kR32Uint,
        .usage = holoviz::ImageUsage::kSampled,
        .share = holoviz::ShareMode::kExported,
        .debug_name = "holoviz render backend lut mask slot",
        .cuda_surface_load_store = true,
    });
    if (!mask) {
      return forward_error(mask);
    }
    slot.mask = std::move(*mask);
    VIZ_UNWRAP(CUarray, level_array, slot.mask.cuda_mipmapped_array_get_level(0));
    slot.array = level_array;
    CUDA_RESOURCE_DESC resource{};
    resource.resType = CU_RESOURCE_TYPE_ARRAY;
    resource.res.array.hArray = slot.array;
    VIZ_CU_FORWARD_ERROR(cuSurfObjectCreate(&slot.surface.handle, &resource));
    state.slots.push_back(std::move(slot));
  }

  VIZ_UNWRAP(holoviz::CapabilityReport, caps, device.capabilities());
  const size_t palette_bytes = capacity * 4 * sizeof(float);
  const size_t alignment = std::max<size_t>(caps.storage_buffer_alignment, sizeof(float));
  state.palette_stride_bytes = (palette_bytes + alignment - 1) / alignment * alignment;

  auto pool = device.create_buffer(holoviz::BufferDesc{
      .size_bytes = state.palette_stride_bytes * frames_in_flight,
      .share = holoviz::ShareMode::kExported,
      .debug_name = "holoviz render backend lut palette pool",
  });
  if (!pool) {
    return forward_error(pool);
  }
  state.palette_pool = std::move(*pool);
  VIZ_UNWRAP(CUdeviceptr, palette_ptr, state.palette_pool.cuda_device_ptr());
  state.palette_ptr = palette_ptr;

  // One pinned staging region per frame slot (aligned stride, matching the device pool's
  // indexing); see the header for why staging must be per-slot.
  void* staging = nullptr;
  VIZ_CU_FORWARD_ERROR(cuMemHostAlloc(&staging, state.palette_stride_bytes * frames_in_flight, 0));
  state.palette_staging = static_cast<float*>(staging);
  state.palette_slot_floats = state.palette_stride_bytes / sizeof(float);
  // The declared palette is staged for the first frame; a frame may replace it. Without a
  // declared palette the layer has no table yet (generation 0) and draws nothing.
  state.palette_capacity = capacity;
  state.palette_host.reserve(capacity * 4);
  state.palette_host.assign(desc.color_lut.size() * 4, 0.0F);
  for (size_t i = 0; i < desc.color_lut.size(); ++i) {
    std::copy(desc.color_lut[i].begin(), desc.color_lut[i].end(), &state.palette_host[i * 4]);
  }
  state.palette_generation = desc.color_lut.empty() ? 0 : 1;

  VIZ_CU_FORWARD_ERROR(cuEventCreate(&state.producer_ready, CU_EVENT_DISABLE_TIMING));

  return state;
}

expected<void> build_holoviz_lut_layer(holoviz::Device& device, HolovizLUTLayerState& state,
                                       uint32_t frames_in_flight) {
  holoviz::ShaderBlob blob = shader::make_shader_blob();
  if (!blob.attributes.empty()) {
    return make_unexpected(Error{.code = ErrorCode::kFailure,
                                 .message = "[holoviz] LUT shader unexpectedly reflected vertex "
                                            "attributes; it must stay vertex-buffer-less."});
  }

  auto pipeline = device.create_pipeline(holoviz::PipelineDesc{
      .shader_blob = std::move(blob),
      .topology = holoviz::PrimitiveTopology::kTriangleList,
      .blend = kStraightAlphaLayerBlend,
      .debug_name = "holoviz render backend lut layer",
  });
  if (!pipeline) {
    return forward_error(pipeline);
  }
  state.pipeline = std::move(*pipeline);

  state.per_slot_descriptors.reserve(frames_in_flight);
  for (uint32_t slot = 0; slot < frames_in_flight; ++slot) {
    VIZ_UNWRAP(holoviz::Descriptor, descriptor, state.pipeline.create_descriptor());
    // The shader reads the mask with Load(): no sampler, so indices never interpolate.
    VIZ_FORWARD_ERROR(descriptor.bind_image(state.slots[slot].mask, "maskTexture"));
    const auto palette_slice =
        state.palette_pool.slice(slot * state.palette_stride_bytes, state.palette_stride_bytes);
    if (!palette_slice) {
      return forward_error(palette_slice);
    }
    VIZ_FORWARD_ERROR(descriptor.bind_buffer(*palette_slice, "lutTable"));
    state.per_slot_descriptors.push_back(std::move(descriptor));
  }
  return {};
}

expected<void> warm_holoviz_lut_layer(HolovizLUTLayerState& state, holoviz::CommandList& cmd) {
  return cmd.bind_pipeline(state.pipeline);
}

expected<void> record_holoviz_lut_layer(HolovizLUTLayerState& state, holoviz::CommandList& cmd,
                                        uint32_t slot, holoviz::SubmitSyncToken slot_last_use,
                                        const LutFrameData& frame, CUstream stream,
                                        holoviz::ExternalSemaphore& semaphore,
                                        std::vector<holoviz::ExternalSyncToken>& waits) {
  if (frame.width == 0 || frame.height == 0 || frame.width > state.desc.max_width ||
      frame.height > state.desc.max_height || frame.mask.device_ptr == 0) {
    return make_unexpected(
        Error{.code = ErrorCode::kInvalidArgument,
              .message = "[holoviz] LutFrameData mask is missing or exceeds the layer's "
                         "declared max extent — a mis-declaration."});
  }
  // Direct-backend frames reach this point unchecked, and the conversion kernel reads rows
  // through a typed pointer, so reject a layout it cannot read before any state changes.
  const size_t element_bytes = lut_index_bytes(frame.index_type);
  if (element_bytes == 0) {
    return make_unexpected(Error{.code = ErrorCode::kInvalidArgument,
                                 .message = "[holoviz] LutFrameData::index_type is invalid."});
  }
  const size_t row_bytes = static_cast<size_t>(frame.width) * element_bytes;
  const size_t pitch = frame.mask.row_pitch_bytes != 0 ? frame.mask.row_pitch_bytes : row_bytes;
  if (pitch < row_bytes || pitch % element_bytes != 0) {
    return make_unexpected(
        Error{.code = ErrorCode::kInvalidArgument,
              .message = "[holoviz] LutFrameData mask row_pitch_bytes must be at least width * "
                         "element size and a multiple of the element size."});
  }
  if (frame.lut.size() % 4 != 0 || frame.lut.size() > state.palette_capacity * 4) {
    return make_unexpected(
        Error{.code = ErrorCode::kInvalidArgument,
              .message = "[holoviz] LutFrameData::lut must supply 4 floats per entry for at most "
                         "the layer's capacity (or be empty to keep the previous palette)."});
  }

  // The host copy is authoritative. A slot's device palette is re-staged only when it is older
  // than the host copy, which keeps "empty lut = keep previous" exact across frame slots.
  if (!frame.lut.empty()) {
    state.palette_host.assign(frame.lut.begin(), frame.lut.end());
    ++state.palette_generation;
  }
  if (state.palette_generation == 0) {
    return {};  // no table yet: the layer draws nothing
  }
  const auto palette_entries = static_cast<uint32_t>(state.palette_host.size() / 4);
  const bool stage_palette = state.slots[slot].palette_generation != state.palette_generation;
  float* slot_staging =
      state.palette_staging + static_cast<size_t>(slot) * state.palette_slot_floats;
  if (stage_palette) {
    std::memcpy(slot_staging, state.palette_host.data(), state.palette_host.size() * sizeof(float));
  }

  if (frame.stream != nullptr && frame.stream != stream) {
    VIZ_CU_FORWARD_ERROR(cuEventRecord(state.producer_ready, frame.stream));
    VIZ_CU_FORWARD_ERROR(cuStreamWaitEvent(stream, state.producer_ready, 0));
  }
  // Orders the device-side copies after the GPU's last read of this slot. Does NOT
  // protect staging reuse (the host already passed this value in begin_frame()'s
  // reset()); staging safety comes from the per-slot staging regions.
  VIZ_FORWARD_ERROR(semaphore.wait(slot_last_use));

  if (const cudaError_t error = launch_lut_index(frame.mask.device_ptr,
                                                 pitch,
                                                 frame.index_type,
                                                 frame.width,
                                                 frame.height,
                                                 palette_entries,
                                                 state.slots[slot].surface.handle,
                                                 stream);
      error != cudaSuccess) {
    return make_unexpected(
        Error{.code = ErrorCode::kFailure,
              .message = std::string("[holoviz] LUT index conversion launch failed: ") +
                         cudaGetErrorString(error)});
  }
  if (stage_palette) {
    VIZ_CU_FORWARD_ERROR(cuMemcpyHtoDAsync(state.palette_ptr + slot * state.palette_stride_bytes,
                                           slot_staging,
                                           state.palette_host.size() * sizeof(float),
                                           stream));
    state.slots[slot].palette_generation = state.palette_generation;
  }
  VIZ_UNWRAP(holoviz::ExternalSyncToken, upload_token, semaphore.signal());
  waits.push_back(upload_token);

  VIZ_FORWARD_ERROR(cmd.bind_pipeline(state.pipeline));
  VIZ_FORWARD_ERROR(cmd.bind_descriptor(state.per_slot_descriptors[slot]));

  const ViewTransform view = state.desc.view.value_or(ViewTransform{});
  const shader::PushConstants push{
      shader::float2(view.offset_x, view.offset_y),
      shader::float2(view.scale_x, view.scale_y),
      shader::uint2(frame.width, frame.height),
      palette_entries,
      state.desc.opacity,
  };
  VIZ_FORWARD_ERROR(cmd.set_push_data(
      state.pipeline,
      std::span<const std::byte>(reinterpret_cast<const std::byte*>(&push), sizeof(push))));

  return cmd.draw(shader::kLutQuadVertices);
}

expected<void> destroy_holoviz_lut_layer(HolovizLUTLayerState& state,
                                         std::chrono::nanoseconds timeout) {
  expected<void> result;
  for (holoviz::Descriptor& descriptor : state.per_slot_descriptors) {
    if (const expected<void> r = descriptor.destroy(timeout); !r && result) {
      result = r;
    }
  }
  state.per_slot_descriptors.clear();
  if (state.pipeline) {
    if (const expected<void> r = state.pipeline.destroy(timeout); !r && result) {
      result = r;
    }
  }
  for (HolovizLUTLayerState::Slot& slot : state.slots) {
    // The surface refers to the mask's CUDA array, so it goes first.
    if (slot.surface.handle != 0) {
      if (cuSurfObjectDestroy(slot.surface.handle) != CUDA_SUCCESS && result) {
        result = make_unexpected(Error{.code = ErrorCode::kFailure,
                                       .message = "[holoviz] CUDA surface destruction failed."});
      }
      slot.surface.handle = 0;
    }
    if (slot.mask) {
      if (const expected<void> r = slot.mask.destroy(timeout); !r && result) {
        result = r;
      }
    }
  }
  state.slots.clear();
  if (state.palette_pool) {
    if (const expected<void> r = state.palette_pool.destroy(timeout); !r && result) {
      result = r;
    }
  }
  if (state.palette_staging != nullptr) {
    cuMemFreeHost(state.palette_staging);
    state.palette_staging = nullptr;
  }
  if (state.producer_ready != nullptr) {
    cuEventDestroy(state.producer_ready);
    state.producer_ready = nullptr;
  }
  return result;
}

}  // namespace holoscan::visualization::backends
