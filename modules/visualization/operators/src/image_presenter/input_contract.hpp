// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <holoscan/core/tensor_dtype.hpp>
#include <span>

#include <holoscan/core/tensor_contract.hpp>
#include <holoscan/sensor_io/sensor_schema_package.hpp>

namespace holoscan::visualization::image_presenter {

// The union plan_frame() reads: NV12 indexes uint8 storage through explicit plane layouts,
// while natural uint16 images use HW or HWC. Both device and managed CUDA memory are accepted.
[[nodiscard]] inline TensorInputSpec input_tensor_contract() {
  static const std::array forms{
      TensorAlternative{.representation = {.memory_kind = MemoryKind::kCudaDevice,
                                           .dtype = holoscan::dtype::kUInt8}},
      TensorAlternative{.representation = {.memory_kind = MemoryKind::kCudaManaged,
                                           .dtype = holoscan::dtype::kUInt8}},
      TensorAlternative{.representation = {.memory_kind = MemoryKind::kCudaDevice,
                                           .dtype = holoscan::dtype::kUInt16},
                        .ranks = {2U, 3U}},
      TensorAlternative{.representation = {.memory_kind = MemoryKind::kCudaManaged,
                                           .dtype = holoscan::dtype::kUInt16},
                        .ranks = {2U, 3U}},
  };
  return TensorInputSpec{.alternatives = forms};
}

// Match source_format() in frame_plan.cpp, including its deliberate exclusion of CUSTOM.
[[nodiscard]] inline std::span<const schema::ImageEncoding> input_encodings() noexcept {
  static constexpr std::array values{
      schema::ImageEncoding_MONO8,
      schema::ImageEncoding_MONO16,
      schema::ImageEncoding_RGB8,
      schema::ImageEncoding_RGBA8,
      schema::ImageEncoding_BGRA8,
      schema::ImageEncoding_RGBA16,
      schema::ImageEncoding_NV12,
      schema::ImageEncoding_YUYV,
  };
  return values;
}

}  // namespace holoscan::visualization::image_presenter
