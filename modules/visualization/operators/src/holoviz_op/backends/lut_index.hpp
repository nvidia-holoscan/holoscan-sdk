// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda.h>
#include <cuda_runtime_api.h>

#include "holoviz_op/backends/lut_index_type.hpp"

namespace holoscan::visualization::backends {

// Enqueue on stream the conversion of a width x height index mask of element type type into
// palette indices clamped to [0, lut_size - 1], written as uint32 into the destination surface
// (an R32Uint slot texture). Integers are indices; float32 values are rounded down.
cudaError_t launch_lut_index(CUdeviceptr source, size_t pitch, LutIndexType type, uint32_t width,
                             uint32_t height, uint32_t lut_size, CUsurfObject destination,
                             CUstream stream);

}  // namespace holoscan::visualization::backends
