/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// REQ: SYSTEM-017
#include <cuda/stream>

#include <holoscan/core/diagnostic.hpp>
#include <holoscan/core/domain/tensor.hpp>

int main() {
  const cuda::stream_ref stream{cudaStream_t{}};
  holoscan::set_automatic_diagnostic_logging_enabled(false);
  return stream.get() == nullptr && !holoscan::automatic_diagnostic_logging_enabled() ? 0 : 1;
}
