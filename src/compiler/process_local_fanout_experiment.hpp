/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>

namespace holoscan::detail {

/// Source-tree experiment only; never selected by ordinary compilation.
/// Value 1 belonged to a retired post-compute-cut arm; the values stay stable for benchmark
/// results.
enum class ProcessLocalFanoutExperiment : std::uint8_t {
  kDisabled = 0,
  /// Also deliver blocking descriptor-backed payloads inside emit().
  kEmitRecipients = 2,
};

}  // namespace holoscan::detail
