/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace holoscan::test::nvtx_emit_marker_capture {

// Own a decoded marker after the intercepted NVTX call returns.
// Used by: RuntimeProfiler.FanoutReceiveMarksCorrelateWithAcceptedSourceSequences.
struct CorrelatedMarker {
  std::string label;
  std::string source_identity;
  std::uint64_t sequence{};
};

// Opt into structured capture without changing the existing marker-count interception.
// Used by: RuntimeProfiler.FanoutReceiveMarksCorrelateWithAcceptedSourceSequences.
bool begin_correlated_capture();
// Stop structured capture, including on test assertion failure.
// Used by: RuntimeProfiler.FanoutReceiveMarksCorrelateWithAcceptedSourceSequences.
void end_correlated_capture() noexcept;
// Return a locked copy so assertions do not depend on callback ordering.
// Used by: RuntimeProfiler.FanoutReceiveMarksCorrelateWithAcceptedSourceSequences.
std::vector<CorrelatedMarker> correlated_markers();

}  // namespace holoscan::test::nvtx_emit_marker_capture
