// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <holoscan/core/compile.hpp>

namespace holoscan::testing {

/// @brief Require proof of both Tensor and schema-field evidence in graph tests.
/// @return Fresh compile options with both missing-evidence policies set to Reject.
/// @note Other compile options retain their defaults. This helper does not change application
/// defaults: missing evidence warns through SDK 5.2 and rejects by default from SDK 5.3.
[[nodiscard]] inline CompileOptions strict_compile_options() {
  return CompileOptions{.missing_tensor_evidence = MissingEvidencePolicy::kReject,
                        .missing_field_evidence = MissingEvidencePolicy::kReject};
}

}  // namespace holoscan::testing
