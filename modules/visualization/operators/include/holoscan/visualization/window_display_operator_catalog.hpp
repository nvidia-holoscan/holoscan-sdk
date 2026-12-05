// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <holoscan/visualization/holoscan_operator_window_display_export.h>
#include <holoscan/core/errors.hpp>
#include <holoscan/core/expected.hpp>

namespace holoscan::visualization {

/// @brief Install the WindowDisplayOp row into the process-local authoring registry.
///
/// The row replays the operator's declared constructor arguments (\c title, \c width, \c height
/// and \c present_mode). Loading the WindowDisplayOp library registers the row automatically.
/// This function reports that result and is safe to call repeatedly from provider initialization.
/// @return Success, or the registration failure retained across repeated calls.
[[nodiscard]] HOLOSCAN_OPERATOR_WINDOW_DISPLAY_EXPORT expected<void, Error>
register_window_display_operator_catalog();

}  // namespace holoscan::visualization
