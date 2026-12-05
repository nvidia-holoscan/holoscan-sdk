// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <holoscan/visualization/holoscan_operator_compositor_export.h>
#include <holoscan/core/errors.hpp>
#include <holoscan/core/expected.hpp>

namespace holoscan::visualization {

/// @brief Install the CompositorOp row into the process-local authoring registry.
///
/// The row replays the operator's declared constructor arguments (\c input_count and
/// \c max_input_age). Loading the compositor library registers the row automatically. This
/// function reports that result and is safe to call repeatedly from provider initialization.
/// @return Success, or the registration failure retained across repeated calls.
[[nodiscard]] HOLOSCAN_OPERATOR_COMPOSITOR_EXPORT expected<void, Error>
register_compositor_operator_catalog();

}  // namespace holoscan::visualization
