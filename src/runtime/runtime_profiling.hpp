// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <holoscan/holoscan_core_export.h>
#include <holoscan/core/errors.hpp>
#include <holoscan/core/expected.hpp>

namespace holoscan::detail {

/// @brief Prepare Runtime logging and profiling before Python releases its admission serialization.
///
/// Python entry points call this with the GIL held, before creating native workers or consuming
/// run ownership. Logger fork-registration failure rejects admission. Profiler reentrant or
/// concurrent initialization returns NotReady without waiting. The logger handlers preserve
/// its default sink mutex across fork; foreign concurrent reconfiguration and recursive/signal
/// fork while owning that sink are outside this guarantee.
/// This does not synchronize arbitrary native starts or a profiler that itself forks/releases
/// the GIL, and never resets inherited NVTX state.
[[nodiscard]] HOLOSCAN_CORE_EXPORT expected<void, Error> prepare_python_runtime_start();

}  // namespace holoscan::detail
