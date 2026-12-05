// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <holoscan/holoscan_logger_export.h>

namespace holoscan::logger::detail {

// Warm the existing default logger without changing configuration, then register handlers for
// its actual console mutex. Call before Python-owned workers, under Python's fork serialization.
// Return pthread_atfork's error on registration failure; construction exceptions propagate.
// This does not cover foreign concurrent reconfiguration or a recursive/signal fork by a thread
// already holding the sink mutex. No allocator, logger or registry is entered by the handlers.
[[nodiscard]] HOLOSCAN_LOGGER_EXPORT int prepare_logger_for_fork();

}  // namespace holoscan::logger::detail
