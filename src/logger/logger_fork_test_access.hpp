// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <mutex>

#include <holoscan/holoscan_logger_export.h>

namespace holoscan::logger::detail {

// Noninstalled access, defined only when SDK tests are built. Reading these fields does not
// construct the logger. The holder uses the same mutex retained by the real fork handlers.
struct LoggerForkSnapshot {
  std::uint64_t initialized{};
  bool initialized_on_caller{};
  bool prepared{};
};

[[nodiscard]] HOLOSCAN_LOGGER_EXPORT LoggerForkSnapshot logger_fork_snapshot_for_test();
[[nodiscard]] HOLOSCAN_LOGGER_EXPORT std::mutex& logger_sink_mutex_for_test();
[[nodiscard]] HOLOSCAN_LOGGER_EXPORT std::uint64_t logger_prepare_count_for_test();

}  // namespace holoscan::logger::detail
