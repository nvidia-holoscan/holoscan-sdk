/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// REQ: LOGGER-001
#ifdef ERROR
#error "The undefined-macro translation unit must start without ERROR"
#endif

#include <holomq/adapters/holoscan_logger.hpp>

#include <holoscan/logger/logger.hpp>

#ifdef ERROR
#error "The logger header must preserve an initially undefined ERROR macro"
#endif

static_assert(static_cast<int>(holoscan::LogLevel::ERROR) == HOLOSCAN_LOG_LEVEL_ERROR);

void log_with_error_macro();

int main() {
  holoscan::Logger::set_level(holoscan::LogLevel::ERROR);
  holoscan::Logger::set_pattern("%l:%v");
  if (holoscan::Logger::level() != holoscan::LogLevel::ERROR) {
    return 1;
  }
  HOLOSCAN_LOG_ERROR("undefined macro {}", 1);
  holoscan::log_error("undefined function {}", 2);
  log_with_error_macro();
}
