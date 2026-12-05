/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// REQ: LOGGER-001
#define ERROR 0

#include <holomq/adapters/holoscan_logger.hpp>

#include <holoscan/logger/logger.hpp>

#ifndef ERROR
#error "The logger header must preserve the caller's ERROR macro"
#endif
#if ERROR != 0
#error "The logger header changed the caller's ERROR macro value"
#endif

void log_with_error_macro() {
  // The logging macro expands after the header restores ERROR, unlike inline definitions.
  HOLOSCAN_LOG_ERROR("defined macro {}", 3);
  holoscan::log_error("defined function {}", 4);
}
