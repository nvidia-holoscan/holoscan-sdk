/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "channel_test_support.hpp"

namespace holoscan::channel_test {

bool read_exact(const PipeHandle fd, void* const buffer, const std::size_t length) noexcept {
  return holoscan::test::subprocess::read_exact(fd, buffer, length);
}

bool write_exact(const PipeHandle fd, const void* const buffer, const std::size_t length) noexcept {
  return holoscan::test::subprocess::write_exact(fd, buffer, length);
}

}  // namespace holoscan::channel_test
