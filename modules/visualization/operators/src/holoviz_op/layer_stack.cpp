// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <holoscan/visualization/holoviz_op.hpp>

#include <atomic>
#include <cstdint>

namespace holoscan::visualization {

std::uint64_t LayerStack::next_declaration_id() noexcept {
  // One counter for the whole process. It lives in the operator library, not in the header, so
  // two shared libraries built with hidden visibility never give two declarations the same
  // identity. 0 is reserved for "no declaration".
  static std::atomic<std::uint64_t> counter{0};
  return counter.fetch_add(1, std::memory_order_relaxed) + 1;
}

}  // namespace holoscan::visualization
