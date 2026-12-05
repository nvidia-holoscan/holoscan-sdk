// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime_api.h>

#include <chrono>
#include <string>
#include <thread>
#include <utility>

#include <holoscan/core/errors.hpp>
#include <holoscan/core/expected.hpp>

namespace holoscan::detail {
// A persistent graph may prevent unrelated same-device work from completing. Terminal proof
// must remain bounded so a stuck graph leads to quarantine instead of another blocking sync.
template <typename Query>
[[nodiscard]] expected<void, Error> poll_cuda_completion(
    Query&& query, std::chrono::steady_clock::time_point deadline,
    cudaError_t* native_status = nullptr) noexcept {
  const auto started = std::chrono::steady_clock::now();
  for (;;) {
    const auto status = query();
    if (native_status) {
      *native_status = status;
    }
    if (status == cudaSuccess) {
      return {};
    }
    if (status != cudaErrorNotReady) {
      return make_unexpected(Error{ErrorCode::kFailure});
    }
    if (std::chrono::steady_clock::now() >= deadline) {
      Error error{ErrorCode::kTimeout};
      try {
        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - started);
        error.message =
            "CUDA completion proof deadline exhausted (this proof waited " +
            std::to_string(elapsed.count()) +
            " ms; earlier proofs may have consumed the shared deadline); native owners retained";
      } catch (...) {
        error.message.clear();
      }
      return make_unexpected(std::move(error));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds{1});
  }
}
}  // namespace holoscan::detail
