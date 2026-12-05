// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <string>
#include <utility>

#include "../cuda_execution/cuda_driver_entry_points.hpp"
#include "../cuda_execution/cuda_green_context_driver.hpp"

namespace holoscan::detail {
// Conditional handles and context-less kernel nodes inherit the calling thread's context.
// Build the controller in the launch stream's context, including CUDA Green Context placement.
class ScopedCUDAStreamContext final {
 public:
  ScopedCUDAStreamContext() = default;
  ScopedCUDAStreamContext(const ScopedCUDAStreamContext&) = delete;
  ScopedCUDAStreamContext& operator=(const ScopedCUDAStreamContext&) = delete;
  ~ScopedCUDAStreamContext() {
    if (pop_) {
      CUcontext removed{};
      static_cast<void>(pop_(&removed));
    }
  }

  [[nodiscard]] expected<void, Error> select(cudaStream_t stream, bool green_context) {
#if HOLOSCAN_CUDA_DRIVER_ENTRY_POINTS_AVAILABLE
    using namespace cuda_execution_detail;
    using StreamGetContext = CUresult (*)(CUstream, CUcontext*);
    // Pin the two-argument ABI: CUDA 13 also exposes a three-argument cuStreamGetCtx_v2.
    static const auto get_context =
        resolve_driver_entry_point<StreamGetContext>("cuStreamGetCtx", kCUDADriverABIVersion12030);
    const auto& push = ctx_push_current_fn();
    const auto& pop = ctx_pop_current_fn();
    if (!get_context || !push || !pop) {
      return make_unexpected(
          Error{ErrorCode::kNotSupported, "GPU-resident stream context selection is unavailable"});
    }
#if HOLOSCAN_CUDA_GREEN_CONTEXT_AVAILABLE
    if (green_context) {
      auto driver = cuda_green_context_driver();
      if (!driver) {
        return make_unexpected(std::move(driver.error()));
      }
      CUgreenCtx green{};
      CUcontext context{};
      // Older drivers cannot resolve a green stream through the two-argument cuStreamGetCtx.
      auto status = (*driver)->stream_get_green_context(reinterpret_cast<CUstream>(stream), &green);
      if (status != CUDA_SUCCESS || !green) {
        return context_error("query green stream context",
                             status == CUDA_SUCCESS ? CUDA_ERROR_INVALID_CONTEXT : status);
      }
      status = (*driver)->context_from_green_context(&context, green);
      if (status != CUDA_SUCCESS) {
        return context_error("convert green context", status);
      }
      return select_context(context, *push, *pop);
    }
#endif
    if (green_context) {
      return make_unexpected(
          Error{ErrorCode::kNotSupported,
                "GPU-resident green stream context support is unavailable in this build"});
    }
    return select(stream, *get_context, *push, *pop);
#else
    return make_unexpected(
        Error{ErrorCode::kNotSupported,
              "GPU-resident CUDA driver context selection is unavailable in this build"});
#endif
  }

  [[nodiscard]] CUcontext selected_context() const noexcept { return selected_context_; }

  // Source-private seam verifies context selection and restoration without a physical GPU.
  [[nodiscard]] expected<void, Error> select(cudaStream_t stream,
                                             CUresult (*get)(CUstream, CUcontext*),
                                             CUresult (*push)(CUcontext),
                                             CUresult (*pop)(CUcontext*)) noexcept {
    CUcontext context{};
    const auto status = get(reinterpret_cast<CUstream>(stream), &context);
    if (status != CUDA_SUCCESS) {
      return context_error("query stream context", status);
    }
    return select_context(context, push, pop);
  }

 private:
  static expected<void, Error> context_error(const char* operation, CUresult status) noexcept {
    Error error{ErrorCode::kFailure};
    try {
      error.message.assign("GPU-resident context selection: ")
          .append(operation)
          .append(" failed (CUDA driver status ")
          .append(std::to_string(static_cast<int>(status)))
          .append(")");
    } catch (...) {
      error.message.clear();
    }
    return make_unexpected(std::move(error));
  }
  [[nodiscard]] expected<void, Error> select_context(CUcontext context, CUresult (*push)(CUcontext),
                                                     CUresult (*pop)(CUcontext*)) noexcept {
    if (!context) {
      return context_error("select null stream context", CUDA_ERROR_INVALID_CONTEXT);
    }
    const auto status = push(context);
    if (status != CUDA_SUCCESS) {
      return context_error("push stream context", status);
    }
    selected_context_ = context;
    pop_ = pop;
    return {};
  }
  using PopContext = CUresult (*)(CUcontext*);
  PopContext pop_{};
  CUcontext selected_context_{};
};
}  // namespace holoscan::detail
