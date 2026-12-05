/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "buffer_pool/sync/cuda_stream_generation.hpp"

#include <cstdint>

namespace holomq {

bool stream_write_generation(CUstream_st* const stream, const CUdeviceptr address,
                             const std::uint64_t value) noexcept {
  if (stream == nullptr || address == 0U) {
    return false;
  }
  return cuStreamWriteValue64(reinterpret_cast<CUstream>(stream),
                              address,
                              value,
                              static_cast<unsigned long long>(CU_STREAM_WRITE_VALUE_DEFAULT)) ==
         CUDA_SUCCESS;
}

bool stream_wait_generation(CUstream_st* const stream, const CUdeviceptr address,
                            const std::uint64_t value) noexcept {
  if (stream == nullptr || address == 0U) {
    return false;
  }
  // CU_STREAM_WAIT_VALUE_GEQ does not use a plain >= comparison: the driver documents it as a
  // *cyclic* signed comparison, equivalent to static_cast<int64_t>(current - value) >= 0. A single
  // sentinel check (e.g. rejecting only UINT64_MAX) does not close the wedge this guards against:
  // with a current device word of 0, a forged value of INT64_MAX is still "not yet reached" under
  // that comparison and blocks the stream for an operationally unbounded time.
  //
  // A legitimate value is BufferPool::Impl::slot_generations_[index] (see buffer_pool_impl.hpp):
  // a process-local per-slot counter that starts at 0 and increments by 1 on every export. Reject
  // any value at or above kMaxPlausibleGeneration outright, rather than special-casing individual
  // sentinels: it leaves ~4.6e18 legitimate values of headroom (far beyond what any realistic
  // export rate could reach over a process lifetime) while rejecting the entire attacker-reachable
  // "far future" region, UINT64_MAX and INT64_MAX included.
  constexpr std::uint64_t kMaxPlausibleGeneration = std::uint64_t{1} << 62U;
  if (value >= kMaxPlausibleGeneration) {
    return false;
  }
  return cuStreamWaitValue64(reinterpret_cast<CUstream>(stream),
                             address,
                             value,
                             static_cast<unsigned long long>(CU_STREAM_WAIT_VALUE_GEQ)) ==
         CUDA_SUCCESS;
}

}  // namespace holomq
