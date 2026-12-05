/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <holomq/host_buffer_allocator.hpp>

#include <holomq/logger.hpp>
#include "buffer_pool/csprng_id.hpp"
#include "buffer_pool/host/shm_host_buffer_pool_memory.hpp"
#include "buffer_pool/ref_count/shared_memory.hpp"
#include "platform/host_utils.hpp"

#include <cstdint>
#include <memory>
#include <system_error>
#include <utility>

namespace holomq {

namespace {

/// Return the next per-process host payload SHM segment id.
///
/// CSPRNG-derived (see csprng_id.hpp) rather than a sequential 1, 2, 3, ... counter for two
/// reasons: repeated tests run inside containers with `--ipc=host`, where after an abort the
/// kernel can reuse the same PID while stale `/holomq_host_<pid>_<id>` objects still exist, so an
/// unpredictable id makes collision with the next process using that PID vanishingly unlikely; and
/// this id is a wire-visible capability alongside pool_cookie and shm_ref_count_id (see
/// csprng_id.hpp's Callers list), so it should carry the same unpredictability guarantee those
/// fields do rather than being derivable from pid + address as it was before.
[[nodiscard]] std::uint32_t allocate_shm_pool_id() noexcept {
  return detail::next_csprng_nonzero_u32_id();
}

constexpr int kShmPayloadCreateAttempts = 16;

}  // namespace

HostBufferAllocator default_host_buffer_allocator() {
  return [](const std::size_t payload_region_bytes,
            const bool payload_pinned,
            const unsigned int cuda_host_register_flags) -> std::unique_ptr<HostBufferPoolMemory> {
    if (payload_region_bytes == 0U) {
      return nullptr;
    }

    const std::uint64_t owner_pid = static_cast<std::uint64_t>(platform::process_id());
    SharedMemory shm;
    std::uint32_t shm_pool_id = 0U;
    for (int attempt = 0; attempt < kShmPayloadCreateAttempts; ++attempt) {
      shm_pool_id = allocate_shm_pool_id();
      shm = SharedMemory::create(ShmHostBufferPoolMemory::shm_name(owner_pid, shm_pool_id),
                                 payload_region_bytes);
      if (shm) {
        break;
      }
      if (shm.error() != std::errc::file_exists) {
        HOLOMQ_LOG_ERROR("host payload backing create failed: {}", shm.error().message());
        return nullptr;
      }
    }
    if (!shm) {
      HOLOMQ_LOG_ERROR("host payload backing create failed after retries: {}",
                       shm.error().message());
      return nullptr;
    }
    if (!shm.map_and_seal(payload_region_bytes)) {
      HOLOMQ_LOG_ERROR("host payload backing mapping failed: {}", shm.error().message());
      return nullptr;
    }

    auto backing = std::make_unique<ShmHostBufferPoolMemory>(std::move(shm),
                                                             payload_region_bytes,
                                                             shm_pool_id,
                                                             payload_pinned,
                                                             cuda_host_register_flags);
    if (backing->ptr() == nullptr) {
      HOLOMQ_LOG_ERROR("host payload backing create failed: mapped base is null");
      return nullptr;
    }
    if (!backing->host_registered()) {
      HOLOMQ_LOG_ERROR("host payload backing create failed: cuMemHostRegister failed (CUresult={})",
                       static_cast<int>(backing->host_register_result()));
      return nullptr;
    }
    return backing;
  };
}

}  // namespace holomq
