/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

/// \file csprng_id.hpp
/// Cryptographically-random opaque id generation for holomq capability tokens and wire keys.
///
/// Holomq assigns per-object ids used as capability tokens (\c pool_cookie) and wire identifiers
/// (\c shm_ref_count_id). These ids are generated with the operating system CSPRNG so that they are
/// unpredictable to any process that has not observed them on a trusted channel, and so that
/// observing one id does not help an adversary predict any other.
///
/// ## Algorithm
///
/// Windows uses \c BCryptGenRandom with the system-preferred RNG and aborts on failure.
/// Linux uses \c getrandom(2) (blocking mode, no flags) and retries on \c EINTR; any other
/// error or partial read is treated as a fatal invariant violation. The loop repeats until a
/// non-zero value is produced (zero is reserved as invalid on holomq wires).
///
/// ## Callers
///
/// - \c shm_ref_count_id (32-bit wire field; use \ref next_csprng_nonzero_u32_id)
/// - \c shm_pool_id (32-bit wire field, host payload SHM segment id; use
///   \ref next_csprng_nonzero_u32_id)
/// - \c pool_cookie / \c gen_pool_cookie (64-bit capability token; use \ref next_csprng_nonzero_id)

#include <cerrno>
#include <cstdint>
#include <cstdlib>

#if defined(_WIN32)
#include <windows.h>

#include <bcrypt.h>
#else
#include <sys/random.h>
#endif

namespace holomq {
namespace detail {

/// Return a cryptographically-random 64-bit id from the operating system CSPRNG.
/// Never returns \c 0 (reserved as invalid on holomq wires).
[[nodiscard]] inline std::uint64_t next_csprng_nonzero_id() noexcept {
  std::uint64_t x = 0;
  do {
#if defined(_WIN32)
    if (::BCryptGenRandom(nullptr,
                          reinterpret_cast<PUCHAR>(&x),
                          static_cast<ULONG>(sizeof(x)),
                          BCRYPT_USE_SYSTEM_PREFERRED_RNG) != 0) {
      std::abort();
    }
#else
    ssize_t r;
    do {
      r = ::getrandom(&x, sizeof(x), 0);
    } while (r < 0 && errno == EINTR);
    // getrandom with count <= 256 and blocking mode never partially reads or errors on
    // Linux >= 3.17 once the entropy pool is initialised. Abort rather than spin or return
    // a biased value.
    if (r != static_cast<ssize_t>(sizeof(x))) {
      std::abort();
    }
#endif
  } while (x == 0U);
  return x;
}

/// Return a cryptographically-random 32-bit id from the operating system CSPRNG.
/// Never returns \c 0 (reserved as invalid on holomq wires).
[[nodiscard]] inline std::uint32_t next_csprng_nonzero_u32_id() noexcept {
  std::uint32_t x = 0;
  do {
#if defined(_WIN32)
    if (::BCryptGenRandom(nullptr,
                          reinterpret_cast<PUCHAR>(&x),
                          static_cast<ULONG>(sizeof(x)),
                          BCRYPT_USE_SYSTEM_PREFERRED_RNG) != 0) {
      std::abort();
    }
#else
    ssize_t r;
    do {
      r = ::getrandom(&x, sizeof(x), 0);
    } while (r < 0 && errno == EINTR);
    if (r != static_cast<ssize_t>(sizeof(x))) {
      std::abort();
    }
#endif
  } while (x == 0U);
  return x;
}

}  // namespace detail
}  // namespace holomq
