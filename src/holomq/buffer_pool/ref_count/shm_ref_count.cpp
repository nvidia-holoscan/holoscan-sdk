/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "buffer_pool/ref_count/shm_ref_count.hpp"

#include <holomq/logger.hpp>
#include "buffer_pool/csprng_id.hpp"
#include "buffer_pool/pool_layout.hpp"
#include "platform/host_utils.hpp"

#include <atomic>
#include <cassert>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <sstream>
#include <string>
#include <system_error>
#include <utility>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace holomq {

namespace {

[[nodiscard]] bool check_lock_free() noexcept {
  return std::atomic<std::uint32_t>::is_always_lock_free;
}

[[nodiscard]] std::string generate_shm_name(std::uint64_t owner_pid,
                                            std::uint32_t shm_ref_count_id) noexcept {
  std::ostringstream name;
  name << "/holomq_ref_" << std::hex << owner_pid << "_" << shm_ref_count_id;
  return name.str();
}

[[nodiscard]] std::byte* slots_base(void* mapped_base) noexcept {
  return static_cast<std::byte*>(mapped_base) + sizeof(ShmRefCountTable::Header);
}

/// Return the next per-process ref-count SHM segment id (\c buffer_pool/csprng_id.hpp).
[[nodiscard]] std::uint32_t allocate_shm_ref_count_id() noexcept {
  return detail::next_csprng_nonzero_u32_id();
}

#if !defined(_WIN32)
/// Unlink a stale ref-count SHM object left behind after a prior crash in this process.
///
/// Opens \p shm_name read-only and unlinks it only when the mapped header's \c owner_pid matches
/// \p owner_pid and every slot ref-count is zero. Returns \c false when the object is missing, in
/// use, owned by another process, or cannot be mapped.
[[nodiscard]] bool try_unlink_stale_ref_count_segment(const std::string& shm_name,
                                                      const std::uint64_t owner_pid) noexcept {
  const int fd = ::shm_open(shm_name.c_str(), O_RDWR, 0);
  if (fd < 0) {
    return false;
  }

  struct ::stat st{};
  if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(ShmRefCountTable::Header))) {
    ::close(fd);
    return false;
  }

  void* const mapped =
      ::mmap(nullptr, static_cast<std::size_t>(st.st_size), PROT_READ, MAP_SHARED, fd, 0);
  ::close(fd);
  if (mapped == MAP_FAILED) {
    return false;
  }

  const auto* const header = static_cast<const ShmRefCountTable::Header*>(mapped);
  // Snapshot once: the segment is peer-writable, so a live re-read of buffer_count in the loop
  // below could walk past the mapped region.
  const ShmRefCountTable::Header header_snapshot = *header;
  const bool owner_matches = header_snapshot.owner_pid == owner_pid;
  const std::uint32_t buffer_count = header_snapshot.buffer_count;
  const auto slots_bytes_or =
      checked_product(static_cast<std::size_t>(buffer_count), sizeof(ShmRefCountTable::Slot));
  const std::size_t expected_size =
      (!slots_bytes_or.has_value() ||
       slots_bytes_or.value() >
           (std::numeric_limits<std::size_t>::max() - sizeof(ShmRefCountTable::Header)))
          ? 0U
          : sizeof(ShmRefCountTable::Header) + slots_bytes_or.value();
  bool all_slots_zero = true;
  if (owner_matches && buffer_count > 0U && expected_size != 0U &&
      static_cast<std::size_t>(st.st_size) >= expected_size) {
    const auto* const slots = reinterpret_cast<const ShmRefCountTable::Slot*>(
        static_cast<const std::byte*>(mapped) + sizeof(ShmRefCountTable::Header));
    for (std::uint32_t index = 0U; index < buffer_count; ++index) {
      if (slots[index].ref_count.load(std::memory_order_relaxed) != 0U) {
        all_slots_zero = false;
        break;
      }
    }
  } else {
    all_slots_zero = false;
  }

  (void)::munmap(mapped, static_cast<std::size_t>(st.st_size));

  if (!owner_matches || !all_slots_zero) {
    return false;
  }

  return ::shm_unlink(shm_name.c_str()) == 0;
}

#endif

/// Exclusively create the ref-count shared-memory object named \p shm_name.
///
/// POSIX may reclaim a verified stale name and retry once. Windows never reclaims a name retained
/// by a live mapping handle. Return empty when creation fails.
[[nodiscard]] std::optional<SharedMemory> open_ref_count_shm_for_create(
    const std::string& shm_name, const std::uint64_t owner_pid, const std::size_t size) noexcept {
  SharedMemory shm = SharedMemory::create(shm_name, size);
  if (static_cast<bool>(shm)) {
    return shm;
  }

#if !defined(_WIN32)
  if (shm.error() == std::errc::file_exists &&
      try_unlink_stale_ref_count_segment(shm_name, owner_pid)) {
    shm = SharedMemory::create(shm_name, size);
    if (static_cast<bool>(shm)) {
      return shm;
    }
  }

#else
  // A native mapping name exists while any peer retains it. Never reclaim a live peer's name.
  static_cast<void>(owner_pid);
#endif
  return std::nullopt;
}

/// Maximum \c shm_open create attempts in \ref ShmRefCountMapping::create before failing.
constexpr int k_shm_ref_count_create_attempts = 16;

}  // namespace

std::size_t ShmRefCountTable::mapped_size_bytes(const std::uint32_t buffer_count) noexcept {
  const auto slots_bytes_or = checked_product(static_cast<std::size_t>(buffer_count), sizeof(Slot));
  if (!slots_bytes_or.has_value()) {
    return 0U;
  }
  const std::size_t slots_bytes = slots_bytes_or.value();
  if (slots_bytes > (std::numeric_limits<std::size_t>::max() - sizeof(Header))) {
    return 0U;
  }
  return sizeof(Header) + slots_bytes;
}

ShmRefCountTable::ShmRefCountTable(void* mapped_base) noexcept
    : header_(static_cast<const Header*>(mapped_base)),
      slots_(reinterpret_cast<Slot*>(slots_base(mapped_base))) {
  if (header_ != nullptr) {
    // One structure copy into process-local fields; never re-fetch buffer_count for bounds.
    capture_header_snapshot(*header_);
  }
}

ShmRefCountTable::ShmRefCountTable(void* mapped_base, Header header) noexcept {
  auto* const mapped_header = static_cast<Header*>(mapped_base);
  new (mapped_header) Header(header);
  header_ = mapped_header;
  slots_ = reinterpret_cast<Slot*>(slots_base(mapped_base));
  // Trust the create-time header argument, not a subsequent SHM re-read.
  capture_header_snapshot(header);
  for (std::uint32_t index = 0U; index < buffer_count_; ++index) {
    slot_at(index).ref_count.store(0U, std::memory_order_relaxed);
  }
}

ShmRefCountTable::Slot& ShmRefCountTable::slot_at(const std::uint32_t index) noexcept {
  assert(header_ != nullptr);
  assert(index < buffer_count_);
  assert(slots_ != nullptr);
  return slots_[index];
}

const ShmRefCountTable::Slot& ShmRefCountTable::slot_at(const std::uint32_t index) const noexcept {
  assert(header_ != nullptr);
  assert(index < buffer_count_);
  assert(slots_ != nullptr);
  return slots_[index];
}

bool ShmRefCountTable::matches_segment(const std::uint64_t owner_pid,
                                       const std::uint32_t shm_ref_count_id) const noexcept {
  return header_ != nullptr && owner_pid_ == owner_pid && shm_ref_count_id_ == shm_ref_count_id;
}

bool ShmRefCountTable::try_acquire_slot(const std::uint32_t index) noexcept {
  if (header_ == nullptr || slots_ == nullptr || index >= buffer_count_) {
    return false;
  }
  std::uint32_t expected = 0U;
  return slot_at(index).ref_count.compare_exchange_strong(
      expected, 1U, std::memory_order_acq_rel, std::memory_order_relaxed);
}

void ShmRefCountTable::add_ref(const std::uint32_t index) noexcept {
  if (header_ == nullptr || slots_ == nullptr || index >= buffer_count_) {
    return;
  }
  auto& ref_count = slot_at(index).ref_count;
  std::uint32_t expected = ref_count.load(std::memory_order_relaxed);
  while (expected != std::numeric_limits<std::uint32_t>::max()) {
    if (ref_count.compare_exchange_weak(
            expected, expected + 1U, std::memory_order_relaxed, std::memory_order_relaxed)) {
      return;
    }
  }
}

void ShmRefCountTable::release_ref(const std::uint32_t index) noexcept {
  if (header_ == nullptr || slots_ == nullptr || index >= buffer_count_) {
    return;
  }
  auto& ref_count = slot_at(index).ref_count;
  std::uint32_t expected = ref_count.load(std::memory_order_acquire);
  while (expected != 0U) {
    if (ref_count.compare_exchange_weak(
            expected, expected - 1U, std::memory_order_acq_rel, std::memory_order_relaxed)) {
      return;
    }
  }
}

std::uint32_t ShmRefCountTable::ref_count(const std::uint32_t index) const noexcept {
  if (header_ == nullptr || slots_ == nullptr || index >= buffer_count_) {
    return 0U;
  }
  return slot_at(index).ref_count.load(std::memory_order_acquire);
}

ShmRefCountMapping::ShmRefCountMapping(ShmRefCountTable table, SharedMemory shm) noexcept
    : shm_(std::move(shm)), table_(table) {}

ShmRefCountMapping::ShmRefCountMapping(ShmRefCountMapping&& other) noexcept : ShmRefCountMapping() {
  swap(*this, other);
}

ShmRefCountMapping& ShmRefCountMapping::operator=(ShmRefCountMapping&& other) noexcept {
  swap(*this, other);
  return *this;
}

auto ShmRefCountMapping::create(const std::uint32_t buffer_count) noexcept
    -> std::optional<ShmRefCountMappingPtr> {
  if (!check_lock_free()) {
    HOLOMQ_LOG_ERROR("SHM ref-count mapping failed: atomic not lock free");
    return std::nullopt;
  }
  if (buffer_count == 0U) {
    HOLOMQ_LOG_ERROR("SHM ref-count mapping failed: buffer count zero");
    return std::nullopt;
  }

  const std::size_t mapped_size = ShmRefCountTable::mapped_size_bytes(buffer_count);
  if (mapped_size == 0U) {
    HOLOMQ_LOG_ERROR("SHM ref-count mapping failed: mapped size overflow");
    return std::nullopt;
  }

  const std::uint64_t owner_pid = static_cast<std::uint64_t>(platform::process_id());

  // Retry with a fresh shm_ref_count_id when O_EXCL fails (e.g. orphaned segment after a prior
  // crash with the same owner PID). Fail closed after a bounded number of attempts.
  for (int attempt = 0; attempt < k_shm_ref_count_create_attempts; ++attempt) {
    const std::uint32_t shm_ref_count_id = allocate_shm_ref_count_id();
    const std::string shm_name = generate_shm_name(owner_pid, shm_ref_count_id);

    auto shm_or = open_ref_count_shm_for_create(shm_name, owner_pid, mapped_size);
    if (!shm_or.has_value()) {
      continue;
    }
    SharedMemory shm = std::move(shm_or).value();

    if (!shm.map_and_seal(mapped_size)) {
      HOLOMQ_LOG_ERROR("SHM ref-count mapping failed: {}", shm.error().message());
      return std::nullopt;
    }

    const ShmRefCountTable table(
        shm.mapped_base(), ShmRefCountTable::Header(owner_pid, shm_ref_count_id, buffer_count));

    ShmRefCountMappingPtr mapping{new (std::nothrow) ShmRefCountMapping(table, std::move(shm))};
    if (!mapping) {
      HOLOMQ_LOG_ERROR("SHM ref-count mapping failed: allocation failed");
      return std::nullopt;
    }
    return mapping;
  }

  HOLOMQ_LOG_ERROR("SHM ref-count mapping failed: exclusive creation failed after retries");
  return std::nullopt;
}

auto ShmRefCountMapping::attach(const std::uint64_t owner_pid,
                                const std::uint32_t shm_ref_count_id) noexcept
    -> std::optional<ShmRefCountMappingPtr> {
  if (!check_lock_free()) {
    HOLOMQ_LOG_ERROR("SHM ref-count mapping failed: atomic not lock free");
    return std::nullopt;
  }

  // Attach to the shared memory object
  SharedMemory shm = SharedMemory::open(generate_shm_name(owner_pid, shm_ref_count_id));
  if (!shm) {
    HOLOMQ_LOG_ERROR("SHM ref-count open failed: {}", shm.error().message());
    return std::nullopt;
  }

  // Windows returns the captured logical size; POSIX preserves its native fstat size.
  std::uint64_t segment_bytes = 0U;
  if (!shm.size_bytes(&segment_bytes)) {
    HOLOMQ_LOG_ERROR("SHM ref-count size query failed: {}", shm.error().message());
    return std::nullopt;
  }
  const std::size_t mapped_size = static_cast<std::size_t>(segment_bytes);
  if (mapped_size < sizeof(ShmRefCountTable::Header)) {
    HOLOMQ_LOG_ERROR("SHM ref-count mapping failed: segment too small");
    return std::nullopt;
  }

  // Map the shared memory
  if (!shm.map_and_seal(mapped_size)) {
    HOLOMQ_LOG_ERROR("SHM ref-count mapping failed: {}", shm.error().message());
    return std::nullopt;
  }
  // Create the ref-count table
  const ShmRefCountTable table(shm.mapped_base());
  if (table.buffer_count() == 0U) {
    HOLOMQ_LOG_ERROR("SHM ref-count mapping failed: buffer count zero");
    return std::nullopt;
  }

  const std::size_t expected_size = ShmRefCountTable::mapped_size_bytes(table.buffer_count());
  if (expected_size == 0U) {
    HOLOMQ_LOG_ERROR("SHM ref-count mapping failed: invalid buffer count");
    return std::nullopt;
  }
  if (mapped_size < expected_size) {
    HOLOMQ_LOG_ERROR("SHM ref-count mapping failed: segment smaller than header layout");
    return std::nullopt;
  }

  // Validate the ref-count table
  if (!table.matches_segment(owner_pid, shm_ref_count_id)) {
    HOLOMQ_LOG_ERROR("SHM ref-count mapping failed: header mismatch");
    return std::nullopt;
  }

  ShmRefCountMappingPtr mapping{new (std::nothrow) ShmRefCountMapping(table, std::move(shm))};
  if (!mapping) {
    HOLOMQ_LOG_ERROR("SHM ref-count mapping failed: allocation failed");
    return std::nullopt;
  }
  return mapping;
}

}  // namespace holomq
