/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#if !defined(_WIN32)
#include "../../scoped_file_descriptor.hpp"
#endif

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <system_error>
#include <utility>

namespace holomq {

/// Owns a native shared-memory object and its mapped payload.
/// Windows names are session-local and live until the last participant releases the object.
/// POSIX creators unlink their names on teardown while existing peer mappings remain valid.
class SharedMemory {
 public:
  SharedMemory() noexcept;

  /// Exclusively create a named object with exactly \p size logical payload bytes.
  /// On failure return an empty owner with an \ref error diagnostic.
  [[nodiscard]] static SharedMemory create(std::string name, std::size_t size) noexcept;

  /// Open an existing object and capture its logical payload size for subsequent bounds checks.
  [[nodiscard]] static SharedMemory open(std::string name) noexcept;

  /// Report the captured payload byte size. Windows excludes its prefix and allocation padding;
  /// POSIX preserves the native fstat size, including any OS-specific SHM size rounding.
  /// Leave \p out_size unchanged on failure.
  [[nodiscard]] bool size_bytes(std::uint64_t* out_size) noexcept;

  /// Map at most the captured logical size and release any mutable backing-file descriptor.
  /// Fixed-size Windows mapping handles remain owned until their views are unmapped.
  [[nodiscard]] bool map_and_seal(std::size_t size) noexcept;

  /// Return the last setup failure, retaining native diagnostics for OS errors.
  [[nodiscard]] const std::error_code& error() const noexcept { return error_; }

#if !defined(_WIN32)
  /// Opens or creates the named object. When \c create is \c true, uses \c O_CREAT | \c O_RDWR | \c
  /// O_EXCL only (no fallback if the name already exists). Unlinks the name on destruction when
  /// create succeeds. When \c create is \c false, opens an existing object with \c O_RDWR. Leaves
  /// the fd empty if
  /// \c shm_open fails.
  SharedMemory(std::string name, bool create) noexcept;
#endif

  SharedMemory(SharedMemory&&) noexcept;
  SharedMemory& operator=(SharedMemory&&) noexcept;
  SharedMemory(const SharedMemory&) = delete;
  SharedMemory& operator=(const SharedMemory&) = delete;

  ~SharedMemory();

  [[nodiscard]] explicit operator bool() const noexcept;

  [[nodiscard]] const std::string& name() const noexcept { return name_; }

#if !defined(_WIN32)
  [[nodiscard]] const ScopedFileDescriptor& fd() const noexcept { return fd_; }

  [[nodiscard]] int fd_get() const noexcept { return fd_.get(); }

  [[nodiscard]] bool has_unlinker() const noexcept { return unlinker_.has_value(); }
#endif

  [[nodiscard]] bool is_mapped() const noexcept;

  [[nodiscard]] void* mapped_base() const noexcept;

  [[nodiscard]] std::size_t mapped_size() const noexcept;

#if !defined(_WIN32)
  /// Maps \c size bytes from the open fd. Returns \c false if already mapped or \c mmap fails.
  [[nodiscard]] bool map(std::size_t size) noexcept;

  /// Closes the fd without unmapping. Safe to call after a successful \ref map: the mmap holds
  /// its own inode reference. Prevents this process from using its fd for ftruncate post-mmap.
  void close_fd() noexcept { fd_.reset(); }
#endif

  friend void swap(SharedMemory& lhs, SharedMemory& rhs) noexcept {
    using std::swap;
    swap(lhs.name_, rhs.name_);
    swap(lhs.logical_size_, rhs.logical_size_);
    swap(lhs.error_, rhs.error_);
#if defined(_WIN32)
    swap(lhs.native_, rhs.native_);
#else
    swap(lhs.fd_, rhs.fd_);
    swap(lhs.unlinker_, rhs.unlinker_);
    swap(lhs.mapping_, rhs.mapping_);
#endif
  }

 private:
#if defined(_WIN32)
  struct NativeState;
#else
  class Mapping {
   public:
    Mapping() noexcept = default;

    Mapping(void* base, std::size_t size) noexcept;

    Mapping(Mapping&&) noexcept;
    Mapping& operator=(Mapping&&) noexcept;
    Mapping(const Mapping&) = delete;
    Mapping& operator=(const Mapping&) = delete;

    ~Mapping();

    [[nodiscard]] void* base() const noexcept { return base_; }

    [[nodiscard]] std::size_t size() const noexcept { return size_; }

   private:
    void* base_{nullptr};
    std::size_t size_{0};
  };

  class Unlinker {
   public:
    Unlinker() noexcept = default;

    explicit Unlinker(std::string shm_name) noexcept;

    Unlinker(Unlinker&&) noexcept;
    Unlinker& operator=(Unlinker&&) noexcept;
    Unlinker(const Unlinker&) = delete;
    Unlinker& operator=(const Unlinker&) = delete;

    ~Unlinker();

    void reset() noexcept;

   private:
    std::string shm_name_;
  };
#endif

  std::string name_;
  std::uint64_t logical_size_{0U};
  std::error_code error_;
#if defined(_WIN32)
  std::unique_ptr<NativeState> native_;
#else
  ScopedFileDescriptor fd_;
  std::optional<Unlinker> unlinker_;
  std::optional<Mapping> mapping_;
#endif
};

}  // namespace holomq
