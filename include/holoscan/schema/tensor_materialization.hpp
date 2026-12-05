/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cassert>
#include <cstddef>

#include <flatbuffers/flatbuffer_builder.h>

#include <holoscan/holoscan_schema_export.h>
#include <holoscan/core/domain/tensor.hpp>
#include <holoscan/core/errors.hpp>
#include <holoscan/core/expected.hpp>

#include "tensor_generated.h"

namespace holoscan::schema {

/// @brief Add a metadata-only Tensor table to a FlatBuffer builder.
///
/// The returned table contains shape, dtype, device, rank, and optional DLPack strides. Its
/// `data` vector is always absent, including while a \ref WithTensorMaterialization or
/// \ref WithTensorGather scope is active. The caller owns the builder and therefore controls its
/// storage bound and enclosing FlatBuffer root. An encoding exception resets the builder and
/// discards all offsets from that encoding attempt, including previously added fields. This
/// permits a new bounded encoding attempt without retaining a failed allocation's capacity.
///
/// @param builder FlatBuffer builder that will own the returned table.
/// @param tensor Tensor whose read-only metadata is serialized.
/// @return Tensor table offset on success, or Error for invalid metadata or exhausted builder
/// storage.
[[nodiscard]] HOLOSCAN_SCHEMA_EXPORT expected<flatbuffers::Offset<Tensor>, Error>
create_tensor_metadata(flatbuffers::FlatBufferBuilder& builder,
                       const holoscan::Tensor& tensor) noexcept;

/**
 * @brief Decode and validate a metadata-only generated Tensor table.
 *
 * @param tensor Generated Tensor table borrowed from an already verifier-valid enclosing root.
 * @return Core Tensor view metadata, or Error for invalid fields, arithmetic overflow, or a
 * nonempty embedded `data` vector.
 */
[[nodiscard]] HOLOSCAN_SCHEMA_EXPORT expected<TensorViewMetadata, Error> tensor_view_metadata(
    const schema::Tensor& tensor) noexcept;

/**
 * @brief Thread-local scope that forces Tensor bytes into FlatBuffer Tensor.data.
 *
 * The default schema path keeps Tensor data descriptor/sidecar-backed for local channels and only
 * serializes metadata. This opt-in scope is for cases that intentionally need byte
 * materialization, such as replay snapshots, network fallback payloads, or tests that verify
 * schema-only Tensor unpacking can reconstruct owned storage. Materializing bytes waits for the
 * Tensor's recorded producer readiness before reading its storage.
 *
 * On Windows, the schema library owns the scope state behind out-of-line methods. Callers and
 * schema codecs therefore share per-thread state without exporting thread-local data.
 */
class HOLOSCAN_SCHEMA_EXPORT WithTensorMaterialization {
 public:
#if defined(_WIN32)
  /// @brief Enable materialization on the calling thread; requires no active materialization scope.
  WithTensorMaterialization();

  /// @brief Disable materialization on the calling thread.
  ~WithTensorMaterialization();

  /// @brief Return whether materialization is enabled on the calling thread.
  static bool enabled() noexcept;
#else
  WithTensorMaterialization() {
    assert(!enabled_);
    enabled_ = true;
  }

  ~WithTensorMaterialization() { enabled_ = false; }

  static bool enabled() noexcept { return enabled_; }
#endif

  WithTensorMaterialization(const WithTensorMaterialization&) = delete;
  WithTensorMaterialization& operator=(const WithTensorMaterialization&) = delete;
  WithTensorMaterialization(WithTensorMaterialization&&) = delete;
  WithTensorMaterialization& operator=(WithTensorMaterialization&&) = delete;

 private:
#if !defined(_WIN32)
  inline static constinit thread_local bool enabled_ = false;
#endif
};

/// @brief Materialize Tensor bytes below a thread-local size threshold for this scope.
///
/// `WithTensorGather(0)` selects metadata-only/reference mode. A positive threshold materializes
/// smaller tensors and leaves larger tensors metadata-only. Nested scopes apply their own limit
/// and restore the enclosing scope's threshold on destruction, including exception unwinding.
/// Scopes must be destroyed in reverse order of construction.
class HOLOSCAN_SCHEMA_EXPORT WithTensorGather {
 public:
#if defined(_WIN32)
  /// @brief Apply the byte threshold on the calling thread until this scope exits.
  explicit WithTensorGather(std::size_t size_threshold_bytes = 1024);

  /// @brief Restore the enclosing scope's threshold, or disable gathering at the outermost exit.
  ~WithTensorGather();

  /// @brief Return whether a gather scope is active on the calling thread.
  static bool enabled() noexcept;
  /// @brief Return the innermost byte threshold on the calling thread, or zero without a scope.
  static std::size_t size_threshold_bytes() noexcept;
#else
  explicit WithTensorGather(std::size_t size_threshold_bytes = 1024)
      : previous_threshold_bytes_(size_threshold_bytes_) {
    ++nesting_level_;
    enabled_ = true;
    size_threshold_bytes_ = size_threshold_bytes;
  }

  ~WithTensorGather() {
    size_threshold_bytes_ = previous_threshold_bytes_;
    --nesting_level_;
    if (nesting_level_ == 0) {
      enabled_ = false;
      size_threshold_bytes_ = 0;
    }
  }

  static bool enabled() noexcept { return enabled_; }
  static std::size_t size_threshold_bytes() noexcept { return size_threshold_bytes_; }
#endif

  WithTensorGather(const WithTensorGather&) = delete;
  WithTensorGather& operator=(const WithTensorGather&) = delete;
  WithTensorGather(WithTensorGather&&) = delete;
  WithTensorGather& operator=(WithTensorGather&&) = delete;

 private:
  std::size_t previous_threshold_bytes_;
#if !defined(_WIN32)
  inline static constinit thread_local bool enabled_ = false;
  inline static constinit thread_local std::size_t size_threshold_bytes_ = 0;
  inline static constinit thread_local int nesting_level_ = 0;
#endif
};

}  // namespace holoscan::schema
