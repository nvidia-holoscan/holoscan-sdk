/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string_view>

#include <cuda_runtime_api.h>

#include <holoscan/core/domain/dlpack_utils.hpp>
#include <holoscan/core/domain/tensor.hpp>
#include <holoscan/core/expected.hpp>
#include <holoscan/core/sample.hpp>

#include "../compiler/execution_plan_state.hpp"
#include "../core/diagnostic_context.hpp"
#include "../core/domain/tensor_access.hpp"
#include "../core/tensor_contract_comparison.hpp"

namespace holoscan::detail {

/// Restore the ambient CUDA device after a bounded Channel scan or import operation.
class CudaDeviceCursor final {
 public:
  CudaDeviceCursor() noexcept : active_(cudaGetDevice(&previous_) == cudaSuccess) {
    current_ = previous_;
  }

  CudaDeviceCursor(const CudaDeviceCursor&) = delete;
  CudaDeviceCursor& operator=(const CudaDeviceCursor&) = delete;

  ~CudaDeviceCursor() { static_cast<void>(restore()); }

  [[nodiscard]] bool active() const noexcept { return active_; }

  [[nodiscard]] bool select(const DeviceId requested) noexcept {
    if (!active_) {
      return false;
    }
    if (!requested.valid()) {
      return restore();
    }
    if (current_ != requested.value) {
      if (cudaSetDevice(requested.value) != cudaSuccess) {
        return false;
      }
      current_ = requested.value;
    }
    return true;
  }

  [[nodiscard]] bool initialize(const DeviceId requested = {}) noexcept {
    return select(requested) && cudaFree(nullptr) == cudaSuccess;
  }

  [[nodiscard]] bool restore() noexcept {
    if (!active_ || current_ == previous_) {
      return active_;
    }
    if (cudaSetDevice(previous_) != cudaSuccess) {
      return false;
    }
    current_ = previous_;
    return true;
  }

  // A final-owner callback can change this thread's CUDA device without updating the cursor.
  // Reconcile the cache with the real device before restoring the ambient selection.
  [[nodiscard]] bool restore_after_callback() noexcept {
    if (!active_ || cudaGetDevice(&current_) != cudaSuccess) {
      active_ = false;
      return false;
    }
    return restore();
  }

 private:
  int previous_{};
  int current_{};
  bool active_{};
};

/// Clear borrowed Tensor scratch before its backing vector leaves the current operation.
class TensorScratchReset final {
 public:
  explicit TensorScratchReset(std::span<Tensor> tensors) noexcept : tensors_(tensors) {}
  TensorScratchReset(const TensorScratchReset&) = delete;
  TensorScratchReset& operator=(const TensorScratchReset&) = delete;
  ~TensorScratchReset() {
    for (auto& tensor : tensors_) {
      tensor = Tensor{};
    }
  }

 private:
  std::span<Tensor> tensors_;
};

/// Own one cold-allocated block with an explicit alignment contract.
class AlignedBlock {
 public:
  AlignedBlock() = default;
  AlignedBlock(const AlignedBlock&) = delete;
  AlignedBlock& operator=(const AlignedBlock&) = delete;
  AlignedBlock(AlignedBlock&& other) noexcept;
  AlignedBlock& operator=(AlignedBlock&& other) noexcept;
  ~AlignedBlock();

  [[nodiscard]] static expected<AlignedBlock, Error> create(std::size_t size,
                                                            std::size_t alignment) noexcept;

  [[nodiscard]] void* data() noexcept { return data_; }
  [[nodiscard]] const void* data() const noexcept { return data_; }

 private:
  void reset() noexcept;

  void* data_{};
  std::size_t alignment_{alignof(std::max_align_t)};
};

/// Own the fixed-capacity, address-stable claims protecting retained Channel samples.
class ReadClaimPool {
 public:
  struct Slot {
    ReadClaimPool* pool{};
    std::atomic<std::uint32_t> references{};
    std::atomic<bool> in_use{};
  };

  [[nodiscard]] static expected<ReadClaimPool*, Error> create(std::size_t capacity) noexcept;

  [[nodiscard]] expected<PublishedReadClaimBinding, Error> acquire() noexcept {
    for (std::size_t index = 0U; index < capacity_; ++index) {
      Slot& slot = slots_[index];
      bool available = false;
      if (slot.in_use.compare_exchange_strong(
              available, true, std::memory_order_acquire, std::memory_order_relaxed)) {
        slot.references.store(1U, std::memory_order_relaxed);
        live_claims_.fetch_add(1U, std::memory_order_release);
        references_.fetch_add(1U, std::memory_order_relaxed);
        return PublishedReadClaimBinding{
            .state = &slot,
            .retain = &retain,
            .release = &release,
        };
      }
    }
    return make_unexpected(Error{ErrorCode::kResourceExhausted});
  }

  void release_owner() noexcept;

  [[nodiscard]] bool has_live_claims() const noexcept {
    return live_claims_.load(std::memory_order_acquire) != 0U;
  }

 private:
  explicit ReadClaimPool(std::size_t capacity);

  static void retain(void* opaque) noexcept {
    auto& slot = *static_cast<Slot*>(opaque);
    slot.references.fetch_add(1U, std::memory_order_relaxed);
  }

  static void release(void* opaque) noexcept {
    auto& slot = *static_cast<Slot*>(opaque);
    if (slot.references.fetch_sub(1U, std::memory_order_acq_rel) != 1U) {
      return;
    }
    slot.in_use.store(false, std::memory_order_release);
    ReadClaimPool* const pool = slot.pool;
    pool->live_claims_.fetch_sub(1U, std::memory_order_acq_rel);
    if (pool->references_.fetch_sub(1U, std::memory_order_acq_rel) == 1U) {
      delete pool;
    }
  }

  // Runtime capacity is frozen before construction, while Slot contains atomics and is not
  // relocatable. A single fixed-capacity allocation therefore preserves stable slot addresses.
  // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays)
  std::unique_ptr<Slot[]> slots_;
  std::size_t capacity_{};
  std::atomic<std::uint32_t> references_{1U};
  std::atomic<std::uint32_t> live_claims_{};
};

/// Name one element type as `code:bits:lanes`.
struct TensorDtypeCode {
  DLDataType dtype;
};

/// Name the element types one form admits.
struct AdmittedTensorDtypes {
  std::span<const DLDataType> dtypes;
};

/// Name the ranks one form admits.
struct AdmittedTensorRanks {
  std::uint32_t mask;
};

/// Name what the closest of several declared forms requires.
struct ClosestTensorForm {
  std::string_view required;
  std::size_t count;
};

}  // namespace holoscan::detail

template <>
struct fmt::formatter<holoscan::detail::TensorDtypeCode> : fmt::formatter<std::string_view> {
  auto format(const holoscan::detail::TensorDtypeCode& value, fmt::format_context& context) const {
    return fmt::format_to(
        context.out(), "{}:{}:{}", value.dtype.code, value.dtype.bits, value.dtype.lanes);
  }
};

template <>
struct fmt::formatter<holoscan::detail::AdmittedTensorDtypes> : fmt::formatter<std::string_view> {
  auto format(const holoscan::detail::AdmittedTensorDtypes& value,
              fmt::format_context& context) const {
    auto out = fmt::format_to(context.out(), "one of {{");
    for (std::size_t index = 0U; index < value.dtypes.size(); ++index) {
      out = fmt::format_to(out,
                           "{}{}",
                           index == 0U ? "" : ", ",
                           holoscan::detail::TensorDtypeCode{value.dtypes[index]});
    }
    return fmt::format_to(out, "}}");
  }
};

template <>
struct fmt::formatter<holoscan::detail::AdmittedTensorRanks> : fmt::formatter<std::string_view> {
  auto format(const holoscan::detail::AdmittedTensorRanks& value,
              fmt::format_context& context) const {
    auto out = fmt::format_to(context.out(), "one of {{");
    bool first = true;
    for (std::uint32_t rank = 0U; rank < 32U; ++rank) {
      if (((value.mask >> rank) & 1U) != 0U) {
        out = fmt::format_to(out, "{}{}", first ? "" : ", ", rank);
        first = false;
      }
    }
    return fmt::format_to(out, "}}");
  }
};

template <>
struct fmt::formatter<holoscan::detail::ClosestTensorForm> : fmt::formatter<std::string_view> {
  auto format(const holoscan::detail::ClosestTensorForm& value,
              fmt::format_context& context) const {
    return fmt::format_to(
        context.out(), "{} (closest of {} declared forms)", value.required, value.count);
  }
};

namespace holoscan::detail {

// Retain only the first mismatch. Formatting runs on a rejected output, into owned fixed storage;
// callers that only validate retain the existing allocation-free predicate path.
template <typename Provided, typename Required>
inline bool capture_tensor_mismatch(TensorContractMismatchCapture* capture, std::string_view field,
                                    const Provided& provided, const Required& required,
                                    std::optional<std::size_t> axis = std::nullopt) noexcept {
  if (capture == nullptr || capture->field[0] != '\0') {
    return false;
  }
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
  try {
#endif
    const auto write = [&](auto& destination, const auto& value) {
      const auto capacity = destination.size();
      const auto result = fmt::format_to_n(destination.data(), capacity - 1U, "{}", value);
      destination[std::min(result.size, capacity - 1U)] = '\0';
      capture->truncated = capture->truncated || result.size >= capacity;
    };
    if (axis) {
      const auto result = fmt::format_to_n(
          capture->field.data(), capture->field.size() - 1U, "axes[{}].{}", *axis, field);
      capture->field[std::min(result.size, capture->field.size() - 1U)] = '\0';
      capture->truncated = result.size >= capture->field.size();
    } else {
      write(capture->field, field);
    }
    write(capture->provided, provided);
    write(capture->required, required);
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
  } catch (...) {
    capture->truncated = true;
  }
#endif
  return false;
}

inline MemoryKind tensor_snapshot_memory_kind(const TensorAccessSnapshot& snapshot) noexcept {
  switch (snapshot.device.device_type) {
    case kDLCPU:
      return MemoryKind::kHost;
    case kDLCUDAHost:
      return MemoryKind::kPinnedHost;
    case kDLCUDA:
      return MemoryKind::kCudaDevice;
    case kDLCUDAManaged:
      return MemoryKind::kCudaManaged;
    default:
      return MemoryKind::kUnknown;
  }
}

inline bool capture_tensor_dtype_mismatch(TensorContractMismatchCapture* capture,
                                          DLDataType provided, DLDataType required) noexcept {
  if (provided.code != required.code) {
    return capture_tensor_mismatch(capture, "dtype.code", provided.code, required.code);
  }
  if (provided.bits != required.bits) {
    return capture_tensor_mismatch(capture, "dtype.bits", provided.bits, required.bits);
  }
  return capture_tensor_mismatch(capture, "dtype.lanes", provided.lanes, required.lanes);
}

/// Check DLPack's device conventions against the private storage placement.
[[nodiscard]] inline bool tensor_snapshot_matches_device(const TensorAccessSnapshot& snapshot,
                                                         MemoryKind memory_kind,
                                                         DeviceId device) noexcept {
  switch (memory_kind) {
    case MemoryKind::kHost:
      return !device.valid() && snapshot.device.device_type == kDLCPU &&
             snapshot.device.device_id == 0;
    case MemoryKind::kPinnedHost:
      // DLPack fixes pinned-host device_id at zero; the private device selects HoloMQ sync.
      return snapshot.device.device_type == kDLCUDAHost && snapshot.device.device_id == 0;
    case MemoryKind::kCudaDevice:
      return device.valid() && snapshot.device.device_type == kDLCUDA &&
             snapshot.device.device_id == device.value;
    case MemoryKind::kCudaManaged:
      // Managed DLPack device_id is zero, independently of the private execution DeviceId.
      return device.valid() && snapshot.device.device_type == kDLCUDAManaged &&
             snapshot.device.device_id == 0;
    case MemoryKind::kUnknown:
    default:
      return false;
  }
}

/// Return whether a trusted Tensor snapshot fits one compiler-frozen storage envelope.
[[nodiscard]] inline bool tensor_snapshot_matches_plan(
    const TensorAccessSnapshot& snapshot, const std::uint64_t max_byte_span,
    const MemoryKind memory_kind, const DeviceId device,
    TensorContractMismatchCapture* capture = nullptr) noexcept {
  if (!snapshot.initialized || !snapshot.valid) {
    return capture_tensor_mismatch(capture, "snapshot", "invalid", "initialized and valid");
  }
  if (memory_kind == MemoryKind::kUnknown) {
    if (max_byte_span == 0U && !device.valid()) {
      return true;
    }
    return capture_tensor_mismatch(capture, "storage_plan", "unresolved", "resolved memory kind");
  }
  // Unpooled raw CUDA services carry placement only; their logical bounds live in the port
  // contract. Pool-backed services have a positive storage envelope validated at admission.
  const bool placement_only =
      max_byte_span == 0U &&
      (memory_kind == MemoryKind::kCudaDevice || memory_kind == MemoryKind::kCudaManaged) &&
      device.valid();
  if (!placement_only && (max_byte_span == 0U || snapshot.byte_span > max_byte_span)) {
    return capture_tensor_mismatch(capture, "max_byte_span", snapshot.byte_span, max_byte_span);
  }
  const bool matches = tensor_snapshot_matches_device(snapshot, memory_kind, device);
  if (matches || capture == nullptr) {
    return matches;
  }
  if (tensor_snapshot_memory_kind(snapshot) != memory_kind) {
    return capture_tensor_mismatch(capture,
                                   "memory_kind",
                                   tensor_memory_name(tensor_snapshot_memory_kind(snapshot)),
                                   tensor_memory_name(memory_kind));
  }
  if ((memory_kind == MemoryKind::kHost && device.valid()) ||
      ((memory_kind == MemoryKind::kCudaDevice || memory_kind == MemoryKind::kCudaManaged) &&
       !device.valid())) {
    return capture_tensor_mismatch(capture,
                                   "storage_plan.device",
                                   device.value,
                                   memory_kind == MemoryKind::kHost ? "absent" : "valid device");
  }
  return capture_tensor_mismatch(capture,
                                 "device_id",
                                 snapshot.device.device_id,
                                 memory_kind == MemoryKind::kCudaDevice ? device.value : 0);
}

[[nodiscard]] inline bool tensor_matches_field_contract(
    const Tensor& tensor, const TensorAccessSnapshot& snapshot,
    const TensorFieldServiceStorageContract& field) noexcept {
  if (!tensor_snapshot_matches_plan(
          snapshot, field.max_byte_span, field.memory_kind, field.device)) {
    return false;
  }
  if (field.rank && tensor.ndim() != static_cast<std::int32_t>(*field.rank)) {
    return false;
  }
  if (field.dtype) {
    const DLDataType actual = tensor.dtype();
    if (actual.code != field.dtype->code || actual.bits != field.dtype->bits ||
        actual.lanes != field.dtype->lanes) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] expected<DeviceId, Error> uniform_tensor_field_device(
    DeviceId fallback, std::span<const TensorFieldServiceStorageContract> fields) noexcept;

[[nodiscard]] inline bool tensor_matches_port_memory(
    const TensorAccessSnapshot& snapshot, MemoryKind memory_kind,
    TensorContractMismatchCapture* capture) noexcept {
  const bool memory_matches = [&]() noexcept {
    switch (memory_kind) {
      case MemoryKind::kHost:
        return snapshot.device.device_type == kDLCPU && snapshot.device.device_id == 0;
      case MemoryKind::kPinnedHost:
        return snapshot.device.device_type == kDLCUDAHost && snapshot.device.device_id == 0;
      case MemoryKind::kCudaDevice:
        return snapshot.device.device_type == kDLCUDA && snapshot.device.device_id >= 0;
      case MemoryKind::kCudaManaged:
        return snapshot.device.device_type == kDLCUDAManaged && snapshot.device.device_id == 0;
      case MemoryKind::kUnknown:
      default:
        return false;
    }
  }();
  if (!memory_matches) {
    if (tensor_snapshot_memory_kind(snapshot) != memory_kind ||
        memory_kind == MemoryKind::kUnknown) {
      return capture_tensor_mismatch(capture,
                                     "memory_kind",
                                     tensor_memory_name(tensor_snapshot_memory_kind(snapshot)),
                                     tensor_memory_name(memory_kind));
    }
    return capture_tensor_mismatch(capture,
                                   "device_id",
                                   snapshot.device.device_id,
                                   memory_kind == MemoryKind::kCudaDevice ? ">= 0" : "0");
  }
  return true;
}

[[nodiscard]] inline bool tensor_matches_port_layout(
    const Tensor& tensor, const TensorAccessSnapshot& snapshot, const TensorRepresentation& layout,
    TensorContractMismatchCapture* capture = nullptr) noexcept {
  if (!snapshot.initialized || !snapshot.valid) {
    return capture_tensor_mismatch(capture, "snapshot", "invalid", "initialized and valid");
  }
  if (layout.memory_kind && !tensor_matches_port_memory(snapshot, *layout.memory_kind, capture)) {
    return false;
  }
  if (layout.dtype) {
    const DLDataType actual = tensor.dtype();
    if (actual.code != layout.dtype->code || actual.bits != layout.dtype->bits ||
        actual.lanes != layout.dtype->lanes) {
      return capture_tensor_dtype_mismatch(capture, actual, *layout.dtype);
    }
  }
  if (layout.rank && static_cast<std::uint32_t>(tensor.ndim()) != *layout.rank) {
    return capture_tensor_mismatch(capture, "rank", tensor.ndim(), *layout.rank);
  }
  return !layout.strides || *layout.strides == TensorStridePolicy::kBoundedStrided ||
         tensor.is_contiguous() ||
         capture_tensor_mismatch(capture, "strides", "strided", "contiguous");
}

[[nodiscard]] inline std::optional<std::uint64_t> tensor_axis_byte_stride(
    const Tensor& tensor, const std::size_t axis, const std::uint64_t item_bytes) noexcept {
  const auto shape = tensor.shape_span();
  if (axis >= shape.size()) {
    return std::nullopt;
  }
  const auto strides = tensor.dlpack_strides_span();
  if (!strides.empty()) {
    if (strides.size() != shape.size() || strides[axis] < 0 ||
        static_cast<std::uint64_t>(strides[axis]) >
            std::numeric_limits<std::uint64_t>::max() / item_bytes) {
      return std::nullopt;
    }
    return static_cast<std::uint64_t>(strides[axis]) * item_bytes;
  }
  std::uint64_t stride = item_bytes;
  for (std::size_t reverse = shape.size(); reverse > axis + 1U; --reverse) {
    if (shape[reverse - 1U] < 0) {
      return std::nullopt;
    }
    const auto extent =
        std::max<std::uint64_t>(static_cast<std::uint64_t>(shape[reverse - 1U]), 1U);
    if (stride > std::numeric_limits<std::uint64_t>::max() / extent) {
      return std::nullopt;
    }
    stride *= extent;
  }
  return stride;
}

[[nodiscard]] inline bool tensor_matches_port_bounds(
    const Tensor& tensor, const TensorAccessSnapshot& snapshot,
    const std::optional<std::uint32_t>& max_rank, const std::optional<std::uint64_t>& max_byte_span,
    std::span<const TensorAxisBounds> axes, TensorContractMismatchCapture* capture) noexcept {
  const auto rank = tensor.ndim();
  if (rank < 0) {
    return capture_tensor_mismatch(capture, "rank", rank, ">= 0");
  }
  if (max_rank && static_cast<std::uint32_t>(rank) > *max_rank) {
    return capture_tensor_mismatch(capture, "max_rank", rank, *max_rank);
  }
  if (max_byte_span && snapshot.byte_span > *max_byte_span) {
    return capture_tensor_mismatch(capture, "max_byte_span", snapshot.byte_span, *max_byte_span);
  }
  const auto shape = tensor.shape_span();
  if (axes.size() > shape.size()) {
    return capture_tensor_mismatch(capture, "axes", shape.size(), axes.size());
  }
  const std::uint64_t item_bytes = dlpack_dtype_item_size_bytes(tensor.dtype());
  if (item_bytes == 0U) {
    return capture_tensor_mismatch(capture, "dtype.item_bytes", item_bytes, "> 0");
  }
  for (std::size_t axis = 0U; axis < axes.size(); ++axis) {
    if (shape[axis] < 0 || static_cast<std::uint64_t>(shape[axis]) > axes[axis].max_extent) {
      return capture_tensor_mismatch(
          capture, "max_extent", shape[axis], axes[axis].max_extent, axis);
    }
    const auto stride = tensor_axis_byte_stride(tensor, axis, item_bytes);
    if (!stride ||
        (axes[axis].max_abs_stride_bytes != 0U && *stride > axes[axis].max_abs_stride_bytes)) {
      if (!stride) {
        return capture_tensor_mismatch(capture,
                                       "stride_bytes",
                                       "invalid or overflowing",
                                       "representable nonnegative stride",
                                       axis);
      }
      return capture_tensor_mismatch(
          capture, "max_abs_stride_bytes", *stride, axes[axis].max_abs_stride_bytes, axis);
    }
  }
  return true;
}

/// How far a Tensor gets through one form's checks, in the order they run.
enum class TensorFormProgress : std::uint8_t {
  kLayout = 0,   ///< An exact fact differs.
  kDtypes = 1,   ///< The element type is not among the admitted ones.
  kRanks = 2,    ///< The rank is not among the admitted ones.
  kBounds = 3,   ///< Element type and rank are admitted, but a bound is exceeded.
  kMatched = 4,  ///< Every fact of the form holds.
};

// A form's exact facts, admitted sets, and bounds must all hold for the Tensor. The first failure
// is captured when requested.
[[nodiscard]] inline TensorFormProgress tensor_alternative_progress(
    const Tensor& tensor, const TensorAccessSnapshot& snapshot, const TensorAlternativeRecord& form,
    TensorContractMismatchCapture* capture = nullptr) noexcept {
  if (!tensor_matches_port_layout(tensor, snapshot, form.representation, capture)) {
    return TensorFormProgress::kLayout;
  }
  const DLDataType dtype = tensor.dtype();
  const auto admitted = form.dtypes();
  if (!admitted.empty() &&
      std::none_of(admitted.begin(), admitted.end(), [dtype](const DLDataType listed) {
        return listed.code == dtype.code && listed.bits == dtype.bits &&
               listed.lanes == dtype.lanes;
      })) {
    capture_tensor_mismatch(
        capture, "dtype", TensorDtypeCode{dtype}, AdmittedTensorDtypes{admitted});
    return TensorFormProgress::kDtypes;
  }
  const auto rank = tensor.ndim();
  if (rank < 0 || static_cast<std::uint32_t>(rank) < form.min_rank) {
    capture_tensor_mismatch(capture, "min_rank", rank, form.min_rank);
    return TensorFormProgress::kRanks;
  }
  if (form.rank_mask != 0U && (rank < 0 || rank >= 32 ||
                               ((form.rank_mask >> static_cast<std::uint32_t>(rank)) & 1U) == 0U)) {
    capture_tensor_mismatch(capture, "rank", rank, AdmittedTensorRanks{form.rank_mask});
    return TensorFormProgress::kRanks;
  }
  if (!tensor_matches_port_bounds(
          tensor, snapshot, form.max_rank, form.max_byte_span, form.axes, capture)) {
    return TensorFormProgress::kBounds;
  }
  return TensorFormProgress::kMatched;
}

[[nodiscard]] inline bool tensor_matches_alternative(const Tensor& tensor,
                                                     const TensorAccessSnapshot& snapshot,
                                                     const TensorAlternativeRecord& form) noexcept {
  return tensor_alternative_progress(tensor, snapshot, form) == TensorFormProgress::kMatched;
}

// On rejection only, report the concrete first mismatch of the form that came closest to admitting
// the Tensor, so a bound failure names the bound and axis rather than only the form count.
inline bool capture_closest_tensor_form(const Tensor& tensor, const TensorAccessSnapshot& snapshot,
                                        std::span<const TensorAlternativeRecord> forms,
                                        TensorContractMismatchCapture* capture) noexcept {
  if (capture == nullptr || capture->field[0] != '\0' || forms.empty()) {
    return false;
  }
  std::size_t closest = 0U;
  auto best = TensorFormProgress::kLayout;
  for (std::size_t index = 0U; index < forms.size(); ++index) {
    const auto progress = tensor_alternative_progress(tensor, snapshot, forms[index]);
    if (index == 0U || progress > best) {
      closest = index;
      best = progress;
    }
  }
  TensorContractMismatchCapture form{};
  static_cast<void>(tensor_alternative_progress(tensor, snapshot, forms[closest], &form));
  std::array<char, 48U> field{};
  const auto written = fmt::format_to_n(
      field.data(), field.size() - 1U, "alternative[{}].{}", closest, form.field.data());
  field[std::min(written.size, field.size() - 1U)] = '\0';
  capture_tensor_mismatch(capture,
                          std::string_view{field.data()},
                          std::string_view{form.provided.data()},
                          ClosestTensorForm{form.required.data(), forms.size()});
  capture->truncated = capture->truncated || form.truncated || written.size >= field.size();
  return false;
}

[[nodiscard]] inline bool tensor_matches_port_contract(
    const Tensor& tensor, const TensorAccessSnapshot& snapshot,
    const TensorContractRecord& contract,
    TensorContractMismatchCapture* capture = nullptr) noexcept {
  if (!snapshot.initialized || !snapshot.valid) {
    return capture_tensor_mismatch(capture, "snapshot", "invalid", "initialized and valid");
  }
  // The summary is a necessary condition for every declared form, so it rejects most violations
  // before any form is examined.
  if (!tensor_matches_port_layout(tensor, snapshot, contract.representation, capture) ||
      !tensor_matches_port_bounds(
          tensor, snapshot, contract.max_rank, contract.max_byte_span, contract.axes, capture)) {
    return false;
  }
  if (contract.alternatives.empty() || std::any_of(contract.alternatives.begin(),
                                                   contract.alternatives.end(),
                                                   [&](const TensorAlternativeRecord& form) {
                                                     return tensor_matches_alternative(
                                                         tensor, snapshot, form);
                                                   })) {
    return true;
  }
  return capture_closest_tensor_form(tensor, snapshot, contract.alternatives, capture);
}

[[nodiscard]] inline bool tensor_matches_logical_requirements(
    const Tensor& tensor, const TensorBoundaryContractRecord& requirements,
    TensorContractMismatchCapture* capture = nullptr) noexcept {
  const auto rank = tensor.ndim();
  if (rank < 0) {
    return capture_tensor_mismatch(capture, "rank", rank, ">= 0");
  }
  const auto logical_rank = static_cast<std::uint32_t>(rank);
  if (requirements.rank && logical_rank != *requirements.rank) {
    return capture_tensor_mismatch(capture, "rank", logical_rank, *requirements.rank);
  }
  if (requirements.max_rank && logical_rank > *requirements.max_rank) {
    return capture_tensor_mismatch(capture, "max_rank", logical_rank, *requirements.max_rank);
  }
  if (requirements.dtype) {
    const DLDataType actual = tensor.dtype();
    if (actual.code != requirements.dtype->code || actual.bits != requirements.dtype->bits ||
        actual.lanes != requirements.dtype->lanes) {
      return capture_tensor_dtype_mismatch(capture, actual, *requirements.dtype);
    }
  }
  const auto shape = tensor.shape_span();
  if (shape.size() != static_cast<std::size_t>(rank)) {
    return capture_tensor_mismatch(capture, "shape.size", shape.size(), rank);
  }
  // A variable-rank contract carries one bound for each axis up to max_rank. The rank checks above
  // admit a lower actual rank, so bound only the axes this Tensor has.
  const std::size_t bounded_axes = std::min(shape.size(), requirements.axes.size());
  for (std::size_t axis = 0U; axis < bounded_axes; ++axis) {
    if (shape[axis] < 0 ||
        static_cast<std::uint64_t>(shape[axis]) > requirements.axes[axis].max_extent) {
      return capture_tensor_mismatch(
          capture, "max_extent", shape[axis], requirements.axes[axis].max_extent, axis);
    }
  }
  const std::uint64_t item_size = dlpack_dtype_item_size_bytes(tensor.dtype());
  if (item_size == 0U) {
    return capture_tensor_mismatch(capture, "dtype.item_bytes", item_size, "> 0");
  }
  for (std::size_t axis = 0U; axis < shape.size(); ++axis) {
    const auto stride = tensor_axis_byte_stride(tensor, axis, item_size);
    if (!stride) {
      return capture_tensor_mismatch(capture,
                                     "stride_bytes",
                                     "invalid or overflowing",
                                     "representable nonnegative stride",
                                     axis);
    }
    if (axis < requirements.axes.size() && requirements.axes[axis].max_abs_stride_bytes != 0U &&
        *stride > requirements.axes[axis].max_abs_stride_bytes) {
      return capture_tensor_mismatch(capture,
                                     "max_abs_stride_bytes",
                                     *stride,
                                     requirements.axes[axis].max_abs_stride_bytes,
                                     axis);
    }
  }
  // Recheck actual strides at the live boundary; admission alone cannot validate a peer's layout.
  return requirements.strides == TensorStridePolicy::kBoundedStrided ||
         (requirements.strides == TensorStridePolicy::kContiguousOnly && tensor.is_contiguous()) ||
         capture_tensor_mismatch(capture,
                                 "strides",
                                 tensor.is_contiguous() ? "contiguous" : "strided",
                                 tensor_stride_name(requirements.strides));
}

}  // namespace holoscan::detail
