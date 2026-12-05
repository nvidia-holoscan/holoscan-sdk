/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <holoscan/core/tensor_contract.hpp>

#include "memory_kind_validation.hpp"
#include "tensor_contract_comparison.hpp"
#include "tensor_contract_resolution_internal.hpp"

#include "core/dl_data_type.hpp"

namespace holoscan {
namespace {

constexpr std::uint64_t kMaximumTensorByteSpanAlignment = 1ULL << 30U;

[[nodiscard]] bool valid_expression_shape(
    const std::vector<detail::TensorByteSpanAuthoringNode>& nodes) noexcept {
  if (nodes.empty() || nodes.size() > kMaximumTensorByteSpanExpressionNodes) {
    return false;
  }
  for (std::size_t index = 0U; index < nodes.size(); ++index) {
    const auto& node = nodes[index];
    if (node.depth == 0U || node.depth > kMaximumTensorByteSpanExpressionDepth) {
      return false;
    }
    const bool binary = node.operation == TensorByteSpanOperation::kMultiply ||
                        node.operation == TensorByteSpanOperation::kCeilingDivide ||
                        node.operation == TensorByteSpanOperation::kMaximum;
    if (binary && (node.left >= index || node.right >= index)) {
      return false;
    }
    if (node.operation == TensorByteSpanOperation::kAlignUp && node.left >= index) {
      return false;
    }
  }
  return true;
}

}  // namespace

TensorByteSpanExpression::TensorByteSpanExpression(detail::TensorByteSpanAuthoringNode node)
    : nodes_{std::move(node)} {
  if (nodes_.front().operation == TensorByteSpanOperation::kPositiveConstant &&
      nodes_.front().value == 0U) {
    invalid_reason_ = TensorByteSpanExpressionInvalidReason::kNonPositiveConstant;
    return;
  }
  if (nodes_.front().operation == TensorByteSpanOperation::kParameterProjection &&
      (!nodes_.front().projection ||
       nodes_.front().projection.stable_id.size() > kMaximumTensorByteSpanProjectionIdBytes ||
       nodes_.front().projection.dependencies.size() >
           kMaximumTensorByteSpanExpressionDependencies)) {
    invalid_reason_ = TensorByteSpanExpressionInvalidReason::kProjectionInvalid;
    return;
  }
  invalid_reason_ = TensorByteSpanExpressionInvalidReason::kNone;
}

TensorByteSpanExpression TensorByteSpanExpression::combine(
    const TensorByteSpanExpression& right, TensorByteSpanOperation operation) const {
  TensorByteSpanExpression result;
  if (invalid_reason_ != TensorByteSpanExpressionInvalidReason::kNone) {
    result.invalid_reason_ = invalid_reason_;
    return result;
  }
  if (right.invalid_reason_ != TensorByteSpanExpressionInvalidReason::kNone) {
    result.invalid_reason_ = right.invalid_reason_;
    return result;
  }
  if (nodes_.empty() || right.nodes_.empty()) {
    result.invalid_reason_ = TensorByteSpanExpressionInvalidReason::kEmpty;
    return result;
  }
  if (nodes_.size() + right.nodes_.size() + 1U > kMaximumTensorByteSpanExpressionNodes) {
    result.invalid_reason_ = TensorByteSpanExpressionInvalidReason::kNodeLimitExceeded;
    return result;
  }
  result.nodes_ = nodes_;
  const std::uint32_t offset = static_cast<std::uint32_t>(result.nodes_.size());
  result.nodes_.reserve(nodes_.size() + right.nodes_.size() + 1U);
  for (auto node : right.nodes_) {
    const bool binary = node.operation == TensorByteSpanOperation::kMultiply ||
                        node.operation == TensorByteSpanOperation::kCeilingDivide ||
                        node.operation == TensorByteSpanOperation::kMaximum;
    if (binary) {
      node.left += offset;
      node.right += offset;
    } else if (node.operation == TensorByteSpanOperation::kAlignUp) {
      node.left += offset;
    }
    result.nodes_.push_back(std::move(node));
  }
  const std::uint16_t depth =
      static_cast<std::uint16_t>(std::max(nodes_.back().depth, right.nodes_.back().depth) + 1U);
  if (depth > kMaximumTensorByteSpanExpressionDepth) {
    result.nodes_.clear();
    result.invalid_reason_ = TensorByteSpanExpressionInvalidReason::kDepthLimitExceeded;
    return result;
  }
  result.nodes_.push_back(detail::TensorByteSpanAuthoringNode{
      .operation = operation,
      .left = static_cast<std::uint32_t>(nodes_.size() - 1U),
      .right = static_cast<std::uint32_t>(result.nodes_.size() - 1U),
      .depth = depth,
  });
  result.invalid_reason_ = valid_expression_shape(result.nodes_)
                               ? TensorByteSpanExpressionInvalidReason::kNone
                               : TensorByteSpanExpressionInvalidReason::kInvalidOperand;
  return result;
}

TensorByteSpanExpression TensorByteSpanExpression::multiplied_by(
    const TensorByteSpanExpression& factor) const {
  return combine(factor, TensorByteSpanOperation::kMultiply);
}

TensorByteSpanExpression TensorByteSpanExpression::ceiling_divided_by(
    const TensorByteSpanExpression& divisor) const {
  return combine(divisor, TensorByteSpanOperation::kCeilingDivide);
}

TensorByteSpanExpression TensorByteSpanExpression::maximum_with(
    const TensorByteSpanExpression& other) const {
  return combine(other, TensorByteSpanOperation::kMaximum);
}

TensorByteSpanExpression TensorByteSpanExpression::aligned_to(std::uint64_t alignment) const {
  TensorByteSpanExpression result = *this;
  if (invalid_reason_ != TensorByteSpanExpressionInvalidReason::kNone) {
    return result;
  }
  if (nodes_.empty()) {
    result.invalid_reason_ = TensorByteSpanExpressionInvalidReason::kEmpty;
    return result;
  }
  if (alignment == 0U || alignment > kMaximumTensorByteSpanAlignment ||
      (alignment & (alignment - 1U)) != 0U) {
    result.nodes_.clear();
    result.invalid_reason_ = TensorByteSpanExpressionInvalidReason::kAlignmentInvalid;
    return result;
  }
  if (nodes_.size() == kMaximumTensorByteSpanExpressionNodes) {
    result.nodes_.clear();
    result.invalid_reason_ = TensorByteSpanExpressionInvalidReason::kNodeLimitExceeded;
    return result;
  }
  if (nodes_.back().depth == kMaximumTensorByteSpanExpressionDepth) {
    result.nodes_.clear();
    result.invalid_reason_ = TensorByteSpanExpressionInvalidReason::kDepthLimitExceeded;
    return result;
  }
  result.nodes_.push_back(detail::TensorByteSpanAuthoringNode{
      .operation = TensorByteSpanOperation::kAlignUp,
      .left = static_cast<std::uint32_t>(nodes_.size() - 1U),
      .value = alignment,
      .depth = static_cast<std::uint16_t>(nodes_.back().depth + 1U),
  });
  result.invalid_reason_ = valid_expression_shape(result.nodes_)
                               ? TensorByteSpanExpressionInvalidReason::kNone
                               : TensorByteSpanExpressionInvalidReason::kInvalidOperand;
  return result;
}

TensorByteSpanExpression tensor_byte_span(std::uint64_t value) {
  return TensorByteSpanExpression{detail::TensorByteSpanAuthoringNode{
      .operation = TensorByteSpanOperation::kPositiveConstant,
      .value = value,
  }};
}

TensorByteSpanExpression detail_make_input_max_byte_span(const void* input) {
  return TensorByteSpanExpression{detail::TensorByteSpanAuthoringNode{
      .operation = TensorByteSpanOperation::kInputMaxByteSpan,
      .input_declaration = input,
  }};
}

TensorByteSpanExpression detail_make_hosted_parameter_byte_span(const void* root_type_token,
                                                                const ParamSchemaDescriptor* schema,
                                                                const ParamFieldDescriptor* field,
                                                                bool shape) {
  return TensorByteSpanExpression{detail::TensorByteSpanAuthoringNode{
      .operation = shape ? TensorByteSpanOperation::kParameterContiguousShape
                         : TensorByteSpanOperation::kParameterByteSpan,
      .parameter =
          detail::TensorByteSpanParameterDependency{
              .root_type_token = root_type_token,
              .hosted_schema = schema,
              .hosted_field = field,
              .hosted_path = field == nullptr ? std::string_view{} : field->canonical_name,
              .shape = shape,
          },
  }};
}

namespace {

// Local structure shared by every Parameter-derived fact expression. Parameter schema, domain, and
// mapping agreement are checked when the declaration is normalized into a Graph.
template <typename Case, typename ValidTarget>
[[nodiscard]] TensorFactExpressionInvalidReason tensor_fact_expression_invalid_reason(
    const TensorFactExpressionForm form, const detail::TensorFactParameterDependency& parameter,
    const std::vector<Case>& cases, ValidTarget valid_target) {
  if (!parameter) {
    return TensorFactExpressionInvalidReason::kEmpty;
  }
  if (form == TensorFactExpressionForm::kDirect) {
    return cases.empty() ? TensorFactExpressionInvalidReason::kNone
                         : TensorFactExpressionInvalidReason::kUnexpectedMapping;
  }
  if (cases.empty()) {
    return TensorFactExpressionInvalidReason::kMappingEmpty;
  }
  if (cases.size() > kMaximumTensorFactMappingCases) {
    return TensorFactExpressionInvalidReason::kMappingLimitExceeded;
  }
  for (std::size_t index = 0U; index < cases.size(); ++index) {
    if (!valid_target(cases[index])) {
      return TensorFactExpressionInvalidReason::kMappingTargetInvalid;
    }
    const auto end = cases.begin() + static_cast<std::ptrdiff_t>(index);
    if (std::find_if(cases.begin(), end, [&](const auto& item) {
          return item.source == cases[index].source;
        }) != end) {
      return TensorFactExpressionInvalidReason::kMappingDuplicate;
    }
  }
  return TensorFactExpressionInvalidReason::kNone;
}

}  // namespace

TensorMemoryKindExpression::TensorMemoryKindExpression(
    TensorMemoryKindExpressionForm form, detail::TensorFactParameterDependency parameter,
    std::vector<detail::TensorMemoryKindAuthoringCase> cases)
    : form_(form), parameter_(parameter), cases_(std::move(cases)) {
  invalid_reason_ =
      tensor_fact_expression_invalid_reason(form_, parameter_, cases_, [](const auto& item) {
        return detail::valid_concrete_memory_kind(item.memory_kind);
      });
}

TensorDtypeExpression::TensorDtypeExpression(detail::TensorFactParameterDependency parameter,
                                             std::vector<detail::TensorDtypeAuthoringCase> cases)
    : parameter_(parameter), cases_(std::move(cases)) {
  invalid_reason_ = tensor_fact_expression_invalid_reason(
      TensorFactExpressionForm::kMapped, parameter_, cases_, [](const auto& item) {
        return detail::valid_derived_tensor_dtype(item.dtype);
      });
}

TensorMemoryKindExpression detail_make_hosted_parameter_memory_kind(
    const void* root_type_token, const ParamSchemaDescriptor* schema,
    const ParamFieldDescriptor* field,
    std::span<const detail::TensorMemoryKindAuthoringCase> mapping) {
  return TensorMemoryKindExpression{
      TensorMemoryKindExpressionForm::kMapped,
      detail::TensorFactParameterDependency{
          .root_type_token = root_type_token,
          .hosted_schema = schema,
          .hosted_field = field,
          .hosted_path = field == nullptr ? std::string_view{} : field->canonical_name,
          .source = detail::TensorFactParameterSource::kBoolean,
      },
      {mapping.begin(), mapping.end()}};
}

TensorOutputSpec TensorOutputSpec::bounded_shape(TensorShape shape, DLDataType dtype,
                                                 MemoryKind memory_kind) {
  const auto rank = shape.size() <= std::numeric_limits<std::uint32_t>::max()
                        ? std::optional<std::uint32_t>{static_cast<std::uint32_t>(shape.size())}
                        : std::nullopt;
  return TensorOutputSpec{
      .representation = {.memory_kind = memory_kind,
                         .dtype = dtype,
                         .rank = rank,
                         .strides = TensorStridePolicy::kContiguousOnly},
      .storage = TensorOutputStorage::kRuntimePool,
      .max_shape = std::move(shape),
  };
}

}  // namespace holoscan

namespace holoscan::detail {
namespace {

template <typename Enum>
[[nodiscard]] constexpr bool enum_at_most(Enum value, Enum last) noexcept {
  using Underlying = std::underlying_type_t<Enum>;
  static_assert(std::is_unsigned_v<Underlying>);
  return static_cast<Underlying>(value) <= static_cast<Underlying>(last);
}

[[nodiscard]] bool valid_dtype(const DLDataType dtype) noexcept {
  if (dtype.bits == 0U || dtype.lanes == 0U) {
    return false;
  }
  switch (dtype.code) {
    case kDLInt:
    case kDLUInt:
    case kDLFloat:
    case kDLOpaqueHandle:
    case kDLBfloat:
    case kDLComplex:
    case kDLBool:
      return true;
    default:
      return false;
  }
}

[[nodiscard]] Error contract_error(std::string_view token) {
  return Error{ErrorCode::kInvalidArgument, std::string(token)};
}

[[nodiscard]] bool checked_add(const std::uint64_t left, const std::uint64_t right,
                               std::uint64_t& result) noexcept {
  if (left > std::numeric_limits<std::uint64_t>::max() - right) {
    return false;
  }
  result = left + right;
  return true;
}

[[nodiscard]] bool checked_multiply(const std::uint64_t left, const std::uint64_t right,
                                    std::uint64_t& result) noexcept {
  if (left != 0U && right > std::numeric_limits<std::uint64_t>::max() / left) {
    return false;
  }
  result = left * right;
  return true;
}

[[nodiscard]] std::optional<std::uint64_t> dtype_item_size(
    const std::optional<DLDataType>& dtype) noexcept {
  if (!dtype || !valid_dtype(*dtype)) {
    return std::nullopt;
  }
  std::uint64_t bits = 0U;
  if (!checked_multiply(dtype->bits, dtype->lanes, bits)) {
    return std::nullopt;
  }
  return (bits + 7U) / 8U;
}

// Logical shape, stride, and byte-span invariants must be normalized as one ordered contract.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
[[nodiscard]] expected<void, Error> normalize_bounds(const TensorBounds& bounds,
                                                     TensorContractRecord& result) {
  if ((bounds.max_rank && *bounds.max_rank == 0U) ||
      (bounds.max_byte_span && *bounds.max_byte_span == 0U)) {
    return make_unexpected(contract_error("GRAPH_TENSOR_LOGICAL_BOUNDS_INVALID"));
  }

  result.max_rank = bounds.max_rank;
  result.max_byte_span = bounds.max_byte_span;
  result.origins.max_rank =
      bounds.max_rank ? TensorContractValueOrigin::kAuthored : TensorContractValueOrigin::kAbsent;
  result.origins.max_byte_span = bounds.max_byte_span ? TensorContractValueOrigin::kAuthored
                                                      : TensorContractValueOrigin::kAbsent;
  if (!bounds.max_shape) {
    if (bounds.max_abs_byte_strides) {
      return make_unexpected(contract_error("GRAPH_TENSOR_LOGICAL_BOUNDS_INVALID"));
    }
    if (!bounds.axes.empty()) {
      std::optional<std::uint32_t> effective_rank = result.max_rank;
      if (!effective_rank && result.representation.rank) {
        effective_rank = *result.representation.rank == 0U ? 1U : *result.representation.rank;
      }
      if (!effective_rank || bounds.axes.size() > *effective_rank) {
        return make_unexpected(contract_error("GRAPH_TENSOR_LOGICAL_BOUNDS_INVALID"));
      }
      result.axes.assign(bounds.axes.begin(), bounds.axes.end());
    }
    return {};
  }
  if (!bounds.axes.empty()) {
    return make_unexpected(contract_error("GRAPH_TENSOR_LOGICAL_BOUNDS_INVALID"));
  }

  const TensorShapeView shape = *bounds.max_shape;
  if (shape.size() > std::numeric_limits<std::uint32_t>::max() ||
      (bounds.max_rank && shape.size() > *bounds.max_rank)) {
    return make_unexpected(contract_error("GRAPH_TENSOR_LOGICAL_BOUNDS_INVALID"));
  }
  const std::uint32_t shape_rank = static_cast<std::uint32_t>(shape.size());
  if (!result.max_rank) {
    result.max_rank = shape_rank == 0U ? 1U : shape_rank;
    result.origins.max_rank = TensorContractValueOrigin::kDerivedShapeBounds;
  }
  if (result.representation.rank && *result.representation.rank != shape_rank) {
    return make_unexpected(contract_error("GRAPH_TENSOR_LOGICAL_BOUNDS_INVALID"));
  }

  const auto item_size = dtype_item_size(result.representation.dtype);
  if (!item_size) {
    return make_unexpected(contract_error("GRAPH_TENSOR_BOUNDS_DTYPE_REQUIRED"));
  }
  for (const std::int64_t extent : shape) {
    if (extent < 0) {
      return make_unexpected(contract_error("GRAPH_TENSOR_LOGICAL_BOUNDS_INVALID"));
    }
  }

  result.axes.reserve(shape.size());
  std::uint64_t derived_span = 0U;
  if (bounds.max_abs_byte_strides) {
    const auto strides = *bounds.max_abs_byte_strides;
    if (strides.size() != shape.size() ||
        std::any_of(strides.begin(), strides.end(), [](const std::uint64_t stride) {
          return stride == 0U;
        })) {
      return make_unexpected(contract_error("GRAPH_TENSOR_STRIDE_BOUNDS_INCOMPLETE"));
    }
    if (result.representation.strides &&
        *result.representation.strides != TensorStridePolicy::kBoundedStrided) {
      return make_unexpected(contract_error("GRAPH_TENSOR_STRIDE_POLICY_CONFLICT"));
    }
    result.representation.strides = TensorStridePolicy::kBoundedStrided;
    result.origins.strides = TensorContractValueOrigin::kDerivedShapeBounds;
    const bool zero_extent = std::any_of(
        shape.begin(), shape.end(), [](const std::int64_t extent) { return extent == 0; });
    if (!zero_extent) {
      derived_span = *item_size;
    }
    for (std::size_t axis = 0U; axis < shape.size(); ++axis) {
      result.axes.push_back(TensorAxisBounds{
          .max_extent = static_cast<std::uint64_t>(shape[axis]),
          .max_abs_stride_bytes = strides[axis],
      });
      if (!zero_extent) {
        std::uint64_t contribution = 0U;
        std::uint64_t next = 0U;
        if (!checked_multiply(
                static_cast<std::uint64_t>(shape[axis] - 1), strides[axis], contribution) ||
            !checked_add(derived_span, contribution, next)) {
          return make_unexpected(contract_error("GRAPH_TENSOR_LOGICAL_BOUNDS_INVALID"));
        }
        derived_span = next;
      }
    }
  } else {
    if (result.representation.strides &&
        *result.representation.strides != TensorStridePolicy::kContiguousOnly) {
      return make_unexpected(contract_error("GRAPH_TENSOR_STRIDE_BOUNDS_INCOMPLETE"));
    }
    result.representation.strides = TensorStridePolicy::kContiguousOnly;
    result.origins.strides = TensorContractValueOrigin::kDerivedShapeBounds;
    std::uint64_t stride = *item_size;
    std::uint64_t element_count = 1U;
    result.axes.resize(shape.size());
    for (std::size_t reverse = shape.size(); reverse > 0U; --reverse) {
      const std::size_t axis = reverse - 1U;
      result.axes[axis] = TensorAxisBounds{
          .max_extent = static_cast<std::uint64_t>(shape[axis]),
          .max_abs_stride_bytes = stride,
      };
      const std::uint64_t extent = static_cast<std::uint64_t>(shape[axis]);
      if (!checked_multiply(element_count, extent, element_count) ||
          !checked_multiply(stride, std::max<std::uint64_t>(extent, 1U), stride)) {
        return make_unexpected(contract_error("GRAPH_TENSOR_LOGICAL_BOUNDS_INVALID"));
      }
    }
    if (!checked_multiply(element_count, *item_size, derived_span)) {
      return make_unexpected(contract_error("GRAPH_TENSOR_LOGICAL_BOUNDS_INVALID"));
    }
  }

  if (result.max_byte_span && derived_span > *result.max_byte_span) {
    return make_unexpected(contract_error("GRAPH_TENSOR_LOGICAL_BOUNDS_INVALID"));
  }
  if (!result.max_byte_span && derived_span != 0U) {
    result.max_byte_span = derived_span;
    result.origins.max_byte_span = TensorContractValueOrigin::kDerivedShapeBounds;
  }
  return {};
}

[[nodiscard]] expected<void, Error> normalize_transfer(
    const std::optional<TensorTransferPolicy>& transfer, TensorContractRecord& result) {
  if (!transfer) {
    return {};
  }
  const bool inline_policy =
      transfer->foreign_emit_policy == InterfaceTensorEmitPolicy::kInlineSmallHostThenCopyIfNeeded;
  const bool copy_capable =
      transfer->foreign_emit_policy == InterfaceTensorEmitPolicy::kCopyIfNeeded || inline_policy;
  if (!enum_at_most(transfer->foreign_emit_policy,
                    InterfaceTensorEmitPolicy::kInlineSmallHostThenCopyIfNeeded)) {
    return make_unexpected(contract_error("GRAPH_TENSOR_TRANSFER_POLICY_INVALID"));
  }
  if (inline_policy != transfer->max_inline_bytes.has_value() ||
      transfer->max_inline_bytes.value_or(1U) == 0U ||
      transfer->max_inline_bytes.value_or(0U) > std::numeric_limits<std::uint32_t>::max()) {
    return make_unexpected(contract_error("GRAPH_TENSOR_INLINE_POLICY_INVALID"));
  }
  if (transfer->max_staging_byte_span.value_or(1U) == 0U ||
      (!copy_capable && transfer->max_staging_byte_span)) {
    return make_unexpected(contract_error("GRAPH_TENSOR_STAGING_POLICY_INVALID"));
  }
  result.transfer = *transfer;
  result.origins.max_staging_byte_span = transfer->max_staging_byte_span
                                             ? TensorContractValueOrigin::kAuthored
                                             : TensorContractValueOrigin::kAbsent;
  if (copy_capable && !result.transfer->max_staging_byte_span) {
    result.transfer->max_staging_byte_span = result.max_byte_span;
    result.origins.max_staging_byte_span = TensorContractValueOrigin::kDerivedMaxByteSpan;
  }
  return {};
}

// Transfer, boundary, and storage invariants apply to a contract's effective facts, whether
// authored directly or summarized from alternatives.
[[nodiscard]] expected<void, Error> finish_contract(
    TensorContractRecord& result, const std::optional<TensorTransferPolicy>& transfer,
    const TensorOutputStorage storage, const TensorContractRole role, const bool derived_byte_span,
    const bool derived_memory_kind) {
  auto normalized_transfer = normalize_transfer(transfer, result);
  if (!normalized_transfer) {
    return make_unexpected(std::move(normalized_transfer.error()));
  }
  if (role == TensorContractRole::kExternalBoundary && !result.representation.strides) {
    result.representation.strides = TensorStridePolicy::kContiguousOnly;
    result.origins.strides = TensorContractValueOrigin::kDefaultedBoundary;
  }
  if (role == TensorContractRole::kExternalBoundary &&
      (!result.representation.memory_kind || !result.max_rank || !result.max_byte_span ||
       !result.representation.strides)) {
    return make_unexpected(contract_error("GRAPH_TENSOR_BOUNDARY_INVALID"));
  }
  if (storage == TensorOutputStorage::kRuntimePool &&
      ((!derived_memory_kind && !result.representation.memory_kind) || !result.max_rank ||
       (!derived_byte_span && !result.max_byte_span))) {
    return make_unexpected(contract_error("GRAPH_TENSOR_ALLOCATION_INVALID"));
  }
  const bool copy_capable = result.transfer && result.transfer->foreign_emit_policy !=
                                                   InterfaceTensorEmitPolicy::kRequireExportable;
  if (copy_capable && !derived_byte_span &&
      (!result.max_byte_span || !result.transfer->max_staging_byte_span)) {
    return make_unexpected(contract_error("GRAPH_TENSOR_STAGING_INVALID"));
  }
  if constexpr (sizeof(std::size_t) < sizeof(std::uint64_t)) {
    if (storage == TensorOutputStorage::kRuntimePool && result.max_byte_span &&
        *result.max_byte_span > std::numeric_limits<std::size_t>::max()) {
      return make_unexpected(contract_error("GRAPH_TENSOR_ALLOCATION_INVALID"));
    }
  }
  return {};
}

// Representation, transfer, and allocation facts share one first-error normalization path.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
[[nodiscard]] expected<TensorContractRecord, Error> normalize_contract(
    const TensorRepresentation& representation, const std::optional<TensorBounds>& bounds,
    const std::optional<TensorTransferPolicy>& transfer,
    const std::optional<MemoryConversionPolicy>& memory_conversion,
    const TensorOutputStorage storage, const TensorContractRole role,
    const bool derived_byte_span = false, const bool derived_memory_kind = false,
    const bool alternative_form = false, const bool derived_dtype = false) {
  if (representation.dtype && !valid_dtype(*representation.dtype)) {
    return make_unexpected(contract_error("GRAPH_TENSOR_DTYPE_INVALID"));
  }
  if ((representation.memory_kind && !valid_concrete_memory_kind(*representation.memory_kind)) ||
      (representation.strides &&
       !enum_at_most(*representation.strides, TensorStridePolicy::kBoundedStrided)) ||
      (representation.axis_layout &&
       !enum_at_most(*representation.axis_layout, TensorAxisLayout::kNCHW)) ||
      (memory_conversion && !enum_at_most(*memory_conversion, MemoryConversionPolicy::kRequire)) ||
      !enum_at_most(storage, TensorOutputStorage::kRuntimePool)) {
    return make_unexpected(contract_error("GRAPH_TENSOR_ENUM_INVALID"));
  }

  const bool authored_bounds =
      bounds && (bounds->max_rank || bounds->max_byte_span || bounds->max_shape ||
                 bounds->max_abs_byte_strides || !bounds->axes.empty());
  const bool authored_meaningful =
      representation.memory_kind || representation.dtype || representation.rank ||
      representation.strides || representation.axis_layout || authored_bounds || transfer ||
      memory_conversion || storage == TensorOutputStorage::kRuntimePool;
  if (!authored_meaningful && !alternative_form && !derived_dtype) {
    return make_unexpected(contract_error("GRAPH_TENSOR_CONTRACT_EMPTY"));
  }

  TensorContractOrigins origins;
  origins.memory_kind = representation.memory_kind ? TensorContractValueOrigin::kAuthored
                                                   : TensorContractValueOrigin::kAbsent;
  origins.dtype = representation.dtype ? TensorContractValueOrigin::kAuthored
                                       : TensorContractValueOrigin::kAbsent;
  origins.rank = representation.rank ? TensorContractValueOrigin::kAuthored
                                     : TensorContractValueOrigin::kAbsent;
  origins.strides = representation.strides ? TensorContractValueOrigin::kAuthored
                                           : TensorContractValueOrigin::kAbsent;
  origins.axis_layout = representation.axis_layout ? TensorContractValueOrigin::kAuthored
                                                   : TensorContractValueOrigin::kAbsent;
  TensorContractRecord result{
      .role = role,
      .representation = representation,
      .memory_conversion = memory_conversion,
      .storage = storage,
      .origins = origins,
  };
  // An axis layout fixes the rank, so it supplies an exact rank and contradicts any other.
  if (result.representation.axis_layout) {
    const std::uint32_t layout_rank = tensor_axis_layout_rank(*result.representation.axis_layout);
    if (result.representation.rank && *result.representation.rank != layout_rank) {
      return make_unexpected(contract_error("GRAPH_TENSOR_LOGICAL_BOUNDS_INVALID"));
    }
    if (!result.representation.rank) {
      result.representation.rank = layout_rank;
      result.origins.rank = TensorContractValueOrigin::kDerivedAxisLayout;
    }
  }
  if (bounds) {
    auto normalized = normalize_bounds(*bounds, result);
    if (!normalized) {
      return make_unexpected(std::move(normalized.error()));
    }
  }
  if (result.representation.rank) {
    const std::uint32_t effective_rank =
        *result.representation.rank == 0U ? 1U : *result.representation.rank;
    if (result.max_rank && *result.representation.rank > *result.max_rank) {
      return make_unexpected(contract_error("GRAPH_TENSOR_LOGICAL_BOUNDS_INVALID"));
    }
    if (!result.max_rank) {
      result.max_rank = effective_rank;
      result.origins.max_rank = TensorContractValueOrigin::kDerivedExactRank;
    }
  }
  auto finished =
      finish_contract(result, transfer, storage, role, derived_byte_span, derived_memory_kind);
  if (!finished) {
    return make_unexpected(std::move(finished.error()));
  }
  if (result.representation.strides == TensorStridePolicy::kBoundedStrided &&
      (!result.max_rank || result.axes.size() != *result.max_rank ||
       std::any_of(result.axes.begin(), result.axes.end(), [](const auto& axis) {
         return axis.max_abs_stride_bytes == 0U;
       }))) {
    return make_unexpected(contract_error("GRAPH_TENSOR_STRIDE_BOUNDS_INCOMPLETE"));
  }
  return result;
}

// One alternative shares every per-form invariant with an exact contract. Spec-level bounds
// apply when the form declares none.
[[nodiscard]] expected<TensorAlternativeRecord, Error> normalize_alternative(
    const TensorAlternative& alternative, const std::optional<TensorBounds>& spec_bounds,
    const TensorContractRole role) {
  if ((alternative.bounds && spec_bounds) ||
      (!alternative.ranks.empty() && alternative.representation.rank) ||
      (!alternative.dtypes.empty() && alternative.representation.dtype) ||
      alternative.dtypes.overflowed() || alternative.ranks.overflowed()) {
    return make_unexpected(contract_error("GRAPH_TENSOR_ALTERNATIVES_INVALID"));
  }
  std::vector<DLDataType> dtypes;
  dtypes.reserve(alternative.dtypes.size());
  for (const DLDataType dtype : alternative.dtypes) {
    if (!valid_dtype(dtype)) {
      return make_unexpected(contract_error("GRAPH_TENSOR_DTYPE_INVALID"));
    }
    if (std::none_of(dtypes.begin(), dtypes.end(), [dtype](const DLDataType listed) {
          return detail::dl_data_type_exactly_equal(listed, dtype);
        })) {
      dtypes.push_back(dtype);
    }
  }
  TensorRepresentation exact = alternative.representation;
  if (dtypes.size() == 1U) {
    exact.dtype = dtypes.front();
    dtypes.clear();
  }
  std::uint32_t ranks = 0U;
  for (const auto rank : alternative.ranks) {
    if (rank >= 32U) {
      if (alternative.ranks.size() != 1U)
        return make_unexpected(contract_error("GRAPH_TENSOR_ALTERNATIVES_INVALID"));
      exact.rank = rank;
    } else {
      ranks |= std::uint32_t{1U} << rank;
    }
  }
  if (std::popcount(ranks) == 1) {
    exact.rank = static_cast<std::uint32_t>(std::countr_zero(ranks));
    ranks = 0U;
  }
  auto form = normalize_contract(exact,
                                 alternative.bounds ? alternative.bounds : spec_bounds,
                                 std::nullopt,
                                 std::nullopt,
                                 TensorOutputStorage::kPassThrough,
                                 role,
                                 false,
                                 false,
                                 true);
  if (!form) {
    return make_unexpected(std::move(form.error()));
  }
  if (ranks != 0U) {
    const auto lowest = static_cast<std::uint32_t>(std::countr_zero(ranks));
    const auto highest = static_cast<std::uint32_t>(31 - std::countl_zero(ranks));
    // Per-axis bounds require at least that many axes, so a listed rank below them is unreachable.
    if ((form->max_rank && highest > *form->max_rank) || form->axes.size() > lowest) {
      return make_unexpected(contract_error("GRAPH_TENSOR_LOGICAL_BOUNDS_INVALID"));
    }
    if (!form->max_rank) {
      form->max_rank = std::max(highest, 1U);
    }
  }
  TensorAlternativeRecord result{
      .representation = form->representation,
      .rank_mask = ranks,
      .dtype_count = static_cast<std::uint8_t>(dtypes.size()),
      .max_rank = form->max_rank,
      .max_byte_span = form->max_byte_span,
      .axes = std::move(form->axes),
  };
  std::copy(dtypes.begin(), dtypes.end(), result.dtype_storage.begin());
  return result;
}

// Keep a fact in the summary only when every alternative states the same value.
template <typename Value, typename Equal>
[[nodiscard]] std::optional<Value> shared_fact(
    const std::vector<TensorAlternativeRecord>& alternatives,
    std::optional<Value> TensorRepresentation::* member, Equal equal) {
  const auto& first = alternatives.front().representation.*member;
  if (!first) {
    return std::nullopt;
  }
  for (const auto& alternative : alternatives) {
    const auto& value = alternative.representation.*member;
    if (!value || !equal(*value, *first)) {
      return std::nullopt;
    }
  }
  return first;
}

// Keep the largest bound only when every alternative is bounded.
template <typename Value>
[[nodiscard]] std::optional<Value> largest_bound(
    const std::vector<TensorAlternativeRecord>& alternatives,
    std::optional<Value> TensorAlternativeRecord::* member) {
  std::optional<Value> result;
  for (const auto& alternative : alternatives) {
    const auto& value = alternative.*member;
    if (!value) {
      return std::nullopt;
    }
    result = std::max(result.value_or(*value), *value);
  }
  return result;
}

// Direct singleton sets are exact facts; only genuine choices introduce a form family.
// Borrow an unchanged spec and copy only when its owned sets need expansion.
template <typename Spec>
[[nodiscard]] expected<std::optional<Spec>, Error> expand_direct_tensor_sets(const Spec& source) {
  if constexpr (requires { source.max_shape; }) {
    if (source.max_shape &&
        (!source.alternatives.empty() || !source.ranks.empty() || !source.dtypes.empty() ||
         source.ranks.overflowed() || source.dtypes.overflowed()))
      return make_unexpected(contract_error("GRAPH_TENSOR_BOUNDED_SHAPE_ALTERNATIVES_CONFLICT"));
  }
  if (source.ranks.overflowed() || source.dtypes.overflowed() ||
      ((!source.ranks.empty() || !source.dtypes.empty()) && !source.alternatives.empty()) ||
      (!source.ranks.empty() && source.representation.rank) ||
      (!source.dtypes.empty() && source.representation.dtype))
    return make_unexpected(contract_error("GRAPH_TENSOR_ALTERNATIVES_INVALID"));
  if (source.ranks.empty() && source.dtypes.empty())
    return std::optional<Spec>{};
  std::vector<std::uint32_t> ranks;
  for (const auto rank : source.ranks) {
    if (std::ranges::find(ranks, rank) == ranks.end())
      ranks.push_back(rank);
  }
  std::vector<DLDataType> dtypes;
  for (const auto dtype : source.dtypes) {
    const auto equal = [dtype](DLDataType own) {
      return detail::dl_data_type_exactly_equal(own, dtype);
    };
    if (std::ranges::none_of(dtypes, equal)) {
      dtypes.push_back(dtype);
    }
  }
  Spec expanded = source;
  if (ranks.size() == 1U) {
    expanded.representation.rank = ranks[0U];
    ranks = {};
  }
  if (dtypes.size() == 1U) {
    expanded.representation.dtype = dtypes[0U];
    dtypes = {};
  }
  expanded.ranks = {};
  expanded.dtypes = {};
  if (!ranks.empty() || !dtypes.empty()) {
    expanded.alternatives = {
        {.representation = expanded.representation, .ranks = ranks, .dtypes = dtypes}};
    expanded.representation = {};
  }
  return std::optional<Spec>{std::move(expanded)};
}

// Low ranks share one normalized mask; every distinct high rank needs one exact form.
[[nodiscard]] std::vector<TensorRankSet> tensor_rank_groups(const TensorRankSet& ranks) {
  std::vector<std::uint32_t> low;
  std::vector<std::uint32_t> high;
  for (const auto rank : ranks) {
    if (rank < 32U) {
      if (std::ranges::find(low, rank) == low.end())
        low.push_back(rank);
    } else if (std::ranges::find(high, rank) == high.end()) {
      high.push_back(rank);
    }
  }
  std::vector<TensorRankSet> groups;
  if (!low.empty() || high.empty())
    groups.push_back(low);
  for (const auto rank : high)
    groups.push_back(TensorRankSet{rank});
  return groups;
}

// Each alternative is normalized as its own form. The record's own facts then summarize them
// conservatively, so a Tensor matching any alternative also matches the summary, and the largest
// bounds size Runtime-owned storage.
[[nodiscard]] expected<TensorContractRecord, Error> normalize_alternatives_contract(
    std::span<const TensorAlternative> alternatives, const TensorRepresentation& representation,
    const std::optional<TensorBounds>& bounds, const std::optional<TensorTransferPolicy>& transfer,
    const std::optional<MemoryConversionPolicy>& memory_conversion,
    const TensorOutputStorage storage, const TensorContractRole role,
    const bool derived_byte_span = false, const bool derived_memory_kind = false) {
  if (representation.memory_kind || representation.dtype || representation.rank ||
      representation.strides || representation.axis_layout) {
    return make_unexpected(contract_error("GRAPH_TENSOR_ALTERNATIVES_INVALID"));
  }
  if ((memory_conversion && !enum_at_most(*memory_conversion, MemoryConversionPolicy::kRequire)) ||
      !enum_at_most(storage, TensorOutputStorage::kRuntimePool)) {
    return make_unexpected(contract_error("GRAPH_TENSOR_ENUM_INVALID"));
  }
  TensorContractRecord result{
      .role = role,
      .memory_conversion = memory_conversion,
      .storage = storage,
  };
  result.alternatives.reserve(std::min(alternatives.size(), kMaximumTensorAlternatives));
  bool too_many_forms = false;
  for (const auto& alternative : alternatives) {
    if (alternative.ranks.overflowed() || alternative.dtypes.overflowed())
      return make_unexpected(contract_error("GRAPH_TENSOR_ALTERNATIVES_INVALID"));
    if (alternative.representation.axis_layout && !alternative.ranks.empty() &&
        std::ranges::any_of(alternative.ranks,
                            [&](const auto rank) { return rank != alternative.ranks.front(); })) {
      return make_unexpected(contract_error("GRAPH_TENSOR_ALTERNATIVES_INVALID"));
    }
    // A maximum shape sizes each element type differently, so a form listing several element
    // types becomes one form per type, each with its own strides and byte span.
    const auto& shape_bounds = alternative.bounds ? alternative.bounds : bounds;
    std::vector<DLDataType> dtypes;
    for (const auto dtype : alternative.dtypes) {
      if (std::ranges::none_of(dtypes, [dtype](DLDataType own) {
            return detail::dl_data_type_exactly_equal(own, dtype);
          })) {
        dtypes.push_back(dtype);
      }
    }
    const bool per_dtype = dtypes.size() > 1U && shape_bounds && shape_bounds->max_shape;
    for (const auto& ranks : tensor_rank_groups(alternative.ranks)) {
      for (std::size_t index = 0U; index < (per_dtype ? dtypes.size() : 1U); ++index) {
        TensorAlternative form = alternative;
        form.ranks = ranks;
        form.dtypes = per_dtype ? TensorDtypeSet{dtypes[index]} : TensorDtypeSet{dtypes};
        auto normalized = normalize_alternative(form, bounds, role);
        if (!normalized)
          return make_unexpected(std::move(normalized.error()));
        // Validate every authored form before reporting the family limit, without growing the
        // stored family past it. A later malformed form retains its specific diagnostic.
        if (result.alternatives.size() < kMaximumTensorAlternatives)
          result.alternatives.push_back(std::move(*normalized));
        else
          too_many_forms = true;
      }
    }
  }
  if (too_many_forms)
    return make_unexpected(contract_error("GRAPH_TENSOR_ALTERNATIVES_INVALID"));
  summarize_tensor_alternatives(result);
  auto finished =
      finish_contract(result, transfer, storage, role, derived_byte_span, derived_memory_kind);
  if (!finished) {
    return make_unexpected(std::move(finished.error()));
  }
  return result;
}

[[nodiscard]] bool alternatives_state(const TensorOutputSpec& spec, const bool byte_span,
                                      const bool memory_kind) noexcept {
  return std::any_of(spec.alternatives.begin(), spec.alternatives.end(), [&](const auto& form) {
    return (byte_span && form.bounds && (form.bounds->max_byte_span || form.bounds->max_shape)) ||
           (memory_kind && form.representation.memory_kind);
  });
}

}  // namespace

expected<TensorContractRecord, Error> normalize_tensor_input_spec(const TensorInputSpec& source) {
  auto expanded = expand_direct_tensor_sets(source);
  if (!expanded)
    return make_unexpected(std::move(expanded).error());
  const auto& spec = expanded->has_value() ? **expanded : source;

  if (!spec.alternatives.empty()) {
    return normalize_alternatives_contract(spec.alternatives,
                                           spec.representation,
                                           spec.bounds,
                                           std::nullopt,
                                           spec.memory_conversion,
                                           TensorOutputStorage::kPassThrough,
                                           TensorContractRole::kInput);
  }
  return normalize_contract(spec.representation,
                            spec.bounds,
                            std::nullopt,
                            spec.memory_conversion,
                            TensorOutputStorage::kPassThrough,
                            TensorContractRole::kInput);
}

expected<TensorContractRecord, Error> normalize_tensor_output_spec(const TensorOutputSpec& source) {
  if (source.max_shape) {
    if (source.bounds) {
      return make_unexpected(contract_error("GRAPH_TENSOR_BOUNDED_SHAPE_BOUNDS_CONFLICT"));
    }
    // A form family states per-form bounds; one maximum shape cannot bound every form.
    if (!source.alternatives.empty() || !source.ranks.empty() || !source.dtypes.empty() ||
        source.ranks.overflowed() || source.dtypes.overflowed()) {
      return make_unexpected(contract_error("GRAPH_TENSOR_BOUNDED_SHAPE_ALTERNATIVES_CONFLICT"));
    }
    if (source.storage != TensorOutputStorage::kRuntimePool) {
      return make_unexpected(contract_error("GRAPH_TENSOR_BOUNDED_SHAPE_STORAGE_CONFLICT"));
    }
    if (source.max_shape->size() > std::numeric_limits<std::uint32_t>::max() ||
        std::any_of(source.max_shape->begin(), source.max_shape->end(), [](std::int64_t extent) {
          return extent <= 0;
        })) {
      return make_unexpected(contract_error("GRAPH_TENSOR_BOUNDED_SHAPE_INVALID"));
    }
    if (source.representation.rank != source.max_shape->size()) {
      return make_unexpected(contract_error("GRAPH_TENSOR_BOUNDED_SHAPE_RANK_CONFLICT"));
    }
    if (source.representation.strides != TensorStridePolicy::kContiguousOnly) {
      return make_unexpected(contract_error("GRAPH_TENSOR_BOUNDED_SHAPE_STRIDES_CONFLICT"));
    }
    // The owned shape is a logical bound consumers are proved against.
    return normalize_contract(source.representation,
                              tensor_bounds(*source.max_shape),
                              source.transfer,
                              std::nullopt,
                              source.storage,
                              TensorContractRole::kOutput);
  }
  auto expanded = expand_direct_tensor_sets(source);
  if (!expanded)
    return make_unexpected(std::move(expanded).error());
  const auto& spec = expanded->has_value() ? **expanded : source;

  if (!spec.alternatives.empty()) {
    return normalize_alternatives_contract(spec.alternatives,
                                           spec.representation,
                                           spec.bounds,
                                           spec.transfer,
                                           std::nullopt,
                                           spec.storage,
                                           TensorContractRole::kOutput);
  }
  return normalize_contract(spec.representation,
                            spec.bounds,
                            spec.transfer,
                            std::nullopt,
                            spec.storage,
                            TensorContractRole::kOutput);
}

bool valid_derived_tensor_dtype(const DLDataType dtype) noexcept {
  return valid_dtype(dtype);
}

expected<TensorContractRecord, Error> normalize_tensor_output_spec_with_derived_byte_span(
    const TensorOutputSpec& spec) {
  return normalize_tensor_output_spec_with_derivations(spec, {.byte_span = true});
}

// Each derived fact is checked against its literal sources in one first-error order.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
expected<TensorContractRecord, Error> normalize_tensor_output_spec_with_derivations(
    const TensorOutputSpec& source, const TensorOutputDerivedFacts derived) {
  auto expanded = expand_direct_tensor_sets(source);
  if (!expanded)
    return make_unexpected(std::move(expanded).error());
  const auto& spec = expanded->has_value() ? **expanded : source;
  const bool derive_byte_span = derived.byte_span;
  const bool derive_memory_kind = derived.memory_kind;
  if (!derive_byte_span && !derive_memory_kind && !derived.dtype) {
    return make_unexpected(contract_error("GRAPH_TENSOR_DERIVATION_INVALID"));
  }
  // A maximum shape fixes the element type and sizes the pool, so no fact can also be derived.
  if (spec.max_shape) {
    return make_unexpected(
        contract_error(derive_memory_kind ? "GRAPH_TENSOR_BOUNDED_SHAPE_MEMORY_KIND_SOURCE_CONFLICT"
                       : derive_byte_span ? "GRAPH_TENSOR_BOUNDED_SHAPE_BYTE_SPAN_SOURCE_CONFLICT"
                                          : "GRAPH_TENSOR_BOUNDED_SHAPE_DTYPE_SOURCE_CONFLICT"));
  }
  // A byte span or memory kind sizes or places Runtime-owned storage. An element type is a logical
  // fact, so a pass-through output may derive it too.
  if (spec.storage != TensorOutputStorage::kRuntimePool &&
      (derive_byte_span || derive_memory_kind)) {
    return make_unexpected(contract_error(derive_memory_kind
                                              ? "GRAPH_TENSOR_MEMORY_KIND_DERIVATION_INVALID"
                                              : "GRAPH_TENSOR_BYTE_SPAN_SOURCE_CONFLICT"));
  }
  if (derive_byte_span &&
      ((spec.bounds && (spec.bounds->max_byte_span || spec.bounds->max_shape)) ||
       alternatives_state(spec, true, false))) {
    return make_unexpected(contract_error("GRAPH_TENSOR_BYTE_SPAN_SOURCE_CONFLICT"));
  }
  if (derive_memory_kind &&
      (spec.representation.memory_kind || alternatives_state(spec, false, true))) {
    return make_unexpected(contract_error("GRAPH_TENSOR_MEMORY_KIND_SOURCE_CONFLICT"));
  }
  // A derived element type may accompany rank-only forms, but not a literal dtype source.
  if (derived.dtype && (source.representation.dtype || !source.dtypes.empty() ||
                        std::ranges::any_of(spec.alternatives,
                                            [](const auto& form) {
                                              return form.representation.dtype ||
                                                     !form.dtypes.empty() ||
                                                     (form.bounds && form.bounds->max_shape);
                                            }) ||
                        (spec.bounds && spec.bounds->max_shape))) {
    return make_unexpected(contract_error("GRAPH_TENSOR_DTYPE_SOURCE_CONFLICT"));
  }
  if (!spec.alternatives.empty()) {
    return normalize_alternatives_contract(spec.alternatives,
                                           spec.representation,
                                           spec.bounds,
                                           spec.transfer,
                                           std::nullopt,
                                           spec.storage,
                                           TensorContractRole::kOutput,
                                           derive_byte_span,
                                           derive_memory_kind);
  }
  return normalize_contract(spec.representation,
                            spec.bounds,
                            spec.transfer,
                            std::nullopt,
                            spec.storage,
                            TensorContractRole::kOutput,
                            derive_byte_span,
                            derive_memory_kind,
                            false,
                            derived.dtype);
}

expected<TensorContractRecord, Error>
normalize_tensor_output_spec_refinement_with_derived_byte_span(const TensorOutputSpec& source) {
  auto expanded = expand_direct_tensor_sets(source);
  if (!expanded)
    return make_unexpected(std::move(expanded).error());
  const auto& spec = expanded->has_value() ? **expanded : source;

  if (source.max_shape)
    return make_unexpected(contract_error("GRAPH_TENSOR_BOUNDED_SHAPE_BYTE_SPAN_SOURCE_CONFLICT"));
  if (spec.storage != TensorOutputStorage::kPassThrough ||
      (spec.bounds && (spec.bounds->max_byte_span || spec.bounds->max_shape)) ||
      alternatives_state(spec, true, false)) {
    return make_unexpected(contract_error("GRAPH_TENSOR_BYTE_SPAN_SOURCE_CONFLICT"));
  }
  if (!spec.alternatives.empty()) {
    return normalize_alternatives_contract(spec.alternatives,
                                           spec.representation,
                                           spec.bounds,
                                           spec.transfer,
                                           std::nullopt,
                                           spec.storage,
                                           TensorContractRole::kOutput,
                                           true);
  }
  return normalize_contract(spec.representation,
                            spec.bounds,
                            spec.transfer,
                            std::nullopt,
                            spec.storage,
                            TensorContractRole::kOutput,
                            true);
}

expected<TensorContractRecord, Error> normalize_tensor_boundary_contract(
    const TensorBoundaryContract& contract) {
  return normalize_contract(contract.representation,
                            std::optional{contract.bounds},
                            contract.transfer,
                            contract.memory_conversion,
                            TensorOutputStorage::kPassThrough,
                            TensorContractRole::kExternalBoundary);
}

void summarize_tensor_alternatives(TensorContractRecord& result) {
  if (result.alternatives.empty()) {
    return;
  }
  const auto& forms = result.alternatives;
  const auto equal = [](const auto& left, const auto& right) { return left == right; };
  result.representation = TensorRepresentation{
      .memory_kind = shared_fact(forms, &TensorRepresentation::memory_kind, equal),
      .dtype = shared_fact(forms, &TensorRepresentation::dtype, detail::dl_data_type_exactly_equal),
      .rank = shared_fact(forms, &TensorRepresentation::rank, equal),
      .strides = shared_fact(forms, &TensorRepresentation::strides, equal),
      .axis_layout = shared_fact(forms, &TensorRepresentation::axis_layout, equal),
  };
  result.max_rank = largest_bound(forms, &TensorAlternativeRecord::max_rank);
  result.max_byte_span = largest_bound(forms, &TensorAlternativeRecord::max_byte_span);
  const std::size_t axis_count = forms.front().axes.size();
  if (std::all_of(forms.begin(), forms.end(), [axis_count](const auto& form) {
        return form.axes.size() == axis_count;
      })) {
    result.axes = forms.front().axes;
    for (const auto& form : forms) {
      for (std::size_t axis = 0U; axis < axis_count; ++axis) {
        auto& bound = result.axes[axis];
        bound.max_extent = std::max(bound.max_extent, form.axes[axis].max_extent);
        bound.max_abs_stride_bytes =
            bound.max_abs_stride_bytes == 0U || form.axes[axis].max_abs_stride_bytes == 0U
                ? 0U
                : std::max(bound.max_abs_stride_bytes, form.axes[axis].max_abs_stride_bytes);
      }
    }
  }
  const auto origin = [](const bool present) {
    return present ? TensorContractValueOrigin::kAuthored : TensorContractValueOrigin::kAbsent;
  };
  result.origins = TensorContractOrigins{
      .memory_kind = origin(result.representation.memory_kind.has_value()),
      .dtype = origin(result.representation.dtype.has_value()),
      .rank = origin(result.representation.rank.has_value()),
      .strides = origin(result.representation.strides.has_value()),
      .axis_layout = origin(result.representation.axis_layout.has_value()),
      .max_rank = origin(result.max_rank.has_value()),
      .max_byte_span = origin(result.max_byte_span.has_value()),
  };
}

TensorRepresentation tensor_representation(const TensorContractRecord& contract) noexcept {
  return TensorRepresentation{
      .memory_kind = contract.representation.memory_kind,
      .dtype = contract.representation.dtype,
      .rank = contract.representation.rank,
      .strides = contract.representation.strides,
      .axis_layout = contract.representation.axis_layout,
  };
}

namespace {

[[nodiscard]] bool representation_equal(const TensorRepresentation& left,
                                        const TensorRepresentation& right) noexcept {
  return left.memory_kind == right.memory_kind &&
         left.dtype.has_value() == right.dtype.has_value() &&
         (!left.dtype || detail::dl_data_type_exactly_equal(*left.dtype, *right.dtype)) &&
         left.rank == right.rank && left.strides == right.strides &&
         left.axis_layout == right.axis_layout;
}

[[nodiscard]] bool alternative_equal(const TensorAlternativeRecord& left,
                                     const TensorAlternativeRecord& right) noexcept {
  return representation_equal(left.representation, right.representation) &&
         left.rank_mask == right.rank_mask &&
         std::ranges::equal(left.dtypes(), right.dtypes(), detail::dl_data_type_exactly_equal) &&
         left.max_rank == right.max_rank && left.max_byte_span == right.max_byte_span &&
         left.axes == right.axes && left.min_rank == right.min_rank;
}

}  // namespace

bool tensor_alternative_equal(const TensorAlternativeRecord& left,
                              const TensorAlternativeRecord& right) noexcept {
  return alternative_equal(left, right);
}

void set_tensor_contract_forms(TensorContractRecord& contract,
                               std::vector<TensorAlternativeRecord> forms,
                               const TensorFormGrouping grouping) {
  const auto origins = contract.origins;
  if (grouping == TensorFormGrouping::kFlattenSingleton && forms.size() == 1U &&
      forms.front().rank_mask == 0U && forms.front().dtype_count == 0U &&
      forms.front().min_rank == 0U) {
    auto& form = forms.front();
    contract.representation = form.representation;
    contract.max_rank = form.max_rank;
    contract.max_byte_span = form.max_byte_span;
    contract.axes = std::move(form.axes);
    contract.alternatives.clear();
  } else {
    contract.alternatives = std::move(forms);
    summarize_tensor_alternatives(contract);
  }
  contract.origins = origins;
}

bool tensor_contract_equal(const TensorContractRecord& left,
                           const TensorContractRecord& right) noexcept {
  const bool dtype_equal =
      left.representation.dtype.has_value() == right.representation.dtype.has_value() &&
      (!left.representation.dtype ||
       detail::dl_data_type_exactly_equal(*left.representation.dtype, *right.representation.dtype));
  const bool transfer_equal =
      left.transfer.has_value() == right.transfer.has_value() &&
      (!left.transfer ||
       (left.transfer->foreign_emit_policy == right.transfer->foreign_emit_policy &&
        left.transfer->max_inline_bytes == right.transfer->max_inline_bytes &&
        left.transfer->max_staging_byte_span == right.transfer->max_staging_byte_span));
  return left.role == right.role &&
         left.representation.memory_kind == right.representation.memory_kind && dtype_equal &&
         left.representation.rank == right.representation.rank &&
         left.representation.strides == right.representation.strides &&
         left.representation.axis_layout == right.representation.axis_layout &&
         left.max_rank == right.max_rank && left.max_byte_span == right.max_byte_span &&
         left.axes == right.axes && transfer_equal &&
         left.memory_conversion == right.memory_conversion && left.storage == right.storage &&
         std::equal(left.alternatives.begin(),
                    left.alternatives.end(),
                    right.alternatives.begin(),
                    right.alternatives.end(),
                    alternative_equal) &&
         left.capacity.has_value() == right.capacity.has_value() &&
         (!left.capacity || (left.capacity->max_rank == right.capacity->max_rank &&
                             left.capacity->max_byte_span == right.capacity->max_byte_span));
}

namespace {

// Keep low ranks as a mask and high ranks as a numeric interval, including an unbounded end.
struct RankDomain {
  std::uint32_t ranks{};
  bool beyond{};
  std::uint32_t first_high{32U};
  std::optional<std::uint32_t> last_high;
};

[[nodiscard]] RankDomain intersect_ranks(const RankDomain& left, const RankDomain& right) {
  RankDomain result{
      .ranks = left.ranks & right.ranks,
      .beyond = left.beyond && right.beyond,
      .first_high = std::max(left.first_high, right.first_high),
      .last_high = left.last_high && right.last_high
                       ? std::optional{std::min(*left.last_high, *right.last_high)}
                   : left.last_high ? left.last_high
                                    : right.last_high,
  };
  if (result.last_high && result.first_high > *result.last_high) {
    result.beyond = false;
  }
  return result;
}

// The ranks a form's bounds admit: up to its maximum rank, and no fewer than its bounded axes. An
// exact rank or rank set beside the bounds is a separate fact.
[[nodiscard]] RankDomain bounds_rank_domain(const TensorAlternativeRecord& form) noexcept {
  const auto minimum = std::max<std::size_t>(form.min_rank, form.axes.size());
  const auto first_high = static_cast<std::uint32_t>(std::max(minimum, std::size_t{32U}));
  RankDomain domain{.beyond = !form.max_rank || *form.max_rank >= first_high,
                    .first_high = first_high,
                    .last_high = form.max_rank};
  const std::size_t top = form.max_rank ? std::min<std::size_t>(*form.max_rank, 31U) : 31U;
  for (std::size_t rank = minimum; rank <= top; ++rank) {
    domain.ranks |= 1U << rank;
  }
  return domain;
}

[[nodiscard]] RankDomain rank_domain(const TensorAlternativeRecord& form) noexcept {
  if (form.representation.rank) {
    const std::uint32_t rank = *form.representation.rank;
    return rank < 32U ? RankDomain{.ranks = 1U << rank}
                      : RankDomain{.beyond = true, .first_high = rank, .last_high = rank};
  }
  if (form.rank_mask != 0U) {
    return {.ranks = form.rank_mask};
  }
  return bounds_rank_domain(form);
}

// Refinements never widen an exact value already stated by the form.
template <typename T>
[[nodiscard]] bool narrow_exact_value(std::optional<T>& own, const std::optional<T>& refinement) {
  if (!refinement)
    return true;
  if (own && *own != *refinement)
    return false;
  own = refinement;
  return true;
}

[[nodiscard]] bool admits_rank(const RankDomain& domain, std::uint32_t rank) noexcept {
  return rank < 32U ? (domain.ranks & (1U << rank)) != 0U
                    : domain.beyond && rank >= domain.first_high &&
                          (!domain.last_high || rank <= *domain.last_high);
}

// A zero stride bound is unstated; otherwise retain the tighter bound on each axis.
void tighten_axes(std::vector<TensorAxisBounds>& axes,
                  std::span<const TensorAxisBounds> refinement) {
  for (std::size_t axis = 0U; axis < refinement.size(); ++axis) {
    if (axis == axes.size()) {
      axes.push_back(refinement[axis]);
      continue;
    }
    auto& bound = axes[axis];
    const auto& passed = refinement[axis];
    bound.max_extent = std::min(bound.max_extent, passed.max_extent);
    if (passed.max_abs_stride_bytes != 0U) {
      bound.max_abs_stride_bytes =
          bound.max_abs_stride_bytes == 0U
              ? passed.max_abs_stride_bytes
              : std::min(bound.max_abs_stride_bytes, passed.max_abs_stride_bytes);
    }
  }
}

// Duplicate projected forms consume no room in the materialization budget.
template <typename Form>
bool push_unique_form(std::vector<TensorAlternativeRecord>& forms, Form&& form,
                      std::size_t budget = std::numeric_limits<std::size_t>::max()) {
  if (std::ranges::any_of(forms,
                          [&](const auto& existing) { return alternative_equal(existing, form); }))
    return true;
  if (forms.size() == budget)
    return false;
  forms.push_back(std::forward<Form>(form));
  return true;
}

// Encode a complete domain without inventing axis extents to stand in for its lower endpoint.
// A range not expressible by one existing form expands only within the comparison budget.
[[nodiscard]] expected<std::vector<TensorAlternativeRecord>, Error> state_ranks(
    TensorAlternativeRecord form, const RankDomain domain, const std::size_t budget) {
  if (domain.ranks == 0U && !domain.beyond) {
    return std::vector<TensorAlternativeRecord>{};
  }
  if (budget == 0U) {
    return make_unexpected(Error{ErrorCode::kResourceExhausted, "PORT_CONTRACT_CHECKER_LIMIT"});
  }
  if (domain.beyond) {
    form.max_rank = domain.last_high;
    form.rank_mask = 0U;
    form.representation.rank.reset();
    const auto implicit = bounds_rank_domain(form);
    if (implicit.ranks == domain.ranks && implicit.beyond == domain.beyond &&
        implicit.first_high == domain.first_high && implicit.last_high == domain.last_high) {
      return std::vector{std::move(form)};
    }
    const auto low_count = static_cast<std::uint64_t>(std::popcount(domain.ranks));
    if (!domain.last_high ||
        std::uint64_t{*domain.last_high} - domain.first_high + 1U + low_count > budget) {
      return make_unexpected(Error{ErrorCode::kResourceExhausted, "PORT_CONTRACT_CHECKER_LIMIT"});
    }
    std::vector<TensorAlternativeRecord> forms;
    for (std::uint32_t rank = 0U; rank < 32U; ++rank) {
      if ((domain.ranks & (1U << rank)) != 0U) {
        form.representation.rank = rank;
        forms.push_back(form);
      }
    }
    for (std::uint64_t rank = domain.first_high; rank <= *domain.last_high; ++rank) {
      form.representation.rank = static_cast<std::uint32_t>(rank);
      forms.push_back(form);
    }
    return forms;
  }
  const auto top = static_cast<std::uint32_t>(std::bit_width(domain.ranks) - 1U);
  if (std::has_single_bit(domain.ranks)) {
    form.representation.rank = top;
    form.rank_mask = 0U;
  } else {
    const std::uint32_t range = (top == 31U ? ~0U : (1U << (top + 1U)) - 1U) &
                                ~((1U << std::min<std::size_t>(form.axes.size(), 31U)) - 1U);
    form.representation.rank.reset();
    form.rank_mask = domain.ranks == range ? 0U : domain.ranks;
  }
  form.max_rank = std::max(top, 1U);
  return std::vector{std::move(form)};
}

[[nodiscard]] std::vector<DLDataType> form_dtypes(const TensorAlternativeRecord& form) {
  const auto listed = form.dtypes();
  if (!listed.empty()) {
    return {listed.begin(), listed.end()};
  }
  if (form.representation.dtype) {
    return {*form.representation.dtype};
  }
  return {};
}

// Narrow one form of a preserving output by one form of its origin's bound contract, on the facts
// the output passes through, or return no forms when the two share no Tensor. Every other fact of
// the output's form stands. One flat pass keeps each passed-through fact's narrowing side by side.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
[[nodiscard]] expected<std::vector<TensorAlternativeRecord>, Error> narrow_form(
    TensorAlternativeRecord form, const TensorAlternativeRecord& origin, const std::uint32_t facts,
    const std::span<const TensorAxisLayoutMapping> axis_layouts, const std::size_t budget) {
  const auto passes = [&](TensorFact fact) {
    return (facts & static_cast<std::uint32_t>(fact)) != 0U;
  };
  if (passes(TensorFact::kMemoryKind) &&
      !narrow_exact_value(form.representation.memory_kind, origin.representation.memory_kind))
    return std::vector<TensorAlternativeRecord>{};
  if (passes(TensorFact::kStrides) &&
      !narrow_exact_value(form.representation.strides, origin.representation.strides))
    return std::vector<TensorAlternativeRecord>{};
  if (passes(TensorFact::kDtype)) {
    const auto passed = form_dtypes(origin);
    if (!passed.empty()) {
      std::vector<DLDataType> kept;
      const auto own = form_dtypes(form);
      for (const DLDataType dtype : passed) {
        if (own.empty() || std::ranges::any_of(own, [&](DLDataType candidate) {
              return detail::dl_data_type_exactly_equal(candidate, dtype);
            })) {
          kept.push_back(dtype);
        }
      }
      if (kept.empty()) {
        return std::vector<TensorAlternativeRecord>{};
      }
      form.dtype_count = 0U;
      form.representation.dtype.reset();
      if (kept.size() == 1U) {
        form.representation.dtype = kept.front();
      } else {
        std::ranges::copy(kept, form.dtype_storage.begin());
        form.dtype_count = static_cast<std::uint8_t>(kept.size());
      }
    }
  }
  if (passes(TensorFact::kBounds)) {
    if (origin.max_byte_span) {
      form.max_byte_span =
          std::min(form.max_byte_span.value_or(*origin.max_byte_span), *origin.max_byte_span);
    }
    tighten_axes(form.axes, origin.axes);
  }
  if (contains_tensor_facts(static_cast<TensorFact>(facts), TensorFact::kRank))
    form.min_rank = std::max(form.min_rank, origin.min_rank);
  const RankDomain declared = rank_domain(form);
  RankDomain domain = declared;
  if (passes(TensorFact::kAxisLayout) && origin.representation.axis_layout) {
    const auto mapped = std::ranges::find(
        axis_layouts, *origin.representation.axis_layout, &TensorAxisLayoutMapping::from);
    const TensorAxisLayout layout =
        mapped != axis_layouts.end() ? mapped->to : *origin.representation.axis_layout;
    if (!narrow_exact_value(form.representation.axis_layout, std::optional{layout}))
      return std::vector<TensorAlternativeRecord>{};
    const std::uint32_t rank = tensor_axis_layout_rank(layout);
    domain.ranks &= rank < 32U ? 1U << rank : 0U;
    domain.beyond = domain.beyond && rank >= 32U;
  }
  // Passing the bounds through passes their rank limit, not the origin's exact rank, so the output
  // may still change the rank within that limit.
  if (passes(TensorFact::kRank) || passes(TensorFact::kBounds)) {
    const RankDomain passed =
        passes(TensorFact::kRank) ? rank_domain(origin) : bounds_rank_domain(origin);
    domain = intersect_ranks(domain, passed);
  }
  // Bounds passed through may add axes, which raise the lowest rank.
  domain = intersect_ranks(domain, bounds_rank_domain(form));
  if (domain.ranks == 0U && !domain.beyond) {
    return std::vector<TensorAlternativeRecord>{};
  }
  if (domain.ranks == declared.ranks && domain.beyond == declared.beyond &&
      (!domain.beyond ||
       (domain.first_high == declared.first_high && domain.last_high == declared.last_high))) {
    return std::vector{std::move(form)};
  }
  return state_ranks(std::move(form), domain, budget);
}

[[nodiscard]] std::vector<TensorAlternativeRecord> contract_forms(
    const TensorContractRecord& contract) {
  if (!contract.alternatives.empty()) {
    std::vector<TensorAlternativeRecord> forms;
    for (const auto& form : contract.alternatives) {
      push_unique_form(forms, form);
    }
    return forms;
  }
  return {TensorAlternativeRecord{
      .representation = contract.representation,
      .max_rank = contract.max_rank,
      .max_byte_span = contract.max_byte_span,
      .axes = contract.axes,
  }};
}

}  // namespace

void narrow_tensor_alternatives(std::vector<TensorAlternativeRecord>& alternatives,
                                const TensorRepresentation& refinement) {
  std::erase_if(alternatives, [&](TensorAlternativeRecord& form) {
    auto& exact = form.representation;
    if (!narrow_exact_value(exact.memory_kind, refinement.memory_kind))
      return true;
    if (!narrow_exact_value(exact.strides, refinement.strides))
      return true;
    // A refined layout also states the rank it fixes, which narrows the ranks below.
    if (!narrow_exact_value(exact.axis_layout, refinement.axis_layout))
      return true;
    if (refinement.dtype) {
      const auto same = [&](const DLDataType dtype) {
        return dl_data_type_exactly_equal(dtype, *refinement.dtype);
      };
      if ((exact.dtype && !same(*exact.dtype)) ||
          (form.dtype_count != 0U && std::ranges::none_of(form.dtypes(), same))) {
        return true;
      }
      exact.dtype = refinement.dtype;
      form.dtype_count = 0U;
    }
    if (refinement.rank || refinement.axis_layout) {
      const std::uint32_t rank =
          refinement.rank ? *refinement.rank : tensor_axis_layout_rank(*refinement.axis_layout);
      if (!admits_rank(intersect_ranks(rank_domain(form), bounds_rank_domain(form)), rank))
        return true;
      exact.rank = rank;
      form.rank_mask = 0U;
    }
    return false;
  });
}

void bound_tensor_alternatives(std::vector<TensorAlternativeRecord>& alternatives,
                               const std::optional<std::uint32_t>& max_rank,
                               const std::optional<std::uint64_t>& max_byte_span,
                               const std::vector<TensorAxisBounds>& axes) {
  const auto tighter = [](auto& bound, const auto& refinement) {
    if (refinement && (!bound || *refinement < *bound))
      bound = refinement;
  };
  std::erase_if(alternatives, [&](TensorAlternativeRecord& form) {
    tighter(form.max_rank, max_rank);
    tighter(form.max_byte_span, max_byte_span);
    tighten_axes(form.axes, axes);
    const auto domain = intersect_ranks(rank_domain(form), bounds_rank_domain(form));
    if (domain.ranks == 0U && !domain.beyond)
      return true;
    if (form.rank_mask != 0U) {
      form.rank_mask = domain.ranks;
      if (std::has_single_bit(form.rank_mask)) {
        form.representation.rank = static_cast<std::uint32_t>(std::countr_zero(form.rank_mask));
        form.rank_mask = 0U;
      }
    }
    return false;
  });
}

expected<TensorContractRecord, Error> narrow_preserved_tensor_contract(
    const TensorContractRecord& envelope, const TensorContractRecord& origin,
    const std::uint32_t facts, const std::span<const TensorAxisLayoutMapping> axis_layouts) {
  // Axis bounds also constrain the rank domain. Keep that evidence while narrowing rank,
  // even when their extents and strides are not themselves passed through.
  auto projected = static_cast<TensorFact>(facts);
  if (contains_tensor_facts(projected, TensorFact::kRank)) {
    projected = projected | TensorFact::kBounds;
  }
  auto projected_origin = preserved_tensor_facts_only(origin, projected);
  if (!projected_origin)
    return make_unexpected(projected_origin.error());
  const auto origin_forms = contract_forms(*projected_origin);
  const auto envelope_forms = contract_forms(envelope);
  if (envelope_forms.size() > kTensorCoverageComparisonBudget / origin_forms.size()) {
    return make_unexpected(Error{ErrorCode::kResourceExhausted, "PORT_CONTRACT_CHECKER_LIMIT"});
  }
  std::vector<TensorAlternativeRecord> forms;
  for (const auto& form : envelope_forms) {
    for (const auto& passed : origin_forms) {
      auto narrowed = narrow_form(
          form, passed, facts, axis_layouts, kTensorCoverageComparisonBudget - forms.size());
      if (!narrowed)
        return make_unexpected(narrowed.error());
      for (auto& candidate : *narrowed) {
        if (!push_unique_form(forms, std::move(candidate), kTensorCoverageComparisonBudget))
          return make_unexpected(
              Error{ErrorCode::kResourceExhausted, "PORT_CONTRACT_CHECKER_LIMIT"});
      }
    }
  }
  if (forms.empty()) {
    return make_unexpected(Error{ErrorCode::kIncompatible, "PORT_CONTRACT_BINDING_MISMATCH"});
  }
  TensorContractRecord result = envelope;
  set_tensor_contract_forms(result, std::move(forms), TensorFormGrouping::kFlattenSingleton);
  return result;
}

expected<TensorContractRecord, Error> project_tensor_rank_domains(TensorContractRecord contract) {
  std::vector<TensorAlternativeRecord> forms;
  for (auto form : contract_forms(contract)) {
    if (tensor_rank_pending(contract) && !form.representation.rank && form.rank_mask == 0U) {
      form.min_rank = std::max(form.min_rank, static_cast<std::uint32_t>(form.axes.size()));
      if (forms.size() == kTensorCoverageComparisonBudget)
        return make_unexpected(Error{ErrorCode::kResourceExhausted, "PORT_CONTRACT_CHECKER_LIMIT"});
      forms.push_back(std::move(form));
      continue;
    }
    const auto domain = rank_domain(form);
    auto axes = std::move(form.axes);
    form.axes.clear();
    auto projected =
        state_ranks(std::move(form), domain, kTensorCoverageComparisonBudget - forms.size());
    if (!projected)
      return make_unexpected(projected.error());
    for (auto& value : *projected) {
      value.axes = axes;
      if (std::ranges::none_of(
              forms, [&](const auto& existing) { return alternative_equal(existing, value); })) {
        forms.push_back(std::move(value));
      }
    }
  }
  if (forms.empty())
    return make_unexpected(Error{ErrorCode::kIncompatible, "PORT_CONTRACT_BINDING_MISMATCH"});
  set_tensor_contract_forms(contract, std::move(forms), TensorFormGrouping::kFlattenSingleton);
  return contract;
}

expected<TensorContractRecord, Error> preserved_tensor_facts_only(TensorContractRecord contract,
                                                                  const TensorFact facts) {
  const auto keeps = [facts](const TensorFact fact) { return contains_tensor_facts(facts, fact); };
  const bool rank = keeps(TensorFact::kRank);
  const bool bounds = keeps(TensorFact::kBounds);
  if (rank && !bounds) {
    auto projected = project_tensor_rank_domains(std::move(contract));
    if (!projected)
      return make_unexpected(projected.error());
    contract = std::move(*projected);
  }
  const bool rank_limit =
      bounds || (rank && contract.origins.max_rank != TensorContractValueOrigin::kDerivedExactRank);
  const auto project = [&](TensorRepresentation& representation,
                           std::optional<std::uint32_t>& max_rank,
                           std::optional<std::uint64_t>& max_byte_span,
                           std::vector<TensorAxisBounds>& axes) {
    if (!keeps(TensorFact::kMemoryKind)) {
      representation.memory_kind.reset();
    }
    if (!keeps(TensorFact::kDtype)) {
      representation.dtype.reset();
    }
    if (!rank) {
      representation.rank.reset();
    }
    if (!keeps(TensorFact::kStrides)) {
      representation.strides.reset();
    }
    if (!keeps(TensorFact::kAxisLayout)) {
      representation.axis_layout.reset();
    }
    if (!rank_limit) {
      max_rank.reset();
    }
    if (!bounds) {
      max_byte_span.reset();
      axes.clear();
    }
  };
  project(contract.representation, contract.max_rank, contract.max_byte_span, contract.axes);
  for (auto& form : contract.alternatives) {
    if (!rank)
      form.min_rank = 0U;
    project(form.representation, form.max_rank, form.max_byte_span, form.axes);
    if (!keeps(TensorFact::kDtype)) {
      form.dtype_count = 0U;
    }
    if (!rank) {
      form.rank_mask = 0U;
    }
  }
  return contract;
}

}  // namespace holoscan::detail
