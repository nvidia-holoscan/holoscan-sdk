/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <dlpack/dlpack.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <holoscan/holoscan_core_export.h>
#include <holoscan/core/connection_options.hpp>
#include <holoscan/core/memory_kind.hpp>
#include <holoscan/core/parameter.hpp>
#include <holoscan/core/parameter_schema_types.hpp>
#include <holoscan/core/tensor_dtype.hpp>
#include <holoscan/memory/tensor_shape.hpp>

namespace holoscan {

/// Maximum number of nodes in one derived Tensor byte-span expression.
inline constexpr std::size_t kMaximumTensorByteSpanExpressionNodes = 32U;

/// Maximum depth of one derived Tensor byte-span expression.
inline constexpr std::size_t kMaximumTensorByteSpanExpressionDepth = 16U;

/// Maximum distinct Parameter and input dependencies in one byte-span expression.
inline constexpr std::size_t kMaximumTensorByteSpanExpressionDependencies = 8U;

/// Maximum bounded shape length admitted by a Phase-1 Parameter leaf.
inline constexpr std::size_t kMaximumTensorByteSpanParameterExtents = 8U;

/// Maximum UTF-8 bytes in one stable Parameter byte-span projector identity.
inline constexpr std::size_t kMaximumTensorByteSpanProjectionIdBytes = 255U;

/// Maximum Tensor alternatives in one input or output declaration.
inline constexpr std::size_t kMaximumTensorAlternatives = 16U;

/// Maximum admitted element types in one Tensor alternative.
inline constexpr std::size_t kMaximumTensorAlternativeDtypes = 16U;

/// @brief Classify one derived Tensor byte-span operation.
enum class TensorByteSpanOperation : std::uint8_t {
  kPositiveConstant = 0,          ///< Positive literal byte count or scalar operand.
  kParameterByteSpan = 1,         ///< Positive integral Parameter byte count.
  kParameterContiguousShape = 2,  ///< Bounded integral shape reduced with the output dtype.
  kInputMaxByteSpan = 3,          ///< Finite connected producer or imported-boundary capacity.
  kMultiply = 4,                  ///< Checked multiplication of two positive operands.
  kCeilingDivide = 5,             ///< Checked positive ceiling division.
  kMaximum = 6,                   ///< Maximum of two positive operands.
  kAlignUp = 7,                   ///< Checked alignment to a positive power of two.
  kParameterProjection = 8,       ///< Named C++ projection over finalized owning Parameters.
};

/// @brief Explain why one Tensor byte-span expression is structurally invalid.
enum class TensorByteSpanExpressionInvalidReason : std::uint8_t {
  kNone = 0,                 ///< The expression is structurally valid.
  kEmpty = 1,                ///< No expression node was authored.
  kNonPositiveConstant = 2,  ///< A literal operand was zero.
  kInvalidOperand = 3,       ///< An operand did not form a valid closed expression.
  kNodeLimitExceeded = 4,    ///< The expression exceeded its finite node capacity.
  kDepthLimitExceeded = 5,   ///< The expression exceeded its finite depth capacity.
  kAlignmentInvalid = 6,     ///< Alignment was zero, non-power-of-two, or too large.
  kProjectionInvalid = 7,    ///< Projector identity, callable, or dependencies are invalid.
};

/// @brief Select how a Tensor crossing an interface handles non-exportable storage.
enum class InterfaceTensorEmitPolicy : std::uint8_t {
  kRequireExportable = 0,  ///< Require an already exportable, layout-compatible Tensor.
  kCopyIfNeeded = 1,       ///< Preserve zero-copy when possible and otherwise use an admitted copy.
  kInlineSmallHostThenCopyIfNeeded = 2,  ///< Inline eligible small host data, otherwise copy.
};
/// @brief Classify admitted logical Tensor strides.
enum class TensorStridePolicy : std::uint8_t {
  kContiguousOnly = 0,  ///< Admit only canonical contiguous logical layouts.
  kBoundedStrided = 1,  ///< Admit noncontiguous layouts within explicit per-axis bounds.
};

/// @brief Name what each axis of an image-like Tensor means.
///
/// H is height, W width, C channels, and N a batch. A layout fixes the rank: two axes for kHW,
/// three for kHWC and kCHW, and four for kNHWC and kNCHW. A Tensor's shape cannot show its layout,
/// so the layout is proved when the graph is compiled and only the rank is checked per sample.
enum class TensorAxisLayout : std::uint8_t {
  kHW = 0,    ///< Height, width.
  kHWC = 1,   ///< Height, width, channels (interleaved).
  kCHW = 2,   ///< Channels, height, width (planar).
  kNHWC = 3,  ///< Batch, height, width, channels (interleaved).
  kNCHW = 4,  ///< Batch, channels, height, width (planar).
};

/// @brief Return the rank an axis layout fixes.
[[nodiscard]] constexpr std::uint32_t tensor_axis_layout_rank(TensorAxisLayout layout) noexcept {
  switch (layout) {
    case TensorAxisLayout::kHW:
      return 2U;
    case TensorAxisLayout::kHWC:
    case TensorAxisLayout::kCHW:
      return 3U;
    case TensorAxisLayout::kNHWC:
    case TensorAxisLayout::kNCHW:
      return 4U;
  }
  return 0U;
}

/// @brief Map one axis layout an output receives to the layout it emits instead.
///
/// An output that preserves its input's axis layout emits the same layout unless a mapping names
/// the input's layout; for example a converter from interleaved to planar maps kHWC to kCHW.
struct TensorAxisLayoutMapping {
  TensorAxisLayout from{TensorAxisLayout::kHW};  ///< Layout received on the preserved input.
  TensorAxisLayout to{TensorAxisLayout::kHW};    ///< Layout emitted for it.

  friend constexpr bool operator==(const TensorAxisLayoutMapping&,
                                   const TensorAxisLayoutMapping&) noexcept = default;
};
/// @brief Bound one logical Tensor axis.
struct TensorAxisBounds {
  std::uint64_t max_extent{};            ///< Maximum logical extent; zero permits zero extent.
  std::uint64_t max_abs_stride_bytes{};  ///< Maximum absolute byte stride.

  friend constexpr bool operator==(const TensorAxisBounds&,
                                   const TensorAxisBounds&) noexcept = default;
};

/// @brief Preserve one declared projector dependency without process-local reader state.
struct TensorByteSpanProjectionDependencyRecord {
  ParamFieldId parameter_field{};                          ///< Stable terminal field identity.
  ParamSchemaHash parameter_full_id{};                     ///< Complete terminal field identity.
  std::vector<ParamSchemaHash> parameter_member_full_ids;  ///< Ordered typed path identities.
  std::string parameter_path;                              ///< Stable nested display path.

  friend bool operator==(const TensorByteSpanProjectionDependencyRecord&,
                         const TensorByteSpanProjectionDependencyRecord&) noexcept = default;
};

/// @brief Preserve one pointer-free node in a normalized Graph byte-span expression.
struct TensorByteSpanExpressionNodeRecord {
  TensorByteSpanOperation operation{TensorByteSpanOperation::kPositiveConstant};  ///< Node kind.
  std::uint32_t left{};                           ///< Left child node index for binary operations.
  std::uint32_t right{};                          ///< Right child node index for binary operations.
  std::uint64_t value{};                          ///< Positive constant or alignment operand.
  std::uint16_t depth{};                          ///< Canonical one-based expression depth.
  ParamFieldId parameter_field{};                 ///< Stable Parameter field identity, or zero.
  ParamSchemaHash parameter_full_id{};            ///< Complete Parameter field identity.
  std::string parameter_path;                     ///< Stable nested field path, or empty.
  std::string parameter_schema_id;                ///< Stable owning schema identity, or empty.
  ParamSchemaVersion parameter_schema_version{};  ///< Owning schema version, or zero.
  std::string input_name;                         ///< Owning-Operator input name, or empty.
  std::string projection_id;                      ///< Stable projector identity, or empty.
  /// Canonically ordered explicit Parameter dependencies for a projection leaf.
  std::vector<TensorByteSpanProjectionDependencyRecord> projection_dependencies;

  friend bool operator==(const TensorByteSpanExpressionNodeRecord&,
                         const TensorByteSpanExpressionNodeRecord&) noexcept = default;
};

/// @brief Own one normalized pointer-free Tensor byte-span expression in Graph state.
struct TensorByteSpanExpressionRecord {
  std::vector<TensorByteSpanExpressionNodeRecord> nodes;  ///< Canonical postorder nodes.

  friend bool operator==(const TensorByteSpanExpressionRecord&,
                         const TensorByteSpanExpressionRecord&) noexcept = default;
};

/// Maximum number of source values in one Parameter-derived Tensor fact mapping.
inline constexpr std::size_t kMaximumTensorFactMappingCases = kParamAllowedValueCapacity;

/// Maximum number of source values in one Parameter-derived Tensor memory-kind mapping.
inline constexpr std::size_t kMaximumTensorMemoryKindMappingCases = kMaximumTensorFactMappingCases;

/// @brief Classify the closed form of one Parameter-derived Tensor fact expression.
enum class TensorFactExpressionForm : std::uint8_t {
  kDirect = 0,  ///< Read a Parameter whose type is the fact's own type.
  kMapped = 1,  ///< Map one Boolean or schema-declared enum value through an owned table.
};

/// @brief Classify the closed form of one Parameter-derived Tensor memory-kind expression.
using TensorMemoryKindExpressionForm = TensorFactExpressionForm;

/// @brief Explain why one Parameter-derived Tensor fact expression is structurally invalid.
enum class TensorFactExpressionInvalidReason : std::uint8_t {
  kNone = 0,                  ///< The expression is structurally valid.
  kEmpty = 1,                 ///< No Parameter dependency was authored.
  kMappingEmpty = 2,          ///< A mapped expression supplied no cases.
  kMappingLimitExceeded = 3,  ///< The mapping exceeded its bounded public capacity.
  kMappingDuplicate = 4,      ///< Two cases supplied the same source value.
  kMappingTargetInvalid = 5,  ///< A case selected an unknown or invalid fact value.
  kUnexpectedMapping = 6,     ///< A direct expression unexpectedly supplied mapping cases.
};

/// @brief Explain why one Tensor memory-kind expression is structurally invalid.
using TensorMemoryKindExpressionInvalidReason = TensorFactExpressionInvalidReason;

/// @brief Preserve one canonical source-to-memory mapping row in normalized Graph state.
struct TensorMemoryKindMappingRecord {
  ParamScalarValue source;                       ///< Exact stable scalar source value.
  MemoryKind memory_kind{MemoryKind::kUnknown};  ///< Concrete mapped result.

  friend constexpr bool operator==(TensorMemoryKindMappingRecord,
                                   TensorMemoryKindMappingRecord) noexcept = default;
};

/// @brief Preserve one canonical source-to-element-type mapping row in normalized Graph state.
struct TensorDtypeMappingRecord {
  ParamScalarValue source;  ///< Exact stable scalar source value.
  DLDataType dtype{};       ///< Valid mapped DLPack element type.

  friend constexpr bool operator==(TensorDtypeMappingRecord left,
                                   TensorDtypeMappingRecord right) noexcept {
    return left.source == right.source && left.dtype.code == right.dtype.code &&
           left.dtype.bits == right.dtype.bits && left.dtype.lanes == right.dtype.lanes;
  }
};

/// @brief Own one normalized pointer-free Parameter-derived Tensor fact expression in Graph state.
/// @tparam Mapping Fact-specific source-to-value mapping row.
template <typename Mapping>
struct TensorFactExpressionRecord {
  TensorFactExpressionForm form{TensorFactExpressionForm::kDirect};  ///< Closed form.
  ParamFieldId parameter_field{};                          ///< Stable Parameter field identity.
  ParamSchemaHash parameter_full_id{};                     ///< Complete Parameter field identity.
  std::vector<ParamSchemaHash> parameter_member_full_ids;  ///< Ordered typed path identities.
  std::string parameter_path;                              ///< Canonical display path.
  std::string parameter_schema_id;                         ///< Stable owning schema identity.
  ParamSchemaVersion parameter_schema_version{};           ///< Owning schema version.
  std::vector<Mapping> mapping;                            ///< Canonical source-ordered mapping.

  friend bool operator==(const TensorFactExpressionRecord&,
                         const TensorFactExpressionRecord&) noexcept = default;
};

/// @brief Own one normalized pointer-free Tensor memory-kind expression in Graph state.
using TensorMemoryKindExpressionRecord = TensorFactExpressionRecord<TensorMemoryKindMappingRecord>;

/// @brief Own one normalized pointer-free Tensor element-type expression in Graph state.
using TensorDtypeExpressionRecord = TensorFactExpressionRecord<TensorDtypeMappingRecord>;

/// @brief Describe Tensor facts that can be compared with a concrete value.
///
/// Each absent member is unconstrained. A direction-specific declaration that is
/// present must contain at least one meaningful fact across its representation,
/// bounds, storage, transfer, or conversion members; omit the spec entirely
/// to express an unconstrained pass-through port.
struct TensorRepresentation {
  std::optional<MemoryKind> memory_kind;  ///< Exact physical storage class when constrained.
  std::optional<DLDataType> dtype;        ///< Exact DLPack element type when constrained.
  std::optional<std::uint32_t> rank;      ///< Exact logical rank when constrained; zero is scalar.
  /// Admitted stride family when constrained; two connected ports with explicit policies require
  /// an exact policy match rather than treating contiguous as a subset of bounded-strided.
  std::optional<TensorStridePolicy> strides;
  /// Meaning of each axis when constrained. It fixes the rank, which must agree with any rank
  /// stated beside it.
  std::optional<TensorAxisLayout> axis_layout;
};

/// @brief Borrow maximum absolute byte-stride bounds for one authoring call.
using TensorMaxAbsByteStridesView = std::span<const std::uint64_t>;

/// @brief Carry finite logical and resource bounds for a Tensor contract.
///
/// A present maximum is positive. An exact representation rank supplies the
/// effective maximum rank when max_rank is absent; logical rank zero uses one
/// physical metadata slot. Bounded-strided interoperability requires one axis
/// record per effective maximum rank and a positive stride bound for each
/// record. Borrowed shape and stride views are copied during contract
/// normalization before the authoring call returns.
struct TensorBounds {
  std::optional<std::uint32_t> max_rank;       ///< Positive dynamic-rank upper bound.
  std::optional<std::uint64_t> max_byte_span;  ///< Positive logical byte-span upper bound.
  std::optional<TensorShapeView> max_shape;    ///< Optional call-lifetime per-axis extents.
  /// Optional call-lifetime maximum absolute byte strides, one per maximum-shape axis.
  std::optional<TensorMaxAbsByteStridesView> max_abs_byte_strides;
  /// Optional call-lifetime pre-paired axis bounds for direct normalized authoring.
  std::span<const TensorAxisBounds> axes;
};

/// @brief Refine maximum-shape Tensor-bounds authoring.
struct TensorBoundsOptions {
  std::optional<std::uint32_t> max_rank;       ///< Optional wider dynamic-rank upper bound.
  std::optional<std::uint64_t> max_byte_span;  ///< Optional explicit authoritative byte cap.
  /// Optional positive maximum absolute byte strides, one per maximum-shape axis.
  std::optional<TensorMaxAbsByteStridesView> max_abs_byte_strides;
};

/// @brief Create a maximum-byte-span-only Tensor bound.
/// @param max_byte_span Positive maximum addressed byte span.
/// @return Bounds that do not constrain shape or per-axis strides.
[[nodiscard]] constexpr TensorBounds tensor_bounds(std::uint64_t max_byte_span) noexcept {
  return {.max_byte_span = max_byte_span};
}

/// @brief Create maximum-shape Tensor bounds with optional stride and byte-cap refinements.
/// @param max_shape Non-owning maximum logical extents copied by the receiving authoring API.
/// @param options Optional maximum rank, byte span, and absolute byte-stride bounds.
/// @return Call-lifetime view whose backing arrays remain owned by the caller.
/// @note Omitting TensorBoundsOptions::max_abs_byte_strides requests C-contiguous bounds and sets
/// the enclosing representation to kContiguousOnly. That explicit policy must match another
/// connected port's explicit stride policy. The exact dtype supplies the element size during
/// normalization.
[[nodiscard]] constexpr TensorBounds tensor_bounds(TensorShapeView max_shape,
                                                   TensorBoundsOptions options = {}) noexcept {
  return {
      .max_rank = options.max_rank,
      .max_byte_span = options.max_byte_span,
      .max_shape = max_shape,
      .max_abs_byte_strides = options.max_abs_byte_strides,
  };
}

/// @brief Carry Tensor copy and inline materialization policy.
///
/// The max_inline_bytes member is present and positive exactly for the
/// kInlineSmallHostThenCopyIfNeeded policy. The max_staging_byte_span member is
/// valid only for a copy-capable policy and is a positive optional override;
/// when copying is admitted and it is absent, normalization may use the
/// contract's maximum byte span. This policy does not select memory conversion
/// or a CUDA device.
struct TensorTransferPolicy {
  InterfaceTensorEmitPolicy foreign_emit_policy{
      InterfaceTensorEmitPolicy::kRequireExportable};  ///< Foreign storage handling.
  std::optional<std::uint64_t> max_inline_bytes;       ///< Positive inline byte cap.
  std::optional<std::uint64_t> max_staging_byte_span;  ///< Positive staging-bound override.
};

namespace detail {

// Bounded authoring storage also works in headers compiled by NVCC, which cannot instantiate
// std::vector<DLDataType>. Overflow is retained for the ordinary normalization error path.
template <typename Value, std::size_t Capacity>
class TensorValueSet {
 public:
  constexpr TensorValueSet() = default;
  constexpr TensorValueSet(std::initializer_list<Value> values)
      : TensorValueSet(std::span<const Value>{values.begin(), values.size()}) {}
  template <typename Range>
    requires requires(const Range& values) { std::span<const Value>{values}; }
  // Copy ranges implicitly so aggregate authoring can safely name a local array.
  // NOLINTNEXTLINE(runtime/explicit)
  constexpr TensorValueSet(const Range& values) {
    const std::span<const Value> view{values};
    overflowed_ = view.size() > Capacity;
    count_ = view.size() < Capacity ? view.size() : Capacity;
    for (std::size_t i = 0U; i < count_; ++i)
      values_[i] = view[i];
  }
  [[nodiscard]] constexpr bool empty() const noexcept { return count_ == 0U; }
  [[nodiscard]] constexpr std::size_t size() const noexcept { return count_; }
  [[nodiscard]] constexpr bool overflowed() const noexcept { return overflowed_; }
  [[nodiscard]] constexpr const Value* begin() const noexcept { return values_.data(); }
  [[nodiscard]] constexpr const Value* end() const noexcept { return begin() + count_; }
  [[nodiscard]] constexpr const Value* data() const noexcept { return begin(); }
  [[nodiscard]] constexpr const Value& operator[](std::size_t index) const noexcept {
    return values_[index];
  }
  [[nodiscard]] constexpr const Value& front() const noexcept { return values_[0U]; }
  [[nodiscard]] constexpr std::span<const Value> subspan(std::size_t offset,
                                                         std::size_t count) const noexcept {
    return std::span<const Value>{begin(), count_}.subspan(offset, count);
  }

 private:
  std::array<Value, Capacity> values_{};
  std::size_t count_{};
  bool overflowed_{};
};

}  // namespace detail

/// @brief Own up to 32 admitted ranks; an empty set leaves the exact rank unconstrained.
using TensorRankSet = detail::TensorValueSet<std::uint32_t, 32U>;
/// @brief Own up to 16 admitted element types; an empty set leaves the exact dtype unconstrained.
using TensorDtypeSet = detail::TensorValueSet<DLDataType, kMaximumTensorAlternativeDtypes>;

/// @brief Describe one complete Tensor form that a port accepts or may emit.
///
/// Facts within one alternative hold together; a port's alternatives form a union. Keep
/// correlated facts, such as a dtype that applies only at one rank, in separate alternatives.
/// A set-valued member admits each listed value independently of the other members.
///
/// The exact `representation.rank` and `ranks` are mutually exclusive, as are the exact
/// `representation.dtype` and `dtypes`. Rank and dtype sets own their values.
struct TensorAlternative {
  TensorRepresentation representation;  ///< Exact facts of this form.
  TensorRankSet ranks;                  ///< Admitted ranks; empty leaves rank exact.
  /// Admitted element types; empty leaves dtype exact. With a maximum shape, each listed type
  /// normalizes to its own form, because the shape sizes each element type differently.
  TensorDtypeSet dtypes;
  /// Optional logical bounds of this form. Mutually exclusive with spec-level bounds.
  std::optional<TensorBounds> bounds;
};

/// @brief Own a family of complete Tensor forms, including their rank and dtype sets.
class TensorAlternatives {
 public:
  TensorAlternatives() = default;
  TensorAlternatives(std::initializer_list<TensorAlternative> forms) : forms_(forms) {}
  template <typename Range>
    requires requires(const Range& forms) { std::span<const TensorAlternative>{forms}; }
  /// Copy a range implicitly so aggregate authoring owns any supplied array or span.
  // NOLINTNEXTLINE(runtime/explicit)
  TensorAlternatives(const Range& forms) {
    const std::span<const TensorAlternative> view{forms};
    forms_.assign(view.begin(), view.end());
  }
  [[nodiscard]] bool empty() const noexcept { return forms_.empty(); }
  [[nodiscard]] std::size_t size() const noexcept { return forms_.size(); }
  [[nodiscard]] const TensorAlternative* data() const noexcept { return forms_.data(); }
  [[nodiscard]] std::vector<TensorAlternative>::const_iterator begin() const noexcept {
    return forms_.begin();
  }
  [[nodiscard]] std::vector<TensorAlternative>::const_iterator end() const noexcept {
    return forms_.end();
  }
  [[nodiscard]] const TensorAlternative& operator[](std::size_t index) const noexcept {
    return forms_[index];
  }

 private:
  std::vector<TensorAlternative> forms_;
};

/// @brief Hold one deep-owned normalized Tensor alternative.
///
/// A single listed dtype or rank normalizes to the exact representation fact, so `dtypes()` holds
/// two or more element types and `rank_mask` two or more ranks when present.
struct TensorAlternativeRecord {
  TensorRepresentation representation;  ///< Exact facts of this form.
  std::uint32_t rank_mask{};            ///< Admitted ranks when two or more.
  /// Admitted element types when two or more; the first dtype_count entries are meaningful.
  // Stored inline rather than as std::vector<DLDataType>: NVCC 13.0 aborts with an internal error
  // on a C++20 vector of an unnamed typedef struct such as DLDataType, and CUDA sources include
  // this header.
  std::array<DLDataType, kMaximumTensorAlternativeDtypes> dtype_storage{};
  std::uint8_t dtype_count{};                  ///< Number of admitted element types.
  std::optional<std::uint32_t> max_rank;       ///< Effective positive rank upper bound.
  std::optional<std::uint64_t> max_byte_span;  ///< Effective positive byte-span bound.
  std::vector<TensorAxisBounds> axes;          ///< Owned maximum-shape/stride evidence.
  /// Minimum rank retained when rank is preserved without the axis extent/stride facts.
  std::uint32_t min_rank{};

  /// @brief Borrow the admitted element types.
  /// @return Empty when the exact representation dtype applies.
  [[nodiscard]] std::span<const DLDataType> dtypes() const noexcept {
    return {dtype_storage.data(), dtype_count};
  }
};

/// @brief Declare consumer-side Tensor requirements.
///
/// A consumer states either exact `representation` facts or a union of `alternatives`.
struct TensorInputSpec {
  TensorRepresentation representation;  ///< Facts required from every delivered Tensor.
  std::optional<TensorBounds> bounds;   ///< Optional finite logical constraints.
  std::optional<MemoryConversionPolicy> memory_conversion;  ///< Optional conversion request.
  /// Accepted forms; every delivered Tensor must match at least one.
  TensorAlternatives alternatives;
  TensorRankSet ranks;    ///< Admitted ranks of the single-form declaration.
  TensorDtypeSet dtypes;  ///< Admitted element types of the single-form declaration.
};

/// @brief Select whether an output passes through storage or requests a Runtime pool.
enum class TensorOutputStorage : std::uint8_t {
  /// Validate declared promises without requesting new backing storage. When used as a Graph
  /// override, this does not remove a Runtime pool already declared during Operator setup.
  kPassThrough = 0,
  kRuntimePool = 1,  ///< Provision finite Runtime-owned backing storage from the contract.
};

/// @brief Select compile admission when required Tensor or schema-field evidence is unstated.
///
/// Compilation proves consumer requirements from the producer's declared or derived facts and
/// planned storage. A known conflict is always an error. Each CompileOptions evidence option
/// selects its own default; this policy applies only to required evidence left unstated.
enum class MissingEvidencePolicy : std::uint8_t {
  /// Reject missing evidence with `PORT_CONTRACT_UNRESOLVED`; the default from SDK 5.3.
  kReject = 0,
  /// Admit the connection with one `PORT_CONTRACT_RELAXED` advisory. The requirement is then
  /// checked for each received Tensor or schema-field value. A mismatch fails at runtime.
  /// This is the default through SDK 5.2 while producers migrate.
  kWarn = 1,
};

/// @brief Classify one direction-specific normalized Tensor contract.
enum class TensorContractRole : std::uint8_t {
  kInput = 0,             ///< Consumer requirements.
  kOutput = 1,            ///< Producer promises and storage intent.
  kExternalBoundary = 2,  ///< Independently comparable external interoperability contract.
};

/// @brief Classify how one effective normalized Tensor fact was obtained.
enum class TensorContractValueOrigin : std::uint8_t {
  kAbsent = 0,                     ///< No effective value exists.
  kAuthored = 1,                   ///< The authoring contract supplied the fact.
  kDerivedExactRank = 2,           ///< Metadata capacity was derived from exact rank.
  kDerivedMaxByteSpan = 3,         ///< Staging capacity was derived from the overall byte bound.
  kDefaultedBoundary = 4,          ///< Boundary normalization supplied contiguous layout.
  kDerivedShapeBounds = 5,         ///< Maximum shape/stride bounds supplied the effective fact.
  kCompilerDerivedByteSpan = 6,    ///< Compiler resolved a declared byte-span expression.
  kCompilerDerivedMemoryKind = 7,  ///< Compiler resolved a declared memory-kind expression.
  kPropagatedFromInput = 8,        ///< Compiler copied the connected producer's preserved fact.
  kApplicationAssertion = 9,       ///< A Graph override stated the fact for the producer.
  kCompilerDerivedDtype = 10,      ///< Compiler resolved a declared element-type expression.
  kDerivedFromParameter = 12,      ///< Compiler resolved a schema-field Parameter expression.
  kDerivedAxisLayout = 11,         ///< The exact rank was derived from the axis layout.
};

/// @brief Name Tensor facts an output passes through unchanged from one of its inputs.
///
/// Combine flags with `|`. `kBounds` covers the rank bound, per-axis bounds, and byte-span bound.
enum class TensorFact : std::uint32_t {
  kMemoryKind = 1U << 0U,  ///< Physical storage class.
  kDtype = 1U << 1U,       ///< Element type.
  kRank = 1U << 2U,        ///< Logical rank.
  kStrides = 1U << 3U,     ///< Stride policy.
  kBounds = 1U << 4U,      ///< Rank, per-axis, and byte-span bounds.
  kAxisLayout = 1U << 5U,  ///< Meaning of each axis.
};

/// @brief Combine preserved Tensor facts.
[[nodiscard]] constexpr TensorFact operator|(TensorFact left, TensorFact right) noexcept {
  return static_cast<TensorFact>(static_cast<std::uint32_t>(left) |
                                 static_cast<std::uint32_t>(right));
}

/// @brief Return whether a set of preserved Tensor facts contains every fact in another.
[[nodiscard]] constexpr bool contains_tensor_facts(TensorFact facts, TensorFact required) noexcept {
  return (static_cast<std::uint32_t>(facts) & static_cast<std::uint32_t>(required)) ==
         static_cast<std::uint32_t>(required);
}

/// Every TensorFact flag.
inline constexpr TensorFact kAllTensorFacts = static_cast<TensorFact>((1U << 6U) - 1U);

/// TensorFact flags a port may bind during a lifecycle stage instead of declaring at setup. Memory
/// kind and stride policy select storage and transport, so they are always declared at setup.
inline constexpr TensorFact kLifecycleBindableTensorFacts =
    TensorFact::kDtype | TensorFact::kRank | TensorFact::kBounds | TensorFact::kAxisLayout;

/// @brief Preserve cold-path provenance for effective normalized Tensor facts.
struct TensorContractOrigins {
  TensorContractValueOrigin memory_kind{TensorContractValueOrigin::kAbsent};  ///< Storage fact.
  TensorContractValueOrigin dtype{TensorContractValueOrigin::kAbsent};        ///< Element type.
  TensorContractValueOrigin rank{TensorContractValueOrigin::kAbsent};         ///< Exact rank.
  TensorContractValueOrigin strides{TensorContractValueOrigin::kAbsent};      ///< Stride family.
  TensorContractValueOrigin axis_layout{TensorContractValueOrigin::kAbsent};  ///< Axis meaning.
  TensorContractValueOrigin max_rank{TensorContractValueOrigin::kAbsent};     ///< Rank capacity.
  TensorContractValueOrigin max_byte_span{
      TensorContractValueOrigin::kAbsent};  ///< Overall byte capacity.
  TensorContractValueOrigin max_staging_byte_span{
      TensorContractValueOrigin::kAbsent};  ///< Copy-staging capacity.
};

/// @brief Record provisioned Runtime backing separately from the current logical contract.
///
/// This inspection record is populated by the SDK; output authoring uses logical bounds.
struct TensorPoolCapacityRecord {
  std::optional<std::uint32_t> max_rank;       ///< Positive metadata slots per Tensor.
  std::optional<std::uint64_t> max_byte_span;  ///< Positive bytes per pool slot.
};

/// @brief Declare producer-side Tensor promises and optional storage intent.
///
/// Runtime-owned storage requires a concrete non-unknown memory kind, a
/// positive maximum byte span, and either a positive maximum rank or an exact
/// rank from which metadata capacity can be derived.
/// @note This owning declaration supports cold metadata allocation when copied.
/// Use const declarations; do not require TensorOutputSpec to be a constexpr value.
struct TensorOutputSpec {
  TensorRepresentation representation;  ///< Facts promised for every emitted Tensor.
  std::optional<TensorBounds> bounds;   ///< Optional finite logical/resource bounds.
  TensorOutputStorage storage{TensorOutputStorage::kPassThrough};  ///< Backing ownership intent.
  std::optional<TensorTransferPolicy> transfer;  ///< Optional interface materialization policy.
  /// Promised forms; every emitted Tensor matches at least one. Mutually exclusive with exact
  /// `representation` facts.
  TensorAlternatives alternatives;
  TensorRankSet ranks;    ///< Admitted ranks of the single-form declaration.
  TensorDtypeSet dtypes;  ///< Admitted element types of the single-form declaration.
  /// Owned maximum shape of a contiguous output, mutually exclusive with manual bounds and
  /// alternatives or direct sets. Consumers are proved against it, like TensorBounds::max_shape.
  /// Prefer bounded_shape() to keep rank, storage, and stride promises consistent. A
  /// factory-created declaration promises exact rank and bounded extents, not an exact-dimension
  /// runtime predicate.
  std::optional<TensorShape> max_shape;

  /// @brief Declare a runtime-owned contiguous output with an owned maximum shape.
  /// @param shape Finite positive extents, or an empty shape for a scalar.
  /// @param dtype Exact element type used to derive the checked byte bound.
  /// @param memory_kind Explicit storage class; device placement remains graph/partition policy.
  /// @return Owning declaration normalized when registered in an OperatorSpec.
  /// @note The compiler derives pool entries. No pool is allocated here. Invalid shape, dtype,
  /// memory, arithmetic overflow, or conflicting manual refinements fail ordinary normalization.
  [[nodiscard]] HOLOSCAN_CORE_EXPORT static TensorOutputSpec bounded_shape(TensorShape shape,
                                                                           DLDataType dtype,
                                                                           MemoryKind memory_kind);
};

/// @brief Declare a finite Tensor interoperability contract at an external boundary.
///
/// A valid boundary has a concrete non-unknown memory kind, a positive maximum
/// byte span, an effective positive maximum rank, and a concrete stride policy.
/// Omitting the stride policy during authoring may normalize to contiguous only
/// as an external-boundary convenience; ordinary ports do not make that
/// inference.
struct TensorBoundaryContract {
  TensorRepresentation representation;           ///< Independently comparable representation facts.
  TensorBounds bounds;                           ///< Required finite boundary bounds.
  std::optional<TensorTransferPolicy> transfer;  ///< Optional materialization policy.
  std::optional<MemoryConversionPolicy> memory_conversion;  ///< Optional conversion request.
};

/// @brief Hold one deep-owned normalized Tensor role contract on the cold path.
struct TensorContractRecord {
  TensorContractRole role{TensorContractRole::kInput};  ///< Direction-specific contract role.
  TensorRepresentation representation;                  ///< Validated representation facts.
  std::optional<std::uint32_t> max_rank;                ///< Effective positive metadata capacity.
  std::optional<std::uint64_t> max_byte_span;           ///< Effective positive byte-span bound.
  std::vector<TensorAxisBounds> axes;                   ///< Owned maximum-shape/stride evidence.
  std::optional<TensorTransferPolicy> transfer;  ///< Validated and defaulted transfer policy.
  std::optional<MemoryConversionPolicy> memory_conversion;  ///< Consumer-side conversion request.
  TensorOutputStorage storage{TensorOutputStorage::kPassThrough};  ///< Output storage intent.
  TensorContractOrigins origins;  ///< Diagnostic authored-versus-derived provenance.
  /// Declared forms, or empty for one form equal to this record's own facts. When present, the
  /// representation and bounds above summarize them: the facts every form shares and the largest
  /// bounds, which size Runtime-owned storage.
  std::vector<TensorAlternativeRecord> alternatives;
  /// Runtime pool provisioning with defaults applied, or absent when it equals the logical bounds.
  std::optional<TensorPoolCapacityRecord> capacity;
};

}  // namespace holoscan
