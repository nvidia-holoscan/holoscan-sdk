/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <array>
#include <concepts>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>

#include <gtest/gtest.h>

#include <holoscan/core/tensor_contract.hpp>
#include <holoscan/core/tensor_field.hpp>

#include "../support/optional_assertions.hpp"

namespace holoscan {
namespace {

static_assert(std::is_aggregate_v<TensorRepresentation>);
static_assert(std::is_aggregate_v<TensorBounds>);
static_assert(std::is_aggregate_v<TensorTransferPolicy>);
static_assert(std::is_aggregate_v<TensorInputSpec>);
static_assert(std::is_aggregate_v<TensorOutputSpec>);
static_assert(std::is_aggregate_v<TensorBoundaryContract>);
static_assert(!std::same_as<TensorInputSpec, TensorOutputSpec>);
static_assert(!std::same_as<TensorOutputSpec, TensorBoundaryContract>);

// REQ: OPERATOR-039
// REQ: OPERATOR-045
TEST(TensorContract, DirectionalContractsComposeSharedRepresentationAndBounds) {
  // Key setup: one CUDA representation and finite bounds are reused by distinct input and output
  //            role specs without introducing a CUDA device-ordinal or schema field.
  constexpr TensorRepresentation representation{
      .memory_kind = MemoryKind::kCudaDevice,
      .dtype = DLDataType{kDLFloat, 32U, 1U},
      .rank = 3U,
      .strides = TensorStridePolicy::kContiguousOnly,
  };
  constexpr TensorBounds bounds{.max_byte_span = 16U * 1024U * 1024U};
  const TensorInputSpec input{
      .representation = representation,
      .bounds = bounds,
      .memory_conversion = MemoryConversionPolicy::kDisable,
  };
  const TensorOutputSpec output{
      .representation = representation,
      .bounds = bounds,
      .storage = TensorOutputStorage::kRuntimePool,
  };

  // Key assertion: the shared facts remain identical while conversion stays consumer-side and
  //                runtime storage intent stays producer-side.
  ASSERT_TRUE(input.representation.memory_kind);
  EXPECT_EQ(*input.representation.memory_kind, MemoryKind::kCudaDevice);
  const auto& output_bounds = output.bounds;
  HOLOSCAN_ASSERT_HAS_VALUE(output_bounds);
  const auto& byte_span = output_bounds->max_byte_span;
  HOLOSCAN_ASSERT_HAS_VALUE(byte_span);
  EXPECT_EQ(*byte_span, 16U * 1024U * 1024U);
  EXPECT_EQ(input.memory_conversion, MemoryConversionPolicy::kDisable);
  EXPECT_EQ(output.storage, TensorOutputStorage::kRuntimePool);
  EXPECT_FALSE(output.transfer);
}

// REQ: GRAPH-012
TEST(TensorContract, BoundaryRetainsBorrowedAxisBoundsAndTransferPolicy) {
  constexpr std::array axes{
      TensorAxisBounds{.max_extent = 1920U, .max_abs_stride_bytes = 4U},
      TensorAxisBounds{.max_extent = 1080U, .max_abs_stride_bytes = 7680U},
  };
  // Key setup: a bounded-strided host boundary carries complete per-axis evidence and an explicit
  //            copy-capable transfer policy with a tighter staging bound.
  const TensorBoundaryContract boundary{
      .representation =
          TensorRepresentation{
              .memory_kind = MemoryKind::kPinnedHost,
              .dtype = DLDataType{kDLUInt, 8U, 1U},
              .rank = 2U,
              .strides = TensorStridePolicy::kBoundedStrided,
          },
      .bounds =
          TensorBounds{
              .max_rank = 2U,
              .max_byte_span = 8U * 1024U * 1024U,
              .axes = axes,
          },
      .transfer =
          TensorTransferPolicy{
              .foreign_emit_policy = InterfaceTensorEmitPolicy::kCopyIfNeeded,
              .max_staging_byte_span = 4U * 1024U * 1024U,
          },
  };

  // Key assertion: the role wrapper preserves all boundary-only interoperability evidence while
  //                the shared axis vocabulary remains a borrowed authoring view.
  EXPECT_EQ(boundary.bounds.axes.data(), axes.data());
  EXPECT_EQ(boundary.bounds.axes.size(), axes.size());
  ASSERT_TRUE(boundary.transfer);
  EXPECT_EQ(boundary.transfer->foreign_emit_policy, InterfaceTensorEmitPolicy::kCopyIfNeeded);
  EXPECT_EQ(boundary.transfer->max_staging_byte_span, 4U * 1024U * 1024U);
  EXPECT_FALSE(boundary.memory_conversion);
}

// REQ: GRAPH-012
TEST(TensorContract, DirectAxisBoundsUseExactRepresentationRank) {
  constexpr std::array axes{
      TensorAxisBounds{.max_extent = 1080U, .max_abs_stride_bytes = 7680U},
      TensorAxisBounds{.max_extent = 1920U, .max_abs_stride_bytes = 4U},
  };
  // Key setup: direct per-axis bounds omit max_rank while the representation supplies exact rank.
  const TensorBoundaryContract boundary{
      .representation =
          TensorRepresentation{
              .memory_kind = MemoryKind::kPinnedHost,
              .dtype = DLDataType{kDLUInt, 8U, 1U},
              .rank = 2U,
              .strides = TensorStridePolicy::kBoundedStrided,
          },
      .bounds = TensorBounds{.max_byte_span = 8U * 1024U * 1024U, .axes = axes},
  };

  const auto normalized = detail::normalize_tensor_boundary_contract(boundary);

  // Key assertion: exact rank supplies the effective axis capacity before bounds are copied.
  ASSERT_TRUE(normalized) << normalized.error().message;
  EXPECT_EQ(normalized->max_rank, 2U);
  EXPECT_EQ(normalized->origins.max_rank, TensorContractValueOrigin::kDerivedExactRank);
  ASSERT_EQ(normalized->axes.size(), axes.size());
  EXPECT_EQ(normalized->axes[0], axes[0]);
  EXPECT_EQ(normalized->axes[1], axes[1]);
}

// REQ: OPERATOR-039
// REQ: OPERATOR-045
TEST(TensorContract, ContiguousShapeHelperDerivesOwnedBounds) {
  // Key setup: a runtime-pool output supplies only exact dtype, maximum shape, and storage intent.
  std::array<std::int64_t, 3U> shape{2, 3, 4};
  const TensorOutputSpec spec{
      .representation =
          TensorRepresentation{
              .memory_kind = MemoryKind::kHost,
              .dtype = DLDataType{kDLFloat, 32U, 1U},
              .rank = 3U,
          },
      .bounds = tensor_bounds(shape),
      .storage = TensorOutputStorage::kRuntimePool,
  };
  auto normalized = detail::normalize_tensor_output_spec(spec);
  ASSERT_TRUE(normalized) << normalized.error().message;
  shape.fill(99);

  // Key assertion: normalization derives C-order strides and span, then owns the axis evidence
  //                independently of the caller's authoring arrays.
  ASSERT_EQ(normalized->max_rank, 3U);
  ASSERT_EQ(normalized->max_byte_span, 96U);
  ASSERT_EQ(normalized->representation.strides, TensorStridePolicy::kContiguousOnly);
  EXPECT_EQ(normalized->origins.max_rank, TensorContractValueOrigin::kDerivedShapeBounds);
  EXPECT_EQ(normalized->origins.max_byte_span, TensorContractValueOrigin::kDerivedShapeBounds);
  EXPECT_EQ(normalized->origins.strides, TensorContractValueOrigin::kDerivedShapeBounds);
  ASSERT_EQ(normalized->axes.size(), 3U);
  EXPECT_EQ(normalized->axes[0], (TensorAxisBounds{.max_extent = 2U, .max_abs_stride_bytes = 48U}));
  EXPECT_EQ(normalized->axes[1], (TensorAxisBounds{.max_extent = 3U, .max_abs_stride_bytes = 16U}));
  EXPECT_EQ(normalized->axes[2], (TensorAxisBounds{.max_extent = 4U, .max_abs_stride_bytes = 4U}));
}

// REQ: OPERATOR-039
// REQ: OPERATOR-045
TEST(TensorContract, BoundedShapeHelperDerivesAddressedSpan) {
  constexpr std::array<std::int64_t, 2U> shape{2, 3};
  std::array<std::uint64_t, 2U> strides{64U, 4U};
  // Key setup: explicit maximum absolute strides select bounded-strided admission without a
  //            redundant stride-family declaration or byte-span calculation.
  const TensorInputSpec spec{
      .representation = TensorRepresentation{.dtype = DLDataType{kDLUInt, 8U, 1U}, .rank = 2U},
      .bounds = tensor_bounds(shape, TensorBoundsOptions{.max_abs_byte_strides = strides}),
  };
  auto normalized = detail::normalize_tensor_input_spec(spec);
  ASSERT_TRUE(normalized) << normalized.error().message;
  strides.fill(1U);

  // Key assertion: the maximum addressed byte span is 1 + (2 - 1) * 64 + (3 - 1) * 4, and the
  //                normalized record owns the original stride evidence.
  EXPECT_EQ(normalized->max_rank, 2U);
  EXPECT_EQ(normalized->max_byte_span, 73U);
  EXPECT_EQ(normalized->representation.strides, TensorStridePolicy::kBoundedStrided);
  EXPECT_EQ(normalized->origins.max_rank, TensorContractValueOrigin::kDerivedShapeBounds);
  EXPECT_EQ(normalized->origins.max_byte_span, TensorContractValueOrigin::kDerivedShapeBounds);
  EXPECT_EQ(normalized->origins.strides, TensorContractValueOrigin::kDerivedShapeBounds);
  EXPECT_EQ(detail::tensor_representation(*normalized).strides,
            TensorStridePolicy::kBoundedStrided);
  ASSERT_EQ(normalized->axes.size(), 2U);
  EXPECT_EQ(normalized->axes[0].max_abs_stride_bytes, 64U);
  EXPECT_EQ(normalized->axes[1].max_abs_stride_bytes, 4U);
}

// REQ: OPERATOR-039
// REQ: OPERATOR-045
TEST(TensorContract, ByteSpanOnlyBoundsDoNotInventShape) {
  // Key setup: an author intentionally bounds only storage while leaving shape and rank dynamic.
  const TensorOutputSpec spec{
      .representation = TensorRepresentation{.memory_kind = MemoryKind::kPinnedHost},
      .bounds = tensor_bounds(4096U),
  };
  const auto normalized = detail::normalize_tensor_output_spec(spec);

  // Key assertion: normalization preserves the finite span without fabricating rank, axes, dtype,
  //                or a stride family.
  ASSERT_TRUE(normalized) << normalized.error().message;
  EXPECT_EQ(normalized->max_byte_span, 4096U);
  EXPECT_FALSE(normalized->max_rank);
  EXPECT_TRUE(normalized->axes.empty());
  EXPECT_FALSE(normalized->representation.dtype);
  EXPECT_FALSE(normalized->representation.strides);
}

// REQ: OPERATOR-039
// REQ: OPERATOR-045
TEST(TensorContract, CopyPolicyDefaultsStagingSpanFromOverallBound) {
  // Key setup: a finite external boundary permits fallback copies but omits a redundant staging
  //            byte-span value.
  const TensorBoundaryContract contract{
      .representation =
          TensorRepresentation{
              .memory_kind = MemoryKind::kHost,
              .dtype = DLDataType{kDLUInt, 8U, 1U},
              .rank = 1U,
          },
      .bounds = tensor_bounds(8192U),
      .transfer =
          TensorTransferPolicy{.foreign_emit_policy = InterfaceTensorEmitPolicy::kCopyIfNeeded},
  };
  const auto normalized = detail::normalize_tensor_boundary_contract(contract);

  // Key assertion: boundary normalization supplies contiguous layout and reuses the overall span
  //                as the staging bound while preserving the authored role contract.
  ASSERT_TRUE(normalized) << normalized.error().message;
  const auto& transfer = normalized->transfer;
  HOLOSCAN_ASSERT_HAS_VALUE(transfer);
  EXPECT_EQ(transfer->max_staging_byte_span, 8192U);
  EXPECT_EQ(normalized->representation.strides, TensorStridePolicy::kContiguousOnly);
  EXPECT_EQ(normalized->role, TensorContractRole::kExternalBoundary);
  EXPECT_EQ(normalized->origins.max_rank, TensorContractValueOrigin::kDerivedExactRank);
  EXPECT_EQ(normalized->origins.strides, TensorContractValueOrigin::kDefaultedBoundary);
  EXPECT_EQ(normalized->origins.max_staging_byte_span,
            TensorContractValueOrigin::kDerivedMaxByteSpan);
}

// REQ: OPERATOR-039
// REQ: OPERATOR-045
TEST(TensorContract, ShapeHelperRequiresExactDtype) {
  constexpr std::array<std::int64_t, 1U> shape{8};
  // Key setup: maximum-shape authoring omits the exact dtype needed to derive byte strides/span.
  const TensorOutputSpec spec{
      .representation = TensorRepresentation{.memory_kind = MemoryKind::kHost, .rank = 1U},
      .bounds = tensor_bounds(shape),
  };
  const auto normalized = detail::normalize_tensor_output_spec(spec);

  // Key assertion: the spec is rejected at authoring normalization instead of assuming an
  //                element size or retaining a partially derived record.
  ASSERT_FALSE(normalized);
  EXPECT_EQ(normalized.error().message, std::string_view{"GRAPH_TENSOR_BOUNDS_DTYPE_REQUIRED"});
}

// REQ: OPERATOR-039
// REQ: OPERATOR-045
TEST(TensorContract, EmptyRoleContractIsRejected) {
  // Key setup: a present role wrapper carries no representation, bounds, policy, or storage fact.
  const auto normalized = detail::normalize_tensor_input_spec(TensorInputSpec{});

  // Key assertion: callers must omit an unconstrained spec instead of supplying an ambiguous
  //                empty object.
  ASSERT_FALSE(normalized);
  EXPECT_EQ(normalized.error().message, std::string_view{"GRAPH_TENSOR_CONTRACT_EMPTY"});
}

// REQ: GRAPH-012
TEST(TensorContract, EmptyBoundaryIsRejectedBeforeContiguousDefault) {
  // Key setup: a present boundary wrapper carries no authored representation, bounds, policy, or
  //            conversion fact.
  const auto normalized = detail::normalize_tensor_boundary_contract(TensorBoundaryContract{});

  // Key assertion: the boundary convenience default cannot turn an empty contract into a valid
  //                declaration; callers must omit TopicOptions::tensor instead.
  ASSERT_FALSE(normalized);
  EXPECT_EQ(normalized.error().message, std::string_view{"GRAPH_TENSOR_CONTRACT_EMPTY"});
}

// REQ: GRAPH-012
TEST(TensorContract, BoundaryRequiresFinitePhysicalFacts) {
  // Key setup: an external boundary states an exact dtype but omits storage kind and finite
  //            rank/span capacity.
  const TensorBoundaryContract contract{
      .representation = TensorRepresentation{.dtype = DLDataType{kDLUInt, 8U, 1U}},
  };
  const auto normalized = detail::normalize_tensor_boundary_contract(contract);

  // Key assertion: a present external contract cannot defer physical provisioning facts.
  ASSERT_FALSE(normalized);
  EXPECT_EQ(normalized.error().message, std::string_view{"GRAPH_TENSOR_BOUNDARY_INVALID"});
}

// REQ: OPERATOR-039
// REQ: OPERATOR-045
TEST(TensorContract, CopyCapableOutputRequiresFiniteStagingSpan) {
  // Key setup: a pass-through output admits fallback copy but supplies no overall byte bound from
  //            which normalization could derive staging capacity.
  const TensorOutputSpec spec{
      .representation = TensorRepresentation{.memory_kind = MemoryKind::kHost},
      .transfer =
          TensorTransferPolicy{.foreign_emit_policy = InterfaceTensorEmitPolicy::kCopyIfNeeded},
  };
  const auto normalized = detail::normalize_tensor_output_spec(spec);

  // Key assertion: copy permission never implies an unbounded or runtime-grown staging pool.
  ASSERT_FALSE(normalized);
  EXPECT_EQ(normalized.error().message, std::string_view{"GRAPH_TENSOR_STAGING_INVALID"});
}

// REQ: OPERATOR-039
// REQ: OPERATOR-045
TEST(TensorContract, StagingOverrideRequiresCopyCapablePolicy) {
  // Key setup: exportable-only delivery incorrectly carries a staging-capacity override.
  const TensorOutputSpec spec{
      .representation = TensorRepresentation{.memory_kind = MemoryKind::kHost},
      .bounds = tensor_bounds(4096U),
      .transfer =
          TensorTransferPolicy{
              .foreign_emit_policy = InterfaceTensorEmitPolicy::kRequireExportable,
              .max_staging_byte_span = 4096U,
          },
  };
  const auto normalized = detail::normalize_tensor_output_spec(spec);

  // Key assertion: the diagnostic identifies the staging-policy contradiction rather than an
  //                unrelated inline-policy failure.
  ASSERT_FALSE(normalized);
  EXPECT_EQ(normalized.error().message, std::string_view{"GRAPH_TENSOR_STAGING_POLICY_INVALID"});
}

// REQ: OPERATOR-039
// REQ: OPERATOR-045
TEST(TensorContract, ExplicitStridePolicyMustMatchShapeStrideEvidence) {
  constexpr std::array<std::int64_t, 1U> shape{8};
  constexpr std::array<std::uint64_t, 1U> strides{2U};
  // Key setup: explicit bounded-stride evidence contradicts an explicit contiguous-only policy.
  const TensorInputSpec spec{
      .representation =
          TensorRepresentation{
              .dtype = DLDataType{kDLUInt, 8U, 1U},
              .rank = 1U,
              .strides = TensorStridePolicy::kContiguousOnly,
          },
      .bounds = tensor_bounds(shape, TensorBoundsOptions{.max_abs_byte_strides = strides}),
  };
  const auto normalized = detail::normalize_tensor_input_spec(spec);

  // Key assertion: the diagnostic reports contradictory stride policy, not missing bounds.
  ASSERT_FALSE(normalized);
  EXPECT_EQ(normalized.error().message, std::string_view{"GRAPH_TENSOR_STRIDE_POLICY_CONFLICT"});
}

// REQ: OPERATOR-076
TEST(TensorContract, BoundedShapeFactoryOwnsCapacityAndUsesExistingCheckedNormalization) {
  auto spec = TensorOutputSpec::bounded_shape({2, 3, 4}, dtype::kFloat32, MemoryKind::kHost);
  auto copy = spec;
  spec.max_shape->assign({1});
  const auto normalized = detail::normalize_tensor_output_spec(copy);
  ASSERT_TRUE(normalized) << normalized.error().message;
  EXPECT_EQ(normalized->max_byte_span, 96U);
  EXPECT_EQ(normalized->max_rank, 3U);
  EXPECT_EQ(normalized->representation.rank, 3U);
  EXPECT_EQ(normalized->storage, TensorOutputStorage::kRuntimePool);
  EXPECT_EQ(normalized->axes.size(), 3U);
  EXPECT_EQ(normalized->origins.max_byte_span, TensorContractValueOrigin::kDerivedShapeBounds);
  const auto explicit_spec = detail::normalize_tensor_output_spec(TensorOutputSpec{
      .representation = copy.representation,
      .bounds = tensor_bounds(*copy.max_shape),
      .storage = TensorOutputStorage::kRuntimePool,
  });
  ASSERT_TRUE(explicit_spec);
  EXPECT_TRUE(detail::tensor_contract_equal(*normalized, *explicit_spec));
  for (const auto memory : {MemoryKind::kHost, MemoryKind::kPinnedHost, MemoryKind::kCudaDevice}) {
    const auto selected = detail::normalize_tensor_output_spec(
        TensorOutputSpec::bounded_shape({2, 3, 4}, dtype::kFloat32, memory));
    ASSERT_TRUE(selected);
    EXPECT_EQ(selected->representation.memory_kind, memory);
    EXPECT_EQ(selected->max_byte_span, 96U);
  }
  const auto scalar = detail::normalize_tensor_output_spec(
      TensorOutputSpec::bounded_shape({}, dtype::kUInt8, MemoryKind::kHost));
  ASSERT_TRUE(scalar) << scalar.error().message;
  EXPECT_EQ(scalar->max_byte_span, 1U);
  EXPECT_EQ(scalar->representation.rank, 0U);
  EXPECT_EQ(scalar->max_rank, 1U);
}

// REQ: OPERATOR-076
TEST(TensorContract, TensorFieldMovesAnOwningOutputDeclaration) {
  struct FrameSchema {};
  auto spec = TensorOutputSpec::bounded_shape({4}, dtype::kUInt8, MemoryKind::kHost);
  const auto* data = spec.max_shape->data();
  const auto field =
      tensor_field(TensorFieldSelector<FrameSchema>{.field_id = 1U}, std::move(spec));
  EXPECT_EQ(field.first.field_id, 1U);
  ASSERT_TRUE(field.second.max_shape);
  EXPECT_EQ(field.second.max_shape->data(), data);
  EXPECT_EQ(*field.second.max_shape, TensorShape{4});
  EXPECT_TRUE(detail::normalize_tensor_output_spec(field.second));
}

// REQ: OPERATOR-076
TEST(TensorContract, BoundedShapeNamesConflictingFields) {
  const auto base = TensorOutputSpec::bounded_shape({4}, dtype::kFloat32, MemoryKind::kHost);
  const auto expect_error = [](const TensorOutputSpec& spec, std::string_view token) {
    const auto result = detail::normalize_tensor_output_spec(spec);
    ASSERT_FALSE(result);
    EXPECT_EQ(result.error().message, token);
  };
  const auto byte_span = detail::normalize_tensor_output_spec_with_derived_byte_span(base);
  ASSERT_FALSE(byte_span);
  EXPECT_EQ(byte_span.error().message, "GRAPH_TENSOR_BOUNDED_SHAPE_BYTE_SPAN_SOURCE_CONFLICT");
  const auto memory =
      detail::normalize_tensor_output_spec_with_derivations(base, {.memory_kind = true});
  ASSERT_FALSE(memory);
  EXPECT_EQ(memory.error().message, "GRAPH_TENSOR_BOUNDED_SHAPE_MEMORY_KIND_SOURCE_CONFLICT");
  const auto refinement =
      detail::normalize_tensor_output_spec_refinement_with_derived_byte_span(base);
  ASSERT_FALSE(refinement);
  EXPECT_EQ(refinement.error().message, "GRAPH_TENSOR_BOUNDED_SHAPE_BYTE_SPAN_SOURCE_CONFLICT");
  auto spec = base;
  spec.bounds = tensor_bounds(16U);
  expect_error(spec, "GRAPH_TENSOR_BOUNDED_SHAPE_BOUNDS_CONFLICT");
  spec = base;
  spec.storage = TensorOutputStorage::kPassThrough;
  expect_error(spec, "GRAPH_TENSOR_BOUNDED_SHAPE_STORAGE_CONFLICT");
  spec = base;
  spec.representation.rank = 2U;
  expect_error(spec, "GRAPH_TENSOR_BOUNDED_SHAPE_RANK_CONFLICT");
  spec = base;
  spec.representation.strides = TensorStridePolicy::kBoundedStrided;
  expect_error(spec, "GRAPH_TENSOR_BOUNDED_SHAPE_STRIDES_CONFLICT");
  spec = base;
  spec.max_shape = TensorShape{0};
  expect_error(spec, "GRAPH_TENSOR_BOUNDED_SHAPE_INVALID");
  const auto dtype = detail::normalize_tensor_output_spec_with_derivations(base, {.dtype = true});
  ASSERT_FALSE(dtype);
  EXPECT_EQ(dtype.error().message, "GRAPH_TENSOR_BOUNDED_SHAPE_DTYPE_SOURCE_CONFLICT");
  const TensorAlternative form{.representation = {.dtype = dtype::kFloat32}};
  spec = base;
  spec.alternatives = std::span{&form, 1U};
  expect_error(spec, "GRAPH_TENSOR_BOUNDED_SHAPE_ALTERNATIVES_CONFLICT");
  spec = base;
  spec.ranks = {1U};
  expect_error(spec, "GRAPH_TENSOR_BOUNDED_SHAPE_ALTERNATIVES_CONFLICT");
  spec = base;
  spec.dtypes = {dtype::kFloat32};
  expect_error(spec, "GRAPH_TENSOR_BOUNDED_SHAPE_ALTERNATIVES_CONFLICT");
}

// REQ: OPERATOR-076
TEST(TensorContract, BoundedShapeAcceptsAnAxisLayoutOfItsRank) {
  auto image = TensorOutputSpec::bounded_shape({480, 640, 3}, dtype::kUInt8, MemoryKind::kHost);
  image.representation.axis_layout = TensorAxisLayout::kHWC;
  const auto normalized = detail::normalize_tensor_output_spec(image);
  ASSERT_TRUE(normalized) << normalized.error().message;
  EXPECT_EQ(normalized->representation.axis_layout, TensorAxisLayout::kHWC);

  auto vector = TensorOutputSpec::bounded_shape({4}, dtype::kUInt8, MemoryKind::kHost);
  vector.representation.axis_layout = TensorAxisLayout::kHWC;
  const auto mismatched = detail::normalize_tensor_output_spec(vector);
  ASSERT_FALSE(mismatched);
  EXPECT_EQ(mismatched.error().message, "GRAPH_TENSOR_LOGICAL_BOUNDS_INVALID");
}

// REQ: OPERATOR-076
TEST(TensorContract, BoundedShapeRejectsInvalidCapacityAndConflictingRefinements) {
  for (auto shape : {TensorShape{0}, TensorShape{-1}, TensorShape{9223372036854775807LL, 4}}) {
    const auto normalized = detail::normalize_tensor_output_spec(
        TensorOutputSpec::bounded_shape(std::move(shape), dtype::kFloat32, MemoryKind::kHost));
    EXPECT_FALSE(normalized);
  }
  auto spec = TensorOutputSpec::bounded_shape({4}, dtype::kFloat32, MemoryKind::kHost);
  spec.bounds = tensor_bounds(16U);
  EXPECT_FALSE(detail::normalize_tensor_output_spec(spec));
  spec.bounds.reset();
  spec.representation.rank = 2U;
  EXPECT_FALSE(detail::normalize_tensor_output_spec(spec));
  spec.representation.rank = 1U;
  spec.storage = TensorOutputStorage::kPassThrough;
  EXPECT_FALSE(detail::normalize_tensor_output_spec(spec));
  spec.storage = TensorOutputStorage::kRuntimePool;
  EXPECT_FALSE(detail::normalize_tensor_output_spec_with_derived_byte_span(spec));
  spec.representation.memory_kind = MemoryKind::kUnknown;
  EXPECT_FALSE(detail::normalize_tensor_output_spec(spec));
  spec.representation.memory_kind.reset();
  spec.bounds = tensor_bounds(16U);
  EXPECT_FALSE(detail::normalize_tensor_output_spec_with_derivations(spec, {.memory_kind = true}));
  spec.bounds.reset();
  spec.representation.memory_kind = MemoryKind::kHost;
  spec.representation.dtype = DLDataType{kDLFloat, 32U, 0U};
  EXPECT_FALSE(detail::normalize_tensor_output_spec(spec));
}

}  // namespace
// REQ: OPERATOR-076
TEST(TensorContract, ShapeAndDirectSetsHaveOneConflictAcrossOutputNormalizers) {
  auto spec = TensorOutputSpec::bounded_shape({8, 8}, dtype::kUInt8, MemoryKind::kHost);
  spec.ranks = {2U, 3U};
  spec.alternatives = {{.representation = {.rank = 2U}}};
  for (const auto& result :
       {detail::normalize_tensor_output_spec(spec),
        detail::normalize_tensor_output_spec_with_derivations(spec, {.dtype = true}),
        detail::normalize_tensor_output_spec_refinement_with_derived_byte_span(spec)}) {
    ASSERT_FALSE(result);
    EXPECT_EQ(result.error().message, "GRAPH_TENSOR_BOUNDED_SHAPE_ALTERNATIVES_CONFLICT");
  }
}

// REQ: COMPILE-114
TEST(TensorContract, DerivedDtypeAcceptsEquivalentDirectAndGroupedRankSets) {
  const auto direct = detail::normalize_tensor_output_spec_with_derivations(
      TensorOutputSpec{.ranks = {2U, 3U}}, {.dtype = true});
  const auto grouped = detail::normalize_tensor_output_spec_with_derivations(
      TensorOutputSpec{.alternatives = {TensorAlternative{.ranks = {2U, 3U}}}}, {.dtype = true});
  ASSERT_TRUE(direct);
  ASSERT_TRUE(grouped) << grouped.error().message;
  ASSERT_EQ(direct->alternatives.size(), grouped->alternatives.size());
  ASSERT_EQ(grouped->alternatives.size(), 1U);
  EXPECT_EQ(direct->alternatives.front().rank_mask, grouped->alternatives.front().rank_mask);
  EXPECT_FALSE(grouped->alternatives.front().representation.dtype);
  const std::array<std::int64_t, 2U> shape{8, 8};
  const auto shaped = detail::normalize_tensor_output_spec_with_derivations(
      TensorOutputSpec{.alternatives = {TensorAlternative{
                           .ranks = {2U, 3U}, .bounds = TensorBounds{.max_shape = shape}}}},
      {.dtype = true});
  ASSERT_FALSE(shaped);
  EXPECT_EQ(shaped.error().message, "GRAPH_TENSOR_DTYPE_SOURCE_CONFLICT");
}

}  // namespace holoscan
