/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <flatbuffers/flatbuffers.h>

#include <holoscan/memory/tensor_storage.hpp>
#include <holoscan/memory/unbounded_allocator.hpp>
#include <holoscan/schema/tensor_materialization.hpp>
#include "core/domain/tensor_access.hpp"

namespace holoscan {
namespace {

// Allocate native CPU backing so replacement tests observe real owner retirement.
// Representative test: RejectsBeforeReplacingBackingAndThenAcceptsValidBytes.
expected<Tensor, Error> boundary_cpu_tensor(const std::span<const std::int64_t> shape) {
  constexpr ::DLDataType dtype{.code = kDLUInt, .bits = 8U, .lanes = 1U};
  return make_tensor(shape,
                     dtype,
                     std::nullopt,
                     MemoryStorageType::kSystem,
                     std::make_shared<UnboundedAllocator>());
}

struct TensorBoundaryCase {
  const char* name;
  bool scalar;
  bool materialized;
};
class TensorBoundaryRoundTrip : public testing::TestWithParam<TensorBoundaryCase> {};

// REQ: SCHEMA-013
TEST_P(TensorBoundaryRoundTrip, PreservesScalarOrEmptyShapeAndStorageSemantics) {
  const auto test = GetParam();
  const std::vector<std::int64_t> shape =
      test.scalar ? std::vector<std::int64_t>{} : std::vector<std::int64_t>{2, 0, 3};
  auto source = boundary_cpu_tensor(shape);
  ASSERT_TRUE(source) << runtime_error_message(source.error());
  if (test.scalar) {
    auto data = source->mutable_data();
    ASSERT_TRUE(data);
    *static_cast<std::uint8_t*>(*data) = 73U;
  }
  // Key setup: rank zero is a scalar, whereas a zero dimension is an empty shaped Tensor.
  //   source --> ordinary or materialized FlatBuffer --> owned value after source/wire retirement
  Tensor result;
  {
    flatbuffers::FlatBufferBuilder builder;
    if (test.materialized) {
      const schema::WithTensorMaterialization scope;
      schema::FinishTensorBuffer(builder, schema::Tensor::Pack(builder, &*source));
    } else {
      schema::FinishTensorBuffer(builder, schema::Tensor::Pack(builder, &*source));
    }
    flatbuffers::Verifier verifier(builder.GetBufferPointer(), builder.GetSize());
    ASSERT_TRUE(schema::VerifyTensorBuffer(verifier));
    const auto* root = schema::GetTensor(builder.GetBufferPointer());
    ASSERT_NE(root->shape(), nullptr);
    EXPECT_EQ(root->shape()->size(), shape.size());
    root->UnPackTo(&result);
  }
  // Key assertion: shape, storage semantics and owned scalar bytes outlive source and wire.
  *source = Tensor{};
  EXPECT_EQ(result.shape(), shape);
  EXPECT_EQ(result.ndim(), test.scalar ? 0 : 3);
  EXPECT_EQ(result.nbytes(), test.scalar ? 1 : 0);
  EXPECT_EQ(result.device().device_type, kDLCPU);
  EXPECT_EQ(result.dtype().code, kDLUInt);
  EXPECT_EQ(result.dtype().bits, 8U);
  if (test.scalar && test.materialized) {
    ASSERT_NE(result.data(), nullptr);
    EXPECT_EQ(*static_cast<const std::uint8_t*>(result.data()), 73U);
    EXPECT_TRUE(result.is_dlpack_copied());
  } else {
    // Metadata-only/empty values retain the layout without inventing owned payload bytes.
    EXPECT_EQ(result.data(), nullptr);
    EXPECT_FALSE(result.is_dlpack_copied());
  }
}

INSTANTIATE_TEST_SUITE_P(ShapesAndModes, TensorBoundaryRoundTrip,
                         testing::Values(TensorBoundaryCase{"ScalarMetadata", true, false},
                                         TensorBoundaryCase{"ScalarMaterialized", true, true},
                                         TensorBoundaryCase{"EmptyMetadata", false, false},
                                         TensorBoundaryCase{"EmptyMaterialized", false, true}),
                         [](const testing::TestParamInfo<TensorBoundaryCase>& info) {
                           return info.param.name;
                         });

// Build verifier-valid wire data; cross-field semantic admission remains the SDK's responsibility.
// Representative test: RejectsBeforeReplacingBackingAndThenAcceptsValidBytes.
enum class TensorWireFault {
  kNone,
  kMissingShape,
  kMissingDtype,
  kMissingDevice,
  kInvalidDtype,
  kUnsupportedDevice,
  kNegativeDevice,
  kNonzeroPinnedDevice,
  kNonzeroManagedDevice,
  kNegativeDimension,
  kRankMismatch,
  kStrideCount,
  kShapeOverflow,
};

flatbuffers::DetachedBuffer tensor_boundary_wire(
    const TensorWireFault fault = TensorWireFault::kNone,
    const schema::DLDevice device = {schema::DLDeviceType_kDLCPU, 0}, const bool embedded = true) {
  flatbuffers::FlatBufferBuilder builder;
  std::vector<std::int64_t> shape{6};
  if (fault == TensorWireFault::kNegativeDimension)
    shape = {-1};
  if (fault == TensorWireFault::kShapeOverflow) {
    shape = {std::numeric_limits<std::int64_t>::max(), 3};
  }
  const auto shape_offset = fault == TensorWireFault::kMissingShape
                                ? flatbuffers::Offset<flatbuffers::Vector<std::int64_t>>{}
                                : builder.CreateVector(shape);
  const schema::DLDataType dtype{
      schema::DLDataTypeCode_kDLUInt,
      static_cast<std::uint8_t>(fault == TensorWireFault::kInvalidDtype ? 0U : 8U),
      1U};
  auto wire_device = device;
  if (fault == TensorWireFault::kUnsupportedDevice)
    wire_device = {schema::DLDeviceType_kDLUnknown, 0};
  if (fault == TensorWireFault::kNegativeDevice)
    wire_device = {schema::DLDeviceType_kDLCPU, -1};
  if (fault == TensorWireFault::kNonzeroPinnedDevice)
    wire_device = {schema::DLDeviceType_kDLCUDAHost, 1};
  if (fault == TensorWireFault::kNonzeroManagedDevice)
    wire_device = {schema::DLDeviceType_kDLCUDAManaged, 1};
  flatbuffers::Offset<flatbuffers::Vector<std::int64_t>> strides{};
  if (fault == TensorWireFault::kStrideCount) {
    constexpr std::array<std::int64_t, 2U> invalid_strides{1, 1};
    strides = builder.CreateVector(invalid_strides.data(), invalid_strides.size());
  }
  constexpr std::array<std::uint8_t, 6U> bytes{1, 2, 3, 4, 5, 6};
  const auto data = embedded ? builder.CreateVector(bytes.data(), bytes.size())
                             : flatbuffers::Offset<flatbuffers::Vector<std::uint8_t>>{};
  schema::FinishTensorBuffer(
      builder,
      schema::CreateTensor(
          builder,
          data,
          shape_offset,
          fault == TensorWireFault::kMissingDtype ? nullptr : &dtype,
          fault == TensorWireFault::kMissingDevice ? nullptr : &wire_device,
          fault == TensorWireFault::kRankMismatch ? 2U : static_cast<std::uint32_t>(shape.size()),
          strides));
  return builder.Release();
}

struct MalformedTensorCase {
  const char* name;
  TensorWireFault fault;
  const char* metadata_message;
  const char* unpack_message;
};
class TensorSemanticAdmission : public testing::TestWithParam<MalformedTensorCase> {};

// REQ: SCHEMA-013
// REQ: SCHEMA-014
TEST_P(TensorSemanticAdmission, RejectsBeforeReplacingBackingAndThenAcceptsValidBytes) {
  constexpr std::array<std::int64_t, 1U> original_shape{2};
  auto destination = boundary_cpu_tensor(original_shape);
  ASSERT_TRUE(destination);
  auto original_data = destination->mutable_data();
  ASSERT_TRUE(original_data);
  const std::array<std::uint8_t, 2U> original_values{91, 92};
  std::memcpy(*original_data, original_values.data(), original_values.size());
  const std::weak_ptr<TensorMemoryReference> original_owner =
      detail::TensorAccess::context(*destination)->memory_reference;
  // Key setup: structural verification succeeds even though required semantic facts are invalid.
  auto descriptor_wire =
      tensor_boundary_wire(GetParam().fault, {schema::DLDeviceType_kDLCPU, 0}, false);
  flatbuffers::Verifier verifier(descriptor_wire.data(), descriptor_wire.size());
  ASSERT_TRUE(schema::VerifyTensorBuffer(verifier));
  const auto* descriptor = schema::GetTensor(descriptor_wire.data());
  auto metadata = schema::tensor_view_metadata(*descriptor);
  ASSERT_FALSE(metadata);
  EXPECT_EQ(metadata.error().code, ErrorCode::kCodecError);
  EXPECT_EQ(metadata.error().message, GetParam().metadata_message);
  auto embedded_wire = tensor_boundary_wire(GetParam().fault);
  flatbuffers::Verifier embedded_verifier(embedded_wire.data(), embedded_wire.size());
  ASSERT_TRUE(schema::VerifyTensorBuffer(embedded_verifier));
  try {
    schema::GetTensor(embedded_wire.data())->UnPackTo(&*destination);
    FAIL() << "Malformed metadata was accepted";
  } catch (const std::runtime_error& error) {
    EXPECT_EQ(std::string{error.what()}, GetParam().unpack_message);
  }
  EXPECT_EQ(destination->data(), *original_data);
  EXPECT_EQ(destination->shape(), (std::vector<std::int64_t>{2}));
  EXPECT_FALSE(original_owner.expired());
  EXPECT_EQ(static_cast<const std::uint8_t*>(destination->data())[1], 92U);
  // Key assertion: rejected input leaves the old value usable; valid replacement then retires it.
  auto valid_descriptor =
      tensor_boundary_wire(TensorWireFault::kNone, {schema::DLDeviceType_kDLCPU, 0}, false);
  ASSERT_TRUE(schema::tensor_view_metadata(*schema::GetTensor(valid_descriptor.data())));
  auto valid = tensor_boundary_wire();
  schema::GetTensor(valid.data())->UnPackTo(&*destination);
  EXPECT_TRUE(original_owner.expired());
  EXPECT_EQ(destination->shape(), (std::vector<std::int64_t>{6}));
  EXPECT_TRUE(destination->is_dlpack_copied());
  EXPECT_EQ(static_cast<const std::uint8_t*>(destination->data())[5], 6U);
}

INSTANTIATE_TEST_SUITE_P(
    VerifierValid, TensorSemanticAdmission,
    testing::Values(
        MalformedTensorCase{"MissingShape",
                            TensorWireFault::kMissingShape,
                            "Tensor metadata shape is missing",
                            "cannot unpack FlatBuffer Tensor without shape metadata"},
        MalformedTensorCase{"MissingDtype",
                            TensorWireFault::kMissingDtype,
                            "Tensor metadata dtype is missing",
                            "cannot unpack FlatBuffer Tensor without dtype metadata"},
        MalformedTensorCase{"MissingDevice",
                            TensorWireFault::kMissingDevice,
                            "Tensor metadata device is missing",
                            "cannot unpack FlatBuffer Tensor without device metadata"},
        MalformedTensorCase{"InvalidDtype",
                            TensorWireFault::kInvalidDtype,
                            "Tensor metadata dtype is invalid",
                            "cannot unpack FlatBuffer Tensor with invalid dtype"},
        MalformedTensorCase{"UnsupportedDevice",
                            TensorWireFault::kUnsupportedDevice,
                            "Tensor metadata device is unsupported",
                            "cannot unpack FlatBuffer Tensor with unsupported device type"},
        MalformedTensorCase{"NegativeDevice",
                            TensorWireFault::kNegativeDevice,
                            "Tensor metadata device id is negative",
                            "cannot unpack FlatBuffer Tensor with negative device id"},
        MalformedTensorCase{"NegativeDimension",
                            TensorWireFault::kNegativeDimension,
                            "Tensor metadata layout is invalid",
                            "cannot unpack FlatBuffer Tensor with invalid layout metadata"},
        MalformedTensorCase{"RankMismatch",
                            TensorWireFault::kRankMismatch,
                            "Tensor metadata ndim does not match shape size",
                            "cannot unpack FlatBuffer Tensor whose ndim does not match shape size"},
        MalformedTensorCase{
            "StrideCount",
            TensorWireFault::kStrideCount,
            "Tensor metadata strides size does not match rank",
            "cannot unpack FlatBuffer Tensor whose strides size does not match ndim"},
        MalformedTensorCase{"ShapeOverflow",
                            TensorWireFault::kShapeOverflow,
                            "Tensor metadata layout is invalid",
                            "cannot unpack FlatBuffer Tensor with invalid layout metadata"},
        MalformedTensorCase{
            "NonzeroPinnedDevice",
            TensorWireFault::kNonzeroPinnedDevice,
            "Tensor metadata host or managed device id must be zero",
            "cannot unpack FlatBuffer Tensor with nonzero host or managed device id"},
        MalformedTensorCase{
            "NonzeroManagedDevice",
            TensorWireFault::kNonzeroManagedDevice,
            "Tensor metadata host or managed device id must be zero",
            "cannot unpack FlatBuffer Tensor with nonzero host or managed device id"}),
    [](const testing::TestParamInfo<MalformedTensorCase>& info) { return info.param.name; });

// REQ: SCHEMA-013
TEST(TensorSemanticAdmission, DescriptorRejectsEmbeddedBytesAndExcessiveRankThenRecovers) {
  // Key setup: verifier-valid metadata separately carries forbidden bytes or excessive rank.
  auto inline_wire = tensor_boundary_wire();
  auto inline_metadata = schema::tensor_view_metadata(*schema::GetTensor(inline_wire.data()));
  ASSERT_FALSE(inline_metadata);
  EXPECT_EQ(inline_metadata.error().code, ErrorCode::kCodecError);
  EXPECT_EQ(inline_metadata.error().message,
            "descriptor-backed Tensor metadata contains embedded bytes");
  flatbuffers::FlatBufferBuilder builder;
  const std::vector<std::int64_t> shape(TensorViewMetadata::kMaxRank + 1U, 1);
  const auto shape_offset = builder.CreateVector(shape);
  const schema::DLDataType dtype{schema::DLDataTypeCode_kDLUInt, 8U, 1U};
  const schema::DLDevice device{schema::DLDeviceType_kDLCPU, 0};
  schema::FinishTensorBuffer(
      builder,
      schema::CreateTensor(
          builder, 0, shape_offset, &dtype, &device, static_cast<std::uint32_t>(shape.size())));
  flatbuffers::Verifier verifier(builder.GetBufferPointer(), builder.GetSize());
  ASSERT_TRUE(schema::VerifyTensorBuffer(verifier));
  auto excessive = schema::tensor_view_metadata(*schema::GetTensor(builder.GetBufferPointer()));
  ASSERT_FALSE(excessive);
  EXPECT_EQ(excessive.error().code, ErrorCode::kCodecError);
  EXPECT_EQ(excessive.error().message, "Tensor metadata rank exceeds descriptor limit");
  // Key assertion: each rejected descriptor has an attributed cause; valid decode still works.
  auto valid = tensor_boundary_wire(TensorWireFault::kNone, device, false);
  auto recovered = schema::tensor_view_metadata(*schema::GetTensor(valid.data()));
  ASSERT_TRUE(recovered);
  EXPECT_EQ(recovered->rank, 1U);
  EXPECT_EQ(recovered->byte_size, 6U);
}

// Restore the test thread even when a regression or fatal assertion leaves a changed device.
// Representative test: OtherLocalDeviceAllocationRestoresAmbientDevice.
class RestoreAmbientTensorTestDevice {
 public:
  explicit RestoreAmbientTensorTestDevice(const int device) : device_(device) {}
  ~RestoreAmbientTensorTestDevice() { (void)cudaSetDevice(device_); }
  RestoreAmbientTensorTestDevice(const RestoreAmbientTensorTestDevice&) = delete;
  RestoreAmbientTensorTestDevice& operator=(const RestoreAmbientTensorTestDevice&) = delete;

 private:
  int device_;
};

class TensorUnpackCudaPlacement : public testing::TestWithParam<schema::DLDeviceType> {};

// REQ: SCHEMA-014
TEST_P(TensorUnpackCudaPlacement, InvalidDeviceIdPreservesDestinationAndValidIdRecovers) {
  int device_count{};
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
    (void)cudaGetLastError();
    GTEST_SKIP() << "CUDA device required for materialization placement validation";
  }
  int ambient{};
  ASSERT_EQ(cudaGetDevice(&ambient), cudaSuccess);
  RestoreAmbientTensorTestDevice restore{ambient};
  if (GetParam() == schema::DLDeviceType_kDLCUDAManaged) {
    int supported{};
    ASSERT_EQ(cudaDeviceGetAttribute(&supported, cudaDevAttrManagedMemory, ambient), cudaSuccess);
    if (!supported)
      GTEST_SKIP() << "Managed memory is not supported by this CUDA device";
  }
  constexpr std::array<std::int64_t, 1U> shape{2};
  auto result = boundary_cpu_tensor(shape);
  ASSERT_TRUE(result);
  const auto* old_data = result->data();
  const std::weak_ptr<TensorMemoryReference> old_owner =
      detail::TensorAccess::context(*result)->memory_reference;
  // Key setup: CUDA carries an ordinal; pinned/managed identifiers must instead be zero.
  const bool cuda_device = GetParam() == schema::DLDeviceType_kDLCUDA;
  auto bad =
      tensor_boundary_wire(TensorWireFault::kNone, {GetParam(), cuda_device ? device_count : 1});
  EXPECT_THROW(schema::GetTensor(bad.data())->UnPackTo(&*result), std::runtime_error);
  EXPECT_EQ(result->data(), old_data);
  EXPECT_FALSE(old_owner.expired());
  int after{};
  ASSERT_EQ(cudaGetDevice(&after), cudaSuccess);
  EXPECT_EQ(after, ambient);
  // Key assertion: failure preserves the old owner and ambient device; a valid allocation recovers.
  if (cuda_device) {
    // Metadata-only CUDA views can still describe a remote ordinal without allocating locally.
    auto remote_wire =
        tensor_boundary_wire(TensorWireFault::kNone, {GetParam(), device_count}, false);
    Tensor remote;
    schema::GetTensor(remote_wire.data())->UnPackTo(&remote);
    EXPECT_EQ(remote.device().device_id, device_count);
    EXPECT_EQ(remote.data(), nullptr);
  }
  const int valid_id = cuda_device ? ambient : 0;
  auto good = tensor_boundary_wire(TensorWireFault::kNone, {GetParam(), valid_id});
  schema::GetTensor(good.data())->UnPackTo(&*result);
  EXPECT_TRUE(old_owner.expired());
  EXPECT_EQ(result->device().device_id, valid_id);
  EXPECT_EQ(result->device().device_type, static_cast<::DLDeviceType>(GetParam()));
  cudaPointerAttributes attributes{};
  ASSERT_EQ(cudaPointerGetAttributes(&attributes, result->data()), cudaSuccess);
  EXPECT_EQ(attributes.device, ambient);
  std::array<std::uint8_t, 6U> actual{};
  ASSERT_EQ(cudaMemcpy(actual.data(), result->data(), actual.size(), cudaMemcpyDefault),
            cudaSuccess);
  EXPECT_EQ(actual, (std::array<std::uint8_t, 6U>{1, 2, 3, 4, 5, 6}));
  ASSERT_EQ(cudaGetDevice(&after), cudaSuccess);
  EXPECT_EQ(after, ambient);
}

// REQ: SCHEMA-014
TEST(TensorUnpackCudaPlacement, OtherLocalDeviceAllocationRestoresAmbientDevice) {
  // Key setup: allocate CUDA storage away from the ambient device, then host/managed on device 1.
  int count{};
  if (cudaGetDeviceCount(&count) != cudaSuccess || count < 2) {
    (void)cudaGetLastError();
    GTEST_SKIP() << "Two CUDA devices required to qualify non-ambient placement";
  }
  int ambient{};
  ASSERT_EQ(cudaGetDevice(&ambient), cudaSuccess);
  RestoreAmbientTensorTestDevice restore{ambient};
  const int target = (ambient + 1) % count;
  auto wire = tensor_boundary_wire(TensorWireFault::kNone, {schema::DLDeviceType_kDLCUDA, target});
  Tensor result;
  schema::GetTensor(wire.data())->UnPackTo(&result);
  int after{};
  ASSERT_EQ(cudaGetDevice(&after), cudaSuccess);
  // Key assertion: only device storage uses its encoded ordinal; host/managed retain DLPack id 0.
  EXPECT_EQ(after, ambient);
  EXPECT_EQ(result.device().device_id, target);
  cudaPointerAttributes attributes{};
  ASSERT_EQ(cudaPointerGetAttributes(&attributes, result.data()), cudaSuccess);
  EXPECT_EQ(attributes.device, target);
  std::array<std::uint8_t, 6U> actual{};
  ASSERT_EQ(cudaMemcpy(actual.data(), result.data(), actual.size(), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(actual, (std::array<std::uint8_t, 6U>{1, 2, 3, 4, 5, 6}));
  ASSERT_EQ(cudaGetDevice(&after), cudaSuccess);
  EXPECT_EQ(after, ambient);
  // Device 1 distinguishes ambient allocation from accidentally selecting fixed DLPack ID zero.
  ASSERT_EQ(cudaSetDevice(1), cudaSuccess);
  for (const auto type : {schema::DLDeviceType_kDLCUDAHost, schema::DLDeviceType_kDLCUDAManaged}) {
    if (type == schema::DLDeviceType_kDLCUDAManaged) {
      int supported{};
      ASSERT_EQ(cudaDeviceGetAttribute(&supported, cudaDevAttrManagedMemory, 1), cudaSuccess);
      if (!supported)
        continue;
    }
    auto host_wire = tensor_boundary_wire(TensorWireFault::kNone, {type, 0});
    Tensor host_or_managed;
    schema::GetTensor(host_wire.data())->UnPackTo(&host_or_managed);
    EXPECT_EQ(host_or_managed.device().device_id, 0);
    ASSERT_EQ(cudaGetDevice(&after), cudaSuccess);
    EXPECT_EQ(after, 1);
    ASSERT_EQ(cudaPointerGetAttributes(&attributes, host_or_managed.data()), cudaSuccess);
    EXPECT_EQ(attributes.device, 1);
  }
}

INSTANTIATE_TEST_SUITE_P(Storage, TensorUnpackCudaPlacement,
                         testing::Values(schema::DLDeviceType_kDLCUDAHost,
                                         schema::DLDeviceType_kDLCUDA,
                                         schema::DLDeviceType_kDLCUDAManaged),
                         [](const testing::TestParamInfo<schema::DLDeviceType>& info) {
                           if (info.param == schema::DLDeviceType_kDLCUDAHost)
                             return "PinnedHost";
                           return info.param == schema::DLDeviceType_kDLCUDA ? "Device" : "Managed";
                         });

}  // namespace
}  // namespace holoscan
