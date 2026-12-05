/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <future>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <holoscan/authoring/registry.hpp>
#include <holoscan/memory/tensor_storage.hpp>
#include <holoscan/memory/unbounded_allocator.hpp>
#include <holoscan/schema/authoring_registry.hpp>
#include <holoscan/schema/bounded_span_allocator.hpp>
#include <holoscan/schema/sdk_schemas.hpp>
#include <holoscan/schema/tensor_materialization.hpp>

namespace holoscan {
namespace {

// Allocate actual CPU bytes used to distinguish a snapshot from metadata-only serialization.
// Representative test: NestedLimitsRestoreAcrossExceptionUnwinding.
expected<Tensor, Error> scope_test_tensor() {
  constexpr std::array<std::int64_t, 1U> shape{24};
  constexpr ::DLDataType dtype{.code = kDLUInt, .bits = 8U, .lanes = 1U};
  auto tensor = make_tensor(shape,
                            dtype,
                            std::nullopt,
                            MemoryStorageType::kSystem,
                            std::make_shared<UnboundedAllocator>());
  if (!tensor)
    return tensor;
  auto bytes = tensor->mutable_data();
  if (!bytes)
    return make_unexpected(std::move(bytes).error());
  std::memset(*bytes, 73, 24U);
  return tensor;
}

// Return owned snapshot bytes, with an empty result identifying the metadata-only path.
// Representative test: NestedLimitsRestoreAcrossExceptionUnwinding.
std::vector<std::uint8_t> scoped_snapshot_bytes(const Tensor& tensor) {
  flatbuffers::FlatBufferBuilder builder;
  schema::FinishTensorBuffer(builder, schema::Tensor::Pack(builder, &tensor));
  const auto* bytes = schema::GetTensor(builder.GetBufferPointer())->data();
  return bytes == nullptr ? std::vector<std::uint8_t>{}
                          : std::vector<std::uint8_t>{bytes->begin(), bytes->end()};
}

// REQ: SCHEMA-016
TEST(TensorGatherScope, NestedLimitsRestoreAcrossExceptionUnwinding) {
  auto source = scope_test_tensor();
  ASSERT_TRUE(source);
  EXPECT_FALSE(schema::WithTensorGather::enabled());
  // Key setup: low outer bound, permissive inner bound, then a disabling nested scope throws.
  //   default --> outer16[metadata] --> inner64[bytes] --> nested0[metadata,throw] --> inner64
  {
    const schema::WithTensorGather outer{16U};
    EXPECT_TRUE(scoped_snapshot_bytes(*source).empty());
    {
      const schema::WithTensorGather inner{64U};
      EXPECT_EQ(scoped_snapshot_bytes(*source), std::vector<std::uint8_t>(24U, 73U));
      try {
        const schema::WithTensorGather disabled{0U};
        EXPECT_TRUE(scoped_snapshot_bytes(*source).empty());
        throw std::runtime_error("unwind inner snapshot policy");
      } catch (const std::runtime_error&) {
      }
      // Key assertion: actual serialization resumes the surviving inner scope's policy.
      EXPECT_EQ(schema::WithTensorGather::size_threshold_bytes(), 64U);
      EXPECT_EQ(scoped_snapshot_bytes(*source), std::vector<std::uint8_t>(24U, 73U));
    }
    EXPECT_EQ(schema::WithTensorGather::size_threshold_bytes(), 16U);
    EXPECT_TRUE(scoped_snapshot_bytes(*source).empty());
  }
  EXPECT_FALSE(schema::WithTensorGather::enabled());
  EXPECT_EQ(schema::WithTensorGather::size_threshold_bytes(), 0U);
  EXPECT_TRUE(scoped_snapshot_bytes(*source).empty());
}

// REQ: SCHEMA-016
TEST(TensorGatherScope, PoliciesAreThreadLocalAndThresholdIsStrict) {
  // Key setup: the parent gathers bytes while a fresh worker applies its own exact-size limit.
  auto source = scope_test_tensor();
  ASSERT_TRUE(source);
  const schema::WithTensorGather outer{25U};
  auto worker = std::async(std::launch::async, [tensor = *source] {
    const bool initially_disabled = !schema::WithTensorGather::enabled();
    const bool initially_metadata = scoped_snapshot_bytes(tensor).empty();
    const schema::WithTensorGather equal_bound{24U};
    const bool equal_is_metadata = scoped_snapshot_bytes(tensor).empty();
    return std::array<bool, 3U>{initially_disabled, initially_metadata, equal_is_metadata};
  });
  // Key assertion: worker policy is independent and equality does not gather; parent still copies.
  EXPECT_EQ(worker.get(), (std::array<bool, 3U>{true, true, true}));
  EXPECT_EQ(schema::WithTensorGather::size_threshold_bytes(), 25U);
  EXPECT_EQ(scoped_snapshot_bytes(*source), std::vector<std::uint8_t>(24U, 73U));
}

// REQ: SCHEMA-017
TEST(TensorMetadataBudget, ExhaustedBuilderClearsAndAcceptsSmallerMetadataWithoutLosingSource) {
  std::array<std::int64_t, TensorViewMetadata::kMaxRank> shape{};
  std::array<std::int64_t, TensorViewMetadata::kMaxRank> strides{};
  shape.fill(1);
  strides.fill(1);
  constexpr ::DLDataType dtype{.code = kDLUInt, .bits = 8U, .lanes = 1U};
  auto high_rank = make_tensor(shape,
                               dtype,
                               TensorByteStridesView{std::span<const std::int64_t>{strides}},
                               MemoryStorageType::kSystem,
                               std::make_shared<UnboundedAllocator>());
  ASSERT_TRUE(high_rank);
  auto data = high_rank->mutable_data();
  ASSERT_TRUE(data);
  *static_cast<std::uint8_t*>(*data) = 91U;
  alignas(std::max_align_t) std::array<std::byte, 128U> storage{};
  schema::detail::BoundedSpanAllocator allocator{storage};
  flatbuffers::FlatBufferBuilder builder{storage.size(), &allocator, false};
  // Key setup: admitted rank/strides exhaust metadata storage, independent of tensor byte size.
  auto rejected = schema::create_tensor_metadata(builder, *high_rank);
  ASSERT_FALSE(rejected);
  EXPECT_EQ(rejected.error().code, ErrorCode::kResourceExhausted);
  EXPECT_EQ(*static_cast<const std::uint8_t*>(high_rank->data()), 91U);
  EXPECT_EQ(high_rank->ndim(), static_cast<int>(TensorViewMetadata::kMaxRank));
  // A checked encoding failure must leave no partial offsets or inflated allocator capacity.
  ASSERT_EQ(builder.GetSize(), 0U);
  auto smaller = scope_test_tensor();
  ASSERT_TRUE(smaller);
  builder.Clear();
  auto encoded = schema::create_tensor_metadata(builder, *smaller);
  ASSERT_TRUE(encoded) << runtime_error_message(encoded.error());
  schema::FinishTensorBuffer(builder, *encoded);
  flatbuffers::Verifier verifier(builder.GetBufferPointer(), builder.GetSize());
  ASSERT_TRUE(schema::VerifyTensorBuffer(verifier));
  const auto* root = schema::GetTensor(builder.GetBufferPointer());
  auto metadata = schema::tensor_view_metadata(*root);
  ASSERT_TRUE(metadata);
  EXPECT_EQ(metadata->rank, 1U);
  EXPECT_EQ(metadata->byte_size, 24U);
  EXPECT_EQ(root->data(), nullptr);
  const auto begin = reinterpret_cast<std::uintptr_t>(storage.data());
  const auto encoded_begin = reinterpret_cast<std::uintptr_t>(builder.GetBufferPointer());
  // Key assertion: successful reuse stays inside the original caller-owned buffer.
  EXPECT_GE(encoded_begin, begin);
  EXPECT_LE(encoded_begin + builder.GetSize(), begin + storage.size());
}

class BuiltinSchemaFieldAdmission : public testing::TestWithParam<bool> {};

// REQ: SCHEMA-018
TEST_P(BuiltinSchemaFieldAdmission, RejectsMalformedFieldsAndStillAdmitsDefaultsAndBoundaryValues) {
  using Value = authoring::ForeignSchemaValue;
  ASSERT_TRUE(schema::register_sdk_schema_payloads());
  const auto name = GetParam() ? schema_identity<schema::TimeT>().canonical_name
                               : schema_identity<schema::StringT>().canonical_name;
  auto found = authoring::authoring_registry().payload_type(name);
  ASSERT_TRUE(found);
  const auto& row = found->get();
  ASSERT_NE(row.validate_schema, nullptr);
  // Key assertion: each malformed field reports its precise type/range/name cause.
  const auto rejects = [&](const Value& value, const char* token) {
    auto result = row.validate_schema(value);
    ASSERT_FALSE(result);
    EXPECT_EQ(result.error().code, ErrorCode::kInvalidArgument);
    EXPECT_EQ(result.error().message, token);
    EXPECT_TRUE(row.validate_schema(Value::object({})));
  };
  // Key setup: call the native registered facade directly, without loading a Python codec DSO.
  rejects(Value::signed_integer(7), "PYTHON_SCHEMA_PAYLOAD_TYPE_MISMATCH");
  rejects(Value::object({{"unexpected", Value::boolean(true)}}), "PYTHON_SCHEMA_FIELD_UNKNOWN");
  if (GetParam()) {
    rejects(Value::object({{"time_ns", Value::boolean(true)}}),
            "PYTHON_SCHEMA_FIELD_TYPE_MISMATCH");
    rejects(Value::object({{"acqtime_ns", Value::string("late")}}),
            "PYTHON_SCHEMA_FIELD_TYPE_MISMATCH");
    rejects(Value::object(
                {{"time_ns", Value::unsigned_integer(std::numeric_limits<std::uint64_t>::max())}}),
            "PYTHON_SCHEMA_FIELD_VALUE_OUT_OF_RANGE");
    rejects(Value::object({{"acqtime_ns",
                            Value::unsigned_integer(std::numeric_limits<std::uint64_t>::max())}}),
            "PYTHON_SCHEMA_FIELD_VALUE_OUT_OF_RANGE");
    EXPECT_TRUE(row.validate_schema(Value::object(
        {{"time_ns", Value::signed_integer(std::numeric_limits<std::int64_t>::min())},
         {"acqtime_ns", Value::signed_integer(std::numeric_limits<std::int64_t>::max())}})));
    EXPECT_TRUE(
        row.validate_schema(Value::object({{"time_ns",
                                            Value::unsigned_integer(static_cast<std::uint64_t>(
                                                std::numeric_limits<std::int64_t>::max()))}})));
  } else {
    rejects(Value::object({{"data", Value::signed_integer(9)}}),
            "PYTHON_SCHEMA_FIELD_TYPE_MISMATCH");
    EXPECT_TRUE(
        row.validate_schema(Value::object({{"data", Value::string(std::string{"A\0B", 3U})}})));
  }
  EXPECT_TRUE(row.validate_schema(Value::object({})));
}

INSTANTIATE_TEST_SUITE_P(NativeRows, BuiltinSchemaFieldAdmission, testing::Bool(),
                         [](const testing::TestParamInfo<bool>& info) {
                           return info.param ? "Time" : "String";
                         });

using EnvelopePacket = schema::TensorPacketT;
using EnvelopePayload = schema::DescriptorFlatBufferPayload<
    schema::TensorPacket, schema::flatbuffer_descriptor_metadata_capacity_v<schema::TensorPacket>>;
struct AdmissionEnvelope {
  SampleMetadata metadata{};
  EnvelopePayload payload{};
};

// Keep native receive storage alive across rejected frames and destroy every prepared inventory.
// Representative test: RejectsBeforeTypedExposureAndAcceptsNextFrame.
class EnvelopeReceiveSlot {
 public:
  explicit EnvelopeReceiveSlot(const detail::RuntimePortTypeOps& ops)
      : ops_(ops),
        arena_((ops.sample_size + sizeof(std::max_align_t) - 1U) / sizeof(std::max_align_t)) {}
  ~EnvelopeReceiveSlot() {
    if (ready_) {
      if (ops_.destroy_sample_storage)
        ops_.destroy_sample_storage(arena_.data());
      else
        ops_.destroy_sample(arena_.data());
    }
  }
  EnvelopeReceiveSlot(const EnvelopeReceiveSlot&) = delete;
  EnvelopeReceiveSlot& operator=(const EnvelopeReceiveSlot&) = delete;
  expected<void, Error> prepare() {
    auto result = ops_.prepare_sample_storage(arena_.data());
    ready_ = result.has_value();
    return result;
  }
  void* storage() { return arena_.data(); }
  const Sample<EnvelopePacket>& sample() const {
    return *std::launder(reinterpret_cast<const Sample<EnvelopePacket>*>(arena_.data()));
  }

 private:
  const detail::RuntimePortTypeOps& ops_;
  std::vector<std::max_align_t> arena_;
  bool ready_{};
};

enum class EnvelopeFault {
  kAbi,
  kHeaderSize,
  kFamily,
  kProfile,
  kTensorCount,
  kReserved,
  kPresenceMask,
  kDescriptorMask,
  kSidecarFamily,
  kSidecarToken,
};
struct EnvelopeFaultCase {
  const char* name;
  EnvelopeFault fault;
  const char* message;
};
class DescriptorEnvelopeAdmission : public testing::TestWithParam<EnvelopeFaultCase> {};

// REQ: SCHEMA-019
TEST_P(DescriptorEnvelopeAdmission, RejectsBeforeTypedExposureAndAcceptsNextFrame) {
  const auto* ops = detail::runtime_port_type_ops<EnvelopePacket>();
  ASSERT_NE(ops, nullptr);
  ASSERT_EQ(ops->wire_capacity, sizeof(AdmissionEnvelope));
  ASSERT_LE(ops->sample_alignment, alignof(std::max_align_t));
  EnvelopeReceiveSlot slot{*ops};
  ASSERT_TRUE(slot.prepare());
  auto tensor = scope_test_tensor();
  ASSERT_TRUE(tensor);
  EnvelopePacket source;
  source.data = std::make_shared<Tensor>(std::move(*tensor));
  source.sequence = 11;
  source.source = "retained-camera";
  const SampleMetadata first{.sequence = 17, .trace_id = 91, .byte_size = 24};
  const SampleMetadata next{.sequence = 18, .trace_id = 92, .byte_size = 24};
  constexpr std::uint64_t generation = 7U;
  alignas(std::max_align_t) std::array<std::byte, sizeof(AdmissionEnvelope)> wire{};
  const auto encode = [&](const SampleMetadata metadata) -> expected<std::size_t, Error> {
    auto encoded = ops->encode_descriptor_tensor_sample(&source, metadata, generation, wire);
    if (!encoded)
      return encoded;
    AdmissionEnvelope frame;
    std::memcpy(&frame, wire.data(), sizeof(frame));
    auto* descriptor = frame.payload.descriptor_at(0U);
    descriptor->payload_kind = ChannelPayloadKind::kLocalBufferDescriptor;
    descriptor->schema_id = schema_identity<EnvelopePacket>().family_id;
    descriptor->byte_size = metadata.byte_size;
    descriptor->local.token = 1U;
    descriptor->local.generation = 1U;
    descriptor->local.expected_recipient_count = 1U;
    std::memcpy(wire.data(), &frame, sizeof(frame));
    return encoded;
  };
  const auto receive = [&](std::span<const std::byte> bytes) -> expected<void, Error> {
    auto metadata = ops->descriptor_tensor_sample_metadata(bytes, 1U, generation);
    if (!metadata)
      return make_unexpected(std::move(metadata).error());
    auto layout = ops->descriptor_tensor_view_metadata(bytes, generation);
    if (!layout)
      return make_unexpected(std::move(layout).error());
    return ops->assign_descriptor_tensor_sample(slot.storage(),
                                                bytes,
                                                *source.data,
                                                detail::DescriptorTensorWireMetadata{*metadata},
                                                detail::DescriptorTensorSampleMetadata{*metadata});
  };
  auto initial_size = encode(first);
  ASSERT_TRUE(initial_size);
  ASSERT_TRUE(receive(std::span<const std::byte>{wire}.first(*initial_size)));
  const auto* holder = slot.sample().data.data.get();
  const auto* backing = slot.sample().data.data->data();
  source.sequence = 22;
  source.source = "recovered-camera";
  source.scale = 2.0;
  auto next_size = encode(next);
  ASSERT_TRUE(next_size);
  AdmissionEnvelope altered;
  std::memcpy(&altered, wire.data(), sizeof(altered));
  // Key setup: valid schema metadata remains intact; change one envelope identity/inventory fact.
  switch (GetParam().fault) {
    case EnvelopeFault::kAbi:
      ++altered.payload.envelope_abi_version;
      break;
    case EnvelopeFault::kHeaderSize:
      --altered.payload.envelope_header_size;
      break;
    case EnvelopeFault::kFamily:
      altered.payload.schema_family_id.value[0] ^= std::byte{1};
      break;
    case EnvelopeFault::kProfile:
      altered.payload.transport_profile_tag ^= 1U;
      break;
    case EnvelopeFault::kTensorCount:
      altered.payload.descriptor.tensor_count = 2U;
      break;
    case EnvelopeFault::kReserved:
      altered.payload.descriptor.reserved = 1U;
      break;
    case EnvelopeFault::kPresenceMask:
      altered.payload.descriptor.presence_mask = 0U;
      break;
    case EnvelopeFault::kDescriptorMask:
      altered.payload.descriptor.descriptor_mask = 0U;
      break;
    case EnvelopeFault::kSidecarFamily:
      altered.payload.descriptor_at(0U)->schema_id.value[0] ^= std::byte{1};
      break;
    case EnvelopeFault::kSidecarToken:
      altered.payload.descriptor_at(0U)->local.token = 0U;
      break;
  }
  std::memcpy(wire.data(), &altered, sizeof(altered));
  const auto corrupted = std::span<const std::byte>{wire}.first(*next_size);
  auto metadata = ops->descriptor_tensor_sample_metadata(corrupted, 1U, generation);
  ASSERT_FALSE(metadata);
  EXPECT_EQ(metadata.error().code, ErrorCode::kProtocolError);
  EXPECT_EQ(metadata.error().message, GetParam().message);
  auto layout = ops->descriptor_tensor_view_metadata(corrupted, generation);
  ASSERT_FALSE(layout);
  EXPECT_EQ(layout.error().code, ErrorCode::kProtocolError);
  EXPECT_EQ(layout.error().message, GetParam().message);
  auto rejected = receive(corrupted);
  ASSERT_FALSE(rejected);
  EXPECT_EQ(rejected.error().code, ErrorCode::kProtocolError);
  EXPECT_EQ(rejected.error().message, GetParam().message);
  EXPECT_EQ(slot.sample().data.sequence, 11U);
  EXPECT_EQ(slot.sample().data.source, "retained-camera");
  EXPECT_DOUBLE_EQ(slot.sample().data.scale, 1.0);
  EXPECT_EQ(slot.sample().metadata.sequence, 17U);
  EXPECT_EQ(slot.sample().metadata.trace_id, 91U);
  EXPECT_EQ(slot.sample().data.data.get(), holder);
  EXPECT_EQ(slot.sample().data.data->data(), backing);
  EXPECT_EQ(static_cast<const std::uint8_t*>(backing)[23], 73U);
  auto recovered_size = encode(next);
  ASSERT_TRUE(recovered_size);
  ASSERT_TRUE(receive(std::span<const std::byte>{wire}.first(*recovered_size)));
  // Key assertion: no rejected value became visible, and the next valid frame updates this slot.
  EXPECT_EQ(slot.sample().data.sequence, 22U);
  EXPECT_EQ(slot.sample().data.source, "recovered-camera");
  EXPECT_DOUBLE_EQ(slot.sample().data.scale, 2.0);
  EXPECT_EQ(slot.sample().metadata.sequence, 18U);
  EXPECT_EQ(slot.sample().metadata.trace_id, 92U);
  EXPECT_EQ(slot.sample().data.data.get(), holder);
  EXPECT_EQ(slot.sample().data.data->data(), backing);
}

INSTANTIATE_TEST_SUITE_P(
    WireFacts, DescriptorEnvelopeAdmission,
    testing::Values(
        EnvelopeFaultCase{
            "Abi", EnvelopeFault::kAbi, "descriptor Tensor envelope identity is invalid"},
        EnvelopeFaultCase{"HeaderSize",
                          EnvelopeFault::kHeaderSize,
                          "descriptor Tensor envelope identity is invalid"},
        EnvelopeFaultCase{
            "Family", EnvelopeFault::kFamily, "descriptor Tensor envelope identity is invalid"},
        EnvelopeFaultCase{
            "Profile", EnvelopeFault::kProfile, "descriptor Tensor envelope identity is invalid"},
        EnvelopeFaultCase{"TensorCount",
                          EnvelopeFault::kTensorCount,
                          "descriptor Tensor carriage inventory is invalid"},
        EnvelopeFaultCase{"Reserved",
                          EnvelopeFault::kReserved,
                          "descriptor Tensor carriage inventory is invalid"},
        EnvelopeFaultCase{"PresenceMask",
                          EnvelopeFault::kPresenceMask,
                          "descriptor Tensor carriage inventory is invalid"},
        EnvelopeFaultCase{"DescriptorMask",
                          EnvelopeFault::kDescriptorMask,
                          "descriptor Tensor carriage inventory is invalid"},
        EnvelopeFaultCase{"SidecarFamily",
                          EnvelopeFault::kSidecarFamily,
                          "descriptor Tensor sidecar descriptor is invalid"},
        EnvelopeFaultCase{"SidecarToken",
                          EnvelopeFault::kSidecarToken,
                          "descriptor Tensor sidecar descriptor is invalid"}),
    [](const testing::TestParamInfo<EnvelopeFaultCase>& info) { return info.param.name; });

}  // namespace
}  // namespace holoscan
