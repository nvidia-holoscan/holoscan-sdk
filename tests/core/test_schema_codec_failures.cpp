/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <holoscan/memory/tensor_storage.hpp>
#include <holoscan/schema/sdk_schemas.hpp>
#include "core/domain/tensor_access.hpp"

namespace holoscan {
namespace {

using Packet = schema::TensorPacketT;
enum class CodecPhase { kPrepare, kEncode, kAssign };
enum class CodecFailure {
  kNone,
  kReturnedError,
  kException,
  kAllocationException,
  kLongException,
  kNonStandardException
};
struct CodecFailureCase {
  const char* name;
  CodecPhase phase;
  CodecFailure failure;
};

// A provider may reject a value or throw before mutation. Keep the codec itself stateless, as
// required by the public adapter, and isolate its controlled failure to this test thread.
// Representative test: FailureReleasesUncommittedOwnersAndSameSlotRecovers.
struct CodecProbe {
  static inline thread_local CodecPhase phase{CodecPhase::kPrepare};
  static inline thread_local CodecFailure failure{CodecFailure::kNone};
  static inline thread_local std::weak_ptr<Tensor> prepared_holder;
  static expected<void, Error> check(const CodecPhase operation) {
    if (operation != phase || failure == CodecFailure::kNone)
      return {};
    if (failure == CodecFailure::kException)
      throw std::runtime_error("provider rejected value");
    if (failure == CodecFailure::kLongException)
      throw std::runtime_error("provider\n\x7f" + std::string(200U, 'x'));
    if (failure == CodecFailure::kNonStandardException)
      throw 7;
    if (failure == CodecFailure::kAllocationException)
      throw std::bad_alloc{};
    return make_unexpected(Error{ErrorCode::kInvalidArgument, "PROVIDER_REJECTED_VALUE"});
  }
};
// Restore provider controls even when a fatal assertion leaves a case early.
// Representative test: FailureReleasesUncommittedOwnersAndSameSlotRecovers.
struct ResetCodecProbe {
  ~ResetCodecProbe() {
    CodecProbe::failure = CodecFailure::kNone;
    CodecProbe::prepared_holder.reset();
  }
};

struct RecoverablePacketCodec {
  expected<void, Error> prepare(Packet& value) const {
    CodecProbe::prepared_holder = value.data;
    return CodecProbe::check(CodecPhase::kPrepare);
  }
  void reset(Packet& value) const noexcept {
    value.sequence = 0;
    value.source.clear();
    value.scale = 1.0;
  }
  expected<flatbuffers::Offset<schema::TensorPacket>, Error> encode_root(
      flatbuffers::FlatBufferBuilder& builder, const Packet& source,
      const std::span<const flatbuffers::Offset<schema::Tensor>> tensors) const {
    auto checked = CodecProbe::check(CodecPhase::kEncode);
    if (!checked)
      return make_unexpected(std::move(checked).error());
    const auto name = builder.CreateString(source.source);
    schema::TensorPacketBuilder root{builder};
    root.add_sequence(source.sequence);
    root.add_source(name);
    root.add_scale(source.scale);
    root.add_data(tensors[0]);
    return root.Finish();
  }
  expected<void, Error> assign_root(Packet& value, const schema::TensorPacket& root) const {
    auto checked = CodecProbe::check(CodecPhase::kAssign);
    if (!checked)
      return checked;
    value.sequence = root.sequence();
    value.source = root.source() == nullptr ? "" : root.source()->str();
    value.scale = root.scale();
    return {};
  }
};

// Retire only successfully constructed samples, including when preparation throws internally.
// Representative test: FailureReleasesUncommittedOwnersAndSameSlotRecovers.
class CodecPacketSlot {
 public:
  explicit CodecPacketSlot(const detail::RuntimePortTypeOps& ops) : ops_(ops) {}
  ~CodecPacketSlot() {
    if (ready_)
      ops_.destroy_sample(storage_.data());
  }
  CodecPacketSlot(const CodecPacketSlot&) = delete;
  CodecPacketSlot& operator=(const CodecPacketSlot&) = delete;
  expected<void, Error> prepare() {
    auto result = ops_.prepare_sample_storage(storage_.data());
    ready_ = result.has_value();
    return result;
  }
  void* storage() { return storage_.data(); }
  Sample<Packet>& sample() {
    return *std::launder(reinterpret_cast<Sample<Packet>*>(storage_.data()));
  }

 private:
  const detail::RuntimePortTypeOps& ops_;
  alignas(Sample<Packet>) std::array<std::byte, sizeof(Sample<Packet>)> storage_{};
  bool ready_{};
};

// Count actual backing destruction, independently of native Tensor holder reuse.
// Representative test: FailureReleasesUncommittedOwnersAndSameSlotRecovers.
expected<Tensor, Error> counted_packet_tensor(const std::uint8_t value,
                                              const std::shared_ptr<std::atomic<int>>& released) {
  constexpr std::array<std::int64_t, 1U> shape{4};
  constexpr ::DLDataType dtype{.code = kDLUInt, .bits = 8U, .lanes = 1U};
  auto bytes = std::make_shared<std::array<std::uint8_t, 4U>>();
  bytes->fill(value);
  return make_tensor(shape,
                     dtype,
                     std::nullopt,
                     MemoryStorageType::kSystem,
                     bytes->data(),
                     [bytes, released](void*) -> expected<void, Error> {
                       (void)bytes;
                       released->fetch_add(1);
                       return {};
                     });
}

class CustomDescriptorCodecRecovery : public testing::TestWithParam<CodecFailureCase> {};

// REQ: SCHEMA-015
TEST_P(CustomDescriptorCodecRecovery, FailureReleasesUncommittedOwnersAndSameSlotRecovers) {
  ResetCodecProbe reset_probe;
  const auto scenario = GetParam();
  CodecProbe::phase = scenario.phase;
  CodecProbe::failure = CodecFailure::kNone;
  const auto ops = schema::make_standard_descriptor_tensor_port_type_ops<
      Packet,
      schema::TensorPacket,
      schema::flatbuffer_descriptor_metadata_capacity_v<schema::TensorPacket>,
      &Packet::data>(RecoverablePacketCodec{});
  ASSERT_EQ(ops.sample_size, sizeof(Sample<Packet>));
  CodecPacketSlot slot{ops};
  const auto expect_failure = [&](const auto& result) {
    ASSERT_FALSE(result);
    const auto expected =
        scenario.failure == CodecFailure::kReturnedError         ? ErrorCode::kInvalidArgument
        : scenario.failure == CodecFailure::kAllocationException ? ErrorCode::kResourceExhausted
                                                                 : ErrorCode::kCodecError;
    EXPECT_EQ(result.error().code, expected);
    if (scenario.failure == CodecFailure::kReturnedError)
      EXPECT_EQ(result.error().message, "PROVIDER_REJECTED_VALUE");
    const std::string prefix =
        scenario.phase == CodecPhase::kPrepare  ? "descriptor sample preparation failed"
        : scenario.phase == CodecPhase::kEncode ? "descriptor metadata encoding failed"
                                                : "descriptor metadata assignment failed";
    if (scenario.failure == CodecFailure::kException)
      EXPECT_EQ(result.error().message, prefix + ": provider rejected value");
    if (scenario.failure == CodecFailure::kLongException)
      EXPECT_EQ(result.error().message, prefix + ": provider??" + std::string(118U, 'x') + "...");
    if (scenario.failure == CodecFailure::kNonStandardException)
      EXPECT_EQ(result.error().message, prefix);
  };
  // Key setup: fail one provider callback, then reuse the same slot and wire storage successfully.
  //   prepare --> seed old value --> encode new --> assign new --> retained Tensor --> final
  //   release
  if (scenario.phase == CodecPhase::kPrepare) {
    CodecProbe::failure = scenario.failure;
    const auto failed_preparation = slot.prepare();
    ASSERT_FALSE(failed_preparation);
    expect_failure(failed_preparation);
    EXPECT_TRUE(CodecProbe::prepared_holder.expired());
    CodecProbe::failure = CodecFailure::kNone;
  }
  ASSERT_TRUE(slot.prepare());
  const auto* holder = slot.sample().data.data.get();
  auto old_released = std::make_shared<std::atomic<int>>(0);
  auto new_released = std::make_shared<std::atomic<int>>(0);
  Packet source{};
  auto old_tensor = counted_packet_tensor(31U, old_released);
  ASSERT_TRUE(old_tensor);
  source.data = std::make_shared<Tensor>(std::move(*old_tensor));
  source.sequence = 101;
  source.source = "seed-camera";
  const SampleMetadata old_metadata{.sequence = 7, .trace_id = 91, .byte_size = 4};
  std::vector<std::max_align_t> arena((ops.wire_capacity + sizeof(std::max_align_t) - 1U) /
                                      sizeof(std::max_align_t));
  auto wire = std::as_writable_bytes(std::span{arena}).first(ops.wire_capacity);
  ASSERT_TRUE(ops.encode_descriptor_tensor_sample(&source, old_metadata, 1U, wire));
  ASSERT_TRUE(
      ops.assign_descriptor_tensor_sample(slot.storage(),
                                          wire,
                                          *source.data,
                                          detail::DescriptorTensorWireMetadata{old_metadata},
                                          detail::DescriptorTensorSampleMetadata{old_metadata}));
  source.data.reset();
  EXPECT_EQ(old_released->load(), 0);
  auto new_tensor = counted_packet_tensor(79U, new_released);
  ASSERT_TRUE(new_tensor);
  source.data = std::make_shared<Tensor>(std::move(*new_tensor));
  source.sequence = 202;
  source.source = "replacement-camera";
  source.scale = 2.0;
  const SampleMetadata new_metadata{.sequence = 8, .trace_id = 92, .byte_size = 4};
  const std::weak_ptr<TensorMemoryReference> new_owner =
      detail::TensorAccess::context(*source.data)->memory_reference;
  const auto baseline_owners = new_owner.use_count();
  const auto expect_seed_unchanged = [&] {
    EXPECT_EQ(slot.sample().data.sequence, 101U);
    EXPECT_EQ(slot.sample().data.source, "seed-camera");
    EXPECT_EQ(slot.sample().metadata.sequence, 7U);
    EXPECT_EQ(slot.sample().metadata.trace_id, 91U);
    EXPECT_EQ(slot.sample().data.data.get(), holder);
    EXPECT_EQ(static_cast<const std::uint8_t*>(slot.sample().data.data->data())[0], 31U);
    EXPECT_EQ(old_released->load(), 0);
    EXPECT_EQ(new_released->load(), 0);
    EXPECT_EQ(new_owner.use_count(), baseline_owners);
  };
  if (scenario.phase == CodecPhase::kEncode) {
    CodecProbe::failure = scenario.failure;
    expect_failure(ops.encode_descriptor_tensor_sample(&source, new_metadata, 1U, wire));
    expect_seed_unchanged();
    CodecProbe::failure = CodecFailure::kNone;
  }
  ASSERT_TRUE(ops.encode_descriptor_tensor_sample(&source, new_metadata, 1U, wire));
  if (scenario.phase == CodecPhase::kAssign) {
    CodecProbe::failure = scenario.failure;
    expect_failure(
        ops.assign_descriptor_tensor_sample(slot.storage(),
                                            wire,
                                            *source.data,
                                            detail::DescriptorTensorWireMetadata{new_metadata},
                                            detail::DescriptorTensorSampleMetadata{new_metadata}));
    expect_seed_unchanged();
    CodecProbe::failure = CodecFailure::kNone;
  }
  ASSERT_TRUE(
      ops.assign_descriptor_tensor_sample(slot.storage(),
                                          wire,
                                          *source.data,
                                          detail::DescriptorTensorWireMetadata{new_metadata},
                                          detail::DescriptorTensorSampleMetadata{new_metadata}));
  EXPECT_EQ(old_released->load(), 1);
  EXPECT_EQ(slot.sample().data.data.get(), holder);
  EXPECT_EQ(slot.sample().data.sequence, 202U);
  EXPECT_EQ(slot.sample().data.source, source.source);
  EXPECT_DOUBLE_EQ(slot.sample().data.scale, 2.0);
  EXPECT_EQ(slot.sample().metadata.sequence, 8U);
  EXPECT_EQ(slot.sample().metadata.trace_id, 92U);
  Tensor retained = *slot.sample().data.data;
  source.data.reset();
  ops.reset_sample_storage(slot.storage());
  EXPECT_EQ(slot.sample().data.data.get(), holder);
  EXPECT_TRUE(slot.sample().data.source.empty());
  EXPECT_EQ(slot.sample().metadata.sequence, 0U);
  // Key assertion: failure retained no extra claim; successful assignment retains real bytes until
  // the last independent Tensor retires, even after the native sample is reset.
  EXPECT_EQ(new_released->load(), 0);
  EXPECT_EQ(static_cast<const std::uint8_t*>(retained.data())[3], 79U);
  retained = Tensor{};
  EXPECT_TRUE(new_owner.expired());
  EXPECT_EQ(new_released->load(), 1);
}

INSTANTIATE_TEST_SUITE_P(
    ProviderFailures, CustomDescriptorCodecRecovery,
    testing::Values(
        CodecFailureCase{
            "PrepareReturnedError", CodecPhase::kPrepare, CodecFailure::kReturnedError},
        CodecFailureCase{"PrepareException", CodecPhase::kPrepare, CodecFailure::kException},
        CodecFailureCase{"PrepareNonStandardException",
                         CodecPhase::kPrepare,
                         CodecFailure::kNonStandardException},
        CodecFailureCase{
            "PrepareLongException", CodecPhase::kPrepare, CodecFailure::kLongException},
        CodecFailureCase{
            "EncodeNonStandardException", CodecPhase::kEncode, CodecFailure::kNonStandardException},
        CodecFailureCase{
            "PrepareAllocationException", CodecPhase::kPrepare, CodecFailure::kAllocationException},
        CodecFailureCase{"EncodeReturnedError", CodecPhase::kEncode, CodecFailure::kReturnedError},
        CodecFailureCase{"EncodeException", CodecPhase::kEncode, CodecFailure::kException},
        CodecFailureCase{
            "EncodeAllocationException", CodecPhase::kEncode, CodecFailure::kAllocationException},
        CodecFailureCase{"AssignReturnedError", CodecPhase::kAssign, CodecFailure::kReturnedError},
        CodecFailureCase{"AssignException", CodecPhase::kAssign, CodecFailure::kException},
        CodecFailureCase{
            "AssignNonStandardException", CodecPhase::kAssign, CodecFailure::kNonStandardException},
        CodecFailureCase{
            "AssignAllocationException", CodecPhase::kAssign, CodecFailure::kAllocationException}),
    [](const testing::TestParamInfo<CodecFailureCase>& info) { return info.param.name; });

}  // namespace
}  // namespace holoscan
