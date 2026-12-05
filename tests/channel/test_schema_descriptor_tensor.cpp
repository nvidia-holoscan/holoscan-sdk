/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <holomq/byte_slice.hpp>
#include <holomq/context_builder.hpp>
#include <holoscan/core/domain/tensor.hpp>
#include <holoscan/core/errors.hpp>
#include <holoscan/memory/block_memory_pool.hpp>
#include <holoscan/memory/tensor_storage.hpp>
#include <holoscan/schema/descriptor_flatbuffer_payload.hpp>
// Provides generated owning types and schema-trait specializations.
#include <holoscan/schema/flatbuffer_schema_package.hpp>  // NOLINT(misc-include-cleaner)
#include <holoscan/schema/inline_flatbuffer_payload.hpp>
#include <holoscan/schema/tensor_materialization.hpp>
#include <holoscan/sensor_io/image_metadata.hpp>
#include <holoscan/sensor_io/sensor_schema_package.hpp>

#include "../../src/channel/channel_common.hpp"
#include "../../src/channel/channel_payload_frame.hpp"
#include "../../src/channel/channel_payload_limits.hpp"
#include "../../src/channel/channel_tensor_schema_payload.hpp"
#include "../../src/channel/channel_tensor_test_access.hpp"
#include "../../src/channel/holomq_tensor.hpp"
#include "../../src/channel/payload_descriptor_wire.hpp"
#include "../../src/runtime/channel_runtime_binding_access.hpp"
#include "../common/allocation_counter.hpp"
#include "../common/cuda_test_utils.hpp"

#include <flatbuffers/flatbuffer_builder.h>
#include <flatbuffers/verifier.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#if HOLOMQ_HAS_NATIVE_DESCRIPTOR_READINESS
#if !defined(_WIN32)
#include <poll.h>
#endif
#endif
#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>
#endif

#include "channel_holomq_test_support.hpp"
#include "channel_test_support.hpp"
// Registers the generated CustomControl owning type with schema concepts.
#include "custom_control_schema_traits.hpp"  // NOLINT(misc-include-cleaner)
#include "header_generated.h"
#include "image_generated.h"
#include "tensor_generated.h"
#include "tensor_triplet_schema_traits.hpp"  // NOLINT(misc-include-cleaner)
#include "time_generated.h"

#include "schema_test_types.hpp"

namespace {

using namespace holoscan::channel_schema_test;
using holoscan::channel_test::ChildProcessCleanup;
using holoscan::channel_test::HoloMQTestMemoryKind;
using holoscan::channel_test::make_options;
using holoscan::channel_test::make_unique_channel_name;
using holoscan::channel_test::read_exact;
using holoscan::channel_test::try_acquire_buffer;
using holoscan::channel_test::verify_host_pattern;
using holoscan::channel_test::wait_for_subscribers;
using holoscan::channel_test::wait_until;
using holoscan::channel_test::write_exact;
using holoscan::channel_test::write_host_pattern;

class BackpressuredTensorSchemaPayloadPublisher final
    : public holoscan::channel_internal::TensorSchemaPayloadPublisher {
 public:
  [[nodiscard]] holoscan::expected<holoscan::channel_internal::TensorSchemaPayloadReservation,
                                   holoscan::Error>
  reserve_tensors(std::span<const holoscan::Tensor>, bool) override {
    ++reserve_calls;
    return holoscan::make_unexpected(holoscan::Error{holoscan::ErrorCode::kBackpressured});
  }

  [[nodiscard]] holoscan::expected<std::uint32_t, holoscan::Error> publish_payload(
      std::span<const std::byte>, holoscan::channel_internal::TensorSchemaPayloadReservation,
      holoscan::SampleMetadata) override {
    return holoscan::make_unexpected(holoscan::Error{holoscan::ErrorCode::kFailure});
  }

  [[nodiscard]] holoscan::channel_internal::InlinePublicationResult close_stream(
      holoscan::SampleMetadata) override {
    ++close_calls;
    if (close_recipient_count) {
      closed = true;
      return {
          .phase = holoscan::channel_internal::InlinePublicationPhase::kAccepted,
          .recipient_count = *close_recipient_count,
      };
    }
    closed = close_phase != holoscan::channel_internal::InlinePublicationPhase::kPreSubmitRejected;
    return {
        .phase = close_phase,
        .error = holoscan::Error{close_error},
    };
  }

  [[nodiscard]] holoscan::expected<std::uint64_t, holoscan::Error> next_operation_sequence()
      const noexcept override {
    ++next_sequence_calls;
    if (closed) {
      return holoscan::make_unexpected(holoscan::Error{closed_sequence_error});
    }
    return 1U;
  }

  void release_tensor(
      holoscan::channel_internal::TensorSchemaPayloadReservation) noexcept override {}
  [[nodiscard]] holoscan::expected<void, holoscan::Error> update_connections() noexcept override {
    return {};
  }
  [[nodiscard]] bool has_subscribers() const noexcept override { return false; }
  [[nodiscard]] holoscan::expected<holoscan::MemoryBuffer::Options, holoscan::Error>
  tensor_memory_options() const override {
    return holoscan::make_unexpected(holoscan::Error{holoscan::ErrorCode::kNotSupported});
  }

  std::uint32_t reserve_calls{};
  std::uint32_t close_calls{};
  mutable std::uint32_t next_sequence_calls{};
  std::optional<std::uint32_t> close_recipient_count;
  holoscan::ErrorCode close_error{holoscan::ErrorCode::kProtocolError};
  holoscan::ErrorCode closed_sequence_error{holoscan::ErrorCode::kClosed};
  holoscan::channel_internal::InlinePublicationPhase close_phase{
      holoscan::channel_internal::InlinePublicationPhase::kPostSubmitUncertain};
  bool closed{};
};

#ifndef HOLOSCAN_CHANNEL_SCHEMA_INTERPROCESS_CHILD_EXE
#define HOLOSCAN_CHANNEL_SCHEMA_INTERPROCESS_CHILD_EXE ""
#endif

// Returns a structurally valid BufferHandlePayloadReference built from the fixed 8-byte
// sentinel "TESTBYTE". Simulates a cross-process handle shape without a live HoloMQ
// export; used in descriptor field round-trip tests that do not import a real buffer.
[[nodiscard]] holoscan::BufferHandlePayloadReference make_structural_opaque_reference() {
  constexpr std::array<std::byte, 8U> kOpaqueCarrier{std::byte{'T'},
                                                     std::byte{'E'},
                                                     std::byte{'S'},
                                                     std::byte{'T'},
                                                     std::byte{'B'},
                                                     std::byte{'Y'},
                                                     std::byte{'T'},
                                                     std::byte{'E'}};
  return holoscan::channel_internal::OpaquePayloadReferenceAccess::from_bytes(kOpaqueCarrier);
}
template <typename T>
concept HasTransportDescriptor = requires(T value) { value.descriptor; };

static_assert(holoscan::detail::HasDescriptorTensorSchemaNativeTraits<holoscan::schema::ImageT>);
static_assert(!holoscan::detail::HasDescriptorTensorSchemaNativeTraits<
              holoscan::UnsupportedDescriptorTensorSchemaNative>);
static_assert(holoscan::ChannelInlinePayload<DescriptorBackedImagePayload>);
static_assert(DescriptorBackedImagePayload::metadata_capacity == 512U);
static_assert(!HasTransportDescriptor<ResolvedImageMetadata>);
static_assert(std::is_standard_layout_v<ResolvedImageMetadata>);
static_assert(std::is_trivially_copyable_v<ResolvedImageMetadata>);
static_assert(offsetof(ResolvedImageMetadata, endpoint_generation) == 24U);
static_assert(sizeof(ResolvedImageMetadata) == 544U);

template <typename Publisher, typename Payload>
concept SupportsPreparedPayloadEmit =
    requires(Publisher& publisher, const Payload& payload) { publisher.emit_payload(payload); };

template <typename Subscriber>
concept SupportsSingularTensorSchemaReceive =
    requires(Subscriber& subscriber) { subscriber.receive(); };

static_assert(SupportsPreparedPayloadEmit<
              holoscan::ChannelTensorSchemaPublisher<DescriptorBackedImagePayload>,
              DescriptorBackedImagePayload>);
static_assert(
    !SupportsPreparedPayloadEmit<holoscan::ChannelTensorSchemaPublisher<MultiTensorStagingPayload>,
                                 MultiTensorStagingPayload>);
static_assert(SupportsSingularTensorSchemaReceive<
              holoscan::ChannelTensorSchemaSubscriber<DescriptorBackedImagePayload>>);
static_assert(!SupportsSingularTensorSchemaReceive<
              holoscan::ChannelTensorSchemaSubscriber<MultiTensorStagingPayload>>);

constexpr std::size_t kHoloMQSchemaTensorBufferBytes = 64U;
constexpr std::uint32_t kHoloMQSchemaTensorBufferCount = 1U;
constexpr std::uint32_t kHoloMQSchemaTensorPatternSeed = 0x4d510000U;

struct MultiTensorStagingEnvelope {
  holoscan::SampleMetadata metadata{};
  MultiTensorStagingPayload payload{};
};

template <typename Envelope>
class TwoSampleTensorSchemaPayloadSubscriber final
    : public holoscan::channel_internal::TensorSchemaPayloadSubscriber {
 public:
  TwoSampleTensorSchemaPayloadSubscriber(std::array<Envelope, 2U> envelopes,
                                         holoscan::Tensor second_tensor,
                                         const bool reject_first_field = false) noexcept
      : envelopes_(std::move(envelopes)),
        second_tensor_(std::move(second_tensor)),
        reject_first_field_(reject_first_field) {}

  [[nodiscard]] holoscan::expected<bool, holoscan::Error> has_samples() const override {
    return next_envelope_ < envelopes_.size();
  }

  [[nodiscard]] bool has_publishers() const noexcept override { return true; }

  // This double serves envelopes from memory and owns no transport, so it has no kernel event
  // lane and no runtime to build a wait context from. Reporting that honestly makes a wait on it
  // fail closed with kNotSupported rather than block on a lane that does not exist.
  [[nodiscard]] bool event_wake_enabled() const noexcept override { return false; }

  [[nodiscard]] void* wait_context_runtime() noexcept override { return nullptr; }

  [[nodiscard]] holoscan::expected<holoscan::channel_internal::TensorSchemaPayloadReceiveGuard,
                                   holoscan::Error>
  receive_payload(std::span<std::byte> payload) override {
    if (loan_active_ || next_envelope_ >= envelopes_.size()) {
      return holoscan::make_unexpected(holoscan::Error{holoscan::ErrorCode::kNotReady});
    }
    const auto source =
        std::as_bytes(std::span<const Envelope, 1U>(&envelopes_[next_envelope_], 1U));
    if (payload.size() < source.size()) {
      return holoscan::make_unexpected(holoscan::Error{holoscan::ErrorCode::kInvalidArgument});
    }
    for (std::size_t index = 0U; index < source.size(); ++index) {
      payload[index] = source[index];
    }
    ++next_envelope_;
    loan_active_ = true;
    return holoscan::channel_internal::TensorSchemaPayloadReceiveGuard{*this};
  }

  [[nodiscard]] holoscan::expected<holoscan::Tensor, holoscan::Error> acquire_tensor(
      const holoscan::PayloadDescriptor&) override {
    ++acquire_calls_;
    if (next_envelope_ == 1U) {
      return holoscan::make_unexpected(holoscan::Error{holoscan::ErrorCode::kNotFound});
    }
    return std::move(second_tensor_);
  }

  [[nodiscard]] holoscan::expected<void, holoscan::Error> validate_field_descriptor(
      std::uint32_t, const holoscan::TensorViewMetadata&,
      const holoscan::PayloadDescriptor&) const noexcept override {
    ++validation_calls_;
    if (reject_first_field_ && validation_calls_ == 1U) {
      return holoscan::make_unexpected(
          holoscan::Error{holoscan::ErrorCode::kInvalidArgument,
                          "Tensor schema field violates the endpoint contract"});
    }
    return {};
  }

  [[nodiscard]] holoscan::expected<holoscan::Tensor, holoscan::Error> import_buffer_handle_tensor(
      const holoscan::PayloadDescriptor&, const holoscan::TensorViewMetadata&,
      std::uint32_t) override {
    return holoscan::make_unexpected(holoscan::Error{holoscan::ErrorCode::kNotSupported});
  }

  void release_recipient_claim(const holoscan::PayloadDescriptor&) noexcept override {
    ++released_claims_;
  }

  void release_payload_loan() noexcept override { loan_active_ = false; }

  [[nodiscard]] holoscan::expected<std::uint64_t, holoscan::Error> attach_wait_set(
      void* wait_set) override {
    if (wait_set == nullptr) {
      return holoscan::make_unexpected(holoscan::Error{holoscan::ErrorCode::kInvalidArgument});
    }
    return 1U;
  }

  [[nodiscard]] std::uint32_t released_claims() const noexcept { return released_claims_; }
  [[nodiscard]] std::uint32_t validation_calls() const noexcept { return validation_calls_; }
  [[nodiscard]] std::uint32_t acquire_calls() const noexcept { return acquire_calls_; }

 private:
  std::array<Envelope, 2U> envelopes_{};
  holoscan::Tensor second_tensor_{};
  std::size_t next_envelope_{};
  std::uint32_t released_claims_{};
  mutable std::uint32_t validation_calls_{};
  std::uint32_t acquire_calls_{};
  bool loan_active_{};
  bool reject_first_field_{};
};

template <typename Envelope>
class DataThenClosedTensorSchemaPayloadSubscriber final
    : public holoscan::channel_internal::TensorSchemaPayloadSubscriber {
 public:
  DataThenClosedTensorSchemaPayloadSubscriber(Envelope envelope, holoscan::Tensor tensor) noexcept
      : envelope_(std::move(envelope)), tensor_(std::move(tensor)) {}

  [[nodiscard]] holoscan::expected<bool, holoscan::Error> has_samples() const override {
    return true;
  }

  [[nodiscard]] bool has_publishers() const noexcept override { return true; }

  // This double serves one envelope from memory and owns no transport, so it has no kernel event
  // lane and no runtime to build a wait context from. Report that honestly rather than pretending
  // to support an event-driven wait.
  [[nodiscard]] bool event_wake_enabled() const noexcept override { return false; }

  [[nodiscard]] void* wait_context_runtime() noexcept override { return nullptr; }

  [[nodiscard]] holoscan::expected<holoscan::channel_internal::TensorSchemaPayloadReceiveGuard,
                                   holoscan::Error>
  receive_payload(std::span<std::byte> payload) override {
    if (data_delivered_) {
      return holoscan::make_unexpected(holoscan::Error{holoscan::ErrorCode::kClosed});
    }
    const auto source = std::as_bytes(std::span<const Envelope, 1U>(&envelope_, 1U));
    if (payload.size() < source.size()) {
      return holoscan::make_unexpected(holoscan::Error{holoscan::ErrorCode::kInvalidArgument});
    }
    std::copy(source.begin(), source.end(), payload.begin());
    data_delivered_ = true;
    return holoscan::channel_internal::TensorSchemaPayloadReceiveGuard{*this};
  }

  [[nodiscard]] holoscan::expected<holoscan::Tensor, holoscan::Error> acquire_tensor(
      const holoscan::PayloadDescriptor&) override {
    return std::move(tensor_);
  }

  [[nodiscard]] holoscan::expected<holoscan::Tensor, holoscan::Error> import_buffer_handle_tensor(
      const holoscan::PayloadDescriptor&, const holoscan::TensorViewMetadata&,
      std::uint32_t) override {
    return holoscan::make_unexpected(holoscan::Error{holoscan::ErrorCode::kNotSupported});
  }

  void release_recipient_claim(const holoscan::PayloadDescriptor&) noexcept override {}
  void release_payload_loan() noexcept override {}

  [[nodiscard]] holoscan::expected<std::uint64_t, holoscan::Error> attach_wait_set(
      void* wait_set) override {
    if (wait_set == nullptr) {
      return holoscan::make_unexpected(holoscan::Error{holoscan::ErrorCode::kInvalidArgument});
    }
    return 1U;
  }

 private:
  Envelope envelope_{};
  holoscan::Tensor tensor_{};
  bool data_delivered_{};
};

[[nodiscard]] std::unique_ptr<holoscan::channel_test::HoloMQPoolFixture> make_schema_pool_fixture(
    const HoloMQTestMemoryKind memory_kind) {
  return holoscan::channel_test::make_holomq_pool_fixture(
      {.buffer_bytes = kHoloMQSchemaTensorBufferBytes,
       .buffer_count = kHoloMQSchemaTensorBufferCount,
       .socket_prefix = "hsdk_channel_schema_holomq",
       .memory_kind = memory_kind,
       .fd_export = memory_kind == HoloMQTestMemoryKind::kCudaDevice});
}

[[nodiscard]] std::unique_ptr<holoscan::channel_test::HoloMQPoolFixture>
make_holomq_pinned_host_pool_fixture() {
  return make_schema_pool_fixture(HoloMQTestMemoryKind::kPinnedHost);
}

[[nodiscard]] std::unique_ptr<holoscan::channel_test::HoloMQPoolFixture>
make_holomq_device_pool_fixture() {
  return make_schema_pool_fixture(HoloMQTestMemoryKind::kCudaDevice);
}

[[nodiscard]] holomq::expected<holomq::BufferPool, holomq::Error> make_holomq_pinned_host_pool(
    holomq::Context& context) {
  return holoscan::channel_test::make_holomq_pinned_host_pool(
      context, kHoloMQSchemaTensorBufferBytes, kHoloMQSchemaTensorBufferCount);
}

// TensorMemoryReference that increments an atomic counter when destroyed. Lets tests
// assert that Tensor storage is released exactly once at the right point in the pipeline.
// Representative test: DescriptorBackedTensorSchemaFanoutKeepsTensorAlive
class CountingTensorStorage : public holoscan::TensorMemoryReference {
 public:
  CountingTensorStorage(std::shared_ptr<std::atomic<int>> destroyed_counter,
                        const std::uint8_t fill)
      : destroyed_counter_(std::move(destroyed_counter)) {
    data.fill(fill);
  }

  ~CountingTensorStorage() override { destroyed_counter_->fetch_add(1, std::memory_order_relaxed); }

  std::array<std::uint8_t, 6> data{};

 private:
  std::shared_ptr<std::atomic<int>> destroyed_counter_;
};

// Readiness-aware device storage whose generic synchronization method is deliberately unusable.
// It proves staging uses its cold slot event instead of allocating through the generic helper.
class PreallocatedOrderingTensorStorage final : public holoscan::TensorMemoryReference {
 public:
  PreallocatedOrderingTensorStorage(holoscan::Tensor backing, cudaStream_t producer_stream,
                                    std::shared_ptr<std::atomic<int>> generic_sync_calls) noexcept
      : backing_(std::move(backing)),
        producer_stream_(producer_stream),
        generic_sync_calls_(std::move(generic_sync_calls)) {}

  bool set_deallocation_stream(cudaStream_t stream) override {
    return backing_.set_deallocation_stream(stream);
  }

  [[nodiscard]] bool has_readiness_stream_contract() const noexcept override { return true; }

  [[nodiscard]] cudaStream_t readiness_stream() const noexcept override { return producer_stream_; }

  [[nodiscard]] holoscan::expected<void, holoscan::Error> synchronize_for_consumer(
      cudaStream_t) override {
    generic_sync_calls_->fetch_add(1, std::memory_order_relaxed);
    return holoscan::make_unexpected(holoscan::Error{holoscan::ErrorCode::kFailure});
  }

 private:
  holoscan::Tensor backing_;
  cudaStream_t producer_stream_{};
  std::shared_ptr<std::atomic<int>> generic_sync_calls_;
};

[[nodiscard]] holoscan::Tensor make_preallocated_ordering_tensor(
    holoscan::Tensor backing, cudaStream_t producer_stream,
    const std::shared_ptr<std::atomic<int>>& generic_sync_calls) {
  auto context = std::make_shared<holoscan::DLManagedTensorContext>();
  context->dl_shape.assign(backing.shape_span().begin(), backing.shape_span().end());
  context->tensor.dl_tensor.data = const_cast<void*>(backing.data());
  context->tensor.dl_tensor.device = backing.device();
  context->tensor.dl_tensor.ndim = backing.ndim();
  context->tensor.dl_tensor.dtype = backing.dtype();
  context->tensor.dl_tensor.shape = context->dl_shape.data();
  context->tensor.dl_tensor.strides = nullptr;
  context->tensor.dl_tensor.byte_offset = 0U;
  context->memory_reference = std::make_shared<PreallocatedOrderingTensorStorage>(
      std::move(backing), producer_stream, generic_sync_calls);
  return holoscan::Tensor(std::move(context));
}

// Builds a 2×3 uint8 CPU Tensor whose CountingTensorStorage increments destroyed_counter
// on destruction. Returns the raw data pointer via data_out so tests can verify that
// the correct sidecar record was materialized and the pointer matches the original Tensor.
[[nodiscard]] holoscan::Tensor make_counting_tensor(
    const std::shared_ptr<std::atomic<int>>& destroyed_counter, void** data_out,
    const std::uint8_t fill) {
  auto storage = std::make_shared<CountingTensorStorage>(destroyed_counter, fill);
  *data_out = storage->data.data();

  auto context = std::make_shared<holoscan::DLManagedTensorContext>();
  context->memory_reference = std::move(storage);
  context->dl_shape = {2, 3};
  context->dl_strides = {3, 1};
  context->tensor.dl_tensor.data = *data_out;
  context->tensor.dl_tensor.device = DLDevice{.device_type = kDLCPU, .device_id = 0};
  context->tensor.dl_tensor.ndim = 2;
  context->tensor.dl_tensor.dtype = DLDataType{.code = kDLUInt, .bits = 8, .lanes = 1};
  context->tensor.dl_tensor.shape = context->dl_shape.data();
  context->tensor.dl_tensor.strides = context->dl_strides.data();
  context->tensor.dl_tensor.byte_offset = 0U;
  return holoscan::Tensor(std::move(context));
}

// Like wait_for_schema_payload_recipients but for descriptor-backed payloads using
// emit_payload(). Tracks emit/receive diagnostic counters and calls ADD_FAILURE with
// the full diagnostics on timeout rather than returning false silently.
template <typename Publisher, typename Payload, typename... Subscribers>
[[nodiscard]] bool wait_for_tensor_schema_payload_recipients(
    Publisher& publisher, const std::uint32_t expected_count, const Payload& payload,
    const std::chrono::milliseconds timeout, Subscribers&... subscribers) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  std::uint64_t attempts = 0U;
  std::uint64_t emit_successes = 0U;
  std::uint64_t emit_not_ready = 0U;
  std::uint64_t emit_errors = 0U;
  std::uint64_t receive_successes = 0U;
  std::uint64_t receive_not_ready = 0U;
  std::uint64_t receive_errors = 0U;
  std::string last_emit_error;
  std::string last_receive_error;
  while (std::chrono::steady_clock::now() < deadline) {
    ++attempts;
    static_cast<void>(publisher.update_connections());
    auto emitted = publisher.emit_payload(payload);
    if (emitted) {
      ++emit_successes;
    } else if (emitted.error().code == holoscan::ErrorCode::kNotReady) {
      ++emit_not_ready;
      last_emit_error = holoscan::runtime_error_message(emitted.error());
    } else {
      ++emit_errors;
      last_emit_error = holoscan::runtime_error_message(emitted.error());
    }
    auto receive_one = [&](auto& subscriber) {
      auto received = subscriber.receive();
      if (received) {
        ++receive_successes;
      } else if (received.error().code == holoscan::ErrorCode::kNotReady) {
        ++receive_not_ready;
      } else {
        ++receive_errors;
        last_receive_error = holoscan::runtime_error_message(received.error());
      }
    };
    (receive_one(subscribers), ...);
    if (emitted && emitted.value() >= expected_count) {
      return true;
    }
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
  ADD_FAILURE() << "timed out waiting for descriptor-backed schema payload delivery"
                << " attempts=" << attempts << " emit_successes=" << emit_successes
                << " emit_not_ready=" << emit_not_ready << " emit_errors=" << emit_errors
                << " receive_successes=" << receive_successes
                << " receive_not_ready=" << receive_not_ready
                << " receive_errors=" << receive_errors
                << " has_subscribers=" << publisher.has_subscribers()
                << " last_emit_error=" << last_emit_error
                << " last_receive_error=" << last_receive_error;
  return false;
}

[[nodiscard]] std::vector<std::byte> copy_flatbuffer_builder_bytes(
    const flatbuffers::FlatBufferBuilder& builder) {
  const auto* data = reinterpret_cast<const std::byte*>(builder.GetBufferPointer());
  return {data, data + builder.GetSize()};
}

[[nodiscard]] std::vector<std::byte> finish_image_metadata(
    flatbuffers::FlatBufferBuilder& builder,
    const flatbuffers::Offset<holoscan::schema::Tensor> tensor) {
  const auto image = holoscan::schema::CreateImage(builder,
                                                   /*header=*/0,
                                                   /*height=*/2,
                                                   /*width=*/3,
                                                   holoscan::schema::ImageEncoding_MONO8,
                                                   tensor);
  holoscan::schema::FinishImageBuffer(builder, image);
  return copy_flatbuffer_builder_bytes(builder);
}

[[nodiscard]] std::vector<std::byte> make_image_metadata_without_tensor() {
  flatbuffers::FlatBufferBuilder builder;
  return finish_image_metadata(builder, /*tensor=*/0);
}

[[nodiscard]] std::vector<std::byte> make_image_metadata_with_tensor_fields(
    const std::vector<int64_t>& shape, const std::uint32_t ndim,
    const holoscan::schema::DLDataType* dtype, const holoscan::schema::DLDevice* device,
    const std::optional<std::size_t> data_size = std::nullopt) {
  flatbuffers::FlatBufferBuilder builder;
  const auto shape_offset = builder.CreateVector(shape);
  flatbuffers::Offset<flatbuffers::Vector<std::uint8_t>> data_offset{};
  if (data_size.has_value()) {
    const std::vector<std::uint8_t> data(data_size.value(), 0U);
    data_offset = builder.CreateVector(data);
  }
  const auto tensor = holoscan::schema::CreateTensor(builder,
                                                     data_offset,
                                                     shape_offset,
                                                     dtype,
                                                     device,
                                                     ndim,
                                                     /*strides=*/0);
  return finish_image_metadata(builder, tensor);
}

[[nodiscard]] std::vector<std::byte> make_image_metadata_with_tensor_layout_fields(
    const std::vector<int64_t>& shape, const std::vector<int64_t>& strides,
    const std::uint32_t ndim, const holoscan::schema::DLDataType* dtype,
    const holoscan::schema::DLDevice* device) {
  flatbuffers::FlatBufferBuilder builder;
  const auto shape_offset = builder.CreateVector(shape);
  const auto strides_offset = builder.CreateVector(strides);
  const auto tensor = holoscan::schema::CreateTensor(builder,
                                                     /*data=*/0,
                                                     shape_offset,
                                                     dtype,
                                                     device,
                                                     ndim,
                                                     strides_offset);
  return finish_image_metadata(builder, tensor);
}

void expect_generic_tensor_metadata_only(const holoscan::Tensor& tensor) {
  flatbuffers::FlatBufferBuilder builder;
  auto tensor_metadata = holoscan::schema::create_tensor_metadata(builder, tensor);
  ASSERT_TRUE(tensor_metadata) << holoscan::runtime_error_message(tensor_metadata.error());
  holoscan::schema::FinishTensorBuffer(builder, *tensor_metadata);

  flatbuffers::Verifier verifier(builder.GetBufferPointer(), builder.GetSize());
  ASSERT_TRUE(holoscan::schema::VerifyTensorBuffer(verifier));
  const auto* encoded = holoscan::schema::GetTensor(builder.GetBufferPointer());
  ASSERT_NE(encoded, nullptr);
  EXPECT_EQ(encoded->data(), nullptr);
  ASSERT_NE(encoded->shape(), nullptr);
  EXPECT_EQ(encoded->shape()->size(), 2U);
  EXPECT_EQ(encoded->shape()->Get(0), 3);
  EXPECT_EQ(encoded->shape()->Get(1), 2);
  ASSERT_NE(encoded->strides(), nullptr);
  EXPECT_EQ(encoded->strides()->size(), 2U);
  EXPECT_EQ(encoded->strides()->Get(0), 4);
  EXPECT_EQ(encoded->strides()->Get(1), 1);
}

[[nodiscard]] holoscan::Tensor make_scalar_family_cpu_tensor(const DLDataType dtype) {
  static std::array<std::max_align_t, 2U> data{};
  auto context = std::make_shared<holoscan::DLManagedTensorContext>();
  context->dl_shape = {1};
  context->tensor.dl_tensor.data = data.data();
  context->tensor.dl_tensor.device = DLDevice{.device_type = kDLCPU, .device_id = 0};
  context->tensor.dl_tensor.ndim = 1;
  context->tensor.dl_tensor.dtype = dtype;
  context->tensor.dl_tensor.shape = context->dl_shape.data();
  context->tensor.dl_tensor.strides = nullptr;
  context->tensor.dl_tensor.byte_offset = 0;
  return holoscan::Tensor(std::move(context));
}

void expect_generic_tensor_dtype_round_trip(const DLDataType dtype) {
  const holoscan::Tensor tensor = make_scalar_family_cpu_tensor(dtype);
  flatbuffers::FlatBufferBuilder builder;
  auto tensor_metadata = holoscan::schema::create_tensor_metadata(builder, tensor);
  ASSERT_TRUE(tensor_metadata) << holoscan::runtime_error_message(tensor_metadata.error());
  holoscan::schema::FinishTensorBuffer(builder, *tensor_metadata);

  flatbuffers::Verifier verifier(builder.GetBufferPointer(), builder.GetSize());
  ASSERT_TRUE(holoscan::schema::VerifyTensorBuffer(verifier));
  const auto* encoded = holoscan::schema::GetTensor(builder.GetBufferPointer());
  ASSERT_NE(encoded, nullptr);
  ASSERT_NE(encoded->dtype(), nullptr);
  EXPECT_EQ(static_cast<std::uint8_t>(encoded->dtype()->code()), dtype.code);
  EXPECT_EQ(encoded->dtype()->bits(), dtype.bits);
  EXPECT_EQ(encoded->dtype()->lanes(), dtype.lanes);

  auto decoded = holoscan::schema::tensor_view_metadata(*encoded);
  ASSERT_TRUE(decoded) << holoscan::runtime_error_message(decoded.error());
  EXPECT_EQ(decoded->dtype.code, dtype.code);
  EXPECT_EQ(decoded->dtype.bits, dtype.bits);
  EXPECT_EQ(decoded->dtype.lanes, dtype.lanes);
}

// Returns a 3×2 float32 CPU Tensor with explicit strides {4, 1} to verify that
// non-trivial stride encoding survives the Image metadata FlatBuffer round-trip.
[[nodiscard]] holoscan::Tensor make_strided_cpu_tensor_3x2() {
  static std::vector<float> data{1.0F, 2.0F, 0.0F, 0.0F, 3.0F, 4.0F, 0.0F, 0.0F, 5.0F, 6.0F};
  auto context = std::make_shared<holoscan::DLManagedTensorContext>();
  context->dl_shape = {3, 2};
  context->dl_strides = {4, 1};
  context->tensor.dl_tensor.data = data.data();
  context->tensor.dl_tensor.device = DLDevice{.device_type = kDLCPU, .device_id = 0};
  context->tensor.dl_tensor.ndim = 2;
  context->tensor.dl_tensor.dtype = DLDataType{.code = kDLFloat, .bits = 32, .lanes = 1};
  context->tensor.dl_tensor.shape = context->dl_shape.data();
  context->tensor.dl_tensor.strides = context->dl_strides.data();
  context->tensor.dl_tensor.byte_offset = 0;
  return holoscan::Tensor(std::move(context));
}

[[nodiscard]] holoscan::Tensor make_cpu_tensor_with_layout(std::vector<std::int64_t> shape,
                                                           std::vector<std::int64_t> strides) {
  static std::array<std::max_align_t, 2U> data{};
  auto context = std::make_shared<holoscan::DLManagedTensorContext>();
  context->dl_shape = std::move(shape);
  context->dl_strides = std::move(strides);
  context->tensor.dl_tensor.data = data.data();
  context->tensor.dl_tensor.device = DLDevice{.device_type = kDLCPU, .device_id = 0};
  context->tensor.dl_tensor.ndim = static_cast<std::int32_t>(context->dl_shape.size());
  context->tensor.dl_tensor.dtype = DLDataType{.code = kDLUInt, .bits = 8U, .lanes = 1U};
  context->tensor.dl_tensor.shape = context->dl_shape.data();
  context->tensor.dl_tensor.strides = context->dl_strides.data();
  context->tensor.dl_tensor.byte_offset = 0U;
  return holoscan::Tensor(std::move(context));
}

// Builds a ChannelSampleDescriptor with kLocalBufferDescriptor kind, sentinel sidecar
// token/generation values, and the schema::Tensor identity. Used in structural descriptor
// round-trip tests that do not resolve a live sidecar record from the store.
[[nodiscard]] holoscan::ChannelSampleDescriptor make_tensor_data_descriptor(
    const holoscan::Tensor& tensor, const std::uint64_t sequence = 1U) {
  return holoscan::ChannelSampleDescriptor{
      .magic = holoscan::kChannelSampleDescriptorMagic,
      .abi_version = holoscan::kChannelSampleDescriptorAbiVersion,
      .payload_kind = holoscan::ChannelPayloadKind::kLocalBufferDescriptor,
      .flags = 0U,
      .expected_recipient_count = 1U,
      .process_id = static_cast<std::uint64_t>(holoscan::test::subprocess::process_id()),
      .sidecar_token = 0x7000U + sequence,
      .generation = 0x9000U + sequence,
      .schema_id = holoscan::schema_identity<holoscan::schema::Tensor>().family_id,
      .sequence = sequence,
      .byte_size = static_cast<std::uint64_t>(tensor.nbytes()),
  };
}

// Serializes a complete schema::Image FlatBuffer (header, dimensions, encoding, Tensor
// metadata) from a live Tensor without embedding pixel bytes. Used as the metadata_view
// argument to tensor_schema_publisher::emit() in materialization tests.
[[nodiscard]] std::vector<std::byte> make_image_metadata_bytes(const holoscan::Tensor& tensor,
                                                               std::string_view frame_id,
                                                               const std::int64_t time_ns) {
  // Callers back this with an 8-bit counting Tensor, a float32 strided one, or a 32-bit imported
  // buffer, and a known encoding may not contradict the element type carrying it. Naming the MONO
  // entry that matches keeps each caller's descriptor coherent without making them all agree on one
  // element type.
  const DLDataType dtype = tensor.dtype();
  const holoscan::schema::ImageEncoding encoding = [dtype]() {
    if (dtype.code == kDLFloat) {
      return holoscan::schema::ImageEncoding_MONO32F;
    }
    switch (dtype.bits) {
      case 32:
        return holoscan::schema::ImageEncoding_MONO32;
      case 16:
        return holoscan::schema::ImageEncoding_MONO16;
      default:
        return holoscan::schema::ImageEncoding_MONO8;
    }
  }();
  const holoscan::schema::ImageMetadataOptions metadata_options{.height = 2,
                                                                .width = 3,
                                                                .encoding = encoding,
                                                                .capture_timestamp_ns = time_ns,
                                                                .frame_id = std::string(frame_id)};
  auto metadata = holoscan::schema::build_image_metadata(tensor, metadata_options);
  if (!metadata) {
    return {};
  }
  return metadata.value();
}

// Like wait_for_schema_payload_recipients but emits a fresh CountingTensor each attempt;
// primes the sidecar store and warms up subscriber discovery before the single asserting
// emit in tensor-schema materialization tests.
template <typename Publisher, typename... Subscribers>
[[nodiscard]] bool wait_for_tensor_schema_recipients(Publisher& publisher,
                                                     std::span<const std::byte> metadata,
                                                     const std::uint32_t expected_count,
                                                     const std::chrono::milliseconds timeout,
                                                     Subscribers&... subscribers) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  std::string last_emit_error;
  std::string last_receive_error;
  while (std::chrono::steady_clock::now() < deadline) {
    auto destroyed = std::make_shared<std::atomic<int>>(0);
    void* data = nullptr;
    auto emitted = publisher.emit(metadata, make_counting_tensor(destroyed, &data, 0U));
    if (!emitted) {
      last_emit_error = holoscan::runtime_error_message(emitted.error());
    }
    const auto receive_one = [&](auto& subscriber) {
      auto received = subscriber.receive();
      if (!received) {
        last_receive_error = holoscan::runtime_error_message(received.error());
      }
    };
    (receive_one(subscribers), ...);
    if (emitted && emitted.value() >= expected_count) {
      return true;
    }
    static_cast<void>(publisher.update_connections());
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
  ADD_FAILURE() << "Tensor schema recipient handshake timed out; last emit error="
                << last_emit_error << "; last receive error=" << last_receive_error;
  return false;
}

// Allocates a device Tensor sized to the publisher's current tensor_memory_options; used
// for device fanout and DLPack export retention tests that need a real GPU allocation.
template <typename Publisher>
[[nodiscard]] holoscan::expected<holoscan::Tensor, holoscan::Error> make_device_tensor_for_schema(
    const Publisher& publisher, const std::shared_ptr<holoscan::Allocator>& allocator) {
  auto memory_options = publisher.tensor_memory_options();
  if (!memory_options) {
    return holoscan::make_unexpected(std::move(memory_options).error());
  }
  const std::array<int64_t, 2> shape{2, 3};
  return holoscan::make_tensor(shape,
                               DLDataType{.code = kDLFloat, .bits = 32, .lanes = 1},
                               std::nullopt,
                               holoscan::MemoryStorageType::kDevice,
                               allocator,
                               memory_options.value());
}

}  // namespace

TEST(ChannelSchemaPayloadTest, PayloadDescriptorWireEncodingZerosNonSemanticBytes) {
  const holoscan::PayloadDescriptor descriptor{
      .payload_kind = holoscan::ChannelPayloadKind::kLocalBufferDescriptor,
      .flags = 0x12345678U,
      .schema_id = holoscan::schema_identity<holoscan::schema::Tensor>().family_id,
      .sequence = 17U,
      .byte_size = 4096U,
      .local =
          holoscan::LocalPayloadReference{
              .process_id = 91U,
              .token = 92U,
              .generation = 93U,
              .expected_recipient_count = 2U,
          },
  };
  // Key setup: encode the same local descriptor over two distinct nonzero destination patterns.
  std::array<std::byte, sizeof(holoscan::PayloadDescriptor)> first{};
  std::array<std::byte, sizeof(holoscan::PayloadDescriptor)> second{};
  first.fill(std::byte{0xA5});
  second.fill(std::byte{0x5A});
  ASSERT_TRUE(holoscan::channel_internal::encode_payload_descriptor_wire(descriptor, first));
  ASSERT_TRUE(holoscan::channel_internal::encode_payload_descriptor_wire(descriptor, second));

  // Key assertion: initial storage and inactive-union bytes cannot affect the canonical frame.
  EXPECT_EQ(first, second);
  auto decoded = holoscan::channel_internal::decode_payload_descriptor_wire(first);
  ASSERT_TRUE(decoded) << holoscan::runtime_error_message(decoded.error());
  EXPECT_EQ(decoded->payload_kind, descriptor.payload_kind);
  EXPECT_EQ(decoded->flags, descriptor.flags);
  EXPECT_EQ(decoded->schema_id, descriptor.schema_id);
  EXPECT_EQ(decoded->sequence, descriptor.sequence);
  EXPECT_EQ(decoded->byte_size, descriptor.byte_size);
  EXPECT_EQ(decoded->local.process_id, descriptor.local.process_id);
  EXPECT_EQ(decoded->local.token, descriptor.local.token);
  EXPECT_EQ(decoded->local.generation, descriptor.local.generation);
  EXPECT_EQ(decoded->local.expected_recipient_count, descriptor.local.expected_recipient_count);

  std::array<bool, sizeof(holoscan::PayloadDescriptor)> semantic{};
  const auto mark = [&semantic](const std::size_t offset, const std::size_t size) {
    for (std::size_t index = offset; index < offset + size; ++index) {
      semantic[index] = true;
    }
  };
  mark(offsetof(holoscan::PayloadDescriptor, payload_kind),
       sizeof(std::underlying_type_t<holoscan::ChannelPayloadKind>));
  mark(offsetof(holoscan::PayloadDescriptor, flags), sizeof(descriptor.flags));
  mark(offsetof(holoscan::PayloadDescriptor, schema_id), sizeof(descriptor.schema_id));
  mark(offsetof(holoscan::PayloadDescriptor, sequence), sizeof(descriptor.sequence));
  mark(offsetof(holoscan::PayloadDescriptor, byte_size), sizeof(descriptor.byte_size));
  constexpr std::size_t kLocalOffset = offsetof(holoscan::PayloadDescriptor, local);
  mark(kLocalOffset + offsetof(holoscan::LocalPayloadReference, process_id),
       sizeof(descriptor.local.process_id));
  mark(kLocalOffset + offsetof(holoscan::LocalPayloadReference, token),
       sizeof(descriptor.local.token));
  mark(kLocalOffset + offsetof(holoscan::LocalPayloadReference, generation),
       sizeof(descriptor.local.generation));
  mark(kLocalOffset + offsetof(holoscan::LocalPayloadReference, expected_recipient_count),
       sizeof(descriptor.local.expected_recipient_count));
  for (std::size_t index = 0U; index < first.size(); ++index) {
    if (!semantic[index]) {
      EXPECT_EQ(first[index], std::byte{}) << "non-canonical byte at offset " << index;
    }
  }
}

// REQ: EXTERNAL-012
TEST(ChannelSchemaPayloadTest, FieldDescriptorBoundsTheAddressedSpanSeparatelyFromLogicalBytes) {
  // Key setup: a 2x2 uint8 field descriptor carries four logical bytes. Its row stride of three
  // addresses five bytes while each axis stays within its own bound. A conforming catalog
  // publisher rejects this layout first, so the subscriber's check is exercised directly.
  holoscan::channel_internal::TensorSchemaStagingOptions contract{
      .max_byte_span = 4U,
      .dtype = DLDataType{kDLUInt, 8U, 1U},
      .rank = 2U,
      .axes = {{.max_extent = 2U, .max_abs_stride_bytes = 3U},
               {.max_extent = 2U, .max_abs_stride_bytes = 1U}},
      .strides = holoscan::TensorStridePolicy::kBoundedStrided,
      .memory_kind = holoscan::MemoryKind::kHost,
  };
  holoscan::TensorViewMetadata padded{
      .rank = 2U,
      .dtype = DLDataType{kDLUInt, 8U, 1U},
      .device = DLDevice{kDLCPU, 0},
      .has_explicit_byte_strides = true,
      .byte_size = 4U,
      .shape = {2, 2},
      .byte_strides = {3, 1},
  };
  const holoscan::PayloadDescriptor descriptor{.byte_size = 4U};
  auto rejected = holoscan::channel_internal::validate_tensor_schema_field_descriptor(
      padded, descriptor, contract);
  ASSERT_FALSE(rejected);
  EXPECT_EQ(rejected.error().code, holoscan::ErrorCode::kInvalidArgument);
  EXPECT_EQ(rejected.error().message,
            "Tensor schema descriptor addressed span exceeds its immutable field max_byte_span");

  // Key assertion: the addressed span decides. A five-byte limit admits the padded layout, and
  // the compact layout of the same four logical bytes fits the four-byte limit.
  contract.max_byte_span = 5U;
  EXPECT_TRUE(holoscan::channel_internal::validate_tensor_schema_field_descriptor(
      padded, descriptor, contract));
  contract.max_byte_span = 4U;
  holoscan::TensorViewMetadata compact = padded;
  compact.byte_strides = {2, 1};
  EXPECT_TRUE(holoscan::channel_internal::validate_tensor_schema_field_descriptor(
      compact, descriptor, contract));
}

// A manual Tensor schema publisher frames the payload aggregate as one inline typed sample. The
// declared frame size must equal the payload type so a standalone client subscribing with the plain
// typed facade admits it instead of rejecting it as a short same-bucket frame.
// REQ: CHAN-139
TEST(ChannelSchemaPayloadTest, ManualTensorSchemaPublicationDeclaresItsInlineFrameSize) {
  //   tensor_schema_publisher --[kBlocking]--> typed subscriber (no Tensor materialization)
  auto runtime = holoscan::ChannelRuntime::create();
  ASSERT_TRUE(runtime) << holoscan::runtime_error_message(runtime.error());

  const holoscan::Tensor tensor = make_strided_cpu_tensor_3x2();
  const auto metadata = make_image_metadata_bytes(tensor, "manual_frame_image", 424000);
  ASSERT_FALSE(metadata.empty());
  const holoscan::PayloadDescriptor payload_descriptor{
      .payload_kind = holoscan::ChannelPayloadKind::kBufferHandle,
      .schema_id = holoscan::schema_identity<holoscan::schema::Tensor>().family_id,
      .sequence = 101U,
      .byte_size = static_cast<std::uint64_t>(tensor.nbytes()),
      .buffer = make_structural_opaque_reference()};
  auto payload = DescriptorBackedImagePayload::copy_from(
      std::span<const std::byte>(metadata.data(), metadata.size()), payload_descriptor);
  ASSERT_TRUE(payload) << holoscan::runtime_error_message(payload.error());

  const auto options = make_options(holoscan::ChannelQueuePolicy::kBlocking);
  const std::string channel_name = make_unique_channel_name();
  auto publisher =
      runtime->create_tensor_schema_publisher<DescriptorBackedImagePayload>(channel_name, options);
  ASSERT_TRUE(publisher) << holoscan::runtime_error_message(publisher.error());
  auto subscriber = runtime->create_subscriber<DescriptorBackedImagePayload>(channel_name, options);
  ASSERT_TRUE(subscriber) << holoscan::runtime_error_message(subscriber.error());

  // A publication that reaches zero recipients is rejected pre-submit, so retrying leaves no stray
  // sample ahead of the single asserting publication below.
  std::string last_emit_error;
  const bool delivered = wait_until(
      [&publisher, &payload, &last_emit_error] {
        static_cast<void>(publisher->update_connections());
        auto published = publisher->emit_payload(payload.value());
        if (published) {
          return published.value() >= 1U;
        }
        if (published.error().code != holoscan::ErrorCode::kNotReady) {
          last_emit_error = holoscan::runtime_error_message(published.error());
        }
        return false;
      },
      std::chrono::seconds(3));
  ASSERT_TRUE(delivered) << "failed to publish descriptor-backed Image schema payload: "
                         << last_emit_error;

  // Key assertion: the typed facade admits the frame. It rejects any declared size other than the
  // payload type before bit-casting its endpoint scratch, so a publication that declared the
  // referenced Tensor byte size or declared nothing would fail here with kProtocolError.
  auto received = subscriber->receive();
  ASSERT_TRUE(received) << holoscan::runtime_error_message(received.error());
  ASSERT_NE(received->descriptor_at(0U), nullptr);
  EXPECT_EQ(received->descriptor_at(0U)->payload_kind, holoscan::ChannelPayloadKind::kBufferHandle);
  EXPECT_EQ(received->descriptor_at(0U)->byte_size, static_cast<std::uint64_t>(tensor.nbytes()));
}

// Verifies descriptor-backed Image metadata and its structurally valid opaque external-buffer
// reference can cross a real process boundary before Tensor materialization is involved.
// REQ: SCHEMA-004
TEST(ChannelSchemaPayloadTest, BlockingPublishesDescriptorBackedImageFlatBufferToChildProcess) {
  const char* const child_exe = HOLOSCAN_CHANNEL_SCHEMA_INTERPROCESS_CHILD_EXE;
  ASSERT_NE(child_exe[0], '\0') << "HOLOSCAN_CHANNEL_SCHEMA_INTERPROCESS_CHILD_EXE not configured";

  const auto options = make_options(holoscan::ChannelQueuePolicy::kBlocking);
  const std::string channel_name = make_unique_channel_name();

  const holoscan::Tensor tensor = make_strided_cpu_tensor_3x2();
  const auto metadata = make_image_metadata_bytes(tensor, "ipc_descriptor_image", 424000);
  ASSERT_FALSE(metadata.empty());
  const holoscan::PayloadDescriptor payload_descriptor{
      .payload_kind = holoscan::ChannelPayloadKind::kBufferHandle,
      .schema_id = holoscan::schema_identity<holoscan::schema::Tensor>().family_id,
      .sequence = 101U,
      .byte_size = static_cast<std::uint64_t>(tensor.nbytes()),
      .buffer = make_structural_opaque_reference()};
  auto payload = DescriptorBackedImagePayload::copy_from(
      std::span<const std::byte>(metadata.data(), metadata.size()), payload_descriptor);
  ASSERT_TRUE(payload) << holoscan::runtime_error_message(payload.error());
  const DescriptorBackedImagePayload payload_value = std::move(payload).value();

  auto child_cleanup = ChildProcessCleanup::spawn(child_exe,
                                                  {{"HOLOSCAN_CHANNEL_SCHEMA_NAME", channel_name},
                                                   {"HOLOSCAN_CHANNEL_SCHEMA_MODE", "descriptor"}},
                                                  "HOLOSCAN_CHANNEL_SCHEMA_RESULT_FD",
                                                  "HOLOSCAN_CHANNEL_SCHEMA_START_FD");
  ASSERT_TRUE(child_cleanup) << "child launch failed, OS error " << child_cleanup.error();
  const auto child = child_cleanup.child();

  auto runtime = holoscan::ChannelRuntime::create();
  ASSERT_TRUE(runtime) << holoscan::runtime_error_message(runtime.error());
  auto publisher =
      runtime->create_tensor_schema_publisher<DescriptorBackedImagePayload>(channel_name, options);
  ASSERT_TRUE(publisher) << holoscan::runtime_error_message(publisher.error());

  constexpr std::uint8_t kStartChild = 1U;
  ASSERT_TRUE(write_exact(child_cleanup.start_fd(), &kStartChild, sizeof(kStartChild)));
  child_cleanup.close_start();

  std::uint8_t ready_code = 0xffU;
  ASSERT_TRUE(read_exact(child_cleanup.result_fd(), &ready_code, sizeof(ready_code)));
  if (ready_code != 1U) {
    holoscan::channel_test::ProcessStatus status{};
    ASSERT_EQ(child_cleanup.wait(&status), child);
    ASSERT_TRUE(status.exited);
    FAIL() << "child failed before subscriber-ready handshake; exit=" << status.exit_code
           << " validation code " << static_cast<unsigned>(ready_code);
  }

  std::string last_emit_error;
  bool child_exited_early = false;
  holoscan::channel_test::ProcessStatus child_status{};
  std::uint8_t early_child_code = 0xffU;
  const bool delivered = wait_until(
      [&publisher,
       &payload_value,
       &last_emit_error,
       child,
       &child_exited_early,
       &child_status,
       &early_child_code,
       &child_cleanup] {
        static_cast<void>(publisher->update_connections());
        auto published = publisher->emit_payload(payload_value);
        if (published && published.value() >= 1U) {
          return true;
        }
        if (!published && published.error().code != holoscan::ErrorCode::kNotReady) {
          last_emit_error = holoscan::runtime_error_message(published.error());
        }
        const auto waited = child_cleanup.poll(&child_status);
        if (waited == child) {
          child_exited_early = true;
          static_cast<void>(
              read_exact(child_cleanup.result_fd(), &early_child_code, sizeof(early_child_code)));
          return true;
        }
        return false;
      },
      std::chrono::seconds(5));
  if (child_exited_early) {
    child_cleanup.close_result();
    ASSERT_TRUE(child_status.exited);
    FAIL() << "child exited before parent published; exit=" << child_status.exit_code
           << " validation code " << static_cast<unsigned>(early_child_code);
  }
  ASSERT_TRUE(delivered) << "failed to publish descriptor-backed Image schema payload to child: "
                         << last_emit_error;

  std::uint8_t child_code = 0xffU;
  ASSERT_TRUE(read_exact(child_cleanup.result_fd(), &child_code, sizeof(child_code)));
  child_cleanup.close_result();

  holoscan::channel_test::ProcessStatus status{};
  ASSERT_EQ(child_cleanup.wait(&status), child);
  ASSERT_TRUE(status.exited);
  EXPECT_EQ(status.exit_code, 0);
  EXPECT_EQ(child_code, 0U) << "child validation stage/error code "
                            << static_cast<unsigned>(child_code);
}

// Verifies Image metadata retains the embedded Tensor shape/type/device information needed to
// pair a schema message with an external Tensor payload descriptor in a later materialization step.
TEST(ChannelSchemaPayloadTest, ImageMetadataExposesTensorDescriptorMetadata) {
  const holoscan::Tensor tensor = make_strided_cpu_tensor_3x2();
  const auto metadata = make_image_metadata_bytes(tensor, "metadata_camera", 111000);
  ASSERT_FALSE(metadata.empty());

  auto parsed = holoscan::schema::parse_image_metadata(
      std::span<const std::byte>(metadata.data(), metadata.size()));
  ASSERT_TRUE(parsed) << holoscan::runtime_error_message(parsed.error());

  auto tensor_metadata = holoscan::schema::image_tensor_metadata(parsed.value());
  ASSERT_TRUE(tensor_metadata) << holoscan::runtime_error_message(tensor_metadata.error());
  EXPECT_EQ(tensor_metadata->rank, 2U);
  EXPECT_EQ(tensor_metadata->dtype.code, kDLFloat);
  EXPECT_EQ(tensor_metadata->dtype.bits, 32U);
  EXPECT_EQ(tensor_metadata->dtype.lanes, 1U);
  EXPECT_EQ(tensor_metadata->device.device_type, kDLCPU);
  EXPECT_EQ(tensor_metadata->device.device_id, 0);
  EXPECT_TRUE(tensor_metadata->has_explicit_strides);
  EXPECT_EQ(tensor_metadata->shape[0], 3);
  EXPECT_EQ(tensor_metadata->shape[1], 2);
  EXPECT_EQ(tensor_metadata->dlpack_strides[0], 4);
  EXPECT_EQ(tensor_metadata->dlpack_strides[1], 1);
  EXPECT_EQ(tensor_metadata->byte_size, static_cast<std::uint64_t>(tensor.nbytes()));
}

// The public Tensor-member encoder is metadata-only regardless of ambient object-API scopes. This
// is the schema-generic primitive used by descriptor-backed schema callbacks.
// REQ: CHAN-120
// REQ: OPERATOR-035
TEST(ChannelSchemaPayloadTest, TensorMetadataEncoderIgnoresAmbientMaterializationScopes) {
  const holoscan::Tensor tensor = make_strided_cpu_tensor_3x2();
  {
    const holoscan::schema::WithTensorMaterialization scope;
    expect_generic_tensor_metadata_only(tensor);
  }
  {
    const holoscan::schema::WithTensorGather scope(1024U);
    expect_generic_tensor_metadata_only(tensor);
  }
}

// REQ: CHAN-120
// REQ: OPERATOR-035
TEST(ChannelSchemaPayloadTest, TensorMetadataEncoderAcceptsCoreDLPackScalarFamilies) {
  // Key setup: encode every scalar-family dtype admitted by the Core Tensor layout contract.
  constexpr std::array<DLDataType, 7U> kDTypes{
      DLDataType{kDLInt, 32U, 1U},
      DLDataType{kDLUInt, 8U, 1U},
      DLDataType{kDLFloat, 32U, 1U},
      DLDataType{kDLOpaqueHandle, 64U, 1U},
      DLDataType{kDLBfloat, 16U, 1U},
      DLDataType{kDLComplex, 64U, 1U},
      DLDataType{kDLBool, 8U, 1U},
  };

  // Key assertion: schema encode and decode preserve every valid DLPack dtype exactly.
  for (const auto dtype : kDTypes) {
    expect_generic_tensor_dtype_round_trip(dtype);
  }
}

// REQ: CHAN-120
// REQ: OPERATOR-035
TEST(ChannelSchemaPayloadTest, TensorMetadataHelpersRejectInvalidPhysicalLayouts) {
  // Key setup: exercise overlapping, zero-stride, and arithmetic-overflow layouts through both the
  // live-Tensor encoder and verifier-valid reflected Tensor metadata.
  const std::array<std::pair<std::vector<std::int64_t>, std::vector<std::int64_t>>, 3U>
      invalid_layouts{
          std::pair{std::vector<std::int64_t>{2, 2}, std::vector<std::int64_t>{1, 1}},
          std::pair{std::vector<std::int64_t>{2, 2}, std::vector<std::int64_t>{0, 1}},
          std::pair{std::vector<std::int64_t>{3, 2},
                    std::vector<std::int64_t>{std::numeric_limits<std::int64_t>::max(), 1}},
      };
  const holoscan::schema::DLDataType dtype{holoscan::schema::DLDataTypeCode_kDLUInt,
                                           /*bits=*/8U,
                                           /*lanes=*/1U};
  const holoscan::schema::DLDevice device{holoscan::schema::DLDeviceType_kDLCPU,
                                          /*device_id=*/0};

  // Key assertion: neither exported helper accepts a layout that Core Tensor access rejects.
  for (const auto& [shape, strides] : invalid_layouts) {
    const holoscan::Tensor source = make_cpu_tensor_with_layout(shape, strides);
    flatbuffers::FlatBufferBuilder encode_builder;
    auto encoded = holoscan::schema::create_tensor_metadata(encode_builder, source);
    ASSERT_FALSE(encoded);
    EXPECT_EQ(encoded.error().code, holoscan::ErrorCode::kInvalidArgument);

    flatbuffers::FlatBufferBuilder decode_builder;
    const auto shape_offset = decode_builder.CreateVector(shape);
    const auto strides_offset = decode_builder.CreateVector(strides);
    const auto tensor = holoscan::schema::CreateTensor(decode_builder,
                                                       /*data=*/0,
                                                       shape_offset,
                                                       &dtype,
                                                       &device,
                                                       static_cast<std::uint32_t>(shape.size()),
                                                       strides_offset);
    holoscan::schema::FinishTensorBuffer(decode_builder, tensor);
    const auto* root = holoscan::schema::GetTensor(decode_builder.GetBufferPointer());
    ASSERT_NE(root, nullptr);
    auto decoded = holoscan::schema::tensor_view_metadata(*root);
    ASSERT_FALSE(decoded);
    EXPECT_EQ(decoded.error().code, holoscan::ErrorCode::kCodecError);
  }
}

// Image metadata must admit the same DLPack scalar families as the shared Tensor metadata codec.
// REQ: CHAN-120
// REQ: OPERATOR-035
TEST(ChannelSchemaPayloadTest, ImageMetadataAcceptsCoreDLPackScalarFamilies) {
  // Key setup: encode Image metadata for every scalar-family dtype admitted by Core Tensor.
  constexpr std::array<DLDataType, 7U> kDTypes{
      DLDataType{kDLInt, 32U, 1U},
      DLDataType{kDLUInt, 8U, 1U},
      DLDataType{kDLFloat, 32U, 1U},
      DLDataType{kDLOpaqueHandle, 64U, 1U},
      DLDataType{kDLBfloat, 16U, 1U},
      DLDataType{kDLComplex, 64U, 1U},
      DLDataType{kDLBool, 8U, 1U},
  };
  const holoscan::schema::ImageMetadataOptions options{
      .height = 1,
      .width = 1,
      .encoding = holoscan::schema::ImageEncoding_CUSTOM,
  };

  // Key assertion: both the Image API and common descriptor adapter preserve every dtype.
  for (const auto dtype : kDTypes) {
    const holoscan::Tensor tensor = make_scalar_family_cpu_tensor(dtype);
    auto metadata = holoscan::schema::build_image_metadata(tensor, options);
    ASSERT_TRUE(metadata) << holoscan::runtime_error_message(metadata.error());
    auto parsed = holoscan::schema::parse_image_metadata(*metadata);
    ASSERT_TRUE(parsed) << holoscan::runtime_error_message(parsed.error());

    auto image_metadata = holoscan::schema::image_tensor_metadata(*parsed);
    ASSERT_TRUE(image_metadata) << holoscan::runtime_error_message(image_metadata.error());
    EXPECT_EQ(image_metadata->dtype.code, dtype.code);
    EXPECT_EQ(image_metadata->dtype.bits, dtype.bits);
    EXPECT_EQ(image_metadata->dtype.lanes, dtype.lanes);

    auto descriptor_metadata = holoscan::schema::DescriptorFlatBufferTensorViewTraits<
        holoscan::schema::Image>::tensor_view_metadata(*parsed->image);
    ASSERT_TRUE(descriptor_metadata)
        << holoscan::runtime_error_message(descriptor_metadata.error());
    EXPECT_EQ(descriptor_metadata->dtype.code, dtype.code);
    EXPECT_EQ(descriptor_metadata->dtype.bits, dtype.bits);
    EXPECT_EQ(descriptor_metadata->dtype.lanes, dtype.lanes);
  }
}

// Descriptor receive must reject a verifier-valid schema carrying embedded Tensor bytes before a
// materializing subscriber can expose a typed sample or attempt descriptor resolution.
// REQ: CHAN-120
// REQ: OPERATOR-035
TEST(ChannelSchemaPayloadTest,
     DescriptorBackedTensorSchemaRejectsEmbeddedBytesBeforeTypedExposure) {
  const holoscan::Tensor tensor = make_strided_cpu_tensor_3x2();
  const holoscan::schema::DLDataType dtype{holoscan::schema::DLDataTypeCode_kDLFloat,
                                           /*bits=*/32,
                                           /*lanes=*/1};
  const holoscan::schema::DLDevice device{holoscan::schema::DLDeviceType_kDLCPU,
                                          /*device_id=*/0};
  const auto metadata = make_image_metadata_with_tensor_fields(
      {3, 2}, /*ndim=*/2U, &dtype, &device, /*data_size=*/1U);
  const auto payload_descriptor =
      holoscan::payload_descriptor_from_descriptor(make_tensor_data_descriptor(tensor, 29U));
  auto payload = DescriptorBackedImagePayload::copy_from(
      std::span<const std::byte>(metadata.data(), metadata.size()), payload_descriptor);
  ASSERT_TRUE(payload) << holoscan::runtime_error_message(payload.error());

  auto runtime = holoscan::ChannelRuntime::create();
  ASSERT_TRUE(runtime) << holoscan::runtime_error_message(runtime.error());
  const auto options = make_options(holoscan::ChannelQueuePolicy::kBlocking);
  const std::string channel_name = make_unique_channel_name();
  auto publisher = runtime->create_publisher<DescriptorBackedImagePayload>(channel_name, options);
  ASSERT_TRUE(publisher) << holoscan::runtime_error_message(publisher.error());
  auto subscriber =
      runtime->create_tensor_schema_subscriber<DescriptorBackedImagePayload>(channel_name, options);
  ASSERT_TRUE(subscriber) << holoscan::runtime_error_message(subscriber.error());
  ASSERT_TRUE(wait_for_subscribers(publisher.value(), std::chrono::seconds(3)));

  auto emitted = publisher->emit(*payload);
  ASSERT_TRUE(emitted) << holoscan::runtime_error_message(emitted.error());
  auto received = subscriber->receive();
  ASSERT_FALSE(received);
  EXPECT_EQ(received.error().code, holoscan::ErrorCode::kCodecError);
}

// Verifies verifier-valid shape metadata cannot wrap either its element count or its final
// item-size product into a smaller logical payload size.
TEST(ChannelSchemaPayloadTest, ImageMetadataRejectsInferredByteSizeOverflow) {
  const holoscan::schema::DLDataType uint8_dtype{holoscan::schema::DLDataTypeCode_kDLUInt,
                                                 /*bits=*/8,
                                                 /*lanes=*/1};
  const holoscan::schema::DLDataType uint32_dtype{holoscan::schema::DLDataTypeCode_kDLUInt,
                                                  /*bits=*/32,
                                                  /*lanes=*/1};
  const holoscan::schema::DLDevice cpu_device{holoscan::schema::DLDeviceType_kDLCPU,
                                              /*device_id=*/0};
  const std::array overflow_cases{
      std::pair{std::vector<int64_t>{std::numeric_limits<int64_t>::max(), 3}, &uint8_dtype},
      std::pair{std::vector<int64_t>{std::numeric_limits<int64_t>::max(), 2}, &uint32_dtype}};

  for (const auto& [shape, dtype] : overflow_cases) {
    const auto metadata = make_image_metadata_with_tensor_fields(
        shape, static_cast<std::uint32_t>(shape.size()), dtype, &cpu_device);
    auto parsed = holoscan::schema::parse_image_metadata(
        std::span<const std::byte>(metadata.data(), metadata.size()));
    ASSERT_TRUE(parsed) << holoscan::runtime_error_message(parsed.error());

    auto tensor_metadata = holoscan::schema::image_tensor_metadata(parsed.value());
    ASSERT_FALSE(tensor_metadata);
    EXPECT_EQ(tensor_metadata.error().code, holoscan::ErrorCode::kCodecError);
  }
}

// Verifies the generic descriptor-backed payload wrapper can pair Image metadata with Tensor
// descriptor metadata without materializing tensor bytes into the FlatBuffer. This inline-wrapper
// test intentionally uses a fabricated descriptor; materializing Tensor receive uses the dedicated
// tensor-schema endpoint tests below.
// REQ: CHAN-032
TEST(ChannelSchemaPayloadTest,
     DescriptorBackedImageCarriesTensorDescriptorWithoutMaterializingData) {
  auto runtime = holoscan::ChannelRuntime::create();
  ASSERT_TRUE(runtime) << holoscan::runtime_error_message(runtime.error());

  const holoscan::Tensor tensor = make_strided_cpu_tensor_3x2();
  const holoscan::schema::ImageMetadataOptions metadata_options{
      .height = 3,
      .width = 2,
      .encoding = holoscan::schema::ImageEncoding_MONO32F,
      .capture_timestamp_ns = 555000,
      .frame_id = "descriptor_camera"};
  auto metadata = holoscan::schema::build_image_metadata(tensor, metadata_options);
  ASSERT_TRUE(metadata) << holoscan::runtime_error_message(metadata.error());

  const auto tensor_descriptor = make_tensor_data_descriptor(tensor, 17U);
  const holoscan::PayloadDescriptor tensor_payload_descriptor =
      holoscan::payload_descriptor_from_descriptor(tensor_descriptor);
  // This payload reference has same-process shape but no live sidecar record behind it yet.
  auto payload = DescriptorBackedImagePayload::copy_from(
      std::span<const std::byte>(metadata->data(), metadata->size()), tensor_payload_descriptor);
  ASSERT_TRUE(payload) << holoscan::runtime_error_message(payload.error());

  const auto options = make_options(holoscan::ChannelQueuePolicy::kBlocking);
  const std::string channel_name = make_unique_channel_name();
  auto publisher = runtime->create_publisher<DescriptorBackedImagePayload>(channel_name, options);
  ASSERT_TRUE(publisher) << holoscan::runtime_error_message(publisher.error());
  auto subscriber = runtime->create_subscriber<DescriptorBackedImagePayload>(channel_name, options);
  ASSERT_TRUE(subscriber) << holoscan::runtime_error_message(subscriber.error());
  ASSERT_TRUE(wait_for_subscribers(publisher.value(), std::chrono::seconds(3)));

  auto emitted = publisher->emit(payload.value());
  ASSERT_TRUE(emitted) << holoscan::runtime_error_message(emitted.error());
  ASSERT_EQ(emitted.value(), 1U);

  auto received = subscriber->receive();
  ASSERT_TRUE(received) << holoscan::runtime_error_message(received.error());
  auto valid = received->validate();
  ASSERT_TRUE(valid) << holoscan::runtime_error_message(valid.error());
  EXPECT_EQ(received->schema_family_id,
            holoscan::schema_identity<holoscan::schema::Image>().family_id);
  ASSERT_NE(received->descriptor_at(0U), nullptr);
  EXPECT_EQ(received->descriptor_at(0U)->schema_id,
            holoscan::schema_identity<holoscan::schema::Tensor>().family_id);
  EXPECT_EQ(received->descriptor_at(0U)->payload_kind,
            holoscan::ChannelPayloadKind::kLocalBufferDescriptor);
  EXPECT_EQ(received->descriptor_at(0U)->local.token, tensor_descriptor.sidecar_token);
  EXPECT_EQ(received->descriptor_at(0U)->local.generation, tensor_descriptor.generation);
  EXPECT_EQ(received->descriptor_at(0U)->byte_size, static_cast<std::uint64_t>(tensor.nbytes()));

  auto parsed = holoscan::schema::parse_image_metadata(received->bytes());
  ASSERT_TRUE(parsed) << holoscan::runtime_error_message(parsed.error());
  const holoscan::schema::Image* image = parsed->image;
  ASSERT_NE(image, nullptr);
  EXPECT_EQ(image->height(), 3);
  EXPECT_EQ(image->width(), 2);
  ASSERT_NE(image->header(), nullptr);
  ASSERT_NE(image->header()->frame_id(), nullptr);
  EXPECT_EQ(image->header()->frame_id()->string_view(), std::string_view("descriptor_camera"));
  ASSERT_NE(image->data(), nullptr);
  if (image->data()->data() != nullptr) {
    EXPECT_EQ(image->data()->data()->size(), 0U);
  }
}

// Verifies descriptor-backed schema wrappers preserve the production PayloadDescriptor shape,
// including the cross-process opaque-reference arm. This generic inline wrapper only copies the
// descriptor; the private cross-process materializer validates and imports its transport carrier.
// REQ: CHAN-032
TEST(ChannelSchemaPayloadTest, DescriptorBackedImagePreservesBufferHandlePayloadDescriptor) {
  const holoscan::Tensor tensor = make_strided_cpu_tensor_3x2();
  const auto metadata = make_image_metadata_bytes(tensor, "buffer_handle_camera", 667000);
  ASSERT_FALSE(metadata.empty());
  const auto metadata_view = std::span<const std::byte>(metadata.data(), metadata.size());

  const holoscan::PayloadDescriptor payload_descriptor{
      .payload_kind = holoscan::ChannelPayloadKind::kBufferHandle,
      .schema_id = holoscan::schema_identity<holoscan::schema::Tensor>().family_id,
      .sequence = 73U,
      .byte_size = static_cast<std::uint64_t>(tensor.nbytes()),
      .buffer = make_structural_opaque_reference()};

  auto payload = DescriptorBackedImagePayload::copy_from(metadata_view, payload_descriptor);
  ASSERT_TRUE(payload) << holoscan::runtime_error_message(payload.error());
  auto valid = payload->validate();
  ASSERT_TRUE(valid) << holoscan::runtime_error_message(valid.error());
  ASSERT_NE(payload->descriptor_at(0U), nullptr);
  EXPECT_EQ(payload->descriptor_at(0U)->payload_kind, holoscan::ChannelPayloadKind::kBufferHandle);
  EXPECT_EQ(payload->descriptor_at(0U)->schema_id,
            holoscan::schema_identity<holoscan::schema::Tensor>().family_id);
  EXPECT_EQ(payload->descriptor_at(0U)->sequence, 73U);
  EXPECT_EQ(payload->descriptor_at(0U)->byte_size, static_cast<std::uint64_t>(tensor.nbytes()));
}

// Verifies descriptor-backed schema payload construction rejects descriptors that cannot safely
// identify external tensor data.
// REQ: CHAN-032
TEST(ChannelSchemaPayloadTest, DescriptorBackedImageRejectsInvalidTensorDescriptor) {
  const holoscan::Tensor tensor = make_strided_cpu_tensor_3x2();
  const holoscan::schema::ImageMetadataOptions metadata_options{
      .height = 3,
      .width = 2,
      .encoding = holoscan::schema::ImageEncoding_MONO32F,
      .capture_timestamp_ns = 777000,
      .frame_id = "descriptor_camera"};
  auto metadata = holoscan::schema::build_image_metadata(tensor, metadata_options);
  ASSERT_TRUE(metadata) << holoscan::runtime_error_message(metadata.error());
  const auto metadata_bytes = std::span<const std::byte>(metadata->data(), metadata->size());

  auto empty_token = make_tensor_data_descriptor(tensor, 21U);
  empty_token.sidecar_token = 0U;
  auto empty_token_payload = DescriptorBackedImagePayload::copy_from(
      metadata_bytes, holoscan::payload_descriptor_from_descriptor(empty_token));
  ASSERT_FALSE(empty_token_payload);
  EXPECT_EQ(empty_token_payload.error().code, holoscan::ErrorCode::kCodecError);

  auto wrong_kind = make_tensor_data_descriptor(tensor, 22U);
  wrong_kind.payload_kind = holoscan::ChannelPayloadKind::kInlinePayload;
  auto wrong_kind_payload = DescriptorBackedImagePayload::copy_from(
      metadata_bytes, holoscan::payload_descriptor_from_descriptor(wrong_kind));
  ASSERT_FALSE(wrong_kind_payload);
  EXPECT_EQ(wrong_kind_payload.error().code, holoscan::ErrorCode::kCodecError);

  auto wrong_process = make_tensor_data_descriptor(tensor, 24U);
  wrong_process.process_id =
      static_cast<std::uint64_t>(holoscan::test::subprocess::process_id()) + 1U;
  auto wrong_process_payload = DescriptorBackedImagePayload::copy_from(
      metadata_bytes, holoscan::payload_descriptor_from_descriptor(wrong_process));
  // The installed schema wrapper performs only portable structural checks. The private sidecar
  // materializer owns the authoritative operating-system process-identity comparison (covered by
  // TensorSidecarStoreTest), so constructing transport metadata here remains valid.
  ASSERT_TRUE(wrong_process_payload)
      << holoscan::runtime_error_message(wrong_process_payload.error());

  auto buffer_handle = make_tensor_data_descriptor(tensor, 25U);
  buffer_handle.payload_kind = holoscan::ChannelPayloadKind::kBufferHandle;
  auto buffer_handle_payload = DescriptorBackedImagePayload::copy_from(
      metadata_bytes, holoscan::payload_descriptor_from_descriptor(buffer_handle));
  ASSERT_FALSE(buffer_handle_payload);
  EXPECT_EQ(buffer_handle_payload.error().code, holoscan::ErrorCode::kCodecError);
}

// Verifies the production-direction descriptor-backed schema endpoint mints a real sidecar
// descriptor on emit and resolves that descriptor into a Tensor handle on receive. The Image
// FlatBuffer remains metadata-only; pixel storage is not materialized into the schema bytes.
TEST(ChannelSchemaPayloadTest, DescriptorBackedTensorSchemaMaterializesTensorFromSidecar) {
  //   tensor_schema_publisher --[kBlocking]--> tensor_schema_subscriber
  //   (Image metadata carried inline; Tensor bytes resolved via sidecar on receive)
  auto runtime = holoscan::ChannelRuntime::create();
  ASSERT_TRUE(runtime) << holoscan::runtime_error_message(runtime.error());

  auto destroyed_counter = std::make_shared<std::atomic<int>>(0);
  void* expected_data = nullptr;
  auto tensor = make_counting_tensor(destroyed_counter, &expected_data, 11U);
  const auto metadata = make_image_metadata_bytes(tensor, "materialized_camera", 123000);
  ASSERT_FALSE(metadata.empty());
  const auto metadata_view = std::span<const std::byte>(metadata.data(), metadata.size());

  const auto options = make_options(holoscan::ChannelQueuePolicy::kBlocking);
  const std::string channel_name = make_unique_channel_name();
  auto publisher =
      runtime->create_tensor_schema_publisher<DescriptorBackedImagePayload>(channel_name, options);
  ASSERT_TRUE(publisher) << holoscan::runtime_error_message(publisher.error());
  auto subscriber =
      runtime->create_tensor_schema_subscriber<DescriptorBackedImagePayload>(channel_name, options);
  ASSERT_TRUE(subscriber) << holoscan::runtime_error_message(subscriber.error());
  ASSERT_TRUE(wait_for_tensor_schema_recipients(
      publisher.value(), metadata_view, 1U, std::chrono::seconds(3), subscriber.value()));

  auto emitted = publisher->emit(metadata_view, std::move(tensor));
  ASSERT_TRUE(emitted) << holoscan::runtime_error_message(emitted.error());
  ASSERT_EQ(emitted.value(), 1U);

  auto received = subscriber->receive();
  ASSERT_TRUE(received) << holoscan::runtime_error_message(received.error());
  EXPECT_EQ(received->tensor.data(), expected_data);
  EXPECT_EQ(received->metadata.schema_family_id,
            DescriptorBackedImagePayload::expected_schema_family_id);
  EXPECT_EQ(received->metadata.transport_profile_tag,
            holoscan::schema_transport_profile_tag(
                holoscan::detail::descriptor_tensor_schema_transport_profile_v<
                    holoscan::schema::ImageT>));
  EXPECT_NE(received->payload.local.token, 0U);
  EXPECT_EQ(received->payload.payload_kind, holoscan::ChannelPayloadKind::kLocalBufferDescriptor);
  EXPECT_EQ(received->payload.schema_id, DescriptorBackedImagePayload::expected_schema_family_id);
  EXPECT_EQ(received->payload.byte_size, 6U);
  EXPECT_TRUE(received->payload.is_local_buffer());

  const holoscan::schema::Image* image = received->root();
  ASSERT_NE(image, nullptr);
  ASSERT_NE(image->header(), nullptr);
  ASSERT_NE(image->header()->frame_id(), nullptr);
  EXPECT_EQ(image->header()->frame_id()->string_view(), std::string_view("materialized_camera"));
  ASSERT_NE(image->data(), nullptr);
  if (image->data()->data() != nullptr) {
    EXPECT_EQ(image->data()->data()->size(), 0U);
  }
  EXPECT_EQ(destroyed_counter->load(std::memory_order_relaxed), 0);

  received->tensor = holoscan::Tensor{};
  EXPECT_EQ(destroyed_counter->load(std::memory_order_relaxed), 1);
}

#if HOLOMQ_HAS_NATIVE_DESCRIPTOR_READINESS

// Descriptor-backed Tensor-schema readiness is observable before receive materializes its sidecar
// descriptor into an owning Tensor. This remains separate from the no-event-wake materialization
// test above so both capability configurations retain direct coverage.
// REQ: CHAN-148
TEST(ChannelSchemaPayloadTest, DescriptorBackedTensorSchemaReadinessWakesBeforeMaterialization) {
  auto runtime = holoscan::ChannelRuntime::create();
  ASSERT_TRUE(runtime) << holoscan::runtime_error_message(runtime.error());

  auto destroyed_counter = std::make_shared<std::atomic<int>>(0);
  void* expected_data = nullptr;
  auto tensor = make_counting_tensor(destroyed_counter, &expected_data, 17U);
  const auto metadata = make_image_metadata_bytes(tensor, "readiness_camera", 456000);
  ASSERT_FALSE(metadata.empty());
  const auto metadata_view = std::span<const std::byte>(metadata.data(), metadata.size());

  auto options = make_options(holoscan::ChannelQueuePolicy::kBlocking);
  options.enable_event_wake = true;
  const std::string channel_name = make_unique_channel_name();
  auto publisher =
      runtime->create_tensor_schema_publisher<DescriptorBackedImagePayload>(channel_name, options);
  ASSERT_TRUE(publisher) << holoscan::runtime_error_message(publisher.error());
  auto subscriber =
      runtime->create_tensor_schema_subscriber<DescriptorBackedImagePayload>(channel_name, options);
  ASSERT_TRUE(subscriber) << holoscan::runtime_error_message(subscriber.error());
  ASSERT_TRUE(wait_for_tensor_schema_recipients(
      publisher.value(), metadata_view, 1U, std::chrono::seconds(3), subscriber.value()));

  auto readiness = subscriber->readiness();
  ASSERT_TRUE(readiness) << holoscan::runtime_error_message(readiness.error());
  auto emitted = publisher->emit(metadata_view, std::move(tensor));
  ASSERT_TRUE(emitted) << holoscan::runtime_error_message(emitted.error());
  ASSERT_EQ(emitted.value(), 1U);

  pollfd descriptor{.fd = readiness->descriptor(), .events = POLLIN, .revents = 0};
  ASSERT_EQ(::poll(&descriptor, 1, 2000), 1);
  EXPECT_NE(descriptor.revents & POLLIN, 0);
  ASSERT_TRUE(readiness->acknowledge());

  auto received = subscriber->receive();
  ASSERT_TRUE(received) << holoscan::runtime_error_message(received.error());
  EXPECT_EQ(received->tensor.data(), expected_data);
  EXPECT_EQ(received->metadata.schema_family_id,
            DescriptorBackedImagePayload::expected_schema_family_id);
}

#endif  // HOLOMQ_HAS_NATIVE_DESCRIPTOR_READINESS

// Local descriptor-Tensor close consumes the facade after remote EOS without invalidating the
// independently owning Tensor that was already returned to the application.
// REQ: CHAN-143
TEST(ChannelSchemaPayloadTest, DescriptorTensorLocalClosePreservesReturnedTensor) {
  using Payload = DescriptorBackedImagePayload;
  using Envelope = holoscan::channel_internal::TensorSchemaRuntimeEnvelope<Payload>;
  auto destroyed = std::make_shared<std::atomic<int>>(0);
  void* expected_data = nullptr;
  auto tensor = make_counting_tensor(destroyed, &expected_data, 0x35U);
  const auto metadata = make_image_metadata_bytes(tensor, "close_retained_camera", 124000);
  ASSERT_FALSE(metadata.empty());
  const auto descriptor =
      holoscan::payload_descriptor_from_descriptor(make_tensor_data_descriptor(tensor, 1U));
  auto payload = Payload::copy_from(
      metadata, descriptor, holoscan::channel_internal::kCompatibilitySchemaEndpointGeneration);
  ASSERT_TRUE(payload) << holoscan::runtime_error_message(payload.error());
  auto transport = std::make_unique<DataThenClosedTensorSchemaPayloadSubscriber<Envelope>>(
      Envelope{
          .metadata =
              holoscan::SampleMetadata{
                  .sequence = 1U,
                  .byte_size = descriptor.byte_size,
                  .payload_kind = holoscan::PayloadKind::kDescriptorBacked,
              },
          .payload = *payload,
      },
      std::move(tensor));
  auto subscriber =
      holoscan::detail::RuntimeChannelBindingAccess::bind_tensor_schema_subscriber<Payload>(
          std::move(transport), true);

  auto received = subscriber.receive();
  ASSERT_TRUE(received) << holoscan::runtime_error_message(received.error());
  EXPECT_EQ(received->tensor.data(), expected_data);

  auto remote_end_of_stream = subscriber.receive();
  ASSERT_FALSE(remote_end_of_stream);
  EXPECT_EQ(remote_end_of_stream.error().code, holoscan::ErrorCode::kClosed);

  holoscan::ChannelTensorSchemaSubscriber<DescriptorBackedImagePayload> moved =
      std::move(subscriber);
  // The moved-from facade has a documented checked kClosed state that this regression exercises.
  // NOLINTNEXTLINE(bugprone-use-after-move,clang-analyzer-cplusplus.Move)
  auto moved_from_close = subscriber.close();
  ASSERT_FALSE(moved_from_close);
  EXPECT_EQ(moved_from_close.error().code, holoscan::ErrorCode::kClosed);
  EXPECT_TRUE(moved_from_close.error().message.empty());

  ASSERT_TRUE(moved.close());
  EXPECT_FALSE(moved.has_publishers());
  auto readiness = moved.has_samples();
  ASSERT_FALSE(readiness);
  EXPECT_EQ(readiness.error().code, holoscan::ErrorCode::kClosed);
  auto post_close_receive = moved.receive();
  ASSERT_FALSE(post_close_receive);
  EXPECT_EQ(post_close_receive.error().code, holoscan::ErrorCode::kClosed);
  auto repeated = moved.close();
  ASSERT_FALSE(repeated);
  EXPECT_EQ(repeated.error().code, holoscan::ErrorCode::kClosed);
  EXPECT_TRUE(repeated.error().message.empty());

  EXPECT_EQ(received->tensor.data(), expected_data);
  EXPECT_EQ(static_cast<const std::uint8_t*>(received->tensor.data())[0], 0x35U);
  EXPECT_EQ(destroyed->load(std::memory_order_relaxed), 0);
  received->tensor = holoscan::Tensor{};
  EXPECT_EQ(destroyed->load(std::memory_order_relaxed), 1);
}

// Descriptor-Tensor endpoint retirement releases an unread sidecar claim instead of retaining
// producer storage until the Runtime or publisher is destroyed.
// REQ: CHAN-143
TEST(ChannelSchemaPayloadTest, DescriptorTensorLocalCloseDiscardsUnreadSidecarClaim) {
  auto runtime = holoscan::ChannelRuntime::create();
  ASSERT_TRUE(runtime) << holoscan::runtime_error_message(runtime.error());

  auto destroyed = std::make_shared<std::atomic<int>>(0);
  void* expected_data = nullptr;
  auto tensor = make_counting_tensor(destroyed, &expected_data, 0x47U);
  const auto metadata = make_image_metadata_bytes(tensor, "close_unread_camera", 125000);
  ASSERT_FALSE(metadata.empty());
  const auto metadata_view = std::span<const std::byte>(metadata.data(), metadata.size());

  const auto options = make_options(holoscan::ChannelQueuePolicy::kBlocking);
  const std::string channel_name = make_unique_channel_name();
  auto publisher =
      runtime->create_tensor_schema_publisher<DescriptorBackedImagePayload>(channel_name, options);
  ASSERT_TRUE(publisher) << holoscan::runtime_error_message(publisher.error());
  auto subscriber =
      runtime->create_tensor_schema_subscriber<DescriptorBackedImagePayload>(channel_name, options);
  ASSERT_TRUE(subscriber) << holoscan::runtime_error_message(subscriber.error());
  ASSERT_TRUE(wait_for_tensor_schema_recipients(
      *publisher, metadata_view, 1U, std::chrono::seconds(3), *subscriber));

  ASSERT_TRUE(publisher->emit(metadata_view, std::move(tensor)));
  EXPECT_EQ(destroyed->load(std::memory_order_relaxed), 0);
  ASSERT_TRUE(subscriber->close());
  EXPECT_TRUE(wait_until([&] { return destroyed->load(std::memory_order_relaxed) == 1; },
                         std::chrono::seconds(2)));
}

// Descriptor-Tensor fanout uses the same stable sidecar claim positions as raw Tensor delivery.
// Closing one local arm releases only its unread claim and leaves that position reusable.
// REQ: CHAN-143
TEST(ChannelSchemaPayloadTest, DescriptorTensorLocalCloseAdmitsFanoutReplacement) {
  auto runtime = holoscan::ChannelRuntime::create();
  ASSERT_TRUE(runtime) << holoscan::runtime_error_message(runtime.error());

  const auto options = make_options(holoscan::ChannelQueuePolicy::kBlocking, 2U);
  const std::string channel_name = make_unique_channel_name();
  auto publisher =
      runtime->create_tensor_schema_publisher<DescriptorBackedImagePayload>(channel_name, options);
  ASSERT_TRUE(publisher) << holoscan::runtime_error_message(publisher.error());
  auto subscriber_a =
      runtime->create_tensor_schema_subscriber<DescriptorBackedImagePayload>(channel_name, options);
  ASSERT_TRUE(subscriber_a) << holoscan::runtime_error_message(subscriber_a.error());
  auto subscriber_b =
      runtime->create_tensor_schema_subscriber<DescriptorBackedImagePayload>(channel_name, options);
  ASSERT_TRUE(subscriber_b) << holoscan::runtime_error_message(subscriber_b.error());

  auto first_destroyed = std::make_shared<std::atomic<int>>(0);
  void* first_data = nullptr;
  auto first_tensor = make_counting_tensor(first_destroyed, &first_data, 0x73U);
  const auto first_metadata = make_image_metadata_bytes(first_tensor, "close_fanout_first", 126000);
  ASSERT_FALSE(first_metadata.empty());
  const auto first_metadata_view =
      std::span<const std::byte>{first_metadata.data(), first_metadata.size()};
  ASSERT_TRUE(wait_for_tensor_schema_recipients(
      *publisher, first_metadata_view, 2U, std::chrono::seconds(3), *subscriber_a, *subscriber_b));

  auto first = publisher->emit(first_metadata_view, std::move(first_tensor));
  ASSERT_TRUE(first) << holoscan::runtime_error_message(first.error());
  ASSERT_EQ(*first, 2U);
  ASSERT_TRUE(subscriber_a->close());
  EXPECT_EQ(first_destroyed->load(std::memory_order_relaxed), 0);
  auto first_b = subscriber_b->receive();
  ASSERT_TRUE(first_b) << holoscan::runtime_error_message(first_b.error());
  EXPECT_EQ(first_b->tensor.data(), first_data);
  first_b->tensor = holoscan::Tensor{};
  EXPECT_TRUE(wait_until([&] { return first_destroyed->load(std::memory_order_relaxed) == 1; },
                         std::chrono::seconds(2)));

  auto replacement =
      runtime->create_tensor_schema_subscriber<DescriptorBackedImagePayload>(channel_name, options);
  ASSERT_TRUE(replacement) << holoscan::runtime_error_message(replacement.error());
  ASSERT_TRUE(wait_for_tensor_schema_recipients(
      *publisher, first_metadata_view, 2U, std::chrono::seconds(3), *subscriber_b, *replacement));

  auto second_destroyed = std::make_shared<std::atomic<int>>(0);
  void* second_data = nullptr;
  auto second_tensor = make_counting_tensor(second_destroyed, &second_data, 0x74U);
  const auto second_metadata =
      make_image_metadata_bytes(second_tensor, "close_fanout_second", 127000);
  ASSERT_FALSE(second_metadata.empty());
  auto second =
      publisher->emit(std::span<const std::byte>{second_metadata.data(), second_metadata.size()},
                      std::move(second_tensor));
  ASSERT_TRUE(second) << holoscan::runtime_error_message(second.error());
  ASSERT_EQ(*second, 2U);
  auto second_b = subscriber_b->receive();
  auto second_replacement = replacement->receive();
  ASSERT_TRUE(second_b) << holoscan::runtime_error_message(second_b.error());
  ASSERT_TRUE(second_replacement) << holoscan::runtime_error_message(second_replacement.error());
  EXPECT_EQ(second_b->tensor.data(), second_data);
  EXPECT_EQ(second_replacement->tensor.data(), second_data);
  second_b->tensor = holoscan::Tensor{};
  EXPECT_EQ(second_destroyed->load(std::memory_order_relaxed), 0);
  second_replacement->tensor = holoscan::Tensor{};
  EXPECT_EQ(second_destroyed->load(std::memory_order_relaxed), 1);
}

namespace {

enum class InvalidTensorSchemaEndpoint { kNone, kPublisher, kSubscriber };

// A multi-field descriptor schema inserts one same-process sidecar record per Tensor field. When
// the fields outnumber the recipients, the store must still hold every field of the publications
// the recipient queues retain, so a lossy depth-one fanout replaces its unread sample instead of
// failing early in the sidecar store.
void verify_multi_tensor_sidecar_capacity(const InvalidTensorSchemaEndpoint invalid_endpoint) {
  // Key setup: three Tensor fields fan out to two recipients over lossy depth-one queues.
  auto options = make_options(holoscan::ChannelQueuePolicy::kDropOldest, 2U);
  options.subscriber_queue_depth = 1U;
  options.max_subscriber_queue_depth = 1U;
  auto runtime = holoscan::ChannelRuntime::create();
  ASSERT_TRUE(runtime) << holoscan::runtime_error_message(runtime.error());
  const std::string channel_name = make_unique_channel_name();
  constexpr std::size_t kDescriptorOffset =
      offsetof(MultiTensorStagingEnvelope, payload) +
      offsetof(MultiTensorStagingPayload, descriptor) +
      offsetof(MultiTensorStagingPayload::descriptor_carriage_type, descriptors);
  const std::array descriptor_offsets{
      kDescriptorOffset,
      kDescriptorOffset + sizeof(holoscan::PayloadDescriptor),
      kDescriptorOffset + 2U * sizeof(holoscan::PayloadDescriptor),
  };
  // A rejected endpoint must not cache a store sized for an invalid field count. Retry the same
  // service name below with three fields and enough unread replacements to expose undersizing.
  if (invalid_endpoint != InvalidTensorSchemaEndpoint::kNone) {
    for (const auto field_count :
         {0U,
          static_cast<std::uint32_t>(holoscan::channel_internal::kMaximumDescriptorTensorFields +
                                     1U)}) {
      SCOPED_TRACE(field_count);
      if (invalid_endpoint == InvalidTensorSchemaEndpoint::kPublisher) {
        std::vector<std::size_t> invalid_offsets(field_count);
        for (std::size_t index = 0U; index < invalid_offsets.size(); ++index) {
          invalid_offsets[index] = kDescriptorOffset + index * sizeof(holoscan::PayloadDescriptor);
        }
        auto rejected =
            holoscan::detail::RuntimeChannelBindingAccess::create_tensor_schema_publisher(
                *runtime,
                channel_name,
                sizeof(MultiTensorStagingEnvelope),
                invalid_offsets,
                options);
        ASSERT_FALSE(rejected);
        EXPECT_EQ(rejected.error().code, holoscan::ErrorCode::kInvalidArgument);
      } else {
        auto rejected =
            holoscan::detail::RuntimeChannelBindingAccess::create_tensor_schema_subscriber(
                *runtime, channel_name, sizeof(MultiTensorStagingEnvelope), field_count, options);
        ASSERT_FALSE(rejected);
        EXPECT_EQ(rejected.error().code, holoscan::ErrorCode::kInvalidArgument);
      }
    }
  }
  auto publisher = holoscan::detail::RuntimeChannelBindingAccess::create_tensor_schema_publisher(
      *runtime, channel_name, sizeof(MultiTensorStagingEnvelope), descriptor_offsets, options);
  ASSERT_TRUE(publisher) << holoscan::runtime_error_message(publisher.error());
  std::array<std::unique_ptr<holoscan::channel_internal::TensorSchemaPayloadSubscriber>, 2U>
      subscribers;
  for (auto& subscriber : subscribers) {
    auto created = holoscan::detail::RuntimeChannelBindingAccess::create_tensor_schema_subscriber(
        *runtime, channel_name, sizeof(MultiTensorStagingEnvelope), 3U, options);
    ASSERT_TRUE(created) << holoscan::runtime_error_message(created.error());
    subscriber = std::move(*created);
  }
  ASSERT_TRUE((*publisher)->update_connections());

  auto destroyed = std::make_shared<std::atomic<int>>(0);
  std::array<void*, 3U> published_data{};
  const auto publish =
      [&](const std::uint8_t fill) -> holoscan::expected<std::uint32_t, holoscan::Error> {
    const std::array tensors{make_counting_tensor(destroyed, &published_data[0U], fill),
                             make_counting_tensor(destroyed, &published_data[1U], fill + 1U),
                             make_counting_tensor(destroyed, &published_data[2U], fill + 2U)};
    auto reservation = (*publisher)->reserve_tensors(tensors);
    if (!reservation) {
      return holoscan::make_unexpected(std::move(reservation).error());
    }
    MultiTensorStagingEnvelope sent{};
    for (std::size_t index = 0U; index < tensors.size(); ++index) {
      auto* const field = reservation->field_at(index);
      field->descriptor.schema_id = holoscan::schema_identity<holoscan::schema::Tensor>().family_id;
      *sent.payload.descriptor_at(index) = field->descriptor;
    }
    return (*publisher)
        ->publish_payload(std::as_bytes(std::span<const MultiTensorStagingEnvelope, 1U>(&sent, 1U)),
                          std::move(*reservation));
  };

  // Neither recipient reads, so each depth-one queue retains the first publication.
  auto first = publish(0x20U);
  ASSERT_TRUE(first) << holoscan::runtime_error_message(first.error());
  ASSERT_EQ(*first, 2U);
  // Key assertion: later publications replace the unread sample in both queues instead of
  // exhausting the sidecar records that the retained publication still holds.
  for (std::uint8_t round = 0U; round < 3U; ++round) {
    auto replaced = publish(static_cast<std::uint8_t>(0x30U + 3U * round));
    ASSERT_TRUE(replaced) << "round " << static_cast<int>(round) << ": "
                          << holoscan::runtime_error_message(replaced.error());
    EXPECT_EQ(*replaced, 2U);
  }
  // Each recipient reads only the newest publication, with every field resolved from the sidecar.
  for (auto& subscriber : subscribers) {
    MultiTensorStagingEnvelope received{};
    auto loan = subscriber->receive_payload(
        std::as_writable_bytes(std::span<MultiTensorStagingEnvelope, 1U>(&received, 1U)));
    ASSERT_TRUE(loan) << holoscan::runtime_error_message(loan.error());
    for (std::size_t index = 0U; index < published_data.size(); ++index) {
      auto tensor = subscriber->acquire_tensor(*received.payload.descriptor_at(index));
      ASSERT_TRUE(tensor) << holoscan::runtime_error_message(tensor.error());
      EXPECT_EQ(tensor->data(), published_data[index]);
    }
  }
}

}  // namespace

// REQ: CHAN-063
TEST(ChannelSchemaPayloadTest, MultiTensorSchemaSidecarHoldsEveryFieldOfQueuedPublications) {
  verify_multi_tensor_sidecar_capacity(InvalidTensorSchemaEndpoint::kNone);
}

// REQ: CHAN-063
TEST(ChannelSchemaPayloadTest, MultiTensorSchemaSidecarRecoversAfterInvalidPublisherFieldCount) {
  verify_multi_tensor_sidecar_capacity(InvalidTensorSchemaEndpoint::kPublisher);
}

// REQ: CHAN-063
TEST(ChannelSchemaPayloadTest, MultiTensorSchemaSidecarRecoversAfterInvalidSubscriberFieldCount) {
  verify_multi_tensor_sidecar_capacity(InvalidTensorSchemaEndpoint::kSubscriber);
}

// Caller-supplied Tensor view metadata is independent of transport descriptors. Validate it before
// reserving finite sidecar or staging capacity so the semantic error cannot be masked by pressure.
// REQ: EXTERNAL-010
TEST(ChannelSchemaPayloadTest, DescriptorBackedTensorSchemaRejectsMismatchedViewBeforeReservation) {
  auto backend = std::make_unique<BackpressuredTensorSchemaPayloadPublisher>();
  auto* const backend_observer = backend.get();
  auto publisher = holoscan::detail::RuntimeChannelBindingAccess::bind_tensor_schema_publisher<
      DescriptorBackedImagePayload>(std::move(backend));

  // Key setup: pair valid Image metadata for a strided rank-two Tensor with a different submitted
  // Tensor, while the backend would report pressure if reservation were reached.
  const auto mismatched_metadata =
      make_image_metadata_bytes(make_strided_cpu_tensor_3x2(), "pre_reservation_mismatch", 123500);
  ASSERT_FALSE(mismatched_metadata.empty());
  auto destroyed = std::make_shared<std::atomic<int>>(0);
  void* data = nullptr;
  auto rejected = publisher.emit(mismatched_metadata, make_counting_tensor(destroyed, &data, 73U));

  // Key assertion: the stable semantic error wins and no finite Tensor reservation is attempted.
  ASSERT_FALSE(rejected);
  EXPECT_EQ(rejected.error().code, holoscan::ErrorCode::kInvalidArgument);
  EXPECT_EQ(backend_observer->reserve_calls, 0U);
  EXPECT_EQ(destroyed->load(std::memory_order_relaxed), 1);
}

// REQ: CHAN-044
TEST(ChannelSchemaPayloadTest, ManualTensorSchemaRejectsSemanticMetadataBeforeReservation) {
  auto runtime = holoscan::ChannelRuntime::create();
  ASSERT_TRUE(runtime) << holoscan::runtime_error_message(runtime.error());
  const auto options = make_options(holoscan::ChannelQueuePolicy::kBlocking);
  const std::string channel_name = make_unique_channel_name();
  auto publisher =
      runtime->create_tensor_schema_publisher<DescriptorBackedImagePayload>(channel_name, options);
  auto subscriber =
      runtime->create_tensor_schema_subscriber<DescriptorBackedImagePayload>(channel_name, options);
  ASSERT_TRUE(publisher) << holoscan::runtime_error_message(publisher.error());
  ASSERT_TRUE(subscriber) << holoscan::runtime_error_message(subscriber.error());

  // Key setup: submit nondefault semantic metadata through the shared facade of a manual endpoint.
  auto rejected_destroyed = std::make_shared<std::atomic<int>>(0);
  void* rejected_data = nullptr;
  auto rejected_tensor = make_counting_tensor(rejected_destroyed, &rejected_data, 74U);
  const auto rejected_metadata =
      make_image_metadata_bytes(rejected_tensor, "manual_metadata_rejected", 123750);
  auto rejected = publisher->emit_sample(rejected_metadata,
                                         std::move(rejected_tensor),
                                         holoscan::SampleMetadata{.trace_id = 7U, .frame_id = 9U});

  // Key assertion: rejection precedes sidecar retention and does not prevent a default emit.
  ASSERT_FALSE(rejected);
  EXPECT_EQ(rejected.error().code, holoscan::ErrorCode::kInvalidArgument);
  EXPECT_EQ(rejected_destroyed->load(std::memory_order_relaxed), 1);
  auto valid_tensor = make_counting_tensor(rejected_destroyed, &rejected_data, 75U);
  const auto valid_metadata =
      make_image_metadata_bytes(valid_tensor, "manual_metadata_default", 124000);
  ASSERT_TRUE(wait_for_tensor_schema_recipients(
      publisher.value(), valid_metadata, 1U, std::chrono::seconds(3), subscriber.value()));
  auto emitted = publisher->emit(valid_metadata, std::move(valid_tensor));
  ASSERT_TRUE(emitted) << holoscan::runtime_error_message(emitted.error());
  auto received = subscriber->receive();
  ASSERT_TRUE(received) << holoscan::runtime_error_message(received.error());
  EXPECT_EQ(received->sample_metadata.trace_id, 0U);
  EXPECT_EQ(received->sample_metadata.frame_id, 0U);
  EXPECT_EQ(received->sample_metadata.flags, holoscan::SampleFlags::kNone);
}

// REQ: EXTERNAL-009
TEST(ChannelSchemaPayloadTest, DescriptorBackedTensorSchemaTerminalCloseErrorConsumesAuthority) {
  auto backend = std::make_unique<BackpressuredTensorSchemaPayloadPublisher>();
  auto* const backend_observer = backend.get();
  auto publisher = holoscan::detail::RuntimeChannelBindingAccess::bind_tensor_schema_publisher<
      DescriptorBackedImagePayload>(std::move(backend), true);

  // Key setup: the backend reports a terminal protocol error after accepting the proposed close
  // sequence, and its post-close sequence probe would report an unrelated error. The explicit
  // submit phase remains the only reliable authority evidence.
  backend_observer->closed_sequence_error = holoscan::ErrorCode::kResourceExhausted;
  auto first_close = publisher.close();

  // Key assertion: the facade consumes its authority and rejects a second close locally without
  // invoking the backend a second time.
  ASSERT_FALSE(first_close);
  EXPECT_EQ(first_close.error().code, holoscan::ErrorCode::kProtocolError);
  auto second_close = publisher.close();
  ASSERT_FALSE(second_close);
  EXPECT_EQ(second_close.error().code, holoscan::ErrorCode::kClosed);
  EXPECT_EQ(backend_observer->close_calls, 1U);
  EXPECT_EQ(backend_observer->next_sequence_calls, 1U);
}

// REQ: EXTERNAL-009
TEST(ChannelSchemaPayloadTest, DescriptorBackedTensorSchemaZeroRecipientCloseConsumesAuthority) {
  auto backend = std::make_unique<BackpressuredTensorSchemaPayloadPublisher>();
  auto* const backend_observer = backend.get();
  // Key setup: model a custom backend that successfully closes a stream with no recipients.
  backend_observer->close_recipient_count = 0U;
  auto publisher = holoscan::detail::RuntimeChannelBindingAccess::bind_tensor_schema_publisher<
      DescriptorBackedImagePayload>(std::move(backend), true);

  ASSERT_TRUE(publisher.close());
  auto second_close = publisher.close();

  // Key assertion: every successful close consumes the facade authority, including success-zero.
  ASSERT_FALSE(second_close);
  EXPECT_EQ(second_close.error().code, holoscan::ErrorCode::kClosed);
  EXPECT_EQ(backend_observer->close_calls, 1U);

  // Key assertion: every public utility observes the same latched facade closure.
  auto capture_time = publisher.make_capture_time(1);
  ASSERT_FALSE(capture_time);
  EXPECT_EQ(capture_time.error().code, holoscan::ErrorCode::kClosed);
  auto updated = publisher.update_connections();
  ASSERT_FALSE(updated);
  EXPECT_EQ(updated.error().code, holoscan::ErrorCode::kClosed);
  auto memory_options = publisher.tensor_memory_options();
  ASSERT_FALSE(memory_options);
  EXPECT_EQ(memory_options.error().code, holoscan::ErrorCode::kClosed);
  EXPECT_FALSE(publisher.has_subscribers());
}

// REQ: EXTERNAL-009
TEST(ChannelSchemaPayloadTest, DescriptorBackedTensorSchemaPreSubmitCloseErrorRemainsRetryable) {
  auto backend = std::make_unique<BackpressuredTensorSchemaPayloadPublisher>();
  auto* const backend_observer = backend.get();
  // Key setup: model a pre-submit validation rejection that leaves backend authority intact.
  backend_observer->close_error = holoscan::ErrorCode::kInvalidArgument;
  backend_observer->close_phase =
      holoscan::channel_internal::InlinePublicationPhase::kPreSubmitRejected;
  auto publisher = holoscan::detail::RuntimeChannelBindingAccess::bind_tensor_schema_publisher<
      DescriptorBackedImagePayload>(std::move(backend), true);

  auto first_close = publisher.close();
  auto second_close = publisher.close();

  // Key assertion: the facade trusts the explicit pre-submit phase and permits a retry.
  ASSERT_FALSE(first_close);
  EXPECT_EQ(first_close.error().code, holoscan::ErrorCode::kInvalidArgument);
  ASSERT_FALSE(second_close);
  EXPECT_EQ(second_close.error().code, holoscan::ErrorCode::kInvalidArgument);
  EXPECT_EQ(backend_observer->close_calls, 2U);
}

// Verifies malformed metadata is rejected before Tensor sidecar reservation, so a failed emit
// neither retains the Tensor nor consumes the only sidecar record needed by the next valid emit.
TEST(ChannelSchemaPayloadTest,
     DescriptorBackedTensorSchemaRejectsInvalidMetadataBeforeReservation) {
  //   tensor_schema_publisher --[kBlocking, depth=1]--> tensor_schema_subscriber
  auto runtime = holoscan::ChannelRuntime::create();
  ASSERT_TRUE(runtime) << holoscan::runtime_error_message(runtime.error());

  auto options = make_options(holoscan::ChannelQueuePolicy::kBlocking);
  options.max_subscriber_queue_depth = 1U;
  options.subscriber_queue_depth = 1U;
  const std::string channel_name = make_unique_channel_name();
  auto publisher =
      runtime->create_tensor_schema_publisher<DescriptorBackedImagePayload>(channel_name, options);
  ASSERT_TRUE(publisher) << holoscan::runtime_error_message(publisher.error());
  auto subscriber =
      runtime->create_tensor_schema_subscriber<DescriptorBackedImagePayload>(channel_name, options);
  ASSERT_TRUE(subscriber) << holoscan::runtime_error_message(subscriber.error());

  auto invalid_destroyed = std::make_shared<std::atomic<int>>(0);
  void* invalid_data = nullptr;
  const std::array<std::byte, 8U> invalid_metadata{};
  auto invalid_emit = publisher->emit(invalid_metadata,
                                      make_counting_tensor(invalid_destroyed, &invalid_data, 71U));
  ASSERT_FALSE(invalid_emit);
  EXPECT_EQ(invalid_emit.error().code, holoscan::ErrorCode::kCodecError);
  EXPECT_EQ(invalid_destroyed->load(std::memory_order_relaxed), 1);

  const auto mismatched_view_metadata =
      make_image_metadata_bytes(make_strided_cpu_tensor_3x2(), "mismatched_view", 123500);
  ASSERT_FALSE(mismatched_view_metadata.empty());
  auto mismatched_destroyed = std::make_shared<std::atomic<int>>(0);
  void* mismatched_data = nullptr;
  auto mismatched_emit = publisher->emit(
      mismatched_view_metadata, make_counting_tensor(mismatched_destroyed, &mismatched_data, 73U));
  ASSERT_FALSE(mismatched_emit);
  EXPECT_EQ(mismatched_emit.error().code, holoscan::ErrorCode::kInvalidArgument);
  EXPECT_EQ(mismatched_destroyed->load(std::memory_order_relaxed), 1);

  auto valid_destroyed = std::make_shared<std::atomic<int>>(0);
  void* valid_data = nullptr;
  auto valid_tensor = make_counting_tensor(valid_destroyed, &valid_data, 72U);
  const auto valid_metadata =
      make_image_metadata_bytes(valid_tensor, "valid_after_rejection", 124000);
  ASSERT_FALSE(valid_metadata.empty());
  const auto valid_metadata_view =
      std::span<const std::byte>(valid_metadata.data(), valid_metadata.size());
  ASSERT_TRUE(wait_for_tensor_schema_recipients(
      publisher.value(), valid_metadata_view, 1U, std::chrono::seconds(3), subscriber.value()));

  auto valid_emit = publisher->emit(valid_metadata_view, std::move(valid_tensor));
  ASSERT_TRUE(valid_emit) << holoscan::runtime_error_message(valid_emit.error());
  auto received = subscriber->receive();
  ASSERT_TRUE(received) << holoscan::runtime_error_message(received.error());
  EXPECT_EQ(received->tensor.data(), valid_data);
}

// REQ: EXTERNAL-010
TEST(ChannelSchemaPayloadTest,
     DescriptorSchemaReceiveCommitsSequenceOnlyAfterCompleteMaterialization) {
  using Payload = DescriptorBackedImagePayload;
  using Envelope = holoscan::channel_internal::TensorSchemaRuntimeEnvelope<Payload>;
  auto valid_destroyed = std::make_shared<std::atomic<int>>(0);
  void* valid_data = nullptr;
  auto valid_tensor = make_counting_tensor(valid_destroyed, &valid_data, 75U);
  const auto metadata = make_image_metadata_bytes(valid_tensor, "valid_lower_sequence", 125000);
  ASSERT_FALSE(metadata.empty());
  const holoscan::PayloadDescriptor descriptor =
      holoscan::payload_descriptor_from_descriptor(make_tensor_data_descriptor(valid_tensor, 1U));
  auto payload = Payload::copy_from(
      metadata, descriptor, holoscan::channel_internal::kCompatibilitySchemaEndpointGeneration);
  ASSERT_TRUE(payload) << holoscan::runtime_error_message(payload.error());
  // Key setup: expose an unmaterializable maximum sequence before a valid lower sequence through
  // one transport subscriber, making any eager sequence commit observable on the second receive.
  const std::array envelopes{
      Envelope{
          .metadata =
              holoscan::SampleMetadata{
                  .sequence = std::numeric_limits<std::uint64_t>::max(),
                  .byte_size = descriptor.byte_size,
                  .payload_kind = holoscan::PayloadKind::kDescriptorBacked,
              },
          .payload = *payload,
      },
      Envelope{
          .metadata =
              holoscan::SampleMetadata{
                  .sequence = 1U,
                  .byte_size = descriptor.byte_size,
                  .payload_kind = holoscan::PayloadKind::kDescriptorBacked,
              },
          .payload = *payload,
      },
  };
  auto transport_subscriber = std::make_unique<TwoSampleTensorSchemaPayloadSubscriber<Envelope>>(
      envelopes, std::move(valid_tensor));
  auto* const transport_probe = transport_subscriber.get();
  auto subscriber =
      holoscan::detail::RuntimeChannelBindingAccess::bind_tensor_schema_subscriber<Payload>(
          std::move(transport_subscriber), true);

  // Key assertion: failed materialization releases its claim without committing the maximum
  // sequence, so the following sequence-one sample remains valid and retains its exact backing.
  auto failed_high_sequence = subscriber.receive();
  ASSERT_FALSE(failed_high_sequence);
  EXPECT_EQ(failed_high_sequence.error().code, holoscan::ErrorCode::kNotFound);
  EXPECT_EQ(transport_probe->released_claims(), 1U);

  auto valid_received = subscriber.receive();
  ASSERT_TRUE(valid_received) << holoscan::runtime_error_message(valid_received.error());
  EXPECT_EQ(valid_received->tensor.data(), valid_data);
  valid_received->tensor = {};
  EXPECT_TRUE(wait_until([&] { return valid_destroyed->load(std::memory_order_relaxed) == 1; },
                         std::chrono::seconds(2)));
}

// REQ: EXTERNAL-010
TEST(ChannelSchemaPayloadTest,
     DescriptorSchemaFieldValidationPrecedesBackingMaterializationAndSequenceCommit) {
  using Payload = DescriptorBackedImagePayload;
  using Envelope = holoscan::channel_internal::TensorSchemaRuntimeEnvelope<Payload>;
  auto valid_destroyed = std::make_shared<std::atomic<int>>(0);
  void* valid_data = nullptr;
  auto valid_tensor = make_counting_tensor(valid_destroyed, &valid_data, 76U);
  const auto metadata = make_image_metadata_bytes(valid_tensor, "field_contract", 126000);
  ASSERT_FALSE(metadata.empty());
  const holoscan::PayloadDescriptor descriptor =
      holoscan::payload_descriptor_from_descriptor(make_tensor_data_descriptor(valid_tensor, 2U));
  auto payload = Payload::copy_from(
      metadata, descriptor, holoscan::channel_internal::kCompatibilitySchemaEndpointGeneration);
  ASSERT_TRUE(payload) << holoscan::runtime_error_message(payload.error());

  // Key setup: reject a maximum-sequence sample in the field-contract hook, then expose a valid
  // sequence-one sample through the same finite subscriber and backing.
  const std::array envelopes{
      Envelope{
          .metadata =
              holoscan::SampleMetadata{
                  .sequence = std::numeric_limits<std::uint64_t>::max(),
                  .byte_size = descriptor.byte_size,
                  .payload_kind = holoscan::PayloadKind::kDescriptorBacked,
              },
          .payload = *payload,
      },
      Envelope{
          .metadata =
              holoscan::SampleMetadata{
                  .sequence = 1U,
                  .byte_size = descriptor.byte_size,
                  .payload_kind = holoscan::PayloadKind::kDescriptorBacked,
              },
          .payload = *payload,
      },
  };
  auto transport_subscriber = std::make_unique<TwoSampleTensorSchemaPayloadSubscriber<Envelope>>(
      envelopes, std::move(valid_tensor), true);
  auto* const transport_probe = transport_subscriber.get();
  auto subscriber =
      holoscan::detail::RuntimeChannelBindingAccess::bind_tensor_schema_subscriber<Payload>(
          std::move(transport_subscriber), true);

  // Key assertion: rejection occurs before backing acquisition or sequence commit, releases the
  // local claim, and leaves the following valid sample able to materialize the exact Tensor.
  auto rejected = subscriber.receive();
  ASSERT_FALSE(rejected);
  EXPECT_EQ(rejected.error().code, holoscan::ErrorCode::kInvalidArgument);
  EXPECT_EQ(transport_probe->validation_calls(), 1U);
  EXPECT_EQ(transport_probe->acquire_calls(), 0U);
  EXPECT_EQ(transport_probe->released_claims(), 1U);

  auto accepted = subscriber.receive();
  ASSERT_TRUE(accepted) << holoscan::runtime_error_message(accepted.error());
  EXPECT_EQ(transport_probe->validation_calls(), 2U);
  EXPECT_EQ(transport_probe->acquire_calls(), 1U);
  EXPECT_EQ(accepted->tensor.data(), valid_data);
  accepted->tensor = {};
  EXPECT_TRUE(wait_until([&] { return valid_destroyed->load(std::memory_order_relaxed) == 1; },
                         std::chrono::seconds(2)));
}

// A release-callback allocation failure occurs before HoloMQ submits the sample. The adapter must
// release the unpublished sidecar claim so the finite record is immediately reusable by a later
// logical sample.
// REQ: CHAN-067
TEST(ChannelSchemaPayloadTest, DescriptorBackedTensorSchemaRollsBackReleaseRegistrationFailure) {
  //   tensor_schema_publisher --[kBlocking, depth=1]--> tensor_schema_subscriber
  auto runtime = holoscan::ChannelRuntime::create();
  ASSERT_TRUE(runtime) << holoscan::runtime_error_message(runtime.error());

  auto options = make_options(holoscan::ChannelQueuePolicy::kBlocking);
  options.max_subscriber_queue_depth = 1U;
  options.subscriber_queue_depth = 1U;
  const std::string channel_name = make_unique_channel_name();
  auto publisher =
      runtime->create_tensor_schema_publisher<DescriptorBackedImagePayload>(channel_name, options);
  ASSERT_TRUE(publisher) << holoscan::runtime_error_message(publisher.error());
  auto subscriber =
      runtime->create_tensor_schema_subscriber<DescriptorBackedImagePayload>(channel_name, options);
  ASSERT_TRUE(subscriber) << holoscan::runtime_error_message(subscriber.error());
  ASSERT_TRUE(wait_for_subscribers(publisher.value(), std::chrono::seconds(2)));

  auto failed_counter = std::make_shared<std::atomic<int>>(0);
  void* failed_data = nullptr;
  auto failed_tensor = make_counting_tensor(failed_counter, &failed_data, 81U);
  const auto failed_metadata =
      make_image_metadata_bytes(failed_tensor, "callback_registration_failure", 125000);
  ASSERT_FALSE(failed_metadata.empty());
  holoscan::expected<std::uint32_t, holoscan::Error> failed;
  {
    // Key setup: ScopedAllocationFailure injects an allocation error so the adapter must
    //   roll back the sidecar claim before returning kResourceExhausted.
    const holoscan::test::ScopedAllocationFailure fail_next_allocation{0U};
    failed = publisher->emit(failed_metadata, std::move(failed_tensor));
  }
  ASSERT_FALSE(failed);
  EXPECT_EQ(failed.error().code, holoscan::ErrorCode::kResourceExhausted);
  EXPECT_EQ(failed_counter->load(std::memory_order_relaxed), 1);

  auto retry_counter = std::make_shared<std::atomic<int>>(0);
  void* retry_data = nullptr;
  auto retry_tensor = make_counting_tensor(retry_counter, &retry_data, 82U);
  const auto retry_metadata =
      make_image_metadata_bytes(retry_tensor, "after_callback_registration_failure", 126000);
  ASSERT_FALSE(retry_metadata.empty());
  auto retried = publisher->emit(retry_metadata, std::move(retry_tensor));
  ASSERT_TRUE(retried) << holoscan::runtime_error_message(retried.error());
  auto received = subscriber->receive();
  ASSERT_TRUE(received) << holoscan::runtime_error_message(received.error());
  // Key assertion: retry resolves successfully, confirming rollback left the sidecar reusable.
  EXPECT_EQ(received->tensor.data(), retry_data);
  received->tensor = holoscan::Tensor{};
  EXPECT_EQ(retry_counter->load(std::memory_order_relaxed), 1);
}

// Verifies descriptor-backed schema fanout reuses the Tensor sidecar fanout lifetime contract:
// every recipient materializes the same Tensor pointer, and storage is freed only after all
// recipients drop their resolved handles.
TEST(ChannelSchemaPayloadTest, DescriptorBackedTensorSchemaFanoutKeepsTensorAlive) {
  //   tensor_schema_publisher --[kBlocking, recipients=2]--> subscriber_a
  //                                                      --> subscriber_b
  //   Same Tensor sidecar shared across both; storage freed only after both drop handles.
  auto runtime = holoscan::ChannelRuntime::create();
  ASSERT_TRUE(runtime) << holoscan::runtime_error_message(runtime.error());

  auto destroyed_counter = std::make_shared<std::atomic<int>>(0);
  void* expected_data = nullptr;
  auto tensor = make_counting_tensor(destroyed_counter, &expected_data, 22U);
  const auto metadata = make_image_metadata_bytes(tensor, "fanout_camera", 223000);
  ASSERT_FALSE(metadata.empty());
  const auto metadata_view = std::span<const std::byte>(metadata.data(), metadata.size());

  const auto options = make_options(holoscan::ChannelQueuePolicy::kBlocking, 2U);
  const std::string channel_name = make_unique_channel_name();
  auto publisher =
      runtime->create_tensor_schema_publisher<DescriptorBackedImagePayload>(channel_name, options);
  ASSERT_TRUE(publisher) << holoscan::runtime_error_message(publisher.error());
  auto subscriber_a =
      runtime->create_tensor_schema_subscriber<DescriptorBackedImagePayload>(channel_name, options);
  ASSERT_TRUE(subscriber_a) << holoscan::runtime_error_message(subscriber_a.error());
  auto subscriber_b =
      runtime->create_tensor_schema_subscriber<DescriptorBackedImagePayload>(channel_name, options);
  ASSERT_TRUE(subscriber_b) << holoscan::runtime_error_message(subscriber_b.error());
  ASSERT_TRUE(wait_for_tensor_schema_recipients(publisher.value(),
                                                metadata_view,
                                                2U,
                                                std::chrono::seconds(3),
                                                subscriber_a.value(),
                                                subscriber_b.value()));

  auto emitted = publisher->emit(metadata_view, std::move(tensor));
  ASSERT_TRUE(emitted) << holoscan::runtime_error_message(emitted.error());
  ASSERT_EQ(emitted.value(), 2U);

  auto received_a = subscriber_a->receive();
  ASSERT_TRUE(received_a) << holoscan::runtime_error_message(received_a.error());
  auto sample_a = std::move(received_a).value();
  auto received_b = subscriber_b->receive();
  ASSERT_TRUE(received_b) << holoscan::runtime_error_message(received_b.error());
  auto sample_b = std::move(received_b).value();
  EXPECT_EQ(sample_a.tensor.data(), expected_data);
  EXPECT_EQ(sample_b.tensor.data(), expected_data);
  EXPECT_EQ(destroyed_counter->load(std::memory_order_relaxed), 0);

  sample_a.tensor = holoscan::Tensor{};
  EXPECT_EQ(destroyed_counter->load(std::memory_order_relaxed), 0);
  sample_b.tensor = holoscan::Tensor{};
  EXPECT_EQ(destroyed_counter->load(std::memory_order_relaxed), 1);
}

// Verifies descriptor-backed Image metadata can be paired with a real HoloMQ BufferHandle and
// received as a read-only Tensor without resolving a same-process sidecar record.
// REQ: CHAN-052
TEST(ChannelSchemaPayloadTest, DescriptorBackedImageBufferHandleMaterializesImportedTensor) {
  constexpr std::uint64_t kUnboundAuthoringGeneration = 37U;
  holoscan::test::skip_without_cuda_device();
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  ASSERT_EQ(cudaFree(nullptr), cudaSuccess);
  auto fixture = make_holomq_pinned_host_pool_fixture();
  ASSERT_NE(fixture, nullptr);

  auto buffer_or = fixture->pool.acquire();
  ASSERT_TRUE(buffer_or.has_value());
  // NOLINTNEXTLINE(bugprone-unchecked-optional-access): guarded by ASSERT_TRUE above.
  holomq::Buffer buffer = std::move(*buffer_or);
  write_host_pattern(buffer.ptr(), kHoloMQSchemaTensorBufferBytes, kHoloMQSchemaTensorPatternSeed);
  const auto handle = buffer.export_handle_unsynchronized();
  ASSERT_TRUE(handle.has_value());

  const std::array<int64_t, 1> shape{
      static_cast<int64_t>(kHoloMQSchemaTensorBufferBytes / sizeof(std::uint32_t))};
  auto source_tensor = holoscan::make_tensor(shape,
                                             DLDataType{kDLUInt, 32, 1},
                                             std::nullopt,
                                             holoscan::MemoryStorageType::kHost,
                                             buffer.ptr());
  ASSERT_TRUE(source_tensor) << holoscan::runtime_error_message(source_tensor.error());
  const auto metadata =
      make_image_metadata_bytes(source_tensor.value(), "buffer_handle_image", 923000);
  ASSERT_FALSE(metadata.empty());

  const holoscan::PayloadDescriptor payload_descriptor{
      .payload_kind = holoscan::ChannelPayloadKind::kBufferHandle,
      .schema_id = holoscan::schema_identity<holoscan::schema::Tensor>().family_id,
      .sequence = 94U,
      .byte_size = kHoloMQSchemaTensorBufferBytes,
      // NOLINTNEXTLINE(bugprone-unchecked-optional-access): guarded by ASSERT_TRUE above.
      .buffer = holoscan::channel_internal::make_holomq_payload_reference(*handle)};
  auto payload = DescriptorBackedImagePayload::copy_from(
      std::span<const std::byte>(metadata.data(), metadata.size()),
      payload_descriptor,
      kUnboundAuthoringGeneration);
  ASSERT_TRUE(payload) << holoscan::runtime_error_message(payload.error());

  auto runtime = holoscan::ChannelRuntime::create();
  ASSERT_TRUE(runtime) << holoscan::runtime_error_message(runtime.error());
  const auto options = make_options(holoscan::ChannelQueuePolicy::kBlocking);
  const std::string channel_name = make_unique_channel_name();
  auto publisher =
      runtime->create_tensor_schema_publisher<DescriptorBackedImagePayload>(channel_name, options);
  ASSERT_TRUE(publisher) << holoscan::runtime_error_message(publisher.error());
  auto subscriber =
      runtime->create_tensor_schema_subscriber<DescriptorBackedImagePayload>(channel_name, options);
  ASSERT_TRUE(subscriber) << holoscan::runtime_error_message(subscriber.error());

  const DescriptorBackedImagePayload payload_value = std::move(payload).value();
  // HoloMQ subscriber discovery can lag under rapid repeated test create/destroy cycles. Probe
  // actual payload delivery, not just the publisher's connection count, before measuring the real
  // descriptor-backed materialization behavior below.
  ASSERT_TRUE(wait_for_tensor_schema_payload_recipients(
      publisher.value(), 1U, payload_value, std::chrono::seconds(2), subscriber.value()));
  auto published = publisher->emit_payload(payload_value);
  ASSERT_TRUE(published) << holoscan::runtime_error_message(published.error());
  EXPECT_EQ(published.value(), 1U);

  auto received = subscriber->receive();
  ASSERT_TRUE(received) << holoscan::runtime_error_message(received.error());
  auto sample = std::move(received).value();
  EXPECT_EQ(sample.metadata.endpoint_generation,
            holoscan::channel_internal::kCompatibilitySchemaEndpointGeneration);
  EXPECT_EQ(sample.payload.payload_kind, holoscan::ChannelPayloadKind::kBufferHandle);
  EXPECT_TRUE(sample.tensor.is_read_only());
  EXPECT_EQ(sample.tensor.device().device_type, kDLCUDAHost);
  EXPECT_EQ(sample.tensor.nbytes(), static_cast<int64_t>(kHoloMQSchemaTensorBufferBytes));
  EXPECT_TRUE(verify_host_pattern(
      sample.tensor.data(), kHoloMQSchemaTensorBufferBytes, kHoloMQSchemaTensorPatternSeed));

  // The imported Tensor owns a read-only HoloMQ lease, so the producer pool slot is still checked
  // out until the imported Tensor is released.
  EXPECT_FALSE(fixture->pool.acquire().has_value());
  sample.tensor = holoscan::Tensor{};
  buffer = holomq::Buffer{};
  EXPECT_TRUE(fixture->pool.acquire().has_value());
}

// Verifies normal Image schema emit in BufferHandle mode retains its source Tensor while the
// transport sample is queued, holds that transport loan through buffer import, and releases the
// pool slot only after the imported Tensor is released.
TEST(ChannelSchemaPayloadTest,
     DescriptorBackedImageBufferHandleEmitRetainsOwnerUntilSubscriberReleasesSample) {
  holoscan::test::skip_without_cuda_device();
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  ASSERT_EQ(cudaFree(nullptr), cudaSuccess);
  auto fixture = make_holomq_pinned_host_pool_fixture();
  ASSERT_NE(fixture, nullptr);
  auto trigger_pool = make_holomq_pinned_host_pool(fixture->context);
  ASSERT_TRUE(trigger_pool.has_value());
  // NOLINTNEXTLINE(bugprone-unchecked-optional-access): guarded by ASSERT_TRUE above.
  auto trigger_buffer = trigger_pool->acquire();
  ASSERT_TRUE(trigger_buffer.has_value());

  const std::array<int64_t, 1> shape{
      static_cast<int64_t>(kHoloMQSchemaTensorBufferBytes / sizeof(std::uint32_t))};
  // NOLINTNEXTLINE(bugprone-unchecked-optional-access): guarded by ASSERT_TRUE above.
  holomq::Buffer trigger_source_buffer = std::move(*trigger_buffer);
  auto trigger_tensor = holoscan::channel_internal::make_tensor_from_holomq_buffer(
      shape, DLDataType{kDLUInt, 32, 1}, std::nullopt, std::move(trigger_source_buffer));
  ASSERT_TRUE(trigger_tensor) << holoscan::runtime_error_message(trigger_tensor.error());
  const auto trigger_metadata =
      make_image_metadata_bytes(trigger_tensor.value(), "buffer_handle_trigger", 925000);

  auto buffer = fixture->pool.acquire();
  ASSERT_TRUE(buffer.has_value());
  // NOLINTNEXTLINE(bugprone-unchecked-optional-access): guarded by ASSERT_TRUE above.
  holomq::Buffer source_buffer = std::move(*buffer);
  write_host_pattern(
      source_buffer.ptr(), kHoloMQSchemaTensorBufferBytes, kHoloMQSchemaTensorPatternSeed);
  auto tensor = holoscan::channel_internal::make_tensor_from_holomq_buffer(
      shape, DLDataType{kDLUInt, 32, 1}, std::nullopt, std::move(source_buffer));
  ASSERT_TRUE(tensor) << holoscan::runtime_error_message(tensor.error());
  const auto metadata = make_image_metadata_bytes(tensor.value(), "buffer_handle_retained", 926000);

  auto options = make_options(holoscan::ChannelQueuePolicy::kBlocking);
  options.tensor_transfer_mode = holoscan::ChannelTensorTransferMode::kBufferHandle;
  auto runtime = holoscan::ChannelRuntime::create();
  ASSERT_TRUE(runtime) << holoscan::runtime_error_message(runtime.error());
  const std::string channel_name = make_unique_channel_name();
  auto publisher =
      runtime->create_tensor_schema_publisher<DescriptorBackedImagePayload>(channel_name, options);
  ASSERT_TRUE(publisher) << holoscan::runtime_error_message(publisher.error());
  auto subscriber =
      runtime->create_tensor_schema_subscriber<DescriptorBackedImagePayload>(channel_name, options);
  ASSERT_TRUE(subscriber) << holoscan::runtime_error_message(subscriber.error());
  ASSERT_TRUE(wait_for_subscribers(publisher.value(), std::chrono::seconds(2)));

  auto emitted = publisher->emit(metadata, std::move(tensor).value());
  ASSERT_TRUE(emitted) << holoscan::runtime_error_message(emitted.error());
  EXPECT_FALSE(fixture->pool.acquire().has_value());

  auto received = subscriber->receive();
  ASSERT_TRUE(received) << holoscan::runtime_error_message(received.error());
  EXPECT_TRUE(received->tensor.is_read_only());
  EXPECT_TRUE(verify_host_pattern(
      received->tensor.data(), kHoloMQSchemaTensorBufferBytes, kHoloMQSchemaTensorPatternSeed));
  EXPECT_FALSE(fixture->pool.acquire().has_value());
  received->tensor = holoscan::Tensor{};
  auto trigger_emitted = publisher->emit(trigger_metadata, std::move(trigger_tensor).value());
  ASSERT_TRUE(trigger_emitted) << holoscan::runtime_error_message(trigger_emitted.error());

  std::optional<holomq::Buffer> reused;
  EXPECT_TRUE(
      wait_until([&fixture, &reused]() { return try_acquire_buffer(fixture->pool, reused); },
                 std::chrono::seconds(2)));
}

// Verifies normal Image BufferHandle publication preserves asynchronous producer readiness through
// materialization and defers pool reuse until explicit consumer-stream work completes.
// REQ: CHAN-056
TEST(ChannelSchemaPayloadTest, DescriptorBackedImageBufferHandleOrdersProducerAndConsumerStreams) {
#if defined(_WIN32)
  GTEST_SKIP() << "Windows device-pool buffer import requires native VMM handle exchange";
#else
  holoscan::test::skip_without_cuda_device();
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  ASSERT_EQ(cudaFree(nullptr), cudaSuccess);
  auto fixture = make_holomq_device_pool_fixture();
  ASSERT_NE(fixture, nullptr);
  auto trigger_pool = fixture->context.create_device_buffer_pool(kHoloMQSchemaTensorBufferBytes,
                                                                 kHoloMQSchemaTensorBufferCount);
  ASSERT_TRUE(trigger_pool.has_value());
  auto trigger_buffer = trigger_pool->acquire();
  ASSERT_TRUE(trigger_buffer.has_value());
  // NOLINTNEXTLINE(bugprone-unchecked-optional-access): guarded by ASSERT_TRUE above.
  holomq::Buffer trigger_source_buffer = std::move(*trigger_buffer);
  const std::array<int64_t, 1> shape{
      static_cast<int64_t>(kHoloMQSchemaTensorBufferBytes / sizeof(std::uint32_t))};
  auto trigger_tensor = holoscan::channel_internal::make_tensor_from_holomq_buffer(
      shape, DLDataType{kDLUInt, 32, 1}, std::nullopt, std::move(trigger_source_buffer));
  ASSERT_TRUE(trigger_tensor) << holoscan::runtime_error_message(trigger_tensor.error());
  const auto trigger_metadata =
      make_image_metadata_bytes(trigger_tensor.value(), "buffer_handle_stream_trigger", 928000);

  holoscan::test::UniqueCudaStream producer_stream;
  ASSERT_EQ(holoscan::test::create_non_blocking_cuda_stream(producer_stream), cudaSuccess);
  holoscan::test::UniqueCudaStream consumer_stream;
  ASSERT_EQ(holoscan::test::create_non_blocking_cuda_stream(consumer_stream), cudaSuccess);

  holoscan::test::BlockingHostState producer_state;
  ASSERT_EQ(cudaLaunchHostFunc(
                producer_stream.get(), holoscan::test::blocking_host_callback, &producer_state),
            cudaSuccess);
  holoscan::test::BlockingHostReleaseGuard producer_guard(producer_state);
  ASSERT_TRUE(holoscan::test::wait_until_started(producer_state));

  auto buffer = fixture->pool.acquire();
  ASSERT_TRUE(buffer.has_value());
  // NOLINTNEXTLINE(bugprone-unchecked-optional-access): guarded by ASSERT_TRUE above.
  holomq::Buffer source_buffer = std::move(*buffer);
  auto tensor = holoscan::channel_internal::make_tensor_from_holomq_buffer(
      shape, DLDataType{kDLUInt, 32, 1}, std::nullopt, std::move(source_buffer));
  ASSERT_TRUE(tensor) << holoscan::runtime_error_message(tensor.error());
  auto tensor_data = tensor->mutable_data();
  ASSERT_TRUE(tensor_data) << holoscan::runtime_error_message(tensor_data.error());
  constexpr std::uint8_t kPattern = 0xa5U;
  ASSERT_EQ(cudaMemsetAsync(
                *tensor_data, kPattern, kHoloMQSchemaTensorBufferBytes, producer_stream.get()),
            cudaSuccess);
  ASSERT_TRUE(tensor->set_readiness_stream(producer_stream.get()));
  const auto metadata =
      make_image_metadata_bytes(tensor.value(), "buffer_handle_stream_ordered", 927000);

  auto options = make_options(holoscan::ChannelQueuePolicy::kBlocking);
  options.tensor_transfer_mode = holoscan::ChannelTensorTransferMode::kBufferHandle;
  auto runtime = holoscan::ChannelRuntime::create();
  ASSERT_TRUE(runtime) << holoscan::runtime_error_message(runtime.error());
  const std::string channel_name = make_unique_channel_name();
  auto publisher =
      runtime->create_tensor_schema_publisher<DescriptorBackedImagePayload>(channel_name, options);
  ASSERT_TRUE(publisher) << holoscan::runtime_error_message(publisher.error());
  auto subscriber =
      runtime->create_tensor_schema_subscriber<DescriptorBackedImagePayload>(channel_name, options);
  ASSERT_TRUE(subscriber) << holoscan::runtime_error_message(subscriber.error());
  ASSERT_TRUE(wait_for_subscribers(publisher.value(), std::chrono::seconds(2)));

  auto emitted = publisher->emit(metadata, std::move(tensor).value());
  ASSERT_TRUE(emitted) << holoscan::runtime_error_message(emitted.error());
  auto received = subscriber->receive();
  ASSERT_TRUE(received) << holoscan::runtime_error_message(received.error());
  auto sample = std::move(received).value();
  EXPECT_TRUE(sample.tensor.is_read_only());
  EXPECT_TRUE(sample.tensor.has_readiness_stream_contract());
  auto synchronized = sample.tensor.synchronize_for_consumer_stream(consumer_stream.get());
  ASSERT_TRUE(synchronized) << holoscan::runtime_error_message(synchronized.error());

  void* raw_host = nullptr;
  ASSERT_EQ(cudaMallocHost(&raw_host, kHoloMQSchemaTensorBufferBytes), cudaSuccess);
  const std::unique_ptr<std::uint8_t, holoscan::test::CudaPinnedHostDeleter> host(
      static_cast<std::uint8_t*>(raw_host));
  ASSERT_EQ(cudaMemcpyAsync(host.get(),
                            sample.tensor.data(),
                            kHoloMQSchemaTensorBufferBytes,
                            cudaMemcpyDeviceToHost,
                            consumer_stream.get()),
            cudaSuccess);

  holoscan::test::BlockingHostState consumer_state;
  ASSERT_EQ(cudaLaunchHostFunc(
                consumer_stream.get(), holoscan::test::blocking_host_callback, &consumer_state),
            cudaSuccess);
  holoscan::test::BlockingHostReleaseGuard consumer_guard(consumer_state);
  ASSERT_TRUE(sample.tensor.set_deallocation_stream(consumer_stream.get()));
  sample.tensor = holoscan::Tensor{};
  auto trigger_emitted = publisher->emit(trigger_metadata, std::move(trigger_tensor).value());
  ASSERT_TRUE(trigger_emitted) << holoscan::runtime_error_message(trigger_emitted.error());
  EXPECT_FALSE(fixture->pool.acquire().has_value());

  producer_guard.dismiss();
  holoscan::test::release_blocking_host(producer_state);
  ASSERT_TRUE(holoscan::test::wait_until_started(consumer_state));
  for (std::size_t i = 0; i < kHoloMQSchemaTensorBufferBytes; ++i) {
    EXPECT_EQ(host.get()[i], kPattern);
  }
  EXPECT_FALSE(fixture->pool.acquire().has_value());

  consumer_guard.dismiss();
  holoscan::test::release_blocking_host(consumer_state);
  ASSERT_EQ(cudaStreamSynchronize(consumer_stream.get()), cudaSuccess);
  std::optional<holomq::Buffer> reused;
  EXPECT_TRUE(
      wait_until([&fixture, &reused]() { return try_acquire_buffer(fixture->pool, reused); },
                 std::chrono::seconds(2)));
#endif  // defined(_WIN32)
}

// REQ: CHAN-126
// REQ: CHAN-127
// REQ: CHAN-143
TEST(ChannelSchemaPayloadTest,
     MultiTensorStagingJoinsDeviceReadinessAndPreservesHeterogeneousFields) {
  holoscan::test::skip_without_cuda_device();
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  ASSERT_EQ(cudaFree(nullptr), cudaSuccess);
  auto first_source_pool = std::make_shared<holoscan::BlockMemoryPool>(
      holoscan::MemoryStorageType::kDevice, kHoloMQSchemaTensorBufferBytes, 1U, 0);
  auto second_source_pool = std::make_shared<holoscan::BlockMemoryPool>(
      holoscan::MemoryStorageType::kDevice, kHoloMQSchemaTensorBufferBytes, 1U, 0);
  ASSERT_TRUE(first_source_pool->initialize_pool());
  ASSERT_TRUE(second_source_pool->initialize_pool());

  holoscan::test::UniqueCudaStream first_producer_stream;
  holoscan::test::UniqueCudaStream second_producer_stream;
  holoscan::test::UniqueCudaStream staging_service_stream;
  holoscan::test::UniqueCudaStream consumer_stream;
  holoscan::test::UniqueCudaStream unfenced_probe_stream;
  ASSERT_EQ(holoscan::test::create_non_blocking_cuda_stream(first_producer_stream), cudaSuccess);
  ASSERT_EQ(holoscan::test::create_non_blocking_cuda_stream(second_producer_stream), cudaSuccess);
  ASSERT_EQ(holoscan::test::create_non_blocking_cuda_stream(staging_service_stream), cudaSuccess);
  ASSERT_EQ(holoscan::test::create_non_blocking_cuda_stream(consumer_stream), cudaSuccess);
  ASSERT_EQ(holoscan::test::create_non_blocking_cuda_stream(unfenced_probe_stream), cudaSuccess);
  holoscan::test::BlockingHostState first_producer_state;
  ASSERT_EQ(cudaLaunchHostFunc(first_producer_stream.get(),
                               holoscan::test::blocking_host_callback,
                               &first_producer_state),
            cudaSuccess);
  holoscan::test::BlockingHostReleaseGuard first_producer_guard(first_producer_state);
  ASSERT_TRUE(holoscan::test::wait_until_started(first_producer_state));

  constexpr std::uint8_t kFirstPattern = 0x3cU;
  constexpr std::uint8_t kSecondPattern = 0xa7U;
  const std::array<std::int64_t, 1U> device_shape{
      static_cast<std::int64_t>(kHoloMQSchemaTensorBufferBytes)};
  auto first_tensor = holoscan::make_tensor(device_shape,
                                            DLDataType{.code = kDLUInt, .bits = 8U, .lanes = 1U},
                                            std::nullopt,
                                            holoscan::MemoryStorageType::kDevice,
                                            first_source_pool,
                                            first_producer_stream.get());
  auto second_tensor = holoscan::make_tensor(device_shape,
                                             DLDataType{.code = kDLUInt, .bits = 8U, .lanes = 1U},
                                             std::nullopt,
                                             holoscan::MemoryStorageType::kDevice,
                                             second_source_pool,
                                             second_producer_stream.get());
  ASSERT_TRUE(first_tensor);
  ASSERT_TRUE(second_tensor);
  auto first_data = first_tensor->mutable_data();
  auto second_data = second_tensor->mutable_data();
  ASSERT_TRUE(first_data);
  ASSERT_TRUE(second_data);
  ASSERT_EQ(
      cudaMemsetAsync(
          *first_data, kFirstPattern, kHoloMQSchemaTensorBufferBytes, first_producer_stream.get()),
      cudaSuccess);
  ASSERT_EQ(cudaMemsetAsync(*second_data,
                            kSecondPattern,
                            kHoloMQSchemaTensorBufferBytes,
                            second_producer_stream.get()),
            cudaSuccess);
  ASSERT_TRUE(first_tensor->set_readiness_stream(first_producer_stream.get()));
  ASSERT_TRUE(second_tensor->set_readiness_stream(second_producer_stream.get()));
  auto destroyed = std::make_shared<std::atomic<int>>(0);
  void* host_data{};
  const holoscan::Tensor host_tensor = make_counting_tensor(destroyed, &host_data, 0x51U);

  constexpr std::size_t kDescriptorOffset =
      offsetof(MultiTensorStagingEnvelope, payload) +
      offsetof(MultiTensorStagingPayload, descriptor) +
      offsetof(MultiTensorStagingPayload::descriptor_carriage_type, descriptors);
  const std::array descriptor_offsets{
      kDescriptorOffset,
      kDescriptorOffset + sizeof(holoscan::PayloadDescriptor),
      kDescriptorOffset + 2U * sizeof(holoscan::PayloadDescriptor),
  };
  constexpr DLDataType kUInt8{.code = kDLUInt, .bits = 8U, .lanes = 1U};
  const std::array staging{
      holoscan::channel_internal::TensorSchemaStagingOptions{
          .max_byte_span = kHoloMQSchemaTensorBufferBytes,
          .slot_count = 2U,
          .dtype = kUInt8,
          .rank = 1U,
          .memory_kind = holoscan::MemoryKind::kCudaDevice,
          .device = holoscan::DeviceId{0},
          .foreign_emit_policy = holoscan::InterfaceTensorEmitPolicy::kCopyIfNeeded,
      },
      holoscan::channel_internal::TensorSchemaStagingOptions{
          .max_byte_span = 6U,
          .slot_count = 2U,
          .dtype = kUInt8,
          .rank = 2U,
          .memory_kind = holoscan::MemoryKind::kHost,
          .device = {},
          .foreign_emit_policy = holoscan::InterfaceTensorEmitPolicy::kCopyIfNeeded,
      },
      holoscan::channel_internal::TensorSchemaStagingOptions{
          .max_byte_span = kHoloMQSchemaTensorBufferBytes,
          .slot_count = 2U,
          .dtype = kUInt8,
          .rank = 1U,
          .memory_kind = holoscan::MemoryKind::kCudaDevice,
          .device = holoscan::DeviceId{0},
          .foreign_emit_policy = holoscan::InterfaceTensorEmitPolicy::kCopyIfNeeded,
      },
  };
  auto options = make_options(holoscan::ChannelQueuePolicy::kBlocking);
  options.tensor_transfer_mode = holoscan::ChannelTensorTransferMode::kBufferHandle;
  auto runtime = holoscan::ChannelRuntime::create();
  ASSERT_TRUE(runtime);
  const std::string channel_name = make_unique_channel_name();
  auto publisher = holoscan::detail::RuntimeChannelBindingAccess::create_tensor_schema_publisher(
      *runtime,
      channel_name,
      sizeof(MultiTensorStagingEnvelope),
      descriptor_offsets,
      options,
      staging,
      staging_service_stream.get());
  auto subscriber = holoscan::detail::RuntimeChannelBindingAccess::create_tensor_schema_subscriber(
      *runtime, channel_name, sizeof(MultiTensorStagingEnvelope), 3U, options);
  ASSERT_TRUE(publisher);
  ASSERT_TRUE(subscriber);
  ASSERT_TRUE(wait_for_subscribers(**publisher, std::chrono::seconds(2)));

  // Key setup: stage two CUDA fields produced on distinct streams around one ordinary host field;
  // the first producer remains blocked while the second can finish independently.
  const std::array tensors{*first_tensor, host_tensor, *second_tensor};
  auto direct_only = (*publisher)->reserve_tensors(tensors, true);
  // Key assertion: one non-exportable field rejects an all-direct transaction before staging.
  ASSERT_FALSE(direct_only);
  // Cold caller-stream registration reserves retirement metadata. Allocation-free
  // reuse of SDK stream registrations is qualified separately by the warmed tests.
  auto reservation = (*publisher)->reserve_tensors(tensors);
  ASSERT_TRUE(reservation) << holoscan::runtime_error_message(reservation.error());
  ASSERT_EQ(reservation->field_count, tensors.size());
  // The runtime-supplied service stream, rather than either producer stream, owns both staged
  // copies and remains ordered behind the deliberately blocked first producer.
  EXPECT_EQ(cudaStreamQuery(staging_service_stream.get()), cudaErrorNotReady);
  MultiTensorStagingEnvelope sent{};
  for (std::size_t index = 0U; index < tensors.size(); ++index) {
    auto* field = reservation->field_at(index);
    ASSERT_NE(field, nullptr);
    field->descriptor.schema_id = holoscan::schema_identity<holoscan::schema::Tensor>().family_id;
    *sent.payload.descriptor_at(index) = field->descriptor;
  }
  const auto sent_bytes = std::as_bytes(std::span<const MultiTensorStagingEnvelope, 1U>(&sent, 1U));
  auto published = (*publisher)->publish_payload(sent_bytes, std::move(*reservation));
  ASSERT_TRUE(published) << holoscan::runtime_error_message(published.error());

  MultiTensorStagingEnvelope received{};
  auto received_loan = (*subscriber)
                           ->receive_payload(std::as_writable_bytes(
                               std::span<MultiTensorStagingEnvelope, 1U>(&received, 1U)));
  ASSERT_TRUE(received_loan) << holoscan::runtime_error_message(received_loan.error());

  const holoscan::TensorViewMetadata device_metadata{
      .rank = 1U,
      .dtype = kUInt8,
      .device = DLDevice{.device_type = kDLCUDA, .device_id = 0},
      .has_explicit_byte_strides = false,
      .byte_size = kHoloMQSchemaTensorBufferBytes,
      .shape = {static_cast<std::int64_t>(kHoloMQSchemaTensorBufferBytes)},
  };
  const holoscan::TensorViewMetadata host_metadata{
      .rank = 2U,
      .dtype = kUInt8,
      .device = DLDevice{.device_type = kDLCPU, .device_id = 0},
      .has_explicit_byte_strides = true,
      .byte_size = 6U,
      .shape = {2, 3},
      .byte_strides = {3, 1},
  };
  auto first_received =
      (*subscriber)
          ->import_buffer_handle_tensor(*received.payload.descriptor_at(0U), device_metadata, 0U);
  auto host_received =
      (*subscriber)
          ->import_buffer_handle_tensor(*received.payload.descriptor_at(1U), host_metadata, 1U);
  auto second_received =
      (*subscriber)
          ->import_buffer_handle_tensor(*received.payload.descriptor_at(2U), device_metadata, 2U);
  ASSERT_TRUE(first_received);
  ASSERT_TRUE(host_received);
  ASSERT_TRUE(second_received);

  // The public close contract is externally serialized: release the active receive guard before
  // retiring its subscriber. Moving the guard leaves the expected's stored guard inert.
  {
    auto released_loan = std::move(*received_loan);
    static_cast<void>(released_loan);
  }
  // Key close assertion: retire the complete three-field receive endpoint through the public
  // multi-field facade while the returned heterogeneous Tensor owners remain live.
  auto public_subscriber =
      holoscan::detail::RuntimeChannelBindingAccess::bind_tensor_schema_subscriber<
          MultiTensorStagingPayload>(std::move(*subscriber), false);
  EXPECT_EQ(*subscriber, nullptr);
  std::size_t close_allocations = 0U;
  holoscan::expected<void, holoscan::Error> locally_closed;
  {
    const holoscan::test::ScopedAllocationCounter allocations;
    locally_closed = public_subscriber.close();
    close_allocations = allocations.count();
  }
  ASSERT_TRUE(locally_closed) << holoscan::runtime_error_message(locally_closed.error());
  EXPECT_EQ(close_allocations, 0U);
  EXPECT_FALSE(public_subscriber.has_publishers());
  auto post_close_readiness = public_subscriber.has_samples();
  ASSERT_FALSE(post_close_readiness);
  EXPECT_EQ(post_close_readiness.error().code, holoscan::ErrorCode::kClosed);
  auto post_close_receive = public_subscriber.receive_tensors();
  ASSERT_FALSE(post_close_receive);
  EXPECT_EQ(post_close_receive.error().code, holoscan::ErrorCode::kClosed);

  auto second_synchronized =
      second_received->synchronize_for_consumer_stream(unfenced_probe_stream.get());
  ASSERT_TRUE(second_synchronized);
  EXPECT_EQ(cudaStreamQuery(unfenced_probe_stream.get()), cudaErrorNotReady);

  // Key assertion: field two independently waits for the joined copy stream; the heterogeneous
  // host field retains its planned host storage and exact bytes.
  EXPECT_EQ(host_received->device().device_type, kDLCPU);
  EXPECT_TRUE(std::equal(static_cast<const std::uint8_t*>(host_received->data()),
                         static_cast<const std::uint8_t*>(host_received->data()) + 6U,
                         static_cast<const std::uint8_t*>(host_data)));
  auto first_synchronized = first_received->synchronize_for_consumer_stream(consumer_stream.get());
  ASSERT_TRUE(first_synchronized);
  // Pinned destinations keep D2H enqueue asynchronous; pageable storage can block before the
  // producer gate below is released and deadlock this readiness test.
  void* first_raw_host = nullptr;
  ASSERT_EQ(cudaMallocHost(&first_raw_host, kHoloMQSchemaTensorBufferBytes), cudaSuccess);
  const std::unique_ptr<std::uint8_t, holoscan::test::CudaPinnedHostDeleter> first_host(
      static_cast<std::uint8_t*>(first_raw_host));
  void* second_raw_host = nullptr;
  ASSERT_EQ(cudaMallocHost(&second_raw_host, kHoloMQSchemaTensorBufferBytes), cudaSuccess);
  const std::unique_ptr<std::uint8_t, holoscan::test::CudaPinnedHostDeleter> second_host(
      static_cast<std::uint8_t*>(second_raw_host));
  ASSERT_EQ(cudaMemcpyAsync(first_host.get(),
                            first_received->data(),
                            kHoloMQSchemaTensorBufferBytes,
                            cudaMemcpyDeviceToHost,
                            consumer_stream.get()),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpyAsync(second_host.get(),
                            second_received->data(),
                            kHoloMQSchemaTensorBufferBytes,
                            cudaMemcpyDeviceToHost,
                            consumer_stream.get()),
            cudaSuccess);
  first_producer_guard.dismiss();
  holoscan::test::release_blocking_host(first_producer_state);
  ASSERT_EQ(cudaStreamSynchronize(unfenced_probe_stream.get()), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(consumer_stream.get()), cudaSuccess);
  EXPECT_TRUE(std::ranges::all_of(
      std::span<const std::uint8_t>(first_host.get(), kHoloMQSchemaTensorBufferBytes),
      [](const auto value) { return value == kFirstPattern; }));
  EXPECT_TRUE(std::ranges::all_of(
      std::span<const std::uint8_t>(second_host.get(), kHoloMQSchemaTensorBufferBytes),
      [](const auto value) { return value == kSecondPattern; }));
}

// REQ: CHAN-134
// REQ: TENSOR-STORAGE-014
TEST(ChannelSchemaPayloadTest, BorrowedServiceStreamReusesColdProducerOrderingEvent) {
  holoscan::test::skip_without_cuda_device();
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  ASSERT_EQ(cudaFree(nullptr), cudaSuccess);

  holoscan::test::UniqueCudaStream producer_stream;
  holoscan::test::UniqueCudaStream service_stream;
  ASSERT_EQ(holoscan::test::create_non_blocking_cuda_stream(producer_stream), cudaSuccess);
  ASSERT_EQ(holoscan::test::create_non_blocking_cuda_stream(service_stream), cudaSuccess);
  auto source_pool = std::make_shared<holoscan::BlockMemoryPool>(
      holoscan::MemoryStorageType::kDevice, kHoloMQSchemaTensorBufferBytes, 1U, 0);
  ASSERT_TRUE(source_pool->initialize_pool());
  const std::array<std::int64_t, 1U> shape{
      static_cast<std::int64_t>(kHoloMQSchemaTensorBufferBytes)};
  auto backing = holoscan::make_tensor(shape,
                                       DLDataType{.code = kDLUInt, .bits = 8U, .lanes = 1U},
                                       std::nullopt,
                                       holoscan::MemoryStorageType::kDevice,
                                       source_pool,
                                       producer_stream.get());
  ASSERT_TRUE(backing) << holoscan::runtime_error_message(backing.error());
  auto data = backing->mutable_data();
  ASSERT_TRUE(data) << holoscan::runtime_error_message(data.error());
  ASSERT_EQ(cudaMemsetAsync(*data, 0x5a, kHoloMQSchemaTensorBufferBytes, producer_stream.get()),
            cudaSuccess);
  const auto generic_sync_calls = std::make_shared<std::atomic<int>>(0);
  const holoscan::Tensor source = make_preallocated_ordering_tensor(
      std::move(*backing), producer_stream.get(), generic_sync_calls);

  constexpr std::array<std::size_t, 1U> kDescriptorOffsets{0U};
  constexpr std::array staging{holoscan::channel_internal::TensorSchemaStagingOptions{
      .max_byte_span = kHoloMQSchemaTensorBufferBytes,
      .slot_count = 1U,
      .dtype = DLDataType{.code = kDLUInt, .bits = 8U, .lanes = 1U},
      .rank = 1U,
      .memory_kind = holoscan::MemoryKind::kCudaDevice,
      .device = holoscan::DeviceId{0},
      .foreign_emit_policy = holoscan::InterfaceTensorEmitPolicy::kCopyIfNeeded,
  }};
  auto options = make_options(holoscan::ChannelQueuePolicy::kBlocking);
  options.tensor_transfer_mode = holoscan::ChannelTensorTransferMode::kBufferHandle;
  auto runtime = holoscan::ChannelRuntime::create();
  ASSERT_TRUE(runtime) << holoscan::runtime_error_message(runtime.error());
  auto publisher = holoscan::detail::RuntimeChannelBindingAccess::create_tensor_schema_publisher(
      *runtime,
      make_unique_channel_name(),
      sizeof(holoscan::PayloadDescriptor),
      kDescriptorOffsets,
      options,
      staging,
      service_stream.get());
  ASSERT_TRUE(publisher) << holoscan::runtime_error_message(publisher.error());

  // Key setup: reuse the sole staging slot across repeated publications whose producer and
  // compiler-owned service streams differ.
  constexpr std::size_t kRepetitions = 4U;
  for (std::size_t repetition = 0U; repetition < kRepetitions; ++repetition) {
    const std::array tensors{source};
    auto reservation = (*publisher)->reserve_tensors(tensors);
    ASSERT_TRUE(reservation) << holoscan::runtime_error_message(reservation.error());
    (*publisher)->release_tensor(std::move(*reservation));
    ASSERT_EQ(cudaStreamSynchronize(service_stream.get()), cudaSuccess);
  }

  // Key assertion: the hot path never enters the generic synchronizer that creates and destroys
  // a transient event; the staging slot's cold producer-order event handles every repetition.
  EXPECT_EQ(generic_sync_calls->load(std::memory_order_relaxed), 0);
}

// An incomplete-fanout rejection retires its unsent HoloMQ loan synchronously, but the staging
// D2D copy remains local CUDA work. The sole slot must stay backpressured until that copy
// completes. REQ: CHAN-126
TEST(ChannelSchemaPayloadTest, DeviceStagingSlotWaitsForCopyAfterIncompleteFanout) {
  holoscan::test::skip_without_cuda_device();
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  ASSERT_EQ(cudaFree(nullptr), cudaSuccess);

  holoscan::test::UniqueCudaStream producer_stream;
  ASSERT_EQ(holoscan::test::create_non_blocking_cuda_stream(producer_stream), cudaSuccess);
  holoscan::test::BlockingHostState producer_state;
  ASSERT_EQ(cudaLaunchHostFunc(
                producer_stream.get(), holoscan::test::blocking_host_callback, &producer_state),
            cudaSuccess);
  holoscan::test::BlockingHostReleaseGuard producer_guard(producer_state);
  ASSERT_TRUE(holoscan::test::wait_until_started(producer_state));

  auto source_pool = std::make_shared<holoscan::BlockMemoryPool>(
      holoscan::MemoryStorageType::kDevice, kHoloMQSchemaTensorBufferBytes, 1U, 0);
  ASSERT_TRUE(source_pool->initialize_pool());
  const std::array<std::int64_t, 1U> shape{
      static_cast<std::int64_t>(kHoloMQSchemaTensorBufferBytes)};
  auto source = holoscan::make_tensor(shape,
                                      DLDataType{.code = kDLUInt, .bits = 8U, .lanes = 1U},
                                      std::nullopt,
                                      holoscan::MemoryStorageType::kDevice,
                                      source_pool,
                                      producer_stream.get());
  ASSERT_TRUE(source) << holoscan::runtime_error_message(source.error());
  auto source_data = source->mutable_data();
  ASSERT_TRUE(source_data) << holoscan::runtime_error_message(source_data.error());
  ASSERT_EQ(
      cudaMemsetAsync(*source_data, 0x6d, kHoloMQSchemaTensorBufferBytes, producer_stream.get()),
      cudaSuccess);
  ASSERT_TRUE(source->set_readiness_stream(producer_stream.get()));

  constexpr std::array<std::size_t, 1U> kDescriptorOffsets{0U};
  constexpr std::array staging{holoscan::channel_internal::TensorSchemaStagingOptions{
      .max_byte_span = kHoloMQSchemaTensorBufferBytes,
      .slot_count = 1U,
      .dtype = DLDataType{.code = kDLUInt, .bits = 8U, .lanes = 1U},
      .rank = 1U,
      .memory_kind = holoscan::MemoryKind::kCudaDevice,
      .device = holoscan::DeviceId{0},
      .foreign_emit_policy = holoscan::InterfaceTensorEmitPolicy::kCopyIfNeeded,
  }};
  auto options = make_options(holoscan::ChannelQueuePolicy::kBlocking);
  options.tensor_transfer_mode = holoscan::ChannelTensorTransferMode::kBufferHandle;
  auto runtime = holoscan::ChannelRuntime::create();
  ASSERT_TRUE(runtime) << holoscan::runtime_error_message(runtime.error());
  auto publisher = holoscan::detail::RuntimeChannelBindingAccess::create_tensor_schema_publisher(
      *runtime,
      make_unique_channel_name(),
      sizeof(holoscan::PayloadDescriptor),
      kDescriptorOffsets,
      options,
      staging);
  ASSERT_TRUE(publisher) << holoscan::runtime_error_message(publisher.error());

  const std::array tensors{*source};
  auto first = (*publisher)->reserve_tensors(tensors);
  ASSERT_TRUE(first) << holoscan::runtime_error_message(first.error());
  std::array<std::byte, sizeof(holoscan::PayloadDescriptor)> payload{};
  auto rejected = (*publisher)->publish_payload(payload, std::move(*first));
  ASSERT_FALSE(rejected);
  EXPECT_EQ(rejected.error().code, holoscan::ErrorCode::kNotReady);

  // Key assertion: synchronous callback retirement alone cannot recycle the cold-bound slot.
  auto blocked = (*publisher)->reserve_tensors(tensors);
  ASSERT_FALSE(blocked);
  EXPECT_EQ(blocked.error().code, holoscan::ErrorCode::kBackpressured);

  producer_guard.dismiss();
  holoscan::test::release_blocking_host(producer_state);
  ASSERT_EQ(cudaStreamSynchronize(producer_stream.get()), cudaSuccess);
  auto recycled = (*publisher)->reserve_tensors(tensors);
  ASSERT_TRUE(recycled) << holoscan::runtime_error_message(recycled.error());
  (*publisher)->release_tensor(std::move(*recycled));
  ASSERT_EQ(cudaStreamSynchronize(producer_stream.get()), cudaSuccess);
}

// Device staging pools own their cold-bound buffer lifetime even when Runtime owns the copy
// stream. Pool teardown must therefore wait for any slot-local copy still in flight.
// REQ: CHAN-126
// REQ: LIFECYCLE-010
TEST(ChannelSchemaPayloadTest, DeviceStagingPoolTeardownWaitsForPendingBorrowedStreamCopy) {
  holoscan::test::skip_without_cuda_device();
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  ASSERT_EQ(cudaFree(nullptr), cudaSuccess);

  holoscan::test::UniqueCudaStream producer_stream;
  holoscan::test::UniqueCudaStream staging_stream;
  ASSERT_EQ(holoscan::test::create_non_blocking_cuda_stream(producer_stream), cudaSuccess);
  ASSERT_EQ(holoscan::test::create_non_blocking_cuda_stream(staging_stream), cudaSuccess);

  auto source_pool = std::make_shared<holoscan::BlockMemoryPool>(
      holoscan::MemoryStorageType::kDevice, kHoloMQSchemaTensorBufferBytes, 1U, 0);
  ASSERT_TRUE(source_pool->initialize_pool());
  const std::array<std::int64_t, 1U> shape{
      static_cast<std::int64_t>(kHoloMQSchemaTensorBufferBytes)};
  auto source = holoscan::make_tensor(shape,
                                      DLDataType{.code = kDLUInt, .bits = 8U, .lanes = 1U},
                                      std::nullopt,
                                      holoscan::MemoryStorageType::kDevice,
                                      source_pool,
                                      producer_stream.get());
  ASSERT_TRUE(source) << holoscan::runtime_error_message(source.error());
  auto source_data = source->mutable_data();
  ASSERT_TRUE(source_data) << holoscan::runtime_error_message(source_data.error());
  ASSERT_EQ(
      cudaMemsetAsync(*source_data, 0x43, kHoloMQSchemaTensorBufferBytes, producer_stream.get()),
      cudaSuccess);
  ASSERT_TRUE(source->set_readiness_stream(producer_stream.get()));

  holoscan::test::BlockingHostState producer_state;
  ASSERT_EQ(cudaLaunchHostFunc(
                producer_stream.get(), holoscan::test::blocking_host_callback, &producer_state),
            cudaSuccess);
  holoscan::test::BlockingHostReleaseGuard producer_guard(producer_state);
  ASSERT_TRUE(holoscan::test::wait_until_started(producer_state));

  constexpr std::array<std::size_t, 1U> kDescriptorOffsets{0U};
  constexpr std::array staging{holoscan::channel_internal::TensorSchemaStagingOptions{
      .max_byte_span = kHoloMQSchemaTensorBufferBytes,
      .slot_count = 1U,
      .dtype = DLDataType{.code = kDLUInt, .bits = 8U, .lanes = 1U},
      .rank = 1U,
      .memory_kind = holoscan::MemoryKind::kCudaDevice,
      .device = holoscan::DeviceId{0},
      .foreign_emit_policy = holoscan::InterfaceTensorEmitPolicy::kCopyIfNeeded,
  }};
  auto options = make_options(holoscan::ChannelQueuePolicy::kBlocking);
  options.tensor_transfer_mode = holoscan::ChannelTensorTransferMode::kBufferHandle;
  auto runtime = holoscan::ChannelRuntime::create();
  ASSERT_TRUE(runtime) << holoscan::runtime_error_message(runtime.error());
  auto publisher = holoscan::detail::RuntimeChannelBindingAccess::create_tensor_schema_publisher(
      *runtime,
      make_unique_channel_name(),
      sizeof(holoscan::PayloadDescriptor),
      kDescriptorOffsets,
      options,
      staging,
      staging_stream.get());
  ASSERT_TRUE(publisher) << holoscan::runtime_error_message(publisher.error());

  // Key setup: enqueue one staging copy behind the blocked producer, then release the reservation
  // while the borrowed service stream remains unable to complete the copy.
  const std::array tensors{*source};
  auto reservation = (*publisher)->reserve_tensors(tensors);
  ASSERT_TRUE(reservation) << holoscan::runtime_error_message(reservation.error());
  (*publisher)->release_tensor(std::move(*reservation));
  auto teardown =
      std::async(std::launch::async,
                 [owned_publisher = std::move(*publisher)]() mutable { owned_publisher.reset(); });

  // Key assertion: publisher teardown cannot release its staging buffer before the pending copy.
  EXPECT_EQ(teardown.wait_for(std::chrono::milliseconds{50}), std::future_status::timeout);
  producer_guard.dismiss();
  holoscan::test::release_blocking_host(producer_state);
  EXPECT_EQ(teardown.wait_for(std::chrono::seconds{2}), std::future_status::ready);
  teardown.get();
}

using StagingCompletionTestCase =
    holoscan::channel_internal::TensorPublisherTestAccess::StagingCompletionTestCase;

// Exercises the actual staging pool for DeviceStagingSlotWaitsForExportGenerationAfterCopyCompletes
// and its failure-cleanup controls; the gate isolates export readiness after the payload copy.
void exercise_device_staging_retirement(const StagingCompletionTestCase test_case) {
  holoscan::test::skip_without_cuda_device();
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  ASSERT_EQ(cudaFree(nullptr), cudaSuccess);
  holoscan::test::UniqueCudaStream stream;
  ASSERT_EQ(holoscan::test::create_non_blocking_cuda_stream(stream), cudaSuccess);

  auto source_pool = std::make_shared<holoscan::BlockMemoryPool>(
      holoscan::MemoryStorageType::kDevice, kHoloMQSchemaTensorBufferBytes, 1U, 0);
  ASSERT_TRUE(source_pool->initialize_pool());
  const std::array<std::int64_t, 1U> shape{
      static_cast<std::int64_t>(kHoloMQSchemaTensorBufferBytes)};
  auto source = holoscan::make_tensor(shape,
                                      DLDataType{.code = kDLUInt, .bits = 8U, .lanes = 1U},
                                      std::nullopt,
                                      holoscan::MemoryStorageType::kDevice,
                                      source_pool,
                                      stream.get());
  ASSERT_TRUE(source) << holoscan::runtime_error_message(source.error());
  auto data = source->mutable_data();
  ASSERT_TRUE(data) << holoscan::runtime_error_message(data.error());
  ASSERT_EQ(cudaMemsetAsync(*data, 0x49, kHoloMQSchemaTensorBufferBytes, stream.get()),
            cudaSuccess);
  ASSERT_TRUE(source->set_readiness_stream(stream.get()));

  struct Gate {
    std::mutex mutex;
    std::condition_variable condition;
    bool entered{};
    bool released{};
    bool expired{};

    static void CUDART_CB wait(void* state) {
      auto& gate = *static_cast<Gate*>(state);
      std::unique_lock lock(gate.mutex);
      gate.entered = true;
      gate.condition.notify_all();
      if (!gate.condition.wait_for(
              lock, std::chrono::seconds{2}, [&gate] { return gate.released; })) {
        gate.expired = true;
      }
    }

    static bool hold_after_copy(void* state, cudaStream_t copy_stream) noexcept {
      auto& gate = *static_cast<Gate*>(state);
      if (cudaStreamSynchronize(copy_stream) != cudaSuccess ||
          cudaLaunchHostFunc(copy_stream, &Gate::wait, state) != cudaSuccess) {
        return false;
      }
      std::unique_lock lock(gate.mutex);
      return gate.condition.wait_for(
          lock, std::chrono::seconds{2}, [&gate] { return gate.entered; });
    }

    static void release(void* state) noexcept {
      auto& gate = *static_cast<Gate*>(state);
      const std::lock_guard lock(gate.mutex);
      gate.released = true;
      gate.condition.notify_all();
    }

    ~Gate() { release(this); }
  };
  const auto gate = std::make_shared<Gate>();

  auto runtime = holoscan::ChannelRuntime::create();
  ASSERT_TRUE(runtime) << holoscan::runtime_error_message(runtime.error());
  const holoscan::channel_internal::TensorSchemaStagingOptions options{
      .max_byte_span = kHoloMQSchemaTensorBufferBytes,
      .slot_count = 1U,
      .dtype = DLDataType{.code = kDLUInt, .bits = 8U, .lanes = 1U},
      .rank = 1U,
      .memory_kind = holoscan::MemoryKind::kCudaDevice,
      .device = holoscan::DeviceId{0},
      .foreign_emit_policy = holoscan::InterfaceTensorEmitPolicy::kCopyIfNeeded,
  };
  // Key setup: the real pool copies first, then a native gate holds only subsequent export work.
  const auto observed =
      holoscan::channel_internal::TensorPublisherTestAccess::probe_device_staging_retirement(
          *runtime,
          std::move(*source),
          options,
          stream.get(),
          {gate, &Gate::hold_after_copy, &Gate::release},
          test_case);
  ASSERT_TRUE(observed) << holoscan::runtime_error_message(observed.error());
  {
    const std::lock_guard lock(gate->mutex);
    EXPECT_TRUE(gate->entered);
    EXPECT_FALSE(gate->expired);
  }
  // Key assertion: real completion permits reuse; pending or unproven work retains the slot.
  EXPECT_TRUE(observed->reused_after_completion);
  if (test_case == StagingCompletionTestCase::kProvenCompletion) {
    EXPECT_TRUE(observed->reused_before_completion);
    EXPECT_FALSE(observed->held_error.has_value());
    EXPECT_FALSE(observed->quarantined);
  } else {
    // Only the generation write remains pending, or cleanup could not prove completion.
    EXPECT_FALSE(observed->reused_before_completion);
    EXPECT_EQ(observed->held_error, holoscan::ErrorCode::kBackpressured);
  }
  if (test_case != StagingCompletionTestCase::kExportReadiness) {
    if (test_case != StagingCompletionTestCase::kProvenCompletion) {
      // Key assertion: unproven cleanup preserves both the source and the complete pool claim.
      EXPECT_TRUE(observed->quarantined);
      EXPECT_TRUE(observed->source_retained);
      EXPECT_TRUE(observed->claim_retained);
    }
    EXPECT_EQ(source_pool->stats().available, 1U);
  }
}

// A completed copy does not prove completion of the later export-generation write.
// REQ: CHAN-181
TEST(ChannelSchemaPayloadTest, DeviceStagingSlotWaitsForExportGenerationAfterCopyCompletes) {
  exercise_device_staging_retirement(StagingCompletionTestCase::kExportReadiness);
}

// Injected cleanup-result coverage, not a CUDA driver-error injection. The same transition must
// retain the source before native export registration and after a generation write was queued.
// REQ: CHAN-181
TEST(ChannelSchemaPayloadTest, DeviceStagingCompletionFailureRetainsSourceAndClaim) {
  for (const auto test_case : {StagingCompletionTestCase::kUnprovenBeforeExport,
                               StagingCompletionTestCase::kUnprovenAfterExport}) {
    SCOPED_TRACE(static_cast<int>(test_case));
    exercise_device_staging_retirement(test_case);
  }
}

// Proven fallback completion permits both the source and staging claim to be released.
//
// REQ: CHAN-181
TEST(ChannelSchemaPayloadTest, DeviceStagingCompletionCleanupReleasesSourceAndClaim) {
  exercise_device_staging_retirement(StagingCompletionTestCase::kProvenCompletion);
}

// Pinned-host schema staging only accepts pinned-host source values and completes synchronously;
// a CUDA service stream would be unused and indicates a misrouted Runtime binding.
// REQ: CHAN-126
// REQ: CHAN-134
TEST(ChannelSchemaPayloadTest, PinnedHostStagingRejectsCudaServiceStream) {
  holoscan::test::skip_without_cuda_device();
  int device_ordinal = -1;
  ASSERT_EQ(cudaGetDevice(&device_ordinal), cudaSuccess);
  holoscan::test::UniqueCudaStream staging_stream;
  ASSERT_EQ(holoscan::test::create_non_blocking_cuda_stream(staging_stream), cudaSuccess);

  constexpr std::array<std::size_t, 1U> kDescriptorOffsets{0U};
  const std::array staging{holoscan::channel_internal::TensorSchemaStagingOptions{
      .max_byte_span = kHoloMQSchemaTensorBufferBytes,
      .slot_count = 1U,
      .dtype = DLDataType{.code = kDLUInt, .bits = 8U, .lanes = 1U},
      .rank = 1U,
      .memory_kind = holoscan::MemoryKind::kPinnedHost,
      .device = holoscan::DeviceId{device_ordinal},
      .foreign_emit_policy = holoscan::InterfaceTensorEmitPolicy::kCopyIfNeeded,
  }};
  auto options = make_options(holoscan::ChannelQueuePolicy::kBlocking);
  options.tensor_transfer_mode = holoscan::ChannelTensorTransferMode::kBufferHandle;
  auto runtime = holoscan::ChannelRuntime::create();
  ASSERT_TRUE(runtime) << holoscan::runtime_error_message(runtime.error());

  // Key setup: bind a CUDA stream to an endpoint whose only staging pool is pinned host memory.
  auto publisher = holoscan::detail::RuntimeChannelBindingAccess::create_tensor_schema_publisher(
      *runtime,
      make_unique_channel_name(),
      sizeof(holoscan::PayloadDescriptor),
      kDescriptorOffsets,
      options,
      staging,
      staging_stream.get());

  // Key assertion: endpoint construction rejects the unused and semantically invalid binding.
  ASSERT_FALSE(publisher);
  EXPECT_EQ(publisher.error().code, holoscan::ErrorCode::kInvalidArgument);
}

// REQ: CHAN-126
TEST(ChannelSchemaPayloadTest, MultiTensorReservationHotPathDoesNotAllocateAfterWarmup) {
  auto runtime = holoscan::ChannelRuntime::create();
  ASSERT_TRUE(runtime) << holoscan::runtime_error_message(runtime.error());
  auto options = make_options(holoscan::ChannelQueuePolicy::kBlocking);
  options.tensor_transfer_mode = holoscan::ChannelTensorTransferMode::kSameProcessSidecar;
  constexpr std::size_t kDescriptorOffset =
      offsetof(MultiTensorStagingEnvelope, payload) +
      offsetof(MultiTensorStagingPayload, descriptor) +
      offsetof(MultiTensorStagingPayload::descriptor_carriage_type, descriptors);
  constexpr std::array descriptor_offsets{
      kDescriptorOffset,
      kDescriptorOffset + sizeof(holoscan::PayloadDescriptor),
      kDescriptorOffset + 2U * sizeof(holoscan::PayloadDescriptor),
  };
  const std::string channel_name = make_unique_channel_name();
  auto publisher = holoscan::detail::RuntimeChannelBindingAccess::create_tensor_schema_publisher(
      *runtime,
      channel_name,
      sizeof(MultiTensorStagingEnvelope),
      descriptor_offsets,
      options,
      std::span<const holoscan::channel_internal::TensorSchemaStagingOptions>{});
  auto subscriber = holoscan::detail::RuntimeChannelBindingAccess::create_tensor_schema_subscriber(
      *runtime, channel_name, sizeof(MultiTensorStagingEnvelope), 3U, options);
  ASSERT_TRUE(publisher) << holoscan::runtime_error_message(publisher.error());
  ASSERT_TRUE(subscriber) << holoscan::runtime_error_message(subscriber.error());
  ASSERT_TRUE(wait_for_subscribers(**publisher, std::chrono::seconds(2)));

  auto destroyed = std::make_shared<std::atomic<int>>(0);
  void* data{};
  const holoscan::Tensor tensor = make_counting_tensor(destroyed, &data, 0x6dU);
  const std::array tensors{tensor, tensor, tensor};
  const auto reserve_once = [&]() {
    auto reservation = (*publisher)->reserve_tensors(tensors);
    if (!reservation) {
      return false;
    }
    bool fields_valid = true;
    for (std::size_t index = 0U; index < tensors.size(); ++index) {
      const auto* field = reservation->field_at(index);
      if (field == nullptr ||
          field->descriptor.payload_kind != holoscan::ChannelPayloadKind::kLocalBufferDescriptor) {
        fields_valid = false;
        break;
      }
    }
    (*publisher)->release_tensor(std::move(*reservation));
    return fields_valid;
  };

  // Key setup: one complete three-field sidecar reservation primes the fixed reservation storage.
  ASSERT_TRUE(reserve_once());
  bool all_cycles_succeeded = true;
  std::size_t allocation_count = 0U;
  {
    const holoscan::test::ScopedAllocationCounter allocations;
    for (std::size_t iteration = 0U; iteration < 32U; ++iteration) {
      all_cycles_succeeded = reserve_once() && all_cycles_succeeded;
    }
    allocation_count = allocations.count();
  }

  // Key assertion: the cold-preallocated multi-field reservation path performs no host heap
  // allocation after warmup or between reservation releases.
  EXPECT_TRUE(all_cycles_succeeded);
  EXPECT_EQ(allocation_count, 0U);
}

// REQ: CHAN-126
TEST(ChannelSchemaPayloadTest, MultiTensorReservationReapRetryPreservesHotPathAndDiagnostics) {
  holoscan::test::skip_without_cuda_device();
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  ASSERT_EQ(cudaFree(nullptr), cudaSuccess);
  auto fixture = make_holomq_pinned_host_pool_fixture();
  ASSERT_NE(fixture, nullptr);
  auto source_buffer = fixture->pool.acquire();
  ASSERT_TRUE(source_buffer);
  const std::array<std::int64_t, 1U> shape{
      static_cast<std::int64_t>(kHoloMQSchemaTensorBufferBytes)};
  auto tensor = holoscan::channel_internal::make_tensor_from_holomq_buffer(
      shape,
      DLDataType{.code = kDLUInt, .bits = 8U, .lanes = 1U},
      std::nullopt,
      std::move(*source_buffer));
  ASSERT_TRUE(tensor) << holoscan::runtime_error_message(tensor.error());

  constexpr std::size_t kDescriptorOffset =
      offsetof(MultiTensorStagingEnvelope, payload) +
      offsetof(MultiTensorStagingPayload, descriptor) +
      offsetof(MultiTensorStagingPayload::descriptor_carriage_type, descriptors);
  constexpr std::array descriptor_offsets{
      kDescriptorOffset,
      kDescriptorOffset + sizeof(holoscan::PayloadDescriptor),
      kDescriptorOffset + 2U * sizeof(holoscan::PayloadDescriptor),
  };
  auto options = make_options(holoscan::ChannelQueuePolicy::kBlocking);
  options.max_subscriber_queue_depth = 1U;
  options.subscriber_queue_depth = 1U;
  options.tensor_transfer_mode = holoscan::ChannelTensorTransferMode::kBufferHandle;
  auto runtime = holoscan::ChannelRuntime::create();
  ASSERT_TRUE(runtime) << holoscan::runtime_error_message(runtime.error());
  const std::string channel_name = make_unique_channel_name();
  auto publisher = holoscan::detail::RuntimeChannelBindingAccess::create_tensor_schema_publisher(
      *runtime,
      channel_name,
      sizeof(MultiTensorStagingEnvelope),
      descriptor_offsets,
      options,
      std::span<const holoscan::channel_internal::TensorSchemaStagingOptions>{});
  auto subscriber = holoscan::detail::RuntimeChannelBindingAccess::create_tensor_schema_subscriber(
      *runtime, channel_name, sizeof(MultiTensorStagingEnvelope), 3U, options);
  ASSERT_TRUE(publisher) << holoscan::runtime_error_message(publisher.error());
  ASSERT_TRUE(subscriber) << holoscan::runtime_error_message(subscriber.error());
  ASSERT_TRUE(wait_for_subscribers(**publisher, std::chrono::seconds(2)));

  const std::array tensors{*tensor, *tensor, *tensor};
  auto pending = (*publisher)->reserve_tensors(tensors, true);
  ASSERT_TRUE(pending) << holoscan::runtime_error_message(pending.error());
  MultiTensorStagingEnvelope payload{};
  for (std::size_t index = 0U; index < tensors.size(); ++index) {
    auto* field = pending->field_at(index);
    ASSERT_NE(field, nullptr);
    field->descriptor.schema_id = holoscan::schema_identity<holoscan::schema::Tensor>().family_id;
    *payload.payload.descriptor_at(index) = field->descriptor;
  }
  const auto payload_bytes =
      std::as_bytes(std::span<const MultiTensorStagingEnvelope, 1U>(&payload, 1U));
  auto published = (*publisher)->publish_payload(payload_bytes, std::move(*pending));
  ASSERT_TRUE(published) << holoscan::runtime_error_message(published.error());
  {
    MultiTensorStagingEnvelope received{};
    auto returned = (*subscriber)
                        ->receive_payload(std::as_writable_bytes(
                            std::span<MultiTensorStagingEnvelope, 1U>(&received, 1U)));
    ASSERT_TRUE(returned) << holoscan::runtime_error_message(returned.error());
  }

  // Retain the two free metadata slots while the returned publication's third slot awaits the
  // publisher-loan callback that the pressure-recovery path dispatches.
  std::array<holoscan::channel_internal::TensorSchemaPayloadReservation, 2U> held{};
  for (auto& reservation : held) {
    auto reserved = (*publisher)->reserve_tensors(tensors, true);
    ASSERT_TRUE(reserved) << holoscan::runtime_error_message(reserved.error());
    reservation = std::move(*reserved);
  }

  holoscan::channel_internal::TensorSchemaPayloadReservation recovered_reservation;
  std::size_t allocation_count = 0U;
  {
    const holoscan::test::ScopedAllocationCounter allocations;
    auto recovered = (*publisher)->reserve_tensors(tensors, true);
    allocation_count = allocations.count();
    ASSERT_TRUE(recovered) << holoscan::runtime_error_message(recovered.error());
    recovered_reservation = std::move(*recovered);
  }

  // Transient pressure, callback reaping, and the successful retry are allocation-free.
  EXPECT_EQ(allocation_count, 0U);

  // All three reservation slots are now genuinely retained and no returned callback can release
  // one. The reap-and-retry sequence must fail with useful terminal context.
  auto exhausted = (*publisher)->reserve_tensors(tensors, true);
  ASSERT_FALSE(exhausted);
  EXPECT_EQ(exhausted.error().code, holoscan::ErrorCode::kResourceExhausted);
  EXPECT_EQ(exhausted.error().message,
            "Tensor schema reservation pool remains exhausted after release-callback reap retry");

  (*publisher)->release_tensor(std::move(recovered_reservation));
  for (auto& reservation : held) {
    (*publisher)->release_tensor(std::move(reservation));
  }
}

// REQ: EXTERNAL-010
TEST(ChannelSchemaPayloadTest,
     DirectExportRejectsEveryOutOfContractTensorBeforeRetainingTransportCapacity) {
  holoscan::test::skip_without_cuda_device();
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  ASSERT_EQ(cudaFree(nullptr), cudaSuccess);
  auto fixture = make_holomq_pinned_host_pool_fixture();
  ASSERT_NE(fixture, nullptr);

  // Key setup: require one contiguous pinned-host uint8 field with a finite rank-one, 32-byte
  // contract, then exercise each independently invalid physical Tensor property.
  constexpr std::array<std::size_t, 1U> kDescriptorOffsets{0U};
  const std::array field_contracts{holoscan::channel_internal::TensorSchemaStagingOptions{
      .max_byte_span = 32U,
      .slot_count = 0U,
      .dtype = DLDataType{.code = kDLUInt, .bits = 8U, .lanes = 1U},
      .rank = 1U,
      .axes = {holoscan::TensorAxisBounds{.max_extent = 32U, .max_abs_stride_bytes = 1U}},
      .strides = holoscan::TensorStridePolicy::kContiguousOnly,
      .memory_kind = holoscan::MemoryKind::kPinnedHost,
      .device = {},
      .foreign_emit_policy = holoscan::InterfaceTensorEmitPolicy::kRequireExportable,
  }};
  auto options = make_options(holoscan::ChannelQueuePolicy::kBlocking);
  options.tensor_transfer_mode = holoscan::ChannelTensorTransferMode::kBufferHandle;
  auto runtime = holoscan::ChannelRuntime::create();
  ASSERT_TRUE(runtime) << holoscan::runtime_error_message(runtime.error());
  auto publisher = holoscan::detail::RuntimeChannelBindingAccess::create_tensor_schema_publisher(
      *runtime,
      make_unique_channel_name(),
      sizeof(holoscan::PayloadDescriptor),
      kDescriptorOffsets,
      options,
      field_contracts);
  ASSERT_TRUE(publisher) << holoscan::runtime_error_message(publisher.error());

  const auto make_pinned_tensor =
      [&](const std::span<const std::int64_t> shape,
          const DLDataType dtype,
          const holoscan::TensorByteStridesView byte_strides =
              std::nullopt) -> holoscan::expected<holoscan::Tensor, holoscan::Error> {
    auto buffer = fixture->pool.acquire();
    if (!buffer) {
      return holoscan::make_unexpected(holoscan::Error{holoscan::ErrorCode::kResourceExhausted});
    }
    return holoscan::channel_internal::make_tensor_from_holomq_buffer(
        shape, dtype, byte_strides, std::move(*buffer));
  };
  const auto expect_rejected_then_valid = [&](holoscan::Tensor invalid) {
    // Key assertion: every invalid direct Tensor is rejected before retaining finite transport
    // capacity, proven by immediately reserving and releasing a valid Tensor afterward.
    {
      const std::array invalid_fields{invalid};
      auto rejected = (*publisher)->reserve_tensors(invalid_fields, true);
      EXPECT_FALSE(rejected);
      EXPECT_EQ(rejected.error().code, holoscan::ErrorCode::kInvalidArgument);
    }
    invalid = {};

    constexpr std::array<std::int64_t, 1U> kValidShape{32};
    auto valid =
        make_pinned_tensor(kValidShape, DLDataType{.code = kDLUInt, .bits = 8U, .lanes = 1U});
    ASSERT_TRUE(valid) << holoscan::runtime_error_message(valid.error());
    const std::array valid_fields{*valid};
    auto reserved = (*publisher)->reserve_tensors(valid_fields, true);
    ASSERT_TRUE(reserved) << holoscan::runtime_error_message(reserved.error());
    (*publisher)->release_tensor(std::move(*reserved));
  };

  auto destroyed = std::make_shared<std::atomic<int>>(0);
  void* host_data{};
  expect_rejected_then_valid(make_counting_tensor(destroyed, &host_data, 0x31U));

  constexpr std::array<std::int64_t, 1U> kValidShape{32};
  auto wrong_dtype =
      make_pinned_tensor(kValidShape, DLDataType{.code = kDLUInt, .bits = 16U, .lanes = 1U});
  ASSERT_TRUE(wrong_dtype) << holoscan::runtime_error_message(wrong_dtype.error());
  expect_rejected_then_valid(std::move(*wrong_dtype));

  constexpr std::array<std::int64_t, 2U> kWrongRankShape{4, 8};
  auto wrong_rank =
      make_pinned_tensor(kWrongRankShape, DLDataType{.code = kDLUInt, .bits = 8U, .lanes = 1U});
  ASSERT_TRUE(wrong_rank) << holoscan::runtime_error_message(wrong_rank.error());
  expect_rejected_then_valid(std::move(*wrong_rank));

  constexpr std::array<std::int64_t, 1U> kStridedShape{16};
  constexpr std::array<std::int64_t, 1U> kStrides{2};
  auto wrong_stride = make_pinned_tensor(kStridedShape,
                                         DLDataType{.code = kDLUInt, .bits = 8U, .lanes = 1U},
                                         holoscan::TensorByteStridesSpan{kStrides});
  ASSERT_TRUE(wrong_stride) << holoscan::runtime_error_message(wrong_stride.error());
  expect_rejected_then_valid(std::move(*wrong_stride));

  constexpr std::array<std::int64_t, 1U> kOversizedShape{64};
  auto oversized =
      make_pinned_tensor(kOversizedShape, DLDataType{.code = kDLUInt, .bits = 8U, .lanes = 1U});
  ASSERT_TRUE(oversized) << holoscan::runtime_error_message(oversized.error());
  expect_rejected_then_valid(std::move(*oversized));
}

// REQ: CHAN-126
TEST(ChannelSchemaPayloadTest, MultiTensorStagingRecordsPerFieldPoolSetupCostBaseline) {
  holoscan::test::skip_without_cuda_device();
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  ASSERT_EQ(cudaFree(nullptr), cudaSuccess);
  auto runtime = holoscan::ChannelRuntime::create();
  ASSERT_TRUE(runtime);
  auto options = make_options(holoscan::ChannelQueuePolicy::kBlocking);
  options.tensor_transfer_mode = holoscan::ChannelTensorTransferMode::kBufferHandle;
  constexpr DLDataType kUInt8{.code = kDLUInt, .bits = 8U, .lanes = 1U};

  // Key setup: construct one independent host staging pool per field for N = 1, 3, and 5,
  // sampling each complete endpoint setup three times.
  for (const std::size_t field_count : {1U, 3U, 5U}) {
    std::vector<std::size_t> descriptor_offsets(field_count);
    std::vector<holoscan::channel_internal::TensorSchemaStagingOptions> staging(field_count);
    for (std::size_t index = 0U; index < field_count; ++index) {
      descriptor_offsets[index] = index * sizeof(holoscan::PayloadDescriptor);
      staging[index] = holoscan::channel_internal::TensorSchemaStagingOptions{
          .max_byte_span = kHoloMQSchemaTensorBufferBytes,
          .slot_count = 1U,
          .dtype = kUInt8,
          .rank = 1U,
          .memory_kind = holoscan::MemoryKind::kHost,
          .device = {},
          .foreign_emit_policy = holoscan::InterfaceTensorEmitPolicy::kCopyIfNeeded,
      };
    }
    std::array<std::int64_t, 3U> samples{};
    for (std::size_t iteration = 0U; iteration < samples.size(); ++iteration) {
      const auto start = std::chrono::steady_clock::now();
      auto publisher =
          holoscan::detail::RuntimeChannelBindingAccess::create_tensor_schema_publisher(
              *runtime,
              make_unique_channel_name(),
              field_count * sizeof(holoscan::PayloadDescriptor),
              descriptor_offsets,
              options,
              staging);
      const auto stop = std::chrono::steady_clock::now();
      ASSERT_TRUE(publisher) << holoscan::runtime_error_message(publisher.error());
      samples[iteration] =
          std::chrono::duration_cast<std::chrono::microseconds>(stop - start).count();
    }
    std::ranges::sort(samples);
    // Key assertion: publish each median as a hardware-specific baseline for any later pool
    // grouping optimization; this test deliberately imposes no machine-dependent threshold.
    RecordProperty("staging_setup_us_n" + std::to_string(field_count), samples[1U]);
  }
}

// Verifies multi-Tensor publisher setup rejects fields that alias one descriptor slot.
TEST(ChannelSchemaPayloadTest, MultiTensorPublisherRejectsDuplicateDescriptorOffsets) {
  auto runtime = holoscan::ChannelRuntime::create();
  ASSERT_TRUE(runtime);
  const auto options = make_options(holoscan::ChannelQueuePolicy::kBlocking);
  constexpr std::size_t kPayloadSize = 2U * sizeof(holoscan::PayloadDescriptor);
  constexpr std::array<std::size_t, 2U> kDuplicateOffsets{0U, 0U};

  // Key setup: two declared Tensor fields alias the same descriptor bytes.
  auto publisher = holoscan::detail::RuntimeChannelBindingAccess::create_tensor_schema_publisher(
      *runtime,
      make_unique_channel_name(),
      kPayloadSize,
      kDuplicateOffsets,
      options,
      std::span<const holoscan::channel_internal::TensorSchemaStagingOptions>{});

  // Key assertion: setup rejects aliasing before a publisher or replacement callback can exist.
  ASSERT_FALSE(publisher);
  EXPECT_EQ(publisher.error().code, holoscan::ErrorCode::kInvalidArgument);
}

// Verifies relaying a descriptor-backed Image preserves both its metadata and the original
// producer fence. The downstream Tensor must wait for S0 on S1 and keep the source pool slot
// unavailable until S1's consumer work completes.
// REQ: CHAN-057
TEST(ChannelSchemaPayloadTest, DescriptorBackedImageBufferHandleRelayPreservesStreamOrdering) {
#if defined(_WIN32)
  GTEST_SKIP() << "Windows device-pool buffer import requires native VMM handle exchange";
#else
  holoscan::test::skip_without_cuda_device();
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  ASSERT_EQ(cudaFree(nullptr), cudaSuccess);
  auto fixture = make_holomq_device_pool_fixture();
  ASSERT_NE(fixture, nullptr);

  auto upstream_trigger_pool = fixture->context.create_device_buffer_pool(
      kHoloMQSchemaTensorBufferBytes, kHoloMQSchemaTensorBufferCount);
  ASSERT_TRUE(upstream_trigger_pool.has_value());
  auto upstream_trigger_buffer = upstream_trigger_pool->acquire();
  ASSERT_TRUE(upstream_trigger_buffer.has_value());
  auto downstream_trigger_pool = fixture->context.create_device_buffer_pool(
      kHoloMQSchemaTensorBufferBytes, kHoloMQSchemaTensorBufferCount);
  ASSERT_TRUE(downstream_trigger_pool.has_value());
  auto downstream_trigger_buffer = downstream_trigger_pool->acquire();
  ASSERT_TRUE(downstream_trigger_buffer.has_value());

  const std::array<int64_t, 1> shape{
      static_cast<int64_t>(kHoloMQSchemaTensorBufferBytes / sizeof(std::uint32_t))};
  // NOLINTNEXTLINE(bugprone-unchecked-optional-access): guarded by ASSERT_TRUE above.
  holomq::Buffer upstream_trigger_source = std::move(*upstream_trigger_buffer);
  auto upstream_trigger = holoscan::channel_internal::make_tensor_from_holomq_buffer(
      shape, DLDataType{kDLUInt, 32, 1}, std::nullopt, std::move(upstream_trigger_source));
  ASSERT_TRUE(upstream_trigger) << holoscan::runtime_error_message(upstream_trigger.error());
  const auto upstream_trigger_metadata = make_image_metadata_bytes(
      upstream_trigger.value(), "buffer_handle_relay_upstream_trigger", 929000);
  // NOLINTNEXTLINE(bugprone-unchecked-optional-access): guarded by ASSERT_TRUE above.
  holomq::Buffer downstream_trigger_source = std::move(*downstream_trigger_buffer);
  auto downstream_trigger = holoscan::channel_internal::make_tensor_from_holomq_buffer(
      shape, DLDataType{kDLUInt, 32, 1}, std::nullopt, std::move(downstream_trigger_source));
  ASSERT_TRUE(downstream_trigger) << holoscan::runtime_error_message(downstream_trigger.error());
  const auto downstream_trigger_metadata = make_image_metadata_bytes(
      downstream_trigger.value(), "buffer_handle_relay_downstream_trigger", 930000);

  holoscan::test::UniqueCudaStream producer_stream;
  ASSERT_EQ(holoscan::test::create_non_blocking_cuda_stream(producer_stream), cudaSuccess);
  holoscan::test::UniqueCudaStream consumer_stream;
  ASSERT_EQ(holoscan::test::create_non_blocking_cuda_stream(consumer_stream), cudaSuccess);
  holoscan::test::BlockingHostState producer_state;
  ASSERT_EQ(cudaLaunchHostFunc(
                producer_stream.get(), holoscan::test::blocking_host_callback, &producer_state),
            cudaSuccess);
  holoscan::test::BlockingHostReleaseGuard producer_guard(producer_state);
  ASSERT_TRUE(holoscan::test::wait_until_started(producer_state));

  auto buffer = fixture->pool.acquire();
  ASSERT_TRUE(buffer.has_value());
  // NOLINTNEXTLINE(bugprone-unchecked-optional-access): guarded by ASSERT_TRUE above.
  holomq::Buffer source_buffer = std::move(*buffer);
  auto source = holoscan::channel_internal::make_tensor_from_holomq_buffer(
      shape, DLDataType{kDLUInt, 32, 1}, std::nullopt, std::move(source_buffer));
  ASSERT_TRUE(source) << holoscan::runtime_error_message(source.error());
  auto source_data = source->mutable_data();
  ASSERT_TRUE(source_data) << holoscan::runtime_error_message(source_data.error());
  constexpr std::uint8_t kPattern = 0x6dU;
  ASSERT_EQ(cudaMemsetAsync(
                *source_data, kPattern, kHoloMQSchemaTensorBufferBytes, producer_stream.get()),
            cudaSuccess);
  ASSERT_TRUE(source->set_readiness_stream(producer_stream.get()));
  const auto metadata =
      make_image_metadata_bytes(source.value(), "buffer_handle_relay_ordered", 931000);

  auto options = make_options(holoscan::ChannelQueuePolicy::kBlocking);
  options.tensor_transfer_mode = holoscan::ChannelTensorTransferMode::kBufferHandle;
  auto runtime = holoscan::ChannelRuntime::create();
  ASSERT_TRUE(runtime) << holoscan::runtime_error_message(runtime.error());
  //   upstream_publisher --[kBufferHandle, kBlocking]--> upstream_subscriber
  //   upstream_subscriber (relay) --> downstream_publisher
  //   downstream_publisher --[kBufferHandle, kBlocking]--> downstream_subscriber
  //   Producer stream S0 blocked; consumer stream S1 synchronizes on S0 before D2H copy.
  const std::string upstream_name = make_unique_channel_name();
  auto upstream_publisher =
      runtime->create_tensor_schema_publisher<DescriptorBackedImagePayload>(upstream_name, options);
  ASSERT_TRUE(upstream_publisher) << holoscan::runtime_error_message(upstream_publisher.error());
  auto upstream_subscriber = runtime->create_tensor_schema_subscriber<DescriptorBackedImagePayload>(
      upstream_name, options);
  ASSERT_TRUE(upstream_subscriber) << holoscan::runtime_error_message(upstream_subscriber.error());
  ASSERT_TRUE(wait_for_subscribers(upstream_publisher.value(), std::chrono::seconds(2)));

  const std::string downstream_name = make_unique_channel_name();
  auto downstream_publisher = runtime->create_tensor_schema_publisher<DescriptorBackedImagePayload>(
      downstream_name, options);
  ASSERT_TRUE(downstream_publisher)
      << holoscan::runtime_error_message(downstream_publisher.error());
  auto downstream_subscriber =
      runtime->create_tensor_schema_subscriber<DescriptorBackedImagePayload>(downstream_name,
                                                                             options);
  ASSERT_TRUE(downstream_subscriber)
      << holoscan::runtime_error_message(downstream_subscriber.error());
  ASSERT_TRUE(wait_for_subscribers(downstream_publisher.value(), std::chrono::seconds(2)));

  auto emitted = upstream_publisher->emit(metadata, std::move(source).value());
  ASSERT_TRUE(emitted) << holoscan::runtime_error_message(emitted.error());
  auto imported = upstream_subscriber->receive();
  ASSERT_TRUE(imported) << holoscan::runtime_error_message(imported.error());
  auto upstream_sample = std::move(imported).value();
  EXPECT_TRUE(upstream_sample.tensor.is_read_only());
  EXPECT_TRUE(upstream_sample.tensor.has_readiness_stream_contract());
  auto relayed = downstream_publisher->emit(upstream_sample.metadata_bytes(),
                                            std::move(upstream_sample.tensor));
  ASSERT_TRUE(relayed) << holoscan::runtime_error_message(relayed.error());
  auto upstream_trigger_emitted =
      upstream_publisher->emit(upstream_trigger_metadata, std::move(upstream_trigger).value());
  ASSERT_TRUE(upstream_trigger_emitted)
      << holoscan::runtime_error_message(upstream_trigger_emitted.error());

  auto downstream = downstream_subscriber->receive();
  ASSERT_TRUE(downstream) << holoscan::runtime_error_message(downstream.error());
  auto downstream_sample = std::move(downstream).value();
  EXPECT_TRUE(downstream_sample.tensor.is_read_only());
  EXPECT_TRUE(downstream_sample.tensor.has_readiness_stream_contract());
  const holoscan::schema::Image* downstream_image = downstream_sample.root();
  ASSERT_NE(downstream_image, nullptr);
  ASSERT_NE(downstream_image->header(), nullptr);
  EXPECT_EQ(downstream_image->header()->capture_timestamp_ns(), 931000);
  ASSERT_NE(downstream_image->header()->frame_id(), nullptr);
  EXPECT_EQ(downstream_image->header()->frame_id()->string_view(),
            std::string_view("buffer_handle_relay_ordered"));

  auto synchronized =
      downstream_sample.tensor.synchronize_for_consumer_stream(consumer_stream.get());
  ASSERT_TRUE(synchronized) << holoscan::runtime_error_message(synchronized.error());
  void* raw_host = nullptr;
  ASSERT_EQ(cudaMallocHost(&raw_host, kHoloMQSchemaTensorBufferBytes), cudaSuccess);
  const std::unique_ptr<std::uint8_t, holoscan::test::CudaPinnedHostDeleter> host(
      static_cast<std::uint8_t*>(raw_host));
  ASSERT_EQ(cudaMemcpyAsync(host.get(),
                            downstream_sample.tensor.data(),
                            kHoloMQSchemaTensorBufferBytes,
                            cudaMemcpyDeviceToHost,
                            consumer_stream.get()),
            cudaSuccess);

  holoscan::test::BlockingHostState consumer_state;
  ASSERT_EQ(cudaLaunchHostFunc(
                consumer_stream.get(), holoscan::test::blocking_host_callback, &consumer_state),
            cudaSuccess);
  holoscan::test::BlockingHostReleaseGuard consumer_guard(consumer_state);
  ASSERT_TRUE(downstream_sample.tensor.set_deallocation_stream(consumer_stream.get()));
  downstream_sample.tensor = holoscan::Tensor{};
  auto downstream_trigger_emitted = downstream_publisher->emit(
      downstream_trigger_metadata, std::move(downstream_trigger).value());
  ASSERT_TRUE(downstream_trigger_emitted)
      << holoscan::runtime_error_message(downstream_trigger_emitted.error());
  EXPECT_FALSE(fixture->pool.acquire().has_value());

  producer_guard.dismiss();
  holoscan::test::release_blocking_host(producer_state);
  ASSERT_TRUE(holoscan::test::wait_until_started(consumer_state));
  for (std::size_t i = 0; i < kHoloMQSchemaTensorBufferBytes; ++i) {
    EXPECT_EQ(host.get()[i], kPattern);
  }
  EXPECT_FALSE(fixture->pool.acquire().has_value());

  consumer_guard.dismiss();
  holoscan::test::release_blocking_host(consumer_state);
  ASSERT_EQ(cudaStreamSynchronize(consumer_stream.get()), cudaSuccess);
  std::optional<holomq::Buffer> reused;
  EXPECT_TRUE(
      wait_until([&fixture, &reused]() { return try_acquire_buffer(fixture->pool, reused); },
                 std::chrono::seconds(2)));
#endif  // defined(_WIN32)
}

// Verifies the descriptor-backed Image BufferHandle path across a real process boundary: the
// parent publishes metadata plus a HoloMQ BufferHandle and an exec'd child process receives through
// ChannelTensorSchemaSubscriber, imports the buffer, and verifies the materialized read-only
// Tensor.
// REQ: CHAN-052
TEST(ChannelSchemaPayloadTest, DescriptorBackedImageBufferHandleMaterializesImportedTensorInChild) {
  const char* const child_exe = HOLOSCAN_CHANNEL_SCHEMA_INTERPROCESS_CHILD_EXE;
  ASSERT_NE(child_exe[0], '\0') << "HOLOSCAN_CHANNEL_SCHEMA_INTERPROCESS_CHILD_EXE not configured";

  const auto options = make_options(holoscan::ChannelQueuePolicy::kBlocking);
  const std::string channel_name = make_unique_channel_name();

  auto child_cleanup = ChildProcessCleanup::spawn(
      child_exe,
      {{"HOLOSCAN_CHANNEL_SCHEMA_NAME", channel_name},
       {"HOLOSCAN_CHANNEL_SCHEMA_MODE", "image"},
       {"HOLOSCAN_CHANNEL_SCHEMA_EXPECTED_BYTES", std::to_string(kHoloMQSchemaTensorBufferBytes)},
       {"HOLOSCAN_CHANNEL_SCHEMA_EXPECTED_SEED", std::to_string(kHoloMQSchemaTensorPatternSeed)}},
      "HOLOSCAN_CHANNEL_SCHEMA_RESULT_FD",
      "HOLOSCAN_CHANNEL_SCHEMA_START_FD");
  ASSERT_TRUE(child_cleanup) << "child launch failed, OS error " << child_cleanup.error();
  const auto child = child_cleanup.child();

  holoscan::test::skip_without_cuda_device();
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  ASSERT_EQ(cudaFree(nullptr), cudaSuccess);

  auto fixture = make_holomq_pinned_host_pool_fixture();
  ASSERT_NE(fixture, nullptr);

  auto buffer_or = fixture->pool.acquire();
  ASSERT_TRUE(buffer_or.has_value());
  // NOLINTNEXTLINE(bugprone-unchecked-optional-access): guarded by ASSERT_TRUE above.
  holomq::Buffer buffer = std::move(*buffer_or);
  write_host_pattern(buffer.ptr(), kHoloMQSchemaTensorBufferBytes, kHoloMQSchemaTensorPatternSeed);
  const auto handle = buffer.export_handle_unsynchronized();
  ASSERT_TRUE(handle.has_value());

  const std::array<int64_t, 1> shape{
      static_cast<int64_t>(kHoloMQSchemaTensorBufferBytes / sizeof(std::uint32_t))};
  auto source_tensor = holoscan::make_tensor(shape,
                                             DLDataType{kDLUInt, 32, 1},
                                             std::nullopt,
                                             holoscan::MemoryStorageType::kHost,
                                             buffer.ptr());
  ASSERT_TRUE(source_tensor) << holoscan::runtime_error_message(source_tensor.error());
  const auto metadata =
      make_image_metadata_bytes(source_tensor.value(), "buffer_handle_child_image", 924000);
  ASSERT_FALSE(metadata.empty());

  const holoscan::PayloadDescriptor payload_descriptor{
      .payload_kind = holoscan::ChannelPayloadKind::kBufferHandle,
      .schema_id = holoscan::schema_identity<holoscan::schema::Tensor>().family_id,
      .sequence = 95U,
      .byte_size = kHoloMQSchemaTensorBufferBytes,
      // NOLINTNEXTLINE(bugprone-unchecked-optional-access): guarded by ASSERT_TRUE above.
      .buffer = holoscan::channel_internal::make_holomq_payload_reference(*handle)};
  auto payload = DescriptorBackedImagePayload::copy_from(
      std::span<const std::byte>(metadata.data(), metadata.size()), payload_descriptor);
  ASSERT_TRUE(payload) << holoscan::runtime_error_message(payload.error());
  const DescriptorBackedImagePayload payload_value = std::move(payload).value();

  auto runtime = holoscan::ChannelRuntime::create();
  ASSERT_TRUE(runtime) << holoscan::runtime_error_message(runtime.error());
  auto publisher = runtime->create_publisher<DescriptorBackedImagePayload>(channel_name, options);
  ASSERT_TRUE(publisher) << holoscan::runtime_error_message(publisher.error());

  constexpr std::uint8_t kStartChild = 1U;
  ASSERT_TRUE(write_exact(child_cleanup.start_fd(), &kStartChild, sizeof(kStartChild)));
  child_cleanup.close_start();

  std::uint8_t ready_code = 0xffU;
  ASSERT_TRUE(read_exact(child_cleanup.result_fd(), &ready_code, sizeof(ready_code)));
  if (ready_code != 1U) {
    holoscan::channel_test::ProcessStatus status{};
    ASSERT_EQ(child_cleanup.wait(&status), child);
    ASSERT_TRUE(status.exited);
    FAIL() << "child failed before subscriber-ready handshake; exit=" << status.exit_code
           << " validation code " << static_cast<unsigned>(ready_code);
  }

  std::string last_emit_error;
  bool child_exited_early = false;
  holoscan::channel_test::ProcessStatus child_status{};
  std::uint8_t early_child_code = 0xffU;
  const bool delivered = wait_until(
      [&publisher,
       &payload_value,
       &last_emit_error,
       child,
       &child_exited_early,
       &child_status,
       &early_child_code,
       &child_cleanup] {
        static_cast<void>(publisher->update_connections());
        auto published = publisher->emit(payload_value);
        if (published && published.value() >= 1U) {
          return true;
        }
        if (!published && published.error().code != holoscan::ErrorCode::kNotReady) {
          last_emit_error = holoscan::runtime_error_message(published.error());
        }
        const auto waited = child_cleanup.poll(&child_status);
        if (waited == child) {
          child_exited_early = true;
          static_cast<void>(
              read_exact(child_cleanup.result_fd(), &early_child_code, sizeof(early_child_code)));
          return true;
        }
        return false;
      },
      std::chrono::seconds(5));
  if (child_exited_early) {
    child_cleanup.close_result();
    ASSERT_TRUE(child_status.exited);
    FAIL() << "child exited before parent published; exit=" << child_status.exit_code
           << " validation code " << static_cast<unsigned>(early_child_code);
  }
  ASSERT_TRUE(delivered) << "failed to publish descriptor-backed Image payload to child: "
                         << last_emit_error;

  std::uint8_t child_code = 0xffU;
  ASSERT_TRUE(read_exact(child_cleanup.result_fd(), &child_code, sizeof(child_code)));
  child_cleanup.close_result();

  holoscan::channel_test::ProcessStatus status{};
  ASSERT_EQ(child_cleanup.wait(&status), child);
  ASSERT_TRUE(status.exited);
  EXPECT_EQ(status.exit_code, 0);
  EXPECT_EQ(child_code, 0U) << "child validation stage/error code "
                            << static_cast<unsigned>(child_code);

  buffer = holomq::Buffer{};
  EXPECT_TRUE(fixture->pool.acquire().has_value());
}

// Verifies descriptor-backed Image buffer-handle materialization rejects malformed schema
// metadata or descriptors before exposing an imported Tensor to runtime code.
// REQ: PY-CHANNEL-008
// REQ: CHAN-052
TEST(ChannelSchemaPayloadTest, DescriptorBackedImageBufferHandleRejectsInvalidMaterialization) {
  if (!holoscan::test::has_cuda_device()) {
    GTEST_SKIP() << "HoloMQ pinned-host imports require CUDA";
  }
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  ASSERT_EQ(cudaFree(nullptr), cudaSuccess);
  auto fixture = make_holomq_pinned_host_pool_fixture();
  ASSERT_NE(fixture, nullptr);

  auto buffer_or = fixture->pool.acquire();
  ASSERT_TRUE(buffer_or.has_value());
  // NOLINTNEXTLINE(bugprone-unchecked-optional-access): guarded by ASSERT_TRUE above.
  holomq::Buffer buffer = std::move(*buffer_or);
  const std::array<std::uint32_t, 5U> values{11U, 22U, 0xEEEEU, 33U, 44U};
  std::memcpy(buffer.ptr(), values.data(), sizeof(values));
  const auto handle = buffer.export_handle_unsynchronized();
  ASSERT_TRUE(handle.has_value());

  auto runtime = holoscan::ChannelRuntime::create();
  ASSERT_TRUE(runtime) << holoscan::runtime_error_message(runtime.error());
  auto options = make_options(holoscan::ChannelQueuePolicy::kBlocking);
  options.subscriber_queue_depth = 1U;
  options.max_borrowed_samples = 1U;
  const std::string channel_name = make_unique_channel_name();
  auto publisher =
      runtime->create_tensor_schema_publisher<DescriptorBackedImagePayload>(channel_name, options);
  ASSERT_TRUE(publisher) << holoscan::runtime_error_message(publisher.error());
  auto subscriber =
      runtime->create_tensor_schema_subscriber<DescriptorBackedImagePayload>(channel_name, options);
  ASSERT_TRUE(subscriber) << holoscan::runtime_error_message(subscriber.error());

  const holoscan::schema::DLDataType uint32_dtype{holoscan::schema::DLDataTypeCode_kDLUInt,
                                                  /*bits=*/32,
                                                  /*lanes=*/1};
  const holoscan::schema::DLDataType invalid_dtype{holoscan::schema::DLDataTypeCode_kDLUInt,
                                                   /*bits=*/0,
                                                   /*lanes=*/1};
  const holoscan::schema::DLDevice host_device{holoscan::schema::DLDeviceType_kDLCUDAHost,
                                               /*device_id=*/0};
  const holoscan::schema::DLDevice cuda_device{holoscan::schema::DLDeviceType_kDLCUDA,
                                               /*device_id=*/0};

  auto descriptor_for_handle = [&](const std::uint64_t byte_size,
                                   const holomq::BufferHandle& selected_handle) {
    return holoscan::PayloadDescriptor{
        .payload_kind = holoscan::ChannelPayloadKind::kBufferHandle,
        .schema_id = holoscan::schema_identity<holoscan::schema::Tensor>().family_id,
        .sequence = 95U,
        .byte_size = byte_size,
        .buffer = holoscan::channel_internal::make_holomq_payload_reference(selected_handle)};
  };
  auto valid_descriptor = [&](const std::uint64_t byte_size) {
    // NOLINTNEXTLINE(bugprone-unchecked-optional-access): guarded by ASSERT_TRUE above.
    return descriptor_for_handle(byte_size, *handle);
  };
  const auto valid_metadata = make_image_metadata_with_tensor_fields(
      {static_cast<int64_t>(kHoloMQSchemaTensorBufferBytes / sizeof(std::uint32_t))},
      /*ndim=*/1U,
      &uint32_dtype,
      &host_device);
  auto valid_payload = DescriptorBackedImagePayload::copy_from(
      std::span<const std::byte>(valid_metadata.data(), valid_metadata.size()),
      valid_descriptor(kHoloMQSchemaTensorBufferBytes));
  ASSERT_TRUE(valid_payload) << holoscan::runtime_error_message(valid_payload.error());
  // Probe actual descriptor-backed payload delivery before sending malformed samples. A connection
  // count alone can briefly race HoloMQ subscriber discovery during repeated test runs.
  ASSERT_TRUE(wait_for_tensor_schema_payload_recipients(
      publisher.value(), 1U, valid_payload.value(), std::chrono::seconds(2), subscriber.value()));

  auto expect_emit_error = [&](std::vector<std::byte> metadata,
                               holoscan::PayloadDescriptor descriptor,
                               holoscan::ErrorCode expected_code) {
    auto payload = DescriptorBackedImagePayload::copy_from(
        std::span<const std::byte>(metadata.data(), metadata.size()), descriptor);
    ASSERT_TRUE(payload) << holoscan::runtime_error_message(payload.error());
    auto published = publisher->emit_payload(payload.value());
    ASSERT_FALSE(published);
    EXPECT_EQ(published.error().code, expected_code)
        << holoscan::runtime_error_message(published.error());
  };
  auto emit_and_expect_receive_error = [&](std::vector<std::byte> metadata,
                                           holoscan::PayloadDescriptor descriptor,
                                           holoscan::ErrorCode expected_code) {
    auto payload = DescriptorBackedImagePayload::copy_from(
        std::span<const std::byte>(metadata.data(), metadata.size()), descriptor);
    ASSERT_TRUE(payload) << holoscan::runtime_error_message(payload.error());
    auto published = publisher->emit_payload(payload.value());
    ASSERT_TRUE(published) << holoscan::runtime_error_message(published.error());
    auto received = subscriber->receive();
    ASSERT_FALSE(received);
    EXPECT_EQ(received.error().code, expected_code)
        << holoscan::runtime_error_message(received.error());
  };

  // Key assertion: malformed schema fields are rejected at the publisher trust boundary before
  // transport or backing materialization can consume authority.
  expect_emit_error(make_image_metadata_without_tensor(),
                    valid_descriptor(kHoloMQSchemaTensorBufferBytes),
                    holoscan::ErrorCode::kCodecError);
  expect_emit_error(
      make_image_metadata_with_tensor_fields(
          {static_cast<int64_t>(kHoloMQSchemaTensorBufferBytes / sizeof(std::uint32_t))},
          /*ndim=*/1U,
          &invalid_dtype,
          &host_device),
      valid_descriptor(kHoloMQSchemaTensorBufferBytes),
      holoscan::ErrorCode::kCodecError);
  expect_emit_error(make_image_metadata_with_tensor_fields(std::vector<int64_t>(9U, 1),
                                                           /*ndim=*/9U,
                                                           &uint32_dtype,
                                                           &host_device),
                    valid_descriptor(kHoloMQSchemaTensorBufferBytes),
                    holoscan::ErrorCode::kCodecError);
  const auto malformed_reference_metadata = make_image_metadata_with_tensor_fields(
      {static_cast<int64_t>(kHoloMQSchemaTensorBufferBytes / sizeof(std::uint32_t))},
      /*ndim=*/1U,
      &uint32_dtype,
      &host_device);
  auto malformed_reference = DescriptorBackedImagePayload::copy_from(
      std::span<const std::byte>(malformed_reference_metadata.data(),
                                 malformed_reference_metadata.size()),
      holoscan::PayloadDescriptor{
          .payload_kind = holoscan::ChannelPayloadKind::kBufferHandle,
          .schema_id = holoscan::schema_identity<holoscan::schema::Tensor>().family_id,
          .sequence = 96U,
          .byte_size = kHoloMQSchemaTensorBufferBytes,
          .buffer = holoscan::BufferHandlePayloadReference{}});
  ASSERT_FALSE(malformed_reference);
  EXPECT_EQ(malformed_reference.error().code, holoscan::ErrorCode::kCodecError);
  // Key assertion: structurally valid fields with incompatible physical backing reach the
  // subscriber and fail before exposing a materialized Tensor.
  emit_and_expect_receive_error(
      make_image_metadata_with_tensor_fields(
          {static_cast<int64_t>(kHoloMQSchemaTensorBufferBytes / sizeof(std::uint32_t))},
          /*ndim=*/1U,
          &uint32_dtype,
          &cuda_device),
      valid_descriptor(kHoloMQSchemaTensorBufferBytes),
      holoscan::ErrorCode::kInvalidArgument);
  emit_and_expect_receive_error(
      make_image_metadata_with_tensor_fields(
          {static_cast<int64_t>(kHoloMQSchemaTensorBufferBytes / sizeof(std::uint32_t))},
          /*ndim=*/1U,
          &uint32_dtype,
          &host_device),
      valid_descriptor(kHoloMQSchemaTensorBufferBytes / 2U),
      holoscan::ErrorCode::kInvalidArgument);
  const auto padded_metadata = make_image_metadata_with_tensor_layout_fields(
      {2, 2}, {3, 1}, /*ndim=*/2U, &uint32_dtype, &host_device);
  auto padded_payload = DescriptorBackedImagePayload::copy_from(
      std::span<const std::byte>(padded_metadata.data(), padded_metadata.size()),
      valid_descriptor(/*byte_size=*/16U));
  ASSERT_TRUE(padded_payload) << holoscan::runtime_error_message(padded_payload.error());
  // Four attempts exceed the three import slots (queue, materialization, publication), detecting
  // leaked slots on rejection or successful release.
  for (std::size_t attempt = 0U; attempt < 4U; ++attempt) {
    SCOPED_TRACE(attempt);
    // The logical 2x2 uint32 payload is 16 bytes, but strides [16,1] address 72 bytes.
    // Reject the view before exposing it because the imported mapping is only 64 bytes.
    ASSERT_NO_FATAL_FAILURE(emit_and_expect_receive_error(
        make_image_metadata_with_tensor_layout_fields(
            {2, 2}, {16, 1}, /*ndim=*/2U, &uint32_dtype, &host_device),
        valid_descriptor(/*byte_size=*/16U),
        holoscan::ErrorCode::kProtocolError));

    // Schema descriptors retain logical byte counts: 16 bytes is valid for this 20-byte span.
    auto published = publisher->emit_payload(*padded_payload);
    ASSERT_TRUE(published) << holoscan::runtime_error_message(published.error());
    ASSERT_EQ(*published, 1U);
    auto received = subscriber->receive();
    ASSERT_TRUE(received) << holoscan::runtime_error_message(received.error());
    EXPECT_EQ(received->payload.byte_size, 16U);
    EXPECT_EQ(received->tensor.nbytes(), 16);
    EXPECT_EQ(received->tensor.device().device_type, kDLCUDAHost);
    EXPECT_TRUE(received->tensor.is_read_only());
    ASSERT_EQ(received->tensor.dlpack_strides_span().size(), 2U);
    EXPECT_EQ(received->tensor.dlpack_strides_span()[0], 3);
    EXPECT_EQ(received->tensor.dlpack_strides_span()[1], 1);
    ASSERT_NE(received->tensor.data(), nullptr);
    const auto* const data = static_cast<const std::uint32_t*>(received->tensor.data());
    EXPECT_EQ(data[0], 11U);
    EXPECT_EQ(data[1], 22U);
    EXPECT_EQ(data[2], 0xEEEEU);
    EXPECT_EQ(data[3], 33U);
    EXPECT_EQ(data[4], 44U);
  }

#if defined(_WIN32)
  // Windows device pools are unsupported; check admission rejection instead of CUDA ordinals.
  auto unsupported_context = holomq::ContextBuilder().with_vmm_fd_export(false).create();
  ASSERT_TRUE(unsupported_context) << unsupported_context.error().message;
  auto unsupported_pool = unsupported_context->create_device_buffer_pool(
      kHoloMQSchemaTensorBufferBytes, kHoloMQSchemaTensorBufferCount);
  ASSERT_FALSE(unsupported_pool);
  EXPECT_EQ(unsupported_pool.error().code, holomq::ErrorCode::kNotSupported);
#else
  auto device_fixture = make_holomq_device_pool_fixture();
  ASSERT_NE(device_fixture, nullptr);
  auto device_buffer_or = device_fixture->pool.acquire();
  ASSERT_TRUE(device_buffer_or.has_value());
  auto device_handle = device_buffer_or->export_handle_unsynchronized();
  ASSERT_TRUE(device_handle.has_value());
  const holoscan::schema::DLDevice mismatched_cuda_device{
      holoscan::schema::DLDeviceType_kDLCUDA,
      holoscan::test::invalid_cuda_device_id(),
  };
  // Key assertion: imported-buffer validation compares the physical CUDA ordinal against the
  // schema descriptor instead of trusting independently frozen peer metadata.
  emit_and_expect_receive_error(
      make_image_metadata_with_tensor_fields(
          {static_cast<int64_t>(kHoloMQSchemaTensorBufferBytes / sizeof(std::uint32_t))},
          /*ndim=*/1U,
          &uint32_dtype,
          &mismatched_cuda_device),
      // NOLINTNEXTLINE(bugprone-unchecked-optional-access): guarded by ASSERT_TRUE above.
      descriptor_for_handle(kHoloMQSchemaTensorBufferBytes, *device_handle),
      holoscan::ErrorCode::kInvalidArgument);
#endif  // defined(_WIN32)
}

// Verifies descriptor-backed drop-oldest delivery releases the oldest sidecar record and retains
// the newest configured number of materialized Tensors in FIFO order.
TEST(ChannelSchemaPayloadTest, DescriptorBackedTensorSchemaDropOldestRetainsNewestTensors) {
  //   tensor_schema_publisher --[kDropOldest, depth=2]--> subscriber
  //   (publishes tensors[0..2]; tensors[0] evicted; subscriber receives tensors[1] and [2])
  auto runtime = holoscan::ChannelRuntime::create();
  ASSERT_TRUE(runtime) << holoscan::runtime_error_message(runtime.error());

  std::array<std::shared_ptr<std::atomic<int>>, 3> destroyed_counters{
      std::make_shared<std::atomic<int>>(0),
      std::make_shared<std::atomic<int>>(0),
      std::make_shared<std::atomic<int>>(0),
  };
  std::array<void*, 3> data{};
  std::array<holoscan::Tensor, 3> tensors{
      make_counting_tensor(destroyed_counters[0], &data[0], 31U),
      make_counting_tensor(destroyed_counters[1], &data[1], 32U),
      make_counting_tensor(destroyed_counters[2], &data[2], 33U),
  };
  const auto metadata = make_image_metadata_bytes(tensors.front(), "drop_oldest_camera", 323100);
  ASSERT_FALSE(metadata.empty());
  const auto metadata_view = std::span<const std::byte>(metadata.data(), metadata.size());

  auto options = make_options(holoscan::ChannelQueuePolicy::kDropOldest);
  options.subscriber_queue_depth = 2U;
  const std::string channel_name = make_unique_channel_name();
  auto publisher =
      runtime->create_tensor_schema_publisher<DescriptorBackedImagePayload>(channel_name, options);
  ASSERT_TRUE(publisher) << holoscan::runtime_error_message(publisher.error());
  auto subscriber =
      runtime->create_tensor_schema_subscriber<DescriptorBackedImagePayload>(channel_name, options);
  ASSERT_TRUE(subscriber) << holoscan::runtime_error_message(subscriber.error());
  ASSERT_TRUE(wait_for_tensor_schema_recipients(
      publisher.value(), metadata_view, 1U, std::chrono::seconds(3), subscriber.value()));

  for (auto& tensor : tensors) {
    auto emitted = publisher->emit(metadata_view, std::move(tensor));
    ASSERT_TRUE(emitted) << holoscan::runtime_error_message(emitted.error());
  }

  EXPECT_TRUE(wait_until(
      [&destroyed_counters]() {
        return destroyed_counters[0]->load(std::memory_order_relaxed) == 1;
      },
      std::chrono::seconds(2)));
  EXPECT_EQ(destroyed_counters[1]->load(std::memory_order_relaxed), 0);
  EXPECT_EQ(destroyed_counters[2]->load(std::memory_order_relaxed), 0);

  for (std::size_t index = 1U; index < data.size(); ++index) {
    auto received = subscriber->receive();
    ASSERT_TRUE(received) << holoscan::runtime_error_message(received.error());
    EXPECT_EQ(received->tensor.data(), data[index]);
    received->tensor = holoscan::Tensor{};
    EXPECT_EQ(destroyed_counters[index]->load(std::memory_order_relaxed), 1);
  }
  EXPECT_FALSE(subscriber->has_samples().value());
}

// Keep EOS on the protected lane so queued data is delivered before closure.
// REQ: CHAN-136
TEST(ChannelSchemaPayloadTest, ProtectedTerminalDrainsSchemaDataBeforeClosing) {
  auto runtime = holoscan::ChannelRuntime::create();
  ASSERT_TRUE(runtime) << holoscan::runtime_error_message(runtime.error());

  auto options = make_options(holoscan::ChannelQueuePolicy::kDropOldest);
  options.subscriber_queue_depth = 1U;
  constexpr std::array<std::size_t, 1U> kDescriptorOffsets{0U};
  const std::string channel_name = make_unique_channel_name();
  auto publisher = holoscan::detail::RuntimeChannelBindingAccess::create_tensor_schema_publisher(
      *runtime,
      channel_name,
      sizeof(holoscan::PayloadDescriptor),
      kDescriptorOffsets,
      options,
      std::span<const holoscan::channel_internal::TensorSchemaStagingOptions>{});
  ASSERT_TRUE(publisher) << holoscan::runtime_error_message(publisher.error());
  auto subscriber = holoscan::detail::RuntimeChannelBindingAccess::create_tensor_schema_subscriber(
      *runtime, channel_name, sizeof(holoscan::PayloadDescriptor), 1U, options);
  ASSERT_TRUE(subscriber) << holoscan::runtime_error_message(subscriber.error());
  ASSERT_TRUE(wait_for_subscribers(**publisher, std::chrono::seconds(2)));
  constexpr std::uint64_t kTerminalSequence = 17U;
  // Data-sample metadata must not leak into the canonical terminal envelope.
  constexpr holoscan::SampleMetadata kTerminalMetadata{
      .version = {.major = 2U, .minor = 3U},
      .sequence = kTerminalSequence,
      .capture_timestamp_ns = 11,
      .source_clock_id = holoscan::ClockId{1U},
      .publish_timestamp_ns = 12,
      .publish_clock_id = holoscan::ClockId{2U},
      .trace_id = 13U,
      .frame_id = 14U,
      .byte_size = 15U,
      .payload_kind = holoscan::PayloadKind::kInlineTyped,
      .flags = holoscan::SampleFlags::kInvalid | holoscan::SampleFlags::kDegraded,
  };

  auto destroyed = std::make_shared<std::atomic<int>>(0);
  void* data = nullptr;
  const std::array tensors{make_counting_tensor(destroyed, &data, 91U)};
  ASSERT_NE(data, nullptr);
  EXPECT_EQ(destroyed->load(std::memory_order_relaxed), 0);
  auto reservation = (*publisher)->reserve_tensors(tensors);
  ASSERT_TRUE(reservation) << holoscan::runtime_error_message(reservation.error());
  const auto* field = reservation->field_at(0U);
  ASSERT_NE(field, nullptr);
  std::array<std::byte, sizeof(holoscan::PayloadDescriptor)> payload{};
  std::memcpy(payload.data(), &field->descriptor, sizeof(field->descriptor));
  ASSERT_TRUE((*publisher)->publish_payload(payload, std::move(*reservation)));

  const auto close_result = (*publisher)->close_stream(kTerminalMetadata);
  ASSERT_EQ(close_result.phase, holoscan::channel_internal::InlinePublicationPhase::kAccepted);

  std::array<std::byte, sizeof(holoscan::PayloadDescriptor)> received{};
  {
    auto data_loan = (*subscriber)->receive_payload(received);
    ASSERT_TRUE(data_loan) << holoscan::runtime_error_message(data_loan.error());
  }
  EXPECT_EQ(received, payload);

  auto closed = (*subscriber)->borrow_payload();
  ASSERT_FALSE(closed);
  EXPECT_EQ(closed.error().code, holoscan::ErrorCode::kClosed);
  EXPECT_EQ((*subscriber)->end_of_stream_sequence(), kTerminalSequence);

  auto repeated_closed = (*subscriber)->borrow_payload();
  ASSERT_FALSE(repeated_closed);
  EXPECT_EQ(repeated_closed.error().code, holoscan::ErrorCode::kClosed);
  EXPECT_EQ((*subscriber)->end_of_stream_sequence(), kTerminalSequence);

  auto repeated_close =
      (*publisher)->close_stream(holoscan::SampleMetadata{.sequence = kTerminalSequence + 1U});
  EXPECT_EQ(repeated_close.phase,
            holoscan::channel_internal::InlinePublicationPhase::kPreSubmitRejected);
  EXPECT_EQ(repeated_close.error.code, holoscan::ErrorCode::kClosed);
  EXPECT_EQ((*subscriber)->end_of_stream_sequence(), kTerminalSequence);
}

// REQ: CHAN-136
TEST(ChannelSchemaPayloadTest, BlockingTerminalBackpressureRemainsRetryable) {
  auto runtime = holoscan::ChannelRuntime::create();
  ASSERT_TRUE(runtime) << holoscan::runtime_error_message(runtime.error());

  auto options = make_options(holoscan::ChannelQueuePolicy::kBlocking);
  options.subscriber_queue_depth = 1U;
  constexpr std::array<std::size_t, 1U> kDescriptorOffsets{0U};
  const std::string channel_name = make_unique_channel_name();
  auto publisher = holoscan::detail::RuntimeChannelBindingAccess::create_tensor_schema_publisher(
      *runtime,
      channel_name,
      sizeof(holoscan::PayloadDescriptor),
      kDescriptorOffsets,
      options,
      std::span<const holoscan::channel_internal::TensorSchemaStagingOptions>{});
  ASSERT_TRUE(publisher) << holoscan::runtime_error_message(publisher.error());
  auto subscriber = holoscan::detail::RuntimeChannelBindingAccess::create_tensor_schema_subscriber(
      *runtime, channel_name, sizeof(holoscan::PayloadDescriptor), 1U, options);
  ASSERT_TRUE(subscriber) << holoscan::runtime_error_message(subscriber.error());
  ASSERT_TRUE(wait_for_subscribers(**publisher, std::chrono::seconds(2)));

  auto destroyed = std::make_shared<std::atomic<int>>(0);
  void* data = nullptr;
  const std::array tensors{make_counting_tensor(destroyed, &data, 92U)};
  auto reservation = (*publisher)->reserve_tensors(tensors);
  ASSERT_TRUE(reservation) << holoscan::runtime_error_message(reservation.error());
  const auto* field = reservation->field_at(0U);
  ASSERT_NE(field, nullptr);
  std::array<std::byte, sizeof(holoscan::PayloadDescriptor)> payload{};
  std::memcpy(payload.data(), &field->descriptor, sizeof(field->descriptor));
  ASSERT_TRUE((*publisher)->publish_payload(payload, std::move(*reservation)));

  constexpr std::uint64_t kTerminalSequence = 19U;
  // Data-sample metadata must not leak into the canonical terminal envelope.
  constexpr holoscan::SampleMetadata kTerminalMetadata{
      .version = {.major = 2U, .minor = 3U},
      .sequence = kTerminalSequence,
      .capture_timestamp_ns = 11,
      .source_clock_id = holoscan::ClockId{1U},
      .publish_timestamp_ns = 12,
      .publish_clock_id = holoscan::ClockId{2U},
      .trace_id = 13U,
      .frame_id = 14U,
      .byte_size = 15U,
      .payload_kind = holoscan::PayloadKind::kInlineTyped,
      .flags = holoscan::SampleFlags::kInvalid | holoscan::SampleFlags::kDegraded,
  };
  auto pressured = (*publisher)->close_stream(kTerminalMetadata);
  EXPECT_EQ(pressured.phase,
            holoscan::channel_internal::InlinePublicationPhase::kPreSubmitRejected);
  EXPECT_EQ(pressured.error.code, holoscan::ErrorCode::kBackpressured);

  std::array<std::byte, sizeof(holoscan::PayloadDescriptor)> received{};
  {
    auto data_loan = (*subscriber)->receive_payload(received);
    ASSERT_TRUE(data_loan) << holoscan::runtime_error_message(data_loan.error());
  }
  EXPECT_EQ(received, payload);
  const auto close_result = (*publisher)->close_stream(kTerminalMetadata);
  ASSERT_EQ(close_result.phase, holoscan::channel_internal::InlinePublicationPhase::kAccepted);

  auto closed = (*subscriber)->borrow_payload();
  ASSERT_FALSE(closed);
  EXPECT_EQ(closed.error().code, holoscan::ErrorCode::kClosed);
  EXPECT_EQ((*subscriber)->end_of_stream_sequence(), kTerminalSequence);

  auto repeated_close =
      (*publisher)->close_stream(holoscan::SampleMetadata{.sequence = kTerminalSequence + 1U});
  EXPECT_EQ(repeated_close.phase,
            holoscan::channel_internal::InlinePublicationPhase::kPreSubmitRejected);
  EXPECT_EQ(repeated_close.error.code, holoscan::ErrorCode::kClosed);
  auto repeated_closed = (*subscriber)->borrow_payload();
  ASSERT_FALSE(repeated_closed);
  EXPECT_EQ(repeated_closed.error().code, holoscan::ErrorCode::kClosed);
  EXPECT_EQ((*subscriber)->end_of_stream_sequence(), kTerminalSequence);
}

// Both the ordinary and protected terminal lanes validate the complete canonical EOS envelope
// before exposing closure to Runtime. A malformed record is consumed as a protocol error without
// latching a sequence; the same subscriber remains open for a later canonical close.
// REQ: CHAN-136
TEST(ChannelSchemaPayloadTest, MalformedTerminalEnvelopeDoesNotLatchEndOfStream) {
  // This descriptor size is a compile-time admitted bucket by construction.
  // NOLINTBEGIN(bugprone-unchecked-optional-access)
  constexpr std::size_t kPayloadCapacity =
      holoscan::channel_internal::inline_payload_capacity(sizeof(holoscan::PayloadDescriptor))
          .value();
  // NOLINTEND(bugprone-unchecked-optional-access)
  using holoscan::channel_internal::PayloadFrameFields;
  using holoscan::channel_internal::PayloadFrameProfile;
  struct Mutation {
    const char* name;
    void (*apply)(PayloadFrameFields&);
  };
  constexpr std::array mutations{
      Mutation{"operation",
               [](PayloadFrameFields& bucket) {
                 bucket.operation = holoscan::channel_internal::InlinePayloadOperation::kData;
               }},
      Mutation{"payload-size", [](PayloadFrameFields& bucket) { bucket.payload_size = 1U; }},
      Mutation{"version", [](PayloadFrameFields& bucket) { bucket.metadata.version.major = 2U; }},
      Mutation{"sequence", [](PayloadFrameFields& bucket) { bucket.metadata.sequence = 0U; }},
      Mutation{"capture-time",
               [](PayloadFrameFields& bucket) { bucket.metadata.capture_timestamp_ns = 1; }},
      Mutation{"source-clock",
               [](PayloadFrameFields& bucket) {
                 bucket.metadata.source_clock_id = holoscan::ClockId{1U};
               }},
      Mutation{"publish-time",
               [](PayloadFrameFields& bucket) { bucket.metadata.publish_timestamp_ns = 1; }},
      Mutation{"publish-clock",
               [](PayloadFrameFields& bucket) {
                 bucket.metadata.publish_clock_id = holoscan::ClockId{1U};
               }},
      Mutation{"trace", [](PayloadFrameFields& bucket) { bucket.metadata.trace_id = 1U; }},
      Mutation{"frame", [](PayloadFrameFields& bucket) { bucket.metadata.frame_id = 1U; }},
      Mutation{"byte-size", [](PayloadFrameFields& bucket) { bucket.metadata.byte_size = 1U; }},
      Mutation{"payload-kind",
               [](PayloadFrameFields& bucket) {
                 bucket.metadata.payload_kind = holoscan::PayloadKind::kInlineTyped;
               }},
      Mutation{"flags",
               [](PayloadFrameFields& bucket) {
                 bucket.metadata.flags = holoscan::SampleFlags::kInvalid;
               }},
  };
  constexpr std::array policies{holoscan::ChannelQueuePolicy::kBlocking,
                                holoscan::ChannelQueuePolicy::kDropOldest};

  for (const auto policy : policies) {
    for (const Mutation& mutation : mutations) {
      SCOPED_TRACE(mutation.name);
      SCOPED_TRACE(static_cast<std::uint32_t>(policy));
      auto runtime = holoscan::ChannelRuntime::create();
      ASSERT_TRUE(runtime) << holoscan::runtime_error_message(runtime.error());
      holomq::Context* const context =
          holoscan::channel_internal::TensorPublisherTestAccess::transport_context(*runtime);
      ASSERT_NE(context, nullptr);
      auto options = make_options(policy);
      options.subscriber_queue_depth = 1U;
      const std::string channel_name = make_unique_channel_name();
      auto subscriber =
          holoscan::detail::RuntimeChannelBindingAccess::create_tensor_schema_subscriber(
              *runtime, channel_name, sizeof(holoscan::PayloadDescriptor), 1U, options);
      ASSERT_TRUE(subscriber) << holoscan::runtime_error_message(subscriber.error());

      const bool protected_terminal = policy == holoscan::ChannelQueuePolicy::kDropOldest;
      const std::string service =
          protected_terminal ? channel_name + ".hsdk-terminal-v1" : channel_name;
      const holomq::PubSubServiceOptions service_options{
          .queue_policy = holomq::QueuePolicy::kBlocking,
          .max_subscribers = options.expected_recipient_count,
          .max_subscriber_queue_depth = 1U,
          .max_subscriber_borrowed_samples = protected_terminal ? 1U : 0U,
          .publisher_history_depth = 0U,
          .enable_event_wake = options.enable_event_wake,
      };
      const holomq::PublisherPubSubOptions publisher_options{
          .max_loaned_samples = protected_terminal ? 1U : 0U,
          .expected_recipient_count = options.expected_recipient_count,
          .enable_sample_release_callbacks = !protected_terminal,
          .replacement_attribution_required = false,
          .pressure_policy = holomq::PublisherPressurePolicy::kFollowService,
          .bounded_retry_budget_ns = 0U,
      };
      auto publisher =
          context->publisher_builder(service)
              .service_options(holoscan::channel_internal::payload_frame_service_options(
                  service_options, PayloadFrameProfile::kInline, kPayloadCapacity))
              .publisher_options(publisher_options)
              .payload_type<holomq::ByteSlice>()
              .create();
      ASSERT_TRUE(publisher);
      ASSERT_TRUE(wait_for_subscribers(*publisher, std::chrono::seconds(2)));

      const auto send_terminal = [&](const bool malformed) {
        PayloadFrameFields fields{
            .operation = holoscan::channel_internal::InlinePayloadOperation::kEndOfStream,
            .metadata =
                holoscan::SampleMetadata{
                    .sequence = 1U,
                    .byte_size = 0U,
                    .payload_kind = holoscan::PayloadKind::kDescriptorBacked,
                },
        };
        if (malformed) {
          mutation.apply(fields);
        }
        // Carry every payload byte the header declares, so only the envelope check can reject it.
        auto message = publisher->loan(holoscan::channel_internal::kInlinePayloadFrameDataOffset +
                                       fields.payload_size);
        EXPECT_TRUE(message);
        if (!message) {
          return false;
        }
        holoscan::channel_internal::write_payload_frame_header(
            PayloadFrameProfile::kInline, message->payload(), fields);
        auto sent = publisher->send(std::move(*message));
        EXPECT_TRUE(sent);
        return sent.has_value();
      };

      ASSERT_TRUE(send_terminal(true));
      auto rejected = (*subscriber)->borrow_payload();
      ASSERT_FALSE(rejected);
      EXPECT_EQ(rejected.error().code, holoscan::ErrorCode::kProtocolError);
      EXPECT_FALSE((*subscriber)->end_of_stream_sequence().has_value());

      ASSERT_TRUE(send_terminal(false));
      auto closed = (*subscriber)->borrow_payload();
      ASSERT_FALSE(closed);
      EXPECT_EQ(closed.error().code, holoscan::ErrorCode::kClosed);
      EXPECT_EQ((*subscriber)->end_of_stream_sequence(), 1U);
    }
  }
}

// Verifies the materializing receive path fails closed when descriptor-backed schema metadata
// carries a descriptor that does not resolve through this channel's TensorSidecarStore.
// REQ: CHAN-038
TEST(ChannelSchemaPayloadTest, DescriptorBackedTensorSchemaRejectsUnresolvableDescriptors) {
  auto runtime = holoscan::ChannelRuntime::create();
  ASSERT_TRUE(runtime) << holoscan::runtime_error_message(runtime.error());

  const holoscan::Tensor tensor = make_strided_cpu_tensor_3x2();
  const auto metadata = make_image_metadata_bytes(tensor, "bad_descriptor_camera", 423000);
  ASSERT_FALSE(metadata.empty());
  const auto metadata_view = std::span<const std::byte>(metadata.data(), metadata.size());
  const auto options = make_options(holoscan::ChannelQueuePolicy::kBlocking);
  const std::string channel_name = make_unique_channel_name();
  auto inline_publisher =
      runtime->create_publisher<DescriptorBackedImagePayload>(channel_name, options);
  ASSERT_TRUE(inline_publisher) << holoscan::runtime_error_message(inline_publisher.error());
  auto materializing_subscriber =
      runtime->create_tensor_schema_subscriber<DescriptorBackedImagePayload>(channel_name, options);
  ASSERT_TRUE(materializing_subscriber)
      << holoscan::runtime_error_message(materializing_subscriber.error());
  ASSERT_TRUE(wait_for_subscribers(inline_publisher.value(), std::chrono::seconds(3)));

  auto emit_and_expect_receive_error = [&](DescriptorBackedImagePayload payload,
                                           holoscan::ErrorCode expected_code) {
    auto emitted = inline_publisher->emit(payload);
    ASSERT_TRUE(emitted) << holoscan::runtime_error_message(emitted.error());
    auto received = materializing_subscriber->receive();
    ASSERT_FALSE(received);
    EXPECT_EQ(received.error().code, expected_code);
  };
  auto emit_and_expect_publish_error = [&](DescriptorBackedImagePayload payload,
                                           holoscan::ErrorCode expected_code) {
    auto emitted = inline_publisher->emit(payload);
    ASSERT_FALSE(emitted);
    EXPECT_EQ(emitted.error().code, expected_code);
  };

  const auto payload_descriptor =
      holoscan::payload_descriptor_from_descriptor(make_tensor_data_descriptor(tensor, 61U));
  auto base_payload = DescriptorBackedImagePayload::copy_from(metadata_view, payload_descriptor);
  ASSERT_TRUE(base_payload) << holoscan::runtime_error_message(base_payload.error());
  emit_and_expect_receive_error(base_payload.value(), holoscan::ErrorCode::kReceiveError);

  auto wrong_process = base_payload.value();
  ASSERT_NE(wrong_process.descriptor_at(0U), nullptr);
  wrong_process.descriptor_at(0U)->local.process_id =
      static_cast<std::uint64_t>(holoscan::test::subprocess::process_id()) + 1U;
  emit_and_expect_receive_error(wrong_process, holoscan::ErrorCode::kReceiveError);

  auto empty_token = base_payload.value();
  ASSERT_NE(empty_token.descriptor_at(0U), nullptr);
  empty_token.descriptor_at(0U)->local.token = 0U;
  emit_and_expect_publish_error(empty_token, holoscan::ErrorCode::kCodecError);

  auto buffer_handle = base_payload.value();
  ASSERT_NE(buffer_handle.descriptor_at(0U), nullptr);
  *buffer_handle.descriptor_at(0U) = holoscan::PayloadDescriptor{
      .payload_kind = holoscan::ChannelPayloadKind::kBufferHandle,
      .schema_id = holoscan::schema_identity<holoscan::schema::Tensor>().family_id,
      .sequence = 62U,
      .byte_size = static_cast<std::uint64_t>(tensor.nbytes()),
      .buffer = holoscan::BufferHandlePayloadReference{}};
  emit_and_expect_publish_error(buffer_handle, holoscan::ErrorCode::kCodecError);
}

// Verifies the warmed-up descriptor-backed schema materialization path avoids host heap allocation
// across metadata payload construction, sidecar descriptor transport, and Tensor resolution.
TEST(ChannelSchemaPayloadTest, DescriptorBackedTensorSchemaHotPathDoesNotAllocateAfterWarmup) {
  auto runtime = holoscan::ChannelRuntime::create();
  ASSERT_TRUE(runtime) << holoscan::runtime_error_message(runtime.error());

  auto destroyed_counter = std::make_shared<std::atomic<int>>(0);
  void* data = nullptr;
  const auto metadata_tensor = make_counting_tensor(destroyed_counter, &data, 55U);
  const auto metadata = make_image_metadata_bytes(metadata_tensor, "alloc_camera", 523000);
  ASSERT_FALSE(metadata.empty());
  const auto metadata_view = std::span<const std::byte>(metadata.data(), metadata.size());

  const auto options = make_options(holoscan::ChannelQueuePolicy::kBlocking);
  const std::string channel_name = make_unique_channel_name();
  auto publisher =
      runtime->create_tensor_schema_publisher<DescriptorBackedImagePayload>(channel_name, options);
  ASSERT_TRUE(publisher) << holoscan::runtime_error_message(publisher.error());
  auto subscriber =
      runtime->create_tensor_schema_subscriber<DescriptorBackedImagePayload>(channel_name, options);
  ASSERT_TRUE(subscriber) << holoscan::runtime_error_message(subscriber.error());
  ASSERT_TRUE(wait_for_tensor_schema_recipients(
      publisher.value(), metadata_view, 1U, std::chrono::seconds(3), subscriber.value()));

  auto warmup_destroyed = std::make_shared<std::atomic<int>>(0);
  void* warmup_data = nullptr;
  // Key setup: one warmup emit/receive primes all internal caches before the measured loop.
  auto warmup_emit =
      publisher->emit(metadata_view, make_counting_tensor(warmup_destroyed, &warmup_data, 66U));
  ASSERT_TRUE(warmup_emit) << holoscan::runtime_error_message(warmup_emit.error());
  auto warmup_receive = subscriber->receive();
  ASSERT_TRUE(warmup_receive) << holoscan::runtime_error_message(warmup_receive.error());

  std::array<std::shared_ptr<std::atomic<int>>, 32> destroyed_counters{};
  std::array<void*, 32> expected_data{};
  std::array<holoscan::Tensor, 32> tensors{};
  for (std::size_t i = 0U; i < tensors.size(); ++i) {
    destroyed_counters[i] = std::make_shared<std::atomic<int>>(0);
    tensors[i] = make_counting_tensor(
        destroyed_counters[i], &expected_data[i], static_cast<std::uint8_t>(i));
  }

  bool all_cycles_succeeded = true;
  std::size_t allocation_count = 0U;
  {
    const holoscan::test::ScopedAllocationCounter allocations;
    for (std::size_t i = 0U; i < tensors.size(); ++i) {
      auto emitted = publisher->emit(metadata_view, std::move(tensors[i]));
      all_cycles_succeeded = all_cycles_succeeded && emitted.has_value() && emitted.value() == 1U;
      auto received = subscriber->receive();
      all_cycles_succeeded = all_cycles_succeeded && received.has_value() &&
                             received->tensor.data() == expected_data[i] &&
                             received->metadata.bytes().size() == metadata.size();
    }
    allocation_count = allocations.count();
  }

  EXPECT_TRUE(all_cycles_succeeded);
  // Key assertion: zero allocations across 32 emit/receive cycles on the descriptor hot path.
  EXPECT_EQ(allocation_count, 0U);
}

// Verifies descriptor-backed schema materialization preserves stream-ordered device-pool reuse:
// a single device block is not returned to the pool until every resolved Tensor handle is released
// and every recorded consumer release stream has completed.
TEST(ChannelSchemaPayloadTest, DescriptorBackedTensorSchemaDeviceFanoutWaitsForReleaseStreams) {
  //   tensor_schema_publisher --[kBlocking, recipients=2]--> subscriber_a (fast_stream)
  //                                                      --> subscriber_b (slow_stream)
  //   Pool slot held until both release streams complete; slow_stream is the gate.
  holoscan::test::skip_without_cuda_device();

  auto runtime = holoscan::ChannelRuntime::create();
  ASSERT_TRUE(runtime) << holoscan::runtime_error_message(runtime.error());

  const auto options = make_options(holoscan::ChannelQueuePolicy::kBlocking, 2U);
  const std::string channel_name = make_unique_channel_name();
  auto publisher =
      runtime->create_tensor_schema_publisher<DescriptorBackedImagePayload>(channel_name, options);
  ASSERT_TRUE(publisher) << holoscan::runtime_error_message(publisher.error());
  auto subscriber_a =
      runtime->create_tensor_schema_subscriber<DescriptorBackedImagePayload>(channel_name, options);
  ASSERT_TRUE(subscriber_a) << holoscan::runtime_error_message(subscriber_a.error());
  auto subscriber_b =
      runtime->create_tensor_schema_subscriber<DescriptorBackedImagePayload>(channel_name, options);
  ASSERT_TRUE(subscriber_b) << holoscan::runtime_error_message(subscriber_b.error());

  auto pool =
      std::make_shared<holoscan::BlockMemoryPool>(holoscan::MemoryStorageType::kDevice, 64, 1);
  ASSERT_TRUE(pool->initialize_pool());

  auto maybe_tensor = make_device_tensor_for_schema(publisher.value(), pool);
  ASSERT_TRUE(maybe_tensor) << holoscan::runtime_error_message(maybe_tensor.error());
  auto tensor = std::move(maybe_tensor).value();
  auto writable_data = tensor.mutable_data();
  ASSERT_TRUE(writable_data) << holoscan::runtime_error_message(writable_data.error());
  void* const expected_data = *writable_data;

  const auto metadata = make_image_metadata_bytes(tensor, "device_fanout_camera", 623000);
  ASSERT_FALSE(metadata.empty());
  const auto metadata_view = std::span<const std::byte>(metadata.data(), metadata.size());
  auto handshake_destroyed = std::make_shared<std::atomic<int>>(0);
  void* handshake_data = nullptr;
  const auto handshake_metadata =
      make_image_metadata_bytes(make_counting_tensor(handshake_destroyed, &handshake_data, 0U),
                                "device_fanout_handshake",
                                622000);
  ASSERT_FALSE(handshake_metadata.empty());
  ASSERT_TRUE(wait_for_tensor_schema_recipients(publisher.value(),
                                                handshake_metadata,
                                                2U,
                                                std::chrono::seconds(3),
                                                subscriber_a.value(),
                                                subscriber_b.value()));

  auto emitted = publisher->emit(metadata_view, std::move(tensor));
  ASSERT_TRUE(emitted) << holoscan::runtime_error_message(emitted.error());
  ASSERT_EQ(emitted.value(), 2U);

  auto received_a = subscriber_a->receive();
  ASSERT_TRUE(received_a) << holoscan::runtime_error_message(received_a.error());
  auto sample_a = std::move(received_a).value();
  EXPECT_EQ(sample_a.tensor.data(), expected_data);
  auto received_b = subscriber_b->receive();
  ASSERT_TRUE(received_b) << holoscan::runtime_error_message(received_b.error());
  auto sample_b = std::move(received_b).value();
  EXPECT_EQ(sample_b.tensor.data(), expected_data);

  EXPECT_FALSE(pool->allocate(1, holoscan::MemoryStorageType::kDevice));

  holoscan::test::UniqueCudaStream fast_stream;
  ASSERT_EQ(holoscan::test::create_non_blocking_cuda_stream(fast_stream), cudaSuccess);
  holoscan::test::UniqueCudaStream slow_stream;
  ASSERT_EQ(holoscan::test::create_non_blocking_cuda_stream(slow_stream), cudaSuccess);

  holoscan::test::BlockingHostState slow_state;
  ASSERT_EQ(
      cudaLaunchHostFunc(slow_stream.get(), holoscan::test::blocking_host_callback, &slow_state),
      cudaSuccess);
  if (!holoscan::test::wait_until_started(slow_state)) {
    holoscan::test::release_blocking_host(slow_state);
    EXPECT_EQ(cudaStreamSynchronize(slow_stream.get()), cudaSuccess);
    FAIL() << "Timed out waiting for CUDA host function to start";
  }

  ASSERT_EQ(cudaMemsetAsync(expected_data, 0x2A, 24, fast_stream.get()), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(fast_stream.get()), cudaSuccess);

  // Key setup: subscriber_a dealloc on fast_stream (already synchronized); subscriber_b
  //   dealloc on slow_stream (held by blocking host callback until explicitly released).
  EXPECT_TRUE(sample_a.tensor.set_deallocation_stream(fast_stream.get()));
  EXPECT_TRUE(sample_b.tensor.set_deallocation_stream(slow_stream.get()));
  sample_a.tensor = holoscan::Tensor{};
  sample_b.tensor = holoscan::Tensor{};

  // Key assertion: pool slot unavailable until slow_stream is released and synchronizes.
  EXPECT_FALSE(pool->allocate(1, holoscan::MemoryStorageType::kDevice));

  holoscan::test::release_blocking_host(slow_state);
  ASSERT_EQ(cudaStreamSynchronize(slow_stream.get()), cudaSuccess);

  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (std::chrono::steady_clock::now() < deadline) {
    if (pool->stats().available == 1) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }

  auto reused = pool->allocate(1, holoscan::MemoryStorageType::kDevice);
  ASSERT_TRUE(reused) << holoscan::runtime_error_message(reused.error());
  EXPECT_EQ(reused.value(), expected_data);
  EXPECT_TRUE(pool->free(reused.value()));
  EXPECT_TRUE(pool->deinitialize_pool());
}

// Verifies a descriptor-backed schema receive preserves the Tensor's DLPack storage ownership: a
// DLPack export of the resolved device Tensor keeps the pool block checked out until the export
// deleter runs, even after the C++ Tensor handle is dropped.
TEST(ChannelSchemaPayloadTest, DescriptorBackedTensorSchemaDeviceDLPackExportRetainsBlock) {
  //   tensor_schema_publisher --[kBlocking]--> tensor_schema_subscriber
  //   (DLPack export keeps pool block checked out past C++ Tensor handle drop)
  holoscan::test::skip_without_cuda_device();

  auto runtime = holoscan::ChannelRuntime::create();
  ASSERT_TRUE(runtime) << holoscan::runtime_error_message(runtime.error());

  const auto options = make_options(holoscan::ChannelQueuePolicy::kBlocking);
  const std::string channel_name = make_unique_channel_name();
  auto publisher =
      runtime->create_tensor_schema_publisher<DescriptorBackedImagePayload>(channel_name, options);
  ASSERT_TRUE(publisher) << holoscan::runtime_error_message(publisher.error());
  auto subscriber =
      runtime->create_tensor_schema_subscriber<DescriptorBackedImagePayload>(channel_name, options);
  ASSERT_TRUE(subscriber) << holoscan::runtime_error_message(subscriber.error());

  auto pool =
      std::make_shared<holoscan::BlockMemoryPool>(holoscan::MemoryStorageType::kDevice, 64, 1);
  ASSERT_TRUE(pool->initialize_pool());

  auto maybe_tensor = make_device_tensor_for_schema(publisher.value(), pool);
  ASSERT_TRUE(maybe_tensor) << holoscan::runtime_error_message(maybe_tensor.error());
  auto tensor = std::move(maybe_tensor).value();
  const void* const expected_data = tensor.data();
  ASSERT_NE(expected_data, nullptr);

  const auto metadata = make_image_metadata_bytes(tensor, "device_dlpack_camera", 723000);
  ASSERT_FALSE(metadata.empty());
  const auto metadata_view = std::span<const std::byte>(metadata.data(), metadata.size());
  auto handshake_destroyed = std::make_shared<std::atomic<int>>(0);
  void* handshake_data = nullptr;
  const auto handshake_metadata =
      make_image_metadata_bytes(make_counting_tensor(handshake_destroyed, &handshake_data, 0U),
                                "device_dlpack_handshake",
                                722000);
  ASSERT_FALSE(handshake_metadata.empty());
  ASSERT_TRUE(wait_for_tensor_schema_recipients(
      publisher.value(), handshake_metadata, 1U, std::chrono::seconds(3), subscriber.value()));

  auto emitted = publisher->emit(metadata_view, std::move(tensor));
  ASSERT_TRUE(emitted) << holoscan::runtime_error_message(emitted.error());
  ASSERT_EQ(emitted.value(), 1U);

  auto received = subscriber->receive();
  ASSERT_TRUE(received) << holoscan::runtime_error_message(received.error());
  auto sample = std::move(received).value();
  EXPECT_EQ(sample.tensor.data(), expected_data);

  // Key setup: DLPack export transfers storage ownership so the C++ Tensor can be reset
  //   while the pool block stays checked out through the DLManagedTensor deleter.
  auto exported_result = sample.tensor.to_dlpack();
  ASSERT_TRUE(exported_result) << holoscan::runtime_error_message(exported_result.error());
  DLManagedTensor* exported = exported_result.value();
  ASSERT_NE(exported->deleter, nullptr);

  sample.tensor = holoscan::Tensor{};
  EXPECT_FALSE(pool->allocate(1, holoscan::MemoryStorageType::kDevice));

  // Key assertion: pool slot reclaimed only after the DLPack deleter runs.
  exported->deleter(exported);

  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (std::chrono::steady_clock::now() < deadline) {
    if (pool->stats().available == 1) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }

  auto reused = pool->allocate(1, holoscan::MemoryStorageType::kDevice);
  ASSERT_TRUE(reused) << holoscan::runtime_error_message(reused.error());
  EXPECT_EQ(reused.value(), expected_data);
  EXPECT_TRUE(pool->free(reused.value()));
  EXPECT_TRUE(pool->deinitialize_pool());
}

// The tensor-schema family gets the same event-driven wait as the other two, under the same name:
// wait_and_receive_sample, matching ChannelSubscriber<T> and ChannelSubscriber<Tensor>. The sample
// arrives while the caller is already blocked, so this exercises the wake path rather than the
// receive-first fast path.
// Topology (blocking, event wake): publisher --[descriptor-backed Image]--> subscriber
// Key assertion: a blocked wait is woken by the emit, and an idle endpoint whose producer has not
// closed reports kTimeout rather than a terminal code.
// REQ: CHAN-142
TEST(ChannelSchemaPayloadTest, WaitAndReceiveWakesOnDescriptorBackedTensorWithoutEndOfStream) {
  auto runtime = holoscan::ChannelRuntime::create();
  ASSERT_TRUE(runtime) << holoscan::runtime_error_message(runtime.error());

  auto destroyed_counter = std::make_shared<std::atomic<int>>(0);
  void* expected_data = nullptr;
  auto tensor = make_counting_tensor(destroyed_counter, &expected_data, 11U);
  const auto metadata = make_image_metadata_bytes(tensor, "waiting_camera", 123000);
  ASSERT_FALSE(metadata.empty());
  const auto metadata_view = std::span<const std::byte>(metadata.data(), metadata.size());

  auto options = make_options(holoscan::ChannelQueuePolicy::kBlocking);
  options.enable_event_wake = true;
  const std::string channel_name = make_unique_channel_name();
  auto publisher =
      runtime->create_tensor_schema_publisher<DescriptorBackedImagePayload>(channel_name, options);
  ASSERT_TRUE(publisher) << holoscan::runtime_error_message(publisher.error());
  auto subscriber =
      runtime->create_tensor_schema_subscriber<DescriptorBackedImagePayload>(channel_name, options);
  ASSERT_TRUE(subscriber) << holoscan::runtime_error_message(subscriber.error());
  // Also primes the sidecar store and drains everything it emitted, so the queue starts empty.
  ASSERT_TRUE(wait_for_tensor_schema_recipients(
      publisher.value(), metadata_view, 1U, std::chrono::seconds(3), subscriber.value()));

  std::atomic<bool> emitted{false};
  std::chrono::steady_clock::duration elapsed{};
  {
    const std::jthread producer([&] {
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
      emitted.store(publisher->emit(metadata_view, std::move(tensor)).has_value());
    });
    const auto started = std::chrono::steady_clock::now();
    auto received = subscriber->wait_and_receive_sample(std::chrono::steady_clock::now() +
                                                        std::chrono::seconds(5));
    elapsed = std::chrono::steady_clock::now() - started;
    ASSERT_TRUE(received) << holoscan::runtime_error_message(received.error());
    EXPECT_EQ(received->tensor.data(), expected_data);
    EXPECT_EQ(received->metadata.schema_family_id,
              DescriptorBackedImagePayload::expected_schema_family_id);
  }
  EXPECT_TRUE(emitted.load());

  // The value assertions cannot tell an event-lane wake from the one second per-pass clamp, which
  // re-checks has_samples() and would deliver the same sample a beat later. The emit lands ~50 ms
  // in, so bounding the wait is what makes this a wake test rather than a delivery test.
  EXPECT_LT(elapsed, std::chrono::seconds(1));

  // No producer can ever signal end of stream on this family, so an idle endpoint must time out.
  // A kClosed here would mean the shared contract had been copied over without narrowing it.
  auto timed_out = subscriber->wait_and_receive_sample(std::chrono::steady_clock::now() +
                                                       std::chrono::milliseconds(200));
  ASSERT_FALSE(timed_out);
  EXPECT_EQ(timed_out.error().code, holoscan::ErrorCode::kTimeout);

  auto ready = subscriber->wait_for_sample(std::chrono::steady_clock::now() +
                                           std::chrono::milliseconds(200));
  ASSERT_FALSE(ready);
  EXPECT_EQ(ready.error().code, holoscan::ErrorCode::kTimeout);
}

namespace {

using TripletPayload =
    holoscan::schema::DescriptorFlatBufferPayloadFor<holoscan::test::channel::TensorTriplet>;
using TripletEnvelope = holoscan::channel_internal::TensorSchemaRuntimeEnvelope<TripletPayload>;
static_assert(TripletPayload::max_tensors == 3U);

// Build valid canonical metadata for three equal host fields without retaining their backing.
// Used by: FailedBundleReleasesExactlyTheUnacquiredClaimsAndRecovers and reservation rollback
// tests.
std::vector<std::byte> triplet_metadata() {
  flatbuffers::FlatBufferBuilder builder;
  const auto shape = builder.CreateVector(std::vector<std::int64_t>{2, 3});
  const holoscan::schema::DLDataType dtype{holoscan::schema::DLDataTypeCode_kDLUInt, 8U, 1U};
  const holoscan::schema::DLDevice device{holoscan::schema::DLDeviceType_kDLCPU, 0};
  const auto strides = builder.CreateVector(std::vector<std::int64_t>{3, 1});
  const auto tensor =
      holoscan::schema::CreateTensor(builder, 0, shape, &dtype, &device, 2U, strides);
  holoscan::test::channel::FinishTensorTripletBuffer(
      builder, holoscan::test::channel::CreateTensorTriplet(builder, tensor, tensor, tensor));
  const auto* first = reinterpret_cast<const std::byte*>(builder.GetBufferPointer());
  return {first, first + builder.GetSize()};
}

// Locate the real sidecar descriptors in the runtime envelope without fabricated field storage.
// Used by: triplet receive, terminal-sequence, and partial-reservation recovery tests.
constexpr auto triplet_descriptor_offsets() {
  constexpr auto first = offsetof(TripletEnvelope, payload) + offsetof(TripletPayload, descriptor) +
                         offsetof(TripletPayload::descriptor_carriage_type, descriptors);
  return std::array{first,
                    first + sizeof(holoscan::PayloadDescriptor),
                    first + 2U * sizeof(holoscan::PayloadDescriptor)};
}

// Forward to real bounded transport; change only the selected receive boundary.
// Representative test: FailedBundleReleasesExactlyTheUnacquiredClaimsAndRecovers.
class FaultingTripletSubscriber final
    : public holoscan::channel_internal::TensorSchemaPayloadSubscriber {
 public:
  enum class Fault {
    kNone,
    kSecondField,
    kAggregateBytes,
    kEnvelopeVersion,
    kZeroSequence,
    kSchemaMetadata
  };
  explicit FaultingTripletSubscriber(
      std::unique_ptr<holoscan::channel_internal::TensorSchemaPayloadSubscriber> inner)
      : inner_(std::move(inner)) {
    released.reserve(3U);
  }
  holoscan::expected<bool, holoscan::Error> has_samples() const override {
    return inner_->has_samples();
  }
  bool has_publishers() const noexcept override { return inner_->has_publishers(); }
  bool event_wake_enabled() const noexcept override { return inner_->event_wake_enabled(); }
  void* wait_context_runtime() noexcept override { return inner_->wait_context_runtime(); }
  holoscan::expected<std::uint64_t, holoscan::Error> attach_wait_set(void* set) override {
    return inner_->attach_wait_set(set);
  }
  holoscan::expected<void, holoscan::Error> close_local_endpoint() noexcept override {
    return inner_->close_local_endpoint();
  }
  holoscan::expected<holoscan::channel_internal::TensorSchemaPayloadReceiveGuard, holoscan::Error>
  receive_payload(std::span<std::byte> bytes) override {
    auto received = inner_->receive_payload(bytes);
    if (!received)
      return holoscan::make_unexpected(std::move(received).error());
    std::memcpy(&last, bytes.data(), sizeof(last));
    // Poison failures above every future valid sequence. An eager facade sequence commit would
    // then reject the valid recovery frame even after all backing has been reclaimed.
    if (fault != Fault::kNone)
      last.metadata.sequence = std::numeric_limits<std::uint64_t>::max();
    if (fault == Fault::kAggregateBytes)
      --last.metadata.byte_size;
    if (fault == Fault::kEnvelopeVersion)
      ++last.metadata.version.major;
    if (fault == Fault::kZeroSequence)
      last.metadata.sequence = 0U;
    if (fault == Fault::kSchemaMetadata) {
      // Corrupt only FlatBuffer metadata; retain every real sidecar token for cleanup.
      std::fill_n(last.payload.metadata.begin(), last.payload.metadata_size, std::byte{0xFF});
    }
    std::memcpy(bytes.data(), &last, sizeof(last));
    acquired = 0U;
    released.clear();
    return received;
  }
  holoscan::expected<holoscan::Tensor, holoscan::Error> acquire_tensor(
      const holoscan::PayloadDescriptor& descriptor) override {
    if (fault == Fault::kSecondField && acquired == 1U)
      return holoscan::make_unexpected(holoscan::Error{holoscan::ErrorCode::kNotFound});
    auto tensor = inner_->acquire_tensor(descriptor);
    if (tensor)
      ++acquired;
    return tensor;
  }
  holoscan::expected<holoscan::Tensor, holoscan::Error> import_buffer_handle_tensor(
      const holoscan::PayloadDescriptor& descriptor, const holoscan::TensorViewMetadata& metadata,
      std::uint32_t index) override {
    return inner_->import_buffer_handle_tensor(descriptor, metadata, index);
  }
  holoscan::expected<void, holoscan::Error> validate_field_descriptor(
      std::uint32_t index, const holoscan::TensorViewMetadata& metadata,
      const holoscan::PayloadDescriptor& descriptor) const noexcept override {
    return inner_->validate_field_descriptor(index, metadata, descriptor);
  }
  void release_recipient_claim(const holoscan::PayloadDescriptor& descriptor) noexcept override {
    released.push_back(descriptor.local.token);
    inner_->release_recipient_claim(descriptor);
  }
  void release_payload_loan() noexcept override { inner_->release_payload_loan(); }
  Fault fault{Fault::kNone};
  TripletEnvelope last{};
  std::uint32_t acquired{};
  std::vector<std::uint64_t> released;

 private:
  std::unique_ptr<holoscan::channel_internal::TensorSchemaPayloadSubscriber> inner_;
};

// Supply catalog-style sequencing over real manual transport and inject persistent terminal errors.
// Representative test: SequenceProposalFailureReturnsEveryReservedFieldAndRemainsTerminal.
class SequenceRejectingTripletPublisher final
    : public holoscan::channel_internal::TensorSchemaPayloadPublisher {
 public:
  explicit SequenceRejectingTripletPublisher(
      std::unique_ptr<holoscan::channel_internal::TensorSchemaPayloadPublisher> inner)
      : inner_(std::move(inner)) {}
  holoscan::expected<holoscan::channel_internal::TensorSchemaPayloadReservation, holoscan::Error>
  reserve_tensors(std::span<const holoscan::Tensor> tensors, bool direct) override {
    return inner_->reserve_tensors(tensors, direct);
  }
  holoscan::expected<std::uint32_t, holoscan::Error> publish_payload(
      std::span<const std::byte> bytes,
      holoscan::channel_internal::TensorSchemaPayloadReservation reservation,
      holoscan::SampleMetadata metadata) override {
    ++published;
    auto sent = inner_->publish_payload(bytes, std::move(reservation), metadata);
    if (sent)
      ++sequence_;
    return sent;
  }
  holoscan::expected<std::uint64_t, holoscan::Error> next_operation_sequence()
      const noexcept override {
    ++proposal_calls;
    if (reject)
      return holoscan::make_unexpected(holoscan::Error{rejection_code});
    return sequence_;
  }
  void release_tensor(
      holoscan::channel_internal::TensorSchemaPayloadReservation reservation) noexcept override {
    ++released;
    inner_->release_tensor(std::move(reservation));
  }
  holoscan::expected<void, holoscan::Error> update_connections() noexcept override {
    return inner_->update_connections();
  }
  bool has_subscribers() const noexcept override { return inner_->has_subscribers(); }
  holoscan::expected<holoscan::MemoryBuffer::Options, holoscan::Error> tensor_memory_options()
      const override {
    return inner_->tensor_memory_options();
  }
  // The real manual transport carries the envelope; this adapter supplies its sequence authority.
  bool reject{true};
  holoscan::ErrorCode rejection_code{holoscan::ErrorCode::kResourceExhausted};
  mutable std::uint32_t proposal_calls{};
  std::uint32_t released{}, published{};

 private:
  std::uint64_t sequence_{1U};
  std::unique_ptr<holoscan::channel_internal::TensorSchemaPayloadPublisher> inner_;
};

// Select one failed admission/acquisition stage over real bounded triplet transport.
// Representative test: FailedBundleReleasesExactlyTheUnacquiredClaimsAndRecovers.
class TripletReceiveRecoveryTest : public testing::TestWithParam<FaultingTripletSubscriber::Fault> {
};

// REQ: CHAN-177
// REQ: EXTERNAL-010
TEST_P(TripletReceiveRecoveryTest, FailedBundleReleasesExactlyTheUnacquiredClaimsAndRecovers) {
  // Key setup: reject before acquisition or at field two using one-slot real sidecar transport.
  //   facade --> sequencer[enabled] --> manual sidecar --> faulting subscriber --> facade
  auto runtime = holoscan::ChannelRuntime::create();
  ASSERT_TRUE(runtime);
  auto options = make_options(holoscan::ChannelQueuePolicy::kBlocking);
  options.max_subscriber_queue_depth = options.subscriber_queue_depth = 1U;
  options.max_subscriber_borrowed_samples = options.max_borrowed_samples = 1U;
  const auto channel = make_unique_channel_name();
  const auto offsets = triplet_descriptor_offsets();
  auto raw_publisher =
      holoscan::detail::RuntimeChannelBindingAccess::create_tensor_schema_publisher(
          *runtime, channel, sizeof(TripletEnvelope), offsets, options);
  auto raw_subscriber =
      holoscan::detail::RuntimeChannelBindingAccess::create_tensor_schema_subscriber(
          *runtime, channel, sizeof(TripletEnvelope), 3U, options);
  ASSERT_TRUE(raw_publisher);
  ASSERT_TRUE(raw_subscriber);
  auto injected = std::make_unique<FaultingTripletSubscriber>(std::move(*raw_subscriber));
  auto* probe = injected.get();
  probe->fault = GetParam();
  auto subscriber =
      holoscan::detail::RuntimeChannelBindingAccess::bind_tensor_schema_subscriber<TripletPayload>(
          std::move(injected), true);
  auto sequenced = std::make_unique<SequenceRejectingTripletPublisher>(std::move(*raw_publisher));
  sequenced->reject = false;
  auto publisher =
      holoscan::detail::RuntimeChannelBindingAccess::bind_tensor_schema_publisher<TripletPayload>(
          std::move(sequenced), true);
  ASSERT_TRUE(
      wait_until([&] { return publisher.update_connections() && publisher.has_subscribers(); },
                 std::chrono::seconds{2}));
  const auto metadata = triplet_metadata();
  auto destroyed = std::make_shared<std::atomic<int>>(0);
  // Four failed bundles exceed the finite queue/import inventory without leaking any backing.
  for (int round = 0; round < 4; ++round) {
    std::array<void*, 3U> data{};
    {
      const std::array tensors{make_counting_tensor(destroyed, &data[0], 11U),
                               make_counting_tensor(destroyed, &data[1], 22U),
                               make_counting_tensor(destroyed, &data[2], 33U)};
      auto sent = publisher.emit(metadata, tensors);
      ASSERT_TRUE(sent) << holoscan::runtime_error_message(sent.error());
      ASSERT_EQ(*sent, 1U);
    }
    auto failed = subscriber.receive_tensors();
    ASSERT_FALSE(failed);
    const bool partial = GetParam() == FaultingTripletSubscriber::Fault::kSecondField;
    const auto expected_error =
        GetParam() == FaultingTripletSubscriber::Fault::kSchemaMetadata
            ? holoscan::ErrorCode::kCodecError
            : (partial ? holoscan::ErrorCode::kNotFound : holoscan::ErrorCode::kProtocolError);
    EXPECT_EQ(failed.error().code, expected_error);
    // Key assertion: acquired owners drop normally; each remaining exact claim releases once,
    // and no partial sample or poisoned sequence survives to prevent bounded recovery.
    EXPECT_EQ(probe->acquired, partial ? 1U : 0U);
    ASSERT_EQ(probe->released.size(), partial ? 2U : 3U);
    const std::size_t first = partial ? 1U : 0U;
    for (std::size_t index = first; index < 3U; ++index)
      EXPECT_EQ(probe->released[index - first],
                probe->last.payload.descriptor_at(index)->local.token);
    EXPECT_EQ(destroyed->load(), 3 * (round + 1));
  }
  probe->fault = FaultingTripletSubscriber::Fault::kNone;
  std::array<void*, 3U> data{};
  {
    const std::array tensors{make_counting_tensor(destroyed, &data[0], 41U),
                             make_counting_tensor(destroyed, &data[1], 42U),
                             make_counting_tensor(destroyed, &data[2], 43U)};
    ASSERT_TRUE(publisher.emit(metadata, tensors));
  }
  {
    auto recovered = subscriber.receive_tensors();
    ASSERT_TRUE(recovered) << holoscan::runtime_error_message(recovered.error());
    EXPECT_EQ(recovered->sample_metadata.sequence, 5U);
    for (std::size_t index = 0U; index < 3U; ++index) {
      EXPECT_EQ(recovered->tensors[index].data(), data[index]);
      EXPECT_EQ(static_cast<const std::uint8_t*>(recovered->tensors[index].data())[0], 41U + index);
    }
  }
  EXPECT_EQ(destroyed->load(), 15);
}
INSTANTIATE_TEST_SUITE_P(PartialAndEnvelope, TripletReceiveRecoveryTest,
                         testing::Values(FaultingTripletSubscriber::Fault::kSecondField,
                                         FaultingTripletSubscriber::Fault::kAggregateBytes,
                                         FaultingTripletSubscriber::Fault::kEnvelopeVersion,
                                         FaultingTripletSubscriber::Fault::kZeroSequence,
                                         FaultingTripletSubscriber::Fault::kSchemaMetadata),
                         [](const testing::TestParamInfo<FaultingTripletSubscriber::Fault>& info) {
                           switch (info.param) {
                             case FaultingTripletSubscriber::Fault::kSecondField:
                               return "SecondField";
                             case FaultingTripletSubscriber::Fault::kAggregateBytes:
                               return "AggregateBytes";
                             case FaultingTripletSubscriber::Fault::kEnvelopeVersion:
                               return "EnvelopeVersion";
                             case FaultingTripletSubscriber::Fault::kZeroSequence:
                               return "ZeroSequence";
                             case FaultingTripletSubscriber::Fault::kSchemaMetadata:
                               return "SchemaMetadata";
                             case FaultingTripletSubscriber::Fault::kNone:
                               return "None";
                           }
                           return "Unknown";
                         });

// Persistent errors are the categories the real catalog sequencer can produce.
// Representative test: SequenceProposalFailureReturnsEveryReservedFieldAndRemainsTerminal.
class SequenceProposalTerminalTest : public testing::TestWithParam<holoscan::ErrorCode> {};

// REQ: CHAN-108
// REQ: CHAN-178
TEST_P(SequenceProposalTerminalTest,
       SequenceProposalFailureReturnsEveryReservedFieldAndRemainsTerminal) {
  // Key setup: reserve three real sidecar fields before rejecting operation-sequence authority.
  //   facade --> sequencer[closed/exhausted] --> manual sidecar; subscriber observes no data
  auto runtime = holoscan::ChannelRuntime::create();
  ASSERT_TRUE(runtime);
  auto options = make_options(holoscan::ChannelQueuePolicy::kBlocking);
  options.max_subscriber_queue_depth = options.subscriber_queue_depth = 1U;
  const auto channel = make_unique_channel_name();
  const auto offsets = triplet_descriptor_offsets();
  auto raw_publisher =
      holoscan::detail::RuntimeChannelBindingAccess::create_tensor_schema_publisher(
          *runtime, channel, sizeof(TripletEnvelope), offsets, options);
  auto raw_subscriber =
      holoscan::detail::RuntimeChannelBindingAccess::create_tensor_schema_subscriber(
          *runtime, channel, sizeof(TripletEnvelope), 3U, options);
  ASSERT_TRUE(raw_publisher);
  ASSERT_TRUE(raw_subscriber);
  auto injected = std::make_unique<SequenceRejectingTripletPublisher>(std::move(*raw_publisher));
  auto* probe = injected.get();
  probe->rejection_code = GetParam();
  auto publisher =
      holoscan::detail::RuntimeChannelBindingAccess::bind_tensor_schema_publisher<TripletPayload>(
          std::move(injected), true);
  auto subscriber =
      holoscan::detail::RuntimeChannelBindingAccess::bind_tensor_schema_subscriber<TripletPayload>(
          std::move(*raw_subscriber), true);
  ASSERT_TRUE(
      wait_until([&] { return publisher.update_connections() && publisher.has_subscribers(); },
                 std::chrono::seconds{2}));
  const auto metadata = triplet_metadata();
  auto destroyed = std::make_shared<std::atomic<int>>(0);
  for (int round = 0; round < 4; ++round) {
    std::array<void*, 3U> data{};
    {
      const std::array tensors{make_counting_tensor(destroyed, &data[0], 11U),
                               make_counting_tensor(destroyed, &data[1], 22U),
                               make_counting_tensor(destroyed, &data[2], 33U)};
      auto failed = publisher.emit(metadata, tensors);
      ASSERT_FALSE(failed);
      EXPECT_EQ(failed.error().code, GetParam());
    }
    EXPECT_EQ(probe->published, 0U);
    EXPECT_EQ(probe->released, static_cast<std::uint32_t>(round + 1));
    EXPECT_EQ(destroyed->load(), 3 * (round + 1));
    auto empty = subscriber.has_samples();
    ASSERT_TRUE(empty);
    EXPECT_FALSE(*empty);
  }
  // Key assertion: cleanup returns every reservation before the original terminal error is
  // reported. Retrying cannot turn a closed or exhausted backend into a successful publication.
  {
    std::array<void*, 3U> data{};
    const std::array tensors{make_counting_tensor(destroyed, &data[0], 51U),
                             make_counting_tensor(destroyed, &data[1], 52U),
                             make_counting_tensor(destroyed, &data[2], 53U)};
    auto terminal = publisher.emit(metadata, tensors);
    ASSERT_FALSE(terminal);
    EXPECT_EQ(terminal.error().code, GetParam());
  }
  EXPECT_EQ(probe->proposal_calls, 5U);
  EXPECT_EQ(probe->published, 0U);
  EXPECT_EQ(probe->released, 5U);
  EXPECT_EQ(destroyed->load(), 15);
  auto empty = subscriber.has_samples();
  ASSERT_TRUE(empty);
  EXPECT_FALSE(*empty);
}
INSTANTIATE_TEST_SUITE_P(ClosedAndExhausted, SequenceProposalTerminalTest,
                         testing::Values(holoscan::ErrorCode::kClosed,
                                         holoscan::ErrorCode::kResourceExhausted),
                         [](const testing::TestParamInfo<holoscan::ErrorCode>& info) {
                           return info.param == holoscan::ErrorCode::kClosed ? "Closed"
                                                                             : "Exhausted";
                         });

// REQ: CHAN-178
// REQ: EXTERNAL-010
TEST(ChannelSchemaPayloadTest, PartialLocalReservationReturnsEarlierFieldsBeforeCapacityRecovery) {
  auto runtime = holoscan::ChannelRuntime::create();
  ASSERT_TRUE(runtime);
  auto options = make_options(holoscan::ChannelQueuePolicy::kBlocking);
  options.max_subscriber_queue_depth = options.subscriber_queue_depth = 1U;
  const auto channel = make_unique_channel_name();
  const auto offsets = triplet_descriptor_offsets();
  auto raw_publisher =
      holoscan::detail::RuntimeChannelBindingAccess::create_tensor_schema_publisher(
          *runtime, channel, sizeof(TripletEnvelope), offsets, options);
  auto raw_subscriber =
      holoscan::detail::RuntimeChannelBindingAccess::create_tensor_schema_subscriber(
          *runtime, channel, sizeof(TripletEnvelope), 3U, options);
  ASSERT_TRUE(raw_publisher);
  ASSERT_TRUE(raw_subscriber);
  auto* reservations = raw_publisher->get();
  auto sequenced = std::make_unique<SequenceRejectingTripletPublisher>(std::move(*raw_publisher));
  auto* probe = sequenced.get();
  probe->reject = false;
  auto publisher =
      holoscan::detail::RuntimeChannelBindingAccess::bind_tensor_schema_publisher<TripletPayload>(
          std::move(sequenced), true);
  auto subscriber =
      holoscan::detail::RuntimeChannelBindingAccess::bind_tensor_schema_subscriber<TripletPayload>(
          std::move(*raw_subscriber), true);
  ASSERT_TRUE(
      wait_until([&] { return publisher.update_connections() && publisher.has_subscribers(); },
                 std::chrono::seconds{2}));
  // Key setup: real capacity is (queued 1 + materializing 1 + staging 1) * 3 fields = 9.
  // Eight one-field reservations leave exactly one record: field zero succeeds, field one fails.
  //   held[8 records] + facade[reserve 0, fail 1] --> sidecar[9 records] --> subscriber
  std::array<holoscan::channel_internal::TensorSchemaPayloadReservation, 8U> held{};
  auto held_destroyed = std::make_shared<std::atomic<int>>(0);
  for (auto& retained : held) {
    void* data{};
    const std::array tensor{make_counting_tensor(held_destroyed, &data, 7U)};
    auto reserved = reservations->reserve_tensors(tensor, true);
    ASSERT_TRUE(reserved) << holoscan::runtime_error_message(reserved.error());
    retained = std::move(*reserved);
  }
  auto destroyed = std::make_shared<std::atomic<int>>(0);
  const auto metadata = triplet_metadata();
  for (int round = 0; round < 4; ++round) {
    {
      std::array<void*, 3U> data{};
      const std::array tensors{make_counting_tensor(destroyed, &data[0], 11U),
                               make_counting_tensor(destroyed, &data[1], 22U),
                               make_counting_tensor(destroyed, &data[2], 33U)};
      auto failed = publisher.emit(metadata, tensors);
      ASSERT_FALSE(failed);
      EXPECT_EQ(failed.error().code, holoscan::ErrorCode::kResourceExhausted);
      EXPECT_EQ(failed.error().message, "Tensor sidecar store is full");
    }
    // Key assertion: the earlier field is released before failure returns, and no sequence
    // proposal or transport submission occurs. Repetition cannot silently leak the last record.
    EXPECT_EQ(destroyed->load(), 3 * (round + 1));
    EXPECT_EQ(held_destroyed->load(), 0);
    EXPECT_EQ(probe->proposal_calls, 0U);
    EXPECT_EQ(probe->published, 0U);
    auto empty = subscriber.has_samples();
    ASSERT_TRUE(empty);
    EXPECT_FALSE(*empty);
  }
  for (auto& retained : held)
    reservations->release_tensor(std::move(retained));
  EXPECT_EQ(held_destroyed->load(), 8);
  std::array<void*, 3U> data{};
  {
    const std::array tensors{make_counting_tensor(destroyed, &data[0], 61U),
                             make_counting_tensor(destroyed, &data[1], 62U),
                             make_counting_tensor(destroyed, &data[2], 63U)};
    ASSERT_TRUE(publisher.emit(metadata, tensors));
  }
  {
    auto recovered = subscriber.receive_tensors();
    ASSERT_TRUE(recovered) << holoscan::runtime_error_message(recovered.error());
    EXPECT_EQ(probe->proposal_calls, 1U);
    EXPECT_EQ(recovered->sample_metadata.sequence, 1U);
    for (std::size_t index = 0U; index < data.size(); ++index) {
      EXPECT_EQ(recovered->tensors[index].data(), data[index]);
      EXPECT_EQ(static_cast<const std::uint8_t*>(recovered->tensors[index].data())[0], 61U + index);
    }
  }
  EXPECT_EQ(destroyed->load(), 15);
}

}  // namespace
