/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <cuda_runtime_api.h>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/diagnostic.hpp>
#include <holoscan/core/domain/tensor.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/sample.hpp>
#include <holoscan/core/tensor_output_loan.hpp>
#include <holoscan/memory/tensor_storage.hpp>
#include <holoscan/memory/unbounded_allocator.hpp>
// Provides generated owning types and schema-trait specializations.
#include <holoscan/schema/sdk_schemas.hpp>  // NOLINT(misc-include-cleaner)
#include <holoscan/sensor_io/sensor_schema_package.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include "compiler/compile_internal.hpp"
#include "compiler/execution_plan_state.hpp"
#include "image_generated.h"
#include "prepared_descriptor_schema_traits.hpp"
#include "runtime/runtime_channel_binding.hpp"
#include "runtime/runtime_channel_binding_test_access.hpp"
#include "runtime/runtime_fanout_test_control.hpp"
#include "runtime/runtime_phase_counters.hpp"
#include "runtime/runtime_test_access.hpp"
#include "tensor_packet_generated.h"

namespace holoscan {
namespace {

using namespace std::chrono_literals;

[[nodiscard]] bool cuda_device_available() {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

template <typename Native>
struct DescriptorOutputScenario;

// REQ: OPERATOR-031
// REQ: OPERATOR-035
// REQ: CHAN-107
// REQ: CHAN-122
// REQ: TENSOR-SCHEMA-005
// REQ: TENSOR-SCHEMA-006
template <>
struct DescriptorOutputScenario<schema::ImageT> {
  static constexpr std::string_view name{"Image"};
  static constexpr std::array<std::uint8_t, 8U> bytes{0U, 1U, 2U, 3U, 4U, 5U, 6U, 7U};

  [[nodiscard]] static schema::ImageT descriptor() {
    schema::ImageT value{};
    value.height = 1;
    value.width = 8;
    value.encoding = schema::ImageEncoding_CUSTOM;
    return value;
  }

  [[nodiscard]] static EmitOptions emit_options() {
    return EmitOptions{
        .capture_time = TimePoint{.timestamp_ns = 1234, .clock_id = ClockId{1U}},
        .frame_id = 9U,
        .trace = TraceContext::root(0xCAFEU),
    };
  }

  [[nodiscard]] static bool matches(const Sample<schema::ImageT>& sample) {
    return sample.data.height == 1 && sample.data.width == 8 &&
           sample.data.encoding == schema::ImageEncoding_CUSTOM &&
           sample.metadata.capture_timestamp_ns == 1234 && sample.metadata.trace_id == 0xCAFEU &&
           sample.metadata.frame_id == 9U && sample.metadata.sequence == 1U;
  }
};

// REQ: CHAN-120
// REQ: OPERATOR-035
template <>
struct DescriptorOutputScenario<schema::TensorPacketT> {
  static constexpr std::string_view name{"TensorPacket"};
  static constexpr std::array<std::uint8_t, 8U> bytes{7U, 6U, 5U, 4U, 3U, 2U, 1U, 0U};

  [[nodiscard]] static schema::TensorPacketT descriptor() {
    schema::TensorPacketT value{};
    value.sequence = 42U;
    value.source = "third-party-camera";
    value.scale = 0.5;
    return value;
  }

  [[nodiscard]] static EmitOptions emit_options() {
    return EmitOptions{
        .capture_time = TimePoint{.timestamp_ns = 4321, .clock_id = ClockId{1U}},
        .frame_id = 11U,
        .trace = TraceContext::root(0xBEEFU),
    };
  }

  [[nodiscard]] static bool matches(const Sample<schema::TensorPacketT>& sample) {
    return sample.data.sequence == 42U && sample.data.source == "third-party-camera" &&
           sample.data.scale == 0.5 && sample.metadata.capture_timestamp_ns == 4321 &&
           sample.metadata.trace_id == 0xBEEFU && sample.metadata.frame_id == 11U &&
           sample.metadata.sequence == 1U;
  }
};

// Captures provider pointer identity and validates descriptor, Tensor, and Sample metadata.
template <typename Native>
struct RuntimeDescriptorOutputProbeState {
  static void reset(const std::uint32_t expected_observations = 1U) {
    const std::lock_guard lock(mutex);
    source_pointer = nullptr;
    observed = false;
    valid = true;
    observations = 0U;
    expected = expected_observations;
    error.reset();
  }

  static void record_source(const void* pointer) {
    const std::lock_guard lock(mutex);
    source_pointer = pointer;
  }

  static void record_sink(const Sample<Native>& sample) {
    const std::lock_guard lock(mutex);
    const Tensor* const tensor = sample.data.data.get();
    const std::uint8_t* const bytes = tensor == nullptr ? nullptr : tensor->data_as<std::uint8_t>();
    valid = valid && tensor != nullptr && tensor->data() == source_pointer &&
            tensor->nbytes() == 8 && tensor->ndim() == 1 &&
            std::ranges::equal(tensor->shape_span(), kShape) && tensor->dtype().code == kDLUInt &&
            tensor->dtype().bits == 8U && tensor->dtype().lanes == 1U && bytes != nullptr &&
            std::ranges::equal(std::span<const std::uint8_t>{bytes, 8U},
                               DescriptorOutputScenario<Native>::bytes) &&
            DescriptorOutputScenario<Native>::matches(sample);
    ++observations;
    observed = observations >= expected;
    cv.notify_all();
  }

  // A projected consumer receives the producer's Tensor field itself rather than the schema root,
  // so the same provider pointer must arrive with no descriptor around it and no copy.
  static void record_projected_sink(const Sample<Tensor>& sample) {
    const std::lock_guard lock(mutex);
    const Tensor& tensor = sample.data;
    const std::uint8_t* const bytes = tensor.data_as<std::uint8_t>();
    valid = valid && tensor.data() == source_pointer && tensor.nbytes() == 8 &&
            tensor.ndim() == 1 && std::ranges::equal(tensor.shape_span(), kShape) &&
            tensor.dtype().code == kDLUInt && tensor.dtype().bits == 8U &&
            tensor.dtype().lanes == 1U && bytes != nullptr &&
            std::ranges::equal(std::span<const std::uint8_t>{bytes, 8U},
                               DescriptorOutputScenario<Native>::bytes);
    ++observations;
    observed = observations >= expected;
    cv.notify_all();
  }

  static void fail(ErrorCode code) {
    {
      const std::lock_guard lock(mutex);
      error = code;
      observed = true;
    }
    cv.notify_all();
  }

  [[nodiscard]] static bool wait() {
    std::unique_lock lock(mutex);
    return cv.wait_for(lock, 5s, [] { return observed; });
  }

  static constexpr std::array<std::int64_t, 1U> kShape{8};
  static inline std::mutex mutex;
  static inline std::condition_variable cv;
  static inline const void* source_pointer{};
  static inline bool observed{};
  static inline bool valid{};
  static inline std::uint32_t observations{};
  static inline std::uint32_t expected{1U};
  static inline std::optional<ErrorCode> error;
};

// Allocates a descriptor Tensor from the output's finite provider-backed pool.
// Used by DescriptorOutputScenarioTest.PreservesProviderBackingAndMetadata.
template <typename Native, MemoryKind Storage = MemoryKind::kHost, bool DerivedCapacity = false>
class RuntimeDescriptorOutputSourceOperator final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    // The non-derived specialization adds literal bounds below.
    // NOLINTNEXTLINE(misc-const-correctness)
    TensorOutputSpec tensor_spec{
        .representation =
            TensorRepresentation{
                .memory_kind = Storage,
                .dtype = DLDataType{kDLUInt, 8U, 1U},
                .rank = 1U,
            },
        .storage = TensorOutputStorage::kRuntimePool,
        .transfer =
            TensorTransferPolicy{
                .foreign_emit_policy = InterfaceTensorEmitPolicy::kCopyIfNeeded,
            },
    };
    auto& builder = spec.output(output, "output").max_emits_per_compute(1U);
    if constexpr (DerivedCapacity) {
      constexpr TensorFieldSelector<Native> kData{
          DescriptorTensorSchemaNativeTraits<Native>::tensor_field_ids[0U], 0U};
      builder.tensor_field(kData).produces_tensor(tensor_spec, tensor_byte_span(8U));
    } else {
      tensor_spec.bounds = tensor_bounds(8U);
      builder.produces_tensor(tensor_spec);
    }
  }

  [[nodiscard]] Contract contract() const override {
    Contract result;
    result.trigger(OnClock{.period = 1ms});
    return result;
  }

  [[nodiscard]] expected<void, Error> compute(ExecutionContext&) override {
    if (emitted_) {
      return {};
    }
    emitted_ = true;

    auto loan = output.allocate_tensor(RuntimeDescriptorOutputProbeState<Native>::kShape);
    if (!loan) {
      return fail(loan.error().code);
    }
    const auto written = loan->write_host_and_commit([](const TensorOutputWriteGuard& writer) {
      RuntimeDescriptorOutputProbeState<Native>::record_source(writer.data());
      std::ranges::copy(DescriptorOutputScenario<Native>::bytes, writer.data_as<std::uint8_t>());
    });
    if (!written) {
      return fail(written.error().code);
    }
    const auto emitted = output.emit_tensor(std::move(*loan),
                                            DescriptorOutputScenario<Native>::descriptor(),
                                            DescriptorOutputScenario<Native>::emit_options());
    if (!emitted) {
      return fail(emitted.error().code);
    }
    return {};
  }

  Output<Native> output;

 private:
  [[nodiscard]] static expected<void, Error> fail(ErrorCode code) {
    RuntimeDescriptorOutputProbeState<Native>::fail(code);
    return make_unexpected(Error{code});
  }

  bool emitted_{};
};

// Verifies that descriptor metadata and the provider Tensor arrive without a data copy.
// Used by DescriptorOutputScenarioTest.PreservesProviderBackingAndMetadata.
template <typename Native, MemoryKind Storage = MemoryKind::kHost>
class RuntimeDescriptorOutputSinkOperator final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.input(input, "input")
        .queue_depth(1U)
        .expects_tensor(TensorInputSpec{
            .representation =
                holoscan::TensorRepresentation{
                    .memory_kind = Storage,
                    .dtype = DLDataType{kDLUInt, 8U, 1U},
                    .rank = 1U,
                },
        });
  }

  [[nodiscard]] Contract contract() const override {
    Contract result;
    result.trigger(OnEach{input});
    return result;
  }

  [[nodiscard]] expected<void, Error> compute(ExecutionContext&) override {
    auto sample = input.receive();
    if (!sample) {
      RuntimeDescriptorOutputProbeState<Native>::fail(sample.error().code);
      return make_unexpected(std::move(sample).error());
    }
    RuntimeDescriptorOutputProbeState<Native>::record_sink(*sample);
    return {};
  }

  Input<Native> input;
};

// Receives Images whose encoding is one value. The producers in these tests promise no
// encoding, so compile admits the connection with a warning and delivery checks the requirement.
// Used by the consumer encoding requirement tests.
class RuntimeEncodingSinkOperator final : public Operator<> {
 public:
  explicit RuntimeEncodingSinkOperator(schema::ImageEncoding accepted) : accepted_(accepted) {}

  void setup(OperatorSpec& spec) override {
    spec.input(input, "input")
        .queue_depth(1U)
        .expects_tensor(TensorInputSpec{
            .representation =
                holoscan::TensorRepresentation{
                    .memory_kind = MemoryKind::kHost,
                    .dtype = DLDataType{kDLUInt, 8U, 1U},
                    .rank = 1U,
                },
        })
        .expects_field(schema::ImageFields::encoding, {accepted_});
  }

  [[nodiscard]] Contract contract() const override {
    Contract result;
    result.trigger(OnEach{input});
    return result;
  }

  [[nodiscard]] expected<void, Error> compute(ExecutionContext&) override {
    auto sample = input.receive();
    if (!sample) {
      RuntimeDescriptorOutputProbeState<schema::ImageT>::fail(sample.error().code);
      return make_unexpected(std::move(sample).error());
    }
    RuntimeDescriptorOutputProbeState<schema::ImageT>::record_sink(*sample);
    return {};
  }

  Input<schema::ImageT> input;

 private:
  schema::ImageEncoding accepted_;
};

// Consumes the producer's Tensor field off a payload-narrowing edge. The port admits a projected
// Tensor and states the contract the producer's field has to satisfy.
// Used by ProjectedTensorEdgeDeliversTheFieldWithoutCopying.
template <typename Native, MemoryKind Storage = MemoryKind::kHost>
class RuntimeProjectedTensorSinkOperator final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.input(input, "input")
        .queue_depth(1U)
        .accepts_projected_tensor()
        .expects_tensor(TensorInputSpec{
            .representation =
                holoscan::TensorRepresentation{
                    .memory_kind = Storage,
                    .dtype = DLDataType{kDLUInt, 8U, 1U},
                    .rank = 1U,
                },
        });
  }

  [[nodiscard]] Contract contract() const override {
    Contract result;
    result.trigger(OnEach{input});
    return result;
  }

  [[nodiscard]] expected<void, Error> compute(ExecutionContext&) override {
    auto sample = input.receive();
    if (!sample) {
      RuntimeDescriptorOutputProbeState<Native>::fail(sample.error().code);
      return make_unexpected(std::move(sample).error());
    }
    RuntimeDescriptorOutputProbeState<Native>::record_projected_sink(*sample);
    return {};
  }

  Input<Tensor> input;
};

struct RuntimeDescriptorStreamBindingProbe {
  static void reset(std::uint32_t expected_mask) {
    const std::lock_guard lock(mutex_);
    expected_mask_ = expected_mask;
    observed_mask_ = 0U;
  }

  static void record(std::uint32_t index) {
    {
      const std::lock_guard lock(mutex_);
      observed_mask_ |= 1U << index;
    }
    cv_.notify_all();
  }

  [[nodiscard]] static bool wait() {
    std::unique_lock lock(mutex_);
    return cv_.wait_for(
        lock, 5s, [] { return (observed_mask_ & expected_mask_) == expected_mask_; });
  }

 private:
  static inline std::mutex mutex_;
  static inline std::condition_variable cv_;
  static inline std::uint32_t expected_mask_{};
  static inline std::uint32_t observed_mask_{};
};

constexpr std::uint32_t kDescriptorRelayProbeIndex = 2U;

// Publishes one host or pooled-device descriptor Tensor and records its completion.
// Used by AllocationFreeInputDoesNotConflictWithCudaOutput.
template <std::uint32_t Index, bool Pooled>
class RuntimeDescriptorStreamBindingSource final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    auto& declaration = spec.output(output, "output").max_emits_per_compute(1U);
    if constexpr (Pooled) {
      declaration.produces_tensor(TensorOutputSpec{
          .representation =
              holoscan::TensorRepresentation{
                  .memory_kind = MemoryKind::kCudaDevice,
                  .dtype = DLDataType{kDLUInt, 8U, 1U},
                  .rank = 1U,
              },
          .bounds = tensor_bounds(8U),
          .storage = TensorOutputStorage::kRuntimePool,
          .transfer =
              TensorTransferPolicy{.foreign_emit_policy = InterfaceTensorEmitPolicy::kCopyIfNeeded},
      });
    } else {
      declaration.produces_tensor(TensorOutputSpec{
          .representation =
              holoscan::TensorRepresentation{
                  .memory_kind = MemoryKind::kHost,
                  .dtype = DLDataType{kDLUInt, 8U, 1U},
                  .rank = 1U,
              },
          .bounds = tensor_bounds(8U),
          .transfer =
              TensorTransferPolicy{.foreign_emit_policy = InterfaceTensorEmitPolicy::kCopyIfNeeded},
      });
    }
  }

  [[nodiscard]] Contract contract() const override {
    Contract result;
    result.trigger(OnClock{.period = 1ms});
    return result;
  }

  [[nodiscard]] expected<void, Error> compute(ExecutionContext& context) override {
    if (emitted_) {
      return {};
    }
    emitted_ = true;

    schema::ImageT descriptor{};
    descriptor.height = 1;
    descriptor.width = 8;
    descriptor.encoding = schema::ImageEncoding_CUSTOM;
    if constexpr (Pooled) {
      constexpr std::array<std::int64_t, 1U> kShape{8};
      auto loan = output.allocate_tensor(TensorLoanRequest{
          .shape = kShape,
          .dtype = DLDataType{kDLUInt, 8U, 1U},
      });
      if (!loan) {
        return make_unexpected(std::move(loan).error());
      }
      auto writer = loan->write(context.cuda_stream());
      if (!writer) {
        return make_unexpected(std::move(writer).error());
      }
      if (cudaMemsetAsync(
              writer->data(), static_cast<int>(Index + 1U), 8U, context.cuda_stream().get()) !=
          cudaSuccess) {
        return make_unexpected(Error{ErrorCode::kFailure});
      }
      auto committed = std::move(*writer).commit();
      if (!committed) {
        return make_unexpected(std::move(committed).error());
      }
      auto emitted = output.emit_tensor(std::move(*loan), descriptor);
      if (!emitted) {
        return make_unexpected(std::move(emitted).error());
      }
    } else {
      auto* storage = new (std::nothrow) std::uint8_t[8U]{};
      if (storage == nullptr) {
        return make_unexpected(Error{ErrorCode::kResourceExhausted});
      }
      constexpr std::array<std::int64_t, 1U> kShape{8};
      auto tensor = make_tensor(kShape,
                                DLDataType{kDLUInt, 8U, 1U},
                                std::nullopt,
                                MemoryStorageType::kSystem,
                                storage,
                                [](void* pointer) -> expected<void, Error> {
                                  delete[] static_cast<std::uint8_t*>(pointer);
                                  return {};
                                });
      if (!tensor) {
        delete[] storage;
        return make_unexpected(std::move(tensor).error());
      }
      descriptor.data = std::make_shared<Tensor>(std::move(*tensor));
      auto emitted = output.emit(std::move(descriptor));
      if (!emitted) {
        return make_unexpected(std::move(emitted).error());
      }
    }
    RuntimeDescriptorStreamBindingProbe::record(Index);
    return {};
  }

  Output<schema::ImageT> output;

 private:
  bool emitted_{};
};

// Joins descriptor inputs onto an independently pooled CUDA Tensor output.
// Used by NonLinearCudaJoinUsesServiceDeviceWithoutFusion.
class RuntimeDescriptorCudaOutputRelay final : public Operator<> {
 public:
  RuntimeDescriptorCudaOutputRelay(bool join, MemoryKind input_memory_kind)
      : join_(join), input_memory_kind_(input_memory_kind) {}

  void setup(OperatorSpec& spec) override {
    const TensorRepresentation input_layout{
        .memory_kind = input_memory_kind_,
        .dtype = DLDataType{kDLUInt, 8U, 1U},
        .rank = 1U,
    };
    spec.input(first, "first")
        .queue_depth(1U)
        .expects_tensor(TensorInputSpec{.representation = input_layout});
    if (join_) {
      spec.input(second, "second")
          .queue_depth(1U)
          .expects_tensor(TensorInputSpec{.representation = input_layout});
    }
    spec.output(output, "output")
        .max_emits_per_compute(1U)
        .produces_tensor(TensorOutputSpec{
            .representation =
                holoscan::TensorRepresentation{
                    .memory_kind = MemoryKind::kCudaDevice,
                    .dtype = DLDataType{kDLUInt, 8U, 1U},
                    .rank = 1U,
                },
            .bounds = tensor_bounds(8U),
            .storage = TensorOutputStorage::kRuntimePool,
        });
  }

  [[nodiscard]] Contract contract() const override {
    Contract result;
    if (join_) {
      result.trigger(OnAnyInput{});
    } else {
      result.trigger(OnEach{first});
    }
    return result;
  }

  [[nodiscard]] expected<void, Error> compute([[maybe_unused]] ExecutionContext& context) override {
    auto received = first.receive();
    if (!received && join_) {
      received = second.receive();
    }
    if (!received) {
      return make_unexpected(std::move(received).error());
    }
    RuntimeDescriptorStreamBindingProbe::record(kDescriptorRelayProbeIndex);
    return {};
  }

  Input<schema::ImageT> first;
  Input<schema::ImageT> second;
  Output<Tensor> output;

 private:
  bool join_{};
  MemoryKind input_memory_kind_{MemoryKind::kUnknown};
};

// Thread-safe probe for the fanout stream test. Tracks two application CUDA
// streams: blocked_stream is held via a host callback to force the source into
// pool exhaustion while quick_stream completes immediately. Detects premature
// slot reuse by comparing subsequent allocation pointers against the first.

// Graph topology:
//   descriptor source --[queue_depth=1, direct retained]--> descriptor sink
//                     `--[when Fanout=true]---------------> second descriptor sink
// The allocation declaration materializes one provider-owned pool for either generated schema.
template <typename Native, MemoryKind Storage = MemoryKind::kHost, bool Fanout = false,
          bool DerivedCapacity = false>
[[nodiscard]] ExecutionPlan make_runtime_descriptor_output_plan() {
  Graph graph{Storage == MemoryKind::kCudaManaged ? "runtime-descriptor-output-managed"
                                                  : "runtime-descriptor-output-host"};
  auto source =
      graph.op<RuntimeDescriptorOutputSourceOperator<Native, Storage, DerivedCapacity>>("source");
  auto sink = graph.op<RuntimeDescriptorOutputSinkOperator<Native, Storage>>("sink");
  graph.add_flow(source->output, sink->input, ConnectionOptions{.queue_depth = 1U});
  if constexpr (Fanout) {
    auto second_sink =
        graph.op<RuntimeDescriptorOutputSinkOperator<Native, Storage>>("second-sink");
    graph.add_flow(source->output, second_sink->input, ConnectionOptions{.queue_depth = 1U});
  }
  const ClockKey default_clock = graph.add_clock<RealtimeClock>("runtime-test-clock");
  graph.set_default_clock(default_clock);
  CompileOptions options;
  if constexpr (Storage == MemoryKind::kCudaManaged) {
    options.deployment.bind_tensor_output_device(TensorOutputDevicePlacement{
        .operator_path = "source",
        .output_port = "output",
        .device = DeviceId{0},
    });
  }
  return compile(graph, std::move(options));
}

// Graph topology:
//   descriptor source --[queue_depth=1, projects the only Tensor field]--> Tensor sink
// The schema declares one Tensor field, so add_flow names it implicitly and the producer's
// port-level pool is the projected edge's provider.
[[nodiscard]] ExecutionPlan make_runtime_projected_tensor_plan() {
  Graph graph{"runtime-projected-tensor"};
  auto source = graph.op<RuntimeDescriptorOutputSourceOperator<schema::ImageT>>("source");
  auto sink = graph.op<RuntimeProjectedTensorSinkOperator<schema::ImageT>>("sink");
  graph.add_flow(source->output, sink->input, ConnectionOptions{.queue_depth = 1U});
  const ClockKey default_clock = graph.add_clock<RealtimeClock>("runtime-test-clock");
  graph.set_default_clock(default_clock);
  return compile(graph, CompileOptions{});
}

template <typename Native>
class DescriptorOutputScenarioTest : public testing::Test {};

using DescriptorOutputNatives = testing::Types<schema::ImageT, schema::TensorPacketT>;

struct DescriptorOutputScenarioNames {
  template <typename Native>
  static std::string GetName(int) {
    return std::string{DescriptorOutputScenario<Native>::name};
  }
};

TYPED_TEST_SUITE(DescriptorOutputScenarioTest, DescriptorOutputNatives,
                 DescriptorOutputScenarioNames);

TYPED_TEST(DescriptorOutputScenarioTest, PreservesProviderBackingAndMetadata) {
  using Probe = RuntimeDescriptorOutputProbeState<TypeParam>;
  Probe::reset();
  const ExecutionPlan plan = make_runtime_descriptor_output_plan<TypeParam>();
  ASSERT_TRUE(plan.ok()) << plan.json();
  ASSERT_EQ(plan.tensor_allocations().size(), 1U);
  EXPECT_EQ(plan.tensor_allocations().front().bounds.max_rank, 1U);
  EXPECT_EQ(plan.tensor_allocations().front().bounds.max_byte_span, 8U);
  ASSERT_EQ(plan.payload_edges().size(), 1U);
  EXPECT_EQ(plan.payload_edges().front().payload_identity.payload_kind,
            PayloadKind::kDescriptorBacked);

  RunSession session = run_async(plan);
  const bool observed = Probe::wait();
  session.request_stop();
  session.wait();

  ASSERT_TRUE(observed) << (session.diagnostics().empty() ? "no runtime diagnostic"
                                                          : session.diagnostics().front().token);
  EXPECT_EQ(session.termination(), RunTermination::kStopped);
  EXPECT_TRUE(session.diagnostics().empty())
      << (session.diagnostics().empty() ? "" : session.diagnostics().front().token);
  const std::lock_guard lock(Probe::mutex);
  EXPECT_FALSE(Probe::error.has_value());
  EXPECT_TRUE(Probe::valid);
}

// A payload-narrowing edge hands the consumer the producer's own field storage, so the Tensor that
// arrives must be the provider allocation itself rather than a copy of it.
//
// REQ: GRAPH-045
// REQ: GRAPH-048
// REQ: GRAPH-051
TEST(RunSessionDescriptorOutput, ProjectedTensorEdgeDeliversTheFieldWithoutCopying) {
  using Probe = RuntimeDescriptorOutputProbeState<schema::ImageT>;
  Probe::reset();
  const ExecutionPlan plan = make_runtime_projected_tensor_plan();
  ASSERT_TRUE(plan.ok()) << plan.json();
  ASSERT_EQ(plan.payload_edges().size(), 1U);
  const auto& edge = plan.payload_edges().front();
  ASSERT_TRUE(edge.tensor_projection);
  // The edge still carries the producer's schema sample; narrowing is recorded per subscriber.
  EXPECT_EQ(edge.payload_identity.kind, PayloadIdentityKind::kSchema);
  // The artifact has to name the projected field, otherwise two plans that deliver different
  // Tensor members of the same schema would serialize identically and share one plan digest.
  EXPECT_NE(plan.json().find("\"tensor_projection\":{\"field_id\":"), std::string::npos);

  RunSession session = run_async(plan);
  const bool observed = Probe::wait();
  session.request_stop();
  session.wait();

  ASSERT_TRUE(observed) << (session.diagnostics().empty() ? "no runtime diagnostic"
                                                          : session.diagnostics().front().token);
  EXPECT_EQ(session.termination(), RunTermination::kStopped);
  EXPECT_TRUE(session.diagnostics().empty())
      << (session.diagnostics().empty() ? "" : session.diagnostics().front().token);
  const std::lock_guard lock(Probe::mutex);
  EXPECT_FALSE(Probe::error.has_value())
      << static_cast<std::uint32_t>(Probe::error.value_or(ErrorCode::kInvalidArgument));
  EXPECT_TRUE(Probe::valid);
}

// The application states that the source emits RGB8 images, but the source emits an
// uninterpreted one. The emit fails at the source and names the field, the value, and the promise.
// REQ: SCHEMA-021
TEST(RunSessionDescriptorOutput, AnEncodingOutsideThePromiseFailsAtTheSource) {
  using Probe = RuntimeDescriptorOutputProbeState<schema::ImageT>;
  Probe::reset();
  Graph graph{"runtime-descriptor-output-encoding"};
  auto source = graph.op<RuntimeDescriptorOutputSourceOperator<schema::ImageT>>("source");
  auto sink = graph.op<RuntimeDescriptorOutputSinkOperator<schema::ImageT>>("sink");
  graph.configure(source->output)
      .produces_field(schema::ImageFields::encoding, {schema::ImageEncoding_RGB8});
  graph.add_flow(source->output, sink->input, ConnectionOptions{.queue_depth = 1U});
  graph.set_default_clock(graph.add_clock<RealtimeClock>("runtime-test-clock"));
  const ExecutionPlan plan = compile(graph, CompileOptions{});
  ASSERT_TRUE(plan.ok()) << plan.json();

  RunSession session = run_async(plan);
  const bool observed = Probe::wait();
  session.request_stop();
  session.wait();

  ASSERT_TRUE(observed);
  {
    const std::lock_guard lock(Probe::mutex);
    EXPECT_EQ(Probe::error, ErrorCode::kInvalidArgument);
    EXPECT_EQ(Probe::observations, 0U);
  }
  const auto diagnostics = session.diagnostics();
  const auto found =
      std::ranges::find(diagnostics, "RUNTIME_OPERATOR_CALLBACK_FAILED", &Diagnostic::token);
  ASSERT_NE(found, diagnostics.end());
  ASSERT_TRUE(found->detail.has_value());
  EXPECT_EQ(found->detail->port_name, "output");
  ASSERT_EQ(found->detail->mismatches.size(), 1U);
  EXPECT_EQ(found->detail->mismatches.front().field, "encoding");
  EXPECT_EQ(found->detail->mismatches.front().provided, "CUSTOM");
  EXPECT_EQ(found->detail->mismatches.front().required, "RGB8");
}

// Graph topology:
//   source (promises no encoding, emits CUSTOM) --> sink (accepts `first`)
//                                               `-> second-sink (accepts `second`, when set)
[[nodiscard]] ExecutionPlan make_encoding_requirement_plan(
    schema::ImageEncoding first, std::optional<schema::ImageEncoding> second = std::nullopt) {
  Graph graph{"runtime-descriptor-encoding-requirement"};
  auto source = graph.op<RuntimeDescriptorOutputSourceOperator<schema::ImageT>>("source");
  auto sink = graph.op<RuntimeEncodingSinkOperator>("sink", first);
  graph.add_flow(source->output, sink->input, ConnectionOptions{.queue_depth = 1U});
  if (second) {
    auto second_sink = graph.op<RuntimeEncodingSinkOperator>("second-sink", *second);
    graph.add_flow(source->output, second_sink->input, ConnectionOptions{.queue_depth = 1U});
  }
  graph.set_default_clock(graph.add_clock<RealtimeClock>("runtime-test-clock"));
  return compile(graph, CompileOptions{});
}

[[nodiscard]] bool relaxed_encoding(const ExecutionPlan& plan) {
  const auto diagnostics = plan.diagnostics();
  return std::ranges::any_of(diagnostics, [](const Diagnostic& diagnostic) {
    return diagnostic.token == "PORT_CONTRACT_RELAXED" &&
           diagnostic.severity == DiagnosticSeverity::kWarning;
  });
}

// The producer promises no encoding, so compile admits the connection with a warning. The consumer
// still never receives an encoding it does not accept: the emit fails and names both ends.
// REQ: SCHEMA-021
TEST(RunSessionDescriptorOutput, AnEncodingTheConsumerDoesNotAcceptFailsTheEmit) {
  using Probe = RuntimeDescriptorOutputProbeState<schema::ImageT>;
  Probe::reset();
  const ExecutionPlan plan = make_encoding_requirement_plan(schema::ImageEncoding_RGB8);
  ASSERT_TRUE(plan.ok()) << plan.json();
  EXPECT_TRUE(relaxed_encoding(plan)) << plan.json();

  RunSession session = run_async(plan);
  const bool observed = Probe::wait();
  session.request_stop();
  session.wait();

  ASSERT_TRUE(observed);
  {
    const std::lock_guard lock(Probe::mutex);
    EXPECT_EQ(Probe::error, ErrorCode::kInvalidArgument);
    EXPECT_EQ(Probe::observations, 0U);
  }
  const auto diagnostics = session.diagnostics();
  const auto found =
      std::ranges::find(diagnostics, "RUNTIME_OPERATOR_CALLBACK_FAILED", &Diagnostic::token);
  ASSERT_NE(found, diagnostics.end());
  ASSERT_TRUE(found->detail.has_value());
  EXPECT_EQ(found->detail->port_name, "output");
  EXPECT_EQ(found->detail->related_operator_path, "sink");
  EXPECT_EQ(found->detail->related_port_name, "input");
  ASSERT_EQ(found->detail->mismatches.size(), 1U);
  EXPECT_EQ(found->detail->mismatches.front().field, "encoding");
  EXPECT_EQ(found->detail->mismatches.front().provided, "CUSTOM");
  EXPECT_EQ(found->detail->mismatches.front().required, "RGB8");
}

// The same unproved connection delivers every value the consumer accepts.
// REQ: SCHEMA-021
TEST(RunSessionDescriptorOutput, AnEncodingTheConsumerAcceptsIsDelivered) {
  using Probe = RuntimeDescriptorOutputProbeState<schema::ImageT>;
  Probe::reset();
  const ExecutionPlan plan = make_encoding_requirement_plan(schema::ImageEncoding_CUSTOM);
  ASSERT_TRUE(plan.ok()) << plan.json();
  EXPECT_TRUE(relaxed_encoding(plan)) << plan.json();

  RunSession session = run_async(plan);
  const bool observed = Probe::wait();
  session.request_stop();
  session.wait();

  ASSERT_TRUE(observed);
  EXPECT_EQ(session.termination(), RunTermination::kStopped);
  const std::lock_guard lock(Probe::mutex);
  EXPECT_FALSE(Probe::error.has_value());
  EXPECT_EQ(Probe::observations, 1U);
  EXPECT_TRUE(Probe::valid);
}

// A fanout delivers through HoloMQ, so each subscriber checks its own requirement when the message
// arrives. A subscriber that does not accept the encoding fails the run and names its connection;
// the other subscriber's requirement does not excuse it.
// REQ: SCHEMA-021
TEST(RunSessionDescriptorOutput, AFanoutSubscriberRejectsAnEncodingItDoesNotAccept) {
  using Probe = RuntimeDescriptorOutputProbeState<schema::ImageT>;
  Probe::reset();
  const ExecutionPlan plan =
      make_encoding_requirement_plan(schema::ImageEncoding_CUSTOM, schema::ImageEncoding_RGB8);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto state = detail::ExecutionPlanAccess::retain(plan);
  ASSERT_NE(state, nullptr);
  const auto service =
      std::ranges::find_if(state->process_local_channel_services, [](const auto& row) {
        return row.payload_identity.payload_kind == PayloadKind::kDescriptorBacked;
      });
  ASSERT_NE(service, state->process_local_channel_services.end());
  ASSERT_EQ(service->delivery_kind, detail::ProcessLocalChannelDeliveryKind::kHoloMQ);

  RunSession session = run_async(plan);
  for (int waited = 0; waited < 50 && !session.wait_for(100ms); ++waited) {
  }
  session.request_stop();
  session.wait();

  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  std::string messages;
  for (const Diagnostic& diagnostic : session.diagnostics()) {
    messages += diagnostic.token + ": " +
                (diagnostic.detail ? diagnostic.detail->error.message : std::string{}) + "\n";
  }
  EXPECT_NE(messages.find("Schema sample on connection source.output -> second-sink.input "
                          "violated its field requirement: encoding provided=CUSTOM, "
                          "required=RGB8"),
            std::string::npos)
      << messages;
}

// Hold the producer before its post-compute drain so the real pump must report the rejection.
// Used by PumpFailureRetainsRejectedEncodingCause; no injected Error or logging barrier is needed.
class WaitForChannelFailureBeforeRetirement final
    : public detail::RuntimeChannelSessionBindTestControl {
 public:
  [[nodiscard]] expected<void, Error> bind(
      detail::RuntimeChannelSession& session) noexcept override {
    session_ = &session;
    return detail::RuntimeChannelSessionTestAccess::set_activation_retirement_observer(
        session,
        this,
        [](void* state, VertexId, std::uint64_t, bool) noexcept -> expected<void, Error> {
          auto& self = *static_cast<WaitForChannelFailureBeforeRetirement*>(state);
          const auto deadline = std::chrono::steady_clock::now() + 5s;
          do {
            if (!self.session_->status()) {
              self.observed_.store(true, std::memory_order_release);
              return {};
            }
            std::this_thread::yield();
          } while (std::chrono::steady_clock::now() < deadline);
          return {};
        });
  }

  [[nodiscard]] bool observed() const noexcept { return observed_.load(std::memory_order_acquire); }

 private:
  detail::RuntimeChannelSession* session_{};
  std::atomic_bool observed_{};
};

// REQ: SCHEMA-021
// REQ: EXPECTED-030
TEST(RunSessionDescriptorOutput, PumpFailureRetainsRejectedEncodingCause) {
  using Probe = RuntimeDescriptorOutputProbeState<schema::ImageT>;
  Probe::reset();
  const ExecutionPlan baseline =
      make_encoding_requirement_plan(schema::ImageEncoding_CUSTOM, schema::ImageEncoding_RGB8);
  ASSERT_TRUE(baseline.ok()) << baseline.json();
  const auto control = std::make_shared<WaitForChannelFailureBeforeRetirement>();
  // Key setup: the pump consumes a real invalid descriptor while the producer's cut is held.
  const ExecutionPlan plan = detail::RuntimeTestPlanAccess::with_channel_session_bind_test_control(
      detail::RuntimeTestPlanAccess::force_process_local_channel_pump_for_test(baseline), control);
  RunSession session = run_async(plan);
  const bool finished = session.wait_for(10s);
  session.request_stop();
  session.wait();

  ASSERT_TRUE(finished);
  ASSERT_TRUE(control->observed());
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  const auto diagnostics = session.diagnostics();
  const auto found = std::ranges::find_if(diagnostics, [](const Diagnostic& diagnostic) {
    return diagnostic.detail &&
           diagnostic.detail->error.message ==
               "Schema sample on connection source.output -> second-sink.input "
               "violated its field requirement: encoding provided=CUSTOM, required=RGB8";
  });
  // Key assertion: a code-only poll of a pump failure still projects its owned cause to the user.
  ASSERT_NE(found, diagnostics.end()) << format_diagnostics(diagnostics, {});
  EXPECT_EQ(found->token, "RUNTIME_READINESS_BINDING_UNAVAILABLE");
  EXPECT_EQ(found->detail->error.code, ErrorCode::kProtocolError);
  EXPECT_FALSE(found->detail->truncated);
}

// REQ: COMPILE-067
TEST(RunSessionDescriptorOutput, DerivedFieldCapacityPreservesBackingAndRetirementPath) {
  using Probe = RuntimeDescriptorOutputProbeState<schema::ImageT>;
  Probe::reset();
  // Key setup: compile a singular descriptor field whose pool bytes come from cold derivation.
  const ExecutionPlan plan =
      make_runtime_descriptor_output_plan<schema::ImageT, MemoryKind::kHost, false, true>();
  ASSERT_TRUE(plan.ok()) << plan.json();
  ASSERT_EQ(plan.tensor_byte_span_derivations().size(), 1U);
  ASSERT_EQ(plan.tensor_allocations().size(), 1U);
  EXPECT_EQ(plan.tensor_allocations().front().bounds.max_byte_span, 8U);

  RunSession session = run_async(plan);
  const bool observed = Probe::wait();
  session.request_stop();
  session.wait();

  // Key assertion: Runtime sees only the ordinary pool plan and preserves the exact provider
  // pointer through publication, delivery, and normal session retirement.
  ASSERT_TRUE(observed) << (session.diagnostics().empty() ? "no runtime diagnostic"
                                                          : session.diagnostics().front().token);
  EXPECT_EQ(session.termination(), RunTermination::kStopped);
  EXPECT_TRUE(session.diagnostics().empty())
      << (session.diagnostics().empty() ? "" : session.diagnostics().front().token);
  const std::lock_guard lock(Probe::mutex);
  EXPECT_FALSE(Probe::error.has_value());
  EXPECT_TRUE(Probe::valid);
}

// A process-local pinned descriptor pool is host-synchronized and has no CUDA device obligation.
// Its HoloMQ fanout retains that device-free service contract while sharing the provider backing.
// REQ: CHAN-107
// REQ: TENSOR-SCHEMA-005
TEST(RunSessionDescriptorOutput, PinnedHostHoloMQFanoutNeedsNoDeviceBinding) {
  if (cudaFree(nullptr) != cudaSuccess) {
    GTEST_SKIP() << "CUDA pinned allocation is unavailable";
  }
  using Probe = RuntimeDescriptorOutputProbeState<schema::ImageT>;
  Probe::reset(2U);
  // Key setup: compile a singular pinned-host Image descriptor output with two subscribers so
  // process-local delivery uses HoloMQ without assigning a private CUDA device to the pool.
  const ExecutionPlan plan =
      make_runtime_descriptor_output_plan<schema::ImageT, MemoryKind::kPinnedHost, true>();
  ASSERT_TRUE(plan.ok()) << plan.json();
  ASSERT_EQ(plan.tensor_allocations().size(), 1U);
  EXPECT_EQ(plan.tensor_allocations().front().memory_kind, MemoryKind::kPinnedHost);
  EXPECT_FALSE(plan.tensor_allocations().front().device.valid());
  const auto state = detail::ExecutionPlanAccess::retain(plan);
  ASSERT_NE(state, nullptr);
  const auto service =
      std::ranges::find_if(state->process_local_channel_services, [](const auto& row) {
        return row.payload_identity.payload_kind == PayloadKind::kDescriptorBacked;
      });
  ASSERT_NE(service, state->process_local_channel_services.end());
  EXPECT_EQ(service->delivery_kind, detail::ProcessLocalChannelDeliveryKind::kHoloMQ);
  EXPECT_EQ(service->tensor_memory_kind, MemoryKind::kPinnedHost);
  EXPECT_FALSE(service->tensor_device.valid());

  RunSession session = run_async(plan);
  const bool observed = Probe::wait();
  session.request_stop();
  session.wait();

  // Key assertion: both HoloMQ subscribers receive the same pinned backing without a runtime
  // port-binding diagnostic or a fabricated CUDA device requirement.
  ASSERT_TRUE(observed) << (session.diagnostics().empty() ? "no runtime diagnostic"
                                                          : session.diagnostics().front().token);
  EXPECT_EQ(session.termination(), RunTermination::kStopped);
  EXPECT_TRUE(session.diagnostics().empty())
      << (session.diagnostics().empty() ? "" : session.diagnostics().front().token);
  const std::lock_guard lock(Probe::mutex);
  EXPECT_FALSE(Probe::error.has_value());
  EXPECT_TRUE(Probe::valid);
}

// A process-local singular descriptor retains its managed-memory layout through direct delivery.
// REQ: COMPILE-049
// REQ: TENSOR-SCHEMA-005
TEST(RunSessionDescriptorOutput, ManagedTensorPreservesPassThroughLayout) {
  if (!cuda_device_available()) {
    GTEST_SKIP() << "CUDA device 0 is unavailable";
  }
  using Probe = RuntimeDescriptorOutputProbeState<schema::ImageT>;
  Probe::reset();
  // Key setup: allocate the descriptor Tensor from a managed-memory output pool and deliver it
  // through the process-local direct-retained path.
  const ExecutionPlan plan =
      make_runtime_descriptor_output_plan<schema::ImageT, MemoryKind::kCudaManaged>();
  ASSERT_TRUE(plan.ok()) << plan.json();
  ASSERT_EQ(plan.tensor_allocations().size(), 1U);
  EXPECT_EQ(plan.tensor_allocations().front().memory_kind, MemoryKind::kCudaManaged);
  EXPECT_EQ(plan.tensor_allocations().front().device, DeviceId{0});
  const auto state = detail::ExecutionPlanAccess::retain(plan);
  ASSERT_NE(state, nullptr);
  const auto service =
      std::ranges::find_if(state->process_local_channel_services, [](const auto& row) {
        return row.payload_identity.payload_kind == PayloadKind::kDescriptorBacked;
      });
  ASSERT_NE(service, state->process_local_channel_services.end());
  EXPECT_EQ(service->tensor_memory_kind, MemoryKind::kCudaManaged);
  EXPECT_EQ(service->tensor_device, DeviceId{0});

  RunSession session = run_async(plan);
  const bool observed = Probe::wait();
  session.request_stop();
  session.wait();

  // Key assertion: the managed Tensor reaches the sink without a layout-contract rejection or
  // replacement of its provider-owned backing.
  ASSERT_TRUE(observed) << (session.diagnostics().empty() ? "no runtime diagnostic"
                                                          : session.diagnostics().front().token);
  EXPECT_EQ(session.termination(), RunTermination::kStopped);
  EXPECT_TRUE(session.diagnostics().empty())
      << (session.diagnostics().empty() ? "" : session.diagnostics().front().token);
  const std::lock_guard lock(Probe::mutex);
  EXPECT_FALSE(Probe::error.has_value());
  EXPECT_TRUE(Probe::valid);
}

// An allocation-free descriptor input does not contribute a device obligation. An unrelated
// CUDA output on the same Operator remains sufficient to select the worker stream.
// Graph topology:
//   descriptor source --[host Image]--> relay --[CUDA Tensor]--> (unconnected output)
// REQ: COMPILE-049
// REQ: TENSOR-SCHEMA-005
TEST(RunSessionDescriptorOutput, AllocationFreeInputDoesNotConflictWithCudaOutput) {
  if (!cuda_device_available()) {
    GTEST_SKIP() << "CUDA device 0 is unavailable";
  }
  RuntimeDescriptorStreamBindingProbe::reset((1U << 0U) | (1U << kDescriptorRelayProbeIndex));
  Graph graph{"runtime-descriptor-allocation-free-input"};
  auto source = graph.op<RuntimeDescriptorStreamBindingSource<0U, false>>("source");
  auto relay = graph.op<RuntimeDescriptorCudaOutputRelay>("relay", false, MemoryKind::kHost);
  // Key setup: the relay has an unrelated CUDA allocation but receives an allocation-free
  // descriptor, so only the declared output contributes a device obligation.
  graph.add_flow(source->output, relay->first, ConnectionOptions{.queue_depth = 1U});
  graph.set_default_clock(graph.add_clock<RealtimeClock>("runtime-test-clock"));
  CompileOptions options;
  options.deployment.bind_tensor_output_device(TensorOutputDevicePlacement{
      .operator_path = "relay",
      .output_port = "output",
      .device = DeviceId{0},
  });

  const ExecutionPlan plan = compile(graph, std::move(options));
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto state = detail::ExecutionPlanAccess::retain(plan);
  ASSERT_NE(state, nullptr);
  const auto service =
      std::ranges::find_if(state->process_local_channel_services, [](const auto& row) {
        return row.payload_identity.payload_kind == PayloadKind::kDescriptorBacked;
      });
  ASSERT_NE(service, state->process_local_channel_services.end());
  EXPECT_EQ(service->delivery_kind, detail::ProcessLocalChannelDeliveryKind::kDirectRetained);
  EXPECT_TRUE(service->tensor_pool_id.empty());
  EXPECT_FALSE(service->tensor_device.valid());

  RunSession session = run_async(plan);
  const bool observed = RuntimeDescriptorStreamBindingProbe::wait();
  session.request_stop();
  session.wait();

  // Key assertion: the allocation-free descriptor leaves the CUDA worker stream unambiguous.
  EXPECT_TRUE(observed) << (session.diagnostics().empty() ? "no source callback"
                                                          : session.diagnostics().front().token);
  EXPECT_TRUE(session.diagnostics().empty())
      << (session.diagnostics().empty() ? "" : session.diagnostics().front().token);
}

// Two same-device descriptor inputs intentionally lack strict-linear fusion evidence. Their
// compiler-owned service contracts still select the relay's process/device stream, while normal
// readiness fences remain enabled.
// Graph topology:
//   first source  --[CUDA Image]--+
//                                +--> relay --[CUDA Tensor]--> (unconnected output)
//   second source --[CUDA Image]--+
// REQ: COMPILE-049
// REQ: COMPILE-086
// REQ: COMPILE-090
// REQ: COMPILE-097
// REQ: RUNTIME-056
// REQ: TENSOR-SCHEMA-005
TEST(RunSessionDescriptorOutput, NonLinearCudaJoinUsesServiceDeviceWithoutFusion) {
  if (!cuda_device_available()) {
    GTEST_SKIP() << "CUDA device 0 is unavailable";
  }
  RuntimeDescriptorStreamBindingProbe::reset((1U << 0U) | (1U << 1U) |
                                             (1U << kDescriptorRelayProbeIndex));
  Graph graph{"runtime-descriptor-cuda-join"};
  auto first = graph.op<RuntimeDescriptorStreamBindingSource<0U, true>>("first-source");
  auto second = graph.op<RuntimeDescriptorStreamBindingSource<1U, true>>("second-source");
  auto relay = graph.op<RuntimeDescriptorCudaOutputRelay>("relay", true, MemoryKind::kCudaDevice);
  // Key setup: the join consumes two CUDA descriptor services and owns an unrelated CUDA
  // allocation, while the two incoming edges intentionally cannot be strict-linear fusions.
  graph.add_flow(first->output, relay->first, ConnectionOptions{.queue_depth = 1U});
  graph.add_flow(second->output, relay->second, ConnectionOptions{.queue_depth = 1U});
  graph.partition("runtime-descriptor-cuda-join-first").add(first);
  graph.partition("runtime-descriptor-cuda-join-second").add(second);
  graph.partition("runtime-descriptor-cuda-join-relay").add(relay);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("runtime-test-clock"));
  CompileOptions options;
  for (const std::string_view operator_path : {"first-source", "second-source", "relay"}) {
    options.deployment.bind_tensor_output_device(TensorOutputDevicePlacement{
        .operator_path = std::string{operator_path},
        .output_port = "output",
        .device = DeviceId{0},
    });
  }

  const ExecutionPlan plan = compile(graph, std::move(options));
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto state = detail::ExecutionPlanAccess::retain(plan);
  ASSERT_NE(state, nullptr);
  std::vector<EdgeId> descriptor_edges;
  for (const auto& subscriber : state->process_local_channel_subscribers) {
    const auto service = std::ranges::find_if(
        state->process_local_channel_services,
        [&](const auto& row) { return row.service_id == subscriber.service_id; });
    if (service != state->process_local_channel_services.end() &&
        service->payload_identity.payload_kind == PayloadKind::kDescriptorBacked) {
      EXPECT_EQ(service->delivery_kind, detail::ProcessLocalChannelDeliveryKind::kDirectRetained);
      EXPECT_FALSE(service->tensor_pool_id.empty());
      EXPECT_EQ(service->tensor_memory_kind, MemoryKind::kCudaDevice);
      EXPECT_EQ(service->tensor_device, DeviceId{0});
      descriptor_edges.push_back(subscriber.edge);
    }
  }
  ASSERT_EQ(descriptor_edges.size(), 2U);
  ASSERT_EQ(state->tensor_device_resources.size(), 1U);
  ASSERT_EQ(state->cuda_compute_streams.size(), 3U);
  ASSERT_EQ(state->operator_cuda_stream_bindings.size(), 3U);
  EXPECT_NE(state->operator_cuda_stream_bindings[0].stream_id,
            state->operator_cuda_stream_bindings[1].stream_id);
  EXPECT_NE(state->operator_cuda_stream_bindings[0].stream_id,
            state->operator_cuda_stream_bindings[2].stream_id);
  EXPECT_NE(state->operator_cuda_stream_bindings[1].stream_id,
            state->operator_cuda_stream_bindings[2].stream_id);
  for (const EdgeId edge : descriptor_edges) {
    EXPECT_TRUE(std::ranges::all_of(state->cuda_compute_streams, [&](const auto& stream) {
      return std::ranges::find(stream.fused_linear_edges, edge) == stream.fused_linear_edges.end();
    }));
  }

  RunSession session = run_async(plan);
  const bool observed = RuntimeDescriptorStreamBindingProbe::wait();
  session.request_stop();
  session.wait();

  // Key assertion: each non-fused service resolves its consumer's exact partition stream.
  EXPECT_TRUE(observed) << (session.diagnostics().empty() ? "not all source callbacks ran"
                                                          : session.diagnostics().front().token);
  EXPECT_TRUE(session.diagnostics().empty())
      << (session.diagnostics().empty() ? "" : session.diagnostics().front().token);
}

// Descriptor-backed ImageT fanout across execution partitions for the private fanout experiment.
// Each image carries its publication order in its Tensor bytes; each sink requires strictly
// increasing values.
//
// The completion case gives both connections room for every image, so the run never meets
// backpressure however the lanes are scheduled. The pressure case gates the slow sink and lets the
// source publish only once the fast sink holds every earlier image, so the first publication that
// fails is the one the gated sink has no room for; the test checks that outcome explicitly.
struct RuntimeImageFanoutExperimentProbe {
  static constexpr std::uint32_t kComputeCalls = 64U;
  // The gated sink fills within a few images; more successes than this mean no pressure arose.
  static constexpr std::uint32_t kMaximumPressureEmits = 12U;
  static constexpr int kNoOutcome = -1;
  static constexpr int kNoPressure = -2;
  static inline std::atomic<bool> pressure{};
  static inline std::atomic<bool> release_slow{};
  static inline std::atomic<int> outcome{kNoOutcome};
  static inline std::atomic<std::uint32_t> emitted{};
  static inline std::array<std::atomic<std::uint32_t>, 2U> received{};
  static inline std::array<std::atomic<std::uint32_t>, 2U> last_value{};
  static inline std::atomic<bool> order_violation{};

  static void reset(const bool under_pressure) {
    pressure.store(under_pressure);
    release_slow.store(false);
    outcome.store(kNoOutcome);
    emitted.store(0U);
    for (auto& count : received) {
      count.store(0U);
    }
    for (auto& value : last_value) {
      value.store(0U);
    }
    order_violation.store(false);
  }

  // Ends the pressure case: records why the source stopped publishing and opens the gate.
  static void settle(const int code) {
    outcome.store(code);
    release_slow.store(true);
  }

  template <typename Predicate>
  [[nodiscard]] static bool wait_for(Predicate predicate) {
    const auto deadline = std::chrono::steady_clock::now() + 10s;
    while (!predicate()) {
      if (std::chrono::steady_clock::now() >= deadline) {
        return false;
      }
      std::this_thread::sleep_for(100us);
    }
    return true;
  }
};

class RuntimeImageFanoutExperimentSource final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.output(output, "output")
        .max_emits_per_compute(1U)
        .produces_tensor(TensorOutputSpec{
            .representation =
                holoscan::TensorRepresentation{
                    .memory_kind = MemoryKind::kHost,
                    .dtype = DLDataType{kDLUInt, 8U, 1U},
                    .rank = 1U,
                },
            .bounds = tensor_bounds(8U),
            .transfer = TensorTransferPolicy{.foreign_emit_policy =
                                                 InterfaceTensorEmitPolicy::kCopyIfNeeded},
        });
  }

  [[nodiscard]] Contract contract() const override {
    Contract result;
    result.trigger(OnClock{.period = 1ms})
        .complete_after(ComputeCalls{.limit = RuntimeImageFanoutExperimentProbe::kComputeCalls});
    return result;
  }

  [[nodiscard]] expected<void, Error> compute(ExecutionContext&) override {
    using Probe = RuntimeImageFanoutExperimentProbe;
    const bool pressure = Probe::pressure.load();
    if (pressure) {
      if (Probe::outcome.load() != Probe::kNoOutcome) {
        return {};
      }
      // Publish only once the fast sink holds every earlier image, so it never limits the run.
      if (!Probe::wait_for([] { return Probe::received[0U].load() == Probe::emitted.load(); })) {
        Probe::settle(static_cast<int>(ErrorCode::kTimeout));
        return {};
      }
    }
    const auto value = static_cast<std::uint8_t>(++value_);
    auto* storage = new (std::nothrow) std::uint8_t[8U]{};
    if (storage == nullptr) {
      return make_unexpected(Error{ErrorCode::kResourceExhausted});
    }
    std::fill_n(storage, 8U, value);
    constexpr std::array<std::int64_t, 1U> kShape{8};
    auto tensor = make_tensor(kShape,
                              DLDataType{kDLUInt, 8U, 1U},
                              std::nullopt,
                              MemoryStorageType::kSystem,
                              storage,
                              [](void* pointer) -> expected<void, Error> {
                                delete[] static_cast<std::uint8_t*>(pointer);
                                return {};
                              });
    if (!tensor) {
      delete[] storage;
      return make_unexpected(std::move(tensor).error());
    }
    schema::ImageT image{};
    image.height = 1;
    image.width = 8;
    image.encoding = schema::ImageEncoding_CUSTOM;
    image.data = std::make_shared<Tensor>(std::move(*tensor));
    auto published = output.emit(std::move(image));
    if (!published) {
      if (!pressure) {
        return published;
      }
      // Record the outcome and open the gate, then let both sinks take what reached them. A
      // pre-submit rejection delivered nothing and may be dropped; a post-submit one is
      // indeterminate, may already have reached a recipient, and ends the run.
      const ErrorCode code = published.error().code;
      Probe::settle(static_cast<int>(code));
      const bool indeterminate = code != ErrorCode::kBackpressured;
      const std::uint32_t successes = Probe::emitted.load();
      if (!Probe::wait_for([&] {
            return Probe::received[1U].load() == successes &&
                   Probe::received[0U].load() == successes + (indeterminate ? 1U : 0U);
          })) {
        return make_unexpected(Error{ErrorCode::kTimeout});
      }
      if (!indeterminate) {
        return {};
      }
      return published;
    }
    if (Probe::emitted.fetch_add(1U) + 1U >= Probe::kMaximumPressureEmits && pressure) {
      Probe::settle(Probe::kNoPressure);
    }
    return {};
  }

  Output<schema::ImageT> output;

 private:
  std::uint32_t value_{};
};

template <std::size_t kSink, bool kSlow>
class RuntimeImageFanoutExperimentSink final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.input(input, "input")
        .expects_tensor(TensorInputSpec{.representation = {.memory_kind = MemoryKind::kHost,
                                                           .dtype = DLDataType{kDLUInt, 8U, 1U},
                                                           .rank = 1U}});
  }

  [[nodiscard]] Contract contract() const override {
    Contract result;
    result.trigger(OnEach{input});
    return result;
  }

  [[nodiscard]] expected<void, Error> compute(ExecutionContext&) override {
    using Probe = RuntimeImageFanoutExperimentProbe;
    auto sample = input.receive();
    if (!sample || !sample->data.data || sample->data.data->data_as<std::uint8_t>() == nullptr) {
      return make_unexpected(Error{sample ? ErrorCode::kFailure : sample.error().code});
    }
    const std::uint32_t value = *sample->data.data->data_as<std::uint8_t>();
    if (value <= Probe::last_value[kSink].exchange(value)) {
      Probe::order_violation.store(true);
    }
    Probe::received[kSink].fetch_add(1U);
    if constexpr (kSlow) {
      if (Probe::pressure.load()) {
        // Hold the first image, and so this sink's slot, until the source settles.
        if (!Probe::wait_for([] { return Probe::release_slow.load(); })) {
          return make_unexpected(Error{ErrorCode::kTimeout});
        }
      } else {
        std::this_thread::sleep_for(2ms);
      }
    }
    return {};
  }

  Input<schema::ImageT> input;
};

enum class ImageFanoutArm : std::uint8_t { kPump, kEmit };

class RuntimeImageFanoutExperiment : public ::testing::TestWithParam<ImageFanoutArm> {
 protected:
  [[nodiscard]] static RunSession run(
      const ImageFanoutArm arm, const std::uint32_t queue_depth,
      const std::shared_ptr<detail::RuntimePhaseCounters>& counters) {
    Graph graph{"runtime-image-fanout-experiment"};
    auto source = graph.op<RuntimeImageFanoutExperimentSource>("source");
    auto fast = graph.op<RuntimeImageFanoutExperimentSink<0U, false>>("fast");
    auto slow = graph.op<RuntimeImageFanoutExperimentSink<1U, true>>("slow");
    graph.add_flow(source->output, fast->input, ConnectionOptions{.queue_depth = queue_depth});
    graph.add_flow(source->output, slow->input, ConnectionOptions{.queue_depth = queue_depth});
    graph.partition("source-partition").add(source);
    graph.partition("fast-partition").add(fast);
    graph.partition("slow-partition").add(slow);
    const ClockKey clock = graph.add_clock<RealtimeClock>("runtime-test-clock");
    graph.set_default_clock(clock);
    ExecutionPlan plan =
        arm == ImageFanoutArm::kPump
            ? detail::compile_with_process_local_pump_delivery(graph, CompileOptions{})
            : detail::compile_with_process_local_fanout_experiment(
                  graph, CompileOptions{}, detail::ProcessLocalFanoutExperiment::kEmitRecipients);
    EXPECT_TRUE(plan.ok()) << plan.json();
    plan = detail::RuntimeTestPlanAccess::with_phase_counters(plan, counters);
    RunSession session = run_async(plan);
    if (!session.wait_for(10s)) {
      using Probe = RuntimeImageFanoutExperimentProbe;
      ADD_FAILURE() << "session did not complete: emitted=" << Probe::emitted.load()
                    << " fast=" << Probe::received[0U].load()
                    << " slow=" << Probe::received[1U].load();
      session.request_stop();
    }
    session.wait();
    return session;
  }
};

// Emit-time admission, with and without concurrent admission, extends to descriptor-backed schema
// fanout across partitions: every recipient claims the sidecar Tensor of every published image in
// order, and the session completes without a pump. Both connections hold every image and the end
// of stream, so no publication meets backpressure however the lanes are scheduled.
// REQ: CHAN-136
TEST_P(RuntimeImageFanoutExperiment, DeliversEveryPublishedImageAcrossPartitions) {
  using Probe = RuntimeImageFanoutExperimentProbe;
  Probe::reset(false);
  const ImageFanoutArm arm = GetParam();
  const auto counters = std::make_shared<detail::RuntimePhaseCounters>();
  const RunSession session = run(arm, Probe::kComputeCalls + 1U, counters);

  // Key assertion: natural completion with every image published and delivered to both sinks.
  EXPECT_EQ(session.termination(), RunTermination::kCompleted);
  EXPECT_TRUE(session.diagnostics().empty())
      << (session.diagnostics().empty() ? "" : session.diagnostics().front().token);
  EXPECT_EQ(Probe::emitted.load(), Probe::kComputeCalls);
  EXPECT_EQ(Probe::received[0U].load(), Probe::kComputeCalls);
  EXPECT_EQ(Probe::received[1U].load(), Probe::kComputeCalls);
  EXPECT_FALSE(Probe::order_violation.load());
  // Key assertion: only the ordinary arm runs a Channel pump.
  const auto pump_waits = counters->snapshot()[detail::RuntimePhaseCounters::index(
      detail::RuntimePhaseCounter::kChannelPumpWaits)];
  if (arm == ImageFanoutArm::kPump) {
    EXPECT_GT(pump_waits, 0U);
  } else {
    EXPECT_EQ(pump_waits, 0U);
  }
}

// Depth-one pressure under each arm. The slow sink holds its first image until the source settles,
// and the source publishes only once the fast sink holds every earlier image, so the first failure
// is the publication the gated sink has no room for. Once the gate opens the slow sink takes every
// successful image in order, including the one that waited behind its blocked slot. A pre-submit
// rejection delivered nothing, so the source drops it and the run completes. A post-submit one is
// indeterminate: it reached only the fast sink, the source does not retry it, and returning it
// fails the run.
// REQ: CHAN-136
// REQ: CHAN-108
TEST_P(RuntimeImageFanoutExperiment, DepthOnePressureReportsTheBlockedPublicationOutcome) {
  using Probe = RuntimeImageFanoutExperimentProbe;
  Probe::reset(true);
  const ImageFanoutArm arm = GetParam();
  const auto counters = std::make_shared<detail::RuntimePhaseCounters>();
  const RunSession session = run(arm, 1U, counters);

  const int outcome = Probe::outcome.load();
  const std::uint32_t emitted = Probe::emitted.load();
  // Key assertion: the gated sink's full slot ends publication with an explicit outcome. After
  // submission the endpoint contract reports a known strict subset as partial, otherwise as
  // indeterminate; the source treats both alike.
  ASSERT_TRUE(outcome == static_cast<int>(ErrorCode::kBackpressured) ||
              outcome == static_cast<int>(ErrorCode::kPublicationPartial) ||
              outcome == static_cast<int>(ErrorCode::kPublicationIndeterminate))
      << "outcome=" << outcome << " emitted=" << emitted;
  EXPECT_GE(emitted, 1U);
  const bool indeterminate = outcome != static_cast<int>(ErrorCode::kBackpressured);
  EXPECT_EQ(Probe::received[0U].load(), emitted + (indeterminate ? 1U : 0U));
  // Key assertion: after the gate opens, every successful image reaches the slow sink in order.
  EXPECT_EQ(Probe::received[1U].load(), emitted);
  EXPECT_FALSE(Probe::order_violation.load());
  // Key assertion: a dropped pre-submit rejection completes the run; an indeterminate publication
  // fails it through the source callback.
  if (indeterminate) {
    EXPECT_EQ(session.termination(), RunTermination::kFailed);
    ASSERT_FALSE(session.diagnostics().empty());
    EXPECT_EQ(session.diagnostics().front().token, "RUNTIME_OPERATOR_CALLBACK_FAILED");
  } else {
    EXPECT_EQ(session.termination(), RunTermination::kCompleted);
    EXPECT_TRUE(session.diagnostics().empty())
        << (session.diagnostics().empty() ? "" : session.diagnostics().front().token);
  }
}

// Arm names give each case a readable test identity.
INSTANTIATE_TEST_SUITE_P(Arms, RuntimeImageFanoutExperiment,
                         ::testing::Values(ImageFanoutArm::kPump, ImageFanoutArm::kEmit),
                         [](const ::testing::TestParamInfo<ImageFanoutArm>& info) {
                           switch (info.param) {
                             case ImageFanoutArm::kPump:
                               return std::string{"Pump"};
                             case ImageFanoutArm::kEmit:
                               return std::string{"Emit"};
                           }
                           return std::string{"Unknown"};
                         });

struct ProducerFamilyProbe {
  static inline std::atomic<unsigned> received{};
};

// An unconstrained recipient makes producer-side admission observable independently.
template <typename Native>
class ProducerFamilySink final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override { spec.input(input, "input"); }
  expected<void, Error> compute(ExecutionContext&) override {
    const auto sample = input.receive();
    if (!sample)
      return make_unexpected(sample.error());
    ProducerFamilyProbe::received.fetch_add(1U);
    return {};
  }
  Input<Native> input;
};

template <typename Native>
class ProducerFamilySource final : public Operator<> {
 public:
  ProducerFamilySource(DLDataType dtype, std::uint32_t rank, bool field, bool correlated)
      : dtype_(dtype), rank_(rank), field_(field), correlated_(correlated) {}
  void setup(OperatorSpec& spec) override {
    static constexpr std::array same_rank{
        TensorAlternative{.representation = {.memory_kind = MemoryKind::kHost,
                                             .dtype = DLDataType{kDLUInt, 8U, 1U},
                                             .rank = 1U},
                          .bounds = tensor_bounds(64U)},
        TensorAlternative{.representation = {.memory_kind = MemoryKind::kHost,
                                             .dtype = DLDataType{kDLUInt, 16U, 1U},
                                             .rank = 1U},
                          .bounds = tensor_bounds(64U)}};
    static constexpr std::array correlated{
        same_rank[0],
        TensorAlternative{.representation = {.memory_kind = MemoryKind::kHost,
                                             .dtype = DLDataType{kDLUInt, 16U, 1U},
                                             .rank = 2U},
                          .bounds = tensor_bounds(64U)}};
    const TensorOutputSpec contract{
        .storage = TensorOutputStorage::kRuntimePool,
        .transfer =
            TensorTransferPolicy{.foreign_emit_policy = InterfaceTensorEmitPolicy::kCopyIfNeeded},
        .alternatives = correlated_ ? std::span{correlated} : std::span{same_rank}};
    auto& declaration = spec.output(output, "output");
    if constexpr (std::is_same_v<Native, schema::ImageT>) {
      if (field_)
        declaration.tensor_field(schema::ImageTensorFields::data).produces_tensor(contract);
      else
        declaration.produces_tensor(contract);
    } else {
      declaration.tensor_field(prepared_schema_test::PacketTensorFields::first)
          .produces_tensor(contract);
      declaration.tensor_field(prepared_schema_test::PacketTensorFields::second)
          .produces_tensor(contract);
    }
  }
  Contract contract() const override {
    Contract result;
    result.trigger(OnClock{.period = 1ms}).complete_after(ComputeCalls{1U});
    return result;
  }
  expected<void, Error> compute(ExecutionContext&) override {
    const std::vector<std::int64_t> shape(rank_, 2);
    auto tensor = make_tensor(shape,
                              dtype_,
                              std::nullopt,
                              MemoryStorageType::kSystem,
                              std::make_shared<UnboundedAllocator>());
    if (!tensor)
      return make_unexpected(tensor.error());
    Native value;
    if constexpr (std::is_same_v<Native, schema::ImageT>) {
      value.width = 2;
      value.height = rank_ == 1U ? 1 : 2;
      value.encoding = schema::ImageEncoding_CUSTOM;
      value.data = std::make_shared<Tensor>(std::move(*tensor));
    } else {
      constexpr std::array<std::int64_t, 1> first_shape{2};
      auto first = make_tensor(first_shape,
                               DLDataType{kDLUInt, 8U, 1U},
                               std::nullopt,
                               MemoryStorageType::kSystem,
                               std::make_shared<UnboundedAllocator>());
      if (!first)
        return make_unexpected(first.error());
      value.first = std::make_shared<Tensor>(std::move(*first));
      value.second = std::make_shared<Tensor>(std::move(*tensor));
    }
    return output.emit(std::move(value));
  }
  Output<Native> output;

 private:
  DLDataType dtype_;
  std::uint32_t rank_;
  bool field_;
  bool correlated_;
};

template <typename Native>
void check_schema_producer_families() {
  for (const bool transported : {false, true}) {
    for (const bool field : {false, true}) {
      if constexpr (!std::is_same_v<Native, schema::ImageT>) {
        if (!field)
          continue;
      }
      for (const bool correlated : {false, true}) {
        for (const auto dtype : {DLDataType{kDLUInt, 8U, 1U},
                                 DLDataType{kDLUInt, 16U, 1U},
                                 DLDataType{kDLFloat, 32U, 1U}}) {
          for (const std::uint32_t rank : {1U, 2U}) {
            if (!correlated && rank == 2U)
              continue;
            ProducerFamilyProbe::received.store(0U);
            const bool admitted = dtype.code == kDLUInt &&
                                  (!correlated || (dtype.bits == 8U ? rank == 1U : rank == 2U));
            Graph graph{"schema-producer-family"};
            graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
            const auto source =
                graph.op<ProducerFamilySource<Native>>("source", dtype, rank, field, correlated);
            const auto sink = graph.op<ProducerFamilySink<Native>>("sink");
            graph.add_flow(source->output, sink->input);
            const auto plan =
                transported ? detail::compile_with_process_local_holomq(graph, {}) : compile(graph);
            ASSERT_TRUE(plan.ok()) << plan.json();
            auto session = run_async(plan);
            const bool ended = session.wait_for(5s);
            session.request_stop();
            session.wait();
            ASSERT_TRUE(ended);
            EXPECT_EQ(session.termination(),
                      admitted ? RunTermination::kCompleted : RunTermination::kFailed);
            EXPECT_EQ(ProducerFamilyProbe::received.load(), admitted ? 1U : 0U);
          }
        }
      }
    }
  }
}

// REQ: COMPILE-114
TEST(RunSessionDescriptorOutput, ImageProducerEnforcesTheWholeAlternativeFamily) {
  check_schema_producer_families<schema::ImageT>();
}
// REQ: COMPILE-114
TEST(RunSessionDescriptorOutput, EverySchemaFieldEnforcesItsOwnAlternativeFamily) {
  check_schema_producer_families<prepared_schema_test::PacketT>();
}

class ConsumerFieldFamilySink final : public Operator<> {
 public:
  explicit ConsumerFieldFamilySink(bool correlated) : correlated_(correlated) {}
  void setup(OperatorSpec& spec) override {
    static constexpr std::array same_rank{
        TensorAlternative{.representation = {.memory_kind = MemoryKind::kHost,
                                             .dtype = DLDataType{kDLUInt, 8U, 1U},
                                             .rank = 1U}},
        TensorAlternative{.representation = {.memory_kind = MemoryKind::kHost,
                                             .dtype = DLDataType{kDLUInt, 16U, 1U},
                                             .rank = 1U}}};
    static constexpr std::array correlated{
        same_rank[0],
        TensorAlternative{.representation = {.memory_kind = MemoryKind::kHost,
                                             .dtype = DLDataType{kDLUInt, 16U, 1U},
                                             .rank = 2U}}};
    spec.input(input, "input")
        .tensor_field(prepared_schema_test::PacketTensorFields::second)
        .expects_tensor(TensorInputSpec{.alternatives = correlated_ ? std::span{correlated}
                                                                    : std::span{same_rank}});
  }
  expected<void, Error> compute(ExecutionContext&) override {
    const auto sample = input.receive();
    if (!sample)
      return make_unexpected(sample.error());
    ProducerFamilyProbe::received.fetch_add(1U);
    return {};
  }
  Input<prepared_schema_test::PacketT> input;

 private:
  bool correlated_;
};

class UnstatedFieldFamilySource final : public Operator<> {
 public:
  UnstatedFieldFamilySource(DLDataType dtype, std::uint32_t rank) : dtype_(dtype), rank_(rank) {}
  void setup(OperatorSpec& spec) override {
    auto& output_spec = spec.output(output, "output");
    const auto contract_for = [](std::uint32_t rank) {
      return TensorOutputSpec{.representation = {.memory_kind = MemoryKind::kHost, .rank = rank},
                              .bounds = TensorBounds{.max_rank = 2U, .max_byte_span = 64U},
                              .storage = TensorOutputStorage::kRuntimePool,
                              .transfer = TensorTransferPolicy{
                                  .foreign_emit_policy = InterfaceTensorEmitPolicy::kCopyIfNeeded}};
    };
    output_spec.tensor_field(prepared_schema_test::PacketTensorFields::first)
        .produces_tensor(contract_for(1U));
    output_spec.tensor_field(prepared_schema_test::PacketTensorFields::second)
        .produces_tensor(contract_for(rank_));
  }
  Contract contract() const override {
    Contract result;
    result.trigger(OnClock{.period = 1ms}).complete_after(ComputeCalls{1U});
    return result;
  }
  expected<void, Error> compute(ExecutionContext&) override {
    constexpr std::array<std::int64_t, 1U> first_shape{2};
    const std::vector<std::int64_t> second_shape(rank_, 2);
    auto first = make_tensor(first_shape,
                             DLDataType{kDLUInt, 8U, 1U},
                             std::nullopt,
                             MemoryStorageType::kSystem,
                             std::make_shared<UnboundedAllocator>());
    auto second = make_tensor(second_shape,
                              dtype_,
                              std::nullopt,
                              MemoryStorageType::kSystem,
                              std::make_shared<UnboundedAllocator>());
    if (!first)
      return make_unexpected(first.error());
    if (!second)
      return make_unexpected(second.error());
    prepared_schema_test::PacketT value;
    value.first = std::make_shared<Tensor>(std::move(*first));
    value.second = std::make_shared<Tensor>(std::move(*second));
    return output.emit(std::move(value));
  }
  Output<prepared_schema_test::PacketT> output;

 private:
  DLDataType dtype_;
  std::uint32_t rank_;
};

// REQ: COMPILE-114
TEST(RunSessionDescriptorOutput, RelaxedSchemaInputsEnforceCompleteConsumerFieldFamilies) {
  for (const bool transported : {false, true}) {
    for (const bool correlated : {false, true}) {
      for (const auto dtype : {DLDataType{kDLUInt, 8U, 1U},
                               DLDataType{kDLUInt, 16U, 1U},
                               DLDataType{kDLFloat, 32U, 1U}}) {
        for (const std::uint32_t rank : {1U, 2U}) {
          if (!correlated && rank == 2U)
            continue;
          ProducerFamilyProbe::received.store(0U);
          Graph graph{"consumer-schema-field-family"};
          graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
          const auto source = graph.op<UnstatedFieldFamilySource>("source", dtype, rank);
          const auto sink = graph.op<ConsumerFieldFamilySink>("sink", correlated);
          graph.add_flow(source->output, sink->input);
          const auto compile_with = [&](MissingEvidencePolicy policy) {
            CompileOptions options;
            options.missing_tensor_evidence = policy;
            return transported ? detail::compile_with_process_local_holomq(graph, options)
                               : compile(graph, options);
          };
          EXPECT_FALSE(compile_with(MissingEvidencePolicy::kReject).ok());
          const auto plan = compile_with(MissingEvidencePolicy::kWarn);
          ASSERT_TRUE(plan.ok()) << plan.json();
          auto session = run_async(plan);
          const bool ended = session.wait_for(5s);
          session.request_stop();
          session.wait();
          ASSERT_TRUE(ended);
          const bool admitted = dtype.code == kDLUInt &&
                                (!correlated || (dtype.bits == 8U ? rank == 1U : rank == 2U));
          EXPECT_EQ(session.termination(),
                    admitted ? RunTermination::kCompleted : RunTermination::kFailed);
          EXPECT_EQ(ProducerFamilyProbe::received.load(), admitted ? 1U : 0U);
        }
      }
    }
  }
}

class UnstatedRawFamilySource final : public Operator<> {
 public:
  UnstatedRawFamilySource(DLDataType dtype, bool family) : dtype_(dtype), family_(family) {}
  void setup(OperatorSpec& spec) override {
    static constexpr std::array forms{
        TensorAlternative{.representation = {.memory_kind = MemoryKind::kHost, .rank = 1U},
                          .bounds = tensor_bounds(64U)}};
    spec.output(output, "output")
        .produces_tensor(
            family_
                ? TensorOutputSpec{.storage = TensorOutputStorage::kRuntimePool,
                                   .alternatives = forms}
                : TensorOutputSpec{.representation = {.memory_kind = MemoryKind::kHost, .rank = 1U},
                                   .bounds = tensor_bounds(64U),
                                   .storage = TensorOutputStorage::kRuntimePool});
  }
  Contract contract() const override {
    Contract result;
    result.trigger(OnClock{.period = 1ms}).complete_after(ComputeCalls{1U});
    return result;
  }
  expected<void, Error> compute(ExecutionContext&) override {
    constexpr std::array<std::int64_t, 1U> shape{4};
    auto loan = output.allocate_tensor(TensorLoanRequest{.shape = shape, .dtype = dtype_});
    if (!loan)
      return make_unexpected(loan.error());
    auto writer = loan->write_host();
    if (!writer)
      return make_unexpected(writer.error());
    auto committed = std::move(*writer).commit();
    if (!committed)
      return make_unexpected(committed.error());
    return output.emit(std::move(*loan));
  }
  Output<Tensor> output;

 private:
  DLDataType dtype_;
  bool family_;
};

class AssertedRawFamilyRelay final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.input(input, "input");
    spec.output(output, "output")
        .produces_tensor(TensorOutputSpec{.representation = {.memory_kind = MemoryKind::kHost}})
        .preserves(input, TensorFact::kRank);
  }
  expected<void, Error> compute(ExecutionContext&) override {
    auto value = input.receive();
    if (!value)
      return make_unexpected(value.error());
    return output.emit(std::move(*value));
  }
  Input<Tensor> input;
  Output<Tensor> output;
};
class RawFamilySink final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override { spec.input(input, "input"); }
  expected<void, Error> compute(ExecutionContext&) override {
    if (input.receive())
      ProducerFamilyProbe::received.fetch_add(1U);
    return {};
  }
  Input<Tensor> input;
};
// REQ: COMPILE-116
// REQ: COMPILE-123
// REQ: COMPILE-120
TEST(RunSessionDescriptorOutput, PreservedFamiliesEnforceApplicationAlternativesOnEmit) {
  const std::array declared{
      TensorAlternative{.representation = {.memory_kind = MemoryKind::kHost,
                                           .dtype = DLDataType{kDLUInt, 8U, 1U},
                                           .rank = 1U}},
      TensorAlternative{.representation = {.memory_kind = MemoryKind::kHost,
                                           .dtype = DLDataType{kDLUInt, 16U, 1U},
                                           .rank = 1U}}};
  for (const bool family : {false, true}) {
    for (const auto dtype : {DLDataType{kDLUInt, 8U, 1U},
                             DLDataType{kDLUInt, 16U, 1U},
                             DLDataType{kDLFloat, 32U, 1U}}) {
      ProducerFamilyProbe::received.store(0U);
      Graph graph{"preserved-asserted-family"};
      graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
      const auto source = graph.op<UnstatedRawFamilySource>("source", dtype, family);
      const auto relay = graph.op<AssertedRawFamilyRelay>("relay");
      const auto sink = graph.op<RawFamilySink>("sink");
      graph.configure(relay->output).produces_tensor(TensorOutputSpec{.alternatives = declared});
      graph.add_flow(source->output, relay->input);
      graph.add_flow(relay->output, sink->input);
      const auto plan = compile(graph);
      ASSERT_TRUE(plan.ok()) << plan.json();
      auto session = run_async(plan);
      const bool ended = session.wait_for(5s);
      session.request_stop();
      session.wait();
      ASSERT_TRUE(ended);
      EXPECT_EQ(session.termination(),
                dtype.code == kDLUInt ? RunTermination::kCompleted : RunTermination::kFailed);
      EXPECT_EQ(ProducerFamilyProbe::received.load(), dtype.code == kDLUInt ? 1U : 0U);
    }
  }
}

}  // namespace
}  // namespace holoscan
