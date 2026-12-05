/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#if defined(__linux__)
#include <sched.h>
#endif

#include <cuda_runtime_api.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <semaphore>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/domain/dlpack_utils.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/run_session.hpp>
#include <holoscan/memory/block_memory_pool.hpp>
#include <holoscan/memory/tensor_storage.hpp>
#include <holoscan/time/manual_clock.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include "../../src/channel/channel_common.hpp"
#include "../../src/channel/channel_tensor_test_access.hpp"
#include "../../src/channel/endpoint_catalog_state.hpp"
#include "../common/cuda_test_utils.hpp"
#include "channel/holomq_tensor.hpp"
#include "compiler/compile_internal.hpp"
#include "compiler/execution_plan_state.hpp"
#include "compiler/runtime_package_capabilities.hpp"
#include "core/domain/tensor_access.hpp"
#include "core/graph_compiler_access.hpp"
#include "core/source_id_internal.hpp"
#include "runtime/channel_runtime_binding_access.hpp"
#include "runtime/dispatcher.hpp"
#include "runtime/graph_exec.hpp"
#include "runtime/runtime_channel_binding.hpp"
#include "runtime/runtime_fanout_test_control.hpp"
#include "runtime/runtime_phase_counters.hpp"
#include "runtime/runtime_support_thread_control.hpp"
#include "runtime/runtime_support_thread_placement.hpp"
#include "runtime/runtime_test_access.hpp"
#include "threading/linux_thread_controller.hpp"

#include "runtime_channel_binding_schema_tensor_test_support.hpp"
#include "runtime_channel_binding_test_support.hpp"

namespace holoscan::detail {
namespace {

using namespace std::chrono_literals;

using namespace runtime_channel_binding_test;

using namespace runtime_channel_binding_schema_tensor_test;

// Catalog Tensor ingress is driven by a publisher outside this Runtime session. Its typed receive
// cannot serve as evidence that a session-owned process-local publication has completed its cut.
// REQ: RUNTIME-029
// REQ: RUNTIME-063
// REQ: RUNTIME-078
// REQ: RUNTIME-082
TEST(ChannelBindingParityTest, CatalogTensorImportDoesNotAdvanceProcessLocalProgress) {
  const std::string endpoint_name = unique_service();
  Graph graph{"catalog-tensor-progress-isolation"};
  const ClockKey clock = graph.bind_shared_clock("runtime-clock", std::make_shared<ManualClock>(0));
  graph.set_default_clock(clock);
  constexpr std::array axes{TensorAxisBounds{.max_extent = 8U, .max_abs_stride_bytes = 1U}};
  TopicOptions options;
  options.endpoint_name = endpoint_name;
  options.bounds.publisher = PublisherEndpointBounds{.max_loaned_samples = 2U};
  options.tensor = TensorBoundaryContract{
      .representation = {.memory_kind = MemoryKind::kHost,
                         .dtype = DLDataType{kDLUInt, 8U, 1U},
                         .rank = 1U,
                         .strides = TensorStridePolicy::kContiguousOnly},
      .bounds = TensorBounds{.max_rank = 1U, .max_byte_span = 8U, .axes = axes},
      .transfer =
          TensorTransferPolicy{.foreign_emit_policy = InterfaceTensorEmitPolicy::kCopyIfNeeded},
  };
  const auto imported = graph.import_topic<Tensor>("holomq://" + endpoint_name, std::move(options));
  const auto sink = graph.op<TensorSinkOperator>("sink");
  graph.add_flow(imported.output(), sink->input);

  const ExecutionPlan plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto state = ExecutionPlanAccess::retain(plan);
  ASSERT_NE(state, nullptr);
  const auto* input = planned_operator_port(*state, PortDirection::kInput);
  ASSERT_NE(input, nullptr);
  const std::array replay_ports{RuntimeChannelPortReplayRecord{
      .port = input->id,
      .owner = input->owner,
      .direction = PortDirection::kInput,
      .declaration = const_cast<void*>(static_cast<const void*>(&sink->input)),
      .type_ops = runtime_port_type_ops<Tensor>(),
  }};
  auto session = RuntimeChannelSession::create(*state, replay_ports);
  ASSERT_TRUE(session) << runtime_error_message(session.error());
  auto client_runtime = ChannelRuntime::create();
  ASSERT_TRUE(client_runtime) << runtime_error_message(client_runtime.error());
  auto publisher = client_runtime->create_publisher<Tensor>(plan.endpoint_catalog(), endpoint_name);
  ASSERT_TRUE(publisher) << runtime_error_message(publisher.error());
  ASSERT_TRUE(wait_for_catalog_subscriber(*publisher));
  ASSERT_TRUE((*session)->refresh_connections());
  ASSERT_TRUE((*session)->arm());
  ASSERT_TRUE(wait_for_catalog_subscriber(*publisher));
  const auto pump_state = RuntimeChannelSessionTestAccess::pump_index_state(**session);
  ASSERT_TRUE(pump_state) << runtime_error_message(pump_state.error());
  EXPECT_EQ(pump_state->drain_subscriber_count, 1U);
  EXPECT_TRUE(pump_state->background_thread_required);
  EXPECT_TRUE(pump_state->background_thread_running);
  EXPECT_TRUE(pump_state->exact);

  // Key setup: let the production pump retain one externally published host Tensor.
  expected<void, Error> published = make_unexpected(Error{ErrorCode::kNotReady});
  const auto publish_deadline = std::chrono::steady_clock::now() + 2s;
  do {
    published = publish_catalog_host_tensor(*publisher, std::byte{0x31});
    if (published || (published.error().code != ErrorCode::kNotReady &&
                      published.error().code != ErrorCode::kPublicationPartial)) {
      break;
    }
    ASSERT_TRUE(publisher->update_connections());
    std::this_thread::sleep_for(1ms);
  } while (std::chrono::steady_clock::now() < publish_deadline);
  ASSERT_TRUE(published) << runtime_error_message(published.error());
  const auto deadline = std::chrono::steady_clock::now() + 2s;
  expected<RuntimeChannelInputResetState, Error> retained =
      make_unexpected(Error{ErrorCode::kNotReady});
  do {
    retained = RuntimeChannelSessionTestAccess::input_reset_state(**session, input->id);
    ASSERT_TRUE(retained) << runtime_error_message(retained.error());
    if (retained->occupied_samples == 0U) {
      std::this_thread::sleep_for(1ms);
    }
  } while (retained->occupied_samples == 0U && std::chrono::steady_clock::now() < deadline);
  ASSERT_EQ(retained->occupied_samples, 1U);

  const auto progress = RuntimeChannelSessionTestAccess::process_local_progress_state(**session);
  ASSERT_TRUE(progress) << runtime_error_message(progress.error());
  // Key assertion: the catalog receive leaves local graph delivery accounting untouched.
  EXPECT_EQ(progress->published_deliveries, 0U);
  EXPECT_EQ(progress->received_deliveries, 0U);
  EXPECT_EQ(progress->publications_in_flight, 0U);
  EXPECT_TRUE(progress->tracking_valid);
  (*session)->cancel();
  ASSERT_TRUE((*session)->join());
}

// A host catalog Tensor kDropOldest cache materializes the replacement before destroying its
// previous retained Tensor. Runtime therefore reserves one receive-control slot beyond the typed
// cache and one readiness credit for ordered EOS. Repeated observation of that exact EOS is
// idempotent, while a conflicting terminal sequence remains a protocol error. REQ: CHAN-078 REQ:
// RUNTIME-025 REQ: SYSTEM-006
TEST(ChannelBindingParityTest, HostCatalogTensorDropOldestReplacementRetainsOrderedTerminalRecord) {
  const std::string endpoint_name = unique_service();
  Graph graph{"host-catalog-tensor-drop-oldest-replacement"};
  const ClockKey clock = graph.bind_shared_clock("runtime-clock", std::make_shared<ManualClock>(0));
  graph.set_default_clock(clock);
  constexpr std::array axes{TensorAxisBounds{.max_extent = 8U, .max_abs_stride_bytes = 1U}};
  TopicOptions options;
  options.endpoint_name = endpoint_name;
  options.bounds.publisher = PublisherEndpointBounds{.max_loaned_samples = 2U};
  options.tensor = TensorBoundaryContract{
      .representation = {.memory_kind = MemoryKind::kHost,
                         .dtype = DLDataType{kDLUInt, 8U, 1U},
                         .rank = 1U,
                         .strides = TensorStridePolicy::kContiguousOnly},
      .bounds = TensorBounds{.max_rank = 1U, .max_byte_span = 8U, .axes = axes},
      .transfer =
          TensorTransferPolicy{.foreign_emit_policy = InterfaceTensorEmitPolicy::kCopyIfNeeded},
  };
  const auto imported = graph.import_topic<Tensor>("holomq://" + endpoint_name, std::move(options));
  const auto sink = graph.op<TensorSinkOperator>("sink");
  graph.add_flow(imported.output(),
                 sink->input,
                 ConnectionOptions{.queue_policy = QueuePolicy::kDropOldest, .queue_depth = 1U});

  const ExecutionPlan plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto state = ExecutionPlanAccess::retain(plan);
  ASSERT_NE(state, nullptr);
  const auto* input = planned_operator_port(*state, PortDirection::kInput);
  ASSERT_NE(input, nullptr);
  const std::array replay_ports{RuntimeChannelPortReplayRecord{
      .port = input->id,
      .owner = input->owner,
      .direction = PortDirection::kInput,
      .declaration = const_cast<void*>(static_cast<const void*>(&sink->input)),
      .type_ops = runtime_port_type_ops<Tensor>(),
  }};
  auto session = RuntimeChannelSession::create(*state, replay_ports);
  ASSERT_TRUE(session) << runtime_error_message(session.error());
  auto readiness_capacity = (*session)->readiness_capacity(input->owner);
  ASSERT_TRUE(readiness_capacity) << runtime_error_message(readiness_capacity.error());
  EXPECT_EQ(*readiness_capacity, 2U);

  auto client_runtime = ChannelRuntime::create();
  ASSERT_TRUE(client_runtime) << runtime_error_message(client_runtime.error());
  auto publisher = client_runtime->create_publisher<Tensor>(plan.endpoint_catalog(), endpoint_name);
  ASSERT_TRUE(publisher) << runtime_error_message(publisher.error());
  ASSERT_TRUE(wait_for_catalog_subscriber(*publisher));

  ASSERT_TRUE(publish_catalog_host_tensor(*publisher, std::byte{0x11}));
  auto first_received = RuntimeChannelSessionTestAccess::receive_one(**session, input->id);
  ASSERT_TRUE(first_received) << runtime_error_message(first_received.error());
  ASSERT_TRUE(publish_catalog_host_tensor(*publisher, std::byte{0x22}));
  auto replacement_received = RuntimeChannelSessionTestAccess::receive_one(**session, input->id);
  ASSERT_TRUE(replacement_received) << runtime_error_message(replacement_received.error());
  auto retained = RuntimeChannelSessionTestAccess::input_reset_state(**session, input->id);
  ASSERT_TRUE(retained) << runtime_error_message(retained.error());
  EXPECT_EQ(retained->occupied_samples, 1U);
  EXPECT_EQ(retained->next_arrival_sequence, 3U);

  ASSERT_TRUE(wait_for_catalog_subscriber(*publisher));
  const auto closed = publisher->close();
  ASSERT_TRUE(closed) << runtime_error_message(closed.error());
  ASSERT_TRUE(RuntimeChannelSessionTestAccess::receive_one(**session, input->id));
  ASSERT_TRUE(RuntimeChannelSessionTestAccess::receive_one(**session, input->id));
  ASSERT_TRUE(RuntimeChannelSessionTestAccess::store_end_of_stream(**session, input->id, 3U));
  auto conflicting = RuntimeChannelSessionTestAccess::store_end_of_stream(**session, input->id, 4U);
  ASSERT_FALSE(conflicting);
  EXPECT_EQ(conflicting.error().code, ErrorCode::kProtocolError);

  auto binding = (*session)->create_readiness_binding(input->owner,
                                                      RuntimePortBindingRequest{
                                                          .plan_generation = state->plan_generation,
                                                          .run_generation = 1U,
                                                          .kind = RuntimeEventKind::kInputArrival,
                                                          .source = make_source_id(1U),
                                                          .source_clock = ClockId{1U},
                                                          .reference_clock = ClockId{1U},
                                                          .capacity = *readiness_capacity,
                                                      });
  ASSERT_TRUE(binding) << runtime_error_message(binding.error());
  ASSERT_TRUE((*binding)->poll(TimePoint{1, ClockId{1U}}, nullptr));
  std::array<RuntimeEvent, 2U> events{};
  auto drained = (*binding)->drain(events, nullptr);
  ASSERT_TRUE(drained) << runtime_error_message(drained.error());
  ASSERT_EQ(*drained, 2U);
  EXPECT_EQ(events[0].kind, RuntimeEventKind::kInputArrival);
  EXPECT_EQ(events[1].kind, RuntimeEventKind::kInputEndOfStream);
  auto sample = (*session)->temporal_sample(events[0].port, events[0].source_sequence);
  ASSERT_TRUE(sample) << runtime_error_message(sample.error());
  EXPECT_EQ(sample->source_sequence, 2U);
  ASSERT_TRUE((*binding)->retire(events[0].source_sequence));
  ASSERT_TRUE((*binding)->retire(events[1].source_sequence));
  (*session)->cancel();
  EXPECT_TRUE((*session)->join());
}

// Catalog Tensor import readiness derives from the complete typed retention geometry rather than
// a capacity-one shortcut. Every finite kDropOldest cache reserves its N data candidates plus one
// independent ordered terminal witness.
// REQ: CHAN-078
// REQ: RUNTIME-025
TEST(ChannelBindingParityTest, CatalogTensorDropOldestReadinessScalesWithTypedCacheDepth) {
  constexpr std::array<std::uint32_t, 3U> kQueueDepths{1U, 2U, 3U};
  for (const std::uint32_t queue_depth : kQueueDepths) {
    SCOPED_TRACE(queue_depth);
    const std::string endpoint_name = unique_service();
    Graph graph{"catalog-tensor-drop-oldest-readiness-capacity"};
    const ClockKey clock =
        graph.bind_shared_clock("runtime-clock", std::make_shared<ManualClock>(0));
    graph.set_default_clock(clock);
    constexpr std::array axes{TensorAxisBounds{.max_extent = 8U, .max_abs_stride_bytes = 1U}};
    TopicOptions options;
    options.endpoint_name = endpoint_name;
    options.bounds.publisher = PublisherEndpointBounds{.max_loaned_samples = queue_depth + 1U};
    options.tensor = TensorBoundaryContract{
        .representation = {.memory_kind = MemoryKind::kHost,
                           .dtype = DLDataType{kDLUInt, 8U, 1U},
                           .rank = 1U,
                           .strides = TensorStridePolicy::kContiguousOnly},
        .bounds = TensorBounds{.max_rank = 1U, .max_byte_span = 8U, .axes = axes},
        .transfer =
            TensorTransferPolicy{.foreign_emit_policy = InterfaceTensorEmitPolicy::kCopyIfNeeded},
    };
    const auto imported =
        graph.import_topic<Tensor>("holomq://" + endpoint_name, std::move(options));
    const auto sink = graph.op<TensorSinkOperator>("sink");
    graph.add_flow(imported.output(),
                   sink->input,
                   ConnectionOptions{
                       .queue_policy = QueuePolicy::kDropOldest,
                       .queue_depth = queue_depth,
                   });

    const ExecutionPlan plan = compile(graph);
    ASSERT_TRUE(plan.ok()) << plan.json();
    const auto state = ExecutionPlanAccess::retain(plan);
    ASSERT_NE(state, nullptr);
    const auto* input = planned_operator_port(*state, PortDirection::kInput);
    ASSERT_NE(input, nullptr);
    const std::array replay_ports{RuntimeChannelPortReplayRecord{
        .port = input->id,
        .owner = input->owner,
        .direction = PortDirection::kInput,
        .declaration = const_cast<void*>(static_cast<const void*>(&sink->input)),
        .type_ops = runtime_port_type_ops<Tensor>(),
    }};
    auto session = RuntimeChannelSession::create(*state, replay_ports);
    ASSERT_TRUE(session) << runtime_error_message(session.error());
    auto readiness_capacity = (*session)->readiness_capacity(input->owner);
    ASSERT_TRUE(readiness_capacity) << runtime_error_message(readiness_capacity.error());
    EXPECT_EQ(*readiness_capacity, queue_depth + 1U);
  }
}

// An externally driven catalog data operation advances its ordered service head before Runtime
// takes the cache mutex. The exact occupied replacement destination must therefore remain reserved
// across that boundary instead of being recomputed after the irreversible receive.
// REQ: RUNTIME-026
// REQ: RUNTIME-042
// REQ: RUNTIME-044
TEST(ChannelBindingParityTest, ExternalCatalogIngressRetainsDestinationAfterOrderedReceive) {
  // Key setup: pause a one-slot drop-oldest catalog operation after ordered receive advances but
  // before its newer scalar value commits to the typed cache.
  const std::string endpoint_name = unique_service();
  Graph graph{"external-catalog-ingress-transaction"};
  const ClockKey clock = graph.bind_shared_clock("runtime-clock", std::make_shared<ManualClock>(0));
  graph.set_default_clock(clock);
  TopicOptions options;
  options.endpoint_name = endpoint_name;
  options.bounds.publisher = PublisherEndpointBounds{.max_loaned_samples = 2U};
  const auto imported =
      graph.import_topic<std::int32_t>("holomq://" + endpoint_name, std::move(options));
  const auto sink = graph.op<SinkOperator>("sink");
  auto& sink_input = const_cast<Input<std::int32_t>&>(sink->input);
  graph.add_flow(imported.output(),
                 sink->input,
                 ConnectionOptions{
                     .queue_policy = QueuePolicy::kDropOldest,
                     .queue_depth = 1U,
                 });

  const ExecutionPlan plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto state = ExecutionPlanAccess::retain(plan);
  ASSERT_NE(state, nullptr);
  const auto input =
      std::find_if(state->ports.begin(), state->ports.end(), [](const PortPlanRecord& candidate) {
        return candidate.owner_kind == PortOwnerKind::kOperator &&
               candidate.direction == PortDirection::kInput;
      });
  ASSERT_NE(input, state->ports.end());
  const std::array replay_ports{RuntimeChannelPortReplayRecord{
      .port = input->id,
      .owner = input->owner,
      .direction = PortDirection::kInput,
      .declaration = &sink_input,
      .type_ops = runtime_port_type_ops<std::int32_t>(),
  }};
  BlockingTypedIngressObserver observer;
  auto session = RuntimeChannelSession::create(*state, replay_ports);
  ASSERT_TRUE(session) << runtime_error_message(session.error());
  auto client_runtime = ChannelRuntime::create();
  ASSERT_TRUE(client_runtime) << runtime_error_message(client_runtime.error());
  auto publisher =
      client_runtime->create_publisher<std::int32_t>(plan.endpoint_catalog(), endpoint_name);
  ASSERT_TRUE(publisher) << runtime_error_message(publisher.error());
  ASSERT_TRUE(wait_for_catalog_subscriber(*publisher));
  const auto publish_value = [&](const std::int32_t value) -> expected<void, Error> {
    const auto deadline = std::chrono::steady_clock::now() + 2s;
    while (std::chrono::steady_clock::now() < deadline) {
      auto published = publisher->emit(value);
      if (published) {
        return {};
      }
      if (published.error().code != ErrorCode::kNotReady) {
        return make_unexpected(std::move(published).error());
      }
      auto refreshed = publisher->update_connections();
      if (!refreshed) {
        return make_unexpected(std::move(refreshed).error());
      }
      std::this_thread::sleep_for(1ms);
    }
    return make_unexpected(Error{ErrorCode::kTimeout});
  };
  ASSERT_TRUE(publish_value(11));
  ASSERT_TRUE(wait_for_catalog_input(**session, input->id));
  ASSERT_TRUE(RuntimeChannelSessionTestAccess::set_pre_witness_replacement_allowed(
      **session, input->id, true));

  observer.block.store(true, std::memory_order_release);
  ASSERT_TRUE(RuntimeChannelSessionTestAccess::set_typed_ingress_observer(
      **session, input->id, &observer, &BlockingTypedIngressObserver::observe));
  ASSERT_TRUE(publish_value(22));
  expected<void, Error> drain_result = make_unexpected(Error{ErrorCode::kNotReady});
  std::thread receiver([&] {
    const auto deadline = std::chrono::steady_clock::now() + 2s;
    while (!observer.entered.load(std::memory_order_acquire) &&
           std::chrono::steady_clock::now() < deadline) {
      drain_result =
          RuntimeChannelSessionTestAccess::drain_external_inputs(**session, input->owner);
      if (!drain_result) {
        return;
      }
      std::this_thread::yield();
    }
  });
  const auto observer_deadline = std::chrono::steady_clock::now() + 2s;
  while (!observer.entered.load(std::memory_order_acquire) &&
         std::chrono::steady_clock::now() < observer_deadline) {
    std::this_thread::yield();
  }

  // Key assertion: the ordered receive owns the exact incumbent slot through commit, and the
  // arriving value replaces it without recomputing capacity.
  const auto reservations =
      RuntimeChannelSessionTestAccess::typed_ingress_reservations(**session, input->id);
  const auto retained = RuntimeChannelSessionTestAccess::input_reset_state(**session, input->id);
  observer.release.store(true, std::memory_order_release);
  receiver.join();
  ASSERT_TRUE(observer.entered.load(std::memory_order_acquire));
  ASSERT_TRUE(reservations) << runtime_error_message(reservations.error());
  EXPECT_EQ(*reservations, 1U);
  ASSERT_TRUE(retained) << runtime_error_message(retained.error());
  EXPECT_EQ(retained->occupied_samples, 1U);
  EXPECT_EQ(retained->next_arrival_sequence, 2U);
  ASSERT_TRUE(drain_result) << runtime_error_message(drain_result.error());
  const auto released =
      RuntimeChannelSessionTestAccess::typed_ingress_reservations(**session, input->id);
  ASSERT_TRUE(released) << runtime_error_message(released.error());
  EXPECT_EQ(*released, 0U);

  auto binding = (*session)->create_readiness_binding(input->owner,
                                                      RuntimePortBindingRequest{
                                                          .plan_generation = state->plan_generation,
                                                          .run_generation = 1U,
                                                          .kind = RuntimeEventKind::kInputArrival,
                                                          .source = make_source_id(1U),
                                                          .source_clock = ClockId{1U},
                                                          .reference_clock = ClockId{1U},
                                                          .capacity = 2U,
                                                      });
  ASSERT_TRUE(binding) << runtime_error_message(binding.error());
  ASSERT_TRUE((*binding)->poll(TimePoint{1, ClockId{1U}}, nullptr));
  RuntimeEvent event;
  auto drained = (*binding)->drain(std::span<RuntimeEvent>{&event, 1U}, nullptr);
  ASSERT_TRUE(drained) << runtime_error_message(drained.error());
  ASSERT_EQ(*drained, 1U);
  auto record = (*session)->temporal_sample(event.port, event.source_sequence);
  ASSERT_TRUE(record) << runtime_error_message(record.error());
  EXPECT_EQ(record->source_sequence, 2U);
  EXPECT_EQ(record->arrival_sequence, 2U);
  const std::array selection{RuntimeChannelActivationSelection{
      .port = input->id,
      .selection = {InputState::kSelected, SelectionReason::kNone},
      .samples = std::span<const TemporalSampleRecord>{&*record, 1U},
      .destructive = true,
  }};
  ASSERT_TRUE((*session)->prepare_activation(input->owner, 1U, selection));
  auto sample = sink_input.receive();
  ASSERT_TRUE(sample) << runtime_error_message(sample.error());
  EXPECT_EQ(sample->data, 22);
  EXPECT_EQ(sample->metadata.sequence, 2U);
  ASSERT_TRUE((*binding)->retire(event.source_sequence));
  ASSERT_TRUE((*session)->retire_activation(input->owner, 1U, true));
  ASSERT_TRUE(
      (*session)->retire_samples(input->id, std::span<const TemporalSampleRecord>{&*record, 1U}));

  // Key assertion: a non-data catalog head releases the speculative data reservation before
  // retaining ordered control state; with the data slot free, close exercises that release.
  ASSERT_TRUE(publisher->close());
  expected<RuntimeChannelInputResetState, Error> closed_state =
      make_unexpected(Error{ErrorCode::kNotReady});
  const auto close_deadline = std::chrono::steady_clock::now() + 2s;
  while (std::chrono::steady_clock::now() < close_deadline) {
    ASSERT_TRUE(RuntimeChannelSessionTestAccess::drain_external_inputs(**session, input->owner));
    closed_state = RuntimeChannelSessionTestAccess::input_reset_state(**session, input->id);
    if (closed_state && closed_state->end_of_stream_received) {
      break;
    }
    std::this_thread::yield();
  }
  ASSERT_TRUE(closed_state) << runtime_error_message(closed_state.error());
  ASSERT_TRUE(closed_state->end_of_stream_received);
  const auto control_reservations =
      RuntimeChannelSessionTestAccess::typed_ingress_reservations(**session, input->id);
  ASSERT_TRUE(control_reservations) << runtime_error_message(control_reservations.error());
  EXPECT_EQ(*control_reservations, 0U);
  (*session)->cancel();
  EXPECT_TRUE((*session)->join());
}

// Another input's revision can start an owner poll before the pump announces an import. If that
// poll stages the import's head behind full typed storage, releasing the storage must still publish
// a revision for the staged head; no further publication or pump wake arrives to do it.
// REQ: RUNTIME-092
TEST(ChannelBindingParityTest, ExternalCatalogStagedHeadRetriesAfterUnannouncedOwnerPoll) {
  // Key setup: a disarmed session has no pump, so every receive below is an owner poll of an
  // import whose activity mask the pump never set.
  const std::string endpoint_name = unique_service();
  Graph graph{"external-catalog-unannounced-staged-head"};
  const ClockKey clock = graph.bind_shared_clock("runtime-clock", std::make_shared<ManualClock>(0));
  graph.set_default_clock(clock);
  TopicOptions options;
  options.endpoint_name = endpoint_name;
  const auto imported =
      graph.import_topic<std::int32_t>("holomq://" + endpoint_name, std::move(options));
  const auto sink = graph.op<SinkOperator>("sink");
  auto& sink_input = const_cast<Input<std::int32_t>&>(sink->input);
  graph.add_flow(imported.output(), sink->input, ConnectionOptions{.queue_depth = 1U});

  const ExecutionPlan plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto state = ExecutionPlanAccess::retain(plan);
  ASSERT_NE(state, nullptr);
  const auto input =
      std::find_if(state->ports.begin(), state->ports.end(), [](const PortPlanRecord& candidate) {
        return candidate.owner_kind == PortOwnerKind::kOperator &&
               candidate.direction == PortDirection::kInput;
      });
  ASSERT_NE(input, state->ports.end());
  const std::array replay_ports{RuntimeChannelPortReplayRecord{
      .port = input->id,
      .owner = input->owner,
      .direction = PortDirection::kInput,
      .declaration = &sink_input,
      .type_ops = runtime_port_type_ops<std::int32_t>(),
  }};
  auto session = RuntimeChannelSession::create(*state, replay_ports);
  ASSERT_TRUE(session) << runtime_error_message(session.error());
  auto binding = (*session)->create_readiness_binding(input->owner,
                                                      RuntimePortBindingRequest{
                                                          .plan_generation = state->plan_generation,
                                                          .run_generation = 1U,
                                                          .kind = RuntimeEventKind::kInputArrival,
                                                          .source = make_source_id(1U),
                                                          .source_clock = ClockId{1U},
                                                          .reference_clock = ClockId{1U},
                                                          .capacity = 2U,
                                                      });
  ASSERT_TRUE(binding) << runtime_error_message(binding.error());
  auto client_runtime = ChannelRuntime::create();
  ASSERT_TRUE(client_runtime) << runtime_error_message(client_runtime.error());
  auto publisher =
      client_runtime->create_publisher<std::int32_t>(plan.endpoint_catalog(), endpoint_name);
  ASSERT_TRUE(publisher) << runtime_error_message(publisher.error());
  ASSERT_TRUE(wait_for_catalog_subscriber(*publisher));
  const auto publish_value = [&](const std::int32_t value) -> expected<void, Error> {
    const auto deadline = std::chrono::steady_clock::now() + 2s;
    while (std::chrono::steady_clock::now() < deadline) {
      auto published = publisher->emit(value);
      if (published) {
        return {};
      }
      if (published.error().code != ErrorCode::kNotReady) {
        return make_unexpected(std::move(published).error());
      }
      auto refreshed = publisher->update_connections();
      if (!refreshed) {
        return make_unexpected(std::move(refreshed).error());
      }
      std::this_thread::sleep_for(1ms);
    }
    return make_unexpected(Error{ErrorCode::kTimeout});
  };

  const TimePoint now{1, ClockId{1U}};
  const auto poll_until = [&](const auto& done) -> expected<void, Error> {
    const auto deadline = std::chrono::steady_clock::now() + 2s;
    while (std::chrono::steady_clock::now() < deadline) {
      auto polled = (*binding)->poll(now, nullptr);
      if (!polled) {
        return make_unexpected(std::move(polled).error());
      }
      if (done()) {
        return {};
      }
      std::this_thread::sleep_for(1ms);
    }
    return make_unexpected(Error{ErrorCode::kTimeout});
  };
  const auto next_event = [&]() -> expected<RuntimeEvent, Error> {
    RuntimeEvent event;
    auto polled = poll_until([&] {
      auto drained = (*binding)->drain(std::span<RuntimeEvent>{&event, 1U}, nullptr);
      return drained && *drained == 1U;
    });
    if (!polled) {
      return make_unexpected(std::move(polled).error());
    }
    return event;
  };

  ASSERT_TRUE(publish_value(11));
  const auto first = next_event();
  ASSERT_TRUE(first) << runtime_error_message(first.error());
  auto first_record = (*session)->temporal_sample(first->port, first->source_sequence);
  ASSERT_TRUE(first_record) << runtime_error_message(first_record.error());

  // The first sample holds the only typed slot, so the owner stages its successor and then
  // acknowledges every revision.
  ASSERT_TRUE(publish_value(22));
  ASSERT_TRUE(poll_until([&] {
    auto staged = RuntimeChannelSessionTestAccess::staged_data_sequence(**session, input->id);
    return staged && staged->has_value();
  }));
  ASSERT_TRUE(poll_until([&] { return !(*binding)->poll_target().has_value(); }));

  const std::array selection{RuntimeChannelActivationSelection{
      .port = input->id,
      .selection = {InputState::kSelected, SelectionReason::kNone},
      .samples = std::span<const TemporalSampleRecord>{&*first_record, 1U},
      .destructive = true,
  }};
  ASSERT_TRUE((*session)->prepare_activation(input->owner, 1U, selection));
  auto sample = sink_input.receive();
  ASSERT_TRUE(sample) << runtime_error_message(sample.error());
  EXPECT_EQ(sample->data, 11);
  ASSERT_TRUE((*binding)->retire(first->source_sequence));
  ASSERT_TRUE((*session)->retire_activation(input->owner, 1U, true));
  ASSERT_TRUE((*session)->retire_samples(
      input->id, std::span<const TemporalSampleRecord>{&*first_record, 1U}));

  // Key assertion: releasing the slot publishes a revision, so the owner polls the staged head.
  EXPECT_TRUE((*binding)->poll_target().has_value());
  const auto second = next_event();
  ASSERT_TRUE(second) << runtime_error_message(second.error());
  auto second_record = (*session)->temporal_sample(second->port, second->source_sequence);
  ASSERT_TRUE(second_record) << runtime_error_message(second_record.error());
  EXPECT_EQ(second_record->source_sequence, 2U);
  (*session)->cancel();
  EXPECT_TRUE((*session)->join());
}

// One OutputState validates every fanout arm against one immutable Tensor contract. A second
// catalog endpoint with different geometry must not replace the contract established by the first.
// REQ: SYSTEM-001
TEST(ChannelBindingParityTest, CatalogTensorFanoutRejectsConflictingOutputContracts) {
  Graph graph{"catalog-tensor-contract-fanout"};
  const ClockKey default_clock =
      graph.bind_shared_clock("runtime-clock", std::make_shared<ManualClock>(0));
  graph.set_default_clock(default_clock);
  const auto source = graph.op<ContractTensorSourceOperator>("source");
  constexpr std::array first_axes{TensorAxisBounds{.max_extent = 8U, .max_abs_stride_bytes = 1U}};
  TopicOptions first_options;
  first_options.tensor = TensorBoundaryContract{
      .representation = {.memory_kind = MemoryKind::kHost,
                         .dtype = DLDataType{kDLUInt, 8U, 1U},
                         .rank = 1U,
                         .strides = TensorStridePolicy::kContiguousOnly},
      .bounds = TensorBounds{.max_rank = 1U, .max_byte_span = 8U, .axes = first_axes},
      .transfer =
          TensorTransferPolicy{.foreign_emit_policy = InterfaceTensorEmitPolicy::kCopyIfNeeded},
  };
  constexpr std::array second_axes{TensorAxisBounds{.max_extent = 16U, .max_abs_stride_bytes = 1U}};
  TopicOptions second_options;
  second_options.tensor = TensorBoundaryContract{
      .representation = {.memory_kind = MemoryKind::kHost,
                         .dtype = DLDataType{kDLUInt, 8U, 1U},
                         .rank = 1U,
                         .strides = TensorStridePolicy::kContiguousOnly},
      .bounds = TensorBounds{.max_rank = 1U, .max_byte_span = 16U, .axes = second_axes},
      .transfer =
          TensorTransferPolicy{.foreign_emit_policy = InterfaceTensorEmitPolicy::kCopyIfNeeded},
  };
  auto first = graph.export_topic<Tensor>("holomq://" + unique_service(), std::move(first_options));
  auto second =
      graph.export_topic<Tensor>("holomq://" + unique_service(), std::move(second_options));
  graph.add_flow(source->output, first.input());
  graph.add_flow(source->output, second.input());

  const ExecutionPlan plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto state = ExecutionPlanAccess::retain(plan);
  ASSERT_NE(state, nullptr);
  const auto* planned_output = planned_operator_port(*state, PortDirection::kOutput);
  ASSERT_NE(planned_output, nullptr);
  const std::array replay_ports{RuntimeChannelPortReplayRecord{
      .port = planned_output->id,
      .owner = planned_output->owner,
      .direction = PortDirection::kOutput,
      .declaration = const_cast<void*>(static_cast<const void*>(&source->output)),
      .type_ops = runtime_port_type_ops<Tensor>(),
  }};

  auto session = RuntimeChannelSession::create(*state, replay_ports);
  ASSERT_FALSE(session);
  EXPECT_EQ(session.error().code, ErrorCode::kProtocolError);
}

// Runtime rejects a catalog whose service-static Tensor policy differs from the endpoint and
// source-Graph boundary contract only by memory conversion. The same mismatch is checked at both
// executor reconstruction and Channel binding startup.
// REQ: SYSTEM-023
TEST(ChannelBindingParityTest, CatalogTensorRejectsMemoryConversionProjectionMismatch) {
  Graph graph{"catalog-tensor-conversion-projection-mismatch"};
  const ClockKey default_clock =
      graph.bind_shared_clock("runtime-clock", std::make_shared<ManualClock>(0));
  graph.set_default_clock(default_clock);
  const auto source = graph.op<ContractTensorSourceOperator>("source");
  TopicOptions options;
  options.tensor = TensorBoundaryContract{
      .representation = {.memory_kind = MemoryKind::kHost,
                         .dtype = DLDataType{kDLUInt, 8U, 1U},
                         .rank = 1U,
                         .strides = TensorStridePolicy::kContiguousOnly},
      .bounds = TensorBounds{.max_rank = 1U, .max_byte_span = 16U},
      .transfer =
          TensorTransferPolicy{.foreign_emit_policy = InterfaceTensorEmitPolicy::kCopyIfNeeded},
      .memory_conversion = MemoryConversionPolicy::kDisable,
  };
  auto exported = graph.export_topic<Tensor>("holomq://" + unique_service(), std::move(options));
  graph.add_flow(source->output, exported.input());

  const ExecutionPlan plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto state = ExecutionPlanAccess::retain(plan);
  ASSERT_NE(state, nullptr);
  const auto* catalog_state = ChannelEndpointCatalogAccess::state(state->endpoint_catalog);
  ASSERT_NE(catalog_state, nullptr);
  ASSERT_EQ(catalog_state->endpoints.size(), 1U);

  auto corrupted_catalog = std::make_shared<ChannelEndpointCatalogState>(*catalog_state);
  ASSERT_TRUE(corrupted_catalog->endpoints.front().tensor);
  ASSERT_TRUE(corrupted_catalog->endpoints.front().service_static.tensor);
  // NOLINTNEXTLINE(bugprone-unchecked-optional-access): guarded by ASSERT_TRUE above.
  corrupted_catalog->endpoints.front().service_static.tensor->memory_conversion =
      MemoryConversionPolicy::kAllowIfSafe;
  auto corrupted_state = std::make_shared<ExecutionPlanState>(*state);
  corrupted_state->endpoint_catalog = ChannelEndpointCatalogAccess::make(corrupted_catalog);

  auto reconstructed = GraphExec::reconstruct(corrupted_state, RunGenerationId{1U});
  ASSERT_FALSE(reconstructed);
  EXPECT_EQ(reconstructed.error().message, "RUNTIME_EXTERNAL_BINDING_UNAVAILABLE");

  const auto* planned_output = planned_operator_port(*corrupted_state, PortDirection::kOutput);
  ASSERT_NE(planned_output, nullptr);
  ContractTensorSourceOperator runtime_source;
  OperatorSpec runtime_source_spec;
  runtime_source.setup(runtime_source_spec);
  const std::array replay_ports{RuntimeChannelPortReplayRecord{
      .port = planned_output->id,
      .owner = planned_output->owner,
      .direction = PortDirection::kOutput,
      .declaration = static_cast<void*>(&runtime_source.output),
      .type_ops = runtime_port_type_ops<Tensor>(),
  }};
  auto session = RuntimeChannelSession::create(*corrupted_state, replay_ports);
  ASSERT_FALSE(session);
  EXPECT_EQ(session.error().code, ErrorCode::kProtocolError);
}

// Every catalog endpoint is internally consistent, but one output cannot adopt two different
// consumer memory-conversion policies across its external fanout.
// REQ: SYSTEM-023
TEST(ChannelBindingParityTest, CatalogTensorFanoutRejectsConflictingMemoryConversion) {
  Graph graph{"catalog-tensor-conversion-fanout"};
  const ClockKey default_clock =
      graph.bind_shared_clock("runtime-clock", std::make_shared<ManualClock>(0));
  graph.set_default_clock(default_clock);
  const auto source = graph.op<ContractTensorSourceOperator>("source");
  const auto make_options = [](const MemoryConversionPolicy conversion) {
    TopicOptions options;
    options.tensor = TensorBoundaryContract{
        .representation = {.memory_kind = MemoryKind::kHost,
                           .dtype = DLDataType{kDLUInt, 8U, 1U},
                           .rank = 1U,
                           .strides = TensorStridePolicy::kContiguousOnly},
        .bounds = TensorBounds{.max_rank = 1U, .max_byte_span = 16U},
        .transfer =
            TensorTransferPolicy{.foreign_emit_policy = InterfaceTensorEmitPolicy::kCopyIfNeeded},
        .memory_conversion = conversion,
    };
    return options;
  };
  auto first = graph.export_topic<Tensor>("holomq://" + unique_service(),
                                          make_options(MemoryConversionPolicy::kDisable));
  auto second = graph.export_topic<Tensor>("holomq://" + unique_service(),
                                           make_options(MemoryConversionPolicy::kAllowIfSafe));
  graph.add_flow(source->output, first.input());
  graph.add_flow(source->output, second.input());

  const ExecutionPlan plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto state = ExecutionPlanAccess::retain(plan);
  ASSERT_NE(state, nullptr);
  const auto* planned_output = planned_operator_port(*state, PortDirection::kOutput);
  ASSERT_NE(planned_output, nullptr);
  ContractTensorSourceOperator runtime_source;
  OperatorSpec runtime_source_spec;
  runtime_source.setup(runtime_source_spec);
  const std::array replay_ports{RuntimeChannelPortReplayRecord{
      .port = planned_output->id,
      .owner = planned_output->owner,
      .direction = PortDirection::kOutput,
      .declaration = static_cast<void*>(&runtime_source.output),
      .type_ops = runtime_port_type_ops<Tensor>(),
  }};

  auto session = RuntimeChannelSession::create(*state, replay_ports);
  ASSERT_FALSE(session);
  EXPECT_EQ(session.error().code, ErrorCode::kProtocolError);
}

// Catalog fanout stages one foreign Tensor copy and shares its exportable BufferHandle across
// every external service. Re-emitting an imported HoloMQ Tensor stays on the zero-copy path.
// REQ: SYSTEM-006
// REQ: SYSTEM-007
// REQ: SYSTEM-009
TEST(ChannelBindingParityTest, CatalogTensorFanoutCopiesOnceAndReusesExportableBacking) {
  Graph graph{"catalog-tensor-shared-export"};
  const ClockKey default_clock =
      graph.bind_shared_clock("runtime-clock", std::make_shared<ManualClock>(0));
  graph.set_default_clock(default_clock);
  auto source = graph.op<ContractTensorSourceOperator>("source");
  static constexpr std::array axes{TensorAxisBounds{.max_extent = 16U, .max_abs_stride_bytes = 1U}};
  const auto make_options = [&](const std::string& endpoint_name) {
    TopicOptions options;
    options.endpoint_name = endpoint_name;
    options.bounds.subscriber = SubscriberEndpointBounds{
        .queue_depth = 2U,
        .max_borrowed_samples = 2U,
    };
    options.tensor = TensorBoundaryContract{
        .representation = {.memory_kind = MemoryKind::kHost,
                           .dtype = DLDataType{kDLUInt, 8U, 1U},
                           .rank = 1U,
                           .strides = TensorStridePolicy::kContiguousOnly},
        .bounds = TensorBounds{.max_rank = 1U, .max_byte_span = 16U, .axes = axes},
        .transfer =
            TensorTransferPolicy{.foreign_emit_policy = InterfaceTensorEmitPolicy::kCopyIfNeeded},
    };
    return options;
  };
  const std::string missing_name = unique_service();
  const std::string first_name = unique_service();
  const std::string second_name = unique_service();
  auto missing = graph.export_topic<Tensor>("holomq://" + missing_name, make_options(missing_name));
  auto first = graph.export_topic<Tensor>("holomq://" + first_name, make_options(first_name));
  auto second = graph.export_topic<Tensor>("holomq://" + second_name, make_options(second_name));
  graph.add_flow(source->output, missing.input());
  graph.add_flow(source->output, first.input());
  graph.add_flow(source->output, second.input());

  const ExecutionPlan plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto state = ExecutionPlanAccess::retain(plan);
  ASSERT_NE(state, nullptr);
  const auto* planned_output = planned_operator_port(*state, PortDirection::kOutput);
  ASSERT_NE(planned_output, nullptr);
  ContractTensorSourceOperator runtime_source;
  OperatorSpec runtime_source_spec;
  runtime_source.setup(runtime_source_spec);
  const std::array replay_ports{RuntimeChannelPortReplayRecord{
      .port = planned_output->id,
      .owner = planned_output->owner,
      .direction = PortDirection::kOutput,
      .declaration = static_cast<void*>(&runtime_source.output),
      .type_ops = runtime_port_type_ops<Tensor>(),
  }};
  auto session = RuntimeChannelSession::create(*state, replay_ports);
  ASSERT_TRUE(session) << runtime_error_message(session.error());
  auto client_runtime = ChannelRuntime::create();
  ASSERT_TRUE(client_runtime) << runtime_error_message(client_runtime.error());
  auto first_subscriber =
      client_runtime->create_subscriber<Tensor>(plan.endpoint_catalog(), first_name);
  auto second_subscriber =
      client_runtime->create_subscriber<Tensor>(plan.endpoint_catalog(), second_name);
  ASSERT_TRUE(first_subscriber) << runtime_error_message(first_subscriber.error());
  ASSERT_TRUE(second_subscriber) << runtime_error_message(second_subscriber.error());
  ASSERT_TRUE((*session)->refresh_connections());
  ASSERT_TRUE((*session)->arm());

  constexpr std::size_t kByteOffset = 2U;
  auto tracked = make_host_copy_tracking_tensor(kByteOffset);
  ASSERT_NE(tracked.tensor.data(), nullptr);
  ASSERT_TRUE((*session)->prepare_activation(planned_output->owner, 1U, {}));
  ASSERT_TRUE(runtime_source.output.emit(Sample<Tensor>{tracked.tensor, {}}));
  ASSERT_TRUE((*session)->retire_activation(planned_output->owner, 1U, true));
  auto first_received = receive_catalog_tensor(*first_subscriber);
  auto second_received = receive_catalog_tensor(*second_subscriber);
  ASSERT_TRUE(first_received) << runtime_error_message(first_received.error());
  ASSERT_TRUE(second_received) << runtime_error_message(second_received.error());
  EXPECT_EQ(tracked.state->host_synchronizations.load(std::memory_order_relaxed), 1U);
  const std::size_t logical_byte_size = tracked.state->data.size() - kByteOffset;
  ASSERT_EQ(first_received->data.nbytes(), static_cast<std::int64_t>(logical_byte_size));
  ASSERT_EQ(second_received->data.nbytes(), static_cast<std::int64_t>(logical_byte_size));
  EXPECT_EQ(
      std::memcmp(
          first_received->data.data(), tracked.state->data.data() + kByteOffset, logical_byte_size),
      0);
  EXPECT_EQ(std::memcmp(second_received->data.data(),
                        tracked.state->data.data() + kByteOffset,
                        logical_byte_size),
            0);
  EXPECT_EQ(first_received->data.data(), second_received->data.data());

  ASSERT_TRUE((*session)->prepare_activation(planned_output->owner, 2U, {}));
  ASSERT_TRUE(runtime_source.output.emit(Sample<Tensor>{first_received->data, {}}));
  ASSERT_TRUE((*session)->retire_activation(planned_output->owner, 2U, true));
  auto republished = receive_catalog_tensor(*first_subscriber);
  ASSERT_TRUE(republished) << runtime_error_message(republished.error());
  EXPECT_EQ(
      std::memcmp(
          republished->data.data(), tracked.state->data.data() + kByteOffset, logical_byte_size),
      0);
  EXPECT_EQ(tracked.state->host_synchronizations.load(std::memory_order_relaxed), 1U);
}

// A replayable idle source gives the complete RunSession startup path a real catalog export.
class IdleExportSource final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    static constexpr std::array<std::int64_t, 1U> shape{16};
    spec.output(output, "output")
        .max_emits_per_compute(1U)
        .produces_tensor(TensorOutputSpec{
            .representation = {.memory_kind = MemoryKind::kHost,
                               .dtype = DLDataType{kDLUInt, 8U, 1U},
                               .rank = 1U,
                               .strides = TensorStridePolicy::kContiguousOnly},
            .bounds = tensor_bounds(shape),
            .transfer = TensorTransferPolicy{.foreign_emit_policy =
                                                 InterfaceTensorEmitPolicy::kCopyIfNeeded},
        });
  }
  [[nodiscard]] Contract contract() const override {
    Contract result;
    result.trigger(OnClock{.period = 10ms});
    return result;
  }
  [[nodiscard]] expected<void, Error> compute(ExecutionContext&) override { return {}; }
  Output<Tensor> output;
};

// One real catalog export; unlike a same-process sidecar, its BufferHandle publisher needs
// passive maintenance. The Runtime source declaration stays alive until the session is destroyed.
struct IdleExportSessionFixture {
  IdleExportSource source;
  OperatorSpec source_spec;
  ExecutionPlan compiled;
  std::shared_ptr<ExecutionPlanState> state;
  std::array<RuntimeChannelPortReplayRecord, 1U> replay;

  explicit IdleExportSessionFixture(const CompileOptions& compile_options = {},
                                    bool partition_source = false) {
    source.setup(source_spec);
    Graph graph{"idle-export-session"};
    graph.set_default_clock(graph.bind_shared_clock("clock", std::make_shared<ManualClock>(0)));
    const auto authored = graph.op<IdleExportSource>("source");
    if (partition_source) {
      graph.partition("producer").add(authored);
    }
    TopicOptions options;
    options.tensor = TensorBoundaryContract{
        .representation = {.memory_kind = MemoryKind::kHost,
                           .dtype = DLDataType{kDLUInt, 8U, 1U},
                           .rank = 1U,
                           .strides = TensorStridePolicy::kContiguousOnly},
        .bounds = TensorBounds{.max_rank = 1U, .max_byte_span = 16U},
        .transfer =
            TensorTransferPolicy{.foreign_emit_policy = InterfaceTensorEmitPolicy::kCopyIfNeeded},
    };
    const std::string endpoint_name = unique_service();
    options.endpoint_name = endpoint_name;
    const auto exported = graph.export_topic<Tensor>("holomq://" + endpoint_name, options);
    graph.add_flow(authored->output, exported.input());
    compiled = compile(graph, compile_options);
    const auto retained = ExecutionPlanAccess::retain(compiled);
    if (!compiled.ok() || retained == nullptr) {
      return;
    }
    state = std::make_shared<ExecutionPlanState>(*retained);
    const auto* output = planned_operator_port(*state, PortDirection::kOutput);
    if (output == nullptr) {
      state.reset();
      return;
    }
    replay[0] = {.port = output->id,
                 .owner = output->owner,
                 .direction = PortDirection::kOutput,
                 .declaration = &source.output,
                 .type_ops = runtime_port_type_ops<Tensor>()};
  }
};

// An export-only catalog Tensor uses BufferHandle ownership and has no ingress pump.
// Physical maintenance join is required before reset/re-arm.
// REQ: RUNTIME-100
TEST(ChannelBindingParityTest, IdleTensorMaintenanceUsesTimedTurnsAndJoinsBeforeRearm) {
  test::skip_without_cuda_device();
  IdleExportSessionFixture fixture;
  ASSERT_NE(fixture.state, nullptr);
  auto counters = std::make_shared<RuntimePhaseCounters>();
  fixture.state->executable_factories.phase_counters = counters;
  auto session = RuntimeChannelSession::create(*fixture.state, fixture.replay);
  ASSERT_TRUE(session) << runtime_error_message(session.error());
  auto eligible = RuntimeChannelSessionTestAccess::publisher_maintenance_endpoint_count(**session);
  ASSERT_TRUE(eligible);
  EXPECT_EQ(*eligible, 1U);
  ASSERT_TRUE((*session)->refresh_connections());
  const auto start = std::chrono::steady_clock::now();
  ASSERT_TRUE((*session)->arm());
  // This is an explicit idle cost observation, not an interleaving barrier or a latency promise.
  std::this_thread::sleep_for(1s);
  (*session)->cancel();
  EXPECT_FALSE((*session)->reset());
  ASSERT_TRUE((*session)->join());
  const auto elapsed_duration = std::chrono::steady_clock::now() - start;
  const double elapsed = std::chrono::duration<double>(elapsed_duration).count();
  const auto phases = counters->snapshot();
  const auto turns =
      phases[RuntimePhaseCounters::index(RuntimePhaseCounter::kPublisherMaintenanceTurns)];
  const auto attempts =
      phases[RuntimePhaseCounters::index(RuntimePhaseCounter::kPublisherMaintenanceAttempts)];
  const auto usage = counters->thread_usage_snapshot();
  const auto& worker = usage[RuntimePhaseCounters::thread_usage_index(
      RuntimeThreadUsageRole::kPublisherMaintenance)];
  EXPECT_EQ(worker.samples, 1U);
  EXPECT_EQ(turns, attempts);
  EXPECT_GT(turns, 0U);
  EXPECT_LE(static_cast<double>(turns) / elapsed, 110.0);
  // The ten-second CPU-fraction budget belongs to controlled performance qualification.
  // Routine tests check cadence and lifecycle without asserting shared-host scheduler noise.
  RecordProperty("idle_seconds", std::to_string(elapsed));
  RecordProperty("maintenance_turns", std::to_string(turns));
  EXPECT_EQ(
      usage[RuntimePhaseCounters::thread_usage_index(RuntimeThreadUsageRole::kChannelPump)].samples,
      0U);
  ASSERT_TRUE((*session)->reset());
  ASSERT_TRUE((*session)->refresh_connections());
  ASSERT_TRUE((*session)->arm());
  (*session)->cancel();
  ASSERT_TRUE((*session)->join());
  EXPECT_EQ(counters
                ->thread_usage_snapshot()[RuntimePhaseCounters::thread_usage_index(
                    RuntimeThreadUsageRole::kPublisherMaintenance)]
                .samples,
            2U);
}

#if defined(__linux__)
class MaintenanceAffinityObservation final : public RuntimeSupportThreadControl {
 public:
  expected<void, Error> enter(SupportThreadRole role) override {
    if (role == SupportThreadRole::kChannelPump) {
      ++ingress_entries;
    }
    return {};
  }
  expected<void, Error> enter_publisher_maintenance() override {
    auto observed = LinuxThreadController::snapshot();
    if (!observed) {
      return make_unexpected(std::move(observed).error());
    }
    maintenance_affinity = std::move(observed->affinity);
    maintenance_entered.release();
    return {};
  }
  CPUAffinity maintenance_affinity;
  std::binary_semaphore maintenance_entered{0};
  std::atomic<std::size_t> ingress_entries{};
};
#endif

// REQ: RUNTIME-099
TEST(ChannelBindingParityTest, UnboundSupportThreadSnapshotDiagnosticHasNoRequestedAffinity) {
  // A failed baseline read has no affinity request, unlike even an empty malformed binding.
  RuntimeSupportThreadPlacementFailure failure{
      .present = true,
      .role = SupportThreadRole::kController,
      .phase = RuntimeSupportThreadPlacementPhase::kReadback,
      .error = Error{ErrorCode::kResourceExhausted, "affinity snapshot failed"},
  };
  EXPECT_EQ(runtime_support_thread_placement_required(failure), "role=controller");
  EXPECT_EQ(runtime_support_thread_placement_provided(failure), "phase=runtime_readback");

  failure.requested = CPUAffinity{};
  EXPECT_EQ(runtime_support_thread_placement_required(failure), "role=controller,requested=[]");
  failure.requested = CPUAffinity{7U};
  EXPECT_EQ(runtime_support_thread_placement_required(failure), "role=controller,requested=[7]");
}

// REQ: RUNTIME-099
// REQ: RUNTIME-100
TEST(ChannelBindingParityTest, ExportOnlyMaintenanceRestoresBaselineAffinityUnlessExplicitlyBound) {
#if defined(__linux__)
  test::skip_without_cuda_device();
  const auto original = LinuxThreadController::snapshot();
  ASSERT_TRUE(original);
  if (original->affinity.cores.size() < 2U) {
    GTEST_SKIP() << "Need at least two permitted CPUs";
  }
  for (const bool explicit_binding : {false, true}) {
    SCOPED_TRACE(explicit_binding);
    CompileOptions options;
    options.deployment.bind_support_thread_affinity(SupportThreadRole::kController,
                                                    CPUAffinity{original->affinity.cores.front()});
    const CPUAffinity channel_mask{original->affinity.cores.back()};
    if (explicit_binding) {
      options.deployment.bind_support_thread_affinity(SupportThreadRole::kChannelPump,
                                                      channel_mask);
    }
    const IdleExportSessionFixture fixture{options};
    ASSERT_TRUE(fixture.compiled.ok()) << fixture.compiled.json();
    auto control = std::make_shared<MaintenanceAffinityObservation>();
    auto counters = std::make_shared<RuntimePhaseCounters>();
    auto plan = RuntimeTestPlanAccess::with_support_thread_control(fixture.compiled, control);
    plan = RuntimeTestPlanAccess::with_phase_counters(plan, counters);
    auto session = run_async(plan);
    const bool entered = control->maintenance_entered.try_acquire_for(5s);
    session.request_stop();
    session.wait();
    ASSERT_TRUE(entered);
    EXPECT_TRUE(session.diagnostics().empty());
    EXPECT_EQ(control->maintenance_affinity.cores,
              explicit_binding ? channel_mask.cores : original->affinity.cores);
    EXPECT_EQ(control->ingress_entries.load(), 0U);
    const auto usage = counters->thread_usage_snapshot();
    EXPECT_EQ(usage[RuntimePhaseCounters::thread_usage_index(
                        RuntimeThreadUsageRole::kPublisherMaintenance)]
                  .samples,
              1U);
    EXPECT_EQ(usage[RuntimePhaseCounters::thread_usage_index(RuntimeThreadUsageRole::kChannelPump)]
                  .samples,
              0U);
  }
#else
  GTEST_SKIP() << "CPU-affinity application is supported only on Linux";
#endif
}

// REQ: RUNTIME-099
// REQ: RUNTIME-100
TEST(ChannelBindingParityTest,
     ExportOnlyMaintenancePreservesBaselineAffinityBeforeInlinePartitionPlacement) {
#if defined(__linux__)
  test::skip_without_cuda_device();
  const auto original = LinuxThreadController::snapshot();
  ASSERT_TRUE(original);
  if (original->affinity.cores.size() < 2U) {
    GTEST_SKIP() << "Need at least two permitted CPUs";
  }
  const CPUAffinity partition_mask{original->affinity.cores.front()};
  const CPUAffinity channel_mask{original->affinity.cores.back()};
  for (const bool explicit_binding : {false, true}) {
    SCOPED_TRACE(explicit_binding);
    CompileOptions options;
    options.deployment.bind_thread_placement("producer",
                                             ThreadPlacement{.affinity = partition_mask});
    if (explicit_binding) {
      options.deployment.bind_support_thread_affinity(SupportThreadRole::kChannelPump,
                                                      channel_mask);
    }
    const IdleExportSessionFixture fixture{options, true};
    ASSERT_TRUE(fixture.compiled.ok()) << fixture.compiled.json();
    ASSERT_NE(fixture.state, nullptr);
    // One callback partition executes inline before the maintenance worker is created.
    ASSERT_EQ(fixture.state->partition_runners.size(), 1U);
    const auto lane_id = fixture.state->partition_runners.front().execution_lane;
    const auto lanes = fixture.compiled.execution_lanes();
    const auto lane = std::find_if(lanes.begin(), lanes.end(), [lane_id](const auto& candidate) {
      return candidate.execution_lane == lane_id;
    });
    ASSERT_NE(lane, lanes.end());
    const auto& accepted_affinity = lane->accepted_placement.affinity;
    if (!accepted_affinity.has_value()) {
      FAIL() << "The inline partition must retain its requested affinity";
    }
    EXPECT_EQ(accepted_affinity->cores, partition_mask.cores);
    const auto support = fixture.compiled.support_thread_affinities();
    EXPECT_EQ(std::count_if(
                  support.begin(),
                  support.end(),
                  [](const auto& record) { return record.role == SupportThreadRole::kController; }),
              0);
    EXPECT_EQ(std::count_if(support.begin(),
                            support.end(),
                            [](const auto& record) {
                              return record.role == SupportThreadRole::kChannelPump;
                            }),
              explicit_binding ? 1 : 0);

    auto control = std::make_shared<MaintenanceAffinityObservation>();
    auto counters = std::make_shared<RuntimePhaseCounters>();
    auto plan = RuntimeTestPlanAccess::with_support_thread_control(fixture.compiled, control);
    plan = RuntimeTestPlanAccess::with_phase_counters(plan, counters);
    auto session = run_async(plan);
    const bool entered = control->maintenance_entered.try_acquire_for(5s);
    session.request_stop();
    session.wait();

    ASSERT_TRUE(entered);
    EXPECT_EQ(session.termination(), RunTermination::kStopped);
    EXPECT_TRUE(session.diagnostics().empty());
    EXPECT_EQ(control->maintenance_affinity.cores,
              explicit_binding ? channel_mask.cores : original->affinity.cores);
    EXPECT_EQ(control->ingress_entries.load(), 0U);
    const auto usage = counters->thread_usage_snapshot();
    EXPECT_EQ(usage[RuntimePhaseCounters::thread_usage_index(
                        RuntimeThreadUsageRole::kPublisherMaintenance)]
                  .samples,
              1U);
    EXPECT_EQ(usage[RuntimePhaseCounters::thread_usage_index(RuntimeThreadUsageRole::kChannelPump)]
                  .samples,
              0U);
  }
#else
  GTEST_SKIP() << "CPU-affinity application is supported only on Linux";
#endif
}

// REQ: RUNTIME-099
// REQ: RUNTIME-100
TEST(ChannelBindingParityTest, ExportOnlyMaintenanceAffinityFailureJoinsBeforeSessionCompletes) {
#if defined(__linux__)
  test::skip_without_cuda_device();
  const auto original = LinuxThreadController::snapshot();
  ASSERT_TRUE(original);
  ASSERT_FALSE(original->affinity.cores.empty());
  CompileOptions options;
  options.deployment.bind_support_thread_affinity(SupportThreadRole::kChannelPump,
                                                  CPUAffinity{original->affinity.cores.front()});
  const IdleExportSessionFixture fixture{options};
  ASSERT_TRUE(fixture.compiled.ok()) << fixture.compiled.json();
  auto counters = std::make_shared<RuntimePhaseCounters>();
  auto control = std::make_shared<MaintenanceAffinityObservation>();
  auto plan = RuntimeTestPlanAccess::with_support_thread_affinity_core_for_test(
      fixture.compiled, SupportThreadRole::kChannelPump, CPU_SETSIZE);
  plan = RuntimeTestPlanAccess::with_phase_counters(plan, counters);
  plan = RuntimeTestPlanAccess::with_support_thread_control(plan, control);
  auto session = run_async(plan);
  const bool stopped = session.wait_for(5s);
  if (!stopped) {
    session.request_stop();
  }
  session.wait();
  ASSERT_TRUE(stopped);
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  EXPECT_FALSE(control->maintenance_entered.try_acquire());
  EXPECT_EQ(control->ingress_entries.load(), 0U);
  const auto usage = counters->thread_usage_snapshot();
  EXPECT_EQ(
      usage[RuntimePhaseCounters::thread_usage_index(RuntimeThreadUsageRole::kPublisherMaintenance)]
          .samples,
      1U);
  EXPECT_EQ(
      usage[RuntimePhaseCounters::thread_usage_index(RuntimeThreadUsageRole::kChannelPump)].samples,
      0U);
  EXPECT_EQ(counters->snapshot()[RuntimePhaseCounters::index(
                RuntimePhaseCounter::kPublisherMaintenanceTurns)],
            0U);
#else
  GTEST_SKIP() << "CPU-affinity application is supported only on Linux";
#endif
}

// Pauses the captured false wait predicate for
// JoiningMaintenanceStopSerializesWithFalseWaitPredicate without notifying the production wait.
struct MaintenanceWaitBarrier {
  std::binary_semaphore predicate_paused{0};
  std::binary_semaphore resume_predicate{0};
  std::binary_semaphore joining_reached{0};
  std::binary_semaphore stop_published{0};
  std::atomic<bool> paused{};
  std::atomic<bool> resumed{};
  std::atomic<bool> predicate_left{};
  std::atomic<bool> joining_seen{};
  std::atomic<bool> published_seen{};
  std::atomic<bool> stopped_before_predicate_left{};

  void release() noexcept {
    if (!resumed.exchange(true)) {
      resume_predicate.release();
    }
  }
  static void predicate(void* opaque, bool stopped) noexcept {
    auto& self = *static_cast<MaintenanceWaitBarrier*>(opaque);
    if (!stopped && !self.paused.exchange(true)) {
      self.predicate_paused.release();
      self.resume_predicate.acquire();
      self.predicate_left.store(true);
    }
  }
  static void joining_stop(void* opaque, bool published) noexcept {
    auto& self = *static_cast<MaintenanceWaitBarrier*>(opaque);
    if (!published && !self.joining_seen.exchange(true)) {
      self.joining_reached.release();
    }
    if (published && !self.published_seen.exchange(true)) {
      self.stopped_before_predicate_left.store(!self.predicate_left.load());
      self.stop_published.release();
    }
  }
};

// The false predicate is captured under the wait mutex and returned unchanged after the barrier.
// Public cancel can publish while it is held; the joining store must serialize after it leaves.
// REQ: RUNTIME-100
TEST(ChannelBindingParityTest, JoiningMaintenanceStopSerializesWithFalseWaitPredicate) {
  test::skip_without_cuda_device();
  IdleExportSessionFixture fixture;
  ASSERT_NE(fixture.state, nullptr);
  MaintenanceWaitBarrier barrier;
  RuntimePublisherMaintenanceWaitTestControl control{
      .state = &barrier,
      .predicate = &MaintenanceWaitBarrier::predicate,
      .joining_stop = &MaintenanceWaitBarrier::joining_stop,
  };
  auto session = RuntimeChannelSession::create(*fixture.state, fixture.replay);
  ASSERT_TRUE(session);
  ASSERT_TRUE(
      RuntimeChannelSessionTestAccess::bind_publisher_maintenance_wait_control(**session, control));
  ASSERT_TRUE((*session)->arm());
  const ScopeExit release_predicate{[&] { barrier.release(); }};
  // Key setup: cancellation races with a false predicate still holding the wait mutex.
  ASSERT_TRUE(barrier.predicate_paused.try_acquire_for(5s));
  std::binary_semaphore cancel_returned{0};
  std::binary_semaphore quiesced{0};
  std::thread controller{[&] {
    (*session)->cancel();
    cancel_returned.release();
    (*session)->quiesce_publisher_maintenance();
    quiesced.release();
  }};
  const ScopeExit join_controller{[&] {
    barrier.release();
    controller.join();
  }};
  EXPECT_TRUE(cancel_returned.try_acquire_for(5s));
  ASSERT_TRUE(barrier.joining_reached.try_acquire_for(5s));
  // This bounds observation of a forbidden transition, not a retirement latency budget. The
  // production 10 ms due time is untouched, and the test sends no wake to the condition variable.
  // Key assertion: joining cannot publish its serialized stop until the predicate leaves.
  const bool published_while_held = barrier.stop_published.try_acquire_for(100ms);
  EXPECT_FALSE(published_while_held);
  barrier.release();
  ASSERT_TRUE(quiesced.try_acquire_for(5s));
  EXPECT_TRUE(barrier.published_seen.load());
  EXPECT_FALSE(barrier.stopped_before_predicate_left.load());
  ASSERT_TRUE((*session)->join());
}

class RejectMaintenanceStartup final : public RuntimeSupportThreadControl {
 public:
  expected<void, Error> enter(SupportThreadRole) override {
    entries.fetch_add(1U, std::memory_order_relaxed);
    return make_unexpected(Error{ErrorCode::kNotSupported});
  }
  std::atomic<std::uint32_t> entries{};
};

// REQ: RUNTIME-100
TEST(ChannelBindingParityTest, PublisherMaintenanceStartupFailureJoinsBeforeReturning) {
  test::skip_without_cuda_device();
  IdleExportSessionFixture fixture;
  ASSERT_NE(fixture.state, nullptr);
  auto counters = std::make_shared<RuntimePhaseCounters>();
  auto control = std::make_shared<RejectMaintenanceStartup>();
  fixture.state->executable_factories.phase_counters = counters;
  fixture.state->executable_factories.support_thread_control = control;
  auto session = RuntimeChannelSession::create(*fixture.state, fixture.replay);
  ASSERT_TRUE(session) << runtime_error_message(session.error());
  auto eligible = RuntimeChannelSessionTestAccess::publisher_maintenance_endpoint_count(**session);
  ASSERT_TRUE(eligible);
  EXPECT_EQ(*eligible, 1U);
  ASSERT_TRUE((*session)->refresh_connections());
  EXPECT_FALSE((*session)->arm());
  EXPECT_EQ(control->entries.load(std::memory_order_acquire), 1U);
  const auto usage = counters->thread_usage_snapshot();
  EXPECT_EQ(
      usage[RuntimePhaseCounters::thread_usage_index(RuntimeThreadUsageRole::kPublisherMaintenance)]
          .samples,
      1U);
  EXPECT_EQ(
      usage[RuntimePhaseCounters::thread_usage_index(RuntimeThreadUsageRole::kChannelPump)].samples,
      0U);
  EXPECT_EQ(counters->snapshot()[RuntimePhaseCounters::index(
                RuntimePhaseCounter::kPublisherMaintenanceTurns)],
            0U);
  session->reset();
  EXPECT_EQ(counters
                ->thread_usage_snapshot()[RuntimePhaseCounters::thread_usage_index(
                    RuntimeThreadUsageRole::kPublisherMaintenance)]
                .samples,
            1U);
}

// Supplies more exported endpoints than one maintenance turn can visit for
// CatalogTensorIdleMaintenanceSkipsBusyPublisherAndRevisitsFairly.
class IdleCatalogInventorySource final : public Operator<> {
 public:
  static constexpr std::size_t kCount = 17U;
  static constexpr std::array<std::int64_t, 1U> kShape{16};
  static constexpr DLDataType kDtype{kDLUInt, 8U, 1U};

  void setup(OperatorSpec& spec) override {
    for (std::size_t index = 0U; index < outputs.size(); ++index) {
      spec.output(outputs[index], "output" + std::to_string(index))
          .max_emits_per_compute(1U)
          .produces_tensor(TensorOutputSpec{
              .representation = {.memory_kind = MemoryKind::kHost,
                                 .dtype = kDtype,
                                 .rank = 1U,
                                 .strides = TensorStridePolicy::kContiguousOnly},
              .bounds = tensor_bounds(kShape),
              .transfer = TensorTransferPolicy{.foreign_emit_policy =
                                                   InterfaceTensorEmitPolicy::kCopyIfNeeded},
          });
    }
  }
  [[nodiscard]] expected<void, Error> compute(ExecutionContext&) override { return {}; }
  std::array<Output<Tensor>, kCount> outputs;
};

// Holds one publisher gate while the other 16 endpoints in
// CatalogTensorIdleMaintenanceSkipsBusyPublisherAndRevisitsFairly retire their returned claims.
struct PublisherGateHold {
  std::mutex mutex;
  std::condition_variable ready;
  bool entered{};
  bool released{};

  static void hold(void* opaque) noexcept {
    auto& self = *static_cast<PublisherGateHold*>(opaque);
    std::unique_lock lock{self.mutex};
    self.entered = true;
    self.ready.notify_all();
    self.ready.wait(lock, [&] { return self.released; });
  }
  bool wait_for_entry() {
    std::unique_lock lock{mutex};
    return ready.wait_for(lock, 2s, [&] { return entered; });
  }
  void release() {
    const std::lock_guard lock{mutex};
    released = true;
    ready.notify_all();
  }
};

// More endpoints than one turn can attempt, with the first ordinary publisher gate held.
// Returning every envelope must retire the other publication owners before that gate opens;
// the advancing cursor must later revisit the held endpoint without another application emit.
// REQ: RUNTIME-100
// Graph: source.output[0..16] -> 17 external Tensor subscribers.
// Optional stress leg: busy-producer -> unconsumed-input (blocking queue depth 8).
void check_idle_catalog_inventory(const bool ready_ingress) {
  test::skip_without_cuda_device();
  using Source = IdleCatalogInventorySource;
  Graph graph{"idle-catalog-inventory"};
  graph.set_default_clock(graph.bind_shared_clock("clock", std::make_shared<ManualClock>(0)));
  auto authored = graph.op<Source>("source");
  std::array<std::string, Source::kCount> names;
  for (std::size_t index = 0U; index < names.size(); ++index) {
    names[index] = unique_service();
    TopicOptions options;
    options.endpoint_name = names[index];
    options.bounds.subscriber =
        SubscriberEndpointBounds{.queue_depth = 2U, .max_borrowed_samples = 2U};
    options.tensor = TensorBoundaryContract{
        .representation = {.memory_kind = MemoryKind::kHost,
                           .dtype = Source::kDtype,
                           .rank = 1U,
                           .strides = TensorStridePolicy::kContiguousOnly},
        .bounds = tensor_bounds(Source::kShape),
        .transfer =
            TensorTransferPolicy{.foreign_emit_policy = InterfaceTensorEmitPolicy::kCopyIfNeeded},
    };
    auto exported = graph.export_topic<Tensor>("holomq://" + names[index], options);
    graph.add_flow(authored->outputs[index], exported.input());
  }
  if (ready_ingress) {
    auto producer = graph.op<SourceOperator>("busy-producer");
    auto consumer = graph.op<SinkOperator>("unconsumed-input");
    graph.add_flow(producer->output,
                   consumer->input,
                   ConnectionOptions{.queue_policy = QueuePolicy::kBlocking, .queue_depth = 8U});
  }
  auto evidence = runtime_compile_evidence_view();
  if (ready_ingress) {
    evidence.process_local_delivery = ProcessLocalDeliveryControls::holomq_event_wake();
  }
  const ExecutionPlan compiled = compile_with_runtime_evidence(graph, {}, std::move(evidence));
  ASSERT_TRUE(compiled.ok()) << compiled.json();
  auto counters = std::make_shared<RuntimePhaseCounters>();
  ExecutionPlan plan = RuntimeTestPlanAccess::with_phase_counters(compiled, counters);
  if (ready_ingress) {
    auto control = std::make_shared<RuntimeFanoutTestControl>();
    control->disable_blocked_head_wake = true;
    plan = RuntimeTestPlanAccess::with_fanout_test_control(plan, std::move(control));
  }
  const auto state = ExecutionPlanAccess::retain(plan);
  Source source;
  OperatorSpec source_spec;
  source.setup(source_spec);
  std::array<PortId, Source::kCount> ports;
  std::vector<RuntimeChannelPortReplayRecord> replay;
  VertexId owner{};
  for (std::size_t index = 0U; index < ports.size(); ++index) {
    const auto found = std::ranges::find_if(state->ports, [&](const auto& port) {
      return port.owner_kind == PortOwnerKind::kOperator &&
             port.direction == PortDirection::kOutput &&
             port.local_name == "output" + std::to_string(index);
    });
    ASSERT_NE(found, state->ports.end());
    ports[index] = found->id;
    owner = found->owner;
    replay.push_back(RuntimeChannelPortReplayRecord{.port = found->id,
                                                    .owner = owner,
                                                    .direction = PortDirection::kOutput,
                                                    .declaration = &source.outputs[index],
                                                    .type_ops = runtime_port_type_ops<Tensor>()});
  }
  SourceOperator busy_source;
  SinkOperator busy_sink;
  OperatorSpec busy_source_spec;
  OperatorSpec busy_sink_spec;
  busy_source.setup(busy_source_spec);
  busy_sink.setup(busy_sink_spec);
  VertexId busy_owner{};
  std::uint32_t cache_capacity{};
  std::uint32_t queue_capacity{};
  if (ready_ingress) {
    ASSERT_EQ(state->process_local_channel_services.size(), 1U);
    ASSERT_EQ(state->process_local_channel_subscribers.size(), 1U);
    const auto& service = state->process_local_channel_services.front();
    const auto& subscriber = state->process_local_channel_subscribers.front();
    ASSERT_NE(service.delivery_kind, ProcessLocalChannelDeliveryKind::kDirectRetained);
    ASSERT_TRUE(service.event_wake);
    ASSERT_FALSE(service.emit_admitted);
    cache_capacity = std::max(subscriber.cache_capacity, subscriber.requested_queue_depth);
    queue_capacity = subscriber.requested_queue_depth;
    ASSERT_GT(cache_capacity, 0U);
    ASSERT_GT(queue_capacity, 1U);
    for (const auto direction : {PortDirection::kOutput, PortDirection::kInput}) {
      const auto id = direction == PortDirection::kOutput ? subscriber.source : subscriber.target;
      const auto found =
          std::ranges::find_if(state->ports, [&](const auto& port) { return port.id == id; });
      ASSERT_NE(found, state->ports.end());
      if (direction == PortDirection::kOutput) {
        busy_owner = found->owner;
      }
      replay.push_back(RuntimeChannelPortReplayRecord{
          .port = id,
          .owner = found->owner,
          .direction = direction,
          .declaration = direction == PortDirection::kOutput
                             ? static_cast<void*>(&busy_source.output)
                             : static_cast<void*>(&busy_sink.input),
          .type_ops = runtime_port_type_ops<std::int32_t>()});
    }
  }
  auto session = RuntimeChannelSession::create(*state, replay);
  ASSERT_TRUE(session) << runtime_error_message(session.error());
  auto client = ChannelRuntime::create();
  ASSERT_TRUE(client);
  std::vector<ChannelSubscriber<Tensor>> subscribers;
  for (const auto& name : names) {
    auto subscriber = client->create_subscriber<Tensor>(plan.endpoint_catalog(), name);
    ASSERT_TRUE(subscriber) << runtime_error_message(subscriber.error());
    subscribers.push_back(std::move(*subscriber));
  }
  ASSERT_TRUE((*session)->refresh_connections());
  const auto support_start = std::chrono::steady_clock::now();
  ASSERT_TRUE((*session)->arm());

  const auto phase = [&](const RuntimePhaseCounter counter) {
    return counters->snapshot()[RuntimePhaseCounters::index(counter)];
  };
  if (ready_ingress) {
    auto inventory = RuntimeChannelSessionTestAccess::pump_index_state(**session);
    ASSERT_TRUE(inventory);
    ASSERT_TRUE(inventory->background_thread_running);
    ASSERT_GT(inventory->wait_handle_count, 0U);
    // Key setup for ready ingress: fill the typed cache without retiring a consumer, then leave
    // another batch in transport so its blocked head stays ready throughout reclamation.
    for (std::uint32_t index = 0U; index < cache_capacity + queue_capacity; ++index) {
      ASSERT_TRUE((*session)->prepare_activation(busy_owner, index + 1U, {}));
      ASSERT_TRUE(busy_source.output.emit(static_cast<std::int32_t>(index)));
      ASSERT_TRUE((*session)->retire_activation(busy_owner, index + 1U, true));
      if (index + 1U <= cache_capacity) {
        const auto deadline = std::chrono::steady_clock::now() + 2s;
        while (phase(RuntimePhaseCounter::kChannelSamplesReceived) < index + 1U &&
               std::chrono::steady_clock::now() < deadline) {
          std::this_thread::sleep_for(1ms);
        }
        ASSERT_GE(phase(RuntimePhaseCounter::kChannelSamplesReceived), index + 1U);
      }
    }
    const auto deadline = std::chrono::steady_clock::now() + 2s;
    while (phase(RuntimePhaseCounter::kChannelReceiveBackpressured) == 0U &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(1ms);
    }
    ASSERT_GT(phase(RuntimePhaseCounter::kChannelReceiveBackpressured), 0U);
    ASSERT_TRUE(RuntimeChannelSessionTestAccess::blocked_transport_retry_pending(**session));
  }
  const auto ready_before = phase(RuntimePhaseCounter::kChannelPumpWaitsReady);
  const auto pressure_before = phase(RuntimePhaseCounter::kChannelReceiveBackpressured);

  // Establish independent imported BufferHandles through the real finite catalog output pools.
  ASSERT_TRUE((*session)->prepare_activation(owner, 1U, {}));
  for (std::size_t index = 0U; index < ports.size(); ++index) {
    auto storage = std::make_shared<std::array<std::uint8_t, 16U>>();
    storage->fill(static_cast<std::uint8_t>(index));
    void* const data = storage->data();
    auto tensor =
        make_tensor(Source::kShape,
                    Source::kDtype,
                    std::nullopt,
                    MemoryStorageType::kSystem,
                    data,
                    [storage = std::move(storage)](void*) mutable -> expected<void, Error> {
                      storage.reset();
                      return {};
                    });
    ASSERT_TRUE(tensor);
    ASSERT_TRUE(source.outputs[index].emit(std::move(*tensor)));
  }
  ASSERT_TRUE((*session)->retire_activation(owner, 1U, true));
  std::array<std::weak_ptr<DLManagedTensorContext>, Source::kCount> owners;
  ASSERT_TRUE((*session)->prepare_activation(owner, 2U, {}));
  for (std::size_t index = 0U; index < ports.size(); ++index) {
    auto received = receive_catalog_tensor(subscribers[index]);
    ASSERT_TRUE(received) << runtime_error_message(received.error());
    const auto& original = TensorAccess::context(received->data);
    auto context = std::make_shared<DLManagedTensorContext>();
    copy_dl_tensor_with_owned_metadata(*context, original->tensor);
    context->memory_reference = original->memory_reference;
    owners[index] = context;
    auto forwarded = TensorAccess::from_context(std::move(context), TensorAuthority::kReadOnly);
    EXPECT_EQ(forwarded.data(), received->data.data());
    ASSERT_NE(channel_internal::holomq_exportable_tensor_memory_reference(forwarded), nullptr);
    ASSERT_TRUE(source.outputs[index].emit(std::move(forwarded)));
  }
  ASSERT_TRUE((*session)->retire_activation(owner, 2U, true));
  for (const auto& weak : owners) {
    ASSERT_FALSE(weak.expired());
  }

  // Close while final data is still queued. Maintenance must continue after output admission
  // closes; the subsequent data returns cannot rely on EOS publication to process them.
  ASSERT_TRUE((*session)->close_owner_outputs(owner));
  const auto expect_native_presence = [&](bool connected) {
    for (auto& subscriber : subscribers) {
      auto presence =
          RuntimeChannelBindingAccess::tensor_native_publisher_presence_for_test(subscriber);
      ASSERT_TRUE(presence) << runtime_error_message(presence.error());
      EXPECT_EQ(presence->data, connected);
      // Admitted Runtime export catalogs have no clock-health reporting channel.
      EXPECT_FALSE(presence->health.has_value());
      if (presence->terminal) {
        EXPECT_EQ(*presence->terminal, connected);
      }
    }
  };
  expect_native_presence(true);
  for (const auto& weak : owners) {
    ASSERT_FALSE(weak.expired()) << "terminal close retired a still-queued data claim";
  }
  // Key setup: hold endpoint zero after EOS while all 17 final data envelopes are still queued.
  PublisherGateHold held;
  std::atomic<bool> holder_ok{};
  std::thread holder{[&] {
    holder_ok.store(static_cast<bool>(RuntimeChannelSessionTestAccess::with_output_publisher_gate(
                        **session, ports[0], 0U, &held, &PublisherGateHold::hold)),
                    std::memory_order_release);
  }};
  const ScopeExit release_holder{[&] {
    held.release();
    if (holder.joinable()) {
      holder.join();
    }
  }};
  ASSERT_TRUE(held.wait_for_entry());
  const auto busy_deadline = std::chrono::steady_clock::now() + 2s;
  while (counters->snapshot()[RuntimePhaseCounters::index(
             RuntimePhaseCounter::kPublisherMaintenanceBusy)] == 0U &&
         std::chrono::steady_clock::now() < busy_deadline) {
    std::this_thread::sleep_for(1ms);
  }
  ASSERT_GT(
      counters
          ->snapshot()[RuntimePhaseCounters::index(RuntimePhaseCounter::kPublisherMaintenanceBusy)],
      0U);
  ASSERT_FALSE(owners[0].expired()) << "held publisher lost its still-queued data claim";

  const auto reclamation_start = std::chrono::steady_clock::now();
  std::array<Tensor, Source::kCount> retained_after_eos;
  for (std::size_t index = 0U; index < subscribers.size(); ++index) {
    auto received = receive_catalog_tensor(subscribers[index]);
    ASSERT_TRUE(received) << runtime_error_message(received.error());
    EXPECT_EQ(received->data.data_as<std::uint8_t>()[0], index);
    EXPECT_EQ(received->metadata.sequence, 2U);
    retained_after_eos[index] = std::move(received->data);
    auto terminal = receive_catalog_tensor(subscribers[index]);
    ASSERT_FALSE(terminal);
    EXPECT_EQ(terminal.error().code, ErrorCode::kClosed);
    EXPECT_EQ(
        RuntimeChannelBindingAccess::accepted_tensor_end_of_stream_sequence(subscribers[index]),
        3U);
    auto repeated = subscribers[index].receive_sample();
    ASSERT_FALSE(repeated);
    EXPECT_EQ(repeated.error().code, ErrorCode::kClosed);
    // Typed presence is false after EOS; native presence below observes actual port retention.
    EXPECT_FALSE(subscribers[index].has_publishers());
  }
  const auto other_owners_retired = [&] {
    return std::all_of(
        owners.begin() + 1, owners.end(), [](const auto& weak) { return weak.expired(); });
  };
  const auto deadline = std::chrono::steady_clock::now() + 2s;
  while (!other_owners_retired() && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(1ms);
  }
  // Key assertion: a busy first gate cannot prevent the other returned claims from retiring.
  EXPECT_TRUE(other_owners_retired());
  EXPECT_FALSE(owners[0].expired());
  EXPECT_GT(
      counters
          ->snapshot()[RuntimePhaseCounters::index(RuntimePhaseCounter::kPublisherMaintenanceBusy)],
      0U);
  held.release();
  holder.join();
  ASSERT_TRUE(holder_ok.load(std::memory_order_acquire));
  const auto revisit_deadline = std::chrono::steady_clock::now() + 2s;
  while (!owners[0].expired() && std::chrono::steady_clock::now() < revisit_deadline) {
    std::this_thread::sleep_for(1ms);
  }
  // Key assertion: the fair cursor revisits the released gate without another application emit.
  EXPECT_TRUE(owners[0].expired());
  const auto reclamation_elapsed = std::chrono::steady_clock::now() - reclamation_start;
  if (ready_ingress) {
    EXPECT_TRUE(RuntimeChannelSessionTestAccess::blocked_transport_retry_pending(**session));
    EXPECT_EQ(phase(RuntimePhaseCounter::kChannelBlockedHeadsMasked), 0U);
    EXPECT_GT(phase(RuntimePhaseCounter::kChannelPumpWaitsReady), ready_before);
    EXPECT_GT(phase(RuntimePhaseCounter::kChannelReceiveBackpressured), pressure_before);
    EXPECT_EQ(phase(RuntimePhaseCounter::kChannelSamplesReceived), cache_capacity);
    ::testing::Test::RecordProperty(
        "ingress_ready_wakes",
        std::to_string(phase(RuntimePhaseCounter::kChannelPumpWaitsReady) - ready_before));
    ::testing::Test::RecordProperty(
        "ingress_backpressure_retries",
        std::to_string(phase(RuntimePhaseCounter::kChannelReceiveBackpressured) - pressure_before));
  }
  (*session)->cancel();
  ASSERT_TRUE((*session)->join());
  expect_native_presence(true);
  session->reset();
  // The joined session relinquishes its facades. The closed-publisher reclaimer retains each
  // native control while the downstream Tensor still holds that publisher's physical backing.
  expect_native_presence(true);
  for (std::size_t index = 0U; index < retained_after_eos.size(); ++index) {
    ASSERT_EQ(retained_after_eos[index].nbytes(), 16);
    EXPECT_EQ(retained_after_eos[index].data_as<std::uint8_t>()[0], index);
    retained_after_eos[index] = Tensor{};
  }
  const auto disconnected = [&] {
    for (auto& subscriber : subscribers) {
      auto presence =
          RuntimeChannelBindingAccess::tensor_native_publisher_presence_for_test(subscriber);
      if (!presence || presence->data || presence->health.value_or(false) ||
          presence->terminal.value_or(false)) {
        return false;
      }
    }
    return true;
  };
  const auto disconnect_deadline = std::chrono::steady_clock::now() + 2s;
  while (!disconnected() && std::chrono::steady_clock::now() < disconnect_deadline) {
    std::this_thread::sleep_for(1ms);
  }
  EXPECT_TRUE(disconnected());
  expect_native_presence(false);
  const auto support_elapsed = std::chrono::steady_clock::now() - support_start;
  const auto phases = counters->snapshot();
  const auto turns =
      phases[RuntimePhaseCounters::index(RuntimePhaseCounter::kPublisherMaintenanceTurns)];
  const auto attempts =
      phases[RuntimePhaseCounters::index(RuntimePhaseCounter::kPublisherMaintenanceAttempts)];
  EXPECT_LE(attempts, 8U * turns);
  EXPECT_GE(attempts, Source::kCount);
  ::testing::Test::RecordProperty("eligible_publishers", std::to_string(Source::kCount));
  ::testing::Test::RecordProperty("maintenance_turns", std::to_string(turns));
  ::testing::Test::RecordProperty("maintenance_attempts", std::to_string(attempts));
  ::testing::Test::RecordProperty(
      "maintenance_busy", std::to_string(phase(RuntimePhaseCounter::kPublisherMaintenanceBusy)));
  const auto usage = counters->thread_usage_snapshot();
  const auto& maintenance = usage[RuntimePhaseCounters::thread_usage_index(
      RuntimeThreadUsageRole::kPublisherMaintenance)];
  EXPECT_EQ(maintenance.samples, 1U);
  ::testing::Test::RecordProperty(
      "maintenance_cpu_ns", std::to_string(maintenance.user_cpu_ns + maintenance.system_cpu_ns));
  // These diagnostic windows include startup/join or observation polling respectively. They
  // neither isolate callback cost nor impose a retirement latency requirement.
  ::testing::Test::RecordProperty(
      "support_window_ns",
      std::to_string(
          std::chrono::duration_cast<std::chrono::nanoseconds>(support_elapsed).count()));
  ::testing::Test::RecordProperty(
      "reclamation_observation_ns",
      std::to_string(
          std::chrono::duration_cast<std::chrono::nanoseconds>(reclamation_elapsed).count()));
}

// REQ: RUNTIME-100
TEST(ChannelBindingParityTest, CatalogTensorIdleMaintenanceSkipsBusyPublisherAndRevisitsFairly) {
  check_idle_catalog_inventory(false);
}

// REQ: RUNTIME-100
TEST(ChannelBindingParityTest, CatalogTensorIdleMaintenanceProgressesWithContinuouslyReadyIngress) {
  check_idle_catalog_inventory(true);
}

// A graph-bound device Tensor uses its retained producer stream to stage one ordered D2H copy.
// Both catalog services publish the same host-pageable backing rather than copying per endpoint.
// REQ: CHAN-091
// REQ: SYSTEM-007
TEST(ChannelBindingParityTest, CatalogTensorDeviceFanoutStagesOnceAfterProducerStream) {
  test::skip_without_cuda_device();

  int device_ordinal = -1;
  ASSERT_EQ(cudaGetDevice(&device_ordinal), cudaSuccess);

  Graph graph{"catalog-tensor-device-export"};
  const ClockKey default_clock =
      graph.bind_shared_clock("runtime-clock", std::make_shared<ManualClock>(0));
  graph.set_default_clock(default_clock);
  auto source = graph.op<DeviceContractTensorSourceOperator>("source");
  static constexpr std::array axes{TensorAxisBounds{.max_extent = 16U, .max_abs_stride_bytes = 1U}};
  const auto make_options = [&](const std::string& endpoint_name) {
    TopicOptions options;
    options.endpoint_name = endpoint_name;
    options.bounds.subscriber = SubscriberEndpointBounds{
        .queue_depth = 2U,
        .max_borrowed_samples = 2U,
    };
    options.tensor = TensorBoundaryContract{
        .representation = {.memory_kind = MemoryKind::kHost,
                           .dtype = DLDataType{kDLUInt, 8U, 1U},
                           .rank = 1U,
                           .strides = TensorStridePolicy::kContiguousOnly},
        .bounds = TensorBounds{.max_rank = 1U, .max_byte_span = 16U, .axes = axes},
        .transfer =
            TensorTransferPolicy{.foreign_emit_policy = InterfaceTensorEmitPolicy::kCopyIfNeeded},
    };
    return options;
  };
  const std::string first_name = unique_service();
  const std::string second_name = unique_service();
  // Publish one device output to two independent subscribers over external catalog topics.
  auto first = graph.export_topic<Tensor>("holomq://" + first_name, make_options(first_name));
  auto second = graph.export_topic<Tensor>("holomq://" + second_name, make_options(second_name));
  graph.add_flow(source->output, first.input());
  graph.add_flow(source->output, second.input());

  // Device-visible outputs require deployment-owned device evidence; ordinary compile(graph)
  // correctly rejects an implicit device-zero assumption with IMPLICIT_DEVICE_ZERO_REJECTED.
  const auto snapshot = GraphCompilerAccess::canonical_snapshot(graph);
  const auto source_vertex =
      std::find_if(snapshot->vertices.begin(), snapshot->vertices.end(), [](const auto& vertex) {
        return vertex.kind == VertexKind::kOperator && vertex.name == "source";
      });
  const auto source_port =
      source_vertex == snapshot->vertices.end()
          ? snapshot->ports.end()
          : std::find_if(snapshot->ports.begin(), snapshot->ports.end(), [&](const auto& port) {
              return port.owner == source_vertex->id && port.direction == PortDirection::kOutput &&
                     port.name == "output";
            });
  ASSERT_NE(source_port, snapshot->ports.end());
  const std::array device_bindings{
      TensorDeviceBindingRecord{.port = PortId{source_port->id.value},
                                .device = DeviceId{device_ordinal}},
  };
  const ExecutionPlan plan =
      compile_with_runtime_evidence(graph,
                                    {},
                                    RuntimeCompileEvidenceView{
                                        .package_capabilities = runtime_package_capability_view(),
                                        .tensor_device_bindings = device_bindings,
                                    });
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto state = ExecutionPlanAccess::retain(plan);
  ASSERT_NE(state, nullptr);
  const auto* planned_output = planned_operator_port(*state, PortDirection::kOutput);
  ASSERT_NE(planned_output, nullptr);
  DeviceContractTensorSourceOperator runtime_source;
  OperatorSpec runtime_source_spec;
  runtime_source.setup(runtime_source_spec);
  const std::array replay_ports{RuntimeChannelPortReplayRecord{
      .port = planned_output->id,
      .owner = planned_output->owner,
      .direction = PortDirection::kOutput,
      .declaration = static_cast<void*>(&runtime_source.output),
      .type_ops = runtime_port_type_ops<Tensor>(),
  }};
  auto session = RuntimeChannelSession::create(*state, replay_ports);
  ASSERT_TRUE(session) << runtime_error_message(session.error());
  auto client_runtime = ChannelRuntime::create();
  ASSERT_TRUE(client_runtime) << runtime_error_message(client_runtime.error());
  auto first_subscriber =
      client_runtime->create_subscriber<Tensor>(plan.endpoint_catalog(), first_name);
  auto second_subscriber =
      client_runtime->create_subscriber<Tensor>(plan.endpoint_catalog(), second_name);
  ASSERT_TRUE(first_subscriber) << runtime_error_message(first_subscriber.error());
  ASSERT_TRUE(second_subscriber) << runtime_error_message(second_subscriber.error());
  ASSERT_TRUE((*session)->refresh_connections());
  ASSERT_TRUE((*session)->arm());

  // Produce bytes asynchronously in a foreign device allocation and retain that ordering stream.
  constexpr std::size_t kByteCount = 8U;
  auto pool =
      std::make_shared<BlockMemoryPool>(MemoryStorageType::kDevice, kByteCount, 1U, device_ordinal);
  ASSERT_TRUE(pool->initialize_pool());
  test::UniqueCudaStream producer_stream;
  ASSERT_EQ(test::create_non_blocking_cuda_stream(producer_stream), cudaSuccess);
  const std::array<std::int64_t, 1U> shape{static_cast<std::int64_t>(kByteCount)};
  auto device_tensor = make_tensor(shape,
                                   DLDataType{.code = kDLUInt, .bits = 8U, .lanes = 1U},
                                   std::nullopt,
                                   MemoryStorageType::kDevice,
                                   pool,
                                   ::cuda::stream_ref{producer_stream.get()});
  ASSERT_TRUE(device_tensor) << runtime_error_message(device_tensor.error());
  auto device_data = device_tensor->mutable_data();
  ASSERT_TRUE(device_data) << runtime_error_message(device_data.error());
  const std::array<std::byte, kByteCount> expected{std::byte{0x81},
                                                   std::byte{0x72},
                                                   std::byte{0x63},
                                                   std::byte{0x54},
                                                   std::byte{0x45},
                                                   std::byte{0x36},
                                                   std::byte{0x27},
                                                   std::byte{0x18}};
  ASSERT_EQ(cudaMemcpyAsync(*device_data,
                            expected.data(),
                            expected.size(),
                            cudaMemcpyHostToDevice,
                            producer_stream.get()),
            cudaSuccess);
  ASSERT_TRUE(device_tensor->set_readiness_stream(producer_stream.get()));

  // Runtime must stage one ordered D2H copy before publishing either external descriptor.
  ASSERT_TRUE((*session)->prepare_activation(planned_output->owner, 1U, {}));
  ASSERT_TRUE(runtime_source.output.emit(Sample<Tensor>{*device_tensor, {}}));
  ASSERT_TRUE((*session)->retire_activation(planned_output->owner, 1U, true));
  auto first_received = receive_catalog_tensor(*first_subscriber);
  auto second_received = receive_catalog_tensor(*second_subscriber);
  ASSERT_TRUE(first_received) << runtime_error_message(first_received.error());
  ASSERT_TRUE(second_received) << runtime_error_message(second_received.error());
  ASSERT_EQ(first_received->data.nbytes(), static_cast<std::int64_t>(expected.size()));
  ASSERT_EQ(second_received->data.nbytes(), static_cast<std::int64_t>(expected.size()));
  EXPECT_EQ(std::memcmp(first_received->data.data(), expected.data(), expected.size()), 0);
  EXPECT_EQ(std::memcmp(second_received->data.data(), expected.data(), expected.size()), 0);
  // Pointer identity proves both subscribers retained the one shared staged host backing.
  EXPECT_EQ(first_received->data.data(), second_received->data.data());
}

// A device catalog contract materializes its HoloMQ pools on the compiler-resolved device. One
// producer-stream-ordered D2D copy supplies both services, and both imports retain the same
// backing.
//
// REQ: CHAN-092
// REQ: SYSTEM-007
TEST(ChannelBindingParityTest, CatalogTensorDeviceFanoutStagesOnceIntoHoloMQDevicePool) {
  test::skip_without_cuda_device();

  int device_ordinal = -1;
  ASSERT_EQ(cudaGetDevice(&device_ordinal), cudaSuccess);
  test::UniqueCudaStream producer_stream;
  ASSERT_EQ(test::create_non_blocking_cuda_stream(producer_stream), cudaSuccess);

  Graph graph{"catalog-tensor-device-pool-export"};
  const ClockKey default_clock =
      graph.bind_shared_clock("runtime-clock", std::make_shared<ManualClock>(0));
  graph.set_default_clock(default_clock);
  auto source = graph.op<DeviceContractTensorSourceOperator>("source");
  static constexpr std::array axes{TensorAxisBounds{.max_extent = 16U, .max_abs_stride_bytes = 1U}};
  const auto make_options = [&](const std::string& endpoint_name) {
    TopicOptions options;
    options.endpoint_name = endpoint_name;
    options.bounds.subscriber = SubscriberEndpointBounds{
        .queue_depth = 2U,
        .max_borrowed_samples = 2U,
    };
    options.tensor = TensorBoundaryContract{
        .representation = {.memory_kind = MemoryKind::kCudaDevice,
                           .dtype = DLDataType{kDLUInt, 8U, 1U},
                           .rank = 1U,
                           .strides = TensorStridePolicy::kContiguousOnly},
        .bounds = TensorBounds{.max_rank = 1U, .max_byte_span = 16U, .axes = axes},
        .transfer =
            TensorTransferPolicy{.foreign_emit_policy = InterfaceTensorEmitPolicy::kCopyIfNeeded},
    };
    return options;
  };
  const std::string first_name = unique_service();
  const std::string second_name = unique_service();
  auto first = graph.export_topic<Tensor>("holomq://" + first_name, make_options(first_name));
  auto second = graph.export_topic<Tensor>("holomq://" + second_name, make_options(second_name));
  graph.add_flow(source->output, first.input());
  graph.add_flow(source->output, second.input());

  const auto snapshot = GraphCompilerAccess::canonical_snapshot(graph);
  const auto source_vertex =
      std::find_if(snapshot->vertices.begin(), snapshot->vertices.end(), [](const auto& vertex) {
        return vertex.kind == VertexKind::kOperator && vertex.name == "source";
      });
  const auto source_port =
      source_vertex == snapshot->vertices.end()
          ? snapshot->ports.end()
          : std::find_if(snapshot->ports.begin(), snapshot->ports.end(), [&](const auto& port) {
              return port.owner == source_vertex->id && port.direction == PortDirection::kOutput &&
                     port.name == "output";
            });
  ASSERT_NE(source_port, snapshot->ports.end());
  std::vector<TensorDeviceBindingRecord> device_bindings;
  device_bindings.reserve(snapshot->ports.size());
  for (const auto& port : snapshot->ports) {
    ASSERT_EQ(port.payload_identity.kind, PayloadIdentityKind::kTensor);
    device_bindings.push_back(TensorDeviceBindingRecord{.port = PortId{port.id.value},
                                                        .device = DeviceId{device_ordinal}});
  }
  const ExecutionPlan plan =
      compile_with_runtime_evidence(graph,
                                    {},
                                    RuntimeCompileEvidenceView{
                                        .package_capabilities = runtime_package_capability_view(),
                                        .tensor_device_bindings = device_bindings,
                                    });
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto state = ExecutionPlanAccess::retain(plan);
  ASSERT_NE(state, nullptr);
  ASSERT_EQ(state->tensor_interface_pools.size(), 2U);
  EXPECT_TRUE(std::all_of(state->tensor_interface_pools.begin(),
                          state->tensor_interface_pools.end(),
                          [&](const auto& pool) {
                            return pool.memory_kind == MemoryKind::kCudaDevice &&
                                   pool.device == DeviceId{device_ordinal};
                          }));
  const auto* planned_output = planned_operator_port(*state, PortDirection::kOutput);
  ASSERT_NE(planned_output, nullptr);
  DeviceContractTensorSourceOperator runtime_source;
  OperatorSpec runtime_source_spec;
  runtime_source.setup(runtime_source_spec);
  const std::array replay_ports{RuntimeChannelPortReplayRecord{
      .port = planned_output->id,
      .owner = planned_output->owner,
      .direction = PortDirection::kOutput,
      .declaration = static_cast<void*>(&runtime_source.output),
      .type_ops = runtime_port_type_ops<Tensor>(),
  }};
  auto session = RuntimeChannelSession::create(*state, replay_ports);
  ASSERT_TRUE(session) << runtime_error_message(session.error());
  auto client_runtime = ChannelRuntime::create();
  ASSERT_TRUE(client_runtime) << runtime_error_message(client_runtime.error());
  auto first_subscriber =
      client_runtime->create_subscriber<Tensor>(plan.endpoint_catalog(), first_name);
  auto second_subscriber =
      client_runtime->create_subscriber<Tensor>(plan.endpoint_catalog(), second_name);
  ASSERT_TRUE(first_subscriber) << runtime_error_message(first_subscriber.error());
  ASSERT_TRUE(second_subscriber) << runtime_error_message(second_subscriber.error());
  ASSERT_TRUE((*session)->refresh_connections());
  ASSERT_TRUE((*session)->arm());

  constexpr std::size_t kByteCount = 8U;
  auto source_pool =
      std::make_shared<BlockMemoryPool>(MemoryStorageType::kDevice, kByteCount, 1U, device_ordinal);
  ASSERT_TRUE(source_pool->initialize_pool());
  const std::array<std::int64_t, 1U> shape{static_cast<std::int64_t>(kByteCount)};
  auto device_tensor = make_tensor(shape,
                                   DLDataType{.code = kDLUInt, .bits = 8U, .lanes = 1U},
                                   std::nullopt,
                                   MemoryStorageType::kDevice,
                                   source_pool,
                                   ::cuda::stream_ref{producer_stream.get()});
  ASSERT_TRUE(device_tensor) << runtime_error_message(device_tensor.error());
  auto device_data = device_tensor->mutable_data();
  ASSERT_TRUE(device_data) << runtime_error_message(device_data.error());
  const std::array<std::byte, kByteCount> expected{std::byte{0x91},
                                                   std::byte{0x82},
                                                   std::byte{0x73},
                                                   std::byte{0x64},
                                                   std::byte{0x55},
                                                   std::byte{0x46},
                                                   std::byte{0x37},
                                                   std::byte{0x28}};
  ASSERT_EQ(cudaMemcpyAsync(*device_data,
                            expected.data(),
                            expected.size(),
                            cudaMemcpyHostToDevice,
                            producer_stream.get()),
            cudaSuccess);
  ASSERT_TRUE(device_tensor->set_readiness_stream(producer_stream.get()));

  ASSERT_TRUE((*session)->prepare_activation(planned_output->owner, 1U, {}));
  ASSERT_TRUE(runtime_source.output.emit(Sample<Tensor>{*device_tensor, {}}));
  ASSERT_TRUE((*session)->retire_activation(planned_output->owner, 1U, true));

  test::UniqueCudaStream consumer_stream;
  ASSERT_EQ(test::create_non_blocking_cuda_stream(consumer_stream), cudaSuccess);
  std::array<std::byte, kByteCount> first_actual{};
  std::array<std::byte, kByteCount> second_actual{};
  {
    // This inner scope destroys both imported Tensors on scope exit, before consumer_stream is
    // destroyed, so their deferred releases retain a valid CUDA stream through teardown.
    auto first_received = receive_catalog_tensor(*first_subscriber);
    auto second_received = receive_catalog_tensor(*second_subscriber);
    ASSERT_TRUE(first_received) << runtime_error_message(first_received.error());
    ASSERT_TRUE(second_received) << runtime_error_message(second_received.error());
    EXPECT_EQ(first_received->data.device().device_type, kDLCUDA);
    EXPECT_EQ(second_received->data.device().device_type, kDLCUDA);
    EXPECT_EQ(first_received->data.data(), second_received->data.data());
    ASSERT_TRUE(first_received->data.synchronize_for_consumer_stream(consumer_stream.get()));
    ASSERT_TRUE(second_received->data.synchronize_for_consumer_stream(consumer_stream.get()));
    ASSERT_EQ(cudaMemcpyAsync(first_actual.data(),
                              first_received->data.data(),
                              first_actual.size(),
                              cudaMemcpyDeviceToHost,
                              consumer_stream.get()),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(second_actual.data(),
                              second_received->data.data(),
                              second_actual.size(),
                              cudaMemcpyDeviceToHost,
                              consumer_stream.get()),
              cudaSuccess);
    ASSERT_TRUE(first_received->data.set_deallocation_stream(consumer_stream.get()));
    ASSERT_TRUE(second_received->data.set_deallocation_stream(consumer_stream.get()));
    ASSERT_EQ(cudaStreamSynchronize(consumer_stream.get()), cudaSuccess);
    // NB: this sync runs BEFORE the received Tensors are destroyed at scope exit below, so it does
    // NOT drain their deferred HoloMQ ref release. set_deallocation_stream arms a cuLaunchHostFunc
    // release_ref that the ConstBuffer destructor enqueues on consumer_stream only at `}`, after
    // this sync. The test is safe solely because it never publishes again after the import. If a
    // re-publication on a finite device pool is ever added here, await slot recovery first (see
    // wait_for_recycled_tensor_loan in channel_tensor_loan.cpp) rather than relying on this sync.
  }
  EXPECT_EQ(first_actual, expected);
  EXPECT_EQ(second_actual, expected);
}

// Public output placement supplies the private device for a pinned catalog staging pool. The
// producer copy remains stream ordered, while the received public Tensor keeps DLPack's fixed
// kDLCUDAHost/device-zero identity.
// REQ: CHAN-095
// REQ: EXTERNAL-007
void verify_catalog_tensor_pinned_export(const bool observe_maintenance) {
  test::skip_without_cuda_device();

  int device_ordinal = -1;
  ASSERT_EQ(cudaGetDevice(&device_ordinal), cudaSuccess);
  const std::string endpoint_name = unique_service();
  Graph graph{"catalog-tensor-pinned-export"};
  const ClockKey default_clock =
      graph.bind_shared_clock("runtime-clock", std::make_shared<ManualClock>(0));
  graph.set_default_clock(default_clock);
  auto source = graph.op<DeviceContractTensorSourceOperator>("source");
  static constexpr std::array axes{TensorAxisBounds{.max_extent = 16U, .max_abs_stride_bytes = 1U}};
  TopicOptions topic_options;
  topic_options.endpoint_name = endpoint_name;
  topic_options.bounds.subscriber = SubscriberEndpointBounds{
      .queue_depth = 1U,
      .max_borrowed_samples = 1U,
  };
  topic_options.tensor = TensorBoundaryContract{
      .representation = {.memory_kind = MemoryKind::kPinnedHost,
                         .dtype = DLDataType{kDLUInt, 8U, 1U},
                         .rank = 1U,
                         .strides = TensorStridePolicy::kContiguousOnly},
      .bounds = TensorBounds{.max_rank = 1U, .max_byte_span = 16U, .axes = axes},
      .transfer =
          TensorTransferPolicy{.foreign_emit_policy = InterfaceTensorEmitPolicy::kCopyIfNeeded},
  };
  auto exported = graph.export_topic<Tensor>("holomq://" + endpoint_name, topic_options);
  graph.add_flow(source->output, exported.input());

  CompileOptions compile_options;
  compile_options.deployment.bind_tensor_output_device(TensorOutputDevicePlacement{
      .operator_path = "source",
      .output_port = "output",
      .device = DeviceId{device_ordinal},
  });
  const ExecutionPlan plan = compile(graph, std::move(compile_options));
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto state = ExecutionPlanAccess::retain(plan);
  ASSERT_NE(state, nullptr);
  ASSERT_EQ(state->tensor_interface_pools.size(), 1U);
  EXPECT_EQ(state->tensor_interface_pools.front().memory_kind, MemoryKind::kPinnedHost);
  EXPECT_EQ(state->tensor_interface_pools.front().device, DeviceId{device_ordinal});

  // Service-stream owner evidence is optional when no Green Context is active. Keep this ordinary
  // pinned export independent of that unused evidence while retaining the planned pool device.
  auto runtime_state = std::make_shared<ExecutionPlanState>(*state);
  auto counters = observe_maintenance ? std::make_shared<RuntimePhaseCounters>() : nullptr;
  runtime_state->executable_factories.phase_counters = counters;
  ASSERT_TRUE(runtime_state->cuda_green_context_pools.empty());
  for (auto& transfer : runtime_state->tensor_transfer_plans) {
    transfer.service_owner_id.clear();
  }

  const auto* planned_output = planned_operator_port(*runtime_state, PortDirection::kOutput);
  ASSERT_NE(planned_output, nullptr);
  DeviceContractTensorSourceOperator runtime_source;
  OperatorSpec runtime_source_spec;
  runtime_source.setup(runtime_source_spec);
  const std::array replay_ports{RuntimeChannelPortReplayRecord{
      .port = planned_output->id,
      .owner = planned_output->owner,
      .direction = PortDirection::kOutput,
      .declaration = static_cast<void*>(&runtime_source.output),
      .type_ops = runtime_port_type_ops<Tensor>(),
  }};
  // Caller-owned streams must enclose the Channel session: returned staged buffers may enqueue
  // their final stream-ordered release during autonomous maintenance or endpoint destruction.
  std::shared_ptr<BlockMemoryPool> source_pool;
  test::UniqueCudaStream producer_stream;
  auto session = RuntimeChannelSession::create(*runtime_state, replay_ports);
  ASSERT_TRUE(session) << runtime_error_message(session.error());
  auto client_runtime = ChannelRuntime::create();
  ASSERT_TRUE(client_runtime) << runtime_error_message(client_runtime.error());
  auto subscriber =
      client_runtime->create_subscriber<Tensor>(plan.endpoint_catalog(), endpoint_name);
  ASSERT_TRUE(subscriber) << runtime_error_message(subscriber.error());
  ASSERT_TRUE((*session)->refresh_connections());
  ASSERT_TRUE((*session)->arm());

  constexpr std::size_t kByteCount = 8U;
  source_pool =
      std::make_shared<BlockMemoryPool>(MemoryStorageType::kDevice, kByteCount, 1U, device_ordinal);
  ASSERT_TRUE(source_pool->initialize_pool());
  ASSERT_EQ(test::create_non_blocking_cuda_stream(producer_stream), cudaSuccess);
  const std::array<std::int64_t, 1U> shape{static_cast<std::int64_t>(kByteCount)};
  auto device_tensor = make_tensor(shape,
                                   DLDataType{.code = kDLUInt, .bits = 8U, .lanes = 1U},
                                   std::nullopt,
                                   MemoryStorageType::kDevice,
                                   source_pool,
                                   ::cuda::stream_ref{producer_stream.get()});
  ASSERT_TRUE(device_tensor) << runtime_error_message(device_tensor.error());
  auto device_data = device_tensor->mutable_data();
  ASSERT_TRUE(device_data) << runtime_error_message(device_data.error());
  const std::array<std::byte, kByteCount> expected{std::byte{0xA1},
                                                   std::byte{0xB2},
                                                   std::byte{0xC3},
                                                   std::byte{0xD4},
                                                   std::byte{0xE5},
                                                   std::byte{0xF6},
                                                   std::byte{0x17},
                                                   std::byte{0x28}};
  ASSERT_EQ(cudaMemcpyAsync(*device_data,
                            expected.data(),
                            expected.size(),
                            cudaMemcpyHostToDevice,
                            producer_stream.get()),
            cudaSuccess);
  ASSERT_TRUE(device_tensor->set_readiness_stream(producer_stream.get()));

  ASSERT_TRUE((*session)->prepare_activation(planned_output->owner, 1U, {}));
  ASSERT_TRUE(runtime_source.output.emit(Sample<Tensor>{*device_tensor, {}}));
  ASSERT_TRUE((*session)->retire_activation(planned_output->owner, 1U, true));
  const auto attempts = [&] {
    return counters->snapshot()[RuntimePhaseCounters::index(
        RuntimePhaseCounter::kPublisherMaintenanceAttempts)];
  };
  const auto await_two_attempts = [&] {
    const auto target = attempts() + 2U;
    const auto deadline = std::chrono::steady_clock::now() + 2s;
    while (attempts() < target && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(1ms);
    }
    return attempts() >= target;
  };
  {
    auto received = subscriber->receive_sample();
    ASSERT_TRUE(received) << runtime_error_message(received.error());
    EXPECT_EQ(received->data.device().device_type, kDLCUDAHost);
    EXPECT_EQ(received->data.device().device_id, 0);
    EXPECT_TRUE(received->data.is_read_only());
    if (observe_maintenance) {
      // receive_sample returned the transport envelope, while this independent imported Tensor
      // still owns the pinned backing. Observe successive later maintenance attempts before
      // reading it; attempt counters do not count how many transport claims were reclaimed.
      ASSERT_TRUE(await_two_attempts());
      ASSERT_TRUE((*session)->status());
    }
    ASSERT_TRUE(received->data.synchronize_for_host());
    EXPECT_EQ(std::memcmp(received->data.data(), expected.data(), expected.size()), 0);
  }
  if (observe_maintenance) {
    ASSERT_TRUE(await_two_attempts());
    ASSERT_TRUE((*session)->status());
    ::testing::Test::RecordProperty("maintenance_attempts", std::to_string(attempts()));
  }
}

// Preserve the original immediate-teardown interleaving independently of the maintenance case.
// REQ: CHAN-095
// REQ: EXTERNAL-007
TEST(ChannelBindingParityTest, CatalogTensorPinnedExportUsesPlacedOutputDevice) {
  verify_catalog_tensor_pinned_export(false);
}

// REQ: RUNTIME-100
TEST(ChannelBindingParityTest, CatalogTensorPinnedExportKeepsBackingAcrossMaintenance) {
  verify_catalog_tensor_pinned_export(true);
}

// The require-exportable policy rejects foreign storage before any catalog endpoint submits or
// consumes the foreign Tensor's host synchronization contract.
// REQ: SYSTEM-006
// REQ: SYSTEM-007
// REQ: SYSTEM-009
template <typename SourceOperator>
void verify_catalog_tensor_prevalidation(InterfaceTensorEmitPolicy policy,
                                         bool inject_later_contract) {
  Graph graph{"catalog-tensor-require-exportable"};
  const ClockKey default_clock =
      graph.bind_shared_clock("runtime-clock", std::make_shared<ManualClock>(0));
  graph.set_default_clock(default_clock);
  auto source = graph.op<SourceOperator>("source");
  static constexpr std::array axes{TensorAxisBounds{.max_extent = 16U, .max_abs_stride_bytes = 1U}};
  const auto make_options = [&](const std::string& endpoint_name,
                                InterfaceTensorEmitPolicy policy) {
    TopicOptions options;
    options.endpoint_name = endpoint_name;
    options.bounds.subscriber = SubscriberEndpointBounds{
        .queue_depth = 2U,
        .max_borrowed_samples = 2U,
    };
    options.tensor = TensorBoundaryContract{
        .representation = {.memory_kind = MemoryKind::kHost,
                           .dtype = DLDataType{kDLUInt, 8U, 1U},
                           .rank = 1U,
                           .strides = TensorStridePolicy::kContiguousOnly},
        .bounds = TensorBounds{.max_rank = 1U, .max_byte_span = 16U, .axes = axes},
        .transfer = TensorTransferPolicy{.foreign_emit_policy = policy},
    };
    return options;
  };
  const std::string first_name = unique_service();
  const std::string second_name = unique_service();
  auto first =
      graph.export_topic<Tensor>("holomq://" + first_name, make_options(first_name, policy));
  auto second =
      graph.export_topic<Tensor>("holomq://" + second_name, make_options(second_name, policy));
  graph.add_flow(source->output, first.input());
  graph.add_flow(source->output, second.input());

  const ExecutionPlan plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto state = ExecutionPlanAccess::retain(plan);
  ASSERT_NE(state, nullptr);
  const auto* planned_output = planned_operator_port(*state, PortDirection::kOutput);
  ASSERT_NE(planned_output, nullptr);
  SourceOperator runtime_source;
  OperatorSpec runtime_source_spec;
  runtime_source.setup(runtime_source_spec);
  const std::array replay_ports{RuntimeChannelPortReplayRecord{
      .port = planned_output->id,
      .owner = planned_output->owner,
      .direction = PortDirection::kOutput,
      .declaration = static_cast<void*>(&runtime_source.output),
      .type_ops = runtime_port_type_ops<Tensor>(),
  }};
  auto session = RuntimeChannelSession::create(*state, replay_ports);
  ASSERT_TRUE(session) << runtime_error_message(session.error());
  auto client_runtime = ChannelRuntime::create();
  ASSERT_TRUE(client_runtime) << runtime_error_message(client_runtime.error());
  auto first_subscriber =
      client_runtime->create_subscriber<Tensor>(plan.endpoint_catalog(), first_name);
  auto second_subscriber =
      client_runtime->create_subscriber<Tensor>(plan.endpoint_catalog(), second_name);
  ASSERT_TRUE(first_subscriber) << runtime_error_message(first_subscriber.error());
  ASSERT_TRUE(second_subscriber) << runtime_error_message(second_subscriber.error());
  std::optional<ChannelSubscriber<Tensor>> injected_subscriber;
  ChannelEndpointCatalog injected_catalog;
  if (inject_later_contract) {
    // Graph rejects dissimilar foreign-storage policies. Inject a real stricter native
    // publisher only into the cold second leg to exercise the private two-phase invariant.
    Graph stricter{"injected-stricter-catalog"};
    stricter.set_default_clock(
        stricter.bind_shared_clock("runtime-clock", std::make_shared<ManualClock>(0)));
    auto stricter_source = stricter.op<RequireExportableTensorSourceOperator>("source");
    const std::string injected_name = unique_service();
    auto exported = stricter.export_topic<Tensor>(
        "holomq://" + injected_name,
        make_options(injected_name, InterfaceTensorEmitPolicy::kRequireExportable));
    stricter.add_flow(stricter_source->output, exported.input());
    const ExecutionPlan stricter_plan = compile(stricter);
    ASSERT_TRUE(stricter_plan.ok()) << stricter_plan.json();
    injected_catalog = stricter_plan.endpoint_catalog();
    auto endpoint = injected_catalog.endpoint(injected_name);
    ASSERT_TRUE(endpoint);
    auto publisher = RuntimeChannelBindingAccess::create_catalog_tensor_publisher(
        *client_runtime, *endpoint, 2U, std::nullopt);
    ASSERT_TRUE(publisher) << runtime_error_message(publisher.error());
    ASSERT_TRUE(RuntimeChannelSessionTestAccess::replace_later_catalog_tensor_publisher(
        **session, planned_output->id, std::move(*publisher)));
    auto subscriber = client_runtime->create_subscriber<Tensor>(injected_catalog, injected_name);
    ASSERT_TRUE(subscriber) << runtime_error_message(subscriber.error());
    injected_subscriber.emplace(std::move(*subscriber));
  }
  ASSERT_TRUE((*session)->refresh_connections());
  ASSERT_TRUE((*session)->arm());

  // Every endpoint validates before staging or sending, including an injected later rejection.
  auto foreign = make_host_copy_tracking_tensor(2U);
  ASSERT_TRUE((*session)->prepare_activation(planned_output->owner, 1U, {}));
  auto rejected = runtime_source.output.emit(Sample<Tensor>{foreign.tensor, {}});
  ASSERT_FALSE(rejected);
  EXPECT_EQ(rejected.error().code, ErrorCode::kInvalidArgument);
  EXPECT_EQ(foreign.state->host_synchronizations.load(std::memory_order_relaxed), 0U);
  auto first_empty = first_subscriber->receive_sample();
  auto second_empty = second_subscriber->receive_sample();
  ASSERT_FALSE(first_empty);
  ASSERT_FALSE(second_empty);
  EXPECT_EQ(first_empty.error().code, ErrorCode::kNotReady);
  EXPECT_EQ(second_empty.error().code, ErrorCode::kNotReady);
  if (injected_subscriber) {
    auto empty = injected_subscriber->receive_sample();
    ASSERT_FALSE(empty);
    EXPECT_EQ(empty.error().code, ErrorCode::kNotReady);
  }
  EXPECT_EQ(foreign.state->host_synchronizations.load(std::memory_order_relaxed), 0U);
  ASSERT_TRUE((*session)->retire_activation(planned_output->owner, 1U, true));
  (*session)->cancel();
  ASSERT_TRUE((*session)->join());
  auto next = RuntimeChannelSessionTestAccess::output_next_sequence(**session, planned_output->id);
  ASSERT_TRUE(next);
  EXPECT_EQ(*next, 1U);
}

// The ordinary admitted topology rejects foreign storage on every recipient.
// REQ: SYSTEM-006
// REQ: SYSTEM-007
// REQ: SYSTEM-009
TEST(ChannelBindingParityTest, CatalogTensorRequireExportableRejectsBeforeFanoutSubmission) {
  verify_catalog_tensor_prevalidation<RequireExportableTensorSourceOperator>(
      InterfaceTensorEmitPolicy::kRequireExportable, false);
}

// This is injected private state: public Graph validation rejects dissimilar policies.
// REQ: SYSTEM-006
// REQ: SYSTEM-007
// REQ: SYSTEM-009
// REQ: RUNTIME-100
TEST(ChannelBindingParityTest, InjectedLaterCatalogContractRejectsBeforeStagingOrSubmission) {
  verify_catalog_tensor_prevalidation<ContractTensorSourceOperator>(
      InterfaceTensorEmitPolicy::kCopyIfNeeded, true);
}

}  // namespace
}  // namespace holoscan::detail
