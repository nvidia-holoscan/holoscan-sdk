/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <holomq/context_builder.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/schema/descriptor_flatbuffer_payload.hpp>
#include <holoscan/time/manual_clock.hpp>
#include <holoscan/time/realtime_clock.hpp>

#include "../common/cuda_test_utils.hpp"
#include "image_generated.h"

#include "channel/channel_common.hpp"
#include "channel/channel_payload_frame.hpp"
#include "channel/channel_tensor_test_access.hpp"
#include "channel/endpoint_catalog_state.hpp"
#include "compiler/compile_internal.hpp"
#include "compiler/process_placement_internal.hpp"
#include "core/graph_compiler_access.hpp"
#include "runtime/channel_runtime_binding_access.hpp"
#include "runtime/endpoint_clock_health_runtime.hpp"
#include "runtime/graph_exec.hpp"
#include "runtime/runtime_channel_binding_test_access.hpp"
#include "runtime/runtime_phase_counters.hpp"
#include "runtime/runtime_support_thread_control.hpp"
#include "runtime/runtime_test_access.hpp"
#include "runtime/runtime_work_inventory.hpp"
#include "runtime/runtime_worker.hpp"
#include "runtime_external_channel_test_support.hpp"
#include "runtime_test_graph.hpp"

#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>

#include <cerrno>
#include <system_error>

#include <holoscan/core/run_bindings.hpp>
#include <holoscan/core/source_selector.hpp>
#include <holoscan/essential/fd_run_bindings.hpp>

#include "essential/fd_readiness_internal.hpp"
#include "native_wait_probe.hpp"
#endif

namespace holoscan {
namespace {

using namespace std::chrono_literals;

using namespace test::external_channel;

// An arrival-driven import with no temporal deadlines can park until transport activity.
class EventWakeImportSink final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override { spec.input(input, "input").queue_depth(4U); }

  [[nodiscard]] Contract contract() const override {
    Contract result;
    result.trigger(OnEach{input});
    return result;
  }

  [[nodiscard]] expected<void, Error> compute(ExecutionContext&) override {
    auto sample = input.receive();
    if (!sample) {
      return make_unexpected(std::move(sample).error());
    }
    ExternalImportProbe::record(*sample);
    delivered.fetch_add(1U, std::memory_order_release);
    gate_ready.notify_all();
    std::unique_lock lock{gate_mutex};
    if (!gate_ready.wait_for(lock, 5s, [&] { return !hold_first || sample->data != held_value; })) {
      return make_unexpected(Error{ErrorCode::kTimeout});
    }
    return {};
  }

  static void set_hold(const bool hold) {
    const std::lock_guard lock{gate_mutex};
    hold_first = hold;
    held_value = 1U;
    gate_ready.notify_all();
  }

  static void hold_at(const std::uint32_t value) {
    const std::lock_guard lock{gate_mutex};
    hold_first = true;
    held_value = value;
    gate_ready.notify_all();
  }

  Input<std::uint32_t> input;
  static inline std::atomic<std::uint32_t> delivered{};
  static inline std::uint32_t held_value{1U};
  static inline std::mutex gate_mutex;
  static inline std::condition_variable gate_ready;
  static inline bool hold_first{};
};

// Records whether compute was ever called on a graph where an external topic exists only
// in the catalog with no wired edge to any operator.
// Representative test: DisconnectedImportRemainsCatalogOnlyAtRuntime.
struct CatalogOnlyRuntimeProbe {
  static void reset() noexcept { compute_count.store(0U, std::memory_order_relaxed); }

  [[nodiscard]] static bool wait_for_compute(std::chrono::milliseconds timeout = 5s) {
    std::unique_lock lock{mutex};
    return ready.wait_for(
        lock, timeout, [] { return compute_count.load(std::memory_order_acquire) != 0U; });
  }

  static inline std::mutex mutex;
  static inline std::condition_variable ready;
  static inline std::atomic<std::uint32_t> compute_count{};
};

// Clock-triggered operator with no inputs or outputs. Proves that a catalog-registered
// external topic does not block execution when it has no wired edges.
// Used by: DisconnectedImportRemainsCatalogOnlyAtRuntime,
//          DisconnectedExportRemainsCatalogOnlyAtRuntime.
class CatalogOnlyClockOperator final : public Operator<> {
 public:
  [[nodiscard]] Contract contract() const override {
    Contract result;
    result.trigger(OnClock{.period = 30s});
    return result;
  }

  [[nodiscard]] expected<void, Error> compute(ExecutionContext&) override {
    CatalogOnlyRuntimeProbe::compute_count.fetch_add(1U, std::memory_order_release);
    CatalogOnlyRuntimeProbe::ready.notify_all();
    return {};
  }
};

struct CatalogScalarReuseProbe {
  static void reset() noexcept {
    const std::lock_guard lock{mutex};
    count.store(0U, std::memory_order_release);
    values.fill(0U);
    sequences.fill(0U);
    states.fill(InputState::kAbsent);
  }

  static void record(const Sample<std::uint32_t>& sample, const InputState state) noexcept {
    const std::lock_guard lock{mutex};
    const std::size_t index = count.load(std::memory_order_relaxed);
    if (index < values.size()) {
      values[index] = sample.data;
      sequences[index] = sample.metadata.sequence;
      states[index] = state;
    }
    count.store(index + 1U, std::memory_order_release);
    ready.notify_all();
  }

  [[nodiscard]] static bool wait_for_count(const std::size_t expected) {
    std::unique_lock lock{mutex};
    return ready.wait_for(
        lock, 5s, [expected] { return count.load(std::memory_order_acquire) >= expected; });
  }

  static inline std::mutex mutex;
  static inline std::condition_variable ready;
  static inline std::atomic<std::size_t> count{};
  static inline std::array<std::uint32_t, 2U> values{};
  static inline std::array<std::uint64_t, 2U> sequences{};
  static inline std::array<InputState, 2U> states{};
};

class CatalogScalarReuseSink final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override { spec.input(input, "input").queue_depth(1U); }

  [[nodiscard]] Contract contract() const override {
    Contract result;
    result.trigger(OnAnyInput{})
        .input(input, LatestWithin{.max_age = 30s})
        .on_missing(input, ReuseLast{.max_age = 30s});
    return result;
  }

  [[nodiscard]] expected<void, Error> compute(ExecutionContext&) override {
    auto sample = input.receive();
    if (!sample) {
      return make_unexpected(std::move(sample).error());
    }
    CatalogScalarReuseProbe::record(*sample, input.selection().state);
    return {};
  }

  Input<std::uint32_t> input;
};

[[nodiscard]] detail::ProcessPlacementBinding external_endpoint_process_placement(
    std::string_view endpoint_uri) {
  const std::array selectors{detail::GraphObjectSelector{.external_topic = endpoint_uri}};
  detail::ProcessPlacementBinding placement;
  placement.bind_process_role("external-endpoint",
                              detail::ProcessPlacement{
                                  .isolation = detail::ProcessIsolation::kExternalProcess,
                                  .members = selectors,
                                  .launch_group = "external-endpoint",
                              });
  return placement;
}

// REQ: CHAN-073
// REQ: RUNTIME-015
TEST(RuntimeExternalChannelTest, DisconnectedImportRemainsCatalogOnlyAtRuntime) {
  CatalogOnlyRuntimeProbe::reset();
  //   holomq://endpoint  (catalog-only, no edge to any operator)
  //   independent        (OnClock period=30s, no inputs/outputs)
  Graph graph{"runtime-disconnected-external-import"};
  (void)graph.import_topic<std::uint32_t>("holomq://" + unique_endpoint_name());
  (void)graph.op<CatalogOnlyClockOperator>("independent");
  const ClockKey default_clock = graph.add_clock<RealtimeClock>("runtime-clock");
  graph.set_default_clock(default_clock);
  const ExecutionPlan plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  // Key setup: external topic registered in catalog but not connected to any operator.
  ASSERT_EQ(plan.graph().external_topics().size(), 1U);
  ASSERT_TRUE(plan.payload_edges().empty());

  RunSession session = run_async(plan);
  const bool computed = CatalogOnlyRuntimeProbe::wait_for_compute();
  session.request_stop();
  session.wait();

  // Key assertion: graph runs normally despite the catalog-only import topic.
  EXPECT_TRUE(computed);
  EXPECT_EQ(session.termination(), RunTermination::kStopped);
  EXPECT_TRUE(session.diagnostics().empty())
      << (session.diagnostics().empty() ? "" : session.diagnostics().front().token);
}

// REQ: CHAN-073
// REQ: RUNTIME-015
TEST(RuntimeExternalChannelTest, RejectsExternalTopicWithoutEndpointCatalogAuthority) {
  // Graph topology:
  //   import topic    independent clock-triggered operator  (no connecting edge)
  Graph graph{"runtime-external-topic-without-catalog"};
  (void)graph.import_topic<std::uint32_t>("holomq://" + unique_endpoint_name());
  (void)graph.op<CatalogOnlyClockOperator>("independent");
  const ClockKey default_clock = graph.add_clock<RealtimeClock>("runtime-clock");
  graph.set_default_clock(default_clock);
  const ExecutionPlan compiled = compile(graph);
  ASSERT_TRUE(compiled.ok()) << compiled.json();
  ASSERT_EQ(compiled.graph().external_topics().size(), 1U);

  // Key setup: retain the authored topic while removing its immutable catalog authority.
  const ExecutionPlan malformed = detail::RuntimeTestPlanAccess::remove_endpoint_catalog(compiled);
  ASSERT_TRUE(malformed.ok()) << malformed.json();
  const auto state = detail::ExecutionPlanAccess::retain(malformed);
  ASSERT_NE(state, nullptr);

  const auto reconstructed = detail::GraphExec::reconstruct(state, RunGenerationId{1U});

  // Key assertion: replay fails closed before consulting Runtime external bindings.
  ASSERT_FALSE(reconstructed);
  EXPECT_EQ(reconstructed.error().code, ErrorCode::kNotSupported);
  EXPECT_EQ(reconstructed.error().message, "RUNTIME_EXTERNAL_BINDING_UNAVAILABLE");
}

// REQ: CHAN-073
// REQ: RUNTIME-015
TEST(RuntimeExternalChannelTest, DisconnectedExportRemainsCatalogOnlyAtRuntime) {
  CatalogOnlyRuntimeProbe::reset();
  //   holomq://endpoint  (catalog-only, no edge from any operator)
  //   independent        (OnClock period=30s, no inputs/outputs)
  Graph graph{"runtime-disconnected-external-export"};
  (void)graph.export_topic<std::uint32_t>("holomq://" + unique_endpoint_name());
  (void)graph.op<CatalogOnlyClockOperator>("independent");
  const ClockKey default_clock = graph.add_clock<RealtimeClock>("runtime-clock");
  graph.set_default_clock(default_clock);
  const ExecutionPlan plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  // Key setup: external topic registered in catalog but not connected to any operator.
  ASSERT_EQ(plan.graph().external_topics().size(), 1U);
  ASSERT_TRUE(plan.payload_edges().empty());

  RunSession session = run_async(plan);
  const bool computed = CatalogOnlyRuntimeProbe::wait_for_compute();
  session.request_stop();
  session.wait();

  // Key assertion: graph runs normally despite the catalog-only export topic.
  EXPECT_TRUE(computed);
  EXPECT_EQ(session.termination(), RunTermination::kStopped);
  EXPECT_TRUE(session.diagnostics().empty())
      << (session.diagnostics().empty() ? "" : session.diagnostics().front().token);
}

// An endpoint-only include_all() plan retains one topology lane without inventing a callback
// owner. Runtime must accept that lane and complete the catalog-only application as a no-op.
// REQ: CHAN-073
// REQ: COMPILE-068
// REQ: GRAPH-032
// REQ: RUNTIME-015
// REQ: RUNTIME-041
TEST(RuntimeExternalChannelTest,
     IncludeAllStandaloneImportRetainsTopologyLaneWithoutCallbackOwner) {
  // Graph topology:
  //   standalone import topic  (included in the application partition)
  Graph graph{"runtime-include-all-standalone-import"};
  (void)graph.import_topic<std::uint32_t>("holomq://" + unique_endpoint_name());
  graph.partition("application").include_all();

  // Key setup: include the endpoint-only topology in one authored partition.
  const ExecutionPlan plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  ASSERT_EQ(plan.execution_partitions().size(), 1U);
  EXPECT_EQ(plan.execution_partitions().front().authored_name,
            std::optional<std::string>{"application"});
  ASSERT_EQ(plan.execution_partitions().front().members.size(), 1U);
  EXPECT_TRUE(plan.execution_partitions().front().operator_paths.empty());
  ASSERT_EQ(plan.execution_lanes().size(), 1U);
  EXPECT_EQ(plan.execution_lanes().front().partition, plan.execution_partitions().front().id);
  EXPECT_EQ(plan.scheduler_plan().execution_lane_count, 1U);
  EXPECT_EQ(plan.scheduler_plan().worker_count, 0U);
  EXPECT_EQ(plan.scheduler_plan().max_concurrent_activations, 0U);
  EXPECT_TRUE(plan.payload_edges().empty());
  EXPECT_TRUE(plan.schedule_edges().empty());
  const auto accepted = detail::ExecutionPlanAccess::retain(plan);
  ASSERT_NE(accepted, nullptr);
  EXPECT_TRUE(detail::has_structural_runtime_topology(*accepted));
  EXPECT_FALSE(detail::has_plan_callback_owners(*accepted));
  auto reconstructed = detail::GraphExec::reconstruct(accepted, RunGenerationId{17U});
  ASSERT_TRUE(reconstructed) << reconstructed.error().message;
  EXPECT_FALSE((*reconstructed)->has_process_local_callback_owners());

  RunSession session = run_async(plan);
  const bool completed = wait_for_session_terminal(session);
  if (!completed) {
    session.request_stop();
  }
  session.wait();

  // Key assertion: the structural lane has no callback owner and completes as a no-op.
  EXPECT_TRUE(completed);
  EXPECT_EQ(session.termination(), RunTermination::kCompleted);
  EXPECT_TRUE(session.diagnostics().empty())
      << (session.diagnostics().empty() ? "" : session.diagnostics().front().token);
}

// REQ: CHAN-073
// REQ: COMPILE-068
// REQ: GRAPH-032
// REQ: RUNTIME-015
// REQ: RUNTIME-041
TEST(RuntimeExternalChannelTest,
     IncludeAllStandaloneExportRetainsTopologyLaneWithoutCallbackOwner) {
  // Graph topology:
  //   standalone export topic  (included in the application partition)
  Graph graph{"runtime-include-all-standalone-export"};
  (void)graph.export_topic<std::uint32_t>("holomq://" + unique_endpoint_name());
  graph.partition("application").include_all();

  // Key setup: include the endpoint-only topology in one authored partition.
  const ExecutionPlan plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  ASSERT_EQ(plan.execution_partitions().size(), 1U);
  EXPECT_EQ(plan.execution_partitions().front().authored_name,
            std::optional<std::string>{"application"});
  ASSERT_EQ(plan.execution_partitions().front().members.size(), 1U);
  EXPECT_TRUE(plan.execution_partitions().front().operator_paths.empty());
  ASSERT_EQ(plan.execution_lanes().size(), 1U);
  EXPECT_EQ(plan.execution_lanes().front().partition, plan.execution_partitions().front().id);
  EXPECT_EQ(plan.scheduler_plan().execution_lane_count, 1U);
  EXPECT_EQ(plan.scheduler_plan().worker_count, 0U);
  EXPECT_EQ(plan.scheduler_plan().max_concurrent_activations, 0U);
  EXPECT_TRUE(plan.payload_edges().empty());
  EXPECT_TRUE(plan.schedule_edges().empty());
  const auto accepted = detail::ExecutionPlanAccess::retain(plan);
  ASSERT_NE(accepted, nullptr);
  EXPECT_TRUE(detail::has_structural_runtime_topology(*accepted));
  EXPECT_FALSE(detail::has_plan_callback_owners(*accepted));
  auto reconstructed = detail::GraphExec::reconstruct(accepted, RunGenerationId{17U});
  ASSERT_TRUE(reconstructed) << reconstructed.error().message;
  EXPECT_FALSE((*reconstructed)->has_process_local_callback_owners());

  RunSession session = run_async(plan);
  const bool completed = wait_for_session_terminal(session);
  if (!completed) {
    session.request_stop();
  }
  session.wait();

  // Key assertion: the structural lane has no callback owner and completes as a no-op.
  EXPECT_TRUE(completed);
  EXPECT_EQ(session.termination(), RunTermination::kCompleted);
  EXPECT_TRUE(session.diagnostics().empty())
      << (session.diagnostics().empty() ? "" : session.diagnostics().front().token);
}

// Interface-only topology retains authored clocks as authenticated plan evidence, but no callback
// owner can observe a run-owned clock instance. Cover both external-topic directions.
//
// Graph topology (one case per direction):
//   imported-topic   or   exported-topic   (no Operator callback owner)
// REQ: RUNTIME-010
// REQ: RUNTIME-015
TEST(RuntimeExternalChannelTest, StandaloneExternalTopicsDoNotConstructUnobservableClocks) {
  for (const bool imported : {true, false}) {
    SCOPED_TRACE(imported ? "import" : "export");
    Graph graph{imported ? "runtime-standalone-import-clock" : "runtime-standalone-export-clock"};
    if (imported) {
      (void)graph.import_topic<std::uint32_t>("holomq://" + unique_endpoint_name());
    } else {
      (void)graph.export_topic<std::uint32_t>("holomq://" + unique_endpoint_name());
    }
    graph.partition("application").include_all();
    const ClockKey default_clock = graph.add_clock<test::RuntimeProbeClock>("runtime-probe-clock");
    graph.set_default_clock(default_clock);
    const ExecutionPlan plan = compile(graph);
    ASSERT_TRUE(plan.ok()) << plan.json();
    ASSERT_FALSE(plan.graph().vertices().empty());
    ASSERT_TRUE(std::ranges::none_of(plan.graph().vertices(), [](const auto& vertex) {
      return vertex.kind == VertexKind::kOperator;
    }));

    // Key setup: exclude compile-time factory activity from the Runtime observation.
    test::RuntimeProbeState::reset();
    RunSession session = run_async(plan);
    const bool completed = wait_for_session_terminal(session);
    if (!completed) {
      session.request_stop();
    }
    session.wait();

    // Key assertion: the interface-only run completes without constructing an inert clock.
    EXPECT_TRUE(completed);
    EXPECT_EQ(session.termination(), RunTermination::kCompleted);
    EXPECT_TRUE(session.diagnostics().empty())
        << (session.diagnostics().empty() ? "" : session.diagnostics().front().token);
    EXPECT_EQ(test::RuntimeProbeState::clocks_constructed.load(std::memory_order_relaxed), 0U);
  }
}

// Disconnected catalog endpoints remain part of the exact include_all() executable cover while
// only the Operator-bearing lane contributes a Runtime callback owner.
// REQ: CHAN-073
// REQ: COMPILE-068
// REQ: GRAPH-032
// REQ: RUNTIME-015
// REQ: RUNTIME-041
TEST(RuntimeExternalChannelTest, IncludeAllRunsMixedOperatorAndDisconnectedEndpointsUnderOneOwner) {
  CatalogOnlyRuntimeProbe::reset();
  Graph graph{"runtime-include-all-disconnected-mixed"};
  (void)graph.import_topic<std::uint32_t>("holomq://" + unique_endpoint_name());
  (void)graph.export_topic<std::uint32_t>("holomq://" + unique_endpoint_name());
  (void)graph.op<CatalogOnlyClockOperator>("independent");
  const ClockKey default_clock = graph.add_clock<RealtimeClock>("runtime-clock");
  graph.set_default_clock(default_clock);
  graph.partition("application").include_all();

  const ExecutionPlan plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  ASSERT_EQ(plan.execution_partitions().size(), 1U);
  EXPECT_EQ(plan.execution_partitions().front().authored_name,
            std::optional<std::string>{"application"});
  EXPECT_EQ(plan.execution_partitions().front().members.size(), 3U);
  EXPECT_EQ(plan.execution_partitions().front().operator_paths,
            std::vector<std::string>{"independent"});
  ASSERT_EQ(plan.execution_lanes().size(), 1U);
  EXPECT_EQ(plan.scheduler_plan().execution_lane_count, 1U);
  EXPECT_EQ(plan.scheduler_plan().worker_count, 1U);
  EXPECT_EQ(plan.scheduler_plan().max_concurrent_activations, 1U);
  EXPECT_FALSE(plan.scheduler_plan().activation_overlap);
  EXPECT_TRUE(plan.payload_edges().empty());
  EXPECT_TRUE(plan.schedule_edges().empty());

  RunSession session = run_async(plan);
  const bool computed = CatalogOnlyRuntimeProbe::wait_for_compute();
  session.request_stop();
  session.wait();

  EXPECT_TRUE(computed);
  EXPECT_EQ(session.termination(), RunTermination::kStopped);
  EXPECT_TRUE(session.diagnostics().empty())
      << (session.diagnostics().empty() ? "" : session.diagnostics().front().token);
}

// A constrained automatic cover attaches a sole adjacent imported endpoint to the authored
// Operator owner when both vertices share the default process group. The merged owner retains the
// external Channel receive boundary and executes the transferred sample.
// REQ: COMPILE-068
// REQ: RUNTIME-015
// REQ: RUNTIME-041
TEST(RuntimeExternalChannelTest, SameProcessImportEndpointAttachesToAuthoredOwnerAndReceives) {
  ExternalImportProbe::reset();
  const std::string endpoint_name = unique_endpoint_name();
  const std::string endpoint_uri = "holomq://" + endpoint_name;

  Graph graph{"runtime-constrained-same-process-import"};
  const ClockKey capture_clock = graph.add_clock<ManualClock>("capture-clock", std::int64_t{1000});
  graph.set_default_clock(capture_clock);
  TopicOptions options;
  options.endpoint_name = endpoint_name;
  options.capture_time = RequireCaptureTime{.clock = capture_clock};
  const auto imported = graph.import_topic<std::uint32_t>(endpoint_uri, std::move(options));
  const auto sink = graph.op<ExternalImportSink>("sink");
  graph.add_flow(imported.output(), sink->input, ConnectionOptions{.queue_depth = 8U});
  graph.partition("anchor").add(sink);
  graph.auto_partition_remaining();

  const ExecutionPlan plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  ASSERT_EQ(plan.execution_partitions().size(), 1U);
  ASSERT_EQ(plan.execution_lanes().size(), 1U);
  EXPECT_EQ(plan.scheduler_plan().execution_lane_count, 1U);
  EXPECT_EQ(plan.scheduler_plan().worker_count, 1U);
  EXPECT_TRUE(plan.schedule_edges().empty());
  const auto& anchor = plan.execution_partitions().front();
  EXPECT_EQ(anchor.authored_name, std::optional<std::string>{"anchor"});
  EXPECT_EQ(anchor.members.size(), 2U);
  EXPECT_EQ(anchor.operator_paths, std::vector<std::string>{"sink"});
  const auto endpoint_vertex = std::ranges::find_if(
      plan.graph().vertices(),
      [](const auto& vertex) { return vertex.kind == VertexKind::kImportedTopic; });
  const auto sink_vertex = std::ranges::find_if(plan.graph().vertices(), [](const auto& vertex) {
    return vertex.kind == VertexKind::kOperator && vertex.name == "sink";
  });
  ASSERT_NE(endpoint_vertex, plan.graph().vertices().end());
  ASSERT_NE(sink_vertex, plan.graph().vertices().end());
  EXPECT_NE(std::ranges::find(anchor.members, endpoint_vertex->id), anchor.members.end());
  EXPECT_NE(std::ranges::find(anchor.members, sink_vertex->id), anchor.members.end());
  const auto placements = detail::ProcessPlacementPlanAccess::vertex_process_placements(plan);
  const auto endpoint_placement = std::ranges::find(
      placements, endpoint_vertex->id, &detail::VertexProcessPlacementPlanRecord::vertex);
  const auto sink_placement = std::ranges::find(
      placements, sink_vertex->id, &detail::VertexProcessPlacementPlanRecord::vertex);
  ASSERT_NE(endpoint_placement, placements.end());
  ASSERT_NE(sink_placement, placements.end());
  EXPECT_EQ(endpoint_placement->process_group, sink_placement->process_group);

  auto external_runtime = ChannelRuntime::create();
  ASSERT_TRUE(external_runtime) << runtime_error_message(external_runtime.error());
  auto publisher =
      external_runtime->create_publisher<std::uint32_t>(plan.endpoint_catalog(), endpoint_name);
  ASSERT_TRUE(publisher) << runtime_error_message(publisher.error());

  RunSession session = run_async(plan);
  if (auto connected = wait_for_subscriber(*publisher); !connected) {
    session.request_stop();
    session.wait();
    FAIL() << "same-process import subscriber did not connect: "
           << runtime_error_message(connected.error());
  }
  ASSERT_TRUE(publisher->emit_captured(0x12345678U, 100));
  const bool received = ExternalImportProbe::wait_for_count(1U);
  session.request_stop();
  session.wait();

  ASSERT_TRUE(received);
  EXPECT_EQ(ExternalImportProbe::values[0], 0x12345678U);
  EXPECT_EQ(ExternalImportProbe::sequences[0], 1U);
  EXPECT_EQ(session.termination(), RunTermination::kStopped);
  EXPECT_TRUE(session.diagnostics().empty())
      << (session.diagnostics().empty() ? "" : session.diagnostics().front().token);
}

// The export-side same-process case is symmetric: the exported endpoint joins the authored source
// owner, which retains and drives the external publisher without a crossing schedule edge.
// REQ: COMPILE-068
// REQ: RUNTIME-015
// REQ: RUNTIME-041
TEST(RuntimeExternalChannelTest, SameProcessExportEndpointAttachesToAuthoredOwnerAndPublishes) {
  ExternalScalarExportSource::reset();
  const std::string endpoint_name = unique_endpoint_name();
  const std::string endpoint_uri = "holomq://" + endpoint_name;

  Graph graph{"runtime-constrained-same-process-export"};
  const ClockKey runtime_clock = graph.add_clock<RealtimeClock>("runtime-clock");
  graph.set_default_clock(runtime_clock);
  TopicOptions options;
  options.endpoint_name = endpoint_name;
  const auto exported = graph.export_topic<std::uint32_t>(endpoint_uri, std::move(options));
  const auto source = graph.op<ExternalScalarExportSource>("source");
  graph.add_flow(source->output, exported.input(), ConnectionOptions{.queue_depth = 4U});
  graph.partition("anchor").add(source);
  graph.auto_partition_remaining();

  const ExecutionPlan plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  ASSERT_EQ(plan.execution_partitions().size(), 1U);
  ASSERT_EQ(plan.execution_lanes().size(), 1U);
  EXPECT_EQ(plan.scheduler_plan().execution_lane_count, 1U);
  EXPECT_EQ(plan.scheduler_plan().worker_count, 1U);
  EXPECT_TRUE(plan.schedule_edges().empty());
  const auto& anchor = plan.execution_partitions().front();
  EXPECT_EQ(anchor.authored_name, std::optional<std::string>{"anchor"});
  EXPECT_EQ(anchor.members.size(), 2U);
  EXPECT_EQ(anchor.operator_paths, std::vector<std::string>{"source"});
  const auto endpoint_vertex = std::ranges::find_if(
      plan.graph().vertices(),
      [](const auto& vertex) { return vertex.kind == VertexKind::kExportedTopic; });
  const auto source_vertex = std::ranges::find_if(plan.graph().vertices(), [](const auto& vertex) {
    return vertex.kind == VertexKind::kOperator && vertex.name == "source";
  });
  ASSERT_NE(endpoint_vertex, plan.graph().vertices().end());
  ASSERT_NE(source_vertex, plan.graph().vertices().end());
  EXPECT_NE(std::ranges::find(anchor.members, endpoint_vertex->id), anchor.members.end());
  EXPECT_NE(std::ranges::find(anchor.members, source_vertex->id), anchor.members.end());
  const auto placements = detail::ProcessPlacementPlanAccess::vertex_process_placements(plan);
  const auto endpoint_placement = std::ranges::find(
      placements, endpoint_vertex->id, &detail::VertexProcessPlacementPlanRecord::vertex);
  const auto source_placement = std::ranges::find(
      placements, source_vertex->id, &detail::VertexProcessPlacementPlanRecord::vertex);
  ASSERT_NE(endpoint_placement, placements.end());
  ASSERT_NE(source_placement, placements.end());
  EXPECT_EQ(endpoint_placement->process_group, source_placement->process_group);

  auto external_runtime = ChannelRuntime::create();
  ASSERT_TRUE(external_runtime) << runtime_error_message(external_runtime.error());
  auto subscriber =
      external_runtime->create_subscriber<std::uint32_t>(plan.endpoint_catalog(), endpoint_name);
  ASSERT_TRUE(subscriber) << runtime_error_message(subscriber.error());

  RunSession session = run_async(plan);
  if (!ExternalScalarExportSource::wait_for_compute_started()) {
    ExternalScalarExportSource::allow_emit();
    session.request_stop();
    session.wait();
    FAIL() << "same-process export source did not enter compute; termination="
           << static_cast<int>(session.termination());
  }
  auto publisher_ready = wait_for_publisher(*subscriber);
  ExternalScalarExportSource::allow_emit();
  ASSERT_TRUE(publisher_ready) << runtime_error_message(publisher_ready.error());
  auto received = wait_for_sample(*subscriber);

  session.request_stop();
  session.wait();
  ASSERT_TRUE(received) << runtime_error_message(received.error());
  EXPECT_EQ(received->data, 0xdecafbadU);
  EXPECT_EQ(session.termination(), RunTermination::kStopped);
  EXPECT_TRUE(session.diagnostics().empty())
      << (session.diagnostics().empty() ? "" : session.diagnostics().front().token);
}

// A constrained automatic cover may attach an external import to its sole authored neighbor only
// when both vertices share one process. A separately placed endpoint retains its topology lane,
// and the Operator worker still owns the external-channel receive boundary.
// REQ: COMPILE-068
// REQ: RUNTIME-015
// REQ: RUNTIME-041
TEST(RuntimeExternalChannelTest,
     CrossProcessImportEndpointRemainsSeparateAndOperatorWorkerReceives) {
  ExternalImportProbe::reset();
  const std::string endpoint_name = unique_endpoint_name();
  const std::string endpoint_uri = "holomq://" + endpoint_name;

  Graph graph{"runtime-constrained-cross-process-import"};
  const ClockKey capture_clock = graph.add_clock<ManualClock>("capture-clock", std::int64_t{1000});
  graph.set_default_clock(capture_clock);
  TopicOptions options;
  options.endpoint_name = endpoint_name;
  options.capture_time = RequireCaptureTime{.clock = capture_clock};
  const auto imported = graph.import_topic<std::uint32_t>(endpoint_uri, std::move(options));
  const auto sink = graph.op<ExternalImportSink>("sink");
  graph.add_flow(imported.output(), sink->input, ConnectionOptions{.queue_depth = 8U});
  graph.partition("anchor").add(sink);
  graph.auto_partition_remaining();

  const ExecutionPlan plan = detail::compile_with_process_placement(
      graph, CompileOptions{}, external_endpoint_process_placement(endpoint_uri));
  ASSERT_TRUE(plan.ok()) << plan.json();
  ASSERT_EQ(plan.execution_partitions().size(), 2U);
  ASSERT_EQ(plan.execution_lanes().size(), 2U);
  EXPECT_EQ(plan.scheduler_plan().execution_lane_count, 2U);
  EXPECT_EQ(plan.scheduler_plan().worker_count, 1U);
  ASSERT_EQ(plan.schedule_edges().size(), 1U);

  const auto endpoint_vertex = std::ranges::find_if(
      plan.graph().vertices(),
      [](const auto& vertex) { return vertex.kind == VertexKind::kImportedTopic; });
  const auto sink_vertex = std::ranges::find_if(plan.graph().vertices(), [](const auto& vertex) {
    return vertex.kind == VertexKind::kOperator && vertex.name == "sink";
  });
  ASSERT_NE(endpoint_vertex, plan.graph().vertices().end());
  ASSERT_NE(sink_vertex, plan.graph().vertices().end());
  const auto endpoint_partition =
      std::ranges::find_if(plan.execution_partitions(), [&](const auto& partition) {
        return partition.members == std::vector<VertexId>{endpoint_vertex->id};
      });
  const auto anchor_partition = std::ranges::find_if(
      plan.execution_partitions(),
      [](const auto& partition) { return partition.authored_name == "anchor"; });
  ASSERT_NE(endpoint_partition, plan.execution_partitions().end());
  ASSERT_NE(anchor_partition, plan.execution_partitions().end());
  EXPECT_NE(endpoint_partition->id, anchor_partition->id);
  EXPECT_EQ(plan.schedule_edges().front().source, endpoint_partition->id);
  EXPECT_EQ(plan.schedule_edges().front().destination, anchor_partition->id);

  const auto placements = detail::ProcessPlacementPlanAccess::vertex_process_placements(plan);
  const auto endpoint_placement = std::ranges::find(
      placements, endpoint_vertex->id, &detail::VertexProcessPlacementPlanRecord::vertex);
  const auto sink_placement = std::ranges::find(
      placements, sink_vertex->id, &detail::VertexProcessPlacementPlanRecord::vertex);
  ASSERT_NE(endpoint_placement, placements.end());
  ASSERT_NE(sink_placement, placements.end());
  ASSERT_NE(endpoint_placement->process_group, sink_placement->process_group);

  auto external_runtime = ChannelRuntime::create();
  ASSERT_TRUE(external_runtime) << runtime_error_message(external_runtime.error());
  auto publisher =
      external_runtime->create_publisher<std::uint32_t>(plan.endpoint_catalog(), endpoint_name);
  ASSERT_TRUE(publisher) << runtime_error_message(publisher.error());

  RunSession session = detail::run_async_worker(plan, sink_placement->process_group);
  if (auto connected = wait_for_subscriber(*publisher); !connected) {
    session.request_stop();
    session.wait();
    FAIL() << "cross-process import subscriber did not connect: "
           << runtime_error_message(connected.error());
  }
  ASSERT_TRUE(publisher->emit_captured(0x12345678U, 100));
  const bool received = ExternalImportProbe::wait_for_count(1U);
  session.request_stop();
  session.wait();

  ASSERT_TRUE(received);
  EXPECT_EQ(ExternalImportProbe::values[0], 0x12345678U);
  EXPECT_EQ(ExternalImportProbe::sequences[0], 1U);
  EXPECT_EQ(session.termination(), RunTermination::kStopped);
  EXPECT_TRUE(session.diagnostics().empty())
      << (session.diagnostics().empty() ? "" : session.diagnostics().front().token);
}

// The export-side process-boundary case is symmetric: the endpoint keeps its synthetic lane while
// the authored source worker materializes and drives the external publisher.
// REQ: COMPILE-068
// REQ: RUNTIME-015
// REQ: RUNTIME-041
TEST(RuntimeExternalChannelTest,
     CrossProcessExportEndpointRemainsSeparateAndOperatorWorkerPublishes) {
  ExternalScalarExportSource::reset();
  const std::string endpoint_name = unique_endpoint_name();
  const std::string endpoint_uri = "holomq://" + endpoint_name;

  Graph graph{"runtime-constrained-cross-process-export"};
  const ClockKey runtime_clock = graph.add_clock<RealtimeClock>("runtime-clock");
  graph.set_default_clock(runtime_clock);
  TopicOptions options;
  options.endpoint_name = endpoint_name;
  const auto exported = graph.export_topic<std::uint32_t>(endpoint_uri, std::move(options));
  const auto source = graph.op<ExternalScalarExportSource>("source");
  graph.add_flow(source->output, exported.input(), ConnectionOptions{.queue_depth = 4U});
  graph.partition("anchor").add(source);
  graph.auto_partition_remaining();

  const ExecutionPlan plan = detail::compile_with_process_placement(
      graph, CompileOptions{}, external_endpoint_process_placement(endpoint_uri));
  ASSERT_TRUE(plan.ok()) << plan.json();
  ASSERT_EQ(plan.execution_partitions().size(), 2U);
  ASSERT_EQ(plan.execution_lanes().size(), 2U);
  EXPECT_EQ(plan.scheduler_plan().execution_lane_count, 2U);
  EXPECT_EQ(plan.scheduler_plan().worker_count, 1U);
  ASSERT_EQ(plan.schedule_edges().size(), 1U);

  const auto endpoint_vertex = std::ranges::find_if(
      plan.graph().vertices(),
      [](const auto& vertex) { return vertex.kind == VertexKind::kExportedTopic; });
  const auto source_vertex = std::ranges::find_if(plan.graph().vertices(), [](const auto& vertex) {
    return vertex.kind == VertexKind::kOperator && vertex.name == "source";
  });
  ASSERT_NE(endpoint_vertex, plan.graph().vertices().end());
  ASSERT_NE(source_vertex, plan.graph().vertices().end());
  const auto endpoint_partition =
      std::ranges::find_if(plan.execution_partitions(), [&](const auto& partition) {
        return partition.members == std::vector<VertexId>{endpoint_vertex->id};
      });
  const auto anchor_partition = std::ranges::find_if(
      plan.execution_partitions(),
      [](const auto& partition) { return partition.authored_name == "anchor"; });
  ASSERT_NE(endpoint_partition, plan.execution_partitions().end());
  ASSERT_NE(anchor_partition, plan.execution_partitions().end());
  EXPECT_NE(endpoint_partition->id, anchor_partition->id);
  EXPECT_EQ(plan.schedule_edges().front().source, anchor_partition->id);
  EXPECT_EQ(plan.schedule_edges().front().destination, endpoint_partition->id);

  const auto placements = detail::ProcessPlacementPlanAccess::vertex_process_placements(plan);
  const auto endpoint_placement = std::ranges::find(
      placements, endpoint_vertex->id, &detail::VertexProcessPlacementPlanRecord::vertex);
  const auto source_placement = std::ranges::find(
      placements, source_vertex->id, &detail::VertexProcessPlacementPlanRecord::vertex);
  ASSERT_NE(endpoint_placement, placements.end());
  ASSERT_NE(source_placement, placements.end());
  ASSERT_NE(endpoint_placement->process_group, source_placement->process_group);

  auto external_runtime = ChannelRuntime::create();
  ASSERT_TRUE(external_runtime) << runtime_error_message(external_runtime.error());
  auto subscriber =
      external_runtime->create_subscriber<std::uint32_t>(plan.endpoint_catalog(), endpoint_name);
  ASSERT_TRUE(subscriber) << runtime_error_message(subscriber.error());

  RunSession session = detail::run_async_worker(plan, source_placement->process_group);
  if (!ExternalScalarExportSource::wait_for_compute_started()) {
    ExternalScalarExportSource::allow_emit();
    session.request_stop();
    session.wait();
    FAIL() << "cross-process export source did not enter compute; termination="
           << static_cast<int>(session.termination());
  }
  auto publisher_ready = wait_for_publisher(*subscriber);
  ExternalScalarExportSource::allow_emit();
  ASSERT_TRUE(publisher_ready) << runtime_error_message(publisher_ready.error());
  auto received = wait_for_sample(*subscriber);

  session.request_stop();
  session.wait();
  ASSERT_TRUE(received) << runtime_error_message(received.error());
  EXPECT_EQ(received->data, 0xdecafbadU);
  EXPECT_EQ(session.termination(), RunTermination::kStopped);
  EXPECT_TRUE(session.diagnostics().empty())
      << (session.diagnostics().empty() ? "" : session.diagnostics().front().token);
}

// REQ: CHAN-069
// REQ: RUNTIME-011
// REQ: RUNTIME-016
// REQ: RUNTIME-017
TEST(RuntimeExternalChannelTest, UnmonitoredScalarImportDrainsEverySampleInPublisherOrder) {
  ExternalImportProbe::reset();
  const std::string endpoint_name = unique_endpoint_name();

  //   external_publisher --(holomq://endpoint, unmonitored)--> imported_topic
  //       --[depth=8]--> sink
  Graph graph{"runtime-unmonitored-external-import"};
  const ClockKey capture_clock = graph.add_clock<ManualClock>("capture-clock", std::int64_t{1000});
  graph.set_default_clock(capture_clock);
  TopicOptions options;
  options.endpoint_name = endpoint_name;
  options.capture_time = RequireCaptureTime{.clock = capture_clock};
  const auto imported =
      graph.import_topic<std::uint32_t>("holomq://" + endpoint_name, std::move(options));
  const auto sink = graph.op<ExternalImportSink>("sink");
  graph.add_flow(imported.output(), sink->input, ConnectionOptions{.queue_depth = 8U});

  const ExecutionPlan compiled = compile(graph);
  auto support_threads = std::make_shared<ExternalImportSupportThreadProbe>();
  const ExecutionPlan plan =
      detail::RuntimeTestPlanAccess::with_support_thread_control(compiled, support_threads);
  ASSERT_TRUE(plan.ok()) << plan.json();
  // Key setup: import has RequireCaptureTime but no ClockHealthOptions. Runtime must drain this
  // externally driven catalog input on the controller path, with the Channel pump announcing
  // events.
  ASSERT_EQ(plan.endpoint_clock_health().size(), 1U);
  EXPECT_EQ(plan.endpoint_clock_health().front().capability, ClockHealthCapability::kUnavailable);
  auto external_runtime = ChannelRuntime::create();
  ASSERT_TRUE(external_runtime) << runtime_error_message(external_runtime.error());
  auto publisher =
      external_runtime->create_publisher<std::uint32_t>(plan.endpoint_catalog(), endpoint_name);
  ASSERT_TRUE(publisher) << runtime_error_message(publisher.error());

  RunSession session = run_async(plan);
  if (auto connected = wait_for_subscriber(*publisher); !connected) {
    session.request_stop();
    session.wait();
    FAIL() << "unmonitored external subscriber did not connect: "
           << runtime_error_message(connected.error());
  }

  constexpr std::array kValues{0x01020304U, 0x11223344U};
  for (std::size_t index = 0U; index < kValues.size(); ++index) {
    ASSERT_TRUE(publisher->emit_captured(kValues[index], 100 + static_cast<std::int64_t>(index)));
  }
  EXPECT_TRUE(ExternalImportProbe::wait_for_count(kValues.size()));

  session.request_stop();
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kStopped);
  EXPECT_TRUE(session.diagnostics().empty())
      << (session.diagnostics().empty() ? "" : session.diagnostics().front().token);
  // Key assertion: both values arrive in emission order with monotonically increasing sequences.
  EXPECT_EQ(ExternalImportProbe::count.load(std::memory_order_acquire), kValues.size());
  EXPECT_EQ(ExternalImportProbe::values[0], kValues[0]);
  EXPECT_EQ(ExternalImportProbe::values[1], kValues[1]);
  EXPECT_EQ(ExternalImportProbe::sequences[0], 1U);
  EXPECT_EQ(ExternalImportProbe::sequences[1], 2U);
  EXPECT_TRUE(support_threads->entered(SupportThreadRole::kController));
  EXPECT_TRUE(support_threads->entered(SupportThreadRole::kChannelPump));
}

// The catalog inline wrapper may retain N+1 in its own bounded staging buffer while the typed
// depth-one slot still owns ReuseLast N. That wrapper-owned head must participate in the same
// controller handoff as raw Tensor and descriptor-schema imports before ordered EOS is consumed.
// REQ: CHAN-136
// REQ: RUNTIME-050
TEST(RuntimeExternalChannelTest, CatalogInlineReuseLastPublishesFinalDataBeforeOrderedTerminal) {
  CatalogScalarReuseProbe::reset();
  const std::string endpoint_name = unique_endpoint_name();

  Graph graph{"runtime-catalog-inline-reuse-terminal"};
  const ClockKey runtime_clock = graph.add_clock<RealtimeClock>("runtime-clock");
  graph.set_default_clock(runtime_clock);
  TopicOptions options;
  options.endpoint_name = endpoint_name;
  options.capture_time = RequireCaptureTime{.clock = runtime_clock};
  const auto imported =
      graph.import_topic<std::uint32_t>("holomq://" + endpoint_name, std::move(options));
  const auto sink = graph.op<CatalogScalarReuseSink>("sink");
  graph.add_flow(imported.output(),
                 sink->input,
                 ConnectionOptions{.queue_policy = QueuePolicy::kDropOldest, .queue_depth = 1U});

  const ExecutionPlan compiled = compile(graph);
  auto phase_counters = std::make_shared<detail::RuntimePhaseCounters>();
  const ExecutionPlan plan =
      detail::RuntimeTestPlanAccess::with_phase_counters(compiled, phase_counters);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto external_runtime = ChannelRuntime::create();
  ASSERT_TRUE(external_runtime) << runtime_error_message(external_runtime.error());
  auto publisher =
      external_runtime->create_publisher<std::uint32_t>(plan.endpoint_catalog(), endpoint_name);
  ASSERT_TRUE(publisher) << runtime_error_message(publisher.error());

  RunSession session = run_async(plan);
  if (auto connected = wait_for_subscriber(*publisher); !connected) {
    session.request_stop();
    session.wait();
    FAIL() << "catalog inline subscriber did not connect: "
           << runtime_error_message(connected.error());
  }
  const std::int64_t capture = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                   std::chrono::steady_clock::now().time_since_epoch())
                                   .count();
  ASSERT_TRUE(publisher->emit_captured(1U, capture));
  ASSERT_TRUE(CatalogScalarReuseProbe::wait_for_count(1U));
  ASSERT_TRUE(publisher->emit_captured(2U, capture + 1));
  ASSERT_TRUE(publisher->close());
  ASSERT_TRUE(CatalogScalarReuseProbe::wait_for_count(2U))
      << "evictions="
      << phase_counters->snapshot()[detail::RuntimePhaseCounters::index(
             detail::RuntimePhaseCounter::kTemporalRetentionEvictions)]
      << " readiness="
      << phase_counters->snapshot()[detail::RuntimePhaseCounters::index(
             detail::RuntimePhaseCounter::kChannelReadinessPublished)]
      << " backpressured="
      << phase_counters->snapshot()[detail::RuntimePhaseCounters::index(
             detail::RuntimePhaseCounter::kChannelReceiveBackpressured)]
      << " candidates="
      << phase_counters->snapshot()[detail::RuntimePhaseCounters::index(
             detail::RuntimePhaseCounter::kTemporalRetentionCandidates)]
      << " declined="
      << phase_counters->snapshot()[detail::RuntimePhaseCounters::index(
             detail::RuntimePhaseCounter::kTemporalRetentionDeclinedAboveFloor)]
      << " refused="
      << phase_counters->snapshot()[detail::RuntimePhaseCounters::index(
             detail::RuntimePhaseCounter::kTemporalRetentionDeclinedEvictionRefused)]
      << " not_superseded="
      << phase_counters->snapshot()[detail::RuntimePhaseCounters::index(
             detail::RuntimePhaseCounter::kTemporalRetentionDeclinedNotSuperseded)]
      << " running=" << session.is_running() << " diagnostics=" << session.diagnostics().size();
  session.wait();

  EXPECT_EQ(session.termination(), RunTermination::kCompleted);
  EXPECT_TRUE(session.diagnostics().empty())
      << (session.diagnostics().empty() ? "" : session.diagnostics().front().token);
  EXPECT_EQ(CatalogScalarReuseProbe::count.load(std::memory_order_acquire), 2U);
  EXPECT_EQ(CatalogScalarReuseProbe::values, (std::array<std::uint32_t, 2U>{1U, 2U}));
  EXPECT_EQ(CatalogScalarReuseProbe::sequences, (std::array<std::uint64_t, 2U>{1U, 2U}));
  EXPECT_EQ(CatalogScalarReuseProbe::states,
            (std::array<InputState, 2U>{InputState::kSelected, InputState::kSelected}));
}

// A health-only report must wake the transport wait even though it cannot activate an Operator.
template <typename Payload, typename Sink>
void check_catalog_health_transport_wait() {
  const std::string endpoint_name = unique_endpoint_name();
  Graph graph{"runtime-health-event-wait"};
  const auto clock = graph.add_clock<ManualClock>("capture", std::int64_t{0});
  const auto runtime_clock = graph.add_clock<RealtimeClock>("clock");
  graph.set_default_clock(runtime_clock);
  graph.add_clock_conversion(clock, runtime_clock, AffineClockConversion{});
  TopicOptions options;
  if constexpr (std::is_same_v<Payload, Tensor>) {
    options = optional_tensor_export_options(endpoint_name);
    options.bounds.subscriber.reset();
    options.bounds.publisher = PublisherEndpointBounds{.max_loaned_samples = 1U};
  } else if constexpr (std::is_same_v<Payload, schema::ImageT>) {
    options = external_image_import_options(endpoint_name);
  }
  options.endpoint_name = endpoint_name;
  options.capture_time = RequireCaptureTime{.clock = clock};
  options.clock_health = ClockHealthOptions{
      .capability = ClockHealthCapability::kStatusReports,
      .requirement = ClockHealthRequirement::kFreshHealthyReport,
      .max_report_age = 5s,
  };
  const auto imported = [&] {
    if constexpr (std::is_same_v<Payload, schema::ImageT>) {
      return graph.import_topic<Payload>(
          "holomq://" + endpoint_name, options, external_image_contract());
    } else {
      return graph.import_topic<Payload>("holomq://" + endpoint_name, options);
    }
  }();
  const auto sink = graph.op<Sink>("sink");
  graph.add_flow(imported.output(),
                 sink->input,
                 ConnectionOptions{.queue_policy = QueuePolicy::kDropOldest, .queue_depth = 4U});
  const auto plan = compile(graph);
  ASSERT_TRUE(plan.ok()) << plan.json();
  const auto state = detail::ExecutionPlanAccess::retain(plan);
  ASSERT_TRUE(state);
  const auto planned_input = std::ranges::find_if(state->ports, [](const auto& port) {
    return port.owner_kind == PortOwnerKind::kOperator && port.direction == PortDirection::kInput;
  });
  ASSERT_NE(planned_input, state->ports.end());
  Sink runtime_sink;
  OperatorSpec runtime_spec;
  runtime_sink.setup(runtime_spec);
  const std::array replay{detail::RuntimeChannelPortReplayRecord{
      .port = planned_input->id,
      .owner = planned_input->owner,
      .direction = PortDirection::kInput,
      .declaration = &runtime_sink.input,
      .type_ops = detail::runtime_port_type_ops<Payload>(),
  }};
  auto session = detail::RuntimeChannelSession::create(*state, replay);
  ASSERT_TRUE(session) << runtime_error_message(session.error());
  auto external = ChannelRuntime::create();
  ASSERT_TRUE(external);
  auto publisher = [&] {
    if constexpr (std::is_same_v<Payload, schema::ImageT>) {
      return external->create_tensor_schema_publisher<ExternalImagePayload>(plan.endpoint_catalog(),
                                                                            endpoint_name);
    } else {
      return external->create_publisher<Payload>(plan.endpoint_catalog(), endpoint_name);
    }
  }();
  ASSERT_TRUE(publisher);
  ASSERT_TRUE((*session)->refresh_connections());
  ASSERT_TRUE(([&] {
    if constexpr (std::is_same_v<Payload, schema::ImageT>) {
      return wait_for_schema_subscriber(*publisher);
    } else {
      return wait_for_subscriber(*publisher);
    }
  }()));
  ASSERT_TRUE(publisher->report_clock_health(ClockHealthReport::healthy()));
  const auto waited =
      detail::RuntimeChannelSessionTestAccess::wait_as_pump(**session, planned_input->id, 1s);
  ASSERT_TRUE(waited) << runtime_error_message(waited.error());
  EXPECT_TRUE(waited->ready);
  EXPECT_FALSE(waited->input_ready);
}

// REQ: CHAN-142
// REQ: RUNTIME-092
TEST(RuntimeExternalChannelTest, CatalogClockHealthLaneParticipatesInTransportWait) {
  ASSERT_NO_FATAL_FAILURE(
      (check_catalog_health_transport_wait<std::uint32_t, EventWakeImportSink>()));
}

// REQ: CHAN-142
// REQ: RUNTIME-092
TEST(RuntimeExternalChannelTest, RawTensorClockHealthLaneParticipatesInTransportWait) {
  ASSERT_NO_FATAL_FAILURE(
      (check_catalog_health_transport_wait<Tensor, ExternalTensorExportSink>()));
}

// REQ: CHAN-142
// REQ: RUNTIME-092
TEST(RuntimeExternalChannelTest, DescriptorSchemaClockHealthLaneParticipatesInTransportWait) {
  ASSERT_NO_FATAL_FAILURE(
      (check_catalog_health_transport_wait<schema::ImageT, ExternalImageImportSink>()));
}

// A ten-second owner park makes a missing event wake observable without requiring a
// submillisecond wall-clock assertion on a loaded workstation.
// REQ: CHAN-130
// REQ: RUNTIME-092
TEST(RuntimeExternalChannelTest, ScalarImportEventsWakeLongParkedOwnerAndOrderedEndOfStream) {
  for (const QueuePolicy policy : {QueuePolicy::kBlocking, QueuePolicy::kDropOldest}) {
    SCOPED_TRACE(static_cast<int>(policy));
    ExternalImportProbe::reset();
    EventWakeImportSink::set_hold(false);
    const std::string endpoint_name = unique_endpoint_name();
    Graph graph{"runtime-event-wake-import"};
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    TopicOptions options;
    options.endpoint_name = endpoint_name;
    const auto imported = graph.import_topic<std::uint32_t>("holomq://" + endpoint_name, options);
    const auto sink = graph.op<EventWakeImportSink>("sink");
    graph.add_flow(imported.output(),
                   sink->input,
                   ConnectionOptions{.queue_policy = policy, .queue_depth = 4U});
    auto counters = std::make_shared<detail::RuntimePhaseCounters>();
    const ExecutionPlan plan = detail::RuntimeTestPlanAccess::with_owner_park_cap(
        detail::RuntimeTestPlanAccess::with_phase_counters(compile(graph), counters), 10s);
    ASSERT_TRUE(plan.ok()) << plan.json();
    auto external = ChannelRuntime::create();
    ASSERT_TRUE(external);
    auto publisher =
        external->create_publisher<std::uint32_t>(plan.endpoint_catalog(), endpoint_name);
    ASSERT_TRUE(publisher);
    RunSession session = run_async(plan);
    ASSERT_TRUE(wait_for_subscriber(*publisher));
    const auto phase = [&](const detail::RuntimePhaseCounter counter) {
      return counters->snapshot()[detail::RuntimePhaseCounters::index(counter)];
    };
    const auto parks = [&] { return phase(detail::RuntimePhaseCounter::kWaitCalls); };
    const auto wait_for_park = [&](const std::uint64_t previous) {
      const auto deadline = std::chrono::steady_clock::now() + 1s;
      while (parks() <= previous && session.is_running() &&
             std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
      }
      return parks() > previous;
    };
    ASSERT_TRUE(wait_for_park(0U));
    const auto idle_waits = phase(detail::RuntimePhaseCounter::kWaitCalls);
    std::this_thread::sleep_for(30ms);
    EXPECT_EQ(phase(detail::RuntimePhaseCounter::kWaitCalls), idle_waits);
    EXPECT_EQ(phase(detail::RuntimePhaseCounter::kTimeoutReturns), 0U);

    const auto pump_wakes = phase(detail::RuntimePhaseCounter::kChannelPumpWaitsReady);
    for (std::uint32_t value = 1U; value <= 4U; ++value) {
      const auto before = parks();
      ASSERT_TRUE(publisher->emit(value));
      ASSERT_TRUE(ExternalImportProbe::wait_for_count(value, 1s));
      ASSERT_TRUE(wait_for_park(before));
    }
    // Each isolated publication needs a pump wake to announce it. A queued sample and its
    // notification can end separate waits, so the ready count has no fixed upper bound; the owner
    // rearms an emptied import itself and never wakes the pump to do it.
    EXPECT_GE(phase(detail::RuntimePhaseCounter::kChannelPumpWaitsReady) - pump_wakes, 4U);
    EXPECT_EQ(phase(detail::RuntimePhaseCounter::kChannelCatalogRearmWakes), 0U);
    ASSERT_TRUE(publisher->close());
    const auto deadline = std::chrono::steady_clock::now() + 1s;
    while (phase(detail::RuntimePhaseCounter::kChannelEndOfStreamRetained) == 0U &&
           session.is_running() && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::yield();
    }
    EXPECT_EQ(phase(detail::RuntimePhaseCounter::kChannelEndOfStreamRetained), 1U);
    session.request_stop();
    session.wait();
    EXPECT_TRUE(session.diagnostics().empty());
    EXPECT_EQ(ExternalImportProbe::values, (std::array<std::uint32_t, 4U>{1U, 2U, 3U, 4U}));
    EXPECT_EQ(ExternalImportProbe::sequences, (std::array<std::uint64_t, 4U>{1U, 2U, 3U, 4U}));
    EXPECT_GT(phase(detail::RuntimePhaseCounter::kChannelPumpWaitsReady), 0U);
  }
}

// REQ: RUNTIME-092
TEST(RuntimeExternalChannelTest, ImportEventPumpSleepsWhileOwnerHandlesQueuedActivity) {
  ExternalImportProbe::reset();
  EventWakeImportSink::set_hold(true);
  // Release before session teardown on every assertion path.
  struct ReleaseGate {
    ~ReleaseGate() { EventWakeImportSink::set_hold(false); }
  };
  const std::string endpoint_name = unique_endpoint_name();
  Graph graph{"runtime-import-event-backlog"};
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  TopicOptions options;
  options.endpoint_name = endpoint_name;
  const auto imported = graph.import_topic<std::uint32_t>("holomq://" + endpoint_name, options);
  const auto sink = graph.op<EventWakeImportSink>("sink");
  graph.add_flow(imported.output(), sink->input, ConnectionOptions{.queue_depth = 4U});
  auto counters = std::make_shared<detail::RuntimePhaseCounters>();
  const auto plan = detail::RuntimeTestPlanAccess::with_phase_counters(compile(graph), counters);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto external = ChannelRuntime::create();
  ASSERT_TRUE(external);
  auto publisher =
      external->create_publisher<std::uint32_t>(plan.endpoint_catalog(), endpoint_name);
  ASSERT_TRUE(publisher);
  RunSession session = run_async(plan);
  const ReleaseGate release_gate;
  ASSERT_TRUE(wait_for_subscriber(*publisher));
  ASSERT_TRUE(publisher->emit(1U));
  ASSERT_TRUE(ExternalImportProbe::wait_for_count(1U));
  for (std::uint32_t value = 2U; value <= 4U; ++value) {
    ASSERT_TRUE(publisher->emit(value));
  }
  const auto phase = [&](const detail::RuntimePhaseCounter counter) {
    return counters->snapshot()[detail::RuntimePhaseCounters::index(counter)];
  };
  std::this_thread::sleep_for(20ms);
  const auto ready_before = phase(detail::RuntimePhaseCounter::kChannelPumpWaitsReady);
  std::this_thread::sleep_for(40ms);
  EXPECT_LE(phase(detail::RuntimePhaseCounter::kChannelPumpWaitsReady) - ready_before, 2U);
  EventWakeImportSink::set_hold(false);
  ASSERT_TRUE(ExternalImportProbe::wait_for_count(4U));
  session.request_stop();
  session.wait();
  EXPECT_TRUE(session.diagnostics().empty());
  EXPECT_EQ(ExternalImportProbe::values, (std::array<std::uint32_t, 4U>{1U, 2U, 3U, 4U}));
}

class SuppressCatalogAnnouncement final : public detail::RuntimeChannelSessionBindTestControl {
 public:
  explicit SuppressCatalogAnnouncement(PortId input) : input_(input) {}
  [[nodiscard]] expected<void, Error> bind(
      detail::RuntimeChannelSession& session) noexcept override {
    return detail::RuntimeChannelSessionTestAccess::suppress_next_catalog_announcement(session,
                                                                                       input_);
  }

 private:
  PortId input_;
};

enum class ImportWakeCase { kForeignPublisher, kRecovery, kMultipleOwners, kBusyPoll, kMixedBusy };

void run_import_wake_case(const ImportWakeCase scenario, const bool instrumented = true) {
  ExternalImportProbe::reset();
  EventWakeImportSink::set_hold(false);
  const auto endpoint_name = unique_endpoint_name();
  Graph graph{"review-import-wake"};
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  TopicOptions options;
  options.endpoint_name = endpoint_name;
  const auto imported = graph.import_topic<std::uint32_t>("holomq://" + endpoint_name, options);
  const auto sink = graph.op<EventWakeImportSink>("sink");
  graph.add_flow(imported.output(), sink->input, ConnectionOptions{.queue_depth = 4U});
  if (scenario == ImportWakeCase::kMultipleOwners || scenario == ImportWakeCase::kMixedBusy) {
    const auto idle_endpoint = unique_endpoint_name();
    options.endpoint_name = idle_endpoint;
    const auto idle = graph.import_topic<std::uint32_t>("holomq://" + idle_endpoint, options);
    const auto idle_sink = graph.op<EventWakeImportSink>("idle-sink");
    graph.add_flow(idle.output(), idle_sink->input, ConnectionOptions{.queue_depth = 4U});
    graph.partition("active-owner").add(sink);
    graph.partition("idle-owner").add(idle_sink);
  }
  CompileOptions compile_options;
  if (scenario == ImportWakeCase::kBusyPoll) {
    graph.partition("busy-owner").add(sink);
    compile_options.deployment.bind_thread_placement(
        "busy-owner", ThreadPlacement{.wake_mode = WakeMode::kBusyPoll});
  }
  if (scenario == ImportWakeCase::kMixedBusy) {
    compile_options.deployment.bind_thread_placement(
        "active-owner", ThreadPlacement{.wake_mode = WakeMode::kBusyPoll});
  }
  auto plan = compile(graph, std::move(compile_options));
  ASSERT_TRUE(plan.ok()) << plan.json();
  if (scenario == ImportWakeCase::kRecovery) {
    const auto state = detail::ExecutionPlanAccess::retain(plan);
    const auto input = std::ranges::find_if(state->ports, [](const auto& port) {
      return port.owner_kind == PortOwnerKind::kOperator && port.direction == PortDirection::kInput;
    });
    ASSERT_NE(input, state->ports.end());
    plan = detail::RuntimeTestPlanAccess::with_channel_session_bind_test_control(
        plan, std::make_shared<SuppressCatalogAnnouncement>(input->id));
  }
  auto counters = std::make_shared<detail::RuntimePhaseCounters>();
  if (instrumented) {
    plan = detail::RuntimeTestPlanAccess::with_phase_counters(plan, counters);
  }
  auto support_threads = std::make_shared<ExternalImportSupportThreadProbe>();
  plan = detail::RuntimeTestPlanAccess::with_support_thread_control(plan, support_threads);
  if (scenario == ImportWakeCase::kBusyPoll || scenario == ImportWakeCase::kMixedBusy) {
    plan = detail::RuntimeTestPlanAccess::with_channel_session_bind_test_control(
        plan,
        std::make_shared<CheckImportPumpInventory>(scenario == ImportWakeCase::kBusyPoll ? 0U
                                                                                         : 1U));
  }
  plan = detail::RuntimeTestPlanAccess::with_owner_park_cap(
      plan, scenario == ImportWakeCase::kRecovery ? 50ms : 10s);
  if (scenario == ImportWakeCase::kMultipleOwners || scenario == ImportWakeCase::kMixedBusy) {
    ASSERT_EQ(plan.scheduler_plan().worker_count, 2U);
  }
  auto runtime = ChannelRuntime::create();
  ASSERT_TRUE(runtime);
  auto publisher = runtime->create_publisher<std::uint32_t>(plan.endpoint_catalog(), endpoint_name);
  ASSERT_TRUE(publisher);
  RunSession session = run_async(plan);
  ASSERT_TRUE(wait_for_subscriber(*publisher));
  const auto phase = [&](const detail::RuntimePhaseCounter counter) {
    return counters->snapshot()[detail::RuntimePhaseCounters::index(counter)];
  };
  if (instrumented && scenario == ImportWakeCase::kRecovery) {
    // Start after the owner parks so startup polling cannot consume the sample before its
    // suppressed announcement exercises the stalled-progress recovery probe.
    const auto deadline = std::chrono::steady_clock::now() + 1s;
    while (phase(detail::RuntimePhaseCounter::kWaitCalls) == 0U && session.is_running() &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::yield();
    }
    ASSERT_GT(phase(detail::RuntimePhaseCounter::kWaitCalls), 0U);
  }
  ASSERT_TRUE(publisher->emit(10U));
  ASSERT_TRUE(ExternalImportProbe::wait_for_count(1U, 1s));
  if (scenario == ImportWakeCase::kForeignPublisher) {
    auto foreign = runtime->create_publisher<std::uint32_t>(plan.endpoint_catalog(), endpoint_name);
    ASSERT_TRUE(foreign);
    ASSERT_TRUE(wait_for_subscriber(*foreign));
    ASSERT_TRUE(foreign->emit(999U));
    const auto deadline = std::chrono::steady_clock::now() + 1s;
    while (phase(detail::RuntimePhaseCounter::kChannelCatalogIncarnationFences) == 0U &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::yield();
    }
    ASSERT_GE(phase(detail::RuntimePhaseCounter::kChannelCatalogIncarnationFences), 1U);
    ASSERT_TRUE(publisher->emit(11U));
    ASSERT_TRUE(ExternalImportProbe::wait_for_count(2U, 1s));
    EXPECT_EQ(ExternalImportProbe::values[1], 11U);
  }
  session.request_stop();
  session.wait();
  EXPECT_TRUE(session.diagnostics().empty());
  EXPECT_EQ(ExternalImportProbe::values[0], 10U);
  if (instrumented && scenario == ImportWakeCase::kRecovery) {
    EXPECT_GE(phase(detail::RuntimePhaseCounter::kChannelCatalogRecoveryPolls), 1U);
  } else {
    EXPECT_EQ(phase(detail::RuntimePhaseCounter::kChannelCatalogRecoveryPolls), 0U);
  }
  EXPECT_EQ(support_threads->entered(SupportThreadRole::kChannelPump),
            scenario != ImportWakeCase::kBusyPoll);
}

// REQ: RUNTIME-092
TEST(RuntimeExternalChannelTest, ImportResumesLatchedPublisherAfterForeignHead) {
  ASSERT_NO_FATAL_FAILURE(run_import_wake_case(ImportWakeCase::kForeignPublisher));
}

// REQ: RUNTIME-094
TEST(RuntimeExternalChannelTest, ImportRecoversAMaskedSourceAfterDroppedAnnouncement) {
  ASSERT_NO_FATAL_FAILURE(run_import_wake_case(ImportWakeCase::kRecovery));
}

// REQ: RUNTIME-094
TEST(RuntimeExternalChannelTest, ImportRecoveryWorksWithoutPhaseCounters) {
  ASSERT_NO_FATAL_FAILURE(run_import_wake_case(ImportWakeCase::kRecovery, false));
}

#if defined(__linux__)
class QuietImportPipe {
 public:
  QuietImportPipe() {
    if (pipe2(descriptors_.data(), O_CLOEXEC | O_NONBLOCK) != 0) {
      throw std::system_error(errno, std::generic_category());
    }
  }
  ~QuietImportPipe() {
    close(descriptors_[0]);
    close(descriptors_[1]);
  }
  QuietImportPipe(const QuietImportPipe&) = delete;
  QuietImportPipe& operator=(const QuietImportPipe&) = delete;
  [[nodiscard]] int reader() const noexcept { return descriptors_[0]; }

 private:
  std::array<int, 2U> descriptors_{};
};

class QuietImportFDSource final : public Operator<> {
 public:
  explicit QuietImportFDSource(std::shared_ptr<std::atomic<unsigned>> computes)
      : computes_(std::move(computes)) {}
  void setup(OperatorSpec& spec) override {
    spec.readable_source(ready_, "ready");
    binding_.declare(spec, ready_, BindingSupply::kExternalRequired);
  }
  [[nodiscard]] Contract contract() const override {
    return Contract{}.trigger(OnReadable{ready_});
  }
  [[nodiscard]] expected<void, Error> compute(ExecutionContext&) override {
    computes_->fetch_add(1U, std::memory_order_relaxed);
    return make_unexpected(Error{ErrorCode::kProtocolError});
  }

 private:
  std::shared_ptr<std::atomic<unsigned>> computes_;
  ReadableSource ready_;
  essential::FDReadinessBinding binding_;
};

// REQ: RUNTIME-094
// REQ: RUNTIME-106
TEST(RuntimeExternalChannelTest, MaskedImportRecoversThroughNativeWaitWithoutPhaseCounters) {
  ExternalImportProbe::reset();
  EventWakeImportSink::set_hold(false);
  const QuietImportPipe pipe;
  const auto fd_computes = std::make_shared<std::atomic<unsigned>>();
  const auto endpoint_name = unique_endpoint_name();
  Graph graph{"native-wait-import-recovery"};
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  TopicOptions options;
  options.endpoint_name = endpoint_name;
  const auto imported = graph.import_topic<std::uint32_t>("holomq://" + endpoint_name, options);
  const auto sink = graph.op<EventWakeImportSink>("sink");
  const auto native = graph.op<QuietImportFDSource>("native", fd_computes);
  graph.add_flow(imported.output(), sink->input, ConnectionOptions{.queue_depth = 4U});
  graph.partition("mixed").include_all();
  CompileOptions compile_options;
  compile_options.deployment.bind_thread_placement(
      "mixed", ThreadPlacement{.wake_mode = WakeMode::kSleepingWaitset});
  auto plan = compile(graph, std::move(compile_options));
  ASSERT_TRUE(plan.ok()) << plan.json();
  ASSERT_EQ(plan.scheduler_plan().worker_count, 1U);
  const auto state = detail::ExecutionPlanAccess::retain(plan);
  const auto input = std::ranges::find_if(state->ports, [](const auto& port) {
    return port.owner_kind == PortOwnerKind::kOperator && port.direction == PortDirection::kInput;
  });
  ASSERT_NE(input, state->ports.end());
  plan = detail::RuntimeTestPlanAccess::with_channel_session_bind_test_control(
      plan, std::make_shared<SuppressCatalogAnnouncement>(input->id));
  plan = detail::RuntimeTestPlanAccess::with_owner_park_cap(plan, 50ms);
  const auto waits = std::make_shared<test::NativeWaitProbe>();
  plan = detail::RuntimeTestPlanAccess::with_external_wait_observer(plan, waits);
  RunBindings bindings;
  const auto selector = select_source<ReadableSource>(native, "ready");
  ASSERT_TRUE(essential::bind_fd(bindings, selector, essential::borrow_fd(pipe.reader())));
  const int captured = essential::detail::FdReadinessTestAccess::descriptor(bindings, selector);
  ASSERT_GE(captured, 0);
  auto runtime = ChannelRuntime::create();
  ASSERT_TRUE(runtime);
  auto publisher = runtime->create_publisher<std::uint32_t>(plan.endpoint_catalog(), endpoint_name);
  ASSERT_TRUE(publisher);
  const auto contains_native = [captured](const test::NativeWaitProbe::Record& entry) {
    return entry.count > 1U &&
           std::ranges::any_of(std::span{entry.descriptors}.first(entry.count).subspan(1U),
                               [captured](const auto& slot) { return slot.fd == captured; });
  };
  RunSession session = run_async(plan, std::move(bindings));
  const auto connected = wait_for_subscriber(*publisher);
  const auto deadline = std::chrono::steady_clock::now() + 1s;
  while (waits->count_if(
             [&](const auto& entry) { return !entry.returned && contains_native(entry); }) == 0U &&
         session.is_running() && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::yield();
  }
  const bool submitted = waits->count_if([&](const auto& entry) {
    return !entry.returned && contains_native(entry);
  }) != 0U;
  const auto prior_timeouts = waits->count_if([&](const auto& entry) {
    return entry.returned && entry.result == 0 && contains_native(entry);
  });
  // No descriptor is stimulated. The masked import must progress through a real cap timeout
  // without phase counters, rather than startup polling or an unrelated native wake.
  const auto emitted = publisher->emit(10U);
  const bool delivered = ExternalImportProbe::wait_for_count(1U, 1s);
  session.request_stop();
  session.wait();
  EXPECT_TRUE(connected);
  EXPECT_TRUE(submitted);
  EXPECT_TRUE(emitted);
  EXPECT_TRUE(delivered);
  EXPECT_GT(waits->count_if([&](const auto& entry) {
    return entry.returned && entry.result == 0 && contains_native(entry);
  }),
            prior_timeouts);
  EXPECT_EQ(ExternalImportProbe::count.load(std::memory_order_acquire), 1U);
  EXPECT_EQ(ExternalImportProbe::values[0], 10U);
  EXPECT_EQ(fd_computes->load(std::memory_order_relaxed), 0U);
  EXPECT_EQ(session.termination(), RunTermination::kStopped);
  EXPECT_FALSE(waits->overflowed());
  EXPECT_TRUE(session.diagnostics().empty());
}
#endif

// REQ: RUNTIME-092
TEST(RuntimeExternalChannelTest, BusyImportStaysOutOfSleepingOwnersWaitSet) {
  ASSERT_NO_FATAL_FAILURE(run_import_wake_case(ImportWakeCase::kMixedBusy));
}

// REQ: RUNTIME-092
TEST(RuntimeExternalChannelTest, ImportRoutesTransportWakeToItsPartitionOwner) {
  ASSERT_NO_FATAL_FAILURE(run_import_wake_case(ImportWakeCase::kMultipleOwners));
}

// REQ: RUNTIME-092
TEST(RuntimeExternalChannelTest, BusyPollImportDoesNotDependOnPumpAnnouncement) {
  ASSERT_NO_FATAL_FAILURE(run_import_wake_case(ImportWakeCase::kBusyPoll));
}

class EventWakeImportRelay final : public Operator<> {
 public:
  void setup(OperatorSpec& spec) override {
    spec.input(input, "input").queue_depth(4U);
    spec.output(output, "output").max_emits_per_compute(1U);
  }
  [[nodiscard]] Contract contract() const override {
    Contract result;
    result.trigger(OnEach{input});
    return result;
  }
  [[nodiscard]] expected<void, Error> compute(ExecutionContext&) override {
    auto sample = input.receive();
    if (!sample) {
      return make_unexpected(std::move(sample).error());
    }
    return output.emit(sample->data);
  }
  Input<std::uint32_t> input;
  Output<std::uint32_t> output;
};

// REQ: RUNTIME-093
TEST(RuntimeExternalChannelTest, ImportBridgePreservesEventlessLocalActivationCuts) {
  ExternalImportProbe::reset();
  EventWakeImportSink::set_hold(false);
  Graph graph{"import-and-eventless-local"};
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  const auto endpoint = unique_endpoint_name();
  TopicOptions options;
  options.endpoint_name = endpoint;
  const auto imported = graph.import_topic<std::uint32_t>("holomq://" + endpoint, options);
  const auto relay = graph.op<EventWakeImportRelay>("relay");
  const auto sink = graph.op<EventWakeImportSink>("sink");
  graph.add_flow(imported.output(), relay->input, ConnectionOptions{.queue_depth = 4U});
  graph.add_flow(relay->output, sink->input, ConnectionOptions{.queue_depth = 4U});
  graph.partition("owner").add(relay).add(sink);
  // Disable direct retention and emit admission, keeping the local edge eventless.
  auto plan = detail::compile_with_process_local_pump_delivery(graph, {}, true);
  ASSERT_TRUE(plan.ok()) << plan.json();
  ASSERT_EQ(plan.scheduler_plan().worker_count, 1U);
  auto counters = std::make_shared<detail::RuntimePhaseCounters>();
  plan = detail::RuntimeTestPlanAccess::with_phase_counters(plan, counters);
  plan = detail::RuntimeTestPlanAccess::with_owner_park_cap(plan, 10s);
  auto external = ChannelRuntime::create();
  ASSERT_TRUE(external);
  auto publisher = external->create_publisher<std::uint32_t>(plan.endpoint_catalog(), endpoint);
  ASSERT_TRUE(publisher);
  auto session = run_async(plan);
  ASSERT_TRUE(wait_for_subscriber(*publisher));
  const auto before_publication = counters->snapshot();
  ASSERT_TRUE(publisher->emit(10U));
  ASSERT_TRUE(ExternalImportProbe::wait_for_count(1U, 1s));
  const auto observed = counters->snapshot();
  session.request_stop();
  session.wait();
  ASSERT_TRUE(session.diagnostics().empty());
  const auto phase = [&](const detail::RuntimePhaseCounter counter) {
    return observed[detail::RuntimePhaseCounters::index(counter)];
  };
  EXPECT_EQ(ExternalImportProbe::values[0], 10U);
  EXPECT_GT(phase(detail::RuntimePhaseCounter::kChannelPumpWaits), 0U);
  EXPECT_EQ(phase(detail::RuntimePhaseCounter::kChannelScanLockAcquisitionsPump), 0U);
  EXPECT_GT(phase(detail::RuntimePhaseCounter::kChannelActivationCutsPostCompute), 0U);
  EXPECT_GT(phase(detail::RuntimePhaseCounter::kChannelActivationCutMaterializations), 0U);
  EXPECT_EQ(phase(detail::RuntimePhaseCounter::kChannelActivationCutInventoryScans),
            before_publication[detail::RuntimePhaseCounters::index(
                detail::RuntimePhaseCounter::kChannelActivationCutInventoryScans)]);
}

// REQ: RUNTIME-092
TEST(RuntimeExternalChannelTest, ArrivalOnlyImportRetriesStagedHeadAfterStorageRelease) {
  ExternalImportProbe::reset();
  EventWakeImportSink::delivered.store(0U);
  EventWakeImportSink::set_hold(true);
  struct ReleaseGate {
    ~ReleaseGate() { EventWakeImportSink::set_hold(false); }
  };
  const auto endpoint_name = unique_endpoint_name();
  Graph graph{"review-import-storage-release"};
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  TopicOptions options;
  options.endpoint_name = endpoint_name;
  const auto imported = graph.import_topic<std::uint32_t>("holomq://" + endpoint_name, options);
  const auto sink = graph.op<EventWakeImportSink>("sink");
  graph.add_flow(imported.output(), sink->input, ConnectionOptions{.queue_depth = 4U});
  auto counters = std::make_shared<detail::RuntimePhaseCounters>();
  auto plan = detail::RuntimeTestPlanAccess::with_phase_counters(compile(graph), counters);
  plan = detail::RuntimeTestPlanAccess::with_owner_park_cap(plan, 10s);
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto runtime = ChannelRuntime::create();
  ASSERT_TRUE(runtime);
  auto publisher = runtime->create_publisher<std::uint32_t>(plan.endpoint_catalog(), endpoint_name);
  ASSERT_TRUE(publisher);
  RunSession session = run_async(plan);
  const ReleaseGate release;
  ASSERT_TRUE(wait_for_subscriber(*publisher));
  ASSERT_TRUE(publisher->emit(1U));
  ASSERT_TRUE(ExternalImportProbe::wait_for_count(1U));
  std::atomic<std::uint32_t> sent{1U};
  std::atomic<ErrorCode> error{ErrorCode::kSuccess};
  std::jthread driver{[&](std::stop_token stop) {
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    for (std::uint32_t value = 2U; value <= 16U && !stop.stop_requested();) {
      auto emitted = publisher->emit(value);
      if (emitted) {
        sent.store(value++);
      } else if (emitted.error().code != ErrorCode::kBackpressured &&
                 emitted.error().code != ErrorCode::kNotReady) {
        error.store(emitted.error().code);
        return;
      }
      if (std::chrono::steady_clock::now() >= deadline) {
        error.store(ErrorCode::kTimeout);
        return;
      }
      std::this_thread::yield();
    }
  }};
  const auto wait_for = [&](auto ready) {
    const auto deadline = std::chrono::steady_clock::now() + 2s;
    while (!ready() && error.load() == ErrorCode::kSuccess &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::yield();
    }
    return ready();
  };
  ASSERT_TRUE(wait_for([&] { return sent.load() >= 5U; }));
  EventWakeImportSink::hold_at(2U);
  ASSERT_TRUE(
      wait_for([&] { return EventWakeImportSink::delivered.load() >= 2U && sent.load() >= 9U; }));
  EventWakeImportSink::set_hold(false);
  ASSERT_TRUE(wait_for([&] { return EventWakeImportSink::delivered.load() == 16U; }));
  driver.join();
  session.request_stop();
  session.wait();
  EXPECT_EQ(error.load(), ErrorCode::kSuccess);
  EXPECT_TRUE(session.diagnostics().empty());
  EXPECT_GT(counters->snapshot()[detail::RuntimePhaseCounters::index(
                detail::RuntimePhaseCounter::kChannelReceiveBackpressured)],
            0U);
  EXPECT_EQ(counters->snapshot()[detail::RuntimePhaseCounters::index(
                detail::RuntimePhaseCounter::kChannelCatalogRecoveryPolls)],
            0U);
}

}  // namespace
}  // namespace holoscan
