/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include <gtest/gtest.h>

#include <holoscan/core/graph.hpp>
#include <holoscan/profiler/nvtx3.hpp>

#include "core/source_id_internal.hpp"
#include "nvtx_emit_marker_capture.hpp"
#include "runtime_channel_binding_test_support.hpp"

namespace holoscan::detail {
namespace {

using namespace runtime_channel_binding_test;

// REQ: RUNTIME-091
TEST(RuntimeProfiler, FanoutReceiveMarksCorrelateWithAcceptedSourceSequences) {
  (void)profiler::operator_profile_domain();
  ASSERT_TRUE(test::nvtx_emit_marker_capture::begin_correlated_capture());
  struct CaptureCleanup {
    ~CaptureCleanup() { test::nvtx_emit_marker_capture::end_correlated_capture(); }
  } cleanup;
  // Key setup: source.output ==fanout==> left.input, right.input (direct blocking, capacity 1).
  Graph graph;
  (void)graph.add_operator<SourceOperator>("source");
  (void)graph.add_operator<SinkOperator>("left");
  (void)graph.add_operator<SinkOperator>("right");
  SessionFixture fixture;
  fixture.use_direct_blocking_fanout();
  fixture.plan.graph = graph.view();
  auto session = RuntimeChannelSession::create(fixture.plan, fixture.replay);
  ASSERT_TRUE(session) << runtime_error_message(session.error());
  std::array<std::unique_ptr<PortBinding>, 2U> bindings;
  for (std::uint32_t index = 0U; index < bindings.size(); ++index) {
    auto binding =
        (*session)->create_readiness_binding(VertexId{index + 2U},
                                             RuntimePortBindingRequest{
                                                 .plan_generation = fixture.plan.plan_generation,
                                                 .run_generation = 1U,
                                                 .kind = RuntimeEventKind::kInputArrival,
                                                 .source = make_source_id(index + 1U),
                                                 .source_clock = ClockId{1U},
                                                 .reference_clock = ClockId{1U},
                                                 .capacity = 1U,
                                             });
    ASSERT_TRUE(binding) << runtime_error_message(binding.error());
    bindings[index] = std::move(*binding);
  }
  ASSERT_TRUE((*session)->refresh_connections());
  ASSERT_TRUE((*session)->arm());
  for (const std::uint64_t sequence : {1U, 2U}) {
    SCOPED_TRACE(sequence);
    ASSERT_TRUE((*session)->prepare_activation(VertexId{1U}, sequence, {}));
    ASSERT_TRUE(fixture.source.output.emit(static_cast<std::int32_t>(40U + sequence)));
    auto rejected = fixture.source.output.emit(std::int32_t{99});
    ASSERT_FALSE(rejected);
    EXPECT_EQ(rejected.error().code, ErrorCode::kBackpressured);
    ASSERT_TRUE((*session)->retire_activation(VertexId{1U}, sequence, true));
    // Each recipient reads the same accepted sample once, independently of marker ordering.
    for (const std::uint32_t recipient : {2U, 3U}) {
      const PortId port{recipient};
      auto& binding = *bindings[recipient - 2U];
      ASSERT_TRUE(
          binding.poll(TimePoint{static_cast<std::int64_t>(sequence), ClockId{1U}}, nullptr));
      std::array<RuntimeEvent, 1U> events{};
      auto drained = binding.drain(events, nullptr);
      ASSERT_TRUE(drained);
      ASSERT_EQ(*drained, 1U);
      auto sample = (*session)->temporal_sample(port, events.front().source_sequence);
      ASSERT_TRUE(sample) << runtime_error_message(sample.error());
      EXPECT_EQ(sample->source_sequence, sequence);
      const std::array samples{*sample};
      const std::array selection{RuntimeChannelActivationSelection{
          .port = port,
          .selection = {InputState::kSelected, SelectionReason::kNone},
          .samples = samples,
          .destructive = true,
      }};
      ASSERT_TRUE((*session)->prepare_activation(VertexId{recipient}, sequence, selection));
      {
        auto received =
            recipient == 2U ? fixture.sink.input.receive() : fixture.second_sink.input.receive();
        ASSERT_TRUE(received);
        EXPECT_EQ(received->data, static_cast<std::int32_t>(40U + sequence));
        EXPECT_EQ(received->metadata.sequence, sequence);
      }
      ASSERT_TRUE(binding.retire(events.front().source_sequence));
      ASSERT_TRUE((*session)->retire_activation(VertexId{recipient}, sequence, true));
      ASSERT_TRUE((*session)->retire_samples(port, samples));
    }
  }
  (*session)->cancel();
  ASSERT_TRUE((*session)->join());
  const auto markers = test::nvtx_emit_marker_capture::correlated_markers();
  // Key assertion: Two publications produce one emit and two receives each; rejected emits are
  // silent.
  ASSERT_EQ(markers.size(), 6U);
  EXPECT_EQ(markers.front().source_identity, "source.output");
  for (const auto& marker : markers)
    EXPECT_EQ(marker.source_identity, markers.front().source_identity);
  for (const std::uint64_t sequence : {1U, 2U}) {
    for (const std::string label :
         {"source.output:emit", "left.input:receive", "right.input:receive"}) {
      EXPECT_EQ(std::ranges::count_if(markers,
                                      [&](const auto& marker) {
                                        return marker.sequence == sequence && marker.label == label;
                                      }),
                1);
    }
  }
}

}  // namespace
}  // namespace holoscan::detail
