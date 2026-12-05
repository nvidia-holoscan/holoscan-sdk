/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <cuda_runtime_api.h>
#include <array>
#include <chrono>
#include <cstdint>
#include <future>
#include <holoscan/core/domain/tensor.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "compiler/cuda_graph_execution_lowering.hpp"
#include "compiler/execution_plan_state.hpp"
#include "core/source_id_internal.hpp"
#include "runtime/graph_exec.hpp"
#include "runtime/port_binding.hpp"
#include "runtime/runtime_cuda_graph_cleanup.hpp"
#include "runtime/runtime_cuda_graph_region_resources.hpp"
#include "runtime/runtime_cuda_stream_fence.hpp"
#include "runtime/runtime_gpu_resident_notification.hpp"
#include "runtime/scoped_cuda_stream_context.hpp"

namespace holoscan::detail {
namespace {

// REQ: RUNTIME-110
TEST(RuntimeCUDAGraphRegionResources, StandaloneDestructorGuardRetainsOnlyAfterFailedProof) {
  struct Owner {
    unsigned* destructions;
    bool borrowed_session{true};
    explicit Owner(unsigned& value) : destructions(&value) {}
    ~Owner() { ++*destructions; }
  };
  for (const bool proved : {false, true}) {
    unsigned destructions{}, proofs{}, detachments{};
    auto owner = std::make_unique<Owner>(destructions);
    auto* retained = owner.get();
    retain_unproven_cuda_graph_owner(
        owner,
        [&] {
          ++proofs;
          EXPECT_EQ(destructions, 0U);
          EXPECT_TRUE(retained->borrowed_session);
          return proved;
        },
        [&] {
          ++detachments;
          EXPECT_EQ(proofs, 1U);
          retained->borrowed_session = false;
        });
    EXPECT_EQ(proofs, 1U);
    EXPECT_EQ(detachments, proved ? 0U : 1U);
    EXPECT_EQ(destructions, 0U);
    EXPECT_EQ(owner != nullptr, proved);
    if (!proved) {
      EXPECT_FALSE(retained->borrowed_session);
      owner.reset(retained);  // Fake proof is now resolved; reclaim only this test's fake owner.
    }
    owner.reset();
    EXPECT_EQ(destructions, 1U);
  }
}

// REQ: RUNTIME-111
TEST(RuntimeGPUResidentNotification, CompletionAndDeviceErrorWakeBlockedOwner) {
  using namespace std::chrono_literals;
  for (const auto status : {cudaSuccess, cudaErrorLaunchFailure}) {
    auto completion = std::make_shared<RuntimeGPUResidentCompletion>();
    RuntimeWakeState wake;
    RuntimeGPUResidentWakeRegistration registered{completion, wake};
    auto waiter = std::async(std::launch::async, [&] {
      return wake.wait_until_blocking(std::chrono::steady_clock::now() + 5s);
    });
#if defined(__linux__)
    const auto deadline = std::chrono::steady_clock::now() + 2s;
    while (!wake.parked() && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::yield();
    }
    EXPECT_TRUE(wake.parked());
#endif
    EXPECT_EQ(waiter.wait_for(20ms), std::future_status::timeout);
    completion->publish(status);
    EXPECT_EQ(waiter.wait_for(1s), std::future_status::ready);
    EXPECT_TRUE(waiter.get());
    EXPECT_EQ(completion->status.load(std::memory_order_acquire), status);
    EXPECT_FALSE(wake.failed());
  }
}

// REQ: RUNTIME-111
TEST(RuntimeGPUResidentNotification, CompletionBeforeRegistrationRetainsWake) {
  auto completion = std::make_shared<RuntimeGPUResidentCompletion>();
  completion->publish(cudaSuccess);
  RuntimeWakeState wake;
  RuntimeGPUResidentWakeRegistration registered{completion, wake};
  EXPECT_TRUE(wake.wait_until_blocking(std::chrono::steady_clock::now()));
  EXPECT_EQ(completion->status.load(), cudaSuccess);
}

// REQ: RUNTIME-110
TEST(RuntimeGPUResidentNotification, LateCallbackDoesNotBorrowDestroyedSessionWake) {
  auto completion = std::make_shared<RuntimeGPUResidentCompletion>();
  {
    RuntimeWakeState wake;
    auto registration = std::make_unique<RuntimeGPUResidentWakeRegistration>(completion, wake);
    completion->publish(cudaSuccess);
    EXPECT_TRUE(wake.pending());
    registration.reset();
    EXPECT_EQ(completion->wake, nullptr);
  }
  completion->publish(cudaErrorLaunchFailure);
  EXPECT_EQ(completion->status.load(), cudaErrorLaunchFailure);
  EXPECT_EQ(completion->wake, nullptr);
}

// REQ: RUNTIME-110
TEST(RuntimeGPUResidentNotification, CallbackLeaseSurvivesOwnerReleaseAndEndsAtDelivery) {
  auto completion = std::make_shared<RuntimeGPUResidentCompletion>();
  const std::weak_ptr<RuntimeGPUResidentCompletion> observed = completion;
  RuntimeWakeState wake;
  {
    RuntimeGPUResidentWakeRegistration registered{completion, wake};
    completion->callback_lease = completion;
  }
  auto* callback_state = completion.get();
  completion.reset();
  EXPECT_FALSE(observed.expired());
  callback_state->deliver(cudaErrorLaunchFailure);
  EXPECT_TRUE(observed.expired());
  EXPECT_FALSE(wake.pending());
}

// REQ: RUNTIME-110
TEST(RuntimeCUDAGraphRegionResources, BoundedTerminalProofTimesOutAndPreservesNativeErrors) {
  const auto expired = std::chrono::steady_clock::time_point{};
  auto pending = poll_cuda_completion([] { return cudaErrorNotReady; }, expired);
  ASSERT_FALSE(pending);
  EXPECT_EQ(pending.error().code, ErrorCode::kTimeout);
  EXPECT_TRUE(poll_cuda_completion([] { return cudaSuccess; }, expired));
  cudaError_t native{};
  auto failed = poll_cuda_completion([] { return cudaErrorUnknown; }, expired, &native);
  ASSERT_FALSE(failed);
  EXPECT_EQ(failed.error().code, ErrorCode::kFailure);
  EXPECT_EQ(native, cudaErrorUnknown);
}

// REQ: RUNTIME-113
// REQ: RUNTIME-112
TEST(RuntimeCUDAGraphRegionResources, ControllerContextUsesLaunchStreamAndRestoresCaller) {
  struct Probe {
    CUcontext current{};
    CUcontext previous{};
    CUcontext stream_context{};
    bool fail_get{};
    bool fail_push{};
    unsigned pops{};
  };
  static Probe probe;
  const auto get = +[](CUstream, CUcontext* context) {
    *context = probe.stream_context;
    return probe.fail_get ? CUDA_ERROR_INVALID_HANDLE : CUDA_SUCCESS;
  };
  const auto push = +[](CUcontext context) {
    if (probe.fail_push) {
      return CUDA_ERROR_INVALID_CONTEXT;
    }
    probe.previous = probe.current;
    probe.current = context;
    return CUDA_SUCCESS;
  };
  const auto pop = +[](CUcontext* context) {
    *context = probe.current;
    probe.current = probe.previous;
    ++probe.pops;
    return CUDA_SUCCESS;
  };
  const auto primary = reinterpret_cast<CUcontext>(1U);
  const auto green = reinterpret_cast<CUcontext>(2U);
  for (unsigned failure = 0; failure < 3; ++failure) {
    probe = {.current = primary,
             .stream_context = green,
             .fail_get = failure == 1,
             .fail_push = failure == 2};
    {
      ScopedCUDAStreamContext context;
      auto selected = context.select(reinterpret_cast<cudaStream_t>(3U), get, push, pop);
      EXPECT_EQ(bool(selected), failure == 0);
      if (!selected) {
        EXPECT_NE(selected.error().message.find("context selection"), std::string::npos);
        EXPECT_NE(selected.error().message.find("CUDA driver status"), std::string::npos);
      }
      EXPECT_EQ(probe.current, failure == 0 ? green : primary);
    }
    EXPECT_EQ(probe.current, primary);
    EXPECT_EQ(probe.pops, failure == 0 ? 1U : 0U);
  }
}

// REQ: RUNTIME-110
TEST(RuntimeCUDAGraphRegionResources, TerminalFenceStopsAllBeforeFailedReadinessRetirement) {
  std::array<bool, 2U> stopped{};
  unsigned fenced{};
  std::optional<Error> secondary;
  const auto result = terminal_cuda_graph_fence(
      [&] { stopped.fill(true); },
      [&]() -> expected<void, Error> {
        EXPECT_TRUE(stopped[0] && stopped[1]);
        return make_unexpected(Error{ErrorCode::kNotReady, "readiness retirement failed"});
      },
      [&]() -> expected<void, Error> {
        EXPECT_TRUE(stopped[0] && stopped[1]);
        ++fenced;
        return make_unexpected(Error{ErrorCode::kTimeout, "graph fence failed"});
      },
      &secondary);
  ASSERT_FALSE(result);
  EXPECT_EQ(result.error().code, ErrorCode::kNotReady);
  EXPECT_EQ(result.error().message, "readiness retirement failed");
  EXPECT_EQ(fenced, 1U);
  ASSERT_TRUE(secondary);
  EXPECT_EQ(secondary->code, ErrorCode::kTimeout);
  EXPECT_EQ(secondary->message, "graph fence failed");
}

// REQ: RUNTIME-110
TEST(RuntimeCUDAGraphRegionResources, TerminalFenceAttemptsEveryRegionAfterFirstFailure) {
  struct Member {
    VertexId vertex;
  };
  struct Region {
    bool gpu_resident{true};
    bool submitted_work{true};
    std::vector<Member*> members;
    unsigned fences{};
  };
  std::array<Region, 3U> regions{};
  const auto result = quiesce_cuda_graph_regions(
      regions, std::nullopt, [&](Region& region) -> expected<void, Error> {
        ++region.fences;
        if (&region == &regions[0]) {
          return make_unexpected(Error{ErrorCode::kTimeout, "first device"});
        }
        if (&region == &regions[1]) {
          return make_unexpected(Error{ErrorCode::kFailure, "second device"});
        }
        return {};
      });
  ASSERT_FALSE(result);
  EXPECT_EQ(result.error().message, "first device");
  EXPECT_EQ(result.error().code, ErrorCode::kTimeout);
  for (const auto& region : regions) {
    EXPECT_EQ(region.fences, 1U);
  }
  EXPECT_TRUE(regions[0].submitted_work);
  EXPECT_TRUE(regions[1].submitted_work);
  EXPECT_FALSE(regions[2].submitted_work);
}

// REQ: RUNTIME-110
TEST(RuntimeCUDAGraphRegionResources, UnrelatedCleanupKeepsGPUResidentGraphRunning) {
  struct Member {
    VertexId vertex;
  };
  struct FakeRegion {
    bool gpu_resident;
    bool submitted_work{true};
    std::vector<Member*> members;
    unsigned stop_requests{};
    unsigned synchronizations{};
  };
  Member camera{VertexId{1U}}, sink{VertexId{2U}}, ordinary{VertexId{3U}}, peer{VertexId{4U}};
  std::array<FakeRegion, 3U> regions{FakeRegion{true, true, {&camera, &sink}},
                                     FakeRegion{false, true, {&ordinary}},
                                     FakeRegion{false, true, {&peer}}};
  auto fence = [](FakeRegion& region) -> expected<void, Error> {
    if (region.gpu_resident) {
      ++region.stop_requests;
    }
    ++region.synchronizations;
    return {};
  };
  // Execute the production region-selection algorithm with fake native fences. Restarting the
  // ordinary owner must neither stop nor synchronize the independent persistent graph.
  ASSERT_TRUE(quiesce_cuda_graph_regions(regions, ordinary.vertex, fence));
  EXPECT_EQ(regions[0].stop_requests, 0U);
  EXPECT_EQ(regions[0].synchronizations, 0U);
  EXPECT_TRUE(regions[0].submitted_work);
  EXPECT_EQ(regions[1].synchronizations, 1U);
  EXPECT_FALSE(regions[1].submitted_work);
  EXPECT_EQ(regions[2].synchronizations, 1U);  // Preserve host cross-partition dependency fences.
  ASSERT_TRUE(quiesce_cuda_graph_regions(regions, ordinary.vertex, fence));
  EXPECT_EQ(regions[0].stop_requests, 0U);
  // Terminal teardown must stop the graph; cleanup for either captured member also owns it.
  for (auto owner :
       {std::optional<VertexId>{}, std::optional{camera.vertex}, std::optional{sink.vertex}}) {
    regions[0].submitted_work = true;
    ASSERT_TRUE(quiesce_cuda_graph_regions(regions, owner, fence));
    EXPECT_FALSE(regions[0].submitted_work);
  }
  EXPECT_EQ(regions[0].stop_requests, 3U);
}

// REQ: RUNTIME-110
TEST(RuntimeCUDAGraphRegionResources, FailedCleanupRetainsSubmittedOwnerForQuarantine) {
  struct Member {
    VertexId vertex;
  };
  struct FakeRegion {
    bool gpu_resident{true};
    bool submitted_work{true};
    std::vector<Member*> members;
  };
  Member member{VertexId{1U}};
  std::array<FakeRegion, 1U> regions{FakeRegion{true, true, {&member}}};
  const auto result =
      quiesce_cuda_graph_regions(regions, member.vertex, [](FakeRegion&) -> expected<void, Error> {
        return make_unexpected(Error{ErrorCode::kFailure});
      });
  ASSERT_FALSE(result);
  EXPECT_EQ(result.error().code, ErrorCode::kFailure);
  EXPECT_TRUE(regions[0].submitted_work);
}

[[nodiscard]] cudaStream_t stream_handle(std::uintptr_t value) noexcept {
  return reinterpret_cast<cudaStream_t>(value);
}

[[nodiscard]] ExecutionPlanState two_member_region_plan() {
  ExecutionPlanState plan;
  plan.cuda_graph_capture_plans.push_back(CUDAGraphCapturePlanRecord{
      .graph = GraphId{1U},
      .region = RegionId{1U},
      .members = {{.operator_ref = OperatorRef{.id = 1U, .plan_generation = 1U},
                   .vertex = VertexId{1U}},
                  {.operator_ref = OperatorRef{.id = 2U, .plan_generation = 1U},
                   .vertex = VertexId{2U}}},
  });
  plan.cuda_graph_execution_regions.push_back(CUDAGraphExecutionRegionPlanRecord{
      .graph = GraphId{1U},
      .region = RegionId{1U},
      .fused_operator = VertexId{1U},
      .partition = ExecutionPartitionId{1U},
      .execution_lane = 0U,
      .process_group = ProcessGroupId{1U},
      .device = DeviceId{0},
      .stream_id = "partition-1-device-0",
  });
  plan.cuda_compute_streams.push_back(CudaComputeStreamPlanRecord{
      .process_group = ProcessGroupId{1U},
      .device = DeviceId{0},
      .partition = ExecutionPartitionId{1U},
      .stream_id = "partition-1-device-0",
  });
  return plan;
}

[[nodiscard]] std::vector<RuntimeOperatorInstance> two_member_region_operators() {
  std::vector<RuntimeOperatorInstance> operators(2U);
  for (std::size_t index = 0U; index < operators.size(); ++index) {
    operators[index].vertex = VertexId{index + 1U};
    operators[index].partition = ExecutionPartitionId{1U};
    operators[index].execution_lane = 0U;
    operators[index].compute_stream = stream_handle(1U);
    operators[index].compute_device = DeviceId{0};
  }
  return operators;
}

// A descriptor source with one retained witness; no CUDA work or native descriptor access is
// needed to exercise the production output decorator's ownership and forwarding decisions.
class DescriptorReadiness final : public PortBinding {
 public:
  int descriptor{42};
  unsigned polls{};
  unsigned drains{};
  unsigned retires{};
  bool pending{true};
  bool failed{};
  expected<void, Error> poll(TimePoint, ReadinessErrorOrigin* origin) noexcept override {
    ++polls;
    if (failed) {
      if (origin != nullptr)
        *origin = ReadinessErrorOrigin::kTerminalFailure;
      return make_unexpected(Error{ErrorCode::kProtocolError});
    }
    return {};
  }
  bool uses_native_descriptor_wait() const noexcept override { return true; }
  int wait_descriptor() const noexcept override { return descriptor; }
  NativeReadinessWaitIdentity native_wait_identity() const noexcept override {
    return {descriptor, 1U, 1U, 1U};
  }
  SourceId source() const noexcept override { return make_source_id(1U); }
  expected<std::size_t, Error> drain(std::span<RuntimeEvent> events,
                                     ReadinessErrorOrigin* origin) noexcept override {
    ++drains;
    if (failed) {
      if (origin != nullptr)
        *origin = ReadinessErrorOrigin::kTerminalFailure;
      return make_unexpected(Error{ErrorCode::kProtocolError});
    }
    if (!pending || events.empty())
      return 0U;
    events.front() = RuntimeEvent{.source = source(), .source_sequence = 1U};
    pending = false;
    return 1U;
  }
  expected<void, Error> retire(std::uint64_t) noexcept override {
    ++retires;
    return {};
  }
  std::size_t capacity() const noexcept override { return 1U; }
  bool closed() const noexcept override { return false; }
  bool progress_announced() const noexcept override { return true; }
};

// REQ: RUNTIME-106
// REQ: RUNTIME-104
// REQ: OPERATOR-081
TEST(RuntimeCUDAGraphRegionResources, ForwardsDescriptorOnlyWhileOutputAndCreditAreAvailable) {
  auto plan = two_member_region_plan();
  auto operators = two_member_region_operators();
  Output<Tensor> output;
  operators.front().replay_spec = std::make_unique<OperatorSpec>();
  operators.front().replay_spec->output(output, "output");
  const TemporalTriggerPlanRecord trigger{.readiness_source = make_source_id(1U)};
  operators.front().temporal_trigger = &trigger;
  plan.ports.push_back(PortPlanRecord{.id = PortId{1U},
                                      .owner = VertexId{1U},
                                      .direction = PortDirection::kOutput,
                                      .local_name = "output"});
  auto& region = plan.cuda_graph_execution_regions.front();
  region.egress.emplace();
  region.buffers.push_back(
      CUDAGraphCaptureBufferPlanRecord{.kind = CUDAGraphCaptureBufferKind::kEgress,
                                       .source_port = PortId{1U},
                                       .bounds = {.max_rank = 1U, .max_byte_span = 1U},
                                       .active_slot_count = 1U,
                                       .aggregate_byte_capacity = 1U,
                                       .memory_kind = MemoryKind::kHost,
                                       .fixed_allocation_id = "fixed-output"});
  struct Pool {
    char storage{};
    bool available{true};
    bool failed{};
  } pool;
  const RuntimeCUDAGraphTensorPoolBinding pools{
      .state = &pool,
      .fixed_output_address = [](void* state,
                                 PortId) noexcept -> expected<RuntimeFixedTensorAddress, Error> {
        return RuntimeFixedTensorAddress{.data = &static_cast<Pool*>(state)->storage,
                                         .capacity = 1U,
                                         .memory_kind = MemoryKind::kHost};
      },
      .fixed_output_available = [](void* state, PortId) noexcept -> expected<bool, Error> {
        if (static_cast<Pool*>(state)->failed)
          return make_unexpected(Error{ErrorCode::kProtocolError});
        return static_cast<Pool*>(state)->available;
      },
      .restore_output_binding = [](void*, PortId) noexcept { return true; }};
  const RuntimeCUDAGraphChannelBindings channels{
      .state = &pool, .restore_output = [](void*, PortId) noexcept { return true; }};
  auto resources =
      RuntimeCUDAGraphRegionResources::create(plan, operators, pools, ProcessGroupId{1U}, channels);
  ASSERT_TRUE(resources) << resources.error().message;
  auto original = std::make_unique<DescriptorReadiness>();
  auto* source = original.get();
  std::vector<std::unique_ptr<PortBinding>> bindings;
  bindings.push_back(std::move(original));
  ASSERT_TRUE((*resources)->bind_output_readiness(bindings));
  auto& gated = *bindings.front();
  EXPECT_TRUE(gated.uses_native_descriptor_wait());
  EXPECT_EQ(gated.wait_descriptor(), 42);
  EXPECT_TRUE(gated.native_wait_identity().reusable());
  // The decorator must retain bounded fallback discovery of a silently released egress slot.
  EXPECT_FALSE(gated.progress_announced());
  pool.available = false;
  std::array<RuntimeEvent, 1> events;
  ASSERT_EQ(gated.drain(events, nullptr).value(), 0U);
  EXPECT_EQ(source->drains, 0U);
  EXPECT_TRUE(gated.uses_native_descriptor_wait());
  EXPECT_EQ(gated.wait_descriptor(), -1);
  EXPECT_FALSE(gated.native_wait_identity().reusable());
  pool.available = true;
  ASSERT_EQ(gated.drain(events, nullptr).value(), 1U);
  EXPECT_TRUE(gated.uses_native_descriptor_wait());
  EXPECT_EQ(gated.wait_descriptor(), -1);
  EXPECT_FALSE(gated.native_wait_identity().reusable());
  ASSERT_TRUE(gated.retire(events.front().source_sequence));
  EXPECT_EQ(source->retires, 1U);
  EXPECT_TRUE(gated.uses_native_descriptor_wait());
  EXPECT_EQ(gated.wait_descriptor(), 42);
  EXPECT_TRUE(gated.native_wait_identity().reusable());
  source->descriptor = 43;
  EXPECT_EQ(gated.wait_descriptor(), 43);
  // The decorator forwards each actual binding failure origin, including both poll variants.
  source->failed = true;
  ReadinessErrorOrigin origin{ReadinessErrorOrigin::kOperation};
  EXPECT_FALSE(gated.poll(TimePoint{}, &origin));
  EXPECT_EQ(origin, ReadinessErrorOrigin::kTerminalFailure);
  origin = ReadinessErrorOrigin::kOperation;
  EXPECT_FALSE(gated.poll_blocking(TimePoint{}, &origin));
  EXPECT_EQ(origin, ReadinessErrorOrigin::kTerminalFailure);
  origin = ReadinessErrorOrigin::kOperation;
  EXPECT_FALSE(gated.poll_after_contention(TimePoint{}, &origin));
  EXPECT_EQ(origin, ReadinessErrorOrigin::kTerminalFailure);
  origin = ReadinessErrorOrigin::kOperation;
  EXPECT_FALSE(gated.drain(events, &origin));
  EXPECT_EQ(origin, ReadinessErrorOrigin::kTerminalFailure);
  // A decorator-owned failure stays independent even when the wrapped source is terminal.
  pool.failed = true;
  origin = ReadinessErrorOrigin::kOperation;
  const auto output_failure = gated.drain(events, &origin);
  ASSERT_FALSE(output_failure);
  EXPECT_EQ(output_failure.error().code, ErrorCode::kProtocolError);
  EXPECT_EQ(origin, ReadinessErrorOrigin::kOperation);
}

// REQ: RUNTIME-059
TEST(RuntimeCUDAGraphRegionResources, JoinsCaptureAndExecutionPlansToRuntimeOperators) {
  auto plan = two_member_region_plan();
  auto operators = two_member_region_operators();

  auto resources = RuntimeCUDAGraphRegionResources::create(plan, operators, ProcessGroupId{1U});

  ASSERT_TRUE(resources) << resources.error().message;
  EXPECT_EQ((*resources)->size(), 1U);
  EXPECT_NE(operators.front().fused_cuda_graph_operator, nullptr);
  EXPECT_EQ(operators.back().fused_cuda_graph_operator, nullptr);
}

// REQ: RUNTIME-059
TEST(RuntimeCUDAGraphRegionResources, RemovesFusedOperatorBindingBeforeResourceDestruction) {
  auto plan = two_member_region_plan();
  auto operators = two_member_region_operators();
  {
    auto resources = RuntimeCUDAGraphRegionResources::create(plan, operators, ProcessGroupId{1U});
    ASSERT_TRUE(resources) << resources.error().message;
    ASSERT_NE(operators.front().fused_cuda_graph_operator, nullptr);
  }

  EXPECT_EQ(operators.front().fused_cuda_graph_operator, nullptr);
}

// REQ: RUNTIME-059
TEST(RuntimeCUDAGraphRegionResources, DetachRemovesOperatorBackReferencesBeforeStorageRelease) {
  auto plan = two_member_region_plan();
  auto operators = two_member_region_operators();
  auto resources = RuntimeCUDAGraphRegionResources::create(plan, operators, ProcessGroupId{1U});
  ASSERT_TRUE(resources) << resources.error().message;
  ASSERT_NE(operators.front().fused_cuda_graph_operator, nullptr);

  (*resources)->detach_session_state();

  EXPECT_EQ(operators.front().fused_cuda_graph_operator, nullptr);
  operators.clear();
  operators.shrink_to_fit();
  resources->reset();
}

// REQ: RUNTIME-059
TEST(RuntimeCUDAGraphRegionResources, IgnoresRegionsOwnedByAnotherProcessGroup) {
  auto plan = two_member_region_plan();
  auto operators = two_member_region_operators();

  auto resources = RuntimeCUDAGraphRegionResources::create(plan, operators, ProcessGroupId{2U});

  ASSERT_TRUE(resources) << resources.error().message;
  EXPECT_EQ((*resources)->size(), 0U);
}

// REQ: RUNTIME-059
TEST(RuntimeCUDAGraphRegionResources, RejectsExecutionRegionWithoutOneCapturePlan) {
  auto plan = two_member_region_plan();
  plan.cuda_graph_capture_plans.clear();
  auto operators = two_member_region_operators();

  auto resources = RuntimeCUDAGraphRegionResources::create(plan, operators, ProcessGroupId{1U});

  ASSERT_FALSE(resources);
  EXPECT_EQ(resources.error().message, "CUDA_GRAPH_RUNTIME_PLAN_INVALID");
}

// REQ: RUNTIME-059
TEST(RuntimeCUDAGraphRegionResources, RejectsSourcePlacementThatDiffersFromExecutionPlan) {
  auto plan = two_member_region_plan();
  auto operators = two_member_region_operators();
  operators.front().partition = ExecutionPartitionId{2U};

  auto resources = RuntimeCUDAGraphRegionResources::create(plan, operators, ProcessGroupId{1U});

  ASSERT_FALSE(resources);
  EXPECT_EQ(resources.error().message, "CUDA_GRAPH_RUNTIME_STREAM_MISMATCH");
}

// REQ: RUNTIME-059
TEST(RuntimeCUDAGraphRegionResources, IgnoresOriginalMemberStreamDuringPrivateStreamCapture) {
  auto plan = two_member_region_plan();
  auto operators = two_member_region_operators();
  operators.back().compute_stream = stream_handle(2U);
  operators.back().compute_device = {};

  auto resources = RuntimeCUDAGraphRegionResources::create(plan, operators, ProcessGroupId{1U});

  ASSERT_TRUE(resources) << resources.error().message;
  EXPECT_EQ((*resources)->size(), 1U);
}

// REQ: RUNTIME-059
TEST(RuntimeCUDAGraphRegionResources, RejectsMissingSelectedStreamPlan) {
  auto plan = two_member_region_plan();
  plan.cuda_compute_streams.clear();
  auto operators = two_member_region_operators();

  auto resources = RuntimeCUDAGraphRegionResources::create(plan, operators, ProcessGroupId{1U});

  ASSERT_FALSE(resources);
  EXPECT_EQ(resources.error().message, "CUDA_GRAPH_RUNTIME_STREAM_MISMATCH");
}

// REQ: RUNTIME-059
TEST(RuntimeCUDAGraphRegionResources, RejectsGreenContextThatDiffersFromSelectedStream) {
  auto plan = two_member_region_plan();
  plan.cuda_graph_execution_regions.front().green_context_id = "green-1";
  auto operators = two_member_region_operators();

  auto resources = RuntimeCUDAGraphRegionResources::create(plan, operators, ProcessGroupId{1U});

  ASSERT_FALSE(resources);
  EXPECT_EQ(resources.error().message, "CUDA_GRAPH_RUNTIME_STREAM_MISMATCH");
}

// REQ: RUNTIME-059
TEST(RuntimeCUDAGraphRegionResources, RejectsMutableCaptureMemberStateAtRuntime) {
  auto plan = two_member_region_plan();
  auto operators = two_member_region_operators();
  operators.back().runtime_parameter_updates_enabled = true;

  auto resources = RuntimeCUDAGraphRegionResources::create(plan, operators, ProcessGroupId{1U});

  ASSERT_FALSE(resources);
  EXPECT_EQ(resources.error().message, "CUDA_GRAPH_CAPTURE_STATE_MUTABLE");
}

// REQ: RUNTIME-059
TEST(RuntimeCUDAGraphRegionResources, RejectsLifecycleParameterUpdatesAtRuntime) {
  auto plan = two_member_region_plan();
  auto operators = two_member_region_operators();
  operators.back().lifecycle_parameter_updates_enabled = true;

  auto resources = RuntimeCUDAGraphRegionResources::create(plan, operators, ProcessGroupId{1U});

  ASSERT_FALSE(resources);
  EXPECT_EQ(resources.error().message, "CUDA_GRAPH_CAPTURE_STATE_MUTABLE");
}

// REQ: RUNTIME-059
TEST(RuntimeCUDAGraphRegionResources, RejectsCapturedMemberInLifecycleRestartClosure) {
  auto plan = two_member_region_plan();
  const OperatorRef target{.id = 3U, .plan_generation = 1U};
  plan.lifecycle_restart_targets.push_back(LifecycleRestartTargetPlanRecord{
      .target = target,
      .disposition = LifecycleRestartTargetDisposition::kAdmitted,
  });
  plan.lifecycle_restart_closures.push_back(LifecycleRestartClosurePlanRecord{
      .target = target,
      .closure = {target, plan.cuda_graph_capture_plans.front().members.back().operator_ref},
  });
  auto operators = two_member_region_operators();

  auto resources = RuntimeCUDAGraphRegionResources::create(plan, operators, ProcessGroupId{1U});

  ASSERT_FALSE(resources);
  EXPECT_EQ(resources.error().message, "CUDA_GRAPH_CAPTURE_STATE_MUTABLE");
}

// REQ: RUNTIME-059
TEST(RuntimeCUDAGraphRegionResources, RejectsTwoExecutionRegionsWithTheSameFusedOperator) {
  auto plan = two_member_region_plan();
  plan.cuda_graph_capture_plans.push_back(CUDAGraphCapturePlanRecord{
      .graph = GraphId{1U},
      .region = RegionId{2U},
      .members = {{.vertex = VertexId{1U}}},
  });
  auto duplicate = plan.cuda_graph_execution_regions.front();
  duplicate.region = RegionId{2U};
  plan.cuda_graph_execution_regions.push_back(std::move(duplicate));
  auto operators = two_member_region_operators();

  auto resources = RuntimeCUDAGraphRegionResources::create(plan, operators, ProcessGroupId{1U});

  ASSERT_FALSE(resources);
  EXPECT_EQ(resources.error().message, "CUDA_GRAPH_RUNTIME_PLAN_INVALID");
}

// REQ: RUNTIME-059
TEST(RuntimeCUDAGraphRegionResources, RejectsExecutionEgressWithoutTensorBuffer) {
  constexpr SourceId kRegionSource = make_source_id(11U);
  auto plan = two_member_region_plan();
  plan.cuda_graph_execution_regions.front().egress = CUDAGraphCaptureEdgeRecord{};
  auto operators = two_member_region_operators();
  const TemporalTriggerPlanRecord trigger{.readiness_source = kRegionSource};
  operators.front().temporal_trigger = &trigger;
  auto resources = RuntimeCUDAGraphRegionResources::create(plan, operators, ProcessGroupId{1U});

  ASSERT_FALSE(resources);
  EXPECT_EQ(resources.error().message, "CUDA_GRAPH_RUNTIME_PLAN_INVALID");
}

ExecutionPlanState gpu_resident_two_member_region_plan() {
  auto plan = two_member_region_plan();
  auto& capture = plan.cuda_graph_capture_plans.front();
  plan.cuda_graph_execution_regions.front().gpu_resident = true;
  capture.internal_edges.push_back({.edge = EdgeId{1U},
                                    .source = VertexId{1U},
                                    .source_port = PortId{1U},
                                    .target = VertexId{2U},
                                    .target_port = PortId{2U}});
  plan.ports = {{.id = PortId{1U}, .owner = VertexId{1U}, .direction = PortDirection::kOutput},
                {.id = PortId{2U}, .owner = VertexId{2U}, .direction = PortDirection::kInput}};
  const auto source = capture.members.front().operator_ref;
  const auto sink = capture.members.back().operator_ref;
  capture.contracts = {
      {.owner = source, .trigger = TemporalRecordTriggerKind::kCondition},
      {.owner = sink, .trigger = TemporalRecordTriggerKind::kEach, .trigger_input = PortId{2U}}};
  plan.temporal_triggers = {
      {.owner = source, .kind = TemporalRecordTriggerKind::kCondition},
      {.owner = sink, .kind = TemporalRecordTriggerKind::kEach, .trigger_input = PortId{2U}}};
  plan.readiness.push_back({.owner = VertexId{1U},
                            .kind = ReadinessSourceKind::kCondition,
                            .referenced = true,
                            .condition = ConditionRecord{.firing = ConditionFiring::kLevelTriggered,
                                                         .cuda_kernel = true}});
  plan.payload_edges.push_back({.source = PortId{1U},
                                .target = PortId{2U},
                                .queue_depth = 1U,
                                .max_inflight_samples = 1U,
                                .producer_max_emits_per_compute = 1U,
                                .fanout = 1U});
  return plan;
}

// REQ: RUNTIME-110
TEST(RuntimeCUDAGraphRegionResources, GPUResidentRuntimeRejectsEveryMemberRestartBeforeNativeWork) {
  for (unsigned member = 0; member < 2; ++member) {
    auto plan = gpu_resident_two_member_region_plan();
    const auto owner = plan.cuda_graph_capture_plans.front().members[member].operator_ref;
    plan.lifecycle_restart_targets.push_back(
        {.target = owner, .disposition = LifecycleRestartTargetDisposition::kAdmitted});
    plan.lifecycle_restart_closures.push_back({.target = owner, .closure = {owner}});
    auto operators = two_member_region_operators();
    const auto rejected =
        RuntimeCUDAGraphRegionResources::create(plan, operators, ProcessGroupId{1U});
    ASSERT_FALSE(rejected);
    EXPECT_EQ(rejected.error().message, "CUDA_GRAPH_CAPTURE_STATE_MUTABLE");
    for (const auto& instance : operators) {
      EXPECT_EQ(instance.fused_cuda_graph_operator, nullptr);
      EXPECT_EQ(instance.gpu_resident_graph, nullptr);
    }
  }
}

// REQ: RUNTIME-110
TEST(RuntimeCUDAGraphRegionResources, GPUResidentRejectsHostPoliciesBeforeNativeAllocation) {
  constexpr std::array<std::string_view, 13> reasons{"max_start_delay",
                                                     "host_scheduled_trigger",
                                                     "input_selector",
                                                     "missing_input_policy",
                                                     "cuda_level_condition_only",
                                                     "single_slot_blocking_connection_only",
                                                     "single_slot_blocking_connection_only",
                                                     "output_history",
                                                     "host_temporal_state",
                                                     "host_temporal_state",
                                                     "non_source_completion",
                                                     "max_start_delay_or_on_violation",
                                                     "capture_trigger_mismatch"};
  for (unsigned policy = 0; policy < reasons.size(); ++policy) {
    SCOPED_TRACE(policy);
    auto plan = gpu_resident_two_member_region_plan();
    auto& capture = plan.cuda_graph_capture_plans.front();
    const auto source = capture.members.front().operator_ref;
    const auto sink = capture.members.back().operator_ref;
    ASSERT_FALSE(gpu_resident_policy_violation(plan, capture));
    switch (policy) {
      case 0:
        plan.max_start_delays.push_back({.owner = sink});
        break;
      case 1:
        plan.temporal_triggers.back().kind = TemporalRecordTriggerKind::kWindow;
        break;
      case 2:
        plan.input_selections.push_back({.input = PortId{2U}});
        break;
      case 3:
        plan.missing_aggregates.push_back(
            {.owner = sink, .inputs = {MissingAggregateInputPlanRecord{}}});
        break;
      case 4:
        plan.readiness.front().condition->options.invocation_budget = std::chrono::milliseconds{1};
        break;
      case 5:
        plan.payload_edges.front().cache_capacity = 1U;
        break;
      case 6:
        plan.payload_edges.front().queue_policy = QueuePolicy::kDropOldest;
        break;
      case 7:
        plan.ports.front().late_joiner_history_depth = 1U;
        break;
      case 8:
        plan.clock_triggers.push_back({.owner = source});
        break;
      case 9:
        plan.predicate_triggers.push_back({.owner = sink});
        break;
      case 10:
        plan.operator_completion_rules.push_back({.owner = sink});
        break;
      case 11:
        plan.temporal_triggers.front().violation = OnViolation::kSafeDefault;
        break;
      case 12:
        capture.contracts.back().trigger = TemporalRecordTriggerKind::kClock;
        break;
    }
    // An empty instance inventory would fail a later binding check. The policy-specific error
    // proves startup rejects the unsupported behavior before touching any native CUDA resource.
    const auto resources = RuntimeCUDAGraphRegionResources::create(plan, {}, ProcessGroupId{1U});
    ASSERT_FALSE(resources);
    EXPECT_EQ(resources.error().code, ErrorCode::kIncompatible);
    EXPECT_EQ(resources.error().message, reasons[policy]);
  }
}

}  // namespace
}  // namespace holoscan::detail
