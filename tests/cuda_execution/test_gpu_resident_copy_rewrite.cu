// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gpu_resident_graph_test_support.cuh"
#include "runtime/runtime_cuda_execution_resources.hpp"
#include "runtime/runtime_gpu_resident_body.hpp"

namespace holoscan::detail {
namespace {
// Reuse the native controller fixture for copy policy, rewrite, and fallback checks.
// Representative test: CopyDefectDriverReplacesNestedDeviceCopyAndPreservesOrder.
class GPUResidentCopyRewriteTest : public GPUResidentGraphTest {};

__device__ unsigned copy_checks;
__global__ void check_copied_word(const unsigned* word, unsigned expected) {
  if (*word == expected) {
    ++copy_checks;
  }
}

// Own the device words and graph for copy admission, rewrite, and fallback tests.
// Representative test: CopyDefectDriverReplacesNestedDeviceCopyAndPreservesOrder.
struct DeviceCopyBody {
  unsigned* words{};
  cudaGraph_t graph{};
  ~DeviceCopyBody() {
    if (graph) {
      static_cast<void>(cudaGraphDestroy(graph));
    }
    if (words) {
      static_cast<void>(cudaFree(words));
    }
  }
  // Allocate the device words and create the empty graph.
  cudaError_t create(std::size_t word_count) {
    if (const auto status =
            cudaMalloc(reinterpret_cast<void**>(&words), word_count * sizeof(unsigned));
        status != cudaSuccess) {
      return status;
    }
    return cudaGraphCreate(&graph, 0U);
  }
  // Add a device copy of word 0 to word 1, after the dependency when one is given.
  cudaError_t add_word_copy(cudaGraphNode_t* node, const cudaGraphNode_t* dependency = nullptr) {
    return cudaGraphAddMemcpyNode1D(node,
                                    graph,
                                    dependency,
                                    dependency ? 1U : 0U,
                                    words + 1,
                                    words,
                                    sizeof(unsigned),
                                    cudaMemcpyDeviceToDevice);
  }
};

// Count copy nodes to prove clone rewriting preserves the original captured graph.
// Representative test: CopyReplacementFailureSelectsHostFallbackAndLeavesNoDeviceClaim.
cudaError_t count_copy_nodes(cudaGraph_t graph, std::size_t& copies) {
  std::size_t count{};
  if (const auto status = cudaGraphGetNodes(graph, nullptr, &count); status != cudaSuccess) {
    return status;
  }
  std::vector<cudaGraphNode_t> nodes(count);
  if (const auto status = cudaGraphGetNodes(graph, nodes.data(), &count); status != cudaSuccess) {
    return status;
  }
  for (const auto node : nodes) {
    cudaGraphNodeType type{};
    if (const auto status = cudaGraphNodeGetType(node, &type); status != cudaSuccess) {
      return status;
    }
    if (type == cudaGraphNodeTypeMemcpy) {
      ++copies;
    } else if (type == cudaGraphNodeTypeGraph) {
      cudaGraph_t child{};
      if (const auto status = cudaGraphChildGraphNodeGetGraph(node, &child);
          status != cudaSuccess) {
        return status;
      }
      if (const auto status = count_copy_nodes(child, copies); status != cudaSuccess) {
        return status;
      }
    }
  }
  return cudaSuccess;
}

// Key setup: device copies at zero, one, and two child-graph levels. Even a direct copy
// becomes nested when the runtime wraps the captured body beneath its conditional nodes.
//
// conditional --> captured body --> [child --> child -->] memcpy
// REQ: RUNTIME-113
TEST_F(GPUResidentCopyRewriteTest, DeviceCopyValidationSupportsAllDriverPolicies) {
  // Own the graph templates and device storage through each admission attempt.
  struct Storage {
    void* data{};
    std::array<cudaGraph_t, 3U> graphs{};
    ~Storage() {
      for (const auto graph : graphs) {
        if (graph) {
          static_cast<void>(cudaGraphDestroy(graph));
        }
      }
      if (data) {
        static_cast<void>(cudaFree(data));
      }
    }
  };
  for (std::size_t depth = 0U; depth < 3U; ++depth) {
    SCOPED_TRACE(depth);
    Storage storage;
    ASSERT_EQ(cudaMalloc(&storage.data, 2U * sizeof(unsigned)), cudaSuccess);
    for (std::size_t level = 0U; level <= depth; ++level) {
      ASSERT_EQ(cudaGraphCreate(&storage.graphs[level], 0U), cudaSuccess);
    }
    cudaGraphNode_t node{};
    ASSERT_EQ(cudaGraphAddMemcpyNode1D(&node,
                                       storage.graphs[depth],
                                       nullptr,
                                       0U,
                                       static_cast<unsigned*>(storage.data) + 1,
                                       storage.data,
                                       sizeof(unsigned),
                                       cudaMemcpyDeviceToDevice),
              cudaSuccess);
    for (std::size_t level = depth; level > 0U; --level) {
      ASSERT_EQ(cudaGraphAddChildGraphNode(
                    &node, storage.graphs[level - 1U], nullptr, 0U, storage.graphs[level]),
                cudaSuccess);
    }
    for (const auto policy : {GPUResidentCopyPolicy::kNative, GPUResidentCopyPolicy::kRewrite}) {
      auto result = validate_gpu_resident_body(
          storage.graphs[0], policy, 0, {.release = "615.42", .cuda_api_version = 13040});
      EXPECT_TRUE(result) << result.error().message;
    }
    auto result = validate_gpu_resident_body(storage.graphs[0],
                                             GPUResidentCopyPolicy::kHostReplay,
                                             0,
                                             {.release = "unknown", .cuda_api_version = 0});
    // Key assertion: unknown capabilities reject every nesting level before instantiation.
    ASSERT_FALSE(result);
    EXPECT_EQ(result.error().code, ErrorCode::kNotSupported);
    EXPECT_NE(result.error().message.find("conditional body memcpy"), std::string::npos);
    EXPECT_NE(result.error().message.find("host replay"), std::string::npos);
    EXPECT_NE(result.error().message.find("NVIDIA driver release: unknown"), std::string::npos);
    EXPECT_NE(result.error().message.find("CUDA driver API version: 0"), std::string::npos);
  }
  // Rejected graphs leave the device available to a compatible GPU-resident controller.
  create(1U);
}

// Graph topology: conditional --> captured body --> child(empty --> memset --> copy --> check).
// REQ: RUNTIME-113
TEST_F(GPUResidentCopyRewriteTest, CopyDefectDriverReplacesNestedDeviceCopyAndPreservesOrder) {
  // Establish hardware/controller prerequisites using a body with no copies. An unexpected
  // fallback from the replacement below must fail, rather than mark the positive test skipped.
  create(1U);
  if (!owner) {
    return;
  }
  owner.reset();
  constexpr unsigned kMarker = 0x11111111U;
  DeviceCopyBody storage;
  ASSERT_EQ(storage.create(2U), cudaSuccess);
  const std::array<unsigned, 2U> initial{0xA5A5A5A5U, 0x5A5A5A5AU};
  ASSERT_EQ(cudaMemcpy(storage.words, initial.data(), sizeof(initial), cudaMemcpyHostToDevice),
            cudaSuccess);
  unsigned zero{};
  ASSERT_EQ(cudaMemcpyToSymbol(copy_checks, &zero, sizeof(zero)), cudaSuccess);
  // The memset writes the marker to word 0, the copy moves it to word 1, and the kernel checks
  // word 1. A dropped copy or any other order leaves a different value in word 1.
  cudaGraphNode_t empty{}, marked{}, copied{}, checked{}, nested{};
  ASSERT_EQ(cudaGraphAddEmptyNode(&empty, storage.graph, nullptr, 0U), cudaSuccess);
  cudaMemsetParams mark{};
  mark.dst = storage.words;
  mark.value = kMarker;
  mark.elementSize = 4U;
  mark.width = 1U;
  mark.height = 1U;
  ASSERT_EQ(cudaGraphAddMemsetNode(&marked, storage.graph, &empty, 1U, &mark), cudaSuccess);
  ASSERT_EQ(storage.add_word_copy(&copied, &marked), cudaSuccess);
  const unsigned* word = storage.words + 1;
  unsigned expected = kMarker;
  void* arguments[]{&word, &expected};
  cudaKernelNodeParams check{};
  check.func = reinterpret_cast<void*>(check_copied_word);
  check.gridDim = dim3{1};
  check.blockDim = dim3{1};
  check.kernelParams = arguments;
  ASSERT_EQ(cudaGraphAddKernelNode(&checked, storage.graph, &copied, 1U, &check), cudaSuccess);
  ASSERT_EQ(cudaGraphAddChildGraphNode(&nested, body, nullptr, 0U, storage.graph), cudaSuccess);
  auto control = std::make_shared<RuntimeCudaExecutionTestControl>(
      RuntimeCudaExecutionFailurePoint::kGPUResidentChildGraphCopyDefect);
  auto created = RuntimeGPUResidentGraph::create(body, &readiness, "frame-ready", 1U, control);
  ASSERT_TRUE(created) << created.error().message;
  auto resident = std::move(*created);
  EXPECT_EQ(control->replaced_device_copies.load(), 1U);
  EXPECT_EQ(resident->replaced_device_copies(), 1U);
  std::size_t copies{};
  ASSERT_EQ(count_copy_nodes(body, copies), cudaSuccess);
  EXPECT_EQ(copies, 1U);  // the captured body keeps its copy node for host replay
  unsigned one{1};
  ASSERT_EQ(publish_available(one), cudaSuccess);
  ASSERT_TRUE(resident->start(stream));
  ASSERT_TRUE(await_terminal(resident.get()));
  auto value = resident->observe();
  ASSERT_TRUE(value);
  ASSERT_TRUE(value->has_value());
  EXPECT_EQ(resident->completed(), 1U);
  std::array<unsigned, 2U> words{};
  ASSERT_EQ(cudaMemcpy(words.data(), storage.words, sizeof(words), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(words[0], kMarker);
  EXPECT_EQ(words[1], kMarker);
  unsigned checks{};
  ASSERT_EQ(cudaMemcpyFromSymbol(&checks, copy_checks, sizeof(checks)), cudaSuccess);
  EXPECT_EQ(checks, 1U);
  resident.reset();
}

// Key setup: aligned, unaligned and tail byte counts exercise all word widths. The final
// payload exceeds one full grid so the grid-stride loop must copy more than one word per lane.
// captured body --> memcpy(source range, destination range), surrounded by unchanged guard bytes
// REQ: RUNTIME-113
TEST_F(GPUResidentCopyRewriteTest, CopyRewritePreservesAllBytesAndGuardRegions) {
  create(1U);
  if (!owner) {
    return;
  }
  owner.reset();
  struct Scenario {
    std::size_t bytes;
    std::size_t source_offset;
    std::size_t destination_offset;
  };
  for (const auto scenario : {Scenario{1U, 0U, 0U},
                              Scenario{3U, 1U, 3U},
                              Scenario{4U, 0U, 4U},
                              Scenario{7U, 0U, 0U},
                              Scenario{8U, 0U, 0U},
                              Scenario{4097U, 1U, 0U},
                              Scenario{1048583U, 3U, 5U},
                              Scenario{16777224U, 0U, 0U}}) {
    SCOPED_TRACE("bytes=" + std::to_string(scenario.bytes) +
                 " source_offset=" + std::to_string(scenario.source_offset) +
                 " destination_offset=" + std::to_string(scenario.destination_offset));
    constexpr std::size_t kGuard = 32U;
    const auto region = (scenario.bytes + 2U * kGuard + 16U + 7U) & ~std::size_t{7U};
    const auto source_offset = kGuard + scenario.source_offset;
    const auto destination_offset = region + kGuard + scenario.destination_offset;
    std::vector<unsigned char> initial(2U * region, 0xA5U);
    for (std::size_t index = 0U; index < scenario.bytes; ++index) {
      initial[source_offset + index] = static_cast<unsigned char>(index % 251U);
    }
    auto expected = initial;
    std::copy_n(
        initial.data() + source_offset, scenario.bytes, expected.data() + destination_offset);
    DeviceCopyBody storage;
    ASSERT_EQ(storage.create(initial.size() / sizeof(unsigned)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(storage.words, initial.data(), initial.size(), cudaMemcpyHostToDevice),
              cudaSuccess);
    auto* data = reinterpret_cast<unsigned char*>(storage.words);
    cudaGraphNode_t node{};
    ASSERT_EQ(cudaGraphAddMemcpyNode1D(&node,
                                       storage.graph,
                                       nullptr,
                                       0U,
                                       data + destination_offset,
                                       data + source_offset,
                                       scenario.bytes,
                                       cudaMemcpyDeviceToDevice),
              cudaSuccess);
    auto control = std::make_shared<RuntimeCudaExecutionTestControl>(
        RuntimeCudaExecutionFailurePoint::kGPUResidentChildGraphCopyDefect);
    auto created =
        RuntimeGPUResidentGraph::create(storage.graph, &readiness, "frame-ready", 1U, control);
    ASSERT_TRUE(created) << created.error().message;
    auto resident = std::move(*created);
    ASSERT_EQ(control->replaced_device_copies.load(), 1U);
    ASSERT_EQ(publish_available(1U), cudaSuccess);
    ASSERT_TRUE(resident->start(stream));
    ASSERT_TRUE(await_terminal(resident.get()));
    ASSERT_TRUE(resident->quiesce());
    EXPECT_EQ(resident->completed(), 1U);
    std::vector<unsigned char> actual(initial.size());
    ASSERT_EQ(cudaMemcpy(actual.data(), storage.words, actual.size(), cudaMemcpyDeviceToHost),
              cudaSuccess);
    // Key assertion: every copied byte and every byte outside the destination range is exact.
    EXPECT_TRUE(std::equal(actual.begin(), actual.end(), expected.begin()));
  }
}

// Graph topology: captured body --> pitched two-row copy (unsupported by the rewrite).
// REQ: RUNTIME-113
TEST_F(GPUResidentCopyRewriteTest, CopyDefectDriverRejectsPitchedDeviceCopyAndLeavesNoDeviceClaim) {
  // Key setup: establish controller admission before testing a copy-specific rejection.
  create(1U);
  if (!owner) {
    return;
  }
  owner.reset();
  DeviceCopyBody storage;
  ASSERT_EQ(storage.create(4U), cudaSuccess);
  // Two rows of four bytes: a kernel that copies one contiguous range cannot stand in for it.
  cudaMemcpy3DParms rows{};
  rows.srcPtr = make_cudaPitchedPtr(storage.words, sizeof(unsigned), sizeof(unsigned), 2U);
  rows.dstPtr = make_cudaPitchedPtr(storage.words + 2, sizeof(unsigned), sizeof(unsigned), 2U);
  rows.extent = make_cudaExtent(sizeof(unsigned), 2U, 1U);
  rows.kind = cudaMemcpyDeviceToDevice;
  cudaGraphNode_t node{};
  ASSERT_EQ(cudaGraphAddMemcpyNode(&node, storage.graph, nullptr, 0U, &rows), cudaSuccess);
  auto control = std::make_shared<RuntimeCudaExecutionTestControl>(
      RuntimeCudaExecutionFailurePoint::kGPUResidentChildGraphCopyDefect);
  auto result =
      RuntimeGPUResidentGraph::create(storage.graph, &readiness, "frame-ready", 1U, control);
  ASSERT_FALSE(result);
  EXPECT_EQ(result.error().code, ErrorCode::kNotSupported);
  EXPECT_NE(result.error().message.find("conditional body"), std::string::npos);
  EXPECT_NE(result.error().message.find("conditional child graphs"), std::string::npos);
  EXPECT_NE(result.error().message.find("NVIDIA driver release:"), std::string::npos);
  EXPECT_NE(result.error().message.find("CUDA driver API version:"), std::string::npos);
  EXPECT_EQ(control->replaced_device_copies.load(), 0U);
  // Key assertion: a valid controller can still claim the device after rejection.
  auto successor = RuntimeGPUResidentGraph::create(body, &readiness, "frame-ready", 1U);
  ASSERT_TRUE(successor) << successor.error().message;
}

// Graph topology: captured body --> copy(word 0, word 1) --> copy(word 1, word 2).
// REQ: RUNTIME-113
TEST_F(GPUResidentCopyRewriteTest,
       CopyReplacementFailureSelectsHostFallbackAndLeavesNoDeviceClaim) {
  // Key setup: establish controller admission before testing a copy-specific rejection.
  create(1U);
  if (!owner) {
    return;
  }
  owner.reset();
  for (const auto fail_at : {0U, 1U}) {
    SCOPED_TRACE(fail_at);
    DeviceCopyBody storage;
    ASSERT_EQ(storage.create(3U), cudaSuccess);
    cudaGraphNode_t first{}, second{};
    ASSERT_EQ(storage.add_word_copy(&first), cudaSuccess);
    ASSERT_EQ(cudaGraphAddMemcpyNode1D(&second,
                                       storage.graph,
                                       &first,
                                       1U,
                                       storage.words + 2,
                                       storage.words + 1,
                                       sizeof(unsigned),
                                       cudaMemcpyDeviceToDevice),
              cudaSuccess);
    // Key setup: fail before any edit or after one successful replacement in the clone.
    auto control = std::make_shared<RuntimeCudaExecutionTestControl>(
        RuntimeCudaExecutionFailurePoint::kGPUResidentCopyReplacement, fail_at);
    auto result =
        RuntimeGPUResidentGraph::create(storage.graph, &readiness, "frame-ready", 1U, control);
    ASSERT_FALSE(result);
    EXPECT_EQ(result.error().code, ErrorCode::kNotSupported);
    EXPECT_NE(result.error().message.find("conditional child graphs"), std::string::npos);
    EXPECT_NE(result.error().message.find("NVIDIA driver release:"), std::string::npos);
    EXPECT_NE(result.error().message.find("CUDA driver API version:"), std::string::npos);
    EXPECT_EQ(control->visits(), fail_at + 1U);
    EXPECT_EQ(control->replaced_device_copies.load(), 0U);
    std::size_t copies{};
    ASSERT_EQ(count_copy_nodes(storage.graph, copies), cudaSuccess);
    // Key assertion: even a partial rewrite leaves both original copies intact and releases
    // the controller's claim, so validated host replay and a later controller remain possible.
    EXPECT_EQ(copies, 2U);
    auto successor = RuntimeGPUResidentGraph::create(body, &readiness, "frame-ready", 1U);
    ASSERT_TRUE(successor) << successor.error().message;
  }
}

// Key setup: query NVML directly even when the CUDA API version settles controller policy.
// REQ: RUNTIME-113
TEST(GPUResidentNVMLTest, QueriesInstalledNVMLDriverRelease) {
  const auto& release = gpu_resident_driver_release();
  RecordProperty("nvml_driver_release", release.empty() ? "unavailable" : release);
  if (release.empty()) {
    // NVML is optional, for example in containers with only compute capabilities.
    return;
  }
  const auto branch = gpu_resident_driver_branch(release);
  ASSERT_TRUE(branch) << release;
#if defined(__linux__)
  std::ifstream version_file{"/sys/module/nvidia/version"};
  std::string kernel_release;
  if (version_file >> kernel_release) {
    const auto kernel_branch = gpu_resident_driver_branch(kernel_release);
    ASSERT_TRUE(kernel_branch) << kernel_release;
    // Key assertion: the reported release identifies the installed kernel driver branch.
    EXPECT_EQ(*branch, *kernel_branch);
    RecordProperty("nvidia_kernel_release", kernel_release);
  }
#endif
}

// Graph topology: captured body --> memcpy(word 0, word 1).
// Key setup: integration checks creation against the production selector; the separate
// GPUResidentMemcpyPolicy table independently pins version boundaries and disagreements.
// REQ: RUNTIME-113
TEST_F(GPUResidentCopyRewriteTest, DeviceCopyNodesFollowDetectedDriverPolicy) {
  create(1U);
  if (!owner) {
    return;
  }
  owner.reset();
  DeviceCopyBody storage;
  ASSERT_EQ(storage.create(2U), cudaSuccess);
  cudaGraphNode_t node{};
  ASSERT_EQ(storage.add_word_copy(&node), cudaSuccess);
  int driver{};
  ASSERT_EQ(cudaDriverGetVersion(&driver), cudaSuccess);
  const std::string_view release = gpu_resident_needs_driver_release(true, driver)
                                       ? std::string_view{gpu_resident_driver_release()}
                                       : std::string_view{};
  const auto policy = select_gpu_resident_copy_policy(release, driver);
  auto control = std::make_shared<RuntimeCudaExecutionTestControl>(
      RuntimeCudaExecutionFailurePoint::kGPUResidentLaunch, 999U);
  auto result =
      RuntimeGPUResidentGraph::create(storage.graph, &readiness, "frame-ready", 1U, control);
  if (policy == GPUResidentCopyPolicy::kHostReplay) {
    ASSERT_FALSE(result);
    EXPECT_EQ(result.error().code, ErrorCode::kNotSupported);
  } else {
    // Key assertion: supported native/rewrite paths must succeed after prerequisite admission.
    ASSERT_TRUE(result) << result.error().message;
    EXPECT_EQ(control->replaced_device_copies.load(),
              policy == GPUResidentCopyPolicy::kRewrite ? 1U : 0U);
  }
}

// Graph topology: captured body --> kernel only, with no device copy.
// REQ: RUNTIME-113
TEST_F(GPUResidentCopyRewriteTest, KernelOnlyBodyNeverAttemptsNVMLDiscovery) {
  create(1U);
  if (!owner) {
    return;
  }
  owner.reset();
  auto control = std::make_shared<RuntimeCudaExecutionTestControl>(
      RuntimeCudaExecutionFailurePoint::kGPUResidentNVMLQuery);
  auto created = RuntimeGPUResidentGraph::create(body, &readiness, "frame-ready", 1U, control);
  ASSERT_TRUE(created) << created.error().message;
  // Key assertion: this holds even on API versions where a memcpy body needs the NVML hedge.
  EXPECT_EQ(control->visits(), 0U);
  EXPECT_EQ((*created)->replaced_device_copies(), 0U);
}

// Graph topology: captured body --> memcpy(word 0, word 1).
// Key setup: simulate missing NVML while retaining the real CUDA driver API version.
// REQ: RUNTIME-113
TEST_F(GPUResidentCopyRewriteTest, MissingNVMLUsesCUDAAPIPolicyForDeviceCopies) {
  create(1U);
  if (!owner) {
    return;
  }
  owner.reset();
  DeviceCopyBody storage;
  ASSERT_EQ(storage.create(2U), cudaSuccess);
  cudaGraphNode_t node{};
  ASSERT_EQ(storage.add_word_copy(&node), cudaSuccess);
  int driver{};
  ASSERT_EQ(cudaDriverGetVersion(&driver), cudaSuccess);
  auto control = std::make_shared<RuntimeCudaExecutionTestControl>(
      RuntimeCudaExecutionFailurePoint::kGPUResidentNVMLQuery);
  auto result =
      RuntimeGPUResidentGraph::create(storage.graph, &readiness, "frame-ready", 1U, control);
  ASSERT_TRUE(result) << result.error().message;
  // Key assertion: prerequisite admission established CUDA API >=12.3. Missing NVML still
  // permits GPU execution, rewriting at CUDA API 13.4+.
  EXPECT_EQ(control->replaced_device_copies.load(), driver >= 13040 ? 1U : 0U);
  // The missing-query injection is reached only when CUDA alone has not settled the policy.
  EXPECT_EQ(control->visits(), gpu_resident_needs_driver_release(true, driver) ? 1U : 0U);
}

}  // namespace
}  // namespace holoscan::detail
