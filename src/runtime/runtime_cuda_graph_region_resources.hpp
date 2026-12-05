/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include <holoscan/core/errors.hpp>
#include <holoscan/core/execution_plan.hpp>
#include <holoscan/core/expected.hpp>
#include <holoscan/core/operator.hpp>

#include "runtime_cuda_graph_tensor_resources.hpp"

namespace holoscan::detail {

struct ExecutionPlanState;
struct RuntimeCudaExecutionDiagnostic;
struct RuntimeOperatorInstance;
class RuntimeCudaExecutionTestControl;
class RuntimeGPUResidentWakeRegistration;
class RuntimeGPUResidentGraph;
class RuntimeCUDAGraphRegionResourcesTestAccess;
class RuntimeWakeState;
class PortBinding;
class RuntimeCUDAGraphRegionResources;

/// Runtime implementation of the fused operator produced for one CUDA Graph region. Host-driven
/// activations launch the captured graph. GPU-resident execution uses one startup submission and
/// one terminal-only host activation to settle an optional device-counted completion rule.
class CUDAGraphRegionOperator final : public Operator<> {
 public:
  [[nodiscard]] expected<void, Error> compute(ExecutionContext& context) override;

 private:
  CUDAGraphRegionOperator(RuntimeCUDAGraphRegionResources* resources,
                          std::size_t region_index) noexcept;

  RuntimeCUDAGraphRegionResources* resources_{};
  std::size_t region_index_{};

  friend class RuntimeCUDAGraphRegionResources;
};

/// Own the native graph, executable, and member bindings for every CUDA Graph region in one
/// process-local RunSession. Capture uses a private stream in the source operator's CUDA context;
/// replay uses the source operator's compiler-selected stream.
class RuntimeCUDAGraphRegionResources final {
 public:
  using CaptureMemberInvoke = expected<void, Error> (*)(void*, RuntimeOperatorInstance&, DeviceId,
                                                        cudaStream_t) noexcept;

  RuntimeCUDAGraphRegionResources(const RuntimeCUDAGraphRegionResources&) = delete;
  RuntimeCUDAGraphRegionResources& operator=(const RuntimeCUDAGraphRegionResources&) = delete;
  RuntimeCUDAGraphRegionResources(RuntimeCUDAGraphRegionResources&&) = delete;
  RuntimeCUDAGraphRegionResources& operator=(RuntimeCUDAGraphRegionResources&&) = delete;
  ~RuntimeCUDAGraphRegionResources();

  /// Join the compiler's capture and execution records to reconstructed operators and designated
  /// replay streams. Construction resolves bindings; `capture_all()` creates private capture
  /// streams and performs native capture.
  [[nodiscard]] static expected<std::unique_ptr<RuntimeCUDAGraphRegionResources>, Error> create(
      const ExecutionPlanState& plan, std::span<RuntimeOperatorInstance> operators,
      RuntimeCUDAGraphTensorPoolBinding tensor_pools, ProcessGroupId process_group,
      RuntimeCUDAGraphChannelBindings channel_bindings = {},
      CUDAGraphRuntimeRegionIdentity* failure_region = nullptr,
      std::shared_ptr<RuntimeCudaExecutionTestControl> test_control = {});

  /// Construct a region that has no Tensor edges.
  [[nodiscard]] static expected<std::unique_ptr<RuntimeCUDAGraphRegionResources>, Error> create(
      const ExecutionPlanState& plan, std::span<RuntimeOperatorInstance> operators,
      ProcessGroupId process_group);

  /// Capture every local region once on a private stream by invoking its original operators in
  /// compiler-frozen order.
  [[nodiscard]] expected<void, Error> capture_all(
      void* state, CaptureMemberInvoke invoke,
      CUDAGraphRuntimeRegionIdentity* failure_region = nullptr);

  /// Gate each fused operator's existing readiness source on availability of its fixed egress
  /// slot. The original binding retains its witness while downstream still owns the prior output.
  [[nodiscard]] expected<void, Error> bind_output_readiness(
      std::vector<std::unique_ptr<PortBinding>>& bindings) noexcept;

  /// Verify that every local region with an egress had its output-availability check attached by
  /// the partition that owns its fused operator.
  [[nodiscard]] expected<void, Error> validate_output_readiness_bindings() const noexcept;

  [[nodiscard]] std::unique_ptr<RuntimeGPUResidentWakeRegistration> bind_gpu_resident_terminal_wake(
      ExecutionPartitionId partition, RuntimeWakeState& wake);

  /// Submit admitted GPU-resident graphs after capture and before device input opens.
  [[nodiscard]] expected<void, Error> start_gpu_resident() noexcept;
  /// Return actual backend selection and launch submission, including physical fallback.
  [[nodiscard]] bool gpu_resident_lazy_module_loading(
      ExecutionPartitionId partition) const noexcept;
  [[nodiscard]] bool gpu_resident_started(ExecutionPartitionId partition) const noexcept;
  /// Retain a physical startup fallback reason for the run-bound status and diagnostics.
  [[nodiscard]] std::string_view gpu_resident_fallback_reason(
      ExecutionPartitionId partition) const noexcept;
  /// Publish stop through mapped control storage, independently of the source CUDA stream.
  void request_gpu_resident_stop() noexcept;
  [[nodiscard]] bool gpu_resident_work_submitted() const noexcept;
  /// Audit device application errors after terminal completion, separately from quiescence proof.
  [[nodiscard]] expected<void, Error> gpu_resident_terminal_status() const noexcept;

  /// Enqueue the captured region on its designated stream and publish its asynchronously produced
  /// egress Tensor using the normal Tensor readiness mechanism.
  [[nodiscard]] expected<void, Error> launch(VertexId fused_operator) noexcept;

  /// Synchronize submitted launches before dependent operators or Tensor storage are released.
  /// Retain the failing device, stream, and CUDA status in `diagnostic` when provided.
  [[nodiscard]] expected<void, Error> quiesce(
      RuntimeCudaExecutionDiagnostic* diagnostic = nullptr) noexcept;

  /// Fence cleanup without stopping a GPU-resident region owned by other operators.
  [[nodiscard]] expected<void, Error> quiesce_for_cleanup(VertexId owner) noexcept;

  /// Active persistent streams fenced by their graph owner, separately from ordinary cleanup.
  [[nodiscard]] std::vector<cudaStream_t> active_gpu_resident_streams() const;

  /// Destroy captured executables, graph objects, and private capture streams after quiescence.
  /// The destructor retains best-effort cleanup only for partial construction and fallback paths.
  [[nodiscard]] expected<void, Error> shutdown(
      RuntimeCudaExecutionDiagnostic* diagnostic = nullptr) noexcept;

  /// Remove callbacks and Channel requirements before their RunSession owners are destroyed.
  void detach_session_state() noexcept;

  [[nodiscard]] std::size_t size() const noexcept;

 private:
  friend class RuntimeCUDAGraphRegionResourcesTestAccess;
  class Impl;
  explicit RuntimeCUDAGraphRegionResources(std::unique_ptr<Impl> impl) noexcept;

  [[nodiscard]] static expected<std::unique_ptr<RuntimeCUDAGraphRegionResources>, Error>
  create_impl(const ExecutionPlanState& plan, std::span<RuntimeOperatorInstance> operators,
              RuntimeCUDAGraphTensorPoolBinding tensor_pools, ProcessGroupId process_group,
              RuntimeCUDAGraphChannelBindings channel_bindings,
              CUDAGraphRuntimeRegionIdentity* failure_region,
              std::shared_ptr<RuntimeCudaExecutionTestControl> test_control);

  [[nodiscard]] expected<void, Error> launch(std::size_t region_index,
                                             cudaStream_t stream) noexcept;

  [[nodiscard]] expected<void, Error> quiesce_impl(RuntimeCudaExecutionDiagnostic* diagnostic,
                                                   std::optional<VertexId> cleanup_owner) noexcept;

  std::unique_ptr<Impl> impl_;

  friend class CUDAGraphRegionOperator;
};

// Source-tree-only adoption seam for the real destructor's native proof/retention regression.
// It owns an already-created controller; public run admission never uses this seam.
class RuntimeCUDAGraphRegionResourcesTestAccess final {
 public:
  [[nodiscard]] static bool owns_captured_handles(const RuntimeCUDAGraphRegionResources&,
                                                  VertexId owner) noexcept;
  [[nodiscard]] static expected<std::unique_ptr<RuntimeCUDAGraphRegionResources>, Error>
  adopt_controller(std::unique_ptr<RuntimeGPUResidentGraph> controller, cudaStream_t stream,
                   DeviceId device, std::shared_ptr<RuntimeCudaExecutionTestControl> control);
};

}  // namespace holoscan::detail
