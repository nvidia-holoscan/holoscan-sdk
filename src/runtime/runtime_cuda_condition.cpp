// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "runtime_cuda_condition.hpp"

#include <cuda_runtime_api.h>

#include <memory>
#include <string>
#include <utility>

#include "../core/condition_internal.hpp"
#include "graph_exec.hpp"
#include "runtime_cuda_execution_resources.hpp"
#include "runtime_cuda_stream_fence.hpp"
#include "runtime_gpu_resident_graph.hpp"
#include "scoped_cuda_device.hpp"

namespace holoscan::detail {
Error cuda_condition_protocol_error(std::string_view name) noexcept {
  Error error{ErrorCode::kProtocolError};
  try {
    error.message.assign("CUDA condition '").append(name).append("': ready must be 0 or 1");
  } catch (...) {
    error.message.clear();
  }
  return error;
}

Error cuda_condition_error(std::string_view name, std::uint32_t error) {
  Error result{ErrorCode::kFailure};
  try {
    result.message.assign("CUDA condition '").append(name).append("' failed with device error ");
    result.message.append(std::to_string(error));
  } catch (...) {
    result.message.clear();
  }
  return result;
}

namespace {
class CUDAConditionAttachment final : public RunReadinessAttachment {
 public:
  explicit CUDAConditionAttachment(const RuntimeOperatorInstance& owner,
                                   std::shared_ptr<RuntimeCudaExecutionTestControl> test_control)
      : owner_(&owner),
        device_(owner.compute_device),
        stream_(owner.compute_stream),
        stream_lifetime_(owner.compute_stream_lifetime),
        test_control_(std::move(test_control)) {}
  ~CUDAConditionAttachment() override {
    // The readiness registry can outlive the reconstructed Operator. Cleanup owns its device.
    const ScopedCudaDevice selected{device_};
    if (!selected.active()) {
      return;  // retain native allocations when their owning device cannot be selected
    }
    // Retired proves that the stream owner already fenced all submissions. The native stream
    // may have been destroyed before the readiness registry on exception cleanup paths.
    if (submitted_ &&
        (!stream_lifetime_ ||
         stream_lifetime_->state() != holomq::cuda::StreamLifetime::State::kRetired) &&
        cudaStreamSynchronize(stream_) != cudaSuccess) {
      return;  // retain buffers and event while an outstanding check may still use them
    }
    if (completion_) {
      static_cast<void>(cudaEventDestroy(completion_));
    }
    if (result_) {
      static_cast<void>(cudaFree(result_));
    }
    if (host_) {
      static_cast<void>(cudaFreeHost(host_));
    }
  }
  expected<void, Error> prepare() {
    if (owner_->compute_stream == nullptr || !owner_->compute_device.valid()) {
      return make_unexpected(Error{ErrorCode::kIncompatible,
                                   "CUDA condition requires an admitted operator CUDA stream"});
    }
    const ScopedCudaDevice selected{owner_->compute_device};
    if (!selected.active()) {
      return make_unexpected(selected.error());
    }
    kernel_ = ConditionBindingAccess::state(owner_->condition_binding)->cuda_kernel;
    cudaFuncAttributes attributes{};
    auto status = cudaFuncGetAttributes(&attributes, reinterpret_cast<const void*>(kernel_));
    if (status == cudaErrorInvalidResourceHandle || status == cudaErrorInvalidDeviceFunction) {
      return make_unexpected(
          Error{ErrorCode::kFailure,
                std::string{"CUDA condition '"}
                    .append(owner_->condition_binding.name())
                    .append("': kernel unavailable to Holoscan's CUDA runtime (")
                    .append(cudaGetErrorName(status))
                    .append("). Check the __global__ entry point and use shared cudart across the "
                            "application, kernel libraries and Holoscan (nvcc --cudart shared).")});
    }
    if (status == cudaSuccess) {
      status = cudaMalloc(reinterpret_cast<void**>(&result_), sizeof(*result_));
    }
    if (status == cudaSuccess) {
      status = cudaMallocHost(reinterpret_cast<void**>(&host_), sizeof(*host_));
    }
    if (status == cudaSuccess) {
      status = cudaEventCreateWithFlags(&completion_, cudaEventDisableTiming);
    }
    return checked(status);
  }
  expected<bool, Error> observe() const noexcept override {
    return make_unexpected(Error{ErrorCode::kNotSupported});
  }
  expected<std::optional<bool>, Error> observe_condition() const noexcept override {
    // The graph owner is installed after capture. Only terminal supervision remains on the CPU.
    const ScopedCudaDevice selected{owner_->compute_device};
    if (!selected.active() && owner_->gpu_resident_graph == nullptr) {
      return make_unexpected(selected.error());
    }
    if (owner_->gpu_resident_graph != nullptr) {
      return owner_->gpu_resident_graph->observe();
    }
    if (!pending_) {
      // Mark ownership before the first call: later enqueue/event failures can leave work in
      // flight.
      submitted_ = true;
      auto status = cudaMemsetAsync(result_, 0, sizeof(*result_), owner_->compute_stream);
      void* arguments[]{&result_};
      if (status == cudaSuccess) {
        status = cudaLaunchKernel(reinterpret_cast<const void*>(kernel_),
                                  dim3{1},
                                  dim3{1},
                                  arguments,
                                  0,
                                  owner_->compute_stream);
      }
      if (status == cudaSuccess) {
        status = cudaMemcpyAsync(
            host_, result_, sizeof(*result_), cudaMemcpyDeviceToHost, owner_->compute_stream);
      }
      if (status == cudaSuccess) {
        status = test_control_ && test_control_->should_fail(
                                      RuntimeCudaExecutionFailurePoint::kCUDAConditionEventRecord)
                     ? cudaErrorUnknown
                     : cudaEventRecord(completion_, owner_->compute_stream);
      }
      if (auto valid = checked(status); !valid) {
        return make_unexpected(std::move(valid.error()));
      }
      pending_ = true;
      if (test_control_) {
        test_control_->notify_failure_observer(
            RuntimeCudaExecutionObserverPoint::kCUDAConditionSubmitted);
      }
      return std::optional<bool>{};
    }
    const auto status = cudaEventQuery(completion_);
    if (status == cudaErrorNotReady) {
      return std::optional<bool>{};
    }
    if (auto valid = checked(status); !valid) {
      return make_unexpected(std::move(valid.error()));
    }
    pending_ = false;
    submitted_ = false;
    if (host_->error != 0U) {
      return make_unexpected(cuda_condition_error(owner_->condition_binding.name(), host_->error));
    }
    if (host_->ready > 1U) {
      return make_unexpected(cuda_condition_protocol_error(owner_->condition_binding.name()));
    }
    return std::optional<bool>{host_->ready == 1U};
  }
  int wait_descriptor() const noexcept override { return -1; }
  expected<void, Error> retire_condition_until(
      std::chrono::steady_clock::time_point deadline) noexcept override {
    if (!submitted_) {
      return {};
    }
    const ScopedCudaDevice selected{device_};
    if (!selected.active()) {
      return make_unexpected(selected.error());
    }
    if (test_control_ &&
        test_control_->should_fail(RuntimeCudaExecutionFailurePoint::kCUDAConditionRetirement)) {
      return checked(cudaErrorUnknown);
    }
    cudaError_t status{};
    auto retired =
        poll_cuda_completion([&] { return cudaStreamQuery(stream_); }, deadline, &status);
    if (!retired) {
      if (retired.error().code != ErrorCode::kTimeout) {
        return checked(status);
      }
      try {
        retired.error().message.insert(
            0,
            std::string{"CUDA condition '"}.append(owner_->condition_binding.name()).append("': "));
      } catch (...) {
        // Preserve the typed timeout if diagnostic allocation fails.
      }
      return retired;
    }
    pending_ = false;
    submitted_ = false;
    return {};
  }
  expected<void, Error> retire_condition() noexcept override {
    if (!submitted_) {
      return {};
    }
    const ScopedCudaDevice selected{device_};
    if (!selected.active()) {
      return make_unexpected(selected.error());
    }
    const auto status =
        test_control_ && test_control_->should_fail(
                             RuntimeCudaExecutionFailurePoint::kCUDAConditionRetirement)
            ? cudaErrorUnknown
            : cudaStreamSynchronize(stream_);
    if (auto valid = checked(status); !valid) {
      return valid;
    }
    // The old observation no longer describes native state after Stop/Release or restart.
    pending_ = false;
    submitted_ = false;
    return {};
  }

 private:
  expected<void, Error> checked(cudaError_t status) const {
    if (status == cudaSuccess) {
      return {};
    }
    Error error{ErrorCode::kFailure};
    try {
      error.message.assign("CUDA condition '").append(owner_->condition_binding.name());
      error.message.append("': ").append(cudaGetErrorName(status));
    } catch (...) {
      error.message.clear();
    }
    return make_unexpected(std::move(error));
  }
  const RuntimeOperatorInstance* owner_;
  DeviceId device_;
  cudaStream_t stream_{};
  std::shared_ptr<const holomq::cuda::StreamLifetime> stream_lifetime_;
  std::shared_ptr<RuntimeCudaExecutionTestControl> test_control_;
  CUDAConditionKernel kernel_{};
  mutable CUDAConditionResult* result_{};
  CUDAConditionResult* host_{};
  cudaEvent_t completion_{};
  mutable bool pending_{};
  mutable bool submitted_{};
};
}  // namespace

expected<std::shared_ptr<RunReadinessAttachment>, Error> make_cuda_condition_attachment(
    const RuntimeOperatorInstance& owner,
    std::shared_ptr<RuntimeCudaExecutionTestControl> test_control) {
  auto attachment = std::make_shared<CUDAConditionAttachment>(owner, std::move(test_control));
  auto prepared = attachment->prepare();
  if (!prepared) {
    return make_unexpected(std::move(prepared.error()));
  }
  return attachment;
}
}  // namespace holoscan::detail
