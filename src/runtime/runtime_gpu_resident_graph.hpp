// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime_api.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include <holoscan/core/condition_types.hpp>
#include <holoscan/core/errors.hpp>
#include <holoscan/core/expected.hpp>

namespace holoscan::detail {
class RuntimeCudaExecutionTestControl;
class RuntimeWakeState;
class RuntimeGPUResidentWakeRegistration;
/// Own the one-launch WHILE/check/IF/body graph and its independent system-visible stop word.
class RuntimeGPUResidentGraph final {
 public:
  RuntimeGPUResidentGraph();
  ~RuntimeGPUResidentGraph();
  RuntimeGPUResidentGraph(const RuntimeGPUResidentGraph&) = delete;
  RuntimeGPUResidentGraph& operator=(const RuntimeGPUResidentGraph&) = delete;

  /// Return kNotSupported for a body that can still use the already-captured host backend.
  [[nodiscard]] static expected<std::unique_ptr<RuntimeGPUResidentGraph>, Error> create(
      cudaGraph_t body, CUDAConditionKernel kernel, std::string name,
      std::optional<std::uint64_t> limit,
      std::shared_ptr<RuntimeCudaExecutionTestControl> test_control = {});
  [[nodiscard]] std::unique_ptr<RuntimeGPUResidentWakeRegistration> bind_terminal_wake(
      RuntimeWakeState& wake);
  [[nodiscard]] expected<void, Error> start(cudaStream_t stream) noexcept;
  /// Return no value until terminal completion; this never copies per-frame readiness to the CPU.
  [[nodiscard]] expected<std::optional<bool>, Error> observe() const noexcept;
  [[nodiscard]] bool lazy_module_loading() const noexcept;
  /// Return the number of copy nodes rewritten during controller setup.
  [[nodiscard]] std::size_t replaced_device_copies() const noexcept;
  void request_stop() noexcept;
  // Initial runtime policy: five seconds per native proof, not an end-to-end shutdown bound.
  // Timeout retains owners/device claims until process exit; it cannot cancel a kernel.
  [[nodiscard]] expected<void, Error> quiesce(
      std::chrono::milliseconds grace = std::chrono::seconds{5}) noexcept;
  [[nodiscard]] expected<void, Error> shutdown() noexcept;
  [[nodiscard]] std::uint64_t completed() const noexcept;
  [[nodiscard]] bool started() const noexcept;
  [[nodiscard]] bool error_observed() const noexcept;
  [[nodiscard]] bool context_error_observed() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace holoscan::detail
