// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime_api.h>

#include <charconv>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>

#include <holoscan/core/errors.hpp>
#include <holoscan/core/expected.hpp>

namespace holoscan::detail {

// Retain the optional installed-release signal as a conservative hedge against an unexpected
// release/API mapping. The CUDA API version normally determines the same policy by itself.
enum class GPUResidentCopyPolicy : std::uint8_t { kNative, kRewrite, kHostReplay };

inline std::optional<unsigned> gpu_resident_driver_branch(std::string_view release) {
  unsigned branch{};
  unsigned components{};
  while (!release.empty()) {
    unsigned component{};
    const auto end = release.find('.');
    const auto field = release.substr(0U, end);
    const auto parsed = std::from_chars(field.data(), field.data() + field.size(), component);
    if (field.empty() || parsed.ec != std::errc() || parsed.ptr != field.data() + field.size()) {
      return std::nullopt;
    }
    if (components++ == 0U) {
      branch = component;
    }
    if (end == std::string_view::npos) {
      return components >= 2U && components <= 3U && branch > 0U ? std::optional<unsigned>{branch}
                                                                 : std::nullopt;
    }
    release.remove_prefix(end + 1U);
  }
  return std::nullopt;
}

inline GPUResidentCopyPolicy select_gpu_resident_copy_policy(std::string_view release,
                                                             int cuda_driver_version) {
  const auto branch = gpu_resident_driver_branch(release);
  // R615 corresponds to CUDA 13.4. Keep the range open until a fixed driver is qualified.
  if ((branch && *branch >= 615U) || cuda_driver_version >= 13040) {
    return GPUResidentCopyPolicy::kRewrite;
  }
  if (branch || cuda_driver_version >= 12030) {
    return GPUResidentCopyPolicy::kNative;
  }
  return GPUResidentCopyPolicy::kHostReplay;
}

// No NVML query is needed for kernel-only bodies or when CUDA already requires rewriting.
inline bool gpu_resident_needs_driver_release(bool has_device_copies, int cuda_driver_version) {
  return has_device_copies && cuda_driver_version >= 12030 && cuda_driver_version < 13040;
}

// Borrowed startup context used only while validation constructs copy-specific diagnostics.
struct GPUResidentDriverInfo {
  std::string_view release;
  int cuda_api_version{};
};

// Query the installed release lazily and cache it once per process. Try no-attach initialization
// first, then ordinary initialization for unsupported NVML configurations. Failure yields empty.
const std::string& gpu_resident_driver_release();

// Validate only; tests can exercise older driver policy without instantiating a conditional
// memcpy graph on the actual host driver.
expected<void, Error> validate_gpu_resident_body(cudaGraph_t graph, GPUResidentCopyPolicy policy,
                                                 int device, GPUResidentDriverInfo driver_info);

}  // namespace holoscan::detail
