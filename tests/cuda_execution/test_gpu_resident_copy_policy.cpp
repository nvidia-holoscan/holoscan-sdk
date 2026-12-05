// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <string>
#include <string_view>

#include "runtime/runtime_gpu_resident_body.hpp"

namespace holoscan::detail {
namespace {
// Key setup: release numbers are independent of CUDA API compatibility versions.
// REQ: RUNTIME-113
TEST(GPUResidentMemcpyPolicy, DriverReleaseBoundaryAndUnknownVersions) {
  using Policy = GPUResidentCopyPolicy;
  struct Scenario {
    std::string_view release;
    int cuda_api;
    Policy expected;
  };
  for (const auto& scenario : {
           Scenario{"580.95.05", 13000, Policy::kNative},
           Scenario{"614.99", 13030, Policy::kNative},
           Scenario{"615.0", 13040, Policy::kRewrite},
           Scenario{"615.1", 13030, Policy::kRewrite},
           Scenario{"619.99", 13040, Policy::kRewrite},
           Scenario{"620.70.06", 13050, Policy::kRewrite},
           Scenario{"621.1", 13060, Policy::kRewrite},
           // A compatibility library can expose a newer user-mode driver than NVML reports.
           Scenario{"580.95.05", 13040, Policy::kRewrite},
           Scenario{"614.99", 13050, Policy::kRewrite},
           Scenario{"", 13030, Policy::kNative},
           Scenario{"", 13040, Policy::kRewrite},
           Scenario{"", 13050, Policy::kRewrite},
           Scenario{"unknown", 13040, Policy::kRewrite},
           Scenario{"13050", 13030, Policy::kNative},
           Scenario{"614", 13040, Policy::kRewrite},
           Scenario{"614.", 13040, Policy::kRewrite},
           Scenario{"614.x", 13040, Policy::kRewrite},
           Scenario{"614.1suffix", 13040, Policy::kRewrite},
           Scenario{"614.1.2.3", 13040, Policy::kRewrite},
           Scenario{"0.0", 13040, Policy::kRewrite},
           Scenario{"999999999999.1", 13040, Policy::kRewrite},
           Scenario{"", 0, Policy::kHostReplay},
           Scenario{"", -1, Policy::kHostReplay},
           Scenario{"malformed", 0, Policy::kHostReplay},
       }) {
    SCOPED_TRACE(std::string(scenario.release) + " API=" + std::to_string(scenario.cuda_api));
    // Key assertion: either affected-driver signal selects rewriting; a usable older signal
    // permits native copies. Two unknown signals exercise defensive helper behavior only:
    // production admission rejects unavailable/pre-12.3 CUDA API capability before selection.
    EXPECT_EQ(select_gpu_resident_copy_policy(scenario.release, scenario.cuda_api),
              scenario.expected);
  }
}

// REQ: RUNTIME-113
TEST(GPUResidentMemcpyPolicy, NVMLHedgeQueriesOnlyCopyBodiesWithOlderAdmittedAPIs) {
  struct Scenario {
    bool copies;
    int cuda_api;
    bool query;
  };
  for (const auto scenario : {Scenario{false, 12030, false},
                              Scenario{false, 13030, false},
                              Scenario{false, 13040, false},
                              Scenario{true, 0, false},
                              Scenario{true, 12020, false},
                              Scenario{true, 12030, true},
                              Scenario{true, 13000, true},
                              Scenario{true, 13030, true},
                              Scenario{true, 13040, false},
                              Scenario{true, 13050, false}}) {
    SCOPED_TRACE(scenario.cuda_api);
    // Key assertion: no GPU attachment/query for copy-free bodies or a settled API policy.
    EXPECT_EQ(gpu_resident_needs_driver_release(scenario.copies, scenario.cuda_api),
              scenario.query);
  }
}

}  // namespace
}  // namespace holoscan::detail
