/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/diagnostic.hpp>

namespace readiness_demo {
struct Options {
  std::string mode{"default"};
  std::optional<unsigned> cpu;
  bool busy() const noexcept { return mode == "busy"; }
  holoscan::CompileOptions compile_options() const {
    holoscan::CompileOptions options;
    if (mode != "default" || cpu) {
      holoscan::ThreadPlacement placement;
      placement.wake_mode =
          busy() ? holoscan::WakeMode::kBusyPoll : holoscan::WakeMode::kSleepingWaitset;
      if (cpu)
        placement.affinity = holoscan::CPUAffinity{*cpu};
      placement.probe_failure_policy = holoscan::ProbeFailurePolicy::kFailAdmission;
      options.deployment.bind_thread_placement("worker", placement);
    }
    return options;
  }
};
inline Options parse_options(int argc, char** argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg{argv[i]};
    if (arg.starts_with("--wait-mode="))
      options.mode = arg.substr(12);
    else if (arg.starts_with("--cpu="))
      options.cpu = std::stoul(std::string(arg.substr(6)));
    else
      throw std::runtime_error("use --wait-mode=sleeping|busy and optional --cpu=N");
  }
  if (options.mode != "default" && options.mode != "sleeping" && options.mode != "busy")
    throw std::runtime_error("unknown wait mode; use sleeping or busy");
  return options;
}
inline void print_placement(const holoscan::ExecutionPlan& plan, const Options& options) {
  if (!plan.ok()) {
    std::cerr << holoscan::format_diagnostics(plan.diagnostics(), plan.graph()) << '\n';
    throw std::runtime_error("readiness plan rejected");
  }
  for (const auto& lane : plan.execution_lanes()) {
    const auto accepted = lane.accepted_placement.wake_mode;
    if ((accepted == holoscan::WakeMode::kBusyPoll) != options.busy())
      throw std::runtime_error("accepted wake mode differs from request");
    std::cout << "requested=" << options.mode
              << " accepted=" << (accepted == holoscan::WakeMode::kBusyPoll ? "busy" : "sleeping")
              << " partition=" << lane.partition.value << " owner_lane=" << lane.execution_lane
              << '\n';
  }
}
}  // namespace readiness_demo
