/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <nanobind/nanobind.h>
#include <chrono>
#include <holoscan/python/resource_binding.hpp>

#include "bridge_resource.hpp"

namespace nb = nanobind;
namespace py = holoscan::python;
NB_MODULE(_condition_bridge_mismatch_support, module) {
  // This independently compiled helper has a different nanobind domain in its matched-build
  // envelope. The Resource type and current provider slot are otherwise unchanged.
  module.def("condition", [](nb::handle slot) {
    return py::resource_condition<py::test::BridgeResource>(
        slot,
        "ready",
        &py::test::BridgeResource::ready,
        holoscan::ConditionOptions{.poll_period = std::chrono::milliseconds{1},
                                   .invocation_budget = std::chrono::milliseconds{5}});
  });
}
