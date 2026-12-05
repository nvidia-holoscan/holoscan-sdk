/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "../../../examples/external_readiness/capture_python.hpp"

namespace holoscan::python::test {
void init_capture_test_support(nanobind::module_& module) {
  readiness_demo::capture_python::register_capture(module);
}
}  // namespace holoscan::python::test
