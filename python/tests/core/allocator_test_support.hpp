/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <nanobind/nanobind.h>

namespace holoscan::python_test_support {

/// Register the private native allocator probe used by test_allocator_errors.py.
void register_allocator_test_support(nanobind::module_& module);

}  // namespace holoscan::python_test_support
