// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <nanobind/nanobind.h>

#include <holoscan/visualization/operator_catalog.hpp>

#include "visualization_operator_catalogs.hpp"

// NOLINTBEGIN(cppcoreguidelines-avoid-c-arrays)
// Nanobind fixes this initializer signature and passes its module handle by value.
// NOLINTNEXTLINE(performance-unnecessary-value-param)
NB_MODULE(_visualization, module) {
  // This private extension initializes the provider catalog; the public facade is pure Python.
  auto registered = holoscan::visualization::register_holoviz_operator_catalog();
  if (!registered) {
    throw holoscan::RuntimeError{registered.error()};
  }
  // Every further operator library, from holoscan_visualization_add_operator_library().
  for (const auto register_catalog : holoscan_visualization_python::kOperatorCatalogs) {
    registered = register_catalog();
    if (!registered) {
      throw holoscan::RuntimeError{registered.error()};
    }
  }
  module.doc() = "Holoscan Visualization operator-catalog initializer.";
}
// NOLINTEND(cppcoreguidelines-avoid-c-arrays)
