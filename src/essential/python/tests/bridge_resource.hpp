/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <holoscan/core/resource.hpp>
#include <string_view>

namespace holoscan::python::test {
class BridgeResource final : public NativeResource {
 public:
  [[nodiscard]] bool ready() const noexcept { return true; }
};
}  // namespace holoscan::python::test
namespace holoscan {
template <>
struct ResourceTraits<python::test::BridgeResource> {
  static constexpr std::string_view name = "holoscan.test.bridge_resource.v1";
};
}  // namespace holoscan
