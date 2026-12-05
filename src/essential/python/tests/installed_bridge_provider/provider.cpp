/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <memory>
#include <string_view>

#include <nanobind/nanobind.h>
#include <nanobind/stl/string_view.h>

#include <holoscan/python/callback_binding.hpp>
#include <holoscan/python/rdma_binding.hpp>
#include <holoscan/python/resource_binding.hpp>

namespace holoscan::python::test {
class InstalledBridgeResource final : public NativeResource {
 public:
  [[nodiscard]] bool ready() const noexcept { return true; }
};
}  // namespace holoscan::python::test
namespace holoscan {
template <>
struct ResourceTraits<python::test::InstalledBridgeResource> {
  static constexpr std::string_view name = "holoscan.test.installed_bridge_resource.v1";
};
}  // namespace holoscan
namespace nb = nanobind;
namespace py = holoscan::python;
NB_MODULE(holoscan_bridge_provider, module) {
  auto resource =
      nb::class_<py::test::InstalledBridgeResource>(module, "Resource").def(nb::init<>());
  py::register_resource_type<py::test::InstalledBridgeResource>(resource);
  module.def("condition", [](nb::handle slot, holoscan::ConditionOptions options) {
    return py::resource_condition<py::test::InstalledBridgeResource>(
        slot, "ready", &py::test::InstalledBridgeResource::ready, options);
  });
  module.def("registration",
             [] { return py::callback_registration(holoscan::essential::CallbackRegistration{}); });
  module.def("rdma_resource", [] {
    return py::rdma_completion_resource(
        std::make_shared<int>(0), holoscan::essential::borrow_rdma_completion(nullptr, nullptr));
  });
}
