/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <fcntl.h>
#include <unistd.h>

#include <array>
#include <memory>
#include <utility>

#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>

#include <holoscan/python/resource_binding.hpp>

#include "declarations.hpp"

namespace installed_two_dso {
namespace {
std::shared_ptr<State>& selected_state() {
  static std::shared_ptr<State> value;
  return value;
}

holoscan::expected<std::shared_ptr<Device>, holoscan::Error> make_device() {
  using namespace holoscan;
  if (!selected_state())
    return make_unexpected(Error{ErrorCode::kInvalidArgument, "F2D_STATE_NOT_SELECTED"});
  std::array<int, 2> descriptors{};
  if (::pipe2(descriptors.data(), O_NONBLOCK | O_CLOEXEC) != 0)
    return make_unexpected(Error{ErrorCode::kFailure, "F2D_PIPE_CREATE"});
  const unsigned char value{37U};
  if (::write(descriptors[1], &value, sizeof(value)) != sizeof(value)) {
    ::close(descriptors[0]);
    ::close(descriptors[1]);
    return make_unexpected(Error{ErrorCode::kFailure, "F2D_PIPE_SEED"});
  }
  try {
    return std::make_shared<Device>(selected_state(), descriptors[0], descriptors[1]);
  } catch (...) {
    ::close(descriptors[0]);
    ::close(descriptors[1]);
    throw;
  }
}

holoscan::expected<std::shared_ptr<Device>, holoscan::Error> create_device(
    holoscan::LifecycleContext&) {
  return make_device();
}

holoscan::expected<void, holoscan::Error> release_device(Device& device) noexcept {
  ++device.state()->releases;
  device.state()->released_while_leased = device.in_use();
  device.close_native();
  return {};
}

holoscan::expected<std::shared_ptr<Device>, holoscan::Error> other_create(
    holoscan::LifecycleContext& context) {
  return create_device(context);
}
holoscan::expected<void, holoscan::Error> other_release(Device& device) noexcept {
  return release_device(device);
}

const Provider& provider() {
  static const Provider value{
      .canonical = {&create_device, &release_device, &ReadinessMixin::ready},
      .different_create = {&other_create, &release_device, &ReadinessMixin::ready},
      .different_release = {&create_device, &other_release, &ReadinessMixin::ready},
      .different_member = {&create_device, &release_device, &ReadinessMixin::other_ready},
      .declarations = local_declarations(),
      .select_state = +[](std::shared_ptr<State> state) { selected_state() = std::move(state); }};
  return value;
}
}  // namespace

NB_MODULE(installed_provider_a, module) {
  namespace nb = nanobind;
  auto type = nb::class_<Device>(module, "Device", nb::is_weak_referenceable())
                  .def_prop_ro("closed", &Device::closed)
                  .def_prop_ro("in_use", [](const Device& device) { return device.in_use(); })
                  .def_prop_ro("sentinel", [](const Device& device) { return device.sentinel(); })
                  .def("consume",
                       [](Device& device) {
                         auto consumed = device.consume();
                         if (!consumed)
                           throw holoscan::RuntimeError{consumed.error()};
                       })
                  .def("close", [](Device& device) {
                    auto use = device.try_acquire_use();
                    if (!use)
                      throw holoscan::RuntimeError{use.error()};
                    device.close_native();
                  });
  const auto& api = provider();
  holoscan::python::register_resource_type<Device>(
      type,
      holoscan::ResourceFactory<Device>{
          api.canonical.create, api.canonical.release, holoscan::LifecycleStage::kConfigure},
      module);
  module.def("external_device", [] {
    auto owner = make_device();
    if (!owner)
      throw holoscan::RuntimeError{owner.error()};
    return std::move(*owner);
  });
  module.attr("_fixture_provider") = nb::capsule(&api, kProviderCapsule);
}
}  // namespace installed_two_dso
