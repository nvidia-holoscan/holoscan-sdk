/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <memory>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <holoscan/python/callback_binding.hpp>
#include <holoscan/python/resource_binding.hpp>
#include "callback_backend.hpp"
#include "capture_python.hpp"
#include "demo_resources.hpp"

NB_MODULE(readiness_demo_native, module) {
  namespace nb = nanobind;
  readiness_demo::capture_python::register_capture(module);
  nb::class_<readiness_demo::CallbackBackend>(module, "CallbackBackend")
      .def("activate", &readiness_demo::CallbackBackend::activate)
      .def("verify", &readiness_demo::CallbackBackend::verify);
  module.def("make_callback_backend",
             [] { return std::make_shared<readiness_demo::CallbackBackend>(); });
  module.def(
      "install_callback",
      [](const std::shared_ptr<readiness_demo::CallbackBackend>& backend, nb::handle emitter) {
        return holoscan::python::callback_registration(readiness_demo::CallbackBackend::install(
            backend, holoscan::python::callback_emitter(emitter)));
      });
  using readiness_demo::PipeBurst;
  using readiness_demo::SampledWork;
  auto pipe = nb::class_<PipeBurst>(module, "PipeBurst")
                  .def(nb::init<bool>(), nb::arg("preload") = true)
                  .def("send_burst", &PipeBurst::send_burst)
                  .def("fileno", &PipeBurst::fileno)
                  .def("consume", &PipeBurst::consume)
                  .def_prop_ro("consumed", &PipeBurst::consumed)
                  .def_prop_ro("in_use", &PipeBurst::in_use);
  holoscan::python::register_resource_type<PipeBurst>(pipe);
  auto work =
      nb::class_<SampledWork>(module, "SampledWork")
          .def(nb::init<bool>(), nb::arg("backlog"))
          .def("activate", &SampledWork::activate)
          .def("set_status", &SampledWork::set_status)
          .def("wait_held", &SampledWork::wait_held, nb::call_guard<nb::gil_scoped_release>())
          .def("wait_false", &SampledWork::wait_false, nb::call_guard<nb::gil_scoped_release>())
          .def_prop_ro("remaining", &SampledWork::remaining)
          .def_prop_ro("evaluations", &SampledWork::evaluations)
          .def_prop_ro("activations", &SampledWork::activations)
          .def_prop_ro("in_use", &SampledWork::in_use);
  holoscan::python::register_resource_type<SampledWork>(work);
  module.def(
      "work_condition",
      [](nb::handle slot, holoscan::ConditionOptions options) {
        return holoscan::python::resource_condition<SampledWork>(
            slot, "ready", &SampledWork::ready, options);
      },
      nb::arg("slot"),
      nb::arg("options"));
}
