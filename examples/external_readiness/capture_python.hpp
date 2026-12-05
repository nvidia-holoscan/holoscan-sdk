/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <utility>

#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>
#include <holoscan/python/resource_binding.hpp>
#include "capture_resource.hpp"

namespace readiness_demo::capture_python {
using holoscan::RuntimeError;
namespace nb = nanobind;
using readiness_demo::capture::CaptureSession;
using readiness_demo::capture::Configuration;

inline nb::tuple configuration_tuple(const Configuration& value) {
  return nb::make_tuple(value.width,
                        value.height,
                        value.stride,
                        value.format,
                        value.fps_numerator,
                        value.fps_denominator,
                        value.buffers);
}

inline void register_capture(nb::module_& module) {
  auto capture =
      nb::class_<CaptureSession>(module, "ConfiguredCaptureResource")
          .def(
              "__init__",
              [](CaptureSession* self,
                 unsigned width,
                 unsigned height,
                 unsigned stride,
                 unsigned format,
                 unsigned fps_numerator,
                 unsigned fps_denominator,
                 unsigned buffers) {
                new (self) CaptureSession(Configuration{
                    width, height, stride, format, fps_numerator, fps_denominator, buffers});
              },
              nb::kw_only(),
              nb::arg("width") = 8U,
              nb::arg("height") = 2U,
              nb::arg("stride") = 8U,
              nb::arg("format") = 1U,
              nb::arg("fps_numerator") = 30U,
              nb::arg("fps_denominator") = 1U,
              nb::arg("buffers") = 3U)
          .def("fileno", &CaptureSession::fd)
          .def("close", &CaptureSession::close)
          .def_prop_ro("in_use", [](const CaptureSession& self) { return self.in_use(); })
          .def_ro("streaming", &CaptureSession::streaming)
          .def_ro("starts", &CaptureSession::starts)
          .def_ro("stops", &CaptureSession::stops)
          .def_prop_ro(
              "configuration",
              [](const CaptureSession& self) { return configuration_tuple(self.configuration); })
          .def("_claim_default",
               [](CaptureSession& self) {
                 auto lease = self.try_acquire_use();
                 if (!lease)
                   throw RuntimeError{lease.error()};
                 self.default_lease.emplace(std::move(*lease));
               })
          .def("_release_default", [](CaptureSession& self) { self.default_lease.reset(); })
          .def("_operator_start",
               [](CaptureSession& self) {
                 auto started = self.start();
                 if (!started)
                   throw RuntimeError{started.error()};
               })
          .def("_operator_stop", &CaptureSession::stop)
          .def("dequeue", [](CaptureSession& self) {
            auto frame = self.dequeue();
            if (!frame)
              throw RuntimeError{frame.error()};
            nb::dict result;
            result["sequence"] = frame->sequence;
            result["stream_epoch"] = frame->stream_epoch;
            result["capture_time_ns"] = frame->capture_time_ns;
            result["configuration"] = configuration_tuple(frame->configuration);
            result["pixels"] = nb::bytes(frame->pixels.data(), frame->pixels.size());
            return result;
          });
  holoscan::python::register_resource_type<CaptureSession>(capture);
}
}  // namespace readiness_demo::capture_python
