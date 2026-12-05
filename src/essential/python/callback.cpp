/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <nanobind/nanobind.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include <holoscan/core/parameter_schema.hpp>
#include <holoscan/python/callback_binding.hpp>
#include <string_view>

#include "channel/process_identity.hpp"
#include "essential/callback_readiness_internal.hpp"
#include "module_name.hpp"
#include "native_operator.hpp"
#include "readiness_bridge.hpp"

namespace nb = nanobind;
namespace hs = holoscan;
namespace readiness = hs::essential;

namespace {
struct PyCallbackRegistration {
  explicit PyCallbackRegistration(
      std::unique_ptr<readiness::CallbackRegistration> registration) noexcept
      : value(std::move(registration)) {}
  PyCallbackRegistration(PyCallbackRegistration&&) noexcept = default;
  PyCallbackRegistration(const PyCallbackRegistration&) = delete;
  ~PyCallbackRegistration() {
    if (process != hs::channel_internal::current_process_identity()) {
      // The child has no authority to join parent backend threads or release their captures.
      [[maybe_unused]] auto* inherited = value.release();
      return;
    }
    // This wrapper is destroyed by Python with the GIL held. Moved-from native temporaries
    // contain no registration. Runtime consumes the native value before returning from install.
    if (value) {
      const nb::gil_scoped_release release;
      value.reset();
    }
  }
  const std::uint64_t process{hs::channel_internal::current_process_identity()};
  std::unique_ptr<readiness::CallbackRegistration> value;
};

hs::Error snapshot_error(nb::handle error) {
  if (!PyExceptionInstance_Check(error.ptr()))
    throw nb::type_error("CALLBACK_EXCEPTION_REQUIRED");
  hs::ErrorCode code = hs::ErrorCode::kFailure;
  auto sdk_error = nb::module_::import_("holoscan.errors").attr("HoloscanError");
  if (nb::isinstance(error, sdk_error) && nb::hasattr(error, "code")) {
    code = nb::cast<hs::ErrorCode>(error.attr("code"));
    if (code == hs::ErrorCode::kSuccess)
      code = hs::ErrorCode::kFailure;
  }
  const nb::str kind = nb::str(error.attr("__class__").attr("__name__"));
  const nb::str message = nb::str(error);
  const auto bounded_text = [](const nb::str& value, std::size_t bound) {
    // Python text can contain surrogateescaped native paths. Bound code points before
    // encoding so even escaped text uses bounded temporary storage, then retain whole UTF-8.
    const nb::object prefix =
        nb::steal(PyUnicode_Substring(value.ptr(), 0, static_cast<Py_ssize_t>(bound)));
    if (!prefix.is_valid())
      throw nb::python_error{};
    const nb::object encoded =
        nb::steal(PyUnicode_AsEncodedString(prefix.ptr(), "utf-8", "backslashreplace"));
    if (!encoded.is_valid())
      throw nb::python_error{};
    char* text{};
    Py_ssize_t size{};
    if (PyBytes_AsStringAndSize(encoded.ptr(), &text, &size) != 0)
      throw nb::python_error{};
    const std::string_view bytes{text, static_cast<std::size_t>(size)};
    auto count = std::min(bytes.size(), bound);
    while (count != 0U && !hs::detail::valid_utf8(bytes.substr(0, count)))
      --count;
    return std::string{bytes.substr(0, count)};
  };
  auto text = bounded_text(kind, 127U);
  text += ": ";
  text += bounded_text(message, 511U - text.size());
  return hs::Error{code, std::move(text)};
}
hs::expected<readiness::CallbackRegistration, hs::Error> invoke_callback_installer(
    const hs::GilSafeObject& installer, readiness::CallbackEmitter emitter) {
  if (!nb::is_alive())
    return hs::make_unexpected(hs::Error{hs::ErrorCode::kClosed});
  const nb::gil_scoped_acquire gil;
  if (!gil.is_valid())
    return hs::make_unexpected(hs::Error{hs::ErrorCode::kClosed});
  try {
    const nb::object result = installer.borrow()(std::move(emitter));
    if (!nb::isinstance<PyCallbackRegistration>(result))
      return hs::make_unexpected(
          hs::Error{hs::ErrorCode::kInvalidArgument, "CALLBACK_NATIVE_REGISTRATION_REQUIRED"});
    auto& registration = nb::cast<PyCallbackRegistration&>(result);
    if (registration.process != hs::channel_internal::current_process_identity())
      return hs::make_unexpected(
          hs::Error{hs::ErrorCode::kClosed, "CALLBACK_REGISTRATION_PARENT_PROCESS"});
    if (!registration.value)
      return hs::make_unexpected(
          hs::Error{hs::ErrorCode::kClosed, "CALLBACK_REGISTRATION_CONSUMED"});
    auto accepted = std::move(*registration.value);
    registration.value.reset();
    return accepted;
  } catch (const nb::python_error& error) {
    return hs::make_unexpected(snapshot_error(error.value()));
  }
}
}  // namespace

void init_callback_readiness(nb::module_& module) {
  hs::python::bind_class_in_module<readiness::CallbackEmitter>(
      module, "holoscan.readiness", "CallbackEmitter")
      .def("post",
           [](const readiness::CallbackEmitter& self) {
             if (auto result = self.post(); !result) {
               throw hs::RuntimeError{result.error()};
             }
           })
      .def(
          "fail",
          [](const readiness::CallbackEmitter& self, nb::handle error) {
            if (auto result = self.fail(snapshot_error(error)); !result) {
              throw hs::RuntimeError{result.error()};
            }
          },
          nb::arg("error"),
          nb::sig("def fail(self, error: Exception) -> None"));
  hs::python::bind_class_in_module<PyCallbackRegistration>(
      module, "holoscan.readiness", "CallbackRegistration");
  static const hs::python::detail::CallbackPythonBridge provider_bridge{
      hs::python::detail::kCallbackBridgeAbi,
      sizeof(hs::python::detail::CallbackPythonBridge),
      hs::python::kBindingServicesSdkVersion,
      hs::python::kBindingServicesCompatibility,
      [](readiness::CallbackRegistration&& registration) -> nb::object {
        // The incoming reference remains owned by callback_registration's GIL-safe error guard
        // if allocation fails before ownership transfers into the Python wrapper.
        return nb::cast(PyCallbackRegistration{
            std::make_unique<readiness::CallbackRegistration>(std::move(registration))});
      },
      [](nb::handle emitter) { return nb::cast<readiness::CallbackEmitter>(emitter); }};
  module.attr(hs::python::detail::kCallbackBridgeAttribute) =
      nb::capsule(&provider_bridge, hs::python::detail::kCallbackBridgeName);

  hs::python::bind_class_in_module<readiness::CallbackNotificationBinding>(
      module, "holoscan.readiness", "CallbackNotificationBinding")
      .def(nb::init<>())
      .def(
          "declare",
          [](readiness::CallbackNotificationBinding& self, nb::handle spec, nb::handle source) {
            hs::python::detail::BridgeCapsule<hs::python::ReadinessBridge> bridge;
            bridge.load(hs::python::kReadinessBridgeIdentity,
                        hs::python::readiness_bridge_complete);
            struct Declaration {
              readiness::CallbackNotificationBinding& binding;
              hs::NotificationSource& source;
            } declaration{self, bridge->notification(source)};
            bridge->with_spec(spec, &declaration, [](void* state, hs::OperatorSpec& native) {
              auto& value = *static_cast<Declaration*>(state);
              value.binding.declare(native, value.source);
            });
          },
          nb::arg("spec"),
          nb::arg("source"),
          nb::sig("def declare(self, spec: holoscan.OperatorSpec, source: "
                  "holoscan.NotificationSource) -> None"))
      .def(
          "bind",
          [](readiness::CallbackNotificationBinding& self,
             nb::handle context,
             nb::handle installer) {
            hs::python::detail::BridgeCapsule<hs::python::ReadinessBridge> bridge;
            bridge.load(hs::python::kReadinessBridgeIdentity,
                        hs::python::readiness_bridge_complete);
            struct Attachment {
              readiness::CallbackNotificationBinding& binding;
              nb::handle installer;
            } attachment{self, installer};
            bridge->with_lifecycle(
                context, &attachment, [](void* state, hs::LifecycleContext& native) {
                  auto& value = *static_cast<Attachment*>(state);
                  auto admitted =
                      readiness::detail::CallbackBindingAccess::preflight(value.binding, native);
                  if (!admitted)
                    throw hs::RuntimeError{admitted.error()};
                  if (!*admitted)
                    return;
                  if (PyCallable_Check(value.installer.ptr()) == 0) {
                    static_cast<void>(value.binding.bind(
                        native,
                        std::function<hs::expected<readiness::CallbackRegistration, hs::Error>(
                            readiness::CallbackEmitter)>{}));
                    throw nb::type_error("CALLBACK_INSTALLER_REQUIRED");
                  }
                  auto status = value.binding.bind(
                      native,
                      [installer =
                           hs::GilSafeObject{value.installer}](readiness::CallbackEmitter emitter)
                          -> hs::expected<readiness::CallbackRegistration, hs::Error> {
                        return invoke_callback_installer(installer, std::move(emitter));
                      });
                  if (status != hs::LifecycleStatus::kOk)
                    throw hs::RuntimeError{
                        hs::Error{hs::ErrorCode::kLifecycleStageFailed, "CALLBACK_BIND_FAILED"}};
                });
          },
          nb::arg("context"),
          nb::arg("installer"),
          nb::sig("def bind(self, context: holoscan.lifecycle.LifecycleContext, installer: "
                  "typing.Callable[[holoscan.readiness.CallbackEmitter], "
                  "holoscan.readiness.CallbackRegistration]) -> None"));
}
