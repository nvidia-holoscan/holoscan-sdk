/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <nanobind/nanobind.h>

#include <atomic>
#include <latch>
#include <memory>
#include <optional>
#include <thread>
#include <utility>

#include <holoscan/python/callback_binding.hpp>

#include "native_operator.hpp"

namespace holoscan::python::test {
namespace nb = nanobind;
namespace {
struct CallbackCounts {
  std::atomic<unsigned> disconnects{0U};
  std::atomic<unsigned> drains{0U};
};

CallbackCounts& callback_counts() noexcept {
  static constinit CallbackCounts counts{};
  return counts;
}

// A deterministic, one-shot native vendor callback. The worker enters before install returns,
// then must acquire the GIL. Disconnect prohibits future entry; drain joins the entered callback.
class NativePythonSubscription {
 public:
  NativePythonSubscription(std::optional<essential::CallbackEmitter> emitter, nb::handle callback)
      : callback_(callback), worker_([this, emitter = std::move(emitter)] {
          entered_.count_down();
          const nb::gil_scoped_acquire gil;
          if (!gil.is_valid())
            return;
          try {
            if (emitter)
              callback_.borrow()(*emitter);
            else
              callback_.borrow()(nb::none());
          } catch (const nb::python_error& error) {
            if (emitter)
              static_cast<void>(emitter->fail(Error{ErrorCode::kFailure, error.what()}));
          }
        }) {
    entered_.wait();
  }
  void disconnect() noexcept { ++callback_counts().disconnects; }
  void drain() noexcept {
    worker_.join();
    callback_ = GilSafeObject{};
    ++callback_counts().drains;
  }

 private:
  std::latch entered_{1};
  GilSafeObject callback_;
  std::thread worker_;
};
}  // namespace

void init_callback_test_support(nb::module_& module) {
  module.def("_native_callback_registration", [](nb::handle emitter, nb::handle callback) {
    if (PyCallable_Check(callback.ptr()) == 0)
      throw nb::type_error("callback required");
    auto native = std::make_shared<NativePythonSubscription>(callback_emitter(emitter), callback);
    return callback_registration(essential::CallbackRegistration::own(std::move(native)));
  });
  module.def("_registration_transfer_cleanup", [](nb::handle callback, bool bad_loader) {
    if (PyCallable_Check(callback.ptr()) == 0)
      throw nb::type_error("callback required");
    auto native = std::make_shared<NativePythonSubscription>(std::nullopt, callback);
    auto registration = essential::CallbackRegistration::own(std::move(native));
    if (!bad_loader)
      return callback_registration(std::move(registration));
    // Negative control: the same new-layout validator, deliberately scoped too narrowly. Its
    // exporter owners unwind before the native error guard releases the GIL and drains.
    try {
      detail::BridgeCapsule<detail::CallbackPythonBridge> bridge;
      bridge.load(detail::kCallbackBridgeIdentity, detail::callback_bridge_complete);
      return bridge->registration(std::move(registration));
    } catch (...) {
      const nb::gil_scoped_release release;
      registration = essential::CallbackRegistration{};
      throw;
    }
  });
  module.def("_reset_callback_counts", [] {
    auto& counts = callback_counts();
    counts.disconnects = counts.drains = 0U;
  });
  module.def("_callback_counts", [] {
    const auto& counts = callback_counts();
    return nb::make_tuple(counts.disconnects.load(), counts.drains.load());
  });
}
}  // namespace holoscan::python::test

NB_MODULE(_callback_test_support, module) {
  holoscan::python::test::init_callback_test_support(module);
}
