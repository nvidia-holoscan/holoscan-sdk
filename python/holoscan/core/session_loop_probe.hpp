/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <nanobind/nanobind.h>

#include <memory>

namespace holoscan::python::detail {

// Destructors may run while Python already has an exception. Probe/warning errors are secondary.
class PreservePythonError final {
 public:
  PreservePythonError() noexcept : error_{PyErr_GetRaisedException()} {}
  ~PreservePythonError() noexcept {
    PyErr_Clear();
    PyErr_SetRaisedException(error_);
  }
  PreservePythonError(const PreservePythonError&) = delete;
  PreservePythonError& operator=(const PreservePythonError&) = delete;

 private:
  PyObject* error_{};
};

enum class RunningLoopState { kAbsent, kRunning, kUnknown };

// One Core-owned slot borrows a capsule-owned payload. The callable's strong ownership is visible
// in the module dictionary; the payload owns only a callback-free weakref. All accesses hold the
// GIL. This process-local cache does not establish subinterpreter/free-threaded support.
// Representative: test_loop_probe_cache_ownership_and_reentrant_invalidation.
class SessionLoopProbe final {
 public:
  static constexpr const char* kCallableAttribute = "_session_loop_probe_callable";
  static constexpr const char* kOwnerAttribute = "_session_loop_probe_owner";

  constexpr SessionLoopProbe() noexcept = default;
  SessionLoopProbe(const SessionLoopProbe&) = delete;
  SessionLoopProbe& operator=(const SessionLoopProbe&) = delete;

  // Ordinary initialization only. The slot must outlive every capsule installed into it.
  void install(const nanobind::dict& owner, nanobind::handle callable) {
    auto weak = nanobind::steal<nanobind::object>(PyWeakref_NewRef(callable.ptr(), nullptr));
    if (!weak.is_valid()) {
      throw nanobind::python_error();
    }
    auto payload = std::make_unique<Payload>(Payload{this, weak.ptr()});
    const nanobind::capsule capsule(payload.get(), [](void* address) noexcept {
      auto* value = static_cast<Payload*>(address);
      if (value->slot->payload_ == value) {
        value->slot->payload_ = nullptr;
      }
      // Interpreter teardown may have made Python reference operations unsafe. Clear the raw
      // slot regardless, matching the other Python-owning deleters' late-finalization boundary.
      if (nanobind::is_alive()) {
        Py_DECREF(value->weak);
      }
      delete value;
    });
    static_cast<void>(weak.release());
    auto* installed = payload.release();
    owner[kCallableAttribute] = callable;
    owner[kOwnerAttribute] = capsule;
    // Publishing only after dictionary ownership succeeds also handles a replacement capsule:
    // destruction of the old payload cannot subsequently clear this identity.
    payload_ = installed;
  }

  [[nodiscard]] bool available() const noexcept { return payload_ != nullptr; }

  [[nodiscard]] RunningLoopState probe() const noexcept {
    const PreservePythonError preserve;
    if (payload_ == nullptr) {
      return RunningLoopState::kUnknown;
    }
    // Retain before any Python call. The call may reenter Python and destroy the owning capsule;
    // never access payload_ or its contents again during this probe.
    const auto weak = nanobind::borrow<nanobind::object>(payload_->weak);
    const auto callable = nanobind::steal<nanobind::object>(PyObject_CallNoArgs(weak.ptr()));
    if (!callable.is_valid() || callable.is_none()) {
      return RunningLoopState::kUnknown;
    }
    const auto loop = nanobind::steal<nanobind::object>(PyObject_CallNoArgs(callable.ptr()));
    if (loop.is_valid()) {
      return RunningLoopState::kRunning;
    }
    return PyErr_ExceptionMatches(PyExc_RuntimeError) != 0 ? RunningLoopState::kAbsent
                                                           : RunningLoopState::kUnknown;
  }

 private:
  struct Payload {
    SessionLoopProbe* slot;
    PyObject* weak;
  };
  Payload* payload_{};
};

}  // namespace holoscan::python::detail
