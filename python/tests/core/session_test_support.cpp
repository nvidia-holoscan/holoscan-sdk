/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "session_test_support.hpp"

#include <nanobind/stl/shared_ptr.h>

#include <memory>
#include <string_view>
#include <utility>

#include <holoscan/python/binding_services_compatibility.hpp>
#include "../../holoscan/core/binding_services.hpp"
#include "../../holoscan/core/session_loop_probe.hpp"
#include "runtime/runtime_test_access.hpp"
#include "runtime/runtime_test_controls.hpp"

namespace holoscan::python::test {

void init_session_test_support(nanobind::module_& module) {
  module.def(
      "_exercise_loop_probe_cache",
      [](nanobind::handle original, nanobind::handle factory, nanobind::handle reentrant_factory) {
        using detail::RunningLoopState;
        detail::SessionLoopProbe probe;
        // Every local capsule dies before its slot. No test capsule escapes this helper.
        nanobind::dict owner;
        nanobind::dict result;
        probe.install(owner, original);
        PyDict_DelItemString(owner.ptr(), detail::SessionLoopProbe::kCallableAttribute);
        result["original_after_attribute_removal"] = probe.probe() == RunningLoopState::kAbsent;

        nanobind::object old_capsule = owner[detail::SessionLoopProbe::kOwnerAttribute];
        probe.install(owner, original);
        old_capsule.reset();
        result["newer_capsule_survives_old_destruction"] = probe.available();
        PyDict_DelItemString(owner.ptr(), detail::SessionLoopProbe::kOwnerAttribute);
        result["missing_owner_unknown"] =
            !probe.available() && probe.probe() == RunningLoopState::kUnknown;

        nanobind::object ephemeral = nanobind::borrow<nanobind::object>(factory)();
        const auto weak =
            nanobind::steal<nanobind::object>(PyWeakref_NewRef(ephemeral.ptr(), nullptr));
        probe.install(owner, ephemeral);
        ephemeral.reset();
        PyDict_DelItemString(owner.ptr(), detail::SessionLoopProbe::kCallableAttribute);
        result["ephemeral_collected"] = weak().is_none();
        result["dead_referent_unknown"] =
            probe.available() && probe.probe() == RunningLoopState::kUnknown;

        nanobind::object reentrant = nanobind::borrow<nanobind::object>(reentrant_factory)(owner);
        probe.install(owner, reentrant);
        reentrant.reset();
        result["reentrant_result"] = probe.probe() == RunningLoopState::kRunning;
        result["reentrant_invalidated"] = !probe.available();
        return result;
      });
  module.def("_probe_loop_with_pending_error", [](nanobind::handle callable) {
    detail::SessionLoopProbe probe;
    const nanobind::dict owner;
    probe.install(owner, callable);
    const auto sentinel = nanobind::module_::import_("builtins")
                              .attr("RuntimeError")("loop probe pending-error sentinel");
    PyErr_SetObject(PyExc_RuntimeError, sentinel.ptr());
    const auto state = probe.probe();
    PyObject* observed = PyErr_GetRaisedException();
    const bool preserved = observed == sentinel.ptr();
    Py_XDECREF(observed);
    return nanobind::make_tuple(static_cast<int>(state), preserved);
  });
  module.def("_destroy_session_with_pending_error", [](nanobind::handle factory) {
    // The factory transfers the last session front to this non-installed witness. Exercise the
    // actual production destructor with a pre-existing Python error, then clear it for return.
    nanobind::object session = nanobind::borrow<nanobind::object>(factory)();
    const auto sentinel = nanobind::module_::import_("builtins")
                              .attr("RuntimeError")("session destructor pending-error sentinel");
    PyErr_SetObject(PyExc_RuntimeError, sentinel.ptr());
    session.reset();
    PyObject* observed = PyErr_GetRaisedException();
    const bool preserved = observed == sentinel.ptr();
    Py_XDECREF(observed);
    return preserved;
  });
  using Control = holoscan::detail::RuntimeWaitTestControl;
  nanobind::class_<Control>(module, "_SessionJoinGate")
      .def("wait_for_join_owner",
           [](Control& control) {
             const nanobind::gil_scoped_release release;
             return control.wait_for_join_owner();
           })
      .def("release_join_owner", &Control::release_join_owner);
  module.def("_with_session_join_gate", [](const nanobind::object& original) {
    // A native ExecutionPlan copy borrows hosted state. Give its distinct Python front the same
    // independently adopted, GC-visible roots as ordinary compiled and testing Plan fronts.
    const auto core = nanobind::module_::import_("holoscan._core");
    const nanobind::object capsule = core.attr("_binding_services");
    if (PyCapsule_IsValid(capsule.ptr(), kBindingServicesCapsule) == 0) {
      throw nanobind::import_error("session join gate requires matching Core binding services");
    }
    const auto* services = static_cast<const BindingServices*>(
        PyCapsule_GetPointer(capsule.ptr(), kBindingServicesCapsule));
    if (services == nullptr || services->abi_version != kBindingServicesAbi ||
        services->size != sizeof(BindingServices) || services->sdk_version == nullptr ||
        std::string_view(services->sdk_version) != HOLOSCAN_PYTHON_SERVICES_VERSION ||
        services->compatibility_id == nullptr ||
        std::string_view(services->compatibility_id) != kBindingServicesCompatibility ||
        services->adopt_owner_carrier == nullptr) {
      throw nanobind::import_error("session join gate requires matching Core binding services");
    }
    const auto& plan = nanobind::cast<const ExecutionPlan&>(original);
    auto control = std::make_shared<Control>();
    auto copied = holoscan::detail::RuntimeTestPlanAccess::enable_wait_interleaving(plan, control);
    nanobind::object result = nanobind::cast(std::move(copied));
    constexpr const char* owners_attribute = "__holoscan_constructor_callbacks__";
    if (nanobind::hasattr(original, owners_attribute)) {
      services->adopt_owner_carrier(result, original.attr(owners_attribute));
    }
    return nanobind::make_tuple(std::move(result), std::move(control));
  });
}

}  // namespace holoscan::python::test
