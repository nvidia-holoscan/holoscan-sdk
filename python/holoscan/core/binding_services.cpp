// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "binding_services.hpp"

#include <holoscan/python/binding_services_compatibility.hpp>
#include <memory>

#include "../../../src/channel/process_identity.hpp"
#include "callback_ownership.hpp"

#include <holoscan/core/errors.hpp>

#include "../../../src/runtime/runtime_callback_context.hpp"
#include "dl_converter.hpp"
#include "graph.hpp"
#include "native_io.hpp"
#include "payload.hpp"
#include "py_object_payload.hpp"
#include "schema_value.hpp"
#include "session_reaper.hpp"
#include "tensor_authoring.hpp"

namespace holoscan::python {
namespace {

authoring::ForeignPayloadValue object_from_python(nb::handle value) {
  return authoring::ForeignPayloadValue::from(PyObjectPayload{value});
}

nb::object object_to_python(const authoring::ForeignPayloadValue& value) {
  const auto* payload = value.get<PyObjectPayload>();
  if (payload == nullptr) {
    throw RuntimeError{Error{ErrorCode::kInvalidArgument, "AUTHORING_PAYLOAD_VALUE_TYPE_MISMATCH"}};
  }
  return payload->borrow();
}

Tensor tensor_from_python(nb::handle value) {
  return *as_tensor(nb::borrow<nb::object>(value));
}

nb::object schema_to_python(const authoring::ForeignSchemaValue& value, nb::handle type) {
  return materialize_python_schema(value, GilSafeObject{type});
}

class HostedRetirement final : public detail::RunSessionReaper::Retirement {
 public:
  HostedRetirement(CleanupOperations operations, nb::handle module)
      : module_(module), operations_(operations) {}
  ~HostedRetirement() noexcept override { operations_.destroy(operations_.state); }
  void request_stop() noexcept override { operations_.request_stop(operations_.state); }
  void join() override { operations_.join(operations_.state); }

 private:
  GilSafeObject module_;
  CleanupOperations operations_;
};

void* prepare_cleanup(CleanupOperations operations, nb::handle module) {
  // The matched caller already acquired its carrier pin (and drained retired owners) before
  // taking its Harness lock. Ticket preparation must not run Python finalizers under that lock.
  static_cast<void>(detail::RunSessionReaper::instance());
  return new HostedRetirement{operations, module};
}
void enqueue_cleanup(void* ticket) noexcept {
  try {
    detail::RunSessionReaper::instance().enqueue(
        std::unique_ptr<detail::RunSessionReaper::Retirement>{
            static_cast<HostedRetirement*>(ticket)});
  } catch (...) {  // NOLINT(bugprone-empty-catch)
    // Initialization was attempted before live work. Preserve the entire owner if an exceptional
    // process-local reinitialization cannot create a worker; destroying it here could self-join.
  }
}
void destroy_cleanup(void* ticket) noexcept {
  delete static_cast<HostedRetirement*>(ticket);
}

// The active native attempt pins the carrier itself before releasing the GIL. Last-pin
// destruction only queues preallocated ownership; Python finalizers run through the existing
// reaper's interpreter drain, outside Harness/join/lifecycle locks.
class CarrierRetirement final : public detail::RunSessionReaper::Retirement {
 public:
  explicit CarrierRetirement(nb::handle carrier) : carrier_(carrier) {}
  void request_stop() noexcept override {}
  void join() override {}

 private:
  GilSafeObject carrier_;
};

std::shared_ptr<void> pin_owner_carrier(nb::handle carrier) {
  auto& reaper = detail::RunSessionReaper::instance();
  detail::RunSessionReaper::destroy_retired();
  auto ticket = std::make_unique<CarrierRetirement>(carrier);
  const auto pid = channel_internal::current_process_identity();
  return std::shared_ptr<void>{
      ticket.release(), [&reaper, pid](void* value) noexcept {
        if (channel_internal::current_process_identity() == pid)
          reaper.enqueue(std::unique_ptr<detail::RunSessionReaper::Retirement>{
              static_cast<CarrierRetirement*>(value)});
      }};
}

const BindingServices kServices{
    kBindingServicesAbi,
    sizeof(BindingServices),
    HOLOSCAN_PYTHON_SERVICES_VERSION,
    kBindingServicesCompatibility,
    &add_python_operator,
    &make_python_object_carrier,
    &pin_owner_carrier,
    &adopt_python_object_carrier,
    &payload_scalar_from_python,
    &payload_scalar_to_python,
    &object_from_python,
    &object_to_python,
    &tensor_from_python,
    &python_schema_value,
    &schema_to_python,
    &python_sample,
    &python_sample,
    &python_sample,
    &python_sample,
    &python_connection_options,
    [](nb::handle value) { return nb::cast<const PyTensorInputSpec&>(value).value(); },
    [](nb::handle value) { return nb::cast<const PyTensorOutputSpec&>(value).value(); },
    &prepare_cleanup,
    &enqueue_cleanup,
    &destroy_cleanup,
    &holoscan::detail::runtime_callback_context_restricted,
    &read_lifecycle_policy,
    &wrap_operator_ref,
    &read_operator_ref,
    &wrap_lifecycle_control};

}  // namespace

void init_binding_services(nb::module_& module) {
  module.attr("_binding_services") = nb::capsule(&kServices, kBindingServicesCapsule);
}

}  // namespace holoscan::python
