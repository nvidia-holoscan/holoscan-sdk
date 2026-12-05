/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <nanobind/nanobind.h>
#include <cstdint>
#include <holoscan/python/rdma_binding.hpp>
#include <memory>
#include <utility>
#include "channel/process_identity.hpp"
#include "essential/rdma_readiness_internal.hpp"
#include "module_name.hpp"
#include "readiness_bridge.hpp"

namespace nb = nanobind;
namespace hs = holoscan;
namespace rdma = hs::essential;
namespace {
struct ResourcePayload {
  rdma::detail::RDMAResourceOwner owner;
  rdma::BorrowedRDMACompletion view{rdma::borrow_rdma_completion(nullptr, nullptr)};
};
struct PyRdmaResource {
  explicit PyRdmaResource(std::unique_ptr<ResourcePayload> value) : value(std::move(value)) {}
  PyRdmaResource(PyRdmaResource&&) noexcept = default;
  PyRdmaResource(const PyRdmaResource&) = delete;
  ~PyRdmaResource() {
    if (process != hs::channel_internal::current_process_identity()) {
      // Inherited native ownership cannot be retired from the child process.
      [[maybe_unused]] auto* inherited = value.release();
      return;
    }
    const nb::gil_scoped_release release;
    value.reset();
  }
  const std::uint64_t process{hs::channel_internal::current_process_identity()};
  std::unique_ptr<ResourcePayload> value;
};
}  // namespace

NB_MODULE(_rdma_readiness, module) {
  hs::python::bind_class_in_module<PyRdmaResource>(
      module, "holoscan.rdma_readiness", "RDMACompletionResource");
  static const hs::python::detail::RdmaPythonBridge resource_bridge{
      hs::python::detail::kRdmaBridgeAbi,
      sizeof(hs::python::detail::RdmaPythonBridge),
      hs::python::kBindingServicesSdkVersion,
      hs::python::kBindingServicesCompatibility,
      [](const std::shared_ptr<void>& owner, rdma::BorrowedRDMACompletion view) -> nb::object {
        return nb::cast(PyRdmaResource{
            std::make_unique<ResourcePayload>(rdma::detail::RDMAResourceOwner{owner}, view)});
      }};
  module.attr(hs::python::detail::kRdmaBridgeAttribute) =
      nb::capsule(&resource_bridge, hs::python::detail::kRdmaBridgeName);
  hs::python::bind_class_in_module<rdma::RDMACompletionBinding>(
      module, "holoscan.rdma_readiness", "RDMACompletionBinding")
      .def(
          "__init__",
          [](rdma::RDMACompletionBinding* self, std::uint32_t batch) {
            new (self) rdma::RDMACompletionBinding(rdma::RDMACompletionOptions{batch});
          },
          nb::kw_only(),
          nb::arg("acknowledgement_batch_size").noconvert())
      .def(
          "declare",
          [](rdma::RDMACompletionBinding& self, nb::handle spec, nb::handle source) {
            hs::python::detail::BridgeCapsule<hs::python::ReadinessBridge> bridge;
            bridge.load(hs::python::kReadinessBridgeIdentity,
                        hs::python::readiness_bridge_complete);
            struct Declaration {
              rdma::RDMACompletionBinding& binding;
              hs::DoorbellSource& source;
            } value{self, bridge->doorbell(source)};
            bridge->with_spec(spec, &value, [](void* state, hs::OperatorSpec& spec) {
              auto& value = *static_cast<Declaration*>(state);
              value.binding.declare(spec, value.source);
            });
          },
          nb::arg("spec"),
          nb::arg("source"),
          nb::sig("def declare(self, spec: holoscan.OperatorSpec, source: holoscan.DoorbellSource) "
                  "-> None"))
      .def(
          "bind",
          [](rdma::RDMACompletionBinding& self, nb::handle context, nb::handle resource) {
            hs::python::detail::BridgeCapsule<hs::python::ReadinessBridge> bridge;
            bridge.load(hs::python::kReadinessBridgeIdentity,
                        hs::python::readiness_bridge_complete);
            struct Attachment {
              rdma::RDMACompletionBinding& binding;
              nb::handle resource;
            } value{self, resource};
            bridge->with_lifecycle(context, &value, [](void* state, hs::LifecycleContext& context) {
              auto& value = *static_cast<Attachment*>(state);
              if (!nb::isinstance<PyRdmaResource>(value.resource)) {
                static_cast<void>(rdma::detail::RdmaBindingAccess::bind(
                    value.binding,
                    context,
                    hs::make_unexpected(hs::Error{hs::ErrorCode::kInvalidArgument,
                                                  "RDMA_NATIVE_RESOURCE_REQUIRED"})));
                throw nb::type_error("RDMA_NATIVE_RESOURCE_REQUIRED");
              }
              auto& resource = nb::cast<PyRdmaResource&>(value.resource);
              hs::LifecycleStatus status{};
              if (resource.process != hs::channel_internal::current_process_identity() ||
                  !resource.value)
                status = rdma::detail::RdmaBindingAccess::bind(
                    value.binding, context, hs::make_unexpected(hs::Error{hs::ErrorCode::kClosed}));
              else
                // The lifecycle bridge invokes this visitor with the GIL held, serializing
                // first-bind loader acquisition on a shared Python resource wrapper.
                status = rdma::detail::RdmaBindingAccess::bind_owned(
                    value.binding, context, resource.value->view, resource.value->owner);
              if (status != hs::LifecycleStatus::kOk)
                throw hs::RuntimeError{
                    hs::Error{hs::ErrorCode::kLifecycleStageFailed, "RDMA_BIND_FAILED"}};
            });
          },
          nb::arg("context"),
          nb::arg("resource"),
          nb::sig("def bind(self, context: holoscan.lifecycle.LifecycleContext, resource: "
                  "holoscan.rdma_readiness.RDMACompletionResource) -> None"));
}
