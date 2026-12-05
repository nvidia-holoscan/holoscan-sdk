/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Real Tensor exports with counted ownership and controlled DLPack protocol failures.
// Representative: test_c_exchange_rejection_releases_only_claimed_exports and
// test_sdk_c_exchange_borrowed_export_of_native_owned_storage in test_tensor.py.

#include "dlpack_producer_support.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

#include <nanobind/stl/string.h>

#include <holoscan/core/domain/tensor.hpp>
#include <holoscan/core/errors.hpp>
#include <holoscan/memory/tensor_storage.hpp>
#include <holoscan/memory/unbounded_allocator.hpp>

namespace holoscan::python_test_support {
namespace {
namespace nb = nanobind;

// Shared observations survive export destruction for exactly-once ownership assertions.
struct ExportCounts {
  std::atomic_uint32_t calls{};
  std::atomic_uint32_t deletions{};
};

// Retains a real Tensor export, so even failure tests use valid producer-owned storage.
// Representative: test_c_exchange_export_lives_until_last_imported_tensor_owner.
struct CountedExport {
  using Owner = std::unique_ptr<DLManagedTensorVersioned, void (*)(DLManagedTensorVersioned*)>;
  CountedExport(Owner value, std::shared_ptr<ExportCounts> counters)
      : original(std::move(value)), counts(std::move(counters)), tensor(*original) {
    tensor.manager_ctx = this;
    tensor.deleter = [](DLManagedTensorVersioned* managed) {
      const std::unique_ptr<CountedExport> owner{static_cast<CountedExport*>(managed->manager_ctx)};
      ++owner->counts->deletions;
    };
  }

  Owner original;
  std::shared_ptr<ExportCounts> counts;
  DLManagedTensorVersioned tensor;
};

// Owns the source and one selected protocol fault across export and capsule handoff.
// Representative: test_versioned_python_dlpack_rejection_leaves_ownership_with_capsule.
struct ProducerState {
  ProducerState(Tensor value, std::string failure)
      : source(std::move(value)), mode(std::move(failure)) {}

  [[nodiscard]] std::unique_ptr<CountedExport> export_tensor() {
    auto exported = source.to_dlpack_versioned();
    if (!exported) {
      throw RuntimeError{std::move(exported).error()};
    }
    auto owner = std::make_unique<CountedExport>(
        CountedExport::Owner{*exported, (*exported)->deleter}, counts);
    if (mode == "managed_version") {
      owner->tensor.version.major = DLPACK_MAJOR_VERSION + 1U;
    }
    return owner;
  }

  Tensor source;
  std::string mode;
  std::shared_ptr<ExportCounts> counts = std::make_shared<ExportCounts>();
};

nb::object export_capsule(ProducerState& state) {
  ++state.counts->calls;
  auto owner = state.export_tensor();
  PyObject* capsule = PyCapsule_New(&owner->tensor, "dltensor_versioned", [](PyObject* value) {
    // A consumer renames a claimed capsule; only an unclaimed capsule owns the export.
    if (PyCapsule_IsValid(value, "dltensor_versioned") != 0) {
      auto* managed =
          static_cast<DLManagedTensorVersioned*>(PyCapsule_GetPointer(value, "dltensor_versioned"));
      managed->deleter(managed);
    }
  });
  if (capsule == nullptr) {
    throw nb::python_error();
  }
  (void)owner.release();
  return nb::steal<nb::object>(capsule);
}

// Hand off real backing or inject a protocol fault before or after ownership transfer.
// Representative: test_c_exchange_rejection_releases_only_claimed_exports.
int export_managed(void* object, DLManagedTensorVersioned** out) noexcept {
  *out = nullptr;
  try {
    auto& state = nb::cast<ProducerState&>(
        nb::borrow<nb::object>(static_cast<PyObject*>(object)).attr("state"));
    ++state.counts->calls;
    if (state.mode == "python_error") {
      PyErr_SetString(PyExc_ValueError, "controlled producer export failure");
      return -1;
    }
    if (state.mode == "bare_error") {
      return -1;
    }
    if (state.mode == "null_export") {
      return 0;
    }
    auto owner = state.export_tensor();
    *out = &owner->tensor;
    (void)owner.release();
    return 0;
  } catch (nb::python_error& error) {
    error.restore();
  } catch (const std::exception& error) {
    PyErr_SetString(PyExc_RuntimeError, error.what());
  }
  return -1;
}

int current_stream(DLDeviceType, std::int32_t, void** stream) {
  *stream = nullptr;
  return 0;
}

int failed_stream(DLDeviceType, std::int32_t, void**) {
  PyErr_SetString(PyExc_ValueError, "controlled producer stream failure");
  return -1;
}

int unsupported_allocation(DLTensor*, DLManagedTensorVersioned** out, void* context,
                           void (*set_error)(void*, const char*, const char*)) {
  *out = nullptr;
  set_error(context, "BufferError", "test producer does not allocate");
  return -1;
}

int unsupported_import(DLManagedTensorVersioned* managed, void** out) {
  *out = nullptr;
  managed->deleter(managed);
  PyErr_SetString(PyExc_BufferError, "test producer does not import");
  return -1;
}

nb::capsule exchange_api(const std::string& mode) {
  // API tables have process lifetime, as required by the exchange protocol.
  static const DLPackExchangeAPI valid{
      {DLPackVersion{DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION}, nullptr},
      &unsupported_allocation,
      &export_managed,
      &unsupported_import,
      nullptr,
      &current_stream};
  static const DLPackExchangeAPI bad_version = [] {
    auto api = valid;
    ++api.header.version.major;
    return api;
  }();
  static const DLPackExchangeAPI incomplete = [] {
    auto api = valid;
    api.current_work_stream = nullptr;
    return api;
  }();
  static const DLPackExchangeAPI bad_stream = [] {
    auto api = valid;
    api.current_work_stream = &failed_stream;
    return api;
  }();
  const auto* api = mode == "api_version"        ? &bad_version
                    : mode == "missing_callback" ? &incomplete
                    : mode == "stream_error"     ? &bad_stream
                                                 : &valid;
  return nb::capsule(api, "dlpack_exchange_api");
}

// Exercise SDK callback argument guards without hiding their error or ownership result.
// Representative: test_sdk_c_exchange_callback_rejection_preserves_ownership.
nb::dict sdk_exchange_guard(const nb::object& tensor, ProducerState& state,
                            const std::string& operation) {
  const nb::object capsule = tensor.attr("__dlpack_c_exchange_api__");
  const auto* api = static_cast<const DLPackExchangeAPI*>(
      PyCapsule_GetPointer(capsule.ptr(), "dlpack_exchange_api"));
  if (api == nullptr) {
    throw nb::python_error();
  }
  int status{};
  DLManagedTensorVersioned* managed = nullptr;
  DLTensor borrowed{};
  void* output = nullptr;
  const nb::int_ wrong_object{17};
  if (operation == "export_null_output") {
    status = api->managed_tensor_from_py_object_no_sync(tensor.ptr(), nullptr);
  } else if (operation == "export_wrong_object") {
    status = api->managed_tensor_from_py_object_no_sync(wrong_object.ptr(), &managed);
  } else if (operation == "borrowed_null_output") {
    status = api->dltensor_from_py_object_no_sync(tensor.ptr(), nullptr);
  } else if (operation == "borrowed_wrong_object") {
    status = api->dltensor_from_py_object_no_sync(wrong_object.ptr(), &borrowed);
  } else if (operation == "import_null_tensor") {
    status = api->managed_tensor_to_py_object_no_sync(nullptr, &output);
  } else if (operation == "import_null_output" || operation == "import_bad_version") {
    auto owner = state.export_tensor();
    managed = &owner->tensor;
    (void)owner.release();  // the import callback consumes the export even on failure
    status = api->managed_tensor_to_py_object_no_sync(
        managed, operation == "import_null_output" ? nullptr : &output);
  } else if (operation == "stream_null_output") {
    status = api->current_work_stream(kDLCPU, 0, nullptr);
  } else if (operation == "allocate" || operation == "allocate_no_callback") {
    struct ErrorCapture {
      std::string kind;
      std::string message;
    } error;
    const auto capture = +[](void* context, const char* kind, const char* message) {
      auto& value = *static_cast<ErrorCapture*>(context);
      value.kind = kind;
      value.message = message;
    };
    status = api->managed_tensor_allocator(
        &borrowed, &managed, &error, operation == "allocate" ? capture : nullptr);
    if (managed != nullptr || PyErr_Occurred() != nullptr) {
      throw std::runtime_error("allocation rejection must not create an export or Python error");
    }
    nb::dict result;
    result["status"] = status;
    result["kind"] = error.kind;
    result["message"] = error.message;
    return result;
  } else {
    throw nb::value_error("unknown SDK C exchange guard operation");
  }
  if (status != -1 || PyErr_Occurred() == nullptr) {
    throw std::runtime_error("SDK C exchange guard must reject with a Python exception");
  }
  throw nb::python_error();
}

// Inspect metadata after callback return while the Python argument retains its native owner.
// Representative: test_sdk_c_exchange_borrowed_export_of_native_owned_storage.
nb::dict borrowed_tensor_metadata(const nb::object& tensor) {
  const nb::object capsule = tensor.attr("__dlpack_c_exchange_api__");
  const auto* api = static_cast<const DLPackExchangeAPI*>(
      PyCapsule_GetPointer(capsule.ptr(), "dlpack_exchange_api"));
  if (api == nullptr) {
    throw nb::python_error();
  }
  DLTensor value{};
  if (api->dltensor_from_py_object_no_sync(tensor.ptr(), &value) != 0) {
    throw nb::python_error();
  }
  if (value.ndim > 0 && (value.shape == nullptr || value.strides == nullptr)) {
    throw std::runtime_error("producer returned null DLPack shape or strides for a non-scalar");
  }
  // The Python argument retains the source while its borrowed metadata is copied into values.
  nb::tuple_builder shape(value.ndim);
  nb::tuple_builder strides(value.ndim);
  for (std::int32_t index = 0; index < value.ndim; ++index) {
    shape.put(value.shape[index]);
    strides.put(value.strides[index]);
  }
  nb::dict result;
  result["shape"] = shape.commit();
  result["strides"] = strides.commit();
  result["data"] = reinterpret_cast<std::uintptr_t>(value.data);
  result["byte_offset"] = value.byte_offset;
  result["device"] =
      nb::make_tuple(static_cast<int>(value.device.device_type), value.device.device_id);
  result["dtype"] = nb::make_tuple(value.dtype.code, value.dtype.bits, value.dtype.lanes);
  result["shape_is_null"] = value.shape == nullptr;
  result["strides_is_null"] = value.strides == nullptr;
  result["strides_address"] = reinterpret_cast<std::uintptr_t>(value.strides);
  return result;
}

}  // namespace

void register_dlpack_producer_support(nb::module_& module) {
  nb::class_<ProducerState>(module, "_DLPackProducerState")
      .def(nb::init<Tensor, std::string>(), nb::arg("tensor"), nb::arg("mode"))
      .def("export_capsule", &export_capsule)
      .def_prop_ro("export_calls",
                   [](const ProducerState& value) { return value.counts->calls.load(); })
      .def_prop_ro("deleter_calls",
                   [](const ProducerState& value) { return value.counts->deletions.load(); });
  module.def("_dlpack_producer_api", &exchange_api, nb::arg("mode"));
  module.def("_sdk_exchange_guard", &sdk_exchange_guard);
  module.def("_borrowed_tensor_metadata", &borrowed_tensor_metadata);
  module.def(
      "_owned_host_tensor",
      [](const Tensor& tensor, bool explicit_strides) {
        const auto strides = tensor.strides();
        auto owned = make_tensor(tensor.shape_span(),
                                 tensor.dtype(),
                                 explicit_strides
                                     ? TensorByteStridesView{std::span<const std::int64_t>{strides}}
                                     : std::nullopt,
                                 MemoryStorageType::kSystem,
                                 std::make_shared<UnboundedAllocator>());
        if (!owned) {
          throw RuntimeError{std::move(owned).error()};
        }
        auto destination = owned->mutable_data();
        if (!destination) {
          throw RuntimeError{std::move(destination).error()};
        }
        auto copied = tensor.copy_to_host(*destination, owned->nbytes());
        if (!copied) {
          throw RuntimeError{std::move(copied).error()};
        }
        return std::move(*owned);
      },
      nb::arg("tensor"),
      nb::arg("explicit_strides") = false);
}

}  // namespace holoscan::python_test_support
