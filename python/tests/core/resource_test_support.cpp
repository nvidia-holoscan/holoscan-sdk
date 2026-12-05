/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string_view.h>
#include <array>
#include <atomic>
#include <holoscan/python/resource_binding.hpp>
#include <memory>
#include <string_view>

#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace holoscan::python::test {
class NonReadableResource final : public NativeResource {};
#if defined(__linux__)
class FakeCaptureResource final : public NativeResource {
 public:
  explicit FakeCaptureResource(bool nonblocking = true) {
    if (::pipe2(fds_.data(), O_CLOEXEC | (nonblocking ? O_NONBLOCK : 0)) != 0)
      throw RuntimeError{Error{ErrorCode::kFailure}};
  }
  ~FakeCaptureResource() override {
    if (fds_[0] >= 0)
      ::close(fds_[0]);
    if (fds_[1] >= 0)
      ::close(fds_[1]);
  }
  int fileno() const noexcept { return fds_[0]; }
  bool streaming() const noexcept { return streaming_.load(); }
  expected<void, Error> validate_run_use() const noexcept override {
    if (fds_[0] < 0 || streaming())
      return make_unexpected(Error{ErrorCode::kNotReady});
    return {};
  }
  void close() {
    auto lease = try_acquire_use();
    if (!lease)
      throw RuntimeError{Error{ErrorCode::kNotReady, "CAPTURE_EXCLUSIVE_USE_CONFLICT"}};
    close_native();
  }
  void close_native() noexcept {
    if (fds_[0] >= 0)
      ::close(fds_[0]);
    if (fds_[1] >= 0)
      ::close(fds_[1]);
    fds_[0] = fds_[1] = -1;
  }
  void inject_frame(int value) {
    if (::write(fds_[1], &value, sizeof(value)) != sizeof(value))
      throw RuntimeError{Error{ErrorCode::kFailure}};
  }
  int read_frame() {
    int value{};
    if (!streaming() || ::read(fds_[0], &value, sizeof(value)) != sizeof(value)) {
      throw RuntimeError{Error{ErrorCode::kFailure}};
    }
    return value;
  }
  void streaming(bool value) noexcept { streaming_.store(value); }

 private:
  std::array<int, 2> fds_{-1, -1};
  std::atomic_bool streaming_{};
};
std::atomic<unsigned> capture_factory_creates{};
std::atomic<unsigned> capture_factory_releases{};
bool capture_factory_blocking{};
expected<std::shared_ptr<FakeCaptureResource>, Error> create_capture(LifecycleContext&) {
  ++capture_factory_creates;
  auto owner = std::make_shared<FakeCaptureResource>(!capture_factory_blocking);
  owner->inject_frame(42);
  return owner;
}
expected<void, Error> release_capture(FakeCaptureResource& owner) noexcept {
  ++capture_factory_releases;
  owner.streaming(false);
  owner.close_native();
  return {};
}
#endif
}  // namespace holoscan::python::test
namespace holoscan {
template <>
struct ResourceTraits<python::test::NonReadableResource> {
  static constexpr std::string_view name = "holoscan.test.non_readable_resource.v1";
};
#if defined(__linux__)
template <>
struct ResourceTraits<python::test::FakeCaptureResource> {
  static constexpr std::string_view name = "holoscan.test.fake_capture.v1";
  static int readable_fd(const python::test::FakeCaptureResource& resource) noexcept {
    return resource.fileno();
  }
};
#endif
}  // namespace holoscan
namespace holoscan::python::test {
void init_resource_test_support(nanobind::module_& module) {
  namespace nb = nanobind;
  auto non_readable =
      nb::class_<NonReadableResource>(module, "NonReadableResource").def(nb::init<>());
  register_resource_type<NonReadableResource>(non_readable);
  module.def("_clear_resource_selector_for_test", [](nb::handle selector) {
    const nb::object type = nb::module_::import_("holoscan").attr("ResourceSelector");
    if (Py_TYPE(selector.ptr()) != reinterpret_cast<PyTypeObject*>(type.ptr()))
      throw nb::type_error("Expected the exact ResourceSelector type");
    const auto clear =
        reinterpret_cast<inquiry>(PyType_GetSlot(Py_TYPE(selector.ptr()), Py_tp_clear));
    if (clear == nullptr)
      throw nb::type_error("ResourceSelector has no GC clear slot");
    if (clear(selector.ptr()) != 0)
      throw nb::python_error{};
  });
#if defined(__linux__)
  auto resource =
      nb::class_<FakeCaptureResource>(module, "FakeCaptureResource", nb::is_weak_referenceable())
          .def(nb::init<bool>(), nb::kw_only(), nb::arg("nonblocking") = true)
          .def("fileno", &FakeCaptureResource::fileno)
          .def_prop_ro("in_use", [](const FakeCaptureResource& self) { return self.in_use(); })
          .def_prop_ro("streaming",
                       [](const FakeCaptureResource& self) { return self.streaming(); })
          .def("close", &FakeCaptureResource::close)
          .def("inject_frame", &FakeCaptureResource::inject_frame)
          .def("read_frame", &FakeCaptureResource::read_frame)
          // Private test-fixture hooks model the native Camera Operator's streaming access.
          // Managed application close uses the independent exclusive-lease check above.
          .def("_operator_start",
               [](FakeCaptureResource& self) {
                 if (!self.in_use())
                   throw RuntimeError{Error{ErrorCode::kNotReady}};
                 self.streaming(true);
               })
          .def("_operator_stop", [](FakeCaptureResource& self) {
            if (!self.in_use())
              throw RuntimeError{Error{ErrorCode::kNotReady}};
            self.streaming(false);
          });
  register_resource_type<FakeCaptureResource>(
      resource,
      ResourceFactory<FakeCaptureResource>{
          &create_capture, &release_capture, LifecycleStage::kConfigure},
      module);
  module.def(
      "capture_factory_reset",
      [](bool blocking) {
        capture_factory_creates = 0U;
        capture_factory_releases = 0U;
        capture_factory_blocking = blocking;
      },
      nb::arg("blocking") = false);
  module.def("capture_factory_counts", [] {
    return nb::make_tuple(capture_factory_creates.load(), capture_factory_releases.load());
  });
  module.def(
      "capture_streaming_condition",
      [](nb::handle slot, std::string_view name, ConditionOptions options) {
        return resource_condition<FakeCaptureResource>(
            slot,
            name,
            static_cast<bool (FakeCaptureResource::*)() const noexcept>(
                &FakeCaptureResource::streaming),
            options);
      },
      nb::arg("slot"),
      nb::kw_only(),
      nb::arg("name"),
      nb::arg("options"));
#endif
}
}  // namespace holoscan::python::test
