/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <nanobind/nanobind.h>
#include <array>
#include <holoscan/python/rdma_binding.hpp>
#include <memory>
#include <thread>

#if HOLOSCAN_TEST_RDMA_HAS_HEADERS
#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>
#include "rdma_verbs_fixture.hpp"
#endif

namespace hs = holoscan;
#if HOLOSCAN_TEST_RDMA_HAS_HEADERS
namespace nb = nanobind;
namespace {
class NativeFixture {
 public:
  explicit NativeFixture(int lifetime_descriptor, bool nonblocking)
      : lifetime_descriptor_(lifetime_descriptor) {
    if (::pipe2(fds_.data(), O_CLOEXEC | (nonblocking ? O_NONBLOCK : 0)) != 0)
      throw hs::RuntimeError{hs::Error{hs::ErrorCode::kFailure}};
    state.channel.context = &state.context;
    state.channel.fd = fds_[0];
    state.channel.state = &state;
    state.context.ops.req_notify_cq = [](ibv_cq* cq, int) {
      ++static_cast<hs::test::RDMAFixtureState*>(cq->cq_context)->rearms;
      return 0;
    };
    state.cq.context = &state.context;
    state.cq.channel = &state.channel;
    state.cq.cq_context = &state;
  }
  ~NativeFixture() {
    if (lifetime_descriptor_ >= 0) {
      // A destructor can execute provider code, so observe the actual DSO before its last drop.
      void* handle = ::dlopen("libibverbs.so.1", RTLD_NOW | RTLD_NOLOAD);
      const char event = handle != nullptr ? 'O' : 'X';
      [[maybe_unused]] const auto written = ::write(lifetime_descriptor_, &event, 1U);
      if (handle != nullptr)
        ::dlclose(handle);
    }
    ::close(fds_[0]);
    ::close(fds_[1]);
  }
  NativeFixture(const NativeFixture&) = delete;
  NativeFixture& operator=(const NativeFixture&) = delete;
  void emit() const {
    const char event = 'e';
    if (::write(fds_[1], &event, 1U) != 1)
      throw hs::RuntimeError{hs::Error{hs::ErrorCode::kFailure}};
  }
  bool poll_cqe() {
    ++state.application_cqe_polls;
    return state.observing_thread == std::this_thread::get_id() && state.rearms == 2U &&
           state.acknowledgments == 1U;
  }
  hs::test::RDMAFixtureState state;

 private:
  int lifetime_descriptor_;
  std::array<int, 2> fds_{};
};
struct FakeRdma {
  explicit FakeRdma(int lifetime_descriptor, bool nonblocking)
      : owner(std::make_shared<NativeFixture>(lifetime_descriptor, nonblocking)) {}
  nb::object resource() const {
    return hs::python::rdma_completion_resource(
        owner, hs::essential::borrow_rdma_completion(&owner->state.channel, &owner->state.cq));
  }
  std::shared_ptr<NativeFixture> owner;
};
}  // namespace
#endif
NB_MODULE(_rdma_test_support, module) {
  module.attr("backend_compiled") = static_cast<bool>(HOLOSCAN_TEST_RDMA_HAS_HEADERS);
#if HOLOSCAN_TEST_RDMA_HAS_HEADERS
  nb::class_<FakeRdma>(module, "FakeRdma")
      .def(
          nb::init<int, bool>(), nb::arg("lifetime_descriptor") = -1, nb::arg("nonblocking") = true)
      .def("resource", &FakeRdma::resource)
      .def("emit", [](FakeRdma& self) { self.owner->emit(); })
      .def("poll_cqe", [](FakeRdma& self) { return self.owner->poll_cqe(); })
      .def_prop_ro("acknowledgments",
                   [](const FakeRdma& self) { return self.owner->state.acknowledgments; })
      .def_prop_ro("application_cqe_polls",
                   [](const FakeRdma& self) { return self.owner->state.application_cqe_polls; });
#endif
  module.def("native_resource", [] {
    return hs::python::rdma_completion_resource(
        std::make_shared<int>(0), hs::essential::borrow_rdma_completion(nullptr, nullptr));
  });
}
