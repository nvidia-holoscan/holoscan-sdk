/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <nanobind/nanobind.h>
#include <atomic>
#include <holoscan/python/rdma_binding.hpp>
#include <memory>

namespace {
std::atomic<unsigned> owners{};
struct NativeOwner {
  NativeOwner() { ++owners; }
  ~NativeOwner() { --owners; }
};
}  // namespace

NB_MODULE(installed_rdma_provider, module) {
  module.def("make_resource", [] {
    // No hardware is accessed: a typed absent pair must reach the public backend outcome.
    return holoscan::python::rdma_completion_resource(
        std::make_shared<NativeOwner>(),
        holoscan::essential::borrow_rdma_completion(nullptr, nullptr));
  });
  module.def("owners", [] { return owners.load(); });
  module.attr("backend_compiled") = static_cast<bool>(HAS_IBVERBS);
}
