/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <holoscan/essential/fd_run_bindings.hpp>
#include <memory>

namespace holoscan::essential::detail {
// Optional language-owned lifetime is retained only by the successfully captured attachment.
struct HOLOSCAN_ESSENTIAL_EXPORT FdReadinessAccess {
  static int descriptor(BorrowedFD fd) noexcept { return fd.value_; }
  static void declare_resource(FDReadinessBinding& binding, OperatorSpec& spec,
                               ReadableSource& source, std::string_view name,
                               const void* resource_slot, const std::type_info& type,
                               NativeResourceFdAccessor getter) {
    binding.declare_resource_source(spec, source, name, resource_slot, type, getter);
  }
  static expected<bool, Error> preflight(FDReadinessBinding&, LifecycleContext&) noexcept;
  static expected<void, Error> stage(
      RunBindings& bindings, std::shared_ptr<const holoscan::detail::SourceSelection> selection,
      int fd, std::shared_ptr<void> owner = {});
  static expected<void, Error> bind(FDReadinessBinding& binding, LifecycleContext& context, int fd,
                                    std::shared_ptr<void> owner = {}) noexcept;
};
// Source-private descriptor inspection; never installed or exposed to application code.
struct HOLOSCAN_ESSENTIAL_EXPORT FdReadinessTestAccess {
  static int descriptor(const RunBindings& bindings, const SourceSelector<ReadableSource>& source);
};
}  // namespace holoscan::essential::detail
