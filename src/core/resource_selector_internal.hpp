/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <holoscan/core/resource_selector.hpp>
#include <memory>
#include <string>
#include "resource_binding_internal.hpp"
#include "source_selector_internal.hpp"
namespace holoscan::detail {
struct ResourceSelection {
  std::shared_ptr<const void> registration;
  std::string operator_name;
  std::shared_ptr<const ResourceDeclarationDescriptor> declaration;
  std::shared_ptr<const SourceSelection> source;
};
[[nodiscard]] expected<VertexId, Error> resolve_resource_selection(
    const ExecutionPlanState&, const std::shared_ptr<const ResourceSelection>&,
    VertexId* failure_owner = nullptr);
}  // namespace holoscan::detail
