/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <concepts>
#include <memory>
#include <string_view>
#include <typeinfo>
#include <utility>

#include <holoscan/holoscan_core_export.h>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/resource.hpp>
#include <holoscan/core/run_bindings.hpp>

namespace holoscan {
namespace authoring {
class OpaqueOperatorRef;
}  // namespace authoring
namespace detail {
struct ResourceSelection;
struct ResourceSelectorAccess;
/// @cond INTERNAL_GRAPH_BRIDGES
[[nodiscard]] HOLOSCAN_CORE_EXPORT std::shared_ptr<const ResourceSelection> make_resource_selection(
    const std::shared_ptr<GraphState>&, std::size_t, const void*, const void*, std::string_view,
    std::string_view, const std::type_info&);
struct ResourceSelectionHandleAccess {
  [[nodiscard]] static HOLOSCAN_CORE_EXPORT std::shared_ptr<const ResourceSelection> select(
      const authoring::OpaqueOperatorRef&, std::string_view, std::string_view,
      const std::type_info&);
  template <std::derived_from<OperatorBase> Op>
  [[nodiscard]] static std::shared_ptr<const ResourceSelection> select(
      const OperatorHandle<Op>& op, std::string_view name, std::string_view type,
      const std::type_info& native_type) {
    return make_resource_selection(op.state_.lock(),
                                   op.index_,
                                   op.operator_type_token_,
                                   op.handle_identity_.get(),
                                   name,
                                   type,
                                   native_type);
  }
};
[[nodiscard]] HOLOSCAN_CORE_EXPORT expected<void, Error> stage_resource(
    RunBindings&, std::shared_ptr<const ResourceSelection>, std::shared_ptr<NativeResource>);
/// @endcond
}  // namespace detail

/// @brief Typed graph/operator/slot capability; retains registration, never the prototype or owner.
template <RegisteredNativeResource T>
class ResourceSelector {
 public:
  using graph_authoring_handle_tag = void;
  ResourceSelector() = default;
  [[nodiscard]] explicit operator bool() const noexcept { return selection_ != nullptr; }

 private:
  explicit ResourceSelector(std::shared_ptr<const detail::ResourceSelection> selection)
      : selection_(std::move(selection)) {}
  std::shared_ptr<const detail::ResourceSelection> selection_;
  friend struct detail::ResourceSelectorAccess;
  template <RegisteredNativeResource R, std::derived_from<OperatorBase> Op>
  friend ResourceSelector<R> select_resource(const OperatorHandle<Op>&, std::string_view);
  template <RegisteredNativeResource R>
  friend expected<void, Error> bind_resource(RunBindings&, ResourceSelector<R>, std::shared_ptr<R>);
};

namespace detail {
/// @cond INTERNAL_GRAPH_BRIDGES
struct ResourceSelectorAccess {
  template <RegisteredNativeResource T>
  [[nodiscard]] static const auto& state(const ResourceSelector<T>& selector) noexcept {
    return selector.selection_;
  }
};
/// @endcond
}  // namespace detail

/// @brief Select one registered native resource slot from an exact authoring registration.
template <RegisteredNativeResource T, std::derived_from<OperatorBase> Op>
[[nodiscard]] ResourceSelector<T> select_resource(const OperatorHandle<Op>& op,
                                                  std::string_view name) {
  return ResourceSelector<T>{
      detail::ResourceSelectionHandleAccess::select(op, name, ResourceTraits<T>::name, typeid(T))};
}

/// @brief Retain a standalone native owner now; acquire its exclusive lease at run admission.
/// @return Typed rejection for grouped slots, wrong type, duplicates or a consumed staging set.
template <RegisteredNativeResource T>
[[nodiscard]] expected<void, Error> bind_resource(RunBindings& bindings,
                                                  ResourceSelector<T> selector,
                                                  std::shared_ptr<T> owner) {
  return detail::stage_resource(bindings, std::move(selector.selection_), std::move(owner));
}
}  // namespace holoscan
