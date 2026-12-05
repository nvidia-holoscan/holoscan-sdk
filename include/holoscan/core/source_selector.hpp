/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <concepts>
#include <memory>
#include <string_view>
#include <utility>

#include <holoscan/holoscan_core_export.h>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/readiness_source.hpp>

namespace holoscan {
namespace authoring {
class OpaqueOperatorRef;
}  // namespace authoring
namespace detail {
struct SourceSelection;
struct SourceSelectorAccess;

/// @cond INTERNAL_GRAPH_BRIDGES
[[nodiscard]] HOLOSCAN_CORE_EXPORT std::shared_ptr<const SourceSelection> make_source_selection(
    const std::shared_ptr<GraphState>& graph, std::size_t index, const void* operator_type,
    const void* registration, std::string_view name, ReadinessSourceKind kind);

struct SourceSelectionHandleAccess {
  [[nodiscard]] static HOLOSCAN_CORE_EXPORT std::shared_ptr<const SourceSelection> select(
      const authoring::OpaqueOperatorRef& op, std::string_view name, ReadinessSourceKind kind);

  template <std::derived_from<OperatorBase> Op>
  [[nodiscard]] static std::shared_ptr<const SourceSelection> select(const OperatorHandle<Op>& op,
                                                                     std::string_view name,
                                                                     ReadinessSourceKind kind) {
    return make_source_selection(op.state_.lock(),
                                 op.index_,
                                 op.operator_type_token_,
                                 op.handle_identity_.get(),
                                 name,
                                 kind);
  }
};
/// @endcond
}  // namespace detail

/// @brief Restrict physical source selection to the public declaration families.
template <typename Source>
concept SelectableReadinessSource =
    std::same_as<Source, ReadableSource> || std::same_as<Source, NotificationSource> ||
    std::same_as<Source, DoorbellSource>;

/// @brief Retain one typed Graph/Operator/source registration without retaining its prototype.
/// @tparam Source Exact logical declaration family.
///
/// Selection is cold and creates no observer. Copies preserve the registration across parameter
/// reconstruction and after Graph destruction. A matching compiled plan must retain the same
/// registration; equal names in another Graph or embedded instance never match. This local-process
/// capability cannot be serialized or captured as a reusable-Graph constructor argument.
template <SelectableReadinessSource Source>
class SourceSelector {
 public:
  /// @brief Prevent capturing a live authoring selection in replayable Graph factory arguments.
  using graph_authoring_handle_tag = void;

  /// @brief Construct an invalid selection, rejected by attachment operations.
  SourceSelector() noexcept = default;

  /// @brief Return whether cold selection has supplied an exact source identity.
  [[nodiscard]] explicit operator bool() const noexcept { return selection_ != nullptr; }

 private:
  explicit SourceSelector(std::shared_ptr<const detail::SourceSelection> selection) noexcept
      : selection_(std::move(selection)) {}

  std::shared_ptr<const detail::SourceSelection> selection_;
  friend struct detail::SourceSelectorAccess;
  template <SelectableReadinessSource S, std::derived_from<OperatorBase> Op>
  friend SourceSelector<S> select_source(const OperatorHandle<Op>& op, std::string_view name);
};

/// @brief Select a declared source by exact Operator registration, name and logical family.
/// @tparam Source ReadableSource, NotificationSource or DoorbellSource.
/// @tparam Op Concrete Operator represented by the authoring handle.
/// @param op Live authoring handle; private source members need not be exposed.
/// @param name Exact setup declaration name.
/// @return Copyable selection independent of the authoring prototype's lifetime.
/// @throws RuntimeError when the handle, name or source family does not match.
template <SelectableReadinessSource Source, std::derived_from<OperatorBase> Op>
[[nodiscard]] SourceSelector<Source> select_source(const OperatorHandle<Op>& op,
                                                   std::string_view name) {
  constexpr ReadinessSourceKind kind = [] {
    if constexpr (std::same_as<Source, ReadableSource>) {
      return ReadinessSourceKind::kReadable;
    } else if constexpr (std::same_as<Source, NotificationSource>) {
      return ReadinessSourceKind::kNotification;
    } else {
      return ReadinessSourceKind::kDoorbell;
    }
  }();
  return SourceSelector<Source>{detail::SourceSelectionHandleAccess::select(op, name, kind)};
}

}  // namespace holoscan
