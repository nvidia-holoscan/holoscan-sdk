/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/readiness_binding.hpp>
#include <holoscan/core/run_bindings.hpp>

#include "callback_ingress_internal.hpp"
#include "resource_selector_internal.hpp"
#include "source_selector_internal.hpp"

namespace holoscan::detail {

// Stable per-source identity survives Arm replacement and failed restart restoration. The
// quiescent publication path alone resets progress when the physical source generation advances.
// Only the admitted partition owner observes/increments it; no hot-path lock or allocation.
struct RunReadinessIdentity {
  std::uint64_t progress{};
};

// Module-owned resources cross this source-private bridge without teaching Core how to own an FD.
struct RunReadinessAttachment {
  virtual ~RunReadinessAttachment() = default;
  [[nodiscard]] virtual expected<bool, Error> observe() const noexcept = 0;
  // Inspect native terminal status without retrieving events, changing progress, or rearming.
  [[nodiscard]] virtual expected<void, Error> observe_health() const noexcept { return {}; }
  // An empty value means the asynchronous check has not completed; false is a completed idle check.
  [[nodiscard]] virtual expected<std::optional<bool>, Error> observe_condition() const noexcept {
    auto value = observe();
    if (!value) {
      return make_unexpected(std::move(value.error()));
    }
    return std::optional<bool>{*value};
  }
  [[nodiscard]] virtual int wait_descriptor() const noexcept = 0;
  // Only the stable Runtime registry Slot supplies replacement identity. Native providers keep
  // their existing descriptor contract; absence of registry identity declines negative reuse.
  [[nodiscard]] virtual std::uint64_t wait_installation_epoch() const noexcept { return 0U; }
  [[nodiscard]] virtual expected<std::uint64_t, Error> observe_progress() const noexcept {
    return make_unexpected(Error{ErrorCode::kNotSupported});
  }
  [[nodiscard]] virtual expected<void, Error> prepare_start() noexcept { return {}; }
  [[nodiscard]] virtual expected<void, Error> install_callback(NativeCallbackIngress&&) noexcept {
    return make_unexpected(Error{ErrorCode::kNotSupported});
  }
  virtual void fence_callback() noexcept {}
  // Cold retirement before native inverse callbacks; synchronous/host sources have no work.
  [[nodiscard]] virtual expected<void, Error> retire_condition() noexcept { return {}; }
  [[nodiscard]] virtual expected<void, Error> retire_condition_until(
      std::chrono::steady_clock::time_point) noexcept {
    return retire_condition();
  }
};

struct RunReadinessEntry {
  std::shared_ptr<const SourceSelection> selection;
  std::shared_ptr<RunReadinessAttachment> attachment;
  SourceId source{};
};

struct RunResourceEntry {
  std::shared_ptr<const ResourceSelection> selection;
  std::shared_ptr<NativeResource> owner;
  VertexId vertex{};
  std::uint64_t revision{};
};

struct RunBindingState {
  std::vector<RunResourceEntry> resources;
  std::vector<RunReadinessEntry> sources;
};

struct HOLOSCAN_CORE_EXPORT RunBindingsAccess {
  [[nodiscard]] static expected<void, Error> stage_resource(
      RunBindings&, std::shared_ptr<const ResourceSelection>, std::shared_ptr<NativeResource>,
      std::shared_ptr<RunReadinessAttachment> coherent_fd = {},
      std::optional<std::uint64_t> captured_revision = {});
  [[nodiscard]] static expected<void, Error> stage(
      RunBindings& bindings, std::shared_ptr<const SourceSelection> selection,
      std::shared_ptr<RunReadinessAttachment> attachment, ReadinessBindingFamily family);
  [[nodiscard]] static expected<std::unique_ptr<RunBindingState>, Error> consume(
      RunBindings& bindings);
  static void close(RunBindings& bindings) noexcept;
  [[nodiscard]] static const RunReadinessAttachment* find(
      const RunBindings& bindings,
      const std::shared_ptr<const SourceSelection>& selection) noexcept;
};

struct HOLOSCAN_CORE_EXPORT ReadinessLifecycleAccess {
  // Cold authority check before an adapter captures native or callable state. False means the
  // declaration is valid but inactive in this frozen Plan.
  [[nodiscard]] static expected<bool, Error> preflight(LifecycleContext&, const void*,
                                                       ReadinessBindingFamily) noexcept;
  [[nodiscard]] static expected<std::shared_ptr<RunReadinessIdentity>, Error> identity(
      LifecycleContext&, const void*, ReadinessBindingFamily) noexcept;
  [[nodiscard]] static expected<void, Error> attach(
      LifecycleContext& context, const void* declaration, ReadinessBindingFamily family,
      expected<std::shared_ptr<RunReadinessAttachment>, Error> attachment) noexcept;
};

struct HOLOSCAN_CORE_EXPORT ReadinessDeclarationAccess {
  static void declare_resource_source(OperatorSpec&, ReadableSource&, std::string_view, const void*,
                                      const std::type_info&, ReadinessBindingDeclaration,
                                      std::shared_ptr<const ResourceSourceRecipe>);
  static void declare(OperatorSpec& spec, const void* source, ReadinessSourceKind kind,
                      const ReadinessBindingDeclaration& declaration);
};

}  // namespace holoscan::detail
