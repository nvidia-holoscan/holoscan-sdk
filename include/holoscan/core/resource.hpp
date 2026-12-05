/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <atomic>
#include <concepts>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include <holoscan/holoscan_core_export.h>
#include <holoscan/core/errors.hpp>
#include <holoscan/core/expected.hpp>
#include <holoscan/core/lifecycle_types.hpp>
#include <holoscan/core/readiness_binding.hpp>

namespace holoscan {
class LifecycleContext;
namespace detail {
struct NativeResourceState;
struct NativeResourceAccess;
struct ResourceSlotAccess;
struct ResourceSlotIdentity {
  std::string name;
};
}  // namespace detail

/// @brief One exclusive native use, released even if admission or managed mutation fails.
class HOLOSCAN_CORE_EXPORT ResourceLease {
 public:
  ResourceLease(ResourceLease&& other) noexcept = default;
  ResourceLease& operator=(ResourceLease&& other) noexcept;
  ~ResourceLease();
  ResourceLease(const ResourceLease&) = delete;
  ResourceLease& operator=(const ResourceLease&) = delete;

 private:
  explicit ResourceLease(std::shared_ptr<detail::NativeResourceState> state)
      : state_(std::move(state)) {}
  std::shared_ptr<detail::NativeResourceState> state_;
  friend class NativeResource;
  friend struct detail::NativeResourceAccess;
};

/// @brief Base for registered native owners with an exclusive per-object run-use policy.
///
/// Module-managed reconfiguration/close operations must also acquire a use lease. Runtime retains
/// its lease until observers and Operators retire. A module may expose separate private streaming
/// methods to its Operator, but cannot make raw external manipulation safe through retention alone.
class HOLOSCAN_CORE_EXPORT NativeResource {
 public:
  NativeResource();
  virtual ~NativeResource();
  NativeResource(const NativeResource&) = delete;
  NativeResource& operator=(const NativeResource&) = delete;
  [[nodiscard]] bool in_use() const noexcept;
  [[nodiscard]] expected<ResourceLease, Error> try_acquire_use() noexcept;
  /// @brief Validate module state after exclusive acquisition, before this owner is used.
  /// External admission precedes Configure; native defaults validate at their declared stage.
  [[nodiscard]] virtual expected<void, Error> validate_run_use() const noexcept { return {}; }

 private:
  std::shared_ptr<detail::NativeResourceState> use_;
  friend struct detail::NativeResourceAccess;
};

/// @brief Native modules specialize this trait with a stable versioned type name.
/// @tparam T Concrete native owner deriving from NativeResource. No Python objects are admitted.
template <typename T>
struct ResourceTraits;

template <typename T>
concept RegisteredNativeResource = std::derived_from<T, NativeResource> && requires {
  { ResourceTraits<T>::name } -> std::convertible_to<std::string_view>;
};

/// @brief Declare a native default's creation, explicit release, and materialization stage.
/// @tparam T Registered native owner type returned by the provider.
///
/// Creation runs immediately before the selected Configure-through-Arm callback with its live
/// Parameter view. A supplied external owner suppresses both functions. Runtime holds the default's
/// exclusive lease during release; use the provider's authorized native teardown, without trying
/// to acquire that lease again. Successful release must make retained references closed or idle,
/// and tolerate an already-closed owner. A failed release is not retried automatically.
/// Retained aliases and published backing must remain safe after success: preserve independent
/// backing ownership, or report failure when close cannot safely complete. Runtime stream
/// synchronization does not establish retirement of arbitrary external holders or streams.
/// Configure-through-Allocate defaults release after applicable Release; WarmUp/Arm defaults
/// release after applicable Stop. Failed attempts have independent cleanup even when the forward
/// stage did not complete. A restart retaining the creating stage retains its default owner.
template <RegisteredNativeResource T>
struct ResourceFactory {
  /// @brief Native creation function; exceptions become located lifecycle failures.
  using Create = expected<std::shared_ptr<T>, Error> (*)(LifecycleContext&);
  /// @brief Native release function; no Python callbacks or throwing teardown are admitted.
  using Release = expected<void, Error> (*)(T&) noexcept;

  /// @brief Supply all three recipe inputs explicitly; OperatorSpec validates them cold.
  /// @param create Native factory, returning a nonnull owner or an error.
  /// @param release Native teardown, invoked once per successfully acquired default.
  /// @param stage Forward stage from Configure through Arm, inclusive.
  ResourceFactory(Create create, Release release, LifecycleStage stage)
      : create(create), release(release), stage(stage) {}
  Create create;         ///< Exact native creation identity retained for replay.
  Release release;       ///< Exact native teardown identity retained for replay.
  LifecycleStage stage;  ///< Explicit materialization stage.
};

namespace detail {
// Installed template machinery for the closed typed factory surface, not provider registration.
struct ResourceFactoryStorage {
  virtual ~ResourceFactoryStorage() = default;
  [[nodiscard]] virtual LifecycleStage stage() const noexcept = 0;
  [[nodiscard]] virtual bool valid() const noexcept = 0;
  [[nodiscard]] virtual bool matches(const ResourceFactoryStorage&) const noexcept = 0;
  [[nodiscard]] virtual expected<std::shared_ptr<NativeResource>, Error> create(
      LifecycleContext&) const = 0;
  [[nodiscard]] virtual expected<void, Error> release(NativeResource&) const noexcept = 0;
};

template <RegisteredNativeResource T>
class ResourceFactoryStorageModel final : public ResourceFactoryStorage {
 public:
  explicit ResourceFactoryStorageModel(ResourceFactory<T> recipe) : recipe_(recipe) {}
  LifecycleStage stage() const noexcept override { return recipe_.stage; }
  bool valid() const noexcept override {
    return recipe_.create != nullptr && recipe_.release != nullptr &&
           static_cast<unsigned>(recipe_.stage) <= static_cast<unsigned>(LifecycleStage::kArm);
  }
  bool matches(const ResourceFactoryStorage& other) const noexcept override {
    const auto* typed = dynamic_cast<const ResourceFactoryStorageModel*>(&other);
    return typed != nullptr && recipe_.create == typed->recipe_.create &&
           recipe_.release == typed->recipe_.release && recipe_.stage == typed->recipe_.stage;
  }
  expected<std::shared_ptr<NativeResource>, Error> create(
      LifecycleContext& context) const override {
    auto owner = recipe_.create(context);
    if (!owner)
      return make_unexpected(std::move(owner.error()));
    return std::shared_ptr<NativeResource>{std::move(*owner)};
  }
  expected<void, Error> release(NativeResource& owner) const noexcept override {
    auto* typed = dynamic_cast<T*>(&owner);
    return typed != nullptr
               ? recipe_.release(*typed)
               : expected<void, Error>{make_unexpected(Error{ErrorCode::kIncompatible})};
  }

 private:
  const ResourceFactory<T> recipe_;
};
}  // namespace detail

/// @brief Stable, noncopyable per-instance declaration; contains no live resource owner.
template <RegisteredNativeResource T>
class ResourceSlot {
 public:
  ResourceSlot() = default;
  ResourceSlot(const ResourceSlot&) = delete;
  ResourceSlot& operator=(const ResourceSlot&) = delete;

 private:
  std::shared_ptr<detail::ResourceSlotIdentity> identity_ =
      std::make_shared<detail::ResourceSlotIdentity>();
  friend class OperatorSpec;
  friend struct detail::ResourceSlotAccess;
};

namespace detail {
/// @cond INTERNAL_GRAPH_BRIDGES
struct ResourceSlotAccess {
  template <RegisteredNativeResource T>
  static const std::shared_ptr<ResourceSlotIdentity>& identity(
      const ResourceSlot<T>& slot) noexcept {
    return slot.identity_;
  }
};
/// @endcond
}  // namespace detail

/// @brief Pointer-free native resource contract retained in a Graph/Plan.
struct ResourceDeclaration {
  std::string name;       ///< Operator-local slot name.
  std::string type_name;  ///< Registered native, versioned type identity.
  BindingSupply supply{BindingSupply::kExternalRequired};  ///< Resolved before Configure.
  std::string source;  ///< Associated readable source, or empty for standalone use.
  std::optional<LifecycleStage> default_stage;  ///< Present only for an explicit native factory.
  friend bool operator==(const ResourceDeclaration&, const ResourceDeclaration&) = default;
};
}  // namespace holoscan
