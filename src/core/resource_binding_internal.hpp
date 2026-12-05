/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <holoscan/core/resource.hpp>
#include <memory>
#include <typeinfo>

namespace holoscan::detail {
struct RunReadinessAttachment;

// Closed module-owned recipes keep device operations outside Core. They are cold metadata;
// retaining a recipe does not access its resource or create an attachment.
struct ResourceSourceRecipe {
  virtual ~ResourceSourceRecipe() = default;
  [[nodiscard]] virtual bool matches(const ResourceSourceRecipe&) const noexcept = 0;
  [[nodiscard]] virtual expected<std::shared_ptr<RunReadinessAttachment>, Error> attach(
      const std::shared_ptr<NativeResource>&) const noexcept = 0;
};

// A language binding retains borrowed immutable provider metadata here. Acquisition is cold and
// precedes native calls. Its returned pin may defer reference release to the language reaper.
struct ResourceProviderLifetime {
  std::shared_ptr<const void> state;
  expected<std::shared_ptr<void>, Error> (*acquire)(const std::shared_ptr<const void>&) noexcept {};
};

// One immutable declaration is retained through root/embedded factories and selections. Native
// type_info value equality admits equivalent matched-build DSO definitions, not same-name types.
struct ResourceDeclarationDescriptor {
  ResourceDeclaration facts;
  const std::type_info* type{};
  bool (*accepts)(const NativeResource&) noexcept {};
  std::shared_ptr<const ResourceSourceRecipe> source_recipe;
  std::shared_ptr<const ResourceFactoryStorage> factory;
  std::shared_ptr<const ResourceProviderLifetime> provider;

  [[nodiscard]] bool valid_factory() const noexcept {
    if (!factory)
      return !facts.default_stage.has_value();
    if (!facts.default_stage.has_value())
      return false;
    return factory->valid() && *facts.default_stage == factory->stage() &&
           facts.supply != BindingSupply::kExternalRequired;
  }

  [[nodiscard]] bool matches(const ResourceDeclarationDescriptor& other) const noexcept {
    return valid_factory() && other.valid_factory() && facts == other.facts && type != nullptr &&
           other.type != nullptr && *type == *other.type &&
           static_cast<bool>(factory) == static_cast<bool>(other.factory) &&
           (!factory || factory->matches(*other.factory)) &&
           static_cast<bool>(source_recipe) == static_cast<bool>(other.source_recipe) &&
           (!source_recipe || source_recipe->matches(*other.source_recipe));
  }
};
}  // namespace holoscan::detail
