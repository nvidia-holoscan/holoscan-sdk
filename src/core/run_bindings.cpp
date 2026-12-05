/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "lifecycle_context_internal.hpp"
#include "resource_internal.hpp"
#include "run_bindings_internal.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <memory>
#include <new>
#include <string>
#include <utility>

namespace holoscan {

RunBindings::RunBindings() : state_(std::make_unique<detail::RunBindingState>()) {}
RunBindings::~RunBindings() = default;
RunBindings::RunBindings(RunBindings&&) noexcept = default;
RunBindings& RunBindings::operator=(RunBindings&&) noexcept = default;

namespace detail {
namespace {
bool same_source(const SourceSelection& lhs, const SourceSelection& rhs) noexcept {
  return lhs.registration == rhs.registration && lhs.name == rhs.name && lhs.kind == rhs.kind;
}
const char* family_name(ReadinessBindingFamily family) noexcept {
  switch (family) {
    case ReadinessBindingFamily::kNone:
      return "none";
    case ReadinessBindingFamily::kFD:
      return "FD";
    case ReadinessBindingFamily::kCallback:
      return "callback";
    case ReadinessBindingFamily::kRDMA:
      return "RDMA";
    case ReadinessBindingFamily::kCondition:
      return "Condition";
  }
  return "invalid";
}
const char* supply_name(BindingSupply supply) noexcept {
  switch (supply) {
    case BindingSupply::kExternalRequired:
      return "ExternalRequired";
    case BindingSupply::kOperator:
      return "Operator";
    case BindingSupply::kExternalOrOperatorDefault:
      return "ExternalOrOperatorDefault";
  }
  return "invalid";
}
// Cold error context is bounded independently of authored name lengths. Preserve complete UTF-8.
std::string_view diagnostic_name(std::string_view value) noexcept {
  auto size = std::min(value.size(), std::size_t{96U});
  while (size < value.size() && size != 0U &&
         (static_cast<unsigned char>(value[size]) & 0xc0U) == 0x80U)
    --size;
  return value.empty() ? std::string_view{""} : value.substr(0U, size);
}
Error source_error(Error error, const SourceSelection* selection,
                   ReadinessBindingFamily provided_family, const char* provided,
                   const char* remedy) noexcept {
  const auto owner = diagnostic_name(
      selection != nullptr ? std::string_view{selection->operator_name} : "<unavailable>");
  const auto source =
      diagnostic_name(selection != nullptr ? std::string_view{selection->name} : "<unavailable>");
  const auto slot = diagnostic_name(
      selection != nullptr ? std::string_view{selection->binding.resource} : "<unavailable>");
  std::array<char, 1024> text{};
  std::snprintf(
      text.data(),
      text.size(),
      "%s operator=%.*s %s=%.*s slot=%.*s required_family=%s required_supply=%s provided_family=%s "
      "provided=%s remedy=%s",
      error.message.c_str(),
      static_cast<int>(owner.size()),
      owner.data(),
      selection != nullptr && selection->kind == ReadinessSourceKind::kCondition ? "condition"
                                                                                 : "source",
      static_cast<int>(source.size()),
      source.data(),
      static_cast<int>(slot.size()),
      slot.data(),
      selection != nullptr ? family_name(selection->binding.family) : "unknown",
      selection != nullptr ? supply_name(selection->binding.supply) : "unknown",
      family_name(provided_family),
      provided,
      remedy);
  try {
    error.message.assign(text.data());
  } catch (const std::bad_alloc&) {
    return error;
  }
  return error;
}
Error resource_error(Error error, const ResourceSelection* selection, const char* provided,
                     const char* remedy) noexcept {
  const auto* facts = selection != nullptr && selection->declaration != nullptr
                          ? &selection->declaration->facts
                          : nullptr;
  const auto owner = diagnostic_name(
      selection != nullptr ? std::string_view{selection->operator_name} : "<unavailable>");
  const auto slot =
      diagnostic_name(facts != nullptr ? std::string_view{facts->name} : "<unavailable>");
  const auto source =
      diagnostic_name(facts != nullptr ? std::string_view{facts->source} : "<unavailable>");
  const auto type =
      diagnostic_name(facts != nullptr ? std::string_view{facts->type_name} : "<unavailable>");
  std::array<char, 1024> text{};
  std::snprintf(text.data(),
                text.size(),
                "%s operator=%.*s slot=%.*s source=%.*s required_type=%.*s required_supply=%s "
                "required_attachment=%s provided=%s remedy=%s",
                error.message.c_str(),
                static_cast<int>(owner.size()),
                owner.data(),
                static_cast<int>(slot.size()),
                slot.data(),
                static_cast<int>(source.size()),
                source.data(),
                static_cast<int>(type.size()),
                type.data(),
                facts != nullptr ? supply_name(facts->supply) : "unknown",
                selection != nullptr && selection->source ? "present" : "absent",
                provided,
                remedy);
  try {
    error.message.assign(text.data());
  } catch (const std::bad_alloc&) {
    return error;
  }
  return error;
}
}  // namespace

expected<void, Error> RunBindingsAccess::stage(RunBindings& bindings,
                                               std::shared_ptr<const SourceSelection> selection,
                                               std::shared_ptr<RunReadinessAttachment> attachment,
                                               ReadinessBindingFamily family) {
  if (!bindings.state_) {
    return make_unexpected(source_error(Error{ErrorCode::kClosed, "RUN_BINDINGS_CONSUMED"},
                                        selection.get(),
                                        family,
                                        "consumed set",
                                        "create fresh RunBindings"));
  }
  if (!selection || !attachment || selection->binding.family != family) {
    return make_unexpected(source_error(Error{ErrorCode::kIncompatible, "BINDING_FAMILY_MISMATCH"},
                                        selection.get(),
                                        family,
                                        "incompatible family or absent attachment",
                                        "use the adapter matching the selected source"));
  }
  if (selection->binding.supply == BindingSupply::kOperator) {
    return make_unexpected(
        source_error(Error{ErrorCode::kPermissionDenied, "BINDING_OVERRIDE_NOT_ALLOWED"},
                     selection.get(),
                     family,
                     "external attachment",
                     "let the Operator provide this binding or declare external supply"));
  }
  if (!selection->binding.resource.empty()) {
    return make_unexpected(
        source_error(Error{ErrorCode::kInvalidArgument, "BINDING_RESOURCE_GROUP_REQUIRED"},
                     selection.get(),
                     family,
                     "source-only attachment",
                     "bind the selected resource and its FD together"));
  }
  if (find(bindings, selection) != nullptr) {
    return make_unexpected(
        source_error(Error{ErrorCode::kDuplicateName, "BINDING_DUPLICATE_SOURCE"},
                     selection.get(),
                     family,
                     "second attachment",
                     "stage each source once"));
  }
  bindings.state_->sources.push_back({std::move(selection), std::move(attachment)});
  return {};
}

expected<void, Error> RunBindingsAccess::stage_resource(
    RunBindings& bindings, std::shared_ptr<const ResourceSelection> selection,
    std::shared_ptr<NativeResource> owner, std::shared_ptr<RunReadinessAttachment> coherent_fd,
    std::optional<std::uint64_t> captured_revision) {
  if (!bindings.state_)
    return make_unexpected(resource_error(Error{ErrorCode::kClosed, "RUN_BINDINGS_CONSUMED"},
                                          selection.get(),
                                          "consumed set",
                                          "create fresh RunBindings"));
  if (!selection || !selection->declaration || !owner || !selection->declaration->accepts(*owner)) {
    return make_unexpected(resource_error(Error{ErrorCode::kIncompatible, "RESOURCE_TYPE_MISMATCH"},
                                          selection.get(),
                                          "incompatible native owner",
                                          "bind an owner of the selected registered type"));
  }
  if (selection->declaration->facts.supply == BindingSupply::kOperator) {
    return make_unexpected(
        resource_error(Error{ErrorCode::kPermissionDenied, "RESOURCE_OVERRIDE_NOT_ALLOWED"},
                       selection.get(),
                       "external owner",
                       "let the Operator factory supply this resource or declare external supply"));
  }
  if (static_cast<bool>(selection->source) != static_cast<bool>(coherent_fd) ||
      (selection->source &&
       (selection->source->binding.family != ReadinessBindingFamily::kFD ||
        selection->source->binding.resource != selection->declaration->facts.name ||
        selection->source->binding.supply != selection->declaration->facts.supply))) {
    return make_unexpected(
        resource_error(Error{ErrorCode::kInvalidArgument, "RESOURCE_COHERENT_BINDING_REQUIRED"},
                       selection.get(),
                       coherent_fd ? "attachment present" : "attachment absent",
                       "bind grouped resources with bind_resource_fd and standalone resources with "
                       "bind_resource"));
  }
  auto& state = *bindings.state_;
  if (std::ranges::any_of(state.resources,
                          [&](const auto& entry) {
                            return entry.selection->registration == selection->registration &&
                                   entry.selection->declaration->facts.name ==
                                       selection->declaration->facts.name;
                          }) ||
      (selection->source && find(bindings, selection->source) != nullptr)) {
    return make_unexpected(
        resource_error(Error{ErrorCode::kDuplicateName, "RESOURCE_DUPLICATE_SLOT"},
                       selection.get(),
                       "second owner",
                       "stage each resource slot once"));
  }
  std::optional<ResourceSnapshot> snapshot;
  if (!captured_revision) {
    auto captured = NativeResourceAccess::snapshot(*owner);
    if (!captured)
      return make_unexpected(resource_error(std::move(captured.error()),
                                            selection.get(),
                                            "managed operation active",
                                            "finish the managed operation before staging"));
    snapshot.emplace(std::move(*captured));
    captured_revision = snapshot->revision;
  }
  // Reserve every fallible allocation before publishing either member of the group.
  state.resources.reserve(state.resources.size() + 1);
  if (coherent_fd)
    state.sources.reserve(state.sources.size() + 1);
  if (coherent_fd)
    state.sources.push_back({selection->source, std::move(coherent_fd)});
  state.resources.push_back({std::move(selection), std::move(owner), {}, *captured_revision});
  return {};
}

expected<std::unique_ptr<RunBindingState>, Error> RunBindingsAccess::consume(
    RunBindings& bindings) {
  if (!bindings.state_) {
    return make_unexpected(Error{ErrorCode::kClosed, "RUN_BINDINGS_CONSUMED"});
  }
  return std::move(bindings.state_);
}

void RunBindingsAccess::close(RunBindings& bindings) noexcept {
  bindings.state_.reset();
}

const RunReadinessAttachment* RunBindingsAccess::find(
    const RunBindings& bindings, const std::shared_ptr<const SourceSelection>& selection) noexcept {
  if (!bindings.state_ || !selection) {
    return nullptr;
  }
  const auto found = std::ranges::find_if(bindings.state_->sources, [&](const auto& entry) {
    return same_source(*entry.selection, *selection);
  });
  return found == bindings.state_->sources.end() ? nullptr : found->attachment.get();
}

expected<bool, Error> ReadinessLifecycleAccess::preflight(LifecycleContext& context,
                                                          const void* declaration,
                                                          ReadinessBindingFamily family) noexcept {
  if (context.state_ == nullptr || context.state_->preflight_readiness == nullptr)
    return make_unexpected(Error{ErrorCode::kLifecycleInvalidCallingContext});
  return context.state_->preflight_readiness(context.state_->service_state, declaration, family);
}

expected<void, Error> ReadinessLifecycleAccess::attach(
    LifecycleContext& context, const void* declaration, ReadinessBindingFamily family,
    expected<std::shared_ptr<RunReadinessAttachment>, Error> attachment) noexcept {
  if (context.state_ == nullptr || context.state_->bind_readiness == nullptr) {
    return make_unexpected(Error{ErrorCode::kLifecycleInvalidCallingContext});
  }
  return context.state_->bind_readiness(
      context.state_->service_state, declaration, family, std::move(attachment));
}

expected<std::shared_ptr<RunReadinessIdentity>, Error> ReadinessLifecycleAccess::identity(
    LifecycleContext& context, const void* declaration, ReadinessBindingFamily family) noexcept {
  if (context.state_ == nullptr || context.state_->readiness_identity == nullptr)
    return make_unexpected(Error{ErrorCode::kLifecycleInvalidCallingContext});
  return context.state_->readiness_identity(context.state_->service_state, declaration, family);
}

void ReadinessDeclarationAccess::declare_resource_source(
    OperatorSpec& spec, ReadableSource& source, std::string_view name, const void* resource_slot,
    const std::type_info& native_type, ReadinessBindingDeclaration binding,
    std::shared_ptr<const ResourceSourceRecipe> recipe) {
  const auto resource =
      std::ranges::find(spec.resources_, resource_slot, &OperatorSpec::ResourceRecord::declaration);
  if (resource == spec.resources_.end() || !recipe || resource->descriptor->type == nullptr ||
      *resource->descriptor->type != native_type || !resource->descriptor->facts.source.empty()) {
    throw RuntimeError{Error{ErrorCode::kInvalidArgument, "RESOURCE_SOURCE_GROUP_INVALID"}};
  }
  if (name.empty() || spec.names_.contains(std::string{name}) ||
      spec.declarations_.contains(&source)) {
    throw RuntimeError{Error{ErrorCode::kInvalidArgument, "RESOURCE_SOURCE_DECLARATION_INVALID"}};
  }
  // Construct both association directions and the cold recipe before publishing anything. No
  // resource/getter is touched here. A rejected declaration leaves names, builders and wrappers
  // available for a valid retry using the same objects.
  auto descriptor = std::make_shared<ResourceDeclarationDescriptor>(*resource->descriptor);
  descriptor->facts.source = name;
  descriptor->source_recipe = std::move(recipe);
  binding.supply = descriptor->facts.supply;
  binding.resource = descriptor->facts.name;
  OperatorSpec::SourceRecord row{
      .declaration = &source,
      .name = std::string{name},
      .kind = ReadinessSourceKind::kReadable,
      .builder_family = OperatorSpec::SourceBuilderFamily::kSingleWitness,
      .builder_index = spec.single_source_builders_.size(),
      .binding = std::move(binding)};
  spec.sources_.reserve(spec.sources_.size() + 1U);
  const auto inserted_name = spec.names_.insert(row.name).first;
  bool inserted_declaration = false;
  try {
    spec.declarations_.insert(&source);
    inserted_declaration = true;
    spec.single_source_builders_.emplace_back();
  } catch (...) {
    if (inserted_declaration)
      spec.declarations_.erase(&source);
    spec.names_.erase(inserted_name);
    throw;
  }
  static_assert(std::is_nothrow_move_constructible_v<OperatorSpec::SourceRecord>);
  spec.sources_.push_back(std::move(row));
  resource->descriptor = std::move(descriptor);
}

void ReadinessDeclarationAccess::declare(OperatorSpec& spec, const void* source,
                                         ReadinessSourceKind kind,
                                         const ReadinessBindingDeclaration& declaration) {
  const auto found =
      std::ranges::find(spec.sources_, source, &OperatorSpec::SourceRecord::declaration);
  if (found == spec.sources_.end() || found->kind != kind) {
    throw RuntimeError{Error{ErrorCode::kInvalidArgument, "BINDING_SOURCE_NOT_DECLARED"}};
  }
  if (found->binding.family != ReadinessBindingFamily::kNone) {
    throw RuntimeError{Error{ErrorCode::kDuplicateName, "BINDING_ALREADY_DECLARED"}};
  }
  if (declaration.supply != BindingSupply::kExternalRequired &&
      declaration.supply != BindingSupply::kOperator &&
      declaration.supply != BindingSupply::kExternalOrOperatorDefault) {
    throw RuntimeError{Error{ErrorCode::kInvalidArgument, "BINDING_SUPPLY_INVALID"}};
  }
  found->binding = declaration;
}

}  // namespace detail
}  // namespace holoscan
