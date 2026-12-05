/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <memory>

#include "runtime_lifecycle_progress.hpp"
#include "runtime_readiness_registry.hpp"

#include "native_readiness_wait.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <new>
#include <utility>

#include "../core/condition_internal.hpp"
#include "../core/operator_spec_compiler_access.hpp"
#include "../core/operator_spec_runtime_access.hpp"
#include "../core/resource_internal.hpp"
#include "graph_exec.hpp"
#include "runtime_cuda_condition.hpp"
#include "runtime_notification_source.hpp"
#include "runtime_worker.hpp"

namespace holoscan::detail {
namespace {
Error readiness_setup_error(ErrorCode code, const char* token, std::string_view owner,
                            std::string_view source, std::string_view resource,
                            std::string_view required, const char* provided,
                            const char* remedy) noexcept {
  std::array<char, DiagnosticCapture::kTextCapacity> text{};
  static_cast<void>(
      std::snprintf(text.data(),
                    text.size(),
                    "%s operator=%.*s source=%.*s slot=%.*s required=%.*s provided=%s remedy=%s",
                    token,
                    static_cast<int>(std::min(owner.size(), std::size_t{1024})),
                    owner.empty() ? "" : owner.data(),
                    static_cast<int>(std::min(source.size(), std::size_t{512})),
                    source.empty() ? "" : source.data(),
                    static_cast<int>(std::min(resource.size(), std::size_t{512})),
                    resource.empty() ? "" : resource.data(),
                    static_cast<int>(std::min(required.size(), std::size_t{512})),
                    required.empty() ? "" : required.data(),
                    provided,
                    remedy));
  try {
    return Error{code, text.data()};
  } catch (const std::bad_alloc&) {
    return Error{code};
  }
}

bool needs_resource_safety(const ExecutionPlanState& plan,
                           const RuntimeOperatorInstance& instance) {
  const bool resources = instance.replay_spec != nullptr &&
                         !OperatorSpecCompilerAccess::resources(*instance.replay_spec).empty();
  const bool native_attachment = std::ranges::any_of(plan.readiness, [&](const auto& row) {
    return row.owner == instance.vertex && row.referenced && row.materialized &&
           (row.binding.family == ReadinessBindingFamily::kFD ||
            row.binding.family == ReadinessBindingFamily::kRDMA ||
            row.binding.family == ReadinessBindingFamily::kCallback ||
            (row.condition && row.condition->cuda_kernel));
  });
  return resources || native_attachment;
}

class NativeConditionAttachment final : public RunReadinessAttachment {
 public:
  NativeConditionAttachment(std::shared_ptr<const ConditionDescriptor> descriptor, void* receiver)
      : descriptor_(std::move(descriptor)), receiver_(receiver) {}
  expected<bool, Error> observe() const noexcept override {
    return descriptor_->evaluator->invoke(receiver_);
  }
  int wait_descriptor() const noexcept override { return -1; }

 private:
  std::shared_ptr<const ConditionDescriptor> descriptor_;
  void* receiver_;
};
}  // namespace

struct RuntimeReadinessRegistry::Slot final : RunReadinessAttachment {
  VertexId owner{};
  SourceId source{};
  ReadinessSourceKind kind{};
  ReadinessBindingFamily family{};
  // Borrow only immutable Plan strings; the session retains the Plan through registry retirement.
  std::string_view owner_path;
  std::string_view name;
  std::string_view resource_name;
  std::string_view resource_type;
  const void* declaration{};
  BindingOrigin origin{BindingOrigin::kOperator};
  std::shared_ptr<RunReadinessAttachment> current;
  std::shared_ptr<RunReadinessAttachment> candidate;
  std::shared_ptr<RunReadinessIdentity> identity;
  Resource* resource{};
  std::shared_ptr<const ConditionDescriptor> condition;
  ErrorCode failure{ErrorCode::kSuccess};
  bool active{};  // Frozen Plan materialization; independent of resource-owner admission.
  bool callback_active{};
  bool arm{};
  bool forward{};
  std::uint64_t installation_epoch{1U};  // Lifecycle mutation is quiescent with the owner.

  void install(std::shared_ptr<RunReadinessAttachment> attachment) noexcept {
    if (family == ReadinessBindingFamily::kFD || family == ReadinessBindingFamily::kRDMA) {
      installation_epoch = next_native_wait_epoch(installation_epoch);
    }
    current = std::move(attachment);
  }
  std::uint64_t wait_installation_epoch() const noexcept override {
    return current && (family == ReadinessBindingFamily::kFD ||
                       family == ReadinessBindingFamily::kRDMA)
               ? installation_epoch
               : 0U;
  }

  expected<bool, Error> observe() const noexcept override {
    return current ? current->observe()
                   : expected<bool, Error>{make_unexpected(Error{ErrorCode::kNotReady})};
  }
  expected<void, Error> observe_health() const noexcept override {
    return current ? current->observe_health()
                   : expected<void, Error>{make_unexpected(Error{ErrorCode::kNotReady})};
  }
  expected<std::optional<bool>, Error> observe_condition() const noexcept override {
    return current
               ? current->observe_condition()
               : expected<std::optional<bool>, Error>{make_unexpected(Error{ErrorCode::kNotReady})};
  }
  int wait_descriptor() const noexcept override {
    return current ? current->wait_descriptor() : -1;
  }
  expected<std::uint64_t, Error> observe_progress() const noexcept override {
    return current ? current->observe_progress()
                   : expected<std::uint64_t, Error>{make_unexpected(Error{ErrorCode::kNotReady})};
  }
};

struct RuntimeReadinessRegistry::Resource {
  VertexId vertex{};
  OperatorInstanceId operator_id{};
  std::uint32_t lane{};
  std::size_t index{};
  std::string_view owner_path;
  const void* declaration{};
  const std::type_info* type{};
  const ResourceSlotIdentity* identity{};
  // Declared first: provider teardown code remains usable through descriptor/owner/lease drop.
  std::shared_ptr<void> provider_pin;
  std::shared_ptr<const ResourceDeclarationDescriptor> descriptor;
  bool external{};
  bool release_attempted{};
  bool user_entered{};
  LifecycleTransactionId created_transaction{};
  LifecycleTransitionPhase created_phase{LifecycleTransitionPhase::kNone};
  std::shared_ptr<NativeResource> owner;
  std::optional<ResourceLease> lease;
};

struct RuntimeReadinessRegistry::Safety {
  VertexId owner{};
  // Claim blocks destructive cleanup immediately. Only Published permits reading cause bytes.
  enum class State : std::uint8_t { kSafe, kClaimed, kPublished };
  std::atomic<State> state{State::kSafe};
  // Lifecycle dispatch is serialized; terminal inspection follows controller/lane join.
  bool exposed{};
  ExecutionPartitionId gpu_resident_partition{};
  RuntimeReadinessSafetyFailure failure;

  void latch(SourceId source, LifecycleStage stage, LifecycleTransitionPhase phase,
             const DiagnosticCapture& cause) noexcept {
    auto expected = State::kSafe;
    if (!state.compare_exchange_strong(expected, State::kClaimed, std::memory_order_acq_rel))
      return;
    failure = {owner, source, stage, phase, cause};
    state.store(State::kPublished, std::memory_order_release);
  }
};

RuntimeReadinessRegistry::~RuntimeReadinessRegistry() = default;

expected<void, Error> RuntimeReadinessRegistry::admit_resource(Resource& resource,
                                                               RunBindingState* supplied) {
  if (resource.descriptor->provider) {
    const auto& provider = *resource.descriptor->provider;
    if (provider.acquire == nullptr)
      return make_unexpected(Error{ErrorCode::kIncompatible, "RESOURCE_PROVIDER_INVALID"});
    auto pin = provider.acquire(provider.state);
    if (!pin)
      return make_unexpected(std::move(pin.error()));
    resource.provider_pin = std::move(*pin);
  }
  if (!resource.descriptor->valid_factory())
    return make_unexpected(Error{ErrorCode::kIncompatible, "RESOURCE_FACTORY_REPLAY_MISMATCH"});
  std::uint64_t revision{};
  if (supplied != nullptr) {
    const auto entry = std::ranges::find_if(supplied->resources, [&](const auto& candidate) {
      return candidate.vertex == resource.vertex &&
             candidate.selection->declaration->facts == resource.descriptor->facts;
    });
    if (entry != supplied->resources.end()) {
      resource.owner = entry->owner;
      revision = entry->revision;
      resource.external = true;
    }
  }
  if (!resource.owner && resource.descriptor->facts.supply == BindingSupply::kExternalRequired) {
    return make_unexpected(readiness_setup_error(ErrorCode::kNotFound,
                                                 "RESOURCE_EXTERNAL_REQUIRED",
                                                 resource.owner_path,
                                                 resource.descriptor->facts.source,
                                                 resource.descriptor->facts.name,
                                                 resource.descriptor->facts.type_name,
                                                 "missing external owner",
                                                 "bind the declared resource before run"));
  }
  if (resource.owner) {
    if (resource.descriptor->facts.supply == BindingSupply::kOperator ||
        !resource.descriptor->accepts(*resource.owner)) {
      return make_unexpected(
          readiness_setup_error(ErrorCode::kIncompatible,
                                "RESOURCE_TYPE_MISMATCH",
                                resource.owner_path,
                                resource.descriptor->facts.source,
                                resource.descriptor->facts.name,
                                resource.descriptor->facts.type_name,
                                "incompatible owner or forbidden external supply",
                                "bind the declared native type using its supply policy"));
    }
    auto lease = NativeResourceAccess::acquire_run(*resource.owner, revision);
    if (!lease)
      return make_unexpected(std::move(lease.error()));
    resource.lease.emplace(std::move(*lease));
    auto valid = resource.owner->validate_run_use();
    if (!valid)
      return make_unexpected(std::move(valid.error()));
  }
  return {};
}

expected<void, Error> RuntimeReadinessRegistry::add_resources(
    const RuntimeOperatorInstance& instance, RunBindingState* supplied) {
  if (!instance.replay_spec)
    return {};
  std::size_t index{};
  for (const auto& row : OperatorSpecCompilerAccess::resources(*instance.replay_spec)) {
    auto slot = std::make_unique<Resource>();
    slot->vertex = instance.vertex;
    slot->operator_id = instance.operator_id;
    slot->lane = instance.execution_lane;
    // Replay validation preserves the compiled per-vertex declaration order.
    slot->index = index++;
    slot->owner_path = instance.canonical_operator_path;
    slot->declaration = row.declaration;
    slot->type = row.descriptor->type;
    slot->identity = row.identity.get();
    slot->descriptor = row.descriptor;
    auto admitted = admit_resource(*slot, supplied);
    if (!admitted)
      return admitted;
    resources_.push_back(std::move(slot));
  }
  return {};
}

expected<void, Error> RuntimeReadinessRegistry::bind_condition(Slot& slot,
                                                               const ReadinessPlanRecord& row,
                                                               const RuntimeOperatorInstance& owner,
                                                               RunBindingState* supplied) {
  if (!owner.condition_binding || !row.condition) {
    return make_unexpected(Error{ErrorCode::kIncompatible, "CONDITION_REPLAY_MISMATCH"});
  }
  const auto& descriptor = ConditionBindingAccess::state(owner.condition_binding);
  if (descriptor && descriptor->cuda_kernel != nullptr) {
    auto attachment = make_cuda_condition_attachment(owner, cuda_test_control_);
    if (!attachment) {
      return make_unexpected(std::move(attachment.error()));
    }
    slot.install(std::move(*attachment));
    return {};
  }
  if (row.condition->external_flag && supplied != nullptr) {
    const auto external =
        std::ranges::find(supplied->sources, row.source_id, &RunReadinessEntry::source);
    if (external != supplied->sources.end()) {
      slot.origin = BindingOrigin::kExternal;
      slot.install(std::move(external->attachment));
      return {};
    }
  }
  if (!descriptor || !descriptor->evaluator) {
    return make_unexpected(readiness_setup_error(ErrorCode::kNotFound,
                                                 "CONDITION_FLAG_REQUIRED",
                                                 row.owner_path,
                                                 row.name,
                                                 {},
                                                 "external ConditionFlag",
                                                 "missing flag attachment",
                                                 "bind_condition_flag before run"));
  }
  void* receiver{};
  if (const auto* identity = descriptor->evaluator->resource_slot()) {
    const auto resource = std::ranges::find_if(resources_, [&](const auto& candidate) {
      return candidate->vertex == owner.vertex && candidate->identity == identity;
    });
    if (resource == resources_.end()) {
      return make_unexpected(
          readiness_setup_error(ErrorCode::kNotFound,
                                "CONDITION_RESOURCE_REQUIRED",
                                row.owner_path,
                                row.name,
                                row.condition->resource,
                                row.condition->resource_type,
                                "resource not admitted",
                                "declare and supply the Condition resource on this Operator"));
    }
    slot.resource = resource->get();
    slot.condition = descriptor;
    if (!(*resource)->owner && (*resource)->descriptor->factory)
      return {};
    if (!(*resource)->owner)
      return make_unexpected(
          readiness_setup_error(ErrorCode::kNotFound,
                                "CONDITION_RESOURCE_REQUIRED",
                                row.owner_path,
                                row.name,
                                row.condition->resource,
                                row.condition->resource_type,
                                "missing owner",
                                "bind_resource or select a native resource factory"));
    receiver = descriptor->evaluator->receiver(*(*resource)->owner);
  } else {
    receiver = descriptor->evaluator->receiver(*owner.op);
  }
  if (receiver == nullptr)
    return make_unexpected(
        readiness_setup_error(ErrorCode::kIncompatible,
                              "CONDITION_RECEIVER_MISMATCH",
                              row.owner_path,
                              row.name,
                              row.condition->resource,
                              "matching declared native receiver",
                              "incompatible receiver",
                              "declare the Condition on the matching Operator or resource type"));
  slot.install(std::make_shared<NativeConditionAttachment>(descriptor, receiver));
  return {};
}

expected<void, Error> RuntimeReadinessRegistry::bind_source(Slot& slot,
                                                            const ReadinessPlanRecord& row,
                                                            const RuntimeOperatorInstance& owner,
                                                            RunBindingState* supplied) {
  const auto& spec = *owner.replay_spec;
  const auto resource = std::ranges::find_if(resources_, [&](const auto& entry) {
    return entry->vertex == owner.vertex && entry->descriptor->facts.source == row.name;
  });
  if (resource != resources_.end())
    slot.resource = resource->get();
  for (std::size_t index = 0; index < OperatorSpecCompilerAccess::source_count(spec); ++index) {
    const auto declaration = OperatorSpecCompilerAccess::source(spec, index);
    if (declaration.name == row.name && declaration.kind == row.kind) {
      slot.declaration = declaration.declaration;
      break;
    }
  }
  if (slot.declaration == nullptr) {
    return make_unexpected(Error{ErrorCode::kInvalidArgument, "BINDING_DECLARATION_UNAVAILABLE"});
  }
  if (supplied != nullptr) {
    const auto external =
        std::ranges::find(supplied->sources, row.source_id, &RunReadinessEntry::source);
    if (external != supplied->sources.end()) {
      slot.origin = BindingOrigin::kExternal;
      if (slot.active)
        slot.install(std::move(external->attachment));
    }
  }
  if (!slot.active)
    return {};
  if (!slot.current) {
    bool arm_callback = false;
    for (std::size_t index = 0; index < OperatorSpecRuntimeAccess::lifecycle_callback_count(spec);
         ++index) {
      arm_callback = arm_callback || OperatorSpecRuntimeAccess::lifecycle_stage(spec, index) ==
                                         LifecycleStage::kArm;
    }
    const bool automatic = slot.resource != nullptr && slot.resource->descriptor->factory &&
                           slot.resource->descriptor->source_recipe;
    if (!arm_callback && !automatic) {
      return make_unexpected(readiness_setup_error(
          ErrorCode::kNotFound,
          "BINDING_OPERATOR_ARM_MISSING",
          row.owner_path,
          row.name,
          row.binding.resource,
          "Arm callback or matching grouped FD factory",
          "missing provider",
          "register Arm or the grouped factory, or bind the external source before run"));
    }
  }
  return {};
}

expected<void, Error> RuntimeReadinessRegistry::add_source(
    const ExecutionPlanState& plan, const ReadinessPlanRecord& row,
    std::span<RuntimeOperatorInstance> operators, RunBindingState* supplied) {
  if ((row.binding.family == ReadinessBindingFamily::kNone &&
       row.kind != ReadinessSourceKind::kCondition)) {
    return {};
  }
  const auto owner = std::ranges::find(operators, row.owner, &RuntimeOperatorInstance::vertex);
  if (owner == operators.end() || owner->replay_spec == nullptr) {
    return make_unexpected(Error{ErrorCode::kInvalidArgument, "BINDING_OWNER_UNAVAILABLE"});
  }
  auto slot = std::make_unique<Slot>();
  slot->owner = row.owner;
  slot->source = row.source_id;
  slot->kind = row.kind;
  slot->family = row.binding.family;
  slot->owner_path = row.owner_path;
  slot->name = row.name;
  slot->resource_name = row.condition ? row.condition->resource : row.binding.resource;
  slot->resource_type =
      row.condition ? std::string_view{row.condition->resource_type} : std::string_view{};
  slot->active = row.referenced && row.materialized;
  if (slot->active && slot->family == ReadinessBindingFamily::kRDMA)
    slot->identity = std::make_shared<RunReadinessIdentity>();
  if (row.kind == ReadinessSourceKind::kCondition &&
      (plan.executable_factories.port_binding_factory ||
       plan.executable_factories.test_direct_activation_count != 0U))
    return {};
  auto bound = row.kind == ReadinessSourceKind::kCondition
                   ? bind_condition(*slot, row, *owner, supplied)
                   : bind_source(*slot, row, *owner, supplied);
  if (!bound)
    return bound;
  slots_.push_back(std::move(slot));
  return {};
}

expected<std::unique_ptr<RuntimeReadinessRegistry>, Error> RuntimeReadinessRegistry::create(
    const ExecutionPlanState& plan, ProcessGroupId process_group,
    std::span<RuntimeOperatorInstance> operators, RunBindingState* supplied,
    std::shared_ptr<RuntimeLifecycleProgress> progress, VertexId* failure_owner) {
  if (failure_owner != nullptr)
    *failure_owner = {};
  auto registry = std::unique_ptr<RuntimeReadinessRegistry>{new RuntimeReadinessRegistry};
  registry->provenance_ = plan.plan_generation;
  registry->cuda_test_control_ = plan.executable_factories.test_cuda_execution_control;
  registry->progress_ = std::move(progress);
  for (const auto& instance : operators) {
    if (failure_owner != nullptr)
      *failure_owner = instance.vertex;
    // Native state can be owned directly by an Operator rather than a ResourceSlot. Track every
    // member before startup, including device-specific host fallback, so failed Stop/Release
    // callbacks retain the complete session closure even after graph quiescence succeeds.
    const bool gpu_resident_member =
        std::ranges::any_of(plan.cuda_graph_execution_regions, [&](const auto& region) {
          return region.gpu_resident && region.process_group == process_group &&
                 region.partition == instance.partition;
        });
    if (needs_resource_safety(plan, instance) || gpu_resident_member) {
      auto safety = std::make_unique<Safety>();
      safety->owner = instance.vertex;
      if (gpu_resident_member) {
        safety->gpu_resident_partition = instance.partition;
      }
      registry->safety_.push_back(std::move(safety));
    }
    auto added = registry->add_resources(instance, supplied);
    if (!added)
      return make_unexpected(std::move(added.error()));
  }
  const auto supplied_resources = supplied == nullptr
                                      ? std::span<const RunResourceEntry>{}
                                      : std::span<const RunResourceEntry>{supplied->resources};
  for (const auto& entry : supplied_resources) {
    if (std::ranges::none_of(registry->resources_, [&](const auto& slot) {
          return slot->vertex == entry.vertex && slot->owner == entry.owner;
        })) {
      if (failure_owner != nullptr)
        *failure_owner = entry.vertex;
      return make_unexpected(
          readiness_setup_error(ErrorCode::kInvalidArgument,
                                "RESOURCE_OWNER_UNUSED",
                                entry.selection->operator_name,
                                entry.selection->declaration->facts.source,
                                entry.selection->declaration->facts.name,
                                "resource admitted by this Plan",
                                "unmatched staged owner",
                                "select a resource from the exact compiled graph"));
    }
  }
  for (const auto& row : plan.readiness) {
    if (!worker_owns_vertex(plan, process_group, row.owner))
      continue;
    if (failure_owner != nullptr)
      *failure_owner = row.owner;
    auto added = registry->add_source(plan, row, operators, supplied);
    if (!added)
      return make_unexpected(std::move(added.error()));
  }
  if (failure_owner != nullptr)
    *failure_owner = {};
  return registry;
}

expected<std::shared_ptr<NativeResource>, Error> RuntimeReadinessRegistry::resource(
    VertexId vertex, const void* declaration, const std::type_info& type) const noexcept {
  for (const auto& slot : resources_) {
    if (slot->vertex == vertex && slot->declaration == declaration && *slot->type == type) {
      return slot->owner;
    }
  }
  return make_unexpected(Error{ErrorCode::kInvalidArgument});
}

RunReadinessAttachment* RuntimeReadinessRegistry::find(SourceId source) const noexcept {
  const auto slot =
      std::ranges::find_if(slots_, [source](const auto& entry) { return entry->source == source; });
  return slot == slots_.end() || !(*slot)->active ? nullptr : slot->get();
}

expected<BindingOrigin, Error> RuntimeReadinessRegistry::origin(
    VertexId owner, SourceId source, ReadinessSourceKind kind,
    std::uint64_t provenance) const noexcept {
  if (provenance != provenance_) {
    return make_unexpected(Error{ErrorCode::kStaleEndpoint});
  }
  for (const auto& slot : slots_) {
    if (slot->source == source && slot->kind == kind && slot->owner == owner &&
        slot->callback_active) {
      return slot->origin;
    }
  }
  return make_unexpected(Error{ErrorCode::kPermissionDenied});
}

expected<void, Error> RuntimeReadinessRegistry::acquire_default_resources(
    VertexId owner, LifecycleStage stage, LifecycleTransitionPhase phase,
    LifecycleContext& context) {
  for (auto& resource : resources_) {
    if (resource->vertex != owner || resource->external || !resource->descriptor->factory)
      continue;
    if (resource->descriptor->factory->stage() != stage || resource->owner)
      continue;
    // Resource and all attempt fields already exist before invoking a provider. Store its
    // returned owner before acquisition/validation; a lease conflict never grants release.
    auto created = [&] {
      const RuntimeLifecycleProgressScope provider{
          progress_.get(),
          {.kind = RuntimeLifecycleProgressKind::kFactoryCreate,
           .owner = resource->vertex,
           .operator_id = resource->operator_id,
           .lane = resource->lane,
           .resource_index = resource->index,
           .stage = stage,
           .phase = phase}};
      return resource->descriptor->factory->create(context);
    }();
    if (!created)
      return make_unexpected(std::move(created.error()));
    resource->owner = std::move(*created);
    resource->created_transaction = restart_transaction_;
    resource->created_phase = phase;
    resource->release_attempted = false;
    resource->user_entered = false;
    if (!resource->owner)
      return make_unexpected(Error{ErrorCode::kNotFound, "RESOURCE_FACTORY_RETURNED_NULL"});
    std::uint64_t revision{};
    {
      auto snapshot = NativeResourceAccess::snapshot(*resource->owner);
      if (!snapshot) {
        resource->owner.reset();
        return make_unexpected(std::move(snapshot.error()));
      }
      revision = snapshot->revision;
    }
    auto lease = NativeResourceAccess::acquire_run(*resource->owner, revision);
    if (!lease) {
      resource->owner.reset();
      return make_unexpected(std::move(lease.error()));
    }
    resource->lease.emplace(std::move(*lease));
    auto valid = resource->owner->validate_run_use();
    if (!valid) {
      DiagnosticCapture cause;
      cause.append(valid.error().code, valid.error().message);
      static_cast<void>(release_default(*resource, stage, phase, false, cause));
      return valid;
    }
  }
  return {};
}

expected<void, Error> RuntimeReadinessRegistry::attach_default_arm_sources(VertexId owner) {
  for (auto& slot : slots_) {
    if (!slot->active || slot->owner != owner || slot->origin != BindingOrigin::kOperator ||
        slot->resource == nullptr || !slot->resource->owner ||
        !slot->resource->descriptor->factory || !slot->resource->descriptor->source_recipe)
      continue;
    auto attached = slot->resource->descriptor->source_recipe->attach(slot->resource->owner);
    if (!attached) {
      record_attachment_failure(
          owner, slot->source, attached.error().code, attached.error().message);
      return make_unexpected(std::move(attached.error()));
    }
    slot->candidate = std::move(*attached);
  }
  return {};
}

expected<void, Error> RuntimeReadinessRegistry::prepare_start_sources(VertexId owner,
                                                                      bool forward) {
  for (auto& slot : slots_) {
    if (slot->active && slot->owner == owner && forward) {
      if (slot->condition && !slot->current) {
        auto resolved = prepare_condition(*slot);
        if (!resolved) {
          record_attachment_failure(
              owner, slot->source, resolved.error().code, resolved.error().message);
          return resolved;
        }
      }
      if (!slot->current)
        continue;
      auto prepared = slot->current->prepare_start();
      if (!prepared) {
        record_attachment_failure(
            owner, slot->source, prepared.error().code, prepared.error().message);
        return prepared;
      }
    }
  }
  return {};
}

expected<void, Error> RuntimeReadinessRegistry::enter_callback(VertexId owner, LifecycleStage stage,
                                                               LifecycleTransitionPhase phase,
                                                               LifecycleContext& context) {
  if (unsafe(owner))
    return make_unexpected(Error{ErrorCode::kNotReady, "RESOURCE_TEARDOWN_UNCERTAIN"});
  // Readiness kernels can borrow native state even when no operator activation was accepted.
  // Fence before the user inverse, including restart and rollback, rather than after its callback.
  if (stage == LifecycleStage::kStop || stage == LifecycleStage::kRelease) {
    auto retired = retire_conditions(std::span<const VertexId>{&owner, 1U});
    if (!retired) {
      return retired;
    }
  }
  for (auto& slot : slots_) {
    if (slot->owner != owner || slot->kind == ReadinessSourceKind::kCondition) {
      continue;
    }
    slot->callback_active = true;
    slot->arm = stage == LifecycleStage::kArm;
    slot->forward = phase == LifecycleTransitionPhase::kStartupForward ||
                    phase == LifecycleTransitionPhase::kRestartForward ||
                    phase == LifecycleTransitionPhase::kRestoreOld;
    slot->failure = ErrorCode::kSuccess;
    slot->candidate.reset();
  }
  const bool forward = phase == LifecycleTransitionPhase::kStartupForward ||
                       phase == LifecycleTransitionPhase::kRestartForward ||
                       phase == LifecycleTransitionPhase::kRestoreOld;
  if (forward) {
    auto acquired = acquire_default_resources(owner, stage, phase, context);
    if (!acquired)
      return acquired;
    if (stage == LifecycleStage::kArm) {
      auto attached = attach_default_arm_sources(owner);
      if (!attached)
        return attached;
    }
  }
  if (stage == LifecycleStage::kStart) {
    auto prepared = prepare_start_sources(owner, forward);
    if (!prepared)
      return prepared;
  }
  return {};
}

expected<std::shared_ptr<RunReadinessIdentity>, Error> RuntimeReadinessRegistry::identity(
    VertexId owner, const void* declaration, ReadinessBindingFamily family) const noexcept {
  for (const auto& slot : slots_) {
    if (slot->owner == owner && slot->declaration == declaration && slot->family == family &&
        slot->callback_active && slot->arm && slot->forward && slot->identity)
      return slot->identity;
  }
  return make_unexpected(Error{ErrorCode::kLifecycleInvalidCallingContext});
}

void RuntimeReadinessRegistry::record_attachment_failure(VertexId owner, SourceId source,
                                                         ErrorCode code,
                                                         std::string_view message) noexcept {
  if (!callback_failed()) {
    callback_failure_ = code;
    callback_source_ = source;
    // Capture now: a later report_error must not overtake this cause. An earlier explicit user
    // report remains primary, with this first native cause retained once as secondary evidence.
    if (callback_capture_ != nullptr)
      callback_capture_->append(code, message);
  }
  for (auto& slot : slots_) {
    if (slot->owner == owner && slot->failure == ErrorCode::kSuccess)
      slot->failure = code;
  }
}

expected<bool, Error> RuntimeReadinessRegistry::preflight(VertexId owner, const void* declaration,
                                                          ReadinessBindingFamily family) noexcept {
  Slot* selected = nullptr;
  bool callback_active = false;
  for (auto& slot : slots_) {
    if (slot->owner != owner || slot->kind == ReadinessSourceKind::kCondition) {
      continue;
    }
    callback_active = callback_active || slot->callback_active;
    if (slot->declaration == declaration) {
      selected = slot.get();
    }
  }
  const auto reject = [&](ErrorCode code, std::string_view message) -> expected<bool, Error> {
    if (callback_active)
      record_attachment_failure(
          owner, selected != nullptr ? selected->source : SourceId{}, code, message);
    return make_unexpected(Error{code});
  };
  if (!callback_active || selected == nullptr || !selected->arm || !selected->forward) {
    return reject(ErrorCode::kLifecycleInvalidCallingContext, "READINESS_BINDING_CONTEXT_INVALID");
  }
  if (selected->failure != ErrorCode::kSuccess) {
    // Preserve the first actual failure; every owner slot may already be poisoned by it.
    return make_unexpected(Error{selected->failure});
  }
  if (selected->origin != BindingOrigin::kOperator || selected->family != family) {
    return reject(ErrorCode::kPermissionDenied, "READINESS_BINDING_FAMILY_OR_ORIGIN_INVALID");
  }
  if (selected->candidate) {
    return reject(ErrorCode::kDuplicateName, "READINESS_BINDING_DUPLICATE");
  }
  return selected->active;
}

expected<void, Error> RuntimeReadinessRegistry::attach(
    VertexId owner, const void* declaration, ReadinessBindingFamily family,
    expected<std::shared_ptr<RunReadinessAttachment>, Error> attachment) noexcept {
  auto admitted = preflight(owner, declaration, family);
  if (!admitted)
    return make_unexpected(std::move(admitted.error()));
  if (!*admitted)
    return {};
  const auto selected = std::ranges::find_if(slots_, [&](const auto& slot) {
    return slot->owner == owner && slot->declaration == declaration;
  });
  if (!attachment) {
    record_attachment_failure(
        owner, (*selected)->source, attachment.error().code, attachment.error().message);
    return make_unexpected(std::move(attachment.error()));
  }
  if (!*attachment) {
    record_attachment_failure(
        owner, (*selected)->source, ErrorCode::kInvalidArgument, "READINESS_ATTACHMENT_REQUIRED");
    return make_unexpected(Error{ErrorCode::kInvalidArgument});
  }
  (*selected)->candidate = std::move(*attachment);
  return {};
}

ErrorCode RuntimeReadinessRegistry::validate_callback_transaction(VertexId owner,
                                                                  bool success) noexcept {
  ErrorCode failure = ErrorCode::kSuccess;
  // Validate the whole owner transaction before changing any published slot.
  for (const auto& slot : slots_) {
    if (slot->owner != owner || !slot->callback_active) {
      continue;
    }
    if (slot->failure != ErrorCode::kSuccess) {
      failure = slot->failure;
      break;
    }
    if (success && slot->active && slot->arm && slot->forward &&
        slot->origin == BindingOrigin::kOperator && !slot->candidate) {
      failure = ErrorCode::kNotFound;
      record_attachment_failure(owner, slot->source, failure, "READINESS_ARM_ATTACHMENT_REQUIRED");
      break;
    }
  }
  return failure;
}

void RuntimeReadinessRegistry::commit_callback_candidates(VertexId owner, bool success,
                                                          ErrorCode failure) noexcept {
  for (auto& slot : slots_) {
    if (slot->owner != owner || !slot->callback_active) {
      continue;
    }
    if (success && failure == ErrorCode::kSuccess && slot->candidate) {
      slot->install(std::move(slot->candidate));
    }
    // A failed forward attempt may need the cleanup barrier before its candidate can be dropped.
    if (success && failure == ErrorCode::kSuccess)
      slot->candidate.reset();
    slot->callback_active = false;
  }
}

expected<void, Error> RuntimeReadinessRegistry::release_callback_resources(
    VertexId owner, LifecycleStage stage, LifecycleTransitionPhase phase, bool success,
    bool user_entered, bool forward, ErrorCode failure, DiagnosticCapture& cause) noexcept {
  for (auto& resource : resources_) {
    if (resource->vertex != owner || resource->external || !resource->owner ||
        !resource->descriptor->factory)
      continue;
    resource->user_entered =
        resource->user_entered ||
        (forward && (user_entered || (success && stage == LifecycleStage::kStart)));
    const auto created_stage = resource->descriptor->factory->stage();
    const bool failed_creation_stage =
        forward && (!success || failure != ErrorCode::kSuccess) && created_stage == stage &&
        resource->created_transaction == restart_transaction_ && resource->created_phase == phase;
    const bool applicable_inverse =
        !forward && success &&
        ((stage == LifecycleStage::kStop && created_stage > LifecycleStage::kAllocate) ||
         (stage == LifecycleStage::kRelease && created_stage <= LifecycleStage::kAllocate)) &&
        (phase != LifecycleTransitionPhase::kForwardRollback ||
         resource->created_transaction == restart_transaction_) &&
        (phase != LifecycleTransitionPhase::kPreRestartTeardown || !restart_stage_ ||
         created_stage >= *restart_stage_);
    if (failed_creation_stage || applicable_inverse) {
      // Inverse callbacks themselves may submit work even before Start or any user forward
      // callback. Only untouched failed acquisition/admission can bypass the retirement barrier.
      auto released = release_default(
          *resource, stage, phase, applicable_inverse || resource->user_entered, cause);
      if (!released) {
        cause.append(released.error().code, released.error().message);
        return released;
      }
    }
  }
  return {};
}

void RuntimeReadinessRegistry::finish_callback_attachments(VertexId owner, LifecycleStage stage,
                                                           LifecycleTransitionPhase phase,
                                                           bool success) noexcept {
  if (!unsafe(owner) && stage == LifecycleStage::kStop && success &&
      (phase != LifecycleTransitionPhase::kPreRestartTeardown || !restart_stage_ ||
       *restart_stage_ <= LifecycleStage::kArm)) {
    for (auto& slot : slots_) {
      if (slot->owner == owner && slot->origin == BindingOrigin::kOperator &&
          slot->kind != ReadinessSourceKind::kCondition) {
        slot->candidate.reset();
        slot->install({});
      }
    }
  }
  if (!unsafe(owner)) {
    for (auto& slot : slots_)
      if (slot->owner == owner)
        slot->candidate.reset();
  }
}

expected<void, Error> RuntimeReadinessRegistry::leave_callback(VertexId owner, LifecycleStage stage,
                                                               LifecycleTransitionPhase phase,
                                                               bool success, bool user_entered,
                                                               DiagnosticCapture& cause) noexcept {
  if (unsafe(owner)) {
    cause.append(ErrorCode::kNotReady, "RESOURCE_TEARDOWN_UNCERTAIN");
    return make_unexpected(Error{ErrorCode::kNotReady});
  }
  const ErrorCode failure = validate_callback_transaction(owner, success);
  if (failure != ErrorCode::kSuccess &&
      (stage == LifecycleStage::kStop || stage == LifecycleStage::kRelease)) {
    // A rejected native operation poisons the inverse even when user code returns Ok. Retain
    // the complete owner/lease/attachment closure before any provider release or slot reset.
    latch_lifecycle_failure(owner, stage, phase, cause, callback_source_);
    for (auto& slot : slots_)
      if (slot->owner == owner)
        slot->callback_active = false;
    return make_unexpected(Error{failure});
  }
  commit_callback_candidates(owner, success, failure);
  const bool forward = phase == LifecycleTransitionPhase::kStartupForward ||
                       phase == LifecycleTransitionPhase::kRestartForward ||
                       phase == LifecycleTransitionPhase::kRestoreOld;
  if (forward && (user_entered || (success && stage == LifecycleStage::kStart))) {
    for (auto& entry : safety_)
      if (entry->owner == owner)
        entry->exposed = true;
  }
  auto released = release_callback_resources(
      owner, stage, phase, success, user_entered, forward, failure, cause);
  if (!released)
    return released;
  finish_callback_attachments(owner, stage, phase, success);
  return failure == ErrorCode::kSuccess ? expected<void, Error>{} : make_unexpected(Error{failure});
}

expected<void, Error> RuntimeReadinessRegistry::prepare_condition(Slot& slot) {
  if (slot.resource == nullptr || !slot.resource->owner)
    return make_unexpected(
        readiness_setup_error(ErrorCode::kNotFound,
                              "CONDITION_RESOURCE_REQUIRED",
                              slot.owner_path,
                              slot.name,
                              slot.resource_name,
                              slot.resource_type,
                              "missing owner",
                              "bind_resource or select a native resource factory"));
  void* receiver = slot.condition->evaluator->receiver(*slot.resource->owner);
  if (receiver == nullptr)
    return make_unexpected(
        readiness_setup_error(ErrorCode::kIncompatible,
                              "CONDITION_RECEIVER_MISMATCH",
                              slot.owner_path,
                              slot.name,
                              slot.resource_name,
                              slot.resource_type,
                              "incompatible receiver",
                              "use the Condition's declared native receiver type"));
  slot.install(std::make_shared<NativeConditionAttachment>(slot.condition, receiver));
  return {};
}

bool RuntimeReadinessRegistry::requires_callback(VertexId owner,
                                                 LifecycleStage stage) const noexcept {
  const bool default_stage = std::ranges::any_of(resources_, [&](const auto& resource) {
    return resource->vertex == owner && resource->descriptor->factory &&
           resource->descriptor->factory->stage() == stage;
  });
  if (default_stage)
    return true;
  if (stage == LifecycleStage::kArm) {
    return std::ranges::any_of(slots_, [&](const auto& slot) {
      return slot->active && slot->owner == owner && slot->resource &&
             slot->resource->descriptor->factory && slot->resource->descriptor->source_recipe;
    });
  }
  if (stage == LifecycleStage::kStart)
    return std::ranges::any_of(
        slots_, [&](const auto& slot) { return slot->active && slot->owner == owner; });
  return (stage == LifecycleStage::kStop || stage == LifecycleStage::kRelease) &&
         std::ranges::any_of(safety_, [&](const auto& entry) { return entry->owner == owner; });
}

bool RuntimeReadinessRegistry::pending_default(
    const Resource& resource, VertexId owner,
    LifecycleTransitionPhase created_phase) const noexcept {
  return resource.vertex == owner && !resource.external && resource.lease.has_value() &&
         resource.descriptor->factory && !resource.release_attempted &&
         (created_phase == LifecycleTransitionPhase::kNone ||
          (resource.created_transaction == restart_transaction_ &&
           resource.created_phase == created_phase));
}

bool RuntimeReadinessRegistry::has_pending_default(
    VertexId owner, LifecycleTransitionPhase created_phase) const noexcept {
  return std::ranges::any_of(resources_, [&](const auto& resource) {
    return pending_default(*resource, owner, created_phase);
  });
}

expected<void, Error> RuntimeReadinessRegistry::cleanup_defaults(
    VertexId owner, LifecycleStage stage, LifecycleTransitionPhase phase,
    const DiagnosticCapture& cause, LifecycleTransitionPhase created_phase) noexcept {
  auto retired = retire_conditions(std::span<const VertexId>{&owner, 1U});
  if (!retired) {
    return retired;
  }
  for (auto& resource : resources_) {
    if (pending_default(*resource, owner, created_phase)) {
      auto released = release_default(*resource, stage, phase, resource->user_entered, cause);
      if (!released)
        return released;
    }
  }
  return {};
}

expected<void, Error> RuntimeReadinessRegistry::release_default(
    Resource& resource, LifecycleStage stage, LifecycleTransitionPhase phase, bool require_barrier,
    const DiagnosticCapture& prior) noexcept {
  if (!resource.lease || resource.external || !resource.owner || resource.release_attempted)
    return {};
  if (unsafe(resource.vertex))
    return make_unexpected(Error{ErrorCode::kNotReady, "RESOURCE_TEARDOWN_UNCERTAIN"});
  const auto failed = [&](const Error& error) {
    DiagnosticCapture cause = prior;
    cause.append(error.code, error.message);
    latch_lifecycle_failure(resource.vertex, stage, phase, cause);
  };
  if (require_barrier) {
    const RuntimeLifecycleProgressScope barrier{
        progress_.get(),
        {.kind = RuntimeLifecycleProgressKind::kRetirementFence,
         .fence = RuntimeLifecycleFence::kResource,
         .owner = resource.vertex,
         .operator_id = resource.operator_id,
         .lane = resource.lane,
         .resource_index = resource.index,
         .stage = stage,
         .phase = phase}};
    auto quiesced =
        cleanup_barrier_.invoke != nullptr
            ? cleanup_barrier_.invoke(cleanup_barrier_.state, resource.vertex, stage, phase)
            : expected<void, Error>{
                  make_unexpected(Error{ErrorCode::kNotReady, "RESOURCE_RETIREMENT_UNPROVEN"})};
    if (!quiesced) {
      failed(quiesced.error());
      return quiesced;
    }
  }
  // Observation has stopped (or never started), and the barrier proved any user-submitted work.
  // Preserve lease exclusivity through provider teardown, even when wrappers retain the owner.
  resource.release_attempted = true;
  auto released = [&] {
    const RuntimeLifecycleProgressScope provider{
        progress_.get(),
        {.kind = RuntimeLifecycleProgressKind::kFactoryRelease,
         .owner = resource.vertex,
         .operator_id = resource.operator_id,
         .lane = resource.lane,
         .resource_index = resource.index,
         .stage = stage,
         .phase = phase}};
    return resource.descriptor->factory->release(*resource.owner);
  }();
  if (!released) {
    failed(released.error());
    return released;
  }
  for (auto& slot : slots_) {
    if (slot->resource == &resource) {
      slot->candidate.reset();
      slot->install({});
    }
  }
  resource.lease.reset();
  resource.owner.reset();
  resource.created_transaction = 0U;
  resource.created_phase = LifecycleTransitionPhase::kNone;
  return {};
}

void RuntimeReadinessRegistry::finalize_terminal_cleanup(const DiagnosticCapture& prior) noexcept {
  for (auto& entry : safety_) {
    // Preserve the originating native failure when another partition member's inverses were
    // suppressed. Their incomplete cleanup is a consequence of the same retained owner closure.
    if (unsafe(entry->owner)) {
      continue;
    }
    const bool pending_default = std::ranges::any_of(resources_, [&](const auto& resource) {
      return resource->vertex == entry->owner && !resource->external && resource->lease &&
             resource->descriptor->factory;
    });
    if (!pending_default && (!entry->exposed || lifecycle_shutdown_complete_))
      continue;
    DiagnosticCapture cause = prior;
    cause.append(ErrorCode::kLifecycleStageFailed, "RESOURCE_CLEANUP_INCOMPLETE");
    // First claim wins: no successful later cancellation or terminal audit clears uncertainty.
    entry->latch({}, LifecycleStage::kRelease, LifecycleTransitionPhase::kShutdownTeardown, cause);
  }
}

bool RuntimeReadinessRegistry::unsafe(VertexId owner) const noexcept {
  ExecutionPartitionId partition{};
  if (owner) {
    const auto target =
        std::ranges::find_if(safety_, [&](const auto& entry) { return entry->owner == owner; });
    if (target != safety_.end()) {
      partition = (*target)->gpu_resident_partition;
    }
  }
  return std::ranges::any_of(safety_, [&](const auto& entry) {
    // A GPU-resident partition shares native payload ownership across its captured body. Once
    // one inverse fails, suppress destructive inverses for every member before session quarantine.
    return (!owner || entry->owner == owner ||
            (partition && entry->gpu_resident_partition == partition)) &&
           entry->state.load(std::memory_order_acquire) != Safety::State::kSafe;
  });
}

void RuntimeReadinessRegistry::latch_lifecycle_failure(VertexId owner, LifecycleStage stage,
                                                       LifecycleTransitionPhase phase,
                                                       const DiagnosticCapture& cause,
                                                       SourceId source) noexcept {
  for (auto& entry : safety_) {
    if (entry->owner == owner) {
      entry->latch(source, stage, phase, cause);
      return;
    }
  }
}

void RuntimeReadinessRegistry::latch_retirement_failure(SourceId source,
                                                        const Error& error) noexcept {
  const auto slot =
      std::ranges::find_if(slots_, [&](const auto& entry) { return entry->source == source; });
  if (slot == slots_.end())
    return;
  DiagnosticCapture cause;
  cause.append(error.code, error.message);
  for (auto& entry : safety_) {
    if (entry->owner == (*slot)->owner) {
      entry->latch(source, LifecycleStage::kStop, LifecycleTransitionPhase::kNone, cause);
      return;
    }
  }
}

std::optional<RuntimeReadinessSafetyFailure> RuntimeReadinessRegistry::safety_failure()
    const noexcept {
  for (const auto& entry : safety_) {
    if (entry->state.load(std::memory_order_acquire) == Safety::State::kPublished)
      return entry->failure;
  }
  return {};
}

expected<void, Error> RuntimeReadinessRegistry::install_callbacks(
    RuntimeNotificationSourceRegistry& notifications, std::span<const VertexId> owners,
    LifecycleTransitionPhase phase) noexcept {
  for (auto& slot : slots_) {
    if (!slot->active || slot->family != ReadinessBindingFamily::kCallback ||
        (!owners.empty() && std::ranges::find(owners, slot->owner) == owners.end()))
      continue;
    if (!slot->current) {
      const Error error{ErrorCode::kNotFound};
      notifications.record_callback_install_failure(
          slot->source,
          error,
          phase,
          RuntimeNotificationSourceRegistry::InstallFailureOrigin::kAdmission);
      return make_unexpected(error);
    }
    auto ingress = notifications.acquire_callback(slot->source, phase);
    if (!ingress) {
      notifications.record_callback_install_failure(
          slot->source,
          ingress.error(),
          phase,
          RuntimeNotificationSourceRegistry::InstallFailureOrigin::kAdmission);
      return make_unexpected(std::move(ingress.error()));
    }
    // The registry retains this record even if the installer releases its emitter. Preserve
    // installer errors through the same per-source bounded first-cause path as foreign failures.
    auto* const failure_state = ingress->state;
    const auto report_failure = ingress->fail;
    auto installed = slot->current->install_callback(std::move(*ingress));
    if (!installed) {
      static_cast<void>(report_failure(failure_state, installed.error()));
      notifications.record_callback_install_failure(
          slot->source,
          installed.error(),
          phase,
          RuntimeNotificationSourceRegistry::InstallFailureOrigin::kTerminalOffer);
    }
    notifications.finish_callback_install(slot->source);
    if (!installed)
      return installed;
  }
  return {};
}

void RuntimeReadinessRegistry::publish_restart(std::span<const VertexId> owners) noexcept {
  for (auto& slot : slots_) {
    if (slot->identity && std::ranges::find(owners, slot->owner) != owners.end())
      slot->identity->progress = 0U;
  }
}

expected<void, Error> RuntimeReadinessRegistry::retire_conditions(
    std::span<const VertexId> owners,
    std::optional<std::chrono::steady_clock::time_point> deadline) noexcept {
  for (auto& slot : slots_) {
    if (slot->kind != ReadinessSourceKind::kCondition || !slot->current ||
        (!owners.empty() && std::ranges::find(owners, slot->owner) == owners.end())) {
      continue;
    }
    if (unsafe(slot->owner)) {
      return make_unexpected(Error{ErrorCode::kNotReady, "RESOURCE_TEARDOWN_UNCERTAIN"});
    }
    auto retired = deadline ? slot->current->retire_condition_until(*deadline)
                            : slot->current->retire_condition();
    if (!retired) {
      latch_retirement_failure(slot->source, retired.error());
      return retired;
    }
  }
  return {};
}

void RuntimeReadinessRegistry::fence_callbacks(std::span<const VertexId> owners) noexcept {
  for (auto& slot : slots_) {
    if (slot->family == ReadinessBindingFamily::kCallback && slot->current &&
        (owners.empty() || std::ranges::find(owners, slot->owner) != owners.end()))
      slot->current->fence_callback();
  }
}
}  // namespace holoscan::detail
