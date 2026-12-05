/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "runtime_tensor_fact_state.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include <holoscan/core/tensor_contract.hpp>

#include "../compiler/execution_plan_state.hpp"
#include "../compiler/tensor_provider_compatibility.hpp"
#include "../core/operator_spec_compiler_access.hpp"
#include "../core/tensor_contract_comparison.hpp"
#include "../core/tensor_contract_resolution_internal.hpp"
#include "core/tensor_fact_names.hpp"
#include "graph_exec.hpp"
#include "runtime_lifecycle_stage_name.hpp"

namespace holoscan::detail {
namespace {

constexpr std::string_view kBindNotAuthorized = "PORT_TENSOR_BIND_NOT_AUTHORIZED";
constexpr std::string_view kBindingInvalid = "PORT_TENSOR_BINDING_INVALID";
constexpr std::string_view kBindingConflict = "PORT_TENSOR_BINDING_CONFLICT";
constexpr std::string_view kBindingMismatch = "PORT_CONTRACT_BINDING_MISMATCH";
constexpr std::string_view kUnresolved = "PORT_CONTRACT_UNRESOLVED";

[[nodiscard]] Error fact_error(ErrorCode code, std::string_view token) {
  return Error{code, std::string{token}};
}

[[nodiscard]] bool forward_phase(LifecycleTransitionPhase phase) noexcept {
  return phase == LifecycleTransitionPhase::kStartupForward ||
         phase == LifecycleTransitionPhase::kRestartForward;
}

[[nodiscard]] bool declares(std::uint32_t facts, TensorFact fact) noexcept {
  return (facts & static_cast<std::uint32_t>(fact)) != 0U;
}

[[nodiscard]] std::string mismatch_text(const TensorCoverage& coverage) {
  std::string text;
  for (const auto& mismatch : coverage.mismatches()) {
    text += text.empty() ? "" : "; ";
    text += fmt::format(
        "{} provided {}, required {}", mismatch.field, mismatch.provided, mismatch.required);
  }
  return text;
}

// The values one form states for `facts`, such as "dtype int32, rank 3".
[[nodiscard]] std::string form_fact_values(const TensorAlternativeRecord& form,
                                           std::uint32_t facts) {
  std::string values;
  const auto append = [&](const std::string& value) {
    values += values.empty() ? "" : ", ";
    values += value;
  };
  if (declares(facts, TensorFact::kDtype)) {
    if (const auto listed = form.dtypes(); !listed.empty()) {
      append("dtype " + tensor_dtype_set_name(listed));
    } else if (form.representation.dtype) {
      append("dtype " + tensor_dtype_name(*form.representation.dtype));
    }
  }
  if (declares(facts, TensorFact::kAxisLayout) && form.representation.axis_layout) {
    append(fmt::format("{} {}",
                       tensor_fact_name(TensorFact::kAxisLayout),
                       tensor_axis_layout_name(*form.representation.axis_layout)));
  }
  const bool rank = declares(facts, TensorFact::kRank);
  if (rank && form.representation.rank) {
    append(fmt::format("rank {}", *form.representation.rank));
  } else if (rank && form.rank_mask != 0U) {
    append("rank " + tensor_rank_set_name(form.rank_mask));
  } else if ((rank || declares(facts, TensorFact::kBounds)) && form.max_rank) {
    append(fmt::format("rank <= {}", *form.max_rank));
  }
  if (declares(facts, TensorFact::kBounds)) {
    if (form.max_byte_span) {
      append(fmt::format("max_byte_span {}", *form.max_byte_span));
    }
    if (!form.axes.empty()) {
      append(fmt::format("{} bounded axes", form.axes.size()));
    }
  }
  return values.empty() ? std::string{"any Tensor"} : values;
}

// The values a contract states for `facts`, form by form, each listed once.
[[nodiscard]] std::string fact_values(const TensorContractRecord& contract, std::uint32_t facts) {
  if (contract.alternatives.empty()) {
    return form_fact_values(TensorAlternativeRecord{.representation = contract.representation,
                                                    .max_rank = contract.max_rank,
                                                    .max_byte_span = contract.max_byte_span,
                                                    .axes = contract.axes},
                            facts);
  }
  std::vector<std::string> listed;
  for (const auto& form : contract.alternatives) {
    auto values = form_fact_values(form, facts);
    if (std::ranges::find(listed, values) == listed.end()) {
      listed.push_back(std::move(values));
    }
  }
  std::string values;
  for (const auto& form : listed) {
    values += values.empty() ? "" : " | ";
    values += form;
  }
  return values;
}

// Whether the output's contract admits the facts it passes through for every form its bound origin
// may still emit. Narrowing alone keeps only the forms that agree, but a binding that leaves
// several forms does not stop the origin from emitting the others.
[[nodiscard]] expected<bool, Error> passes_every_form(
    const TensorContractRecord& envelope, TensorContractRecord origin,
    const PortContractDerivationPlanRecord& record) {
  const auto map = [&](std::optional<TensorAxisLayout>& layout) {
    const auto mapped =
        layout ? std::ranges::find(record.axis_layouts, *layout, &TensorAxisLayoutMapping::from)
               : record.axis_layouts.end();
    if (mapped != record.axis_layouts.end()) {
      layout = mapped->to;
    }
  };
  map(origin.representation.axis_layout);
  for (auto& form : origin.alternatives) {
    map(form.representation.axis_layout);
  }
  const auto facts = static_cast<TensorFact>(record.facts);
  auto provided = preserved_tensor_facts_only(std::move(origin), facts);
  auto required = preserved_tensor_facts_only(envelope, facts);
  if (!provided || !required)
    return make_unexpected(!provided ? provided.error() : required.error());
  const auto outcome =
      evaluate_tensor_coverage(tensor_contract_facts(*provided), tensor_contract_facts(*required))
          .outcome;
  if (outcome == TensorCoverageOutcome::kCheckerLimit)
    return make_unexpected(Error{ErrorCode::kResourceExhausted, "PORT_CONTRACT_CHECKER_LIMIT"});
  return outcome == TensorCoverageOutcome::kSatisfied ||
         outcome == TensorCoverageOutcome::kUnresolved;
}

}  // namespace

RuntimeTensorFactState::~RuntimeTensorFactState() = default;

expected<std::unique_ptr<RuntimeTensorFactState>, Error> RuntimeTensorFactState::create(
    const ExecutionPlanState& plan, std::span<RuntimeOperatorInstance> operators) {
  auto result = std::unique_ptr<RuntimeTensorFactState>{new RuntimeTensorFactState(plan)};
  result->port_labels_.resize(plan.ports.size());
  for (const RuntimeOperatorInstance& instance : operators) {
    const std::size_t parameter_index = static_cast<std::size_t>(instance.operator_id) - 1U;
    if (instance.replay_spec == nullptr || parameter_index >= plan.operator_parameters.size()) {
      return make_unexpected(
          fact_error(ErrorCode::kInvalidArgument, "RUNTIME_OPERATOR_REPLAY_MISMATCH"));
    }
    for (std::size_t index = 0U;
         index < OperatorSpecCompilerAccess::port_count(*instance.replay_spec);
         ++index) {
      const auto replay = OperatorSpecCompilerAccess::port(*instance.replay_spec, index);
      const auto planned = std::ranges::find_if(plan.ports, [&](const PortPlanRecord& candidate) {
        return candidate.owner == instance.vertex &&
               candidate.owner_kind == PortOwnerKind::kOperator &&
               candidate.direction == replay.direction && candidate.local_name == replay.name;
      });
      const std::size_t port_index = planned == plan.ports.end()
                                         ? plan.ports.size()
                                         : static_cast<std::size_t>(planned->id.value()) - 1U;
      if (port_index >= plan.ports.size()) {
        return make_unexpected(
            fact_error(ErrorCode::kInvalidArgument, "RUNTIME_OPERATOR_REPLAY_MISMATCH"));
      }
      result->port_labels_[port_index] =
          plan.operator_parameters[parameter_index].operator_path + "." + std::string{replay.name};
      if (replay.lifecycle_tensor.facts == 0U) {
        continue;
      }
      if (!planned->tensor_contract || !replay.lifecycle_tensor.stage ||
          replay.declaration == nullptr) {
        return make_unexpected(
            fact_error(ErrorCode::kInvalidArgument, "RUNTIME_OPERATOR_REPLAY_MISMATCH"));
      }
      result->entries_.push_back(Entry{
          .declaration = replay.declaration,
          .owner = instance.operator_id,
          .port = planned->id,
          .direction = replay.direction,
          .stage = *replay.lifecycle_tensor.stage,
          .facts = replay.lifecycle_tensor.facts,
          .envelope = *planned->tensor_contract,
      });
    }
  }
  // Live callbacks need sticky candidate failure state even without declared Tensor facts.
  // Compilation records process-local derivations only. A malformed or incomplete local
  // derivation must still close a barrier and fail if its origin never supplies evidence.
  for (const auto& record : plan.port_contract_derivations) {
    const std::size_t index = static_cast<std::size_t>(record.output.value()) - 1U;
    if (!record.output || index >= plan.ports.size()) {
      return make_unexpected(
          fact_error(ErrorCode::kInvalidArgument, "RUNTIME_OPERATOR_REPLAY_MISMATCH"));
    }
    const bool local = std::ranges::any_of(operators, [&](const RuntimeOperatorInstance& instance) {
      return instance.vertex == plan.ports[index].owner;
    });
    if (!local) {
      continue;
    }
    if (!plan.ports[index].tensor_contract) {
      return make_unexpected(
          fact_error(ErrorCode::kInvalidArgument, "RUNTIME_OPERATOR_REPLAY_MISMATCH"));
    }
    result->derived_.push_back(Derived{
        .record = &record,
        .envelope = *plan.ports[index].tensor_contract,
    });
  }
  return result;
}

bool RuntimeTensorFactState::requires_barrier(LifecycleStage stage) const noexcept {
  return std::ranges::any_of(entries_, [&](const Entry& entry) { return entry.stage == stage; }) ||
         std::ranges::any_of(
             derived_, [&](const Derived& derived) { return derived.record->stage == stage; });
}

void RuntimeTensorFactState::begin_candidate(std::span<const OperatorInstanceId> members) noexcept {
  const std::scoped_lock lock{mutex_};
  failure_ = Error{ErrorCode::kSuccess};
  restarting_ = !members.empty();
  if (!restarting_) {
    for (Derived& derived : derived_) {
      derived.candidate.reset();
    }
  }
  for (Entry& entry : entries_) {
    entry.rebinding = members.empty() || std::ranges::binary_search(members, entry.owner);
    if (entry.rebinding) {
      entry.candidate.reset();
    }
  }
}

std::string_view RuntimeTensorFactState::label(PortId port) const noexcept {
  const std::size_t index = static_cast<std::size_t>(port.value()) - 1U;
  return port && index < port_labels_.size() ? std::string_view{port_labels_[index]}
                                             : std::string_view{};
}

RuntimeTensorFactState::Entry* RuntimeTensorFactState::find_entry(PortId port) noexcept {
  const auto found = std::ranges::find(entries_, port, &Entry::port);
  return found == entries_.end() ? nullptr : &*found;
}

const RuntimeTensorFactState::Derived* RuntimeTensorFactState::find_derived(
    PortId port) const noexcept {
  const auto found = std::ranges::find_if(
      derived_, [port](const Derived& derived) { return derived.record->output == port; });
  return found == derived_.end() ? nullptr : &*found;
}

const TensorContractRecord* RuntimeTensorFactState::bound_contract(PortId port) const noexcept {
  if (const Derived* derived = find_derived(port); derived != nullptr && derived->candidate) {
    return &*derived->candidate;
  }
  const auto found = std::ranges::find(entries_, port, &Entry::port);
  return found != entries_.end() && found->candidate ? &*found->candidate : nullptr;
}

const TensorContractRecord* RuntimeTensorFactState::effective_contract(PortId port) const noexcept {
  if (const TensorContractRecord* bound = bound_contract(port); bound != nullptr) {
    return bound;
  }
  const std::size_t index = static_cast<std::size_t>(port.value()) - 1U;
  if (!port || index >= plan_->ports.size() || !plan_->ports[index].tensor_contract) {
    return nullptr;
  }
  return &*plan_->ports[index].tensor_contract;
}

TensorCoverage RuntimeTensorFactState::connection_coverage(
    const PortContractObligationPlanRecord& obligation,
    const TensorContractRecord& consumer) const {
  const auto edge = std::ranges::find_if(plan_->payload_edges, [&](const auto& candidate) {
    return candidate.source == obligation.source && candidate.target == obligation.target &&
           candidate.tensor_projection.has_value();
  });
  if (edge != plan_->payload_edges.end()) {
    const auto& projection = *edge->tensor_projection;
    const auto field =
        std::ranges::find_if(plan_->resolved_tensor_field_contracts, [&](const auto& candidate) {
          return candidate.port == obligation.source &&
                 candidate.field.field_id == projection.field_id &&
                 candidate.field.tensor_index == projection.tensor_index;
        });
    const auto* declared =
        field != plan_->resolved_tensor_field_contracts.end() && field->field.tensor_contract
            ? &*field->field.tensor_contract
            : effective_contract(obligation.source);
    const auto pool =
        std::ranges::find_if(plan_->tensor_field_allocations, [&](const auto& candidate) {
          return candidate.output == obligation.source &&
                 candidate.field_id == projection.field_id &&
                 candidate.tensor_index == projection.tensor_index &&
                 candidate.disposition == PlanDisposition::kAccepted;
        });
    if (pool != plan_->tensor_field_allocations.end()) {
      return tensor_provider_coverage(pool->memory_kind,
                                      pool->bounds,
                                      pool->axes,
                                      pool->layout,
                                      std::nullopt,
                                      consumer,
                                      declared);
    }
    const auto singular =
        std::ranges::find_if(plan_->tensor_allocations, [&](const auto& candidate) {
          return candidate.output == obligation.source &&
                 candidate.disposition == PlanDisposition::kAccepted;
        });
    if (singular != plan_->tensor_allocations.end()) {
      return tensor_provider_coverage(singular->memory_kind,
                                      singular->bounds,
                                      singular->axes,
                                      singular->layout,
                                      std::nullopt,
                                      consumer,
                                      declared);
    }
    return evaluate_tensor_coverage(
        declared != nullptr ? std::optional{tensor_contract_facts(*declared)} : std::nullopt,
        std::optional{tensor_contract_facts(consumer)});
  }
  // An imported Tensor has no port contract; its topic catalog states the provider's facts, as
  // when compilation recorded this obligation.
  for (const auto& topic : plan_->graph.external_topics()) {
    if (topic.imported && topic.tensor && topic.graph_port.value == obligation.source.value()) {
      return tensor_boundary_provider_coverage(*topic.tensor, std::nullopt, consumer);
    }
  }
  const auto* producer = effective_contract(obligation.source);
  return evaluate_tensor_coverage(
      producer != nullptr ? std::optional{tensor_contract_facts(*producer)} : std::nullopt,
      std::optional{tensor_contract_facts(consumer)});
}

// A binding supplies each declared fact and nothing else; the declared envelope keeps every other
// fact and must cover the result.
expected<TensorContractRecord, Error> RuntimeTensorFactState::refine(
    const Entry& entry, const TensorRepresentation& supplied,
    const std::optional<TensorBounds>& bounds, std::string& detail) const {
  TensorRepresentation representation = supplied;
  const auto invalid = [&](std::string_view reason) {
    detail = fmt::format("{}: {}", label(entry.port), reason);
    return make_unexpected(fact_error(ErrorCode::kInvalidArgument, kBindingInvalid));
  };
  const auto& envelope = entry.envelope.representation;
  const bool dtype = declares(entry.facts, TensorFact::kDtype);
  const bool rank = declares(entry.facts, TensorFact::kRank);
  const bool layout = declares(entry.facts, TensorFact::kAxisLayout);
  const bool bounded = declares(entry.facts, TensorFact::kBounds);
  if (rank && !layout && representation.axis_layout) {
    const auto implied_rank = tensor_axis_layout_rank(*representation.axis_layout);
    if (implied_rank == 0U) {
      return invalid("the supplied axis layout is invalid");
    }
    if (representation.rank && *representation.rank != implied_rank) {
      return invalid("the supplied rank contradicts the supplied axis layout");
    }
    representation.rank = implied_rank;
    // A layout supplied as rank evidence does not bind a new layout fact.
    representation.axis_layout.reset();
  }
  const auto flag = [](TensorFact fact) { return static_cast<std::uint32_t>(fact); };
  std::uint32_t missing = 0U;
  missing |= dtype && !representation.dtype ? flag(TensorFact::kDtype) : 0U;
  missing |=
      rank && !representation.rank && !representation.axis_layout ? flag(TensorFact::kRank) : 0U;
  missing |= layout && !representation.axis_layout ? flag(TensorFact::kAxisLayout) : 0U;
  missing |= bounded && !bounds ? flag(TensorFact::kBounds) : 0U;
  if (missing != 0U) {
    return invalid(fmt::format("the binding omits declared Tensor facts {{{}}}",
                               tensor_fact_names_text(missing)));
  }
  const bool dtype_kept =
      !representation.dtype ||
      (envelope.dtype && dl_data_type_exactly_equal(*representation.dtype, *envelope.dtype));
  std::uint32_t undeclared = 0U;
  undeclared |= representation.memory_kind && representation.memory_kind != envelope.memory_kind
                    ? flag(TensorFact::kMemoryKind)
                    : 0U;
  undeclared |= representation.strides && representation.strides != envelope.strides
                    ? flag(TensorFact::kStrides)
                    : 0U;
  undeclared |= !dtype && !dtype_kept ? flag(TensorFact::kDtype) : 0U;
  undeclared |= !rank && !layout && representation.rank && representation.rank != envelope.rank
                    ? flag(TensorFact::kRank)
                    : 0U;
  undeclared |=
      !layout && representation.axis_layout && representation.axis_layout != envelope.axis_layout
          ? flag(TensorFact::kAxisLayout)
          : 0U;
  undeclared |= !bounded && bounds ? flag(TensorFact::kBounds) : 0U;
  if (undeclared != 0U) {
    return invalid(fmt::format("the binding changes Tensor facts {{{}}} not declared for binding",
                               tensor_fact_names_text(undeclared)));
  }
  TensorRepresentation merged = envelope;
  if (dtype) {
    merged.dtype = representation.dtype;
  }
  if (rank || layout) {
    merged.rank = representation.rank;
  }
  if (layout) {
    merged.axis_layout = representation.axis_layout;
  }
  auto normalized = normalize_tensor_input_spec(TensorInputSpec{
      .representation = merged,
      .bounds = bounded ? bounds : std::nullopt,
  });
  if (!normalized) {
    return invalid(fmt::format("the bound facts are not a valid Tensor contract ({})",
                               normalized.error().message));
  }
  TensorContractRecord refined = entry.envelope;
  // A family keeps every form the binding agrees with, and each keeps its unbound restrictions:
  // binding the element type does not choose among the ranks or layouts the port accepts.
  auto forms = entry.envelope.alternatives;
  narrow_tensor_alternatives(
      forms,
      TensorRepresentation{
          .dtype = dtype ? normalized->representation.dtype : std::nullopt,
          .rank = rank || layout ? normalized->representation.rank : std::nullopt,
          .axis_layout = layout ? normalized->representation.axis_layout : std::nullopt});
  if (bounded) {
    bound_tensor_alternatives(
        forms, normalized->max_rank, normalized->max_byte_span, normalized->axes);
  }
  if (!entry.envelope.alternatives.empty() && forms.empty()) {
    return invalid("the bound facts eliminate every form in the setup envelope");
  }
  if (!forms.empty()) {
    set_tensor_contract_forms(refined, std::move(forms), TensorFormGrouping::kFlattenSingleton);
  } else {
    // The setup envelope has a single summary form.
    refined.representation = normalized->representation;
    if (bounded) {
      refined.max_rank = normalized->max_rank;
      refined.max_byte_span = normalized->max_byte_span;
      refined.axes = std::move(normalized->axes);
    }
    refined.alternatives.clear();
  }
  const TensorContractRecord& envelope_contract = entry.envelope;
  const auto coverage = evaluate_tensor_coverage(tensor_contract_facts(refined),
                                                 tensor_contract_facts(envelope_contract));
  if (coverage.outcome != TensorCoverageOutcome::kSatisfied) {
    return invalid(fmt::format("the binding falls outside the envelope declared at setup ({})",
                               mismatch_text(coverage)));
  }
  return refined;
}

expected<void, Error> RuntimeTensorFactState::reject_binding(LifecycleTransitionPhase phase,
                                                             Error error) noexcept {
  const std::scoped_lock lock{mutex_};
  if (!forward_phase(phase)) {
    return make_unexpected(std::move(error));
  }
  if (failure_.code == ErrorCode::kSuccess) {
    failure_ = std::move(error);
  }
  return make_unexpected(failure_);
}

bool RuntimeTensorFactState::candidate_failed() const noexcept {
  const std::scoped_lock lock{mutex_};
  return failure_.code != ErrorCode::kSuccess;
}

expected<void, Error> RuntimeTensorFactState::bind(OperatorInstanceId owner, LifecycleStage stage,
                                                   LifecycleTransitionPhase phase,
                                                   const void* declaration, PortDirection direction,
                                                   const TensorRepresentation& representation,
                                                   const std::optional<TensorBounds>& bounds,
                                                   std::string& detail) noexcept {
  const std::scoped_lock lock{mutex_};
  const auto found = std::ranges::find(entries_, declaration, &Entry::declaration);
  if (!forward_phase(phase)) {
    // Restoring the old generation re-runs its callbacks, which may restate what it published.
    if (phase == LifecycleTransitionPhase::kRestoreOld && found != entries_.end() &&
        found->owner == owner && found->direction == direction && found->published) {
      try {
        std::string ignored;
        auto restated = refine(*found, representation, bounds, ignored);
        if (restated && tensor_contract_equal(*restated, *found->published)) {
          return {};
        }
      } catch (const std::bad_alloc&) {
        detail.clear();
      }
    }
    return make_unexpected(
        fact_error(ErrorCode::kLifecycleInvalidCallingContext, kBindNotAuthorized));
  }
  if (failure_.code != ErrorCode::kSuccess) {
    return make_unexpected(failure_);
  }
  const auto reject = [&](Error error) -> expected<void, Error> {
    failure_ = std::move(error);
    return make_unexpected(failure_);
  };
  if (found == entries_.end() || found->owner != owner || found->direction != direction ||
      found->stage != stage || !found->rebinding) {
    try {
      detail = found == entries_.end()
                   ? fmt::format("the port declares no Tensor facts bound during {}",
                                 lifecycle_stage_name(stage))
                   : fmt::format("{} declares Tensor facts bound by its own Operator during {}",
                                 label(found->port),
                                 lifecycle_stage_name(found->stage));
    } catch (const std::bad_alloc&) {
      detail.clear();
    }
    return reject(fact_error(ErrorCode::kPermissionDenied, kBindNotAuthorized));
  }
  Entry& entry = *found;
  try {
    auto refined = refine(entry, representation, bounds, detail);
    if (!refined) {
      return reject(std::move(refined.error()));
    }
    // Identical repeats are harmless; a restart may not change what startup published.
    const TensorContractRecord* earlier = nullptr;
    if (entry.candidate) {
      earlier = &*entry.candidate;
    } else if (restarting_ && entry.published) {
      earlier = &*entry.published;
    }
    if (earlier != nullptr && !tensor_contract_equal(*earlier, *refined)) {
      detail = entry.candidate
                   ? fmt::format("{} already bound different Tensor facts", label(entry.port))
                   : fmt::format(
                         "{} must rebind the Tensor facts it bound at startup when it "
                         "restarts",
                         label(entry.port));
      return reject(fact_error(ErrorCode::kIncompatible, kBindingConflict));
    }
    entry.candidate = std::move(refined).value();
  } catch (const std::bad_alloc&) {
    return reject(fact_error(ErrorCode::kResourceExhausted, kBindingInvalid));
  }
  return {};
}

// Each pass derives every output whose origin is bound, so a chain resolves in at most one pass per
// output. The output's own binding, if any, is the envelope the passed-through facts narrow.
expected<void, Error> RuntimeTensorFactState::derive(LifecycleStage stage, std::string& detail) {
  for (std::size_t pass = 0U; pass < derived_.size(); ++pass) {
    bool progressed = false;
    for (Derived& derived : derived_) {
      const auto& record = *derived.record;
      if (derived.candidate || record.stage != stage) {
        continue;
      }
      const TensorContractRecord* const origin = bound_contract(record.origin);
      if (origin == nullptr) {
        continue;
      }
      const Entry* const own = find_entry(record.output);
      const TensorContractRecord& envelope =
          own != nullptr && own->candidate ? *own->candidate : derived.envelope;
      auto narrowed =
          narrow_preserved_tensor_contract(envelope, *origin, record.facts, record.axis_layouts);
      if (!narrowed) {
        if (narrowed.error().code == ErrorCode::kResourceExhausted) {
          detail =
              fmt::format("{}: too many distinct Tensor form intersections", label(record.output));
          return make_unexpected(std::move(narrowed).error());
        }
        detail = fmt::format(
            "{}: no form it declares agrees with the Tensor facts {{{}}} passed through from {}: "
            "{} is bound to {}; {} admits {}",
            label(record.output),
            tensor_fact_names_text(record.facts),
            label(record.origin),
            label(record.origin),
            fact_values(*origin, record.facts),
            label(record.output),
            fact_values(envelope, record.facts));
        return make_unexpected(fact_error(ErrorCode::kIncompatible, kBindingMismatch));
      }
      const auto covered = passes_every_form(envelope, *origin, record);
      if (!covered) {
        detail = fmt::format("{}: preserved Tensor domains exceed the comparison budget",
                             label(record.output));
        return make_unexpected(covered.error());
      }
      if (!*covered) {
        detail = fmt::format(
            "{}: the Tensor facts {{{}}} passed through from {} still admit forms it does not: "
            "{} is bound to {}; {} admits {}",
            label(record.output),
            tensor_fact_names_text(record.facts),
            label(record.origin),
            label(record.origin),
            fact_values(*origin, record.facts),
            label(record.output),
            fact_values(envelope, record.facts));
        return make_unexpected(fact_error(ErrorCode::kIncompatible, kBindingMismatch));
      }
      derived.candidate = std::move(*narrowed);
      progressed = true;
    }
    if (!progressed) {
      break;
    }
  }
  for (const Derived& derived : derived_) {
    if (derived.record->stage == stage && !derived.candidate) {
      detail = fmt::format("{} could not derive preserved Tensor facts from {} during {}",
                           label(derived.record->output),
                           label(derived.record->origin),
                           lifecycle_stage_name(stage));
      return make_unexpected(fact_error(ErrorCode::kNotReady, kUnresolved));
    }
  }
  return {};
}

expected<void, Error> RuntimeTensorFactState::close_stage_barrier(LifecycleStage stage,
                                                                  LifecycleTransitionPhase phase,
                                                                  std::string& detail) noexcept {
  const std::scoped_lock lock{mutex_};
  if (!forward_phase(phase)) {
    return {};
  }
  if (failure_.code != ErrorCode::kSuccess) {
    return make_unexpected(failure_);
  }
  try {
    for (const Entry& entry : entries_) {
      if (entry.stage == stage && entry.rebinding && !entry.candidate) {
        detail =
            fmt::format("{} declared Tensor facts {{{}}} bound during {} but did not bind them",
                        label(entry.port),
                        tensor_fact_names_text(entry.facts),
                        lifecycle_stage_name(stage));
        failure_ = fact_error(ErrorCode::kNotReady, kUnresolved);
        return make_unexpected(failure_);
      }
    }
    if (restarting_) {
      return {};
    }
    if (auto derived = derive(stage, detail); !derived) {
      failure_ = std::move(derived).error();
      return make_unexpected(failure_);
    }
    for (const auto& obligation : plan_->port_contract_obligations) {
      if (obligation.stage != stage || (bound_contract(obligation.source) == nullptr &&
                                        bound_contract(obligation.target) == nullptr)) {
        continue;
      }
      const TensorContractRecord* const consumer = effective_contract(obligation.target);
      if (consumer == nullptr) {
        continue;
      }
      const auto coverage = connection_coverage(obligation, *consumer);
      if (coverage.outcome != TensorCoverageOutcome::kSatisfied) {
        detail = fmt::format("{} -> {}: {}",
                             label(obligation.source),
                             label(obligation.target),
                             mismatch_text(coverage));
        failure_ = fact_error(ErrorCode::kIncompatible, kBindingMismatch);
        return make_unexpected(failure_);
      }
    }
    published_.clear();
    for (Entry& entry : entries_) {
      if (entry.candidate && find_derived(entry.port) == nullptr) {
        entry.published = entry.candidate;
        published_.push_back(RuntimeBoundTensorContract{
            .port = entry.port, .direction = entry.direction, .contract = *entry.candidate});
      }
    }
    for (const Derived& derived : derived_) {
      if (derived.candidate) {
        if (Entry* const entry = find_entry(derived.record->output); entry != nullptr) {
          entry->published = entry->candidate;
        }
        published_.push_back(RuntimeBoundTensorContract{.port = derived.record->output,
                                                        .direction = PortDirection::kOutput,
                                                        .contract = *derived.candidate});
      }
    }
  } catch (const std::bad_alloc&) {
    failure_ = fact_error(ErrorCode::kResourceExhausted, kBindingMismatch);
    return make_unexpected(failure_);
  }
  return {};
}

}  // namespace holoscan::detail
