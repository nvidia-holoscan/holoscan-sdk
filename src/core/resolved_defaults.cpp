/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <holoscan/core/resolved_defaults.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <locale>
#include <map>
#include <new>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/canonical_text_encoding.hpp"
#include "core/schema_field_comparison.hpp"
#include "core/tensor_contract_comparison.hpp"
#include "core/tensor_contract_origins.hpp"
#include "core/tensor_fact_names.hpp"

namespace holoscan {
namespace {

std::string quote(std::string_view value) {
  std::string result;
  detail::append_json_string(result, value);
  return result;
}

// QueueDepthOrigin is declared in strongest-to-weakest authority order.
static_assert(QueueDepthOrigin::kGraphEdgeOverride < QueueDepthOrigin::kAddFlowOption &&
              QueueDepthOrigin::kAddFlowOption < QueueDepthOrigin::kGraphInputOverride &&
              QueueDepthOrigin::kGraphInputOverride < QueueDepthOrigin::kOperatorSetup &&
              QueueDepthOrigin::kOperatorSetup < QueueDepthOrigin::kRateAndContractDerived &&
              QueueDepthOrigin::kRateAndContractDerived < QueueDepthOrigin::kContractDerived &&
              QueueDepthOrigin::kContractDerived < QueueDepthOrigin::kFrameworkFallback);

std::string_view depth_origin(QueueDepthOrigin origin) {
  switch (origin) {
    case QueueDepthOrigin::kGraphEdgeOverride:
      return "graph_edge_override";
    case QueueDepthOrigin::kAddFlowOption:
      return "add_flow_option";
    case QueueDepthOrigin::kGraphInputOverride:
      return "graph_input_override";
    case QueueDepthOrigin::kOperatorSetup:
      return "operator_setup";
    case QueueDepthOrigin::kRateAndContractDerived:
      return "rate_and_contract_derived";
    case QueueDepthOrigin::kContractDerived:
      return "contract_derived";
    case QueueDepthOrigin::kFrameworkFallback:
      return "framework_fallback";
  }
  return "unknown";
}

std::string_view queue_policy_name(QueuePolicy policy) {
  switch (policy) {
    case QueuePolicy::kBlocking:
      return "blocking";
    case QueuePolicy::kDropOldest:
      return "drop_oldest";
  }
  return "unknown";
}

std::string_view trigger_name(TemporalRecordTriggerKind kind) {
  switch (kind) {
    case TemporalRecordTriggerKind::kAnyInput:
      return "OnAnyInput";
    case TemporalRecordTriggerKind::kEach:
      return "OnEach";
    case TemporalRecordTriggerKind::kClock:
      return "OnClock";
    case TemporalRecordTriggerKind::kReadable:
      return "OnReadable";
    case TemporalRecordTriggerKind::kNotified:
      return "OnNotified";
    case TemporalRecordTriggerKind::kDoorbell:
      return "OnDoorbell";
    case TemporalRecordTriggerKind::kSpin:
      return "OnSpin";
    case TemporalRecordTriggerKind::kAligned:
      return "OnAligned";
    case TemporalRecordTriggerKind::kWindow:
      return "OnWindow";
    case TemporalRecordTriggerKind::kPredicate:
      return "OnPredicate";
    case TemporalRecordTriggerKind::kCondition:
      return "OnCondition";
  }
  return "unknown";
}

std::string_view connection_status_name(ConnectionContractStatus status) {
  switch (status) {
    case ConnectionContractStatus::kProved:
      return "proved";
    case ConnectionContractStatus::kRelaxed:
      return "relaxed";
    case ConnectionContractStatus::kAwaitingLifecycle:
      return "awaiting_lifecycle";
  }
  return "unknown";
}

std::string_view lifecycle_stage_name(LifecycleStage stage) {
  switch (stage) {
    case LifecycleStage::kConfigure:
      return "configure";
    case LifecycleStage::kDiscover:
      return "discover";
    case LifecycleStage::kAllocate:
      return "allocate";
    case LifecycleStage::kWarmUp:
      return "warm_up";
    case LifecycleStage::kArm:
      return "arm";
    case LifecycleStage::kStart:
      return "start";
    case LifecycleStage::kStop:
      return "stop";
    case LifecycleStage::kRelease:
      return "release";
  }
  return "unknown";
}

// TensorFact flags in declaration order, as the diagnostics name them.
std::vector<std::string> tensor_fact_names(std::uint32_t facts) {
  std::vector<std::string> names;
  for (const auto& [fact, name] : detail::kTensorFactNames) {
    if ((facts & static_cast<std::uint32_t>(fact)) != 0U) {
      names.emplace_back(name);
    }
  }
  return names;
}

// Lists the facts each declared form adds to the shared summary, keyed by form so one form's
// dtype is never paired with another form's rank or layout.
void append_form_facts(std::vector<ResolvedOutputFact>& facts, const std::string& port,
                       std::optional<std::uint16_t> field_id,
                       const TensorContractRecord& contract) {
  const auto& shared = contract.representation;
  const auto& origins = contract.origins;
  for (std::size_t index = 0U; index < contract.alternatives.size(); ++index) {
    const auto& form = contract.alternatives[index];
    const auto& representation = form.representation;
    // Authority belongs to each fact across the family, including facts without a common
    // summary value. An absent authority falls back to the operator's authored declaration.
    const auto add = [&](const char* fact, std::string value, TensorContractValueOrigin origin) {
      facts.push_back({.port = port,
                       .field_id = field_id,
                       .form = static_cast<std::uint32_t>(index),
                       .fact = fact,
                       .value = std::move(value),
                       .origin = origin == TensorContractValueOrigin::kAbsent
                                     ? TensorContractValueOrigin::kAuthored
                                     : origin});
    };
    if (representation.memory_kind && representation.memory_kind != shared.memory_kind) {
      add("memory_kind",
          detail::tensor_memory_name(*representation.memory_kind),
          origins.memory_kind);
    }
    if (form.dtype_count >= 2U) {
      add("dtype", detail::tensor_dtype_choices(form.dtypes(), "|"), origins.dtype);
    } else if (representation.dtype &&
               !(shared.dtype &&
                 detail::dl_data_type_exactly_equal(*shared.dtype, *representation.dtype))) {
      add("dtype", detail::tensor_dtype_name(*representation.dtype), origins.dtype);
    }
    if (form.rank_mask != 0U) {
      add("rank", detail::tensor_rank_choices(form.rank_mask, "|"), origins.rank);
    } else if (representation.rank && representation.rank != shared.rank) {
      add("rank", std::to_string(*representation.rank), origins.rank);
    }
    if (representation.strides && representation.strides != shared.strides) {
      add("strides", detail::tensor_stride_name(*representation.strides), origins.strides);
    }
    if (representation.axis_layout &&
        (!shared.axis_layout || detail::tensor_axis_layout_name(*representation.axis_layout) !=
                                    detail::tensor_axis_layout_name(*shared.axis_layout))) {
      add("axis_layout",
          detail::tensor_axis_layout_name(*representation.axis_layout),
          origins.axis_layout);
    }
    // A rank capacity equal to the form's exact rank says nothing new.
    if (form.max_rank && form.max_rank != contract.max_rank &&
        form.max_rank != representation.rank) {
      add("max_rank", std::to_string(*form.max_rank), origins.max_rank);
    }
    if (form.max_byte_span && form.max_byte_span != contract.max_byte_span) {
      add("max_byte_span", std::to_string(*form.max_byte_span), origins.max_byte_span);
    }
  }
}

// Lists each promised fact of one output, or of one of its schema Tensor fields, with the
// authority that supplied it.
void append_output_facts(std::vector<ResolvedOutputFact>& facts, const std::string& port,
                         std::optional<std::uint16_t> field_id,
                         const TensorContractRecord& contract) {
  const auto& representation = contract.representation;
  const auto& origins = contract.origins;
  const auto add = [&](const char* fact, std::string value, TensorContractValueOrigin origin) {
    facts.push_back({.port = port,
                     .field_id = field_id,
                     .fact = fact,
                     .value = std::move(value),
                     .origin = origin});
  };
  if (representation.memory_kind) {
    add("memory_kind",
        detail::tensor_memory_name(*representation.memory_kind),
        origins.memory_kind);
  }
  if (representation.dtype) {
    add("dtype", detail::tensor_dtype_name(*representation.dtype), origins.dtype);
  }
  if (representation.rank) {
    add("rank", std::to_string(*representation.rank), origins.rank);
  }
  if (representation.strides) {
    add("strides", detail::tensor_stride_name(*representation.strides), origins.strides);
  }
  if (representation.axis_layout) {
    add("axis_layout",
        detail::tensor_axis_layout_name(*representation.axis_layout),
        origins.axis_layout);
  }
  if (contract.max_rank) {
    add("max_rank", std::to_string(*contract.max_rank), origins.max_rank);
  }
  if (contract.max_byte_span) {
    add("max_byte_span", std::to_string(*contract.max_byte_span), origins.max_byte_span);
  }
  append_form_facts(facts, port, field_id, contract);
}

}  // namespace

expected<ResolvedDefaultsReport, Error> inspect_resolved_defaults(const ExecutionPlan& plan) {
  if (plan.graph().graphs().empty()) {
    return make_unexpected(Error{ErrorCode::kInvalidArgument, "defaults require a compiled plan"});
  }
  try {
    ResolvedDefaultsReport report;
    report.digest = plan.digest();
    report.accepted = plan.ok();
    for (const auto& diagnostic : plan.diagnostics()) {
      report.diagnostics.push_back(diagnostic.token);
    }
    if (!report.accepted) {
      return report;
    }
    std::map<std::uint32_t, std::size_t> operator_rows;
    for (const auto& parameter : plan.operator_parameters()) {
      operator_rows.emplace(parameter.owner.id, report.operators.size());
      report.operators.push_back({.owner = parameter.owner, .path = parameter.operator_path});
    }
    for (const auto& trigger : plan.temporal_triggers()) {
      report.operators.at(operator_rows.at(trigger.owner.id)).trigger = trigger;
    }
    for (const auto& completion : plan.operator_completion_rules()) {
      report.operators.at(operator_rows.at(completion.owner.id)).completion = completion;
    }
    std::map<std::uint64_t, std::string> vertex_paths;
    for (const auto& host : plan.operator_hosts()) {
      vertex_paths.emplace(host.vertex.value,
                           report.operators.at(operator_rows.at(host.owner.id)).path);
    }
    std::map<std::uint64_t, const PortRecord*> graph_ports;
    std::map<std::uint64_t, std::string> port_names;
    for (const auto& port : plan.graph().ports()) {
      graph_ports.emplace(port.id.value, &port);
      const auto owner = vertex_paths.find(port.owner.value);
      port_names.emplace(
          port.id.value,
          (owner == vertex_paths.end() ? "interface" : owner->second) + "." + port.name);
    }
    std::map<std::uint64_t, std::string> clock_names;
    const auto clocks = plan.clock_catalog();
    report.clocks.assign(clocks.clocks.begin(), clocks.clocks.end());
    for (const auto& clock : report.clocks) {
      clock_names.emplace(clock.id.value, clock.key.name());
    }
    for (auto& op : report.operators) {
      if (op.trigger) {
        if (op.trigger->trigger_input) {
          op.input = port_names.at(op.trigger->trigger_input.value());
        }
        if (op.trigger->reference_clock.value != 0U) {
          op.reference_clock = clock_names.at(op.trigger->reference_clock.value);
        }
      }
    }
    std::map<std::uint64_t, const EdgeRecord*> graph_edges;
    for (const auto& edge : plan.graph().edges()) {
      graph_edges.emplace(edge.id.value, &edge);
    }
    std::map<std::uint64_t, QueueDepthOrigin> origins;
    for (const auto& recipe : plan.queue_sizing_recipes()) {
      origins.emplace(recipe.edge.value, recipe.origin);
    }
    for (const auto& edge : plan.payload_edges()) {
      const auto& authored = *graph_edges.at(edge.edge.value);
      const auto& input = *graph_ports.at(edge.target.value());
      ResolvedQueueDefaults queue{.edge = edge.edge,
                                  .source = port_names.at(edge.source.value()),
                                  .target = port_names.at(edge.target.value()),
                                  .depth = edge.queue_depth,
                                  .policy = edge.queue_policy,
                                  .origin = origins.at(edge.edge.value)};
      const std::array candidates{
          std::pair{QueueDepthOrigin::kGraphEdgeOverride, authored.graph_override.queue_depth},
          std::pair{QueueDepthOrigin::kAddFlowOption, authored.add_flow_options.queue_depth},
          std::pair{QueueDepthOrigin::kGraphInputOverride, input.graph_override.queue_depth},
          std::pair{QueueDepthOrigin::kOperatorSetup, input.setup.queue_depth}};
      for (const auto& [origin, value] : candidates) {
        if (value && origin > queue.origin) {
          queue.shadowed.push_back({origin, *value});
        }
      }
      report.queues.push_back(std::move(queue));
    }
    std::map<std::string, std::vector<PoolCapacityContributorRecord>> contributors;
    for (const auto& contribution : plan.pool_capacity_contributors()) {
      contributors[contribution.pool_id].push_back(contribution);
    }
    auto add_pool = [&](const auto& pool, std::string family, std::optional<std::uint64_t> span) {
      report.tensor_pools.push_back({.pool_id = pool.pool_id,
                                     .family = std::move(family),
                                     .max_slot_bytes = span,
                                     .entries = pool.slot_count,
                                     .logical_payload_bytes = pool.aggregate_byte_capacity,
                                     .physical_reserved_bytes = std::nullopt,
                                     .contributors = contributors[pool.pool_id]});
    };
    std::map<std::uint64_t, const PortPlanRecord*> plan_ports;
    for (const auto& port : plan.ports()) {
      plan_ports.emplace(port.id.value(), &port);
    }
    for (const auto& pool : plan.tensor_allocations()) {
      add_pool(pool, "output", pool.bounds.max_byte_span);
      // Consumers are checked against the logical bound; capacity can make the slot larger.
      if (const auto found = plan_ports.find(pool.output.value());
          found != plan_ports.end() && found->second->tensor_contract) {
        report.tensor_pools.back().logical_max_byte_span =
            found->second->tensor_contract->max_byte_span;
      }
    }
    for (const auto& pool : plan.tensor_field_allocations()) {
      add_pool(pool, "descriptor_field", pool.bounds.max_byte_span);
    }
    for (const auto& pool : plan.tensor_interface_pools()) {
      add_pool(pool, "interface", pool.logical.max_byte_span);
    }
    std::map<std::uint64_t, std::string> topic_names;
    for (const auto& topic : plan.graph().external_topics()) {
      topic_names.emplace(topic.id.value, topic.uri);
    }
    for (const auto& transfer : plan.tensor_transfer_plans()) {
      report.tensor_transfers.push_back(
          {.topic = topic_names.at(transfer.topic.value), .plan = transfer});
    }
    // A connection waiting for a lifecycle stage is recorded as an obligation; a relaxed one as an
    // advisory that names both endpoints. Any other constrained connection compiled as proved.
    std::map<std::pair<std::uint64_t, std::uint64_t>, const PortContractObligationPlanRecord*>
        awaiting;
    for (const auto& obligation : plan.port_contract_obligations()) {
      awaiting.emplace(std::pair{obligation.source.value(), obligation.target.value()},
                       &obligation);
    }
    std::map<std::pair<std::uint64_t, std::uint64_t>, std::vector<std::string>> relaxed;
    for (const auto& diagnostic : plan.diagnostics()) {
      if (diagnostic.token != "PORT_CONTRACT_RELAXED" || !diagnostic.detail) {
        continue;
      }
      // std::minmax returns references, so it must not see temporaries.
      const std::uint64_t endpoint = diagnostic.source.port.value();
      const std::uint64_t related = diagnostic.detail->related_source.port.value();
      auto& facts = relaxed[{std::min(endpoint, related), std::max(endpoint, related)}];
      for (const auto& mismatch : diagnostic.detail->mismatches) {
        if (std::ranges::find(facts, mismatch.field) == facts.end()) {
          facts.push_back(mismatch.field);
        }
      }
    }
    for (const auto& edge : plan.payload_edges()) {
      const auto source = edge.source.value();
      const auto target = edge.target.value();
      const auto consumer = plan_ports.find(target);
      if (consumer == plan_ports.end()) {
        continue;
      }
      // A schema input may constrain its Tensor fields one by one instead of the port.
      const auto& fields = graph_ports.at(target)->setup.tensor_fields;
      const bool field_requirement = std::ranges::any_of(fields, [](const auto& field) {
        return field.tensor_contract.has_value() || field.tensor_layout.has_value();
      });
      if (!consumer->second->tensor_contract && consumer->second->field_constraints.empty() &&
          !field_requirement && !awaiting.contains({source, target})) {
        continue;
      }
      ResolvedConnectionContract row{.source = port_names.at(source),
                                     .target = port_names.at(target),
                                     .status = ConnectionContractStatus::kProved};
      if (const auto found = awaiting.find({source, target}); found != awaiting.end()) {
        row.status = ConnectionContractStatus::kAwaitingLifecycle;
        row.stage = found->second->stage;
        row.facts = tensor_fact_names(found->second->facts);
      } else if (const auto loose = relaxed.find({std::min<std::uint64_t>(source, target),
                                                  std::max<std::uint64_t>(source, target)});
                 loose != relaxed.end()) {
        row.status = ConnectionContractStatus::kRelaxed;
        row.facts = loose->second;
      }
      report.connections.push_back(std::move(row));
    }
    for (const auto& port : plan.ports()) {
      if (port.direction != PortDirection::kOutput) {
        continue;
      }
      const auto& name = port_names.at(port.id.value());
      const auto* graph_port = graph_ports.at(port.id.value());
      for (const auto& field : port.field_constraints) {
        report.output_facts.push_back(ResolvedOutputFact{
            .port = name,
            .field_id = field.field_id,
            .fact = field.field_name,
            .value = detail::schema_field_values_name(field.values, field.value_names),
            .origin = field.origin});
      }
      if (port.tensor_contract) {
        // A single-Tensor schema states its one field's facts on the port; they keep its field ID.
        append_output_facts(report.output_facts,
                            name,
                            graph_port->descriptor_tensor_field_id,
                            *port.tensor_contract);
      }
      for (const auto& field : graph_port->setup.tensor_fields) {
        if (field.tensor_contract) {
          append_output_facts(report.output_facts, name, field.field_id, *field.tensor_contract);
        }
      }
    }
    // The same families for every plan; each reason says why no declaration would add it.
    report.not_reported = {
        {.family = "physical_allocator_reservations", .reason = "known_after_allocation"},
        {.family = "process_local_memory_converter_insertion",
         .reason = "sdk_does_not_insert_converters"},
        {.family = "clock_implementation_type", .reason = "not_recorded_in_plan"},
    };
    return report;
  } catch (const std::bad_alloc&) {
    return make_unexpected(
        Error{ErrorCode::kResourceExhausted, "defaults report allocation failed"});
  } catch (const std::out_of_range&) {
    return make_unexpected(Error{ErrorCode::kIncompatible, "defaults report record join failed"});
  }
}

std::string format_resolved_defaults(const ResolvedDefaultsReport& report) {
  std::ostringstream text;
  text.imbue(std::locale::classic());
  text << std::boolalpha;
  text << "Resolved defaults: " << (report.accepted ? "accepted" : "rejected") << '\n';
  for (const auto& diagnostic : report.diagnostics) {
    text << "diagnostic=" << quote(diagnostic) << '\n';
  }
  for (const auto& op : report.operators) {
    text << "operator=" << quote(op.path) << " trigger=";
    if (op.trigger) {
      text << trigger_name(op.trigger->kind) << " origin="
           << (op.trigger->origin == TemporalRecordOrigin::kAuthored ? "authored"
                                                                     : "core_synthesized");
      if (op.input) {
        text << " input=" << quote(*op.input);
      }
      if (op.reference_clock) {
        text << " reference_clock=" << quote(*op.reference_clock);
      }
    } else {
      text << "inert";
    }
    if (op.completion) {
      text << " complete_after=ComputeCalls(limit=" << op.completion->limit << ')';
    }
    text << '\n';
  }
  for (const auto& queue : report.queues) {
    text << "edge=" << queue.edge.value << " source=" << quote(queue.source)
         << " target=" << quote(queue.target) << " depth=" << queue.depth
         << " policy=" << queue_policy_name(queue.policy)
         << " origin=" << depth_origin(queue.origin);
    for (const auto& shadow : queue.shadowed) {
      text << " shadowed=" << depth_origin(shadow.origin) << ':' << shadow.depth;
    }
    text << '\n';
  }
  for (const auto& clock : report.clocks) {
    text << "clock=" << clock.id.value << " name=" << quote(std::string(clock.key.name()))
         << " origin="
         << (clock.origin == ClockOrigin::kCoreSynthesized ? "core_synthesized" : "authored")
         << " default=" << clock.is_default
         << " independent_progress=" << clock.independent_progress
         << " capabilities=" << quote(clock.capability_evidence_id) << '\n';
  }
  for (const auto& pool : report.tensor_pools) {
    text << "pool=" << quote(pool.pool_id) << " family=" << pool.family << " max_slot_bytes=";
    if (pool.max_slot_bytes) {
      text << *pool.max_slot_bytes;
    } else {
      text << "not_reported";
    }
    text << " entries=" << pool.entries << " logical_payload_bytes=" << pool.logical_payload_bytes;
    if (pool.logical_max_byte_span) {
      text << " logical_max_byte_span=" << *pool.logical_max_byte_span;
    }
    text << '\n';
    for (const auto& contributor : pool.contributors) {
      text << "  contributor=" << quote(contributor.contributor_id)
           << " distinct_slots=" << contributor.maximum_distinct_slots << " reasons=";
      bool first = true;
      for (const auto reason : contributor.reasons) {
        text << (first ? "" : ",") << tensor_slot_claim_reason_name(reason);
        first = false;
      }
      text << '\n';
    }
  }
  for (const auto& transfer : report.tensor_transfers) {
    text << "tensor_transfer topic=" << quote(transfer.topic)
         << " reason=" << quote(transfer.plan.evidence_id)
         << " copy_pool=" << transfer.plan.requires_exportable_copy_pool << '\n';
  }
  for (const auto& connection : report.connections) {
    text << "connection source=" << quote(connection.source)
         << " target=" << quote(connection.target)
         << " contract=" << connection_status_name(connection.status);
    if (connection.stage) {
      text << " stage=" << lifecycle_stage_name(*connection.stage);
    }
    if (!connection.facts.empty()) {
      text << " facts=";
      for (std::size_t index = 0U; index < connection.facts.size(); ++index) {
        text << (index == 0U ? "" : ",") << connection.facts[index];
      }
    }
    text << '\n';
  }
  for (const auto& fact : report.output_facts) {
    text << "fact port=" << quote(fact.port);
    if (fact.field_id) {
      text << " field_id=" << *fact.field_id;
    }
    if (fact.form) {
      text << " form=" << *fact.form;
    }
    text << ' ' << fact.fact << '=' << fact.value
         << " origin=" << detail::tensor_contract_origin_name(fact.origin, "unknown") << '\n';
  }
  for (const auto& omitted : report.not_reported) {
    text << "not_reported=" << omitted.family << " reason=" << omitted.reason << '\n';
  }
  return text.str();
}

}  // namespace holoscan
