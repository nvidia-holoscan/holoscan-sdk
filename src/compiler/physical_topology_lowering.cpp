/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "compiler/physical_topology_lowering.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "channel/channel_payload_limits.hpp"
#include "compiler/authored_partition_membership.hpp"
#include "compiler/channel_payload_contracts.hpp"
#include "compiler/detail/checked_arithmetic.hpp"
#include "compiler/physical_plan_lowering_internal.hpp"
#include "compiler/process_plan_records.hpp"
#include "compiler/rate_plan_lowering.hpp"
#include "compiler/snapshot_lookup.hpp"
#include "core/clock_fenced_input.hpp"
#include "core/domain/tensor_layout_validation.hpp"

namespace holoscan::detail {
namespace {

constexpr std::string_view kPortInvalid{"PHYSICAL_PORT_CONTRACT_INVALID"};
constexpr std::string_view kEdgeInvalid{"PHYSICAL_EDGE_CONTRACT_INVALID"};
constexpr std::string_view kBindingInvalid{"PHYSICAL_INTERFACE_BINDING_INVALID"};
constexpr std::string_view kTensorConversionUnsupported{"PHYSICAL_TENSOR_CONVERSION_UNSUPPORTED"};
constexpr std::string_view kTensorProjectionDeliveryUnsupported{
    "PHYSICAL_TENSOR_PROJECTION_DELIVERY_UNSUPPORTED"};
constexpr std::string_view kTensorDeviceBindingUnexpected{
    "PHYSICAL_TENSOR_DEVICE_BINDING_UNEXPECTED"};
constexpr std::string_view kDeviceUnresolved{"IMPLICIT_DEVICE_ZERO_REJECTED"};
constexpr std::string_view kTensorPoolBoundsInvalid{"PHYSICAL_TENSOR_ALLOCATION_BOUNDS_INVALID"};

[[nodiscard]] bool valid_payload(const PayloadIdentityRecord& payload) noexcept {
  if (!enum_at_most(payload.kind, PayloadIdentityKind::kPod) ||
      !enum_at_most(payload.payload_kind, PayloadKind::kControlEmpty)) {
    return false;
  }
  switch (payload.kind) {
    case PayloadIdentityKind::kScalar:
      return payload.scalar && !payload.schema && !payload.pod &&
             enum_at_most(payload.scalar->kind, ScalarIdentityKind::kLocalEnum) &&
             (payload.scalar->kind == ScalarIdentityKind::kLocalEnum
                  ? payload.scalar->native_object_size == 1U ||
                        payload.scalar->native_object_size == 2U ||
                        payload.scalar->native_object_size == 4U ||
                        payload.scalar->native_object_size == 8U
                  : payload.scalar->native_object_size == 0U);
    case PayloadIdentityKind::kTensor:
      return !payload.scalar && !payload.schema && !payload.pod &&
             payload.payload_kind == PayloadKind::kDescriptorBacked;
    case PayloadIdentityKind::kSchema:
      return !payload.scalar && payload.schema && !payload.pod &&
             valid_schema_identity(*payload.schema);
    case PayloadIdentityKind::kPod:
      return !payload.scalar && !payload.schema && payload.pod && payload.pod->object_size != 0U &&
             payload.pod->object_alignment != 0U && !payload.pod->fields.empty();
  }
  return false;
}

[[nodiscard]] std::uint32_t resolved_queue(const PortRecord& input) noexcept {
  return input.graph_override.queue_depth.value_or(input.setup.queue_depth.value_or(1U));
}

[[nodiscard]] std::uint32_t resolved_burst(const PortRecord& output) noexcept {
  return output.graph_override.max_emits_per_compute.value_or(
      output.setup.max_emits_per_compute.value_or(1U));
}

[[nodiscard]] std::uint32_t resolved_history(const PortRecord& output) noexcept {
  return output.graph_override.late_joiner_history_depth.value_or(
      output.setup.late_joiner_history_depth.value_or(0U));
}

[[nodiscard]] MemoryConversionPolicy resolved_memory_conversion(const EdgeRecord& edge,
                                                                const PortRecord& target) noexcept {
  return edge.graph_override.memory_conversion.value_or(
      edge.add_flow_options.memory_conversion.value_or(
          target.graph_override.memory_conversion.value_or(
              target.setup.memory_conversion.value_or(MemoryConversionPolicy::kDefault))));
}

[[nodiscard]] std::uint32_t cache_for(PortId port,
                                      std::span<const InputSelectionPlanRecord> selections,
                                      std::span<const BracketedWindowPlanRecord> windows) noexcept {
  std::uint32_t result = 0U;
  for (const auto& selection : selections) {
    if (selection.input == port) {
      result = std::max(result, selection.cache_capacity);
    }
  }
  for (const auto& window : windows) {
    if (window.input == port) {
      result = std::max(result, window.cache_capacity);
    }
  }
  return result;
}

[[nodiscard]] bool validate_tensor_layout(
    const std::optional<TensorRepresentation>& layout) noexcept {
  return !layout ||
         ((!layout->memory_kind || enum_at_most(*layout->memory_kind, MemoryKind::kCudaManaged)) &&
          (!layout->dtype || valid_tensor_dtype(*layout->dtype)) &&
          (!layout->strides ||
           enum_at_most(*layout->strides, TensorStridePolicy::kBoundedStrided)));
}

[[nodiscard]] const ChannelEndpointRecord* find_admission_compatible_catalog_endpoint(
    std::span<const ChannelEndpointRecord> endpoints, const ExternalTopicRecord& topic) noexcept {
  const TopicDirection direction =
      topic.imported ? TopicDirection::kImport : TopicDirection::kExport;
  const auto found = std::find_if(endpoints.begin(), endpoints.end(), [&](const auto& endpoint) {
    return endpoint.boundary_port.value() == topic.graph_port.value && endpoint.uri == topic.uri &&
           endpoint.direction == direction &&
           payload_identity_exactly_equal(endpoint.payload_identity, topic.payload_identity) &&
           endpoint.schema_writer_max_serialized_bytes == topic.serialized_payload_capacity_bytes;
  });
  if (found == endpoints.end() || found->service.empty() ||
      !enum_at_most(found->attach.peer, PeerRequirement::kRequired)) {
    return nullptr;
  }
  const auto& max_wait = found->attach.max_wait;
  if (max_wait.has_value() && max_wait.value().count() <= 0) {
    return nullptr;
  }
  return &*found;
}

}  // namespace

// Keep resolution and missing/ambiguous-device diagnostics together so every rejection
// identifies the same port, owning Operator or imported topic, and frozen placement evidence.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
std::optional<DeviceId> resolve_tensor_device(PhysicalPlanLoweringResult& result,
                                              const GraphSnapshotData& snapshot,
                                              PhysicalTopologyFacts& topology, PortId port,
                                              MemoryKind memory, DiagnosticSource source,
                                              const bool force_explicit_device) {
  const auto found = topology.device_by_port.find(port.value());
  if (!requires_explicit_device(memory) && !force_explicit_device) {
    if (found != topology.device_by_port.end()) {
      topology.consumed_device_bindings.insert(port.value());
      reject_physical_plan(result,
                           kTensorDeviceBindingUnexpected,
                           source,
                           "/ports/" + std::to_string(port.value()) + "/tensor_device_binding",
                           "absent for non-device storage",
                           "device=" + std::to_string(found->second.value));
      return std::nullopt;
    }
    return DeviceId{};
  }
  if (found == topology.device_by_port.end()) {
    std::string provided{"device_binding=missing"};
    std::string required{
        "DeploymentBinding.bind_tensor_output_device (C++: CompileOptions::deployment) "
        "with a nonnegative device"};
    if (const auto inheritance = topology.device_inheritance_by_port.find(port.value());
        inheritance != topology.device_inheritance_by_port.end() &&
        !inheritance->second.inherited) {
      // Name every source so the user can see which bindings disagree.
      provided = "device_binding=ambiguous,device_evidence=";
      for (std::size_t index = 0U; index < inheritance->second.evidence.size(); ++index) {
        const auto& [evidence_source, device] = inheritance->second.evidence[index];
        provided += (index == 0U ? "" : "|") + evidence_source + "=" + std::to_string(device.value);
      }
      required =
          "one device across the Operator's bound Tensor outputs and Green Context partition, "
          "or DeploymentBinding.bind_tensor_output_device for this output";
    }
    const auto* const port_record = find_port(snapshot, GraphPortId{port.value()});
    if (port_record != nullptr) {
      const auto* const owner = find_vertex(snapshot, port_record->owner);
      if (owner != nullptr && port_record->owner_kind == PortOwnerKind::kImportedTopic) {
        provided =
            "imported_topic=" + owner->name + ",output_port=" + port_record->name + "," + provided;
        required = "CompileOptions::deployment.bind_imported_topic_device with endpoint_name \"" +
                   owner->name + "\" and a nonnegative device";
      } else if (owner != nullptr) {
        const auto operator_path = canonical_operator_path(snapshot, *owner);
        provided = "operator_path=" + (operator_path ? *operator_path : std::string{"<invalid>"}) +
                   ",output_port=" + port_record->name + "," + provided;
      }
    }
    reject_physical_plan(result,
                         kDeviceUnresolved,
                         source,
                         port_pointer(port, "/tensor_device_binding"),
                         std::move(required),
                         std::move(provided));
    return std::nullopt;
  }
  topology.consumed_device_bindings.insert(port.value());
  return found->second;
}

// Keep evidence collection before inheritance publication so newly inherited outputs cannot
// influence another Operator or make the result depend on traversal order.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
std::vector<TensorDeviceInheritanceRecord> inherit_pass_through_tensor_devices(
    const GraphSnapshotData& snapshot, const DeploymentBinding& deployment,
    std::span<const VertexProcessPlacementPlanRecord> process_placements,
    std::vector<TensorDeviceBindingRecord>& bindings) {
  // Freeze the evidence before adding inherited bindings. Input devices and inherited outputs
  // cannot become authority for another Operator or create order-dependent propagation.
  std::unordered_map<std::uint64_t, std::vector<std::pair<std::string, DeviceId>>>
      evidence_by_owner;
  std::unordered_set<std::uint64_t> bound_ports;
  for (const auto& binding : bindings) {
    bound_ports.insert(binding.port.value());
    const auto* port = find_port(snapshot, GraphPortId{binding.port.value()});
    if (port != nullptr && port->owner_kind == PortOwnerKind::kOperator &&
        port->direction == PortDirection::kOutput &&
        is_tensor_backed_payload(port->payload_identity) && binding.device.valid()) {
      evidence_by_owner[port->owner.value].emplace_back("output:" + port->name, binding.device);
    }
  }
  for (const auto& binding : deployment.cuda_green_contexts()) {
    if (!binding.placement.device.valid()) {
      continue;
    }
    const auto partition =
        std::ranges::find(snapshot.partitions, binding.partition_name, &PartitionRecord::name);
    if (partition == snapshot.partitions.end()) {
      continue;
    }
    const auto members = resolve_authored_partition_members(snapshot, *partition);
    if (!members) {
      continue;  // Cover validation diagnoses invalid membership.
    }
    for (const auto member : *members) {
      evidence_by_owner[member.value].emplace_back(
          "green_context_partition:" + binding.partition_name, binding.placement.device);
    }
  }
  std::unordered_set<std::uint64_t> local_sources;
  for (const auto& edge : snapshot.edges) {
    const auto* source = find_port(snapshot, resolve_interface_port(snapshot, edge.source));
    const auto* target = find_port(snapshot, resolve_interface_port(snapshot, edge.target));
    if (source == nullptr || target == nullptr) {
      continue;
    }
    const auto source_group = process_group_for(process_placements, source->owner);
    const auto target_group = process_group_for(process_placements, target->owner);
    if (source_group && target_group && *source_group == *target_group) {
      local_sources.insert(source->id.value);
    }
  }
  std::vector<TensorDeviceInheritanceRecord> records;
  for (const auto& port : snapshot.ports) {
    if (port.owner_kind != PortOwnerKind::kOperator || port.direction != PortDirection::kOutput ||
        port.payload_identity.kind != PayloadIdentityKind::kTensor ||
        !local_sources.contains(port.id.value) || bound_ports.contains(port.id.value) ||
        port.setup.tensor_allocation || port.graph_override.tensor_allocation ||
        port.setup.tensor_byte_span_expression) {
      continue;
    }
    const auto layout = resolved_layout(port);
    const auto evidence = evidence_by_owner.find(port.owner.value);
    if (!layout || !layout->memory_kind || !requires_explicit_device(*layout->memory_kind) ||
        evidence == evidence_by_owner.end()) {
      continue;
    }
    TensorDeviceInheritanceRecord record{.port = PortId{port.id.value},
                                         .evidence = evidence->second};
    std::ranges::sort(record.evidence, {}, &std::pair<std::string, DeviceId>::first);
    const DeviceId device = record.evidence.front().second;
    record.inherited = std::ranges::all_of(record.evidence,
                                           [&](const auto& item) { return item.second == device; });
    if (record.inherited) {
      bindings.push_back(TensorDeviceBindingRecord{.port = record.port, .device = device});
    }
    records.push_back(std::move(record));
  }
  return records;
}

ProcessLocalChannelDeliveryKind physical_process_local_delivery_kind(
    const std::set<std::pair<std::uint64_t, std::uint64_t>>& holomq_activation_pairs,
    const std::unordered_set<std::uint64_t>& direct_fanout_sources,
    const PayloadEdgePlanRecord& edge, const PortRecord& source, const PortRecord& target,
    const bool force_holomq_process_local_inline) noexcept {
  return force_holomq_process_local_inline ||
                 holomq_activation_pairs.contains(std::pair{source.owner.value, target.owner.value})
             ? ProcessLocalChannelDeliveryKind::kHoloMQ
             : process_local_channel_delivery_kind(
                   edge, direct_fanout_sources.contains(edge.source.value()));
}

namespace {

struct ProcessLocalDeliveryResolution {
  std::unordered_map<std::uint64_t, ProcessLocalChannelDeliveryKind> delivery_by_edge;
  std::set<std::pair<std::uint64_t, std::uint64_t>> holomq_activation_pairs;
};

// Resolve each candidate edge's process-local delivery: the HoloMQ activation-pair and
// direct-fanout fixed point, the rejection of projected edges it cannot deliver directly, and the
// final kind of every surviving edge with the final pair set. Rejected projection families leave
// `candidates`.
[[nodiscard]] ProcessLocalDeliveryResolution
// The fixed point and projection rejection share the edge, pair and family sets they rebuild.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
resolve_process_local_delivery(
    PhysicalPlanLoweringResult& result, const GraphSnapshotData& snapshot,
    const std::span<const VertexProcessPlacementPlanRecord> process_placements,
    const ProcessLocalDeliveryControls& delivery,
    const std::span<const LifecycleRestartTargetPlanRecord> lifecycle_targets,
    const std::span<const LifecycleRestartClosurePlanRecord> lifecycle_closures,
    std::vector<std::pair<const EdgeRecord*, PayloadEdgePlanRecord>>& candidates) {
  // One callback can publish sibling samples that participate in the same downstream temporal
  // decision. Mixing direct retention with HoloMQ would order those samples by materialization
  // time rather than the callback's publication order. Keep each producer/consumer Operator pair
  // on HoloMQ whenever an edge in that pair requires the general transport path.
  //
  // A whole drop-oldest fanout family may use direct retention. One output cannot mix direct and
  // process-local HoloMQ recipients, so a pair that forces one family member onto HoloMQ forces
  // the whole family, and that can force further pairs. Iterate until neither set changes.
  //
  // A cross-process or exported member keeps its transported service beside the direct ones. Its
  // consumer is in another process or outside the Graph, so it shares no pair with a process-local
  // edge and never forces one.
  std::set<std::pair<std::uint64_t, std::uint64_t>> holomq_activation_pairs;
  std::unordered_set<std::uint64_t> direct_fanout_sources;
  const auto operator_pair = [&](const PayloadEdgePlanRecord& edge)
      -> std::optional<std::pair<std::uint64_t, std::uint64_t>> {
    const auto* source = find_port(snapshot, GraphPortId{edge.source.value()});
    const auto* target = find_port(snapshot, GraphPortId{edge.target.value()});
    if (source == nullptr || target == nullptr || source->owner_kind != PortOwnerKind::kOperator ||
        target->owner_kind != PortOwnerKind::kOperator) {
      return std::nullopt;
    }
    return std::pair{source->owner.value, target->owner.value};
  };
  // Process placement sets edge locality only after lowering, so an edge into another process
  // group still reads as process-local here.
  const auto remote_edge = [&](const PayloadEdgePlanRecord& edge) {
    if (edge.locality == ChannelLocalityKind::kExternalExport) {
      return true;
    }
    const auto* source = find_port(snapshot, GraphPortId{edge.source.value()});
    const auto* target = find_port(snapshot, GraphPortId{edge.target.value()});
    if (source == nullptr || target == nullptr) {
      return false;
    }
    const auto source_group = process_group_for(process_placements, source->owner);
    const auto target_group = process_group_for(process_placements, target->owner);
    return source_group && target_group && *source_group != *target_group;
  };
  // A blocking member with a restartable endpoint keeps its family on HoloMQ.
  const auto restartable_edge = [&](const PayloadEdgePlanRecord& edge) {
    const auto* source = find_port(snapshot, GraphPortId{edge.source.value()});
    const auto* target = find_port(snapshot, GraphPortId{edge.target.value()});
    return process_local_edge_restartable(lifecycle_targets,
                                          lifecycle_closures,
                                          source != nullptr ? source->owner : VertexId{},
                                          target != nullptr ? target->owner : VertexId{});
  };
  // Keep pair collection and family escalation together so every rebuild clears the derived
  // sets before reaching the same delivery fixed point for the surviving candidate edges.
  // NOLINTNEXTLINE(readability-function-cognitive-complexity)
  const auto collect_holomq_activation_pairs = [&] {
    holomq_activation_pairs.clear();
    direct_fanout_sources.clear();
    if (delivery.direct_fanout_allowed()) {
      direct_fanout_sources = process_local_direct_fanout_sources(
          candidates,
          [](const auto& item) -> const PayloadEdgePlanRecord& { return item.second; },
          [&](const auto& item) { return remote_edge(item.second); },
          [&](const auto& item) { return restartable_edge(item.second); });
    }
    for (const auto& [authored, edge] : candidates) {
      if (edge.locality != ChannelLocalityKind::kProcessLocal || remote_edge(edge) ||
          process_local_channel_delivery_kind(
              edge, direct_fanout_sources.contains(edge.source.value())) !=
              ProcessLocalChannelDeliveryKind::kHoloMQ) {
        continue;
      }
      if (const auto pair = operator_pair(edge)) {
        holomq_activation_pairs.insert(*pair);
      }
    }
    for (bool changed = true; changed;) {
      changed = false;
      for (const auto& [authored, edge] : candidates) {
        if (!direct_fanout_sources.contains(edge.source.value()) || remote_edge(edge)) {
          continue;
        }
        const auto pair = operator_pair(edge);
        if (!pair || !holomq_activation_pairs.contains(*pair)) {
          continue;
        }
        const std::uint64_t escalated = edge.source.value();
        direct_fanout_sources.erase(escalated);
        for (const auto& [sibling_authored, sibling] : candidates) {
          if (sibling.source.value() != escalated || remote_edge(sibling)) {
            continue;
          }
          if (const auto sibling_pair = operator_pair(sibling)) {
            holomq_activation_pairs.insert(*sibling_pair);
          }
        }
        changed = true;
      }
    }
  };
  collect_holomq_activation_pairs();

  std::unordered_set<std::uint64_t> rejected_sources;
  for (const auto& [authored, candidate] : candidates) {
    if (!candidate.tensor_projection) {
      continue;
    }
    const auto* source = find_port(snapshot, GraphPortId{candidate.source.value()});
    const auto* target = find_port(snapshot, GraphPortId{candidate.target.value()});
    const auto source_group = process_group_for(process_placements, source->owner);
    const auto target_group = process_group_for(process_placements, target->owner);
    // Keep conversion rejection in family admission: dropping only the projection would leave
    // ordinary schema arms with the authored fanout but potentially no realizable service.
    if (candidate.locality == ChannelLocalityKind::kProcessLocal && source_group && target_group &&
        resolved_memory_conversion(*authored, *target) != MemoryConversionPolicy::kDefault) {
      reject_physical_plan(result,
                           kTensorConversionUnsupported,
                           source_for(snapshot, target->owner, candidate.target));
      rejected_sources.insert(candidate.source.value());
      continue;
    }
    if (candidate.locality != ChannelLocalityKind::kProcessLocal || !source_group ||
        !target_group) {
      reject_physical_plan(result,
                           kTensorProjectionDeliveryUnsupported,
                           source_for(snapshot, target->owner, candidate.target),
                           "/edges/" + std::to_string(candidate.edge.value) + "/tensor_projection",
                           "an internal schema-to-Tensor connection with resolved placement",
                           "unsupported projected delivery");
      rejected_sources.insert(candidate.source.value());
    }
  }
  const auto remove_rejected_sources = [&] {
    // The ordinary arms share the authored fanout and may also be unrealizable (for example,
    // an oversized schema envelope forced onto HoloMQ). Omit the entire source-port family
    // before publishing bindings or capacity records, preserving the Graph and diagnostics.
    std::erase_if(candidates, [&](const auto& item) {
      return rejected_sources.contains(item.second.source.value());
    });
    // Rejected families cannot force independent outputs onto HoloMQ. Surviving ordinary
    // HoloMQ siblings still govern delivery; rejected projections are never re-admitted.
    collect_holomq_activation_pairs();
  };
  remove_rejected_sources();
  // Check transport capacity only after projection admission, so a rejected conversion cannot
  // change an independent output's route. Report each unrealizable source family once.
  for (const auto& [authored, candidate] : candidates) {
    if (rejected_sources.contains(candidate.source.value())) {
      continue;
    }
    const auto* source = find_port(snapshot, GraphPortId{candidate.source.value()});
    const auto* target = find_port(snapshot, GraphPortId{candidate.target.value()});
    const auto source_group = process_group_for(process_placements, source->owner);
    const auto target_group = process_group_for(process_placements, target->owner);
    const bool transported = source_group && target_group &&
                             (*source_group != *target_group ||
                              physical_process_local_delivery_kind(holomq_activation_pairs,
                                                                   direct_fanout_sources,
                                                                   candidate,
                                                                   *source,
                                                                   *target,
                                                                   delivery.force_holomq_inline) !=
                                  ProcessLocalChannelDeliveryKind::kDirectRetained);
    if (transported && source->payload_identity.kind == PayloadIdentityKind::kSchema &&
        source->payload_identity.payload_kind == PayloadKind::kDescriptorBacked &&
        source->serialized_payload_capacity_bytes > channel_internal::kMaximumInlinePayloadBytes) {
      reject_physical_plan(result,
                           "CHANNEL_SCHEMA_DESCRIPTOR_ENVELOPE_CAPACITY_EXCEEDED",
                           source_for(snapshot, source->owner, candidate.source));
      rejected_sources.insert(candidate.source.value());
    }
  }
  remove_rejected_sources();
  // The delivery fixed point is final here. Record each surviving edge's delivery kind once for
  // the later passes instead of recomputing it from the pair and family sets.
  std::unordered_map<std::uint64_t, ProcessLocalChannelDeliveryKind> delivery_by_edge;
  delivery_by_edge.reserve(candidates.size());
  for (const auto& [authored, candidate] : candidates) {
    const auto* source = find_port(snapshot, GraphPortId{candidate.source.value()});
    const auto* target = find_port(snapshot, GraphPortId{candidate.target.value()});
    if (source != nullptr && target != nullptr) {
      delivery_by_edge.emplace(candidate.edge.value,
                               physical_process_local_delivery_kind(holomq_activation_pairs,
                                                                    direct_fanout_sources,
                                                                    candidate,
                                                                    *source,
                                                                    *target,
                                                                    delivery.force_holomq_inline));
    }
  }
  return {
      .delivery_by_edge = std::move(delivery_by_edge),
      .holomq_activation_pairs = std::move(holomq_activation_pairs),
  };
}

// Accumulate each output's Tensor transport retention from its published edges: transport queue
// positions, staged arrivals and single-slot holders that no typed slot accounts for.
void accumulate_tensor_transport_retention(
    PhysicalPlanLoweringResult& result, const GraphSnapshotData& snapshot,
    const std::span<const VertexProcessPlacementPlanRecord> process_placements,
    std::span<const InputSelectionPlanRecord> input_selections,
    std::span<const TemporalTriggerPlanRecord> temporal_triggers, PhysicalTopologyFacts& facts) {
  facts.transport_retention_by_output.assign(snapshot.ports.size(), 0U);
  facts.fixed_transport_by_output.assign(snapshot.ports.size(), 0U);
  for (const auto& edge : result.payload_edges) {
    const bool tensor_backed = is_tensor_backed_payload(edge.payload_identity);
    const auto* source = find_port(snapshot, GraphPortId{edge.source.value()});
    const auto* target = find_port(snapshot, GraphPortId{edge.target.value()});
    if (!tensor_backed || source == nullptr || target == nullptr) {
      continue;
    }
    const auto source_group = process_group_for(process_placements, source->owner);
    const auto target_group = process_group_for(process_placements, target->owner);
    const bool cross_process_edge = source_group && target_group && *source_group != *target_group;
    const bool direct_retained =
        !cross_process_edge &&
        facts.delivery_kind(edge) == ProcessLocalChannelDeliveryKind::kDirectRetained;
    if (direct_retained && edge.queue_policy == QueuePolicy::kBlocking) {
      continue;
    }
    // HoloMQ and lossy direct ingress retain an unread queue position independently from a typed
    // Tensor that can keep the prior sample's backing afterward. These are simultaneous live sets.
    //
    // A HoloMQ subscriber that drops oldest also stages the arrivals its pump drains while the
    // typed slots are pinned, beside the transport queue and the typed Tensors. That is a third
    // live set of the authored depth. A subscriber in another process group of this application
    // stages too, and each staged import keeps its exporter slot leased. External imports and
    // exports do not stage.
    const bool ingress_staging = !direct_retained &&
                                 edge.locality == ChannelLocalityKind::kProcessLocal &&
                                 edge.queue_policy != QueuePolicy::kBlocking;
    // A transported subscriber can also hold one endpoint head that no slot could take yet, and a
    // subscriber that stages keeps one reservation slot for a freshness refill beside its staged
    // depth. Each is one backing, whatever the depth.
    const bool tick_survivor =
        !cross_process_edge && (direct_retained || ingress_staging) &&
        edge.queue_policy == QueuePolicy::kDropOldest &&
        clock_fences_drain_input(
            edge.target, target->owner.value, input_selections, temporal_triggers);
    // A clock-fenced DrainAll input keeps survivors for its frozen and next coalesced ticks.
    // A transported input also needs an independent vacant receive slot while its refill is
    // reserved. These are fixed contributions to fixed-size and recipe-sized pools and every
    // descriptor field; none increases the authored unread depth.
    const std::uint32_t single_slots =
        (direct_retained ? 0U : 1U) +
        (edge.queue_policy != QueuePolicy::kBlocking && (direct_retained || ingress_staging) ? 1U
                                                                                             : 0U) +
        (tick_survivor ? (direct_retained ? 2U : 3U) : 0U);
    const auto output_index = static_cast<std::size_t>(edge.source.value() - 1U);
    auto& transport_retention = facts.transport_retention_by_output[output_index];
    std::uint32_t next = 0U;
    std::uint32_t next_fixed = 0U;
    if (!checked_add(transport_retention, edge.queue_depth, next) ||
        (ingress_staging && !checked_add(next, edge.queue_depth, next)) ||
        !checked_add(next, single_slots, next) ||
        !checked_add(facts.fixed_transport_by_output[output_index], single_slots, next_fixed)) {
      reject_physical_plan(
          result, kTensorOverflow, source_for(snapshot, source->owner, edge.source));
      continue;
    }
    transport_retention = next;
    facts.fixed_transport_by_output[output_index] = next_fixed;
    facts.transport_retention_edges.insert(edge.edge.value);
    if (ingress_staging) {
      facts.ingress_staging_edges.insert(edge.edge.value);
    }
  }
}

}  // namespace

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
[[nodiscard]] PhysicalTopologyFacts lower_physical_topology(
    PhysicalPlanLoweringResult& result, const GraphSnapshotData& snapshot,
    std::span<const std::optional<Profile>> effective_profiles,
    std::span<const InputSelectionPlanRecord> input_selections,
    std::span<const BracketedWindowPlanRecord> bracketed_windows,
    std::span<const ChannelEndpointRecord> catalog_endpoints,
    std::span<const VertexProcessPlacementPlanRecord> process_placements,
    std::span<const TensorDeviceBindingRecord> tensor_device_bindings,
    const ProcessLocalDeliveryControls& delivery,
    std::span<const TensorByteSpanDerivationPlanRecord> tensor_byte_span_derivations,
    std::span<const ResolvedQueueSizing> resolved_queue_sizings,
    std::span<const LifecycleRestartTargetPlanRecord> lifecycle_targets,
    std::span<const LifecycleRestartClosurePlanRecord> lifecycle_closures,
    std::span<const TensorDeviceInheritanceRecord> tensor_device_inheritance,
    std::span<const TemporalTriggerPlanRecord> temporal_triggers) {
  result.ports.reserve(snapshot.ports.size());
  std::vector<std::uint32_t> fanout(snapshot.ports.size(), 0U);
  std::unordered_map<std::uint64_t, const ExternalTopicRecord*> imported_by_port;
  std::unordered_map<std::uint64_t, const ExternalTopicRecord*> exported_by_port;
  std::unordered_map<std::uint64_t, const ChannelEndpointRecord*> endpoint_by_port;
  std::unordered_map<std::uint64_t, DeviceId> device_by_port;
  std::unordered_map<std::uint64_t, TensorDeviceInheritanceRecord> device_inheritance_by_port;
  for (const auto& record : tensor_device_inheritance) {
    device_inheritance_by_port.emplace(record.port.value(), record);
  }
  std::unordered_set<std::uint64_t> consumed_device_bindings;
  const auto queue_for_edge = [&](const EdgeRecord& edge, const PortRecord& target) {
    if (const auto* sizing = find_resolved_queue_sizing(resolved_queue_sizings, edge.id);
        sizing != nullptr) {
      // Lifecycle-selectable rates with a finite maximum materialize the admitted ceiling.
      // The selected generation installs its smaller active logical depth before kAllocate.
      return sizing->explicit_depth
                 ? sizing->effective_logical_depth
                 : sizing->admitted_depth_ceiling.value_or(sizing->effective_logical_depth);
    }
    return edge.graph_override.queue_depth.value_or(
        edge.add_flow_options.queue_depth.value_or(resolved_queue(target)));
  };
  const auto queue_for_input = [&](const PortRecord& input) {
    if (!resolved_queue_sizings.empty()) {
      const auto edge =
          std::find_if(snapshot.edges.begin(), snapshot.edges.end(), [&](const auto& item) {
            return resolve_interface_port(snapshot, item.target) == input.id;
          });
      if (edge != snapshot.edges.end()) {
        return queue_for_edge(*edge, input);
      }
    }
    return resolved_queue(input);
  };
  for (std::size_t index = 0; index < tensor_device_bindings.size(); ++index) {
    const auto& binding = tensor_device_bindings[index];
    const auto* port =
        binding.port ? find_port(snapshot, GraphPortId{binding.port.value()}) : nullptr;
    std::string provided;
    if (!binding.port) {
      provided = "port=0,reason=invalid_port";
    } else if (port == nullptr) {
      provided = "port=" + std::to_string(binding.port.value()) + ",reason=unknown_port";
    } else if (port->payload_identity.kind != PayloadIdentityKind::kTensor &&
               !(port->payload_identity.kind == PayloadIdentityKind::kSchema &&
                 port->payload_identity.payload_kind == PayloadKind::kDescriptorBacked)) {
      provided = "port=" + std::to_string(binding.port.value()) + ",reason=non_tensor_port";
    } else if (!binding.device.valid()) {
      provided = "port=" + std::to_string(binding.port.value()) +
                 ",device=" + std::to_string(binding.device.value) + ",reason=invalid_device";
    } else if (device_by_port.contains(binding.port.value())) {
      provided = "port=" + std::to_string(binding.port.value()) +
                 ",device=" + std::to_string(binding.device.value) + ",reason=duplicate_port";
    } else {
      device_by_port.emplace(binding.port.value(), binding.device);
    }
    if (!provided.empty()) {
      reject_physical_plan(
          result,
          kTensorDeviceBindingInvalid,
          source_for(snapshot, port == nullptr ? VertexId{} : port->owner, binding.port),
          "/tensor_device_bindings/" + std::to_string(index),
          "one valid Tensor port with one nonnegative device binding",
          std::move(provided));
    }
  }
  for (const auto& topic : snapshot.external_topics) {
    auto& index = topic.imported ? imported_by_port : exported_by_port;
    const auto* port = topic.graph_port ? find_port(snapshot, topic.graph_port) : nullptr;
    const auto* endpoint = find_admission_compatible_catalog_endpoint(catalog_endpoints, topic);
    if (!topic.id || !topic.vertex || !topic.graph_port || port == nullptr ||
        !valid_payload(topic.payload_identity) || endpoint == nullptr ||
        index.contains(topic.graph_port.value) ||
        endpoint_by_port.contains(topic.graph_port.value)) {
      reject_physical_plan(result,
                           kServiceInvalid,
                           source_for(snapshot, topic.vertex, PortId{topic.graph_port.value}));
      continue;
    }
    index.emplace(topic.graph_port.value, &topic);
    endpoint_by_port.emplace(topic.graph_port.value, endpoint);
  }
  for (const auto& edge : snapshot.edges) {
    const GraphPortId source = resolve_interface_port(snapshot, edge.source);
    if (source && source.value <= fanout.size()) {
      ++fanout[static_cast<std::size_t>(source.value - 1U)];
    }
  }

  for (std::size_t index = 0; index < snapshot.ports.size(); ++index) {
    const auto& port = snapshot.ports[index];
    const PortId plan_id{index + 1U};
    const auto layout = resolved_layout(port);
    const std::uint32_t queue =
        port.direction == PortDirection::kInput ? queue_for_input(port) : 0U;
    const std::uint32_t burst =
        port.direction == PortDirection::kOutput ? resolved_burst(port) : 0U;
    const bool schema = schema_requires_serialized_payload_capacity(port.payload_identity);
    if (port.id.value != index + 1U || !port.owner || port.owner.value > snapshot.vertices.size() ||
        !enum_at_most(port.owner_kind, PortOwnerKind::kExportedTopic) ||
        !enum_at_most(port.direction, PortDirection::kOutput) || port.name.empty() ||
        !valid_payload(port.payload_identity) ||
        schema != (port.serialized_payload_capacity_bytes != 0U) ||
        port.generic_loan_supported != (port.generic_loan_slot_size_bytes != 0U) ||
        (port.generic_loan_supported &&
         (port.owner_kind != PortOwnerKind::kOperator || port.direction != PortDirection::kOutput ||
          port.payload_identity.kind == PayloadIdentityKind::kTensor)) ||
        !validate_tensor_layout(layout) ||
        (port.direction == PortDirection::kInput && queue == 0U) ||
        (port.direction == PortDirection::kOutput && burst == 0U)) {
      reject_physical_plan(result, kPortInvalid, source_for(snapshot, port.owner, plan_id));
    }
    auto tensor_contract = resolved_tensor_contract(port);
    if (const auto* derivation =
            find_port_tensor_byte_span_derivation(tensor_byte_span_derivations, port);
        derivation != nullptr) {
      const bool resolved_span =
          tensor_contract && tensor_contract->max_byte_span == derivation->resolved_max_byte_span &&
          tensor_contract->origins.max_byte_span ==
              TensorContractValueOrigin::kCompilerDerivedByteSpan;
      if (!tensor_contract || (tensor_contract->max_byte_span && !resolved_span) ||
          tensor_contract->storage != TensorOutputStorage::kRuntimePool) {
        reject_physical_plan(
            result, kTensorPoolBoundsInvalid, source_for(snapshot, port.owner, plan_id));
      } else {
        tensor_contract->max_byte_span = derivation->resolved_max_byte_span;
        tensor_contract->origins.max_byte_span =
            TensorContractValueOrigin::kCompilerDerivedByteSpan;
        if (tensor_contract->transfer && derivation->resolved_max_staging_byte_span) {
          if (tensor_contract->transfer->max_staging_byte_span &&
              tensor_contract->transfer->max_staging_byte_span !=
                  derivation->resolved_max_staging_byte_span) {
            reject_physical_plan(
                result, kTensorPoolBoundsInvalid, source_for(snapshot, port.owner, plan_id));
          } else if (!tensor_contract->transfer->max_staging_byte_span) {
            tensor_contract->transfer->max_staging_byte_span =
                derivation->resolved_max_staging_byte_span;
            tensor_contract->origins.max_staging_byte_span =
                TensorContractValueOrigin::kCompilerDerivedByteSpan;
          }
        }
      }
    }
    result.ports.push_back(PortPlanRecord{
        .id = plan_id,
        .owner = port.owner,
        .owner_kind = port.owner_kind,
        .direction = port.direction,
        .optional = port.optional,
        .local_name = port.name,
        .payload_identity = port.payload_identity,
        .serialized_payload_capacity_bytes = port.serialized_payload_capacity_bytes,
        .generic_loan_supported = port.generic_loan_supported,
        .generic_loan_slot_size_bytes = port.generic_loan_slot_size_bytes,
        .queue_depth = queue,
        .max_emits_per_compute = burst,
        .late_joiner_history_depth =
            port.direction == PortDirection::kOutput ? resolved_history(port) : 0U,
        .tensor_layout = layout,
        .tensor_contract = std::move(tensor_contract),
        .effective_profile = effective_profile_for_vertex(effective_profiles, port.owner),
        .field_constraints = effective_field_constraints(port.setup, port.graph_override),
    });
  }

  for (const auto& binding : snapshot.interface_bindings) {
    const auto* public_port = find_port(snapshot, binding.public_port);
    const auto* internal_port = find_port(snapshot, binding.internal_port);
    if (public_port == nullptr || internal_port == nullptr ||
        public_port->direction != binding.direction ||
        internal_port->direction != binding.direction ||
        public_port->owner_kind != PortOwnerKind::kGraphInterface ||
        !payload_identity_exactly_equal(public_port->payload_identity,
                                        internal_port->payload_identity)) {
      reject_physical_plan(result,
                           kBindingInvalid,
                           source_for(snapshot,
                                      public_port != nullptr ? public_port->owner : VertexId{},
                                      PortId{binding.public_port.value}));
      continue;
    }
    result.interface_bindings.push_back(InterfacePortBindingPlanRecord{
        .public_port = PortId{binding.public_port.value},
        .internal_port = PortId{binding.internal_port.value},
        .direction = binding.direction,
    });
  }

  std::vector<std::uint32_t> delivery_by_output(snapshot.ports.size(), 0U);
  std::vector<std::uint32_t> fixed_retention_by_output(snapshot.ports.size(), 0U);
  std::vector<std::uint32_t> cache_by_output(snapshot.ports.size(), 0U);
  std::vector<std::uint32_t> window_by_output(snapshot.ports.size(), 0U);
  std::vector<bool> reuse_by_output(snapshot.ports.size(), false);
  std::vector<bool> drain_by_output(snapshot.ports.size(), false);
  std::vector<bool> copy_by_output(snapshot.ports.size(), false);
  std::vector<bool> reexport_by_output(snapshot.ports.size(), false);
  std::vector<std::pair<const EdgeRecord*, PayloadEdgePlanRecord>> candidates;
  candidates.reserve(snapshot.edges.size());
  for (const auto& edge : snapshot.edges) {
    const GraphPortId source_id = resolve_interface_port(snapshot, edge.source);
    const GraphPortId target_id = resolve_interface_port(snapshot, edge.target);
    const auto* source = find_port(snapshot, source_id);
    const auto* target = find_port(snapshot, target_id);
    // A projected edge narrows a descriptor-backed schema to one of its Tensor members, so its
    // endpoint identities differ by construction. The Graph already validated the field against
    // the producer inventory and confirmed the consumer admits a projected Tensor.
    const bool endpoints_compatible =
        source != nullptr && target != nullptr &&
        (edge.tensor_projection
             ? (source->payload_identity.kind == PayloadIdentityKind::kSchema &&
                target->payload_identity.kind == PayloadIdentityKind::kTensor &&
                target->setup.accepts_projected_tensor &&
                edge.tensor_projection->tensor_index < source->descriptor_tensor_field_count)
             : payload_identity_exactly_equal(source->payload_identity, target->payload_identity));
    if (!source_id || !target_id || source == nullptr || target == nullptr ||
        source->direction != PortDirection::kOutput || target->direction != PortDirection::kInput ||
        !endpoints_compatible ||
        !enum_at_most(edge.add_flow_options.queue_policy, QueuePolicy::kDropOldest) ||
        (edge.graph_override.queue_policy &&
         !enum_at_most(*edge.graph_override.queue_policy, QueuePolicy::kDropOldest))) {
      reject_physical_plan(
          result,
          kEdgeInvalid,
          source_for(
              snapshot, source != nullptr ? source->owner : VertexId{}, PortId{edge.source.value}),
          "/edges/" + std::to_string(edge.id.value));
      result.errors.back().detail = physical_edge_detail(snapshot, target, source);
      result.errors.back().detail->error.message =
          source == nullptr || target == nullptr ? "connection references a missing port"
          : source->direction != PortDirection::kOutput ||
                  target->direction != PortDirection::kInput
              ? "connection requires an output producer and an input consumer"
          : !payload_identity_exactly_equal(source->payload_identity, target->payload_identity)
              ? "producer and consumer payload identities differ"
              : "connection has an invalid queue policy";
      continue;
    }
    if (!effective_profile_for_vertex(effective_profiles, source->owner) ||
        !effective_profile_for_vertex(effective_profiles, target->owner)) {
      // Profile admission already rejected the unresolved owner. Keep the authored Graph edge for
      // diagnostics, but do not claim an accepted physical edge that has no realizable service.
      continue;
    }
    const QueuePolicy policy =
        edge.graph_override.queue_policy.value_or(edge.add_flow_options.queue_policy);
    const std::uint32_t queue = queue_for_edge(edge, *target);
    const std::uint32_t cache =
        cache_for(PortId{edge.target.value}, input_selections, bracketed_windows);
    const std::uint32_t burst = resolved_burst(*source);
    const std::uint32_t derived_minimum = std::max({queue, cache, burst});
    const std::uint32_t maximum = edge.graph_override.max_inflight_samples.value_or(
        edge.add_flow_options.max_inflight_samples.value_or(derived_minimum));
    if (queue == 0U || maximum == 0U || maximum < derived_minimum || burst == 0U) {
      reject_physical_plan(
          result, kQueueInvalid, source_for(snapshot, target->owner, PortId{edge.target.value}));
      continue;
    }
    // An external endpoint rejected by an earlier lowering phase cannot be reclassified as an
    // ordinary process-local edge merely because it is absent from the admitted endpoint index.
    if ((source->owner_kind == PortOwnerKind::kImportedTopic &&
         !imported_by_port.contains(edge.source.value)) ||
        (target->owner_kind == PortOwnerKind::kExportedTopic &&
         !exported_by_port.contains(edge.target.value))) {
      continue;
    }
    ChannelLocalityKind locality = ChannelLocalityKind::kProcessLocal;
    if (imported_by_port.contains(edge.source.value)) {
      locality = ChannelLocalityKind::kExternalImport;
    } else if (exported_by_port.contains(edge.target.value)) {
      locality = ChannelLocalityKind::kExternalExport;
    }
    const auto source_group = process_group_for(process_placements, source->owner);
    const auto target_group = process_group_for(process_placements, target->owner);
    if (source->payload_identity.kind == PayloadIdentityKind::kTensor &&
        locality == ChannelLocalityKind::kProcessLocal && source_group && target_group &&
        *source_group == *target_group &&
        resolved_memory_conversion(edge, *target) != MemoryConversionPolicy::kDefault) {
      // Converter insertion is not implemented. Reject explicit policy instead of discarding it.
      reject_physical_plan(result,
                           kTensorConversionUnsupported,
                           source_for(snapshot, target->owner, PortId{target_id.value}));
      continue;
    }
    candidates.emplace_back(
        &edge,
        PayloadEdgePlanRecord{
            .edge = edge.id,
            .source = PortId{source_id.value},
            .target = PortId{target_id.value},
            // Retain the source schema identity so Runtime binds the producer's descriptor service.
            // Record the consumer's selected Tensor separately from that service identity.
            .payload_identity = source->payload_identity,
            .queue_policy = policy,
            .queue_depth = queue,
            .max_inflight_samples = maximum,
            .producer_max_emits_per_compute = burst,
            .fanout = fanout[static_cast<std::size_t>(source_id.value - 1U)],
            .cache_capacity = cache,
            .locality = locality,
            .disposition = PlanDisposition::kAccepted,
            .tensor_projection = edge.tensor_projection,
        });
  }

  auto [delivery_by_edge, holomq_activation_pairs] =
      resolve_process_local_delivery(result,
                                     snapshot,
                                     process_placements,
                                     delivery,
                                     lifecycle_targets,
                                     lifecycle_closures,
                                     candidates);

  for (const auto& [authored, candidate] : candidates) {
    const auto& edge = *authored;
    const GraphPortId source_id{candidate.source.value()};
    const GraphPortId target_id{candidate.target.value()};
    const auto* source = find_port(snapshot, source_id);
    result.payload_edges.push_back(candidate);
    const auto locality = candidate.locality;
    const auto policy = candidate.queue_policy;
    const auto queue = candidate.queue_depth;
    const auto cache = candidate.cache_capacity;
    result.channel_locality.push_back(ChannelLocalityRecord{
        .edge = edge.id,
        .requested = locality,
        .accepted = locality,
        .requires_runtime_attach = locality != ChannelLocalityKind::kProcessLocal,
    });
    const std::uint32_t delivery_queue = queue;
    std::uint32_t next = 0U;
    if (!checked_add(delivery_by_output[static_cast<std::size_t>(source_id.value - 1U)],
                     delivery_queue,
                     next)) {
      reject_physical_plan(
          result, kQueueInvalid, source_for(snapshot, source->owner, PortId{source_id.value}));
    } else {
      delivery_by_output[static_cast<std::size_t>(source_id.value - 1U)] = next;
    }
    if (!checked_add(
            cache_by_output[static_cast<std::size_t>(source_id.value - 1U)], cache, next)) {
      reject_physical_plan(
          result, kQueueInvalid, source_for(snapshot, source->owner, PortId{source_id.value}));
    } else {
      cache_by_output[static_cast<std::size_t>(source_id.value - 1U)] = next;
    }
    const auto output_index = static_cast<std::size_t>(source_id.value - 1U);
    for (const auto& selection : input_selections) {
      if (selection.input != PortId{target_id.value}) {
        continue;
      }
      reuse_by_output[output_index] = reuse_by_output[output_index] ||
                                      selection.missing == TemporalRecordMissingKind::kReuseLast;
      // The depth-one freshness path preserves ReuseLast beside the ordinary cache row.
      if (policy == QueuePolicy::kDropOldest &&
          selection.selector == InputSelectorKind::kLatestWithin &&
          selection.cache_capacity == 1U &&
          selection.missing == TemporalRecordMissingKind::kReuseLast) {
        if (!checked_add(cache_by_output[output_index], 1U, next)) {
          reject_physical_plan(
              result, kQueueInvalid, source_for(snapshot, source->owner, PortId{source_id.value}));
        } else {
          cache_by_output[output_index] = next;
          ++fixed_retention_by_output[output_index];
        }
      }
      drain_by_output[output_index] =
          drain_by_output[output_index] || selection.selector == InputSelectorKind::kDrainAll;
    }
    for (const auto& window : bracketed_windows) {
      if (window.input == PortId{target_id.value}) {
        window_by_output[output_index] =
            std::max(window_by_output[output_index], window.retained_overlap_capacity);
      }
    }
    copy_by_output[output_index] = copy_by_output[output_index] ||
                                   (edge.effective_tensor_payload &&
                                    edge.effective_tensor_payload->interface_tensor_emit_policy !=
                                        InterfaceTensorEmitPolicy::kRequireExportable);
    reexport_by_output[output_index] =
        reexport_by_output[output_index] || exported_by_port.contains(edge.target.value);
  }

  PhysicalTopologyFacts facts{
      .imported_by_port = std::move(imported_by_port),
      .exported_by_port = std::move(exported_by_port),
      .endpoint_by_port = std::move(endpoint_by_port),
      .device_by_port = std::move(device_by_port),
      .device_inheritance_by_port = std::move(device_inheritance_by_port),
      .consumed_device_bindings = std::move(consumed_device_bindings),
      .delivery_by_output = std::move(delivery_by_output),
      .fixed_retention_by_output = std::move(fixed_retention_by_output),
      .cache_by_output = std::move(cache_by_output),
      .window_by_output = std::move(window_by_output),
      .reuse_by_output = std::move(reuse_by_output),
      .drain_by_output = std::move(drain_by_output),
      .copy_by_output = std::move(copy_by_output),
      .reexport_by_output = std::move(reexport_by_output),
      .delivery_by_edge = std::move(delivery_by_edge),
      .holomq_activation_pairs = std::move(holomq_activation_pairs),
  };
  accumulate_tensor_transport_retention(
      result, snapshot, process_placements, input_selections, temporal_triggers, facts);
  return facts;
}

}  // namespace holoscan::detail
