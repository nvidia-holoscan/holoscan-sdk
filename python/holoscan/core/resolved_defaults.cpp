/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "resolved_defaults.hpp"

#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <holoscan/core/resolved_defaults.hpp>

#include "errors.hpp"
#include "module_name.hpp"

namespace holoscan {

void init_resolved_defaults(nb::module_& module) {
  python::bind_enum_in_module<ClockOrigin>(
      module,
      "holoscan.execution",
      "ClockOrigin",
      "Clock provenance in an experimental defaults inspection report.")
      .value("AUTHORED", ClockOrigin::kAuthored)
      .value("CORE_SYNTHESIZED", ClockOrigin::kCoreSynthesized);
  python::bind_enum_in_module<QueueDepthOrigin>(
      module,
      "holoscan.execution",
      "QueueDepthOrigin",
      "Experimental defaults inspection value; fields may change between releases.")
      .value("GRAPH_EDGE_OVERRIDE", QueueDepthOrigin::kGraphEdgeOverride)
      .value("ADD_FLOW_OPTION", QueueDepthOrigin::kAddFlowOption)
      .value("GRAPH_INPUT_OVERRIDE", QueueDepthOrigin::kGraphInputOverride)
      .value("OPERATOR_SETUP", QueueDepthOrigin::kOperatorSetup)
      .value("RATE_AND_CONTRACT_DERIVED", QueueDepthOrigin::kRateAndContractDerived)
      .value("CONTRACT_DERIVED", QueueDepthOrigin::kContractDerived)
      .value("FRAMEWORK_FALLBACK", QueueDepthOrigin::kFrameworkFallback);
  python::bind_enum_in_module<TemporalRecordTriggerKind>(
      module,
      "holoscan.execution",
      "TemporalRecordTriggerKind",
      "Experimental defaults inspection value; fields may change between releases.")
      .value("ANY_INPUT", TemporalRecordTriggerKind::kAnyInput)
      .value("EACH", TemporalRecordTriggerKind::kEach)
      .value("CLOCK", TemporalRecordTriggerKind::kClock)
      .value("READABLE", TemporalRecordTriggerKind::kReadable)
      .value("NOTIFIED", TemporalRecordTriggerKind::kNotified)
      .value("DOORBELL", TemporalRecordTriggerKind::kDoorbell)
      .value("SPIN", TemporalRecordTriggerKind::kSpin)
      .value("ALIGNED", TemporalRecordTriggerKind::kAligned)
      .value("WINDOW", TemporalRecordTriggerKind::kWindow)
      .value("PREDICATE", TemporalRecordTriggerKind::kPredicate);
  python::bind_enum_in_module<TemporalRecordOrigin>(
      module,
      "holoscan.execution",
      "TemporalRecordOrigin",
      "Experimental defaults inspection value; fields may change between releases.")
      .value("AUTHORED", TemporalRecordOrigin::kAuthored)
      .value("CORE_SYNTHESIZED", TemporalRecordOrigin::kCoreSynthesized);
  python::bind_enum_in_module<OperatorCompletionRuleKind>(
      module,
      "holoscan.execution",
      "OperatorCompletionRuleKind",
      "Experimental defaults inspection value; fields may change between releases.")
      .value("COMPUTE_CALLS", OperatorCompletionRuleKind::kComputeCalls);
  python::bind_class_in_module<ShadowedQueueDepth>(
      module,
      "holoscan.execution",
      "ShadowedQueueDepth",
      "Experimental defaults inspection value; fields may change between releases.")
      .def_ro("origin", &ShadowedQueueDepth::origin)
      .def_ro("depth", &ShadowedQueueDepth::depth);
  python::bind_class_in_module<ResolvedQueueDefaults>(
      module,
      "holoscan.execution",
      "ResolvedQueueDefaults",
      "Experimental defaults inspection value; fields may change between releases.")
      .def_ro("source", &ResolvedQueueDefaults::source)
      .def_ro("target", &ResolvedQueueDefaults::target)
      .def_ro("depth", &ResolvedQueueDefaults::depth)
      .def_ro("policy", &ResolvedQueueDefaults::policy)
      .def_ro("origin", &ResolvedQueueDefaults::origin)
      .def_ro("shadowed", &ResolvedQueueDefaults::shadowed)
      .def_prop_ro("edge", [](const ResolvedQueueDefaults& v) { return v.edge.value; });
  python::bind_class_in_module<ResolvedOperatorDefaults>(
      module,
      "holoscan.execution",
      "ResolvedOperatorDefaults",
      "Experimental defaults inspection value; fields may change between releases.")
      .def_ro("path", &ResolvedOperatorDefaults::path)
      .def_ro("input", &ResolvedOperatorDefaults::input)
      .def_ro("reference_clock", &ResolvedOperatorDefaults::reference_clock)
      .def_ro("trigger", &ResolvedOperatorDefaults::trigger)
      .def_ro("completion", &ResolvedOperatorDefaults::completion)
      .def_prop_ro("operator_id", [](const ResolvedOperatorDefaults& v) { return v.owner.id; })
      .def_prop_ro("plan_generation",
                   [](const ResolvedOperatorDefaults& v) { return v.owner.plan_generation; })
      .def_prop_ro("run_generation",
                   [](const ResolvedOperatorDefaults& v) { return v.owner.run_generation; });
  python::bind_class_in_module<OperatorCompletionPlanRecord>(
      module,
      "holoscan.execution",
      "OperatorCompletionPlanRecord",
      "Experimental defaults inspection value; fields may change between releases.")
      .def_prop_ro("operator_id", [](const OperatorCompletionPlanRecord& v) { return v.owner.id; })
      .def_ro("kind", &OperatorCompletionPlanRecord::kind)
      .def_ro("limit", &OperatorCompletionPlanRecord::limit)
      .def_prop_ro("plan_generation",
                   [](const OperatorCompletionPlanRecord& v) { return v.owner.plan_generation; })
      .def_prop_ro("run_generation",
                   [](const OperatorCompletionPlanRecord& v) { return v.owner.run_generation; });
  python::bind_class_in_module<TemporalTriggerPlanRecord>(
      module,
      "holoscan.execution",
      "TemporalTriggerPlanRecord",
      "Experimental defaults inspection value; fields may change between releases.")
      .def_prop_ro("operator_id", [](const TemporalTriggerPlanRecord& v) { return v.owner.id; })
      .def_ro("kind", &TemporalTriggerPlanRecord::kind)
      .def_ro("origin", &TemporalTriggerPlanRecord::origin)
      .def_ro("period_ns", &TemporalTriggerPlanRecord::period_ns)
      .def_ro("bounded_state_capacity", &TemporalTriggerPlanRecord::bounded_state_capacity)
      .def_prop_ro("input",
                   [](const TemporalTriggerPlanRecord& v) { return v.trigger_input.value(); })
      .def_prop_ro("reference_clock",
                   [](const TemporalTriggerPlanRecord& v) { return v.reference_clock.value; })
      .def_prop_ro("trigger_clock",
                   [](const TemporalTriggerPlanRecord& v) { return v.trigger_clock.value; })
      .def_prop_ro("declared_inputs",
                   [](const TemporalTriggerPlanRecord& v) {
                     std::vector<std::uint32_t> r;
                     for (const auto p : v.declared_inputs) {
                       r.push_back(p.value());
                     }
                     return r;
                   })
      .def_prop_ro("plan_generation",
                   [](const TemporalTriggerPlanRecord& v) { return v.owner.plan_generation; })
      .def_prop_ro("run_generation",
                   [](const TemporalTriggerPlanRecord& v) { return v.owner.run_generation; });
  python::bind_class_in_module<ClockPlanRecord>(
      module,
      "holoscan.execution",
      "ClockPlanRecord",
      "Experimental defaults inspection value; fields may change between releases.")
      .def_ro("is_default", &ClockPlanRecord::is_default)
      .def_ro("origin", &ClockPlanRecord::origin)
      .def_ro("shared", &ClockPlanRecord::shared)
      .def_ro("can_read_now", &ClockPlanRecord::can_read_now)
      .def_ro("can_wait_until", &ClockPlanRecord::can_wait_until)
      .def_ro("steady", &ClockPlanRecord::steady)
      .def_ro("independent_progress", &ClockPlanRecord::independent_progress)
      .def_ro("finite_deadline", &ClockPlanRecord::finite_deadline)
      .def_ro("capability_evidence_id", &ClockPlanRecord::capability_evidence_id)
      .def_prop_ro("id", [](const ClockPlanRecord& v) { return v.id.value; })
      .def_prop_ro("name", [](const ClockPlanRecord& v) { return std::string(v.key.name()); })
      .def_prop_ro("graph", [](const ClockPlanRecord& v) { return v.graph.value; });
  python::bind_class_in_module<PoolCapacityContributorRecord>(
      module,
      "holoscan.execution",
      "PoolCapacityContributorRecord",
      "Experimental defaults inspection value; fields may change between releases.")
      .def_ro("pool_id", &PoolCapacityContributorRecord::pool_id)
      .def_ro("contributor_id", &PoolCapacityContributorRecord::contributor_id)
      .def_ro("maximum_distinct_slots", &PoolCapacityContributorRecord::maximum_distinct_slots)
      .def_prop_ro("reasons", [](const PoolCapacityContributorRecord& v) {
        std::vector<std::string> result;
        for (const auto reason : v.reasons) {
          result.emplace_back(tensor_slot_claim_reason_name(reason));
        }
        return result;
      });
  python::bind_class_in_module<ResolvedTensorPoolDefaults>(
      module,
      "holoscan.execution",
      "ResolvedTensorPoolDefaults",
      "Experimental defaults inspection value; fields may change between releases.")
      .def_ro("pool_id", &ResolvedTensorPoolDefaults::pool_id)
      .def_ro("family", &ResolvedTensorPoolDefaults::family)
      .def_ro("max_slot_bytes", &ResolvedTensorPoolDefaults::max_slot_bytes)
      .def_ro("entries", &ResolvedTensorPoolDefaults::entries)
      .def_ro("logical_payload_bytes", &ResolvedTensorPoolDefaults::logical_payload_bytes)
      .def_ro("physical_reserved_bytes", &ResolvedTensorPoolDefaults::physical_reserved_bytes)
      .def_ro("logical_max_byte_span", &ResolvedTensorPoolDefaults::logical_max_byte_span)
      .def_ro("contributors", &ResolvedTensorPoolDefaults::contributors);
  python::bind_enum_in_module<TensorTransferRealization>(
      module,
      "holoscan.execution",
      "TensorTransferRealization",
      "Experimental defaults inspection value; fields may change between releases.")
      .value("INLINE", TensorTransferRealization::kInline)
      .value("COPIED_TO_EXPORTABLE_POOL", TensorTransferRealization::kCopiedToExportablePool)
      .value("ZERO_COPY_EXPORTABLE", TensorTransferRealization::kZeroCopyExportable);
  python::bind_enum_in_module<TensorSourceClass>(
      module,
      "holoscan.execution",
      "TensorSourceClass",
      "Experimental defaults inspection value; fields may change between releases.")
      .value("ORDINARY_HOST_CONTIGUOUS", TensorSourceClass::kOrdinaryHostContiguous)
      .value("ORDINARY_HOST_STRIDED", TensorSourceClass::kOrdinaryHostStrided)
      .value("PINNED_HOST", TensorSourceClass::kPinnedHost)
      .value("CUDA_DEVICE", TensorSourceClass::kCudaDevice)
      .value("CUDA_MANAGED", TensorSourceClass::kCudaManaged)
      .value("IMPORTED_DESCRIPTOR", TensorSourceClass::kImportedDescriptor)
      .value("ALREADY_EXPORTABLE", TensorSourceClass::kAlreadyExportable);
  python::bind_class_in_module<ResolvedTensorTransferDefaults>(
      module,
      "holoscan.execution",
      "ResolvedTensorTransferDefaults",
      "Experimental owning boundary report row; fields may change between releases.")
      .def_ro("topic", &ResolvedTensorTransferDefaults::topic)
      .def_prop_ro("source_class",
                   [](const ResolvedTensorTransferDefaults& v) { return v.plan.source_class; })
      .def_prop_ro("realization",
                   [](const ResolvedTensorTransferDefaults& v) { return v.plan.realization; })
      .def_prop_ro("field_id",
                   [](const ResolvedTensorTransferDefaults& v) { return v.plan.field_id; })
      .def_prop_ro("tensor_index",
                   [](const ResolvedTensorTransferDefaults& v) { return v.plan.tensor_index; })
      .def_prop_ro("evidence_id",
                   [](const ResolvedTensorTransferDefaults& v) { return v.plan.evidence_id; })
      .def_prop_ro("min_logical_bytes",
                   [](const ResolvedTensorTransferDefaults& v) { return v.plan.min_logical_bytes; })
      .def_prop_ro("max_logical_bytes",
                   [](const ResolvedTensorTransferDefaults& v) { return v.plan.max_logical_bytes; })
      .def_prop_ro(
          "requires_inline_record",
          [](const ResolvedTensorTransferDefaults& v) { return v.plan.requires_inline_record; })
      .def_prop_ro("requires_exportable_copy_pool", [](const ResolvedTensorTransferDefaults& v) {
        return v.plan.requires_exportable_copy_pool;
      });
  python::bind_enum_in_module<ConnectionContractStatus>(
      module,
      "holoscan.execution",
      "ConnectionContractStatus",
      "Experimental defaults inspection value; fields may change between releases.")
      .value("PROVED", ConnectionContractStatus::kProved)
      .value("RELAXED", ConnectionContractStatus::kRelaxed)
      .value("AWAITING_LIFECYCLE", ConnectionContractStatus::kAwaitingLifecycle);
  python::bind_enum_in_module<TensorContractValueOrigin>(
      module,
      "holoscan.execution",
      "TensorContractValueOrigin",
      "Authority that supplied one promised Tensor fact.")
      .value("ABSENT", TensorContractValueOrigin::kAbsent)
      .value("AUTHORED", TensorContractValueOrigin::kAuthored)
      .value("DERIVED_EXACT_RANK", TensorContractValueOrigin::kDerivedExactRank)
      .value("DERIVED_MAX_BYTE_SPAN", TensorContractValueOrigin::kDerivedMaxByteSpan)
      .value("DEFAULTED_BOUNDARY", TensorContractValueOrigin::kDefaultedBoundary)
      .value("DERIVED_SHAPE_BOUNDS", TensorContractValueOrigin::kDerivedShapeBounds)
      .value("COMPILER_DERIVED_BYTE_SPAN", TensorContractValueOrigin::kCompilerDerivedByteSpan)
      .value("COMPILER_DERIVED_MEMORY_KIND", TensorContractValueOrigin::kCompilerDerivedMemoryKind)
      .value("PROPAGATED_FROM_INPUT", TensorContractValueOrigin::kPropagatedFromInput)
      .value("APPLICATION_ASSERTION", TensorContractValueOrigin::kApplicationAssertion)
      .value("COMPILER_DERIVED_DTYPE", TensorContractValueOrigin::kCompilerDerivedDtype)
      .value("DERIVED_AXIS_LAYOUT", TensorContractValueOrigin::kDerivedAxisLayout)
      .value("DERIVED_FROM_PARAMETER", TensorContractValueOrigin::kDerivedFromParameter);
  python::bind_class_in_module<ResolvedConnectionContract>(
      module,
      "holoscan.execution",
      "ResolvedConnectionContract",
      "Experimental defaults inspection value; fields may change between releases.")
      .def_ro("source", &ResolvedConnectionContract::source)
      .def_ro("target", &ResolvedConnectionContract::target)
      .def_ro("status", &ResolvedConnectionContract::status)
      .def_ro("stage", &ResolvedConnectionContract::stage)
      .def_ro("facts", &ResolvedConnectionContract::facts);
  python::bind_class_in_module<ResolvedOutputFact>(
      module,
      "holoscan.execution",
      "ResolvedOutputFact",
      "Experimental defaults inspection value; fields may change between releases.")
      .def_ro("port", &ResolvedOutputFact::port)
      .def_ro("field_id", &ResolvedOutputFact::field_id)
      .def_ro("form", &ResolvedOutputFact::form)
      .def_ro("fact", &ResolvedOutputFact::fact)
      .def_ro("value", &ResolvedOutputFact::value)
      .def_ro("origin", &ResolvedOutputFact::origin);
  python::bind_class_in_module<NotReportedFamily>(
      module,
      "holoscan.execution",
      "NotReportedFamily",
      "A family of facts the defaults report leaves out, and why; never missing configuration.")
      .def_ro("family", &NotReportedFamily::family)
      .def_ro("reason", &NotReportedFamily::reason);
  python::bind_class_in_module<ResolvedDefaultsReport>(
      module,
      "holoscan.execution",
      "ResolvedDefaultsReport",
      "Experimental defaults inspection value; fields may change between releases.")
      .def_ro("accepted", &ResolvedDefaultsReport::accepted)
      .def_ro("diagnostics", &ResolvedDefaultsReport::diagnostics)
      .def_ro("operators", &ResolvedDefaultsReport::operators)
      .def_ro("queues", &ResolvedDefaultsReport::queues)
      .def_ro("clocks", &ResolvedDefaultsReport::clocks)
      .def_ro("tensor_pools", &ResolvedDefaultsReport::tensor_pools)
      .def_ro("not_reported", &ResolvedDefaultsReport::not_reported)
      .def_ro("connections", &ResolvedDefaultsReport::connections)
      .def_ro("output_facts", &ResolvedDefaultsReport::output_facts)
      .def_ro("tensor_transfers", &ResolvedDefaultsReport::tensor_transfers)
      .def_prop_ro("digest",
                   [](const ResolvedDefaultsReport& v) {
                     return nb::bytes(reinterpret_cast<const char*>(v.digest.value.data()),
                                      v.digest.value.size());
                   })
      .def("format", &format_resolved_defaults);
  python::bind_functions_in_module(module, "holoscan", [&] {
    module.def(
        "inspect_resolved_defaults",
        [](const ExecutionPlan& plan) {
          auto report = inspect_resolved_defaults(plan);
          if (!report) {
            throw RuntimeError{report.error()};
          }
          return std::move(*report);
        },
        nb::arg("plan"),
        "Explain immutable compile-time defaults without starting a run.");
  });
}

}  // namespace holoscan
