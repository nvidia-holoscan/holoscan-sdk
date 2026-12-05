/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "tensor_fact_derivation.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <holoscan/core/operator_spec.hpp>

#include "../core/memory_kind_validation.hpp"
#include "../core/operator_spec_compiler_access.hpp"
#include "../core/tensor_contract_resolution_internal.hpp"
#include "derivation_replay.hpp"
#include "diagnostic_detail.hpp"
#include "snapshot_lookup.hpp"

#include "core/schema_field_parameter_domain.hpp"

namespace holoscan::detail {
namespace {

using PortMetadata = OperatorSpecCompilerAccess::PortMetadata;

struct FactTokens {
  std::string_view derivation_invalid;
  std::string_view dependency_invalid;
  std::string_view parameter_mutability_invalid;
  std::string_view parameter_type_invalid;
  std::string_view mapping_invalid;
  std::string_view value_invalid;
  std::string_view contract_conflict;
};

// Each derived fact names where its expression, resolved value, and evidence live. The pass below
// is shared; only these traits differ between facts.
struct MemoryKindFact {
  using Target = MemoryKind;
  using Expression = TensorMemoryKindExpression;
  using ExpressionRecord = TensorMemoryKindExpressionRecord;
  using PlanRecord = TensorMemoryKindDerivationPlanRecord;

  static constexpr std::string_view kExpressionMember = "tensor_memory_kind_expression";
  static constexpr std::string_view kFactNoun = "memory kind";
  static constexpr bool kRequiresRuntimePool = true;  ///< It places Runtime-owned storage.
  static constexpr std::string_view kParameterNoun = "memory-kind Parameter";
  static constexpr std::string_view kDirectSource = "exact MemoryKind Parameter";
  static constexpr std::string_view kValidValue = "concrete non-unknown memory kind";
  static constexpr FactTokens kTokens{
      .derivation_invalid = "PHYSICAL_TENSOR_MEMORY_KIND_DERIVATION_INVALID",
      .dependency_invalid = "PHYSICAL_TENSOR_MEMORY_KIND_DEPENDENCY_INVALID",
      .parameter_mutability_invalid = "PHYSICAL_TENSOR_MEMORY_KIND_PARAMETER_MUTABILITY_INVALID",
      .parameter_type_invalid = "PHYSICAL_TENSOR_MEMORY_KIND_PARAMETER_TYPE_INVALID",
      .mapping_invalid = "PHYSICAL_TENSOR_MEMORY_KIND_MAPPING_INVALID",
      .value_invalid = "PHYSICAL_TENSOR_MEMORY_KIND_VALUE_INVALID",
      .contract_conflict = "PHYSICAL_TENSOR_MEMORY_KIND_CONTRACT_CONFLICT",
  };
  static constexpr auto kPortRecord = &PortConfigurationRecord::tensor_memory_kind_expression;
  static constexpr auto kFieldRecord =
      &TensorFieldConfigurationRecord::tensor_memory_kind_expression;
  static constexpr auto kMetadataRecord = &PortMetadata::tensor_memory_kind_expression;
  static constexpr auto kMetadataAuthored = &PortMetadata::authored_tensor_memory_kind_expression;
  static constexpr auto kAuthoredField =
      &AuthoredTensorFieldConfiguration::tensor_memory_kind_expression;
  static constexpr auto kSlot = &TensorRepresentation::memory_kind;
  static constexpr auto kOriginSlot = &TensorContractOrigins::memory_kind;
  static constexpr auto kOrigin = TensorContractValueOrigin::kCompilerDerivedMemoryKind;

  [[nodiscard]] static Target target(const TensorMemoryKindMappingRecord& row) noexcept {
    return row.memory_kind;
  }
  [[nodiscard]] static bool valid(Target value) noexcept {
    return valid_concrete_memory_kind(value);
  }
  [[nodiscard]] static bool valid_direct_domain(const ParamFieldDescriptor& field) noexcept {
    return valid_direct_memory_kind_domain(field);
  }
  [[nodiscard]] static std::optional<Target> direct(const ParamScalarValue& source) noexcept {
    MemoryKind value{MemoryKind::kUnknown};
    return source.try_as(value) ? std::optional{value} : std::nullopt;
  }
  static void set_resolved(PlanRecord& record, Target value) noexcept {
    record.resolved_memory_kind = value;
  }
};

struct DtypeFact {
  using Target = DLDataType;
  using Expression = TensorDtypeExpression;
  using ExpressionRecord = TensorDtypeExpressionRecord;
  using PlanRecord = TensorDtypeDerivationPlanRecord;

  static constexpr std::string_view kExpressionMember = "tensor_dtype_expression";
  static constexpr std::string_view kFactNoun = "element type";
  static constexpr bool kRequiresRuntimePool = false;  ///< A logical fact of any output.
  static constexpr std::string_view kParameterNoun = "element-type Parameter";
  static constexpr std::string_view kDirectSource = "Boolean or enum Parameter";
  static constexpr std::string_view kValidValue = "valid DLPack element type";
  static constexpr FactTokens kTokens{
      .derivation_invalid = "PHYSICAL_TENSOR_DTYPE_DERIVATION_INVALID",
      .dependency_invalid = "PHYSICAL_TENSOR_DTYPE_DEPENDENCY_INVALID",
      .parameter_mutability_invalid = "PHYSICAL_TENSOR_DTYPE_PARAMETER_MUTABILITY_INVALID",
      .parameter_type_invalid = "PHYSICAL_TENSOR_DTYPE_PARAMETER_TYPE_INVALID",
      .mapping_invalid = "PHYSICAL_TENSOR_DTYPE_MAPPING_INVALID",
      .value_invalid = "PHYSICAL_TENSOR_DTYPE_VALUE_INVALID",
      .contract_conflict = "PHYSICAL_TENSOR_DTYPE_CONTRACT_CONFLICT",
  };
  static constexpr auto kPortRecord = &PortConfigurationRecord::tensor_dtype_expression;
  static constexpr auto kFieldRecord = &TensorFieldConfigurationRecord::tensor_dtype_expression;
  static constexpr auto kMetadataRecord = &PortMetadata::tensor_dtype_expression;
  static constexpr auto kMetadataAuthored = &PortMetadata::authored_tensor_dtype_expression;
  static constexpr auto kAuthoredField = &AuthoredTensorFieldConfiguration::tensor_dtype_expression;
  static constexpr auto kSlot = &TensorRepresentation::dtype;
  static constexpr auto kOriginSlot = &TensorContractOrigins::dtype;
  static constexpr auto kOrigin = TensorContractValueOrigin::kCompilerDerivedDtype;

  [[nodiscard]] static Target target(const TensorDtypeMappingRecord& row) noexcept {
    return row.dtype;
  }
  [[nodiscard]] static bool valid(Target value) noexcept {
    return valid_derived_tensor_dtype(value);
  }
  // A DLDataType is not a Parameter scalar, so an element type is always mapped.
  [[nodiscard]] static bool valid_direct_domain(const ParamFieldDescriptor&) noexcept {
    return false;
  }
  [[nodiscard]] static std::optional<Target> direct(const ParamScalarValue&) noexcept {
    return std::nullopt;
  }
  static void set_resolved(PlanRecord& record, Target value) noexcept {
    record.resolved_dtype = value;
  }
};

// Schema enum values use the same Parameter identity, mutability, replay and mapping checks.
// Their resolved evidence lives on the port's field record rather than in Tensor representation.
struct SchemaFieldFact {
  using Target = std::uint64_t;
  using Expression = AuthoredSchemaFieldExpression;
  using ExpressionRecord = SchemaFieldExpressionRecord;
  struct PlanRecord {
    TensorFactDerivationUpdateDisposition update_disposition{
        TensorFactDerivationUpdateDisposition::kFrozenCompileTime};
  };
  static constexpr std::string_view kExpressionMember = "field_constraints";
  static constexpr std::string_view kFactNoun = "schema field values";
  static constexpr bool kRequiresRuntimePool = false;
  static constexpr std::string_view kParameterNoun = "field-value Parameter";
  static constexpr std::string_view kDirectSource = "Boolean or closed-enum Parameter";
  static constexpr std::string_view kValidValue = "nonempty named schema field value set";
  static constexpr FactTokens kTokens{"PHYSICAL_FIELD_DERIVATION_INVALID",
                                      "PHYSICAL_FIELD_DEPENDENCY_INVALID",
                                      "PHYSICAL_FIELD_PARAMETER_MUTABILITY_INVALID",
                                      "PHYSICAL_FIELD_PARAMETER_TYPE_INVALID",
                                      "PHYSICAL_FIELD_MAPPING_INVALID",
                                      "PHYSICAL_FIELD_VALUE_INVALID",
                                      "PHYSICAL_FIELD_CONTRACT_CONFLICT"};
  static Target target(const SchemaFieldMappingRecord& row) noexcept { return row.values; }
  static bool valid(Target values) noexcept { return values != 0U; }
  static bool valid_direct_domain(const ParamFieldDescriptor&) noexcept { return false; }
  static std::optional<Target> direct(const ParamScalarValue&) noexcept { return std::nullopt; }
};

template <typename Fact>
[[nodiscard]] bool states_fact(const TensorContractRecord& contract) {
  if (contract.representation.*Fact::kSlot) {
    return true;
  }
  return std::ranges::any_of(contract.alternatives, [](const auto& form) {
    if (form.representation.*Fact::kSlot) {
      return true;
    }
    if constexpr (std::is_same_v<Fact, DtypeFact>) {
      return form.dtype_count != 0U;
    }
    return false;
  });
}

template <typename Fact>
struct Candidate {
  VertexId owner{};
  PortId output{};
  std::optional<std::uint16_t> field_id;
  std::optional<std::uint16_t> tensor_index;
  OperatorInstanceId operator_id{};
  std::optional<TensorContractRecord> contract;
  const typename Fact::ExpressionRecord* expression{};
  const typename Fact::Expression* authored_expression{};
  std::optional<typename Fact::Expression> owned_authored_expression;
  const void* initial_parameters{};
  const void* parameter_type_token{};
  const ParamSchemaDescriptor* parameter_schema{};

  [[nodiscard]] const typename Fact::Expression* authored() const noexcept {
    return owned_authored_expression ? &*owned_authored_expression : authored_expression;
  }
};

template <typename Fact>
using Candidates = std::vector<Candidate<Fact>>;

struct CandidateKey {
  PortId output{};
  std::optional<std::uint16_t> field_id;
  std::optional<std::uint16_t> tensor_index;

  friend bool operator==(const CandidateKey&, const CandidateKey&) = default;
};

enum class ReplayDisposition : std::uint8_t { kSkip, kReady, kFatal };

[[nodiscard]] auto candidate_key_tuple(const CandidateKey& key) noexcept {
  return std::tuple{key.output.value(), key.field_id, key.tensor_index};
}

[[nodiscard]] bool candidate_key_less(const CandidateKey& left,
                                      const CandidateKey& right) noexcept {
  return candidate_key_tuple(left) < candidate_key_tuple(right);
}

template <typename Fact>
[[nodiscard]] DiagnosticSource source_for(const Candidate<Fact>& candidate) noexcept {
  return DiagnosticSource{.vertex = candidate.owner, .port = candidate.output};
}

template <typename Fact>
[[nodiscard]] std::string expression_pointer(const Candidate<Fact>& candidate) {
  std::string pointer = "/ports/" + std::to_string(candidate.output.value());
  if (candidate.field_id) {
    pointer += "/tensor_fields/" + std::to_string(*candidate.field_id);
  }
  pointer += '/';
  pointer += Fact::kExpressionMember;
  return pointer;
}

template <typename Fact>
void reject(TensorFactDerivationLowering& result, std::string_view token,
            const Candidate<Fact>& candidate, std::string required = {},
            std::string provided = {}) {
  result.diagnostics.push_back(PlanLoweringDiagnostic{
      .token = std::string{token},
      .source = source_for(candidate),
      .json_pointer = expression_pointer(candidate),
      .required = std::move(required),
      .provided = std::move(provided),
  });
  auto& detail = result.diagnostics.back().detail.emplace(DiagnosticDetail{
      .operation = DiagnosticOperation::kCompile, .error = Error{ErrorCode::kSuccess}});
  const auto* expression = candidate.authored();
  if (expression == nullptr || candidate.expression == nullptr) {
    return;
  }
  const auto authored = OperatorSpecCompilerAccess::tensor_fact_expression(*expression);
  if (!authored.parameter || authored.parameter.sensitive()) {
    return;
  }
  append_derivation_context(detail, "parameter_schema", candidate.expression->parameter_schema_id);
  append_derivation_context(detail, "parameter_path", candidate.expression->parameter_path);
  try {
    append_derivation_context(
        detail, "mapping_entries", std::to_string(candidate.expression->mapping.size()));
  } catch (...) {
    detail.truncated = true;
  }
}

[[nodiscard]] PortRecord* find_mutable_port(GraphSnapshotData& snapshot, PortId output) noexcept {
  const auto found =
      std::find_if(snapshot.ports.begin(), snapshot.ports.end(), [&](const auto& port) {
        return port.id.value == output.value();
      });
  return found == snapshot.ports.end() ? nullptr : &*found;
}

[[nodiscard]] const ParameterFieldPlanRecord* find_parameter_owner_field(
    std::span<const ParameterFieldPlanRecord> fields, OperatorInstanceId owner,
    const ParamFieldDescriptor& root) noexcept {
  const auto found = std::find_if(fields.begin(), fields.end(), [&](const auto& field) {
    return field.owner.id == owner && field.field == root.id && field.full_id == root.full_id &&
           field.canonical_name == root.canonical_name && field.logical_type == root.logical_type;
  });
  return found == fields.end() ? nullptr : &*found;
}

// Type tokens are inline variables, so an Operator built in another shared library can carry a
// different token address for the same Params type. Matching type identity is then exact.
template <typename Fact>
[[nodiscard]] bool parameter_type_exactly_equal(const void* authored_token,
                                                const ParamSchemaDescriptor* authored_schema,
                                                const Candidate<Fact>& candidate) noexcept {
  if (authored_token == candidate.parameter_type_token) {
    return true;
  }
  const ParamTypeDescriptor* const authored_type =
      authored_schema == nullptr ? nullptr : authored_schema->local_type;
  const ParamTypeDescriptor* const candidate_type =
      candidate.parameter_schema == nullptr ? nullptr : candidate.parameter_schema->local_type;
  return authored_type != nullptr && candidate_type != nullptr &&
         authored_type->local_type_info != nullptr && candidate_type->local_type_info != nullptr &&
         *authored_type->local_type_info == *candidate_type->local_type_info;
}

template <typename T>
[[nodiscard]] const T* optional_value_pointer(const std::optional<T>& value) noexcept {
  return value ? &*value : nullptr;
}

template <typename Fact>
[[nodiscard]] bool port_derives(const PortRecord& port) noexcept {
  return (port.setup.*Fact::kPortRecord).has_value() ||
         std::any_of(port.setup.tensor_fields.begin(),
                     port.setup.tensor_fields.end(),
                     [](const auto& field) { return (field.*Fact::kFieldRecord).has_value(); });
}

[[nodiscard]] bool port_has_fact_derivation(const PortRecord& port) noexcept {
  return port_derives<MemoryKindFact>(port) || port_derives<DtypeFact>(port) ||
         std::ranges::any_of(port.setup.field_constraints,
                             [](const auto& field) { return field.parameter.has_value(); });
}

template <typename Fact>
[[nodiscard]] bool metadata_derives(const PortMetadata& metadata) noexcept {
  return (metadata.*Fact::kMetadataRecord).has_value() ||
         std::any_of(metadata.tensor_fields.begin(),
                     metadata.tensor_fields.end(),
                     [](const auto& field) { return (field.*Fact::kAuthoredField).has_value(); });
}

[[nodiscard]] std::vector<VertexId> fact_derivation_owners(const GraphSnapshotData& snapshot) {
  std::vector<VertexId> result;
  for (const auto& port : snapshot.ports) {
    if (port_has_fact_derivation(port)) {
      result.push_back(port.owner);
    }
  }
  std::sort(result.begin(), result.end(), [](VertexId left, VertexId right) {
    return left.value < right.value;
  });
  result.erase(std::unique(result.begin(), result.end()), result.end());
  return result;
}

// Name each fact the Operator derives, so a replay failure never blames a fact it does not derive.
[[nodiscard]] std::vector<std::string_view> derivation_invalid_tokens(
    const GraphSnapshotData& snapshot, VertexId vertex) {
  bool memory_kind = false;
  bool dtype = false;
  bool fields = false;
  for (const auto& port : snapshot.ports) {
    if (port.owner == vertex) {
      memory_kind = memory_kind || port_derives<MemoryKindFact>(port);
      dtype = dtype || port_derives<DtypeFact>(port);
      fields = fields || std::ranges::any_of(port.setup.field_constraints, [](const auto& field) {
                 return field.parameter.has_value();
               });
    }
  }
  std::vector<std::string_view> tokens;
  if (memory_kind) {
    tokens.push_back(MemoryKindFact::kTokens.derivation_invalid);
  }
  if (dtype) {
    tokens.push_back(DtypeFact::kTokens.derivation_invalid);
  }
  if (fields)
    tokens.push_back(SchemaFieldFact::kTokens.derivation_invalid);
  return tokens;
}

[[nodiscard]] ReplayDisposition replay_derivation_operator(
    const ExecutableOperatorFactoryRecord& entry, const GraphSnapshotData& snapshot,
    DerivationReplay& replay, TensorFactDerivationLowering& result) {
  // Replay is shared by every derived fact, so one failure is reported for each fact it blocks.
  const auto report = [&](PlanLoweringDiagnostic diagnostic) {
    for (const std::string_view token : derivation_invalid_tokens(snapshot, entry.vertex)) {
      diagnostic.token = std::string{token};
      result.diagnostics.push_back(diagnostic);
    }
  };
  if (!entry.factory || entry.operator_id == 0U || !entry.vertex) {
    report(PlanLoweringDiagnostic{.source = DiagnosticSource{.vertex = entry.vertex}});
    return ReplayDisposition::kSkip;
  }
  DiagnosticCapture capture;
  const auto outcome = replay_derivation(*entry.factory, replay, capture);
  if (outcome == DerivationReplayOutcome::kReady) {
    return ReplayDisposition::kReady;
  }
  if (outcome == DerivationReplayOutcome::kConstructionFailed) {
    PlanLoweringDiagnostic diagnostic{.source = DiagnosticSource{.vertex = entry.vertex}};
    attach_diagnostic_capture(diagnostic.detail, capture, DiagnosticOperation::kConstruct);
    report(std::move(diagnostic));
    return ReplayDisposition::kSkip;
  }
  const Error& declaration_error = OperatorSpecCompilerAccess::declaration_error(*replay.spec);
  PlanLoweringDiagnostic diagnostic{
      .source = DiagnosticSource{.vertex = entry.vertex},
      .required = "successful Operator setup replay",
      .provided = outcome == DerivationReplayOutcome::kSetupThrew ? "setup threw"
                  : declaration_error.message.empty()
                      ? std::to_string(static_cast<std::uint32_t>(declaration_error.code))
                      : declaration_error.message,
  };
  attach_diagnostic_capture(diagnostic.detail, capture, DiagnosticOperation::kSetup);
  report(std::move(diagnostic));
  return ReplayDisposition::kFatal;
}

template <typename Fact>
void append_port_candidate(const ExecutableOperatorFactoryRecord& entry, const PortRecord& output,
                           const PortMetadata& metadata, Candidates<Fact>& candidates,
                           TensorFactDerivationLowering& result) {
  const auto& replayed = metadata.*Fact::kMetadataRecord;
  if (!replayed) {
    return;
  }
  const auto& declared = output.setup.*Fact::kPortRecord;
  if (declared != replayed) {
    result.diagnostics.push_back(PlanLoweringDiagnostic{
        .token = std::string{Fact::kTokens.dependency_invalid},
        .source = DiagnosticSource{.vertex = entry.vertex, .port = PortId{output.id.value}},
    });
    return;
  }
  candidates.push_back(Candidate<Fact>{
      .owner = entry.vertex,
      .output = PortId{output.id.value},
      .operator_id = entry.operator_id,
      .contract = resolve_output_tensor_contract(output.setup.tensor_contract,
                                                 output.graph_override.tensor_contract),
      .expression = optional_value_pointer(declared),
      .authored_expression = metadata.*Fact::kMetadataAuthored,
      .initial_parameters = entry.factory->initial_parameter_value(),
      .parameter_type_token = entry.factory->parameter_type().local_type_token,
      .parameter_schema = entry.factory->parameter_schema(),
  });
}

template <typename Fact>
void append_field_candidates(const ExecutableOperatorFactoryRecord& entry, const PortRecord& output,
                             const PortMetadata& metadata, Candidates<Fact>& candidates,
                             TensorFactDerivationLowering& result) {
  for (const auto& authored_field : metadata.tensor_fields) {
    const auto& replay_field = authored_field.configuration;
    if (!(authored_field.*Fact::kAuthoredField) || !(replay_field.*Fact::kFieldRecord)) {
      continue;
    }
    const TensorFieldConfigurationRecord* graph_field{};
    if (metadata.descriptor_tensor_field_count != 1U || !output.setup.tensor_fields.empty()) {
      const auto found = std::find_if(output.setup.tensor_fields.begin(),
                                      output.setup.tensor_fields.end(),
                                      [&](const auto& field) {
                                        return field.field_id == replay_field.field_id &&
                                               field.tensor_index == replay_field.tensor_index;
                                      });
      if (found != output.setup.tensor_fields.end()) {
        graph_field = &*found;
      }
    }
    const TensorContractRecord* contract =
        graph_field != nullptr ? optional_value_pointer(graph_field->tensor_contract)
                               : optional_value_pointer(output.setup.tensor_contract);
    const std::optional<TensorContractRecord> effective_contract =
        graph_field == nullptr
            ? resolve_output_tensor_contract(output.setup.tensor_contract,
                                             output.graph_override.tensor_contract)
            : (contract != nullptr ? std::optional<TensorContractRecord>{*contract} : std::nullopt);
    const typename Fact::ExpressionRecord* expression =
        graph_field != nullptr ? optional_value_pointer(graph_field->*Fact::kFieldRecord)
                               : optional_value_pointer(output.setup.*Fact::kPortRecord);
    // NOLINTNEXTLINE(bugprone-unchecked-optional-access)
    if (expression == nullptr || *expression != (replay_field.*Fact::kFieldRecord).value()) {
      result.diagnostics.push_back(PlanLoweringDiagnostic{
          .token = std::string{Fact::kTokens.dependency_invalid},
          .source = DiagnosticSource{.vertex = entry.vertex, .port = PortId{output.id.value}},
      });
      continue;
    }
    candidates.push_back(Candidate<Fact>{
        .owner = entry.vertex,
        .output = PortId{output.id.value},
        .field_id = replay_field.field_id,
        .tensor_index = replay_field.tensor_index,
        .operator_id = entry.operator_id,
        .contract = effective_contract,
        .expression = expression,
        .owned_authored_expression = authored_field.*Fact::kAuthoredField,
        .initial_parameters = entry.factory->initial_parameter_value(),
        .parameter_type_token = entry.factory->parameter_type().local_type_token,
        .parameter_schema = entry.factory->parameter_schema(),
    });
  }
}

template <typename Fact>
void collect_candidates(const ExecutableOperatorFactoryRecord& entry,
                        const GraphSnapshotData& snapshot, const OperatorSpec& spec,
                        Candidates<Fact>& candidates, TensorFactDerivationLowering& result) {
  for (std::size_t index = 0U; index < OperatorSpecCompilerAccess::port_count(spec); ++index) {
    const auto metadata = OperatorSpecCompilerAccess::port(spec, index);
    if (metadata.direction != PortDirection::kOutput || !metadata_derives<Fact>(metadata)) {
      continue;
    }
    const PortRecord* output =
        find_owned_port(snapshot, entry.vertex, metadata.direction, metadata.name);
    if (output == nullptr) {
      result.diagnostics.push_back(PlanLoweringDiagnostic{
          .token = std::string{Fact::kTokens.dependency_invalid},
          .source = DiagnosticSource{.vertex = entry.vertex},
      });
      continue;
    }
    append_port_candidate(entry, *output, metadata, candidates, result);
    append_field_candidates(entry, *output, metadata, candidates, result);
  }
}

// Expected, replayed, missing, and duplicate candidate identities are compared in one pass.
template <typename Fact>
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
void validate_candidate_coverage(const GraphSnapshotData& snapshot,
                                 const Candidates<Fact>& candidates,
                                 TensorFactDerivationLowering& result) {
  std::vector<CandidateKey> expected;
  std::vector<CandidateKey> replayed;
  for (const auto& port : snapshot.ports) {
    if (port.setup.*Fact::kPortRecord) {
      expected.push_back(CandidateKey{.output = PortId{port.id.value}});
    }
    for (const auto& field : port.setup.tensor_fields) {
      if (field.*Fact::kFieldRecord) {
        expected.push_back(CandidateKey{
            .output = PortId{port.id.value},
            .field_id = field.field_id,
            .tensor_index = field.tensor_index,
        });
      }
    }
  }
  replayed.reserve(candidates.size());
  for (const auto& candidate : candidates) {
    const PortRecord* const port = find_port(snapshot, GraphPortId{candidate.output.value()});
    const bool collapsed_singular = port != nullptr &&
                                    (port->setup.*Fact::kPortRecord).has_value() &&
                                    port->setup.tensor_fields.empty();
    replayed.push_back(CandidateKey{
        .output = candidate.output,
        .field_id = collapsed_singular ? std::nullopt : candidate.field_id,
        .tensor_index = collapsed_singular ? std::nullopt : candidate.tensor_index,
    });
  }
  std::sort(expected.begin(), expected.end(), candidate_key_less);
  std::sort(replayed.begin(), replayed.end(), candidate_key_less);
  if (expected == replayed) {
    return;
  }
  const auto key_candidate = [&](const CandidateKey& key) {
    const PortRecord* const port = find_port(snapshot, GraphPortId{key.output.value()});
    return Candidate<Fact>{
        .owner = port != nullptr ? port->owner : VertexId{},
        .output = key.output,
        .field_id = key.field_id,
        .tensor_index = key.tensor_index,
    };
  };
  for (const auto& key : expected) {
    const auto matches =
        std::equal_range(replayed.begin(), replayed.end(), key, candidate_key_less);
    if (std::distance(matches.first, matches.second) == 1) {
      continue;
    }
    reject(result,
           Fact::kTokens.derivation_invalid,
           key_candidate(key),
           "exactly one replay candidate");
  }
  for (std::size_t index = 0U; index < replayed.size(); ++index) {
    const auto& key = replayed[index];
    if ((index > 0U && key == replayed[index - 1U]) ||
        std::binary_search(expected.begin(), expected.end(), key, candidate_key_less)) {
      continue;
    }
    reject(result,
           Fact::kTokens.derivation_invalid,
           key_candidate(key),
           "no undeclared replay candidates");
  }
}

template <typename Fact>
[[nodiscard]] bool validate_parameter_field(const Candidate<Fact>& candidate,
                                            const ParamFieldDescriptor& field,
                                            typename Fact::PlanRecord& record,
                                            TensorFactDerivationLowering& result) {
  if (field.mutability != ParamMutability::kCompileTime &&
      field.mutability != ParamMutability::kRecompile) {
    reject(result,
           Fact::kTokens.parameter_mutability_invalid,
           candidate,
           "compile-time or recompile-required",
           candidate.expression->parameter_path);
    return false;
  }
  if (field.sensitivity == ParamSensitivity::kSensitive) {
    reject(result,
           Fact::kTokens.dependency_invalid,
           candidate,
           "non-sensitive " + std::string(Fact::kParameterNoun));
    return false;
  }
  if (field.mutability == ParamMutability::kRecompile) {
    record.update_disposition = TensorFactDerivationUpdateDisposition::kRecompileRequired;
  }
  return true;
}

template <typename Fact>
[[nodiscard]] bool validate_mapping_against_field(
    const Candidate<Fact>& candidate, const ParamFieldDescriptor& field,
    const OperatorSpecCompilerAccess::TensorFactAuthoringView& authored,
    TensorFactDerivationLowering& result) {
  const auto& mapping = candidate.expression->mapping;
  if (authored.form == TensorFactExpressionForm::kDirect) {
    if (authored.parameter.source != TensorFactParameterSource::kExact || !mapping.empty() ||
        !Fact::valid_direct_domain(field)) {
      reject(result,
             Fact::kTokens.parameter_type_invalid,
             candidate,
             std::string(Fact::kDirectSource) + " with a nonempty concrete enum domain");
      return false;
    }
    return true;
  }
  if (authored.form != TensorFactExpressionForm::kMapped || authored.mapping_size == 0U ||
      authored.mapping_size != mapping.size()) {
    reject(result,
           Fact::kTokens.mapping_invalid,
           candidate,
           "complete canonical Boolean or enum mapping");
    return false;
  }
  if (authored.parameter.source == TensorFactParameterSource::kBoolean) {
    const auto covers_boolean_value = [&](bool value) {
      const ParamScalarValue source = ParamScalarValue::from(value);
      return std::any_of(
          mapping.begin(), mapping.end(), [&](const auto& row) { return row.source == source; });
    };
    if (field.logical_type != ParamLogicalType::kBool || mapping.size() != 2U ||
        !covers_boolean_value(false) || !covers_boolean_value(true)) {
      reject(result, Fact::kTokens.parameter_type_invalid, candidate, "Boolean mapping source");
      return false;
    }
    return true;
  }
  if constexpr (std::is_same_v<Fact, SchemaFieldFact>) {
    if (authored.parameter.source == TensorFactParameterSource::kEnum &&
        field.enum_choices.count == 0U && field.constraints.allowed_value_count != 0U) {
      bool complete = mapping.size() == field.constraints.allowed_value_count;
      for (std::size_t index = 0; index < field.constraints.allowed_value_count; ++index) {
        complete = complete && std::ranges::any_of(mapping, [&](const auto& row) {
                     return schema_field_source_matches_allowed(
                         row.source, field.constraints.allowed_values[index]);
                   });
      }
      if (!complete)
        reject(result,
               Fact::kTokens.mapping_invalid,
               candidate,
               "one case per admitted Parameter value");
      return complete;
    }
  }
  if (authored.parameter.source != TensorFactParameterSource::kEnum ||
      field.enum_choices.count == 0U || field.enum_choices.count != mapping.size()) {
    reject(result,
           Fact::kTokens.parameter_type_invalid,
           candidate,
           "schema-declared enum mapping source");
    return false;
  }
  for (std::size_t index = 0U; index < field.enum_choices.count; ++index) {
    const auto& choice = field.enum_choices.values[index];
    if (std::none_of(mapping.begin(), mapping.end(), [&](const auto& row) {
          return row.source == choice.value;
        })) {
      reject(result, Fact::kTokens.mapping_invalid, candidate, "one row per admitted enum value");
      return false;
    }
  }
  return true;
}

template <typename Fact>
[[nodiscard]] std::optional<typename Fact::Target> evaluate_candidate(
    const Candidate<Fact>& candidate, std::span<const ParameterFieldPlanRecord> fields,
    PlanGenerationId plan_generation, typename Fact::PlanRecord& record,
    TensorFactDerivationLowering& result) {
  const typename Fact::Expression* authored_expression = candidate.authored();
  bool invalid_tensor_contract = false;
  if constexpr (!std::is_same_v<Fact, SchemaFieldFact>) {
    invalid_tensor_contract = !candidate.contract ||
                              (Fact::kRequiresRuntimePool &&
                               candidate.contract->storage != TensorOutputStorage::kRuntimePool) ||
                              states_fact<Fact>(*candidate.contract);
  }
  if (invalid_tensor_contract || candidate.expression == nullptr ||
      authored_expression == nullptr || plan_generation == 0U) {
    reject(result,
           Fact::kTokens.contract_conflict,
           candidate,
           std::string(Fact::kRequiresRuntimePool ? "unresolved runtime-pool " : "unresolved ") +
               std::string(Fact::kFactNoun));
    return std::nullopt;
  }
  const auto authored = OperatorSpecCompilerAccess::tensor_fact_expression(*authored_expression);
  const ParamSchemaDescriptor* schema = authored.parameter ? authored.parameter.schema() : nullptr;
  if (!authored.parameter ||
      !parameter_type_exactly_equal(authored.parameter.root_type_token, schema, candidate)) {
    reject(result, Fact::kTokens.dependency_invalid, candidate, "one exact owning Parameter field");
    return std::nullopt;
  }
  const ParamFieldDescriptor* root_field = authored.parameter.root();
  const ParamFieldDescriptor* field = authored.parameter.field();
  if (schema == nullptr || root_field == nullptr || field == nullptr ||
      authored.parameter.path() != candidate.expression->parameter_path ||
      schema->stable_id != candidate.expression->parameter_schema_id ||
      schema->version != candidate.expression->parameter_schema_version ||
      field->id != candidate.expression->parameter_field ||
      field->full_id != candidate.expression->parameter_full_id ||
      find_parameter_owner_field(fields, candidate.operator_id, *root_field) == nullptr) {
    reject(result, Fact::kTokens.dependency_invalid, candidate, "one exact owning Parameter field");
    return std::nullopt;
  }
  if (authored.parameter.sensitive()) {
    reject(result,
           Fact::kTokens.dependency_invalid,
           candidate,
           "non-sensitive " + std::string(Fact::kParameterNoun) + " path");
    return std::nullopt;
  }
  if (!validate_parameter_field(candidate, *field, record, result))
    return std::nullopt;
  if constexpr (std::is_same_v<Fact, SchemaFieldFact>) {
    if (authored_expression->evaluate) {
      const auto value = authored_expression->evaluate(candidate.initial_parameters);
      if (!value || (*value & ~authored_expression->envelope) != 0U) {
        reject(result,
               Fact::kTokens.value_invalid,
               candidate,
               "one value inside the declared field envelope");
        return std::nullopt;
      }
      return value;
    }
  }
  if (!validate_mapping_against_field(candidate, *field, authored, result))
    return std::nullopt;

  ParamScalarValue source;
  if (!authored.parameter.read(candidate.initial_parameters, source) ||
      source.kind == ParamScalarKind::kNone) {
    reject(result, Fact::kTokens.value_invalid, candidate, "one valid generation-zero scalar");
    return std::nullopt;
  }
  if (authored.form == TensorFactExpressionForm::kDirect) {
    const auto value = Fact::direct(source);
    if (!value) {
      reject(result,
             Fact::kTokens.parameter_type_invalid,
             candidate,
             std::string(Fact::kDirectSource));
      return std::nullopt;
    }
    if (!Fact::valid(*value)) {
      reject(result, Fact::kTokens.value_invalid, candidate, std::string(Fact::kValidValue));
      return std::nullopt;
    }
    return value;
  }
  const auto& mapping = candidate.expression->mapping;
  const auto mapped = std::find_if(
      mapping.begin(), mapping.end(), [&](const auto& row) { return row.source == source; });
  if (mapped == mapping.end() || !Fact::valid(Fact::target(*mapped))) {
    reject(result,
           Fact::kTokens.value_invalid,
           candidate,
           "one admitted mapped generation-zero value");
    return std::nullopt;
  }
  return Fact::target(*mapped);
}

template <typename Fact>
[[nodiscard]] bool apply_resolved_fact(GraphSnapshotData& snapshot,
                                       const Candidate<Fact>& candidate,
                                       typename Fact::Target value) {
  PortRecord* output = find_mutable_port(snapshot, candidate.output);
  if (output == nullptr || output->graph_override.*Fact::kPortRecord ||
      (output->graph_override.tensor_contract &&
       states_fact<Fact>(*output->graph_override.tensor_contract))) {
    return false;
  }
  TensorContractRecord* contract{};
  std::optional<TensorRepresentation>* layout{};
  if (candidate.field_id && !output->setup.tensor_fields.empty()) {
    const auto field = std::find_if(output->setup.tensor_fields.begin(),
                                    output->setup.tensor_fields.end(),
                                    [&](const auto& item) {
                                      return item.field_id == candidate.field_id &&
                                             item.tensor_index == candidate.tensor_index;
                                    });
    if (field == output->setup.tensor_fields.end() || !field->tensor_contract) {
      return false;
    }
    contract = &*field->tensor_contract;  // NOLINT(bugprone-unchecked-optional-access)
    layout = &field->tensor_layout;
  } else {
    if (!output->setup.tensor_contract) {
      return false;
    }
    contract = &*output->setup.tensor_contract;
    layout = &output->setup.tensor_layout;
  }
  if (contract->representation.*Fact::kSlot ||
      (Fact::kRequiresRuntimePool && contract->storage != TensorOutputStorage::kRuntimePool)) {
    return false;
  }
  contract->representation.*Fact::kSlot = value;
  for (auto& form : contract->alternatives) {
    if (!(form.representation.*Fact::kSlot)) {
      form.representation.*Fact::kSlot = value;
    }
  }
  contract->origins.*Fact::kOriginSlot = Fact::kOrigin;
  if (!*layout) {
    *layout = TensorRepresentation{};
  }
  (**layout).*Fact::kSlot = value;
  return true;
}

template <typename Fact>
void evaluate_candidates(GraphSnapshotData& snapshot,
                         std::span<const ParameterFieldPlanRecord> parameter_fields,
                         PlanGenerationId plan_generation, const Candidates<Fact>& candidates,
                         std::vector<typename Fact::PlanRecord>& records,
                         TensorFactDerivationLowering& result) {
  for (const auto& candidate : candidates) {
    typename Fact::PlanRecord record{
        .output = candidate.output,
        .field_id = candidate.field_id,
        .tensor_index = candidate.tensor_index,
        .plan_generation = plan_generation,
        .run_generation = 0U,
    };
    const auto value =
        evaluate_candidate(candidate, parameter_fields, plan_generation, record, result);
    if (!value || !apply_resolved_fact(snapshot, candidate, *value)) {
      if (value) {
        reject(result,
               Fact::kTokens.contract_conflict,
               candidate,
               "one unresolved physical contract target");
      }
      continue;
    }
    record.parameter_schema_id = candidate.expression->parameter_schema_id;
    record.parameter_schema_version = candidate.expression->parameter_schema_version;
    record.parameter_field = candidate.expression->parameter_field;
    record.parameter_full_id = candidate.expression->parameter_full_id;
    record.parameter_member_full_ids = candidate.expression->parameter_member_full_ids;
    record.parameter_path = candidate.expression->parameter_path;
    record.form = candidate.expression->form;
    record.mapping = candidate.expression->mapping;
    Fact::set_resolved(record, *value);
    records.push_back(std::move(record));
  }
  std::sort(records.begin(), records.end(), [](const auto& left, const auto& right) {
    return std::tuple{left.output.value(), left.field_id, left.tensor_index} <
           std::tuple{right.output.value(), right.field_id, right.tensor_index};
  });
}

void collect_schema_field_candidates(const ExecutableOperatorFactoryRecord& entry,
                                     const GraphSnapshotData& snapshot, const OperatorSpec& spec,
                                     Candidates<SchemaFieldFact>& candidates,
                                     TensorFactDerivationLowering& result) {
  for (std::size_t index = 0U; index < OperatorSpecCompilerAccess::port_count(spec); ++index) {
    const auto metadata = OperatorSpecCompilerAccess::port(spec, index);
    if (metadata.direction != PortDirection::kOutput)
      continue;
    const auto* output = find_owned_port(snapshot, entry.vertex, metadata.direction, metadata.name);
    for (const auto& authored : metadata.field_constraints) {
      if (!authored.expression)
        continue;
      const auto* declared =
          output == nullptr ? nullptr : [&]() -> const SchemaFieldConstraintRecord* {
        const auto found = std::ranges::find(output->setup.field_constraints,
                                             authored.record.field_id,
                                             &SchemaFieldConstraintRecord::field_id);
        return found != output->setup.field_constraints.end() ? &*found : nullptr;
      }();
      if (declared == nullptr || !declared->parameter ||
          declared->parameter != authored.record.parameter ||
          declared->parameter_projector != authored.record.parameter_projector ||
          declared->parameter_fallback_input != authored.record.parameter_fallback_input ||
          declared->values != authored.record.values) {
        result.diagnostics.push_back(PlanLoweringDiagnostic{
            .token = std::string{SchemaFieldFact::kTokens.dependency_invalid},
            .source = DiagnosticSource{.vertex = entry.vertex}});
        continue;
      }
      candidates.push_back(Candidate<SchemaFieldFact>{
          .owner = entry.vertex,
          .output = PortId{output->id.value},
          .field_id = declared->field_id,
          .operator_id = entry.operator_id,
          .expression = &*declared->parameter,
          .owned_authored_expression = authored.expression,
          .initial_parameters = entry.factory->initial_parameter_value(),
          .parameter_type_token = entry.factory->parameter_type().local_type_token,
          .parameter_schema = entry.factory->parameter_schema()});
    }
  }
}

void evaluate_schema_fields(GraphSnapshotData& snapshot,
                            std::span<const ParameterFieldPlanRecord> parameter_fields,
                            PlanGenerationId generation,
                            const Candidates<SchemaFieldFact>& candidates,
                            TensorFactDerivationLowering& result) {
  // Every declaration needs exactly one replay candidate, including an operator whose replay
  // silently drops a previously declared expression.
  for (const auto& port : snapshot.ports) {
    for (const auto& field : port.setup.field_constraints) {
      if (!field.parameter)
        continue;
      if (std::ranges::count_if(candidates, [&](const auto& candidate) {
            return candidate.output.value() == port.id.value &&
                   candidate.field_id == field.field_id;
          }) != 1) {
        reject(
            result,
            SchemaFieldFact::kTokens.derivation_invalid,
            Candidate<SchemaFieldFact>{
                .owner = port.owner, .output = PortId{port.id.value}, .field_id = field.field_id},
            "exactly one replay candidate");
      }
    }
  }
  std::vector<std::pair<std::string, TensorByteSpanProjectorIdentity>> projectors;
  for (const auto& candidate : candidates) {
    const auto* authored = candidate.authored();
    if (authored != nullptr && authored->evaluate) {
      const auto existing = std::ranges::find(
          projectors, authored->projector, &decltype(projectors)::value_type::first);
      if (existing != projectors.end() &&
          !same_tensor_byte_span_projector(existing->second, authored->implementation)) {
        reject(result,
               SchemaFieldFact::kTokens.derivation_invalid,
               candidate,
               "one typed projector implementation per stable identity");
        continue;
      }
      if (existing == projectors.end())
        projectors.emplace_back(authored->projector, authored->implementation);
    }
    SchemaFieldFact::PlanRecord record;
    const auto value = evaluate_candidate(candidate, parameter_fields, generation, record, result);
    if (!value)
      continue;
    auto* output = find_mutable_port(snapshot, candidate.output);
    if (output == nullptr)
      continue;
    const auto field = std::ranges::find(output->setup.field_constraints,
                                         *candidate.field_id,
                                         &SchemaFieldConstraintRecord::field_id);
    if (field == output->setup.field_constraints.end())
      continue;
    const auto asserted = std::ranges::find(output->graph_override.field_constraints,
                                            *candidate.field_id,
                                            &SchemaFieldConstraintRecord::field_id);
    if (asserted != output->graph_override.field_constraints.end() && *value != 0U &&
        (asserted->values & ~*value) != 0U) {
      reject(result,
             SchemaFieldFact::kTokens.contract_conflict,
             candidate,
             "application assertion inside the Parameter-derived field value set");
      continue;
    }
    field->values = *value;
    field->origin = TensorContractValueOrigin::kDerivedFromParameter;
  }
  // A null structured projection leaves the field open, never a vacuous promise of no values.
  for (auto& port : snapshot.ports) {
    std::erase_if(port.setup.field_constraints,
                  [](const auto& field) { return field.parameter && field.values == 0U; });
  }
}

}  // namespace

bool has_tensor_fact_derivations(const GraphSnapshotData& snapshot) noexcept {
  return std::any_of(snapshot.ports.begin(), snapshot.ports.end(), port_has_fact_derivation);
}

TensorFactDerivationLowering lower_tensor_fact_derivations(
    const ExecutableFactoryInventory& factories, GraphSnapshotData& snapshot,
    PlanGenerationId plan_generation, std::span<const ParameterFieldPlanRecord> parameter_fields) {
  TensorFactDerivationLowering result;
  std::vector<DerivationReplay> replay_storage;
  Candidates<MemoryKindFact> memory_kinds;
  Candidates<DtypeFact> dtypes;
  Candidates<SchemaFieldFact> fields;
  const std::vector<VertexId> owners = fact_derivation_owners(snapshot);
  replay_storage.reserve(factories.operators.size());
  for (const auto& entry : factories.operators) {
    if (!std::binary_search(
            owners.begin(), owners.end(), entry.vertex, [](VertexId left, VertexId right) {
              return left.value < right.value;
            })) {
      continue;
    }
    DerivationReplay replay;
    const ReplayDisposition disposition =
        replay_derivation_operator(entry, snapshot, replay, result);
    if (disposition == ReplayDisposition::kSkip) {
      continue;
    }
    if (disposition == ReplayDisposition::kFatal) {
      return result;
    }
    collect_candidates(entry, snapshot, *replay.spec, memory_kinds, result);
    collect_candidates(entry, snapshot, *replay.spec, dtypes, result);
    collect_schema_field_candidates(entry, snapshot, *replay.spec, fields, result);
    replay_storage.push_back(std::move(replay));
  }
  validate_candidate_coverage(snapshot, memory_kinds, result);
  validate_candidate_coverage(snapshot, dtypes, result);
  evaluate_candidates(
      snapshot, parameter_fields, plan_generation, memory_kinds, result.memory_kinds, result);
  evaluate_candidates(snapshot, parameter_fields, plan_generation, dtypes, result.dtypes, result);
  evaluate_schema_fields(snapshot, parameter_fields, plan_generation, fields, result);
  return result;
}

}  // namespace holoscan::detail
