/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <typeinfo>
#include <utility>
#include <vector>

#include <holoscan/core/operator_spec.hpp>

#include <holoscan/core/readiness_source.hpp>
#include "memory_kind_validation.hpp"
#include "resource_binding_internal.hpp"

#include "core/schema_field_parameter_domain.hpp"

namespace holoscan::detail {

/// @brief Expose immutable setup metadata to the cold Graph/compiler path.
///
/// This header is not installed. Returned string views remain valid only while
/// the source `OperatorSpec` lives; Graph immediately copies every value into
/// owned authoring storage.
class OperatorSpecCompilerAccess {
 public:
  struct PortMetadata {
    const void* declaration{};
    const void* local_type_token{};
    const RuntimePortTypeOps* runtime_type_ops{};
    std::uint64_t serialized_payload_capacity_bytes{};
    const TensorByteSpanExpression* authored_tensor_byte_span_expression{};
    const TensorMemoryKindExpression* authored_tensor_memory_kind_expression{};
    const TensorDtypeExpression* authored_tensor_dtype_expression{};
    const InputBase* follows_input_declaration{};
    std::string_view preservation_requested_input;  ///< Declared input, even for a schema mismatch.
    std::string_view preservation_input_schema;     ///< Borrowed canonical schema name for errors.
    std::string_view preserves_input_name;   ///< Same-Operator input supplying preserved facts.
    bool preserve_unstated_tensor_facts{};   ///< Also forward facts the output leaves undeclared.
    std::uint32_t preserved_tensor_facts{};  ///< TensorFact flags; nonzero with an unknown input
                                             ///< name when the declaration is not an input.
    std::vector<TensorAxisLayoutMapping> preserved_axis_layouts;  ///< Ascending input layout.
    /// Enum field requirements on an input or promises on an output, in authored order.
    std::vector<AuthoredSchemaFieldConstraint> field_constraints;
    std::vector<AuthoredSchemaFieldPreservation>
        preserved_fields;                           ///< Output-only, authored order.
    AuthoredLifecycleTensorFacts lifecycle_tensor;  ///< Facts bound during a lifecycle stage.
    std::string_view name;
    std::string_view diagnostic_alias;
    std::optional<TensorPoolBounds> tensor_allocation;
    std::vector<AuthoredTensorFieldConfiguration> tensor_fields;
    std::optional<Rate> nominal_rate;
    std::optional<Rate> expected_rate;
    std::optional<Rate> max_nominal_rate;
    std::optional<TensorByteSpanExpressionRecord> tensor_byte_span_expression;
    std::optional<TensorMemoryKindExpressionRecord> tensor_memory_kind_expression;
    std::optional<TensorDtypeExpressionRecord> tensor_dtype_expression;
    Error tensor_contract_error{ErrorCode::kSuccess};
    bool preserve_unstated_fields{};
    const void* preserved_field_schema_type{};
    Error field_constraint_error{ErrorCode::kSuccess};
    Error rate_error{ErrorCode::kSuccess};
    std::optional<PayloadOptionsRecord> payload_options;
    std::optional<TensorContractRecord> tensor_contract;
    PayloadIdentityRecord payload_identity;
    std::uint32_t max_emits_per_compute{1};
    std::uint32_t late_joiner_history_depth{};
    std::optional<std::uint32_t> queue_depth;
    std::optional<RateRatio> follows_ratio;
    std::optional<TensorRepresentation> tensor_layout;
    std::uint16_t descriptor_tensor_field_count{};
    std::optional<std::uint16_t> descriptor_tensor_field_id;
    PortDirection direction{PortDirection::kInput};
    bool tensor{};
    bool accepts_projected_tensor{};
    bool optional{};
    PortRateKind rate_kind{PortRateKind::kUnspecified};
    std::optional<MemoryConversionPolicy> memory_conversion;
    std::optional<LifecycleStage> lifecycle_binding_stage;
    const std::type_info* local_type_info{};
  };

  struct SourceMetadata {
    const void* declaration{};
    std::string_view name;
    ReadinessSourceKind kind{ReadinessSourceKind::kReadable};
    std::uint32_t capacity{1};
    std::uint32_t sender_reference_capacity{};
    ClockKey clock;
    ReadinessBindingDeclaration binding;
  };

  struct LifecycleCallbackMetadata {
    LifecycleStage stage{LifecycleStage::kConfigure};
    bool required{};
    LifecycleMethodId method{};
    const void* declaring_type_token{};
  };

  enum class LifecycleFactKind : std::uint8_t {
    kProduces,
    kRequires,
  };

  struct LifecycleFactMetadata {
    LifecycleStage stage{LifecycleStage::kConfigure};
    LifecycleFactKind kind{LifecycleFactKind::kProduces};
    std::string_view stable_name;
  };

  [[nodiscard]] static const Error& declaration_error(const OperatorSpec& spec) noexcept {
    return spec.declaration_error_;
  }

  [[nodiscard]] static bool cuda_graph_capture_eligible(const OperatorSpec& spec) noexcept {
    return spec.cuda_graph_capture_eligible_;
  }

  [[nodiscard]] static std::size_t port_count(const OperatorSpec& spec) noexcept {
    return spec.ports_.size();
  }

 private:
  static void normalize_port_byte_span_expression(
      const OperatorSpec& spec, const std::optional<TensorByteSpanExpression>& expression,
      PortMetadata& result) {
    if (!expression) {
      return;
    }
    result.authored_tensor_byte_span_expression = &*expression;
    auto normalized = normalize_tensor_byte_span_expression(spec, *expression);
    if (normalized) {
      result.tensor_byte_span_expression = std::move(*normalized);
    } else if (result.tensor_contract_error.code == ErrorCode::kSuccess) {
      result.tensor_contract_error = std::move(normalized.error());
    }
  }

  static void normalize_port_fact_expressions(
      const std::optional<TensorMemoryKindExpression>& memory_kind,
      const std::optional<TensorDtypeExpression>& dtype, PortMetadata& result) {
    const auto record_error = [&](Error error) {
      if (result.tensor_contract_error.code == ErrorCode::kSuccess) {
        result.tensor_contract_error = std::move(error);
      }
    };
    if (memory_kind) {
      result.authored_tensor_memory_kind_expression = &*memory_kind;
      auto normalized = normalize_tensor_memory_kind_expression(*memory_kind);
      if (normalized) {
        result.tensor_memory_kind_expression = std::move(*normalized);
      } else {
        record_error(std::move(normalized.error()));
      }
    }
    if (dtype) {
      result.authored_tensor_dtype_expression = &*dtype;
      auto normalized = normalize_tensor_dtype_expression(*dtype);
      if (normalized) {
        result.tensor_dtype_expression = std::move(*normalized);
      } else {
        record_error(std::move(normalized.error()));
      }
    }
  }

  static void normalize_field_byte_span_expressions(const OperatorSpec& spec,
                                                    PortMetadata& result) {
    if (result.direction != PortDirection::kOutput) {
      return;
    }
    for (auto& field : result.tensor_fields) {
      if (!field.tensor_byte_span_expression) {
        continue;
      }
      auto normalized =
          normalize_tensor_byte_span_expression(spec, *field.tensor_byte_span_expression);
      if (normalized) {
        field.configuration.tensor_byte_span_expression = std::move(*normalized);
      } else if (result.tensor_contract_error.code == ErrorCode::kSuccess) {
        result.tensor_contract_error =
            tensor_field_contract_error(std::move(normalized.error()), field.configuration);
      }
    }
  }

  static void normalize_field_fact_expressions(PortMetadata& result) {
    if (result.direction != PortDirection::kOutput) {
      return;
    }
    const auto record_error = [&](Error error, const TensorFieldConfigurationRecord& field) {
      if (result.tensor_contract_error.code == ErrorCode::kSuccess) {
        result.tensor_contract_error = tensor_field_contract_error(std::move(error), field);
      }
    };
    for (auto& field : result.tensor_fields) {
      if (field.tensor_memory_kind_expression) {
        auto normalized =
            normalize_tensor_memory_kind_expression(*field.tensor_memory_kind_expression);
        if (normalized) {
          field.configuration.tensor_memory_kind_expression = std::move(*normalized);
        } else {
          record_error(std::move(normalized.error()), field.configuration);
        }
      }
      if (field.tensor_dtype_expression) {
        auto normalized = normalize_tensor_dtype_expression(*field.tensor_dtype_expression);
        if (normalized) {
          field.configuration.tensor_dtype_expression = std::move(*normalized);
        } else {
          record_error(std::move(normalized.error()), field.configuration);
        }
      }
    }
  }

 public:
  [[nodiscard]] static PortMetadata port(const OperatorSpec& spec, std::size_t index) {
    const auto& record = spec.ports_.at(index);
    PortMetadata result{
        .declaration = record.declaration,
        .local_type_token = record.local_type_token,
        .runtime_type_ops = record.runtime_type_ops,
        .serialized_payload_capacity_bytes =
            record.payload_identity.kind == PayloadIdentityKind::kSchema &&
                    record.runtime_type_ops != nullptr
                ? static_cast<std::uint64_t>(record.runtime_type_ops->wire_capacity)
                : 0U,
        .name = record.name,
        .payload_identity = record.payload_identity,
        .direction = record.direction,
        .tensor = record.tensor,
        .local_type_info = record.local_type_info,
    };
    if (record.direction == PortDirection::kInput) {
      const auto& builder = spec.input_builders_.at(record.builder_index);
      result.queue_depth = builder.queue_depth_;
      result.optional = builder.optional_;
      result.rate_kind = builder.rate_.kind;
      result.expected_rate = builder.rate_.expected_rate;
      result.rate_error = builder.rate_.error;
      if (result.rate_error.code != ErrorCode::kSuccess) {
        result.rate_error.message.assign(builder.rate_.error_token);
      }
      result.diagnostic_alias = builder.diagnostic_alias_;
      result.tensor_layout = builder.tensor_layout_;
      result.memory_conversion = builder.memory_conversion_;
      result.payload_options = builder.payload_options_;
      result.tensor_contract = builder.tensor_contract_;
      result.tensor_contract_error = builder.tensor_contract_error_;
      result.descriptor_tensor_field_count = builder.descriptor_tensor_field_count_;
      result.accepts_projected_tensor = builder.accepts_projected_tensor_;
      result.tensor_fields = builder.tensor_fields_;
      result.field_constraints = builder.field_constraints_;
      result.lifecycle_tensor = builder.lifecycle_tensor_;
    } else if (record.tensor) {
      const auto& builder = spec.tensor_output_builders_.at(record.builder_index);
      result.rate_kind = builder.rate_.kind;
      result.nominal_rate = builder.rate_.nominal_rate;
      result.follows_input_declaration = builder.rate_.follows_input;
      result.follows_ratio = builder.rate_.follows_ratio;
      result.lifecycle_binding_stage = builder.rate_.lifecycle_binding_stage;
      result.max_nominal_rate = builder.rate_.max_nominal_rate;
      result.rate_error = builder.rate_.error;
      if (result.rate_error.code != ErrorCode::kSuccess) {
        result.rate_error.message.assign(builder.rate_.error_token);
      }
      result.max_emits_per_compute = builder.max_emits_per_compute_;
      result.late_joiner_history_depth = builder.late_joiner_history_depth_;
      result.diagnostic_alias = builder.diagnostic_alias_;
      result.tensor_layout = builder.tensor_layout_;
      result.payload_options = builder.payload_options_;
      result.tensor_contract = builder.tensor_contract_;
      result.tensor_contract_error = builder.tensor_contract_error_;
      normalize_port_byte_span_expression(spec, builder.tensor_byte_span_expression_, result);
      normalize_port_fact_expressions(
          builder.tensor_memory_kind_expression_, builder.tensor_dtype_expression_, result);
      if (builder.has_tensor_allocation_)
        result.tensor_allocation = builder.tensor_allocation_;
      result.descriptor_tensor_field_count = builder.descriptor_tensor_field_count_;
      result.descriptor_tensor_field_id = builder.descriptor_tensor_field_id_;
      result.tensor_fields = builder.tensor_fields_;
      result.field_constraints = builder.field_constraints_;
      result.preserved_fields = builder.preserved_fields_;
      result.preserve_unstated_fields = builder.preserve_unstated_fields_;
      result.preserved_field_schema_type = builder.preserved_field_schema_type_;
      // Expand defaults independently of call order. Explicit maps and non-nullable promises win.
      std::vector<AuthoredSchemaFieldPreservation> effective;
      for (auto& candidate : result.preserved_fields) {
        if (candidate.default_selection) {
          const auto id = candidate.record.field_id;
          const bool explicit_map = std::ranges::any_of(
              builder.preserved_fields_,
              [&](const auto& p) { return p.record.field_id == id && !p.default_selection; });
          const auto own = std::ranges::find_if(
              result.field_constraints, [&](const auto& p) { return p.record.field_id == id; });
          const bool supplied = own != result.field_constraints.end() &&
                                (!own->expression || !own->expression->evaluate);
          const bool repeated = std::ranges::any_of(effective, [&](const auto& p) {
            return p.record.field_id == id && p.default_selection;
          });
          if (explicit_map || supplied || repeated)
            continue;
        }
        effective.push_back(std::move(candidate));
      }
      result.preserved_fields = std::move(effective);
      result.lifecycle_tensor = builder.lifecycle_tensor_;
      if (builder.preserves_input_ != nullptr) {
        result.preserved_tensor_facts = builder.preserved_tensor_facts_;
        result.preserve_unstated_tensor_facts = builder.preserve_unstated_tensor_facts_;
        result.preserved_axis_layouts = builder.preserved_axis_layouts_;
        for (const auto& candidate : spec.ports_) {
          if (candidate.declaration == builder.preserves_input_ &&
              candidate.direction == PortDirection::kInput) {
            result.preservation_requested_input = candidate.name;
            result.preservation_input_schema =
                candidate.payload_identity.schema
                    ? candidate.payload_identity.schema->canonical_name
                    : std::string_view{"<non-schema>"};
            if (std::ranges::all_of(builder.preserved_fields_, [&](const auto& field) {
                  return field.schema_type_token == candidate.local_type_token;
                }))
              result.preserves_input_name = candidate.name;
            break;
          }
        }
      }
    } else {
      const auto& builder = spec.output_builders_.at(record.builder_index);
      result.rate_kind = builder.rate_.kind;
      result.nominal_rate = builder.rate_.nominal_rate;
      result.follows_input_declaration = builder.rate_.follows_input;
      result.follows_ratio = builder.rate_.follows_ratio;
      result.lifecycle_binding_stage = builder.rate_.lifecycle_binding_stage;
      result.max_nominal_rate = builder.rate_.max_nominal_rate;
      result.rate_error = builder.rate_.error;
      if (result.rate_error.code != ErrorCode::kSuccess) {
        result.rate_error.message.assign(builder.rate_.error_token);
      }
      result.max_emits_per_compute = builder.max_emits_per_compute_;
      result.late_joiner_history_depth = builder.late_joiner_history_depth_;
      result.diagnostic_alias = builder.diagnostic_alias_;
      result.tensor_layout = builder.tensor_layout_;
      result.payload_options = builder.payload_options_;
      result.tensor_contract = builder.tensor_contract_;
      result.tensor_contract_error = builder.tensor_contract_error_;
    }
    normalize_field_byte_span_expressions(spec, result);
    normalize_field_fact_expressions(result);
    for (auto& constraint : result.field_constraints) {
      if (!constraint.expression)
        continue;
      const auto& expression = *constraint.expression;
      const auto valid = [&](const auto& row) -> std::optional<SchemaFieldMappingRecord> {
        return row.values != 0U && (row.values & ~expression.envelope) == 0U ? std::optional{row}
                                                                             : std::nullopt;
      };
      auto normalized = normalize_tensor_fact_expression<SchemaFieldExpressionRecord>(
          TensorFactExpressionInvalidReason::kNone,
          TensorFactExpressionForm::kMapped,
          expression.parameter,
          std::span<const SchemaFieldMappingRecord>{expression.cases},
          nullptr,
          valid,
          "GRAPH_FIELD_DERIVATION_INVALID",
          "GRAPH_FIELD_MAPPING_INVALID",
          true);
      if (expression.evaluate) {
        const auto& dep = expression.parameter;
        if (dep && expression.implementation && dep.schema() != nullptr && dep.field() != nullptr &&
            !dep.sensitive() && !expression.projector.empty() &&
            expression.projector.size() <= kMaximumTensorByteSpanProjectionIdBytes &&
            valid_schema_text(expression.projector)) {
          normalized = SchemaFieldExpressionRecord{
              .form = TensorFactExpressionForm::kMapped,
              .parameter_field = dep.field()->id,
              .parameter_full_id = dep.field()->full_id,
              .parameter_member_full_ids = dep.path_full_ids(),
              .parameter_path = dep.path(),
              .parameter_schema_id = std::string{dep.schema()->stable_id},
              .parameter_schema_version = dep.schema()->version};
        } else {
          normalized =
              make_unexpected(Error{ErrorCode::kInvalidArgument, "GRAPH_FIELD_DERIVATION_INVALID"});
        }
      }
      if (!normalized || result.direction != PortDirection::kOutput) {
        result.field_constraint_error =
            normalized ? Error{ErrorCode::kInvalidArgument, "GRAPH_FIELD_DERIVATION_INVALID"}
                       : normalized.error();
        const auto& dependency = expression.parameter;
        const bool mapping_invalid =
            result.field_constraint_error.message == "GRAPH_FIELD_MAPPING_INVALID";
        result.field_constraint_error.message +=
            " port=" + std::string(result.name) + " field=" + constraint.record.field_name +
            " parameter=" + (dependency ? dependency.path() : "<invalid>") + "; " +
            (mapping_invalid
                 ? schema_field_mapping_problem(dependency, expression.cases, expression.envelope)
                 : "declare a nonsensitive output Parameter source with a valid mapping or "
                   "projector");
        constraint.valid = false;
      } else {
        constraint.record.parameter = std::move(*normalized);
        constraint.record.parameter_projector = expression.projector;
        if (std::ranges::any_of(result.preserved_fields, [&](const auto& preserved) {
              return preserved.record.field_id == constraint.record.field_id &&
                     preserved.record.only_if_unstated;
            }))
          constraint.record.parameter_fallback_input = std::string{result.preserves_input_name};
      }
    }
    const bool shared_tensor_contract =
        result.tensor_contract ||
        std::any_of(
            result.tensor_fields.begin(), result.tensor_fields.end(), [](const auto& field) {
              return field.configuration.tensor_contract.has_value();
            });
    if (result.direction == PortDirection::kOutput && shared_tensor_contract &&
        result.payload_options && !result.payload_options->schema &&
        result.payload_identity.schema) {
      result.payload_options->schema = result.payload_identity.schema;
    }
    return result;
  }

 private:
  [[nodiscard]] static expected<TensorByteSpanExpressionRecord, Error>
  normalize_tensor_byte_span_expression(const OperatorSpec& spec,
                                        const TensorByteSpanExpression& expression) {
    if (expression.invalid_reason_ == TensorByteSpanExpressionInvalidReason::kProjectionInvalid) {
      return make_unexpected(
          Error{ErrorCode::kInvalidArgument, "GRAPH_TENSOR_BYTE_SPAN_PROJECTION_INVALID"});
    }
    if (expression.invalid_reason_ != TensorByteSpanExpressionInvalidReason::kNone ||
        expression.nodes_.empty() ||
        expression.nodes_.size() > kMaximumTensorByteSpanExpressionNodes) {
      return make_unexpected(
          Error{ErrorCode::kInvalidArgument, "GRAPH_TENSOR_BYTE_SPAN_DERIVATION_INVALID"});
    }
    TensorByteSpanExpressionRecord result;
    result.nodes.reserve(expression.nodes_.size());
    ParameterDependencies parameters;
    std::vector<std::string> inputs;
    std::vector<std::pair<std::string, TensorByteSpanProjectorIdentity>> projectors;
    for (std::size_t index = 0U; index < expression.nodes_.size(); ++index) {
      auto normalized = normalize_tensor_byte_span_node(
          spec, expression.nodes_[index], index, parameters, inputs, projectors);
      if (!normalized) {
        return make_unexpected(std::move(normalized.error()));
      }
      result.nodes.push_back(std::move(*normalized));
    }
    if (parameters.size() + inputs.size() > kMaximumTensorByteSpanExpressionDependencies) {
      return make_unexpected(
          Error{ErrorCode::kInvalidArgument, "GRAPH_TENSOR_BYTE_SPAN_DERIVATION_INVALID"});
    }
    return result;
  }

  [[nodiscard]] static bool scalar_less(ParamScalarValue left, ParamScalarValue right) noexcept {
    return std::tuple{left.kind, left.bit_width, left.raw_bits} <
           std::tuple{right.kind, right.bit_width, right.raw_bits};
  }

  // Normalizes one Parameter-derived fact expression into its pointer-free Graph record. The
  // mapping is canonically source-ordered and must cover the Parameter's whole domain: both Boolean
  // values, or every schema-declared enum value.
  template <typename Record, typename Case, typename MakeRow>
  // One closed validation sequence shared by every derived fact.
  // NOLINTNEXTLINE(readability-function-cognitive-complexity)
  [[nodiscard]] static expected<Record, Error> normalize_tensor_fact_expression(
      TensorFactExpressionInvalidReason invalid_reason, TensorFactExpressionForm form,
      const TensorFactParameterDependency& parameter, std::span<const Case> cases,
      bool (*valid_direct_domain)(const ParamFieldDescriptor&), MakeRow make_row,
      std::string_view derivation_token, std::string_view mapping_token,
      bool allow_closed_scalar_domain = false) {
    const auto invalid_derivation = [&] {
      return make_unexpected(Error{ErrorCode::kInvalidArgument, std::string{derivation_token}});
    };
    const auto invalid_mapping = [&] {
      return make_unexpected(Error{ErrorCode::kInvalidArgument, std::string{mapping_token}});
    };
    if (invalid_reason != TensorFactExpressionInvalidReason::kNone || !parameter) {
      return invalid_derivation();
    }
    const ParamSchemaDescriptor* schema = parameter.schema();
    const ParamFieldDescriptor* field = parameter.field();
    std::vector<ParamSchemaHash> member_full_ids = parameter.path_full_ids();
    const std::string path = parameter.path();
    if (schema == nullptr || field == nullptr || field->id == 0U || member_full_ids.empty() ||
        member_full_ids.back() != field->full_id || path.empty()) {
      return invalid_derivation();
    }
    Record result{
        .form = form,
        .parameter_field = field->id,
        .parameter_full_id = field->full_id,
        .parameter_member_full_ids = std::move(member_full_ids),
        .parameter_path = path,
        .parameter_schema_id = std::string(schema->stable_id),
        .parameter_schema_version = schema->version,
    };
    if (form == TensorFactExpressionForm::kDirect) {
      if (parameter.source != TensorFactParameterSource::kExact || !cases.empty() ||
          valid_direct_domain == nullptr || !valid_direct_domain(*field)) {
        return invalid_derivation();
      }
      return result;
    }
    if (form != TensorFactExpressionForm::kMapped || cases.empty() ||
        cases.size() > kMaximumTensorFactMappingCases) {
      return invalid_mapping();
    }
    result.mapping.reserve(cases.size());
    for (const auto& item : cases) {
      auto row = make_row(item);
      if (item.source.kind == ParamScalarKind::kNone || !row) {
        return invalid_mapping();
      }
      result.mapping.push_back(std::move(*row));
    }
    std::sort(
        result.mapping.begin(), result.mapping.end(), [](const auto& left, const auto& right) {
          return scalar_less(left.source, right.source);
        });
    if (std::adjacent_find(
            result.mapping.begin(), result.mapping.end(), [](const auto& left, const auto& right) {
              return left.source == right.source;
            }) != result.mapping.end()) {
      return invalid_mapping();
    }

    if (parameter.source == TensorFactParameterSource::kBoolean) {
      const ParamScalarValue false_value = ParamScalarValue::from(false);
      const ParamScalarValue true_value = ParamScalarValue::from(true);
      if (field->logical_type != ParamLogicalType::kBool || result.mapping.size() != 2U ||
          result.mapping[0].source != false_value || result.mapping[1].source != true_value) {
        return invalid_mapping();
      }
      return result;
    }
    if (allow_closed_scalar_domain && parameter.source == TensorFactParameterSource::kEnum &&
        field->enum_choices.count == 0U && field->constraints.allowed_value_count != 0U) {
      if (result.mapping.size() != field->constraints.allowed_value_count)
        return invalid_mapping();
      for (std::size_t index = 0; index < field->constraints.allowed_value_count; ++index) {
        if (std::ranges::none_of(result.mapping, [&](const auto& row) {
              return schema_field_source_matches_allowed(row.source,
                                                         field->constraints.allowed_values[index]);
            }))
          return invalid_mapping();
      }
      return result;
    }
    if (parameter.source != TensorFactParameterSource::kEnum || field->enum_choices.count == 0U ||
        result.mapping.size() != field->enum_choices.count) {
      return invalid_mapping();
    }
    for (std::size_t index = 0U; index < field->enum_choices.count; ++index) {
      const ParamScalarValue admitted = field->enum_choices.values[index].value;
      if (std::none_of(result.mapping.begin(), result.mapping.end(), [&](const auto& item) {
            return item.source == admitted;
          })) {
        return invalid_mapping();
      }
    }
    return result;
  }

  [[nodiscard]] static expected<TensorMemoryKindExpressionRecord, Error>
  normalize_tensor_memory_kind_expression(const TensorMemoryKindExpression& expression) {
    return normalize_tensor_fact_expression<TensorMemoryKindExpressionRecord>(
        expression.invalid_reason_,
        expression.form_,
        expression.parameter_,
        std::span<const TensorMemoryKindAuthoringCase>{expression.cases_},
        &valid_direct_memory_kind_domain,
        [](const TensorMemoryKindAuthoringCase& item) {
          return valid_concrete_memory_kind(item.memory_kind)
                     ? std::optional{TensorMemoryKindMappingRecord{.source = item.source,
                                                                   .memory_kind = item.memory_kind}}
                     : std::nullopt;
        },
        "GRAPH_TENSOR_MEMORY_KIND_DERIVATION_INVALID",
        "GRAPH_TENSOR_MEMORY_KIND_MAPPING_INVALID");
  }

  [[nodiscard]] static expected<TensorDtypeExpressionRecord, Error>
  normalize_tensor_dtype_expression(const TensorDtypeExpression& expression) {
    return normalize_tensor_fact_expression<TensorDtypeExpressionRecord>(
        expression.invalid_reason_,
        TensorFactExpressionForm::kMapped,
        expression.parameter_,
        std::span<const TensorDtypeAuthoringCase>{expression.cases_},
        nullptr,
        [](const TensorDtypeAuthoringCase& item) {
          return valid_derived_tensor_dtype(item.dtype)
                     ? std::optional{TensorDtypeMappingRecord{.source = item.source,
                                                              .dtype = item.dtype}}
                     : std::nullopt;
        },
        "GRAPH_TENSOR_DTYPE_DERIVATION_INVALID",
        "GRAPH_TENSOR_DTYPE_MAPPING_INVALID");
  }

  struct ParameterDependencyIdentity {
    ParamFieldId field{};
    ParamSchemaHash full_id{};
    std::vector<ParamSchemaHash> member_full_ids;
    std::string path;

    friend bool operator==(const ParameterDependencyIdentity&,
                           const ParameterDependencyIdentity&) noexcept = default;
  };

  using ParameterDependencies = std::vector<ParameterDependencyIdentity>;
  using InputDependencies = std::vector<std::string>;

  [[nodiscard]] static Error invalid_byte_span_derivation() {
    return Error{ErrorCode::kInvalidArgument, "GRAPH_TENSOR_BYTE_SPAN_DERIVATION_INVALID"};
  }

  template <typename T>
  static void append_unique(std::vector<T>& values, T value) {
    if (std::find(values.begin(), values.end(), value) == values.end()) {
      values.push_back(std::move(value));
    }
  }

  [[nodiscard]] static expected<void, Error> normalize_parameter_node(
      const TensorByteSpanAuthoringNode& node, TensorByteSpanExpressionNodeRecord& record,
      ParameterDependencies& parameters) {
    if (!node.parameter) {
      return make_unexpected(invalid_byte_span_derivation());
    }
    const ParamSchemaDescriptor* schema = node.parameter.schema();
    const ParamFieldDescriptor* field = node.parameter.field();
    std::vector<ParamSchemaHash> member_full_ids = node.parameter.path_full_ids();
    const std::string path = node.parameter.path();
    if (schema == nullptr || field == nullptr || field->id == 0U || member_full_ids.empty() ||
        member_full_ids.back() != field->full_id || path.empty()) {
      return make_unexpected(invalid_byte_span_derivation());
    }
    record.parameter_field = field->id;
    record.parameter_full_id = field->full_id;
    record.parameter_path = path;
    record.parameter_schema_id = std::string(schema->stable_id);
    record.parameter_schema_version = schema->version;
    append_unique(parameters,
                  ParameterDependencyIdentity{
                      .field = field->id,
                      .full_id = field->full_id,
                      .member_full_ids = std::move(member_full_ids),
                      .path = path,
                  });
    return {};
  }

  [[nodiscard]] static expected<void, Error> normalize_input_node(
      const OperatorSpec& spec, const TensorByteSpanAuthoringNode& node,
      TensorByteSpanExpressionNodeRecord& record, InputDependencies& inputs) {
    const auto found = std::find_if(
        spec.ports_.begin(), spec.ports_.end(), [&](const OperatorSpec::PortRecord& port) {
          return port.declaration == node.input_declaration &&
                 port.direction == PortDirection::kInput;
        });
    if (found == spec.ports_.end()) {
      return make_unexpected(
          Error{ErrorCode::kInvalidArgument, "GRAPH_TENSOR_BYTE_SPAN_DEPENDENCY_INVALID"});
    }
    record.input_name = found->name;
    append_unique(inputs, record.input_name);
    return {};
  }

  [[nodiscard]] static bool projection_dependency_less(
      const TensorByteSpanProjectionDependencyRecord& left,
      const TensorByteSpanProjectionDependencyRecord& right) noexcept {
    if (left.parameter_member_full_ids != right.parameter_member_full_ids) {
      return std::lexicographical_compare(left.parameter_member_full_ids.begin(),
                                          left.parameter_member_full_ids.end(),
                                          right.parameter_member_full_ids.begin(),
                                          right.parameter_member_full_ids.end(),
                                          [](ParamSchemaHash left_id, ParamSchemaHash right_id) {
                                            return left_id.value < right_id.value;
                                          });
    }
    return std::tuple{left.parameter_field, left.parameter_full_id.value, left.parameter_path} <
           std::tuple{right.parameter_field, right.parameter_full_id.value, right.parameter_path};
  }

  [[nodiscard]] static expected<void, Error> normalize_projection_node(
      const TensorByteSpanAuthoringNode& node, TensorByteSpanExpressionNodeRecord& record,
      ParameterDependencies& parameters,
      std::vector<std::pair<std::string, TensorByteSpanProjectorIdentity>>& projectors) {
    if (!node.projection ||
        node.projection.stable_id.size() > kMaximumTensorByteSpanProjectionIdBytes ||
        !valid_schema_text(node.projection.stable_id) ||
        node.projection.dependencies.size() > kMaximumTensorByteSpanExpressionDependencies) {
      return make_unexpected(
          Error{ErrorCode::kInvalidArgument, "GRAPH_TENSOR_BYTE_SPAN_PROJECTION_INVALID"});
    }
    const ParamSchemaDescriptor* schema = node.projection.root_schema();
    if (schema == nullptr || schema->stable_id.empty() || schema->version == 0U) {
      return make_unexpected(
          Error{ErrorCode::kInvalidArgument, "GRAPH_TENSOR_BYTE_SPAN_PROJECTION_INVALID"});
    }
    record.projection_id = node.projection.stable_id;
    record.parameter_schema_id = std::string{schema->stable_id};
    record.parameter_schema_version = schema->version;
    record.projection_dependencies.reserve(node.projection.dependencies.size());
    for (const auto& dependency : node.projection.dependencies) {
      if (!dependency || dependency.root_type_token != node.projection.root_type_token) {
        return make_unexpected(
            Error{ErrorCode::kInvalidArgument, "GRAPH_TENSOR_BYTE_SPAN_PROJECTION_INVALID"});
      }
      const ParamSchemaDescriptor* dependency_schema = dependency.root_schema();
      const ParamFieldDescriptor* root = dependency.root_field();
      const ParamFieldDescriptor* field = dependency.final_field();
      std::vector<ParamSchemaHash> member_full_ids = dependency.member_full_ids();
      const std::string path = dependency.canonical_path();
      if (dependency_schema == nullptr || root == nullptr || root->id == 0U || field == nullptr ||
          field->id == 0U || member_full_ids.empty() || member_full_ids.back() != field->full_id ||
          path.empty() || dependency_schema->stable_id != schema->stable_id ||
          dependency_schema->version != schema->version) {
        return make_unexpected(
            Error{ErrorCode::kInvalidArgument, "GRAPH_TENSOR_BYTE_SPAN_PROJECTION_INVALID"});
      }
      record.projection_dependencies.push_back(TensorByteSpanProjectionDependencyRecord{
          .parameter_field = field->id,
          .parameter_full_id = field->full_id,
          .parameter_member_full_ids = member_full_ids,
          .parameter_path = path,
      });
      append_unique(parameters,
                    ParameterDependencyIdentity{
                        .field = field->id,
                        .full_id = field->full_id,
                        .member_full_ids = std::move(member_full_ids),
                        .path = path,
                    });
    }
    std::sort(record.projection_dependencies.begin(),
              record.projection_dependencies.end(),
              projection_dependency_less);
    if (std::adjacent_find(record.projection_dependencies.begin(),
                           record.projection_dependencies.end(),
                           [](const auto& left, const auto& right) { return left == right; }) !=
        record.projection_dependencies.end()) {
      return make_unexpected(
          Error{ErrorCode::kInvalidArgument, "GRAPH_TENSOR_BYTE_SPAN_PROJECTION_INVALID"});
    }
    const auto existing = std::find_if(projectors.begin(), projectors.end(), [&](const auto& item) {
      return item.first == node.projection.stable_id;
    });
    if (existing != projectors.end() &&
        !same_tensor_byte_span_projector(existing->second, node.projection.implementation)) {
      return make_unexpected(
          Error{ErrorCode::kInvalidArgument, "GRAPH_TENSOR_BYTE_SPAN_PROJECTION_INVALID"});
    }
    if (existing == projectors.end()) {
      projectors.emplace_back(node.projection.stable_id, node.projection.implementation);
    }
    return {};
  }

  [[nodiscard]] static expected<void, Error> normalize_tensor_byte_span_node_payload(
      const OperatorSpec& spec, const TensorByteSpanAuthoringNode& node, const std::size_t index,
      TensorByteSpanExpressionNodeRecord& record, ParameterDependencies& parameters,
      InputDependencies& inputs,
      std::vector<std::pair<std::string, TensorByteSpanProjectorIdentity>>& projectors) {
    // Multiple enum labels intentionally share the same normalized operand rule.
    // NOLINTBEGIN(bugprone-branch-clone)
    switch (node.operation) {
      case TensorByteSpanOperation::kPositiveConstant:
        return node.value == 0U ? make_unexpected(invalid_byte_span_derivation())
                                : expected<void, Error>{};
      case TensorByteSpanOperation::kParameterByteSpan:
      case TensorByteSpanOperation::kParameterContiguousShape:
        return normalize_parameter_node(node, record, parameters);
      case TensorByteSpanOperation::kInputMaxByteSpan:
        return normalize_input_node(spec, node, record, inputs);
      case TensorByteSpanOperation::kParameterProjection:
        return normalize_projection_node(node, record, parameters, projectors);
      case TensorByteSpanOperation::kMultiply:
      case TensorByteSpanOperation::kCeilingDivide:
      case TensorByteSpanOperation::kMaximum:
        return node.left >= index || node.right >= index
                   ? make_unexpected(invalid_byte_span_derivation())
                   : expected<void, Error>{};
      case TensorByteSpanOperation::kAlignUp:
        return node.left >= index || node.value == 0U || node.value > (1ULL << 30U) ||
                       (node.value & (node.value - 1U)) != 0U
                   ? make_unexpected(invalid_byte_span_derivation())
                   : expected<void, Error>{};
      default:
        return make_unexpected(invalid_byte_span_derivation());
    }
    // NOLINTEND(bugprone-branch-clone)
  }

  [[nodiscard]] static expected<TensorByteSpanExpressionNodeRecord, Error>
  normalize_tensor_byte_span_node(
      const OperatorSpec& spec, const TensorByteSpanAuthoringNode& node, const std::size_t index,
      ParameterDependencies& parameters, InputDependencies& inputs,
      std::vector<std::pair<std::string, TensorByteSpanProjectorIdentity>>& projectors) {
    if (node.depth == 0U || node.depth > kMaximumTensorByteSpanExpressionDepth) {
      return make_unexpected(invalid_byte_span_derivation());
    }
    TensorByteSpanExpressionNodeRecord record{
        .operation = node.operation,
        .left = node.left,
        .right = node.right,
        .value = node.value,
        .depth = node.depth,
    };
    auto normalized = normalize_tensor_byte_span_node_payload(
        spec, node, index, record, parameters, inputs, projectors);
    if (!normalized) {
      return make_unexpected(std::move(normalized.error()));
    }
    return record;
  }

 public:
  [[nodiscard]] static std::span<const TensorByteSpanAuthoringNode>
  tensor_byte_span_expression_nodes(const TensorByteSpanExpression& expression) noexcept {
    return expression.nodes_;
  }

  /// Process-local view of one authored Parameter-derived fact expression.
  struct TensorFactAuthoringView {
    TensorFactExpressionForm form{TensorFactExpressionForm::kDirect};
    TensorFactParameterDependency parameter;
    std::size_t mapping_size{};
  };

  [[nodiscard]] static TensorFactAuthoringView tensor_fact_expression(
      const AuthoredSchemaFieldExpression& expression) noexcept {
    return {.form = TensorFactExpressionForm::kMapped,
            .parameter = expression.parameter,
            .mapping_size = expression.cases.size()};
  }

  [[nodiscard]] static TensorFactAuthoringView tensor_fact_expression(
      const TensorMemoryKindExpression& expression) noexcept {
    return TensorFactAuthoringView{
        .form = expression.form_,
        .parameter = expression.parameter_,
        .mapping_size = expression.cases_.size(),
    };
  }

  [[nodiscard]] static TensorFactAuthoringView tensor_fact_expression(
      const TensorDtypeExpression& expression) noexcept {
    return TensorFactAuthoringView{
        .form = TensorFactExpressionForm::kMapped,
        .parameter = expression.parameter_,
        .mapping_size = expression.cases_.size(),
    };
  }

  [[nodiscard]] static std::size_t source_count(const OperatorSpec& spec) noexcept {
    return spec.sources_.size();
  }

  static void declare_hosted_resource(OperatorSpec& spec, const void* slot, std::string_view name,
                                      std::string_view type_name, const std::type_info& type,
                                      BindingSupply supply,
                                      std::shared_ptr<ResourceSlotIdentity> identity,
                                      bool (*accepts)(const NativeResource&) noexcept,
                                      std::shared_ptr<const ResourceFactoryStorage> factory,
                                      std::shared_ptr<const ResourceProviderLifetime> provider) {
    spec.declare_resource(slot,
                          name,
                          type_name,
                          type,
                          supply,
                          std::move(identity),
                          accepts,
                          std::move(factory),
                          std::move(provider));
  }

  [[nodiscard]] static const auto& resources(const OperatorSpec& spec) noexcept {
    return spec.resources_;
  }
  [[nodiscard]] static std::vector<ResourceDeclaration> resource_facts(const OperatorSpec& spec) {
    std::vector<ResourceDeclaration> result;
    result.reserve(spec.resources_.size());
    for (const auto& row : spec.resources_)
      result.push_back(row.descriptor->facts);
    return result;
  }

  [[nodiscard]] static std::vector<std::shared_ptr<const ResourceDeclarationDescriptor>>
  resource_bindings(const OperatorSpec& spec) {
    std::vector<std::shared_ptr<const ResourceDeclarationDescriptor>> result;
    result.reserve(spec.resources_.size());
    for (const auto& row : spec.resources_)
      result.push_back(row.descriptor);
    return result;
  }

  [[nodiscard]] static bool resource_bindings_match(
      std::span<const std::shared_ptr<const ResourceDeclarationDescriptor>> declarations,
      const OperatorSpec& spec) noexcept {
    if (declarations.size() != spec.resources_.size())
      return false;
    for (std::size_t index = 0; index < declarations.size(); ++index) {
      if (!declarations[index] || !declarations[index]->matches(*spec.resources_[index].descriptor))
        return false;
    }
    return true;
  }

  [[nodiscard]] static SourceMetadata source(const OperatorSpec& spec, std::size_t index) {
    const auto& record = spec.sources_.at(index);
    SourceMetadata result{
        .declaration = record.declaration,
        .name = record.name,
        .kind = record.kind,
        .binding = record.binding,
    };
    switch (record.builder_family) {
      case OperatorSpec::SourceBuilderFamily::kSingleWitness: {
        const auto& builder = spec.single_source_builders_.at(record.builder_index);
        result.capacity = builder.capacity_;
        result.clock = builder.clock_;
        break;
      }
      case OperatorSpec::SourceBuilderFamily::kNotification: {
        const auto& builder = spec.notification_source_builders_.at(record.builder_index);
        result.capacity = builder.capacity_;
        result.sender_reference_capacity = builder.sender_reference_capacity_;
        result.clock = builder.clock_;
        break;
      }
      case OperatorSpec::SourceBuilderFamily::kDoorbell: {
        const auto& builder = spec.doorbell_source_builders_.at(record.builder_index);
        result.capacity = builder.capacity_;
        result.clock = builder.clock_;
        break;
      }
    }
    return result;
  }

  [[nodiscard]] static std::size_t lifecycle_callback_count(const OperatorSpec& spec) noexcept {
    return spec.lifecycle_callbacks_.size();
  }

  [[nodiscard]] static LifecycleCallbackMetadata lifecycle_callback(const OperatorSpec& spec,
                                                                    std::size_t index) {
    const auto& record = spec.lifecycle_callbacks_.at(index);
    return LifecycleCallbackMetadata{
        .stage = record.stage,
        .required = record.required,
        .method = record.method,
        .declaring_type_token = record.binding->declaring_type_token(),
    };
  }

  [[nodiscard]] static std::size_t lifecycle_fact_count(const OperatorSpec& spec) noexcept {
    return spec.lifecycle_facts_.size();
  }

  [[nodiscard]] static LifecycleFactMetadata lifecycle_fact(const OperatorSpec& spec,
                                                            std::size_t index) {
    const auto& record = spec.lifecycle_facts_.at(index);
    static_assert(static_cast<std::uint8_t>(OperatorSpec::LifecycleFactKind::kProduces) ==
                  static_cast<std::uint8_t>(LifecycleFactKind::kProduces));
    static_assert(static_cast<std::uint8_t>(OperatorSpec::LifecycleFactKind::kRequires) ==
                  static_cast<std::uint8_t>(LifecycleFactKind::kRequires));
    return LifecycleFactMetadata{
        .stage = record.stage,
        .kind = static_cast<LifecycleFactKind>(static_cast<std::uint8_t>(record.kind)),
        .stable_name = record.stable_name,
    };
  }
};

}  // namespace holoscan::detail
