/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/readiness_source.hpp>
#include <memory>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <typeinfo>
#include <utility>
#include <vector>

#include "operator_spec_compiler_access.hpp"
#include "rate_math_internal.hpp"
#include "resource_binding_internal.hpp"

namespace holoscan {

void OperatorSpec::declare_resource(
    const void* slot, std::string_view name, std::string_view type_name, const std::type_info& type,
    BindingSupply supply, std::shared_ptr<detail::ResourceSlotIdentity> identity,
    bool (*accepts)(const NativeResource&) noexcept,
    std::shared_ptr<const detail::ResourceFactoryStorage> factory,
    std::shared_ptr<const detail::ResourceProviderLifetime> provider) {
  if (name.empty() || type_name.empty() ||
      (supply != BindingSupply::kExternalRequired && supply != BindingSupply::kOperator &&
       supply != BindingSupply::kExternalOrOperatorDefault)) {
    throw RuntimeError{Error{ErrorCode::kInvalidArgument, "RESOURCE_DECLARATION_INVALID"}};
  }
  if (factory && (!factory->valid() || supply == BindingSupply::kExternalRequired)) {
    throw RuntimeError{Error{ErrorCode::kInvalidArgument, "RESOURCE_FACTORY_INVALID"}};
  }
  if (std::ranges::any_of(resources_, [&](const auto& row) {
        return row.declaration == slot || row.descriptor->facts.name == name;
      })) {
    throw RuntimeError{Error{ErrorCode::kDuplicateName, "RESOURCE_SLOT_DUPLICATE"}};
  }
  auto descriptor = std::make_shared<const detail::ResourceDeclarationDescriptor>(
      detail::ResourceDeclarationDescriptor{
          ResourceDeclaration{std::string{name},
                              std::string{type_name},
                              supply,
                              {},
                              factory ? std::optional{factory->stage()} : std::nullopt},
          &type,
          accepts,
          {},
          std::move(factory),
          std::move(provider)});
  std::string identity_name{name};
  resources_.reserve(resources_.size() + 1U);
  identity->name.swap(identity_name);
  resources_.push_back({std::move(descriptor), slot, std::move(identity)});
}

void OperatorSpec::associate_resource(const void* slot, const void* source) {
  const auto resource = std::ranges::find(resources_, slot, &ResourceRecord::declaration);
  const auto ready = std::ranges::find(sources_, source, &SourceRecord::declaration);
  if (resource == resources_.end() || ready == sources_.end() ||
      ready->kind != ReadinessSourceKind::kReadable ||
      ready->binding.family != ReadinessBindingFamily::kFD ||
      ready->binding.supply != resource->descriptor->facts.supply ||
      !ready->binding.resource.empty() || !resource->descriptor->facts.source.empty()) {
    throw RuntimeError{Error{ErrorCode::kInvalidArgument, "RESOURCE_SOURCE_GROUP_INVALID"}};
  }
  auto descriptor = std::make_shared<detail::ResourceDeclarationDescriptor>(*resource->descriptor);
  descriptor->facts.source = ready->name;
  std::string resource_name = descriptor->facts.name;
  ready->binding.resource.swap(resource_name);
  resource->descriptor = std::move(descriptor);
}

namespace {

// Explain the shared-input rule while both cold declarations are available.
[[nodiscard]] Error conflicting_preservation_inputs(std::string_view token, const InputBase& first,
                                                    const InputBase& second) {
  return Error{ErrorCode::kInvalidArgument,
               std::string(token) + " input=" + std::string(first.name()) +
                   " conflicting_input=" + std::string(second.name()) +
                   "; all preservation on an output must use one input"};
}

/// @brief Name the conflict when a derived output fact also has another authoring source.
[[nodiscard]] std::string_view tensor_derivation_source_conflict(
    const TensorOutputDerivations& derivations) noexcept {
  if (derivations.memory_kind) {
    return "GRAPH_TENSOR_MEMORY_KIND_SOURCE_CONFLICT";
  }
  return derivations.dtype ? "GRAPH_TENSOR_DTYPE_SOURCE_CONFLICT"
                           : "GRAPH_TENSOR_BYTE_SPAN_SOURCE_CONFLICT";
}

/// @brief Return the first invalid fact-expression token in a derivation set, or an empty view.
[[nodiscard]] std::string_view invalid_tensor_fact_derivation(
    const TensorOutputSpec& spec, const TensorOutputDerivations& derivations) noexcept {
  if (derivations.memory_kind &&
      (spec.storage != TensorOutputStorage::kRuntimePool ||
       derivations.memory_kind->invalid_reason() != TensorFactExpressionInvalidReason::kNone)) {
    return "GRAPH_TENSOR_MEMORY_KIND_DERIVATION_INVALID";
  }
  if (derivations.dtype &&
      derivations.dtype->invalid_reason() != TensorFactExpressionInvalidReason::kNone) {
    return "GRAPH_TENSOR_DTYPE_DERIVATION_INVALID";
  }
  return {};
}

struct TensorOutputDeclarationState {
  detail::TensorOutputDerivedFacts existing;
  bool contract{};
  bool descriptor_schema{};
  bool payload_transfer{};
};

// Keep the first-error order shared by port and field declarations before either is changed.
[[nodiscard]] expected<TensorContractRecord, Error> normalize_authored_tensor_output(
    const TensorOutputSpec& spec, const TensorOutputDerivations* derivations,
    const TensorOutputDeclarationState& state) {
  const auto invalid = [](std::string_view token) {
    return make_unexpected(Error{ErrorCode::kInvalidArgument, std::string{token}});
  };
  const bool existing =
      state.existing.byte_span || state.existing.memory_kind || state.existing.dtype;
  if (derivations == nullptr) {
    if (existing)
      return invalid(state.existing.memory_kind ? "GRAPH_TENSOR_MEMORY_KIND_SOURCE_CONFLICT"
                     : state.existing.dtype     ? "GRAPH_TENSOR_DTYPE_SOURCE_CONFLICT"
                                                : "GRAPH_TENSOR_BYTE_SPAN_SOURCE_CONFLICT");
    auto normalized = detail::normalize_tensor_output_spec(spec);
    if (!normalized)
      return normalized;
    if (!state.contract && state.payload_transfer)
      return invalid("GRAPH_TENSOR_TRANSFER_SOURCE_CONFLICT");
    return normalized;
  }
  const detail::TensorOutputDerivedFacts derived{
      .byte_span = derivations->max_byte_span.has_value(),
      .memory_kind = derivations->memory_kind.has_value(),
      .dtype = derivations->dtype.has_value()};
  if (!derived.byte_span && !derived.memory_kind && !derived.dtype)
    return invalid("GRAPH_TENSOR_DERIVATION_INVALID");
  if (state.descriptor_schema)
    return invalid(derived.memory_kind ? "GRAPH_TENSOR_MEMORY_KIND_DERIVATION_INVALID"
                   : derived.dtype     ? "GRAPH_TENSOR_DTYPE_DERIVATION_INVALID"
                                       : "GRAPH_TENSOR_BYTE_SPAN_DERIVATION_INVALID");
  if (state.contract || existing)
    return invalid(tensor_derivation_source_conflict(*derivations));
  if (const auto token = invalid_tensor_fact_derivation(spec, *derivations); !token.empty())
    return invalid(token);
  if (derived.byte_span && (derivations->max_byte_span->invalid_reason() !=
                                TensorByteSpanExpressionInvalidReason::kNone ||
                            detail::OperatorSpecCompilerAccess::tensor_byte_span_expression_nodes(
                                *derivations->max_byte_span)
                                .empty()))
    return invalid(derivations->max_byte_span->invalid_reason() ==
                           TensorByteSpanExpressionInvalidReason::kProjectionInvalid
                       ? "GRAPH_TENSOR_BYTE_SPAN_PROJECTION_INVALID"
                       : "GRAPH_TENSOR_BYTE_SPAN_DERIVATION_INVALID");
  if (state.payload_transfer)
    return invalid("GRAPH_TENSOR_TRANSFER_SOURCE_CONFLICT");
  return detail::normalize_tensor_output_spec_with_derivations(spec, derived);
}

void record_rate_error(detail::AuthoredPortRate& authored, std::string_view token) {
  if (authored.error.code == ErrorCode::kSuccess) {
    // Preserve the sticky fail-closed state before any diagnostic enrichment.  Builder authoring
    // itself stays allocation-free, including in exception-disabled builds; the cold compiler
    // access path may copy the static token into an owning Error later.
    authored.error.code = ErrorCode::kInvalidArgument;
    authored.error_token = token;
  }
}

[[nodiscard]] bool rate_kind_conflicts(PortRateKind existing, PortRateKind requested) noexcept {
  return existing != PortRateKind::kUnspecified && existing != requested;
}

void declare_expected_rate(detail::AuthoredPortRate& authored, Rate rate) {
  if (authored.error.code != ErrorCode::kSuccess) {
    return;
  }
  const auto normalized = detail::rate_math::normalize(rate);
  if (!normalized) {
    record_rate_error(authored, "PORT_RATE_INVALID");
    return;
  }
  if (rate_kind_conflicts(authored.kind, PortRateKind::kExpectedInput) ||
      (authored.expected_rate && *authored.expected_rate != *normalized)) {
    record_rate_error(authored, "PORT_RATE_CONFLICT");
    return;
  }
  authored.kind = PortRateKind::kExpectedInput;
  authored.expected_rate = *normalized;
}

void declare_nominal_rate(detail::AuthoredPortRate& authored, Rate rate) {
  if (authored.error.code != ErrorCode::kSuccess) {
    return;
  }
  const auto normalized = detail::rate_math::normalize(rate);
  if (!normalized) {
    record_rate_error(authored, "PORT_RATE_INVALID");
    return;
  }
  if (authored.max_nominal_rate ||
      rate_kind_conflicts(authored.kind, PortRateKind::kFixedNominal) ||
      (authored.nominal_rate && *authored.nominal_rate != *normalized)) {
    record_rate_error(authored, "PORT_RATE_CONFLICT");
    return;
  }
  authored.kind = PortRateKind::kFixedNominal;
  authored.nominal_rate = *normalized;
}

void declare_lifecycle_rate(detail::AuthoredPortRate& authored, LifecycleStage stage) {
  if (authored.error.code != ErrorCode::kSuccess) {
    return;
  }
  if (stage != LifecycleStage::kConfigure && stage != LifecycleStage::kDiscover &&
      stage != LifecycleStage::kWarmUp && stage != LifecycleStage::kArm) {
    record_rate_error(authored, "PORT_RATE_BIND_STAGE_INVALID");
    return;
  }
  if (rate_kind_conflicts(authored.kind, PortRateKind::kLifecycleNominal) ||
      (authored.lifecycle_binding_stage && *authored.lifecycle_binding_stage != stage)) {
    record_rate_error(authored, "PORT_RATE_CONFLICT");
    return;
  }
  authored.kind = PortRateKind::kLifecycleNominal;
  authored.lifecycle_binding_stage = stage;
}

void declare_maximum_rate(detail::AuthoredPortRate& authored, Rate rate) {
  if (authored.error.code != ErrorCode::kSuccess) {
    return;
  }
  const auto normalized = detail::rate_math::normalize(rate);
  if (!normalized) {
    record_rate_error(authored, "PORT_RATE_INVALID");
    return;
  }
  if ((authored.kind != PortRateKind::kUnspecified &&
       authored.kind != PortRateKind::kLifecycleNominal) ||
      (authored.max_nominal_rate && *authored.max_nominal_rate != *normalized)) {
    record_rate_error(authored, "PORT_RATE_CONFLICT");
    return;
  }
  authored.max_nominal_rate = *normalized;
}

void declare_follows_rate(detail::AuthoredPortRate& authored, const InputBase& input,
                          RateRatio ratio) {
  if (authored.error.code != ErrorCode::kSuccess) {
    return;
  }
  const auto normalized = detail::rate_math::normalize(ratio);
  if (!normalized) {
    record_rate_error(authored, "PORT_RATE_INVALID");
    return;
  }
  if (authored.max_nominal_rate ||
      rate_kind_conflicts(authored.kind, PortRateKind::kFollowsInput) ||
      (authored.follows_input != nullptr && authored.follows_input != &input) ||
      (authored.follows_ratio && *authored.follows_ratio != *normalized)) {
    record_rate_error(authored, "PORT_RATE_CONFLICT");
    return;
  }
  authored.kind = PortRateKind::kFollowsInput;
  authored.follows_input = &input;
  authored.follows_ratio = *normalized;
}

}  // namespace

InputSpecBuilder& InputSpecBuilder::lifecycle_tensor_requirement(LifecycleStage stage,
                                                                 TensorFact facts) {
  lifecycle_tensor_.declare(stage, facts);
  return *this;
}

TensorOutputSpecBuilder& TensorOutputSpecBuilder::lifecycle_tensor_facts(LifecycleStage stage,
                                                                         TensorFact facts) {
  lifecycle_tensor_.declare(stage, facts);
  return *this;
}

InputSpecBuilder& InputSpecBuilder::expected_rate(Rate rate) {
  declare_expected_rate(rate_, rate);
  return *this;
}

OutputSpecBuilder& OutputSpecBuilder::nominal_rate(Rate rate) {
  declare_nominal_rate(rate_, rate);
  return *this;
}

OutputSpecBuilder& OutputSpecBuilder::lifecycle_nominal_rate(LifecycleStage bind_stage) {
  declare_lifecycle_rate(rate_, bind_stage);
  return *this;
}

OutputSpecBuilder& OutputSpecBuilder::max_nominal_rate(Rate rate) {
  declare_maximum_rate(rate_, rate);
  return *this;
}

OutputSpecBuilder& OutputSpecBuilder::follows_input(const InputBase& input, RateRatio ratio) {
  declare_follows_rate(rate_, input, ratio);
  return *this;
}

TensorOutputSpecBuilder& TensorOutputSpecBuilder::nominal_rate(Rate rate) {
  declare_nominal_rate(rate_, rate);
  return *this;
}

TensorOutputSpecBuilder& TensorOutputSpecBuilder::lifecycle_nominal_rate(
    LifecycleStage bind_stage) {
  declare_lifecycle_rate(rate_, bind_stage);
  return *this;
}

TensorOutputSpecBuilder& TensorOutputSpecBuilder::max_nominal_rate(Rate rate) {
  declare_maximum_rate(rate_, rate);
  return *this;
}

TensorOutputSpecBuilder& TensorOutputSpecBuilder::follows_input(const InputBase& input,
                                                                RateRatio ratio) {
  declare_follows_rate(rate_, input, ratio);
  return *this;
}

TensorOutputSpecBuilder& TensorOutputSpecBuilder::preserves_input(
    const InputBase& input, std::optional<TensorFact> facts,
    std::span<const TensorAxisLayoutMapping> axis_layouts) {
  const auto flags = facts ? static_cast<std::uint32_t>(*facts) : 0U;
  const auto valid_layout = [](const TensorAxisLayout layout) {
    return static_cast<std::uint8_t>(layout) <= static_cast<std::uint8_t>(TensorAxisLayout::kNCHW);
  };
  // Each mapping keeps the rank and names a distinct input layout, so the map is a function.
  const bool valid_map =
      axis_layouts.empty() ||
      ((!facts || contains_tensor_facts(*facts, TensorFact::kAxisLayout)) &&
       preserved_axis_layouts_.empty() &&
       std::ranges::all_of(axis_layouts, [&](const TensorAxisLayoutMapping& mapping) {
         return valid_layout(mapping.from) && valid_layout(mapping.to) &&
                tensor_axis_layout_rank(mapping.from) == tensor_axis_layout_rank(mapping.to) &&
                std::ranges::count(axis_layouts, mapping.from, &TensorAxisLayoutMapping::from) == 1;
       }));
  if (preserves_input_ != nullptr && preserves_input_ != &input) {
    record_contract_error(conflicting_preservation_inputs(
        "GRAPH_TENSOR_PRESERVATION_INVALID", *preserves_input_, input));
    return *this;
  }
  if ((facts && (flags == 0U || (flags & ~static_cast<std::uint32_t>(kAllTensorFacts)) != 0U)) ||
      !valid_map) {
    record_contract_error("GRAPH_TENSOR_PRESERVATION_INVALID");
    return *this;
  }
  preserves_input_ = &input;
  preserved_tensor_facts_ |= flags;
  preserve_unstated_tensor_facts_ = preserve_unstated_tensor_facts_ || !facts;
  if (!axis_layouts.empty()) {
    preserved_axis_layouts_.assign(axis_layouts.begin(), axis_layouts.end());
    std::ranges::sort(preserved_axis_layouts_, {}, &TensorAxisLayoutMapping::from);
  }
  return *this;
}

TensorOutputSpecBuilder& TensorOutputSpecBuilder::preserves_field_input(
    const InputBase& input, detail::AuthoredSchemaFieldPreservation preserved) {
  if (preserves_input_ != nullptr && preserves_input_ != &input) {
    record_contract_error(conflicting_preservation_inputs(
        "GRAPH_FIELD_PRESERVATION_INVALID", *preserves_input_, input));
    return *this;
  }
  if (!preserved.valid) {
    record_contract_error(
        Error{ErrorCode::kInvalidArgument,
              "GRAPH_FIELD_PRESERVATION_INVALID field=" + preserved.record.field_name +
                  "; map each named input value to a nonempty named output set"});
    return *this;
  }
  preserves_input_ = &input;
  preserved_fields_.push_back(std::move(preserved));
  return *this;
}

TensorOutputSpecBuilder& TensorOutputSpecBuilder::preserves_fields_input(
    const InputBase& input, std::span<const SchemaEnumFieldDescriptor> fields,
    const void* schema_type_token) {
  if (preserves_input_ != nullptr && preserves_input_ != &input) {
    record_contract_error(conflicting_preservation_inputs(
        "GRAPH_FIELD_PRESERVATION_INVALID", *preserves_input_, input));
    return *this;
  }
  preserves_input_ = &input;
  preserve_unstated_fields_ = true;
  preserved_field_schema_type_ = schema_type_token;
  for (const auto& field : fields) {
    auto authored = detail::authored_schema_field_preservation(field, schema_type_token, {});
    authored.default_selection = true;
    authored.record.only_if_unstated = true;
    preserved_fields_.push_back(std::move(authored));
  }
  return *this;
}

OperatorSpec::~OperatorSpec() noexcept = default;

LifecycleBuilder& LifecycleBuilder::produces(LifecycleStage stage, LifecycleDependencyKey key) {
  spec_->register_lifecycle_fact(stage, key, OperatorSpec::LifecycleFactKind::kProduces);
  return *this;
}

LifecycleBuilder& LifecycleBuilder::requires_dependency(LifecycleStage stage,
                                                        LifecycleDependencyKey key) {
  spec_->register_lifecycle_fact(stage, key, OperatorSpec::LifecycleFactKind::kRequires);
  return *this;
}

void OperatorSpec::register_lifecycle_fact(LifecycleStage stage, LifecycleDependencyKey key,
                                           LifecycleFactKind kind) {
  if (!is_valid_lifecycle_stage(stage) || key.stable_name.empty()) {
    if (declaration_error_.code == ErrorCode::kSuccess) {
      declaration_error_ =
          Error{ErrorCode::kInvalidArgument, "operator lifecycle dependency is invalid"};
    }
    return;
  }
  const bool duplicate =
      std::any_of(lifecycle_facts_.begin(), lifecycle_facts_.end(), [&](const auto& existing) {
        return existing.stage == stage && existing.kind == kind &&
               existing.stable_name == key.stable_name;
      });
  if (duplicate) {
    if (declaration_error_.code == ErrorCode::kSuccess) {
      declaration_error_ =
          Error{ErrorCode::kDuplicateName, "operator lifecycle dependency is duplicated"};
    }
    return;
  }
  lifecycle_facts_.push_back(LifecycleFactRecord{
      .stage = stage,
      .kind = kind,
      .stable_name = std::string(key.stable_name),
  });
}

void OperatorSpec::validate_declaration_name(std::string_view member_name,
                                             std::string_view setup_name) {
  if (declaration_error_.code != ErrorCode::kSuccess) {
    return;
  }
  if (setup_name.empty()) {
    declaration_error_ = Error{ErrorCode::kInvalidArgument, "operator declaration name is empty"};
    return;
  }
  if (!member_name.empty() && member_name != setup_name) {
    declaration_error_ =
        Error{ErrorCode::kInvalidArgument,
              "setup name conflicts with the port member name; use a diagnostic alias instead"};
  }
}

void OperatorSpec::record_name(std::string_view name) {
  if (name.empty()) {
    return;
  }
  const auto [unused, inserted] = names_.emplace(name);
  (void)unused;
  if (!inserted && declaration_error_.code == ErrorCode::kSuccess) {
    declaration_error_ = Error{ErrorCode::kDuplicateName,
                               "operator declaration name is duplicated across inputs, outputs, "
                               "or readiness sources"};
  }
}

void OperatorSpec::record_declaration(const void* declaration) {
  const auto [unused, inserted] = declarations_.emplace(declaration);
  (void)unused;
  if (!inserted && declaration_error_.code == ErrorCode::kSuccess) {
    declaration_error_ =
        Error{ErrorCode::kInvalidArgument,
              "operator declaration member is bound more than once in one setup pass"};
  }
}

void OperatorSpec::validate_source_declaration(const void* declaration, std::string_view name) {
  validate_declaration_name({}, name);
  record_name(name);
  record_declaration(declaration);
}

InputSpecBuilder& OperatorSpec::bind_input(InputBase& input, std::string_view name,
                                           const void* local_type_token,
                                           PayloadIdentityRecord payload_identity,
                                           const detail::RuntimePortTypeOps* runtime_type_ops) {
  return bind_input(
      input, name, local_type_token, std::move(payload_identity), runtime_type_ops, nullptr);
}

InputSpecBuilder& OperatorSpec::bind_input(InputBase& input, std::string_view name,
                                           const void* local_type_token,
                                           PayloadIdentityRecord payload_identity,
                                           const detail::RuntimePortTypeOps* runtime_type_ops,
                                           const std::type_info* local_type_info) {
  validate_declaration_name(input.name(), name);
  if (input.name_.empty()) {
    input.name_.assign(name);
  }
  record_name(name);
  record_declaration(&input);
  input_builders_.emplace_back();
  ports_.push_back(PortRecord{
      .declaration = &input,
      .direction = PortDirection::kInput,
      .name = std::string{name},
      .tensor = false,
      .builder_index = input_builders_.size() - 1U,
      .local_type_token = local_type_token,
      .payload_identity = std::move(payload_identity),
      .runtime_type_ops = runtime_type_ops,
      .local_type_info = local_type_info,
  });
  return input_builders_.back();
}

OutputSpecBuilder& OperatorSpec::bind_output(OutputBase& output, std::string_view name,
                                             const void* local_type_token,
                                             PayloadIdentityRecord payload_identity,
                                             const detail::RuntimePortTypeOps* runtime_type_ops) {
  return bind_output(
      output, name, local_type_token, std::move(payload_identity), runtime_type_ops, nullptr);
}

OutputSpecBuilder& OperatorSpec::bind_output(OutputBase& output, std::string_view name,
                                             const void* local_type_token,
                                             PayloadIdentityRecord payload_identity,
                                             const detail::RuntimePortTypeOps* runtime_type_ops,
                                             const std::type_info* local_type_info) {
  validate_declaration_name(output.name(), name);
  if (output.name_.empty()) {
    output.name_.assign(name);
  }
  record_name(name);
  record_declaration(&output);
  output_builders_.emplace_back();
  ports_.push_back(PortRecord{
      .declaration = &output,
      .direction = PortDirection::kOutput,
      .name = std::string{name},
      .tensor = false,
      .builder_index = output_builders_.size() - 1U,
      .local_type_token = local_type_token,
      .payload_identity = std::move(payload_identity),
      .runtime_type_ops = runtime_type_ops,
      .local_type_info = local_type_info,
  });
  return output_builders_.back();
}

TensorOutputSpecBuilder& OperatorSpec::bind_tensor_output(
    OutputBase& output, std::string_view name, const void* local_type_token,
    PayloadIdentityRecord payload_identity, const detail::RuntimePortTypeOps* runtime_type_ops) {
  return bind_tensor_output(
      output, name, local_type_token, std::move(payload_identity), runtime_type_ops, nullptr);
}

TensorOutputSpecBuilder& OperatorSpec::bind_tensor_output(
    OutputBase& output, std::string_view name, const void* local_type_token,
    PayloadIdentityRecord payload_identity, const detail::RuntimePortTypeOps* runtime_type_ops,
    const std::type_info* local_type_info) {
  validate_declaration_name(output.name(), name);
  if (output.name_.empty()) {
    output.name_.assign(name);
  }
  record_name(name);
  record_declaration(&output);
  tensor_output_builders_.emplace_back();
  ports_.push_back(PortRecord{
      .declaration = &output,
      .direction = PortDirection::kOutput,
      .name = std::string{name},
      .tensor = true,
      .builder_index = tensor_output_builders_.size() - 1U,
      .local_type_token = local_type_token,
      .payload_identity = std::move(payload_identity),
      .runtime_type_ops = runtime_type_ops,
      .local_type_info = local_type_info,
  });
  return tensor_output_builders_.back();
}

SingleWitnessSourceSpecBuilder& OperatorSpec::readable_source(ReadableSource& source,
                                                              std::string_view name) {
  validate_source_declaration(&source, name);
  single_source_builders_.emplace_back();
  sources_.push_back(SourceRecord{
      .declaration = &source,
      .name = std::string{name},
      .kind = ReadinessSourceKind::kReadable,
      .builder_family = SourceBuilderFamily::kSingleWitness,
      .builder_index = single_source_builders_.size() - 1U,
  });
  return single_source_builders_.back();
}

NotificationSourceSpecBuilder& OperatorSpec::notification_source(NotificationSource& source,
                                                                 std::string_view name) {
  validate_source_declaration(&source, name);
  notification_source_builders_.emplace_back();
  sources_.push_back(SourceRecord{
      .declaration = &source,
      .name = std::string{name},
      .kind = ReadinessSourceKind::kNotification,
      .builder_family = SourceBuilderFamily::kNotification,
      .builder_index = notification_source_builders_.size() - 1U,
  });
  return notification_source_builders_.back();
}

DoorbellSourceSpecBuilder& OperatorSpec::doorbell_source(DoorbellSource& source,
                                                         std::string_view name) {
  validate_source_declaration(&source, name);
  doorbell_source_builders_.emplace_back();
  sources_.push_back(SourceRecord{
      .declaration = &source,
      .name = std::string{name},
      .kind = ReadinessSourceKind::kDoorbell,
      .builder_family = SourceBuilderFamily::kDoorbell,
      .builder_index = doorbell_source_builders_.size() - 1U,
  });
  return doorbell_source_builders_.back();
}

SingleWitnessSourceSpecBuilder& OperatorSpec::spin_source(SpinSource& source,
                                                          std::string_view name) {
  validate_source_declaration(&source, name);
  single_source_builders_.emplace_back();
  sources_.push_back(SourceRecord{
      .declaration = &source,
      .name = std::string{name},
      .kind = ReadinessSourceKind::kSpin,
      .builder_family = SourceBuilderFamily::kSingleWitness,
      .builder_index = single_source_builders_.size() - 1U,
  });
  return single_source_builders_.back();
}

TensorOutputSpecBuilder& TensorOutputSpecBuilder::produces_tensor(const TensorOutputSpec& spec) {
  auto normalized = normalize_authored_tensor_output(
      spec,
      nullptr,
      TensorOutputDeclarationState{
          .existing = {.byte_span = tensor_byte_span_expression_.has_value(),
                       .memory_kind = tensor_memory_kind_expression_.has_value(),
                       .dtype = tensor_dtype_expression_.has_value()},
          .contract = tensor_contract_.has_value(),
          .descriptor_schema = descriptor_tensor_schema_,
          .payload_transfer = payload_options_ &&
                              detail::payload_options_carry_tensor_transfer(*payload_options_)});
  if (!normalized) {
    record_contract_error(std::move(normalized.error()));
    return *this;
  }
  tensor_layout_ = detail::tensor_representation(*normalized);
  if (normalized->storage == TensorOutputStorage::kRuntimePool) {
    tensor_allocation_ = detail::normalized_tensor_pool_bounds(*normalized);
    has_tensor_allocation_ = true;
  } else {
    tensor_allocation_ = {};
    has_tensor_allocation_ = false;
  }
  std::optional<SchemaIdentityRecord> schema;
  if (payload_options_) {
    schema = std::move(payload_options_->schema);
  }
  payload_options_.reset();
  if (normalized->transfer || schema) {
    PayloadOptionsRecord options{.schema = std::move(schema)};
    std::optional<std::uint64_t> schema_tensor_staging_byte_span;
    if (normalized->transfer) {
      const auto& transfer = detail::normalized_tensor_transfer(*normalized);
      options.max_inline_bytes =
          transfer.max_inline_bytes
              ? std::optional{static_cast<std::uint32_t>(*transfer.max_inline_bytes)}
              : std::nullopt;
      options.interface_tensor_emit_policy = transfer.foreign_emit_policy;
      if (descriptor_tensor_schema_) {
        schema_tensor_staging_byte_span = transfer.max_staging_byte_span;
      }
    }
    options.max_tensor_byte_span = schema_tensor_staging_byte_span;
    payload_options_ = std::move(options);
  }
  tensor_contract_ = std::move(*normalized);
  return *this;
}
TensorOutputSpecBuilder& TensorOutputSpecBuilder::produces_tensor(
    const TensorOutputSpec& spec, TensorOutputDerivations derivations) {
  const bool derive_byte_span = derivations.max_byte_span.has_value();
  auto normalized = normalize_authored_tensor_output(
      spec,
      &derivations,
      TensorOutputDeclarationState{
          .existing = {.byte_span = tensor_byte_span_expression_.has_value(),
                       .memory_kind = tensor_memory_kind_expression_.has_value(),
                       .dtype = tensor_dtype_expression_.has_value()},
          .contract = tensor_contract_.has_value(),
          .descriptor_schema = descriptor_tensor_schema_,
          .payload_transfer = payload_options_ &&
                              detail::payload_options_carry_tensor_transfer(*payload_options_)});
  if (!normalized) {
    record_contract_error(std::move(normalized.error()));
    return *this;
  }
  tensor_layout_ = detail::tensor_representation(*normalized);
  // A derived byte span sizes the pool at compile time; a pass-through output owns no pool.
  if (derive_byte_span || normalized->storage != TensorOutputStorage::kRuntimePool) {
    tensor_allocation_ = {};
    has_tensor_allocation_ = false;
  } else {
    tensor_allocation_ = detail::normalized_tensor_pool_bounds(*normalized);
    has_tensor_allocation_ = true;
  }
  std::optional<SchemaIdentityRecord> schema;
  if (payload_options_) {
    schema = std::move(payload_options_->schema);
  }
  payload_options_.reset();
  if (normalized->transfer || schema) {
    PayloadOptionsRecord options{.schema = std::move(schema)};
    if (normalized->transfer) {
      const auto& transfer = detail::normalized_tensor_transfer(*normalized);
      options.max_inline_bytes =
          transfer.max_inline_bytes
              ? std::optional{static_cast<std::uint32_t>(*transfer.max_inline_bytes)}
              : std::nullopt;
      options.interface_tensor_emit_policy = transfer.foreign_emit_policy;
    }
    payload_options_ = std::move(options);
  }
  tensor_contract_ = std::move(*normalized);
  tensor_byte_span_expression_ = std::move(derivations.max_byte_span);
  tensor_memory_kind_expression_ = std::move(derivations.memory_kind);
  tensor_dtype_expression_ = std::move(derivations.dtype);
  return *this;
}
TensorFieldOutputSpecBuilder& TensorFieldOutputSpecBuilder::produces_tensor(
    const TensorOutputSpec& spec) {
  auto normalized = normalize_authored_tensor_output(
      spec,
      nullptr,
      TensorOutputDeclarationState{
          .existing = {.byte_span = authored_record().tensor_byte_span_expression.has_value(),
                       .memory_kind = authored_record().tensor_memory_kind_expression.has_value(),
                       .dtype = authored_record().tensor_dtype_expression.has_value()},
          .contract = record().tensor_contract.has_value()});
  if (!normalized) {
    if (parent_->tensor_contract_error_.code == ErrorCode::kSuccess)
      parent_->tensor_contract_error_ =
          detail::tensor_field_contract_error(std::move(normalized.error()), record());
    return *this;
  }
  record().tensor_layout = detail::tensor_representation(*normalized);
  if (normalized->storage == TensorOutputStorage::kRuntimePool) {
    record().tensor_allocation = detail::normalized_tensor_pool_bounds(*normalized);
  } else {
    record().tensor_allocation.reset();
  }
  record().payload_options.reset();
  if (normalized->transfer) {
    const auto& transfer = detail::normalized_tensor_transfer(*normalized);
    record().payload_options = TensorFieldTransferRecord{
        .max_inline_bytes = transfer.max_inline_bytes,
        .max_tensor_byte_span = transfer.max_staging_byte_span,
        .interface_tensor_emit_policy = transfer.foreign_emit_policy,
    };
  }
  record().tensor_contract = std::move(*normalized);
  return *this;
}
TensorFieldOutputSpecBuilder& TensorFieldOutputSpecBuilder::produces_tensor(
    const TensorOutputSpec& spec, TensorOutputDerivations derivations) {
  const bool derive_byte_span = derivations.max_byte_span.has_value();
  auto normalized = normalize_authored_tensor_output(
      spec,
      &derivations,
      TensorOutputDeclarationState{
          .existing = {.byte_span = authored_record().tensor_byte_span_expression.has_value(),
                       .memory_kind = authored_record().tensor_memory_kind_expression.has_value(),
                       .dtype = authored_record().tensor_dtype_expression.has_value()},
          .contract = record().tensor_contract.has_value()});
  if (!normalized) {
    if (parent_->tensor_contract_error_.code == ErrorCode::kSuccess)
      parent_->tensor_contract_error_ =
          detail::tensor_field_contract_error(std::move(normalized.error()), record());
    return *this;
  }
  record().tensor_layout = detail::tensor_representation(*normalized);
  if (derive_byte_span || normalized->storage != TensorOutputStorage::kRuntimePool) {
    record().tensor_allocation.reset();
  } else {
    record().tensor_allocation = detail::normalized_tensor_pool_bounds(*normalized);
  }
  record().payload_options.reset();
  if (normalized->transfer) {
    const auto& transfer = detail::normalized_tensor_transfer(*normalized);
    record().payload_options = TensorFieldTransferRecord{
        .max_inline_bytes = transfer.max_inline_bytes,
        .max_tensor_byte_span = transfer.max_staging_byte_span,
        .interface_tensor_emit_policy = transfer.foreign_emit_policy,
    };
  }
  record().tensor_contract = std::move(*normalized);
  authored_record().tensor_byte_span_expression = std::move(derivations.max_byte_span);
  authored_record().tensor_memory_kind_expression = std::move(derivations.memory_kind);
  authored_record().tensor_dtype_expression = std::move(derivations.dtype);
  return *this;
}

namespace detail {

[[nodiscard]] std::vector<std::string> schema_field_value_names(
    const SchemaEnumFieldDescriptor& field) {
  std::vector<std::string> names;
  for (std::uint32_t value = 0U; field.value_name != nullptr && value <= kMaximumSchemaFieldValue;
       ++value) {
    const char* name = field.value_name(value);
    if (name != nullptr && *name != '\0') {
      names.resize(value + 1U);
      names[value] = name;
    }
  }
  return names;
}

[[nodiscard]] AuthoredSchemaFieldConstraint authored_schema_field_constraint(
    SchemaFieldConstraintRecord record, const void* schema_type_token,
    std::span<const std::uint32_t> values) {
  AuthoredSchemaFieldConstraint result{
      .record = std::move(record),
      .schema_type_token = schema_type_token,
      .valid = !values.empty(),
  };
  for (const std::uint32_t value : values) {
    const bool named =
        value < result.record.value_names.size() && !result.record.value_names[value].empty();
    result.valid = result.valid && named;
    result.record.values |= named ? std::uint64_t{1U} << value : 0U;
  }
  return result;
}

[[nodiscard]] AuthoredSchemaFieldPreservation authored_schema_field_preservation(
    SchemaFieldPreservationRecord record, const void* schema_type_token,
    std::span<const SchemaFieldValueMapping> mappings, bool values_valid) {
  AuthoredSchemaFieldPreservation result{
      .record = std::move(record),
      .schema_type_token = schema_type_token,
      .valid = values_valid,
  };
  const auto& names = result.record.value_names;
  const auto named = [&](std::uint32_t value) {
    return value < names.size() && !names[value].empty();
  };
  std::uint64_t named_values = 0U;
  for (std::uint32_t value = 0U; value < names.size(); ++value) {
    named_values |= named(value) ? std::uint64_t{1U} << value : 0U;
  }
  std::uint64_t mapped = 0U;
  for (const auto& mapping : mappings) {
    const bool valid_from =
        named(mapping.from) && (mapped & (std::uint64_t{1U} << mapping.from)) == 0U;
    result.valid =
        result.valid && valid_from && mapping.to != 0U && (mapping.to & ~named_values) == 0U;
    mapped |= valid_from ? std::uint64_t{1U} << mapping.from : 0U;
    result.record.mappings.push_back(mapping);
  }
  std::ranges::sort(result.record.mappings, {}, &SchemaFieldValueMapping::from);
  return result;
}

AuthoredSchemaFieldConstraint authored_schema_field_constraint(
    const SchemaEnumFieldDescriptor& field, const void* schema_type_token,
    std::span<const std::uint32_t> values) {
  return authored_schema_field_constraint(
      SchemaFieldConstraintRecord{.field_id = field.field_id,
                                  .field_name = std::string{field.name},
                                  .value_names = schema_field_value_names(field)},
      schema_type_token,
      values);
}

AuthoredSchemaFieldPreservation authored_schema_field_preservation(
    const SchemaEnumFieldDescriptor& field, const void* schema_type_token,
    std::span<const SchemaFieldValueMapping> mappings) {
  return authored_schema_field_preservation(
      SchemaFieldPreservationRecord{.field_id = field.field_id,
                                    .field_name = std::string{field.name},
                                    .value_names = schema_field_value_names(field)},
      schema_type_token,
      mappings,
      field.value_name != nullptr);
}

}  // namespace detail

}  // namespace holoscan
