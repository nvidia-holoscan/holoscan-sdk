// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <concepts>
#include <initializer_list>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <holoscan/core/schema_field.hpp>
#include <holoscan/core/tensor_contract.hpp>

namespace holoscan {
class InputBase;
namespace detail {
struct AuthoredSchemaFieldExpression;
}  // namespace detail
template <typename EnumT>
class ParameterFieldExpression;
namespace detail {
template <typename EnumT>
AuthoredSchemaFieldExpression authored_schema_field_expression(
    const ParameterFieldExpression<EnumT>&);
}  // namespace detail

/// @brief Own one selecting Boolean or enum value and the field values it promises.
/// @tparam Source Exact selecting Parameter type.
/// @tparam EnumT Destination schema enum type.
template <typename Source, typename EnumT>
struct SchemaFieldCase {
  Source source;              ///< Selecting Parameter value.
  std::vector<EnumT> values;  ///< Nonempty output value set, copied at authoring.
};

/// @brief Map one Parameter value to one schema enum value.
template <typename Source, typename EnumT>
[[nodiscard]] SchemaFieldCase<Source, EnumT> field_case(Source source, EnumT value) {
  return {source, {value}};
}

/// @brief Map one Parameter value to several schema enum values.
template <typename Source, typename EnumT>
[[nodiscard]] SchemaFieldCase<Source, EnumT> field_case(Source source,
                                                        std::initializer_list<EnumT> values) {
  return {source, values};
}

/// @brief Carry an owned Parameter-derived schema enum-field promise.
/// @tparam EnumT Destination schema enum type.
/// @note Resolved during compilation; no callback or pointer enters the execution plan.
template <typename EnumT>
class ParameterFieldExpression {
 private:
  /// @brief Construct a cold expression for Core or a language binding.
  ParameterFieldExpression(
      detail::TensorFactParameterDependency parameter, std::vector<SchemaFieldMappingRecord> cases,
      std::vector<EnumT> envelope, std::string projector = {},
      std::optional<std::vector<EnumT>> (*evaluate)(const void*) noexcept = nullptr,
      detail::TensorByteSpanProjectorIdentity implementation = {})
      : parameter_(parameter),
        cases_(std::move(cases)),
        envelope_(std::move(envelope)),
        projector_(std::move(projector)),
        evaluate_(evaluate),
        implementation_(implementation) {}

 public:
  /// @brief Return the conservative setup-time union, owned by this expression.
  [[nodiscard]] std::span<const EnumT> envelope() const noexcept { return envelope_; }

  /// @brief Preserve this field from an input when the projection returns null.
  /// @param input Same-Operator input of the same schema as the output.
  /// @return An owned expression with a conditional preservation source.
  /// @note A non-null result remains authoritative; invalid projections still reject.
  [[nodiscard]] ParameterFieldExpression or_preserves(const InputBase& input) const {
    auto result = *this;
    result.fallback_input_ = &input;
    return result;
  }

 private:
  const InputBase* fallback_input_{};
  friend class TensorOutputSpecBuilder;
  detail::TensorFactParameterDependency parameter_;
  std::vector<SchemaFieldMappingRecord> cases_;
  std::vector<EnumT> envelope_;
  std::string projector_;
  std::optional<std::vector<EnumT>> (*evaluate_)(const void*) noexcept = nullptr;
  detail::TensorByteSpanProjectorIdentity implementation_;
  friend class detail::OperatorSpecCompilerAccess;
  template <auto... Path, typename Source, typename E>
  friend ParameterFieldExpression<E> parameter_field(
      ParamRef<Path...>, std::initializer_list<SchemaFieldCase<Source, E>>);
  template <auto Projector, auto Member, typename E>
  friend ParameterFieldExpression<E> parameter_projected_field(std::string_view, ParamRef<Member>,
                                                               std::initializer_list<E>);

  template <typename E>
  friend detail::AuthoredSchemaFieldExpression detail::authored_schema_field_expression(
      const ParameterFieldExpression<E>&);
};

/// @brief Derive an enum-field promise from a complete Boolean or closed-enum mapping.
/// @param reference Owning Operator's selecting Parameter field.
/// @param cases Exactly one case for every value in the Parameter's declared domain.
/// @return Owned expression whose setup promise is the union of its cases.
/// @note The Parameter must be compile-time or recompile-required and nonsensitive.
template <auto... MemberPath, typename Source, typename EnumT>
[[nodiscard]] ParameterFieldExpression<EnumT> parameter_field(
    ParamRef<MemberPath...> reference,
    std::initializer_list<SchemaFieldCase<Source, EnumT>> cases) {
  (void)reference;
  using Model = detail::TensorFactParameterDependencyModel<MemberPath...>;
  static_assert(std::same_as<typename Model::Value, Source>);
  static_assert(std::same_as<Source, bool> || std::is_enum_v<Source>);
  static_assert(std::is_enum_v<EnumT>);
  std::vector<SchemaFieldMappingRecord> copied;
  std::vector<EnumT> envelope;
  for (const auto& item : cases) {
    std::uint64_t mask = 0U;
    bool valid = true;
    for (const auto value : item.values) {
      const auto numeric = static_cast<std::uint64_t>(value);
      if (numeric > kMaximumSchemaFieldValue) {
        valid = false;
        continue;
      }
      mask |= std::uint64_t{1U} << numeric;
      envelope.push_back(value);
    }
    copied.push_back({ParamScalarValue::from(item.source), valid ? mask : 0U});
  }
  constexpr auto source = std::same_as<Source, bool> ? detail::TensorFactParameterSource::kBoolean
                                                     : detail::TensorFactParameterSource::kEnum;
  return {Model::template make<source>(), std::move(copied), std::move(envelope)};
}

/// @brief Project one structured Parameter into a finite schema-field envelope.
/// @param stable_id Versioned semantic identity, changed whenever projection behavior changes.
/// @param reference Owning Parameter whose complete value the projector receives.
/// @param envelope Every value the projector may return; every result is checked against it.
/// @return Owned expression. A null projection leaves the field unstated (for an optional mode).
/// @note Projector must return an optional vector of schema enum values. It runs
/// only during compilation. Empty or out-of-envelope results reject; null means no promise.
template <auto Projector, auto Member, typename EnumT>
[[nodiscard]] ParameterFieldExpression<EnumT> parameter_projected_field(
    std::string_view stable_id, ParamRef<Member> reference, std::initializer_list<EnumT> envelope) {
  (void)reference;
  using Root = typename detail::MemberPointerTraits<decltype(Member)>::Owner;
  using Value = std::remove_cvref_t<decltype(std::declval<Root>().*Member)>;
  static_assert(
      std::is_invocable_r_v<std::optional<std::vector<EnumT>>, decltype(Projector), const Value&>);
  detail::TensorFactParameterDependency parameter{
      .root_type_token = &detail::kParameterTypeToken<Root>,
      .root_schema = []() noexcept { return param_schema_descriptor<Root>(); },
      .root_field = &detail::declared_member_descriptor<Member>,
      .final_field = &detail::declared_member_descriptor<Member>,
      .member_full_ids = &detail::param_member_full_ids<Member>,
      .canonical_path = &detail::canonical_param_path<Member>,
      .has_sensitive_member = &detail::param_path_has_sensitive_member<Member>,
      // Only identity is shared with scalar mappings; structured reads use the typed projector.
      .read_initial = [](const void*, ParamScalarValue&) noexcept { return false; },
  };
  return {parameter,
          {},
          std::vector<EnumT>(envelope),
          std::string{stable_id},
          [](const void* aggregate) noexcept -> std::optional<std::vector<EnumT>> {
            if (aggregate == nullptr)
              return std::vector<EnumT>{};
            try {
              return Projector(static_cast<const Root*>(aggregate)->*Member);
            } catch (...) {
              return std::vector<EnumT>{};
            }
          },
          detail::ParameterProjectorIdentityModel<Projector>::implementation_identity()};
}

}  // namespace holoscan
