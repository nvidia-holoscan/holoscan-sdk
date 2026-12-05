/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <holoscan/core/tensor_contract_types.hpp>

namespace holoscan {

/// Largest enum value a schema field constraint can name; values are kept in a 64-bit set.
inline constexpr std::uint32_t kMaximumSchemaFieldValue = 63U;

/// @brief Select one enum field of a generated schema for a port constraint.
///
/// Generated schema traits publish readable constants of this type, such as
/// `schema::ImageFields::encoding`. The FlatBuffers field id is the canonical identity retained in
/// Graph and plan records; the field and value names are kept only for diagnostics.
///
/// @tparam SchemaT Owning generated schema type exposed on an Input or Output port.
/// @tparam EnumT Generated enum type of the field.
template <typename SchemaT, typename EnumT>
struct SchemaEnumFieldSelector {
  using schema_type = SchemaT;  ///< Owning generated schema type.
  using value_type = EnumT;     ///< Field enum type.

  std::uint16_t field_id{};  ///< Canonical FlatBuffers field id.
  std::string_view name;     ///< Schema field name, for diagnostics.
  /// Generated enum name lookup, for diagnostics; returns an empty string for an unnamed value.
  const char* (*value_name)(EnumT) = nullptr;
};

/// @brief Describe one constrainable enum field of a generated schema, for language bindings that
/// name fields at run time.
struct SchemaEnumFieldDescriptor {
  std::uint16_t field_id{};  ///< Canonical FlatBuffers field id.
  std::string_view name;     ///< Schema field name.
  /// Name of one enum value; an empty string for a value the enum does not name.
  const char* (*value_name)(std::uint32_t) noexcept = nullptr;
};

/// @brief Own one selecting Parameter value and the enum-field values it promises.
struct SchemaFieldMappingRecord {
  ParamScalarValue source;  ///< Exact selecting Boolean or enum value.
  std::uint64_t values{};   ///< Nonempty destination value set.
  friend bool operator==(const SchemaFieldMappingRecord&,
                         const SchemaFieldMappingRecord&) = default;
};

/// Pointer-free Parameter dependency and complete source mapping for one field promise.
using SchemaFieldExpressionRecord = TensorFactExpressionRecord<SchemaFieldMappingRecord>;

/// @brief Hold the values one schema enum field may take on a port.
///
/// On an output the values are a promise: every emitted message carries one of them. On an input
/// they are a requirement: every message must carry one of them. Compilation proves each
/// connection the way it proves Tensor facts: the producer's promised values must all be required
/// values, and a producer that promises nothing for a required field leaves it unproved. An
/// unproved connection admitted by CompileOptions::missing_field_evidence checks each
/// delivered value against the requirement.
struct SchemaFieldConstraintRecord {
  std::uint16_t field_id{};  ///< Canonical FlatBuffers field id.
  std::uint64_t values{};    ///< Bit v is set when enum value v is promised or admitted.
  TensorContractValueOrigin origin{TensorContractValueOrigin::kAuthored};  ///< Provenance.
  std::string field_name;                ///< Schema field name, for diagnostics.
  std::vector<std::string> value_names;  ///< Enum value names indexed by value, for diagnostics.

  std::optional<SchemaFieldExpressionRecord> parameter;  ///< Compile-time derivation, if authored.
  std::string parameter_projector;       ///< Stable projector identity for structured Parameters.
  std::string parameter_fallback_input;  ///< Same-Operator input used for a null projection.

  friend bool operator==(const SchemaFieldConstraintRecord&,
                         const SchemaFieldConstraintRecord&) = default;
};

/// @brief Author one changed value of a preserved schema enum field.
///
/// @tparam EnumT Generated enum type of the field.
template <typename EnumT>
struct SchemaEnumValueMapping {
  EnumT from{};                     ///< Value received on the preserved input.
  std::initializer_list<EnumT> to;  ///< Values the output may emit for it.
};

/// @brief Map one enum value an output receives on a preserved field to the values it may emit.
struct SchemaFieldValueMapping {
  std::uint32_t from{};  ///< Value received on the preserved input.
  std::uint64_t to{};    ///< Bit v is set when the output may emit value v for it.

  friend constexpr bool operator==(const SchemaFieldValueMapping&,
                                   const SchemaFieldValueMapping&) noexcept = default;
};

/// @brief Pass one schema enum field through from an input, optionally changing some values.
///
/// The output emits the value it received unless a mapping names that value; a resize that turns
/// a Bayer mosaic into an uninterpreted image maps each Bayer encoding to `CUSTOM`.
struct SchemaFieldPreservationRecord {
  std::uint16_t field_id{};                       ///< Canonical FlatBuffers field id.
  std::vector<SchemaFieldValueMapping> mappings;  ///< Changed values, in ascending `from` order.
  std::string field_name;                         ///< Schema field name, for diagnostics.
  std::vector<std::string> value_names;           ///< Enum value names indexed by value.
  /// Preserve only when this field has no resolved output promise.
  bool only_if_unstated{};

  friend bool operator==(const SchemaFieldPreservationRecord&,
                         const SchemaFieldPreservationRecord&) = default;
};

}  // namespace holoscan
