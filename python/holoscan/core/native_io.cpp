/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "native_io.hpp"
#include "clocks.hpp"
#include "core/foreign_operator_spec_internal.hpp"
#include "readiness_bridge.hpp"

#include <fmt/format.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <holoscan/authoring/register_payload.hpp>
#include <holoscan/authoring/registry.hpp>
#include <holoscan/core/domain/tensor.hpp>
#include <holoscan/core/errors.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/foreign_operator.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/lifecycle_control.hpp>
#include <holoscan/core/tag.hpp>
#include <holoscan/core/tensor_output_loan.hpp>

#include "dl_converter.hpp"
#include "errors.hpp"
#include "graph.hpp"
#include "graph_pydoc.hpp"
#include "imported_tensor.hpp"
#include "lifecycle_authoring.hpp"
#include "module_name.hpp"
#include "native_operator.hpp"
#include "payload.hpp"
#include "py_object_payload.hpp"
#include "schema_value.hpp"
#include "tensor_authoring.hpp"

namespace holoscan {

// Pairs one immutable declaration with its run-specific reference and optional Tensor converter.
// Setup assigns `reference` once; the entry then stays fixed for the lifetime of its bindings.
struct NativePortBinding {
  NativePortDefinition definition;
  std::optional<authoring::OpaquePortRef> reference;
  GilSafeObject view_converter;
  // Whether the payload is the process-local Python object type, resolved once per declaration.
  bool py_object{};
  bool tensor_spec_authored{};
};

namespace {

// Rejects a Tensor-only class-attribute keyword on a port that does not carry Tensors.
void require_tensor_port(const authoring::RegisteredPayloadType& payload, const char* keyword) {
  if (payload.identity.kind != PayloadIdentityKind::kTensor) {
    throw nb::type_error((std::string(keyword) + " requires a Tensor port").c_str());
  }
}

// Whether a class-attribute value follows the Mapping protocol, as the published signatures
// allow, rather than being an iterable of names.
[[nodiscard]] bool is_mapping(nb::handle value) {
  return nb::isinstance<nb::dict>(value) ||
         nb::isinstance(value, nb::module_::import_("collections.abc").attr("Mapping"));
}

// Copies a mapping's items through the Mapping protocol.
[[nodiscard]] nb::dict mapping_items(nb::handle mapping) {
  nb::dict copy;
  for (const nb::handle item : nb::iter(mapping.attr("items")())) {
    const auto pair = nb::cast<nb::tuple>(item);
    copy[pair[0]] = pair[1];
  }
  return copy;
}

// Return an immutable view of the owned mapping, preserving an absent option as None.
[[nodiscard]] nb::object readonly_mapping(nb::handle mapping) {
  if (mapping.is_none())
    return nb::none();
  return nb::module_::import_("types").attr("MappingProxyType")(mapping);
}

// Reads a field's value or values once into an owned tuple, so a class declaration states the same
// values for every operator built from it, whatever the caller later does to an iterator or list.
// A single value, or one that is not iterable, is kept for the authoring check to report. An error
// raised while reading the values rejects the declaration rather than keeping a partly read
// iterator.
[[nodiscard]] nb::object snapshot_field_values(nb::handle values) {
  if (values.is_none() || nb::isinstance<nb::int_>(values) || nb::isinstance<nb::str>(values)) {
    return nb::borrow<nb::object>(values);
  }
  PyObject* const iterator = PyObject_GetIter(values.ptr());
  if (iterator == nullptr) {
    if (!PyErr_ExceptionMatches(PyExc_TypeError)) {
      throw nb::python_error();
    }
    PyErr_Clear();
    return nb::borrow<nb::object>(values);
  }
  const auto read = nb::steal<nb::object>(iterator);
  PyObject* const owned = PySequence_Tuple(read.ptr());
  if (owned == nullptr) {
    throw nb::python_error();
  }
  return nb::steal<nb::object>(owned);
}

// Own a mapping independently of caller containers. Resolve its Parameter in the owning setup.
class PyParameterField {
 public:
  PyParameterField(std::string parameter, nb::handle mapping) : parameter_(std::move(parameter)) {
    if (parameter_.empty() || !is_mapping(mapping))
      throw nb::type_error("ParameterField requires a Parameter name and a complete mapping");
    for (const auto& [source, values] : mapping_items(mapping)) {
      if (!nb::isinstance<nb::int_>(source))
        throw nb::type_error("ParameterField mapping keys must be Boolean or integer enum values");
      mapping_[source] = snapshot_field_values(values);
    }
    if (mapping_.size() == 0U)
      throw nb::value_error("ParameterField mapping must not be empty");
  }
  const std::string& parameter() const noexcept { return parameter_; }
  nb::object mapping() const { return readonly_mapping(mapping_); }
  const nb::dict& cases() const noexcept { return mapping_; }

 private:
  std::string parameter_;
  nb::dict mapping_;
};

// Copies one preserved field's {input value: output values} mapping, reading each output value set
// once. None preserves every value unchanged.
[[nodiscard]] nb::object snapshot_field_mappings(nb::handle mappings) {
  if (mappings.is_none()) {
    return nb::none();
  }
  if (!is_mapping(mappings)) {
    throw nb::type_error("preserved field values must map input values to output values");
  }
  nb::dict copy;
  for (const auto& [from, to] : mapping_items(mappings)) {
    copy[from] = snapshot_field_values(to);
  }
  return copy;
}

// Copies a class-attribute {field name: values} mapping so later caller edits cannot change it.
[[nodiscard]] nb::object static_field_values(nb::handle field_values,
                                             const authoring::RegisteredPayloadType& payload) {
  if (field_values.is_none()) {
    return nb::none();
  }
  if (payload.identity.kind != PayloadIdentityKind::kSchema ||
      payload.author_field_constraint == nullptr) {
    throw nb::type_error("field_values requires a schema port with constrainable fields");
  }
  if (!is_mapping(field_values)) {
    throw nb::type_error("field_values must map schema field names to values");
  }
  nb::dict copy;
  for (const auto& [field, values] : mapping_items(field_values)) {
    if (!nb::isinstance<nb::str>(field)) {
      throw nb::type_error("field_values must map schema field names to values");
    }
    copy[field] = snapshot_field_values(values);
  }
  return copy;
}

// Shared identity, Tensor and schema facets of a Python class-attribute port declaration.
// A single-field schema is unambiguous; multi-field schemas require an explicit field.
[[nodiscard]] const authoring::RegisteredDescriptorTensorField& input_tensor_field(
    const authoring::RegisteredPayloadType& payload, const std::optional<std::string>& name) {
  const auto fields = payload.descriptor_tensor_fields;
  if ((!name && fields.size() == 1U))
    return fields.front();
  if (name) {
    const auto found =
        std::ranges::find(fields, *name, &authoring::RegisteredDescriptorTensorField::name);
    if (found != fields.end())
      return *found;
  }
  std::string message = name
                            ? "unknown Tensor field '" + *name + "'; Tensor fields:"
                            : "tensor_spec requires a Tensor port or a single-Tensor schema; "
                              "select field= explicitly for multiple Tensor fields; Tensor fields:";
  for (const auto& field : fields)
    message += " " + std::string{field.name};
  if (name)
    throw nb::value_error(message.c_str());
  throw nb::type_error(message.c_str());
}

class PyPortDescriptor {
 public:
  PyPortDescriptor(std::string name, const authoring::RegisteredPayloadType* payload,
                   nb::handle schema_type, std::string cache_prefix)
      : name_(std::move(name)),
        inferred_name_(name_.empty()),
        payload_(payload),
        schema_type_(nb::borrow<nb::object>(schema_type)),
        cache_prefix_(std::move(cache_prefix)),
        port_cache_key_(nb::str((cache_prefix_ + name_).c_str())) {}

  void set_name(nb::handle, const std::string& attribute) {
    if (inferred_name_ && !attribute_.empty() && attribute_ != attribute) {
      throw nb::value_error("a port descriptor cannot be reused for different attributes");
    }
    attribute_ = attribute;
    if (name_.empty()) {
      name_ = attribute;
      port_cache_key_ = nb::str((cache_prefix_ + name_).c_str());
    }
  }
  [[nodiscard]] nb::object tensor_spec() const {
    if (tensor_spec_.is_none())
      return nb::none();
    if (nb::isinstance<PyTensorInputSpec>(tensor_spec_))
      return nb::cast(nb::cast<const PyTensorInputSpec&>(tensor_spec_), nb::rv_policy::copy);
    return nb::cast(nb::cast<const PyTensorOutputSpec&>(tensor_spec_), nb::rv_policy::copy);
  }
  [[nodiscard]] std::optional<TensorFact> discover_facts() const noexcept {
    return discover_facts_;
  }
  [[nodiscard]] nb::object field_values() const { return readonly_mapping(field_values_); }
  [[nodiscard]] const std::string& name() const noexcept { return name_; }
  [[nodiscard]] const std::string& attribute() const noexcept { return attribute_; }
  [[nodiscard]] const authoring::RegisteredPayloadType& payload() const noexcept {
    return *payload_;
  }
  [[nodiscard]] nb::object schema_type() const { return schema_type_; }
  [[nodiscard]] nb::handle port_cache_key() const noexcept { return port_cache_key_; }

 protected:
  template <typename Spec>
  void assign_tensor_spec(std::optional<Spec> value) {
    if (value) {
      if (payload_->identity.kind != PayloadIdentityKind::kTensor) {
        if constexpr (std::same_as<Spec, PyTensorInputSpec>) {
          (void)input_tensor_field(*payload_, std::nullopt);
        } else {
          throw nb::type_error("tensor_spec requires a Tensor output port");
        }
      }
      tensor_spec_ = nb::cast(std::move(*value));
    }
  }
  void initialize_facets(std::optional<TensorFact> discover_facts, nb::handle field_values) {
    if (discover_facts) {
      require_tensor_port(*payload_, "discover_facts");
      discover_facts_ = discover_facts;
    }
    field_values_ = static_field_values(field_values, *payload_);
  }

 private:
  std::string name_;
  bool inferred_name_{};
  std::string attribute_;
  nb::object tensor_spec_{nb::none()};
  std::optional<TensorFact> discover_facts_;
  nb::object field_values_{nb::none()};
  const authoring::RegisteredPayloadType* payload_{};
  nb::object schema_type_;
  std::string cache_prefix_;
  nb::str port_cache_key_;
};

// Python declaration descriptor for one typed input and its optional array-library view.
class PyInputDescriptor : public PyPortDescriptor {
 public:
  PyInputDescriptor(std::string name, const authoring::RegisteredPayloadType* payload,
                    nb::handle view, nb::handle schema_type,
                    std::optional<PyTensorInputSpec> tensor_spec = {},
                    std::optional<TensorFact> discover_facts = {},
                    nb::handle field_values = nb::none())
      : PyPortDescriptor(std::move(name), payload, schema_type, "_holoscan_input:"),
        view_(nb::borrow<nb::object>(view)) {
    set_tensor_spec(std::move(tensor_spec));
    initialize_facets(discover_facts, field_values);
    if (!field_values.is_none()) {
      for (const auto& [field, values] : mapping_items(field_values)) {
        if (nb::isinstance<PyParameterField>(values))
          throw nb::type_error(
              "ParameterField is an output promise; input field_values are requirements");
      }
    }
  }
  void set_tensor_spec(std::optional<PyTensorInputSpec> value) {
    assign_tensor_spec(std::move(value));
  }
  [[nodiscard]] nb::object view() const { return view_; }

 private:
  nb::object view_;
};

// A class-attribute declaration that an output passes facts and fields of one input through.
// Typed whole-schema selection; the public constant is hs.ALL_FIELDS.
enum class PyFieldSelection { kAllFields };

class PyPreserve {
 public:
  PyPreserve(nb::handle input, std::optional<TensorFact> facts, nb::handle axis_layouts,
             nb::handle fields)
      : input_(nb::borrow<nb::object>(input)),
        facts_(facts),
        fields_supplied_(!fields.is_none()),
        all_fields_(nb::isinstance<PyFieldSelection>(fields)) {
    if (!nb::isinstance<PyInputDescriptor>(input) && !nb::isinstance<nb::str>(input)) {
      throw nb::type_error("Preserve input must be a holoscan.Input class attribute or its name");
    }
    if (!axis_layouts.is_none()) {
      if (!is_mapping(axis_layouts)) {
        throw nb::type_error("axis_layouts must map input axis layouts to output axis layouts");
      }
      axis_layouts_ = mapping_items(axis_layouts);
      if (nb::len(axis_layouts_) == 0U)
        throw nb::value_error("axis_layouts must contain at least one layout mapping");
    }
    // A field list preserves each value unchanged; a mapping states how values change. A mapping
    // is recognized before an iterable, whose items would otherwise be read as field names.
    nb::dict copied_fields;
    if (all_fields_) {
      // No enumeration is captured here: Core expands the generated schema at setup.
    } else if (is_mapping(fields)) {
      for (const auto& [field, mappings] : mapping_items(fields)) {
        copied_fields[field] = snapshot_field_mappings(mappings);
      }
    } else if (!fields.is_none()) {
      if (nb::isinstance<nb::str>(fields)) {
        throw nb::type_error("fields must be an iterable of field names or a mapping");
      }
      for (nb::handle field : nb::iter(fields)) {
        copied_fields[field] = nb::none();
      }
    }
    for (const auto& [field, unused] : copied_fields) {
      if (!nb::isinstance<nb::str>(field)) {
        throw nb::type_error("preserved field names must be strings");
      }
    }
    if (fields_supplied_ && !all_fields_ && nb::len(copied_fields) == 0U)
      throw nb::value_error("fields must contain at least one field name");
    fields_ = std::move(copied_fields);
    if (nb::isinstance<PyInputDescriptor>(input_)) {
      const auto& source = nb::cast<const PyInputDescriptor&>(input_).payload();
      if (preserves_tensor_facts() && source.identity.kind != PayloadIdentityKind::kTensor &&
          source.descriptor_tensor_fields.size() != 1U)
        throw nb::type_error(
            "preserves input requires a Tensor or a schema with exactly one "
            "Tensor field; use fields= for schema-field-only preservation");
      if (all_fields_ && (source.identity.kind != PayloadIdentityKind::kSchema ||
                          source.descriptor_tensor_fields.empty()))
        throw nb::type_error("ALL_FIELDS requires a descriptor schema payload");
      for (const auto& [field, unused] : fields_) {
        const auto name = nb::cast<std::string>(field);
        if (source.author_field_preservation == nullptr ||
            !source.author_field_preservation(name, {}))
          throw nb::value_error(
              fmt::format("preserves input has no constrainable field '{}'", name).c_str());
      }
    }
  }

  [[nodiscard]] nb::object input() const { return input_; }
  [[nodiscard]] std::optional<TensorFact> facts() const noexcept { return facts_; }
  [[nodiscard]] nb::object axis_layouts() const { return readonly_mapping(axis_layouts_); }
  [[nodiscard]] bool all_fields() const noexcept { return all_fields_; }
  [[nodiscard]] nb::object fields() const {
    if (all_fields_)
      return nb::cast(PyFieldSelection::kAllFields);
    nb::dict snapshot;
    for (const auto& [field, mappings] : fields_)
      snapshot[field] = readonly_mapping(mappings);
    return readonly_mapping(snapshot);
  }
  [[nodiscard]] bool preserves_tensor_facts() const noexcept {
    return facts_.has_value() || !fields_supplied_ || !axis_layouts_.is_none();
  }

 private:
  nb::object input_;
  std::optional<TensorFact> facts_;
  nb::object axis_layouts_{nb::none()};
  nb::dict fields_;
  bool fields_supplied_{};
  bool all_fields_{};
};

// Own one preservation entry or consume an iterable once when the descriptor is declared.
[[nodiscard]] nb::object static_preserves(nb::handle preserves) {
  if (preserves.is_none())
    return nb::none();
  nb::list result;
  if (nb::isinstance<PyPreserve>(preserves)) {
    result.append(preserves);
    return nb::tuple(result);
  }
  constexpr const char* kExpected = "preserves takes a holoscan.Preserve or an iterable of them";
  PyObject* const raw = PyObject_GetIter(preserves.ptr());
  if (raw == nullptr) {
    if (PyErr_ExceptionMatches(PyExc_TypeError)) {
      PyErr_Clear();
      throw nb::type_error(kExpected);
    }
    throw nb::python_error();
  }
  const auto iterator = nb::steal<nb::object>(raw);
  while (PyObject* value = PyIter_Next(iterator.ptr())) {
    const auto entry = nb::steal<nb::object>(value);
    if (!nb::isinstance<PyPreserve>(entry))
      throw nb::type_error(kExpected);
    result.append(entry);
  }
  if (PyErr_Occurred() != nullptr)
    throw nb::python_error();
  return nb::tuple(result);
}

// Tensor defaults and explicit Tensor selections require one unambiguous Tensor output.
void validate_static_preserves(nb::handle preserves,
                               const authoring::RegisteredPayloadType& payload,
                               std::string_view name) {
  if (preserves.is_none())
    return;
  for (const nb::handle entry : nb::iter(preserves)) {
    const auto& preserve = nb::cast<const PyPreserve&>(entry);
    if (preserve.preserves_tensor_facts() &&
        payload.identity.kind != PayloadIdentityKind::kTensor &&
        payload.descriptor_tensor_fields.size() != 1U) {
      throw nb::type_error(
          fmt::format("preserves on {} requires a Tensor or a schema "
                      "with exactly one Tensor field; "
                      "use fields= for schema-field-only preservation",
                      name.empty() ? "this output" : fmt::format("output '{}'", name))
              .c_str());
    }
    if (preserve.all_fields()) {
      if (payload.identity.kind != PayloadIdentityKind::kSchema ||
          payload.descriptor_tensor_fields.empty())
        throw nb::type_error("ALL_FIELDS requires a descriptor schema payload");
      continue;
    }
    for (const auto& [field, unused] : mapping_items(preserve.fields())) {
      const auto field_name = nb::cast<std::string>(field);
      if (payload.author_field_preservation == nullptr ||
          !payload.author_field_preservation(field_name, {}))
        throw nb::value_error(
            fmt::format("preserves on {} has no constrainable field '{}'",
                        name.empty() ? "this output" : fmt::format("output '{}'", name),
                        field_name)
                .c_str());
    }
  }
}

// Python declaration descriptor for one typed output port on a hosted operator class.
class PyOutputDescriptor : public PyPortDescriptor {
 public:
  PyOutputDescriptor(std::string name, const authoring::RegisteredPayloadType* payload,
                     nb::handle schema_type, std::optional<PyTensorOutputSpec> tensor_spec = {},
                     nb::handle preserves = nb::none(),
                     std::optional<TensorFact> discover_facts = {},
                     nb::handle field_values = nb::none())
      : PyPortDescriptor(std::move(name), payload, schema_type, "_holoscan_output:") {
    set_tensor_spec(std::move(tensor_spec));
    preserves_ = static_preserves(preserves);
    validate_static_preserves(preserves_, this->payload(), this->name());
    initialize_facets(discover_facts, field_values);
  }
  void set_tensor_spec(std::optional<PyTensorOutputSpec> value) {
    assign_tensor_spec(std::move(value));
  }
  [[nodiscard]] nb::object preserves() const { return preserves_; }

 private:
  nb::object preserves_{nb::none()};
};

// Configures required and optional lifecycle methods for one Python-defined operator.
class PyNativeLifecycleBuilder {
 public:
  explicit PyNativeLifecycleBuilder(PyCallbackBorrow<PyLifecycleHookBindings> bindings)
      : bindings_(std::move(bindings)) {}

  PyNativeLifecycleBuilder& stage(LifecycleStage stage, std::string method) {
    bindings_.with_value("AUTHORING_OPERATOR_SPEC_EXPIRED",
                         [&](auto& bindings) { bindings.bind(stage, method, true); });
    return *this;
  }

  PyNativeLifecycleBuilder& optional(LifecycleStage stage, std::string method) {
    bindings_.with_value("AUTHORING_OPERATOR_SPEC_EXPIRED",
                         [&](auto& bindings) { bindings.bind(stage, method, false); });
    return *this;
  }

 private:
  PyCallbackBorrow<PyLifecycleHookBindings> bindings_;
};

// Raises one field-attributed authoring error for invalid Python publication options.
[[noreturn]] void throw_emit_option_error(std::string_view token, std::string_view field) {
  throw RuntimeError{
      Error{ErrorCode::kInvalidArgument, std::string{token} + " field_name=" + std::string{field}}};
}

// Uses Python's repr so optional fields retain native None and enum formatting.
[[nodiscard]] std::string python_repr(nb::handle value) {
  return nb::cast<std::string>(nb::repr(value));
}

// Owns publication overrides and merges omitted fields from forwarded sample metadata.
class PyEmitOptions {
 public:
  PyEmitOptions(nb::handle capture_time, nb::handle frame_id, nb::handle trace_id,
                nb::handle flags) {
    if (!capture_time.is_none()) {
      capture_time_ = nb::cast<TimePoint>(capture_time);
    }
    if (!frame_id.is_none()) {
      frame_id_ = python_uint64(frame_id, "frame_id");
    }
    if (!trace_id.is_none()) {
      trace_id_ = python_uint64(trace_id, "trace_id");
    }
    if (!flags.is_none()) {
      flags_ = nb::cast<SampleFlags>(flags);
    }
  }

  explicit PyEmitOptions(const EmitOptions& options, bool authoritative)
      : capture_time_(options.capture_time),
        frame_id_(options.frame_id),
        trace_id_(options.trace ? std::optional{options.trace->trace_id} : std::nullopt),
        flags_(options.flags),
        authoritative_(authoritative) {}

  [[nodiscard]] nb::object capture_time() const {
    return capture_time_ ? nb::cast(*capture_time_) : nb::none();
  }
  [[nodiscard]] nb::object frame_id() const {
    return frame_id_ ? nb::cast(*frame_id_) : nb::none();
  }
  [[nodiscard]] nb::object trace_id() const {
    return trace_id_ ? nb::cast(*trace_id_) : nb::none();
  }
  [[nodiscard]] nb::object flags() const { return flags_ ? nb::cast(*flags_) : nb::none(); }
  [[nodiscard]] bool authoritative() const noexcept { return authoritative_; }

  [[nodiscard]] bool equals(const PyEmitOptions& other) const noexcept {
    return capture_time_ == other.capture_time_ && frame_id_ == other.frame_id_ &&
           trace_id_ == other.trace_id_ && flags_ == other.flags_ &&
           authoritative_ == other.authoritative_;
  }

  [[nodiscard]] std::string repr() const {
    return "EmitOptions(capture_time=" + python_repr(capture_time()) +
           ", frame_id=" + python_repr(frame_id()) + ", trace_id=" + python_repr(trace_id()) +
           ", flags=" + python_repr(flags()) +
           ", authoritative=" + (authoritative_ ? "True" : "False") + ")";
  }

  [[nodiscard]] Py_hash_t hash() const {
    return nb::hash(
        nb::make_tuple(capture_time(), frame_id(), trace_id(), flags(), authoritative_));
  }

  [[nodiscard]] EmitOptions value() const noexcept {
    return EmitOptions{
        .capture_time = capture_time_,
        .frame_id = frame_id_,
        .trace = trace_id_ ? std::optional{TraceContext::root(*trace_id_)} : std::nullopt,
        .flags = flags_.value_or(SampleFlags::kNone),
    };
  }

  [[nodiscard]] EmitOptions merge(const SampleMetadata& metadata) const {
    if (authoritative_) {
      throw RuntimeError{Error{ErrorCode::kInvalidArgument,
                               "PYTHON_FORWARD_AUTHORITATIVE_OPTIONS_UNSUPPORTED use=Output.emit"}};
    }
    const std::optional<TimePoint> forwarded_capture =
        metadata.source_clock_id.valid() ? std::optional{metadata.capture_time()} : std::nullopt;
    const std::optional<std::uint64_t> forwarded_frame =
        metadata.frame_id != 0U ? std::optional{metadata.frame_id} : std::nullopt;
    const std::optional<TraceContext> forwarded_trace =
        metadata.trace_id != 0U ? std::optional{TraceContext::root(metadata.trace_id)}
                                : std::nullopt;
    return EmitOptions{
        .capture_time = capture_time_.has_value() ? capture_time_ : forwarded_capture,
        .frame_id = frame_id_.has_value() ? frame_id_ : forwarded_frame,
        .trace =
            trace_id_.has_value() ? std::optional{TraceContext::root(*trace_id_)} : forwarded_trace,
        .flags = flags_.value_or(metadata.flags),
    };
  }

 private:
  [[nodiscard]] static std::uint64_t python_uint64(nb::handle value, std::string_view field) {
    if (nb::isinstance<nb::bool_>(value)) {
      throw_emit_option_error("AUTHORING_PARAMETER_TYPE_MISMATCH", field);
    }
    PyObject* const indexed = PyNumber_Index(value.ptr());
    if (indexed == nullptr) {
      PyErr_Clear();
      throw_emit_option_error("AUTHORING_PARAMETER_TYPE_MISMATCH", field);
    }
    const nb::object owner = nb::steal<nb::object>(indexed);
    const unsigned long long converted =  // NOLINT(runtime/int)
        PyLong_AsUnsignedLongLong(owner.ptr());
    if (converted == static_cast<unsigned long long>(-1) && PyErr_Occurred() != nullptr) {
      PyErr_Clear();
      throw_emit_option_error("PARAM_VALIDATION_FAILED category=out_of_range", field);
    }
    return static_cast<std::uint64_t>(converted);
  }

  std::optional<TimePoint> capture_time_;
  std::optional<std::uint64_t> frame_id_;
  std::optional<std::uint64_t> trace_id_;
  std::optional<SampleFlags> flags_;
  bool authoritative_{};
};

// Normalizes None or validates the public EmitOptions wrapper before publication.
[[nodiscard]] PyEmitOptions python_emit_options(nb::handle value) {
  if (value.is_none()) {
    return PyEmitOptions{nb::none(), nb::none(), nb::none(), nb::none()};
  }
  if (!nb::isinstance<PyEmitOptions>(value)) {
    throw_emit_option_error("PYTHON_EMIT_OPTIONS_REQUIRED", "options");
  }
  return nb::cast<const PyEmitOptions&>(value);
}

[[nodiscard]] const authoring::OpaquePortRef& required_port_reference(
    const NativePortBinding& binding) {
  if (!binding.reference.has_value()) {
    throw RuntimeError{Error{ErrorCode::kNotReady, "FOREIGN_OPERATOR_PORT_NOT_BOUND"}};
  }
  return binding.reference.value();
}

}  // namespace

nb::object python_authoritative_emit_options_from_native(const EmitOptions& options) {
  return nb::cast(PyEmitOptions{options, true});
}

// Owns scalar or Tensor sample data together with copied selection metadata.
class PySample {
 public:
  explicit PySample(authoring::ForeignScalarSample sample)
      : data_(sample.has_data ? payload_scalar_to_python(sample.data) : nb::none()),
        metadata_(sample.metadata),
        stale_(sample.is_stale),
        missing_(sample.is_missing) {}

  PySample(authoring::ForeignTensorSample sample, const GilSafeObject& converter)
      : metadata_(sample.metadata), stale_(sample.is_stale), missing_(sample.is_missing) {
    if (!sample.has_data) {
      data_ = nb::none();
      return;
    }
    track_python_tensor(sample.data);
    nb::object tensor = nb::cast(std::make_shared<Tensor>(std::move(sample.data)));
    data_ = converter ? converter.borrow()(tensor) : std::move(tensor);
  }

  explicit PySample(const authoring::ForeignObjectSample& sample)
      : metadata_(sample.metadata), stale_(sample.is_stale), missing_(sample.is_missing) {
    if (!sample.has_data) {
      data_ = nb::none();
      return;
    }
    const PyObjectPayload* const payload = sample.data.get<PyObjectPayload>();
    if (payload == nullptr) {
      throw RuntimeError{Error{ErrorCode::kProtocolError, "AUTHORING_PAYLOAD_VALUE_TYPE_MISMATCH"}};
    }
    data_ = payload->borrow();
  }

  PySample(const authoring::ForeignSchemaSample& sample, const GilSafeObject& schema_type)
      : metadata_(sample.metadata), stale_(sample.is_stale), missing_(sample.is_missing) {
    data_ = sample.has_data ? materialize_python_schema(sample.data, schema_type) : nb::none();
  }

  PySample(const authoring::ForeignPodSample& sample, const authoring::RegisteredPayloadType& row)
      : data_(sample.has_data ? nb::object(payload_pod_to_python(*row.identity.pod,
                                                                 row.pod_array_fields, sample.data))
                              : nb::none()),
        metadata_(sample.metadata),
        stale_(sample.is_stale),
        missing_(sample.is_missing) {}

  [[nodiscard]] nb::object data() const { return data_; }
  [[nodiscard]] const SampleMetadata& metadata() const noexcept { return metadata_; }
  [[nodiscard]] bool is_stale() const noexcept { return stale_; }
  [[nodiscard]] bool is_missing() const noexcept { return missing_; }

 private:
  nb::object data_;
  SampleMetadata metadata_{};
  bool stale_{};
  bool missing_{};
};

nb::object python_sample(authoring::ForeignScalarSample sample) {
  return nb::cast(PySample{std::move(sample)});
}

nb::object python_sample(const authoring::ForeignObjectSample& sample) {
  return nb::cast(PySample{sample});
}

nb::object python_sample(const authoring::ForeignSchemaSample& sample, nb::handle schema_type) {
  return nb::cast(PySample{std::move(sample), GilSafeObject{schema_type}});
}

nb::object python_sample(authoring::ForeignTensorSample sample) {
  return nb::cast(PySample{std::move(sample), GilSafeObject{}});
}

// Owns per-instance ports, conversion callbacks, parameter projection, and active execution state.
class PyNativeOperatorBindings {
 public:
  PyNativeOperatorBindings(std::vector<NativePortDefinition> definitions,
                           const std::vector<NativeSourceDefinition>& sources,
                           const std::vector<NativeResourceDefinition>& resources,
                           HostedParameterSnapshot parameters,
                           ParameterByteSpanResolver parameter_byte_span_resolver,
                           ParameterMemoryKindResolver parameter_memory_kind_resolver)
      : sources_(sources),
        resources_(resources),
        parameters_(std::move(parameters)),
        parameter_byte_span_resolver_(std::move(parameter_byte_span_resolver)),
        parameter_memory_kind_resolver_(std::move(parameter_memory_kind_resolver)) {
    for (auto& definition : definitions) {
      std::string port_name = definition.port_name;
      order_.push_back(port_name);
      GilSafeObject converter = resolve_view_converter(definition.view);
      const bool py_object = detail::is_py_object_payload_identity(definition.payload->identity);
      ports_.emplace(std::move(port_name),
                     NativePortBinding{.definition = std::move(definition),
                                       .view_converter = std::move(converter),
                                       .py_object = py_object});
    }
  }

  [[nodiscard]] NativeResourceDeclarations& resources() noexcept { return resources_; }

  [[nodiscard]] NativeReadinessDeclarations& sources() noexcept { return sources_; }

  [[nodiscard]] NativePortBinding& port(std::string_view name) {
    const auto found = ports_.find(name);
    if (found == ports_.end()) {
      throw RuntimeError{
          Error{ErrorCode::kNotFound, "AUTHORING_OPERATOR_PORT_UNKNOWN name=" + std::string(name)}};
    }
    return found->second;
  }

  [[nodiscard]] const std::vector<std::string>& order() const noexcept { return order_; }

  [[nodiscard]] TensorByteSpanExpression parameter_byte_span(nb::handle parameter,
                                                             bool shape) const {
    if (!parameter_byte_span_resolver_) {
      throw RuntimeError{
          Error{ErrorCode::kInvalidArgument, "GRAPH_TENSOR_BYTE_SPAN_DEPENDENCY_INVALID"}};
    }
    return parameter_byte_span_resolver_(parameter, shape);
  }

  [[nodiscard]] TensorMemoryKindExpression parameter_memory_kind(nb::handle parameter,
                                                                 MemoryKind when_false,
                                                                 MemoryKind when_true) const {
    if (!parameter_memory_kind_resolver_) {
      throw RuntimeError{
          Error{ErrorCode::kInvalidArgument, "GRAPH_TENSOR_MEMORY_KIND_DEPENDENCY_INVALID"}};
    }
    return parameter_memory_kind_resolver_(parameter, when_false, when_true);
  }

  [[nodiscard]] detail::TensorFactParameterDependency field_parameter(std::string_view name) const {
    const auto* schema = parameters_.schema();
    if (schema == nullptr)
      throw nb::type_error("ParameterField requires a declared Parameter");
    const auto field =
        std::ranges::find(schema->fields, name, &ParamFieldDescriptor::canonical_name);
    if (field == schema->fields.end()) {
      std::string message = "ParameterField has no owning Parameter named '" + std::string(name) +
                            "'; declared Parameters:";
      for (const auto& declared : schema->fields)
        message += " " + std::string{declared.canonical_name};
      throw nb::value_error(message.c_str());
    }
    if (field->logical_type != ParamLogicalType::kBool &&
        field->constraints.allowed_value_count == 0U) {
      throw nb::type_error(
          "ParameterField requires a Boolean or a Parameter with finite allowed= values");
    }
    return {.root_type_token = parameters_.type().local_type_token,
            .hosted_schema = schema,
            .hosted_field = &*field,
            .hosted_path = field->canonical_name,
            .source = field->logical_type == ParamLogicalType::kBool
                          ? detail::TensorFactParameterSource::kBoolean
                          : detail::TensorFactParameterSource::kEnum};
  }

  void activate(ExecutionContext& context) noexcept {
    const std::lock_guard lock(activation_mutex_);
    ++activation_generation_;
    execution_ = &context;
    activation_thread_ = std::this_thread::get_id();
  }
  void deactivate() noexcept {
    const std::lock_guard lock(activation_mutex_);
    execution_ = nullptr;
    activation_thread_ = {};
  }
  [[nodiscard]] std::uint64_t activation_generation(std::string_view unavailable_token) const {
    const std::lock_guard lock(activation_mutex_);
    if (execution_ == nullptr || activation_thread_ != std::this_thread::get_id()) {
      throw RuntimeError{Error{ErrorCode::kNotReady, std::string{unavailable_token}}};
    }
    return activation_generation_;
  }
  void require_activation(std::uint64_t generation, std::string_view unavailable_token) const {
    const std::lock_guard lock(activation_mutex_);
    if (execution_ == nullptr || activation_generation_ != generation ||
        activation_thread_ != std::this_thread::get_id()) {
      throw RuntimeError{Error{ErrorCode::kNotReady, std::string{unavailable_token}}};
    }
  }
  [[nodiscard]] ExecutionContext& execution() const {
    const std::lock_guard lock(activation_mutex_);
    if (execution_ == nullptr || activation_thread_ != std::this_thread::get_id()) {
      throw RuntimeError{Error{ErrorCode::kNotReady, "PYTHON_EXECUTION_CONTEXT_UNAVAILABLE"}};
    }
    return *execution_;
  }

 private:
  [[nodiscard]] static GilSafeObject resolve_view_converter(const GilSafeObject& declaration) {
    if (!declaration || declaration.borrow().is_none()) {
      return {};
    }
    const nb::object value = declaration.borrow();
    PyObject* const from_dlpack_attribute = PyObject_GetAttrString(value.ptr(), "from_dlpack");
    if (from_dlpack_attribute != nullptr) {
      nb::object from_dlpack = nb::steal<nb::object>(from_dlpack_attribute);
      if (PyCallable_Check(from_dlpack.ptr()) != 0) {
        return GilSafeObject{std::move(from_dlpack)};
      }
    } else if (PyErr_ExceptionMatches(PyExc_AttributeError) != 0) {
      PyErr_Clear();
    } else {
      throw nb::python_error();
    }
    if (PyType_Check(value.ptr()) != 0 && nb::hasattr(value, "__module__")) {
      const std::string module_name = nb::cast<std::string>(value.attr("__module__"));
      const std::string root = module_name.substr(0U, module_name.find('.'));
      if (root == "cupy" || root == "numpy" || root == "torch") {
        const nb::object module = nb::module_::import_(root.c_str());
        if (nb::hasattr(module, "from_dlpack")) {
          return GilSafeObject{module.attr("from_dlpack")};
        }
      }
    }
    if (PyCallable_Check(value.ptr()) != 0) {
      return declaration;
    }
    throw RuntimeError{Error{ErrorCode::kInvalidArgument, "PYTHON_TENSOR_INPUT_VIEW_INVALID"}};
  }

  NativeReadinessDeclarations sources_;
  NativeResourceDeclarations resources_;
  std::map<std::string, NativePortBinding, std::less<>> ports_;
  std::vector<std::string> order_;
  HostedParameterSnapshot parameters_;
  ParameterByteSpanResolver parameter_byte_span_resolver_;
  ParameterMemoryKindResolver parameter_memory_kind_resolver_;
  mutable std::mutex activation_mutex_;
  std::uint64_t activation_generation_{};
  ExecutionContext* execution_{};
  std::thread::id activation_thread_{};
};

class PySelectedBatch;

// Exposes one scalar selection lazily while enforcing the source callback's lifetime.
class PySelectedSample {
 public:
  PySelectedSample(std::shared_ptr<PyNativeOperatorBindings> bindings, std::uint64_t generation,
                   const NativePortBinding& binding, authoring::ForeignSelectedSampleInfo info)
      : bindings_(std::move(bindings)),
        generation_(generation),
        binding_(&binding),
        info_(std::move(info)) {}

  [[nodiscard]] nb::object data() const {
    require_live();
    if (!binding_->reference) {
      throw RuntimeError{Error{ErrorCode::kNotReady, "PYTHON_SELECTED_SAMPLE_EXPIRED"}};
    }
    const authoring::RegisteredPayloadType* payload = binding_->definition.payload;
    const authoring::OpaquePortRef& reference = *binding_->reference;
    if (payload->identity.kind == PayloadIdentityKind::kSchema && !binding_->py_object) {
      if (payload->selected_schema_data == nullptr) {
        throw RuntimeError{Error{ErrorCode::kNotSupported, "AUTHORING_PAYLOAD_TYPE_UNSUPPORTED"}};
      }
      auto result = [&] {
        const nb::gil_scoped_release release;
        return payload->selected_schema_data(reference);
      }();
      require_live();
      if (!result) {
        throw RuntimeError{result.error()};
      }
      return materialize_python_schema(*result, binding_->definition.schema_type);
    }
    if (binding_->py_object) {
      if (payload->selected_object_data == nullptr) {
        throw RuntimeError{Error{ErrorCode::kNotSupported, "AUTHORING_PAYLOAD_TYPE_UNSUPPORTED"}};
      }
      auto result = [&] {
        const nb::gil_scoped_release release;
        return payload->selected_object_data(reference);
      }();
      require_live();
      if (!result) {
        throw RuntimeError{result.error()};
      }
      const PyObjectPayload* const value = result->get<PyObjectPayload>();
      if (value == nullptr) {
        throw RuntimeError{
            Error{ErrorCode::kProtocolError, "AUTHORING_PAYLOAD_VALUE_TYPE_MISMATCH"}};
      }
      return value->borrow();
    }
    if (payload->identity.kind == PayloadIdentityKind::kTensor) {
      if (payload->selected_tensor_data == nullptr) {
        throw RuntimeError{Error{ErrorCode::kNotSupported, "AUTHORING_PAYLOAD_TYPE_UNSUPPORTED"}};
      }
      auto result = [&] {
        const nb::gil_scoped_release release;
        return payload->selected_tensor_data(reference);
      }();
      require_live();
      if (!result) {
        throw RuntimeError{result.error()};
      }
      track_python_tensor(*result);
      nb::object tensor = nb::cast(std::make_shared<Tensor>(std::move(*result)));
      return binding_->view_converter ? binding_->view_converter.borrow()(tensor)
                                      : std::move(tensor);
    }
    if (payload->identity.kind == PayloadIdentityKind::kPod) {
      if (!payload->identity.pod || payload->selected_pod_data == nullptr) {
        throw RuntimeError{Error{ErrorCode::kNotSupported, "AUTHORING_PAYLOAD_TYPE_UNSUPPORTED"}};
      }
      auto result = [&] {
        const nb::gil_scoped_release release;
        return payload->selected_pod_data(reference);
      }();
      require_live();
      if (!result) {
        throw RuntimeError{result.error()};
      }
      return payload_pod_to_python(*payload->identity.pod, payload->pod_array_fields, *result);
    }
    if (!payload->identity.scalar || payload->selected_scalar_data == nullptr) {
      throw RuntimeError{Error{ErrorCode::kNotSupported, "AUTHORING_PAYLOAD_TYPE_UNSUPPORTED"}};
    }
    auto result = [&] {
      const nb::gil_scoped_release release;
      return payload->selected_scalar_data(reference);
    }();
    require_live();
    if (!result) {
      throw RuntimeError{result.error()};
    }
    return payload_scalar_to_python(*result);
  }

  [[nodiscard]] SampleMetadata metadata() const {
    require_live();
    return info_.metadata;
  }

  [[nodiscard]] bool is_stale() const {
    require_live();
    return info_.is_stale;
  }

 private:
  friend class PyNativePort;

  void require_live() const {
    bindings_->require_activation(generation_, "PYTHON_SELECTED_SAMPLE_EXPIRED");
  }

  std::shared_ptr<PyNativeOperatorBindings> bindings_;
  std::uint64_t generation_{};
  // Entry owned by bindings_, which this view keeps alive.
  const NativePortBinding* binding_{};
  authoring::ForeignSelectedSampleInfo info_;
};

// Advances lazily through one callback-scoped selected-batch view.
class PySelectedBatchIterator {
 public:
  explicit PySelectedBatchIterator(std::shared_ptr<PySelectedBatch> batch)
      : batch_(std::move(batch)) {}

  [[nodiscard]] PySelectedBatchIterator& iter() noexcept { return *this; }
  [[nodiscard]] nb::object next();

 private:
  std::shared_ptr<PySelectedBatch> batch_;
  std::size_t index_{};
};

// Owns selected payload snapshots while enforcing the source callback's view lifetime.
class PySelectedBatch : public std::enable_shared_from_this<PySelectedBatch> {
 public:
  PySelectedBatch(std::shared_ptr<PyNativeOperatorBindings> bindings, std::uint64_t generation,
                  const NativePortBinding& binding, std::size_t size)
      : bindings_(std::move(bindings)), generation_(generation), binding_(&binding), size_(size) {}

  [[nodiscard]] std::size_t size() const {
    require_live();
    return size_;
  }

  [[nodiscard]] PySample item(std::int64_t index) const {
    require_live();
    const std::int64_t size = static_cast<std::int64_t>(size_);
    const std::int64_t normalized = index < 0 ? index + size : index;
    if (normalized < 0 || normalized >= size) {
      throw nb::index_error("selected batch index out of range");
    }
    return materialize(static_cast<std::size_t>(normalized));
  }

  // The sample at `index`, or nothing past the end.
  [[nodiscard]] std::optional<PySample> item_or_end(std::size_t index) const {
    require_live();
    if (index >= size_) {
      return std::nullopt;
    }
    return materialize(index);
  }

  [[nodiscard]] std::vector<PySample> items(const nb::slice& slice) const {
    require_live();
    auto [start, stop, step, slice_length] = slice.compute(size_);
    (void)stop;
    std::vector<PySample> result;
    result.reserve(slice_length);
    for (std::size_t offset = 0; offset < slice_length; ++offset) {
      const auto index = start + static_cast<std::int64_t>(offset) * step;
      result.push_back(materialize(static_cast<std::size_t>(index)));
    }
    return result;
  }

  [[nodiscard]] std::shared_ptr<PySelectedBatchIterator> iter() {
    require_live();
    return std::make_shared<PySelectedBatchIterator>(shared_from_this());
  }

 private:
  [[nodiscard]] PySample materialize(std::size_t index) const {
    require_live();
    if (!binding_->reference) {
      throw RuntimeError{Error{ErrorCode::kNotReady, "PYTHON_SELECTED_BATCH_EXPIRED"}};
    }
    const authoring::RegisteredPayloadType* payload = binding_->definition.payload;
    const authoring::OpaquePortRef& reference = *binding_->reference;
    if (payload->identity.kind == PayloadIdentityKind::kSchema && !binding_->py_object) {
      if (payload->selected_schema_batch_item == nullptr) {
        throw RuntimeError{Error{ErrorCode::kNotSupported, "AUTHORING_PAYLOAD_TYPE_UNSUPPORTED"}};
      }
      auto result = [&] {
        const nb::gil_scoped_release release;
        return payload->selected_schema_batch_item(reference, index);
      }();
      require_live();
      if (!result) {
        throw RuntimeError{result.error()};
      }
      return PySample{std::move(*result), binding_->definition.schema_type};
    }
    if (binding_->py_object) {
      if (payload->selected_object_batch_item == nullptr) {
        throw RuntimeError{Error{ErrorCode::kNotSupported, "AUTHORING_PAYLOAD_TYPE_UNSUPPORTED"}};
      }
      auto result = [&] {
        const nb::gil_scoped_release release;
        return payload->selected_object_batch_item(reference, index);
      }();
      require_live();
      if (!result) {
        throw RuntimeError{result.error()};
      }
      return PySample{std::move(*result)};
    }
    if (payload->identity.kind == PayloadIdentityKind::kTensor) {
      if (payload->selected_tensor_batch_item == nullptr) {
        throw RuntimeError{Error{ErrorCode::kNotSupported, "AUTHORING_PAYLOAD_TYPE_UNSUPPORTED"}};
      }
      auto result = [&] {
        const nb::gil_scoped_release release;
        return payload->selected_tensor_batch_item(reference, index);
      }();
      require_live();
      if (!result) {
        throw RuntimeError{result.error()};
      }
      return PySample{std::move(*result), binding_->view_converter};
    }
    if (payload->identity.kind == PayloadIdentityKind::kPod) {
      if (!payload->identity.pod || payload->selected_pod_batch_item == nullptr) {
        throw RuntimeError{Error{ErrorCode::kNotSupported, "AUTHORING_PAYLOAD_TYPE_UNSUPPORTED"}};
      }
      auto result = [&] {
        const nb::gil_scoped_release release;
        return payload->selected_pod_batch_item(reference, index);
      }();
      require_live();
      if (!result) {
        throw RuntimeError{result.error()};
      }
      return PySample{*result, *payload};
    }
    if (!payload->identity.scalar || payload->selected_scalar_batch_item == nullptr) {
      throw RuntimeError{Error{ErrorCode::kNotSupported, "AUTHORING_PAYLOAD_TYPE_UNSUPPORTED"}};
    }
    auto result = [&] {
      const nb::gil_scoped_release release;
      return payload->selected_scalar_batch_item(reference, index);
    }();
    require_live();
    if (!result) {
      throw RuntimeError{result.error()};
    }
    return PySample{std::move(*result)};
  }

  void require_live() const {
    bindings_->require_activation(generation_, "PYTHON_SELECTED_BATCH_EXPIRED");
  }

  std::shared_ptr<PyNativeOperatorBindings> bindings_;
  std::uint64_t generation_{};
  // Entry owned by bindings_, which this view keeps alive.
  const NativePortBinding* binding_{};
  std::size_t size_{};
};

// The end of a batch sets StopIteration and returns null instead of throwing a C++ exception, so
// exhausting a batch, most often an empty DrainAll batch, costs no exception unwinding.
nb::object PySelectedBatchIterator::next() {
  std::optional<PySample> sample = batch_->item_or_end(index_);
  if (!sample) {
    PyErr_SetNone(PyExc_StopIteration);
    return {};
  }
  ++index_;
  return nb::cast(std::move(*sample));
}

namespace {

[[nodiscard]] PyNativeOperatorBindings*& active_setup_bindings() noexcept {
  static thread_local PyNativeOperatorBindings* bindings{};
  return bindings;
}

[[nodiscard]] bool setup_active(const PyNativeOperatorBindings* bindings) noexcept {
  return active_setup_bindings() == bindings;
}

// Publishes one binding table only for the lexical duration of its setup callback.
class ScopedNativeSetupBindings {
 public:
  explicit ScopedNativeSetupBindings(PyNativeOperatorBindings& bindings) noexcept
      : previous_(std::exchange(active_setup_bindings(), &bindings)) {}
  ~ScopedNativeSetupBindings() { active_setup_bindings() = previous_; }

 private:
  PyNativeOperatorBindings* previous_{};
};

}  // namespace

PyNativePort::PyNativePort(std::shared_ptr<PyNativeOperatorBindings> bindings, std::string name)
    : bindings_(std::move(bindings)), name_(std::move(name)) {}

const std::string& PyNativePort::name() const noexcept {
  return name_;
}

PortDirection PyNativePort::direction() const {
  return binding().definition.direction;
}

PyPayloadType PyNativePort::payload_type() const {
  return PyPayloadType{binding().definition.payload};
}

InputSelection PyNativePort::selection() const {
  const std::uint64_t generation =
      bindings_->activation_generation("PYTHON_INPUT_SELECTION_UNAVAILABLE");
  const NativePortBinding& value = bound(PortDirection::kInput);
  if (value.definition.payload->input_selection == nullptr) {
    throw RuntimeError{Error{ErrorCode::kNotSupported, "AUTHORING_PAYLOAD_TYPE_UNSUPPORTED"}};
  }
  auto result = [&] {
    const nb::gil_scoped_release release;
    return value.definition.payload->input_selection(required_port_reference(value));
  }();
  bindings_->require_activation(generation, "PYTHON_INPUT_SELECTION_UNAVAILABLE");
  if (!result) {
    throw RuntimeError{result.error()};
  }
  return *result;
}

std::shared_ptr<PySelectedSample> PyNativePort::selected_sample() const {
  const std::uint64_t generation =
      bindings_->activation_generation("PYTHON_SELECTED_SAMPLE_UNAVAILABLE");
  const NativePortBinding& value = bound(PortDirection::kInput);
  if (value.definition.payload->selected_sample_info == nullptr) {
    throw RuntimeError{Error{ErrorCode::kNotSupported, "AUTHORING_PAYLOAD_TYPE_UNSUPPORTED"}};
  }
  auto info = [&] {
    const nb::gil_scoped_release release;
    return value.definition.payload->selected_sample_info(required_port_reference(value));
  }();
  bindings_->require_activation(generation, "PYTHON_SELECTED_SAMPLE_UNAVAILABLE");
  if (!info) {
    throw RuntimeError{info.error()};
  }
  return std::make_shared<PySelectedSample>(bindings_, generation, value, std::move(*info));
}

std::shared_ptr<PySelectedBatch> PyNativePort::selected_batch() const {
  const std::uint64_t generation =
      bindings_->activation_generation("PYTHON_SELECTED_BATCH_UNAVAILABLE");
  const NativePortBinding& value = bound(PortDirection::kInput);
  if (value.definition.payload->selected_batch_size == nullptr) {
    throw RuntimeError{Error{ErrorCode::kNotSupported, "AUTHORING_PAYLOAD_TYPE_UNSUPPORTED"}};
  }
  auto size = value.definition.payload->selected_batch_size(required_port_reference(value));
  bindings_->require_activation(generation, "PYTHON_SELECTED_BATCH_UNAVAILABLE");
  if (!size) {
    throw RuntimeError{size.error()};
  }
  return std::make_shared<PySelectedBatch>(bindings_, generation, value, *size);
}

PySample PyNativePort::receive() const {
  const std::uint64_t generation =
      bindings_->activation_generation("PYTHON_OPERATOR_PORT_UNAVAILABLE");
  const NativePortBinding& value = bound(PortDirection::kInput);
  if (value.definition.payload->identity.kind == PayloadIdentityKind::kSchema && !value.py_object) {
    if (value.definition.payload->receive_schema == nullptr) {
      throw RuntimeError{Error{ErrorCode::kNotSupported, "AUTHORING_PAYLOAD_TYPE_UNSUPPORTED"}};
    }
    expected<authoring::ForeignSchemaSample, Error> result;
    {
      const nb::gil_scoped_release release;
      result = value.definition.payload->receive_schema(required_port_reference(value));
    }
    if (!result) {
      throw RuntimeError{result.error()};
    }
    return PySample{std::move(*result), value.definition.schema_type};
  }
  if (value.py_object) {
    expected<authoring::ForeignObjectSample, Error> result;
    {
      const nb::gil_scoped_release release;
      result = value.definition.payload->receive_object(required_port_reference(value));
    }
    if (!result) {
      throw RuntimeError{result.error()};
    }
    return PySample{std::move(*result)};
  }
  if (value.definition.payload->identity.kind == PayloadIdentityKind::kTensor) {
    expected<authoring::ForeignTensorSample, Error> result;
    {
      const nb::gil_scoped_release release;
      result = value.definition.payload->receive_tensor(required_port_reference(value));
    }
    bindings_->require_activation(generation, "PYTHON_OPERATOR_PORT_UNAVAILABLE");
    if (!result) {
      throw RuntimeError{result.error()};
    }
    return PySample{std::move(*result), value.view_converter};
  }
  if (value.definition.payload->identity.kind == PayloadIdentityKind::kPod) {
    if (value.definition.payload->receive_pod == nullptr ||
        !value.definition.payload->identity.pod) {
      throw RuntimeError{Error{ErrorCode::kNotSupported, "AUTHORING_PAYLOAD_TYPE_UNSUPPORTED"}};
    }
    expected<authoring::ForeignPodSample, Error> result;
    {
      const nb::gil_scoped_release release;
      result = value.definition.payload->receive_pod(required_port_reference(value));
    }
    bindings_->require_activation(generation, "PYTHON_OPERATOR_PORT_UNAVAILABLE");
    if (!result) {
      throw RuntimeError{result.error()};
    }
    return PySample{*result, *value.definition.payload};
  }
  if (value.definition.payload->receive_scalar == nullptr ||
      !value.definition.payload->identity.scalar) {
    throw RuntimeError{Error{ErrorCode::kNotSupported, "AUTHORING_PAYLOAD_TYPE_UNSUPPORTED"}};
  }
  expected<authoring::ForeignScalarSample, Error> result;
  {
    const nb::gil_scoped_release release;
    result = value.definition.payload->receive_scalar(required_port_reference(value));
  }
  bindings_->require_activation(generation, "PYTHON_OPERATOR_PORT_UNAVAILABLE");
  if (!result) {
    throw RuntimeError{result.error()};
  }
  return PySample{std::move(*result)};
}

nb::object PyNativePort::receive_data() const {
  const std::uint64_t generation =
      bindings_->activation_generation("PYTHON_OPERATOR_PORT_UNAVAILABLE");
  const NativePortBinding& value = bound(PortDirection::kInput);
  if (value.definition.payload->identity.kind == PayloadIdentityKind::kSchema && !value.py_object) {
    if (value.definition.payload->receive_schema_data == nullptr) {
      throw RuntimeError{Error{ErrorCode::kNotSupported, "AUTHORING_PAYLOAD_TYPE_UNSUPPORTED"}};
    }
    expected<authoring::ForeignSchemaValue, Error> result;
    {
      const nb::gil_scoped_release release;
      result = value.definition.payload->receive_schema_data(required_port_reference(value));
    }
    if (!result) {
      throw RuntimeError{result.error()};
    }
    return materialize_python_schema(*result, value.definition.schema_type);
  }
  if (value.py_object) {
    expected<authoring::ForeignPayloadValue, Error> result;
    {
      const nb::gil_scoped_release release;
      result = value.definition.payload->receive_object_data(required_port_reference(value));
    }
    if (!result) {
      throw RuntimeError{result.error()};
    }
    const PyObjectPayload* const payload = result->get<PyObjectPayload>();
    if (payload == nullptr) {
      throw RuntimeError{Error{ErrorCode::kProtocolError, "AUTHORING_PAYLOAD_VALUE_TYPE_MISMATCH"}};
    }
    return payload->borrow();
  }
  if (value.definition.payload->identity.kind == PayloadIdentityKind::kTensor) {
    expected<Tensor, Error> result;
    {
      const nb::gil_scoped_release release;
      result = value.definition.payload->receive_tensor_data(required_port_reference(value));
    }
    bindings_->require_activation(generation, "PYTHON_OPERATOR_PORT_UNAVAILABLE");
    if (!result) {
      throw RuntimeError{result.error()};
    }
    track_python_tensor(*result);
    nb::object tensor = nb::cast(std::make_shared<Tensor>(std::move(*result)));
    return value.view_converter ? value.view_converter.borrow()(tensor) : tensor;
  }
  if (value.definition.payload->identity.kind == PayloadIdentityKind::kPod) {
    if (value.definition.payload->receive_pod_data == nullptr ||
        !value.definition.payload->identity.pod) {
      throw RuntimeError{Error{ErrorCode::kNotSupported, "AUTHORING_PAYLOAD_TYPE_UNSUPPORTED"}};
    }
    expected<std::vector<std::byte>, Error> result;
    {
      const nb::gil_scoped_release release;
      result = value.definition.payload->receive_pod_data(required_port_reference(value));
    }
    bindings_->require_activation(generation, "PYTHON_OPERATOR_PORT_UNAVAILABLE");
    if (!result) {
      throw RuntimeError{result.error()};
    }
    return payload_pod_to_python(*value.definition.payload->identity.pod,
                                 value.definition.payload->pod_array_fields,
                                 *result);
  }
  if (value.definition.payload->receive_scalar_data == nullptr ||
      !value.definition.payload->identity.scalar) {
    throw RuntimeError{Error{ErrorCode::kNotSupported, "AUTHORING_PAYLOAD_TYPE_UNSUPPORTED"}};
  }
  expected<ParamScalarValue, Error> result;
  {
    const nb::gil_scoped_release release;
    result = value.definition.payload->receive_scalar_data(required_port_reference(value));
  }
  bindings_->require_activation(generation, "PYTHON_OPERATOR_PORT_UNAVAILABLE");
  if (!result) {
    throw RuntimeError{result.error()};
  }
  return payload_scalar_to_python(*result);
}

void PyNativePort::emit(nb::handle data, nb::handle options) const {
  emit_value(data, python_emit_options(options).value());
}

EmitAttempt PyNativePort::try_emit(nb::handle data, nb::handle options) const {
  const std::uint64_t generation =
      bindings_->activation_generation("PYTHON_OPERATOR_PORT_UNAVAILABLE");
  const NativePortBinding& value = bound(PortDirection::kOutput);
  const EmitOptions native_options = python_emit_options(options).value();
  bindings_->require_activation(generation, "PYTHON_OPERATOR_PORT_UNAVAILABLE");
  // Ordinary emit/receive remain supported for POD/schema ports; only this operation is
  // unavailable until the foreign try_emit payload thunks gain those families.
  if (!value.py_object &&
      (value.definition.payload->identity.kind == PayloadIdentityKind::kPod ||
       value.definition.payload->identity.kind == PayloadIdentityKind::kSchema)) {
    const auto bounded_name = [](std::string_view name) noexcept {
      auto size = std::min(name.size(), std::size_t{96U});
      while (size < name.size() && size != 0U &&
             (static_cast<unsigned char>(name[size]) & 0xc0U) == 0x80U)
        --size;
      return name.substr(0U, size);
    };
    throw RuntimeError{
        Error{ErrorCode::kNotSupported,
              "PYTHON_TRY_EMIT_PAYLOAD_UNSUPPORTED operator=" +
                  std::string(bounded_name(bindings_->execution().operator_path())) +
                  " output=" + std::string(bounded_name(value.definition.port_name)) +
                  " remedy=use ordinary emit; POD/generated-schema try_emit is C++-only"}};
  }
  expected<EmitAttempt, Error> result = make_unexpected(Error{ErrorCode::kNotSupported});
  if (value.py_object && value.definition.payload->try_emit_object != nullptr) {
    const authoring::ForeignPayloadValue payload =
        authoring::ForeignPayloadValue::from(PyObjectPayload{data});
    {
      const nb::gil_scoped_release release;
      result = value.definition.payload->try_emit_object(
          required_port_reference(value), payload, native_options);
    }
  } else if (value.definition.payload->identity.kind == PayloadIdentityKind::kTensor &&
             value.definition.payload->try_emit_tensor != nullptr) {
    // Require an existing owner: implicit DLPack conversion could consume a producer capsule or
    // loan before the native attempt establishes that no publication was accepted.
    if (!nb::isinstance<Tensor>(data)) {
      throw nb::type_error("try_emit requires an owning Tensor; use Tensor.as_tensor first");
    }
    // Retain the handle before releasing the GIL: a loan may invalidate its Python view.
    // Readiness belongs to the shared Tensor owner; a blocked attempt must not alter it.
    const Tensor tensor = nb::cast<const Tensor&>(data);
    if ((tensor.device().device_type == kDLCUDA || tensor.device().device_type == kDLCUDAManaged) &&
        !tensor.has_readiness_stream_contract()) {
      throw RuntimeError{
          Error{ErrorCode::kNotSupported, "PYTHON_TENSOR_READINESS_STREAM_UNAVAILABLE"}};
    }
    {
      const nb::gil_scoped_release release;
      result = value.definition.payload->try_emit_tensor(
          required_port_reference(value), tensor, native_options);
    }
  } else if (value.definition.payload->identity.scalar &&
             value.definition.payload->try_emit_scalar != nullptr) {
    const ParamScalarValue scalar =
        payload_scalar_from_python(data, value.definition.payload->identity.scalar->kind);
    // Integer conversion can invoke Python code; never publish through an expired activation.
    bindings_->require_activation(generation, "PYTHON_OPERATOR_PORT_UNAVAILABLE");
    {
      const nb::gil_scoped_release release;
      result = value.definition.payload->try_emit_scalar(
          required_port_reference(value), scalar, native_options);
    }
  }
  bindings_->require_activation(generation, "PYTHON_OPERATOR_PORT_UNAVAILABLE");
  if (!result) {
    throw RuntimeError{result.error()};
  }
  return *result;
}

void PyNativePort::forward(const PySample& sample, nb::handle data, nb::handle options) const {
  if (sample.is_missing()) {
    throw RuntimeError{Error{ErrorCode::kInvalidArgument, "PYTHON_FORWARD_SAMPLE_MISSING"}};
  }
  emit_value(data, python_emit_options(options).merge(sample.metadata()));
}

void PyNativePort::forward_selected(const PySelectedSample& sample, nb::handle options) const {
  sample.require_live();
  if (bindings_.get() != sample.bindings_.get()) {
    throw RuntimeError{
        Error{ErrorCode::kInvalidArgument, "PYTHON_FORWARD_SELECTED_OPERATOR_MISMATCH"}};
  }
  const std::uint64_t generation =
      bindings_->activation_generation("PYTHON_OPERATOR_PORT_UNAVAILABLE");
  const NativePortBinding& output = bound(PortDirection::kOutput);
  if (output.definition.payload->forward_selected_schema == nullptr) {
    throw RuntimeError{Error{ErrorCode::kNotSupported, "AUTHORING_PAYLOAD_TYPE_UNSUPPORTED"}};
  }
  const EmitOptions merged = python_emit_options(options).merge(sample.info_.metadata);
  // Options conversion may invoke Python integer-index methods; recheck both borrow authorities.
  sample.require_live();
  bindings_->require_activation(generation, "PYTHON_OPERATOR_PORT_UNAVAILABLE");
  expected<void, Error> result;
  {
    const nb::gil_scoped_release release;
    result = output.definition.payload->forward_selected_schema(
        required_port_reference(output), required_port_reference(*sample.binding_), merged);
  }
  sample.require_live();
  bindings_->require_activation(generation, "PYTHON_OPERATOR_PORT_UNAVAILABLE");
  if (!result) {
    throw RuntimeError{result.error()};
  }
}

void PyNativePort::emit_value(nb::handle data, EmitOptions options) const {
  const std::uint64_t generation =
      bindings_->activation_generation("PYTHON_OPERATOR_PORT_UNAVAILABLE");
  const NativePortBinding& value = bound(PortDirection::kOutput);
  if (value.definition.payload->identity.kind == PayloadIdentityKind::kSchema && !value.py_object) {
    if (value.definition.payload->emit_schema == nullptr) {
      throw RuntimeError{Error{ErrorCode::kNotSupported, "AUTHORING_PAYLOAD_TYPE_UNSUPPORTED"}};
    }
    authoring::ForeignSchemaValue payload = python_schema_value(data);
    expected<void, Error> result;
    {
      const nb::gil_scoped_release release;
      result = value.definition.payload->emit_schema(
          required_port_reference(value), std::move(payload), options);
    }
    bindings_->require_activation(generation, "PYTHON_OPERATOR_PORT_UNAVAILABLE");
    if (!result) {
      throw RuntimeError{result.error()};
    }
    return;
  }
  if (value.py_object) {
    authoring::ForeignPayloadValue payload =
        authoring::ForeignPayloadValue::from(PyObjectPayload{data});
    expected<void, Error> result;
    {
      const nb::gil_scoped_release release;
      result = value.definition.payload->emit_object(
          required_port_reference(value), std::move(payload), options);
    }
    bindings_->require_activation(generation, "PYTHON_OPERATOR_PORT_UNAVAILABLE");
    if (!result) {
      throw RuntimeError{result.error()};
    }
    return;
  }
  if (value.definition.payload->identity.kind == PayloadIdentityKind::kTensor) {
    Tensor tensor = [&] {
      if (nb::isinstance<Tensor>(data)) {
        return Tensor{nb::cast<const Tensor&>(data)};
      }
      const std::shared_ptr<Tensor> converted = as_tensor(nb::borrow<nb::object>(data));
      return Tensor{std::move(*converted)};
    }();
    // Conversion may run Python code, so recheck the activation before using it. Only a device
    // Tensor without its own readiness contract takes the activation's stream, a field of the live
    // execution context that needs no GIL release to read.
    bindings_->require_activation(generation, "PYTHON_OPERATOR_PORT_UNAVAILABLE");
    if ((tensor.device().device_type == kDLCUDA || tensor.device().device_type == kDLCUDAManaged) &&
        !tensor.has_readiness_stream_contract() &&
        !tensor.set_readiness_stream(bindings_->execution().cuda_stream().get())) {
      throw RuntimeError{
          Error{ErrorCode::kNotSupported, "PYTHON_TENSOR_READINESS_STREAM_UNAVAILABLE"}};
    }
    expected<void, Error> result;
    {
      const nb::gil_scoped_release release;
      result = value.definition.payload->emit_tensor(
          required_port_reference(value), std::move(tensor), options);
    }
    bindings_->require_activation(generation, "PYTHON_OPERATOR_PORT_UNAVAILABLE");
    if (!result) {
      throw RuntimeError{result.error()};
    }
    return;
  }
  if (value.definition.payload->identity.kind == PayloadIdentityKind::kPod) {
    if (value.definition.payload->emit_pod == nullptr || !value.definition.payload->identity.pod) {
      throw RuntimeError{Error{ErrorCode::kNotSupported, "AUTHORING_PAYLOAD_TYPE_UNSUPPORTED"}};
    }
    const std::vector<std::byte> native = payload_pod_from_python(
        data, *value.definition.payload->identity.pod, value.definition.payload->pod_array_fields);
    expected<void, Error> result;
    {
      const nb::gil_scoped_release release;
      result = value.definition.payload->emit_pod(required_port_reference(value), native, options);
    }
    bindings_->require_activation(generation, "PYTHON_OPERATOR_PORT_UNAVAILABLE");
    if (!result) {
      throw RuntimeError{result.error()};
    }
    return;
  }
  if (!value.definition.payload->identity.scalar ||
      value.definition.payload->emit_scalar == nullptr) {
    throw RuntimeError{Error{ErrorCode::kNotSupported, "AUTHORING_PAYLOAD_TYPE_UNSUPPORTED"}};
  }
  const ParamScalarValue scalar =
      payload_scalar_from_python(data, value.definition.payload->identity.scalar->kind);
  expected<void, Error> result;
  {
    const nb::gil_scoped_release release;
    result = value.definition.payload->emit_scalar(required_port_reference(value), scalar, options);
  }
  bindings_->require_activation(generation, "PYTHON_OPERATOR_PORT_UNAVAILABLE");
  if (!result) {
    throw RuntimeError{result.error()};
  }
}

TensorByteSpanExpression PyNativePort::input_max_byte_span() const {
  if (!setup_active(bindings_.get())) {
    throw RuntimeError{Error{ErrorCode::kNotReady, "PYTHON_OPERATOR_SETUP_CONTEXT_REQUIRED"}};
  }
  const NativePortBinding& value = bound(PortDirection::kInput);
  if (value.definition.payload->identity.kind != PayloadIdentityKind::kTensor ||
      value.definition.payload->tensor_input_max_byte_span == nullptr) {
    throw RuntimeError{Error{ErrorCode::kNotSupported, "AUTHORING_PAYLOAD_TYPE_UNSUPPORTED"}};
  }
  auto result =
      value.definition.payload->tensor_input_max_byte_span(required_port_reference(value));
  if (!result) {
    throw RuntimeError{result.error()};
  }
  return std::move(*result);
}

PyNativePort& PyNativePort::produces_tensor(const PyTensorOutputSpec& spec,
                                            std::optional<TensorByteSpanExpression> byte_span,
                                            std::optional<TensorMemoryKindExpression> memory_kind,
                                            std::optional<std::string> field) {
  if (!setup_active(bindings_.get())) {
    throw RuntimeError{Error{ErrorCode::kNotReady, "PYTHON_OPERATOR_SETUP_CONTEXT_REQUIRED"}};
  }
  NativePortBinding& value = bound(PortDirection::kOutput);
  if (!value.definition.tensor_spec.borrow().is_none() && value.tensor_spec_authored) {
    throw nb::value_error(
        "tensor_spec and setup cannot both declare a Tensor spec for the same port");
  }
  if (field) {
    if (memory_kind) {
      throw RuntimeError{
          Error{ErrorCode::kInvalidArgument, "GRAPH_TENSOR_MEMORY_KIND_DERIVATION_INVALID"}};
    }
    if (!byte_span) {
      throw RuntimeError{
          Error{ErrorCode::kInvalidArgument, "GRAPH_TENSOR_BYTE_SPAN_DERIVATION_INVALID"}};
    }
    if (!value.definition.schema_type ||
        value.definition.payload->schema_tensor_output_produces == nullptr) {
      throw RuntimeError{Error{ErrorCode::kNotSupported, "AUTHORING_PAYLOAD_TYPE_UNSUPPORTED"}};
    }
    auto result = value.definition.payload->schema_tensor_output_produces(
        required_port_reference(value), *field, spec.value(), std::move(*byte_span));
    if (!result) {
      throw RuntimeError{result.error()};
    }
    return *this;
  }
  if (value.definition.payload->identity.kind != PayloadIdentityKind::kTensor ||
      value.definition.payload->tensor_output_produces == nullptr) {
    throw RuntimeError{Error{ErrorCode::kNotSupported, "AUTHORING_PAYLOAD_TYPE_UNSUPPORTED"}};
  }
  auto result = value.definition.payload->tensor_output_produces(
      required_port_reference(value),
      spec.value(),
      TensorOutputDerivations{.max_byte_span = std::move(byte_span),
                              .memory_kind = std::move(memory_kind)});
  if (!result) {
    throw RuntimeError{result.error()};
  }
  value.tensor_spec_authored = true;
  return *this;
}

PyNativePort& PyNativePort::expects_tensor(const PyTensorInputSpec& spec,
                                           std::optional<std::string> field) {
  if (!setup_active(bindings_.get())) {
    throw RuntimeError{Error{ErrorCode::kNotReady, "PYTHON_OPERATOR_SETUP_CONTEXT_REQUIRED"}};
  }
  NativePortBinding& value = bound(PortDirection::kInput);
  if (!value.definition.tensor_spec.borrow().is_none() && value.tensor_spec_authored) {
    throw nb::value_error(
        "tensor_spec and setup cannot both declare a Tensor spec for the same port");
  }
  const auto& payload = *value.definition.payload;
  if (!payload.descriptor_tensor_fields.empty()) {
    const auto& selected = input_tensor_field(payload, field);
    if (payload.schema_tensor_input_expects == nullptr) {
      throw nb::type_error("payload registration does not support per-field Tensor requirements");
    }
    auto result = payload.schema_tensor_input_expects(
        required_port_reference(value), selected.name, spec.value());
    if (!result)
      throw RuntimeError{result.error()};
    value.tensor_spec_authored = true;
    return *this;
  }
  if (field)
    throw nb::type_error("field= requires a schema with Tensor fields");
  if (payload.identity.kind != PayloadIdentityKind::kTensor ||
      payload.tensor_input_expects == nullptr) {
    throw RuntimeError{Error{ErrorCode::kNotSupported, "AUTHORING_PAYLOAD_TYPE_UNSUPPORTED"}};
  }
  auto result =
      value.definition.payload->tensor_input_expects(required_port_reference(value), spec.value());
  if (!result) {
    throw RuntimeError{result.error()};
  }
  value.tensor_spec_authored = true;
  return *this;
}

PyNativePort& PyNativePort::accepts_projected_tensor() {
  if (!setup_active(bindings_.get())) {
    throw RuntimeError{Error{ErrorCode::kNotReady, "PYTHON_OPERATOR_SETUP_CONTEXT_REQUIRED"}};
  }
  const NativePortBinding& value = bound(PortDirection::kInput);
  if (value.definition.payload->identity.kind != PayloadIdentityKind::kTensor ||
      value.definition.payload->tensor_input_accepts_projection == nullptr) {
    throw RuntimeError{Error{ErrorCode::kNotSupported, "AUTHORING_PAYLOAD_TYPE_UNSUPPORTED"}};
  }
  auto result =
      value.definition.payload->tensor_input_accepts_projection(required_port_reference(value));
  if (!result) {
    throw RuntimeError{result.error()};
  }
  return *this;
}

PyNativePort& PyNativePort::expected_rate(std::uint64_t numerator, std::uint64_t denominator) {
  if (!setup_active(bindings_.get())) {
    throw RuntimeError{Error{ErrorCode::kNotReady, "PYTHON_OPERATOR_SETUP_CONTEXT_REQUIRED"}};
  }
  const NativePortBinding& value = bound(PortDirection::kInput);
  if (value.definition.payload->input_expected_rate == nullptr) {
    throw RuntimeError{Error{ErrorCode::kNotSupported, "AUTHORING_PAYLOAD_TYPE_UNSUPPORTED"}};
  }
  auto result = value.definition.payload->input_expected_rate(required_port_reference(value),
                                                              Rate::hz(numerator, denominator));
  if (!result) {
    throw RuntimeError{result.error()};
  }
  return *this;
}

PyNativePort& PyNativePort::lifecycle_tensor_facts(LifecycleStage stage, TensorFact facts) {
  return declare_lifecycle_tensor_facts(PortDirection::kOutput, stage, facts);
}

PyNativePort& PyNativePort::lifecycle_tensor_requirement(LifecycleStage stage, TensorFact facts) {
  return declare_lifecycle_tensor_facts(PortDirection::kInput, stage, facts);
}

PyNativePort& PyNativePort::declare_lifecycle_tensor_facts(PortDirection direction,
                                                           LifecycleStage stage, TensorFact facts) {
  if (!setup_active(bindings_.get())) {
    throw RuntimeError{Error{ErrorCode::kNotReady, "PYTHON_OPERATOR_SETUP_CONTEXT_REQUIRED"}};
  }
  const NativePortBinding& value = bound(direction);
  if (value.definition.payload->port_lifecycle_tensor_facts == nullptr) {
    throw RuntimeError{Error{ErrorCode::kNotSupported, "AUTHORING_PAYLOAD_TYPE_UNSUPPORTED"}};
  }
  auto result = value.definition.payload->port_lifecycle_tensor_facts(
      required_port_reference(value), stage, facts);
  if (!result) {
    throw RuntimeError{result.error()};
  }
  return *this;
}

void PyNativePort::bind_lifecycle_tensor_facts(LifecycleContext& context, PortDirection direction,
                                               const TensorRepresentation& representation,
                                               const std::optional<TensorBounds>& bounds) const {
  try {
    const NativePortBinding& value = bound(direction);
    if (value.definition.payload->bind_lifecycle_tensor_facts == nullptr) {
      throw RuntimeError{Error{ErrorCode::kPermissionDenied, "PORT_TENSOR_BIND_NOT_AUTHORIZED"}};
    }
    auto result = value.definition.payload->bind_lifecycle_tensor_facts(
        context, required_port_reference(value), representation, bounds);
    if (!result) {
      throw RuntimeError{result.error()};
    }
  } catch (const RuntimeError& error) {
    const auto rejected =
        authoring::detail::LifecycleTensorBindingAccess::reject(context, make_error(error));
    throw RuntimeError{rejected.error()};
  }
}

PyNativePort& PyNativePort::nominal_rate(std::uint64_t numerator, std::uint64_t denominator) {
  if (!setup_active(bindings_.get())) {
    throw RuntimeError{Error{ErrorCode::kNotReady, "PYTHON_OPERATOR_SETUP_CONTEXT_REQUIRED"}};
  }
  const NativePortBinding& value = bound(PortDirection::kOutput);
  if (value.definition.payload->output_nominal_rate == nullptr) {
    throw RuntimeError{Error{ErrorCode::kNotSupported, "AUTHORING_PAYLOAD_TYPE_UNSUPPORTED"}};
  }
  auto result = value.definition.payload->output_nominal_rate(required_port_reference(value),
                                                              Rate::hz(numerator, denominator));
  if (!result) {
    throw RuntimeError{result.error()};
  }
  return *this;
}

PyNativePort& PyNativePort::follows(const PyNativePort& input, std::uint32_t numerator,
                                    std::uint32_t denominator) {
  return follows(input, RateRatio{numerator, denominator});
}

PyNativePort& PyNativePort::follows(const PyNativePort& input, RateRatio ratio) {
  if (!setup_active(bindings_.get()) || bindings_.get() != input.bindings_.get()) {
    throw RuntimeError{Error{ErrorCode::kInvalidArgument, "GRAPH_RATE_FOLLOWS_INPUT_INVALID"}};
  }
  const NativePortBinding& output_value = bound(PortDirection::kOutput);
  const NativePortBinding& input_value = input.bound(PortDirection::kInput);
  if (input_value.definition.payload->output_follows_input == nullptr) {
    throw RuntimeError{Error{ErrorCode::kNotSupported, "AUTHORING_PAYLOAD_TYPE_UNSUPPORTED"}};
  }
  auto result = input_value.definition.payload->output_follows_input(
      required_port_reference(output_value), required_port_reference(input_value), ratio);
  if (!result) {
    throw RuntimeError{result.error()};
  }
  return *this;
}

PyNativePort& PyNativePort::preserves(const PyNativePort& input, std::optional<TensorFact> facts,
                                      nb::handle axis_layouts) {
  if (!setup_active(bindings_.get()) || bindings_.get() != input.bindings_.get()) {
    throw RuntimeError{Error{ErrorCode::kInvalidArgument, "GRAPH_TENSOR_PRESERVATION_INVALID"}};
  }
  std::vector<TensorAxisLayoutMapping> mappings;
  if (!axis_layouts.is_none()) {
    try {
      for (const nb::handle item : nb::cast<nb::iterable>(axis_layouts.attr("items")())) {
        const auto pair = nb::cast<nb::tuple>(item);
        const auto from = pair[0];
        const auto to = pair[1];
        mappings.push_back({nb::cast<TensorAxisLayout>(from), nb::cast<TensorAxisLayout>(to)});
      }
    } catch (const nb::cast_error&) {
      throw RuntimeError{Error{ErrorCode::kInvalidArgument, "GRAPH_TENSOR_PRESERVATION_INVALID"}};
    }
  }
  const NativePortBinding& output_value = bound(PortDirection::kOutput);
  const NativePortBinding& input_value = input.bound(PortDirection::kInput);
  for (const auto* port : {&output_value, &input_value}) {
    const auto& payload = *port->definition.payload;
    if (payload.identity.kind != PayloadIdentityKind::kTensor &&
        payload.descriptor_tensor_fields.size() != 1U)
      throw nb::type_error(fmt::format("preserves on output '{}' from input '{}' requires "
                                       "Tensor ports or schemas with exactly one Tensor field; "
                                       "use preserves_field() for schema fields",
                                       name_,
                                       input.name_)
                               .c_str());
  }
  if (input_value.definition.payload->output_preserves_input == nullptr) {
    throw RuntimeError{Error{ErrorCode::kNotSupported, "AUTHORING_PAYLOAD_TYPE_UNSUPPORTED"}};
  }
  auto result = input_value.definition.payload->output_preserves_input(
      required_port_reference(output_value), required_port_reference(input_value), facts, mappings);
  if (!result) {
    throw RuntimeError{result.error()};
  }
  return *this;
}

// Enum values arrive as ints or IntEnum members; a negative or unnamed value is reported by the
// authoring check.
[[nodiscard]] std::vector<std::uint32_t> field_value_list(nb::handle values,
                                                          std::string_view token) {
  std::vector<std::uint32_t> result;
  try {
    const auto append = [&](nb::handle value) {
      const auto raw = nb::cast<std::int64_t>(value);
      result.push_back(raw < 0 || raw > kMaximumSchemaFieldValue ? kMaximumSchemaFieldValue + 1U
                                                                 : static_cast<std::uint32_t>(raw));
    };
    if (nb::isinstance<nb::int_>(values)) {
      append(values);
    } else {
      for (nb::handle value : nb::cast<nb::iterable>(values)) {
        append(value);
      }
    }
  } catch (const nb::cast_error&) {
    throw RuntimeError{Error{ErrorCode::kInvalidArgument, std::string{token}}};
  }
  return result;
}

namespace {

[[nodiscard]] std::uint64_t field_value_set(const std::vector<std::uint32_t>& values) {
  std::uint64_t result = 0U;
  for (const std::uint32_t value : values) {
    // An out-of-range value leaves the set empty, which the authoring check rejects.
    if (value > kMaximumSchemaFieldValue) {
      return 0U;
    }
    result |= std::uint64_t{1U} << value;
  }
  return result;
}

}  // namespace

void PyNativePort::field_values(PortDirection direction, std::string_view field,
                                nb::handle values) {
  if (!setup_active(bindings_.get())) {
    throw RuntimeError{Error{ErrorCode::kInvalidArgument, "GRAPH_FIELD_CONSTRAINT_INVALID"}};
  }
  const NativePortBinding& value = bound(direction);
  const auto* payload = value.definition.payload;
  if (payload->author_field_constraint == nullptr || payload->port_field_constraint == nullptr) {
    throw RuntimeError{Error{ErrorCode::kNotSupported, "AUTHORING_PAYLOAD_TYPE_UNSUPPORTED"}};
  }
  std::optional<detail::AuthoredSchemaFieldExpression> expression;
  std::vector<std::uint32_t> listed;
  if (nb::isinstance<PyParameterField>(values)) {
    if (direction != PortDirection::kOutput)
      throw nb::type_error(
          "ParameterField is an output promise; input field_values are requirements");
    const auto& selecting = nb::cast<const PyParameterField&>(values);
    const auto dependency = bindings_->field_parameter(selecting.parameter());
    expression = detail::AuthoredSchemaFieldExpression{.parameter = dependency};
    for (const auto item_handle : selecting.cases().items()) {
      const auto item = nb::cast<nb::tuple>(item_handle);
      const auto destinations = field_value_list(item[1], "GRAPH_FIELD_MAPPING_INVALID");
      const auto mask = field_value_set(destinations);
      if (mask == 0U)
        throw nb::value_error("ParameterField cases require nonempty named values");
      ParamScalarValue source;
      if (dependency.source == detail::TensorFactParameterSource::kBoolean) {
        if (!nb::isinstance<nb::bool_>(item[0]))
          throw nb::type_error("Boolean ParameterField keys must be bool");
        source = ParamScalarValue::from(item[0].ptr() == Py_True);
      } else {
        source = ParamScalarValue::from(nb::cast<std::int64_t>(item[0]));
      }
      expression->cases.push_back({source, mask});
      expression->envelope |= mask;
      listed.insert(listed.end(), destinations.begin(), destinations.end());
    }
  } else {
    listed = field_value_list(values, "GRAPH_FIELD_CONSTRAINT_INVALID");
  }
  auto authored = payload->author_field_constraint(field, listed);
  if (!authored) {
    throw RuntimeError{authored.error()};
  }
  authored->expression = std::move(expression);
  auto applied =
      payload->port_field_constraint(required_port_reference(value), std::move(*authored));
  if (!applied) {
    throw RuntimeError{applied.error()};
  }
}

PyNativePort& PyNativePort::expects_field(const std::string& field, nb::handle values) {
  field_values(PortDirection::kInput, field, values);
  return *this;
}

PyNativePort& PyNativePort::produces_field(const std::string& field, nb::handle values) {
  field_values(PortDirection::kOutput, field, values);
  return *this;
}

PyNativePort& PyNativePort::preserves_fields(const PyNativePort& input) {
  if (!setup_active(bindings_.get()))
    throw RuntimeError{Error{
        ErrorCode::kInvalidArgument,
        fmt::format("GRAPH_FIELD_PRESERVATION_INVALID output={} input={}; call preserves_fields() "
                    "during setup()",
                    name_,
                    input.name_)}};
  if (bindings_.get() != input.bindings_.get())
    throw RuntimeError{Error{
        ErrorCode::kInvalidArgument,
        fmt::format("GRAPH_FIELD_PRESERVATION_INVALID output={} input={}; both ports must belong "
                    "to the same Operator",
                    name_,
                    input.name_)}};
  const auto& output_value = bound(PortDirection::kOutput);
  const auto& input_value = input.bound(PortDirection::kInput);
  const auto* payload = input_value.definition.payload;
  if (payload->output_preserves_fields == nullptr)
    throw RuntimeError{Error{ErrorCode::kNotSupported, "AUTHORING_PAYLOAD_TYPE_UNSUPPORTED"}};
  auto result = payload->output_preserves_fields(required_port_reference(output_value),
                                                 required_port_reference(input_value));
  if (!result)
    throw RuntimeError{result.error()};
  return *this;
}

PyNativePort& PyNativePort::preserves_field(const PyNativePort& input, const std::string& field,
                                            nb::handle mappings) {
  if (!setup_active(bindings_.get()) || bindings_.get() != input.bindings_.get()) {
    throw RuntimeError{Error{ErrorCode::kInvalidArgument, "GRAPH_FIELD_PRESERVATION_INVALID"}};
  }
  const NativePortBinding& output_value = bound(PortDirection::kOutput);
  const NativePortBinding& input_value = input.bound(PortDirection::kInput);
  const auto* output_payload = output_value.definition.payload;
  const auto* input_payload = input_value.definition.payload;
  if (output_payload->author_field_preservation == nullptr ||
      input_payload->output_preserves_field == nullptr) {
    throw RuntimeError{Error{ErrorCode::kNotSupported, "AUTHORING_PAYLOAD_TYPE_UNSUPPORTED"}};
  }
  std::vector<SchemaFieldValueMapping> listed;
  if (!mappings.is_none()) {
    try {
      for (const nb::handle item : nb::cast<nb::iterable>(mappings.attr("items")())) {
        const auto pair = nb::cast<nb::tuple>(item);
        const auto from = pair[0];
        const auto to = pair[1];
        const auto source = field_value_list(from, "GRAPH_FIELD_PRESERVATION_INVALID");
        if (source.size() != 1U) {
          throw RuntimeError{
              Error{ErrorCode::kInvalidArgument, "GRAPH_FIELD_PRESERVATION_INVALID"}};
        }
        listed.push_back(SchemaFieldValueMapping{
            .from = source.front(),
            .to = field_value_set(field_value_list(to, "GRAPH_FIELD_PRESERVATION_INVALID")),
        });
      }
    } catch (const nb::cast_error&) {
      throw RuntimeError{Error{ErrorCode::kInvalidArgument, "GRAPH_FIELD_PRESERVATION_INVALID"}};
    }
  }
  auto authored = output_payload->author_field_preservation(field, listed);
  if (!authored) {
    throw RuntimeError{authored.error()};
  }
  auto applied = input_payload->output_preserves_field(required_port_reference(output_value),
                                                       required_port_reference(input_value),
                                                       std::move(*authored));
  if (!applied) {
    throw RuntimeError{applied.error()};
  }
  return *this;
}

PortRef PyNativePort::contract_input_ref() const {
  const NativePortBinding& value = bound(PortDirection::kInput);
  if (value.definition.payload->contract_input_ref == nullptr) {
    throw RuntimeError{Error{ErrorCode::kNotSupported, "AUTHORING_PAYLOAD_TYPE_UNSUPPORTED"}};
  }
  return value.definition.payload->contract_input_ref(required_port_reference(value));
}

Contract& PyNativePort::contract_input(Contract& contract, Exact selector) const {
  const NativePortBinding& value = bound(PortDirection::kInput);
  if (value.definition.payload->contract_input_exact == nullptr) {
    throw RuntimeError{Error{ErrorCode::kNotSupported, "AUTHORING_PAYLOAD_TYPE_UNSUPPORTED"}};
  }
  return value.definition.payload->contract_input_exact(
      contract, required_port_reference(value), std::move(selector));
}

Contract& PyNativePort::contract_input(Contract& contract, LatestWithin selector) const {
  const NativePortBinding& value = bound(PortDirection::kInput);
  if (value.definition.payload->contract_input_latest_within == nullptr) {
    throw RuntimeError{Error{ErrorCode::kNotSupported, "AUTHORING_PAYLOAD_TYPE_UNSUPPORTED"}};
  }
  return value.definition.payload->contract_input_latest_within(
      contract, required_port_reference(value), std::move(selector));
}

Contract& PyNativePort::contract_input(Contract& contract, DrainAll selector) const {
  const NativePortBinding& value = bound(PortDirection::kInput);
  if (value.definition.payload->contract_input_drain_all == nullptr) {
    throw RuntimeError{Error{ErrorCode::kNotSupported, "AUTHORING_PAYLOAD_TYPE_UNSUPPORTED"}};
  }
  return value.definition.payload->contract_input_drain_all(
      contract, required_port_reference(value), std::move(selector));
}

Contract& PyNativePort::contract_input(Contract& contract, BracketedWindow selector) const {
  const NativePortBinding& value = bound(PortDirection::kInput);
  if (value.definition.payload->contract_input_bracketed_window == nullptr) {
    throw RuntimeError{Error{ErrorCode::kNotSupported, "AUTHORING_PAYLOAD_TYPE_UNSUPPORTED"}};
  }
  return value.definition.payload->contract_input_bracketed_window(
      contract, required_port_reference(value), std::move(selector));
}

NativePortBinding& PyNativePort::binding() const {
  if (binding_ == nullptr) {
    binding_ = &bindings_->port(name_);
  }
  return *binding_;
}

NativePortBinding& PyNativePort::bound(PortDirection direction) const {
  NativePortBinding& result = binding();
  if (result.definition.direction != direction) {
    throw RuntimeError{Error{ErrorCode::kInvalidArgument, "GRAPH_PORT_DIRECTION_MISMATCH"}};
  }
  if (!result.reference) {
    throw RuntimeError{Error{ErrorCode::kNotReady, "FOREIGN_OPERATOR_PORT_NOT_BOUND"}};
  }
  return result;
}

// Callback-scoped Python facade used by setup() to bind declared ports into ForeignOperatorSpec.
class PyNativeOperatorSpec {
 public:
  PyNativeOperatorSpec(ForeignOperatorSpec& spec,
                       std::shared_ptr<PyNativeOperatorBindings> bindings,
                       PyLifecycleHookBindings& lifecycle)
      : spec_(spec), bindings_(std::move(bindings)), lifecycle_(lifecycle) {}

  void visit(void* state, python::ReadinessBridge::SpecVisitor visitor) {
    spec_.with_value("AUTHORING_OPERATOR_SPEC_EXPIRED", [&](ForeignOperatorSpec& spec) {
      visitor(state, detail::ForeignOperatorSpecAccess::native(spec));
    });
  }

  void resource(const PyResourceSlot& slot, BindingSupply supply,
                const PyResourceFactory* factory) {
    spec_.with_value("AUTHORING_OPERATOR_SPEC_EXPIRED", [&](ForeignOperatorSpec& spec) {
      bindings_->resources().declare(
          detail::ForeignOperatorSpecAccess::native(spec), slot, supply, factory);
    });
  }
  void resource_source(const PyResourceSlot& slot,
                       const PyReadinessSource<ReadableSource>& source) {
    spec_.with_value("AUTHORING_OPERATOR_SPEC_EXPIRED", [&](ForeignOperatorSpec& spec) {
      bindings_->resources().associate(
          detail::ForeignOperatorSpecAccess::native(spec), slot, source.native());
    });
  }
  void grouped_readable(const PyReadinessSource<ReadableSource>& source,
                        const PyResourceSlot& resource, void* state,
                        python::ReadinessBridge::GroupedReadableVisitor visitor) {
    spec_.with_value("AUTHORING_OPERATOR_SPEC_EXPIRED", [&](ForeignOperatorSpec& spec) {
      const auto& descriptor = bindings_->resources().readable_descriptor(resource);
      bindings_->sources().declare_grouped_readable(
          source, [&](ReadableSource& native_source, std::string_view name) {
            visitor(state,
                    detail::ForeignOperatorSpecAccess::native(spec),
                    native_source,
                    name,
                    resource.declared_slot(),
                    *descriptor.type,
                    descriptor.readable_fd);
          });
    });
  }

  PyNativePort input(const PyNativePort& port, std::optional<std::uint32_t> queue_depth,
                     bool optional) {
    return bind(port, PortDirection::kInput, queue_depth, optional);
  }
  PyNativePort output(const PyNativePort& port, std::optional<std::uint32_t> max_emits) {
    return bind(port, PortDirection::kOutput, max_emits, false);
  }
  [[nodiscard]] PyNativeLifecycleBuilder lifecycle() {
    return PyNativeLifecycleBuilder{lifecycle_};
  }

  template <typename Source>
  void source(const PyReadinessSource<Source>& source, std::uint32_t capacity, nb::handle clock) {
    declare_source(source, capacity, clock, 1U);
  }
  void notification_source(const PyReadinessSource<NotificationSource>& source,
                           std::uint32_t capacity, nb::handle clock,
                           std::uint32_t sender_capacity) {
    declare_source(source, capacity, clock, sender_capacity);
  }
  template <typename Source>
  void declare_source(const PyReadinessSource<Source>& source, std::uint32_t capacity,
                      nb::handle clock, std::uint32_t sender_capacity) {
    spec_.with_value("AUTHORING_OPERATOR_SPEC_EXPIRED", [&](ForeignOperatorSpec& spec) {
      ClockKey key;
      if (!clock.is_none()) {
        if (!nb::isinstance<PyClockKey>(clock)) {
          throw nb::type_error("SOURCE_CLOCK_TYPE_REQUIRED");
        }
        key = nb::cast<const PyClockKey&>(clock).value();
      }
      bindings_->sources().declare(spec, source, capacity, std::move(key), sender_capacity);
    });
  }

  void invalidate() noexcept {
    spec_.invalidate();
    lifecycle_.invalidate();
  }

 private:
  PyNativePort bind(const PyNativePort& port, PortDirection direction,
                    std::optional<std::uint32_t> bound, bool optional) {
    return spec_.with_value("AUTHORING_OPERATOR_SPEC_EXPIRED", [&](ForeignOperatorSpec& spec) {
      NativePortBinding& binding = bindings_->port(port.name());
      if (binding.definition.direction != direction || binding.reference) {
        throw RuntimeError{
            Error{ErrorCode::kInvalidArgument, "FOREIGN_OPERATOR_PORT_BINDING_INVALID"}};
      }
      auto result =
          direction == PortDirection::kInput
              ? spec.input(
                    *binding.definition.payload, binding.definition.port_name, bound, optional)
              : spec.output(*binding.definition.payload, binding.definition.port_name, bound);
      if (!result) {
        throw RuntimeError{result.error()};
      }
      binding.reference = std::move(*result);
      return port;
    });
  }

  PyCallbackBorrow<ForeignOperatorSpec> spec_;
  std::shared_ptr<PyNativeOperatorBindings> bindings_;
  PyCallbackBorrow<PyLifecycleHookBindings> lifecycle_;
};

void python::visit_readiness_spec(nb::handle value, void* state,
                                  ReadinessBridge::SpecVisitor visitor) {
  nb::cast<PyNativeOperatorSpec&>(value).visit(state, visitor);
}
void python::visit_grouped_readable(nb::handle spec, nb::handle source, nb::handle resource,
                                    void* state, ReadinessBridge::GroupedReadableVisitor visitor) {
  nb::cast<PyNativeOperatorSpec&>(spec).grouped_readable(
      nb::cast<const PyReadinessSource<ReadableSource>&>(source),
      nb::cast<const PyResourceSlot&>(resource),
      state,
      visitor);
}

// Shared liveness cell used by ExecutionContext and any CUDA stream facade derived from it.
struct PyExecutionContextState {
  ExecutionContext* context{};
  std::thread::id callback_thread{std::this_thread::get_id()};
};

// Adapts Core's activation stream to Python's CUDA array-library context-manager protocols.
class PyCudaStream {
 public:
  explicit PyCudaStream(std::shared_ptr<PyExecutionContextState> state)
      : state_(std::move(state)) {}
  PyCudaStream(cudaStream_t stream, int device) : test_stream_(stream), test_device_(device) {}
  PyCudaStream(const PyCudaStream&) = delete;
  PyCudaStream& operator=(const PyCudaStream&) = delete;
  PyCudaStream(PyCudaStream&& other) noexcept
      : state_(std::move(other.state_)),
        test_stream_(other.test_stream_),
        test_device_(other.test_device_),
        contexts_(std::move(other.contexts_)),
        entered_(std::exchange(other.entered_, false)) {}
  PyCudaStream& operator=(PyCudaStream&&) = delete;

  ~PyCudaStream() {
    if (!entered_ || !nb::is_alive()) {
      return;
    }
    const nb::gil_scoped_acquire gil;
    if (gil.is_valid()) {
      close_contexts(nb::none(), nb::none(), nb::none(), false);
    }
  }

  [[nodiscard]] nb::tuple cuda_stream() const {
    return nb::make_tuple(0U, reinterpret_cast<std::uintptr_t>(stream()));
  }

  PyCudaStream& enter() {
    const auto native_stream = stream();
    if (entered_) {
      throw RuntimeError{Error{ErrorCode::kInvalidArgument, "PYTHON_CUDA_STREAM_ALREADY_ENTERED"}};
    }
    entered_ = true;
    const std::uintptr_t pointer = reinterpret_cast<std::uintptr_t>(native_stream);
    if (pointer == 0U) {
      return *this;
    }
    try {
      const nb::dict modules = nb::cast<nb::dict>(nb::module_::import_("sys").attr("modules"));
      const auto enter_context = [&](const nb::object& context) {
        context.attr("__enter__")();
        contexts_.emplace_back(context);
      };
      const nb::str cupy_name{"cupy"};
      if (modules.contains(cupy_name)) {
        const nb::object cupy = nb::borrow<nb::object>(modules[cupy_name]);
        const nb::object cupy_cuda = cupy.attr("cuda");
        const int native_device = stream_device(native_stream);
        const int current_device = nb::cast<int>(cupy_cuda.attr("runtime").attr("getDevice")());
        if (native_device != current_device) {
          throw RuntimeError{
              Error{ErrorCode::kInvalidArgument, "PYTHON_CUDA_STREAM_DEVICE_MISMATCH"}};
        }
        // CuPy retains its protocol argument. A distinct facade avoids a contexts_ -> CuPy ->
        // this cycle that would prevent destructor cleanup of an abandoned entered scope.
        const nb::object protocol_owner =
            state_ != nullptr ? nb::cast(PyCudaStream{state_})
                              : nb::cast(PyCudaStream{native_stream, native_device});
        enter_context(cupy_cuda.attr("Stream").attr("from_external")(protocol_owner));
      }
      const nb::str torch_name{"torch"};
      if (modules.contains(torch_name)) {
        const nb::object torch = nb::borrow<nb::object>(modules[torch_name]);
        const nb::object external = torch.attr("cuda").attr("ExternalStream")(
            pointer, nb::arg("device") = stream_device(native_stream));
        enter_context(torch.attr("cuda").attr("stream")(external));
      }
    } catch (...) {
      const std::exception_ptr original = std::current_exception();
      close_contexts(nb::none(), nb::none(), nb::none(), false);
      std::rethrow_exception(original);
    }
    return *this;
  }

  bool exit(nb::handle exception_type, nb::handle exception, nb::handle traceback) {
    close_contexts(exception_type, exception, traceback, true);
    return false;
  }

 private:
  void close_contexts(nb::handle exception_type, nb::handle exception, nb::handle traceback,
                      bool propagate) {
    std::exception_ptr first_error;
    for (auto iterator = contexts_.rbegin(); iterator != contexts_.rend(); ++iterator) {
      try {
        iterator->borrow().attr("__exit__")(exception_type, exception, traceback);
      } catch (...) {
        if (first_error == nullptr) {
          first_error = std::current_exception();
        }
      }
    }
    contexts_.clear();
    entered_ = false;
    if (propagate && first_error != nullptr) {
      std::rethrow_exception(first_error);
    }
  }

  [[nodiscard]] cudaStream_t stream() const {
    if (test_stream_.has_value()) {
      return *test_stream_;
    }
    if (state_ == nullptr || state_->context == nullptr ||
        state_->callback_thread != std::this_thread::get_id()) {
      throw RuntimeError{Error{ErrorCode::kNotReady, "PYTHON_EXECUTION_CONTEXT_EXPIRED"}};
    }
    return state_->context->cuda_stream().get();
  }

  [[nodiscard]] int stream_device(cudaStream_t native_stream) const {
    if (test_device_.has_value()) {
      return *test_device_;
    }
    int device{};
#if CUDART_VERSION >= 12080
    const cudaError_t status = cudaStreamGetDevice(native_stream, &device);
#else
    // cudaStreamGetDevice was added in CUDA 12.8. Before then, callback entry has already selected
    // the activation stream's device, so use the Runtime API's current-device query.
    (void)native_stream;
    const cudaError_t status = cudaGetDevice(&device);
#endif
    if (status != cudaSuccess) {
      throw RuntimeError{Error{ErrorCode::kFailure, "PYTHON_CUDA_STREAM_DEVICE_QUERY_FAILED"}};
    }
    return device;
  }

  std::shared_ptr<PyExecutionContextState> state_;
  std::optional<cudaStream_t> test_stream_;
  std::optional<int> test_device_;
  std::vector<GilSafeObject> contexts_;
  bool entered_{};
};

// Callback-scoped Python facade exposing execution metadata and the active CUDA stream. It lives
// inline in its Python object, and the state that a stream object shares is created only if
// stream() is called, so a callback costs one allocation for its context.
class PyExecutionContext {
 public:
  PyExecutionContext(ExecutionContext& context, std::shared_ptr<PyNativeOperatorBindings> bindings)
      : context_(&context), bindings_(std::move(bindings)) {
    bindings_->activate(context);
  }

  PyExecutionContext(const PyExecutionContext&) = delete;
  PyExecutionContext& operator=(const PyExecutionContext&) = delete;
  PyExecutionContext(PyExecutionContext&& other) noexcept
      : context_(std::exchange(other.context_, nullptr)),
        stream_state_(std::move(other.stream_state_)),
        bindings_(std::move(other.bindings_)) {}
  PyExecutionContext& operator=(PyExecutionContext&&) = delete;

  ~PyExecutionContext() { invalidate(); }

  [[nodiscard]] PyCudaStream stream() const {
    ensure_live();
    if (stream_state_ == nullptr) {
      stream_state_ =
          std::make_shared<PyExecutionContextState>(PyExecutionContextState{.context = context_});
    }
    return PyCudaStream{stream_state_};
  }

  [[nodiscard]] std::string operator_path() const {
    ensure_live();
    return std::string{context_->operator_path()};
  }

  [[nodiscard]] ClockRef clock() const {
    ensure_live();
    return context_->clock();
  }

  [[nodiscard]] TimePoint activation_time() const {
    ensure_live();
    return context_->activation_time();
  }

  [[nodiscard]] TagTime tag_time() const {
    ensure_live();
    return context_->tag_time();
  }

  [[nodiscard]] Tag tag() const {
    ensure_live();
    return context_->tag();
  }

  [[nodiscard]] WorkActivationReason activation_reason() const {
    ensure_live();
    auto result = context_->activation_reason();
    if (!result) {
      throw RuntimeError{result.error()};
    }
    return *result;
  }

  [[nodiscard]] Tag origin_tag() const {
    ensure_live();
    auto result = context_->origin_tag();
    if (!result) {
      throw RuntimeError{result.error()};
    }
    return *result;
  }

  void request_continuation() const {
    ensure_live();
    auto result = context_->request_continuation();
    if (!result) {
      throw RuntimeError{result.error()};
    }
  }

  void request_continuation_when_writable(const CapacityWaitToken& token) const {
    ensure_live();
    auto result = context_->request_continuation_when_writable(token);
    if (!result) {
      throw RuntimeError{result.error()};
    }
  }

  void request_source_end_of_stream() const {
    ensure_live();
    auto result = context_->request_source_end_of_stream();
    if (!result)
      throw RuntimeError{result.error()};
  }

  void complete_work_item() const {
    ensure_live();
    auto result = context_->complete_work_item();
    if (!result) {
      throw RuntimeError{result.error()};
    }
  }

  [[nodiscard]] LifecycleRestartReceipt request_restart_with_admission(
      LifecycleRestartAdmissionOptions options) const {
    ensure_live();
    validate_restart_admission(options);
    auto result = context_->request_restart_with_admission(options);
    if (!result) {
      throw RuntimeError{result.error()};
    }
    return *result;
  }

  [[nodiscard]] LifecycleRestartReceipt request_restart_with_admission(
      const PyLifecycleOperatorRef& target, LifecycleRestartAdmissionOptions options) const {
    ensure_live();
    validate_restart_admission(options);
    auto result = context_->request_restart_with_admission(target.value(), options);
    if (!result) {
      throw RuntimeError{result.error()};
    }
    return *result;
  }

  [[nodiscard]] LifecycleRestartAdmissionView inspect_restart(
      LifecycleRestartReceipt receipt) const {
    ensure_live();
    auto result = context_->inspect_restart(receipt);
    if (!result) {
      throw RuntimeError{result.error()};
    }
    return *result;
  }

  void withdraw_restart(LifecycleRestartReceipt receipt) const {
    ensure_live();
    auto result = context_->withdraw_restart(receipt);
    if (!result) {
      throw RuntimeError{result.error()};
    }
  }

  [[nodiscard]] std::uint64_t trace_id() const {
    ensure_live();
    return context_->trace_id();
  }

  [[nodiscard]] ActivationStatus activation() const {
    ensure_live();
    return context_->activation();
  }

  [[nodiscard]] bool stop_requested() const {
    ensure_live();
    return context_->cancellation().stop_requested();
  }

  void request_completion() const {
    ensure_live();
    context_->request_completion();
  }

  void request_stop() const {
    ensure_live();
    context_->request_stop();
  }

  void invalidate() noexcept {
    const bool was_live = context_ != nullptr;
    context_ = nullptr;
    if (stream_state_ != nullptr) {
      stream_state_->context = nullptr;
    }
    if (was_live && bindings_ != nullptr) {
      bindings_->deactivate();
    }
  }

 private:
  static void validate_restart_admission(const LifecycleRestartAdmissionOptions& options) {
    if (options.admission == LifecycleRestartAdmission::kDrainThenRestart &&
        options.drain_timeout <= std::chrono::nanoseconds::zero()) {
      throw nb::value_error("drain_timeout must be positive for DRAIN_THEN_RESTART");
    }
  }

  void ensure_live() const {
    if (context_ == nullptr) {
      throw RuntimeError{Error{ErrorCode::kNotReady, "PYTHON_EXECUTION_CONTEXT_EXPIRED"}};
    }
    static_cast<void>(bindings_->activation_generation("PYTHON_EXECUTION_CONTEXT_EXPIRED"));
  }

  ExecutionContext* context_{};
  mutable std::shared_ptr<PyExecutionContextState> stream_state_;
  std::shared_ptr<PyNativeOperatorBindings> bindings_;
};

// Owns the shape, dtype, and optional strides used to request one generated-schema Tensor field.
class PyTensorLoanRequest {
 public:
  PyTensorLoanRequest(std::vector<std::int64_t> shape, nb::handle dtype, nb::handle strides)
      : shape_(std::move(shape)), dtype_(python_tensor_dtype(dtype)) {
    if (!strides.is_none()) {
      strides_ = nb::cast<std::vector<std::int64_t>>(strides);
    }
  }

  [[nodiscard]] const std::vector<std::int64_t>& shape() const noexcept { return shape_; }
  [[nodiscard]] DLDataType dtype() const noexcept { return dtype_; }
  [[nodiscard]] nb::object strides() const { return strides_ ? nb::cast(*strides_) : nb::none(); }
  [[nodiscard]] TensorLoanRequest value() const noexcept {
    return TensorLoanRequest{
        .shape = shape_,
        .dtype = dtype_,
        .byte_strides =
            strides_ ? TensorByteStridesView{*strides_} : TensorByteStridesView{std::nullopt},
    };
  }

 private:
  std::vector<std::int64_t> shape_;
  DLDataType dtype_{};
  std::optional<std::vector<std::int64_t>> strides_;
};

// Open a runtime Tensor loan's write guard: on the producer stream for device memory, or for host
// access. Call without the GIL.
[[nodiscard]] expected<TensorOutputWriteGuard, Error> open_tensor_loan(TensorOutputLoan& loan,
                                                                       cudaStream_t stream) {
  return loan.memory_kind() == MemoryKind::kCudaDevice ||
                 loan.memory_kind() == MemoryKind::kCudaManaged
             ? loan.write(::cuda::stream_ref{stream})
             : loan.write_host();
}

// Owns a runtime Tensor loan, write guard, and borrowed Tensor view through commit or abandonment.
class PyTensorLoan {
 public:
  PyTensorLoan(std::unique_ptr<TensorOutputLoan> loan, TensorOutputWriteGuard guard,
               const authoring::RegisteredPayloadType& payload, authoring::OpaquePortRef output,
               EmitOptions options)
      : loan_(std::move(loan)),
        guard_(std::make_unique<TensorOutputWriteGuard>(std::move(guard))),
        tensor_(std::make_shared<Tensor>(guard_->tensor())),
        payload_(&payload),
        output_(std::move(output)),
        options_(options) {}
  PyTensorLoan(const PyTensorLoan&) = delete;
  PyTensorLoan& operator=(const PyTensorLoan&) = delete;
  PyTensorLoan(PyTensorLoan&&) noexcept = default;
  PyTensorLoan& operator=(PyTensorLoan&&) = delete;

  ~PyTensorLoan() {
    invalidate_tensor();
    if (guard_ == nullptr && loan_ == nullptr) {
      return;
    }
    // Nanobind destroys this Python-owned wrapper with the GIL held. Release it while the
    // potentially blocking runtime pool objects execute their no-throw abandonment paths.
    if (nb::is_alive()) {
      const nb::gil_scoped_release release;
      abandon();
      return;
    }
    abandon();
  }

  [[nodiscard]] std::shared_ptr<Tensor> tensor() const {
    ensure_live();
    return tensor_;
  }

  PyTensorLoan& enter() {
    ensure_live();
    if (entered_) {
      throw RuntimeError{Error{ErrorCode::kInvalidArgument, "PYTHON_TENSOR_LOAN_ALREADY_ENTERED"}};
    }
    entered_ = true;
    return *this;
  }

  bool exit(nb::handle exception_type, nb::handle, nb::handle) {
    ensure_live();
    // End the Python view first, so no Python thread can write while the loan commits.
    invalidate_tensor();
    expected<void, Error> result;
    {
      // Commit and publication share one GIL release.
      const nb::gil_scoped_release release;
      if (!exception_type.is_none()) {
        abandon();
        return false;
      }
      result = std::move(*guard_).commit();
      guard_.reset();
      if (result) {
        TensorOutputLoan loan = std::move(*loan_);
        loan_.reset();
        result = payload_->emit_tensor_loan(output_, std::move(loan), options_);
      } else {
        abandon();
      }
    }
    entered_ = false;
    if (!result) {
      throw RuntimeError{result.error()};
    }
    return false;
  }

 private:
  void ensure_live() const {
    if (loan_ == nullptr || guard_ == nullptr || tensor_ == nullptr) {
      throw_consumed_loan_error();
    }
  }

  void invalidate_tensor() noexcept {
    if (tensor_ != nullptr) {
      *tensor_ = Tensor{};
      tensor_.reset();
    }
  }

  void abandon() noexcept {
    guard_.reset();
    // Both an active guard and a live loan have no-throw abandonment destructors. Rely on those
    // terminal paths so an exception leaving the Python block does not add a second cancel attempt.
    loan_.reset();
    entered_ = false;
  }

  std::unique_ptr<TensorOutputLoan> loan_;
  std::unique_ptr<TensorOutputWriteGuard> guard_;
  std::shared_ptr<Tensor> tensor_;
  const authoring::RegisteredPayloadType* payload_{};
  authoring::OpaquePortRef output_;
  EmitOptions options_{};
  bool entered_{};
};

// Owns a descriptor Tensor loan, its field guards and views, and publication options.
class PyTensorSchemaLoan {
 public:
  PyTensorSchemaLoan(authoring::ForeignTensorSchemaLoan loan,
                     const authoring::RegisteredPayloadType& payload,
                     authoring::OpaquePortRef output, authoring::ForeignSchemaValue descriptor,
                     cudaStream_t stream, EmitOptions options)
      : loan_(std::make_unique<authoring::ForeignTensorSchemaLoan>(std::move(loan))),
        payload_(&payload),
        output_(std::move(output)),
        descriptor_(std::move(descriptor)),
        options_(options) {
    if (loan_->size() != payload.descriptor_tensor_fields.size()) {
      throw RuntimeError{
          Error{ErrorCode::kProtocolError, "PYTHON_SCHEMA_TENSOR_LOAN_INVENTORY_MISMATCH"}};
    }
    guards_.reserve(loan_->size());
    tensors_.reserve(loan_->size());
    // Open every field's write guard in one GIL release, stopping at the first failure.
    std::vector<expected<TensorOutputWriteGuard, Error>> writers;
    writers.reserve(loan_->size());
    {
      const nb::gil_scoped_release release;
      for (std::size_t index = 0U; index < loan_->size(); ++index) {
        const MemoryKind kind = loan_->memory_kind(index);
        writers.push_back(kind == MemoryKind::kCudaDevice || kind == MemoryKind::kCudaManaged
                              ? loan_->write(index, ::cuda::stream_ref{stream})
                              : loan_->write_host(index));
        if (!writers.back()) {
          break;
        }
      }
    }
    for (auto& writer : writers) {
      if (!writer) {
        throw RuntimeError{writer.error()};
      }
      guards_.push_back(std::make_unique<TensorOutputWriteGuard>(std::move(*writer)));
      tensors_.push_back(std::make_shared<Tensor>(guards_.back()->tensor()));
    }
  }

  ~PyTensorSchemaLoan() {
    invalidate_tensors();
    if (guards_.empty() && loan_ == nullptr) {
      return;
    }
    // Invalidate every escaped Tensor while Python still owns the GIL, then release it while the
    // native bundle follows its potentially blocking no-throw abandonment path.
    if (nb::is_alive()) {
      const nb::gil_scoped_release release;
      abandon();
      return;
    }
    abandon();
  }

  [[nodiscard]] nb::object tensors() const {
    ensure_live();
    nb::dict fields;
    for (std::size_t index = 0U; index < tensors_.size(); ++index) {
      fields[nb::str(payload_->descriptor_tensor_fields[index].name.data(),
                     payload_->descriptor_tensor_fields[index].name.size())] =
          nb::cast(tensors_[index]);
    }
    return nb::module_::import_("types").attr("MappingProxyType")(fields);
  }

  PyTensorSchemaLoan& enter() {
    ensure_live();
    if (entered_) {
      throw RuntimeError{
          Error{ErrorCode::kInvalidArgument, "PYTHON_TENSOR_SCHEMA_LOAN_ALREADY_ENTERED"}};
    }
    entered_ = true;
    return *this;
  }

  bool exit(nb::handle exception_type, nb::handle, nb::handle) {
    ensure_live();
    if (!exception_type.is_none()) {
      abandon();
      return false;
    }
    // End the Python views first, so no Python thread can write while the fields commit.
    invalidate_tensors();
    expected<void, Error> result;
    {
      // Every field's commit and the publication share one GIL release.
      const nb::gil_scoped_release release;
      for (auto& guard : guards_) {
        result = std::move(*guard).commit();
        if (!result) {
          break;
        }
      }
      if (result) {
        guards_.clear();
        authoring::ForeignTensorSchemaLoan loan = std::move(*loan_);
        loan_.reset();
        result = payload_->emit_schema_tensors(
            output_, std::move(loan), std::move(descriptor_), options_);
      } else {
        abandon();
      }
    }
    entered_ = false;
    if (!result) {
      throw RuntimeError{result.error()};
    }
    return false;
  }

 private:
  void ensure_live() const {
    if (loan_ == nullptr || guards_.empty() || tensors_.empty()) {
      throw_consumed_loan_error();
    }
  }

  void invalidate_tensors() noexcept {
    for (const auto& tensor : tensors_) {
      if (tensor != nullptr) {
        *tensor = Tensor{};
      }
    }
    tensors_.clear();
  }

  void abandon() noexcept {
    invalidate_tensors();
    guards_.clear();
    loan_.reset();
    entered_ = false;
  }

  std::unique_ptr<authoring::ForeignTensorSchemaLoan> loan_;
  std::vector<std::unique_ptr<TensorOutputWriteGuard>> guards_;
  std::vector<std::shared_ptr<Tensor>> tensors_;
  const authoring::RegisteredPayloadType* payload_{};
  authoring::OpaquePortRef output_;
  authoring::ForeignSchemaValue descriptor_;
  EmitOptions options_{};
  bool entered_{};
};

std::shared_ptr<PyTensorLoan> PyNativePort::allocate_tensor(const std::vector<std::int64_t>& shape,
                                                            nb::handle dtype, nb::handle strides,
                                                            nb::handle options) const {
  const NativePortBinding& value = bound(PortDirection::kOutput);
  const EmitOptions native_options = python_emit_options(options).value();
  if (value.definition.payload->identity.kind != PayloadIdentityKind::kTensor ||
      value.definition.payload->allocate_tensor == nullptr) {
    throw RuntimeError{Error{ErrorCode::kNotSupported, "AUTHORING_PAYLOAD_TYPE_UNSUPPORTED"}};
  }
  std::optional<std::vector<std::int64_t>> copied_strides;
  if (!strides.is_none()) {
    copied_strides = nb::cast<std::vector<std::int64_t>>(strides);
  }
  const TensorByteStridesView stride_view =
      copied_strides ? TensorByteStridesView{*copied_strides} : TensorByteStridesView{std::nullopt};
  const TensorLoanRequest request{
      .shape = shape, .dtype = python_tensor_dtype(dtype), .byte_strides = stride_view};
  const cudaStream_t stream = bindings_->execution().cuda_stream().get();
  // Allocation and opening the write guard share one GIL release.
  std::unique_ptr<TensorOutputLoan> loan;
  auto guard = [&]() -> expected<TensorOutputWriteGuard, Error> {
    const nb::gil_scoped_release release;
    auto allocated =
        value.definition.payload->allocate_tensor(required_port_reference(value), request);
    if (!allocated) {
      return make_unexpected(allocated.error());
    }
    loan = std::make_unique<TensorOutputLoan>(std::move(*allocated));
    return open_tensor_loan(*loan, stream);
  }();
  if (!guard) {
    throw RuntimeError{guard.error()};
  }
  return std::make_shared<PyTensorLoan>(std::move(loan),
                                        std::move(*guard),
                                        *value.definition.payload,
                                        required_port_reference(value),
                                        native_options);
}

std::shared_ptr<PyTensorSchemaLoan> PyNativePort::allocate_tensors(nb::handle descriptor,
                                                                   const nb::dict& requests,
                                                                   nb::handle options) const {
  const NativePortBinding& value = bound(PortDirection::kOutput);
  const EmitOptions native_options = python_emit_options(options).value();
  if (!value.definition.schema_type || value.definition.payload->validate_schema == nullptr ||
      value.definition.payload->allocate_schema_tensors == nullptr ||
      value.definition.payload->emit_schema_tensors == nullptr) {
    throw RuntimeError{Error{ErrorCode::kNotSupported, "AUTHORING_PAYLOAD_TYPE_UNSUPPORTED"}};
  }
  auto native_descriptor = python_schema_value(descriptor);
  auto valid_descriptor = value.definition.payload->validate_schema(native_descriptor);
  if (!valid_descriptor) {
    throw RuntimeError{valid_descriptor.error()};
  }
  std::vector<std::string> names;
  std::vector<authoring::ForeignTensorFieldLoanRequest> native_requests;
  names.reserve(requests.size());
  native_requests.reserve(requests.size());
  for (const auto& [name, request] : requests) {
    if (!nb::isinstance<nb::str>(name) || !nb::isinstance<PyTensorLoanRequest>(request)) {
      throw nb::type_error(
          "allocate_tensors requests must map field names to holoscan.tensor.LoanRequest");
    }
    names.push_back(nb::cast<std::string>(name));
    native_requests.push_back(authoring::ForeignTensorFieldLoanRequest{
        .field_name = names.back(),
        .tensor = nb::cast<const PyTensorLoanRequest&>(request).value(),
    });
  }
  auto allocated = [&] {
    const nb::gil_scoped_release release;
    return value.definition.payload->allocate_schema_tensors(required_port_reference(value),
                                                             native_requests);
  }();
  if (!allocated) {
    throw RuntimeError{allocated.error()};
  }
  const auto stream = bindings_->execution().cuda_stream().get();
  return std::make_shared<PyTensorSchemaLoan>(std::move(*allocated),
                                              *value.definition.payload,
                                              required_port_reference(value),
                                              std::move(native_descriptor),
                                              stream,
                                              native_options);
}

bool python_keyword(std::string_view name) {
  const nb::str value{name.data(), name.size()};
  return nb::cast<bool>(nb::module_::import_("keyword").attr("iskeyword")(value));
}
std::string keyword_port_name(std::string_view name) {
  if (name.size() > 1U && name.back() == '_' && python_keyword(name.substr(0U, name.size() - 1U))) {
    return std::string{name.substr(0U, name.size() - 1U)};
  }
  return std::string(name);
}

std::optional<NativePortDefinition> native_port_definition(nb::handle value,
                                                           std::string attribute_name) {
  if (nb::isinstance<PyInputDescriptor>(value)) {
    auto& descriptor = nb::cast<PyInputDescriptor&>(value);
    const nb::object schema_type = descriptor.schema_type();
    NativePortDefinition definition{
        std::move(attribute_name),
        descriptor.name(),
        PortDirection::kInput,
        &descriptor.payload(),
        GilSafeObject{descriptor.view()},
        schema_type.is_none() ? GilSafeObject{} : GilSafeObject{schema_type},
        GilSafeObject{descriptor.tensor_spec()}};
    definition.discover_facts = descriptor.discover_facts();
    definition.field_values = GilSafeObject{descriptor.field_values()};
    return definition;
  }
  if (nb::isinstance<PyOutputDescriptor>(value)) {
    auto& descriptor = nb::cast<PyOutputDescriptor&>(value);
    const nb::object schema_type = descriptor.schema_type();
    NativePortDefinition definition{
        std::move(attribute_name),
        descriptor.name(),
        PortDirection::kOutput,
        &descriptor.payload(),
        {},
        schema_type.is_none() ? GilSafeObject{} : GilSafeObject{schema_type},
        GilSafeObject{descriptor.tensor_spec()}};
    definition.preserves = GilSafeObject{descriptor.preserves()};
    definition.discover_facts = descriptor.discover_facts();
    definition.field_values = GilSafeObject{descriptor.field_values()};
    return definition;
  }
  return std::nullopt;
}

std::shared_ptr<PyNativeOperatorBindings> make_native_operator_bindings(
    const std::vector<NativePortDefinition>& definitions,
    const std::vector<NativeSourceDefinition>& sources,
    const std::vector<NativeResourceDefinition>& resources, HostedParameterSnapshot parameters,
    ParameterByteSpanResolver parameter_byte_span_resolver,
    ParameterMemoryKindResolver parameter_memory_kind_resolver) {
  return std::make_shared<PyNativeOperatorBindings>(definitions,
                                                    sources,
                                                    resources,
                                                    std::move(parameters),
                                                    std::move(parameter_byte_span_resolver),
                                                    std::move(parameter_memory_kind_resolver));
}

// Resolves a Python Param to a byte-span expression only while its operator setup is active.
TensorByteSpanExpression active_parameter_byte_span(nb::handle parameter, bool shape) {
  PyNativeOperatorBindings* const bindings = active_setup_bindings();
  if (bindings == nullptr) {
    throw RuntimeError{Error{ErrorCode::kNotReady, "PYTHON_OPERATOR_SETUP_CONTEXT_REQUIRED"}};
  }
  return bindings->parameter_byte_span(parameter, shape);
}

TensorMemoryKindExpression active_parameter_memory_kind(nb::handle parameter, MemoryKind when_false,
                                                        MemoryKind when_true) {
  PyNativeOperatorBindings* const bindings = active_setup_bindings();
  if (bindings == nullptr) {
    throw RuntimeError{Error{ErrorCode::kNotReady, "PYTHON_OPERATOR_SETUP_CONTEXT_REQUIRED"}};
  }
  return bindings->parameter_memory_kind(parameter, when_false, when_true);
}

const NativeResourceDeclarations& python_operator_resources(nb::handle instance) {
  if (!nb::hasattr(instance, "_holoscan_operator_bindings")) {
    throw nb::type_error("RESOURCE_HOSTED_INSTANCE_REQUIRED");
  }
  return nb::cast<std::shared_ptr<PyNativeOperatorBindings>>(
             instance.attr("_holoscan_operator_bindings"))
      ->resources();
}

const NativeReadinessDeclarations& python_operator_readiness(nb::handle instance) {
  if (!nb::hasattr(instance, "_holoscan_operator_bindings")) {
    throw nb::type_error("SOURCE_HOSTED_INSTANCE_REQUIRED");
  }
  const auto bindings = nb::cast<std::shared_ptr<PyNativeOperatorBindings>>(
      instance.attr("_holoscan_operator_bindings"));
  return bindings->sources();
}

void attach_native_operator_bindings(nb::handle instance,
                                     const std::shared_ptr<PyNativeOperatorBindings>& bindings) {
  instance.attr("_holoscan_operator_bindings") = nb::cast(bindings);
}

namespace {

// Return a hosted Operator instance's port object, or null for any other instance. A port checks
// its callback each time it is used rather than when it is created, so one object per instance and
// port serves every callback. It is kept in the instance dictionary under a key that is not an
// identifier, and read and written there directly, so the Operator's own attribute hooks never
// see that key. An instance without a dictionary gets a new port object on each access.
[[nodiscard]] nb::object hosted_operator_port(nb::handle instance, nb::handle cache_key,
                                              const std::string& name) {
  auto dict = nb::steal<nb::object>(PyObject_GenericGetDict(instance.ptr(), nullptr));
  if (!dict.is_valid()) {
    if (PyErr_ExceptionMatches(PyExc_AttributeError) == 0) {
      throw nb::python_error();
    }
    PyErr_Clear();
  } else if (PyObject* const cached = PyDict_GetItemWithError(dict.ptr(), cache_key.ptr());
             cached != nullptr) {
    return nb::borrow<nb::object>(cached);
  } else if (PyErr_Occurred() != nullptr) {
    throw nb::python_error();
  }
  if (!nb::hasattr(instance, "_holoscan_operator_bindings")) {
    return {};
  }
  auto bindings = nb::cast<std::shared_ptr<PyNativeOperatorBindings>>(
      instance.attr("_holoscan_operator_bindings"));
  nb::object port = nb::cast(PyNativePort{std::move(bindings), name});
  if (dict.is_valid() && PyDict_SetItem(dict.ptr(), cache_key.ptr(), port.ptr()) != 0) {
    throw nb::python_error();
  }
  return port;
}

}  // namespace

namespace {

// Names the input a class-attribute Preserve refers to, by descriptor or by attribute name.
[[nodiscard]] std::string preserved_input_port(PyNativeOperatorBindings& bindings,
                                               const PyPreserve& preserve,
                                               const std::string& output) {
  const nb::object input = preserve.input();
  if (nb::isinstance<PyInputDescriptor>(input)) {
    return nb::cast<const PyInputDescriptor&>(input).name();
  }
  const std::string wanted = nb::cast<std::string>(input);
  std::string inputs;
  for (const auto& name : bindings.order()) {
    const auto& definition = bindings.port(name).definition;
    if (definition.direction != PortDirection::kInput) {
      continue;
    }
    if (definition.attribute_name == wanted || definition.port_name == wanted ||
        std::ranges::find(definition.attribute_aliases, wanted) !=
            definition.attribute_aliases.end()) {
      return definition.port_name;
    }
    inputs += (inputs.empty() ? "" : ", ") + definition.attribute_name;
  }
  throw nb::value_error(("preserves on output '" + output + "' names input '" + wanted +
                         "', which this operator does not declare; its inputs are: " +
                         (inputs.empty() ? "none" : inputs))
                            .c_str());
}

// Applies one port's class-attribute facets as if setup() had called the matching methods.
void apply_static_port_facets(const std::shared_ptr<PyNativeOperatorBindings>& bindings,
                              const std::string& name) {
  const auto& definition = bindings->port(name).definition;
  PyNativePort port{bindings, name};
  const bool output = definition.direction == PortDirection::kOutput;
  if (definition.discover_facts) {
    if (output) {
      port.lifecycle_tensor_facts(LifecycleStage::kDiscover, *definition.discover_facts);
    } else {
      port.lifecycle_tensor_requirement(LifecycleStage::kDiscover, *definition.discover_facts);
    }
  }
  if (const nb::object preserves = definition.preserves.borrow(); !preserves.is_none()) {
    for (nb::handle entry : nb::iter(preserves)) {
      const auto& preserve = nb::cast<const PyPreserve&>(entry);
      const PyNativePort input{bindings, preserved_input_port(*bindings, preserve, name)};
      const auto facts = preserve.facts();
      const auto layouts = preserve.axis_layouts();
      const auto fields = preserve.all_fields() ? nb::dict{} : mapping_items(preserve.fields());
      if (preserve.all_fields())
        port.preserves_fields(input);
      // A fields-only entry matches preserves_field(); an empty entry or a layout map requests
      // the same Tensor default as preserves(input). An explicitly empty field selection is a
      // no-op.
      if (preserve.preserves_tensor_facts()) {
        port.preserves(input, facts, layouts);
      }
      for (const auto& [field, mappings] : fields) {
        port.preserves_field(input, nb::cast<std::string>(field), mappings);
      }
    }
  }
  if (const nb::object fields = definition.field_values.borrow(); !fields.is_none()) {
    for (const auto& [field, values] : mapping_items(fields)) {
      if (output) {
        port.produces_field(nb::cast<std::string>(field), values);
      } else {
        port.expects_field(nb::cast<std::string>(field), values);
      }
    }
  }
}

// A port that binds facts at Discover needs a Discover callback; without one registered in
// setup(), use the class's discover() method.
void bind_static_discover_stage(PyNativeOperatorBindings& bindings,
                                PyLifecycleHookBindings& lifecycle) {
  if (lifecycle.has(LifecycleStage::kDiscover)) {
    return;
  }
  for (const auto& name : bindings.order()) {
    const auto& definition = bindings.port(name).definition;
    if (!definition.discover_facts) {
      continue;
    }
    try {
      lifecycle.bind(LifecycleStage::kDiscover, "discover", true);
    } catch (const RuntimeError& error) {
      if (error.code() != ErrorCode::kNotFound) {
        throw;
      }
      throw RuntimeError{
          Error{ErrorCode::kNotFound,
                "PYTHON_DISCOVER_CALLBACK_REQUIRED port=" + definition.port_name +
                    " reason=discover_facts needs a discover(self, context) method or a Discover "
                    "stage registered in setup()"}};
    }
    return;
  }
}

}  // namespace

void setup_native_operator(nb::handle callback, ForeignOperatorSpec& spec,
                           const std::shared_ptr<PyNativeOperatorBindings>& bindings,
                           PyLifecycleHookBindings& lifecycle) {
  const ScopedNativeSetupBindings setup_scope{*bindings};
  lifecycle.reset();
  PyNativeOperatorSpec python_spec{spec, bindings, lifecycle};
  try {
    if (!callback.is_none()) {
      // Python may retain the spec past setup(). Its copy shares the borrows that invalidate()
      // expires; a reference would dangle once this frame returns.
      callback(nb::cast(python_spec, nb::rv_policy::copy));
    } else {
      for (const std::string& name : bindings->order()) {
        const NativePortBinding& binding = bindings->port(name);
        const PyNativePort port{bindings, name};
        if (binding.definition.direction == PortDirection::kInput) {
          (void)python_spec.input(port, std::nullopt, false);
        } else {
          (void)python_spec.output(port, std::nullopt);
        }
      }
    }
    for (const auto& name : bindings->order()) {
      const auto& definition = bindings->port(name).definition;
      const nb::object tensor_spec = definition.tensor_spec.borrow();
      if (!tensor_spec.is_none()) {
        PyNativePort port{bindings, name};
        if (definition.direction == PortDirection::kInput) {
          port.expects_tensor(nb::cast<const PyTensorInputSpec&>(tensor_spec));
        } else {
          port.produces_tensor(nb::cast<const PyTensorOutputSpec&>(tensor_spec),
                               std::nullopt,
                               std::nullopt,
                               std::nullopt);
        }
      }
    }
    for (const auto& name : bindings->order()) {
      apply_static_port_facets(bindings, name);
    }
    bind_static_discover_stage(*bindings, lifecycle);
  } catch (...) {
    python_spec.invalidate();
    throw;
  }
  python_spec.invalidate();
}

void compute_native_operator(nb::handle callback, ExecutionContext& context,
                             const std::shared_ptr<PyNativeOperatorBindings>& bindings) {
  const PyImportedTensorScope tensor_scope{context.cuda_stream().get()};
  const nb::object python_context =
      nb::cast(PyExecutionContext{context, bindings}, nb::rv_policy::move);
  PyExecutionContext& native_context = *nb::inst_ptr<PyExecutionContext>(python_context);
  try {
    callback(python_context);
  } catch (...) {
    native_context.invalidate();
    throw;
  }
  native_context.invalidate();
}

void init_native_io(nb::module_& module) {
  (void)python::bind_class_in_module<PyNativeOperatorBindings>(
      module, "holoscan._core", "_NativeOperatorBindings");
  auto native_port_type =
      python::bind_class_in_module<PyNativePort>(module, "holoscan", "OperatorPort");
  native_port_type.def_prop_ro("name", &PyNativePort::name)
      .def_prop_ro("direction", &PyNativePort::direction)
      .def_prop_ro("payload_type", &PyNativePort::payload_type)
      .def("selection", &PyNativePort::selection)
      .def(
          "selected_sample",
          &PyNativePort::selected_sample,
          "Return the frozen scalar selection for this compute callback without a Core read claim. "
          "The facade is valid only on the callback thread; data is converted lazily to an owning "
          "Python value.")
      .def("selected_batch", &PyNativePort::selected_batch)
      .def("receive", &PyNativePort::receive)
      .def("receive_data", &PyNativePort::receive_data)
      // No emit_ref binding: Python schema values convert into fresh native owners, so a
      // reference overload would not preserve prepared storage or avoid conversion allocations.
      // forward(SelectedSample) publishes the live native schema without that conversion.
      .def("emit",
           &PyNativePort::emit,
           nb::arg("data").none(),
           nb::kw_only(),
           nb::arg("options") = nb::none())
      .def("try_emit",
           &PyNativePort::try_emit,
           nb::arg("data").none(),
           nb::kw_only(),
           nb::arg("options") = nb::none(),
           "Attempt publication during cooperative work without consuming the caller's value. "
           "Requires allow_continuation() and its active compute callback; an ordinary callback "
           "raises InvalidArgumentError with RUNTIME_CONTINUATION_NOT_ACTIVE, owner/output "
           "context, and a remedy. Use ordinary emit when continuation is not needed. "
           "Supports scalars, process-local Python objects, and owning Tensor values on supported "
           "routes. On blocked, retain the value, register wait_token with "
           "context.request_continuation_when_writable(), then return from compute. "
           "A blocked result cannot be ignored or followed by another publication or work action.")
      .def(
          "forward",
          [](const PyNativePort& port, const PySample& sample, nb::handle options) {
            port.forward(sample, sample.data(), options);
          },
          nb::arg("sample"),
          nb::kw_only(),
          nb::arg("options") = nb::none(),
          "Forward one received sample without replacing its data.\n\n"
          "Every field absent from options inherits from the source sample metadata. Use emit() "
          "for a fused result whose absent provenance fields must remain absent.")
      .def("forward",
           &PyNativePort::forward,
           nb::arg("sample"),
           nb::arg("data").none(),
           nb::kw_only(),
           nb::arg("options") = nb::none(),
           "Forward one received sample while replacing its data.\n\n"
           "Every field absent from options inherits from the source sample metadata. Use emit() "
           "for a fused result whose absent provenance fields must remain absent.")
      .def("forward",
           &PyNativePort::forward_selected,
           nb::arg("sample"),
           nb::kw_only(),
           nb::arg("options") = nb::none(),
           "Forward an ordinary generated schema from this Operator's scalar selection.\n\n"
           "Every field absent from options inherits from the source sample metadata. "
           "Publication encodes synchronously without materializing Python data or copying the "
           "native value. The selection must be live on the creating callback thread. Tensor "
           "descriptors and other payload kinds are unsupported; use their owning APIs or output "
           "Tensor loans. Encoding and transport costs remain.")
      .def("allocate_tensor",
           &PyNativePort::allocate_tensor,
           nb::kw_only(),
           nb::arg("shape"),
           nb::arg("dtype"),
           nb::arg("strides") = nb::none(),
           nb::arg("options") = nb::none())
      .def("allocate_tensors",
           &PyNativePort::allocate_tensors,
           nb::arg("descriptor"),
           nb::arg("requests"),
           nb::kw_only(),
           nb::arg("options") = nb::none(),
           "Allocate and publish every Tensor field of a descriptor-backed schema.\n\n"
           "The requests mapping must contain every canonical field name. The returned context "
           "manager exposes provider-owned Tensors through its read-only tensors mapping and "
           "publishes them atomically with descriptor metadata on successful exit. This API "
           "supports schemas with one or multiple Tensor fields.")
      .def("produces_tensor",
           &PyNativePort::produces_tensor,
           nb::arg("spec"),
           nb::arg("byte_span") = nb::none(),
           nb::kw_only(),
           nb::arg("memory_kind") = nb::none(),
           nb::arg("field") = nb::none(),
           nb::rv_policy::reference_internal)
      .def("expects_tensor",
           &PyNativePort::expects_tensor,
           nb::arg("spec"),
           nb::kw_only(),
           nb::arg("field") = nb::none(),
           nb::rv_policy::reference_internal)
      .def("accepts_projected_tensor",
           &PyNativePort::accepts_projected_tensor,
           nb::rv_policy::reference_internal,
           "Allow one direct, same-process descriptor-schema Tensor projection to connect to "
           "this Tensor input. Projection fanout and mixed full-schema/projected delivery are "
           "not supported.")
      .def("expected_rate",
           &PyNativePort::expected_rate,
           nb::arg("numerator_hz"),
           nb::arg("denominator_hz") = 1U,
           nb::rv_policy::reference_internal)
      .def("nominal_rate",
           &PyNativePort::nominal_rate,
           nb::arg("numerator_hz"),
           nb::arg("denominator_hz") = 1U,
           nb::rv_policy::reference_internal)
      .def("lifecycle_tensor_facts",
           &PyNativePort::lifecycle_tensor_facts,
           nb::arg("stage"),
           nb::arg("facts"),
           "Declare that this Tensor output binds `facts` from its operator's `stage` callback "
           "with LifecycleContext.bind_tensor_facts(). The output's setup contract is the envelope "
           "the binding refines.",
           nb::rv_policy::reference_internal)
      .def("lifecycle_tensor_requirement",
           &PyNativePort::lifecycle_tensor_requirement,
           nb::arg("stage"),
           nb::arg("facts"),
           "Declare that this Tensor input binds the requirement `facts` from its operator's "
           "`stage` callback with LifecycleContext.bind_tensor_requirement().",
           nb::rv_policy::reference_internal)
      .def("follows",
           nb::overload_cast<const PyNativePort&, std::uint32_t, std::uint32_t>(
               &PyNativePort::follows),
           nb::arg("input"),
           nb::kw_only(),
           nb::arg("numerator") = 1U,
           nb::arg("denominator") = 1U,
           nb::rv_policy::reference_internal)
      .def("follows",
           nb::overload_cast<const PyNativePort&, RateRatio>(&PyNativePort::follows),
           nb::arg("input"),
           nb::arg("ratio"),
           nb::rv_policy::reference_internal)
      .def("preserves",
           &PyNativePort::preserves,
           nb::arg("input"),
           nb::arg("facts") = nb::none(),
           nb::kw_only(),
           nb::arg("axis_layouts") = nb::none(),
           nb::sig("def preserves(self, input: holoscan.OperatorPort, "
                   "facts: holoscan.tensor.TensorFact | None = None, *, axis_layouts: "
                   "collections.abc.Mapping[holoscan.tensor.TensorAxisLayout, "
                   "holoscan.tensor.TensorAxisLayout] | None = None) -> holoscan.OperatorPort"),
           nb::rv_policy::reference_internal)
      .def("expects_field",
           &PyNativePort::expects_field,
           nb::arg("field"),
           nb::arg("values"),
           nb::sig("def expects_field(self, field: str, values: int | "
                   "collections.abc.Iterable[int]) -> holoscan.OperatorPort"),
           nb::rv_policy::reference_internal)
      .def("produces_field",
           &PyNativePort::produces_field,
           nb::arg("field"),
           nb::arg("values"),
           nb::sig(
               "def produces_field(self, field: str, values: int | "
               "collections.abc.Iterable[int] | holoscan.ParameterField) -> holoscan.OperatorPort"),
           nb::rv_policy::reference_internal)
      .def("preserves_fields",
           &PyNativePort::preserves_fields,
           nb::arg("input"),
           nb::rv_policy::reference_internal)
      .def("preserves_field",
           &PyNativePort::preserves_field,
           nb::arg("input"),
           nb::arg("field"),
           nb::arg("mappings") = nb::none(),
           nb::sig("def preserves_field(self, input: holoscan.OperatorPort, field: str, "
                   "mappings: collections.abc.Mapping[int, int | collections.abc.Iterable[int]] "
                   "| None = None) -> holoscan.OperatorPort"),
           nb::rv_policy::reference_internal);
  auto native_spec_type =
      python::bind_class_in_module<PyNativeOperatorSpec>(module, "holoscan", "OperatorSpec");
  native_spec_type
      .def("resource",
           &PyNativeOperatorSpec::resource,
           nb::arg("slot"),
           nb::kw_only(),
           nb::arg("supply") = BindingSupply::kExternalRequired,
           nb::arg("factory").none() = nb::none())
      .def("resource_source",
           &PyNativeOperatorSpec::resource_source,
           nb::arg("slot"),
           nb::arg("source"))
      .def("input",
           &PyNativeOperatorSpec::input,
           nb::arg("port"),
           nb::kw_only(),
           nb::arg("queue_depth") = nb::none(),
           nb::arg("optional") = false,
           "Declare an input port; optional=True permits an unwired Exact/SafeDefault side input.")
      .def("output",
           &PyNativeOperatorSpec::output,
           nb::arg("port"),
           nb::kw_only(),
           nb::arg("max_emits_per_compute") = nb::none())
      .def("readable_source",
           &PyNativeOperatorSpec::source<ReadableSource>,
           nb::arg("source"),
           nb::kw_only(),
           nb::arg("capacity").noconvert() = 1U,
           nb::arg("clock").none() = nb::none(),
           nb::sig("def readable_source(self, source: holoscan.ReadableSource, *, "
                   "capacity: int = 1, clock: holoscan.clocks.ClockKey | None = None) -> None"))
      .def("notification_source",
           &PyNativeOperatorSpec::notification_source,
           nb::arg("source"),
           nb::kw_only(),
           nb::arg("capacity").noconvert(),
           nb::arg("clock").none() = nb::none(),
           nb::arg("sender_reference_capacity").noconvert() = 1U,
           nb::sig("def notification_source(self, source: holoscan.NotificationSource, *, "
                   "capacity: int, clock: holoscan.clocks.ClockKey | None = None, "
                   "sender_reference_capacity: int = 1) -> None"))
      .def("doorbell_source",
           &PyNativeOperatorSpec::source<DoorbellSource>,
           nb::arg("source"),
           nb::kw_only(),
           nb::arg("capacity").noconvert(),
           nb::arg("clock").none() = nb::none(),
           nb::sig("def doorbell_source(self, source: holoscan.DoorbellSource, *, "
                   "capacity: int, clock: holoscan.clocks.ClockKey | None = None) -> None"))
      .def("lifecycle", &PyNativeOperatorSpec::lifecycle);
  auto native_lifecycle_builder_type = python::bind_class_in_module<PyNativeLifecycleBuilder>(
      module, "holoscan.lifecycle", "OperatorLifecycleBuilder");
  native_lifecycle_builder_type
      .def("stage", &PyNativeLifecycleBuilder::stage, nb::arg("stage"), nb::arg("method"))
      .def("optional", &PyNativeLifecycleBuilder::optional, nb::arg("stage"), nb::arg("method"));
  auto on_violation_type =
      python::bind_enum_in_module<OnViolation>(module, "holoscan", "OnViolation");
  on_violation_type.value("SAFE_DEFAULT", OnViolation::kSafeDefault)
      .value("EMIT_WITNESS", OnViolation::kEmitWitness)
      .value("FAIL_RUN", OnViolation::kFailRun);
  auto activation_reason_type =
      python::bind_enum_in_module<ActivationReason>(module, "holoscan", "ActivationReason");
  activation_reason_type.value("NOMINAL", ActivationReason::kNominal)
      .value("MAX_START_DELAY_EXCEEDED", ActivationReason::kMaxStartDelayExceeded)
      .value("INVARIANT_VIOLATED", ActivationReason::kInvariantViolated);
  auto work_activation_reason_type =
      python::bind_enum_in_module<WorkActivationReason>(module, "holoscan", "WorkActivationReason");
  work_activation_reason_type.value("INPUT", WorkActivationReason::kInput)
      .value("NOTIFICATION", WorkActivationReason::kNotification)
      .value("RUN_START_SEED", WorkActivationReason::kRunStartSeed)
      .value("CONTINUATION", WorkActivationReason::kContinuation);
  auto tag_type = python::bind_class_in_module<Tag>(
      module,
      "holoscan",
      "Tag",
      "Immutable activation identity copied from a live callback. Equality and hashing compare "
      "all fields within the enclosing RunSession and Operator; equal fields across different "
      "runs or operators are unrelated. Fields are identity values, not time coordinates. "
      "A Tag carries no callback authority and may be retained after the callback.");
  tag_type.def_ro("sequence", &Tag::sequence)
      .def_ro("generation", &Tag::generation)
      .def_ro("reserved", &Tag::reserved)
      .def_prop_ro("valid", &Tag::valid)
      .def(
          "__eq__", [](Tag lhs, Tag rhs) { return lhs == rhs; }, nb::is_operator())
      .def("__hash__", [](Tag value) { return std::hash<Tag>{}(value); })
      .def("__repr__", [](Tag value) {
        return "Tag(sequence=" + std::to_string(value.sequence) +
               ", generation=" + std::to_string(value.generation) +
               ", reserved=" + std::to_string(value.reserved) + ")";
      });
  auto capacity_token_type = python::bind_class_in_module<CapacityWaitToken>(
      module,
      "holoscan",
      "CapacityWaitToken",
      "Opaque owning identity of one blocked publication. Copies retain no payload, waiter, or "
      "callback. Equal copies are unhashable. Only the creating live work turn can register "
      "this token.");
  capacity_token_type
      .def(
          "__eq__",
          [](const CapacityWaitToken& lhs, const CapacityWaitToken& rhs) { return lhs == rhs; },
          nb::is_operator())
      .def("__copy__", [](const CapacityWaitToken& value) { return value; })
      .def(
          "__deepcopy__",
          [](const CapacityWaitToken& value, const nb::dict&) { return value; },
          nb::arg("memo"));
  capacity_token_type.attr("__hash__") = nb::none();
  auto emit_attempt_type = python::bind_class_in_module<EmitAttempt>(
      module,
      "holoscan",
      "EmitAttempt",
      "Accepted publication or proven capacity pressure with nothing accepted. Inspect accepted "
      "or blocked explicitly. A blocked result carries its owning wait_token.");
  emit_attempt_type.def_prop_ro("accepted", &EmitAttempt::accepted)
      .def_prop_ro("blocked", &EmitAttempt::blocked)
      .def_prop_ro("wait_token", &EmitAttempt::wait_token)
      .def("__bool__", [](const EmitAttempt&) -> bool {
        throw nb::type_error("Inspect EmitAttempt.accepted or EmitAttempt.blocked explicitly");
      });
  auto activation_status_type =
      python::bind_class_in_module<ActivationStatus>(module, "holoscan", "ActivationStatus");
  activation_status_type
      .def(nb::init<ActivationReason, OnViolation>(),
           nb::kw_only(),
           nb::arg("reason") = ActivationReason::kNominal,
           nb::arg("policy") = OnViolation::kEmitWitness)
      .def_ro("reason", &ActivationStatus::reason)
      .def_ro("policy", &ActivationStatus::policy)
      .def(
          "__eq__",
          [](ActivationStatus lhs, ActivationStatus rhs) {
            return lhs.reason == rhs.reason && lhs.policy == rhs.policy;
          },
          nb::is_operator())
      .def("__hash__",
           [](ActivationStatus value) {
             return nb::hash(nb::make_tuple(value.reason, value.policy));
           })
      .def("__repr__", [](ActivationStatus value) {
        return "ActivationStatus(reason=" + python_repr(nb::cast(value.reason)) +
               ", policy=" + python_repr(nb::cast(value.policy)) + ")";
      });
  auto execution_context_type =
      python::bind_class_in_module<PyExecutionContext>(module, "holoscan", "ExecutionContext");
  execution_context_type
      .def_prop_ro("operator_path",
                   &PyExecutionContext::operator_path,
                   "Canonical percent-encoded path of the active operator callback.")
      .def("stream",
           &PyExecutionContext::stream,
           nb::sig("def stream(self) -> object"),
           "Borrow the SDK stream during compute(). Use with ctx.stream() for CuPy work. "
           "Do not save its handle for submissions from start(), stop(), finalizers, or other "
           "threads.")
      .def("clock", &PyExecutionContext::clock)
      .def("tag", &PyExecutionContext::tag, "Copy the current callback's activation identity.")
      .def("activation_reason",
           &PyExecutionContext::activation_reason,
           "Return the active cooperative work reason, independently of activation.reason. "
           "Requires an opted-in work item and a live callback.")
      .def("origin_tag",
           &PyExecutionContext::origin_tag,
           "Copy the initial activation identity of the active cooperative work item. "
           "Requires an opted-in work item and a live callback. The value survives retirement.")
      .def("request_continuation",
           &PyExecutionContext::request_continuation,
           "Stage a fresh callback for the same work after successful callback retirement. "
           "Repeating this action coalesces; a conflicting action fails the work even if caught.")
      .def("request_continuation_when_writable",
           &PyExecutionContext::request_continuation_when_writable,
           nb::arg("token"),
           "Stage a fresh callback when the exact blocked output route becomes writable. "
           "Register the token from this live turn, retain the pending value, then return. "
           "Repeating the same token coalesces; stale or conflicting actions fail even if caught.")
      .def("request_source_end_of_stream",
           &PyExecutionContext::request_source_end_of_stream,
           "Finish the active zero-input source work and irreversibly seal new notification jobs. "
           "Accepted jobs and their continuations drain before ordered output EOS. "
           "Requires successful full retirement; conflicts fail even if caught.")
      .def("complete_work_item",
           &PyExecutionContext::complete_work_item,
           "Stage successful completion of the active work after callback retirement. "
           "This is neither source end-of-stream nor whole-run completion. Successful return "
           "without another action also completes the work.")
      .def("request_restart_with_admission",
           nb::overload_cast<LifecycleRestartAdmissionOptions>(
               &PyExecutionContext::request_restart_with_admission, nb::const_),
           nb::arg("options"),
           "Request restart of this operator from its live compute callback.")
      .def("request_restart_with_admission",
           nb::overload_cast<const PyLifecycleOperatorRef&, LifecycleRestartAdmissionOptions>(
               &PyExecutionContext::request_restart_with_admission, nb::const_),
           nb::arg("target"),
           nb::arg("options"),
           "Request restart of an authorized target from this live compute callback.")
      .def("inspect_restart", &PyExecutionContext::inspect_restart, nb::arg("receipt"))
      .def("withdraw_restart",
           &PyExecutionContext::withdraw_restart,
           nb::arg("receipt"),
           "Withdraw this operator epoch's contribution from its live compute callback.")
      .def_prop_ro("tag_time", &PyExecutionContext::tag_time)
      .def_prop_ro("activation_time", &PyExecutionContext::activation_time)
      .def_prop_ro("trace_id", &PyExecutionContext::trace_id)
      .def_prop_ro("activation", &PyExecutionContext::activation)
      .def_prop_ro("stop_requested", &PyExecutionContext::stop_requested)
      .def("request_completion", &PyExecutionContext::request_completion)
      .def("request_stop", &PyExecutionContext::request_stop);
  auto cuda_stream_type =
      python::bind_class_in_module<PyCudaStream>(module, "holoscan._core", "_CudaStream");
  cuda_stream_type.def("__cuda_stream__", &PyCudaStream::cuda_stream)
      .def("__enter__", &PyCudaStream::enter, nb::rv_policy::reference_internal)
      .def("__exit__",
           &PyCudaStream::exit,
           nb::arg("exc_type").none(),
           nb::arg("exc_value").none(),
           nb::arg("traceback").none());
  module.def(
      "_test_cuda_stream_scope",
      [](std::uintptr_t pointer, int device) {
        return PyCudaStream{reinterpret_cast<cudaStream_t>(pointer), device};
      },
      nb::arg("pointer"),
      nb::arg("device") = 0);
  auto tensor_loan_type =
      python::bind_class_in_module<PyTensorLoan>(module, "holoscan.tensor", "TensorLoan");
  tensor_loan_type.def_prop_ro("tensor", &PyTensorLoan::tensor)
      .def("__enter__", &PyTensorLoan::enter, nb::rv_policy::reference_internal)
      .def("__exit__",
           &PyTensorLoan::exit,
           nb::arg("exc_type").none(),
           nb::arg("exc_value").none(),
           nb::arg("traceback").none());
  auto tensor_schema_loan_type = python::bind_class_in_module<PyTensorSchemaLoan>(
      module, "holoscan.tensor", "TensorSchemaLoan");
  tensor_schema_loan_type.def_prop_ro("tensors", &PyTensorSchemaLoan::tensors)
      .def("__enter__", &PyTensorSchemaLoan::enter, nb::rv_policy::reference_internal)
      .def("__exit__",
           &PyTensorSchemaLoan::exit,
           nb::arg("exc_type").none(),
           nb::arg("exc_value").none(),
           nb::arg("traceback").none());
  auto tensor_loan_request_type =
      python::bind_class_in_module<PyTensorLoanRequest>(module, "holoscan.tensor", "LoanRequest");
  tensor_loan_request_type
      .def(nb::init<std::vector<std::int64_t>, nb::handle, nb::handle>(),
           nb::kw_only(),
           nb::arg("shape"),
           nb::arg("dtype"),
           nb::arg("strides") = nb::none())
      .def_prop_ro("shape", &PyTensorLoanRequest::shape)
      .def_prop_ro("dtype", &PyTensorLoanRequest::dtype)
      .def_prop_ro("strides", &PyTensorLoanRequest::strides);
  auto sample_metadata_version_type = python::bind_class_in_module<SampleMetadataVersion>(
      module, "holoscan", "SampleMetadataVersion");
  sample_metadata_version_type.def_ro("major", &SampleMetadataVersion::major)
      .def_ro("minor", &SampleMetadataVersion::minor);
  auto sample_flags_type = python::bind_enum_in_module<SampleFlags>(
      module, "holoscan", "SampleFlags", nb::is_arithmetic(), nb::is_flag());
  sample_flags_type.value("NONE", SampleFlags::kNone)
      .value("INVALID", SampleFlags::kInvalid)
      .value("DEGRADED", SampleFlags::kDegraded);
  auto payload_kind_type =
      python::bind_enum_in_module<PayloadKind>(module, "holoscan", "PayloadKind");
  payload_kind_type.value("INLINE_TYPED", PayloadKind::kInlineTyped)
      .value("SERIALIZED_BYTES", PayloadKind::kSerializedBytes)
      .value("DESCRIPTOR_BACKED", PayloadKind::kDescriptorBacked)
      .value("COMPATIBILITY_PAYLOAD", PayloadKind::kCompatibilityPayload)
      .value("CONTROL_EMPTY", PayloadKind::kControlEmpty);
  auto sample_metadata_type =
      python::bind_class_in_module<SampleMetadata>(module, "holoscan", "SampleMetadata");
  sample_metadata_type.def_prop_ro("version",
                                   [](const SampleMetadata& value) { return value.version; });
  sample_metadata_type.def_ro("sequence", &SampleMetadata::sequence)
      .def_ro("capture_timestamp_ns", &SampleMetadata::capture_timestamp_ns)
      .def_prop_ro("capture_time", &SampleMetadata::capture_time)
      .def_prop_ro("source_clock_id",
                   [](const SampleMetadata& value) { return value.source_clock_id.value; })
      .def_ro("publish_timestamp_ns", &SampleMetadata::publish_timestamp_ns)
      .def_prop_ro("publish_time", &SampleMetadata::publish_time)
      .def_prop_ro("publish_clock_id",
                   [](const SampleMetadata& value) { return value.publish_clock_id.value; })
      .def_ro("trace_id", &SampleMetadata::trace_id)
      .def_ro("frame_id", &SampleMetadata::frame_id)
      .def_ro("byte_size", &SampleMetadata::byte_size)
      .def_ro("payload_kind", &SampleMetadata::payload_kind)
      .def_ro("flags", &SampleMetadata::flags)
      .def_prop_ro("valid", &SampleMetadata::valid)
      .def_prop_ro("degraded", &SampleMetadata::degraded);
  auto emit_options_type = python::bind_class_in_module<PyEmitOptions>(
      module,
      "holoscan",
      "EmitOptions",
      "Publication metadata overrides. Fields omitted from user-created options inherit from "
      "the source when passed to Output.forward(). Options returned by ProvenanceAccumulator "
      "are authoritative and can only be passed to Output.emit().");
  emit_options_type
      .def(nb::init<nb::handle, nb::handle, nb::handle, nb::handle>(),
           nb::kw_only(),
           nb::arg("capture_time") = nb::none(),
           nb::arg("frame_id") = nb::none(),
           nb::arg("trace_id") = nb::none(),
           nb::arg("flags") = nb::none())
      .def_prop_ro("capture_time", &PyEmitOptions::capture_time)
      .def_prop_ro("frame_id", &PyEmitOptions::frame_id)
      .def_prop_ro("trace_id", &PyEmitOptions::trace_id)
      .def_prop_ro("flags", &PyEmitOptions::flags)
      .def_prop_ro(
          "authoritative",
          &PyEmitOptions::authoritative,
          "Whether absent fields are authoritative rather than forwarding inheritance requests.")
      .def("__eq__", &PyEmitOptions::equals, nb::is_operator())
      .def("__hash__", &PyEmitOptions::hash)
      .def("__repr__", &PyEmitOptions::repr);
  auto scalar_sample_type =
      python::bind_class_in_module<PySample>(module, "holoscan", "Sample", nb::is_generic());
  scalar_sample_type.def_prop_ro("data", &PySample::data)
      .def_prop_ro("metadata", &PySample::metadata, nb::rv_policy::reference_internal)
      .def_prop_ro("is_stale", &PySample::is_stale)
      .def_prop_ro("is_missing", &PySample::is_missing);
  auto selected_sample_type = python::bind_class_in_module<PySelectedSample>(
      module,
      "holoscan",
      "SelectedSample",
      "Read-only callback-scoped scalar selection with lazy owning data projection.",
      nb::is_generic());
  selected_sample_type
      .def_prop_ro("data",
                   &PySelectedSample::data,
                   "Materialize an owning Python projection of the selected payload on demand.")
      .def_prop_ro("metadata",
                   &PySelectedSample::metadata,
                   "Return callback-scoped metadata for the frozen selection.")
      .def_prop_ro("is_stale",
                   &PySelectedSample::is_stale,
                   "Return whether the frozen selection reused stale history.");
  auto input_state_type = python::bind_enum_in_module<InputState>(module, "holoscan", "InputState");
  input_state_type.value("SELECTED", InputState::kSelected)
      .value("REUSED", InputState::kReused)
      .value("SAFE_DEFAULT", InputState::kSafeDefault)
      .value("ABSENT", InputState::kAbsent)
      .value("NOT_SELECTED", InputState::kNotSelected);
  auto selection_reason_type =
      python::bind_enum_in_module<SelectionReason>(module, "holoscan", "SelectionReason");
  selection_reason_type.value("NONE", SelectionReason::kNone)
      .value("NEVER_SEEN", SelectionReason::kNeverSeen)
      .value("TOO_STALE", SelectionReason::kTooStale)
      .value("INSUFFICIENT_HISTORY", SelectionReason::kInsufficientHistory)
      .value("WINDOW_TIMEOUT", SelectionReason::kWindowTimeout)
      .value("WINDOW_SAMPLE_LIMIT", SelectionReason::kWindowSampleLimit)
      .value("WINDOW_PENDING_LIMIT", SelectionReason::kWindowPendingLimit)
      .value("END_OF_STREAM", SelectionReason::kEndOfStream)
      .value("NOT_CONNECTED", SelectionReason::kNotConnected)
      .value("ALIGNMENT_WINDOW_MISS", SelectionReason::kAlignmentWindowMiss)
      .value("NOT_SELECTED_FOR_ACTIVATION", SelectionReason::kNotSelectedForActivation)
      .value("CAPTURE_TIME_ABSENT", SelectionReason::kCaptureTimeAbsent)
      .value("CLOCK_INCOMPARABLE", SelectionReason::kClockIncomparable)
      .value("CONVERSION_UNAVAILABLE", SelectionReason::kConversionUnavailable);
  auto input_selection_type =
      python::bind_class_in_module<InputSelection>(module, "holoscan", "InputSelection");
  input_selection_type
      .def(nb::init<InputState, SelectionReason>(),
           nb::kw_only(),
           nb::arg("state"),
           nb::arg("reason"))
      .def_ro("state", &InputSelection::state)
      .def_ro("reason", &InputSelection::reason)
      .def(
          "__eq__",
          [](InputSelection lhs, InputSelection rhs) {
            return lhs.state == rhs.state && lhs.reason == rhs.reason;
          },
          nb::is_operator())
      .def("__hash__",
           [](InputSelection value) { return nb::hash(nb::make_tuple(value.state, value.reason)); })
      .def("__repr__", [](InputSelection value) {
        return "InputSelection(state=" + python_repr(nb::cast(value.state)) +
               ", reason=" + python_repr(nb::cast(value.reason)) + ")";
      });
  auto selected_batch_iterator_type = python::bind_class_in_module<PySelectedBatchIterator>(
      module, "holoscan._core", "_SelectedBatchIterator");
  selected_batch_iterator_type
      .def("__iter__", &PySelectedBatchIterator::iter, nb::rv_policy::reference_internal)
      .def("__next__", &PySelectedBatchIterator::next);
  auto selected_batch_type = python::bind_class_in_module<PySelectedBatch>(
      module, "holoscan", "SelectedBatch", nb::is_generic());
  selected_batch_type.def("__len__", &PySelectedBatch::size)
      .def("__getitem__",
           [](const PySelectedBatch& batch, std::int64_t index) { return batch.item(index); })
      .def("__getitem__", &PySelectedBatch::items)
      .def("__iter__", &PySelectedBatch::iter);

  python::bind_class_in_module<PyParameterField>(
      module,
      "holoscan",
      "ParameterField",
      "Own a Parameter name and complete mapping for an output field promise.")
      .def(nb::init<std::string, nb::handle>(), nb::arg("parameter"), nb::arg("mapping"))
      .def_prop_ro("parameter", &PyParameterField::parameter)
      .def_prop_ro("mapping", &PyParameterField::mapping);
  python::bind_enum_in_module<PyFieldSelection>(module, "holoscan", "FieldSelection")
      .value("ALL_FIELDS", PyFieldSelection::kAllFields);
  module.attr("ALL_FIELDS") = nb::cast(PyFieldSelection::kAllFields);
  python::bind_class_in_module<PyPreserve>(module, "holoscan", "Preserve", doc::graph::kPreserve)
      .def(nb::init<nb::handle, std::optional<TensorFact>, nb::handle, nb::handle>(),
           nb::arg("input"),
           nb::arg("facts").none() = nb::none(),
           nb::kw_only(),
           nb::arg("axis_layouts").none() = nb::none(),
           nb::arg("fields").none() = nb::none())
      .def_prop_ro("input", &PyPreserve::input)
      .def_prop_ro("facts", &PyPreserve::facts)
      .def_prop_ro("axis_layouts", &PyPreserve::axis_layouts)
      .def_prop_ro("fields", &PyPreserve::fields);

  auto input_type = python::bind_class_in_module<PyInputDescriptor>(
      module, "holoscan", "Input", doc::graph::kInputDescriptor);
  // Positional handles rather than *args: `self.port` runs this on every access, and nanobind
  // would otherwise build an argument tuple for each call.
  auto input_descriptor_get = [](const PyInputDescriptor& descriptor,
                                 nb::handle instance,
                                 nb::handle /*owner*/) -> nb::object {
    if (instance.is_none()) {
      return nb::cast(&descriptor, nb::rv_policy::reference);
    }
    if (nb::object port =
            hosted_operator_port(instance, descriptor.port_cache_key(), descriptor.name());
        port.is_valid()) {
      return port;
    }
    if (nb::isinstance<PyNativeOperatorBase>(instance)) {
      PyErr_Format(PyExc_TypeError,
                   "Input '%s' is unavailable during hosted operator __init__; access it from "
                   "setup or a runtime callback",
                   descriptor.name().c_str());
      throw nb::python_error();
    }
    return python_graph_interface_port(
        instance, descriptor.name(), PortDirection::kInput, descriptor.payload());
  };
  input_type
      .def(
          "__init__",
          [](PyInputDescriptor* self,
             std::string name,
             nb::handle payload,
             nb::handle view,
             std::optional<PyTensorInputSpec>
                 tensor_spec,
             std::optional<TensorFact>
                 discover_facts,
             nb::handle field_values) {
            const nb::object schema_type = nb::hasattr(payload, "_from_holoscan_schema")
                                               ? nb::borrow<nb::object>(payload)
                                               : nb::none();
            if (name.empty()) {
              throw nb::value_error(
                  "explicit port name must be nonempty; omit it to infer the attribute name");
            }
            new (self) PyInputDescriptor(std::move(name),
                                         &python_payload_registration(payload),
                                         view,
                                         schema_type,
                                         std::move(tensor_spec),
                                         discover_facts,
                                         field_values);
          },
          nb::arg("name"),
          nb::arg("payload_type"),
          nb::kw_only(),
          nb::arg("as_") = nb::none(),
          nb::arg("tensor_spec").none() = nb::none(),
          nb::arg("discover_facts").none() = nb::none(),
          nb::arg("field_values").none() = nb::none())
      .def("__set_name__",
           [](PyInputDescriptor& value, nb::handle owner, const std::string& name) {
             value.set_name(owner, name);
           })
      .def(
          "__init__",
          [](PyInputDescriptor* self,
             nb::handle payload,
             nb::handle view,
             std::optional<PyTensorInputSpec>
                 tensor_spec,
             std::optional<TensorFact>
                 discover_facts,
             nb::handle field_values) {
            const nb::object schema_type = nb::hasattr(payload, "_from_holoscan_schema")
                                               ? nb::borrow<nb::object>(payload)
                                               : nb::none();
            new (self) PyInputDescriptor("",
                                         &python_payload_registration(payload),
                                         view,
                                         schema_type,
                                         std::move(tensor_spec),
                                         discover_facts,
                                         field_values);
          },
          nb::arg("payload_type"),
          nb::kw_only(),
          nb::arg("as_").none() = nb::none(),
          nb::arg("tensor_spec").none() = nb::none(),
          nb::arg("discover_facts").none() = nb::none(),
          nb::arg("field_values").none() = nb::none())
      .def_prop_ro("name", [](const PyInputDescriptor& value) { return value.name(); })
      .def_prop_ro("payload_type",
                   [](const PyInputDescriptor& value) { return PyPayloadType{&value.payload()}; })
      .def_prop_ro("as_", &PyInputDescriptor::view)
      .def_prop_ro("tensor_spec",
                   [](const PyInputDescriptor& value) { return value.tensor_spec(); })
      .def_prop_ro("discover_facts",
                   [](const PyInputDescriptor& value) { return value.discover_facts(); })
      .def_prop_ro("field_values",
                   [](const PyInputDescriptor& value) { return value.field_values(); })
      .def("__get__",
           input_descriptor_get,
           nb::arg("instance").none(),
           nb::arg("owner").none(),
           nb::sig("def __get__(self, instance: None, owner: type[object], /) -> typing.Self"))
      .def("__get__",
           input_descriptor_get,
           nb::arg("instance").none(),
           nb::arg("owner").none(),
           nb::sig("def __get__(self, instance: holoscan.Graph, "
                   "owner: type[holoscan.Graph], /) -> holoscan.Port"))
      .def("__get__",
           input_descriptor_get,
           nb::arg("instance").none(),
           nb::arg("owner").none(),
           nb::sig("def __get__(self, instance: holoscan.Operator, "
                   "owner: type[holoscan.Operator], /) -> holoscan.OperatorPort"))
      .def("__set__", [](const PyInputDescriptor&, nb::handle, nb::handle) {
        PyErr_SetString(PyExc_AttributeError, "reusable Graph interface descriptors are read-only");
        throw nb::python_error();
      });

  auto output_type = python::bind_class_in_module<PyOutputDescriptor>(
      module, "holoscan", "Output", doc::graph::kOutputDescriptor);
  // Positional handles rather than *args: `self.port` runs this on every access, and nanobind
  // would otherwise build an argument tuple for each call.
  auto output_descriptor_get = [](const PyOutputDescriptor& descriptor,
                                  nb::handle instance,
                                  nb::handle /*owner*/) -> nb::object {
    if (instance.is_none()) {
      return nb::cast(&descriptor, nb::rv_policy::reference);
    }
    if (nb::object port =
            hosted_operator_port(instance, descriptor.port_cache_key(), descriptor.name());
        port.is_valid()) {
      return port;
    }
    if (nb::isinstance<PyNativeOperatorBase>(instance)) {
      PyErr_Format(PyExc_TypeError,
                   "Output '%s' is unavailable during hosted operator __init__; access it from "
                   "setup or a runtime callback",
                   descriptor.name().c_str());
      throw nb::python_error();
    }
    return python_graph_interface_port(
        instance, descriptor.name(), PortDirection::kOutput, descriptor.payload());
  };
  output_type
      .def(
          "__init__",
          [](PyOutputDescriptor* self,
             std::string name,
             nb::handle payload,
             std::optional<PyTensorOutputSpec>
                 tensor_spec,
             nb::handle preserves,
             std::optional<TensorFact>
                 discover_facts,
             nb::handle field_values) {
            const nb::object schema_type = nb::hasattr(payload, "_from_holoscan_schema")
                                               ? nb::borrow<nb::object>(payload)
                                               : nb::none();
            if (name.empty()) {
              throw nb::value_error(
                  "explicit port name must be nonempty; omit it to infer the attribute name");
            }
            new (self) PyOutputDescriptor(std::move(name),
                                          &python_payload_registration(payload),
                                          schema_type,
                                          std::move(tensor_spec),
                                          preserves,
                                          discover_facts,
                                          field_values);
          },
          nb::arg("name"),
          nb::arg("payload_type"),
          nb::kw_only(),
          nb::arg("tensor_spec").none() = nb::none(),
          nb::arg("preserves").none() = nb::none(),
          nb::arg("discover_facts").none() = nb::none(),
          nb::arg("field_values").none() = nb::none())
      .def("__set_name__",
           [](PyOutputDescriptor& value, nb::handle owner, const std::string& name) {
             value.set_name(owner, name);
           })
      .def(
          "__init__",
          [](PyOutputDescriptor* self,
             nb::handle payload,
             std::optional<PyTensorOutputSpec>
                 tensor_spec,
             nb::handle preserves,
             std::optional<TensorFact>
                 discover_facts,
             nb::handle field_values) {
            const nb::object schema_type = nb::hasattr(payload, "_from_holoscan_schema")
                                               ? nb::borrow<nb::object>(payload)
                                               : nb::none();
            new (self) PyOutputDescriptor("",
                                          &python_payload_registration(payload),
                                          schema_type,
                                          std::move(tensor_spec),
                                          preserves,
                                          discover_facts,
                                          field_values);
          },
          nb::arg("payload_type"),
          nb::kw_only(),
          nb::arg("tensor_spec").none() = nb::none(),
          nb::arg("preserves").none() = nb::none(),
          nb::arg("discover_facts").none() = nb::none(),
          nb::arg("field_values").none() = nb::none())
      .def_prop_ro("name", [](const PyOutputDescriptor& value) { return value.name(); })
      .def_prop_ro("payload_type",
                   [](const PyOutputDescriptor& value) { return PyPayloadType{&value.payload()}; })
      .def_prop_ro("tensor_spec",
                   [](const PyOutputDescriptor& value) { return value.tensor_spec(); })
      .def_prop_ro("preserves", &PyOutputDescriptor::preserves)
      .def_prop_ro("discover_facts",
                   [](const PyOutputDescriptor& value) { return value.discover_facts(); })
      .def_prop_ro("field_values",
                   [](const PyOutputDescriptor& value) { return value.field_values(); })
      .def("__get__",
           output_descriptor_get,
           nb::arg("instance").none(),
           nb::arg("owner").none(),
           nb::sig("def __get__(self, instance: None, owner: type[object], /) -> typing.Self"))
      .def("__get__",
           output_descriptor_get,
           nb::arg("instance").none(),
           nb::arg("owner").none(),
           nb::sig("def __get__(self, instance: holoscan.Graph, "
                   "owner: type[holoscan.Graph], /) -> holoscan.Port"))
      .def("__get__",
           output_descriptor_get,
           nb::arg("instance").none(),
           nb::arg("owner").none(),
           nb::sig("def __get__(self, instance: holoscan.Operator, "
                   "owner: type[holoscan.Operator], /) -> holoscan.OperatorPort"))
      .def("__set__", [](const PyOutputDescriptor&, nb::handle, nb::handle) {
        PyErr_SetString(PyExc_AttributeError, "reusable Graph interface descriptors are read-only");
        throw nb::python_error();
      });
}

}  // namespace holoscan
