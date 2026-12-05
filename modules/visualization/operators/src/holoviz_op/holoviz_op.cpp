// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The public face of HolovizOp: construction-time validation, port declaration, the temporal
// contract, and the lifecycle overrides forwarding into HolovizOp::Impl (holoviz_op_impl.cpp).

#include <holoscan/core/tensor_dtype.hpp>
#include <holoscan/visualization/holoviz_op.hpp>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <fmt/format.h>

#include <holoscan/core/payload_options.hpp>
#include <holoscan/core/schema_identity.hpp>
#include <holoscan/logger/logger.hpp>
#include <holoscan/sensor_io/schemas/image_schema_traits.hpp>

#include "common/holoviz_conversions.hpp"
#include "holoviz_op/desc_check.hpp"
#include "holoviz_op/holoviz_op_impl.hpp"
#include "holoviz_op/image_input.hpp"

namespace holoscan::visualization {

// Every legal stack (at most kMaxLayerPorts layers of any kind mix) must fit its kind pools, so
// the per-kind assignment below can never run out of slots once the aggregate cap has passed.
static_assert(kMaxImageLayerPorts >= kMaxLayerPorts && kMaxTensorLayerPorts >= kMaxLayerPorts);

/// Input queue depth declared for every layer port; per-edge ConnectionOptions tune individual
/// edges (the class documentation recommends a depth-1 mailbox for the trigger edge).
constexpr std::uint32_t kLayerInputQueueDepth = 8U;

namespace {

/// Name of the captured-frame output port a CudaSinkDesc sink declares.
constexpr const char* kOutputPortName = "output";
// A few color tables may queue between frames; each waits for the mask captured with it.
constexpr std::size_t kColorLutInputQueueDepth = 4U;

/// Human-readable kind of a declared layer, for diagnostics.
const char* layer_kind_name(const LayerDesc& desc) noexcept {
  return std::visit(
      [](const auto& d) -> const char* {
        using T = std::decay_t<decltype(d)>;
        if constexpr (std::is_same_v<T, ImageLayerDesc>) {
          return "image";
        } else if constexpr (std::is_same_v<T, GeometryLayerDesc>) {
          return "geometry";
        } else if constexpr (std::is_same_v<T, TextLayerDesc>) {
          return "text";
        } else {
          return "lut";
        }
      },
      desc);
}

/// Render `name[kind], name[kind], ...` for every declared layer, for diagnostics.
std::string describe_layers(const std::vector<LayerDecl>& layers) {
  std::string out;
  for (std::size_t i = 0; i < layers.size(); ++i) {
    if (i != 0) {
      out += ", ";
    }
    out += layers[i].port_name;
    out += '[';
    out += layer_kind_name(layers[i].desc);
    out += ']';
  }
  return out.empty() ? std::string{"<none>"} : out;
}

/// Reject a constructor argument: an invalid declaration is a recoverable authoring error.
[[noreturn]] void reject(std::string message) {
  throw holoscan::RuntimeError{holoscan::ErrorCode::kInvalidArgument, std::move(message)};
}

/// Name of the color table port of the LUT layer whose input port is \p layer_name.
std::string color_lut_port_name(std::string_view layer_name) {
  return fmt::format("{}_color_lut", layer_name);
}

/// The LUT declaration of \p layer when it binds a color table port, else nullptr.
const LUTLayerDesc* color_lut_input_desc(const LayerDecl& layer) noexcept {
  const auto* lut = std::get_if<LUTLayerDesc>(&layer.desc);
  return lut != nullptr && lut->color_lut_input ? lut : nullptr;
}

/// Warn once per process that the HSDK 5.0 constructor is on its way out.
void warn_legacy_constructor() {
  static std::once_flag warned;
  std::call_once(warned, [] {
    HOLOSCAN_LOG_WARN(
        "HolovizOp: the constructor that takes a trigger and max_input_age as separate arguments "
        "is deprecated and will be removed in a future release. Pass "
        "HolovizOpOptions{{.trigger = ..., .max_input_age = ...}} as the third argument instead; "
        "it is the supported constructor from now on.");
  });
}

}  // namespace

const void* HolovizOp::graph_operator_type_token(std::type_identity<HolovizOp>) noexcept {
  // Writable storage prevents read-only identical-data folding from merging concrete identities.
  static constinit std::byte token{};
  return &token;
}

HolovizOp::HolovizOp(LegacyArguments /*tag*/, LayerStack layer_stack, SinkDesc sink,
                     FrameTrigger trigger, std::chrono::nanoseconds max_input_age)
    : HolovizOp(std::move(layer_stack), std::move(sink),
                HolovizOpOptions{.trigger = std::move(trigger), .max_input_age = max_input_age}) {
  warn_legacy_constructor();
}

HolovizOp::HolovizOp(LayerStack layer_stack, SinkDesc sink, HolovizOpOptions options)
    : layer_stack_(std::move(layer_stack)),
      sink_(std::move(sink)),
      trigger_(std::move(options.trigger)),
      max_input_age_(options.max_input_age) {
  // Check every layer declaration before start(), where the render backend would otherwise be
  // the first to reject it.
  for (std::size_t i = 0; i < layer_stack_.layers().size(); ++i) {
    const LayerDecl& layer = layer_stack_.layers()[i];
    if (const auto problem = detail::check_layer_desc(layer.desc)) {
      reject(fmt::format("HolovizOp: layer {} '{}' ({}) has an invalid {}: {}.",
                         i,
                         layer.port_name,
                         layer_kind_name(layer.desc),
                         problem->field,
                         problem->detail));
    }
  }
  // Validate the temporal parameters before the layer count so a bad cadence fails immediately,
  // not after an otherwise-valid layer stack has already been accepted.
  if (max_input_age_ <= std::chrono::nanoseconds::zero()) {
    reject(
        fmt::format("HolovizOp: max_input_age must be > 0 ns; got {} ns.", max_input_age_.count()));
  }
  if (const auto* clock = std::get_if<ClockTrigger>(&trigger_);
      clock != nullptr && clock->period <= std::chrono::nanoseconds::zero()) {
    reject(fmt::format("HolovizOp: ClockTrigger period must be > 0 ns; got {} ns.",
                       clock->period.count()));
  }

  // Validate compile-time port capacity at construction so the failure surfaces early,
  // not mid-setup() when individual port accesses start terminating.
  if (layer_stack_.layers().size() > kMaxLayerPorts) {
    reject(
        fmt::format("HolovizOp: layer count {} exceeds kMaxLayerPorts ({}); increase the "
                    "compile-time limit or reduce the declared layer count.",
                    layer_stack_.layers().size(),
                    kMaxLayerPorts));
  }

  // The OnEach driver must be a declared layer; contract() would otherwise reference an unbound
  // port. An empty stack has nothing to drive rendering and needs a ClockTrigger.
  if (auto* layer = std::get_if<LayerTrigger>(&trigger_); layer != nullptr) {
    const auto& declared = layer_stack_.layers();
    if (layer->by_handle_) {
      // A handle must name the declaration it was taken from, not merely an in-range index. A
      // default handle names no declaration.
      if (layer->declaration_id_ == 0U || layer->layer >= declared.size() ||
          layer_stack_.declaration_ids_[layer->layer] != layer->declaration_id_) {
        reject(
            fmt::format("HolovizOp: LayerTrigger handle (index {}) does not name a layer of "
                        "this LayerStack; it is default-constructed or was taken from another "
                        "stack (declared layers: {}).",
                        layer->layer,
                        describe_layers(declared)));
      }
      trigger_layer_ = layer->layer;
    } else if (layer->by_name_) {
      for (std::size_t i = 0; i < declared.size(); ++i) {
        if (declared[i].port_name == layer->layer_name_) {
          trigger_layer_ = i;
          break;
        }
      }
      if (!trigger_layer_) {
        reject(
            fmt::format("HolovizOp: LayerTrigger names layer '{}', which is not declared "
                        "(declared layers: {}).",
                        layer->layer_name_,
                        describe_layers(declared)));
      }
    } else {
      if (layer->layer >= declared.size()) {
        reject(fmt::format(
            "HolovizOp: LayerTrigger layer {} is out of range for {} declared layer(s); name a "
            "declared layer, or use ClockTrigger for a layer-less operator.",
            layer->layer,
            declared.size()));
      }
      trigger_layer_ = layer->layer;
    }
    // trigger() reports only the driving index, whichever way the layer was named.
    *layer = LayerTrigger{*trigger_layer_};
  }

  // Layer names are the operator's input port names and the key for name-based wiring
  // (image_layer_input("video")), so they must be non-empty and unique. Checked here rather than
  // in LayerStack::add_*_layer so the stack builder stays infallible and chain-friendly.
  {
    const auto& declared = layer_stack_.layers();
    for (std::size_t i = 0; i < declared.size(); ++i) {
      if (declared[i].port_name.empty()) {
        reject(
            fmt::format("HolovizOp: layer {} ({}) has an empty port name; every layer needs a "
                        "non-empty, unique name.",
                        i,
                        layer_kind_name(declared[i].desc)));
      }
      for (std::size_t j = 0; j < i; ++j) {
        if (declared[j].port_name == declared[i].port_name) {
          reject(fmt::format(
              "HolovizOp: duplicate layer port name '{}' at layers {} and {}; layer names must "
              "be unique within a LayerStack.",
              declared[i].port_name,
              j,
              i));
        }
      }
    }
  }

  // Assign each declared layer a slot in its kind's port pool (image or tensor), independent of
  // the layer's position in the declared LayerStack. This is deliberate: pinning slot assignment
  // to declaration order would force an app to reorder its layer list to satisfy the physical
  // port typing (image ports are Input<schema::ImageT>, tensor ports are Input<Tensor>). Each
  // pool holds kMaxLayerPorts slots (static_assert above), so the aggregate check is the only
  // capacity limit an application can hit.
  const auto& layers = layer_stack_.layers();
  std::size_t next_image_slot = 0;
  std::size_t next_tensor_slot = 0;
  for (std::size_t i = 0; i < layers.size(); ++i) {
    pool_slot_for_layer_[i] = std::holds_alternative<ImageLayerDesc>(layers[i].desc)
                                  ? next_image_slot++
                                  : next_tensor_slot++;
  }

  // The CUDA sink binds a fixed-name output port; a layer input of the same name would make
  // the operator's port table ambiguous at compile time with a far less direct diagnostic.
  if (std::holds_alternative<CudaSinkDesc>(sink_)) {
    for (const LayerDecl& layer : layer_stack_.layers()) {
      if (layer.port_name == kOutputPortName) {
        reject(fmt::format(
            "HolovizOp: layer port name '{}' collides with the CudaSinkDesc output port; rename "
            "the layer.",
            layer.port_name));
      }
    }
  }

  // A LUT layer's color table port is named after the layer, so no layer may take that name.
  for (const LayerDecl& layer : layer_stack_.layers()) {
    if (color_lut_input_desc(layer) == nullptr) {
      continue;
    }
    const std::string reserved = color_lut_port_name(layer.port_name);
    for (const LayerDecl& other : layer_stack_.layers()) {
      if (other.port_name == reserved) {
        reject(fmt::format(
            "HolovizOp: layer port name '{}' collides with the color table port of LUT layer "
            "'{}'; rename the layer.",
            other.port_name,
            layer.port_name));
      }
    }
  }

  impl_ = std::make_unique<Impl>(*this);
}

HolovizOp::~HolovizOp() {
  // If stop()'s quiescence checks failed, the renderer, present backend, and device were kept
  // alive for the process lifetime. In that case the retained input tensors must be released
  // here while those objects are still valid: Impl declares retained_image_tensors_ before
  // render_/present_, so the default member destruction order would free the tensor backing
  // after the backends are gone. Parked CUDA-sink outputs are the opposite case — a resolve
  // that was never proven complete may still target them — so they are leaked deliberately.
  if (impl_ && impl_->terminal_failed_) {
    impl_->retained_image_tensors_ = {};
    if (!impl_->retained_outputs_.empty()) {
      // Process-wide, `new`ed and never deleted (see CudaPresentBackend::quarantine_owned_state);
      // independent sessions may destroy their operators concurrently, hence the mutex.
      // Allocation failure terminates: freeing resources still in GPU use is unsafe.
      // NOLINTNEXTLINE(bugprone-unhandled-exception-at-new)
      static auto* quarantine_mutex = new std::mutex();
      // Allocation failure terminates: freeing resources still in GPU use is unsafe.
      // NOLINTNEXTLINE(bugprone-unhandled-exception-at-new)
      static auto* leaked_outputs = new std::vector<std::unique_ptr<Impl::RetainedOutput>>();
      const std::lock_guard<std::mutex> lock(*quarantine_mutex);
      for (auto& retained : impl_->retained_outputs_) {
        leaked_outputs->push_back(std::move(retained));
      }
      impl_->retained_outputs_.clear();
    }
  }
}

// ---- graph-wiring accessors --------------------------------------------------
//
// Every public accessor resolves to a declared index through one of the resolve_layer()
// overloads, then translates that index to a physical pool slot via pool_slot_for_layer_. All
// failures funnel through fail_layer_lookup() so a bad handle, name, or index dies with the same
// shape of diagnostic.

void HolovizOp::fail_layer_lookup(std::string_view reason) const noexcept {
  HOLOSCAN_LOG_ERROR(
      "HolovizOp: {} (declared layers: {}).", reason, describe_layers(layer_stack_.layers()));
  std::terminate();
}

std::size_t HolovizOp::resolve_layer(std::size_t index, LayerKind kind) const noexcept {
  const auto& layers = layer_stack_.layers();
  const char* const kind_name = kind == LayerKind::kImage ? "image" : "tensor";
  if (index >= layers.size()) {
    fail_layer_lookup(
        fmt::format("{}-kind layer index {} is out of range for {} declared "
                    "layer(s)",
                    kind_name,
                    index,
                    layers.size()));
  }
  const bool is_image = std::holds_alternative<ImageLayerDesc>(layers[index].desc);
  if (is_image != (kind == LayerKind::kImage)) {
    fail_layer_lookup(fmt::format("layer {} '{}' is {}-kind, not {}-kind; use {}",
                                  index,
                                  layers[index].port_name,
                                  layer_kind_name(layers[index].desc),
                                  kind_name,
                                  is_image ? "image_layer_input()" : "tensor_layer_input()"));
  }
  return index;
}

std::size_t HolovizOp::resolve_layer(std::uint64_t declaration_id, std::size_t index,
                                     LayerKind kind) const noexcept {
  if (declaration_id == 0) {
    fail_layer_lookup(
        "default-constructed LayerHandle names no layer; take the handle from a "
        "LayerStack::add_*_layer() call");
  }
  const auto& layers = layer_stack_.layers();
  if (index >= layers.size() || layer_stack_.declaration_ids_[index] != declaration_id) {
    fail_layer_lookup(
        fmt::format("LayerHandle (layer {}) names a declaration that this operator's "
                    "LayerStack does not hold; take the handle from the stack passed to the "
                    "constructor",
                    index));
  }
  return resolve_layer(index, kind);
}

std::size_t HolovizOp::resolve_layer(std::string_view port_name, LayerKind kind) const noexcept {
  const auto& layers = layer_stack_.layers();
  const bool want_image = kind == LayerKind::kImage;
  for (std::size_t i = 0; i < layers.size(); ++i) {
    if (layers[i].port_name == port_name &&
        std::holds_alternative<ImageLayerDesc>(layers[i].desc) == want_image) {
      return i;
    }
  }
  for (std::size_t i = 0; i < layers.size(); ++i) {
    if (layers[i].port_name == port_name) {
      fail_layer_lookup(fmt::format("layer {} '{}' is {}-kind, not {}-kind; use {}",
                                    i,
                                    port_name,
                                    layer_kind_name(layers[i].desc),
                                    want_image ? "image" : "tensor",
                                    want_image ? "tensor_layer_input()" : "image_layer_input()"));
    }
  }
  fail_layer_lookup(
      fmt::format("no {}-kind layer named '{}'", want_image ? "image" : "tensor", port_name));
}

const holoscan::Input<holoscan::schema::ImageT>& HolovizOp::image_layer_input(
    ImageLayerHandle handle) const noexcept {
  return impl_->image_layer_input(pool_slot_for_layer_[resolve_layer(
      handle.declaration_id(), handle.index(), LayerKind::kImage)]);
}
holoscan::Input<holoscan::schema::ImageT>& HolovizOp::image_layer_input(
    ImageLayerHandle handle) noexcept {
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
  return const_cast<holoscan::Input<holoscan::schema::ImageT>&>(
      static_cast<const HolovizOp*>(this)->image_layer_input(handle));
}

const holoscan::Input<holoscan::Tensor>& HolovizOp::tensor_layer_input(
    TensorLayerHandle handle) const noexcept {
  return impl_->tensor_layer_input(pool_slot_for_layer_[resolve_layer(
      handle.declaration_id(), handle.index(), LayerKind::kTensor)]);
}
holoscan::Input<holoscan::Tensor>& HolovizOp::tensor_layer_input(
    TensorLayerHandle handle) noexcept {
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
  return const_cast<holoscan::Input<holoscan::Tensor>&>(
      static_cast<const HolovizOp*>(this)->tensor_layer_input(handle));
}

const holoscan::Input<holoscan::schema::ImageT>& HolovizOp::image_layer_input(
    std::size_t index) const noexcept {
  return impl_->image_layer_input(pool_slot_for_layer_[resolve_layer(index, LayerKind::kImage)]);
}
holoscan::Input<holoscan::schema::ImageT>& HolovizOp::image_layer_input(
    std::size_t index) noexcept {
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
  return const_cast<holoscan::Input<holoscan::schema::ImageT>&>(
      static_cast<const HolovizOp*>(this)->image_layer_input(index));
}

const holoscan::Input<holoscan::schema::ImageT>& HolovizOp::image_layer_input(
    std::string_view port_name) const noexcept {
  return impl_->image_layer_input(
      pool_slot_for_layer_[resolve_layer(port_name, LayerKind::kImage)]);
}
holoscan::Input<holoscan::schema::ImageT>& HolovizOp::image_layer_input(
    std::string_view port_name) noexcept {
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
  return const_cast<holoscan::Input<holoscan::schema::ImageT>&>(
      static_cast<const HolovizOp*>(this)->image_layer_input(port_name));
}

const holoscan::Input<holoscan::Tensor>& HolovizOp::tensor_layer_input(
    std::size_t index) const noexcept {
  return impl_->tensor_layer_input(pool_slot_for_layer_[resolve_layer(index, LayerKind::kTensor)]);
}
holoscan::Input<holoscan::Tensor>& HolovizOp::tensor_layer_input(std::size_t index) noexcept {
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
  return const_cast<holoscan::Input<holoscan::Tensor>&>(
      static_cast<const HolovizOp*>(this)->tensor_layer_input(index));
}

const holoscan::Input<holoscan::Tensor>& HolovizOp::tensor_layer_input(
    std::string_view port_name) const noexcept {
  return impl_->tensor_layer_input(
      pool_slot_for_layer_[resolve_layer(port_name, LayerKind::kTensor)]);
}
holoscan::Input<holoscan::Tensor>& HolovizOp::tensor_layer_input(
    std::string_view port_name) noexcept {
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
  return const_cast<holoscan::Input<holoscan::Tensor>&>(
      static_cast<const HolovizOp*>(this)->tensor_layer_input(port_name));
}

const holoscan::Input<holoscan::Tensor>& HolovizOp::color_lut_port(
    std::size_t index) const noexcept {
  const LayerDecl& layer = layer_stack_.layers()[index];
  if (!std::holds_alternative<LUTLayerDesc>(layer.desc)) {
    fail_layer_lookup(fmt::format("layer {} '{}' is {}-kind and has no color table port",
                                  index,
                                  layer.port_name,
                                  layer_kind_name(layer.desc)));
  }
  if (color_lut_input_desc(layer) == nullptr) {
    fail_layer_lookup(fmt::format(
        "LUT layer {} '{}' binds no color table port; set LUTLayerDesc::color_lut_input",
        index,
        layer.port_name));
  }
  return impl_->color_lut_input(index);
}

const holoscan::Input<holoscan::Tensor>& HolovizOp::color_lut_input(
    TensorLayerHandle handle) const noexcept {
  return color_lut_port(resolve_layer(handle.declaration_id(), handle.index(), LayerKind::kTensor));
}
holoscan::Input<holoscan::Tensor>& HolovizOp::color_lut_input(TensorLayerHandle handle) noexcept {
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
  return const_cast<holoscan::Input<holoscan::Tensor>&>(
      static_cast<const HolovizOp*>(this)->color_lut_input(handle));
}

const holoscan::Input<holoscan::Tensor>& HolovizOp::color_lut_input(
    std::size_t index) const noexcept {
  return color_lut_port(resolve_layer(index, LayerKind::kTensor));
}
holoscan::Input<holoscan::Tensor>& HolovizOp::color_lut_input(std::size_t index) noexcept {
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
  return const_cast<holoscan::Input<holoscan::Tensor>&>(
      static_cast<const HolovizOp*>(this)->color_lut_input(index));
}

const holoscan::Input<holoscan::Tensor>& HolovizOp::color_lut_input(
    std::string_view port_name) const noexcept {
  return color_lut_port(resolve_layer(port_name, LayerKind::kTensor));
}
holoscan::Input<holoscan::Tensor>& HolovizOp::color_lut_input(std::string_view port_name) noexcept {
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
  return const_cast<holoscan::Input<holoscan::Tensor>&>(
      static_cast<const HolovizOp*>(this)->color_lut_input(port_name));
}

// ---- setup() ----------------------------------------------------------------

void HolovizOp::setup(holoscan::OperatorSpec& spec) {
  const auto& layers = layer_stack_.layers();
  for (std::size_t i = 0; i < layers.size(); ++i) {
    const std::size_t slot = pool_slot_for_layer_[i];
    std::visit(
        [&](auto& desc) {
          using T = std::decay_t<decltype(desc)>;
          if constexpr (std::is_same_v<T, ImageLayerDesc>) {
            // The data field must take one of the forms the declared format reads, and the
            // encoding one the layer renders, so a producer of another dtype, rank, or encoding
            // fails compile instead of every frame. CUSTOM is read as the layer's format, as
            // build_render_list() does; color space and geometry are validated there per frame.
            // A format that cannot be a source leaves the port open, and start() rejects the
            // layer.
            auto& input = spec.input(impl_->image_layer_input(slot), layers[i].port_name)
                              .queue_depth(kLayerInputQueueDepth);
            if (const auto requirement = ImageLayerRequirement::for_format(desc.format)) {
              const auto encodings = Impl::admitted_image_encodings(desc.format);
              input.expects_field(holoscan::schema::ImageFields::encoding,
                                  std::span<const holoscan::schema::ImageEncoding>{encodings});
              input.tensor_field(holoscan::schema::ImageTensorFields::data, requirement->spec());
            }
          } else if constexpr (std::is_same_v<T, GeometryLayerDesc>) {
            // build_render_list() treats this Tensor as a flat float32 coordinate array
            // (rank 1, float32, host-resident). A mismatched producer is rejected by
            // Runtime contract enforcement before reaching data_as<float>().
            holoscan::TensorInputSpec ts{};
            ts.representation.memory_kind = holoscan::MemoryKind::kHost;
            ts.representation.dtype = holoscan::dtype::kFloat32;
            ts.representation.rank = 1U;
            spec.input(impl_->tensor_layer_input(slot), layers[i].port_name)
                .queue_depth(kLayerInputQueueDepth)
                .expects_tensor(ts);
          } else if constexpr (std::is_same_v<T, TextLayerDesc>) {
            // build_render_list() decodes this Tensor as fixed-width text records (rank 2,
            // uint8 {N, 16 + L}, host-resident; see TextLayerDesc). Row width and content are
            // validated per sample; dtype, rank, and residency by Runtime contract enforcement.
            holoscan::TensorInputSpec ts{};
            ts.representation.memory_kind = holoscan::MemoryKind::kHost;
            ts.representation.dtype = holoscan::dtype::kUInt8;
            ts.representation.rank = 2U;
            spec.input(impl_->tensor_layer_input(slot), layers[i].port_name)
                .queue_depth(kLayerInputQueueDepth)
                .expects_tensor(ts);
          } else {
            // LUTLayerDesc: unconstrained, like the image case. build_render_list() accepts CUDA
            // device or managed memory, seven element types, and {H, W} or {H, W, 1}, which one
            // TensorInputSpec cannot express, and drops a sample that matches none of them.
            spec.input(impl_->tensor_layer_input(slot), layers[i].port_name)
                .queue_depth(kLayerInputQueueDepth);
            if (desc.color_lut_input) {
              // The table port: contiguous host float32 {K, 4}. receive_color_lut() checks K,
              // the layout, and the component range, and queues each table for the mask
              // captured with it. The layout is checked per sample rather than declared, because a
              // declared stride policy rejects producers that do not declare one.
              holoscan::TensorInputSpec table{};
              table.representation.memory_kind = holoscan::MemoryKind::kHost;
              table.representation.dtype = DLDataType{kDLFloat, 32U, 1U};
              table.representation.rank = 2U;
              spec.input(impl_->color_lut_input(i), color_lut_port_name(layers[i].port_name))
                  .queue_depth(kColorLutInputQueueDepth)
                  .expects_tensor(table);
            }
          }
        },
        layers[i].desc);
  }

  // CudaSinkDesc: every presented frame leaves on "output" as one schema::ImageT whose data
  // Tensor comes from a Runtime pool (the deployment binds its device): the format's native
  // element type in {H, W} or {H, W, 4}, encoding/color_space per Impl::cuda_sink_wire(). The
  // display sinks declare no output. A malformed sink leaves the port unbound here so the
  // operator still constructs; start() then rejects the sink with kInvalidArgument.
  if (const auto* cuda = std::get_if<CudaSinkDesc>(&sink_)) {
    // Same gate as start(): the element table admits exactly the formats with a wire encoding,
    // and to_holoviz_format() the ones with a render-target lowering (RGB8 has neither).
    const auto element = Impl::cuda_sink_element(cuda->format);
    if (!element || !common::to_holoviz_format(cuda->format) || cuda->width == 0U ||
        cuda->height == 0U) {
      HOLOSCAN_LOG_ERROR(
          "HolovizOp: CudaSinkDesc needs a nonzero width/height and a packed single-plane "
          "format with a render-target lowering and a wire encoding; the output port is left "
          "unbound and start() will reject the sink.");
      return;
    }
    const std::array<std::int64_t, 3> max_shape{static_cast<std::int64_t>(cuda->height),
                                                static_cast<std::int64_t>(cuda->width),
                                                element->channels};
    const auto wire = Impl::cuda_sink_wire(cuda->format);
    if (!wire) {
      HOLOSCAN_LOG_ERROR(
          "HolovizOp: CudaSinkDesc format has no wire encoding; the output port is left "
          "unbound and start() will reject the sink.");
      return;
    }
    spec.output(output_, kOutputPortName)
        .produces_field(holoscan::schema::ImageFields::encoding, {wire->encoding})
        .produces_field(holoscan::schema::ImageFields::color_space, {wire->color_space})
        .produces_tensor(holoscan::TensorOutputSpec{
            .representation =
                holoscan::TensorRepresentation{.memory_kind = holoscan::MemoryKind::kCudaDevice,
                                               .dtype = element->dtype,
                                               .rank = element->rank},
            .bounds =
                holoscan::tensor_bounds(holoscan::TensorShapeView{max_shape.data(), element->rank}),
            .storage = holoscan::TensorOutputStorage::kRuntimePool,
        })
        .payload_options(holoscan::PayloadOptions{
            .schema = holoscan::schema_identity<holoscan::schema::ImageT>(),
        });
  }
}

// ---- contract() -------------------------------------------------------------

holoscan::Contract HolovizOp::contract() const {
  holoscan::Contract result;

  // LayerTrigger: one activation per admitted sample on the trigger layer. OnEach pins that
  // sample by readiness, and the contract normalizer rejects both a selector and an on_missing
  // policy on the driver, so the loop below skips that port. ClockTrigger: a fixed cadence with
  // every layer sampled by freshness.
  const std::optional<std::size_t> trigger_layer = trigger_layer_;
  if (trigger_layer) {
    // The driver port's type follows the trigger layer's kind, so resolve it through the same
    // declared-index -> pool-slot map the loop below uses rather than assuming a uniform port
    // bank. The constructor resolved the trigger to a declared layer.
    const std::size_t slot = pool_slot_for_layer_[*trigger_layer];
    if (std::holds_alternative<ImageLayerDesc>(layer_stack_.layers()[*trigger_layer].desc)) {
      result.trigger(holoscan::OnEach{impl_->image_layer_input(slot)});
    } else {
      result.trigger(holoscan::OnEach{impl_->tensor_layer_input(slot)});
    }
  } else {
    result.trigger(holoscan::OnClock{.period = std::get<ClockTrigger>(trigger_).period});
  }

  const auto& layers = layer_stack_.layers();
  for (std::size_t i = 0; i < layers.size(); ++i) {
    if (trigger_layer == i) {
      continue;
    }
    const std::size_t slot = pool_slot_for_layer_[i];
    if (std::holds_alternative<ImageLayerDesc>(layers[i].desc)) {
      result.input(impl_->image_layer_input(slot),
                   holoscan::LatestWithin{.max_age = max_input_age_});
      // Image layers hold the last frame across activations where a producer slower than the
      // trigger has nothing new (see build_render_list()'s doc comment), but that hold must be
      // bounded — an indefinite freeze would let a stopped or failed camera keep rendering as if
      // it were still live. ReuseLast expresses that bound in the temporal contract itself
      // instead of a private, unbounded cache: is_missing() only becomes true once
      // max_input_age_ has actually elapsed since the last real sample, exactly like the
      // LatestWithin bound.
      //
      // Under a ClockTrigger this bound also decides when a stalled operator stops activating:
      // an exhausted ReuseLast yields kAbsent, and with no SafeDefault sibling (e.g. a lone
      // image layer) the runtime aggregates that to kNoFire and skips compute(), including the
      // window-event poll inside it. The header therefore does not promise event servicing
      // through a producer stall in clock mode.
      result.on_missing(impl_->image_layer_input(slot),
                        holoscan::ReuseLast{.max_age = max_input_age_});
    } else {
      // LatestWithin hands each sample to one activation only, so the operator holds the last
      // sample of a geometry, text, or LUT layer and redraws it within max_input_age (see
      // Impl::tensor_layer_sample()). SafeDefault, not ReuseLast: an exhausted ReuseLast with no
      // SafeDefault sibling suppresses the activation, so a stopped overlay producer would stop
      // the whole display.
      result.input(impl_->tensor_layer_input(slot),
                   holoscan::LatestWithin{.max_age = max_input_age_});
      result.on_missing(impl_->tensor_layer_input(slot), holoscan::SafeDefault{});
    }
  }
  // A color table port never drives a frame: each activation drains the tables that arrived
  // since the previous one (possibly none) and applies the newest.
  for (std::size_t i = 0; i < layers.size(); ++i) {
    if (color_lut_input_desc(layers[i]) != nullptr) {
      result.input(impl_->color_lut_input(i), holoscan::DrainAll{});
    }
  }
  return result;
}

// ---- lifecycle forwarders ---------------------------------------------------

void HolovizOp::start() {
  impl_->start();
}

holoscan::expected<void, holoscan::Error> HolovizOp::compute(holoscan::ExecutionContext& context) {
  return impl_->compute(context);
}

void HolovizOp::stop() {
  impl_->stop();
}

}  // namespace holoscan::visualization
