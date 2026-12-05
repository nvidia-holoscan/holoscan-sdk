// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <chrono>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <holoscan/visualization/holoscan_operator_holoviz_export.h>
#include <holoscan/core/domain/tensor.hpp>
#include <holoscan/core/errors.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/expected.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/port.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/sensor_io/image_metadata.hpp>
#include <holoscan/sensor_io/sensor_schema_package.hpp>
#include <holoscan/visualization/image_format.hpp>
#include <holoscan/visualization/sink_desc.hpp>

namespace holoscan::visualization {

// ---- Layer declarations ------------------------------------------------------
// ImageFormat lives in <holoscan/visualization/image_format.hpp>; the sink descriptors and the
// PresentMode in <holoscan/visualization/sink_desc.hpp>.

/// YUV → RGB color model; only meaningful for YUV \ref ImageFormat values.
enum class YUVModelConversion : uint8_t { kBT601, kBT709, kBT2020 };

/// YUV sample range; only meaningful for YUV \ref ImageFormat values.
enum class YUVRange : uint8_t { kLimited, kFull };

/// Describe the source image's transfer function, independently of the sink's encoding.
enum class ColorSpace {
  kPassThrough,    ///< Use components as-is (treated as linear by an sRGB framebuffer).
  kSRGBNonlinear,  ///< Decode sRGB RGB before filtering; currently 8-bit RGBA/BGRA only.
  kBT709Linear,    ///< Linear BT.709/sRGB primaries; no source transfer conversion.
};

/// 2D overlay primitive shapes for geometry layers.
enum class GeometryTopology : uint8_t {
  kLineList,
  kLineStrip,
  kCrossList,      ///< center + size
  kRectangleList,  ///< two corners
  kOvalList,       ///< center + two axis sizes
};

/// Optional per-layer 2D transform (offset then scale) applied when compositing.
struct ViewTransform {
  float offset_x = 0.f;
  float offset_y = 0.f;
  float scale_x = 1.f;
  float scale_y = 1.f;
};

/// Image (video) layer. \p max_width / \p max_height are declared maxima: GPU resources are
/// sized to them once, and every frame may be any size within them.
///
/// The bound input port receives a \c holoscan::schema::ImageT whose \c encoding and
/// \c color_space are validated against \p format / \p color_space before the underlying
/// \c holoscan::Tensor (`ImageT::data`) is used; a mismatching frame is logged and dropped. The
/// tensor itself is in HWC layout and its dtype/channel count must still agree with \p format:
///
/// | format               | accepted tensors                                        |
/// |----------------------|---------------------------------------------------------|
/// | kR8G8B8Unorm         | uint8 `{H, W, 3}`; expanded to RGBA8 with alpha 255     |
/// | kNV12                | uint8 bytes; two `plane_layouts` (Y, UV); even H and W  |
/// | kYUYV422             | uint8 `{H, W, 2}`; even W; byte order Y0, U, Y1, V    |
/// | kR8Unorm             | uint8 `{H, W}` or `{H, W, 1}`                           |
/// | kR8G8B8A8Unorm/BGRA  | uint8 `{H, W, 4}`                                       |
/// | kR16Unorm            | uint16 `{H, W}` or `{H, W, 1}`, or packed uint8 `{H, W, 2}` |
/// | kR16G16B16A16Unorm   | uint16 `{H, W, 4}`, or packed uint8 `{H, W, 8}`         |
///
/// The element type and rank in this table are the port's requirement, so `compile()` rejects a
/// producer that emits another element type or rank. The 5.1/5.2 default Warn policy admits
/// missing element type or rank with PORT_CONTRACT_RELAXED and checks each delivery. Explicit
/// MissingEvidencePolicy::kReject rejects missing evidence; Reject becomes the default in 5.3.
/// Extents, channel counts, and strides are still checked per frame.
///
/// Row pitch is taken from `strides()[0]` (bytes) and may exceed the packed row size.
/// Pixels and channels within each row must be contiguous. NV12 is multi-planar: its geometry
/// comes from `ImageT::width`/`height` and each plane's offset and row stride from
/// `ImageT::plane_layouts` (required by the schema for NV12), so the backing Tensor may be a
/// flat byte buffer and the planes need not be adjacent. Maximum dimensions refer to visible
/// pixels. Host and CUDA tensors are accepted; host rows are packed before upload.
///
/// A frame's wire `color_space` is checked against \p color_space / \p yuv_model: `UNSPECIFIED`
/// (the producer makes no claim) is accepted into any layer, `SRGB` requires
/// \c ColorSpace::kSRGBNonlinear, and `REC601`/`REC709`/`REC2020` on a YUV format require the
/// matching \p yuv_model. Any other labelled combination is rejected rather than rendered with
/// the wrong transfer function or matrix.
struct ImageLayerDesc {
  ImageFormat format = ImageFormat::kR8G8B8A8Unorm;
  uint32_t max_width = 0;
  uint32_t max_height = 0;
  /// Source transfer function; alpha is always linear. With \c kBT709Linear, enable the
  /// sink's \c framebuffer_srgb to encode RGB AFTER linear-light composition for an SDR
  /// display. With a UNORM framebuffer the output remains linear. \c kSRGBNonlinear uses
  /// native sRGB texture sampling; unsupported source formats fail during setup.
  ColorSpace color_space = ColorSpace::kPassThrough;
  /// Required (both) for YUV formats, must be \c nullopt otherwise.
  /// Chroma reconstruction is centered; BT.2020 uses non-constant luminance conversion.
  /// Conversion produces opaque RGB; use ColorSpace::kPassThrough (transfer-function
  /// conversion remains unsupported).
  std::optional<YUVModelConversion> yuv_model;
  std::optional<YUVRange> yuv_range;
  std::optional<ViewTransform> view;
  /// Layer opacity in [0, 1], multiplied into the layer's straight (non-premultiplied) output
  /// alpha before it composites over the layers below. 0 hides the layer; its input port is still
  /// consumed.
  float opacity = 1.0f;
};

/// Geometry overlay layer. \p max_primitives is a hard per-frame budget; a frame exceeding it is
/// rejected rather than grown into.
struct GeometryLayerDesc {
  std::vector<GeometryTopology> topologies;
  uint32_t max_primitives = 0;
  float default_line_width = 1.0f;
  /// Color of every primitive in the layer: straight (non-premultiplied) RGBA, each component in
  /// [0, 1]. The drawn alpha is `color[3] * opacity`.
  std::array<float, 4> color = {1.0f, 1.0f, 1.0f, 1.0f};
  /// Layer opacity; see \ref ImageLayerDesc::opacity.
  float opacity = 1.0f;
};

/// Fixed 16-byte header that starts every row of a text layer's input tensor (see
/// \ref TextLayerDesc). Standard-layout and trivially copyable so a producer can \c memcpy it
/// into bytes 0..15 of the row; the row's UTF-8 text follows at byte 16.
struct TextRunHeader {
  /// Position of the run's top-left corner, origin at the framebuffer's top-left. The unit is
  /// the layer's \ref TextLayerDesc::normalized_coordinates: framebuffer pixels by default, or
  /// fractions of the framebuffer (0 is the left/top edge, 1 the right/bottom edge) when set. Any
  /// finite value is accepted, so a run may sit partly or wholly outside the framebuffer; glyphs
  /// beyond it are clipped at draw time.
  float x = 0.0f;
  float y = 0.0f;
  float size_px = 16.0f;         ///< Glyph height in framebuffer pixels; finite and > 0.
  uint32_t color = 0xFFFFFFFFu;  ///< Packed 0xAABBGGRR (red in the lowest byte).
};
static_assert(sizeof(TextRunHeader) == 16U && std::is_standard_layout_v<TextRunHeader> &&
                  std::is_trivially_copyable_v<TextRunHeader>,
              "TextRunHeader is the on-the-wire row header of a text layer");
static_assert(offsetof(TextRunHeader, y) == 4U && offsetof(TextRunHeader, size_px) == 8U &&
              offsetof(TextRunHeader, color) == 12U);
/// Byte length of \ref TextRunHeader, i.e. where a text row's UTF-8 bytes begin.
inline constexpr std::size_t kTextRunHeaderBytes = sizeof(TextRunHeader);

/// Text overlay layer. \p max_glyphs is a hard per-frame budget: the summed UTF-8 byte length
/// of every run in one sample must not exceed it (the built-in monospace font covers ASCII
/// 32..127 and draws any other byte as `?`, so for ASCII text bytes and glyphs coincide).
///
/// The bound input port receives a host-resident \c uint8 \c holoscan::Tensor of fixed-width
/// text records, shape `{N, 16 + L}` with packed rows: one row per positioned run, \c N runs
/// of at most \c L text bytes each.
///
/// | row bytes | content                                                              |
/// |-----------|----------------------------------------------------------------------|
/// | 0..15     | \ref TextRunHeader: `float32 x, y, size_px; uint32 color`            |
/// | 16..      | `L` bytes of UTF-8, NUL-padded; the run ends at the first NUL or at L |
///
/// Rows whose text is empty are skipped, so a producer may size \c N to its maximum and blank
/// the rows it does not use; a sample with `N == 0` draws nothing.
///
/// The port declares a frozen tensor contract (host-resident, \c uint8, rank 2) that the Runtime
/// enforces before \c compute() runs: a sample violating it is a terminal \c kProtocolError that
/// closes the session rather than a dropped frame, and a producer whose declared output layout
/// disagrees is rejected at graph compile time.
///
/// Properties the Runtime does not constrain are validated per sample: a row shorter than the
/// header, unpacked rows, a non-finite position, a non-positive or non-finite \c size_px, or more
/// text bytes than \p max_glyphs is logged and dropped for that activation only (the layer is
/// left out of the frame; the operator keeps running). A position outside the framebuffer (or
/// outside [0,1] with \p normalized_coordinates) is not an error: the run is drawn where it lands
/// and clipped to the framebuffer.
struct TextLayerDesc {
  uint32_t max_glyphs = 0;
  /// Unit of \ref TextRunHeader::x and \ref TextRunHeader::y. \c false (default): framebuffer
  /// pixels, so a run keeps its pixel offset when the window is resized. \c true: fractions of
  /// the framebuffer in [0,1], so the layout scales with the framebuffer. The record bytes are
  /// identical in both modes; the flag only selects how the operator interprets them on the CPU.
  bool normalized_coordinates = false;
  /// Layer opacity; see \ref ImageLayerDesc::opacity. It multiplies each run's
  /// \ref TextRunHeader::color alpha.
  float opacity = 1.0f;
};

/// Maximum number of entries in the lookup table of a \ref LUTLayerDesc.
inline constexpr uint32_t kMaxLUTSize = 65536U;

/// Color-lookup-table layer, for example to colorize a segmentation mask. Each texel of the
/// input is an index into the layer's color table, and the layer draws the color at that index.
///
/// The bound input port receives a \c holoscan::Tensor in CUDA device or managed memory, shape
/// `{H, W}` or `{H, W, 1}`, with \p H and \p W at most \p max_height and \p max_width. The
/// element type is one of \c uint8, \c uint16, \c uint32, \c int8, \c int16, \c int32, or
/// \c float32. An integer value is the index. A \c float32 value is rounded down to an index. An
/// index below 0 selects entry 0, and an index past the end of the current table selects its last
/// entry. A sample with another element type, shape, or residency, or larger than the declared
/// maximum, is logged and dropped for that activation only.
///
/// The color table comes from the declaration, from the graph, or from both:
/// - \p color_lut declares a table that is known when the operator is constructed.
/// - \p color_lut_input binds a second input port, named `<port_name>_color_lut`
///   (\ref HolovizOp::color_lut_input). Each sample on it replaces the table. The sample is a
///   contiguous host \c float32 Tensor of shape `{K, 4}` with `1 <= K <= capacity`: one straight
///   RGBA color per row, each component in [0, 1]. The port never triggers a frame. Each mask is
///   drawn with the newest table whose capture time is not later than the mask's, so a producer
///   that emits a table and a mask with one capture time colors that mask with that table,
///   whichever arrives first. A table captured after the current mask waits for its own mask. A
///   table or mask without a capture time, or with a different clock, cannot be ordered, so such a
///   table applies to the next mask in arrival order. A table captured before the one in use is
///   ignored. At most four tables wait per layer; when a fifth arrives, the oldest arrival is
///   dropped and a warning is logged. The port's contract fixes host memory, \c float32
///   elements, and rank 2: a producer whose declared contract disagrees fails graph compilation,
///   and a sample that violates it fails the session with \c kProtocolError before compute().
///   Within that contract, a sample with a shape other than `{K, 4}`, a strided or padded layout,
///   more rows than the capacity, or a component outside [0, 1] is logged and ignored, and the
///   previous table stays in use.
///
/// The capacity of the table is \p lut_size, or the size of \p color_lut when \p lut_size is 0.
/// The layer draws nothing until it has a table, so a layer that declares only \p lut_size and
/// no \p color_lut_input consumes its samples and stays invisible.
struct LUTLayerDesc {
  /// Capacity of the color table in entries, 1 to \ref kMaxLUTSize; 0 uses the size of
  /// \p color_lut. Set it to the largest table a \p color_lut_input sample will carry.
  uint32_t lut_size = 0;
  uint32_t max_width = 0;
  uint32_t max_height = 0;
  /// The initial color table: one straight (not premultiplied) RGBA color per index, each
  /// component in [0, 1]. At most the capacity; may be empty when \p lut_size is set.
  std::vector<std::array<float, 4>> color_lut;
  /// Bind the `<port_name>_color_lut` input port, which replaces the color table from the graph.
  /// No layer may use that name.
  bool color_lut_input = false;
  /// Placement of the layer in the framebuffer; the full framebuffer when unset.
  std::optional<ViewTransform> view;
  /// Layer opacity; see \ref ImageLayerDesc::opacity.
  float opacity = 1.0f;
};

/// Exactly one layer kind. Closed set: adding an alternative is an API/ABI break.
using LayerDesc = std::variant<ImageLayerDesc, GeometryLayerDesc, TextLayerDesc, LUTLayerDesc>;

/// One declared layer: the input port it binds to and its descriptor.
struct LayerDecl {
  std::string port_name;
  LayerDesc desc;
};

class HolovizOp;

/// Opaque, copyable reference to one layer declared on a \ref LayerStack.
///
/// \p PayloadT is the payload type of the input port the layer binds to (\c schema::ImageT for
/// image layers, \c Tensor for geometry/text/LUT layers), so the handle
/// overloads of \ref HolovizOp::image_layer_input and \ref HolovizOp::tensor_layer_input are fully
/// typed for graph wiring. A handle is two integers: the process-unique identity of the layer
/// declaration and its declared index. It stays valid after the stack is moved or copied into a
/// HolovizOp, because copies keep the identity of each declaration. A handle does not resolve on a
/// stack that holds a different declaration at that index, for example a copy that diverged before
/// the layer was declared. A default-constructed handle names no layer and is rejected by every
/// HolovizOp accessor.
template <typename PayloadT>
class LayerHandle {
 public:
  LayerHandle() = default;

  /// Return the declared (composite) index of the layer in its \ref LayerStack.
  [[nodiscard]] std::size_t index() const noexcept { return index_; }

  friend bool operator==(const LayerHandle&, const LayerHandle&) = default;

 private:
  friend class LayerStack;
  friend class HolovizOp;
  friend struct LayerTrigger;

  /// Return the process-unique identity of the layer declaration (0 for a default handle).
  [[nodiscard]] std::uint64_t declaration_id() const noexcept { return declaration_id_; }

  LayerHandle(std::uint64_t declaration_id, std::size_t index) noexcept
      : declaration_id_(declaration_id), index_(index) {}

  std::uint64_t declaration_id_{0};
  std::size_t index_{0};
};

/// Handle to an image layer; wires to an \c Input<schema::ImageT> port.
using ImageLayerHandle = LayerHandle<holoscan::schema::ImageT>;

/// Handle to a geometry/text/LUT layer; wires to an \c Input<Tensor> port.
using TensorLayerHandle = LayerHandle<holoscan::Tensor>;

/// The fixed, ordered set of layers one operator renders. Index 0 is the backmost layer; each
/// higher index composites over the ones below.
///
/// Each \c add_*_layer call returns a typed \ref LayerHandle that \ref HolovizOp::image_layer_input
/// or \ref HolovizOp::tensor_layer_input accepts; the handle may be ignored when index- or
/// name-based wiring is preferred. Every declaration carries a process-unique identity that copies
/// of the stack keep, so handles taken from an application's stack still resolve on the copy a
/// \c Graph::op call captures. Layer names must be non-empty and unique within a stack;
/// \ref HolovizOp enforces this at construction.
class LayerStack {
 public:
  /// Declare an image layer bound to input port \p port_name and return its handle.
  ImageLayerHandle add_image_layer(std::string port_name, ImageLayerDesc desc) {
    return push<holoscan::schema::ImageT>(std::move(port_name), std::move(desc));
  }
  /// Declare a geometry layer bound to input port \p port_name and return its handle.
  TensorLayerHandle add_geometry_layer(std::string port_name, GeometryLayerDesc desc) {
    return push<holoscan::Tensor>(std::move(port_name), std::move(desc));
  }
  /// Declare a text layer bound to input port \p port_name and return its handle.
  TensorLayerHandle add_text_layer(std::string port_name, TextLayerDesc desc) {
    return push<holoscan::Tensor>(std::move(port_name), std::move(desc));
  }
  /// Declare a color-lookup-table layer bound to input port \p port_name and return its handle.
  TensorLayerHandle add_lut_layer(std::string port_name, LUTLayerDesc desc) {
    return push<holoscan::Tensor>(std::move(port_name), std::move(desc));
  }
  /// Declared layers in declaration (= composite) order.
  [[nodiscard]] const std::vector<LayerDecl>& layers() const { return layers_; }

  /// Return the handle of the first image layer named \p port_name, or \c nullopt when no such
  /// layer has that name. Never terminates; use it to probe before \ref
  /// HolovizOp::image_layer_input.
  [[nodiscard]] std::optional<ImageLayerHandle> find_image_layer(
      std::string_view port_name) const noexcept {
    return find<holoscan::schema::ImageT>(port_name, true);
  }

  /// Return the handle of the first geometry/text/LUT layer named \p port_name, or \c nullopt
  /// when no such layer has that name. Never terminates; use it to probe before \ref
  /// HolovizOp::tensor_layer_input.
  [[nodiscard]] std::optional<TensorLayerHandle> find_tensor_layer(
      std::string_view port_name) const noexcept {
    return find<holoscan::Tensor>(port_name, false);
  }

 private:
  friend class HolovizOp;

  /// Return a new process-unique declaration identity; never 0. Defined in the operator library
  /// so that every caller shares one counter, even across shared libraries built with hidden
  /// visibility.
  HOLOSCAN_OPERATOR_HOLOVIZ_EXPORT static std::uint64_t next_declaration_id() noexcept;

  template <typename PayloadT>
  LayerHandle<PayloadT> push(std::string port_name, LayerDesc desc) {
    const std::uint64_t declaration_id = next_declaration_id();
    layers_.push_back(LayerDecl{std::move(port_name), std::move(desc)});
    declaration_ids_.push_back(declaration_id);
    return LayerHandle<PayloadT>{declaration_id, layers_.size() - 1};
  }

  template <typename PayloadT>
  std::optional<LayerHandle<PayloadT>> find(std::string_view port_name,
                                            bool image_kind) const noexcept {
    for (std::size_t i = 0; i < layers_.size(); ++i) {
      if (layers_[i].port_name == port_name &&
          std::holds_alternative<ImageLayerDesc>(layers_[i].desc) == image_kind) {
        return LayerHandle<PayloadT>{declaration_ids_[i], i};
      }
    }
    return std::nullopt;
  }

  std::vector<LayerDecl> layers_;
  /// Process-unique identity of each declaration, parallel to \c layers_. Copies of the stack
  /// keep it, so a \ref LayerHandle resolves on every copy that still holds the declaration.
  std::vector<std::uint64_t> declaration_ids_;
};

// ---- Operator ----------------------------------------------------------------

/// Maximum number of declared layers on one HolovizOp, across every layer kind.
inline constexpr std::size_t kMaxLayerPorts = 8;

/// Physical image-kind port slots (Input<schema::ImageT>, so the wire semantics travel with the
/// frame). Sized to \ref kMaxLayerPorts so any partition of a legal stack fits: eight image layers
/// and zero geometry layers is as valid as the reverse. See holoviz_op.cpp's constructor for how a
/// declared ImageLayerDesc layer is assigned one of these slots.
inline constexpr std::size_t kMaxImageLayerPorts = kMaxLayerPorts;

/// Physical tensor-kind (geometry/text/LUT) port slots (Input<Tensor>); see
/// \ref kMaxImageLayerPorts.
inline constexpr std::size_t kMaxTensorLayerPorts = kMaxLayerPorts;

/// Render one frame per sample admitted on one layer, named by index, by name, or by handle.
///
/// Lowers to an \c OnEach trigger on that layer's input port, so a frame is presented as soon as
/// the driving sample is admitted rather than on the next clock tick. The other layers composite
/// their freshest sample within the operator's \c max_input_age.
///
/// `LayerTrigger{}` names layer 0, `LayerTrigger{1}` the layer at declared index 1,
/// `LayerTrigger{"video"}` the layer whose input port is "video", and `LayerTrigger{video}` the
/// layer of the \ref LayerHandle `video`. A handle is checked against the declaration identity of
/// the operator's stack, as the port accessors check it, so a handle from another stack is
/// rejected instead of selecting whatever layer has the same index. \ref HolovizOp resolves the
/// layer at construction and reports only the resolved index in \ref layer.
struct LayerTrigger {
  /// Name layer 0.
  LayerTrigger() = default;
  /// Name the layer at declared \p index.
  explicit LayerTrigger(std::size_t index) noexcept : layer(index) {}
  /// Name the layer whose input port is \p layer_name. Layer names are non-empty, so an empty
  /// \p layer_name matches no layer and \ref HolovizOp rejects it.
  explicit LayerTrigger(std::string layer_name) noexcept
      : layer_name_(std::move(layer_name)), by_name_(true) {}
  /// Name the layer \p handle refers to.
  template <typename PayloadT>
  explicit LayerTrigger(LayerHandle<PayloadT> handle) noexcept
      : layer(handle.index()), declaration_id_(handle.declaration_id()), by_handle_(true) {}

  /// Declared index of the driving layer. Set by the index constructor; \ref HolovizOp::trigger()
  /// reports the resolved index here, whichever way the layer was named.
  std::size_t layer{0};

 private:
  friend class HolovizOp;

  std::string layer_name_;           ///< input port name given to the name constructor
  std::uint64_t declaration_id_{0};  ///< identity of the naming handle; 0 for a default handle
  bool by_name_{false};              ///< named by input port name
  bool by_handle_{false};            ///< named by a LayerHandle
};

/// Schedule a render candidate at a fixed period, subject to input admission.
///
/// Lowers to an \c OnClock trigger; every layer is selected with \c LatestWithin. Required for a
/// layer-less operator, which activates on every tick because it has no inputs to admit.
///
/// With layers, a tick is a candidate rather than a guaranteed activation: missing-input
/// admission still applies. Once an image layer's \c ReuseLast hold (\c max_input_age) is
/// exhausted and no other layer supplies a \c SafeDefault, the tick does not run compute(), and
/// neither does the window-event polling inside it. A ClockTrigger is therefore not an
/// independent event pump; a single-image window whose producer stalls stops servicing events
/// once \c max_input_age elapses, just as it would under a \ref LayerTrigger.
struct ClockTrigger {
  /// Render period; must be positive. Defaults to 60 Hz.
  std::chrono::nanoseconds period{std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::duration<double>{1.0 / 60.0})};
};

/// What starts one render activation. Closed set: adding an alternative is an API/ABI break.
using FrameTrigger = std::variant<LayerTrigger, ClockTrigger>;

/// Optional settings of a \ref HolovizOp. Every field has a default, so name only the ones to
/// change: `HolovizOpOptions{.trigger = ClockTrigger{}}`.
struct HolovizOpOptions {
  /// \ref LayerTrigger (default: layer 0) renders one frame per arriving sample on that layer;
  /// \ref ClockTrigger schedules a render candidate at a fixed period. A LayerTrigger must name
  /// a declared layer by index, name, or handle; an empty stack requires a ClockTrigger.
  FrameTrigger trigger = LayerTrigger{};
  /// Freshness window for every non-trigger layer, and the bound on how long a layer keeps
  /// drawing its last sample when no new one arrives. Must be positive. Widen it for producers
  /// slower than the trigger rate, or their layer is missing on most activations. Under a
  /// ClockTrigger it also bounds how long a lone image layer keeps the operator computing (and
  /// polling window events) after its producer stops.
  std::chrono::nanoseconds max_input_age = std::chrono::milliseconds{100};
};

/// Renders a \ref LayerStack into a \ref SinkDesc.
///
/// One typed input per declared layer (up to \ref kMaxLayerPorts): image-kind layers bind to an
/// \c Input<schema::ImageT> slot, geometry/text/LUT layers bind to an \c Input<Tensor> slot. A
/// declared layer's position in the \ref LayerStack is independent of which physical port slot
/// it binds to (see the constructor). For a \ref CudaSinkDesc sink only, one
/// \c Output<schema::ImageT> (\ref output()) carries every rendered frame as CUDA device memory
/// so a second operator -- for example another HolovizOp driving a display -- can consume it
/// without a copy. By default rendering
/// is driven by the arrival of layer 0 (\ref LayerTrigger): each admitted sample on that port
/// produces one frame, and every other layer contributes its freshest sample no older than
/// \c max_input_age. Image layers hold their last sample for that same bound when nothing new
/// arrived (\c ReuseLast); other layer kinds are skipped for the frame. A \ref ClockTrigger
/// schedules a render candidate at a fixed period instead, subject to the same missing-input
/// admission (see \ref ClockTrigger).
///
/// Under a \ref LayerTrigger an activation exists only when a trigger sample arrives, so:
/// - a transient swapchain acquire failure (backpressure, out-of-date surface) drops that
///   sample's frame; the next trigger sample retries;
/// - window events and close requests are polled only on activation; a stalled producer freezes
///   event handling until it resumes;
/// - trigger samples that arrive while the sink stalls (for example during the swapchain acquire
///   wait) queue on the trigger port, and \c OnEach then plays through that backlog one frame per
///   sample, so presentation latency grows; connect the trigger edge as a depth-1 drop-oldest
///   mailbox so a stall costs at most one stale frame (as \c gray_scale_example does);
/// - a side layer produced faster than the trigger layer leaves unselected samples queued
///   (\c LatestWithin and \c ReuseLast do not retire them), so connect such edges as a depth-1
///   drop-oldest mailbox.
/// A \ref ClockTrigger offers periodic retry opportunities for the first point while input
/// admission still permits compute(). It does not guarantee event handling after every image
/// layer's hold has expired: for a single-image window, a stalled producer freezes event handling
/// under either trigger once \c max_input_age elapses.
///
/// ```cpp
/// LayerStack stack;
/// ImageLayerHandle video =
///     stack.add_image_layer("video", ImageLayerDesc{...});      // layer 0: drives rendering
/// stack.add_geometry_layer("overlay", GeometryLayerDesc{...});  // layer 1: freshest within 100 ms
/// auto op = graph.op<HolovizOp>("holoviz", std::move(stack), WindowSinkDesc{.title = "Demo"});
/// const holoscan::ConnectionOptions mailbox{.queue_policy = holoscan::QueuePolicy::kDropOldest,
///                                           .queue_depth = 1U};
/// // camera->frame is an Output<schema::ImageT>; detector->boxes is an Output<Tensor>.
/// graph.add_flow(camera->frame, op->image_layer_input(video), mailbox);         // by handle
/// graph.add_flow(detector->boxes, op->tensor_layer_input("overlay"), mailbox);  // by name
/// // Alternative to the preceding connection:
/// // graph.add_flow(detector->boxes, op->tensor_layer_input(1), mailbox);       // by index
/// ```
///
/// Layer ports are reachable three ways: by the typed \ref LayerHandle an \c add_*_layer call
/// returns (`image_layer_input(video)`), by layer name (`image_layer_input("video")`,
/// `tensor_layer_input("overlay")`), or by declared index. Every accessor
/// returns a reference for \c Graph::add_flow and terminates with a logged diagnostic on an
/// unknown name, a handle from another stack, an out-of-range index, or a kind mismatch; use
/// \ref LayerStack::find_image_layer / \ref LayerStack::find_tensor_layer to probe first.
/// Layer names must be non-empty and unique; the constructor rejects a stack that violates
/// this.
///
/// Backend errors are translated into the Holoscan Core error domain at the lifecycle boundary.
class HOLOSCAN_OPERATOR_HOLOVIZ_EXPORT HolovizOp : public holoscan::Operator<> {
 public:
  /// @brief Return this exported concrete type's cold process-local Graph identity.
  /// @return Provider-owned identity shared by authoring clients and lifecycle bindings.
  [[nodiscard]] static const void* graph_operator_type_token(
      std::type_identity<HolovizOp>) noexcept;

  /// Construct the operator from its declarations.
  ///
  /// @param layer_stack Layers to render; at most \ref kMaxLayerPorts.
  /// @param sink        Where frames go.
  /// @param options     Trigger and input freshness window; see \ref HolovizOpOptions.
  /// @throws holoscan::RuntimeError With \c ErrorCode::kInvalidArgument when a declaration is
  ///         invalid: a layer field out of range, an empty or duplicate layer name, a layer name
  ///         that collides with a fixed port name, more than \ref kMaxLayerPorts layers, a
  ///         trigger that names no declared layer, or a non-positive period or \c max_input_age.
  ///         The message names the layer and field.
  explicit HolovizOp(LayerStack layer_stack, SinkDesc sink, HolovizOpOptions options = {});

  /// Construct the operator with the HSDK 5.0 argument list.
  ///
  /// @deprecated This constructor will be removed in a future release. Pass
  /// `HolovizOpOptions{.trigger = ..., .max_input_age = ...}` instead. A call compiles with a
  /// deprecation warning, which fails a build that treats warnings as errors, and each process
  /// that uses this constructor logs one warning. It builds the same operator as the
  /// \ref HolovizOpOptions constructor and throws the same errors.
  ///
  /// @param layer_stack   Layers to render; at most \ref kMaxLayerPorts.
  /// @param sink          Where frames go.
  /// @param trigger       A \ref LayerTrigger, a \ref ClockTrigger, or a \ref FrameTrigger.
  /// @param max_input_age See \ref HolovizOpOptions::max_input_age.
  // A template, so that a braced third argument (`{}`) selects the HolovizOpOptions constructor.
  template <std::convertible_to<FrameTrigger> Trigger>
  [[deprecated("Pass HolovizOpOptions{.trigger = ..., .max_input_age = ...} instead.")]]
  HolovizOp(LayerStack layer_stack, SinkDesc sink, Trigger&& trigger,
            std::chrono::nanoseconds max_input_age = std::chrono::milliseconds{100})
      : HolovizOp(LegacyArguments{}, std::move(layer_stack), std::move(sink),
                  FrameTrigger{std::forward<Trigger>(trigger)}, max_input_age) {}

  /// Construct the operator with the HSDK 5.0 argument list and a braced trigger.
  ///
  /// @deprecated This constructor will be removed in a future release. It keeps 5.0 calls such
  /// as `HolovizOp{stack, sink, {}, 50ms}` compiling: the template above cannot take a braced
  /// trigger. It has no default \p max_input_age, so a call with three or fewer arguments never
  /// selects it, and a braced third argument then selects the \ref HolovizOpOptions constructor.
  /// It warns the same way and throws the same errors as the template above.
  ///
  /// @param layer_stack   Layers to render; at most \ref kMaxLayerPorts.
  /// @param sink          Where frames go.
  /// @param trigger       The trigger; `{}` is `LayerTrigger{0}`, as in HSDK 5.0.
  /// @param max_input_age See \ref HolovizOpOptions::max_input_age.
  [[deprecated("Pass HolovizOpOptions{.trigger = ..., .max_input_age = ...} instead.")]]
  HolovizOp(LayerStack layer_stack, SinkDesc sink, FrameTrigger trigger,
            std::chrono::nanoseconds max_input_age)
      : HolovizOp(LegacyArguments{}, std::move(layer_stack), std::move(sink), std::move(trigger),
                  max_input_age) {}

  HolovizOp(const HolovizOp&) = delete;
  HolovizOp& operator=(const HolovizOp&) = delete;
  HolovizOp(HolovizOp&&) = delete;
  HolovizOp& operator=(HolovizOp&&) = delete;
  ~HolovizOp() override;

  /// Frame output port, bound only for a \ref CudaSinkDesc sink (unbound for the display
  /// sinks). Each presented frame is one \c schema::ImageT whose \c data Tensor is drawn from a
  /// Runtime pool: `width`/`height` are the sink's declared extent, `encoding`/`color_space`
  /// follow the sink's format, and the Tensor is the format's native element type in `{H, W}`
  /// (single-channel) or `{H, W, 4}` layout (see \ref CudaSinkDesc for the table). Emitted with
  /// the activation time as its capture time; the deployment must bind the port's CUDA device
  /// (CompileOptions::deployment.bind_tensor_output_device). Port name: "output"; no layer may
  /// use that name.
  [[nodiscard]] const holoscan::Output<holoscan::schema::ImageT>& output() const noexcept {
    return output_;
  }
  [[nodiscard]] holoscan::Output<holoscan::schema::ImageT>& output() noexcept { return output_; }

  /// @brief Return the immutable layer declarations captured at construction.
  [[nodiscard]] const LayerStack& layer_stack() const noexcept { return layer_stack_; }

  /// @brief Return the immutable sink declaration captured at construction.
  [[nodiscard]] const SinkDesc& sink() const noexcept { return sink_; }

  /// @brief Return the effective immutable input-freshness window.
  [[nodiscard]] std::chrono::nanoseconds max_input_age() const noexcept { return max_input_age_; }

  /// Return the trigger this operator was constructed with. A \ref LayerTrigger reports the
  /// resolved index of the driving layer in \ref LayerTrigger::layer.
  [[nodiscard]] const FrameTrigger& trigger() const noexcept { return trigger_; }

  /// Return the declared index of the layer that drives rendering, or \c nullopt under a
  /// \ref ClockTrigger.
  [[nodiscard]] std::optional<std::size_t> trigger_layer() const noexcept { return trigger_layer_; }

  /// Input port for the image layer \p handle refers to, for graph wiring, e.g.
  /// `graph.add_flow(camera->frame, viz->image_layer_input(video))`. Terminates with a logged
  /// diagnostic if the handle is default-constructed, belongs to a different \ref LayerStack, or
  /// does not name a declared image-kind layer.
  [[nodiscard]] const holoscan::Input<holoscan::schema::ImageT>& image_layer_input(
      ImageLayerHandle handle) const noexcept;
  [[nodiscard]] holoscan::Input<holoscan::schema::ImageT>& image_layer_input(
      ImageLayerHandle handle) noexcept;

  /// Input port for the geometry/text/LUT layer \p handle refers to, for graph wiring.
  /// Terminates with a logged diagnostic if the handle is default-constructed, belongs to a
  /// different \ref LayerStack, or does not name a declared tensor-kind layer.
  [[nodiscard]] const holoscan::Input<holoscan::Tensor>& tensor_layer_input(
      TensorLayerHandle handle) const noexcept;
  [[nodiscard]] holoscan::Input<holoscan::Tensor>& tensor_layer_input(
      TensorLayerHandle handle) noexcept;

  /// Input port for the declared image-kind layer at \p index (an index into \ref LayerStack
  /// declaration order, the same index the app passed to `add_image_layer()` -- not a physical
  /// pool slot). For graph wiring, e.g. `graph.add_flow(producer, viz->image_layer_input(0))`.
  /// Terminates with a logged diagnostic if \p index is out of range or the layer at that index
  /// is not image-kind.
  [[nodiscard]] const holoscan::Input<holoscan::schema::ImageT>& image_layer_input(
      std::size_t index) const noexcept;
  [[nodiscard]] holoscan::Input<holoscan::schema::ImageT>& image_layer_input(
      std::size_t index) noexcept;

  /// Input port for the image-kind layer named \p port_name. For graph wiring, e.g.
  /// `graph.add_flow(producer, viz->image_layer_input("video"))`. Terminates with a logged
  /// diagnostic listing the declared layers if no image-kind layer has that name.
  [[nodiscard]] const holoscan::Input<holoscan::schema::ImageT>& image_layer_input(
      std::string_view port_name) const noexcept;
  [[nodiscard]] holoscan::Input<holoscan::schema::ImageT>& image_layer_input(
      std::string_view port_name) noexcept;

  /// Input port for the declared geometry/text/LUT layer at \p index (an index into \ref
  /// LayerStack declaration order -- not a physical pool slot). For graph wiring. Terminates
  /// with a logged diagnostic if \p index is out of range or the layer at that index is
  /// image-kind.
  [[nodiscard]] const holoscan::Input<holoscan::Tensor>& tensor_layer_input(
      std::size_t index) const noexcept;
  [[nodiscard]] holoscan::Input<holoscan::Tensor>& tensor_layer_input(std::size_t index) noexcept;

  /// Input port for the geometry/text/LUT layer named \p port_name. For graph wiring, e.g.
  /// `graph.add_flow(detector->boxes, viz->tensor_layer_input("overlay"))`. Terminates with a
  /// logged diagnostic listing the declared layers if no tensor-kind layer has that name.
  [[nodiscard]] const holoscan::Input<holoscan::Tensor>& tensor_layer_input(
      std::string_view port_name) const noexcept;
  [[nodiscard]] holoscan::Input<holoscan::Tensor>& tensor_layer_input(
      std::string_view port_name) noexcept;

  /// Color table input port of the LUT layer \p handle refers to, bound only when the layer sets
  /// \ref LUTLayerDesc::color_lut_input. Port name: `<port_name>_color_lut`. For graph wiring,
  /// e.g. `graph.add_flow(segmenter->colors, viz->color_lut_input(mask))`. Terminates with a
  /// logged diagnostic if the handle does not name a LUT layer of this operator that binds the
  /// port.
  [[nodiscard]] const holoscan::Input<holoscan::Tensor>& color_lut_input(
      TensorLayerHandle handle) const noexcept;
  [[nodiscard]] holoscan::Input<holoscan::Tensor>& color_lut_input(
      TensorLayerHandle handle) noexcept;

  /// Color table input port of the LUT layer at declared \p index; see the handle overload.
  [[nodiscard]] const holoscan::Input<holoscan::Tensor>& color_lut_input(
      std::size_t index) const noexcept;
  [[nodiscard]] holoscan::Input<holoscan::Tensor>& color_lut_input(std::size_t index) noexcept;

  /// Color table input port of the LUT layer named \p port_name (the layer's name, not the
  /// name of the color table port); see the handle overload.
  [[nodiscard]] const holoscan::Input<holoscan::Tensor>& color_lut_input(
      std::string_view port_name) const noexcept;
  [[nodiscard]] holoscan::Input<holoscan::Tensor>& color_lut_input(
      std::string_view port_name) noexcept;

  void setup(holoscan::OperatorSpec& spec) override;
  /// Return the temporal contract: \c OnEach on the trigger layer's port (LayerTrigger) or
  /// \c OnClock at the period (ClockTrigger). Every other layer is selected with
  /// LatestWithin{max_input_age}. Image layers hold their last sample for the same bound
  /// (ReuseLast). Other kinds use SafeDefault, and the operator itself redraws a copy of their
  /// last sample within the same bound, so a stopped producer drops only its own layer and a
  /// finite producer still reaches end-of-stream. The OnEach driver carries no selector.
  [[nodiscard]] holoscan::Contract contract() const override;
  void start() override;
  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context) override;
  void stop() override;

  /// Private implementation (defined in the operator's private sources); opaque to callers.
  struct Impl;

 private:
  friend struct Impl;

  /// Selects the constructor behind the deprecated HSDK 5.0 argument list.
  struct LegacyArguments {};
  HolovizOp(LegacyArguments tag, LayerStack layer_stack, SinkDesc sink, FrameTrigger trigger,
            std::chrono::nanoseconds max_input_age);

  /// Return the color table port of the LUT layer at validated \p index, or log and terminate.
  [[nodiscard]] const holoscan::Input<holoscan::Tensor>& color_lut_port(
      std::size_t index) const noexcept;

  /// Which port pool a layer lookup must land in.
  enum class LayerKind : std::uint8_t { kImage, kTensor };

  /// Validate a declared index against \p kind and return it, or log and terminate.
  [[nodiscard]] std::size_t resolve_layer(std::size_t index, LayerKind kind) const noexcept;
  /// Validate a handle's declaration identity and index against \p kind, or log and terminate.
  [[nodiscard]] std::size_t resolve_layer(std::uint64_t declaration_id, std::size_t index,
                                          LayerKind kind) const noexcept;
  /// Resolve \p port_name to a declared index of \p kind, or log and terminate.
  [[nodiscard]] std::size_t resolve_layer(std::string_view port_name,
                                          LayerKind kind) const noexcept;
  /// Log \p reason together with the declared-layer table, then terminate.
  [[noreturn]] void fail_layer_lookup(std::string_view reason) const noexcept;

  LayerStack layer_stack_;
  SinkDesc sink_;
  FrameTrigger trigger_;
  std::optional<std::size_t> trigger_layer_;  ///< resolved from trigger_ at construction
  std::chrono::nanoseconds max_input_age_;
  std::unique_ptr<Impl> impl_;  ///< renderer state, alive between start() and stop()

  /// Captured-frame output; declared in setup() only when sink_ holds a CudaSinkDesc.
  holoscan::Output<holoscan::schema::ImageT> output_;

  // Declared-layer-index -> pool-slot mapping, built once in the constructor by partitioning
  // layer_stack_.layers() by kind (image vs. tensor) in declared order. A declared layer's
  // position in the app's LayerStack is independent of which physical port slot it binds to;
  // every other piece of per-layer state (image_layer_cache(), record_tensors, the render
  // list's layer index) stays indexed by declared layer index, not by this slot.
  //
  // The port objects themselves (Input<schema::ImageT> for image-kind slots,
  // Input<holoscan::Tensor> for tensor-kind slots) live on Impl, not here, so setup()/contract()/
  // build_render_list() reach them through impl_. The public image_layer_input()/
  // tensor_layer_input() accessors above are declared-index-indexed wrappers, defined
  // out-of-line in holoviz_op.cpp, that translate through this map. Keeping the port members off
  // this class does not keep schema::ImageT out of this public header, though -- the accessors'
  // own return types (Input<schema::ImageT>&) require it to be a complete type here regardless,
  // since graph wiring (graph.add_flow(producer, viz->image_layer_input(0))) needs the app to
  // hold a concretely-typed reference. sensor_io is therefore a PUBLIC dependency of this
  // operator (see the ImageT port alignment design doc's Decision 2 addendum, second correction).
  std::array<std::size_t, kMaxLayerPorts> pool_slot_for_layer_{};
};

}  // namespace holoscan::visualization
