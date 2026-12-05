// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <type_traits>

#include <holoscan/vision/holoscan_vision_export.h>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/port.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/vision/pixel_format.hpp>

namespace holoscan::vision {

/// @brief Configure pixel representation, inserted alpha, and declared input metadata.
///
/// The declared-input fields apply only where the input Image leaves a field unspecified or its
/// precision unknown. A frame that carries a different value is rejected; nothing is inferred
/// from pixel values.
struct PixelFormatConverterOpParams {
  PixelFormat output_format{};  ///< Destination format and YUV metadata; defaults to RGBA8.
  float alpha{1.F};  ///< Normalized inserted alpha in [0, 1]; existing alpha is retained.
  /// Color space assumed for an input tagged UNSPECIFIED; UNSPECIFIED declares nothing.
  schema::ColorSpace input_color_space{schema::ColorSpace_UNSPECIFIED};
  /// YUV code range assumed for an input tagged UNSPECIFIED; UNSPECIFIED declares nothing.
  schema::ColorRange input_color_range{schema::ColorRange_UNSPECIFIED};
  /// Chroma siting assumed for a subsampled input tagged UNSPECIFIED; UNSPECIFIED declares nothing.
  schema::ChromaLocation input_chroma_location{schema::ChromaLocation_UNSPECIFIED};
  /// Valid bits assumed for an input whose precision is unknown (255); zero declares nothing.
  std::uint8_t input_significant_bits{0};
};

HOLOSCAN_PARAM_SCHEMA(
    PixelFormatConverterOpParams,
    holoscan::param_schema("holoscan.vision.PixelFormatConverterOpParams", 2),
    holoscan::field<&PixelFormatConverterOpParams::output_format>("output_format")
        .recompile_required()
        .nested<PixelFormat>()
        .validator<&detail::valid_pixel_format>("holoscan.vision.validator.pixel-format.v1")
        .description("Destination layout, element type, significant bits and "
                     "YUV range/siting."),
    holoscan::field<&PixelFormatConverterOpParams::alpha>("alpha").range(0.F, 1.F).description(
        "Normalized alpha in [0, 1] inserted when the output adds "
        "an alpha channel; existing alpha is retained."),
    holoscan::field<&PixelFormatConverterOpParams::input_color_space>("input_color_space")
        .recompile_required()
        .description("Color space assumed for input frames tagged unspecified; a tagged frame "
                     "must agree. unspecified declares nothing.")
        .enum_values({holoscan::param_enum_value("unspecified", schema::ColorSpace_UNSPECIFIED),
                      holoscan::param_enum_value("srgb", schema::ColorSpace_SRGB),
                      holoscan::param_enum_value("rec601", schema::ColorSpace_REC601),
                      holoscan::param_enum_value("rec709", schema::ColorSpace_REC709),
                      holoscan::param_enum_value("rec2020", schema::ColorSpace_REC2020),
                      holoscan::param_enum_value("rec2020_pq", schema::ColorSpace_REC2020_PQ),
                      holoscan::param_enum_value("rec2020_hlg", schema::ColorSpace_REC2020_HLG)}),
    holoscan::field<&PixelFormatConverterOpParams::input_color_range>("input_color_range")
        .description("YUV code range assumed for input frames tagged unspecified; a tagged frame "
                     "must agree. unspecified declares nothing.")
        .enum_values({holoscan::param_enum_value("unspecified", schema::ColorRange_UNSPECIFIED),
                      holoscan::param_enum_value("full", schema::ColorRange_FULL),
                      holoscan::param_enum_value("limited", schema::ColorRange_LIMITED)}),
    holoscan::field<&PixelFormatConverterOpParams::input_chroma_location>("input_chroma_location")
        .description("Chroma siting assumed for subsampled input frames tagged unspecified; a "
                     "tagged frame must agree. unspecified declares nothing.")
        .enum_values({holoscan::param_enum_value("unspecified", schema::ChromaLocation_UNSPECIFIED),
                      holoscan::param_enum_value("center", schema::ChromaLocation_CENTER),
                      holoscan::param_enum_value("left", schema::ChromaLocation_LEFT),
                      holoscan::param_enum_value("top_left", schema::ChromaLocation_TOP_LEFT)}),
    holoscan::field<&PixelFormatConverterOpParams::input_significant_bits>("input_significant_bits")
        .validator<&detail::valid_declared_significant_bits>(
            "holoscan.vision.validator.declared-significant-bits.v1")
        .description("Valid bits per component assumed for input frames of unknown precision "
                     "(255): 8, 10, 12, 16 or 32; a frame of known precision must agree. "
                     "0 declares nothing."));

/// @brief Convert every supported pair of pixel representations on the runtime CUDA stream.
///
/// One Image is one frame. Input storage is a CUDA tensor, either a contiguous byte backing,
/// a pitched two-dimensional row array, or interleaved HWC. The input port admits the rank-4
/// tensor bound shared by the Vision image operators so their outputs connect directly, but a
/// batched rank-4 frame is rejected when it arrives: split batches upstream.
/// Multi-planar inputs use explicit
/// plane_layouts in a contiguous backing allocation. Output uses a bounded runtime pool and
/// canonical contiguous storage. Packed YUYV/UYVY output has HWC shape (H, 2*ceil(W/2), 2),
/// including the padded final pixel for odd widths. Input also accepts (H, ceil(W/2), 4).
/// Dimensions, header, ROI, exposure, gain and sample provenance are preserved. Color space is
/// preserved unless input_color_space supplies a declaration for an unspecified input tag;
/// successful outputs then promise that declared color space at compile time and runtime.
/// Changing that declaration requires recompilation. Encoding, significant bits, planes, range
/// and siting follow the destination format.
/// Output significant_bits is coded precision: the destination representation's valid-bit width,
/// which consumers need to decode the normalized codes; it does not estimate the information
/// carried from the source. Unknown input precision (255) is read as full width for 8-bit and
/// fixed-field packed inputs and rejected for U16 and F32 inputs unless input_significant_bits
/// declares the width.
/// RGB(A) to YUV/gray and YUV to RGB(A) require Image.color_space REC601, SRGB, REC709,
/// REC2020, REC2020_PQ or REC2020_HLG for encoded luma coefficients: REC601 selects the BT.601
/// matrix, SRGB and REC709 the BT.709 matrix, and the REC2020 family the BT.2020 matrix. sYCC
/// and JPEG content tag SRGB but use BT.601 coefficients; tag such frames REC601 for conversion.
/// Partial-width U16 input is read MSB-aligned; LSB-aligned 10/12-bit frames decode 64/16 times
/// too dark and must be repacked (shifted left by 6/4) upstream. YUV to YUV and gray/YUV
/// conversion do not require a color-space tag. Missing required YUV range/siting is an error
/// unless the operator declares it: input_color_space, input_color_range, input_chroma_location
/// and input_significant_bits fill in a field only where the Image leaves it UNSPECIFIED or its
/// precision unknown (255), so a demosaiced camera frame or an untagged NV12 producer converts
/// without an intermediate operator. A tagged frame that disagrees with a declaration is
/// rejected with a diagnostic naming the field and both values; nothing is inferred from pixel
/// values. The output publishes the resolved color space.
/// Chroma downsampling integrates a box one chroma cell wide (two luma pixels on each subsampled
/// axis) centered at the declared siting with replicated borders; upsampling is bilinear with
/// replicated borders. Only axes whose chroma spacing or siting
/// changes are resampled. Equal-spacing siting changes use linear interpolation on that axis.
/// F32 input samples are clipped to [0, 1] before conversion; NaN maps to zero.
/// Alpha is scaled and quantized independently.
/// No host pixel staging, device allocation, or host synchronization occurs in compute().
/// The output pool reserves input_max_byte_span times the destination's bytes per input byte,
/// assuming one-byte input pixels and complete chroma cells, because only the input byte bound is
/// known at setup; wide inputs such as RGBA32F therefore reserve more than the frame needs.
class HOLOSCAN_VISION_EXPORT PixelFormatConverterOp final
    : public Operator<PixelFormatConverterOpParams> {
 public:
  /// @brief Return the provider-owned identity for this exact concrete Operator.
  /// @return Process-lifetime token while the Vision provider remains loaded.
  [[nodiscard]] static const void* graph_operator_type_token(
      std::type_identity<PixelFormatConverterOp>) noexcept;

  /// @brief Construct an operator with RGBA8 output and opaque inserted alpha.
  PixelFormatConverterOp();
  /// @brief Destroy retained backend resources after runtime quiescence.
  ~PixelFormatConverterOp() override;
  /// @brief Prepare image metadata, NVCV tensor handles, and backend resources.
  void start() override;
  /// @brief Retain resources through terminal runtime CUDA quiescence.
  void stop() override;
  /// @brief Declare Image ports and an input-derived bounded output pool.
  void setup(OperatorSpec& spec) override;
  /// @brief Trigger on each input frame.
  [[nodiscard]] Contract contract() const override;
  /// @brief Submit a conversion and publish its output loan asynchronously.
  [[nodiscard]] expected<void, Error> compute(ExecutionContext& context) override;

  Input<schema::ImageT> input{"input"};     ///< Source image and its interpretation metadata.
  Output<schema::ImageT> output{"output"};  ///< Converted image with preserved provenance.
 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace holoscan::vision
