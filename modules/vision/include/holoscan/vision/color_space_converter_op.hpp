// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <type_traits>

#include <holoscan/vision/holoscan_vision_export.h>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/port.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/vision/pixel_format.hpp>
#include <holoscan/vision/vision_types.hpp>

namespace holoscan::vision {

/// @brief Select how SDR content relates to absolute luminance when crossing into or out of
/// PQ/HLG.
///
/// Both conventions are legitimate and differ substantially in the midtones: Rec.709 code 0.5
/// maps to 52.7 cd/m² under \c kScene and to 38.5 cd/m² under \c kDisplay at a 203 cd/m²
/// reference white. SRGB is defined by its display EOTF and decodes identically under both.
/// SDR-to-SDR conversion carries no absolute luminance and ignores the selection.
enum class SDRReference : std::uint8_t {
  /// Decode REC709 and REC2020 with the inverse BT.709/BT.2020 OETF to scene light (ITU-R
  /// BT.2087's first method) and encode them with the OETF.
  kScene = 0,
  /// Decode REC709 and REC2020 with the BT.1886 display EOTF (gamma 2.4, zero black) as ITU-R
  /// BT.2408 maps SDR into PQ and HLG, and encode them with its inverse.
  kDisplay = 1,
};

/// @brief Configure destination encoding, optional RGB(A) representation, luminance scale, SDR
/// luminance convention, and declared input metadata.
///
/// The declared-input fields apply only where the input Image leaves the color space unspecified
/// or its precision unknown. A frame that carries a different value is rejected; nothing is
/// inferred from pixel values.
struct ColorSpaceConverterOpParams {
  /// Required destination: SRGB, REC709, REC2020, REC2020_PQ, or REC2020_HLG.
  schema::ColorSpace output_color_space{schema::ColorSpace_UNSPECIFIED};
  std::optional<PixelFormat> output_format{};  ///< Absent preserves layout, dtype and valid bits.
  float alpha{1.F};                            ///< Inserted normalized alpha; never replaces alpha.
  float reference_white_nits{0.F};  ///< SDR linear 1 in cd/m²; required for SDR/HDR pairs.
  float hlg_peak_nits{0.F};         ///< HLG display peak in cd/m²; required to/from HLG.
  float hlg_system_gamma{0.F};      ///< Positive HLG OOTF gamma; required to/from HLG.
  /// SDR luminance convention for SDR/HDR pairs; ignored when both ends are SDR.
  SDRReference sdr_reference{SDRReference::kScene};
  /// Color space assumed for an input tagged UNSPECIFIED; UNSPECIFIED declares nothing.
  schema::ColorSpace input_color_space{schema::ColorSpace_UNSPECIFIED};
  /// Valid bits assumed for an input whose precision is unknown (255); zero declares nothing.
  std::uint8_t input_significant_bits{0};
};

HOLOSCAN_PARAM_SCHEMA(
    ColorSpaceConverterOpParams,
    holoscan::param_schema("holoscan.vision.ColorSpaceConverterOpParams", 2),
    holoscan::field<&ColorSpaceConverterOpParams::output_color_space>("output_color_space")
        .required_on_load()
        .recompile_required()
        .validator<&detail::supported_output_color_space>(
            "holoscan.vision.validator.output-color-space.v1")
        .description("Destination color space: srgb, rec709, rec2020, rec2020_pq or rec2020_hlg.")
        .enum_values({holoscan::param_enum_value("srgb", schema::ColorSpace_SRGB),
                      holoscan::param_enum_value("rec709", schema::ColorSpace_REC709),
                      holoscan::param_enum_value("rec2020", schema::ColorSpace_REC2020),
                      holoscan::param_enum_value("rec2020_pq", schema::ColorSpace_REC2020_PQ),
                      holoscan::param_enum_value("rec2020_hlg", schema::ColorSpace_REC2020_HLG)}),
    holoscan::field<&ColorSpaceConverterOpParams::output_format>("output_format")
        .recompile_required()
        .nested<PixelFormat>()
        .validator<&detail::valid_optional_rgb_pixel_format>(
            "holoscan.vision.validator.optional-rgb-pixel-format.v1")
        .description("Optional RGB(A) destination pixel format; omit to keep the input layout "
                     "and precision."),
    holoscan::field<&ColorSpaceConverterOpParams::alpha>("alpha").range(0.F, 1.F).description(
        "Normalized alpha in [0, 1] inserted when the output adds an alpha channel; "
        "existing alpha is retained."),
    holoscan::field<&ColorSpaceConverterOpParams::reference_white_nits>("reference_white_nits")
        .range(0.F, 10000.F)
        .unit("cd/m^2")
        .description("SDR reference white in cd/m^2 when crossing between SDR and PQ/HLG; "
                     "0 means not provided."),
    holoscan::field<&ColorSpaceConverterOpParams::hlg_peak_nits>("hlg_peak_nits")
        .range(0.F, 10000.F)
        .unit("cd/m^2")
        .description("HLG nominal peak luminance in cd/m^2; required to or from HLG; "
                     "0 means not provided."),
    holoscan::field<&ColorSpaceConverterOpParams::hlg_system_gamma>("hlg_system_gamma")
        .validator<&detail::finite_nonnegative_float>(
            "holoscan.vision.validator.finite-nonnegative-f32.v1")
        .description("Finite, nonnegative HLG OOTF system gamma; positive to or from HLG; "
                     "0 means not provided."),
    holoscan::field<&ColorSpaceConverterOpParams::sdr_reference>("sdr_reference")
        .description("SDR luminance convention when crossing between SDR and PQ/HLG: scene "
                     "decodes Rec.709/BT.2020 with the inverse OETF (BT.2087), display with the "
                     "BT.1886 EOTF (BT.2408); SDR-to-SDR conversion ignores it.")
        .enum_values({holoscan::param_enum_value("scene", SDRReference::kScene),
                      holoscan::param_enum_value("display", SDRReference::kDisplay)}),
    holoscan::field<&ColorSpaceConverterOpParams::input_color_space>("input_color_space")
        .description("Color space assumed for input frames tagged unspecified; a tagged frame "
                     "must agree. unspecified declares nothing.")
        .enum_values({holoscan::param_enum_value("unspecified", schema::ColorSpace_UNSPECIFIED),
                      holoscan::param_enum_value("srgb", schema::ColorSpace_SRGB),
                      holoscan::param_enum_value("rec709", schema::ColorSpace_REC709),
                      holoscan::param_enum_value("rec2020", schema::ColorSpace_REC2020),
                      holoscan::param_enum_value("rec2020_pq", schema::ColorSpace_REC2020_PQ),
                      holoscan::param_enum_value("rec2020_hlg", schema::ColorSpace_REC2020_HLG)}),
    holoscan::field<&ColorSpaceConverterOpParams::input_significant_bits>("input_significant_bits")
        .validator<&detail::valid_declared_significant_bits>(
            "holoscan.vision.validator.declared-significant-bits.v1")
        .description("Valid bits per component assumed for input frames of unknown precision "
                     "(255): 8, 10, 12, 16 or 32; a frame of known precision must agree. "
                     "0 declares nothing."));

/// @brief Convert transfer-encoded RGB(A) between color spaces on the runtime CUDA stream.
///
/// Accept RGB/BGR/RGBA/BGRA and RGBA1010102; reject gray and all YUV. Compose with
/// PixelFormatConverterOp before/after this operator for YUV. sRGB and Rec.709 use distinct
/// transfer functions. REC709 F32 is still encoded, never implicitly linear.
/// By default REC709 and REC2020 decode with the inverse BT.709/BT.2020 OETF to scene light
/// (BT.2087's first method), not with the BT.1886 display EOTF; the SDR reference white scales
/// that scene light. Setting sdr_reference to \c kDisplay decodes them with the BT.1886 EOTF
/// (gamma 2.4, zero black) when the destination is PQ or HLG, as BT.2408 does, and encodes them
/// with its inverse when PQ or HLG is the source, so the two directions remain inverses. SRGB
/// decodes identically under both conventions and SDR-to-SDR conversion ignores the selection.
/// Gamut conversion
/// uses FP32 value/residual pairs and D65 3x3 matrices between Rec.709/sRGB and BT.2020 primaries.
/// Alpha bypasses color math. PQ uses ST 2084 absolute luminance, where encoded 1 is 10000 cd/m².
/// SDR decoded 1 means reference_white_nits when crossing SDR/HDR. HLG uses the BT.2100 inverse
/// OETF followed by L = hlg_peak_nits * Y_scene^(hlg_system_gamma-1) * RGB_scene, with zero display
/// black; the reverse applies the inverse OOTF before the HLG OETF. No luminance parameters are
/// inferred. Same-space conversion bypasses transfer/gamut math and needs no luminance parameters.
/// Source transfer decoding retains extra precision before rounding into FP32 linear components.
/// Destination encoding uses FP32 transcendental functions with double-precision breakpoint
/// decisions and a double-precision PQ rational expression.
/// Negative, excessive and non-finite values are deterministically clipped (NaN maps to zero).
/// No tone or gamut mapping occurs; narrower gamut/SDR output can lose detail. Wider gamut/HDR
/// output cannot reconstruct absent colors or highlights. HDR is never staged through U8.
/// Already tone-mapped input must declare its current encoding: HDR mapped to sRGB upstream
/// must be tagged SRGB. This operator does not undo tone mapping and cannot detect a plausible
/// but incorrect tag. Unsupported custom curves must be converted upstream.
/// A frame tagged UNSPECIFIED or carrying unknown precision takes input_color_space and
/// input_significant_bits where declared; a tagged frame that disagrees with a declaration is
/// rejected naming the field and both values, and nothing is inferred from pixel values.
/// An absent output_format preserves the input encoding at compile time and runtime. A selected
/// format instead derives the exact encoding from that Parameter before connection proof.
/// Output storage, metadata preservation and asynchronous execution follow PixelFormatConverterOp.
/// @note PQ, HLG and BT.2020 gamut conversions share one kernel that decodes source transfers
/// and applies HLG luminance scaling in double precision and normalizes integer source codes
/// exactly. PQ or HLG sources feeding the BT.2020 to Rec.709/sRGB matrix need that precision to
/// preserve the one-code contract near cancelling gamut boundaries. Final encoding reduces FP64
/// work, but these conversions remain slower than sRGB/Rec.709 on GPUs with reduced-rate FP64.
/// See the Vision conversion benchmark documentation for measured costs.
class HOLOSCAN_VISION_EXPORT ColorSpaceConverterOp final
    : public Operator<ColorSpaceConverterOpParams> {
 public:
  /// @brief Return the provider-owned identity for this exact concrete Operator.
  /// @return Process-lifetime token while the Vision provider remains loaded.
  [[nodiscard]] static const void* graph_operator_type_token(
      std::type_identity<ColorSpaceConverterOp>) noexcept;

  /// @brief Construct an operator; set a destination color space before execution.
  ColorSpaceConverterOp();
  /// @brief Destroy retained backend resources after runtime quiescence.
  ~ColorSpaceConverterOp() override;
  /// @brief Validate the declared configuration, then prepare image metadata, NVCV tensor
  /// handles, and backend resources.
  ///
  /// When input_color_space is declared and differs from output_color_space, the luminance
  /// parameters that conversion needs are checked here, before any resource is prepared and on
  /// every restart: a positive reference_white_nits for an SDR/HDR crossing and positive
  /// hlg_peak_nits and hlg_system_gamma for HLG at either end. An undeclared source defers those
  /// checks to each frame.
  void start() override;
  /// @brief Retain resources through terminal runtime CUDA quiescence.
  void stop() override;
  /// @brief Declare RGB(A) Image ports and a bounded runtime output pool.
  ///
  /// Without an output_format override the pool reserves exactly the input byte bound. With one,
  /// it reserves input_max_byte_span times the destination's bytes per input byte, assuming
  /// one-byte input pixels because only the input byte bound is known at setup, so wide inputs
  /// such as RGBA32F reserve more than the frame needs.
  void setup(OperatorSpec& spec) override;
  /// @brief Trigger on each input frame.
  [[nodiscard]] Contract contract() const override;
  /// @brief Submit one conversion and publish the committed output loan.
  [[nodiscard]] expected<void, Error> compute(ExecutionContext& context) override;

  Input<schema::ImageT> input{"input"};     ///< Transfer-encoded source RGB(A).
  Output<schema::ImageT> output{"output"};  ///< RGB(A) encoded in the destination color space.
 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace holoscan::vision
