// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <type_traits>

#include <holoscan/vision/holoscan_vision_export.h>
#include <holoscan/core/errors.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/expected.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/parameter_schema.hpp>
#include <holoscan/core/port.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/sensor_io/sensor_schema_package.hpp>
#include <holoscan/vision/vision_types.hpp>

namespace holoscan::vision {

/// @brief Configure the crop rectangle of \ref CustomCropOp.
struct CustomCropOpParams {
  std::int32_t x{};                  ///< Nonnegative left coordinate in pixels.
  std::int32_t y{};                  ///< Nonnegative top coordinate in pixels.
  std::int32_t width{1};             ///< Positive crop width in pixels.
  std::int32_t height{1};            ///< Positive crop height in pixels.
  std::uint32_t max_batch_size{1U};  ///< Maximum admitted image batch size.
};

HOLOSCAN_PARAM_SCHEMA(CustomCropOpParams,
                      holoscan::param_schema("holoscan.vision.CustomCropOpParams", 2),
                      holoscan::field<&CustomCropOpParams::x>("x")
                          .range(0, INT32_MAX)
                          .description("Left crop coordinate in pixels."),
                      holoscan::field<&CustomCropOpParams::y>("y")
                          .range(0, INT32_MAX)
                          .description("Top crop coordinate in pixels."),
                      holoscan::field<&CustomCropOpParams::width>("width")
                          .recompile_required()
                          .range(1, INT32_MAX)
                          .description("Crop width in pixels."),
                      holoscan::field<&CustomCropOpParams::height>("height")
                          .recompile_required()
                          .range(1, INT32_MAX)
                          .description("Crop height in pixels."),
                      holoscan::field<&CustomCropOpParams::max_batch_size>("max_batch_size")
                          .recompile_required()
                          .required_on_load()
                          .range(1U, kMaximumBatchSize)
                          .description("Maximum image batch size admitted by the operator."));

/// @brief Crop interleaved HWC or NHWC CUDA images with CV-CUDA.
///
/// The operator wraps input and output storage as non-owning NVCV tensors and
/// submits work on the runtime CUDA stream. It performs no staging copy or host
/// synchronization. The output preserves input rank, batch size, channel count,
/// dtype, and sample metadata while replacing the spatial dimensions. The crop
/// rectangle must be fully contained in the input. Inputs may have one through
/// four channels and use U8, S8, U16, S16, S32, F32, or F64 elements. Input
/// channels and pixels must be tightly packed; row and batch pitch may include
/// padding. Output storage is contiguous.
///
/// Ports carry schema::ImageT with a scalar CUDA tensor in its data field.
/// Image dimensions, encoding, and supplied planes must match tensor geometry,
/// dtype, channels, layout, and strides. Compatible CUSTOM encodings are
/// supported; packed and chroma-subsampled encodings are rejected.
/// Output planes are rebuilt from actual tensor strides; for a batch they
/// describe the first image, repeated by the tensor batch stride. Image header,
/// exposure, and gain are preserved. Publication attaches the committed output
/// loan through emit_tensor() without copying pixel storage.
///
/// The crop origin is added to the image ROI offsets with overflow checks.
/// Bayer phase shifts according to the parity of the crop's x and y offsets.
/// Color space and significant_bits are preserved.
class HOLOSCAN_VISION_EXPORT CustomCropOp final : public Operator<CustomCropOpParams> {
 public:
  /// @brief Return the provider-owned identity for this exact concrete Operator.
  /// @return Process-lifetime token while the Vision provider remains loaded.
  [[nodiscard]] static const void* graph_operator_type_token(
      std::type_identity<CustomCropOp>) noexcept;

  /// @brief Construct an operator whose output capacity is derived from its Parameters.
  CustomCropOp();

  /// @brief Destroy the operator and its retained CV-CUDA resource after runtime quiescence.
  ~CustomCropOp() override;

  /// @brief Declare image ports and bounded output allocation.
  /// @param spec Fresh operator declaration surface.
  void setup(OperatorSpec& spec) override;

  /// @brief Trigger once for each selected input image.
  /// @return The operator's cold temporal contract.
  [[nodiscard]] Contract contract() const override;

  /// @brief Create the CV-CUDA crop resource for a running session.
  void start() override;

  /// @brief End a session while retaining the CV-CUDA resource through runtime quiescence.
  void stop() override;

  /// @brief Crop one input image and publish a plan-owned output image.
  /// @param context Callback-lifetime runtime services and pinned parameters.
  /// @return Success after asynchronous submission and publication, or a typed error.
  [[nodiscard]] expected<void, Error> compute(ExecutionContext& context) override;

  Input<schema::ImageT> input{"input"};     ///< Image carrying an HWC or NHWC CUDA tensor.
  Output<schema::ImageT> output{"output"};  ///< Cropped image with an HWC or NHWC CUDA tensor.

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

static_assert(param_schema_availability<CustomCropOpParams>() == ParamSchemaAvailability::kDeclared,
              "CustomCropOpParams schema must be declared in its owning namespace");

}  // namespace holoscan::vision
