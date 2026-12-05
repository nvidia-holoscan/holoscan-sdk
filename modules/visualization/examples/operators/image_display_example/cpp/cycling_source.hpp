/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <chrono>
#include <cstdint>

#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/expected.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/port.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/sensor_io/sensor_schema_package.hpp>

namespace image_display_example {

/// @brief Clock-driven source that renders the same animated test pattern in every encoding
/// DirectDisplayOp accepts, at two frame sizes, switching combination every few seconds.
///
/// Every frame is a `schema::ImageT` over a `uint8 {rows, width, bytes_per_pixel}` CUDA tensor
/// (the byte view each encoding admits): MONO8, MONO16, RGB8, RGBA8, BGRA8, RGBA16, YUYV, and
/// NV12 (Y rows followed by interleaved UV rows, located by `plane_layouts`). YUV frames are
/// BT.709 limited range and say so in `color_space`. The picture should look the same in every
/// color encoding (gray in the MONO ones); a difference points at a decoding bug. Cycling through
/// 8 encodings x 2 sizes also shows DirectDisplayOp's texture cache at work: the first pass
/// allocates 16 texture sets, later passes allocate nothing.
class CyclingSource final : public holoscan::Operator<> {
 public:
  /// @param width        Width of the larger frame size; the smaller one is half of it.
  /// @param height       Height of the larger frame size; the smaller one is half of it.
  /// @param period       Emission period.
  /// @param phase_frames Frames shown per (encoding, size) combination.
  /// @param frame_limit  Compute calls after which the source completes; zero is unbounded.
  CyclingSource(std::uint32_t width, std::uint32_t height, std::chrono::nanoseconds period,
                std::uint64_t phase_frames, std::uint64_t frame_limit = 0U);

  /// @brief Declare the pooled frame output, sized for the largest encoding at the larger size.
  void setup(holoscan::OperatorSpec& spec) override;
  /// @brief Tick at the configured period and, with a frame limit, complete after it.
  [[nodiscard]] holoscan::Contract contract() const override;
  /// @brief Render one frame of the current (encoding, size) combination and publish it.
  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context) override;

  /// Rendered frame: `schema::ImageT` wrapping a `uint8` CUDA-device Tensor.
  holoscan::Output<holoscan::schema::ImageT> frame;

 private:
  std::uint32_t width_;
  std::uint32_t height_;
  std::chrono::nanoseconds period_;
  std::uint64_t phase_frames_;
  std::uint64_t frame_limit_;
  std::uint64_t frame_index_{};
};

}  // namespace image_display_example
