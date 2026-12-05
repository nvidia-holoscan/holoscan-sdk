// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>

#include <holoscan/core/errors.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/expected.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/port.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/sensor_io/sensor_schema_package.hpp>

namespace compositor_example {

/// Render \p layer_count animated RGBA8 layers and publish all of them with one capture time.
///
/// Layer 0 is an opaque animated background; layer 1 orbiting translucent discs; layer 2 a
/// translucent HUD band with a sweeping marker and frame border; every further layer faint moving
/// diagonal stripes. Output ports are \c layer_0 .. \c layer_<N-1>, each a schema::ImageT over a
/// uint8 `{height, width, 4}` CUDA Tensor with straight alpha.
class LayerSource final : public holoscan::Operator<> {
 public:
  /// @param layer_count Number of layers, one output port each.
  /// @param width       Frame width in pixels.
  /// @param height      Frame height in pixels.
  /// @param period      Emission period; the animation advances one step per emission.
  /// @param frame_limit Frames before the source completes; 0 runs until stopped.
  LayerSource(std::size_t layer_count, std::uint32_t width, std::uint32_t height,
              std::chrono::nanoseconds period, std::uint64_t frame_limit);

  void setup(holoscan::OperatorSpec& spec) override;
  [[nodiscard]] holoscan::Contract contract() const override;
  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context) override;

  /// One output per layer, bottom first.
  std::deque<holoscan::Output<holoscan::schema::ImageT>> layers;

 private:
  std::uint32_t width_;
  std::uint32_t height_;
  std::chrono::nanoseconds period_;
  std::uint64_t frame_limit_;
  std::uint32_t frame_index_{};
};

}  // namespace compositor_example
