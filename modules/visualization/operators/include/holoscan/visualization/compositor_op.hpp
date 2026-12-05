// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <chrono>
#include <cstddef>
#include <deque>
#include <memory>

#include <holoscan/visualization/holoscan_operator_compositor_export.h>
#include <holoscan/core/errors.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/expected.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/port.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/sensor_io/sensor_schema_package.hpp>

namespace holoscan::visualization {

/// Alpha-blend N same-sized RGBA8 CUDA images into one, entirely in CUDA.
///
/// Inputs \c input_0 .. \c input_<N-1> are stacked bottom to top: \c input_0 is the bottom layer,
/// each following input is drawn over the result so far. Blending is Porter-Duff "over" with
/// straight (non-premultiplied) alpha; with channel values and alpha normalized to [0, 1]:
///
/// ```
/// A = a_s + A_d (1 - a_s)
/// C = (c_s a_s + C_d A_d (1 - a_s)) / A        (C = 0 where A = 0)
/// ```
///
/// The result on \ref output is a new contiguous uint8 `{H, W, 4}` RGBA8 CUDA image carrying that
/// alpha, so an opaque bottom layer gives an opaque result. One kernel reads every input pixel
/// exactly once and writes every output pixel exactly once; blending happens in registers.
///
/// Every input must carry a uint8 `{H, W, 4}` Tensor encoded as \c RGBA8 in CUDA device memory on
/// one device, with the same \c width and \c height. Rows may be padded (any row stride); pixels
/// and channels within a row must be contiguous. A set that breaks any of these rules makes
/// \c compute() return \c kInvalidArgument naming the offending port. The output takes its image
/// metadata (header, color space, ...) and its sample provenance from \c input_0.
///
/// \c input_0 drives the operator: each sample admitted on it produces one composite (\c OnEach),
/// so the output follows the bottom layer's cadence and latency. Every other input contributes its
/// freshest sample whose capture time is no older than \ref max_input_age relative to the
/// \c input_0 sample (\c LatestWithin). When a side layer has nothing new, the operator draws the
/// last sample it composited for that layer for the same bound (\c ReuseLast), so a slow,
/// unsynchronized producer -- an inference overlay over a camera, for instance -- stays on screen
/// between its updates. With a single input the operator copies that image through the same
/// kernel.
///
/// Side layers bound liveness. Until every side layer has delivered a sample, and whenever one has
/// delivered nothing for longer than \ref max_input_age, the runtime does not run \c compute() and
/// \c input_0 samples pass without a composite. Size \ref max_input_age above the slowest side
/// producer's period plus its latency. Further requirements:
/// - side producers must stamp \c EmitOptions::capture_time, or carry \c input_0's capture time
///   forward with \c sensor_io::derive_from; a sample without one is never selected;
/// - connect every side-layer edge as a depth-1 drop-oldest mailbox. Only that edge shape reserves
///   a slot for the held sample; on a blocking edge the held sample fills the queue and the
///   producer's next emit fails backpressured. A mailbox \c input_0 edge additionally bounds a
///   stall to one stale frame;
/// - a held side sample keeps its Tensor slot in the producer's pool, so size that pool one slot
///   larger.
///
/// ```cpp
/// auto compositor = graph.op<CompositorOp>("compositor", 3);
/// // Side layers use depth-1 drop-oldest mailboxes; input_0 stays plain so every frame composites.
/// const holoscan::ConnectionOptions mailbox{.queue_policy = holoscan::QueuePolicy::kDropOldest,
///                                           .queue_depth = 1U};
/// graph.add_flow(camera->frame, compositor->input(0));
/// graph.add_flow(overlay->frame, compositor->input(1), mailbox);
/// graph.add_flow(hud->frame, compositor->input(2), mailbox);
/// graph.add_flow(compositor->output, encoder->input);
/// ```
///
/// The library carries no Vulkan or HoloViz dependency; it needs only Holoscan Core and the CUDA
/// runtime.
class HOLOSCAN_OPERATOR_COMPOSITOR_EXPORT CompositorOp final : public holoscan::Operator<> {
 public:
  /// Largest supported number of inputs.
  static constexpr std::size_t kMaxInputs = 32;

  /// @param input_count   Number of layers to blend, in [1, \ref kMaxInputs].
  /// @param max_input_age Freshness window for every input other than \c input_0, and the bound
  ///                      on how long such a layer holds its last sample (default 100 ms). Must
  ///                      be positive. Widen it for producers slower than \c input_0, or their
  ///                      layer goes missing and composites stop. Ignored with one input.
  /// @throws holoscan::RuntimeError \c kInvalidArgument when \p input_count is out of range or
  ///                                \p max_input_age is not positive.
  explicit CompositorOp(std::size_t input_count = 2,
                        std::chrono::nanoseconds max_input_age = std::chrono::milliseconds{100});

  CompositorOp(const CompositorOp&) = delete;
  CompositorOp& operator=(const CompositorOp&) = delete;
  CompositorOp(CompositorOp&&) = delete;
  CompositorOp& operator=(CompositorOp&&) = delete;
  ~CompositorOp() override;

  /// @brief Return the number of input layers captured at construction.
  [[nodiscard]] std::size_t input_count() const noexcept { return inputs_.size(); }

  /// @brief Return the side-layer freshness and hold bound captured at construction.
  [[nodiscard]] std::chrono::nanoseconds max_input_age() const noexcept { return max_input_age_; }

  /// @brief Return the input port for one layer; port name \c "input_<index>".
  /// @param index Layer index; 0 is the bottom layer.
  /// @throws holoscan::RuntimeError \c kInvalidArgument when \p index >= \ref input_count().
  [[nodiscard]] const holoscan::Input<holoscan::schema::ImageT>& input(std::size_t index) const;
  [[nodiscard]] holoscan::Input<holoscan::schema::ImageT>& input(std::size_t index);

  /// Declare the input ports and the runtime-pool CUDA output.
  void setup(holoscan::OperatorSpec& spec) override;
  /// Return the temporal contract: \c OnEach on \c input_0; every other input is selected with
  /// \c LatestWithin and held with \c ReuseLast, both bounded by \ref max_input_age.
  [[nodiscard]] holoscan::Contract contract() const override;
  /// Prepare the output metadata storage.
  void start() override;
  /// Blend the selected input set and publish the result on \ref output.
  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context) override;

  /// Blended image. Port name: \c "output".
  holoscan::Output<holoscan::schema::ImageT> output{"output"};

 private:
  struct Impl;

  std::chrono::nanoseconds max_input_age_;
  std::deque<holoscan::Input<holoscan::schema::ImageT>> inputs_;  ///< stable port addresses
  std::unique_ptr<Impl> impl_;
};

}  // namespace holoscan::visualization
