// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include <holoscan/visualization/holoscan_operator_direct_display_export.h>
#include <holoscan/core/errors.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/expected.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/port.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/sensor_io/sensor_schema_package.hpp>
#include <holoscan/visualization/sink_desc.hpp>

namespace holoscan::visualization {

/// Show every image it receives full screen on an exclusively acquired display.
///
/// A deliberately minimal sibling of \ref HolovizOp: one \c Input<schema::ImageT>, no layers, no
/// overlays, no window. \c start() acquires the display (DRM direct display, no compositor) in the
/// mode the constructor asks for, by default its largest resolution at its fastest refresh rate;
/// every admitted frame is then stretched to fill it.
/// See the exclusive-display guide for the Linux prerequisites (stopped display manager,
/// \c video / \c render group membership, \c /dev/dri access in containers).
///
/// The pixel format and size are read from each frame. The input requires CUDA device or managed
/// uint8 storage, or rank-2/3 uint16 images. Accepted encodings:
///
/// | encoding | Tensor                                                            |
/// |----------|-------------------------------------------------------------------|
/// | MONO8    | uint8 `{H, W}` or `{H, W, 1}`; shown as gray                       |
/// | MONO16   | uint16 `{H, W}` or `{H, W, 1}`; shown as gray                      |
/// | RGB8     | uint8 `{H, W, 3}`                                                 |
/// | RGBA8    | uint8 `{H, W, 4}`; alpha is ignored                               |
/// | BGRA8    | uint8 `{H, W, 4}`; alpha is ignored                               |
/// | RGBA16   | uint16 `{H, W, 4}`; alpha is ignored                              |
/// | YUYV     | uint8 `{H, W, 2}`; even W; byte order Y0, U, Y1, V                |
/// | NV12     | uint8 bytes; two `plane_layouts` (Y, UV); even H and W            |
///
/// Row pitch is taken from the row stride and may exceed the packed row size; pixels and channels
/// within a row must be contiguous. YUV frames use the matrix named by \c color_space (REC601,
/// REC709, REC2020; any other SDR label, including UNSPECIFIED, decodes as BT.709) and limited
/// range. RGB and gray samples are sent to the display unchanged.
///
/// The Tensor must be CUDA device memory on the GPU driving the display; there is no host upload
/// path. A frame that cannot be shown (another encoding, host memory, an HDR color space,
/// inconsistent geometry) is logged once per distinct reason and dropped; the operator keeps
/// running.
///
/// GPU textures are created the first time a (encoding, width, height) combination arrives and are
/// kept until \c stop(), so returning to a combination already seen allocates nothing. A producer
/// that cycles through many sizes grows this cache without bound.
///
/// Each arriving sample drives one frame (\c OnEach). If the display cannot take a frame in time
/// (the swapchain acquire times out) that sample is dropped. Samples that arrive while a present is
/// blocked queue on the input, so connect the input edge as a depth-1 drop-oldest mailbox to
/// bound latency:
///
/// ```cpp
/// auto display = graph.op<DirectDisplayOp>("display", "DP-2");
/// graph.add_flow(camera->frame, display->input,
///                holoscan::ConnectionOptions{.queue_policy = holoscan::QueuePolicy::kDropOldest,
///                                            .queue_depth = 1U});
/// ```
///
/// Setup and backend errors are reported as \c holoscan::RuntimeError from \c start(), for
/// example \c kNotFound when no display matches \p display_name.
/// MissingEvidencePolicy::kWarn admits missing Tensor evidence with PORT_CONTRACT_RELAXED
/// through SDK 5.2. Explicit kReject, and the default from SDK 5.3, reject missing evidence.
/// Known incompatibilities reject under either policy; invalid frames still fail admission.
class HOLOSCAN_OPERATOR_DIRECT_DISPLAY_EXPORT DirectDisplayOp final : public holoscan::Operator<> {
 public:
  /// The three mode arguments select the display mode. Each 0 means "largest" (resolution) or
  /// "fastest" (refresh rate). The closest supported mode wins, scored by width, then height,
  /// then refresh rate; an inexact match logs the available modes.
  ///
  /// @param display_name Case-sensitive substring of the DRM connector name, for example
  ///                     \c "DP-2" or \c "HDMI-A-1". Empty selects the first connected display
  ///                     that no compositor owns.
  /// @param width        Desired mode width in pixels; 0 selects the largest.
  /// @param height       Desired mode height in pixels; 0 selects the largest.
  /// @param refresh_hz   Desired refresh rate in Hz; 0 selects the fastest at the chosen size.
  /// @param present_mode How frames reach the display. \ref PresentMode::kAuto uses
  ///                     \c kFIFOLatestReady when available, otherwise \c kFIFO. An unsupported
  ///                     tear-free request falls back the same way; an unsupported \c kMailbox or
  ///                     \c kImmediate request fails \c start() with \c kInvalidArgument.
  explicit DirectDisplayOp(std::string display_name = "", std::uint32_t width = 0U,
                           std::uint32_t height = 0U, std::uint32_t refresh_hz = 0U,
                           PresentMode present_mode = PresentMode::kAuto);

  DirectDisplayOp(const DirectDisplayOp&) = delete;
  DirectDisplayOp& operator=(const DirectDisplayOp&) = delete;
  DirectDisplayOp(DirectDisplayOp&&) = delete;
  DirectDisplayOp& operator=(DirectDisplayOp&&) = delete;
  ~DirectDisplayOp() override;

  /// @brief Return the display selector captured at construction.
  [[nodiscard]] const std::string& display_name() const noexcept { return display_name_; }

  /// @brief Return the requested mode width, 0 for the largest.
  [[nodiscard]] std::uint32_t width() const noexcept { return width_; }

  /// @brief Return the requested mode height, 0 for the largest.
  [[nodiscard]] std::uint32_t height() const noexcept { return height_; }

  /// @brief Return the requested refresh rate in Hz, 0 for the fastest.
  [[nodiscard]] std::uint32_t refresh_hz() const noexcept { return refresh_hz_; }

  /// @brief Return the present mode requested at construction.
  [[nodiscard]] PresentMode present_mode() const noexcept { return present_mode_; }

  /// Declare the \c "input" port.
  void setup(holoscan::OperatorSpec& spec) override;
  /// Return the temporal contract: \c OnEach on \ref input.
  [[nodiscard]] holoscan::Contract contract() const override;
  /// Acquire the display and create the device, swapchain, and pipeline.
  void start() override;
  /// Show the sample admitted on \ref input.
  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context) override;
  /// Release every GPU resource and the display.
  void stop() override;

  /// Frames to display. Port name: \c "input".
  holoscan::Input<holoscan::schema::ImageT> input{"input"};

  /// Private implementation (defined in the operator's private sources); opaque to callers.
  struct Impl;

 private:
  friend struct Impl;

  std::string display_name_;
  std::uint32_t width_;
  std::uint32_t height_;
  std::uint32_t refresh_hz_;
  PresentMode present_mode_;
  std::unique_ptr<Impl> impl_;  ///< display and GPU state, alive between start() and stop()
};

}  // namespace holoscan::visualization
