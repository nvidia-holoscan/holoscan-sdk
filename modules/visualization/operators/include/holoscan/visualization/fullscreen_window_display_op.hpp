// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include <holoscan/visualization/holoscan_operator_fullscreen_window_display_export.h>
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

/// Show every image it receives in a fullscreen window on a desktop monitor.
///
/// The fullscreen sibling of \ref WindowDisplayOp and \ref DirectDisplayOp: one
/// \c Input<schema::ImageT>, no layers, no overlays. \c start() opens an undecorated window that
/// covers one monitor, optionally switching the monitor's video mode; every admitted frame is
/// then stretched to fill it. The desktop keeps running, so no display manager has to be stopped.
/// Pressing ESC (the window has no close button) or a window-manager close stops the session
/// cleanly, as if the application had requested a stop. \c stop() restores the monitor's
/// original video mode.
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
/// range. RGB and gray samples are sent to the window unchanged.
///
/// The Tensor must be CUDA device memory on the GPU that presents to the window; there is no
/// host upload path. A frame that cannot be shown (another encoding, host memory, an HDR color
/// space, inconsistent geometry) is logged once per distinct reason and dropped; the operator
/// keeps running.
///
/// GPU textures are created the first time a (encoding, width, height) combination arrives and are
/// kept until \c stop(), so returning to a combination already seen allocates nothing. A producer
/// that cycles through many sizes grows this cache without bound.
///
/// Each arriving sample drives one frame (\c OnEach), and window events are processed at the
/// same rate. A frame is dropped while the window is minimized (for example after the user
/// switches away from it) or when the swapchain cannot take it in time. Samples that arrive while
/// a present is blocked queue on the input, so connect the input edge as a depth-1 drop-oldest
/// mailbox to bound latency:
///
/// ```cpp
/// auto display = graph.op<FullscreenWindowDisplayOp>("display", "DP-2");
/// graph.add_flow(camera->frame, display->input,
///                holoscan::ConnectionOptions{.queue_policy = holoscan::QueuePolicy::kDropOldest,
///                                            .queue_depth = 1U});
/// ```
///
/// **G-SYNC and other variable refresh.** A fullscreen window is the path for variable refresh
/// rate (VRR) on a desktop: the window is undecorated, so the driver can flip it to the display
/// instead of compositing it. On NVIDIA X11, the panel then follows the rate frames arrive at
/// when all of these hold:
/// - The window is flipped, not composited (the driver's G-SYNC indicator reads \c FLIP). On
///   Ubuntu GNOME, turn off the AppIndicator extension's legacy tray.
/// - The G-SYNC panel is the only active output on the X screen.
/// - Frames arrive below the mode's refresh rate and above the panel's VRR floor.
/// - When \p display_name is not the primary output, the application exports
///   \c __GL_SYNC_DISPLAY_DEVICE=<display_name> before any Vulkan use in the process. The
///   operator never sets it (the driver reads it once, and setting it races other threads); it
///   logs a hint when it is missing.
///
/// See the Enable G-SYNC guide and the visualization module's DEVELOPER.md ("Fullscreen windows
/// and G-Sync/VRR").
///
/// Setup and backend errors, for example no window system, are reported as
/// \c holoscan::RuntimeError from \c start().
/// MissingEvidencePolicy::kWarn admits missing Tensor evidence with PORT_CONTRACT_RELAXED
/// through SDK 5.2. Explicit kReject, and the default from SDK 5.3, reject missing evidence.
/// Known incompatibilities reject under either policy; invalid frames still fail admission.
class HOLOSCAN_OPERATOR_FULLSCREEN_WINDOW_DISPLAY_EXPORT FullscreenWindowDisplayOp final
    : public holoscan::Operator<> {
 public:
  /// The three mode arguments select the monitor's video mode. With all of them 0 the monitor
  /// keeps its current mode. Set \p width and \p height together to switch resolution, and
  /// \p refresh_hz to switch refresh rate; the window system picks the closest mode it supports.
  /// Setting only one of \p width and \p height fails \c start() with \c kInvalidArgument.
  ///
  /// @param display_name Window-system monitor name, for example \c "DP-2" on X11, matched
  ///                     exactly. Empty selects the primary monitor; an unknown name logs the
  ///                     available monitors and falls back to the primary monitor.
  /// @param width        Video mode width in pixels; 0 keeps the current resolution.
  /// @param height       Video mode height in pixels; 0 keeps the current resolution.
  /// @param refresh_hz   Video mode refresh rate in Hz; 0 keeps the current rate.
  /// @param present_mode How frames reach the window. \ref PresentMode::kAuto uses
  ///                     \c kFIFOLatestReady when available, otherwise \c kFIFO. An unsupported
  ///                     tear-free request falls back the same way; an unsupported \c kMailbox or
  ///                     \c kImmediate request fails \c start() with \c kInvalidArgument.
  explicit FullscreenWindowDisplayOp(std::string display_name = "", std::uint32_t width = 0U,
                                     std::uint32_t height = 0U, std::uint32_t refresh_hz = 0U,
                                     PresentMode present_mode = PresentMode::kAuto);

  FullscreenWindowDisplayOp(const FullscreenWindowDisplayOp&) = delete;
  FullscreenWindowDisplayOp& operator=(const FullscreenWindowDisplayOp&) = delete;
  FullscreenWindowDisplayOp(FullscreenWindowDisplayOp&&) = delete;
  FullscreenWindowDisplayOp& operator=(FullscreenWindowDisplayOp&&) = delete;
  ~FullscreenWindowDisplayOp() override;

  /// @brief Return the monitor name captured at construction.
  [[nodiscard]] const std::string& display_name() const noexcept { return display_name_; }

  /// @brief Return the requested video mode width, 0 for the current one.
  [[nodiscard]] std::uint32_t width() const noexcept { return width_; }

  /// @brief Return the requested video mode height, 0 for the current one.
  [[nodiscard]] std::uint32_t height() const noexcept { return height_; }

  /// @brief Return the requested refresh rate in Hz, 0 for the current one.
  [[nodiscard]] std::uint32_t refresh_hz() const noexcept { return refresh_hz_; }

  /// @brief Return the present mode requested at construction.
  [[nodiscard]] PresentMode present_mode() const noexcept { return present_mode_; }

  /// Declare the \c "input" port.
  void setup(holoscan::OperatorSpec& spec) override;
  /// Return the temporal contract: \c OnEach on \ref input.
  [[nodiscard]] holoscan::Contract contract() const override;
  /// Open the fullscreen window and create the device, swapchain, and pipeline.
  void start() override;
  /// Process window events, then show the sample admitted on \ref input.
  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context) override;
  /// Release every GPU resource, close the window, and restore the monitor's video mode.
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
  std::unique_ptr<Impl> impl_;  ///< window and GPU state, alive between start() and stop()
};

}  // namespace holoscan::visualization
