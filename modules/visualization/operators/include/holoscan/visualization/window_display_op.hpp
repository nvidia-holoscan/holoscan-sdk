// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include <holoscan/visualization/holoscan_operator_window_display_export.h>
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

/// Show every image it receives in an OS window.
///
/// The windowed sibling of \ref DirectDisplayOp: one \c Input<schema::ImageT>, no layers, no
/// overlays. \c start() opens a window, fixed-size unless the constructor's \p resizable is true;
/// every admitted frame is then stretched to fill the window's current size. Closing the window
/// stops the session cleanly, as if the application had requested a stop.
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
/// same rate. A frame is dropped while the window is minimized or being resized (resizable windows
/// only), or when the
/// swapchain cannot take it in time. Samples that arrive while a present is blocked queue on the
/// input, so connect the input edge as a depth-1 drop-oldest mailbox to bound latency:
///
/// ```cpp
/// auto window = graph.op<WindowDisplayOp>("window", "Camera");
/// graph.add_flow(camera->frame, window->input,
///                holoscan::ConnectionOptions{.queue_policy = holoscan::QueuePolicy::kDropOldest,
///                                            .queue_depth = 1U});
/// ```
///
/// Setup and backend errors, for example no window system, are reported as
/// \c holoscan::RuntimeError from \c start().
/// MissingEvidencePolicy::kWarn admits missing Tensor evidence with PORT_CONTRACT_RELAXED
/// through SDK 5.2. Explicit kReject, and the default from SDK 5.3, reject missing evidence.
/// Known incompatibilities reject under either policy; invalid frames still fail admission.
class HOLOSCAN_OPERATOR_WINDOW_DISPLAY_EXPORT WindowDisplayOp final : public holoscan::Operator<> {
 public:
  /// Window width used when the constructor's \p width is zero.
  static constexpr std::uint32_t kDefaultWidth = 1280U;
  /// Window height used when the constructor's \p height is zero.
  static constexpr std::uint32_t kDefaultHeight = 720U;

  /// @param title        Window title.
  /// @param width        Initial window width in pixels; 0 selects \ref kDefaultWidth.
  /// @param height       Initial window height in pixels; 0 selects \ref kDefaultHeight.
  /// @param resizable    Whether the user can resize the window. False keeps the window at its
  ///                     initial size.
  /// @param present_mode How frames reach the window. \ref PresentMode::kAuto uses
  ///                     \c kFIFOLatestReady when available, otherwise \c kFIFO. An unsupported
  ///                     tear-free request falls back the same way; an unsupported \c kMailbox or
  ///                     \c kImmediate request fails \c start() with \c kInvalidArgument.
  explicit WindowDisplayOp(std::string title = "Holoscan", std::uint32_t width = 0U,
                           std::uint32_t height = 0U, bool resizable = false,
                           PresentMode present_mode = PresentMode::kAuto);

  WindowDisplayOp(const WindowDisplayOp&) = delete;
  WindowDisplayOp& operator=(const WindowDisplayOp&) = delete;
  WindowDisplayOp(WindowDisplayOp&&) = delete;
  WindowDisplayOp& operator=(WindowDisplayOp&&) = delete;
  ~WindowDisplayOp() override;

  /// @brief Return the window title captured at construction.
  [[nodiscard]] const std::string& title() const noexcept { return title_; }

  /// @brief Return the requested initial width, 0 for \ref kDefaultWidth.
  [[nodiscard]] std::uint32_t width() const noexcept { return width_; }

  /// @brief Return the requested initial height, 0 for \ref kDefaultHeight.
  [[nodiscard]] std::uint32_t height() const noexcept { return height_; }

  /// @brief Return whether the user can resize the window.
  [[nodiscard]] bool resizable() const noexcept { return resizable_; }

  /// @brief Return the present mode requested at construction.
  [[nodiscard]] PresentMode present_mode() const noexcept { return present_mode_; }

  /// Declare the \c "input" port.
  void setup(holoscan::OperatorSpec& spec) override;
  /// Return the temporal contract: \c OnEach on \ref input.
  [[nodiscard]] holoscan::Contract contract() const override;
  /// Open the window and create the device, swapchain, and pipeline.
  void start() override;
  /// Process window events, then show the sample admitted on \ref input.
  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context) override;
  /// Release every GPU resource and close the window.
  void stop() override;

  /// Frames to display. Port name: \c "input".
  holoscan::Input<holoscan::schema::ImageT> input{"input"};

  /// Private implementation (defined in the operator's private sources); opaque to callers.
  struct Impl;

 private:
  friend struct Impl;

  std::string title_;
  std::uint32_t width_;
  std::uint32_t height_;
  bool resizable_;
  PresentMode present_mode_;
  std::unique_ptr<Impl> impl_;  ///< window and GPU state, alive between start() and stop()
};

}  // namespace holoscan::visualization
