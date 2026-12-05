// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>

#include <holoscan/visualization/holoscan_operator_imgui_export.h>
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

/// Show every image it receives in an OS window, with a Dear ImGui overlay on top.
///
/// \ref WindowDisplayOp plus an overlay: one \c Input<schema::ImageT>, shown stretched over a
/// resizable window, and a user callback that builds ImGui UI over each shown frame. The window
/// forwards mouse and keyboard input to ImGui, so widgets are interactive. Closing the window
/// stops the session cleanly. Accepted encodings, per-frame format detection, the texture cache
/// and frame dropping are those of \ref WindowDisplayOp.
///
/// The callback calls \c ImGui:: functions directly. To do so, the application includes
/// \c <holoviz/imgui/ui.hpp>, which declares the Dear ImGui API bundled with HoloViz, and links
/// \c holoscan::visualization::holoviz, which exports it:
///
/// ```cpp
/// auto window = graph.op<ImGuiOp>("window", [](const holoscan::schema::ImageT& frame) {
///   ImGui::Begin("Frame");
///   ImGui::Text("%d x %d", frame.width, frame.height);
///   ImGui::End();
/// });
/// ```
///
/// The callback runs on the operator's thread inside \c compute(), once per frame that is shown,
/// with the operator's ImGui context current; a dropped frame does not call it. State it shares
/// with other threads needs its own synchronization. The callback runs serialized with every
/// other ImGuiOp's callback and with window event handling in the process, so it must not block
/// on another operator or thread, and it must not open, close, or poll windows. An exception
/// thrown by the callback is
/// caught, the frame is dropped, and \c compute() fails with \c kFailure. An empty callback
/// shows frames without an overlay.
///
/// ImGuiOp is C++ only: its callback cannot be passed through the authoring registry, so it has
/// no registry row and no Python facade.
/// MissingEvidencePolicy::kWarn admits missing Tensor evidence with PORT_CONTRACT_RELAXED
/// through SDK 5.2. Explicit kReject, and the default from SDK 5.3, reject missing evidence.
/// Known incompatibilities reject under either policy; invalid frames still fail admission.
class HOLOSCAN_OPERATOR_IMGUI_EXPORT ImGuiOp final : public holoscan::Operator<> {
 public:
  /// Builds the overlay for \p frame with \c ImGui:: calls.
  using OverlayCallback = std::function<void(const holoscan::schema::ImageT& frame)>;

  /// Window width used when the constructor's \p width is zero.
  static constexpr std::uint32_t kDefaultWidth = 1280U;
  /// Window height used when the constructor's \p height is zero.
  static constexpr std::uint32_t kDefaultHeight = 720U;

  /// @param overlay      Overlay builder called once per shown frame; empty for no overlay.
  /// @param title        Window title.
  /// @param width        Initial window width in pixels; 0 selects \ref kDefaultWidth.
  /// @param height       Initial window height in pixels; 0 selects \ref kDefaultHeight.
  /// @param present_mode How frames reach the window, as for \ref WindowDisplayOp.
  explicit ImGuiOp(OverlayCallback overlay = {}, std::string title = "Holoscan",
                   std::uint32_t width = 0U, std::uint32_t height = 0U,
                   PresentMode present_mode = PresentMode::kAuto);

  ImGuiOp(const ImGuiOp&) = delete;
  ImGuiOp& operator=(const ImGuiOp&) = delete;
  ImGuiOp(ImGuiOp&&) = delete;
  ImGuiOp& operator=(ImGuiOp&&) = delete;
  ~ImGuiOp() override;

  /// @brief Return whether an overlay callback was given.
  [[nodiscard]] bool has_overlay() const noexcept { return static_cast<bool>(overlay_); }

  /// @brief Return the window title captured at construction.
  [[nodiscard]] const std::string& title() const noexcept { return title_; }

  /// @brief Return the requested initial width, 0 for \ref kDefaultWidth.
  [[nodiscard]] std::uint32_t width() const noexcept { return width_; }

  /// @brief Return the requested initial height, 0 for \ref kDefaultHeight.
  [[nodiscard]] std::uint32_t height() const noexcept { return height_; }

  /// @brief Return the present mode requested at construction.
  [[nodiscard]] PresentMode present_mode() const noexcept { return present_mode_; }

  /// Declare the \c "input" port.
  void setup(holoscan::OperatorSpec& spec) override;
  /// Return the temporal contract: \c OnEach on \ref input.
  [[nodiscard]] holoscan::Contract contract() const override;
  /// Open the window and create the device, swapchain, pipeline and ImGui renderer.
  void start() override;
  /// Process window events, then show the sample admitted on \ref input with the overlay.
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

  OverlayCallback overlay_;
  std::string title_;
  std::uint32_t width_;
  std::uint32_t height_;
  PresentMode present_mode_;
  std::unique_ptr<Impl> impl_;  ///< window, GPU and ImGui state, alive between start() and stop()
};

}  // namespace holoscan::visualization
