// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// ImGuiOp::Impl: the WindowDisplayOp frame loop plus an ImGui overlay. Per shown frame, the image
// presenter calls prepare() (begin a renderer slot, run the user's callback through render_ui(),
// upload its draw data on the UI stream), record() (draw it over the frame inside the render
// scope), and submitted() (gate the slot's next reuse on that submit). The renderer's slot ring
// follows the holoviz::imgui::Renderer contract: tokens are keyed by frame counter, not by
// swapchain image.

#include "imgui_op/imgui_op_impl.hpp"

#include <chrono>
#include <cstdint>
#include <exception>
#include <optional>
#include <string>
#include <utility>

#include <fmt/format.h>

#include <holoscan/logger/logger.hpp>

#include "holoviz_op/error_translation.hpp"

namespace holoscan::visualization {

namespace {

constexpr const char* kWho = "ImGuiOp";

holoscan::Error holoviz_failure(const holoviz::Error& error, const char* what) {
  holoscan::Error translated = translate_error(error, what);
  HOLOSCAN_LOG_ERROR("{}: {}", kWho, translated.message);
  return translated;
}

}  // namespace

ImGuiOp::Impl::~Impl() {
  stop();
}

void ImGuiOp::Impl::start() {
  stop();  // a restart after stop() begins from a clean slate

  const holoviz::Extent2D size{op.width_ != 0U ? op.width_ : ImGuiOp::kDefaultWidth,
                               op.height_ != 0U ? op.height_ : ImGuiOp::kDefaultHeight};
  window_.start(holoviz::WindowDesc{.title = op.title_, .size = size, .resizable = true},
                op.present_mode_,
                kWho);
  if (!op.overlay_) {
    return;  // no overlay: shown like a resizable WindowDisplayOp
  }

  try {
    image_presenter::ImagePresenter& presenter = window_.presenter();
    auto stream = create_cuda_stream(presenter.cuda_context());
    if (!stream) {
      throw holoscan::RuntimeError{stream.error()};
    }
    ui_stream_ = *stream;
    // One slot more than swapchain images, so a slot is never reused while its frame can still
    // be in flight.
    const std::uint32_t frames_in_flight = presenter.image_count() + 1U;
    auto renderer = holoviz::imgui::create_renderer(presenter.device(),
                                                    {
                                                        .stream = ui_stream_,
                                                        .frames_in_flight = frames_in_flight,
                                                        .debug_name = kWho,
                                                    });
    if (!renderer) {
      throw_holoviz_error(renderer.error(), "imgui::create_renderer");
    }
    renderer_ = std::move(*renderer);
    if (auto installed = renderer_.install_input_callbacks(window_.window()); !installed) {
      throw_holoviz_error(installed.error(), "imgui::Renderer::install_input_callbacks");
    }
    slot_tokens_.assign(frames_in_flight, holoviz::SubmitSyncToken{});
    frame_counter_ = 0;
  } catch (...) {
    stop();
    throw;
  }
}

holoscan::expected<void, holoscan::Error> ImGuiOp::Impl::compute(
    holoscan::ExecutionContext& context) {
  auto proceed = window_.poll(context);
  if (!proceed) {
    return holoscan::make_unexpected(proceed.error());
  }
  if (!*proceed) {
    return {};
  }
  return window_.presenter().present(context, op.input, renderer_ ? this : nullptr);
}

holoscan::expected<std::optional<holoviz::ExternalSyncToken>, holoscan::Error>
ImGuiOp::Impl::prepare(const holoscan::schema::ImageT& frame, holoviz::Extent2D extent) {
  const auto slot = static_cast<std::uint32_t>(frame_counter_ % slot_tokens_.size());
  if (auto begun = renderer_.begin_frame(slot, slot_tokens_[slot]); !begun) {
    return holoscan::make_unexpected(
        holoviz_failure(begun.error(), "imgui::Renderer::begin_frame"));
  }

  // An exception must not unwind through HoloViz mid-frame: catch it here, let render_ui() finish
  // the ImGui frame, and fail the activation afterwards.
  std::exception_ptr callback_error;
  auto sync = renderer_.render_ui(extent, [&] {
    try {
      op.overlay_(frame);
    } catch (...) {
      callback_error = std::current_exception();
    }
  });
  if (callback_error) {
    abandoned();
    std::string what = "unknown exception";
    try {
      std::rethrow_exception(callback_error);
    } catch (const std::exception& e) {
      what = e.what();
    } catch (...) {
    }
    const holoscan::Error error{holoscan::ErrorCode::kFailure,
                                fmt::format("{}: the overlay callback threw: {}", kWho, what)};
    HOLOSCAN_LOG_ERROR(error.message);
    return holoscan::make_unexpected(error);
  }
  if (!sync) {
    abandoned();
    return holoscan::make_unexpected(holoviz_failure(sync.error(), "imgui::Renderer::render_ui"));
  }
  return std::optional<holoviz::ExternalSyncToken>{sync->upload_done};
}

holoscan::expected<void, holoscan::Error> ImGuiOp::Impl::record(holoviz::CommandList& commands,
                                                                holoviz::Extent2D extent) {
  if (auto drawn = renderer_.record_draws(commands, extent); !drawn) {
    return holoscan::make_unexpected(
        holoviz_failure(drawn.error(), "imgui::Renderer::record_draws"));
  }
  return {};
}

void ImGuiOp::Impl::submitted(holoviz::SubmitSyncToken token) {
  slot_tokens_[frame_counter_ % slot_tokens_.size()] = token;
  ++frame_counter_;
}

void ImGuiOp::Impl::abandoned() noexcept {
  if (auto cancelled = renderer_.cancel_frame(); !cancelled) {
    try {
      HOLOSCAN_LOG_ERROR(
          "{}: {}", kWho, translate_error(cancelled.error(), "cancel_frame").message);
    } catch (...) {
    }
  }
}

void ImGuiOp::Impl::release_renderer() noexcept {
  // The renderer's teardown drains its CUDA stream: run it in the device's context.
  CUcontext pushed = nullptr;
  if (CUcontext context = window_.presenter().cuda_context();
      context != nullptr && cuCtxPushCurrent(context) == CUDA_SUCCESS) {
    pushed = context;
  }
  try {
    if (auto uninstalled = renderer_.uninstall_input_callbacks(); !uninstalled) {
      HOLOSCAN_LOG_ERROR("{}: {}",
                         kWho,
                         translate_error(uninstalled.error(), "uninstall_input_callbacks").message);
    }
    if (auto destroyed = renderer_.destroy(teardown_timeout_); !destroyed) {
      HOLOSCAN_LOG_ERROR(
          "{}: {}", kWho, translate_error(destroyed.error(), "imgui::Renderer::destroy").message);
    }
    if (renderer_) {
      // destroy() timed out on uploads that never retired (one abandoned before any graphics
      // submit consumed it, so the device's idle wait did not cover it) and kept the renderer.
      // It borrows the presenter's device: drop it now, while the device is alive. Its
      // destructor quarantines what it cannot prove retired and poisons the device, whose
      // teardown in stop() then reports the leak.
      HOLOSCAN_LOG_ERROR(
          "{}: the ImGui renderer's uploads did not retire; quarantining its resources.", kWho);
      renderer_ = holoviz::imgui::Renderer{};
    }
    if (ui_stream_ != nullptr) {
      if (auto destroyed = destroy_cuda_stream(window_.presenter().cuda_context(), ui_stream_);
          !destroyed) {
        HOLOSCAN_LOG_ERROR("{}: {}", kWho, destroyed.error().message);
      }
    }
  } catch (...) {
  }
  if (pushed != nullptr) {
    CUcontext popped = nullptr;
    (void)cuCtxPopCurrent(&popped);
  }
  ui_stream_ = nullptr;
  slot_tokens_.clear();
}

void ImGuiOp::Impl::stop() noexcept {
  // The renderer draws on the presenter's device: let the device go idle, release the renderer,
  // then stop the presenter and close the window.
  if (renderer_ || ui_stream_ != nullptr) {
    window_.presenter().wait_idle();
    release_renderer();
  }
  window_.stop();
}

}  // namespace holoscan::visualization
