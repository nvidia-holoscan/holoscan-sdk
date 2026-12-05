/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// image_display_example — frames shown full screen on an exclusively acquired display, with
// --window in a desktop window, with --fullscreen in a fullscreen window on a desktop monitor (the
// G-SYNC path), or with --imgui in a window under a Dear ImGui overlay.
//
//   CyclingSource --(schema::ImageT, CUDA, any of 8 encodings)-->
//       DirectDisplayOp | WindowDisplayOp | FullscreenWindowDisplayOp | ImGuiOp
//
// None of the operators takes a layer or format declaration: each reads every frame's encoding and
// size, keeps one GPU texture set per combination it has seen, and stretches the frame over the
// display or window. The source cycles through every accepted encoding at two sizes so both are
// visible; the ImGui overlay names the frame being shown.

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>
#include <utility>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/connection_options.hpp>
#include <holoscan/core/execution_plan.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/time/realtime_clock.hpp>
#include <holoscan/visualization/direct_display_op.hpp>
#include <holoscan/visualization/fullscreen_window_display_op.hpp>
#include <holoscan/visualization/imgui_op.hpp>
#include <holoscan/visualization/window_display_op.hpp>
#include <holoviz/imgui/ui.hpp>

#include "cycling_source.hpp"

namespace {

using holoscan::visualization::PresentMode;

constexpr std::uint32_t kWidth = 1280;
constexpr std::uint32_t kHeight = 720;

enum class Target : std::uint8_t {
  kDisplay,     // default: DirectDisplayOp on an exclusive display
  kWindow,      // --window: WindowDisplayOp
  kFullscreen,  // --fullscreen: FullscreenWindowDisplayOp
  kImGui,       // --imgui: ImGuiOp with the frame overlay below
};

struct Arguments {
  Target target{Target::kDisplay};
  std::string display_name;  // --display: DRM connector substring; empty = first free display
  std::string monitor_name;  // --fullscreen: window-system monitor name; empty = primary monitor
  // --width, --height, --hz: the mode. 0 = largest/fastest on a display, current on a monitor.
  std::uint32_t width{0};
  std::uint32_t height{0};
  std::uint32_t refresh_hz{0};
  PresentMode present_mode{PresentMode::kAuto};
  std::uint64_t seconds{0};        // --seconds: 0 runs until Ctrl-C
  std::uint64_t phase_seconds{2};  // --phase-seconds: time per (encoding, size) combination
  std::uint32_t fps{60};
  int device{0};  // CUDA device ordinal for the tensor pool
};

constexpr std::array<std::pair<std::string_view, PresentMode>, 6> kPresentModes{{
    {"auto", PresentMode::kAuto},
    {"fifo", PresentMode::kFIFO},
    {"fifo_latest_ready", PresentMode::kFIFOLatestReady},
    {"mailbox", PresentMode::kMailbox},
    {"immediate", PresentMode::kImmediate},
    {"fifo_relaxed", PresentMode::kFIFORelaxed},
}};

/// Parse the whole of @p text as a nonnegative decimal integer of type T.
template <typename T>
[[nodiscard]] bool parse_nonnegative(std::string_view text, T& value) noexcept {
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  return error == std::errc() && end == text.data() + text.size() && value >= T{0};
}

constexpr std::uint32_t kMaxFps = 1000U;
constexpr std::uint64_t kMaxSeconds = std::numeric_limits<std::uint64_t>::max() / kMaxFps;

void print_usage() {
  std::cerr << "usage: image_display_example"
               " [--window | --imgui | --display NAME | --fullscreen [MONITOR]]"
               " [--width W] [--height H] [--hz R] [--present-mode MODE]"
               " [--seconds N] [--phase-seconds N] [--fps N] [--device D]\n"
               "  MODE: auto, fifo, fifo_latest_ready, mailbox, immediate, fifo_relaxed\n";
}

[[nodiscard]] bool reject(std::string_view option, std::string_view text, std::string_view hint) {
  std::cerr << "invalid --" << option << " value: '" << text << "' (" << hint << ")\n";
  print_usage();
  return false;
}

[[nodiscard]] bool parse_arguments(int argc, char** argv, Arguments& out) {
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg{argv[i]};
    if (arg == "--window" || arg == "--imgui" || arg == "--fullscreen") {
      if (out.target != Target::kDisplay) {
        std::cerr << "--window, --imgui, and --fullscreen are mutually exclusive\n";
        print_usage();
        return false;
      }
      out.target = arg == "--window"  ? Target::kWindow
                   : arg == "--imgui" ? Target::kImGui
                                      : Target::kFullscreen;
      // --fullscreen takes an optional monitor name unless the next token is another option.
      if (out.target == Target::kFullscreen && i + 1 < argc &&
          std::string_view{argv[i + 1]}.substr(0, 2) != "--") {
        out.monitor_name = argv[++i];
      }
      continue;
    }
    if (i + 1 >= argc) {
      print_usage();
      return false;
    }
    const std::string_view text{argv[++i]};
    if (arg == "--display") {
      out.display_name = text;
    } else if (arg == "--width" || arg == "--height" || arg == "--hz") {
      std::uint32_t& value = arg == "--width"    ? out.width
                             : arg == "--height" ? out.height
                                                 : out.refresh_hz;
      if (!parse_nonnegative(text, value)) {
        return reject(arg.substr(2), text, "expected a nonnegative integer; 0 = largest/fastest");
      }
    } else if (arg == "--present-mode") {
      const auto* match = std::find_if(kPresentModes.begin(),
                                       kPresentModes.end(),
                                       [&](const auto& entry) { return entry.first == text; });
      if (match == kPresentModes.end()) {
        return reject("present-mode", text, "expected one of the MODE names below");
      }
      out.present_mode = match->second;
    } else if (arg == "--seconds") {
      if (!parse_nonnegative(text, out.seconds) || out.seconds > kMaxSeconds) {
        return reject("seconds", text, "expected a nonnegative integer");
      }
    } else if (arg == "--phase-seconds") {
      if (!parse_nonnegative(text, out.phase_seconds) || out.phase_seconds == 0U ||
          out.phase_seconds > kMaxSeconds) {
        return reject("phase-seconds", text, "expected a positive integer");
      }
    } else if (arg == "--fps") {
      if (!parse_nonnegative(text, out.fps) || out.fps == 0U || out.fps > kMaxFps) {
        return reject("fps", text, "expected 1..1000");
      }
    } else if (arg == "--device") {
      if (!parse_nonnegative(text, out.device)) {
        return reject("device", text, "expected a nonnegative CUDA device ordinal");
      }
    } else {
      print_usage();
      return false;
    }
  }
  if (out.target != Target::kDisplay && !out.display_name.empty()) {
    std::cerr << "--window, --imgui, and --fullscreen show a window; they cannot be combined with"
                 " --display\n";
    print_usage();
    return false;
  }
  if ((out.target == Target::kWindow || out.target == Target::kImGui) &&
      (out.width != 0U || out.height != 0U || out.refresh_hz != 0U)) {
    std::cerr << "--width, --height, and --hz select a mode for --display or --fullscreen\n";
    print_usage();
    return false;
  }
  if (out.target == Target::kFullscreen && (out.width == 0U) != (out.height == 0U)) {
    std::cerr << "--fullscreen needs both --width and --height, or neither to keep the monitor's"
                 " current resolution\n";
    print_usage();
    return false;
  }
  return true;
}

/// ImGuiOp's overlay: a small panel naming the frame being shown and the rate frames arrive at.
/// ImGuiOp calls it once per shown frame on its own thread, so the rate state needs no lock.
holoscan::visualization::ImGuiOp::OverlayCallback make_frame_overlay() {
  return [last = std::chrono::steady_clock::time_point{},
          fps = 0.0F](const holoscan::schema::ImageT& frame) mutable {
    const auto now = std::chrono::steady_clock::now();
    if (last != std::chrono::steady_clock::time_point{}) {
      const float seconds = std::chrono::duration<float>(now - last).count();
      if (seconds > 0.0F) {
        fps = 0.95F * fps + 0.05F / seconds;  // rolling average
      }
    }
    last = now;

    ImGui::SetNextWindowPos(ImVec2(16.0F, 16.0F), ImGuiCond_FirstUseEver);
    ImGui::Begin("Frame", nullptr, ImGuiWindowFlags_AlwaysAutoResize);
    ImGui::Text("encoding  %s", holoscan::schema::EnumNameImageEncoding(frame.encoding));
    ImGui::Text("size      %d x %d", frame.width, frame.height);
    ImGui::Text("rate      %.1f fps", fps);
    ImGui::End();
  };
}

}  // namespace

int main(int argc, char** argv) {
  Arguments arguments;
  if (!parse_arguments(argc, argv, arguments)) {
    return 1;
  }

  holoscan::Graph graph{"image-display-example"};
  const auto source = graph.op<image_display_example::CyclingSource>(
      "source",
      kWidth,
      kHeight,
      std::chrono::nanoseconds{1'000'000'000LL / arguments.fps},
      arguments.phase_seconds * arguments.fps,
      arguments.seconds * arguments.fps);
  // Depth-1 "latest frame" mailbox: a blocked present costs one stale frame, never a backlog.
  const holoscan::ConnectionOptions latest_frame{.queue_policy = holoscan::QueuePolicy::kDropOldest,
                                                 .queue_depth = 1U};
  // The whole configuration: where frames go, and how they reach it.
  // In a window, a 0 x 0 size selects the default window size; closing the window ends the run.
  // The WindowDisplayOp window keeps its size (resizable = false); the ImGuiOp window can resize.
  if (arguments.target == Target::kWindow) {
    const auto window = graph.op<holoscan::visualization::WindowDisplayOp>(
        "display", "image_display_example", 0U, 0U, /*resizable=*/false, arguments.present_mode);
    graph.add_flow(source->frame, window->input, latest_frame);
    graph.partition("display").add(window);
  } else if (arguments.target == Target::kFullscreen) {
    // Zeros keep the monitor's current video mode; ESC closes the window and ends the run.
    const auto display =
        graph.op<holoscan::visualization::FullscreenWindowDisplayOp>("display",
                                                                     arguments.monitor_name,
                                                                     arguments.width,
                                                                     arguments.height,
                                                                     arguments.refresh_hz,
                                                                     arguments.present_mode);
    graph.add_flow(source->frame, display->input, latest_frame);
    graph.partition("display").add(display);
  } else if (arguments.target == Target::kImGui) {
    const auto window = graph.op<holoscan::visualization::ImGuiOp>(
        "display", make_frame_overlay(), "image_display_example", 0U, 0U, arguments.present_mode);
    graph.add_flow(source->frame, window->input, latest_frame);
    graph.partition("display").add(window);
  } else {
    // Each mode value left at 0 selects the largest resolution or the fastest refresh rate.
    const auto display = graph.op<holoscan::visualization::DirectDisplayOp>("display",
                                                                            arguments.display_name,
                                                                            arguments.width,
                                                                            arguments.height,
                                                                            arguments.refresh_hz,
                                                                            arguments.present_mode);
    graph.add_flow(source->frame, display->input, latest_frame);
    graph.partition("display").add(display);
  }
  graph.auto_partition_remaining();
  graph.set_default_clock(graph.add_clock<holoscan::RealtimeClock>("clock"));

  // CUDA tensor pools must be placed explicitly; compile rejects an implicit device 0.
  holoscan::CompileOptions options;
  options.deployment.bind_tensor_output_device(
      holoscan::TensorOutputDevicePlacement{.operator_path = "source",
                                            .output_port = "frame",
                                            .device = holoscan::DeviceId{arguments.device}});

  const holoscan::ExecutionPlan plan = holoscan::compile(graph, std::move(options));
  if (!plan.ok()) {
    std::cerr << plan.json() << '\n';
    return 1;
  }

  // Blocking run: Ctrl-C requests a cooperative stop (nonzero status); with --seconds the source
  // completes after seconds * fps frames and run() returns zero.
  if (const int result = holoscan::run(plan); result != 0) {
    std::cerr << "image_display_example: run ended with status " << result << '\n';
    return 2;
  }
  std::cout << "image_display_example complete\n";
  return 0;
}
