// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// compositor_example — alpha-blend N animated layers in CUDA with CompositorOp and show the result.
//
//   LayerSource --layer_0 (opaque background)--> CompositorOp --(ImageT RGBA8)--> WindowDisplayOp
//               --layer_1 (translucent discs)-->   input_0      "output"       (or DirectDisplayOp
//               --layer_2 (HUD band, border)--->   input_1                       with --display)
//               --layer_3.. (faint stripes)---->   ...
//
// Every layer is an RGBA8 CUDA image with straight alpha, published with one capture time.
// CompositorOp fires once per layer_0 frame and draws the freshest sample of every other layer on
// top (holding a layer's last sample when a slower producer has nothing new). CompositorOp reads
// each layer once per pixel and writes the blended frame once. WindowDisplayOp only presents it in
// a window or, with --display, DirectDisplayOp presents it directly on a display no compositor
// owns. With --headless a frame counter replaces the display, so the pipeline runs without one.

#include <atomic>
#include <charconv>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/connection_options.hpp>
#include <holoscan/core/execution_plan.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/time/realtime_clock.hpp>
#include <holoscan/visualization/compositor_op.hpp>
#include <holoscan/visualization/direct_display_op.hpp>
#include <holoscan/visualization/window_display_op.hpp>

#include "layer_source.hpp"

namespace {

using namespace std::chrono_literals;
namespace viz = holoscan::visualization;

constexpr std::uint32_t kWidth = 1280;
constexpr std::uint32_t kHeight = 720;

struct Arguments {
  std::size_t layers{3};
  std::chrono::seconds run_for{0};  // zero: run until Ctrl-C, the window closes, or --frames
  std::uint64_t frames{0};          // zero: no frame limit
  std::uint32_t fps{60};
  int device{0};
  bool headless{false};
  bool exclusive_display{false};  // --display: present without a window system (Linux DRM)
  // --display: case-sensitive substring of the DRM connector name, e.g. "DP-2" (empty = the first
  // display no compositor owns). `holoviz_direct_display --list` prints the names.
  std::string display_name;
};

static std::atomic<bool> g_stop_requested{false};
static std::atomic<std::uint64_t> g_frames_counted{0};

void on_signal(int) {
  g_stop_requested.store(true, std::memory_order_relaxed);
}

/// Counts composited frames in --headless mode, in place of the display.
class FrameCounter final : public holoscan::Operator<> {
 public:
  void setup(holoscan::OperatorSpec& spec) override { spec.input(frames, "frames"); }

  [[nodiscard]] holoscan::Contract contract() const override {
    holoscan::Contract result;
    result.trigger(holoscan::OnEach{frames});
    return result;
  }

  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext&) override {
    g_frames_counted.fetch_add(1, std::memory_order_relaxed);
    return {};
  }

  holoscan::Input<holoscan::schema::ImageT> frames;
};

/// Parse the whole of @p text as a decimal integer of type T in [minimum, maximum].
template <typename T>
[[nodiscard]] bool parse_in_range(std::string_view text, T minimum, T maximum, T& value) noexcept {
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  return error == std::errc() && end == text.data() + text.size() && value >= minimum &&
         value <= maximum;
}

void print_usage() {
  std::cerr << "usage: compositor_example [--layers N] [--seconds N] [--frames N] [--fps N]"
               " [--device D] [--headless | --display [NAME]]\n";
}

[[nodiscard]] bool reject(std::string_view option, std::string_view text, std::string_view hint) {
  std::cerr << "invalid --" << option << " value: '" << text << "' (" << hint << ")\n";
  print_usage();
  return false;
}

[[nodiscard]] bool parse_arguments(int argc, char** argv, Arguments& out) {
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg{argv[i]};
    const bool has_value = i + 1 < argc;
    if (arg == "--headless") {
      out.headless = true;
    } else if (arg == "--layers" && has_value) {
      const std::string_view text{argv[++i]};
      if (!parse_in_range(text, std::size_t{1}, viz::CompositorOp::kMaxInputs, out.layers)) {
        return reject("layers", text, "expected 1..32");
      }
    } else if (arg == "--seconds" && has_value) {
      const std::string_view text{argv[++i]};
      std::int64_t value{};
      // A day bounds the deadline arithmetic in main().
      if (!parse_in_range(text, std::int64_t{0}, std::int64_t{86'400}, value)) {
        return reject("seconds", text, "expected 0..86400");
      }
      out.run_for = std::chrono::seconds{value};
    } else if (arg == "--frames" && has_value) {
      const std::string_view text{argv[++i]};
      if (!parse_in_range(text, std::uint64_t{0}, UINT64_MAX, out.frames)) {
        return reject("frames", text, "expected a nonnegative integer");
      }
    } else if (arg == "--fps" && has_value) {
      const std::string_view text{argv[++i]};
      if (!parse_in_range(text, std::uint32_t{1}, std::uint32_t{1000}, out.fps)) {
        return reject("fps", text, "expected 1..1000");
      }
    } else if (arg == "--device" && has_value) {
      const std::string_view text{argv[++i]};
      if (!parse_in_range(text, 0, 1023, out.device)) {
        return reject("device", text, "expected a CUDA device ordinal");
      }
    } else if (arg == "--display") {
      out.exclusive_display = true;
      out.display_name.clear();
      // An optional display name follows unless the next token is another option.
      if (has_value && std::string_view{argv[i + 1]}.substr(0, 2) != "--") {
        out.display_name = argv[++i];
      }
    } else {
      print_usage();
      return false;
    }
  }
  if (out.exclusive_display && out.headless) {
    std::cerr << "--display and --headless are mutually exclusive\n";
    return false;
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  Arguments arguments;
  if (!parse_arguments(argc, argv, arguments)) {
    return 1;
  }
  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);

  holoscan::Graph graph{"compositor-example"};
  const auto source = graph.op<compositor_example::LayerSource>(
      "source",
      arguments.layers,
      kWidth,
      kHeight,
      std::chrono::nanoseconds{1'000'000'000LL / arguments.fps},
      arguments.frames);
  // The whole configuration: how many layers. layer_0 drives the compositor; every other layer
  // contributes its freshest sample within the default 100 ms max_input_age.
  const auto compositor = graph.op<viz::CompositorOp>("compositor", arguments.layers);

  // Depth-1 "latest frame" mailbox: a stalled consumer costs one stale frame and never
  // backpressures its producer. Side-layer edges must use it, since only this edge shape leaves
  // room for the sample CompositorOp holds; the layer_0 edge stays plain so every frame is
  // composited.
  const holoscan::ConnectionOptions mailbox{.queue_policy = holoscan::QueuePolicy::kDropOldest,
                                            .queue_depth = 1U};
  graph.add_flow(source->layers[0], compositor->input(0));
  for (std::size_t index = 1; index < arguments.layers; ++index) {
    graph.add_flow(source->layers[index], compositor->input(index), mailbox);
  }

  if (arguments.headless) {
    // A plain edge: the counter keeps up, so it sees every composited frame.
    const auto counter = graph.op<FrameCounter>("counter");
    graph.add_flow(compositor->output, counter->frames);
  } else if (arguments.exclusive_display) {
    // The display runs at its largest resolution and fastest refresh, so a modeset may occur. There
    // is no window, so the run ends with Ctrl-C, --seconds, or --frames.
    const auto display = graph.op<viz::DirectDisplayOp>("display", arguments.display_name);
    graph.add_flow(compositor->output, display->input, mailbox);
    // The display presents on its own partition (thread).
    graph.partition("display").add(display);
    graph.auto_partition_remaining();
  } else {
    // A fixed-size window; closing it requests a stop.
    const auto display =
        graph.op<viz::WindowDisplayOp>("display", "compositor_example", kWidth, kHeight);
    graph.add_flow(compositor->output, display->input, mailbox);
    graph.partition("display").add(display);
    graph.auto_partition_remaining();
  }
  graph.set_default_clock(graph.add_clock<holoscan::RealtimeClock>("clock"));

  // CUDA tensor pools must be placed explicitly: every layer and the composite.
  holoscan::CompileOptions options;
  const holoscan::DeviceId device{arguments.device};
  for (std::size_t index = 0; index < arguments.layers; ++index) {
    options.deployment.bind_tensor_output_device(
        holoscan::TensorOutputDevicePlacement{.operator_path = "source",
                                              .output_port = "layer_" + std::to_string(index),
                                              .device = device});
  }
  options.deployment.bind_tensor_output_device(holoscan::TensorOutputDevicePlacement{
      .operator_path = "compositor", .output_port = "output", .device = device});

  const holoscan::ExecutionPlan plan = holoscan::compile(graph, std::move(options));
  if (!plan.ok()) {
    std::cerr << plan.json() << '\n';
    return 1;
  }

  holoscan::RunSession session = holoscan::run_async(plan);
  const auto deadline = std::chrono::steady_clock::now() + arguments.run_for;
  while (session.termination() == holoscan::RunTermination::kRunning) {
    if (g_stop_requested.load(std::memory_order_relaxed) ||
        (arguments.run_for.count() > 0 && std::chrono::steady_clock::now() >= deadline)) {
      session.request_stop();
      break;
    }
    std::this_thread::sleep_for(20ms);
  }
  session.wait();

  for (const auto& diagnostic : session.diagnostics()) {
    std::cerr << "diagnostic: " << diagnostic.token << " vertex=" << diagnostic.source.vertex.value
              << '\n';
  }
  const holoscan::RunTermination termination = session.termination();
  const bool ended_well = termination == holoscan::RunTermination::kStopped ||
                          termination == holoscan::RunTermination::kCompleted;
  if (!ended_well || !session.diagnostics().empty()) {
    std::cerr << "compositor_example failed: termination=" << static_cast<int>(termination)
              << " diagnostics=" << session.diagnostics().size() << '\n';
    return 2;
  }
  if (arguments.headless) {
    std::cout << "composited " << g_frames_counted.load() << " frames of " << arguments.layers
              << " layers\n";
  }
  std::cout << "compositor_example complete\n";
  return 0;
}
