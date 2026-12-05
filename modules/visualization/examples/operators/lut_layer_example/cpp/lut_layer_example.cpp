/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// lut_layer_example — a label mask colorized by a HolovizOp LUT layer over a grayscale image.
//
//   SceneSource --(schema::ImageT, MONO8, host uint8 {H, W})--> HolovizOp layer "scene"  (image)
//               --(Tensor, CUDA uint8 {H, W} label mask)-----> HolovizOp layer "labels" (LUT)
//
// SceneSource renders three moving shapes: a disc that circles the center, a bar that slides
// left and right, and a ring that pulses. It publishes each frame twice. The "scene" output is a
// grayscale image of the shapes. The "labels" output is a segmentation-style mask in CUDA device
// memory: 0 for background and 1, 2, or 3 for the disc, the bar, and the ring. The LUT layer maps
// each label to a palette color, draws label 0 as transparent, and blends the colors over the
// image at the layer opacity.

#include <cuda_runtime_api.h>

#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/connection_options.hpp>
#include <holoscan/core/execution_plan.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/payload_options.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/schema_identity.hpp>
#include <holoscan/core/tensor_contract.hpp>
#include <holoscan/core/tensor_output_loan.hpp>
#include <holoscan/time/realtime_clock.hpp>
#include <holoscan/visualization/holoviz_op.hpp>

namespace {

namespace viz = holoscan::visualization;

constexpr std::uint32_t kWidth = 320;
constexpr std::uint32_t kHeight = 240;
constexpr std::uint32_t kWindowWidth = 960;
constexpr std::uint32_t kWindowHeight = 720;
constexpr std::size_t kPixels = static_cast<std::size_t>(kWidth) * kHeight;
constexpr float kPi = 3.14159265F;

/// Labels of the mask. Each value indexes the LUT layer's palette.
enum Label : std::uint8_t { kBackground = 0, kDisc = 1, kBar = 2, kRing = 3 };

/// Label of pixel (x, y) in frame @p frame_index. Where shapes overlap, the disc covers the bar,
/// and the bar covers the ring.
[[nodiscard]] std::uint8_t label_at(std::uint32_t x, std::uint32_t y, std::uint64_t frame_index) {
  const float phase = static_cast<float>(frame_index % 600U) / 600.0F * 2.0F * kPi;
  const float px = static_cast<float>(x) + 0.5F;
  const float py = static_cast<float>(y) + 0.5F;
  constexpr float kCenterX = kWidth / 2.0F;
  constexpr float kCenterY = kHeight / 2.0F;

  const float disc_dx = px - (kCenterX + 0.3F * kWidth * std::cos(phase));
  const float disc_dy = py - (kCenterY + 0.3F * kHeight * std::sin(phase));
  constexpr float kDiscRadius = 0.12F * kHeight;
  if (disc_dx * disc_dx + disc_dy * disc_dy <= kDiscRadius * kDiscRadius) {
    return kDisc;
  }

  const float bar_x = kCenterX + 0.35F * kWidth * std::sin(2.0F * phase);
  if (std::abs(px - bar_x) <= 0.05F * kWidth && std::abs(py - kCenterY) <= 0.3F * kHeight) {
    return kBar;
  }

  const float ring_radius = 0.2F * kHeight * (1.0F + 0.2F * std::sin(3.0F * phase));
  const float center_distance = std::hypot(px - kCenterX, py - kCenterY);
  if (std::abs(center_distance - ring_radius) <= 0.04F * kHeight) {
    return kRing;
  }
  return kBackground;
}

/// Gray level of pixel (x, y) with label @p label: a dark vertical gradient behind the shapes, and
/// one brighter level for each shape.
[[nodiscard]] std::uint8_t gray_at(std::uint32_t y, std::uint8_t label) {
  constexpr std::array<std::uint32_t, 4> kShapeLevel{0U, 200U, 160U, 120U};
  if (label != kBackground) {
    return static_cast<std::uint8_t>(kShapeLevel[label]);
  }
  return static_cast<std::uint8_t>(30U + 50U * y / kHeight);
}

/// Clock-driven source of a grayscale scene (host) and its label mask (CUDA device memory).
class SceneSource final : public holoscan::Operator<> {
 public:
  SceneSource(std::chrono::nanoseconds period, std::uint64_t frame_limit)
      : period_(period), frame_limit_(frame_limit), labels_host_(kPixels) {}

  void setup(holoscan::OperatorSpec& spec) override {
    spec.output(scene, "scene")
        .produces_tensor(holoscan::TensorOutputSpec{
            .representation = {.memory_kind = holoscan::MemoryKind::kHost,
                               .dtype = DLDataType{kDLUInt, 8U, 1U},
                               .rank = 2U},
            .bounds = holoscan::tensor_bounds(kPixels),
            .storage = holoscan::TensorOutputStorage::kRuntimePool,
        })
        .payload_options(holoscan::PayloadOptions{
            .schema = holoscan::schema_identity<holoscan::schema::ImageT>(),
        });
    // A LUT layer reads its index tensor from CUDA device or managed memory.
    spec.output(labels, "labels")
        .produces_tensor(holoscan::TensorOutputSpec{
            .representation = {.memory_kind = holoscan::MemoryKind::kCudaDevice,
                               .dtype = DLDataType{kDLUInt, 8U, 1U},
                               .rank = 2U},
            .bounds = holoscan::tensor_bounds(kPixels),
            .storage = holoscan::TensorOutputStorage::kRuntimePool,
        });
  }

  [[nodiscard]] holoscan::Contract contract() const override {
    holoscan::Contract result;
    result.trigger(holoscan::OnClock{.period = period_});
    if (frame_limit_ != 0U) {
      result.complete_after(holoscan::ComputeCalls{.limit = frame_limit_});
    }
    return result;
  }

  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context) override {
    const std::uint64_t index = frame_index_++;
    for (std::uint32_t y = 0; y < kHeight; ++y) {
      for (std::uint32_t x = 0; x < kWidth; ++x) {
        labels_host_[static_cast<std::size_t>(y) * kWidth + x] = label_at(x, y, index);
      }
    }
    if (auto emitted = emit_labels(context); !emitted) {
      return emitted;
    }
    return emit_scene(context);
  }

  holoscan::Output<holoscan::schema::ImageT> scene;
  holoscan::Output<holoscan::Tensor> labels;

 private:
  /// Copy the host label mask into a CUDA tensor loan on the activation stream and emit it.
  [[nodiscard]] holoscan::expected<void, holoscan::Error> emit_labels(
      holoscan::ExecutionContext& context) {
    const std::array<std::int64_t, 2> shape{kHeight, kWidth};
    auto loan = labels.allocate_tensor(
        holoscan::TensorLoanRequest{.shape = shape, .dtype = DLDataType{kDLUInt, 8U, 1U}});
    if (!loan) {
      return holoscan::make_unexpected(std::move(loan).error());
    }
    {
      auto writer = loan->write(context.cuda_stream());
      if (!writer) {
        return holoscan::make_unexpected(std::move(writer).error());
      }
      // A copy from pageable host memory returns only after CUDA has staged the source bytes, so
      // the next frame can refill labels_host_.
      const cudaError_t error = cudaMemcpyAsync(writer->data(),
                                                labels_host_.data(),
                                                labels_host_.size(),
                                                cudaMemcpyHostToDevice,
                                                context.cuda_stream().get());
      if (error != cudaSuccess) {
        return holoscan::make_unexpected(
            holoscan::Error{holoscan::ErrorCode::kFailure, cudaGetErrorString(error)});
      }
      auto committed = std::move(*writer).commit();
      if (!committed) {
        return holoscan::make_unexpected(std::move(committed).error());
      }
    }
    return labels.emit(std::move(*loan),
                       holoscan::EmitOptions{.capture_time = context.activation_time()});
  }

  /// Render the grayscale scene from the label mask into a host image loan and emit it.
  [[nodiscard]] holoscan::expected<void, holoscan::Error> emit_scene(
      holoscan::ExecutionContext& context) {
    const std::array<std::int64_t, 2> shape{kHeight, kWidth};
    auto loan = scene.allocate_tensor(
        holoscan::TensorLoanRequest{.shape = shape, .dtype = DLDataType{kDLUInt, 8U, 1U}});
    if (!loan) {
      return holoscan::make_unexpected(std::move(loan).error());
    }
    auto committed = loan->write_host_and_commit([this](
                                                     const holoscan::TensorOutputWriteGuard& writer)
                                                     -> holoscan::expected<void, holoscan::Error> {
      auto* dst = static_cast<std::uint8_t*>(writer.data());
      if (dst == nullptr || writer.byte_size() < kPixels) {
        return holoscan::make_unexpected(holoscan::Error{holoscan::ErrorCode::kInvalidArgument});
      }
      for (std::uint32_t y = 0; y < kHeight; ++y) {
        for (std::uint32_t x = 0; x < kWidth; ++x) {
          const std::size_t pixel = static_cast<std::size_t>(y) * kWidth + x;
          dst[pixel] = gray_at(y, labels_host_[pixel]);
        }
      }
      return {};
    });
    if (!committed) {
      return holoscan::make_unexpected(std::move(committed).error());
    }
    // emit_tensor() takes the Tensor from the loan; only the wire fields are set here.
    holoscan::schema::ImageT descriptor{};
    descriptor.height = static_cast<std::int32_t>(kHeight);
    descriptor.width = static_cast<std::int32_t>(kWidth);
    descriptor.encoding = holoscan::schema::ImageEncoding_MONO8;
    descriptor.color_space = holoscan::schema::ColorSpace_UNSPECIFIED;
    return scene.emit_tensor(std::move(*loan),
                             descriptor,
                             holoscan::EmitOptions{.capture_time = context.activation_time()});
  }

  std::chrono::nanoseconds period_;
  std::uint64_t frame_limit_;
  std::uint64_t frame_index_ = 0;
  std::vector<std::uint8_t> labels_host_;
};

struct Arguments {
  std::uint64_t seconds{0};  // --seconds: frames = seconds * fps (0: run until Ctrl-C)
  std::uint32_t fps{30};
  float opacity{0.5F};
  int device{0};
};

constexpr std::uint32_t kMaxFps = 1000U;
constexpr std::uint64_t kMaxSeconds = std::numeric_limits<std::uint64_t>::max() / kMaxFps;

void print_usage() {
  std::cerr << "usage: lut_layer_example [--seconds N] [--fps N] [--opacity A] [--device D]\n";
}

/// Parse the whole of @p text as a value of type T; rejects empty input and trailing text.
template <typename T>
[[nodiscard]] bool parse_whole(std::string_view text, T& value) noexcept {
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  return error == std::errc() && end == text.data() + text.size();
}

// Keep the command-line option dispatch together so accepted syntax and rejection paths can be
// compared.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
[[nodiscard]] bool parse_arguments(int argc, char** argv, Arguments& out) {
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg{argv[i]};
    if (i + 1 >= argc) {
      print_usage();
      return false;
    }
    const std::string_view text{argv[++i]};
    if (arg == "--seconds") {
      std::uint64_t value{};
      if (!parse_whole(text, value) || value > kMaxSeconds) {
        std::cerr << "invalid --seconds value: '" << text << "' (expected a nonnegative integer)\n";
        print_usage();
        return false;
      }
      out.seconds = value;
    } else if (arg == "--fps") {
      std::uint32_t value{};
      if (!parse_whole(text, value) || value == 0 || value > kMaxFps) {
        std::cerr << "invalid --fps value: '" << text << "' (expected 1..1000)\n";
        print_usage();
        return false;
      }
      out.fps = value;
    } else if (arg == "--opacity") {
      float value{};
      if (!parse_whole(text, value) || !(value >= 0.0F && value <= 1.0F)) {
        std::cerr << "invalid --opacity value: '" << text << "' (expected a number in [0, 1])\n";
        print_usage();
        return false;
      }
      out.opacity = value;
    } else if (arg == "--device") {
      int value{};
      if (!parse_whole(text, value) || value < 0) {
        std::cerr << "invalid --device value: '" << text
                  << "' (expected a nonnegative CUDA device ordinal)\n";
        print_usage();
        return false;
      }
      out.device = value;
    } else {
      print_usage();
      return false;
    }
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  Arguments arguments;
  if (!parse_arguments(argc, argv, arguments)) {
    return 1;
  }

  holoscan::Graph graph{"lut-layer-example"};
  const auto source =
      graph.op<SceneSource>("source",
                            std::chrono::nanoseconds{1'000'000'000LL / arguments.fps},
                            arguments.seconds * arguments.fps);

  // Layers draw in declaration order, so the LUT layer composites over the image layer.
  viz::LayerStack stack;
  const viz::ImageLayerHandle scene = stack.add_image_layer(
      "scene",
      viz::ImageLayerDesc{
          .format = viz::ImageFormat::kR8Unorm, .max_width = kWidth, .max_height = kHeight});
  // One straight RGBA color per label. Label 0 is fully transparent, so the image shows through
  // the background; the layer opacity scales the alpha of every entry.
  const viz::TensorLayerHandle labels =
      stack.add_lut_layer("labels",
                          viz::LUTLayerDesc{
                              .max_width = kWidth,
                              .max_height = kHeight,
                              .color_lut = {{0.0F, 0.0F, 0.0F, 0.0F},    // kBackground
                                            {1.0F, 0.35F, 0.2F, 1.0F},   // kDisc
                                            {0.2F, 0.9F, 0.3F, 1.0F},    // kBar
                                            {0.25F, 0.5F, 1.0F, 1.0F}},  // kRing
                              .opacity = arguments.opacity,
                          });

  const auto viz_op = graph.op<viz::HolovizOp>(
      "holoviz",
      std::move(stack),
      viz::WindowSinkDesc{
          .title = "lut_layer_example", .width = kWindowWidth, .height = kWindowHeight},
      viz::HolovizOpOptions{.trigger = viz::LayerTrigger{labels}});

  // Depth-1 "latest frame" mailboxes never backpressure the source while the window starts up.
  const holoscan::ConnectionOptions mailbox{.queue_policy = holoscan::QueuePolicy::kDropOldest,
                                            .queue_depth = 1U};
  graph.add_flow(source->scene, viz_op->image_layer_input(scene), mailbox);
  graph.add_flow(source->labels, viz_op->tensor_layer_input(labels), mailbox);

  graph.partition("display").add(viz_op);
  graph.auto_partition_remaining();
  graph.set_default_clock(graph.add_clock<holoscan::RealtimeClock>("clock"));

  // CUDA tensor pools must be placed explicitly; compile rejects an implicit device 0. Use the
  // device that drives the window, because HolovizOp rejects masks from another device.
  holoscan::CompileOptions options;
  options.deployment.bind_tensor_output_device(
      holoscan::TensorOutputDevicePlacement{.operator_path = "source",
                                            .output_port = "labels",
                                            .device = holoscan::DeviceId{arguments.device}});

  const holoscan::ExecutionPlan plan = holoscan::compile(graph, std::move(options));
  if (!plan.ok()) {
    std::cerr << plan.json() << '\n';
    return 1;
  }

  // Blocking run. Ctrl-C requests a cooperative stop and run() returns nonzero. With --seconds the
  // source completes after seconds * fps frames, HolovizOp drains, and run() returns zero.
  if (const int result = holoscan::run(plan); result != 0) {
    std::cerr << "lut_layer_example: run ended with status " << result << '\n';
    return 2;
  }
  std::cout << "lut_layer_example complete\n";
  return 0;
}
