// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <iostream>
#include <memory>
#include <mutex>
#include <string_view>
#include <system_error>
#include <utility>

#include <cuda_runtime_api.h>
#include <holoscan/core/compile.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/tensor_output_loan.hpp>
#include <holoscan/time/realtime_clock.hpp>
#include <holoscan/vision/color_space_converter_op.hpp>
#include <holoscan/vision/pixel_format_converter_op.hpp>

namespace {
using namespace holoscan;
using namespace holoscan::vision;
using namespace std::chrono_literals;

struct Arguments {
  float alpha{1.F};
  bool already_tone_mapped{};
};

[[nodiscard]] bool parse_arguments(int argc, char** argv, Arguments& result) {
  bool alpha_provided = false;
  for (int index = 1; index < argc; ++index) {
    const std::string_view argument{argv[index]};
    if (argument == "--tone-mapped-srgb") {
      if (result.already_tone_mapped) {
        return false;
      }
      result.already_tone_mapped = true;
    } else {
      if (alpha_provided) {
        return false;
      }
      const auto [end, error] =
          std::from_chars(argument.data(), argument.data() + argument.size(), result.alpha);
      if (error != std::errc() || end != argument.data() + argument.size() ||
          !std::isfinite(result.alpha) || result.alpha < 0.F || result.alpha > 1.F) {
        return false;
      }
      alpha_provided = true;
    }
  }
  return true;
}

class Source final : public Operator<> {
 public:
  explicit Source(bool already_tone_mapped) : already_tone_mapped_(already_tone_mapped) {}
  void setup(OperatorSpec& spec) override {
    spec.output(output, "output")
        .tensor_field(schema::ImageTensorFields::data)
        .produces_tensor(TensorOutputSpec{
            .representation = {.memory_kind = MemoryKind::kCudaDevice},
            .bounds = TensorBounds{.max_rank = 1U, .max_byte_span = values_.size()},
            .storage = TensorOutputStorage::kRuntimePool});
  }
  Contract contract() const override {
    Contract result;
    result.trigger(OnClock{.period = 10ms});
    return result;
  }
  expected<void, Error> compute(ExecutionContext& context) override {
    if (emitted_) {
      return {};
    }
    emitted_ = true;
    constexpr std::array<std::int64_t, 1> shape{24};
    auto loan = output.allocate_tensor({.shape = shape, .dtype = {kDLUInt, 8, 1}});
    if (!loan) {
      return make_unexpected(loan.error());
    }
    auto writer = loan->write(context.cuda_stream());
    if (!writer) {
      return make_unexpected(writer.error());
    }
    if (cudaMemcpyAsync(writer->data(),
                        values_.data(),
                        values_.size(),
                        cudaMemcpyHostToDevice,
                        context.cuda_stream().get()) != cudaSuccess) {
      return make_unexpected(Error{ErrorCode::kFailure});
    }
    auto committed = std::move(*writer).commit();
    if (!committed) {
      return make_unexpected(committed.error());
    }
    schema::ImageT image;
    image.width = 4;
    image.height = 4;
    image.encoding = schema::ImageEncoding_NV12;
    // If a producer has already tone-mapped into sRGB, declare that resulting encoding. Keeping
    // an old PQ tag would decode these samples incorrectly; conversion cannot undo tone mapping.
    image.color_space = already_tone_mapped_ ? schema::ColorSpace_SRGB : schema::ColorSpace_REC709;
    image.color_range = schema::ColorRange_LIMITED;
    image.chroma_location = schema::ChromaLocation_LEFT;
    image.plane_layouts = {{0, 4, 16}, {16, 4, 8}};
    return output.emit_tensor(
        std::move(*loan),
        image,
        EmitOptions{.capture_time = context.activation_time(), .frame_id = 1});
  }
  Output<schema::ImageT> output{"output"};

 private:
  bool already_tone_mapped_;
  bool emitted_{};
  const std::array<std::uint8_t, 24> values_{16,  64,  128, 235, 16,  64,  128, 235,
                                             16,  64,  128, 235, 16,  64,  128, 235,
                                             128, 128, 128, 128, 128, 128, 128, 128};
};

struct Result {
  std::mutex mutex;
  std::condition_variable ready;
  bool received{};
  bool valid{};
};

class Sink final : public Operator<> {
 public:
  explicit Sink(std::shared_ptr<Result> result) : result_(std::move(result)) {}
  void setup(OperatorSpec& spec) override {
    spec.input(input, "input")
        .tensor_field(schema::ImageTensorFields::data)
        .expects_tensor(
            TensorInputSpec{.representation = {.memory_kind = MemoryKind::kCudaDevice}});
  }
  Contract contract() const override {
    Contract result;
    result.trigger(OnEach{input});
    return result;
  }
  expected<void, Error> compute(ExecutionContext& context) override {
    auto sample = input.receive();
    if (!sample) {
      return make_unexpected(sample.error());
    }
    std::array<std::uint16_t, 24> words{};
    auto copied = sample->data.data->copy_to_host_async(
        words.data(), sizeof(words), context.cuda_stream().get());
    if (!copied) {
      return make_unexpected(copied.error());
    }
    // Only this demonstration sink waits to inspect results; all conversion operators stay
    // asynchronous.
    if (cudaStreamSynchronize(context.cuda_stream().get()) != cudaSuccess) {
      return make_unexpected(Error{ErrorCode::kFailure});
    }
    bool valid = sample->data.encoding == schema::ImageEncoding_P010 &&
                 sample->data.significant_bits == 10 &&
                 sample->data.color_space == schema::ColorSpace_REC2020_PQ &&
                 sample->data.plane_layouts.size() == 2 && sample->metadata.frame_id == 1;
    for (const auto word : words) {
      valid = valid && (word & 63U) == 0;
    }
    {
      std::lock_guard lock(result_->mutex);
      result_->received = true;
      result_->valid = valid;
    }
    result_->ready.notify_all();
    return {};
  }
  Input<schema::ImageT> input{"input"};

 private:
  std::shared_ptr<Result> result_;
};
}  // namespace

int main(int argc, char** argv) {
  Arguments arguments;
  if (!parse_arguments(argc, argv, arguments)) {
    std::cerr << "usage: pixel_color_conversion [alpha] [--tone-mapped-srgb]\n";
    return 1;
  }
  try {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
      return 77;
    }
    Graph graph{"pixel-color-conversion"};
    auto source = graph.op<Source>("camera", arguments.already_tone_mapped);
    auto unpack = graph.op<PixelFormatConverterOp>("to_rgb");
    unpack.set_params({.output_format = {PixelLayout::kRGBA, PixelElementType::kU16, 12},
                       .alpha = arguments.alpha});
    auto color = graph.op<ColorSpaceConverterOp>("to_pq");
    color.set_params(
        {.output_color_space = schema::ColorSpace_REC2020_PQ, .reference_white_nits = 203.F});
    auto pack = graph.op<PixelFormatConverterOp>("to_p010");
    pack.set_params({.output_format = {PixelLayout::kP010,
                                       PixelElementType::kU16,
                                       10,
                                       schema::ColorRange_LIMITED,
                                       schema::ChromaLocation_LEFT}});
    auto result = std::make_shared<Result>();
    auto sink = graph.op<Sink>("sink", result);
    graph.add_flow(source->output, unpack->input);
    graph.add_flow(unpack->output, color->input);
    graph.add_flow(color->output, pack->input);
    graph.add_flow(pack->output, sink->input);
    graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
    CompileOptions options;
    for (const auto* name : {"camera", "to_rgb", "to_pq", "to_p010"}) {
      options.deployment.bind_tensor_output_device(
          {.operator_path = name, .output_port = "output", .device = DeviceId{0}});
    }
    const auto plan = compile(graph, std::move(options));
    if (!plan.ok()) {
      std::cerr << plan.json() << '\n';
      return 1;
    }
    auto session = run_async(plan);
    {
      std::unique_lock lock(result->mutex);
      result->ready.wait_for(lock, 5s, [&] { return result->received; });
    }
    session.request_stop();
    session.wait();
    if (!result->received || !result->valid || !session.diagnostics().empty()) {
      return 1;
    }
    std::cout << "pixel_color_conversion: "
              << (arguments.already_tone_mapped ? "tone-mapped sRGB " : "")
              << "NV12 -> RGBA16 -> BT.2020 PQ -> P010 passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
