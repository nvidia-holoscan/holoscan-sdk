// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/tensor_output_loan.hpp>
#include <holoscan/time/realtime_clock.hpp>
#include <holoscan/vision/bayer_demosaic_op.hpp>
#include <holoscan/vision/pixel_format_converter_op.hpp>
#include <holoscan/vision/resize_op.hpp>

#include "conversion_reference.hpp"
#include "detail/image_metadata.hpp"

namespace holoscan::vision::test {
namespace {
using namespace std::chrono_literals;

struct Observation {
  std::mutex mutex;
  std::condition_variable ready;
  std::vector<std::uint8_t> bytes;
  schema::ImageT image;
  SampleMetadata metadata;
  int count{};
};

class ConversionSource final : public Operator<> {
 public:
  explicit ConversionSource(std::shared_ptr<HostImage> image) : image_(std::move(image)) {}
  void setup(OperatorSpec& spec) override {
    spec.output(output, "output")
        .tensor_field(schema::ImageTensorFields::data)
        .produces_tensor(TensorOutputSpec{
            .representation = {.memory_kind = MemoryKind::kCudaDevice},
            .bounds = TensorBounds{.max_rank = 3U, .max_byte_span = image_->bytes.size()},
            .storage = TensorOutputStorage::kRuntimePool});
  }
  Contract contract() const override {
    Contract result;
    result.trigger(OnClock{.period = 10ms});
    return result;
  }
  void start() override { frames_ = 0; }
  expected<void, Error> compute(ExecutionContext& context) override {
    if (frames_++ >= 4) {
      return {};
    }
    std::vector<std::int64_t> byte_strides = image_->strides;
    std::size_t span = image_->component_bytes;
    for (std::size_t axis = 0; axis < byte_strides.size(); ++axis) {
      byte_strides[axis] *= image_->component_bytes;
      span += (image_->shape[axis] - 1) * byte_strides[axis];
    }
    auto loan = output.allocate_tensor(
        TensorLoanRequest{.shape = image_->shape,
                          .dtype = image_->dtype,
                          .byte_strides = TensorByteStridesSpan{byte_strides}});
    if (!loan) {
      return make_unexpected(loan.error());
    }
    auto writer = loan->write(context.cuda_stream());
    if (!writer) {
      return make_unexpected(writer.error());
    }
    if (cudaMemcpyAsync(writer->data(),
                        image_->bytes.data(),
                        span,
                        cudaMemcpyHostToDevice,
                        context.cuda_stream().get()) != cudaSuccess) {
      return make_unexpected(Error{ErrorCode::kFailure});
    }
    auto committed = std::move(*writer).commit();
    if (!committed) {
      return make_unexpected(committed.error());
    }
    return output.emit_tensor(std::move(*loan),
                              image_->image,
                              EmitOptions{.capture_time = context.activation_time(),
                                          .frame_id = 123,
                                          .trace = TraceContext::root(456),
                                          .flags = SampleFlags::kDegraded});
  }
  Output<schema::ImageT> output{"output"};

 private:
  std::shared_ptr<HostImage> image_;
  int frames_{};
};

// Emit one tensor with an explicit shape and element type, so composition tests can present the
// HWC and batched layouts that the scalar Vision operators produce rather than this file's row
// arrays. Representative uses: the U8 HWC frame that ResizedScalarOperatorOutputFeedsPixelConverter
// resizes, the rank-4 batch that BatchedRankFourFrameConnectsAndIsRejectedPerFrame rejects, and
// the U16 Bayer mosaic that BayerDemosaicFeedsBothConvertersThroughDeclaredInput demosaics.
class TensorImageSource final : public Operator<> {
 public:
  TensorImageSource(std::vector<std::int64_t> shape, std::vector<std::uint8_t> bytes,
                    schema::ImageT image, std::uint32_t max_rank,
                    DLDataType dtype = DLDataType{kDLUInt, 8, 1}, bool declare_contract = false)
      : shape_(std::move(shape)),
        bytes_(std::move(bytes)),
        image_(std::move(image)),
        max_rank_(max_rank),
        dtype_(dtype),
        declare_contract_(declare_contract) {}
  void setup(OperatorSpec& spec) override {
    auto& declaration = spec.output(output, "output");
    declaration.tensor_field(schema::ImageTensorFields::data)
        .produces_tensor(TensorOutputSpec{
            .representation = {.memory_kind = MemoryKind::kCudaDevice,
                               .dtype = declare_contract_ ? std::optional{dtype_} : std::nullopt,
                               .rank = declare_contract_ ? std::optional{static_cast<std::uint32_t>(
                                                               shape_.size())}
                                                         : std::nullopt},
            .bounds = TensorBounds{.max_rank = max_rank_, .max_byte_span = bytes_.size()},
            .storage = TensorOutputStorage::kRuntimePool});
    if (declare_contract_) {
      declaration.produces_field(schema::ImageFields::encoding, {image_.encoding});
    }
  }
  Contract contract() const override {
    Contract result;
    result.trigger(OnClock{.period = 10ms});
    return result;
  }
  void start() override { frames_ = 0; }
  expected<void, Error> compute(ExecutionContext& context) override {
    if (frames_++ >= 4) {
      return {};
    }
    auto loan = output.allocate_tensor(TensorLoanRequest{.shape = shape_, .dtype = dtype_});
    if (!loan) {
      return make_unexpected(loan.error());
    }
    auto writer = loan->write(context.cuda_stream());
    if (!writer) {
      return make_unexpected(writer.error());
    }
    if (writer->byte_size() != bytes_.size() ||
        cudaMemcpyAsync(writer->data(),
                        bytes_.data(),
                        bytes_.size(),
                        cudaMemcpyHostToDevice,
                        context.cuda_stream().get()) != cudaSuccess) {
      return make_unexpected(Error{ErrorCode::kFailure});
    }
    auto committed = std::move(*writer).commit();
    if (!committed) {
      return make_unexpected(committed.error());
    }
    return output.emit_tensor(std::move(*loan),
                              image_,
                              EmitOptions{.capture_time = context.activation_time(),
                                          .frame_id = 123,
                                          .trace = TraceContext::root(456)});
  }
  Output<schema::ImageT> output{"output"};

 private:
  std::vector<std::int64_t> shape_;
  std::vector<std::uint8_t> bytes_;
  schema::ImageT image_;
  std::uint32_t max_rank_;
  DLDataType dtype_;
  bool declare_contract_;
  int frames_{};
};

class ConversionSink final : public Operator<> {
 public:
  explicit ConversionSink(std::shared_ptr<Observation> observation,
                          std::optional<schema::ColorSpace> required_color_space = std::nullopt)
      : observation_(std::move(observation)), required_color_space_(required_color_space) {}
  void setup(OperatorSpec& spec) override {
    auto& declaration = spec.input(input, "input");
    declaration.queue_depth(4U)
        .tensor_field(schema::ImageTensorFields::data)
        .expects_tensor(
            TensorInputSpec{.representation = {.memory_kind = MemoryKind::kCudaDevice}});
    if (required_color_space_) {
      declaration.expects_field(schema::ImageFields::color_space, {*required_color_space_});
    }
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
    std::vector<std::uint8_t> bytes(sample->data.data->nbytes());
    auto copied = sample->data.data->copy_to_host_async(
        bytes.data(), bytes.size(), context.cuda_stream().get());
    if (!copied) {
      return make_unexpected(copied.error());
    }
    if (cudaStreamSynchronize(context.cuda_stream().get()) != cudaSuccess) {
      return make_unexpected(Error{ErrorCode::kFailure});
    }
    {
      std::lock_guard lock(observation_->mutex);
      observation_->bytes = std::move(bytes);
      observation_->image = sample->data;
      observation_->image.data.reset();
      observation_->metadata = sample->metadata;
      ++observation_->count;
    }
    observation_->ready.notify_all();
    return {};
  }
  Input<schema::ImageT> input{"input"};

 private:
  std::shared_ptr<Observation> observation_;
  std::optional<schema::ColorSpace> required_color_space_;
};

// REQ: VISION-005
// REQ: VISION-007
// REQ: VISION-012
// REQ: VISION-016
TEST_F(ConversionTest, ComposedYUVColorPipelinePreservesMetadataAndUsesRuntimePools) {
  const PixelFormat source_format{
      L::kNV12, T::kU8, 0, schema::ColorRange_LIMITED, schema::ChromaLocation_LEFT};
  auto image = std::make_shared<HostImage>(source_format, 5, 3, 16);
  for (int y = 0; y < 3; ++y) {
    for (int x = 0; x < 5; ++x) {
      set_sample(*image, 0, x, y, (16 + 15 * (y * 5 + x)) / 255.0);
    }
  }
  for (int y = 0; y < 2; ++y) {
    for (int x = 0; x < 6; ++x) {
      set_sample(*image, 1, x, y, 128.0 / 255);
    }
  }
  image->image.header = std::make_shared<schema::HeaderT>();
  image->image.header->frame_id = "camera";
  image->image.header->capture_timestamp_ns = 321;
  image->image.header->device_sequence = 99;
  image->image.exposure_time_ns = 123;
  image->image.gain = 2.F;
  image->image.roi_offset_x = 10;
  image->image.roi_offset_y = 20;
  const auto middle = std::make_shared<Observation>(), final = std::make_shared<Observation>();
  Graph graph{"pixel-color-pipeline"};
  auto source = graph.op<ConversionSource>("source", image);
  auto pixel = graph.op<PixelFormatConverterOp>("pixel");
  pixel.set_params({.output_format = {L::kRGBA, T::kU16, 12}, .alpha = 0.375F});
  auto color = graph.op<ColorSpaceConverterOp>("color");
  color.set_params({.output_color_space = schema::ColorSpace_SRGB});
  auto repack = graph.op<PixelFormatConverterOp>("repack");
  const PixelFormat destination{
      L::kNV12, T::kU8, 0, schema::ColorRange_FULL, schema::ChromaLocation_CENTER};
  repack.set_params({.output_format = destination});
  auto rgba_sink = graph.op<ConversionSink>("rgba_sink", middle);
  auto sink = graph.op<ConversionSink>("sink", final);
  graph.add_flow(source->output, pixel->input);
  graph.add_flow(pixel->output, color->input);
  graph.add_flow(color->output, repack->input);
  graph.add_flow(color->output, rgba_sink->input);
  graph.add_flow(repack->output, sink->input);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  CompileOptions options;
  for (const auto* name : {"source", "pixel", "color", "repack"}) {
    options.deployment.bind_tensor_output_device(
        {.operator_path = name, .output_port = "output", .device = DeviceId{0}});
  }
  const auto plan = compile(graph, std::move(options));
  ASSERT_TRUE(plan.ok()) << plan.json();
  ASSERT_EQ(plan.tensor_allocations().size(), 4U);
  for (const auto& allocation : plan.tensor_allocations()) {
    EXPECT_GT(allocation.bounds.max_byte_span, 0U);
    EXPECT_LE(allocation.bounds.max_byte_span, image->bytes.size() * 24U);
  }
  auto session = run_async(plan);
  for (auto observation : {middle, final}) {
    std::unique_lock lock(observation->mutex);
    EXPECT_TRUE(observation->ready.wait_for(lock, 5s, [&] { return observation->count == 4; }));
  }
  session.request_stop();
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kStopped);
  EXPECT_TRUE(session.diagnostics().empty());
  for (const auto& observation : {middle, final}) {
    const auto& metadata = observation->image;
    ASSERT_NE(metadata.header, nullptr);
    EXPECT_EQ(metadata.header->frame_id, "camera");
    EXPECT_EQ(metadata.header->capture_timestamp_ns, 321);
    EXPECT_EQ(metadata.header->device_sequence, 99);
    EXPECT_EQ(metadata.width, 5);
    EXPECT_EQ(metadata.height, 3);
    EXPECT_EQ(metadata.exposure_time_ns, 123);
    EXPECT_EQ(metadata.gain, 2.F);
    EXPECT_EQ(metadata.roi_offset_x, 10);
    EXPECT_EQ(metadata.roi_offset_y, 20);
    EXPECT_EQ(metadata.color_space, schema::ColorSpace_SRGB);
    EXPECT_EQ(observation->metadata.frame_id, 123);
    EXPECT_EQ(observation->metadata.trace_id, 456);
    EXPECT_TRUE(observation->metadata.source_clock_id.valid());
    EXPECT_TRUE(observation->metadata.degraded());
  }
  EXPECT_EQ(middle->image.encoding, schema::ImageEncoding_RGBA16);
  EXPECT_EQ(middle->image.significant_bits, 12);
  EXPECT_TRUE(middle->image.plane_layouts.empty());
  EXPECT_EQ(middle->image.color_range, schema::ColorRange_UNSPECIFIED);
  EXPECT_EQ(middle->image.chroma_location, schema::ChromaLocation_UNSPECIFIED);
  EXPECT_EQ(final->image.encoding, schema::ImageEncoding_NV12);
  EXPECT_EQ(final->image.significant_bits, 0);
  EXPECT_EQ(final->image.color_range, schema::ColorRange_FULL);
  EXPECT_EQ(final->image.chroma_location, schema::ChromaLocation_CENTER);
  ASSERT_EQ(final->image.plane_layouts.size(), 2U);
  EXPECT_EQ(final->image.plane_layouts[1].offset_bytes(), 15);
  EXPECT_EQ(final->image.plane_layouts[1].row_stride_bytes(), 6);
  ASSERT_EQ(middle->bytes.size(), 120U);
  for (int pixel_index = 0; pixel_index < 15; ++pixel_index) {
    const unsigned alpha =
        middle->bytes[8 * pixel_index + 6] + 256U * middle->bytes[8 * pixel_index + 7];
    EXPECT_EQ(alpha, 1536U << 4);
  }
  ASSERT_EQ(final->bytes.size(), 27U);
  for (int pixel_index = 0; pixel_index < 15; ++pixel_index) {
    const double encoded = pixel_index * 15.0 / 219;
    const double linear =
        encoded < 0.081 ? encoded / 4.5 : std::pow((encoded + 0.099) / 1.099, 1 / 0.45);
    const double srgb =
        linear <= 0.0031308 ? linear * 12.92 : 1.055 * std::pow(linear, 1 / 2.4) - 0.055;
    EXPECT_NEAR(final->bytes[pixel_index], std::round(srgb * 255), 1);
  }
}

// REQ: VISION-016
TEST_F(ConversionTest, CVCUDAConversionPipelineRetainsResourcesAcrossSessions) {
  auto image = std::make_shared<HostImage>(PixelFormat{L::kRGB, T::kU8}, 8, 3, 16);
  reference_convert(pattern(8, 3), *image);
  image->image.gain = 2.F;
  image->image.roi_offset_x = 19;
  const auto observation = std::make_shared<Observation>();
  Graph graph{"cvcuda-conversion-pipeline"};
  auto source = graph.op<ConversionSource>("source", image);
  auto pixel = graph.op<PixelFormatConverterOp>("pixel");
  pixel.set_params({.output_format = {L::kBGRA, T::kU8}});
  auto color = graph.op<ColorSpaceConverterOp>("color");
  color.set_params({.output_color_space = schema::ColorSpace_REC709,
                    .output_format = PixelFormat{L::kBGRA, T::kU16}});
  auto sink = graph.op<ConversionSink>("sink", observation);
  graph.add_flow(source->output, pixel->input);
  graph.add_flow(pixel->output, color->input);
  graph.add_flow(color->output, sink->input);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  CompileOptions options;
  for (const auto* name : {"source", "pixel", "color"}) {
    options.deployment.bind_tensor_output_device(
        {.operator_path = name, .output_port = "output", .device = DeviceId{0}});
  }
  const auto plan = compile(graph, std::move(options));
  ASSERT_TRUE(plan.ok()) << plan.json();
  HostImage expected({L::kBGRA, T::kU16}, 8, 3);
  reference_convert(*image, expected);
  for (int i = 0; i < 2; ++i) {
    observation->count = 0;
    auto session = run_async(plan);
    {
      std::unique_lock lock(observation->mutex);
      EXPECT_TRUE(observation->ready.wait_for(lock, 5s, [&] { return observation->count == 4; }));
    }
    session.request_stop();
    session.wait();
    EXPECT_EQ(session.termination(), RunTermination::kStopped);
    EXPECT_TRUE(session.diagnostics().empty());
    ASSERT_EQ(observation->bytes.size(), expected.bytes.size());
    for (std::size_t byte = 0; byte < expected.bytes.size(); ++byte) {
      EXPECT_EQ(observation->bytes[byte], expected.bytes[byte]) << "byte " << byte;
    }
    EXPECT_EQ(observation->image.color_space, schema::ColorSpace_REC709);
    EXPECT_EQ(observation->image.encoding, schema::ImageEncoding_BGRA16);
    EXPECT_EQ(observation->image.gain, 2.F);
    EXPECT_EQ(observation->image.roi_offset_x, 19U);
    EXPECT_EQ(observation->metadata.frame_id, 123U);
    EXPECT_EQ(observation->metadata.trace_id, 456U);
  }
}

// The scalar image operators declare the module's rank-4 output bound. The converter input must
// admit that bound or Core rejects the edge at authoring time; the frame itself stays rank 3.
// REQ: VISION-003
// REQ: VISION-012
TEST_F(ConversionTest, ResizedScalarOperatorOutputFeedsPixelConverter) {
  // Constant 2x2 blocks keep the bilinear result exact, and bilinear resampling publishes unknown
  // precision, which the converter must resolve for an 8-bit source instead of rejecting it.
  HostImage resized({L::kRGBA, T::kU8}, 4, 2);
  reference_convert(pattern(4, 2), resized);
  std::vector<std::uint8_t> bytes(8U * 4U * 4U);
  for (int y = 0; y < 4; ++y) {
    for (int x = 0; x < 8; ++x) {
      for (int c = 0; c < 4; ++c) {
        bytes[(y * 8 + x) * 4 + c] = resized.bytes[((y / 2) * 4 + x / 2) * 4 + c];
      }
    }
  }
  schema::ImageT image;
  image.width = 8;
  image.height = 4;
  image.encoding = schema::ImageEncoding_RGBA8;
  image.color_space = schema::ColorSpace_REC709;
  const auto observation = std::make_shared<Observation>();
  Graph graph{"resize-conversion-pipeline"};
  auto source =
      graph.op<TensorImageSource>("source", std::vector<std::int64_t>{4, 8, 4}, bytes, image, 3U);
  auto resize = graph.op<ResizeOp>("resize");
  resize.set_params(ResizeOpParams{
      .width = 4, .height = 2, .max_batch_size = 1U, .interpolation = InterpolationMode::kLinear});
  auto pixel = graph.op<PixelFormatConverterOp>("pixel");
  const PixelFormat destination{
      L::kNV12, T::kU8, 0, schema::ColorRange_LIMITED, schema::ChromaLocation_LEFT};
  pixel.set_params({.output_format = destination});
  auto sink = graph.op<ConversionSink>("sink", observation);
  graph.add_flow(source->output, resize->input);
  ASSERT_NO_THROW(graph.add_flow(resize->output, pixel->input));
  graph.add_flow(pixel->output, sink->input);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  CompileOptions options;
  for (const auto* name : {"source", "resize", "pixel"}) {
    options.deployment.bind_tensor_output_device(
        {.operator_path = name, .output_port = "output", .device = DeviceId{0}});
  }
  const auto plan = compile(graph, std::move(options));
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  {
    std::unique_lock lock(observation->mutex);
    EXPECT_TRUE(observation->ready.wait_for(lock, 5s, [&] { return observation->count == 4; }));
  }
  session.request_stop();
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kStopped);
  EXPECT_TRUE(session.diagnostics().empty());
  EXPECT_EQ(observation->image.width, 4);
  EXPECT_EQ(observation->image.height, 2);
  EXPECT_EQ(observation->image.encoding, schema::ImageEncoding_NV12);
  EXPECT_EQ(observation->image.significant_bits, 0);
  EXPECT_EQ(observation->image.color_space, schema::ColorSpace_REC709);
  EXPECT_EQ(observation->image.color_range, schema::ColorRange_LIMITED);
  EXPECT_EQ(observation->image.chroma_location, schema::ChromaLocation_LEFT);
  EXPECT_EQ(observation->image.plane_layouts.size(), 2U);
  EXPECT_EQ(observation->metadata.frame_id, 123U);
  HostImage expected(destination, 4, 2);
  reference_convert(resized, expected);
  expect_bytes(expected, observation->bytes);
}

// REQ: VISION-003
// REQ: VISION-013
TEST_F(ConversionTest, BatchedRankFourFrameConnectsAndIsRejectedPerFrame) {
  HostImage frame({L::kRGBA, T::kU8}, 4, 2);
  reference_convert(pattern(4, 2), frame);
  const auto observation = std::make_shared<Observation>();
  Graph graph{"batched-conversion-pipeline"};
  auto source = graph.op<TensorImageSource>("source",
                                            std::vector<std::int64_t>{1, 2, 4, 4},
                                            frame.bytes,
                                            frame.image,
                                            detail::ImageTensorView::kMaxRank);
  auto pixel = graph.op<PixelFormatConverterOp>("pixel");
  pixel.set_params(
      {.output_format = {
           L::kNV12, T::kU8, 0, schema::ColorRange_LIMITED, schema::ChromaLocation_LEFT}});
  auto sink = graph.op<ConversionSink>("sink", observation);
  // A producer bound of rank 4 is admitted at authoring time.
  ASSERT_NO_THROW(graph.add_flow(source->output, pixel->input));
  graph.add_flow(pixel->output, sink->input);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  CompileOptions options;
  for (const auto* name : {"source", "pixel"}) {
    options.deployment.bind_tensor_output_device(
        {.operator_path = name, .output_port = "output", .device = DeviceId{0}});
  }
  const auto plan = compile(graph, std::move(options));
  ASSERT_TRUE(plan.ok()) << plan.json();
  // The planner rejects the batched frame when it arrives, which fails the run.
  auto session = run_async(plan);
  EXPECT_TRUE(session.wait_for(5s));
  session.request_stop();
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  std::string messages;
  bool rejected = false;
  for (const auto& diagnostic : session.diagnostics()) {
    if (!diagnostic.detail) {
      continue;
    }
    messages += diagnostic.token + ": " + diagnostic.detail->error.message + "\n";
    rejected =
        rejected || diagnostic.detail->error.message.find("accepts one frame") != std::string::npos;
  }
  EXPECT_TRUE(rejected) << messages;
  EXPECT_EQ(observation->count, 0);
}

// REQ: VISION-012
// REQ: VISION-014
TEST_F(ConversionTest, DefaultColorFormatPreservesEveryRGBLayoutTypeAndPrecision) {
  for (const auto format : formats()) {
    if (format.layout == L::kGRAY || is_yuv(format.layout)) {
      continue;
    }
    HostImage input(format, 3, 3, 16);
    DeviceBuffer src(input.bytes.size());
    input.attach(src.get());
    auto plan =
        detail::make_color_plan(input.image, {.output_color_space = schema::ColorSpace_SRGB});
    ASSERT_TRUE(plan);
    EXPECT_EQ(plan->output.format, format);
    auto output = input.image;
    detail::update_conversion_metadata(output, *plan);
    EXPECT_EQ(output.encoding, input.image.encoding);
    // Fixed-field packed output is canonicalized to ten valid bits; everything else is preserved.
    EXPECT_EQ(output.significant_bits,
              format.layout == L::kRGBA1010102 ? 10 : input.image.significant_bits);
    EXPECT_EQ(plan->dtype.bits, input.dtype.bits);
    EXPECT_EQ(plan->dtype.code, input.dtype.code);
  }
  // A redundant full-width spelling on input is published in its canonical zero form.
  for (const auto& format :
       {PixelFormat{L::kRGBA, T::kU16, 16}, PixelFormat{L::kRGB, T::kF32, 32}}) {
    HostImage input(format, 3, 3, 16);
    DeviceBuffer src(input.bytes.size());
    input.attach(src.get());
    auto plan =
        detail::make_color_plan(input.image, {.output_color_space = schema::ColorSpace_SRGB});
    ASSERT_TRUE(plan);
    auto output = input.image;
    detail::update_conversion_metadata(output, *plan);
    EXPECT_EQ(output.significant_bits, 0);
  }
}

// The HSB camera path: a 12-bit Bayer mosaic demosaics to RGB16 with unknown precision and an
// unspecified color space. Both converters take those two facts from their declared-input
// parameters, so the graph runs with nothing but parameters set on the converters, and the pixel
// converter's published metadata lets the color converter after it run undeclared.
// Runs the default and strict Bayer integration regressions through real publication checks.
void run_bayer_declared_input_pipeline(bool strict) {
  // Key setup: fan a demosaiced U16 frame with unknown precision and no color space into a
  // declared pixel converter and into a declared color converter.
  //
  //   source(BAYER_RGGB 12-bit) -> demosaic --+-> pixel(12 bits, REC709) --+-> color ->
  //   chained_sink
  //                                        |                          +-> pixel_sink[REC709]
  //                                        +-> declared_color(12 bits, REC709) -> direct_sink
  constexpr int kWidth = 8, kHeight = 4;
  // A constant mosaic demosaics to a constant color whatever the interpolation; MSB-aligned
  // 12-bit codes follow the HSB raw convention the converters read.
  constexpr std::array<unsigned, 3> kRGB12{3000U, 2000U, 1000U};
  std::vector<std::uint8_t> mosaic(kWidth * kHeight * 2);
  for (int y = 0; y < kHeight; ++y) {
    for (int x = 0; x < kWidth; ++x) {
      const unsigned code =
          (y % 2 == 0 ? (x % 2 == 0 ? kRGB12[0] : kRGB12[1]) : (x % 2 == 0 ? kRGB12[1] : kRGB12[2]))
          << 4;
      mosaic[(y * kWidth + x) * 2] = code & 255U;
      mosaic[(y * kWidth + x) * 2 + 1] = code >> 8;
    }
  }
  schema::ImageT bayer;
  bayer.width = kWidth;
  bayer.height = kHeight;
  bayer.encoding = schema::ImageEncoding_BAYER_RGGB;
  bayer.significant_bits = 12;
  const auto chained = std::make_shared<Observation>(), direct = std::make_shared<Observation>();
  const auto pixel_observation = std::make_shared<Observation>();
  Graph graph{"bayer-declared-input-pipeline"};
  auto source = graph.op<TensorImageSource>("source",
                                            std::vector<std::int64_t>{kHeight, kWidth, 1},
                                            mosaic,
                                            bayer,
                                            3U,
                                            DLDataType{kDLUInt, 16, 1},
                                            strict);
  auto demosaic = graph.op<BayerDemosaicOp>("demosaic");
  demosaic.set_params({.bayer_grid_pos = BayerGridPosition::kRGGB});
  auto pixel = graph.op<PixelFormatConverterOp>("pixel");
  pixel.set_params({.output_format = {L::kRGBA, T::kU16, 12},
                    .input_color_space = schema::ColorSpace_REC709,
                    .input_significant_bits = 12});
  auto color = graph.op<ColorSpaceConverterOp>("color");
  color.set_params({.output_color_space = schema::ColorSpace_SRGB,
                    .output_format = PixelFormat{L::kRGBA, T::kU8}});
  auto declared_color = graph.op<ColorSpaceConverterOp>("declared_color");
  declared_color.set_params({.output_color_space = schema::ColorSpace_SRGB,
                             .output_format = PixelFormat{L::kRGBA, T::kU8},
                             .input_color_space = schema::ColorSpace_REC709,
                             .input_significant_bits = 12});
  auto chained_sink = graph.op<ConversionSink>("chained_sink", chained);
  auto direct_sink = graph.op<ConversionSink>("direct_sink", direct);
  auto pixel_sink =
      graph.op<ConversionSink>("pixel_sink", pixel_observation, schema::ColorSpace_REC709);
  graph.add_flow(source->output, demosaic->input);
  graph.add_flow(demosaic->output, pixel->input);
  graph.add_flow(pixel->output, color->input);
  graph.add_flow(pixel->output, pixel_sink->input);
  graph.add_flow(color->output, chained_sink->input);
  graph.add_flow(demosaic->output, declared_color->input);
  graph.add_flow(declared_color->output, direct_sink->input);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  CompileOptions options;
  if (strict) {
    options.missing_tensor_evidence = MissingEvidencePolicy::kReject;
    options.missing_field_evidence = MissingEvidencePolicy::kReject;
  }
  for (const auto* name : {"source", "demosaic", "pixel", "color", "declared_color"}) {
    options.deployment.bind_tensor_output_device(
        {.operator_path = name, .output_port = "output", .device = DeviceId{0}});
  }
  const auto plan = compile(graph, std::move(options));
  ASSERT_TRUE(plan.ok()) << plan.json();
  if (strict) {
    EXPECT_TRUE(std::ranges::none_of(plan.diagnostics(), [](const auto& diagnostic) {
      return diagnostic.token == "PORT_CONTRACT_RELAXED";
    })) << plan.json();
  }
  auto session = run_async(plan);
  for (auto observation : {chained, direct, pixel_observation}) {
    std::unique_lock lock(observation->mutex);
    EXPECT_TRUE(observation->ready.wait_for(lock, 5s, [&] { return observation->count == 4; }));
  }
  session.request_stop();
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kStopped);
  EXPECT_TRUE(session.diagnostics().empty());
  // Key assertion: the intermediate frame satisfies the REC709 contract proved for pixel_sink.
  EXPECT_EQ(pixel_observation->image.color_space, schema::ColorSpace_REC709);
  EXPECT_EQ(pixel_observation->image.encoding, schema::ImageEncoding_RGBA16);
  EXPECT_EQ(pixel_observation->image.significant_bits, 12U);
  std::array<int, 3> expected{};
  for (int c = 0; c < 3; ++c) {
    const double encoded = kRGB12[c] / 4095.0;
    const double linear =
        encoded < 0.081 ? encoded / 4.5 : std::pow((encoded + 0.099) / 1.099, 1 / 0.45);
    const double srgb =
        linear <= 0.0031308 ? linear * 12.92 : 1.055 * std::pow(linear, 1 / 2.4) - 0.055;
    expected[c] = static_cast<int>(std::round(srgb * 255));
  }
  for (const auto& observation : {chained, direct}) {
    EXPECT_EQ(observation->image.encoding, schema::ImageEncoding_RGBA8);
    EXPECT_EQ(observation->image.color_space, schema::ColorSpace_SRGB);
    EXPECT_EQ(observation->image.significant_bits, 0);
    EXPECT_EQ(observation->image.width, kWidth);
    EXPECT_EQ(observation->image.height, kHeight);
    ASSERT_EQ(observation->bytes.size(), static_cast<std::size_t>(kWidth * kHeight * 4));
    for (int pixel_index = 0; pixel_index < kWidth * kHeight; ++pixel_index) {
      for (int c = 0; c < 3; ++c) {
        EXPECT_NEAR(observation->bytes[pixel_index * 4 + c], expected[c], 1)
            << "pixel " << pixel_index << " channel " << c;
      }
      EXPECT_EQ(observation->bytes[pixel_index * 4 + 3], 255);
    }
  }
  EXPECT_EQ(chained->bytes, direct->bytes);
}

// REQ: VISION-012
// REQ: VISION-017
// REQ: VISION-019
TEST_F(ConversionTest, BayerDemosaicFeedsBothConvertersThroughDeclaredInput) {
  run_bayer_declared_input_pipeline(false);
}

// REQ: VISION-012
// REQ: VISION-017
// REQ: VISION-019
TEST_F(ConversionTest, BayerDeclaredInputPipelineProvesItsContractsUnderReject) {
  run_bayer_declared_input_pipeline(true);
}

// REQ: VISION-005
// REQ: VISION-017
TEST_F(ConversionTest, UntaggedNV12ProducerConvertsThroughDeclaredRangeSitingAndColorSpace) {
  // Key setup: an NV12 producer that sets no range, siting or color space feeds a pixel
  // converter that declares all three.
  //
  //   source(NV12, untagged) -> pixel(declares LIMITED, LEFT, REC709; RGBA8) -> sink
  const PixelFormat tagged_format{
      L::kNV12, T::kU8, 0, schema::ColorRange_LIMITED, schema::ChromaLocation_LEFT};
  HostImage tagged(tagged_format, 6, 4, 16);
  reference_convert(pattern(6, 4), tagged);
  // A producer written before color_range and chroma_location existed leaves every field unset.
  auto untagged = std::make_shared<HostImage>(PixelFormat{L::kNV12, T::kU8}, 6, 4, 16);
  untagged->bytes = tagged.bytes;
  untagged->image.color_space = schema::ColorSpace_UNSPECIFIED;
  const auto observation = std::make_shared<Observation>();
  Graph graph{"untagged-nv12-pipeline"};
  auto source = graph.op<ConversionSource>("source", untagged);
  auto pixel = graph.op<PixelFormatConverterOp>("pixel");
  pixel.set_params({.output_format = {L::kRGBA, T::kU8},
                    .input_color_space = schema::ColorSpace_REC709,
                    .input_color_range = schema::ColorRange_LIMITED,
                    .input_chroma_location = schema::ChromaLocation_LEFT});
  auto sink = graph.op<ConversionSink>("sink", observation);
  graph.add_flow(source->output, pixel->input);
  graph.add_flow(pixel->output, sink->input);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  CompileOptions options;
  for (const auto* name : {"source", "pixel"}) {
    options.deployment.bind_tensor_output_device(
        {.operator_path = name, .output_port = "output", .device = DeviceId{0}});
  }
  const auto plan = compile(graph, std::move(options));
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  {
    std::unique_lock lock(observation->mutex);
    EXPECT_TRUE(observation->ready.wait_for(lock, 5s, [&] { return observation->count == 4; }));
  }
  session.request_stop();
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kStopped);
  EXPECT_TRUE(session.diagnostics().empty());
  EXPECT_EQ(observation->image.encoding, schema::ImageEncoding_RGBA8);
  EXPECT_EQ(observation->image.color_space, schema::ColorSpace_REC709);
  EXPECT_EQ(observation->image.color_range, schema::ColorRange_UNSPECIFIED);
  EXPECT_EQ(observation->image.chroma_location, schema::ChromaLocation_UNSPECIFIED);
  EXPECT_EQ(observation->metadata.frame_id, 123U);
  HostImage expected({L::kRGBA, T::kU8}, 6, 4);
  reference_convert(tagged, expected);
  expect_bytes(expected, observation->bytes);
}

// Runs the range and color-space disagreement tests; neither may publish a converted frame.
void run_declared_input_disagreement(bool color_space) {
  // Key setup: a carried tag disagrees with the declaration: LIMITED/FULL or REC709/SRGB.
  //
  //   source(carried tag) -> pixel(conflicting declaration) -X-> sink
  auto image = std::make_shared<HostImage>(
      PixelFormat{L::kNV12, T::kU8, 0, schema::ColorRange_LIMITED, schema::ChromaLocation_LEFT},
      4,
      2);
  reference_convert(pattern(4, 2), *image);
  image->image.color_space = schema::ColorSpace_REC709;
  const auto observation = std::make_shared<Observation>();
  Graph graph{"declared-input-disagreement"};
  auto source = graph.op<ConversionSource>("source", image);
  auto pixel = graph.op<PixelFormatConverterOp>("pixel");
  pixel.set_params(
      {.output_format = {L::kRGBA, T::kU8},
       .input_color_space = color_space ? schema::ColorSpace_SRGB : schema::ColorSpace_UNSPECIFIED,
       .input_color_range =
           color_space ? schema::ColorRange_UNSPECIFIED : schema::ColorRange_FULL});
  auto sink = graph.op<ConversionSink>("sink", observation);
  graph.add_flow(source->output, pixel->input);
  graph.add_flow(pixel->output, sink->input);
  graph.set_default_clock(graph.add_clock<RealtimeClock>("clock"));
  CompileOptions options;
  for (const auto* name : {"source", "pixel"}) {
    options.deployment.bind_tensor_output_device(
        {.operator_path = name, .output_port = "output", .device = DeviceId{0}});
  }
  const auto plan = compile(graph, std::move(options));
  ASSERT_TRUE(plan.ok()) << plan.json();
  auto session = run_async(plan);
  EXPECT_TRUE(session.wait_for(5s));
  session.request_stop();
  session.wait();
  EXPECT_EQ(session.termination(), RunTermination::kFailed);
  std::string messages;
  bool named = false;
  for (const auto& diagnostic : session.diagnostics()) {
    if (!diagnostic.detail) {
      continue;
    }
    messages += diagnostic.token + ": " + diagnostic.detail->error.message + "\n";
    named = named ||
            diagnostic.detail->error.message.find(
                color_space
                    ? "input Image.color_space REC709 disagrees with input_color_space SRGB"
                    : "input Image.color_range LIMITED disagrees with input_color_range FULL") !=
                std::string::npos;
  }
  EXPECT_TRUE(named) << messages;
  EXPECT_EQ(observation->count, 0);
}

// REQ: VISION-017
TEST_F(ConversionTest, DeclaredInputDisagreementFailsTheRunNamingTheField) {
  run_declared_input_disagreement(false);
}

// REQ: VISION-017
// REQ: VISION-019
TEST_F(ConversionTest, DeclaredColorSpaceDisagreementFailsBeforePublication) {
  run_declared_input_disagreement(true);
}

}  // namespace
}  // namespace holoscan::vision::test
