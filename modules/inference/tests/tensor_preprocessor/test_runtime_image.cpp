/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Runtime tests for TensorPreprocessorOp::compute() via the schema::ImageT input path:
//   ImageFeeder -> TensorPreprocessorOp (input_kind=image) -> TensorRecorder
//
// Exercises NV12 and I420 ImageT payloads with BT.601 and BT.709 colorimetry, plus a
// reference-value assertion that a uniform-gray input becomes near-constant RGB(128,128,128).
// Requires a CUDA device.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <cuda_runtime_api.h>

#include <dlpack/dlpack.h>

#include <holoscan/core/compile.hpp>
#include <holoscan/core/connection_options.hpp>
#include <holoscan/core/domain/tensor.hpp>
#include <holoscan/core/errors.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/graph.hpp>
#include <holoscan/core/operator.hpp>
#include <holoscan/core/operator_spec.hpp>
#include <holoscan/core/payload_options.hpp>
#include <holoscan/core/run.hpp>
#include <holoscan/core/temporal_contract.hpp>
#include <holoscan/core/tensor_output_loan.hpp>
#include <holoscan/operators/tensor_preprocessor/tensor_preprocessor.hpp>
#include <holoscan/sensor_io/image_metadata.hpp>
#include <holoscan/sensor_io/sensor_schema_package.hpp>
#include <holoscan/time/realtime_clock.hpp>

namespace holoscan::ops::test_image {
namespace {

using namespace std::chrono_literals;

constexpr std::chrono::nanoseconds kFeedPeriod = 1ms;
constexpr std::chrono::seconds kRunTimeout = 30s;
constexpr std::size_t kTicks = 3U;
constexpr DLDataType kUInt8{kDLUInt, 8U, 1U};

// Explicit Tensor layout for Nv12_StridedBacking_Accepted.
struct StridedBacking {
  std::array<int64_t, 2> shape;
  std::array<int64_t, 2> byte_strides;
};

// Fixture describing a synthetic ImageT frame, for example Nv12_Bt601_ProducesExpectedShape.
struct ImageFrame {
  schema::ImageEncoding encoding{schema::ImageEncoding_CUSTOM};
  schema::ColorSpace color_space{schema::ColorSpace_UNSPECIFIED};
  int32_t width{};
  int32_t height{};
  std::vector<std::uint8_t> host_bytes;                 // Raw byte layout of the frame.
  std::vector<schema::ImagePlaneLayout> plane_layouts;  // Empty for single-plane encodings.
  std::optional<StridedBacking> strided_backing;
};

// Build a uniform NV12 frame: Y plane filled with `y_value`, CbCr plane filled with `chroma_value`.
[[nodiscard]] ImageFrame uniform_nv12(int32_t width, int32_t height, std::uint8_t y_value,
                                      std::uint8_t chroma_value, schema::ColorSpace cs) {
  const std::size_t y_bytes = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
  const std::size_t uv_bytes = y_bytes / 2U;  // 4:2:0 subsampling.
  ImageFrame frame;
  frame.encoding = schema::ImageEncoding_NV12;
  frame.color_space = cs;
  frame.width = width;
  frame.height = height;
  frame.host_bytes.resize(y_bytes + uv_bytes);
  std::fill_n(frame.host_bytes.begin(), y_bytes, y_value);
  std::fill_n(
      frame.host_bytes.begin() + static_cast<std::vector<std::uint8_t>::difference_type>(y_bytes),
      uv_bytes,
      chroma_value);
  frame.plane_layouts.push_back(
      schema::ImagePlaneLayout{0U, static_cast<std::uint32_t>(width), y_bytes});
  frame.plane_layouts.push_back(
      schema::ImagePlaneLayout{y_bytes, static_cast<std::uint32_t>(width), uv_bytes});
  return frame;
}

// Build a uniform I420 frame: Y filled with `y_value`, Cb filled with `cb`, Cr filled with `cr`.
[[nodiscard]] ImageFrame uniform_i420(int32_t width, int32_t height, std::uint8_t y_value,
                                      std::uint8_t cb, std::uint8_t cr) {
  const std::size_t y_bytes = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
  const std::size_t chroma_plane_bytes = y_bytes / 4U;
  ImageFrame frame;
  frame.encoding = schema::ImageEncoding_I420;
  frame.color_space = schema::ColorSpace_REC601;
  frame.width = width;
  frame.height = height;
  frame.host_bytes.resize(y_bytes + 2U * chroma_plane_bytes);
  auto* base = frame.host_bytes.data();
  std::fill_n(base, y_bytes, y_value);
  std::fill_n(base + y_bytes, chroma_plane_bytes, cb);
  std::fill_n(base + y_bytes + chroma_plane_bytes, chroma_plane_bytes, cr);
  frame.plane_layouts.push_back(
      schema::ImagePlaneLayout{0U, static_cast<std::uint32_t>(width), y_bytes});
  frame.plane_layouts.push_back(
      schema::ImagePlaneLayout{y_bytes, static_cast<std::uint32_t>(width / 2), chroma_plane_bytes});
  frame.plane_layouts.push_back(schema::ImagePlaneLayout{
      y_bytes + chroma_plane_bytes, static_cast<std::uint32_t>(width / 2), chroma_plane_bytes});
  return frame;
}

// Emits a fixed ImageT frame for Nv12_Bt601_ProducesExpectedShape and the other image runtime
// tests.
class ImageFeeder final : public holoscan::Operator<> {
 public:
  ImageFeeder(std::string port_name, ImageFrame frame, std::size_t ticks)
      : port_name_(std::move(port_name)), frame_(std::move(frame)), ticks_(ticks) {}

  void setup(holoscan::OperatorSpec& spec) override {
    const std::size_t max_bytes = frame_.host_bytes.size();
    holoscan::TensorRepresentation representation{.memory_kind = holoscan::MemoryKind::kCudaDevice,
                                                  .dtype = kUInt8};
    holoscan::TensorBounds bounds{.max_rank = 3U, .max_byte_span = max_bytes};
    std::array<holoscan::TensorAxisBounds, 2> axes{};
    if (const auto& backing = frame_.strided_backing) {
      for (std::size_t axis = 0; axis < axes.size(); ++axis) {
        axes[axis] = {static_cast<std::uint64_t>(backing->shape[axis]),
                      static_cast<std::uint64_t>(backing->byte_strides[axis])};
      }
      representation.rank = static_cast<std::uint32_t>(axes.size());
      representation.strides = holoscan::TensorStridePolicy::kBoundedStrided;
      bounds.max_rank = representation.rank;
      bounds.axes = axes;
    }
    spec.output(output_, port_name_)
        .produces_field(holoscan::schema::ImageFields::encoding, {frame_.encoding})
        .tensor_field(holoscan::schema::ImageTensorFields::data)
        .produces_tensor(holoscan::TensorOutputSpec{
            .representation = representation,
            .bounds = bounds,
            .storage = holoscan::TensorOutputStorage::kRuntimePool,
        });
  }

  [[nodiscard]] holoscan::Contract contract() const override {
    holoscan::Contract result;
    result.trigger(holoscan::OnClock{.period = kFeedPeriod});
    return result;
  }

  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context) override {
    if (sent_ >= ticks_) {
      return {};
    }
    auto* const stream = context.cuda_stream().get();
    if (stream == nullptr) {
      return holoscan::make_unexpected(holoscan::Error{holoscan::ErrorCode::kNotSupported});
    }
    // RGB8 has a packed rank-3 representation for projected Tensor inputs. Multi-plane formats
    // use a flat byte buffer by default or a strided Tensor when the test specifies one.
    const std::array<int64_t, 3> rgb_shape{frame_.height, frame_.width, 3};
    const std::array<int64_t, 1> flat_shape{static_cast<int64_t>(frame_.host_bytes.size())};
    holoscan::TensorLoanRequest request{.shape = flat_shape, .dtype = kUInt8};
    if (const auto& backing = frame_.strided_backing) {
      request.shape = backing->shape;
      request.byte_strides = holoscan::TensorByteStridesSpan{backing->byte_strides};
    } else if (frame_.encoding == holoscan::schema::ImageEncoding_RGB8) {
      request.shape = rgb_shape;
    }
    auto loan = output_.allocate_tensor(request);
    if (!loan) {
      return holoscan::make_unexpected(std::move(loan).error());
    }
    auto writer = loan->write(context.cuda_stream());
    if (!writer) {
      return holoscan::make_unexpected(std::move(writer).error());
    }
    if (writer->byte_size() != frame_.host_bytes.size()) {
      return holoscan::make_unexpected(
          holoscan::Error{holoscan::ErrorCode::kFailure, "unexpected ImageT backing span"});
    }
    if (cudaMemcpyAsync(writer->data(),
                        frame_.host_bytes.data(),
                        frame_.host_bytes.size(),
                        cudaMemcpyHostToDevice,
                        stream) != cudaSuccess) {
      return holoscan::make_unexpected(holoscan::Error{holoscan::ErrorCode::kFailure});
    }
    auto committed = std::move(*writer).commit();
    if (!committed) {
      return holoscan::make_unexpected(std::move(committed).error());
    }

    holoscan::schema::ImageT descriptor;
    descriptor.width = frame_.width;
    descriptor.height = frame_.height;
    descriptor.encoding = frame_.encoding;
    descriptor.color_space = frame_.color_space;
    descriptor.plane_layouts = frame_.plane_layouts;
    ++sent_;
    return output_.emit_tensor(std::move(*loan), descriptor);
  }

  [[nodiscard]] holoscan::Output<holoscan::schema::ImageT>* output_port() const {
    return const_cast<holoscan::Output<holoscan::schema::ImageT>*>(&output_);
  }

 private:
  std::string port_name_;
  ImageFrame frame_;
  std::size_t ticks_{};
  std::size_t sent_{};
  holoscan::Output<holoscan::schema::ImageT> output_;
};

struct Observation {
  static void reset() {
    const std::lock_guard lock(mutex);
    ticks = 0U;
    last_shape.clear();
    last_dtype = DLDataType{};
    last_host_bytes.clear();
  }

  static void record(const std::vector<int64_t>& shape, const DLDataType& dtype,
                     std::vector<std::uint8_t> bytes) {
    {
      const std::lock_guard lock(mutex);
      ++ticks;
      last_shape = shape;
      last_dtype = dtype;
      last_host_bytes = std::move(bytes);
    }
    ready.notify_all();
  }

  [[nodiscard]] static bool wait_for(std::size_t expected) {
    std::unique_lock lock(mutex);
    return ready.wait_for(lock, kRunTimeout, [expected] { return ticks >= expected; });
  }

  static inline std::mutex mutex;
  static inline std::condition_variable ready;
  static inline std::size_t ticks{};
  static inline std::vector<int64_t> last_shape;
  static inline DLDataType last_dtype{};
  static inline std::vector<std::uint8_t> last_host_bytes;
};

// Captures the generated CUDA Tensor for Nv12_UniformGray_ReferenceValues and related cases.
class Recorder final : public holoscan::Operator<> {
 public:
  void setup(holoscan::OperatorSpec& spec) override {
    spec.input(input, "input")
        .queue_depth(4U)
        .expects_tensor(holoscan::TensorInputSpec{
            .representation =
                holoscan::TensorRepresentation{
                    .memory_kind = holoscan::MemoryKind::kCudaDevice,
                },
        });
  }

  [[nodiscard]] holoscan::Contract contract() const override {
    holoscan::Contract result;
    result.trigger(holoscan::OnEach{input});
    return result;
  }

  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context) override {
    auto sample = input.receive_data();
    if (!sample) {
      return holoscan::make_unexpected(std::move(sample).error());
    }
    const holoscan::Tensor& tensor = *sample;
    // Copy device bytes to host so reference-value tests can inspect them.
    std::vector<std::uint8_t> host_bytes;
    std::size_t byte_size = 1U;
    for (const int64_t dim : tensor.shape()) {
      byte_size *= static_cast<std::size_t>(dim);
    }
    byte_size *= (tensor.dtype().bits + 7U) / 8U;
    host_bytes.resize(byte_size);
    auto* const stream = context.cuda_stream().get();
    if (cudaMemcpyAsync(
            host_bytes.data(), tensor.data(), byte_size, cudaMemcpyDeviceToHost, stream) !=
            cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
      return holoscan::make_unexpected(holoscan::Error{holoscan::ErrorCode::kFailure});
    }
    Observation::record(tensor.shape(), tensor.dtype(), std::move(host_bytes));
    return {};
  }

  holoscan::Input<holoscan::Tensor> input;
};

// Runs ImageFeeder -> TensorPreprocessorOp -> Recorder. When `params.input_kind == "tensor"`,
// the connection uses projection: the ImageT emitter's Tensor field is narrowed onto the
// operator's `.accepts_projected_tensor()`-annotated `Input<Tensor>` port. Otherwise the
// `Input<schema::ImageT>` port is used directly.
[[nodiscard]] bool run_image_pipeline(const TensorPreprocessorOpParams& params,
                                      const ImageFrame& frame, std::string& err_message,
                                      std::string_view expected_rejection = {}) {
  Observation::reset();
  const bool use_projection = params.input_kind == "tensor";
  try {
    // feeder --ImageT (or projected CUDA Tensor)--> pre --RGB Tensor--> sink
    holoscan::Graph graph{"tensor-preprocessor-image-test"};
    const auto pre = graph.op<TensorPreprocessorOp>("pre", params);
    const auto feeder = graph.op<ImageFeeder>("feeder", params.input_port_name, frame, kTicks);
    const auto sink = graph.op<Recorder>("sink");

    if (use_projection) {
      // Projection: the emitter's Output<schema::ImageT>'s Tensor field is narrowed onto the
      // operator's `.accepts_projected_tensor()`-annotated `Input<Tensor>` port.
      graph.add_flow(*feeder->output_port(),
                     *pre->input_port(),
                     holoscan::ConnectionOptions{.queue_depth = 4U});
    } else {
      graph.add_flow(*feeder->output_port(),
                     *pre->image_input_port(),
                     holoscan::ConnectionOptions{.queue_depth = 4U});
    }
    graph.add_flow(
        *pre->output_port(), sink->input, holoscan::ConnectionOptions{.queue_depth = 4U});

    graph.set_default_clock(graph.add_clock<holoscan::RealtimeClock>("clock"));

    holoscan::CompileOptions options;

    options.missing_tensor_evidence = holoscan::MissingEvidencePolicy::kReject;

    options.missing_field_evidence = holoscan::MissingEvidencePolicy::kReject;
    options.deployment.bind_tensor_output_device(holoscan::TensorOutputDevicePlacement{
        .operator_path = "feeder",
        .output_port = params.input_port_name,
        .device = holoscan::DeviceId{0},
    });
    options.deployment.bind_tensor_output_device(holoscan::TensorOutputDevicePlacement{
        .operator_path = "pre",
        .output_port = params.output_port_name,
        .device = holoscan::DeviceId{0},
    });

    const holoscan::ExecutionPlan plan = holoscan::compile(graph, std::move(options));
    if (!plan.ok()) {
      err_message = "compile failed: " + std::string(plan.json());
      return false;
    }
    holoscan::RunSession session = holoscan::run_async(plan);
    if (!expected_rejection.empty()) {
      if (!session.wait_for(kRunTimeout)) {
        session.request_stop();
        session.wait();
        err_message = "session did not terminate after receiving the image";
        return false;
      }
      const bool rejected =
          session.termination() == holoscan::RunTermination::kFailed &&
          std::ranges::any_of(session.diagnostics(), [&](const holoscan::Diagnostic& diagnostic) {
            return diagnostic.token == "RUNTIME_OPERATOR_CALLBACK_FAILED" && diagnostic.detail &&
                   diagnostic.detail->operator_path == "pre" &&
                   diagnostic.detail->error.code == holoscan::ErrorCode::kNotSupported &&
                   diagnostic.detail->error.message.find(expected_rejection) != std::string::npos;
          });
      if (!rejected) {
        err_message = "expected the preprocessor to reject the image layout";
      }
      return rejected;
    }
    const bool complete = Observation::wait_for(kTicks);
    session.request_stop();
    session.wait();
    if (!complete) {
      err_message = "sink did not observe expected ticks within timeout";
      return false;
    }
    return true;
  } catch (const std::exception& exception) {
    err_message = std::string("exception: ") + exception.what();
    return false;
  }
}

}  // namespace

// ---------------------------------------------------------------------------------------------
// NV12 via ImageT, BT.601 (default NPP dispatcher)
// ---------------------------------------------------------------------------------------------

// REQ: COMPILE-119
TEST(TensorPreprocessorImageRuntime, Nv12_Bt601_ProducesExpectedShape) {
  TensorPreprocessorOpParams params;
  params.input_kind = "image";
  params.output_width = 128;
  params.output_height = 128;
  params.output_pix_fmt = "rgb_u8";
  params.output_layout = "nhwc";
  params.prepend_batch_dim = false;
  params.yuv_matrix = "bt601";

  std::string err;
  ASSERT_TRUE(run_image_pipeline(
      params, uniform_nv12(320, 240, 128U, 128U, schema::ColorSpace_REC601), err))
      << err;

  const std::lock_guard lock(Observation::mutex);
  EXPECT_EQ(Observation::ticks, kTicks);
  const std::vector<int64_t> expected_shape{128, 128, 3};
  EXPECT_EQ(Observation::last_shape, expected_shape);
  EXPECT_EQ(Observation::last_dtype.code, kDLUInt);
  EXPECT_EQ(Observation::last_dtype.bits, 8U);
}

TEST(TensorPreprocessorImageRuntime, Nv12_UnequalPlanePitches_AreRejected) {
  // Key setup: the schema admits the two planes with independent strides.
  constexpr int32_t kWidth = 64;
  constexpr int32_t kHeight = 64;
  constexpr std::uint32_t kYPitch = 128U;
  constexpr std::uint32_t kCbCrPitch = 64U;
  const std::size_t y_bytes = static_cast<std::size_t>(kYPitch) * kHeight;
  const std::size_t cbcr_bytes = static_cast<std::size_t>(kCbCrPitch) * (kHeight / 2);

  ImageFrame frame = uniform_nv12(kWidth, kHeight, 128U, 128U, schema::ColorSpace_REC601);
  frame.host_bytes.assign(y_bytes + cbcr_bytes, 128U);
  frame.plane_layouts.clear();
  frame.plane_layouts.push_back(schema::ImagePlaneLayout{0U, kYPitch, y_bytes});
  frame.plane_layouts.push_back(schema::ImagePlaneLayout{y_bytes, kCbCrPitch, cbcr_bytes});

  TensorPreprocessorOpParams params;
  params.input_kind = "image";
  params.output_width = 64;
  params.output_height = 64;
  params.output_pix_fmt = "rgb_u8";
  params.output_layout = "nhwc";
  params.prepend_batch_dim = false;
  params.yuv_matrix = "bt601";

  std::string err;
  // Key assertions: the preprocessor reports the pitch mismatch before producing any output.
  ASSERT_TRUE(run_image_pipeline(params, frame, err, "NV12 ImageT requires equal Y and CbCr"))
      << err;
  const std::lock_guard lock(Observation::mutex);
  EXPECT_EQ(Observation::ticks, 0U);
}

// A padded NV12 frame: both planes use a 80-byte pitch for 64-byte rows. Each plane's last row
// ends at its last readable byte, with no trailing padding, which the schema accepts. The op must
// not require stride * rows bytes for these planes.
TEST(TensorPreprocessorImageRuntime, Nv12_PaddedPlanes_LastRowWithoutPadding_Accepted) {
  constexpr int32_t kWidth = 64;
  constexpr int32_t kHeight = 64;
  constexpr std::size_t kRows = 64U;
  constexpr std::size_t kChromaRows = kRows / 2U;
  constexpr std::size_t kPitch = 80U;
  constexpr std::size_t kRowBytes = 64U;
  const std::size_t y_size = (kRows - 1U) * kPitch + kRowBytes;
  const std::size_t uv_size = (kChromaRows - 1U) * kPitch + kRowBytes;
  const std::size_t uv_offset = kPitch * kRows;

  ImageFrame frame = uniform_nv12(kWidth, kHeight, 128U, 128U, schema::ColorSpace_REC601);
  frame.host_bytes.assign(uv_offset + uv_size, 128U);
  frame.plane_layouts.clear();
  frame.plane_layouts.push_back(schema::ImagePlaneLayout{0U, kPitch, y_size});
  frame.plane_layouts.push_back(schema::ImagePlaneLayout{uv_offset, kPitch, uv_size});

  TensorPreprocessorOpParams params;
  params.input_kind = "image";
  params.output_width = 64;
  params.output_height = 64;
  params.output_pix_fmt = "rgb_u8";
  params.output_layout = "nhwc";
  params.prepend_batch_dim = false;
  params.yuv_matrix = "bt601";

  std::string err;
  ASSERT_TRUE(run_image_pipeline(params, frame, err)) << err;
  const std::lock_guard lock(Observation::mutex);
  EXPECT_EQ(Observation::ticks, kTicks);
}

// feeder --ImageT (strided CUDA Tensor)--> pre --RGB Tensor--> sink
TEST(TensorPreprocessorImageRuntime, Nv12_StridedBacking_Accepted) {
  constexpr int32_t kWidth = 64;
  constexpr int32_t kHeight = 64;
  constexpr int64_t kPitch = 80;
  constexpr int64_t kChromaRows = kHeight / 2;
  constexpr int64_t kCbCrOffset = kHeight * kPitch;
  constexpr int64_t kYSpan = (kHeight - 1) * kPitch + kWidth;
  constexpr int64_t kCbCrSpan = (kChromaRows - 1) * kPitch + kWidth;

  // Key setup: the Tensor's logical bytes stop before the final chroma row. Its strided byte
  // span reaches that row exactly. The other padded-frame test uses a flat Tensor backing.
  ImageFrame frame = uniform_nv12(kWidth, kHeight, 128U, 128U, schema::ColorSpace_REC601);
  frame.strided_backing = StridedBacking{{kHeight + kChromaRows, kWidth}, {kPitch, 1}};
  frame.host_bytes.assign(kCbCrOffset + kCbCrSpan, 128U);
  frame.plane_layouts = {{0U, kPitch, kYSpan}, {kCbCrOffset, kPitch, kCbCrSpan}};

  TensorPreprocessorOpParams params;
  params.input_kind = "image";
  params.output_width = kWidth;
  params.output_height = kHeight;
  params.output_pix_fmt = "rgb_u8";
  params.output_layout = "nhwc";
  params.prepend_batch_dim = false;

  std::string err;
  ASSERT_TRUE(run_image_pipeline(params, frame, err)) << err;
  const std::lock_guard lock(Observation::mutex);
  // Key assertions: the true backing span is admitted and the converter consumes the frame.
  EXPECT_EQ(Observation::ticks, kTicks);
  EXPECT_EQ(Observation::last_shape, (std::vector<int64_t>{kHeight, kWidth, 3}));
}

// ---------------------------------------------------------------------------------------------
// NV12 via ImageT, BT.709 (nppiNV12ToRGB_709CSC_... variant)
// ---------------------------------------------------------------------------------------------

// REQ: COMPILE-119
TEST(TensorPreprocessorImageRuntime, Nv12_Bt709_ProducesExpectedShape) {
  TensorPreprocessorOpParams params;
  params.input_kind = "image";
  params.output_width = 128;
  params.output_height = 128;
  params.output_pix_fmt = "rgb_u8";
  params.output_layout = "nhwc";
  params.prepend_batch_dim = false;
  // yuv_matrix is not set explicitly; the ImageT color_space REC709 field selects BT.709 for
  // this frame regardless of the operator's yaml default.

  std::string err;
  ASSERT_TRUE(run_image_pipeline(
      params, uniform_nv12(320, 240, 128U, 128U, schema::ColorSpace_REC709), err))
      << err;

  const std::lock_guard lock(Observation::mutex);
  EXPECT_EQ(Observation::ticks, kTicks);
  const std::vector<int64_t> expected_shape{128, 128, 3};
  EXPECT_EQ(Observation::last_shape, expected_shape);
}

// ---------------------------------------------------------------------------------------------
// I420 via ImageT, BT.601
// ---------------------------------------------------------------------------------------------

// REQ: COMPILE-119
TEST(TensorPreprocessorImageRuntime, I420_Bt601_ProducesExpectedShape) {
  TensorPreprocessorOpParams params;
  params.input_kind = "image";
  params.output_width = 128;
  params.output_height = 128;
  params.output_pix_fmt = "rgb_u8";
  params.output_layout = "nhwc";
  params.prepend_batch_dim = false;

  std::string err;
  ASSERT_TRUE(run_image_pipeline(params, uniform_i420(320, 240, 128U, 128U, 128U), err)) << err;

  const std::lock_guard lock(Observation::mutex);
  EXPECT_EQ(Observation::ticks, kTicks);
  const std::vector<int64_t> expected_shape{128, 128, 3};
  EXPECT_EQ(Observation::last_shape, expected_shape);
}

// ---------------------------------------------------------------------------------------------
// Reference value: uniform Y=128, Cb=Cr=128 -> RGB(128, 128, 128) within tolerance.
// The BT.601 / BT.709 CSC both map neutral chroma at mid-luma to gray, so the assertion is
// matrix-agnostic. Tolerance covers rounding + bilinear-resize interpolation noise.
// ---------------------------------------------------------------------------------------------

// REQ: COMPILE-119
TEST(TensorPreprocessorImageRuntime, Nv12_UniformGray_ReferenceValues) {
  TensorPreprocessorOpParams params;
  params.input_kind = "image";
  params.output_width = 32;
  params.output_height = 32;
  params.output_pix_fmt = "rgb_u8";
  params.output_layout = "nhwc";
  params.prepend_batch_dim = false;

  std::string err;
  ASSERT_TRUE(
      run_image_pipeline(params, uniform_nv12(64, 64, 128U, 128U, schema::ColorSpace_REC601), err))
      << err;

  const std::lock_guard lock(Observation::mutex);
  ASSERT_FALSE(Observation::last_host_bytes.empty());
  // Sample the center pixel to skip any interpolation edges. NHWC layout with 3 bytes/pixel.
  constexpr std::size_t center_row = 16;
  constexpr std::size_t center_col = 16;
  constexpr std::size_t idx = (center_row * 32U + center_col) * 3U;
  const std::uint8_t r = Observation::last_host_bytes[idx];
  const std::uint8_t g = Observation::last_host_bytes[idx + 1U];
  const std::uint8_t b = Observation::last_host_bytes[idx + 2U];
  // Uniform gray input should decode to gray output within 4 LSB.
  EXPECT_NEAR(static_cast<int>(r), 128, 4);
  EXPECT_NEAR(static_cast<int>(g), 128, 4);
  EXPECT_NEAR(static_cast<int>(b), 128, 4);
}

// ---------------------------------------------------------------------------------------------
// Projection: an upstream Output<schema::ImageT> connects to Input<Tensor>.accepts_projected_
// tensor() and the operator processes the projected Tensor field as RGB24.
// ---------------------------------------------------------------------------------------------

namespace {

// Build a uniform interleaved-RGB8 frame (rank-3 [H, W, 3]-shaped bytes). Encoding is RGB8
// so the projected Tensor is interpreted as HWC RGB.
[[nodiscard]] ImageFrame uniform_rgb8(int32_t width, int32_t height, std::uint8_t r, std::uint8_t g,
                                      std::uint8_t b) {
  ImageFrame frame;
  frame.encoding = schema::ImageEncoding_RGB8;
  frame.color_space = schema::ColorSpace_SRGB;
  frame.width = width;
  frame.height = height;
  const std::size_t pixels = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
  frame.host_bytes.resize(pixels * 3U);
  for (std::size_t i = 0; i < pixels; ++i) {
    frame.host_bytes[i * 3U + 0U] = r;
    frame.host_bytes[i * 3U + 1U] = g;
    frame.host_bytes[i * 3U + 2U] = b;
  }
  return frame;
}

}  // namespace

// REQ: COMPILE-119
TEST(TensorPreprocessorImageRuntime, Rgb8_Projection_ProducesExpectedShape) {
  TensorPreprocessorOpParams params;
  params.input_kind = "tensor";  // Selects the projection path with .accepts_projected_tensor().
  params.input_pix_fmt = "rgb24";
  params.output_width = 64;
  params.output_height = 64;
  params.output_pix_fmt = "rgb_u8";
  params.output_layout = "nhwc";
  params.prepend_batch_dim = false;

  std::string err;
  ASSERT_TRUE(run_image_pipeline(params, uniform_rgb8(96, 96, 200U, 100U, 50U), err)) << err;

  const std::lock_guard lock(Observation::mutex);
  EXPECT_EQ(Observation::ticks, kTicks);
  const std::vector<int64_t> expected_shape{64, 64, 3};
  EXPECT_EQ(Observation::last_shape, expected_shape);
  ASSERT_FALSE(Observation::last_host_bytes.empty());
  // Center pixel should retain the input color within a small tolerance (bilinear noise).
  constexpr std::size_t idx = (32U * 64U + 32U) * 3U;
  EXPECT_NEAR(static_cast<int>(Observation::last_host_bytes[idx + 0U]), 200, 4);
  EXPECT_NEAR(static_cast<int>(Observation::last_host_bytes[idx + 1U]), 100, 4);
  EXPECT_NEAR(static_cast<int>(Observation::last_host_bytes[idx + 2U]), 50, 4);
}

}  // namespace holoscan::ops::test_image
