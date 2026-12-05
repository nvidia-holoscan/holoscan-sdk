/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <holoscan/core/port.hpp>
#include <holoscan/core/sample.hpp>
#include <holoscan/memory/tensor_storage.hpp>
#include <holoscan/sensor_io/image_metadata.hpp>
#include <holoscan/sensor_io/sensor_schema_package.hpp>

namespace holoscan::sensor_io {
namespace {

// Retain real bytes through the public wrapping API and count the final backing release.
// Representative test: ReusedSlotRecoversAcrossPlanarAndPaddedLayouts.
expected<Tensor, Error> image_backing(const std::span<const std::int64_t> shape,
                                      const DLDataType dtype, const TensorByteStridesView strides,
                                      const std::shared_ptr<std::vector<std::uint8_t>>& bytes,
                                      const std::shared_ptr<std::atomic<int>>& released) {
  return make_tensor(shape,
                     dtype,
                     strides,
                     MemoryStorageType::kSystem,
                     bytes->data(),
                     [bytes, released](void*) -> expected<void, Error> {
                       // The capture keeps the allocation alive through MemoryBuffer retirement.
                       (void)bytes;
                       released->fetch_add(1);
                       return {};
                     });
}

// Reuse the same public Image sample address, releasing it on every assertion path.
// Representative test: ReusedSlotRecoversAcrossPlanarAndPaddedLayouts.
class PreparedImageReceive {
 public:
  explicit PreparedImageReceive(const holoscan::detail::RuntimePortTypeOps& ops)
      : ops_(ops),
        arena_((ops.sample_size + sizeof(std::max_align_t) - 1U) / sizeof(std::max_align_t)) {}
  ~PreparedImageReceive() {
    if (prepared_) {
      if (ops_.destroy_sample_storage != nullptr) {
        ops_.destroy_sample_storage(arena_.data());
      } else {
        ops_.destroy_sample(arena_.data());
      }
    }
  }
  PreparedImageReceive(const PreparedImageReceive&) = delete;
  PreparedImageReceive& operator=(const PreparedImageReceive&) = delete;
  expected<void, Error> prepare() {
    if (ops_.sample_alignment > alignof(std::max_align_t)) {
      return make_unexpected(Error{ErrorCode::kInvalidArgument});
    }
    auto result = ops_.prepare_sample_storage(arena_.data());
    prepared_ = result.has_value();
    return result;
  }
  void* storage() { return arena_.data(); }
  Sample<schema::ImageT>& sample() {
    return *std::launder(reinterpret_cast<Sample<schema::ImageT>*>(arena_.data()));
  }
  void reset() { ops_.reset_sample_storage(arena_.data()); }

 private:
  const holoscan::detail::RuntimePortTypeOps& ops_;
  std::vector<std::max_align_t> arena_;
  bool prepared_{};
};

// REQ: SENSOR-IO-010
// REQ: TENSOR-SCHEMA-005
TEST(ImageMetadataRoundTrip, ReusedSlotRecoversAcrossPlanarAndPaddedLayouts) {
  const auto* ops = holoscan::detail::runtime_port_type_ops<schema::ImageT>();
  ASSERT_NE(ops, nullptr);
  ASSERT_NE(ops->prepare_sample_storage, nullptr);
  ASSERT_NE(ops->reset_sample_storage, nullptr);
  PreparedImageReceive slot{*ops};
  ASSERT_TRUE(slot.prepare());
  auto first_released = std::make_shared<std::atomic<int>>(0);
  auto wrong_released = std::make_shared<std::atomic<int>>(0);
  auto second_released = std::make_shared<std::atomic<int>>(0);
  // Key setup: one prepared receive slot crosses an odd, padded P010 layout, an inconsistent
  // resolved backing, then a padded vectorized CUSTOM layout with absent optional metadata.
  //   encode/parse + descriptor --> slot[P010] --reject mismatch--> reset --> slot[CUSTOM]
  {
    constexpr std::array<std::int64_t, 1U> shape{64};
    constexpr DLDataType dtype{.code = kDLUInt, .bits = 8U, .lanes = 1U};
    auto bytes = std::make_shared<std::vector<std::uint8_t>>(64U, 0x31U);
    auto tensor = image_backing(shape, dtype, std::nullopt, bytes, first_released);
    ASSERT_TRUE(tensor);
    const schema::ImageMetadataOptions options{
        .height = 3,
        .width = 5,
        .encoding = schema::ImageEncoding_P010,
        .capture_timestamp_ns = 500,
        .frame_id = "camera/p010",
        .device_sequence = 77,
        .color_space = schema::ColorSpace_REC2020_PQ,
        .significant_bits = 10,
        .roi_offset_x = 2,
        .roi_offset_y = 4,
        .plane_layouts = {schema::ImagePlaneLayout{0, 12, 34},
                          schema::ImagePlaneLayout{36, 14, 26}},
        .exposure_time_ns = 900,
        .gain = 1.5F};
    auto encoded = schema::build_image_metadata(*tensor, options);
    ASSERT_TRUE(encoded) << runtime_error_message(encoded.error());
    auto parsed = schema::parse_image_metadata(*encoded);
    ASSERT_TRUE(parsed);
    auto layout = schema::image_tensor_metadata(*parsed);
    ASSERT_TRUE(layout);
    EXPECT_EQ(layout->rank, 1U);
    EXPECT_EQ(layout->byte_size, 64U);
    EXPECT_EQ(parsed->image->plane_layouts()->Get(1)->offset_bytes(), 36U);
    schema::ImageT source{};
    source.data = std::make_shared<Tensor>(std::move(*tensor));
    source.height = options.height;
    source.width = options.width;
    source.encoding = options.encoding;
    source.color_space = options.color_space;
    source.significant_bits = options.significant_bits;
    source.roi_offset_x = options.roi_offset_x;
    source.roi_offset_y = options.roi_offset_y;
    source.plane_layouts = options.plane_layouts;
    source.exposure_time_ns = options.exposure_time_ns;
    source.gain = options.gain;
    source.header = std::make_shared<schema::HeaderT>();
    source.header->frame_id = options.frame_id;
    source.header->capture_timestamp_ns = options.capture_timestamp_ns;
    source.header->device_sequence = options.device_sequence;
    source.header->stamp = std::make_shared<schema::TimeT>();
    source.header->stamp->time_ns = 600;
    source.header->stamp->acqtime_ns = 500;
    const SampleMetadata metadata{.sequence = 17,
                                  .capture_timestamp_ns = 500,
                                  .source_clock_id = ClockId{3},
                                  .trace_id = 91,
                                  .frame_id = 79,
                                  .byte_size = 64,
                                  .flags = SampleFlags::kDegraded};
    std::vector<std::max_align_t> wire_words((ops->wire_capacity + sizeof(std::max_align_t) - 1U) /
                                             sizeof(std::max_align_t));
    auto wire = std::as_writable_bytes(std::span{wire_words}).first(ops->wire_capacity);
    ASSERT_TRUE(ops->encode_descriptor_tensor_sample(&source, metadata, 1U, wire));
    ASSERT_TRUE(ops->assign_descriptor_tensor_sample(
        slot.storage(),
        wire,
        *source.data,
        holoscan::detail::DescriptorTensorWireMetadata{metadata},
        holoscan::detail::DescriptorTensorSampleMetadata{metadata}));
    constexpr std::array<std::int64_t, 1U> wrong_shape{24};
    auto wrong_bytes = std::make_shared<std::vector<std::uint8_t>>(24U, 0x99U);
    auto wrong = image_backing(wrong_shape, dtype, std::nullopt, wrong_bytes, wrong_released);
    ASSERT_TRUE(wrong);
    auto rejected = ops->assign_descriptor_tensor_sample(
        slot.storage(),
        wire,
        *wrong,
        holoscan::detail::DescriptorTensorWireMetadata{metadata},
        holoscan::detail::DescriptorTensorSampleMetadata{metadata});
    ASSERT_FALSE(rejected);
    EXPECT_EQ(rejected.error().code, ErrorCode::kProtocolError);
    EXPECT_EQ(slot.sample().metadata.sequence, 17U);
    EXPECT_EQ(slot.sample().data.header->frame_id, options.frame_id);
    EXPECT_EQ(slot.sample().data.data->data(), source.data->data());
  }
  // Temporary producers and parsed wire views are gone; the sample still owns data and metadata.
  EXPECT_EQ(wrong_released->load(), 1);
  EXPECT_EQ(first_released->load(), 0);
  EXPECT_EQ(slot.sample().data.header->capture_timestamp_ns, 500);
  EXPECT_EQ(slot.sample().data.header->device_sequence, 77U);
  EXPECT_EQ(slot.sample().data.header->stamp->time_ns, 600);
  EXPECT_EQ(slot.sample().data.plane_layouts.size(), 2U);
  EXPECT_EQ(slot.sample().data.significant_bits, 10U);
  EXPECT_EQ(slot.sample().metadata.flags, SampleFlags::kDegraded);
  EXPECT_EQ(slot.sample().metadata.trace_id, 91U);
  EXPECT_EQ(static_cast<const std::uint8_t*>(slot.sample().data.data->data())[61], 0x31U);
  slot.reset();
  EXPECT_EQ(first_released->load(), 1);
  {
    constexpr std::array<std::int64_t, 2U> shape{2, 3};
    constexpr std::array<std::int64_t, 2U> strides{16, 4};
    constexpr DLDataType dtype{.code = kDLUInt, .bits = 8U, .lanes = 4U};
    auto bytes = std::make_shared<std::vector<std::uint8_t>>(28U, 0xEEU);
    for (std::size_t row = 0; row < 2U; ++row) {
      for (std::size_t byte = 0; byte < 12U; ++byte) {
        (*bytes)[row * 16U + byte] = static_cast<std::uint8_t>(row * 40U + byte);
      }
    }
    auto tensor = image_backing(shape,
                                dtype,
                                TensorByteStridesView{std::span<const std::int64_t>{strides}},
                                bytes,
                                second_released);
    ASSERT_TRUE(tensor);
    auto encoded = schema::build_image_metadata(*tensor, {.height = 2, .width = 3});
    ASSERT_TRUE(encoded);
    auto parsed = schema::parse_image_metadata(*encoded);
    ASSERT_TRUE(parsed);
    auto layout = schema::image_tensor_metadata(*parsed);
    ASSERT_TRUE(layout);
    EXPECT_EQ(layout->rank, 2U);
    EXPECT_EQ(layout->byte_size, 24U);
    EXPECT_EQ(layout->dtype.lanes, 4U);
    EXPECT_TRUE(layout->has_explicit_strides);
    EXPECT_EQ(layout->dlpack_strides[0], 4);
    schema::ImageT source{};
    source.data = std::make_shared<Tensor>(std::move(*tensor));
    source.height = 2;
    source.width = 3;
    const SampleMetadata metadata{.sequence = 18, .byte_size = 24};
    std::vector<std::max_align_t> wire_words((ops->wire_capacity + sizeof(std::max_align_t) - 1U) /
                                             sizeof(std::max_align_t));
    auto wire = std::as_writable_bytes(std::span{wire_words}).first(ops->wire_capacity);
    ASSERT_TRUE(ops->encode_descriptor_tensor_sample(&source, metadata, 1U, wire));
    ASSERT_TRUE(ops->assign_descriptor_tensor_sample(
        slot.storage(),
        wire,
        *source.data,
        holoscan::detail::DescriptorTensorWireMetadata{metadata},
        holoscan::detail::DescriptorTensorSampleMetadata{metadata}));
  }
  // Key assertion: failed replacement preserved the first sample, reset released it once, and the
  // valid next sample owns its padded bytes while every formerly populated optional field clears.
  const auto& received = slot.sample();
  EXPECT_EQ(received.metadata.sequence, 18U);
  EXPECT_EQ(received.metadata.flags, SampleFlags::kNone);
  EXPECT_EQ(received.metadata.trace_id, 0U);
  EXPECT_EQ(received.data.header->frame_id, "");
  EXPECT_EQ(received.data.header->capture_timestamp_ns, 0);
  EXPECT_EQ(received.data.header->device_sequence, 0U);
  EXPECT_EQ(received.data.header->stamp->time_ns, 0);
  EXPECT_EQ(received.data.exposure_time_ns, 0);
  EXPECT_EQ(received.data.gain, 0.0F);
  EXPECT_EQ(received.data.roi_offset_x, 0);
  EXPECT_EQ(received.data.roi_offset_y, 0);
  EXPECT_TRUE(received.data.plane_layouts.empty());
  EXPECT_EQ(received.data.color_space, schema::ColorSpace_UNSPECIFIED);
  EXPECT_EQ(received.data.data->strides(), (std::vector<std::int64_t>{16, 4}));
  EXPECT_EQ(received.data.data->nbytes(), 24);
  EXPECT_EQ(static_cast<const std::uint8_t*>(received.data.data->data())[27], 51U);
  Tensor retained = *received.data.data;
  slot.reset();
  EXPECT_EQ(second_released->load(), 0);
  EXPECT_EQ(static_cast<const std::uint8_t*>(retained.data())[16], 40U);
  retained = Tensor{};
  EXPECT_EQ(second_released->load(), 1);
}

// One invalid authoring fact per case, exercised through the public encoding boundary.
// Representative test: RejectsAttributedFactAndAcceptsValidMetadataAfterward.
enum class ImageAuthoringFault {
  kDimensions,
  kEncoding,
  kColorSpace,
  kRoiOffset,
  kExposureTime,
  kGainNaN,
  kGainNegative,
  kSignificantBits,
  kElementType,
  kElementLanes,
  kPlaneCountExceedsBound,
  kPlaneRowStrideZero,
  kPlaneSizeZero,
  kPlaneExtentOverflow,
  kPlaneOutsideTensor,
  kFrameOutsideTensor,
  kPlaneOverlap,
  kPlaneLayoutsForbidden,
  kPlaneLayoutsMissing,
  kPlaneCountMismatch,
  kPlaneRowStrideTooSmall,
  kPlaneSizeTooSmall
};
struct ImageAuthoringFaultCase {
  const char* name;
  ImageAuthoringFault fault;
  const char* message;
};
class ImageFactAdmission : public testing::TestWithParam<ImageAuthoringFaultCase> {};

// REQ: SENSOR-IO-010
TEST_P(ImageFactAdmission, RejectsAttributedFactAndAcceptsValidMetadataAfterward) {
  // Key setup: start with valid MONO8 metadata and real backing; corrupt one authoring fact.
  using Fault = ImageAuthoringFault;
  constexpr std::array<std::int64_t, 1U> shape{64};
  const bool float_storage = GetParam().fault == Fault::kElementType;
  const DLDataType dtype{
      .code = static_cast<std::uint8_t>(float_storage ? kDLFloat : kDLUInt),
      .bits = static_cast<std::uint8_t>(float_storage ? 32U : 8U),
      .lanes = static_cast<std::uint16_t>(GetParam().fault == Fault::kElementLanes ? 2U : 1U)};
  auto bytes = std::make_shared<std::vector<std::uint8_t>>(256U, 0x5AU);
  auto released = std::make_shared<std::atomic<int>>(0);
  auto tensor = image_backing(shape, dtype, std::nullopt, bytes, released);
  ASSERT_TRUE(tensor);
  const schema::ImageMetadataOptions valid{.height = 2,
                                           .width = 2,
                                           .encoding = float_storage ? schema::ImageEncoding_MONO32F
                                                       : GetParam().fault == Fault::kElementLanes
                                                           ? schema::ImageEncoding_CUSTOM
                                                           : schema::ImageEncoding_MONO8};
  auto invalid = valid;
  invalid.encoding = schema::ImageEncoding_MONO8;
  const auto custom_planes = [&](std::vector<schema::ImagePlaneLayout> planes) {
    invalid.encoding = schema::ImageEncoding_CUSTOM;
    invalid.plane_layouts = std::move(planes);
  };
  switch (GetParam().fault) {
    case Fault::kDimensions:
      invalid.width = 0;
      break;
    case Fault::kEncoding:
      invalid.encoding = static_cast<schema::ImageEncoding>(schema::ImageEncoding_MAX + 1);
      break;
    case Fault::kColorSpace:
      invalid.color_space = static_cast<schema::ColorSpace>(schema::ColorSpace_MAX + 1);
      break;
    case Fault::kRoiOffset:
      invalid.roi_offset_x = -1;
      break;
    case Fault::kExposureTime:
      invalid.exposure_time_ns = -1;
      break;
    case Fault::kGainNaN:
      invalid.gain = std::numeric_limits<float>::quiet_NaN();
      break;
    case Fault::kGainNegative:
      invalid.gain = -1.0F;
      break;
    case Fault::kSignificantBits:
      invalid.significant_bits = 9U;
      break;
    case Fault::kElementType:
      invalid.encoding = schema::ImageEncoding_MONO16;
      break;
    case Fault::kElementLanes:
      break;
    case Fault::kPlaneCountExceedsBound:
      custom_planes({{0, 2, 4}, {8, 2, 4}, {16, 2, 4}, {24, 2, 4}, {32, 2, 4}});
      break;
    case Fault::kPlaneRowStrideZero:
      custom_planes({{0, 0, 4}});
      break;
    case Fault::kPlaneSizeZero:
      custom_planes({{0, 2, 0}});
      break;
    case Fault::kPlaneExtentOverflow:
      custom_planes({{std::numeric_limits<std::uint64_t>::max() - 1U, 2, 4}});
      break;
    case Fault::kPlaneOutsideTensor:
      custom_planes({{63, 2, 4}});
      break;
    case Fault::kFrameOutsideTensor:
      invalid.height = 9;
      invalid.width = 8;
      break;
    case Fault::kPlaneOverlap:
      custom_planes({{0, 2, 4}, {2, 2, 4}});
      break;
    case Fault::kPlaneLayoutsForbidden:
      invalid.plane_layouts = {{0, 2, 4}};
      break;
    case Fault::kPlaneLayoutsMissing:
      invalid.encoding = schema::ImageEncoding_NV12;
      break;
    case Fault::kPlaneCountMismatch:
      invalid.encoding = schema::ImageEncoding_NV12;
      invalid.plane_layouts = {{0, 2, 4}};
      break;
    case Fault::kPlaneRowStrideTooSmall:
      invalid.encoding = schema::ImageEncoding_NV12;
      invalid.plane_layouts = {{0, 1, 4}, {4, 2, 2}};
      break;
    case Fault::kPlaneSizeTooSmall:
      invalid.encoding = schema::ImageEncoding_NV12;
      invalid.plane_layouts = {{0, 2, 3}, {4, 2, 2}};
      break;
  }
  auto rejected = schema::build_image_metadata(*tensor, invalid);
  // Key assertion: the public checked error names this fact, and ordinary encoding remains usable.
  ASSERT_FALSE(rejected);
  EXPECT_EQ(rejected.error().code, ErrorCode::kInvalidArgument);
  EXPECT_EQ(rejected.error().message, GetParam().message);
  auto encoded = schema::build_image_metadata(*tensor, valid);
  ASSERT_TRUE(encoded) << runtime_error_message(encoded.error());
  EXPECT_TRUE(schema::parse_image_metadata(*encoded));
  EXPECT_EQ(static_cast<const std::uint8_t*>(tensor->data())[0], 0x5AU);
}

INSTANTIATE_TEST_SUITE_P(
    InvalidFacts, ImageFactAdmission,
    testing::Values(
        ImageAuthoringFaultCase{"Dimensions",
                                ImageAuthoringFault::kDimensions,
                                "Image metadata height and width must be > 0"},
        ImageAuthoringFaultCase{
            "Encoding", ImageAuthoringFault::kEncoding, "Image metadata encoding is invalid"},
        ImageAuthoringFaultCase{"ColorSpace",
                                ImageAuthoringFault::kColorSpace,
                                "Image metadata color space is invalid"},
        ImageAuthoringFaultCase{"RoiOffset",
                                ImageAuthoringFault::kRoiOffset,
                                "Image metadata ROI offsets must be >= 0"},
        ImageAuthoringFaultCase{"ExposureTime",
                                ImageAuthoringFault::kExposureTime,
                                "Image metadata exposure time must be >= 0"},
        ImageAuthoringFaultCase{"GainNaN",
                                ImageAuthoringFault::kGainNaN,
                                "Image metadata gain must be finite and >= 0"},
        ImageAuthoringFaultCase{"GainNegative",
                                ImageAuthoringFault::kGainNegative,
                                "Image metadata gain must be finite and >= 0"},
        ImageAuthoringFaultCase{
            "SignificantBits",
            ImageAuthoringFault::kSignificantBits,
            "Image metadata significant bits exceed the encoding's component width"},
        ImageAuthoringFaultCase{"ElementType",
                                ImageAuthoringFault::kElementType,
                                "Image metadata Tensor element type contradicts the encoding"},
        ImageAuthoringFaultCase{
            "ElementLanes",
            ImageAuthoringFault::kElementLanes,
            "Image metadata Tensor element must carry one lane unless the encoding is CUSTOM"},
        ImageAuthoringFaultCase{"PlaneCountExceedsBound",
                                ImageAuthoringFault::kPlaneCountExceedsBound,
                                "Image metadata declares more planes than supported"},
        ImageAuthoringFaultCase{"PlaneRowStrideZero",
                                ImageAuthoringFault::kPlaneRowStrideZero,
                                "Image metadata plane row stride must be > 0"},
        ImageAuthoringFaultCase{"PlaneSizeZero",
                                ImageAuthoringFault::kPlaneSizeZero,
                                "Image metadata plane size must be > 0"},
        ImageAuthoringFaultCase{"PlaneExtentOverflow",
                                ImageAuthoringFault::kPlaneExtentOverflow,
                                "Image metadata plane extent overflows uint64"},
        ImageAuthoringFaultCase{
            "PlaneOutsideTensor",
            ImageAuthoringFault::kPlaneOutsideTensor,
            "Image metadata plane extent reaches past the Tensor backing the Image"},
        ImageAuthoringFaultCase{
            "FrameOutsideTensor",
            ImageAuthoringFault::kFrameOutsideTensor,
            "Image metadata frame requires more bytes than the Tensor backing the Image holds"},
        ImageAuthoringFaultCase{
            "PlaneOverlap", ImageAuthoringFault::kPlaneOverlap, "Image metadata planes overlap"},
        ImageAuthoringFaultCase{
            "PlaneLayoutsForbidden",
            ImageAuthoringFault::kPlaneLayoutsForbidden,
            "Image metadata plane layouts must be empty for a single-plane encoding"},
        ImageAuthoringFaultCase{
            "PlaneLayoutsMissing",
            ImageAuthoringFault::kPlaneLayoutsMissing,
            "Image metadata plane layouts are required for a multi-planar encoding"},
        ImageAuthoringFaultCase{
            "PlaneCountMismatch",
            ImageAuthoringFault::kPlaneCountMismatch,
            "Image metadata plane layouts must have one entry per plane of the encoding"},
        ImageAuthoringFaultCase{
            "PlaneRowStrideTooSmall",
            ImageAuthoringFault::kPlaneRowStrideTooSmall,
            "Image metadata plane row stride is shorter than the encoded row width"},
        ImageAuthoringFaultCase{
            "PlaneSizeTooSmall",
            ImageAuthoringFault::kPlaneSizeTooSmall,
            "Image metadata plane size is shorter than the encoded plane extent"}),
    [](const testing::TestParamInfo<ImageAuthoringFaultCase>& info) { return info.param.name; });

}  // namespace
}  // namespace holoscan::sensor_io
