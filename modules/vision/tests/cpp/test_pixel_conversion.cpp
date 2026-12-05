// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <holoscan/sensor_io/image_metadata.hpp>
#include <holoscan/vision/pixel_format.hpp>

#include "conversion_reference.hpp"
#include "conversion_test_utils.hpp"
#include "detail/conversion_plan.hpp"

namespace holoscan::vision {
namespace {
// REQ: VISION-013
TEST(PixelConversion, DescriptorSeparatesLayoutStorageAndPrecision) {
  const auto info =
      detail::describe_pixel_format(PixelFormat{PixelLayout::kBGRA, PixelElementType::kU16, 12});
  ASSERT_TRUE(info);
  EXPECT_EQ(info->encoding, schema::ImageEncoding_BGRA16);
  EXPECT_EQ(info->bits, 12);
  EXPECT_EQ(info->channels, 4);
  EXPECT_EQ(info->element_bytes, 2);
  EXPECT_FALSE(
      detail::describe_pixel_format(PixelFormat{PixelLayout::kNV12, PixelElementType::kF32}));
  EXPECT_FALSE(
      detail::describe_pixel_format(PixelFormat{PixelLayout::kRGB, PixelElementType::kU16, 9}));
}
}  // namespace
}  // namespace holoscan::vision

namespace holoscan::vision::test {
namespace {

// REQ: VISION-013
TEST_F(ConversionTest, PacksMSBAlignedU16AndLittleEndianRGBA1010102) {
  HostImage input({L::kRGB, T::kU8}, 1, 1);
  input.bytes = {255, 0, 255};
  for (std::uint8_t bits : {10, 12, 0}) {
    auto output = convert(input, {L::kRGBA, T::kU16, bits}, stream, 0.5F);
    ASSERT_EQ(output.size(), 8U);
    const auto shift = bits ? 16 - bits : 0;
    const auto white = static_cast<std::uint16_t>(((1U << (16 - shift)) - 1) << shift);
    std::array<std::uint16_t, 4> words{};
    std::memcpy(words.data(), output.data(), output.size());
    EXPECT_EQ(words[0], white);
    EXPECT_EQ(words[1], 0);
    EXPECT_EQ(words[2], white);
    EXPECT_EQ(words[3], 32768);
  }
  const auto output = convert(input, {L::kRGBA1010102, T::kPacked32}, stream, 0.5F);
  EXPECT_EQ(output, (std::vector<std::uint8_t>{255, 3, 240, 191}));
  // The 2-bit alpha field quantizes half-up: 0 -> 0, 0.375 -> 1, 0.5 -> 2 above, 1 -> 3.
  const std::array<float, 3> alphas{0.F, 0.375F, 1.F};
  const std::array<std::uint8_t, 3> high_bytes{63, 127, 255};
  for (std::size_t i = 0; i < alphas.size(); ++i) {
    EXPECT_EQ(convert(input, {L::kRGBA1010102, T::kPacked32}, stream, alphas[i]),
              (std::vector<std::uint8_t>{255, 3, 240, high_bytes[i]}));
  }
  // Pure red and pure blue pin the R and B field offsets, which magenta cannot distinguish.
  input.bytes = {255, 0, 0};
  EXPECT_EQ(convert(input, {L::kRGBA1010102, T::kPacked32}, stream, 0.5F),
            (std::vector<std::uint8_t>{255, 3, 0, 128}));
  input.bytes = {0, 0, 255};
  EXPECT_EQ(convert(input, {L::kRGBA1010102, T::kPacked32}, stream, 0.5F),
            (std::vector<std::uint8_t>{0, 0, 240, 191}));
}

// REQ: VISION-012
// REQ: VISION-013
TEST_F(ConversionTest, P010DeclaredWithZeroSignificantBitsReportsTen) {
  HostImage input({L::kRGB, T::kU8}, 4, 2);
  DeviceBuffer src(input.bytes.size());
  input.attach(src.get());
  const PixelFormat p010{
      L::kP010, T::kU16, 0, schema::ColorRange_LIMITED, schema::ChromaLocation_LEFT};
  const auto plan = detail::make_pixel_plan(input.image, p010, 1.F);
  ASSERT_TRUE(plan) << plan.error().message;
  EXPECT_EQ(plan->destination.bits, 10);
  auto image = input.image;
  detail::update_conversion_metadata(image, *plan);
  EXPECT_EQ(image.encoding, schema::ImageEncoding_P010);
  EXPECT_EQ(image.significant_bits, 10);
}

// REQ: VISION-012
TEST_F(ConversionTest, OutputPrecisionDescribesTheDestinationRepresentation) {
  DeviceBuffer src(256);
  const auto published = [&](HostImage& source, const PixelFormat& destination) {
    source.attach(src.get());
    const auto plan = detail::make_pixel_plan(source.image, destination, 1.F);
    EXPECT_TRUE(plan) << plan.error().message;
    auto image = source.image;
    detail::update_conversion_metadata(image, *plan);
    return image.significant_bits;
  };
  const PixelFormat nv12{
      L::kNV12, T::kU8, 0, schema::ColorRange_LIMITED, schema::ChromaLocation_LEFT};
  const PixelFormat p010{
      L::kP010, T::kU16, 10, schema::ColorRange_LIMITED, schema::ChromaLocation_LEFT};
  // Widening carries no new information, yet the 12-bit MSB-aligned codes decode only as 12 bits.
  HostImage u8({L::kRGB, T::kU8}, 4, 2);
  EXPECT_EQ(published(u8, {L::kRGBA, T::kU16, 12}), 12);
  // Lossless channel permutations keep the representation width, declared or full.
  HostImage rgba8({L::kRGBA, T::kU8}, 4, 2);
  EXPECT_EQ(published(rgba8, {L::kBGRA, T::kU8}), 0);
  HostImage rgba12({L::kRGBA, T::kU16, 12}, 4, 2);
  EXPECT_EQ(published(rgba12, {L::kBGRA, T::kU16, 12}), 12);
  // Narrowing and subsampling publish the narrower destination width, never the source's.
  EXPECT_EQ(published(rgba12, nv12), 0);
  EXPECT_EQ(published(rgba12, p010), 10);
  // A declared full width is published in its canonical zero spelling; fixed fields report 10.
  EXPECT_EQ(published(rgba12, {L::kRGBA, T::kU16, 16}), 0);
  EXPECT_EQ(published(rgba12, {L::kRGBA1010102, T::kPacked32}), 10);
  // Unknown precision on an 8-bit source resolves to its only width and leaves known output.
  u8.image.significant_bits = schema::kUnknownImageSignificantBits;
  EXPECT_EQ(published(u8, {L::kRGBA, T::kU16, 10}), 10);
  HostImage unknown_nv12(nv12, 4, 2);
  unknown_nv12.image.significant_bits = schema::kUnknownImageSignificantBits;
  EXPECT_EQ(published(unknown_nv12, {L::kRGBA, T::kU8}), 0);
  // Clipping color conversion keeps the declared width by default and follows an override.
  rgba12.attach(src.get());
  rgba12.image.color_space = schema::ColorSpace_REC2020_PQ;
  const ColorSpaceConverterOpParams to_srgb{.output_color_space = schema::ColorSpace_SRGB,
                                            .reference_white_nits = 203.F};
  auto color = detail::make_color_plan(rgba12.image, to_srgb);
  ASSERT_TRUE(color) << color.error().message;
  auto image = rgba12.image;
  detail::update_conversion_metadata(image, *color);
  EXPECT_EQ(image.encoding, schema::ImageEncoding_RGBA16);
  EXPECT_EQ(image.significant_bits, 12);
  EXPECT_EQ(image.color_space, schema::ColorSpace_SRGB);
  auto narrowed = to_srgb;
  narrowed.output_format = PixelFormat{L::kRGBA, T::kU8};
  color = detail::make_color_plan(rgba12.image, narrowed);
  ASSERT_TRUE(color) << color.error().message;
  image = rgba12.image;
  detail::update_conversion_metadata(image, *color);
  EXPECT_EQ(image.encoding, schema::ImageEncoding_RGBA8);
  EXPECT_EQ(image.significant_bits, 0);
}

// REQ: VISION-013
TEST_F(ConversionTest, RejectsMissingYUVMetadataAndInvalidAlpha) {
  HostImage input({L::kRGB, T::kU8}, 3, 3, 4);
  DeviceBuffer src(input.bytes.size());
  input.attach(src.get());
  for (float alpha : {-0.1F,
                      1.1F,
                      std::numeric_limits<float>::infinity(),
                      std::numeric_limits<float>::quiet_NaN()}) {
    EXPECT_FALSE(detail::make_pixel_plan(input.image, {}, alpha));
  }
  auto missing_range = detail::make_pixel_plan(input.image, {L::kNV12, T::kU8}, 1.F);
  ASSERT_FALSE(missing_range);
  EXPECT_NE(missing_range.error().message.find("output_format"), std::string::npos);
  EXPECT_FALSE(
      detail::make_pixel_plan(input.image, {L::kNV12, T::kU8, 0, schema::ColorRange_FULL}, 1.F));
  EXPECT_TRUE(detail::make_pixel_plan(
      input.image,
      {L::kNV12, T::kU8, 0, schema::ColorRange_FULL, schema::ChromaLocation_LEFT},
      1.F));
  EXPECT_FALSE(detail::make_pixel_plan(input.image, {L::kYUV444, T::kF32}, 1.F));
  EXPECT_TRUE(detail::make_pixel_plan(
      input.image, {L::kYUV444, T::kF32, 0, schema::ColorRange_LIMITED}, 1.F));
  for (const auto color : {schema::ColorSpace_UNSPECIFIED, static_cast<schema::ColorSpace>(99)}) {
    input.image.color_space = color;
    const auto requires_luma = detail::make_pixel_plan(
        input.image,
        {L::kNV12, T::kU8, 0, schema::ColorRange_FULL, schema::ChromaLocation_LEFT},
        1.F);
    ASSERT_FALSE(requires_luma);
    EXPECT_NE(requires_luma.error().message.find("Image.color_space"), std::string::npos);
    EXPECT_FALSE(detail::make_pixel_plan(input.image, {L::kGRAY, T::kU8}, 1.F));
    EXPECT_TRUE(detail::make_pixel_plan(input.image, {L::kBGR, T::kU8}, 1.F));
  }
  HostImage missing_input({L::kNV12, T::kU8}, 3, 3);
  missing_input.attach(src.get());
  const auto invalid_input = detail::make_pixel_plan(missing_input.image, {L::kRGB, T::kU8}, 1.F);
  ASSERT_FALSE(invalid_input);
  EXPECT_NE(invalid_input.error().message.find("input Image"), std::string::npos);
}

// REQ: VISION-014
// REQ: VISION-016
TEST_F(ConversionTest, FusedBGRAColorConversionIsOneGraphKernelNode) {
  HostImage input({L::kBGRA, T::kU8}, 3, 3, 4);
  DeviceBuffer src(input.bytes.size());
  input.attach(src.get());
  auto plan = detail::make_color_plan(input.image, {.output_color_space = schema::ColorSpace_SRGB});
  ASSERT_TRUE(plan);
  DeviceBuffer dst(plan->bytes);
  detail::ConversionExecutor executor;
  ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), cudaSuccess);
  EXPECT_TRUE(executor.submit(*plan, dst.get(), stream));
  cudaGraph_t graph{};
  ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
  std::size_t count = 0;
  ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, &count), cudaSuccess);
  EXPECT_EQ(count, 1U);
  cudaGraphNode_t node{};
  if (count == 1) {
    ASSERT_EQ(cudaGraphGetNodes(graph, &node, &count), cudaSuccess);
    cudaGraphNodeType type{};
    ASSERT_EQ(cudaGraphNodeGetType(node, &type), cudaSuccess);
    EXPECT_EQ(type, cudaGraphNodeTypeKernel);
  }
  EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
}

}  // namespace
}  // namespace holoscan::vision::test

namespace holoscan::vision::test {
namespace {

class PixelPairs : public ConversionTest, public ::testing::WithParamInterface<int> {};

// REQ: VISION-013
// REQ: VISION-015
TEST_P(PixelPairs, MatchesReferenceForEveryDestinationOddDimensionsAndPaddedPlanes) {
  const auto cases = formats();
  const auto source_format = cases[GetParam()];
  for (auto dimensions : {std::pair{1, 1}, std::pair{5, 3}, std::pair{4, 2}}) {
    const auto [width, height] = dimensions;
    HostImage source(source_format, width, height, 16);
    reference_convert(pattern(width, height), source);
    for (auto destination : cases) {
      SCOPED_TRACE(::testing::Message()
                   << "source " << GetParam() << " destination " << int(destination.layout) << '/'
                   << int(destination.element_type) << '/' << int(destination.significant_bits)
                   << " size " << width << 'x' << height);
      HostImage reference(destination, width, height);
      reference_convert(source, reference, 0.375);
      expect_bytes(reference, convert(source, destination, stream, 0.375F));
    }
  }
}
INSTANTIATE_TEST_SUITE_P(AllFormats, PixelPairs,
                         ::testing::Range(0, static_cast<int>(formats().size())));

// REQ: VISION-015
TEST_F(ConversionTest, ChromaSitingRangeAndLinearUpsamplingMatchAreaReference) {
  for (auto range : {schema::ColorRange_FULL, schema::ColorRange_LIMITED}) {
    for (auto location : {schema::ChromaLocation_CENTER,
                          schema::ChromaLocation_LEFT,
                          schema::ChromaLocation_TOP_LEFT}) {
      for (auto layout : {L::kYUYV, L::kUYVY, L::kNV12, L::kI420, L::kP010}) {
        const PixelFormat format{layout,
                                 layout == L::kP010 ? T::kU16 : T::kU8,
                                 static_cast<std::uint8_t>(layout == L::kP010 ? 10 : 0),
                                 range,
                                 location};
        auto source = pattern(5, 3);
        HostImage encoded(format, 5, 3);
        reference_convert(source, encoded);
        expect_bytes(encoded, convert(source, format, stream));
        HostImage decoded({L::kRGB, T::kF32}, 5, 3);
        reference_convert(encoded, decoded);
        expect_bytes(decoded, convert(encoded, decoded.format, stream));
        for (const auto destination_location : {schema::ChromaLocation_CENTER,
                                                schema::ChromaLocation_LEFT,
                                                schema::ChromaLocation_TOP_LEFT}) {
          auto resited = format;
          resited.chroma_location = destination_location;
          HostImage resampled(resited, 5, 3);
          reference_convert(encoded, resampled);
          expect_bytes(resampled, convert(encoded, resited, stream));
        }
      }
    }
  }
}

PixelFormat chroma_format(L layout, schema::ChromaLocation location) {
  return {layout,
          layout == L::kP010 ? T::kU16 : T::kU8,
          static_cast<std::uint8_t>(layout == L::kP010 ? 10 : 0),
          schema::ColorRange_LIMITED,
          location};
}

void fill_chroma_pattern(HostImage& image, bool row_pair_constant = false) {
  const bool packed = image.format.layout == L::kYUYV || image.format.layout == L::kUYVY;
  const int rows = packed ? image.image.height : (image.image.height + 1) / 2;
  const double maximum = (1U << image.bits) - 1;
  const double scale = 1U << (image.bits - 8);
  for (int y = 0; y < rows; ++y) {
    for (int x = 0; x < (image.image.width + 1) / 2; ++x) {
      const int shift = row_pair_constant ? y / 2 : 0;
      const double u = ((x + shift) % 2 ? 240 : 16) * scale / maximum;
      const double v = ((x + shift) % 2 ? 32 : 224) * scale / maximum;
      if (packed) {
        const int base = 4 * x + (image.format.layout == L::kYUYV ? 1 : 0);
        set_sample(image, 0, base, y, u);
        set_sample(image, 0, base + 2, y, v);
      } else if (image.format.layout == L::kI420) {
        set_sample(image, 1, x, y, u);
        set_sample(image, 2, x, y, v);
      } else {
        set_sample(image, 1, 2 * x, y, u);
        set_sample(image, 1, 2 * x + 1, y, v);
      }
    }
  }
}

// REQ: VISION-015
TEST_F(ConversionTest, ChromaSpacingChangesPreserveTheHorizontalLattice) {
  for (const auto location : {schema::ChromaLocation_LEFT, schema::ChromaLocation_CENTER}) {
    for (const auto source_layout : {L::kNV12, L::kI420, L::kP010}) {
      HostImage source(chroma_format(source_layout, location), 8, 4);
      fill_chroma_pattern(source);
      for (const auto destination_layout : {L::kYUYV, L::kUYVY}) {
        SCOPED_TRACE(::testing::Message() << int(source_layout) << " -> " << int(destination_layout)
                                          << " siting " << int(location));
        HostImage output(chroma_format(destination_layout, location), 8, 4);
        output.bytes = convert(source, output.format, stream);
        ASSERT_EQ(output.bytes.size(), 64U);
        for (int y = 0; y < 4; ++y) {
          for (int x = 0; x < 4; ++x) {
            const int base = 16 * y + 4 * x + (destination_layout == L::kYUYV ? 1 : 0);
            EXPECT_EQ(output.bytes[base], x % 2 ? 240 : 16);
            EXPECT_EQ(output.bytes[base + 2], x % 2 ? 32 : 224);
          }
        }
        if (source_layout == L::kNV12) {
          EXPECT_EQ(convert(output, source.format, stream), source.bytes);
        }
      }
    }
  }
}

// REQ: VISION-015
TEST_F(ConversionTest, ChromaDownsamplingPreservesConstantRowPairs) {
  HostImage source(chroma_format(L::kYUYV, schema::ChromaLocation_LEFT), 8, 4);
  fill_chroma_pattern(source, true);
  HostImage output(chroma_format(L::kNV12, schema::ChromaLocation_LEFT), 8, 4);
  output.bytes = convert(source, output.format, stream);
  ASSERT_EQ(output.bytes.size(), 48U);
  for (int y = 0; y < 2; ++y) {
    for (int x = 0; x < 4; ++x) {
      const int base = output.offsets[1] + y * output.pitch[1] + 2 * x;
      EXPECT_EQ(output.bytes[base], (x + y) % 2 ? 240 : 16);
      EXPECT_EQ(output.bytes[base + 1], (x + y) % 2 ? 32 : 224);
    }
  }
}

// REQ: VISION-015
TEST_F(ConversionTest, Equivalent422ChromaLatticesPreserveSamplesExactly) {
  for (const auto source_layout : {L::kYUYV, L::kUYVY}) {
    for (const auto destination_layout : {L::kYUYV, L::kUYVY}) {
      for (const auto location : {schema::ChromaLocation_LEFT, schema::ChromaLocation_TOP_LEFT}) {
        HostImage source(chroma_format(source_layout, location), 8, 4);
        fill_chroma_pattern(source, true);
        const auto other = location == schema::ChromaLocation_LEFT ? schema::ChromaLocation_TOP_LEFT
                                                                   : schema::ChromaLocation_LEFT;
        HostImage expected(chroma_format(destination_layout, other), 8, 4);
        fill_chroma_pattern(expected, true);
        EXPECT_EQ(convert(source, expected.format, stream), expected.bytes);
      }
    }
  }
}

// REQ: VISION-015
TEST_F(ConversionTest, CrossLayoutChromaResamplingMatchesReference) {
  constexpr std::array layouts{L::kYUYV, L::kUYVY, L::kNV12, L::kI420, L::kP010};
  constexpr std::array locations{
      schema::ChromaLocation_CENTER, schema::ChromaLocation_LEFT, schema::ChromaLocation_TOP_LEFT};
  for (const auto source_layout : layouts) {
    for (const auto source_location : locations) {
      for (const auto destination_layout : layouts) {
        if (destination_layout == source_layout) {
          continue;  // same-layout re-siting is covered above
        }
        for (const auto destination_location : locations) {
          for (const auto [width, height] : {std::pair{5, 3}, std::pair{7, 5}}) {
            SCOPED_TRACE(::testing::Message()
                         << int(source_layout) << '/' << int(source_location) << " -> "
                         << int(destination_layout) << '/' << int(destination_location) << ' '
                         << width << 'x' << height);
            HostImage encoded(chroma_format(source_layout, source_location), width, height);
            reference_convert(pattern(width, height), encoded);
            HostImage expected(
                chroma_format(destination_layout, destination_location), width, height);
            reference_convert(encoded, expected);
            expect_bytes(expected, convert(encoded, expected.format, stream));
          }
        }
      }
    }
  }
}

// REQ: VISION-015
TEST_F(ConversionTest, ChromaLatticesKeepAdjacentCellsBeyondFloatIndexPrecision) {
  constexpr int width = (1 << 25) + 4;
  for (const auto layout : {L::kYUYV, L::kNV12}) {
    HostImage source(chroma_format(layout, schema::ChromaLocation_LEFT), width, 1);
    for (int cx = width / 2 - 4; cx < width / 2; ++cx) {
      const int plane = layout == L::kYUYV ? 0 : 1;
      const int column = layout == L::kYUYV ? 4 * cx + 1 : 2 * cx;
      set_sample(source, plane, column, 0, (cx % 2 ? 240 : 16) / 255.0);
      set_sample(
          source, plane, column + (layout == L::kYUYV ? 2 : 1), 0, (cx % 2 ? 32 : 224) / 255.0);
    }
    const auto output =
        convert(source, chroma_format(L::kUYVY, schema::ChromaLocation_TOP_LEFT), stream);
    ASSERT_EQ(output.size(), static_cast<std::size_t>(width) * 2);
    for (int cx = width / 2 - 4; cx < width / 2; ++cx) {
      EXPECT_EQ(output[4 * cx], cx % 2 ? 240 : 16);
      EXPECT_EQ(output[4 * cx + 2], cx % 2 ? 32 : 224);
    }
  }
}

// REQ: VISION-015
TEST_F(ConversionTest, FloatInputsAreClippedBeforeLumaAndChromaConversion) {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const std::array<std::array<float, 3>, 6> pixels{{{2.F, 2.F, 2.F},
                                                    {2.F, 0.F, 0.F},
                                                    {-1.F, 0.5F, 0.5F},
                                                    {nan, nan, nan},
                                                    {nan, 0.5F, 0.5F},
                                                    {0.F, 0.F, 0.F}}};
  HostImage source({L::kRGB, T::kF32}, 12, 2);
  HostImage clipped(source.format, 12, 2);
  for (int y = 0; y < 2; ++y) {
    for (int x = 0; x < 12; ++x) {
      for (int c = 0; c < 3; ++c) {
        const float value = pixels[x / 2][c];
        std::memcpy(source.bytes.data() + source.pitch[0] * y + 4 * (3 * x + c), &value, 4);
        set_sample(clipped, 0, 3 * x + c, y, value);
      }
    }
  }
  const auto yuv = chroma_format(L::kNV12, schema::ChromaLocation_CENTER);
  const auto output = convert(source, yuv, stream);
  EXPECT_EQ(output, convert(clipped, yuv, stream));
  ASSERT_EQ(output.size(), 36U);
  for (int i = 0; i < 24; ++i) {
    EXPECT_GE(output[i], 16);
    EXPECT_LE(output[i], 235);
  }
  for (const int cell : {0, 3, 5}) {
    EXPECT_EQ(output[24 + 2 * cell], 128);
    EXPECT_EQ(output[25 + 2 * cell], 128);
  }
  EXPECT_EQ(convert(source, {L::kGRAY, T::kU8}, stream),
            convert(clipped, {L::kGRAY, T::kU8}, stream));
}

// REQ: VISION-013
TEST_F(ConversionTest, UntaggedYUVAndGrayConversionsDoNotNeedLumaCoefficients) {
  for (const auto source_format : {chroma_format(L::kYUYV, schema::ChromaLocation_LEFT),
                                   chroma_format(L::kNV12, schema::ChromaLocation_LEFT),
                                   PixelFormat{L::kGRAY, T::kU16}}) {
    HostImage source(source_format, 8, 4);
    reference_convert(pattern(8, 4), source);
    for (const auto output : {chroma_format(L::kNV12, schema::ChromaLocation_LEFT),
                              chroma_format(L::kI420, schema::ChromaLocation_CENTER),
                              chroma_format(L::kP010, schema::ChromaLocation_CENTER),
                              PixelFormat{L::kYUV444, T::kF32, 0, schema::ColorRange_FULL},
                              PixelFormat{L::kGRAY, T::kU8},
                              PixelFormat{L::kGRAY, T::kU16}}) {
      source.image.color_space = schema::ColorSpace_REC709;
      const auto tagged = convert(source, output, stream);
      source.image.color_space = schema::ColorSpace_UNSPECIFIED;
      EXPECT_EQ(convert(source, output, stream), tagged);
    }
    if (is_yuv(source_format.layout)) {
      DeviceBuffer src(source.bytes.size());
      source.attach(src.get());
      EXPECT_FALSE(detail::make_pixel_plan(source.image, {L::kRGB, T::kU8}, 1.F));
    }
  }
}

// REQ: VISION-013
TEST_F(ConversionTest, DeclaredColorSpaceSelectsLumaCoefficientsForYUVAndGray) {
  for (const auto color : {schema::ColorSpace_REC601,
                           schema::ColorSpace_SRGB,
                           schema::ColorSpace_REC709,
                           schema::ColorSpace_REC2020,
                           schema::ColorSpace_REC2020_PQ,
                           schema::ColorSpace_REC2020_HLG}) {
    auto source = pattern(8, 2);
    source.image.color_space = color;
    for (const auto destination : {PixelFormat{L::kYUV444, T::kF32, 0, schema::ColorRange_FULL},
                                   chroma_format(L::kNV12, schema::ChromaLocation_LEFT),
                                   chroma_format(L::kP010, schema::ChromaLocation_CENTER),
                                   PixelFormat{L::kGRAY, T::kU8},
                                   PixelFormat{L::kGRAY, T::kU16}}) {
      SCOPED_TRACE(::testing::Message()
                   << "color " << int(color) << " layout " << int(destination.layout) << " type "
                   << int(destination.element_type));
      HostImage expected(destination, 8, 2);
      reference_convert(source, expected);
      const auto actual = convert(source, destination, stream);
      expect_bytes(expected, actual);
      if (destination.layout == L::kYUV444) {
        HostImage encoded(destination, 8, 2);
        encoded.bytes = actual;
        encoded.image.color_space = color;
        HostImage decoded({L::kRGB, T::kF32}, 8, 2);
        reference_convert(source, decoded);
        expect_bytes(decoded, convert(encoded, decoded.format, stream));
      }
    }
  }
}

// REQ: VISION-015
TEST_F(ConversionTest, GrayAndYUVLumaArithmeticIsIndependentOfMatrixCoefficients) {
  for (const auto source_format :
       {PixelFormat{L::kGRAY, T::kU16}, chroma_format(L::kP010, schema::ChromaLocation_LEFT)}) {
    constexpr int width = 65536;
    HostImage source(source_format, width, 1);
    for (int x = 0; x < width; ++x) {
      set_sample(source, 0, x, 0, x / 65535.0);
    }
    DeviceBuffer src(source.bytes.size());
    source.attach(src.get());
    ASSERT_EQ(
        cudaMemcpyAsync(
            src.get(), source.bytes.data(), source.bytes.size(), cudaMemcpyHostToDevice, stream),
        cudaSuccess);
    const auto destination = source_format.layout == L::kGRAY
                                 ? chroma_format(L::kP010, schema::ChromaLocation_LEFT)
                                 : PixelFormat{L::kGRAY, T::kU16};
    const auto plan = detail::make_pixel_plan(source.image, destination, 1.F);
    ASSERT_TRUE(plan);
    DeviceBuffer dst(plan->bytes);
    std::vector<std::uint8_t> baseline;
    for (const auto coefficients : {LumaCoefficients{0.2126, 0.0722},
                                    LumaCoefficients{0.299, 0.114},
                                    LumaCoefficients{0.2627, 0.0593}}) {
      ASSERT_EQ(detail::launch_conversion(plan->source,
                                          plan->destination,
                                          dst.get(),
                                          1.F,
                                          coefficients.kr,
                                          coefficients.kb,
                                          {},
                                          stream),
                cudaSuccess);
      std::vector<std::uint8_t> actual(plan->bytes);
      ASSERT_EQ(
          cudaMemcpyAsync(actual.data(), dst.get(), actual.size(), cudaMemcpyDeviceToHost, stream),
          cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      if (baseline.empty()) {
        baseline = actual;
      } else {
        EXPECT_EQ(actual, baseline);
      }
    }
  }
}

// REQ: VISION-013
TEST_F(ConversionTest, AlphaConstantsDefaultPreservationRemovalAndQuantization) {
  for (auto layout : {L::kRGB, L::kBGR, L::kRGBA, L::kBGRA}) {
    HostImage input({layout, T::kU8}, 5, 3, 8);
    reference_convert(pattern(5, 3), input);
    for (float alpha : {0.F, 0.375F, 1.F}) {
      for (auto destination : {PixelFormat{L::kRGBA, T::kU16, 10},
                               PixelFormat{L::kBGRA, T::kF32},
                               PixelFormat{L::kRGBA1010102, T::kPacked32},
                               PixelFormat{L::kRGB, T::kU8}}) {
        HostImage reference(destination, 5, 3);
        reference_convert(input, reference, alpha);
        expect_bytes(reference, convert(input, destination, stream, alpha));
      }
    }
    HostImage reference({L::kRGBA, T::kU8}, 5, 3);
    reference_convert(input, reference);
    expect_bytes(reference, convert(input, reference.format, stream));
  }
}

}  // namespace
}  // namespace holoscan::vision::test

namespace holoscan::vision::test {
namespace {
// REQ: VISION-012
// REQ: VISION-013
TEST_F(ConversionTest, RejectsMalformedPlanesPrecisionAndTypedHWCGeometry) {
  HostImage source({L::kRGB, T::kU8}, 3, 2);
  DeviceBuffer src(128);
  source.shape = {2, 1, 9};
  source.strides = {9, 9, 1};
  source.attach(src.get());
  EXPECT_FALSE(detail::make_pixel_plan(source.image, {}, 1.F));
  source.shape = {2, 3, 3};
  source.strides = {9, 3, 1};
  source.attach(src.get());
  EXPECT_TRUE(detail::make_pixel_plan(source.image, {}, 1.F));
  // Unknown precision leaves U8 codes unambiguous, but a U16 width or F32 normalization cannot be
  // recovered from the storage.
  source.image.significant_bits = schema::kUnknownImageSignificantBits;
  EXPECT_TRUE(detail::make_pixel_plan(source.image, {}, 1.F));
  for (const auto element_type : {T::kU16, T::kF32}) {
    HostImage declared({L::kRGB, element_type}, 3, 2);
    declared.attach(src.get());
    declared.image.significant_bits = schema::kUnknownImageSignificantBits;
    const auto unknown_precision = detail::make_pixel_plan(declared.image, {}, 1.F);
    ASSERT_FALSE(unknown_precision);
    EXPECT_NE(unknown_precision.error().message.find("kUnknownImageSignificantBits"),
              std::string::npos);
  }
  source.image.significant_bits = 0;
  source.strides = {9, 3, -1};
  source.attach(src.get());
  EXPECT_FALSE(detail::make_pixel_plan(source.image, {}, 1.F));

  HostImage yuv(
      {L::kP010, T::kU16, 10, schema::ColorRange_LIMITED, schema::ChromaLocation_LEFT}, 3, 3, 16);
  yuv.attach(src.get());
  EXPECT_TRUE(detail::make_pixel_plan(yuv.image, {}, 1.F));
  const auto planes = yuv.image.plane_layouts;
  yuv.image.plane_layouts[1] = {1, planes[1].row_stride_bytes(), planes[1].size_bytes()};
  EXPECT_FALSE(detail::make_pixel_plan(yuv.image, {}, 1.F));
  yuv.image.plane_layouts[1] = {planes[1].offset_bytes(), 2, planes[1].size_bytes()};
  EXPECT_FALSE(detail::make_pixel_plan(yuv.image, {}, 1.F));
  yuv.image.plane_layouts[1] = {10000, planes[1].row_stride_bytes(), planes[1].size_bytes()};
  EXPECT_FALSE(detail::make_pixel_plan(yuv.image, {}, 1.F));
  yuv.image.plane_layouts.clear();
  EXPECT_FALSE(detail::make_pixel_plan(yuv.image, {}, 1.F));
}
}  // namespace
}  // namespace holoscan::vision::test

namespace holoscan::vision::test {
namespace {
// REQ: VISION-013
TEST_F(ConversionTest, Packed422UsesInteroperableHWCShapeAndAcceptsMacropixelInput) {
  for (const auto layout : {L::kYUYV, L::kUYVY}) {
    for (const int width : {5, 6}) {
      const auto format = chroma_format(layout, schema::ChromaLocation_LEFT);
      HostImage source({L::kRGB, T::kU8}, width, 3);
      DeviceBuffer src(128);
      source.attach(src.get());
      const auto output_plan = detail::make_pixel_plan(source.image, format, 1.F);
      ASSERT_TRUE(output_plan);
      // HolovizOp and TensorPreprocessorOp use two channels per packed 4:2:2 pixel.
      EXPECT_EQ(output_plan->shape, (std::array<std::int64_t, 3>{3, 6, 2}));
      EXPECT_EQ(output_plan->destination.strides[0], 12U);
      HostImage packed(format, width, 3);
      reference_convert(pattern(width, 3), packed);
      HostImage expected({L::kRGB, T::kF32}, width, 3);
      reference_convert(packed, expected);
      for (const bool macropixel : {false, true}) {
        packed.shape =
            macropixel ? std::vector<std::int64_t>{3, 3, 4} : std::vector<std::int64_t>{3, 6, 2};
        packed.strides =
            macropixel ? std::vector<std::int64_t>{12, 4, 1} : std::vector<std::int64_t>{12, 2, 1};
        expect_bytes(expected, convert(packed, expected.format, stream));
      }
    }
  }
}

// REQ: VISION-013
TEST_F(ConversionTest, Packed422RejectsMalformedHWCShapes) {
  DeviceBuffer src(128);
  for (const auto layout : {L::kYUYV, L::kUYVY}) {
    for (const int width : {5, 6}) {
      HostImage source(chroma_format(layout, schema::ChromaLocation_LEFT), width, 3);
      for (const auto& [shape, strides] :
           std::vector<std::pair<std::vector<std::int64_t>, std::vector<std::int64_t>>>{
               {{3, 3, 2}, {32, 2, 1}},
               {{3, width, 4}, {32, 4, 1}},
               {{3, 12, 1}, {32, 1, 1}},
               {{3, 5, 2}, {32, 2, 1}}}) {
        source.shape = shape;
        source.strides = strides;
        source.attach(src.get());
        EXPECT_FALSE(detail::make_pixel_plan(source.image, {L::kRGB, T::kU8}, 1.F))
            << "accepted shape {" << shape[0] << ',' << shape[1] << ',' << shape[2]
            << "} for layout " << int(layout) << " width " << width;
      }
    }
  }
}

// REQ: VISION-005
// REQ: VISION-013
TEST_F(ConversionTest, WireMetadataCarriesNewEncodingsRangeAndSiting) {
  DeviceBuffer src(4096);
  for (const auto format : formats()) {
    HostImage input(format, 5, 3, 16);
    input.attach(src.get());
    schema::ImageMetadataOptions options;
    options.width = 5;
    options.height = 3;
    options.encoding = input.image.encoding;
    options.color_space = schema::ColorSpace_REC2020_PQ;
    options.significant_bits = input.image.significant_bits;
    options.plane_layouts = input.image.plane_layouts;
    options.color_range = input.image.color_range;
    options.chroma_location = input.image.chroma_location;
    auto encoded = schema::build_image_metadata(*input.image.data, options);
    ASSERT_TRUE(encoded) << encoded.error().message;
    const auto* root = schema::GetImage(encoded->data());
    EXPECT_EQ(root->encoding(), options.encoding);
    EXPECT_EQ(root->color_range(), options.color_range);
    EXPECT_EQ(root->chroma_location(), options.chroma_location);
    EXPECT_EQ(root->significant_bits(), options.significant_bits);
    options.color_range = static_cast<schema::ColorRange>(99);
    EXPECT_FALSE(schema::build_image_metadata(*input.image.data, options));
    options.color_range = schema::ColorRange_UNSPECIFIED;
    options.chroma_location = static_cast<schema::ChromaLocation>(99);
    EXPECT_FALSE(schema::build_image_metadata(*input.image.data, options));
  }
}
}  // namespace
}  // namespace holoscan::vision::test

namespace holoscan::vision::test {
namespace {
// A producer that predates color_range/chroma_location, or that never tagged a color space,
// converts once the operator declares those fields; the declarations never override a tagged
// frame, and a tag that contradicts them is rejected naming the field and both values.
// REQ: VISION-013
// REQ: VISION-017
TEST_F(ConversionTest, DeclaredInputFillsUnsetYUVMetadataAndRejectsDisagreement) {
  const PixelFormat tagged_format{
      L::kNV12, T::kU8, 0, schema::ColorRange_LIMITED, schema::ChromaLocation_LEFT};
  HostImage tagged(tagged_format, 5, 3, 16);
  reference_convert(pattern(5, 3), tagged);
  HostImage untagged({L::kNV12, T::kU8}, 5, 3, 16);
  untagged.bytes = tagged.bytes;
  untagged.image.color_space = schema::ColorSpace_UNSPECIFIED;
  const PixelFormat rgba{L::kRGBA, T::kU8};
  DeviceBuffer src(untagged.bytes.size());
  untagged.attach(src.get());
  tagged.attach(src.get());

  // Without declarations the untagged frame fails on its first missing field.
  auto rejected = detail::make_pixel_plan(untagged.image, rgba, 1.F);
  ASSERT_FALSE(rejected);
  EXPECT_NE(rejected.error().message.find("color_range"), std::string::npos);

  // Every declaration applies to the untagged frame, and the output publishes the color space.
  const detail::DeclaredInput declared{.color_space = schema::ColorSpace_REC709,
                                       .color_range = schema::ColorRange_LIMITED,
                                       .chroma_location = schema::ChromaLocation_LEFT};
  auto plan = detail::make_pixel_plan(untagged.image, rgba, 1.F, declared);
  ASSERT_TRUE(plan) << plan.error().message;
  EXPECT_EQ(plan->source.range, schema::ColorRange_LIMITED);
  EXPECT_EQ(plan->source.chroma, schema::ChromaLocation_LEFT);
  EXPECT_EQ(plan->color.source, schema::ColorSpace_REC709);
  EXPECT_FALSE(plan->color.enabled);
  auto published = untagged.image;
  detail::update_conversion_metadata(published, *plan);
  EXPECT_EQ(published.color_space, schema::ColorSpace_REC709);
  EXPECT_EQ(published.color_range, schema::ColorRange_UNSPECIFIED);
  EXPECT_EQ(published.chroma_location, schema::ChromaLocation_UNSPECIFIED);
  HostImage expected(rgba, 5, 3);
  reference_convert(tagged, expected);
  expect_bytes(expected, convert(untagged, rgba, stream, 1.F, nullptr, declared));

  // A fully tagged frame is unchanged by agreeing declarations.
  auto plain = detail::make_pixel_plan(tagged.image, rgba, 1.F);
  auto agreeing = detail::make_pixel_plan(tagged.image, rgba, 1.F, declared);
  ASSERT_TRUE(plain && agreeing);
  EXPECT_EQ(agreeing->source.range, plain->source.range);
  EXPECT_EQ(agreeing->source.chroma, plain->source.chroma);
  EXPECT_EQ(agreeing->color.source, plain->color.source);
  EXPECT_EQ(agreeing->kr, plain->kr);
  EXPECT_EQ(convert(tagged, rgba, stream), convert(tagged, rgba, stream, 1.F, nullptr, declared));
  published = tagged.image;
  detail::update_conversion_metadata(published, *plain);
  EXPECT_EQ(published.color_space, schema::ColorSpace_REC709);

  // Disagreement names the field and both values.
  const auto expect_disagreement = [&](const detail::DeclaredInput& conflicting,
                                       std::string_view message) {
    const auto conflict = detail::make_pixel_plan(tagged.image, rgba, 1.F, conflicting);
    ASSERT_FALSE(conflict) << message;
    EXPECT_EQ(conflict.error().code, ErrorCode::kInvalidArgument);
    EXPECT_NE(conflict.error().message.find(message), std::string::npos)
        << conflict.error().message;
  };
  expect_disagreement({.color_range = schema::ColorRange_FULL},
                      "input Image.color_range LIMITED disagrees with input_color_range FULL");
  expect_disagreement(
      {.chroma_location = schema::ChromaLocation_CENTER},
      "input Image.chroma_location LEFT disagrees with input_chroma_location CENTER");
  expect_disagreement({.color_space = schema::ColorSpace_REC601},
                      "input Image.color_space REC709 disagrees with input_color_space REC601");
  // A declared color space that is not usable for luma coefficients still fails as before.
  untagged.image.color_space = schema::ColorSpace_UNSPECIFIED;
  EXPECT_FALSE(detail::make_pixel_plan(untagged.image,
                                       rgba,
                                       1.F,
                                       {.color_space = static_cast<schema::ColorSpace>(99),
                                        .color_range = schema::ColorRange_LIMITED,
                                        .chroma_location = schema::ChromaLocation_LEFT}));
}

// REQ: VISION-012
// REQ: VISION-017
TEST_F(ConversionTest, DeclaredSignificantBitsResolveUnknownPrecisionAndMustAgreeWithKnown) {
  DeviceBuffer src(256);
  HostImage rgb16({L::kRGB, T::kU16}, 3, 2);
  rgb16.attach(src.get());
  rgb16.image.significant_bits = schema::kUnknownImageSignificantBits;
  EXPECT_FALSE(detail::make_pixel_plan(rgb16.image, {}, 1.F));
  auto plan = detail::make_pixel_plan(rgb16.image, {}, 1.F, {.significant_bits = 12});
  ASSERT_TRUE(plan) << plan.error().message;
  EXPECT_EQ(plan->source.bits, 12);
  plan = detail::make_pixel_plan(rgb16.image, {}, 1.F, {.significant_bits = 16});
  ASSERT_TRUE(plan) << plan.error().message;
  EXPECT_EQ(plan->source.bits, 16);
  // A declared width that does not fit the storage is attributed to the parameter.
  auto misfit = detail::make_pixel_plan(rgb16.image, {}, 1.F, {.significant_bits = 8});
  ASSERT_FALSE(misfit);
  EXPECT_NE(misfit.error().message.find("input_significant_bits 8"), std::string::npos)
      << misfit.error().message;
  // Known precision must agree; zero and the container width are the same spelling.
  rgb16.image.significant_bits = 0;
  EXPECT_TRUE(detail::make_pixel_plan(rgb16.image, {}, 1.F, {.significant_bits = 16}));
  auto conflict = detail::make_pixel_plan(rgb16.image, {}, 1.F, {.significant_bits = 12});
  ASSERT_FALSE(conflict);
  EXPECT_NE(conflict.error().message.find(
                "input Image.significant_bits 0 disagrees with input_significant_bits 12"),
            std::string::npos)
      << conflict.error().message;
  rgb16.image.significant_bits = 12;
  plan = detail::make_pixel_plan(rgb16.image, {}, 1.F, {.significant_bits = 12});
  ASSERT_TRUE(plan);
  EXPECT_EQ(plan->source.bits, 12);
  EXPECT_FALSE(detail::make_pixel_plan(rgb16.image, {}, 1.F, {.significant_bits = 10}));
  // Fixed-field formats compare against their ten-bit width.
  HostImage p010(
      {L::kP010, T::kU16, 0, schema::ColorRange_LIMITED, schema::ChromaLocation_CENTER}, 4, 2);
  p010.attach(src.get());
  p010.image.color_space = schema::ColorSpace_REC709;
  EXPECT_TRUE(
      detail::make_pixel_plan(p010.image, {L::kRGBA, T::kU16}, 1.F, {.significant_bits = 10}));
  EXPECT_FALSE(
      detail::make_pixel_plan(p010.image, {L::kRGBA, T::kU16}, 1.F, {.significant_bits = 16}));
  // F32 declares its normalization as 32 bits; unknown U8 needs no declaration and accepts 8.
  HostImage rgb32({L::kRGB, T::kF32}, 3, 2);
  rgb32.attach(src.get());
  rgb32.image.significant_bits = schema::kUnknownImageSignificantBits;
  EXPECT_FALSE(detail::make_pixel_plan(rgb32.image, {}, 1.F));
  EXPECT_TRUE(detail::make_pixel_plan(rgb32.image, {}, 1.F, {.significant_bits = 32}));
  EXPECT_FALSE(detail::make_pixel_plan(rgb32.image, {}, 1.F, {.significant_bits = 16}));
  HostImage rgb8({L::kRGB, T::kU8}, 3, 2);
  rgb8.attach(src.get());
  rgb8.image.significant_bits = schema::kUnknownImageSignificantBits;
  EXPECT_TRUE(detail::make_pixel_plan(rgb8.image, {}, 1.F));
  EXPECT_TRUE(detail::make_pixel_plan(rgb8.image, {}, 1.F, {.significant_bits = 8}));
  EXPECT_FALSE(detail::make_pixel_plan(rgb8.image, {}, 1.F, {.significant_bits = 12}));
}
}  // namespace
}  // namespace holoscan::vision::test
