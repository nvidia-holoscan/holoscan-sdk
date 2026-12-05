// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "conversion_reference.hpp"
#include "detail/conversion_executor.hpp"

namespace holoscan::vision::test {
namespace {
using B = detail::ConversionBackend;

// REQ: VISION-016
TEST(ConversionBackend, MaximumWidthAvoidsCVCUDALaunchOverflow) {
  // Selection-only geometry check: no CUDA allocation or submission is needed.
  std::array<std::uint32_t, 2> storage{};
  detail::ConversionPlan plan;
  plan.source.data = storage.data();
  plan.source.layout = L::kGRAY;
  plan.source.type = T::kU8;
  plan.source.bits = 8;
  plan.source.height = 1;
  plan.source.width = std::numeric_limits<std::int32_t>::max();
  plan.source.strides[0] = plan.source.width;
  plan.destination = plan.source;
  EXPECT_EQ(detail::select_conversion_backend(plan, storage.data() + 1).backend, B::kCUDA);
  // CV-CUDA performs signed ceil-divisions when deriving its vectorized launch grid.
  plan.source.width -= 31;
  plan.source.strides[0] = plan.source.width;
  plan.destination = plan.source;
  EXPECT_EQ(detail::select_conversion_backend(plan, storage.data() + 1).backend, B::kConvertTo);
}

// REQ: VISION-016
TEST_F(ConversionTest, BackendUsesCVCUDAForCompatibleIntegerChannelConversions) {
  DeviceBuffer source(4096), destination(4096);
  detail::ConversionExecutor executor;
  for (const auto type : {T::kU8, T::kU16}) {
    for (const auto layout : {L::kRGB, L::kBGR, L::kRGBA, L::kBGRA}) {
      for (const auto output : {L::kRGB, L::kBGR, L::kRGBA, L::kBGRA}) {
        if (layout == output) {
          continue;
        }
        HostImage input({layout, type}, 8, 3, 16);
        reference_convert(pattern(8, 3), input);
        input.attach(source.get());
        auto plan = detail::make_pixel_plan(input.image, {output, type}, 1.F);
        ASSERT_TRUE(plan);
        EXPECT_EQ(detail::select_conversion_backend(*plan, destination.get()).backend,
                  B::kCvtColor);
        ASSERT_EQ(cudaMemcpyAsync(source.get(),
                                  input.bytes.data(),
                                  input.bytes.size(),
                                  cudaMemcpyHostToDevice,
                                  stream),
                  cudaSuccess);
        ASSERT_TRUE(executor.submit(*plan, destination.get(), stream));
        std::vector<std::uint8_t> actual(plan->bytes);
        ASSERT_EQ(
            cudaMemcpyAsync(
                actual.data(), destination.get(), actual.size(), cudaMemcpyDeviceToHost, stream),
            cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        HostImage expected({output, type}, 8, 3);
        reference_convert(input, expected);
        EXPECT_EQ(actual, expected.bytes);
      }
    }
  }
}

// REQ: VISION-016
TEST_F(ConversionTest, BackendFallsBackForAlphaPrecisionFloatAndColorSemantics) {
  DeviceBuffer source(4096), destination(4096);
  for (const auto format : {PixelFormat{L::kRGB, T::kU16, 12}, PixelFormat{L::kRGB, T::kF32}}) {
    HostImage input(format, 8, 3, 16);
    input.attach(source.get());
    auto output = format;
    output.layout = L::kBGR;
    auto plan = detail::make_pixel_plan(input.image, output, 1.F);
    ASSERT_TRUE(plan);
    EXPECT_EQ(detail::select_conversion_backend(*plan, destination.get()).backend, B::kCUDA);
  }
  HostImage input({L::kRGB, T::kU8}, 8, 3);
  input.attach(source.get());
  for (const float alpha : {0.F, 0.375F}) {
    auto plan = detail::make_pixel_plan(input.image, {L::kRGBA, T::kU8}, alpha);
    ASSERT_TRUE(plan);
    EXPECT_EQ(detail::select_conversion_backend(*plan, destination.get()).backend, B::kCUDA);
  }
  auto color =
      detail::make_color_plan(input.image, {.output_color_space = schema::ColorSpace_SRGB});
  ASSERT_TRUE(color);
  EXPECT_EQ(detail::select_conversion_backend(*color, destination.get()).backend, B::kCUDA);
}

// REQ: VISION-016
TEST_F(ConversionTest, BackendChecksAlignmentStrideAndLargeAddressingBeforeDispatch) {
  DeviceBuffer source(4096), destination(4096);
  HostImage input({L::kBGRA, T::kU8}, 8, 3, 1);
  input.attach(source.get());
  auto plan = detail::make_pixel_plan(input.image, {L::kRGBA, T::kU8}, 1.F);
  ASSERT_TRUE(plan);
  EXPECT_EQ(detail::select_conversion_backend(*plan, destination.get()).backend, B::kCUDA);
  plan->source.strides[0] = 32;
  EXPECT_EQ(detail::select_conversion_backend(*plan, destination.get()).backend, B::kCvtColor);
  EXPECT_EQ(
      detail::select_conversion_backend(*plan, static_cast<std::uint8_t*>(destination.get()) + 1)
          .backend,
      B::kCUDA);
  plan->source.strides[0] = static_cast<std::uint64_t>(INT32_MAX) - 3;
  EXPECT_EQ(detail::select_conversion_backend(*plan, destination.get()).backend, B::kCUDA);
}

// REQ: VISION-016
TEST_F(ConversionTest, BackendMatchesGrayCoefficientsAndIntegerNormalization) {
  DeviceBuffer source(4096), destination(4096);
  HostImage input({L::kRGB, T::kU8}, 8, 3);
  input.attach(source.get());
  auto plan = detail::make_pixel_plan(input.image, {L::kGRAY, T::kU8}, 1.F);
  ASSERT_TRUE(plan);
  EXPECT_EQ(detail::select_conversion_backend(*plan, destination.get()).backend, B::kCUDA);
  input.image.color_space = schema::ColorSpace_REC601;
  plan = detail::make_pixel_plan(input.image, {L::kGRAY, T::kU8}, 1.F);
  ASSERT_TRUE(plan);
  EXPECT_EQ(detail::select_conversion_backend(*plan, destination.get()).backend, B::kCvtColor);
  plan = detail::make_pixel_plan(input.image, {L::kRGB, T::kU16}, 1.F);
  ASSERT_TRUE(plan);
  EXPECT_EQ(detail::select_conversion_backend(*plan, destination.get()).backend, B::kConvertTo);
  plan = detail::make_pixel_plan(input.image, input.format, 1.F);
  ASSERT_TRUE(plan);
  EXPECT_EQ(detail::select_conversion_backend(*plan, destination.get()).backend, B::kConvertTo);
}

// REQ: VISION-015
TEST_F(ConversionTest, GrayConversionsPreserveOpaqueAlphaAndLumaPrecision) {
  for (const auto type : {T::kU8, T::kU16}) {
    HostImage input({L::kGRAY, type}, 256, 1);
    for (int x = 0; x < 256; ++x) {
      set_sample(input, 0, x, 0, x / 255.0);
    }
    for (const auto layout : {L::kRGB, L::kBGR, L::kRGBA, L::kBGRA}) {
      HostImage expected({layout, type}, 256, 1);
      reference_convert(input, expected);
      EXPECT_EQ(convert(input, expected.format, stream), expected.bytes);
    }
  }
  for (const auto layout : {L::kRGB, L::kBGR, L::kRGBA, L::kBGRA}) {
    HostImage input({layout, T::kU8}, 256, 256, 16);
    input.image.color_space = schema::ColorSpace_REC601;
    for (int y = 0; y < 256; ++y) {
      for (int x = 0; x < 256; ++x) {
        set_sample(input, 0, input.channels * x, y, x / 255.0);
        set_sample(input, 0, input.channels * x + 1, y, y / 255.0);
        set_sample(input, 0, input.channels * x + 2, y, ((x * 73 + y * 31) & 255) / 255.0);
      }
    }
    HostImage expected({L::kGRAY, T::kU8}, 256, 256);
    for (int y = 0; y < 256; ++y) {
      for (int x = 0; x < 256; ++x) {
        const auto pixel = read_pixel(input, x, y);
        set_sample(expected, 0, x, y, 0.299 * pixel[0] + 0.587 * pixel[1] + 0.114 * pixel[2]);
      }
    }
    expect_bytes(expected, convert(input, expected.format, stream));
  }
  HostImage input({L::kRGB, T::kU16}, 1, 1);
  input.image.color_space = schema::ColorSpace_REC601;
  set_sample(input, 0, 0, 0, 1.0);
  set_sample(input, 0, 1, 0, 0.0);
  set_sample(input, 0, 2, 0, 1.0);
  HostImage expected({L::kGRAY, T::kU16}, 1, 1);
  set_sample(expected, 0, 0, 0, 0.413);
  EXPECT_EQ(convert(input, expected.format, stream), expected.bytes);
}

// REQ: VISION-016
TEST_F(ConversionTest, BothCVCUDABackendsCaptureAndReplayWithoutWorkspace) {
  detail::ConversionExecutor executor;
  HostImage input({L::kBGRA, T::kU8}, 8, 3, 16);
  reference_convert(pattern(8, 3), input);
  DeviceBuffer source(input.bytes.size());
  input.attach(source.get());
  ASSERT_EQ(
      cudaMemcpyAsync(
          source.get(), input.bytes.data(), input.bytes.size(), cudaMemcpyHostToDevice, stream),
      cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  for (const auto output : {PixelFormat{L::kRGBA, T::kU8}, PixelFormat{L::kBGRA, T::kU16}}) {
    auto plan = detail::make_pixel_plan(input.image, output, 1.F);
    ASSERT_TRUE(plan);
    DeviceBuffer destination(plan->bytes);
    ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), cudaSuccess);
    auto submitted = executor.submit(*plan, destination.get(), stream);
    cudaGraph_t graph{};
    ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    ASSERT_TRUE(submitted) << submitted.error().message;
    std::size_t nodes = 0;
    EXPECT_EQ(cudaGraphGetNodes(graph, nullptr, &nodes), cudaSuccess);
    EXPECT_EQ(nodes, 1U);
    cudaGraphExec_t executable{};
    ASSERT_EQ(cudaGraphInstantiate(&executable, graph, 0), cudaSuccess);
    for (int i = 0; i < 3; ++i) {
      EXPECT_EQ(cudaGraphLaunch(executable, stream), cudaSuccess);
    }
    std::vector<std::uint8_t> actual(plan->bytes);
    EXPECT_EQ(cudaMemcpyAsync(
                  actual.data(), destination.get(), actual.size(), cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    HostImage expected(output, 8, 3);
    reference_convert(input, expected);
    EXPECT_EQ(actual, expected.bytes);
    EXPECT_EQ(cudaGraphExecDestroy(executable), cudaSuccess);
    EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  }
}

// REQ: VISION-016
TEST_F(ConversionTest, CVCUDASubmissionFailuresPreserveOutputAndAllowRecovery) {
  detail::ConversionExecutor executor;
  HostImage input({L::kBGRA, T::kU8}, 8, 3, 16);
  reference_convert(pattern(8, 3), input);
  DeviceBuffer source(input.bytes.size());
  input.attach(source.get());
  ASSERT_EQ(
      cudaMemcpyAsync(
          source.get(), input.bytes.data(), input.bytes.size(), cudaMemcpyHostToDevice, stream),
      cudaSuccess);
  for (const auto output : {PixelFormat{L::kRGBA, T::kU8}, PixelFormat{L::kBGRA, T::kU16}}) {
    SCOPED_TRACE(static_cast<int>(output.element_type));
    const auto plan = detail::make_pixel_plan(input.image, output, 1.F);
    ASSERT_TRUE(plan);
    DeviceBuffer destination(plan->bytes);
    const auto backend = output.element_type == T::kU8 ? B::kCvtColor : B::kConvertTo;
    ASSERT_EQ(detail::select_conversion_backend(*plan, destination.get()).backend, backend);
    ASSERT_EQ(cudaMemsetAsync(destination.get(), 0xA5, plan->bytes, stream), cudaSuccess);

    // A mismatched plan safely exercises CV-CUDA's operand rejection before it enqueues work.
    // The public planner never produces this mismatch; no production fault-injection hook is
    // needed.
    auto rejected = *plan;
    rejected.destination.width /= 2;
    ASSERT_EQ(detail::select_conversion_backend(rejected, destination.get()).backend, backend);
    const auto submitted = executor.submit(rejected, destination.get(), stream);
    ASSERT_FALSE(submitted);
    EXPECT_EQ(submitted.error().code, ErrorCode::kFailure);
    EXPECT_NE(submitted.error().message.find("CV-CUDA"), std::string::npos)
        << submitted.error().message;
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);

    std::vector<std::uint8_t> actual(plan->bytes);
    ASSERT_EQ(cudaMemcpyAsync(
                  actual.data(), destination.get(), actual.size(), cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_EQ(actual, (std::vector<std::uint8_t>(plan->bytes, 0xA5)));

    // The failure must leave the same executor and stream usable for a valid conversion.
    ASSERT_TRUE(executor.submit(*plan, destination.get(), stream));
    ASSERT_EQ(cudaMemcpyAsync(
                  actual.data(), destination.get(), actual.size(), cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    HostImage expected(output, 8, 3);
    reference_convert(input, expected);
    EXPECT_EQ(actual, expected.bytes);
  }
}

// REQ: VISION-015
// REQ: VISION-016
TEST_F(ConversionTest, DispatchedIntegerConversionsAreExactAcrossAllIntegerCodes) {
  detail::ConversionExecutor executor;
  for (const auto input_type : {T::kU8, T::kU16}) {
    HostImage input({L::kBGRA, input_type}, 256, 256, 16);
    for (int y = 0; y < 256; ++y) {
      for (int x = 0; x < 256; ++x) {
        for (int c = 0; c < 4; ++c) {
          set_sample(input, 0, 4 * x + c, y, ((256 * y + x + c * 97) & 65535) / 65535.0);
        }
      }
    }
    DeviceBuffer source(input.bytes.size());
    input.attach(source.get());
    ASSERT_EQ(
        cudaMemcpyAsync(
            source.get(), input.bytes.data(), input.bytes.size(), cudaMemcpyHostToDevice, stream),
        cudaSuccess);
    for (const auto output : {PixelFormat{L::kRGBA, input_type},
                              PixelFormat{L::kBGRA, input_type == T::kU8 ? T::kU16 : T::kU8},
                              PixelFormat{L::kBGRA, T::kF32}}) {
      auto plan = detail::make_pixel_plan(input.image, output, 1.F);
      ASSERT_TRUE(plan);
      DeviceBuffer destination(plan->bytes);
      ASSERT_TRUE(executor.submit(*plan, destination.get(), stream));
      HostImage expected(output, 256, 256);
      reference_convert(input, expected);
      std::vector<std::uint8_t> actual(plan->bytes);
      ASSERT_EQ(
          cudaMemcpyAsync(
              actual.data(), destination.get(), actual.size(), cudaMemcpyDeviceToHost, stream),
          cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      expect_bytes(expected, actual);
      if (output.element_type != T::kF32) {
        EXPECT_EQ(actual, expected.bytes);
      }
    }
  }
}

PixelFormat subsampled_format(L layout, schema::ColorRange range, schema::ChromaLocation location) {
  return {layout,
          layout == L::kP010 ? T::kU16 : T::kU8,
          static_cast<std::uint8_t>(layout == L::kP010 ? 10 : 0),
          range,
          location};
}

// A compile-time specialization only replaces descriptor fields the dispatcher has already
// verified, so it must reproduce the generic instantiation's bytes exactly. Launch both for every
// specialized family in both directions, at odd, even and degenerate extents, over random codes.
// REQ: VISION-016
TEST_F(ConversionTest, SpecializedKernelsMatchGenericInstantiationByteForByte) {
  std::vector<PixelFormat> yuv;
  for (const auto layout : {L::kNV12, L::kP010, L::kI420, L::kYUYV, L::kUYVY}) {
    yuv.push_back(
        subsampled_format(layout, schema::ColorRange_LIMITED, schema::ChromaLocation_CENTER));
    yuv.push_back(subsampled_format(layout, schema::ColorRange_FULL, schema::ChromaLocation_LEFT));
  }
  std::vector<PixelFormat> rgb;
  for (const auto layout : {L::kRGB, L::kBGR, L::kRGBA, L::kBGRA}) {
    rgb.push_back({layout, T::kU8});
    for (const std::uint8_t bits : {0, 10, 12}) {
      rgb.push_back({layout, T::kU16, bits});
    }
  }
  std::uint32_t state = 0x5EED5EEDU;
  int compared = 0;
  const auto compare = [&](PixelFormat source_format,
                           PixelFormat destination_format,
                           schema::ColorSpace source_space,
                           const ColorSpaceConverterOpParams* color,
                           int width,
                           int height) {
    SCOPED_TRACE(::testing::Message()
                 << int(source_format.layout) << '/' << int(source_format.element_type) << '/'
                 << int(source_format.significant_bits) << " -> " << int(destination_format.layout)
                 << '/' << int(destination_format.element_type) << '/'
                 << int(destination_format.significant_bits) << ' ' << width << 'x' << height
                 << (color ? " color" : ""));
    HostImage input(source_format, width, height, 8);
    for (auto& byte : input.bytes) {
      state = state * 1664525U + 1013904223U;
      byte = static_cast<std::uint8_t>(state >> 24);
    }
    input.image.color_space = source_space;
    DeviceBuffer source(input.bytes.size());
    input.attach(source.get());
    ASSERT_EQ(
        cudaMemcpyAsync(
            source.get(), input.bytes.data(), input.bytes.size(), cudaMemcpyHostToDevice, stream),
        cudaSuccess);
    auto plan = color ? detail::make_color_plan(input.image, *color)
                      : detail::make_pixel_plan(input.image, destination_format, 0.375F);
    ASSERT_TRUE(plan) << plan.error().message;
    EXPECT_TRUE(detail::conversion_specialized(plan->source, plan->destination, plan->color));
    DeviceBuffer dispatched(plan->bytes), generic(plan->bytes);
    ASSERT_EQ(cudaMemsetAsync(dispatched.get(), 0x11, plan->bytes, stream), cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(generic.get(), 0x22, plan->bytes, stream), cudaSuccess);
    ASSERT_EQ(detail::launch_conversion(plan->source,
                                        plan->destination,
                                        dispatched.get(),
                                        plan->alpha,
                                        plan->kr,
                                        plan->kb,
                                        plan->color,
                                        stream),
              cudaSuccess);
    ASSERT_EQ(detail::launch_conversion(plan->source,
                                        plan->destination,
                                        generic.get(),
                                        plan->alpha,
                                        plan->kr,
                                        plan->kb,
                                        plan->color,
                                        stream,
                                        detail::ConversionKernelSelection::kGeneric),
              cudaSuccess);
    std::vector<std::uint8_t> dispatched_bytes(plan->bytes), generic_bytes(plan->bytes);
    ASSERT_EQ(
        cudaMemcpyAsync(
            dispatched_bytes.data(), dispatched.get(), plan->bytes, cudaMemcpyDeviceToHost, stream),
        cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(
                  generic_bytes.data(), generic.get(), plan->bytes, cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    const auto [first, second] =
        std::mismatch(dispatched_bytes.begin(), dispatched_bytes.end(), generic_bytes.begin());
    EXPECT_EQ(first, dispatched_bytes.end())
        << "byte " << (first - dispatched_bytes.begin()) << ": dispatched " << int(*first)
        << ", generic " << int(*second);
    ++compared;
  };
  for (const auto [width, height] : {std::pair{67, 13}, std::pair{8, 4}, std::pair{1, 3}}) {
    for (const auto& chroma : yuv) {
      for (const auto& color : rgb) {
        compare(chroma, color, schema::ColorSpace_REC709, nullptr, width, height);
        compare(color, chroma, schema::ColorSpace_REC709, nullptr, width, height);
      }
    }
    for (const auto& source : rgb) {
      for (const auto& destination : rgb) {
        if (source.element_type != destination.element_type) {
          continue;  // the SDR specializations fix the element type on both sides
        }
        const ColorSpaceConverterOpParams to_rec709{.output_color_space = schema::ColorSpace_REC709,
                                                    .output_format = destination,
                                                    .alpha = 0.375F};
        compare(source, destination, schema::ColorSpace_SRGB, &to_rec709, width, height);
        const ColorSpaceConverterOpParams to_srgb{.output_color_space = schema::ColorSpace_SRGB,
                                                  .output_format = destination,
                                                  .alpha = 0.375F};
        compare(source, destination, schema::ColorSpace_REC709, &to_srgb, width, height);
      }
    }
  }
  EXPECT_EQ(compared, 3 * (2 * 10 * 16 + 2 * (4 * 4 + 12 * 12)));

  // Pairs outside the specialization lists fall through to the generic instantiation.
  HostImage rgba({L::kRGBA, T::kU8}, 8, 4);
  DeviceBuffer device(rgba.bytes.size());
  rgba.attach(device.get());
  for (const auto output : {PixelFormat{L::kRGBA, T::kF32},
                            PixelFormat{L::kGRAY, T::kU8},
                            PixelFormat{L::kYUV444, T::kF32, 0, schema::ColorRange_FULL},
                            PixelFormat{L::kRGBA1010102, T::kPacked32}}) {
    auto plan = detail::make_pixel_plan(rgba.image, output, 1.F);
    ASSERT_TRUE(plan) << plan.error().message;
    EXPECT_FALSE(detail::conversion_specialized(plan->source, plan->destination, plan->color))
        << int(output.layout);
  }
  for (const auto& params :
       {ColorSpaceConverterOpParams{.output_color_space = schema::ColorSpace_SRGB,
                                    .output_format = PixelFormat{L::kRGBA, T::kU16}},
        ColorSpaceConverterOpParams{.output_color_space = schema::ColorSpace_REC2020_PQ,
                                    .reference_white_nits = 203.F}}) {
    auto plan = detail::make_color_plan(rgba.image, params);
    ASSERT_TRUE(plan) << plan.error().message;
    EXPECT_FALSE(detail::conversion_specialized(plan->source, plan->destination, plan->color))
        << int(params.output_color_space);
  }
}

}  // namespace
}  // namespace holoscan::vision::test
