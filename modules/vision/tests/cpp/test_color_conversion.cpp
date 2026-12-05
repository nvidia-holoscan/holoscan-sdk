// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <holoscan/core/graph.hpp>
#include <holoscan/sensor_io/image_metadata.hpp>
#include <holoscan/vision/pixel_format_converter_op.hpp>

#include "conversion_reference.hpp"
#include "operator_test_fixture.hpp"

namespace holoscan::vision::test {
namespace {

using namespace holoscan::schema;
constexpr std::array<ColorSpace, 5> kColors{ColorSpace_SRGB,
                                            ColorSpace_REC709,
                                            ColorSpace_REC2020,
                                            ColorSpace_REC2020_PQ,
                                            ColorSpace_REC2020_HLG};
using Matrix = std::array<std::array<double, 3>, 3>;

// Reference gamut conversion solves RGB->XYZ bases from published chromaticities rather than
// copying the production kernel's direct RGB->RGB coefficients.
Matrix inverse(Matrix matrix) {
  Matrix result{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
  for (int c = 0; c < 3; ++c) {
    const double pivot = matrix[c][c];
    for (int j = 0; j < 3; ++j) {
      matrix[c][j] /= pivot;
      result[c][j] /= pivot;
    }
    for (int row = 0; row < 3; ++row) {
      if (row == c) {
        continue;
      }
      const auto factor = matrix[row][c];
      for (int j = 0; j < 3; ++j) {
        matrix[row][j] -= factor * matrix[c][j];
        result[row][j] -= factor * result[c][j];
      }
    }
  }
  return result;
}

RGBA multiply(const Matrix& matrix, RGBA value) {
  RGBA result{0, 0, 0, value[3]};
  for (int row = 0; row < 3; ++row) {
    for (int c = 0; c < 3; ++c) {
      result[row] += matrix[row][c] * value[c];
    }
  }
  return result;
}

bool wide(ColorSpace color) {
  return color >= ColorSpace_REC2020;
}
bool hdr(ColorSpace color) {
  return color == ColorSpace_REC2020_PQ || color == ColorSpace_REC2020_HLG;
}

Matrix rgb_to_xyz(bool bt2020) {
  const std::array<std::array<double, 2>, 3> primaries =
      bt2020
          ? std::array<std::array<double, 2>, 3>{{{0.708, 0.292}, {0.170, 0.797}, {0.131, 0.046}}}
          : std::array<std::array<double, 2>, 3>{{{0.640, 0.330}, {0.300, 0.600}, {0.150, 0.060}}};
  Matrix matrix{};
  for (int c = 0; c < 3; ++c) {
    matrix[0][c] = primaries[c][0] / primaries[c][1];
    matrix[1][c] = 1;
    matrix[2][c] = (1 - primaries[c][0] - primaries[c][1]) / primaries[c][1];
  }
  const auto scale =
      multiply(inverse(matrix), {0.3127 / 0.3290, 1, (1 - 0.3127 - 0.3290) / 0.3290, 1});
  for (int row = 0; row < 3; ++row) {
    for (int c = 0; c < 3; ++c) {
      matrix[row][c] *= scale[c];
    }
  }
  return matrix;
}

// The display flag decodes Rec.709/BT.2020 with the BT.1886 EOTF (gamma 2.4, zero black) and
// encodes them with its inverse, the convention ITU-R BT.2408 uses between SDR and PQ/HLG.
double decode(double v, ColorSpace space, bool display = false) {
  v = clamp(v);
  switch (space) {
    case ColorSpace_SRGB:
      return v <= 0.04045 ? v / 12.92 : std::pow((v + 0.055) / 1.055, 2.4);
    case ColorSpace_REC709:
      if (display) {
        return std::pow(v, 2.4);
      }
      return v < 0.081 ? v / 4.5 : std::pow((v + 0.099) / 1.099, 1 / 0.45);
    case ColorSpace_REC2020: {
      if (display) {
        return std::pow(v, 2.4);
      }
      constexpr double a = 1.09929682680944, b = 0.018053968510807;
      return v < 4.5 * b ? v / 4.5 : std::pow((v + a - 1) / a, 1 / 0.45);
    }
    case ColorSpace_REC2020_PQ: {
      const double p = std::pow(v, 32.0 / 2523);
      return 10000 * std::pow(std::max(0.0, p - 3424.0 / 4096) / (2413.0 / 128 - 2392.0 / 128 * p),
                              16384.0 / 2610);
    }
    case ColorSpace_REC2020_HLG: {
      constexpr double a = 0.17883277;
      const double b = 1 - 4 * a, c = 0.5 - a * std::log(4 * a);
      return v <= 0.5 ? v * v / 3 : (std::exp((v - c) / a) + b) / 12;
    }
    default:
      return 0;
  }
}

double encode(double v, ColorSpace space, bool display = false) {
  if (space == ColorSpace_REC2020_PQ) {
    const double p = std::pow(clamp(v / 10000), 2610.0 / 16384);
    return std::pow((3424.0 / 4096 + 2413.0 / 128 * p) / (1 + 2392.0 / 128 * p), 2523.0 / 32);
  }
  v = clamp(v);
  if (space == ColorSpace_SRGB) {
    return v <= 0.0031308 ? 12.92 * v : 1.055 * std::pow(v, 1 / 2.4) - 0.055;
  }
  if (space == ColorSpace_REC2020_HLG) {
    constexpr double a = 0.17883277;
    const double b = 1 - 4 * a, c = 0.5 - a * std::log(4 * a);
    return v <= 1.0 / 12 ? std::sqrt(3 * v) : a * std::log(12 * v - b) + c;
  }
  if (display) {
    return std::pow(v, 1 / 2.4);
  }
  const double a = space == ColorSpace_REC709 ? 1.099 : 1.09929682680944;
  const double b = space == ColorSpace_REC709 ? 0.018 : 0.018053968510807;
  return v < b ? 4.5 * v : a * std::pow(v, 0.45) - (a - 1);
}

// The display convention applies only to the SDR side of an SDR/HDR pair.
RGBA reference_color(RGBA pixel, ColorSpace source, ColorSpace destination, bool display = false) {
  if (source == destination) {
    return pixel;
  }
  display = display && hdr(source) != hdr(destination);
  for (int c = 0; c < 3; ++c) {
    pixel[c] = decode(pixel[c], source, display);
  }
  const double white = hdr(source) != hdr(destination) ? 203 : 1;
  double scale = white;
  if (source == ColorSpace_REC2020_PQ) {
    scale = 1;
  }
  if (source == ColorSpace_REC2020_HLG) {
    const double y = 0.2627 * pixel[0] + 0.678 * pixel[1] + 0.0593 * pixel[2];
    scale = y > 0 ? 1000 * std::pow(y, 0.2) : 0;
  }
  for (int c = 0; c < 3; ++c) {
    pixel[c] *= scale;
  }
  if (wide(source) != wide(destination)) {
    pixel =
        multiply(inverse(rgb_to_xyz(wide(destination))), multiply(rgb_to_xyz(wide(source)), pixel));
  }
  if (destination == ColorSpace_REC2020_HLG) {
    for (int c = 0; c < 3; ++c) {
      pixel[c] = std::max(0.0, pixel[c] / 1000);
    }
    const double y = 0.2627 * pixel[0] + 0.678 * pixel[1] + 0.0593 * pixel[2];
    const double inverse_scale = y > 0 ? std::pow(y, 1 / 1.2 - 1) : 0;
    for (int c = 0; c < 3; ++c) {
      pixel[c] *= inverse_scale;
    }
  } else if (destination != ColorSpace_REC2020_PQ) {
    for (int c = 0; c < 3; ++c) {
      pixel[c] /= white;
    }
  }
  for (int c = 0; c < 3; ++c) {
    pixel[c] = encode(pixel[c], destination, display);
  }
  return pixel;
}

class ColorPairs : public ConversionTest, public ::testing::WithParamInterface<int> {};

// REQ: VISION-014
// REQ: VISION-015
TEST_P(ColorPairs, EveryColorPairMatchesIndependentReferenceInFloatAndU16) {
  const auto source_color = kColors[GetParam() / 5], destination_color = kColors[GetParam() % 5];
  for (auto source_format : {PixelFormat{L::kBGRA, T::kU8},
                             PixelFormat{L::kRGB, T::kU16, 12},
                             PixelFormat{L::kRGBA, T::kU16},
                             PixelFormat{L::kRGBA, T::kF32},
                             PixelFormat{L::kRGBA1010102, T::kPacked32}}) {
    HostImage source(source_format, 5, 3, 16);
    reference_convert(pattern(5, 3), source);
    source.image.color_space = source_color;
    for (auto destination : {PixelFormat{L::kRGBA, T::kF32},
                             PixelFormat{L::kBGRA, T::kU16},
                             PixelFormat{L::kRGBA1010102, T::kPacked32},
                             PixelFormat{L::kRGB, T::kU8}}) {
      SCOPED_TRACE(::testing::Message()
                   << "colors " << source_color << '/' << destination_color << " formats "
                   << int(source_format.layout) << '/' << int(source_format.element_type) << " -> "
                   << int(destination.layout) << '/' << int(destination.element_type));
      auto linear_reference = pattern(5, 3);
      for (int y = 0; y < 3; ++y) {
        for (int x = 0; x < 5; ++x) {
          const auto pixel =
              reference_color(read_pixel(source, x, y, 0.375), source_color, destination_color);
          for (int c = 0; c < 4; ++c) {
            set_sample(linear_reference, 0, 4 * x + c, y, pixel[c]);
          }
        }
      }
      HostImage reference(destination, 5, 3);
      reference_convert(linear_reference, reference);
      const ColorSpaceConverterOpParams params{.output_color_space = destination_color,
                                               .output_format = destination,
                                               .alpha = 0.375F,
                                               .reference_white_nits = 203.F,
                                               .hlg_peak_nits = 1000.F,
                                               .hlg_system_gamma = 1.2F};
      expect_bytes(reference, convert(source, destination, stream, 1.F, &params), 1e-4);
    }
  }
}
INSTANTIATE_TEST_SUITE_P(AllColors, ColorPairs, ::testing::Range(0, 25));

// Code values published by the standards, independent of both the kernel and the CPU reference:
// 8-bit narrow-range 100% color bars from BT.601 and BT.709, the 10-bit 75% bars of SMPTE RP 219,
// and the BT.2408 reference-white anchors for PQ and HLG.
// REQ: VISION-014
// REQ: VISION-015
TEST_F(ConversionTest, PublishedColorBarsAndReferenceWhiteMatchTheStandards) {
  struct Bar {
    std::array<float, 3> rgb;
    std::array<int, 3> ycbcr;
  };
  const auto check_bars = [&](schema::ColorSpace space,
                              const PixelFormat& destination,
                              int component_bits,
                              std::span<const Bar>
                                  bars) {
    for (const auto& bar : bars) {
      SCOPED_TRACE(::testing::Message()
                   << "space " << int(space) << " bits " << component_bits << " rgb " << bar.rgb[0]
                   << ',' << bar.rgb[1] << ',' << bar.rgb[2]);
      // Full-scale bars use exact U8 codes; the 75% bars use F32 so 0.75 is exact, since the
      // nearest U8 code (191/255) sits one code from the published values and would hide a
      // two-code error behind the one-code tolerance.
      const bool exact_u8 =
          std::ranges::all_of(bar.rgb, [](float v) { return v == 0.F || v == 1.F; });
      HostImage input({L::kRGB, exact_u8 ? T::kU8 : T::kF32}, 2, 2);
      input.image.color_space = space;
      for (int i = 0; i < 4; ++i) {
        if (exact_u8) {
          for (int c = 0; c < 3; ++c) {
            input.bytes[i * 3 + c] = bar.rgb[c] == 1.F ? 255 : 0;
          }
        } else {
          std::memcpy(input.bytes.data() + i * sizeof(bar.rgb), bar.rgb.data(), sizeof(bar.rgb));
        }
      }
      const auto bytes = convert(input, destination, stream, 1.F);
      const auto code = [&](std::size_t index) {
        if (component_bits == 8) {
          return int(bytes[index]);
        }
        std::uint16_t word{};
        std::memcpy(&word, bytes.data() + index * 2, 2);
        return int(word >> 6);
      };
      // NV12/P010: four luma samples, then the Cb/Cr pair of the single chroma cell.
      EXPECT_NEAR(code(0), bar.ycbcr[0], 1);
      EXPECT_NEAR(code(4), bar.ycbcr[1], 1);
      EXPECT_NEAR(code(5), bar.ycbcr[2], 1);
    }
  };
  const PixelFormat nv12{
      L::kNV12, T::kU8, 0, schema::ColorRange_LIMITED, schema::ChromaLocation_CENTER};
  const PixelFormat p010{
      L::kP010, T::kU16, 10, schema::ColorRange_LIMITED, schema::ChromaLocation_CENTER};
  // BT.709 Table 3 and BT.601 Table 3: 8-bit 100% bars, narrow range.
  const std::array<Bar, 8> rec709{{{{1.F, 1.F, 1.F}, {235, 128, 128}},
                                   {{1.F, 1.F, 0.F}, {219, 16, 138}},
                                   {{0.F, 1.F, 1.F}, {188, 154, 16}},
                                   {{0.F, 1.F, 0.F}, {173, 42, 26}},
                                   {{1.F, 0.F, 1.F}, {78, 214, 230}},
                                   {{1.F, 0.F, 0.F}, {63, 102, 240}},
                                   {{0.F, 0.F, 1.F}, {32, 240, 118}},
                                   {{0.F, 0.F, 0.F}, {16, 128, 128}}}};
  const std::array<Bar, 8> rec601{{{{1.F, 1.F, 1.F}, {235, 128, 128}},
                                   {{1.F, 1.F, 0.F}, {210, 16, 146}},
                                   {{0.F, 1.F, 1.F}, {170, 166, 16}},
                                   {{0.F, 1.F, 0.F}, {145, 54, 34}},
                                   {{1.F, 0.F, 1.F}, {106, 202, 222}},
                                   {{1.F, 0.F, 0.F}, {81, 90, 240}},
                                   {{0.F, 0.F, 1.F}, {41, 240, 110}},
                                   {{0.F, 0.F, 0.F}, {16, 128, 128}}}};
  check_bars(schema::ColorSpace_REC709, nv12, 8, rec709);
  check_bars(schema::ColorSpace_REC601, nv12, 8, rec601);
  // SMPTE RP 219 10-bit 75% bars (BT.709 narrow range).
  const std::array<Bar, 7> rp219{{{{0.75F, 0.75F, 0.75F}, {721, 512, 512}},
                                  {{0.75F, 0.75F, 0.F}, {674, 176, 543}},
                                  {{0.F, 0.75F, 0.75F}, {581, 589, 176}},
                                  {{0.F, 0.75F, 0.F}, {534, 253, 207}},
                                  {{0.75F, 0.F, 0.75F}, {251, 771, 817}},
                                  {{0.75F, 0.F, 0.F}, {204, 435, 848}},
                                  {{0.F, 0.F, 0.75F}, {111, 848, 481}}}};
  check_bars(schema::ColorSpace_REC709, p010, 10, rp219);

  // BT.2408: PQ 58% (0.58069) and HLG 75% at a 1000 cd/m² peak with gamma 1.2 are both the
  // 203 cd/m² reference white. Every anchor below is checked away from the [0, 1] clamp of F32
  // output, so an error in either direction fails: HDR against HDR, and sRGB with a 406 cd/m²
  // white that places the reference white at linear 0.5.
  const auto encoded =
      [&](schema::ColorSpace space, float code, const ColorSpaceConverterOpParams& params) {
        HostImage input({L::kRGB, T::kF32}, 1, 1);
        input.image.color_space = space;
        const std::array<float, 3> pixel{code, code, code};
        std::memcpy(input.bytes.data(), pixel.data(), sizeof(pixel));
        const auto bytes = convert(input, {L::kRGB, T::kF32}, stream, 1.F, &params);
        float value{};
        std::memcpy(&value, bytes.data(), sizeof(value));
        return value;
      };
  const ColorSpaceConverterOpParams to_pq{.output_color_space = schema::ColorSpace_REC2020_PQ,
                                          .hlg_peak_nits = 1000.F,
                                          .hlg_system_gamma = 1.2F};
  const ColorSpaceConverterOpParams to_hlg{.output_color_space = schema::ColorSpace_REC2020_HLG,
                                           .hlg_peak_nits = 1000.F,
                                           .hlg_system_gamma = 1.2F};
  const ColorSpaceConverterOpParams to_srgb{.output_color_space = schema::ColorSpace_SRGB,
                                            .reference_white_nits = 406.F,
                                            .hlg_peak_nits = 1000.F,
                                            .hlg_system_gamma = 1.2F};
  const auto srgb_encode = [](double linear) {
    return static_cast<float>(linear <= 0.0031308 ? linear * 12.92
                                                  : 1.055 * std::pow(linear, 1 / 2.4) - 0.055);
  };
  EXPECT_NEAR(encoded(schema::ColorSpace_REC2020_HLG, 0.75F, to_pq), 0.58069F, 5e-4F);
  EXPECT_NEAR(encoded(schema::ColorSpace_REC2020_PQ, 0.58069F, to_hlg), 0.75F, 5e-4F);
  EXPECT_NEAR(encoded(schema::ColorSpace_REC2020_PQ, 0.58069F, to_srgb), srgb_encode(0.5), 2e-3F);
  EXPECT_NEAR(encoded(schema::ColorSpace_REC2020_HLG, 0.75F, to_srgb), srgb_encode(0.5), 2e-3F);
  // PQ codes for 100 and 1000 cd/m² (0.5081 and 0.7518) land at 100/406 and 1000/406 of white;
  // the latter exceeds 1.0 and must clamp, so it is checked through the HLG encoding instead.
  EXPECT_NEAR(
      encoded(schema::ColorSpace_REC2020_PQ, 0.5081F, to_srgb), srgb_encode(100.0 / 406.0), 2e-3F);
  // HLG 1.0 is the 1000 cd/m² nominal peak.
  EXPECT_NEAR(encoded(schema::ColorSpace_REC2020_PQ, 0.7518F, to_hlg), 1.0F, 5e-4F);
}

// REQ: VISION-014
// REQ: VISION-015
TEST_F(ConversionTest, SDRTransfersMatchEveryU16CodeAndDenseFloatRamps) {
  for (const auto source_color : {ColorSpace_SRGB, ColorSpace_REC709}) {
    const auto destination_color =
        source_color == ColorSpace_SRGB ? ColorSpace_REC709 : ColorSpace_SRGB;
    for (const auto type : {T::kU16, T::kF32}) {
      HostImage input({L::kBGRA, type}, 256, 256, 16);
      input.image.color_space = source_color;
      HostImage reference({L::kRGBA, T::kU16}, 256, 256);
      HostImage floating({L::kRGBA, T::kF32}, 256, 256);
      for (int y = 0; y < 256; ++y) {
        for (int x = 0; x < 256; ++x) {
          for (int c = 0; c < 4; ++c) {
            set_sample(input, 0, 4 * x + c, y, ((256 * y + x + 23771 * c) & 65535) / 65535.0);
          }
          const auto color =
              reference_color(read_pixel(input, x, y), source_color, destination_color);
          for (int c = 0; c < 4; ++c) {
            set_sample(reference, 0, 4 * x + c, y, color[c]);
            set_sample(floating, 0, 4 * x + c, y, color[c]);
          }
        }
      }
      for (const auto* expected : {&reference, &floating}) {
        const ColorSpaceConverterOpParams params{.output_color_space = destination_color,
                                                 .output_format = expected->format};
        expect_bytes(*expected, convert(input, expected->format, stream, 1.F, &params), 2e-6);
      }
    }
  }
}

// REQ: VISION-014
// REQ: VISION-015
TEST_F(ConversionTest, WideGamutAndHDRTransfersMatchDenseFloatAndU16Ramps) {
  for (const auto type : {T::kU16, T::kF32}) {
    for (const bool gray : {true, false}) {
      HostImage input({L::kRGBA, type}, 256, 256, 16);
      for (int i = 0; i < 65536; ++i) {
        for (int c = 0; c < 4; ++c) {
          const int code = gray ? i : (i * (c * 5461 + 1) + c * 23771) & 65535;
          set_sample(input, 0, 4 * (i % 256) + c, i / 256, code / 65535.0);
        }
      }
      for (const auto source_color : kColors) {
        input.image.color_space = source_color;
        for (const auto destination_color : kColors) {
          if (source_color == destination_color ||
              (!wide(source_color) && !wide(destination_color))) {
            continue;
          }
          SCOPED_TRACE(::testing::Message() << "source=" << int(source_color)
                                            << " destination=" << int(destination_color)
                                            << " type=" << int(type) << " gray=" << gray);
          HostImage integer({L::kRGBA, T::kU16}, 256, 256);
          HostImage floating({L::kRGBA, T::kF32}, 256, 256);
          for (int i = 0; i < 65536; ++i) {
            const auto color = reference_color(
                read_pixel(input, i % 256, i / 256), source_color, destination_color);
            for (int c = 0; c < 4; ++c) {
              set_sample(integer, 0, 4 * (i % 256) + c, i / 256, color[c]);
              set_sample(floating, 0, 4 * (i % 256) + c, i / 256, color[c]);
            }
          }
          for (const auto* expected : {&integer, &floating}) {
            const ColorSpaceConverterOpParams params{.output_color_space = destination_color,
                                                     .output_format = expected->format,
                                                     .reference_white_nits = 203.F,
                                                     .hlg_peak_nits = 1000.F,
                                                     .hlg_system_gamma = 1.2F};
            expect_bytes(*expected, convert(input, expected->format, stream, 1.F, &params), 1e-4);
          }
        }
      }
    }
  }
}

// REQ: VISION-014
// REQ: VISION-015
TEST_F(ConversionTest, PQToRec709PreservesEncodingBreakpointAfterGamutConversion) {
  HostImage input({L::kRGBA, T::kF32}, 256, 16);
  input.image.color_space = ColorSpace_REC2020_PQ;
  HostImage integer({L::kRGBA, T::kU16}, 256, 16);
  HostImage floating({L::kRGBA, T::kF32}, 256, 16);
  const auto narrow_to_xyz = rgb_to_xyz(false);
  const auto xyz_to_wide = inverse(rgb_to_xyz(true));
  for (int i = 0; i < 4096; ++i) {
    // Put red on both sides of Rec.709's 0.018 linear breakpoint while varying green and
    // blue. PQ storage rounding and the narrowing matrix perturb the final linear value;
    // rounding it to FP32 before choosing the encoding branch can move it across the jump.
    const RGBA linear{0.018 + ((i & 15) - 8) * 1e-10,
                      0.02 + ((i * 23771) & 65535) / 100000.0,
                      0.02 + ((i * 5461) & 65535) / 100000.0,
                      1};
    const auto wide_linear = multiply(xyz_to_wide, multiply(narrow_to_xyz, linear));
    for (int c = 0; c < 4; ++c) {
      set_sample(input,
                 0,
                 4 * (i % 256) + c,
                 i / 256,
                 c == 3 ? 1 : encode(wide_linear[c] * 203, ColorSpace_REC2020_PQ));
    }
    const auto color = reference_color(
        read_pixel(input, i % 256, i / 256), ColorSpace_REC2020_PQ, ColorSpace_REC709);
    for (int c = 0; c < 4; ++c) {
      set_sample(integer, 0, 4 * (i % 256) + c, i / 256, color[c]);
      set_sample(floating, 0, 4 * (i % 256) + c, i / 256, color[c]);
    }
  }
  for (const auto* expected : {&integer, &floating}) {
    const ColorSpaceConverterOpParams params{.output_color_space = ColorSpace_REC709,
                                             .output_format = expected->format,
                                             .reference_white_nits = 203.F};
    expect_bytes(*expected, convert(input, expected->format, stream, 1.F, &params), 1e-4);
  }
}

// REQ: VISION-014
// REQ: VISION-015
TEST_F(ConversionTest, SDRTransferBreakpointsPreserveBranchAndClippingSemantics) {
  for (const auto source_color : {ColorSpace_SRGB, ColorSpace_REC709}) {
    const auto destination_color =
        source_color == ColorSpace_SRGB ? ColorSpace_REC709 : ColorSpace_SRGB;
    HostImage input({L::kRGB, T::kF32}, 128, 1);
    input.image.color_space = source_color;
    const double input_break = source_color == ColorSpace_SRGB ? 0.04045 : 0.081;
    const double output_break =
        encode(destination_color == ColorSpace_SRGB ? 0.0031308 : 0.018, source_color);
    for (int x = 0; x < 128; ++x) {
      const float value = static_cast<float>(x < 64 ? input_break : output_break);
      float adjusted = value;
      for (int i = 0; i < std::abs(x % 64 - 32); ++i) {
        adjusted = std::nextafter(adjusted, x % 64 < 32 ? 0.F : 1.F);
      }
      for (int c = 0; c < 3; ++c) {
        set_sample(input, 0, 3 * x + c, 0, adjusted);
      }
    }
    HostImage reference(input.format, 128, 1);
    for (int x = 0; x < 128; ++x) {
      const auto color = reference_color(read_pixel(input, x, 0), source_color, destination_color);
      for (int c = 0; c < 3; ++c) {
        set_sample(reference, 0, 3 * x + c, 0, color[c]);
      }
    }
    const ColorSpaceConverterOpParams params{.output_color_space = destination_color};
    expect_bytes(reference, convert(input, input.format, stream, 1.F, &params), 2e-6);
  }
}

// Convention test: the Rec.709 midtone value pins the inverse-OETF (scene-light) decode the
// operator uses by default, not a value a standard publishes; the display-referred (BT.1886)
// option changes it deliberately and is covered below.
// REQ: VISION-014
// REQ: VISION-018
TEST_F(ConversionTest, MidtonesDecodeRec709AndAlreadyToneMappedSRGBUsesItsCurrentTag) {
  HostImage input({L::kRGB, T::kF32}, 1, 1);
  for (int c = 0; c < 3; ++c) {
    set_sample(input, 0, c, 0, 0.5);
  }
  // A producer has already tone-mapped to this sRGB value. Only the resulting encoding matters.
  input.image.color_space = ColorSpace_SRGB;
  const ColorSpaceConverterOpParams to709{.output_color_space = ColorSpace_REC709};
  auto output = convert(input, input.format, stream, 1.F, &to709);
  ASSERT_EQ(output.size(), 12U);
  float value{};
  std::memcpy(&value, output.data(), 4);
  EXPECT_NEAR(value, 0.45018853, 1e-6);
  input.image.color_space = ColorSpace_REC709;
  const ColorSpaceConverterOpParams to_srgb{.output_color_space = ColorSpace_SRGB};
  output = convert(input, input.format, stream, 1.F, &to_srgb);
  std::memcpy(&value, output.data(), 4);
  EXPECT_NEAR(value, 0.54645807, 1e-6);
}

// BT.2408 maps SDR into PQ and HLG through the BT.1886 display EOTF: 100% Rec.709 white lands on
// the 203 cd/m² reference white (PQ 0.5806) and midtones follow the pure 2.4 power, so Rec.709
// code 0.5 reaches 38.5 cd/m² instead of the 52.7 cd/m² of the default scene-light decode. The
// option is symmetric (PQ/HLG back to SDR encodes with the inverse EOTF), leaves sRGB and SDR-only
// pairs unchanged, and keeps the one-code and 1e-4 contracts.
// REQ: VISION-014
// REQ: VISION-018
TEST_F(ConversionTest, DisplayReferredSDRMatchesBT2408AnchorsAndRoundTrips) {
  const auto encoded =
      [&](ColorSpace space, float code, const ColorSpaceConverterOpParams& params) {
        HostImage input({L::kRGB, T::kF32}, 1, 1);
        input.image.color_space = space;
        const std::array<float, 3> pixel{code, code, code};
        std::memcpy(input.bytes.data(), pixel.data(), sizeof(pixel));
        const auto bytes = convert(input, {L::kRGB, T::kF32}, stream, 1.F, &params);
        float value{};
        std::memcpy(&value, bytes.data(), sizeof(value));
        return value;
      };
  const ColorSpaceConverterOpParams scene_to_pq{.output_color_space = ColorSpace_REC2020_PQ,
                                                .reference_white_nits = 203.F};
  const ColorSpaceConverterOpParams display_to_pq{.output_color_space = ColorSpace_REC2020_PQ,
                                                  .reference_white_nits = 203.F,
                                                  .sdr_reference = SDRReference::kDisplay};
  const ColorSpaceConverterOpParams display_to_hlg{.output_color_space = ColorSpace_REC2020_HLG,
                                                   .reference_white_nits = 203.F,
                                                   .hlg_peak_nits = 1000.F,
                                                   .hlg_system_gamma = 1.2F,
                                                   .sdr_reference = SDRReference::kDisplay};
  const ColorSpaceConverterOpParams display_to_709{.output_color_space = ColorSpace_REC709,
                                                   .reference_white_nits = 203.F,
                                                   .sdr_reference = SDRReference::kDisplay};
  // BT.2408 anchors: 100% SDR white is the PQ 58% / HLG 75% reference white in both conventions.
  EXPECT_NEAR(encoded(ColorSpace_REC709, 1.F, display_to_pq), 0.58069F, 5e-4F);
  EXPECT_NEAR(encoded(ColorSpace_REC709, 1.F, scene_to_pq), 0.58069F, 5e-4F);
  EXPECT_NEAR(encoded(ColorSpace_REC709, 1.F, display_to_hlg), 0.75F, 5e-4F);
  for (const float code : {0.05F, 0.1F, 0.25F, 0.5F, 0.75F, 0.9F}) {
    SCOPED_TRACE(::testing::Message() << "code " << code);
    const double display_nits = std::pow(code, 2.4) * 203;
    const double scene_nits = decode(code, ColorSpace_REC709) * 203;
    EXPECT_NEAR(encoded(ColorSpace_REC709, code, display_to_pq),
                encode(display_nits, ColorSpace_REC2020_PQ),
                1e-4F);
    EXPECT_NEAR(encoded(ColorSpace_REC709, code, scene_to_pq),
                encode(scene_nits, ColorSpace_REC2020_PQ),
                1e-4F);
    EXPECT_NEAR(encoded(ColorSpace_REC2020, code, display_to_pq),
                encode(display_nits, ColorSpace_REC2020_PQ),
                1e-4F);
    // The two conventions are deliberately different below white, well beyond the tolerance.
    EXPECT_GT(std::abs(encoded(ColorSpace_REC709, code, display_to_pq) -
                       encoded(ColorSpace_REC709, code, scene_to_pq)),
              1e-3F);
    // PQ back to Rec.709 under the same convention is its inverse.
    EXPECT_NEAR(
        encoded(
            ColorSpace_REC2020_PQ, encoded(ColorSpace_REC709, code, display_to_pq), display_to_709),
        code,
        2e-4F);
    // sRGB is defined by its display EOTF, so the option does not change it.
    EXPECT_EQ(encoded(ColorSpace_SRGB, code, display_to_pq),
              encoded(ColorSpace_SRGB, code, scene_to_pq));
  }
  EXPECT_NEAR(
      encoded(ColorSpace_REC709, 0.5F, display_to_pq), encode(38.5, ColorSpace_REC2020_PQ), 1e-3F);
  EXPECT_NEAR(
      encoded(ColorSpace_REC709, 0.5F, scene_to_pq), encode(52.7, ColorSpace_REC2020_PQ), 1e-3F);
  // An SDR pair carries no absolute luminance and ignores the selection byte for byte.
  HostImage sdr({L::kBGRA, T::kU16}, 64, 4, 16);
  reference_convert(pattern(64, 4), sdr);
  sdr.image.color_space = ColorSpace_SRGB;
  const ColorSpaceConverterOpParams scene_to_709{.output_color_space = ColorSpace_REC709};
  const ColorSpaceConverterOpParams display_sdr_to_709{.output_color_space = ColorSpace_REC709,
                                                       .sdr_reference = SDRReference::kDisplay};
  EXPECT_EQ(convert(sdr, sdr.format, stream, 1.F, &scene_to_709),
            convert(sdr, sdr.format, stream, 1.F, &display_sdr_to_709));
}

// REQ: VISION-015
// REQ: VISION-018
TEST_F(ConversionTest, DisplayReferredSDRPairsMatchDenseU16AndFloatRamps) {
  constexpr std::array<ColorSpace, 3> kSDR{ColorSpace_SRGB, ColorSpace_REC709, ColorSpace_REC2020};
  constexpr std::array<ColorSpace, 2> kHDR{ColorSpace_REC2020_PQ, ColorSpace_REC2020_HLG};
  for (const auto type : {T::kU16, T::kF32}) {
    HostImage input({L::kRGBA, type}, 256, 256, 16);
    for (int i = 0; i < 65536; ++i) {
      for (int c = 0; c < 4; ++c) {
        set_sample(input,
                   0,
                   4 * (i % 256) + c,
                   i / 256,
                   ((i * (c * 5461 + 1) + c * 23771) & 65535) / 65535.0);
      }
    }
    for (const auto sdr : kSDR) {
      for (const auto hdr_space : kHDR) {
        for (const bool to_hdr : {true, false}) {
          const auto source_color = to_hdr ? sdr : hdr_space;
          const auto destination_color = to_hdr ? hdr_space : sdr;
          SCOPED_TRACE(::testing::Message() << "source=" << int(source_color) << " destination="
                                            << int(destination_color) << " type=" << int(type));
          input.image.color_space = source_color;
          HostImage integer({L::kRGBA, T::kU16}, 256, 256);
          HostImage floating({L::kRGBA, T::kF32}, 256, 256);
          for (int i = 0; i < 65536; ++i) {
            const auto color = reference_color(
                read_pixel(input, i % 256, i / 256), source_color, destination_color, true);
            for (int c = 0; c < 4; ++c) {
              set_sample(integer, 0, 4 * (i % 256) + c, i / 256, color[c]);
              set_sample(floating, 0, 4 * (i % 256) + c, i / 256, color[c]);
            }
          }
          for (const auto* expected : {&integer, &floating}) {
            const ColorSpaceConverterOpParams params{.output_color_space = destination_color,
                                                     .output_format = expected->format,
                                                     .reference_white_nits = 203.F,
                                                     .hlg_peak_nits = 1000.F,
                                                     .hlg_system_gamma = 1.2F,
                                                     .sdr_reference = SDRReference::kDisplay};
            expect_bytes(*expected, convert(input, expected->format, stream, 1.F, &params), 1e-4);
          }
        }
      }
    }
  }
}

// REQ: VISION-014
TEST_F(ConversionTest, RejectsYUVGrayUnsupportedColorsAndMissingLuminance) {
  HostImage input({L::kRGBA, T::kF32}, 1, 1);
  DeviceBuffer src(input.bytes.size());
  input.attach(src.get());
  for (auto color : {ColorSpace_UNSPECIFIED, ColorSpace_REC601, static_cast<ColorSpace>(99)}) {
    EXPECT_FALSE(detail::make_color_plan(input.image, {.output_color_space = color}));
    auto invalid = input.image;
    invalid.color_space = color;
    EXPECT_FALSE(detail::make_color_plan(invalid, {.output_color_space = ColorSpace_SRGB}));
  }
  for (auto color : {ColorSpace_REC2020_PQ, ColorSpace_REC2020_HLG}) {
    EXPECT_FALSE(detail::make_color_plan(input.image, {.output_color_space = color}));
  }
  input.image.color_space = ColorSpace_REC2020_PQ;
  EXPECT_FALSE(detail::make_color_plan(input.image, {.output_color_space = ColorSpace_REC709}));
  EXPECT_FALSE(detail::make_color_plan(
      input.image, {.output_color_space = ColorSpace_REC2020_HLG, .hlg_peak_nits = 1000.F}));
  // hlg_peak_nits is required independently of hlg_system_gamma, in both HLG directions.
  EXPECT_FALSE(detail::make_color_plan(
      input.image, {.output_color_space = ColorSpace_REC2020_HLG, .hlg_system_gamma = 1.2F}));
  input.image.color_space = ColorSpace_REC2020_HLG;
  EXPECT_FALSE(detail::make_color_plan(
      input.image, {.output_color_space = ColorSpace_REC2020_PQ, .hlg_system_gamma = 1.2F}));
  input.image.color_space = ColorSpace_REC709;
  EXPECT_FALSE(detail::make_color_plan(input.image,
                                       {.output_color_space = ColorSpace_REC2020_HLG,
                                        .reference_white_nits = 203.F,
                                        .hlg_system_gamma = 1.2F}));
  EXPECT_TRUE(detail::make_color_plan(input.image,
                                      {.output_color_space = ColorSpace_REC2020_HLG,
                                       .reference_white_nits = 203.F,
                                       .hlg_peak_nits = 1000.F,
                                       .hlg_system_gamma = 1.2F}));
  input.image.color_space = ColorSpace_REC2020_PQ;
  for (auto format : formats()) {
    if (format.layout != L::kGRAY && !is_yuv(format.layout)) {
      continue;
    }
    EXPECT_FALSE(detail::make_color_plan(input.image,
                                         {.output_color_space = ColorSpace_SRGB,
                                          .output_format = format,
                                          .reference_white_nits = 203.F}));
    HostImage non_rgb(format, 1, 1);
    non_rgb.attach(src.get());
    EXPECT_FALSE(detail::make_color_plan(non_rgb.image, {.output_color_space = ColorSpace_SRGB}));
  }
  for (float invalid :
       {-1.F, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
    EXPECT_FALSE(detail::make_color_plan(
        input.image, {.output_color_space = ColorSpace_SRGB, .reference_white_nits = invalid}));
    EXPECT_FALSE(detail::make_color_plan(input.image,
                                         {.output_color_space = ColorSpace_REC2020_HLG,
                                          .hlg_peak_nits = 1000.F,
                                          .hlg_system_gamma = invalid}));
  }
}

// REQ: VISION-013
// REQ: VISION-014
TEST(ConversionParameters, RejectsInvalidStaticConfigurationBeforeExecution) {
  Graph graph{"conversion-parameter-validation"};
  auto pixel = graph.op<PixelFormatConverterOp>("pixel");
  auto color = graph.op<ColorSpaceConverterOp>("color");
  EXPECT_THROW(color.set_params(ColorSpaceConverterOpParams{}), RuntimeError);
  // REC601 is a schema value, but not a supported destination.
  EXPECT_THROW(
      color.set_params(ColorSpaceConverterOpParams{.output_color_space = ColorSpace_REC601}),
      RuntimeError);
  for (const auto format : {PixelFormat{L::kNV12, T::kU8},
                            PixelFormat{L::kNV12, T::kU8, 0, ColorRange_LIMITED},
                            PixelFormat{L::kRGB, T::kU16, 9},
                            PixelFormat{L::kGRAY, T::kF32}}) {
    EXPECT_THROW(pixel.set_params(PixelFormatConverterOpParams{.output_format = format}),
                 RuntimeError);
    EXPECT_THROW(color.set_params(ColorSpaceConverterOpParams{.output_color_space = ColorSpace_SRGB,
                                                              .output_format = format}),
                 RuntimeError);
  }
  for (const auto invalid : {-1.F,
                             10001.F,
                             std::numeric_limits<float>::infinity(),
                             std::numeric_limits<float>::quiet_NaN()}) {
    EXPECT_THROW(color.set_params(ColorSpaceConverterOpParams{.output_color_space = ColorSpace_SRGB,
                                                              .reference_white_nits = invalid}),
                 RuntimeError);
    EXPECT_THROW(color.set_params(ColorSpaceConverterOpParams{.output_color_space = ColorSpace_SRGB,
                                                              .hlg_peak_nits = invalid}),
                 RuntimeError);
  }
  for (const auto invalid :
       {-1.F, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
    EXPECT_THROW(color.set_params(ColorSpaceConverterOpParams{.output_color_space = ColorSpace_SRGB,
                                                              .hlg_system_gamma = invalid}),
                 RuntimeError);
  }
  // The alpha range is enforced at authoring time, before the planner sees a frame.
  for (const auto invalid : {-0.1F,
                             1.1F,
                             std::numeric_limits<float>::infinity(),
                             std::numeric_limits<float>::quiet_NaN()}) {
    EXPECT_THROW(pixel.set_params(PixelFormatConverterOpParams{.output_format = {L::kRGBA, T::kU8},
                                                               .alpha = invalid}),
                 RuntimeError);
    EXPECT_THROW(color.set_params(ColorSpaceConverterOpParams{.output_color_space = ColorSpace_SRGB,
                                                              .alpha = invalid}),
                 RuntimeError);
  }
  // Declared-input widths and the SDR convention are bounded domains at authoring time; REC601
  // is a schema value the color converter cannot decode.
  for (const std::uint8_t invalid : {1, 9, 11, 24, 64, 255}) {
    EXPECT_THROW(pixel.set_params(PixelFormatConverterOpParams{.output_format = {L::kRGBA, T::kU8},
                                                               .input_significant_bits = invalid}),
                 RuntimeError);
    EXPECT_THROW(color.set_params(ColorSpaceConverterOpParams{.output_color_space = ColorSpace_SRGB,
                                                              .input_significant_bits = invalid}),
                 RuntimeError);
  }
  EXPECT_THROW(color.set_params(ColorSpaceConverterOpParams{
                   .output_color_space = ColorSpace_SRGB, .input_color_space = ColorSpace_REC601}),
               RuntimeError);
  EXPECT_THROW(
      color.set_params(ColorSpaceConverterOpParams{.output_color_space = ColorSpace_SRGB,
                                                   .sdr_reference = static_cast<SDRReference>(2)}),
      RuntimeError);
  EXPECT_THROW(
      pixel.set_params(PixelFormatConverterOpParams{
          .output_format = {L::kRGBA, T::kU8}, .input_color_range = static_cast<ColorRange>(3)}),
      RuntimeError);
  EXPECT_NO_THROW(
      pixel.set_params(PixelFormatConverterOpParams{.output_format = {L::kRGBA, T::kU8},
                                                    .input_color_space = ColorSpace_REC601,
                                                    .input_color_range = ColorRange_LIMITED,
                                                    .input_chroma_location = ChromaLocation_LEFT,
                                                    .input_significant_bits = 12}));
  EXPECT_NO_THROW(
      color.set_params(ColorSpaceConverterOpParams{.output_color_space = ColorSpace_REC2020_PQ,
                                                   .reference_white_nits = 203.F,
                                                   .sdr_reference = SDRReference::kDisplay,
                                                   .input_color_space = ColorSpace_REC709,
                                                   .input_significant_bits = 12}));
  EXPECT_NO_THROW(
      color.set_params(ColorSpaceConverterOpParams{.output_color_space = ColorSpace_SRGB}));
  for (const auto format : formats()) {
    EXPECT_NO_THROW(pixel.set_params(PixelFormatConverterOpParams{.output_format = format}));
    if (format.layout != L::kGRAY && !is_yuv(format.layout)) {
      EXPECT_NO_THROW(color.set_params(ColorSpaceConverterOpParams{
          .output_color_space = ColorSpace_SRGB, .output_format = format}));
    }
  }
}

// A declared input color space fixes the conversion every accepted frame would run, so a
// configuration that lacks the luminance parameters that conversion needs is rejected when the
// operator starts, before any resource is prepared, instead of on the first frame. Same-space
// conversion, an undeclared source, and complete configurations still start, and the frame-level
// check remains for sources the frame establishes.
// REQ: VISION-014
// REQ: VISION-017
TEST_F(ConversionTest, RejectsKnownInvalidLuminanceAtStartup) {
  const auto start_rejects = [](const ColorSpaceConverterOpParams& params,
                                std::string_view parameter) {
    ColorSpaceConverterOp color;
    holoscan::test::SyntheticOperatorFixture fixture{color};
    ASSERT_TRUE(fixture.bind_initial_params(params));
    try {
      color.start();
      FAIL() << "expected startup rejection naming " << parameter;
    } catch (const RuntimeError& error) {
      EXPECT_EQ(error.code(), ErrorCode::kInvalidArgument);
      EXPECT_NE(std::string_view{error.what()}.find(parameter), std::string_view::npos)
          << error.what();
    }
  };
  const auto start_accepts = [](const ColorSpaceConverterOpParams& params) {
    ColorSpaceConverterOp color;
    holoscan::test::SyntheticOperatorFixture fixture{color};
    ASSERT_TRUE(fixture.bind_initial_params(params));
    ASSERT_NO_THROW(color.start());
    // The check runs again on restart, ahead of the retained executor.
    color.stop();
    ASSERT_NO_THROW(color.start());
  };
  // SDR/HDR crossings in both directions need the reference white.
  start_rejects(
      {.output_color_space = ColorSpace_REC2020_PQ, .input_color_space = ColorSpace_REC709},
      "reference_white_nits");
  start_rejects(
      {.output_color_space = ColorSpace_REC709, .input_color_space = ColorSpace_REC2020_PQ},
      "reference_white_nits");
  // HLG at either end needs its peak and system gamma, also for the HDR/HDR pair with PQ.
  start_rejects({.output_color_space = ColorSpace_SRGB,
                 .reference_white_nits = 203.F,
                 .input_color_space = ColorSpace_REC2020_HLG},
                "hlg_peak_nits");
  start_rejects({.output_color_space = ColorSpace_REC2020_HLG,
                 .reference_white_nits = 203.F,
                 .hlg_peak_nits = 1000.F,
                 .input_color_space = ColorSpace_REC709},
                "hlg_system_gamma");
  start_rejects(
      {.output_color_space = ColorSpace_REC2020_HLG, .input_color_space = ColorSpace_REC2020_PQ},
      "hlg_peak_nits");
  // Out-of-domain scalars and conventions never reach start(): parameter binding rejects them,
  // as RejectsInvalidStaticConfigurationBeforeExecution covers.
  // Complete crossings, same-space conversion without luminance, HLG/PQ without a reference
  // white, and an undeclared source all start; the last defers the check to each frame.
  start_accepts({.output_color_space = ColorSpace_REC2020_PQ,
                 .reference_white_nits = 203.F,
                 .sdr_reference = SDRReference::kDisplay,
                 .input_color_space = ColorSpace_REC709});
  start_accepts({.output_color_space = ColorSpace_REC2020_HLG,
                 .reference_white_nits = 203.F,
                 .hlg_peak_nits = 1000.F,
                 .hlg_system_gamma = 1.2F,
                 .input_color_space = ColorSpace_SRGB});
  start_accepts({.output_color_space = ColorSpace_REC709, .input_color_space = ColorSpace_REC709});
  start_accepts({.output_color_space = ColorSpace_REC2020_HLG,
                 .hlg_peak_nits = 1000.F,
                 .hlg_system_gamma = 1.2F,
                 .input_color_space = ColorSpace_REC2020_PQ});
  start_accepts({.output_color_space = ColorSpace_REC2020_PQ});
  // The undeclared configuration still fails closed on a frame that establishes the crossing.
  HostImage input({L::kRGBA, T::kF32}, 1, 1);
  DeviceBuffer src(input.bytes.size());
  input.attach(src.get());
  input.image.color_space = ColorSpace_REC709;
  const auto deferred =
      detail::make_color_plan(input.image, {.output_color_space = ColorSpace_REC2020_PQ});
  ASSERT_FALSE(deferred);
  EXPECT_NE(deferred.error().message.find("reference_white_nits"), std::string::npos);
}

// REQ: VISION-014
TEST(ConversionParameters, RejectsMissingDestinationAtStartup) {
  ColorSpaceConverterOp color;
  try {
    color.start();
    FAIL() << "expected missing destination color space rejection";
  } catch (const RuntimeError& error) {
    EXPECT_EQ(error.code(), ErrorCode::kInvalidArgument);
    EXPECT_NE(std::string_view{error.what()}.find("output_color_space"), std::string_view::npos);
  }
}

// REQ: VISION-014
TEST_F(ConversionTest, ColorPlanDiagnosticsIdentifyInputOrOutputConfiguration) {
  HostImage input({L::kRGBA, T::kF32}, 1, 1);
  DeviceBuffer src(input.bytes.size());
  input.attach(src.get());
  auto invalid = detail::make_color_plan(input.image, {});
  ASSERT_FALSE(invalid);
  EXPECT_NE(invalid.error().message.find("output_color_space"), std::string::npos);
  input.image.color_space = ColorSpace_UNSPECIFIED;
  invalid = detail::make_color_plan(input.image, {.output_color_space = ColorSpace_SRGB});
  ASSERT_FALSE(invalid);
  EXPECT_NE(invalid.error().message.find("input Image.color_space"), std::string::npos);
  input.image.color_space = ColorSpace_SRGB;
  invalid = detail::make_color_plan(
      input.image,
      {.output_color_space = ColorSpace_SRGB, .output_format = PixelFormat{L::kGRAY, T::kU8}});
  ASSERT_FALSE(invalid);
  EXPECT_NE(invalid.error().message.find("output_format"), std::string::npos);
  HostImage gray({L::kGRAY, T::kU8}, 1, 1);
  gray.attach(src.get());
  invalid = detail::make_color_plan(gray.image, {.output_color_space = ColorSpace_SRGB});
  ASSERT_FALSE(invalid);
  EXPECT_NE(invalid.error().message.find("input Image"), std::string::npos);
}

// A demosaiced U16 frame arrives with an unspecified color space and unknown precision; the
// declared-input parameters resolve both without an intermediate operator, never override a
// tagged frame, and reject a contradicting tag naming the field and both values.
// REQ: VISION-014
// REQ: VISION-017
TEST_F(ConversionTest, ColorPlanAppliesDeclaredInputOnlyToUntaggedFrames) {
  HostImage input({L::kRGBA, T::kU16}, 1, 1);
  DeviceBuffer src(input.bytes.size());
  input.attach(src.get());
  input.image.color_space = ColorSpace_UNSPECIFIED;
  input.image.significant_bits = kUnknownImageSignificantBits;
  EXPECT_FALSE(detail::make_color_plan(input.image, {.output_color_space = ColorSpace_SRGB}));
  EXPECT_FALSE(detail::make_color_plan(
      input.image,
      {.output_color_space = ColorSpace_SRGB, .input_color_space = ColorSpace_REC709}));
  auto plan = detail::make_color_plan(input.image,
                                      {.output_color_space = ColorSpace_SRGB,
                                       .input_color_space = ColorSpace_REC709,
                                       .input_significant_bits = 12});
  ASSERT_TRUE(plan) << plan.error().message;
  EXPECT_TRUE(plan->color.enabled);
  EXPECT_EQ(plan->color.source, ColorSpace_REC709);
  EXPECT_EQ(plan->source.bits, 12);
  // The preserved default output representation carries the declared width.
  EXPECT_EQ(plan->output.format.significant_bits, 12);
  auto published = input.image;
  detail::update_conversion_metadata(published, *plan);
  EXPECT_EQ(published.color_space, ColorSpace_SRGB);
  EXPECT_EQ(published.significant_bits, 12);
  // Resolving to the destination space bypasses color arithmetic like a tagged frame would.
  plan = detail::make_color_plan(input.image,
                                 {.output_color_space = ColorSpace_REC709,
                                  .input_color_space = ColorSpace_REC709,
                                  .input_significant_bits = 12});
  ASSERT_TRUE(plan) << plan.error().message;
  EXPECT_FALSE(plan->color.enabled);
  // Declaring a color space the converter cannot decode fails as an untagged frame would.
  EXPECT_FALSE(detail::make_color_plan(input.image,
                                       {.output_color_space = ColorSpace_SRGB,
                                        .input_color_space = ColorSpace_REC601,
                                        .input_significant_bits = 12}));

  input.image.color_space = ColorSpace_SRGB;
  input.image.significant_bits = 12;
  const auto plain =
      detail::make_color_plan(input.image, {.output_color_space = ColorSpace_REC709});
  const auto agreeing = detail::make_color_plan(input.image,
                                                {.output_color_space = ColorSpace_REC709,
                                                 .input_color_space = ColorSpace_SRGB,
                                                 .input_significant_bits = 12});
  ASSERT_TRUE(plain && agreeing);
  EXPECT_EQ(agreeing->color.source, plain->color.source);
  EXPECT_EQ(agreeing->source.bits, plain->source.bits);
  const auto conflict = detail::make_color_plan(
      input.image,
      {.output_color_space = ColorSpace_REC709, .input_color_space = ColorSpace_REC709});
  ASSERT_FALSE(conflict);
  EXPECT_EQ(conflict.error().code, ErrorCode::kInvalidArgument);
  EXPECT_NE(conflict.error().message.find(
                "input Image.color_space SRGB disagrees with input_color_space REC709"),
            std::string::npos)
      << conflict.error().message;
  const auto width_conflict = detail::make_color_plan(
      input.image, {.output_color_space = ColorSpace_REC709, .input_significant_bits = 10});
  ASSERT_FALSE(width_conflict);
  EXPECT_NE(width_conflict.error().message.find(
                "input Image.significant_bits 12 disagrees with input_significant_bits 10"),
            std::string::npos)
      << width_conflict.error().message;
}

// REQ: VISION-014
TEST_F(ConversionTest, ClippingAndHDRValuesPreservePrecisionWithoutU8Intermediate) {
  HostImage input({L::kRGBA, T::kF32}, 3, 1);
  const std::array<float, 12> values{-1.F,
                                     2.F,
                                     std::numeric_limits<float>::quiet_NaN(),
                                     0.375F,
                                     0.50807842F,
                                     0.50807842F,
                                     0.50807842F,
                                     0.7F,
                                     0.7518271F,
                                     0.7518271F,
                                     0.7518271F,
                                     0.5F};
  std::memcpy(input.bytes.data(), values.data(), sizeof(values));
  input.image.color_space = ColorSpace_REC2020_PQ;
  const ColorSpaceConverterOpParams params{.output_color_space = ColorSpace_REC2020,
                                           .reference_white_nits = 203.F};
  const auto output = convert(input, input.format, stream, 1.F, &params);
  ASSERT_EQ(output.size(), sizeof(values));
  std::array<float, 12> result{};
  std::memcpy(result.data(), output.data(), output.size());
  EXPECT_EQ(result[0], 0.F);
  EXPECT_EQ(result[1], 1.F);
  EXPECT_EQ(result[2], 0.F);
  EXPECT_FLOAT_EQ(result[3], 0.375F);
  EXPECT_NEAR(result[4], encode(100.0 / 203.0, ColorSpace_REC2020), 3e-5);
  EXPECT_GT(std::abs(result[4] * 255.F - std::round(result[4] * 255.F)), 0.01F);
  EXPECT_EQ(result[8], 1.F);  // 1000 nits deterministically clips at the 203-nit SDR white.
  EXPECT_FLOAT_EQ(result[11], 0.5F);
}

}  // namespace
}  // namespace holoscan::vision::test

namespace holoscan::vision::test {
namespace {
// REQ: VISION-015
TEST_F(ConversionTest, PQGamutCancellationKeepsU16WithinOneCode) {
  HostImage source({L::kRGB, T::kF32}, 1, 1);
  for (const auto values :
       {std::array<float, 3>{0.9703360795974731F, 0.7315695881843567F, 0.10819970071315765F},
        std::array<float, 3>{0.8575543761253357F, 0.9613928198814392F, 0.9080607295036316F}}) {
    std::memcpy(source.bytes.data(), values.data(), sizeof(values));
    source.image.color_space = schema::ColorSpace_REC2020_PQ;
    HostImage reference_float({L::kRGBA, T::kF32}, 1, 1);
    const auto expected = reference_color({values[0], values[1], values[2], 1},
                                          schema::ColorSpace_REC2020_PQ,
                                          schema::ColorSpace_SRGB);
    for (int c = 0; c < 4; ++c) {
      set_sample(reference_float, 0, c, 0, expected[c]);
    }
    HostImage reference({L::kRGBA, T::kU16}, 1, 1);
    reference_convert(reference_float, reference);
    const ColorSpaceConverterOpParams params{.output_color_space = schema::ColorSpace_SRGB,
                                             .output_format = reference.format,
                                             .reference_white_nits = 203.F};
    expect_bytes(reference, convert(source, reference.format, stream, 1.F, &params));
  }
}
}  // namespace
}  // namespace holoscan::vision::test

namespace holoscan::vision::test {
namespace {
// REQ: VISION-014
TEST_F(ConversionTest, HLGClipsEncodedOutputAfterInverseOOTF) {
  HostImage source({L::kRGB, T::kF32}, 1, 1);
  const std::array<float, 3> values{1.F, 0.50807842F, 0.50807842F};
  std::memcpy(source.bytes.data(), values.data(), sizeof(values));
  source.image.color_space = schema::ColorSpace_REC2020_PQ;
  const ColorSpaceConverterOpParams params{.output_color_space = schema::ColorSpace_REC2020_HLG,
                                           .hlg_peak_nits = 1000.F,
                                           .hlg_system_gamma = 1.2F};
  const auto output = convert(source, source.format, stream, 1.F, &params);
  ASSERT_EQ(output.size(), 12U);
  std::array<float, 3> result{};
  std::memcpy(result.data(), output.data(), output.size());
  EXPECT_EQ(result[0], 1.F);
  EXPECT_NEAR(result[1], 0.504170, 2e-6);
  EXPECT_NEAR(result[2], 0.504170, 2e-6);
}
}  // namespace
}  // namespace holoscan::vision::test

namespace holoscan::vision::test {
namespace {
// Bright BT.2020 PQ colors whose red component nearly cancels in the BT.2020 -> Rec.709 matrix.
std::vector<RGBA> near_gamut_boundary_pq_colors(int count) {
  const auto narrow = inverse(rgb_to_xyz(false)), broad = rgb_to_xyz(true);
  Matrix matrix{};
  for (int row = 0; row < 3; ++row) {
    for (int c = 0; c < 3; ++c) {
      for (int k = 0; k < 3; ++k) {
        matrix[row][c] += narrow[row][k] * broad[k][c];
      }
    }
  }
  std::uint32_t state = 0x12345678;
  auto random = [&] {
    state = 1664525U * state + 1013904223U;
    return state / double(UINT32_MAX);
  };
  std::vector<RGBA> colors;
  for (int i = 0; i < count; ++i) {
    const double green = 300 + 3000 * random(), blue = 300 + 3000 * random();
    const double red = (-matrix[0][1] * green - matrix[0][2] * blue + random()) / matrix[0][0];
    colors.push_back({encode(red, schema::ColorSpace_REC2020_PQ),
                      encode(green, schema::ColorSpace_REC2020_PQ),
                      encode(blue, schema::ColorSpace_REC2020_PQ),
                      1});
  }
  return colors;
}

// Reference for a PQ-tagged source, computed from the codes the source image actually stores.
HostImage u16_reference_for(const HostImage& source, ColorSpace destination_color) {
  const int width = source.image.width;
  HostImage reference_float({L::kRGBA, T::kF32}, width, source.image.height);
  for (int y = 0; y < source.image.height; ++y) {
    for (int x = 0; x < width; ++x) {
      const auto pixel = read_pixel(source, x, y);
      const auto expected =
          reference_color(pixel, schema::ColorSpace_REC2020_PQ, destination_color);
      for (int c = 0; c < 4; ++c) {
        set_sample(reference_float, 0, 4 * x + c, y, expected[c]);
      }
    }
  }
  HostImage reference({L::kRGBA, T::kU16}, width, source.image.height);
  reference_convert(reference_float, reference);
  return reference;
}

// REQ: VISION-015
TEST_F(ConversionTest, PQNearGamutBoundaryVectorsKeepIntegerPrecision) {
  constexpr int kCount = 256;
  HostImage source({L::kRGB, T::kF32}, kCount, 1);
  const auto colors = near_gamut_boundary_pq_colors(kCount);
  for (int i = 0; i < kCount; ++i) {
    for (int c = 0; c < 3; ++c) {
      set_sample(source, 0, 3 * i + c, 0, colors[i][c]);
    }
  }
  source.image.color_space = schema::ColorSpace_REC2020_PQ;
  const auto reference = u16_reference_for(source, schema::ColorSpace_SRGB);
  const ColorSpaceConverterOpParams params{.output_color_space = schema::ColorSpace_SRGB,
                                           .output_format = reference.format,
                                           .reference_white_nits = 203.F};
  expect_bytes(reference, convert(source, reference.format, stream, 1.F, &params));
}

// Integer sources must be normalized without FP32 rounding before the PQ decode: that rounding
// alone, amplified by the PQ slope and the cancelling matrix, exceeds one U16 code.
// REQ: VISION-015
TEST_F(ConversionTest, IntegerPQSourcesKeepU16WithinOneCodeNearGamutBoundary) {
  constexpr int kCount = 256;
  HostImage staging({L::kRGBA, T::kF32}, kCount, 1);
  const auto colors = near_gamut_boundary_pq_colors(kCount);
  for (int i = 0; i < kCount; ++i) {
    for (int c = 0; c < 4; ++c) {
      set_sample(staging, 0, 4 * i + c, 0, colors[i][c]);
    }
  }
  for (const auto source_format : {PixelFormat{L::kRGB, T::kU16},
                                   PixelFormat{L::kRGBA, T::kU16, 10},
                                   PixelFormat{L::kRGBA1010102, T::kPacked32},
                                   PixelFormat{L::kBGRA, T::kU8}}) {
    HostImage source(source_format, kCount, 1);
    reference_convert(staging, source);
    source.image.color_space = schema::ColorSpace_REC2020_PQ;
    for (const auto destination_color : {schema::ColorSpace_SRGB, schema::ColorSpace_REC709}) {
      SCOPED_TRACE(::testing::Message()
                   << "source " << int(source_format.layout) << '/'
                   << int(source_format.element_type) << '/' << int(source_format.significant_bits)
                   << " -> " << destination_color);
      const auto reference = u16_reference_for(source, destination_color);
      const ColorSpaceConverterOpParams params{.output_color_space = destination_color,
                                               .output_format = reference.format,
                                               .reference_white_nits = 203.F};
      expect_bytes(reference, convert(source, reference.format, stream, 1.F, &params));
    }
  }
}

// REQ: VISION-015
TEST_F(ConversionTest, IntegerPQSourcesKeepU16WithinOneCodeOnRandomColors) {
  constexpr int kSize = 256;
  HostImage source({L::kRGB, T::kU16}, kSize, kSize);
  std::uint64_t state = 0xC0FFEE42D15EA5E5ULL;
  for (int y = 0; y < kSize; ++y) {
    for (int x = 0; x < kSize; ++x) {
      for (int c = 0; c < 3; ++c) {
        state = 6364136223846793005ULL * state + 1442695040888963407ULL;
        set_sample(source, 0, 3 * x + c, y, static_cast<double>(state >> 48) / 65535.0);
      }
    }
  }
  source.image.color_space = schema::ColorSpace_REC2020_PQ;
  for (const auto destination_color : {schema::ColorSpace_SRGB, schema::ColorSpace_REC709}) {
    SCOPED_TRACE(::testing::Message() << "destination " << destination_color);
    const auto reference = u16_reference_for(source, destination_color);
    const ColorSpaceConverterOpParams params{.output_color_space = destination_color,
                                             .output_format = reference.format,
                                             .reference_white_nits = 203.F};
    expect_bytes(reference, convert(source, reference.format, stream, 1.F, &params));
  }
}
}  // namespace
}  // namespace holoscan::vision::test
