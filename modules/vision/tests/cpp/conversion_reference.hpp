// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <utility>
#include <vector>

#include "conversion_test_utils.hpp"

namespace holoscan::vision::test {

inline bool is_yuv(L layout) {
  return layout == L::kYUV444 || layout == L::kNV12 || layout == L::kI420 || layout == L::kP010 ||
         layout == L::kYUYV || layout == L::kUYVY;
}

inline bool has_alpha(L layout) {
  return layout == L::kRGBA || layout == L::kBGRA || layout == L::kRGBA1010102;
}

inline double sample(const HostImage& image, int plane, int column, int row) {
  const auto* p = image.bytes.data() + image.offsets[plane] + image.pitch[plane] * row +
                  image.component_bytes * column;
  if (image.format.element_type == T::kF32) {
    float v;
    std::memcpy(&v, p, sizeof(v));
    return clamp(v);
  }
  if (image.component_bytes == 2) {
    const unsigned word = p[0] + 256U * p[1];
    return (word >> (16 - image.bits)) / static_cast<double>((1U << image.bits) - 1);
  }
  return p[0] / 255.0;
}

inline void set_sample(HostImage& image, int plane, int column, int row, double value) {
  auto* p = image.bytes.data() + image.offsets[plane] + image.pitch[plane] * row +
            image.component_bytes * column;
  if (image.format.element_type == T::kF32) {
    const auto v = static_cast<float>(clamp(value));
    std::memcpy(p, &v, sizeof(v));
  } else {
    const auto code =
        static_cast<unsigned>(std::floor(clamp(value) * ((1U << image.bits) - 1) + 0.5));
    const unsigned word = image.component_bytes == 2 ? code << (16 - image.bits) : code;
    p[0] = word & 255U;
    if (image.component_bytes == 2) {
      p[1] = word >> 8;
    }
  }
}

inline double yuv_code(const HostImage& image, double value, bool chroma, bool encode) {
  const bool floating = image.format.element_type == T::kF32;
  const double maximum = floating ? 255.0 : (1U << image.bits) - 1;
  const double factor = floating ? 1.0 : 1U << (image.bits - 8);
  double offset = 0.0;
  double scale = 1.0;
  if (image.format.color_range == schema::ColorRange_LIMITED) {
    offset = (chroma ? 128.0 : 16.0) * factor / maximum;
    scale = (chroma ? 224.0 : 219.0) * factor / maximum;
  } else if (chroma) {
    offset = floating ? 0.5 : 128.0 * factor / maximum;
  }
  return encode ? offset + value * scale : (value - offset) / scale;
}

struct LumaCoefficients {
  double kr;
  double kb;
};

inline LumaCoefficients luma_coefficients(schema::ColorSpace space) {
  switch (space) {
    case schema::ColorSpace_REC601:
      return {0.299, 0.114};
    case schema::ColorSpace_REC2020:
    case schema::ColorSpace_REC2020_PQ:
    case schema::ColorSpace_REC2020_HLG:
      return {0.2627, 0.0593};
    default:
      return {0.2126, 0.0722};
  }
}

inline RGBA rgb_to_yuv(RGBA value, LumaCoefficients coefficients) {
  const auto [kr, kb] = coefficients;
  const double y = kr * value[0] + (1.0 - kr - kb) * value[1] + kb * value[2];
  return {y, (value[2] - y) / (2.0 - 2.0 * kb), (value[0] - y) / (2.0 - 2.0 * kr), value[3]};
}

inline RGBA yuv_to_rgb(RGBA value, LumaCoefficients coefficients) {
  const auto [kr, kb] = coefficients;
  const double r = value[0] + (2.0 - 2.0 * kr) * value[2];
  const double b = value[0] + (2.0 - 2.0 * kb) * value[1];
  return {r, (value[0] - kr * r - kb * b) / (1.0 - kr - kb), b, value[3]};
}

inline RGBA read_chroma_cell(const HostImage& image, int cx, int cy) {
  const auto layout = image.format.layout;
  const bool packed = layout == L::kYUYV || layout == L::kUYVY;
  const int ch = packed ? image.image.height : (image.image.height + 1) / 2;
  cx = std::clamp(cx, 0, (image.image.width - 1) / 2);
  cy = std::clamp(cy, 0, ch - 1);
  double u, v;
  if (packed) {
    const int offset = layout == L::kYUYV ? 1 : 0;
    u = sample(image, 0, cx * 4 + offset, cy);
    v = sample(image, 0, cx * 4 + offset + 2, cy);
  } else {
    u = sample(image, 1, layout == L::kI420 ? cx : 2 * cx, cy);
    v = sample(image, layout == L::kI420 ? 2 : 1, layout == L::kI420 ? cx : 2 * cx + 1, cy);
  }
  return {0.0, yuv_code(image, u, true, false), yuv_code(image, v, true, false), 1.0};
}

inline RGBA interpolate_chroma(const HostImage& image, double cx, double cy) {
  const int ix = static_cast<int>(std::floor(cx)), iy = static_cast<int>(std::floor(cy));
  RGBA value{};
  for (int dy = 0; dy < 2; ++dy) {
    for (int dx = 0; dx < 2; ++dx) {
      const double weight = (dx ? cx - ix : 1 - cx + ix) * (dy ? cy - iy : 1 - cy + iy);
      const auto cell = read_chroma_cell(image, ix + dx, iy + dy);
      value[1] += cell[1] * weight;
      value[2] += cell[2] * weight;
    }
  }
  return value;
}

inline RGBA read_pixel(const HostImage& image, int x, int y, double alpha = 1.0,
                       bool as_yuv = false) {
  const auto layout = image.format.layout;
  RGBA value{0, 0, 0, alpha};
  if (is_yuv(layout)) {
    if (layout == L::kYUV444) {
      for (int c = 0; c < 3; ++c) {
        value[c] = yuv_code(image, sample(image, 0, 3 * x + c, y), c != 0, false);
      }
    } else {
      const bool packed = layout == L::kYUYV || layout == L::kUYVY;
      const int column = packed ? 4 * (x / 2) + 2 * (x % 2) + (layout == L::kUYVY) : x;
      value[0] = yuv_code(image, sample(image, 0, column, y), false, false);
      const double cx =
          (x - (image.format.chroma_location == schema::ChromaLocation_CENTER ? 0.5 : 0.0)) / 2.0;
      const double cy =
          packed ? y
                 : (y -
                    (image.format.chroma_location == schema::ChromaLocation_TOP_LEFT ? 0.0 : 0.5)) /
                       2.0;
      const auto chroma = interpolate_chroma(image, cx, cy);
      value[1] = chroma[1];
      value[2] = chroma[2];
    }
    return as_yuv ? value : yuv_to_rgb(value, luma_coefficients(image.image.color_space));
  }
  if (layout == L::kRGBA1010102) {
    const auto* p = image.bytes.data() + image.pitch[0] * y + 4 * x;
    const std::uint32_t word = p[0] | (p[1] << 8) | (p[2] << 16) | (std::uint32_t{p[3]} << 24);
    value = {double(word & 1023U) / 1023,
             double((word >> 10) & 1023U) / 1023,
             double((word >> 20) & 1023U) / 1023,
             double(word >> 30) / 3};
  } else if (layout == L::kGRAY) {
    value[0] = value[1] = value[2] = sample(image, 0, x, y);
    return as_yuv ? RGBA{value[0], 0.0, 0.0, alpha} : value;
  } else {
    const bool bgr = layout == L::kBGR || layout == L::kBGRA;
    value[0] = sample(image, 0, image.channels * x + (bgr ? 2 : 0), y);
    value[1] = sample(image, 0, image.channels * x + 1, y);
    value[2] = sample(image, 0, image.channels * x + (bgr ? 0 : 2), y);
    if (has_alpha(layout)) {
      value[3] = sample(image, 0, image.channels * x + 3, y);
    }
  }
  return as_yuv ? rgb_to_yuv(value, luma_coefficients(image.image.color_space)) : value;
}

// Independent double-precision CPU reference. Full-resolution chroma integrates intersections
// with luma pixel squares; subsampled sources interpolate their lattice along each changed axis.
inline void reference_convert(const HostImage& source, HostImage& output, double alpha = 1.0) {
  const auto layout = output.format.layout;
  const int width = output.image.width, height = output.image.height;
  const bool packed = layout == L::kYUYV || layout == L::kUYVY;
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const bool direct_luma = layout == L::kGRAY && is_yuv(source.format.layout);
      auto pixel = read_pixel(source, x, y, alpha, is_yuv(layout) || direct_luma);
      if (layout == L::kRGBA1010102) {
        std::uint32_t word = 0;
        for (int c = 0; c < 4; ++c) {
          const unsigned maximum = c == 3 ? 3 : 1023;
          word |= static_cast<unsigned>(std::floor(clamp(pixel[c]) * maximum + 0.5)) << (10 * c);
        }
        for (int i = 0; i < 4; ++i) {
          output.bytes[output.pitch[0] * y + 4 * x + i] = word >> (8 * i);
        }
      } else if (is_yuv(layout)) {
        const int column = layout == L::kYUV444 ? 3 * x
                           : packed             ? 4 * (x / 2) + 2 * (x % 2) + (layout == L::kUYVY)
                                                : x;
        set_sample(output, 0, column, y, yuv_code(output, pixel[0], false, true));
        if (packed && x == width - 1 && x % 2 == 0) {
          set_sample(output, 0, column + 2, y, yuv_code(output, pixel[0], false, true));
        }
        if (layout == L::kYUV444) {
          set_sample(output, 0, 3 * x + 1, y, yuv_code(output, pixel[1], true, true));
          set_sample(output, 0, 3 * x + 2, y, yuv_code(output, pixel[2], true, true));
        }
      } else if (layout == L::kGRAY) {
        const double luma = direct_luma || source.format.layout == L::kGRAY
                                ? pixel[0]
                                : rgb_to_yuv(pixel, luma_coefficients(source.image.color_space))[0];
        set_sample(output, 0, x, y, luma);
      } else {
        if (layout == L::kBGR || layout == L::kBGRA) {
          std::swap(pixel[0], pixel[2]);
        }
        for (int c = 0; c < output.channels; ++c) {
          set_sample(output, 0, output.channels * x + c, y, pixel[c]);
        }
      }
    }
  }
  if (!is_yuv(layout) || layout == L::kYUV444) {
    return;
  }
  const int sy = packed ? 1 : 2;
  const double ox = output.format.chroma_location == schema::ChromaLocation_CENTER ? 0.5 : 0;
  const double oy =
      !packed && output.format.chroma_location != schema::ChromaLocation_TOP_LEFT ? 0.5 : 0;
  for (int cy = 0; cy < (height + sy - 1) / sy; ++cy) {
    for (int cx = 0; cx < (width + 1) / 2; ++cx) {
      RGBA chroma{};
      const int source_sy =
          source.format.layout == L::kYUYV || source.format.layout == L::kUYVY ? 1 : 2;
      if (is_yuv(source.format.layout) && source.format.layout != L::kYUV444) {
        const double source_ox =
            source.format.chroma_location == schema::ChromaLocation_CENTER ? 0.5 : 0;
        const double source_oy =
            source_sy == 2 && source.format.chroma_location != schema::ChromaLocation_TOP_LEFT ? 0.5
                                                                                               : 0;
        const double sample_x = cx + (ox - source_ox) / 2;
        if (source_sy >= sy) {
          chroma = interpolate_chroma(source, sample_x, (sy * cy + oy - source_oy) / source_sy);
        } else {
          const double top = sy * cy + oy - sy / 2.0;
          for (int y = static_cast<int>(std::floor(top)); y <= std::ceil(top + sy); ++y) {
            const double weight =
                std::max(0.0, std::min(y + 0.5, top + sy) - std::max(y - 0.5, top)) / sy;
            const auto cell = interpolate_chroma(source, sample_x, y);
            chroma[1] += cell[1] * weight;
            chroma[2] += cell[2] * weight;
          }
        }
      } else {
        const double left = 2 * cx + ox - 1, top = sy * cy + oy - sy / 2.0;
        for (int y = static_cast<int>(std::floor(top)); y <= std::ceil(top + sy); ++y) {
          for (int x = static_cast<int>(std::floor(left)); x <= std::ceil(left + 2); ++x) {
            const double area =
                std::max(0.0, std::min(x + 0.5, left + 2) - std::max(x - 0.5, left)) *
                std::max(0.0, std::min(y + 0.5, top + sy) - std::max(y - 0.5, top));
            const auto p = read_pixel(
                source, std::clamp(x, 0, width - 1), std::clamp(y, 0, height - 1), alpha, true);
            chroma[1] += area * p[1] / (2 * sy);
            chroma[2] += area * p[2] / (2 * sy);
          }
        }
      }
      const double u = yuv_code(output, chroma[1], true, true),
                   v = yuv_code(output, chroma[2], true, true);
      if (packed) {
        set_sample(output, 0, 4 * cx + (layout == L::kYUYV), cy, u);
        set_sample(output, 0, 4 * cx + 2 + (layout == L::kYUYV), cy, v);
      } else {
        set_sample(output, 1, layout == L::kI420 ? cx : 2 * cx, cy, u);
        set_sample(output, layout == L::kI420 ? 2 : 1, layout == L::kI420 ? cx : 2 * cx + 1, cy, v);
      }
    }
  }
}

inline HostImage pattern(int width, int height) {
  HostImage image({L::kRGBA, T::kF32}, width, height);
  constexpr std::array<RGBA, 8> pixels{{{0, 0, 0, 0},
                                        {1, 1, 1, 1},
                                        {1, 0, 0, 0.5},
                                        {0, 1, 0, 0.25},
                                        {0, 0, 1, 0.75},
                                        {0.25, 0.5, 0.75, 0.33},
                                        {0.42, 0.19, 0.61, 0.9},
                                        {0.018, 0.18, 0.81, 0.1}}};
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const auto& p = pixels[(y * width + x) % pixels.size()];
      for (int c = 0; c < 4; ++c) {
        set_sample(image, 0, 4 * x + c, y, p[c]);
      }
    }
  }
  return image;
}

inline void expect_bytes(const HostImage& reference, const std::vector<std::uint8_t>& actual,
                         double tolerance = 2e-5) {
  ASSERT_EQ(actual.size(), reference.bytes.size());
  if (reference.format.element_type == T::kPacked32) {
    for (std::size_t i = 0; i < actual.size(); i += 4) {
      std::uint32_t expected_word{}, actual_word{};
      std::memcpy(&expected_word, reference.bytes.data() + i, 4);
      std::memcpy(&actual_word, actual.data() + i, 4);
      for (int c = 0; c < 4; ++c) {
        const auto mask = c == 3 ? 3U : 1023U;
        EXPECT_LE(std::abs(int((expected_word >> (10 * c)) & mask) -
                           int((actual_word >> (10 * c)) & mask)),
                  1);
      }
    }
    return;
  }
  for (std::size_t i = 0; i < actual.size(); i += reference.component_bytes) {
    if (reference.format.element_type == T::kF32) {
      float expected_value{}, actual_value{};
      std::memcpy(&expected_value, reference.bytes.data() + i, 4);
      std::memcpy(&actual_value, actual.data() + i, 4);
      EXPECT_NEAR(expected_value, actual_value, tolerance) << "byte " << i;
    } else if (reference.component_bytes == 2) {
      const int expected_word = reference.bytes[i] + 256 * reference.bytes[i + 1];
      const int actual_word = actual[i] + 256 * actual[i + 1];
      const int shift = 16 - reference.bits;
      EXPECT_EQ(actual_word & ((1 << shift) - 1), 0) << "padding byte " << i;
      EXPECT_LE(std::abs((expected_word >> shift) - (actual_word >> shift)), 1) << "byte " << i;
    } else {
      EXPECT_LE(std::abs(int(actual[i]) - int(reference.bytes[i])), 1) << "byte " << i;
    }
  }
}

}  // namespace holoscan::vision::test
