// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Device-independent validation of the HolovizOp descriptors, shared by the HolovizOp constructor
// (which throws a RuntimeError) and the operator catalog (which reports a parameter diagnostic
// that names the offending mapping field).

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>

#include <fmt/format.h>

#include <holoscan/visualization/holoviz_op.hpp>

#include "holoviz_op/backends/image_layout.hpp"

namespace holoscan::visualization::detail {

/// Why a descriptor is invalid: the offending field and a `value=... accepted=...` detail.
struct DescProblem {
  std::string field;
  std::string detail;
};

/// Return the first device-independent problem with the layer \p desc, or nullopt when it is
/// valid. Limits that depend on the device (for example the largest point size) are checked when
/// the operator starts.
[[nodiscard]] inline std::optional<DescProblem> check_layer_desc(const LayerDesc& desc) {
  const auto unit = [](float value) { return value >= 0.0f && value <= 1.0f; };  // NaN is false
  const auto opacity = [&unit](float value) -> std::optional<DescProblem> {
    if (!unit(value)) {
      return DescProblem{"opacity", fmt::format("value={} accepted=[0,1]", value)};
    }
    return std::nullopt;
  };
  const auto color = [&unit](const std::array<float, 4>& value,
                             std::string field) -> std::optional<DescProblem> {
    if (!std::ranges::all_of(value, unit)) {
      return DescProblem{std::move(field),
                         fmt::format("value=({}, {}, {}, {}) accepted=components-in-[0,1]",
                                     value[0],
                                     value[1],
                                     value[2],
                                     value[3])};
    }
    return std::nullopt;
  };
  const auto extent = [](uint32_t width, uint32_t height) -> std::optional<DescProblem> {
    if (width == 0U) {
      return DescProblem{"max_width", "value=0 accepted=>0"};
    }
    if (height == 0U) {
      return DescProblem{"max_height", "value=0 accepted=>0"};
    }
    return std::nullopt;
  };
  return std::visit(
      [&](const auto& d) -> std::optional<DescProblem> {
        using T = std::decay_t<decltype(d)>;
        if constexpr (std::is_same_v<T, ImageLayerDesc>) {
          if (auto problem = extent(d.max_width, d.max_height)) {
            return problem;
          }
          if (!backends::image_layout(d.format, d.max_width, d.max_height)) {
            return DescProblem{
                "format",
                fmt::format("max_width={} max_height={} accepted=supported-format-with-even-"
                            "subsampled-dimensions",
                            d.max_width,
                            d.max_height)};
          }
          return opacity(d.opacity);
        } else if constexpr (std::is_same_v<T, GeometryLayerDesc>) {
          if (d.topologies.empty()) {
            return DescProblem{"topologies", "length=0 accepted=at-least-one-topology"};
          }
          if (d.max_primitives == 0U) {
            return DescProblem{"max_primitives", "value=0 accepted=>0"};
          }
          // default_line_width is not checked: HSDK 5.0 accepted any value here, and a batch
          // that sets its own line width never reads it.
          if (auto problem = color(d.color, "color")) {
            return problem;
          }
          return opacity(d.opacity);
        } else if constexpr (std::is_same_v<T, TextLayerDesc>) {
          if (d.max_glyphs == 0U) {
            return DescProblem{"max_glyphs", "value=0 accepted=>0"};
          }
          return opacity(d.opacity);
        } else {
          static_assert(std::is_same_v<T, LUTLayerDesc>);
          // The table's capacity is lut_size, or the size of color_lut when lut_size is 0.
          if (d.lut_size > kMaxLUTSize) {
            return DescProblem{"lut_size",
                               fmt::format("value={} accepted=[0,{}]", d.lut_size, kMaxLUTSize)};
          }
          if (d.lut_size == 0U && d.color_lut.empty()) {
            return DescProblem{"lut_size", "value=0 accepted=>0-or-a-nonempty-color_lut"};
          }
          const std::size_t capacity = d.lut_size != 0U ? d.lut_size : kMaxLUTSize;
          if (d.color_lut.size() > capacity) {
            return DescProblem{
                "color_lut",
                fmt::format("length={} accepted=[0,{}]", d.color_lut.size(), capacity)};
          }
          for (std::size_t i = 0; i < d.color_lut.size(); ++i) {
            if (auto problem = color(d.color_lut[i], fmt::format("color_lut[{}]", i))) {
              return problem;
            }
          }
          if (auto problem = extent(d.max_width, d.max_height)) {
            return problem;
          }
          return opacity(d.opacity);
        }
      },
      desc);
}

}  // namespace holoscan::visualization::detail
