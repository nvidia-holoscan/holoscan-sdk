/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>

#include <holoscan/core/tensor_contract_types.hpp>

namespace holoscan::detail {

inline constexpr std::array kTensorFactNames{
    std::pair{TensorFact::kMemoryKind, std::string_view{"memory_kind"}},
    std::pair{TensorFact::kDtype, std::string_view{"dtype"}},
    std::pair{TensorFact::kRank, std::string_view{"rank"}},
    std::pair{TensorFact::kStrides, std::string_view{"strides"}},
    std::pair{TensorFact::kBounds, std::string_view{"bounds"}},
    std::pair{TensorFact::kAxisLayout, std::string_view{"axis_layout"}}};

[[nodiscard]] constexpr std::string_view tensor_fact_name(TensorFact fact) noexcept {
  for (const auto& [value, name] : kTensorFactNames) {
    if (value == fact)
      return name;
  }
  return "unknown";
}

[[nodiscard]] inline std::string tensor_fact_names_text(std::uint32_t facts) {
  std::string names;
  for (const auto& [fact, name] : kTensorFactNames) {
    if ((facts & static_cast<std::uint32_t>(fact)) != 0U) {
      if (!names.empty())
        names += ", ";
      names += name;
    }
  }
  return names;
}

}  // namespace holoscan::detail
