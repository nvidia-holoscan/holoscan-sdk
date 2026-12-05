// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cvcuda/OpConvertTo.hpp>
#include <cvcuda/OpCvtColor.hpp>

#include "conversion_plan.hpp"

namespace holoscan::vision::detail {

enum class ConversionBackend { kCUDA, kCvtColor, kConvertTo };

struct ConversionDispatch {
  ConversionBackend backend{ConversionBackend::kCUDA};
  NVCVColorConversionCode code{};
  double scale{1.0};
};

// Called only after planning has validated the source allocation and destination geometry.
// Backend restrictions are eligibility checks, not restrictions on the public pixel formats.
[[nodiscard]] ConversionDispatch select_conversion_backend(const ConversionPlan& plan,
                                                           const void* output);

// Created at operator start and retained through runtime quiescence. Submission borrows both
// allocations, uses the caller's stream, and performs no device allocation or synchronization.
class ConversionExecutor {
 public:
  [[nodiscard]] expected<void, Error> submit(const ConversionPlan& plan, void* output,
                                             cudaStream_t stream);

 private:
  cvcuda::CvtColor color_;
  cvcuda::ConvertTo numeric_;
};

}  // namespace holoscan::vision::detail
