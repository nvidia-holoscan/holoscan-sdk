// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <span>

#include <holoscan/core/operator_spec.hpp>

#include "image_field_preservation.hpp"
#include "image_payload.hpp"

namespace holoscan::vision::detail {

struct ImageFilterOptions {
  ImageFieldChange change{ImageFieldChange::kPreserve};
  bool values_may_change{};
  std::span<const TensorAxisLayoutMapping> axis_layouts;
};

// Keep the two halves available so Remap can declare its map between its image input and output.
inline void setup_image_filter_input(OperatorSpec& spec, Input<schema::ImageT>& input) {
  spec.input(input, "input")
      .queue_depth(1U)
      .tensor_field(schema::ImageTensorFields::data)
      .expects_tensor(TensorInputSpec{
          .representation = {.memory_kind = MemoryKind::kCudaDevice},
          .bounds = TensorBounds{.max_rank = ImageTensorView::kMaxRank},
      });
}

template <typename Capacity>
TensorOutputSpecBuilder& setup_image_filter_output(OperatorSpec& spec, Input<schema::ImageT>& input,
                                                   Output<schema::ImageT>& output,
                                                   const Capacity& capacity,
                                                   ImageFilterOptions options = {}) {
  auto& image = spec.output(output, "output");
  image.tensor_field(schema::ImageTensorFields::data)
      .produces_tensor(
          TensorOutputSpec{
              .representation = {.memory_kind = MemoryKind::kCudaDevice,
                                 .strides = TensorStridePolicy::kContiguousOnly},
              .bounds = TensorBounds{.max_rank = ImageTensorView::kMaxRank},
              .storage = TensorOutputStorage::kRuntimePool,
          },
          capacity)
      .preserves(input, options.axis_layouts);
  preserve_image_encoding(image, input, options.change);
  preserve_image_color_space(image, input, options.values_may_change);
  return image;
}

template <typename Capacity>
TensorOutputSpecBuilder& setup_image_filter(OperatorSpec& spec, Input<schema::ImageT>& input,
                                            Output<schema::ImageT>& output,
                                            const Capacity& capacity,
                                            ImageFilterOptions options = {}) {
  setup_image_filter_input(spec, input);
  return setup_image_filter_output(spec, input, output, capacity, options);
}

}  // namespace holoscan::vision::detail
