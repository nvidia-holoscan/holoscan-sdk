// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <span>
#include <string>
#include <utility>

#include <holoscan/core/payload_options.hpp>
#include <holoscan/core/tensor_output_loan.hpp>
#include <holoscan/sensor_io/image_descriptor_scratch.hpp>

#include "conversion_executor.hpp"
#include "image_metadata.hpp"

namespace holoscan::vision::detail {

// The input admits the rank bound shared by every Vision image operator so their outputs can
// connect, since Core rejects a producer whose bound exceeds the consumer's. Each frame is still
// planned as one image: a batched rank-4 tensor is rejected when it arrives. The output never
// exceeds rank 3. Returns the output so each converter can state the Image fields it sets.
template <typename Capacity>
auto& setup_conversion(OperatorSpec& spec, Input<schema::ImageT>& input,
                       Output<schema::ImageT>& output, Capacity capacity) {
  spec.input(input, "input")
      .queue_depth(1U)
      .tensor_field(schema::ImageTensorFields::data)
      .expects_tensor(TensorInputSpec{
          .representation = {.memory_kind = MemoryKind::kCudaDevice},
          .bounds = TensorBounds{.max_rank = ImageTensorView::kMaxRank},
      });
  auto& image = spec.output(output, "output");
  image.tensor_field(schema::ImageTensorFields::data)
      .produces_tensor(
          TensorOutputSpec{
              .representation = {.memory_kind = MemoryKind::kCudaDevice,
                                 .strides = TensorStridePolicy::kContiguousOnly},
              .bounds = TensorBounds{.max_rank = 3U},
              .storage = TensorOutputStorage::kRuntimePool,
          },
          capacity);
  return image;
}

[[nodiscard]] inline expected<void, Error> submit_conversion(
    ExecutionContext& context, ConversionExecutor& executor, Output<schema::ImageT>& output,
    const schema::ImageT& source, sensor_io::ImageDescriptorScratch& metadata,
    const ConversionPlan& plan, const EmitOptions& provenance) {
  if (context.cuda_stream().get() == nullptr) {
    return make_unexpected(
        Error{ErrorCode::kNotSupported, "Conversion requires a runtime CUDA stream"});
  }
  auto copied = metadata.copy_metadata_from(source);
  if (!copied) {
    return make_unexpected(std::move(copied).error());
  }
  auto& image = metadata.image();
  auto loan = output.allocate_tensor(TensorLoanRequest{
      .shape = std::span<const std::int64_t>{plan.shape.data(), plan.rank}, .dtype = plan.dtype});
  if (!loan) {
    return make_unexpected(std::move(loan).error());
  }
  if (loan->device_id().value != source.data->device().device_id) {
    return make_unexpected(
        Error{ErrorCode::kIncompatible, "Conversion input and output devices differ"});
  }
  auto writer = loan->write(context.cuda_stream());
  if (!writer) {
    return make_unexpected(std::move(writer).error());
  }
  update_conversion_metadata(image, plan);
  auto submitted = executor.submit(plan, writer->data(), context.cuda_stream().get());
  if (!submitted) {
    return make_unexpected(std::move(submitted).error());
  }
  auto committed = std::move(*writer).commit();
  if (!committed) {
    return make_unexpected(std::move(committed).error());
  }
  return output.emit_tensor(std::move(*loan), image, provenance);
}

}  // namespace holoscan::vision::detail
