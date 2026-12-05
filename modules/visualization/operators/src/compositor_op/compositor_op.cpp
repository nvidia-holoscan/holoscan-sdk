// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <holoscan/visualization/compositor_op.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>

#include <cuda_runtime_api.h>
#include <fmt/format.h>

#include <holoscan/core/tensor_contract.hpp>
#include <holoscan/core/tensor_output_loan.hpp>
#include <holoscan/sensor_io/image_descriptor_scratch.hpp>
#include <holoscan/sensor_io/provenance.hpp>

#include "compositor_op/composite_kernel.hpp"

namespace holoscan::visualization {
namespace {

using compositor::detail::CompositeArgs;
using compositor::detail::kMaxCompositeLayers;

static_assert(CompositorOp::kMaxInputs == kMaxCompositeLayers);

constexpr DLDataType kRgba8Dtype{kDLUInt, 8U, 1U};
constexpr std::int64_t kRgba8Channels = 4;
constexpr std::uint32_t kImageRank = 3U;

[[nodiscard]] holoscan::Error invalid_input(std::size_t index, std::string_view reason) {
  return holoscan::Error{holoscan::ErrorCode::kInvalidArgument,
                         fmt::format("CompositorOp input_{}: {}", index, reason)};
}

/// Geometry of one admitted layer.
struct Layer {
  const std::uint8_t* data{};
  std::int64_t pitch{};
  std::int32_t device_id{};
};

/// Check one input image against the operator's contract and return its device address and pitch.
[[nodiscard]] holoscan::expected<Layer, holoscan::Error> admit(std::size_t index,
                                                               const schema::ImageT& image,
                                                               std::int32_t width,
                                                               std::int32_t height) {
  if (image.encoding != schema::ImageEncoding_RGBA8) {
    return holoscan::make_unexpected(invalid_input(
        index,
        fmt::format("encoding {} is not RGBA8", schema::EnumNameImageEncoding(image.encoding))));
  }
  if (image.width != width || image.height != height) {
    return holoscan::make_unexpected(invalid_input(
        index,
        fmt::format("image is {}x{}, input_0 is {}x{}", image.width, image.height, width, height)));
  }
  if (!image.data) {
    return holoscan::make_unexpected(invalid_input(index, "the image carries no data Tensor"));
  }
  const holoscan::Tensor& tensor = *image.data;
  const DLDevice device = tensor.device();
  if (device.device_type != kDLCUDA && device.device_type != kDLCUDAManaged) {
    return holoscan::make_unexpected(invalid_input(index, "the Tensor is not in CUDA memory"));
  }
  const DLDataType dtype = tensor.dtype();
  if (dtype.code != kRgba8Dtype.code || dtype.bits != kRgba8Dtype.bits ||
      dtype.lanes != kRgba8Dtype.lanes) {
    return holoscan::make_unexpected(invalid_input(index, "the Tensor dtype is not uint8"));
  }
  const std::span<const std::int64_t> shape = tensor.shape_span();
  if (shape.size() != kImageRank || shape[0] != height || shape[1] != width ||
      shape[2] != kRgba8Channels) {
    return holoscan::make_unexpected(
        invalid_input(index, fmt::format("the Tensor shape is not {{{}, {}, 4}}", height, width)));
  }
  // uint8 elements make DLPack element strides byte strides; an empty span means contiguous.
  const std::int64_t row_bytes = static_cast<std::int64_t>(width) * kRgba8Channels;
  std::int64_t pitch = row_bytes;
  if (const std::span<const std::int64_t> strides = tensor.dlpack_strides_span();
      !strides.empty()) {
    if (strides[2] != 1 || strides[1] != kRgba8Channels || strides[0] < row_bytes) {
      return holoscan::make_unexpected(
          invalid_input(index,
                        fmt::format("strides ({}, {}, {}) are not row-padded contiguous pixels",
                                    strides[0],
                                    strides[1],
                                    strides[2])));
    }
    pitch = strides[0];
  }
  const auto* data = static_cast<const std::uint8_t*>(tensor.data());
  if (data == nullptr && width > 0 && height > 0) {
    return holoscan::make_unexpected(invalid_input(index, "the Tensor has a null data pointer"));
  }
  return Layer{.data = data, .pitch = pitch, .device_id = device.device_id};
}

[[nodiscard]] holoscan::expected<Layer, holoscan::Error> admit_selected(
    const holoscan::Input<schema::ImageT>& port, std::size_t index, std::int32_t width,
    std::int32_t height) {
  auto sample = port.selected_sample();
  if (!sample) {
    return holoscan::make_unexpected(std::move(sample).error());
  }
  return admit(index, sample->data(), width, height);
}

}  // namespace

struct CompositorOp::Impl {
  std::optional<sensor_io::ImageDescriptorScratch> output_image;
};

CompositorOp::CompositorOp(std::size_t input_count, std::chrono::nanoseconds max_input_age)
    : max_input_age_(max_input_age), impl_(std::make_unique<Impl>()) {
  if (input_count == 0U || input_count > kMaxInputs) {
    throw RuntimeError{Error{
        ErrorCode::kInvalidArgument,
        fmt::format("CompositorOp: input_count {} is outside [1, {}]", input_count, kMaxInputs)}};
  }
  if (max_input_age <= std::chrono::nanoseconds::zero()) {
    throw RuntimeError{Error{
        ErrorCode::kInvalidArgument,
        fmt::format("CompositorOp: max_input_age {} ns is not positive", max_input_age.count())}};
  }
  for (std::size_t index = 0; index < input_count; ++index) {
    inputs_.emplace_back(fmt::format("input_{}", index));
  }
}

CompositorOp::~CompositorOp() = default;

const holoscan::Input<holoscan::schema::ImageT>& CompositorOp::input(std::size_t index) const {
  if (index >= inputs_.size()) {
    throw RuntimeError{Error{
        ErrorCode::kInvalidArgument,
        fmt::format("CompositorOp: input index {} is outside [0, {})", index, inputs_.size())}};
  }
  return inputs_[index];
}

holoscan::Input<holoscan::schema::ImageT>& CompositorOp::input(std::size_t index) {
  return const_cast<holoscan::Input<holoscan::schema::ImageT>&>(std::as_const(*this).input(index));
}

void CompositorOp::setup(holoscan::OperatorSpec& spec) {
  for (auto& port : inputs_) {
    spec.input(port)
        .queue_depth(1U)
        .tensor_field(schema::ImageTensorFields::data)
        .expects_tensor(TensorInputSpec{
            .representation = {.memory_kind = MemoryKind::kCudaDevice},
            .bounds = TensorBounds{.max_rank = kImageRank},
        });
  }
  // The output is never larger than input_0: same geometry, contiguous rows. Every admitted input
  // is RGBA8, and the output takes input_0's metadata, so it is RGBA8 too.
  spec.output(output, "output")
      .produces_field(schema::ImageFields::encoding, {schema::ImageEncoding_RGBA8})
      .tensor_field(schema::ImageTensorFields::data)
      .produces_tensor(
          TensorOutputSpec{
              .representation = {.memory_kind = MemoryKind::kCudaDevice,
                                 .dtype = kRgba8Dtype,
                                 .rank = kImageRank,
                                 .strides = TensorStridePolicy::kContiguousOnly},
              .bounds = TensorBounds{.max_rank = kImageRank},
              .storage = TensorOutputStorage::kRuntimePool,
          },
          input_max_byte_span(inputs_.front()));
}

holoscan::Contract CompositorOp::contract() const {
  holoscan::Contract result;
  // input_0 drives: OnEach pins its sample by readiness, and the contract normalizer rejects a
  // selector or an on_missing policy on the driver. Every other layer composites its freshest
  // sample and, when a slower producer has nothing new, holds its last one -- bounded, so a stopped
  // producer is not drawn as if live. An exhausted hold leaves the layer absent, and with no
  // SafeDefault sibling the runtime skips compute() for that input_0 sample.
  result.trigger(OnEach{inputs_.front()});
  for (std::size_t index = 1; index < inputs_.size(); ++index) {
    result.input(inputs_[index], LatestWithin{.max_age = max_input_age_})
        .on_missing(inputs_[index], ReuseLast{.max_age = max_input_age_});
  }
  return result;
}

void CompositorOp::start() {
  if (impl_->output_image) {
    return;
  }
  auto created = sensor_io::ImageDescriptorScratch::create();
  if (!created) {
    throw RuntimeError(created.error());
  }
  impl_->output_image.emplace(std::move(*created));
}

holoscan::expected<void, holoscan::Error> CompositorOp::compute(
    holoscan::ExecutionContext& context) {
  if (!impl_->output_image) {
    return make_unexpected(Error{ErrorCode::kNotReady, "CompositorOp: start() has not run"});
  }
  const cudaStream_t stream = context.cuda_stream().get();
  if (stream == nullptr) {
    return make_unexpected(
        Error{ErrorCode::kNotSupported, "CompositorOp requires a runtime CUDA stream"});
  }

  auto base = inputs_.front().selected_sample();
  if (!base) {
    return make_unexpected(std::move(base).error());
  }
  const schema::ImageT& base_image = base->data();
  const std::int32_t width = base_image.width;
  const std::int32_t height = base_image.height;
  if (width < 0 || height < 0) {
    return make_unexpected(invalid_input(0U, "negative image size"));
  }

  CompositeArgs args{};
  args.width = width;
  args.height = height;
  args.layer_count = static_cast<std::int32_t>(inputs_.size());
  std::int32_t device_id = 0;
  for (std::size_t index = 0; index < inputs_.size(); ++index) {
    auto layer = index == 0U ? admit(0U, base_image, width, height)
                             : admit_selected(inputs_[index], index, width, height);
    if (!layer) {
      return make_unexpected(std::move(layer).error());
    }
    if (index == 0U) {
      device_id = layer->device_id;
    } else if (layer->device_id != device_id) {
      return make_unexpected(invalid_input(
          index,
          fmt::format(
              "the Tensor is on CUDA device {}, input_0 is on {}", layer->device_id, device_id)));
    }
    args.layers[index] = layer->data;
    args.layer_pitches[index] = layer->pitch;
  }

  const std::array<std::int64_t, kImageRank> shape{height, width, kRgba8Channels};
  auto loan = output.allocate_tensor(TensorLoanRequest{.shape = shape, .dtype = kRgba8Dtype});
  if (!loan) {
    return make_unexpected(std::move(loan).error());
  }
  if (loan->device_id().value != device_id) {
    return make_unexpected(
        Error{ErrorCode::kIncompatible, "CompositorOp: the output pool is on another CUDA device"});
  }
  auto writer = loan->write(context.cuda_stream());
  if (!writer) {
    return make_unexpected(std::move(writer).error());
  }
  args.output = static_cast<std::uint8_t*>(writer->data());
  args.output_pitch = static_cast<std::int64_t>(width) * kRgba8Channels;
  if (const cudaError_t launched = compositor::detail::launch_composite(args, stream);
      launched != cudaSuccess) {
    return make_unexpected(Error{
        ErrorCode::kFailure,
        fmt::format("CompositorOp: composite launch failed: {}", cudaGetErrorString(launched))});
  }
  if (auto committed = std::move(*writer).commit(); !committed) {
    return make_unexpected(std::move(committed).error());
  }

  // input_0's metadata describes the output, except for its plane layout: the output is packed.
  auto copied = impl_->output_image->copy_metadata_from(base_image);
  if (!copied) {
    return make_unexpected(std::move(copied).error());
  }
  schema::ImageT& image = impl_->output_image->image();
  image.plane_layouts.clear();
  return output.emit_tensor(std::move(*loan), image, sensor_io::derive_from(base->metadata()));
}

}  // namespace holoscan::visualization
