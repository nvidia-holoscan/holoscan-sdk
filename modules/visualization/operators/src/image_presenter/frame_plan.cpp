// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "image_presenter/frame_plan.hpp"

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>

#include <fmt/format.h>

#include "holoviz_op/backends/image_layout.hpp"
#include "holoviz_op/image_input.hpp"

namespace holoscan::visualization::image_presenter {

namespace {

namespace shader = detail::shader;

/// The source ImageFormat (tensor layout vocabulary shared with HolovizOp) of an encoding this
/// operator renders, or nullopt.
std::optional<ImageFormat> source_format(schema::ImageEncoding encoding) noexcept {
  switch (encoding) {
    case schema::ImageEncoding_MONO8:
      return ImageFormat::kR8Unorm;
    case schema::ImageEncoding_MONO16:
      return ImageFormat::kR16Unorm;
    case schema::ImageEncoding_RGB8:
      return ImageFormat::kR8G8B8Unorm;
    case schema::ImageEncoding_RGBA8:
      return ImageFormat::kR8G8B8A8Unorm;
    case schema::ImageEncoding_BGRA8:
      return ImageFormat::kB8G8R8A8Unorm;
    case schema::ImageEncoding_RGBA16:
      return ImageFormat::kR16G16B16A16Unorm;
    case schema::ImageEncoding_NV12:
      return ImageFormat::kNV12;
    case schema::ImageEncoding_YUYV:
      return ImageFormat::kYUYV422;
    default:
      return std::nullopt;
  }
}

/// Texture format for plane 0, and the shader flags that decode it.
struct TextureChoice {
  holoviz::Format format;
  std::uint32_t flags;
};

TextureChoice texture_choice(ImageFormat format) noexcept {
  switch (format) {
    case ImageFormat::kR8Unorm:
      return {holoviz::Format::kR8Unorm, shader::kFlagGrayscaleReplicate};
    case ImageFormat::kR16Unorm:
      return {holoviz::Format::kR16Unorm, shader::kFlagGrayscaleReplicate};
    case ImageFormat::kB8G8R8A8Unorm:
      // Exported images need a CUDA array format and BGRA has none: store the bytes as RGBA8
      // and swap R and B in the shader.
      return {holoviz::Format::kR8G8B8A8Unorm, shader::kFlagSwizzleBGRA};
    case ImageFormat::kR16G16B16A16Unorm:
      return {holoviz::Format::kR16G16B16A16Unorm, 0U};
    case ImageFormat::kNV12:
      return {holoviz::Format::kR8Unorm, shader::kFlagNV12};
    case ImageFormat::kYUYV422:
      // One RGBA8 texel per Y0 Cb Y1 Cr pair; the shader unpacks luma by column parity.
      return {holoviz::Format::kR8G8B8A8Unorm, shader::kFlagYUYV422};
    default:  // kR8G8B8Unorm (expanded) and kR8G8B8A8Unorm
      return {holoviz::Format::kR8G8B8A8Unorm, 0U};
  }
}

/// Limited-range YUV -> RGB constants for the matrix named by \p color_space.
void set_yuv_constants(schema::ColorSpace color_space, shader::PushConstants& push) noexcept {
  float kr = 0.2126F;  // BT.709, also the fallback for unlabelled frames
  float kb = 0.0722F;
  if (color_space == schema::ColorSpace_REC601) {
    kr = 0.299F;
    kb = 0.114F;
  } else if (color_space == schema::ColorSpace_REC2020) {
    kr = 0.2627F;
    kb = 0.0593F;
  }
  const float kg = 1.0F - kr - kb;
  push.yuv_coefficients[0] = 2.0F * (1.0F - kr);
  push.yuv_coefficients[1] = 2.0F * (1.0F - kb);
  push.yuv_coefficients[2] = -2.0F * kb * (1.0F - kb) / kg;
  push.yuv_coefficients[3] = -2.0F * kr * (1.0F - kr) / kg;
  push.yuv_range[0] = 16.0F / 255.0F;
  push.yuv_range[1] = 255.0F / 219.0F;
  push.yuv_range[2] = 128.0F / 255.0F;
  push.yuv_range[3] = 255.0F / 224.0F;
}

FrameRejection reject(FrameRejectReason reason, std::string detail) {
  return FrameRejection{reason, std::move(detail)};
}

}  // namespace

const char* reject_reason_name(FrameRejectReason reason) noexcept {
  switch (reason) {
    case FrameRejectReason::kAccepted:
      return "accepted";
    case FrameRejectReason::kNoData:
      return "no data Tensor";
    case FrameRejectReason::kUnsupportedEncoding:
      return "unsupported encoding";
    case FrameRejectReason::kColorSpaceIncompatible:
      return "color space incompatible";
    case FrameRejectReason::kUnsupportedMemory:
      return "unsupported memory";
    case FrameRejectReason::kGeometryMismatch:
      return "geometry mismatch";
    case FrameRejectReason::kPlaneLayoutsInvalid:
      return "invalid plane layouts";
  }
  return "unknown";
}

std::optional<FrameRejection> plan_frame(const schema::ImageT& image, int cuda_device,
                                         std::uint32_t max_extent, FramePlan& out) {
  if (!image.data) {
    return reject(FrameRejectReason::kNoData, "the ImageT carries no data Tensor");
  }
  const auto format = source_format(image.encoding);
  if (!format) {
    return reject(FrameRejectReason::kUnsupportedEncoding,
                  fmt::format("encoding {} is not one of MONO8, MONO16, RGB8, RGBA8, BGRA8, "
                              "RGBA16, NV12, YUYV",
                              schema::EnumNameImageEncoding(image.encoding)));
  }
  if (image.color_space == schema::ColorSpace_REC2020_PQ ||
      image.color_space == schema::ColorSpace_REC2020_HLG) {
    return reject(FrameRejectReason::kColorSpaceIncompatible,
                  fmt::format("color_space {} is HDR; the display is driven as SDR",
                              schema::EnumNameColorSpace(image.color_space)));
  }

  const holoscan::Tensor& tensor = *image.data;
  const DLDevice device = tensor.device();
  if (device.device_type != kDLCUDA && device.device_type != kDLCUDAManaged) {
    return reject(FrameRejectReason::kUnsupportedMemory,
                  fmt::format("the Tensor lives on DLPack device type {}; only CUDA device "
                              "memory is displayed",
                              static_cast<int>(device.device_type)));
  }
  if (device.device_id != cuda_device) {
    return reject(FrameRejectReason::kUnsupportedMemory,
                  fmt::format("the Tensor lives on CUDA device {}; the display is driven by CUDA "
                              "device {}",
                              device.device_id,
                              cuda_device));
  }
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
  const auto base = static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(tensor.data()));
  if (base == 0U) {
    return reject(FrameRejectReason::kUnsupportedMemory, "the Tensor has a null data pointer");
  }

  FramePlan plan;
  std::optional<backends::ImageLayout> layout;
  std::array<std::size_t, 2> offsets{};
  std::array<std::size_t, 2> pitches{};

  if (*format != ImageFormat::kNV12) {
    // The Tensor is the layout authority; ImageT's declared geometry must agree with it.
    ImageLayerDesc desc;
    desc.format = *format;
    desc.max_width = std::numeric_limits<std::uint32_t>::max();
    desc.max_height = std::numeric_limits<std::uint32_t>::max();
    const auto input = image_input_layout(tensor, desc);
    if (!input) {
      return reject(FrameRejectReason::kGeometryMismatch,
                    fmt::format("invalid {} Tensor layout: {}",
                                schema::EnumNameImageEncoding(image.encoding),
                                input.error().message));
    }
    if (image.width != static_cast<std::int32_t>(input->width) ||
        image.height != static_cast<std::int32_t>(input->height)) {
      return reject(FrameRejectReason::kGeometryMismatch,
                    fmt::format("ImageT declares {}x{} but the backing Tensor is {}x{}",
                                image.width,
                                image.height,
                                input->width,
                                input->height));
    }
    layout = input->layout;
    pitches[0] = input->pitch;
  } else {
    // NV12: ImageT::width/height give the geometry and plane_layouts place each plane inside the
    // Tensor, which is only the byte store the offsets index into.
    if (image.width <= 0 || image.height <= 0) {
      return reject(FrameRejectReason::kGeometryMismatch,
                    fmt::format("ImageT declares {}x{}", image.width, image.height));
    }
    layout = backends::image_layout(
        *format, static_cast<std::uint32_t>(image.width), static_cast<std::uint32_t>(image.height));
    if (!layout) {
      return reject(
          FrameRejectReason::kGeometryMismatch,
          fmt::format(
              "NV12 requires even dimensions; ImageT declares {}x{}", image.width, image.height));
    }
    if (image.plane_layouts.size() != layout->plane_count) {
      return reject(FrameRejectReason::kPlaneLayoutsInvalid,
                    fmt::format("NV12 requires {} plane_layouts entries (Y, UV); the frame "
                                "carries {}",
                                layout->plane_count,
                                image.plane_layouts.size()));
    }
    const DLDataType dtype = tensor.dtype();
    if (dtype.code != kDLUInt || dtype.bits != 8U || dtype.lanes != 1U) {
      return reject(FrameRejectReason::kGeometryMismatch, "NV12 requires a uint8 backing Tensor");
    }
    const std::size_t extent = tensor_byte_span(tensor);
    for (std::uint32_t plane = 0; plane < layout->plane_count; ++plane) {
      const schema::ImagePlaneLayout& record = image.plane_layouts[plane];
      const std::size_t stride = record.row_stride_bytes();
      const auto span =
          backends::image_plane_span(layout->row_bytes[plane], layout->rows[plane], stride);
      const bool contained = span && *span <= extent && record.offset_bytes() <= extent - *span &&
                             record.size_bytes() >= *span;
      if (!contained) {
        return reject(FrameRejectReason::kPlaneLayoutsInvalid,
                      fmt::format("plane {} (offset {}, row stride {}, size {}) does not cover {} "
                                  "rows of {} bytes inside the {}-byte Tensor",
                                  plane,
                                  record.offset_bytes(),
                                  stride,
                                  record.size_bytes(),
                                  layout->rows[plane],
                                  layout->row_bytes[plane],
                                  extent));
      }
      offsets[plane] = static_cast<std::size_t>(record.offset_bytes());
      pitches[plane] = stride;
    }
  }

  const auto width = static_cast<std::uint32_t>(image.width);
  const auto height = static_cast<std::uint32_t>(image.height);
  if (width > max_extent || height > max_extent) {
    return reject(
        FrameRejectReason::kGeometryMismatch,
        fmt::format(
            "{}x{} exceeds the device's maximum image extent {}", width, height, max_extent));
  }

  const TextureChoice choice = texture_choice(*format);
  plan.key = CacheKey{image.encoding, width, height};
  plan.plane_count = layout->plane_count;
  plan.expand_rgb = *format == ImageFormat::kR8G8B8Unorm;
  plan.push.flags = choice.flags;
  plan.push.frame_size[0] = static_cast<float>(width);
  plan.push.frame_size[1] = static_cast<float>(height);
  if (backends::is_yuv(*format)) {
    set_yuv_constants(image.color_space, plan.push);
  }
  for (std::uint32_t plane = 0; plane < plan.plane_count; ++plane) {
    PlanePlan& p = plan.planes[plane];
    p.source = base + offsets[plane];
    p.source_pitch = pitches[plane];
    p.row_bytes = layout->row_bytes[plane];
    p.rows = layout->rows[plane];
  }
  plan.planes[0].format = choice.format;
  plan.planes[0].extent = {*format == ImageFormat::kYUYV422 ? width / 2 : width, height};
  if (*format == ImageFormat::kNV12) {
    plan.planes[1].format = holoviz::Format::kR8G8Unorm;
    plan.planes[1].extent = {width / 2, height / 2};
  }
  out = plan;
  return std::nullopt;
}

}  // namespace holoscan::visualization::image_presenter
