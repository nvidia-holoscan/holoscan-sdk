// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// ImagePresenter: per frame, upload the CUDA image into a cached exported texture and draw it
// stretched over the swapchain image.
//
// Synchronization, per frame:
//   activation stream --event--> upload stream --semaphore.wait(entry.last_use)--> CUDA copy
//   --semaphore.signal()--> render submit (waits the signal, consumes the acquire/present gates)
//   --> present. The submit's token becomes entry.last_use, so the next upload into the same
//   textures cannot overwrite them while an earlier frame still samples them.
//   upload stream --event--> activation stream: the input's deallocation is ordered on the
//   Runtime-owned activation stream, which outlives this presenter's own upload stream.

#include "image_presenter/image_presenter.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <cuda_runtime_api.h>
#include <fmt/format.h>
#include <magic_enum/magic_enum.hpp>

#include <holoscan/logger/logger.hpp>

#include "common/holoviz_conversions.hpp"
#include "holoviz_op/backends/rgb_to_rgba.hpp"
#include "holoviz_op/backends/srgb_surface_format.hpp"
#include "holoviz_op/backends/swapchain_present_backend.hpp"
#include "holoviz_op/error_translation.hpp"

#include "image_presenter/image_presenter.slang.hpp"  // generated from image_presenter.slang

namespace holoscan::visualization::image_presenter {

namespace {

namespace shader = detail::shader;

constexpr std::chrono::milliseconds kAcquireTimeout{100};
constexpr std::chrono::milliseconds kCommandListResetTimeout{500};
constexpr std::chrono::milliseconds kResizeTimeout{500};
constexpr std::chrono::seconds kTeardownTimeout{5};
constexpr holoviz::Color kClearColor{0.0F, 0.0F, 0.0F, 1.0F};

template <typename T>
T value_or_throw(holoviz::expected<T> result, const char* what) {
  if (!result) {
    throw_holoviz_error(result.error(), what);
  }
  return std::move(*result);
}

void check_or_throw(const holoviz::expected<void>& result, const char* what) {
  if (!result) {
    throw_holoviz_error(result.error(), what);
  }
}

/// Make \p context current for the enclosing scope unless it already is. CUDA-touching HoloViz
/// calls (exported images, the external semaphore) and the upload itself must run in the
/// device's context, and scheduler threads need not have it current.
class ScopedCudaContext {
 public:
  explicit ScopedCudaContext(CUcontext context) {
    CUcontext current = nullptr;
    result_ = cuCtxGetCurrent(&current);
    if (result_ == CUDA_SUCCESS && current != context) {
      result_ = cuCtxPushCurrent(context);
      pushed_ = result_ == CUDA_SUCCESS;
    }
  }
  ScopedCudaContext(const ScopedCudaContext&) = delete;
  ScopedCudaContext& operator=(const ScopedCudaContext&) = delete;
  ~ScopedCudaContext() {
    if (pushed_) {
      CUcontext popped = nullptr;
      (void)cuCtxPopCurrent(&popped);
    }
  }

  [[nodiscard]] CUresult result() const noexcept { return result_; }

 private:
  CUresult result_ = CUDA_SUCCESS;
  bool pushed_ = false;
};

void log_teardown_error(const char* who, const holoviz::expected<void>& result,
                        const char* what) noexcept {
  if (result) {
    return;
  }
  try {
    HOLOSCAN_LOG_ERROR("{}: {}", who, translate_error(result.error(), what).message);
  } catch (...) {
  }
}

holoscan::Error holoviz_failure(const char* who, const holoviz::Error& error, const char* what) {
  holoscan::Error translated = translate_error(error, what);
  HOLOSCAN_LOG_ERROR("{}: {}", who, translated.message);
  return translated;
}

holoscan::Error cuda_failure(const char* who, CUresult result, const char* what) {
  holoscan::Error translated = translate_cuda_error(result, what);
  HOLOSCAN_LOG_ERROR("{}: {}", who, translated.message);
  return translated;
}

/// Owners retain_for_process_lifetime() keeps. Allocated once and never destroyed: a static
/// destructor at exit would free what it retains.
struct ProcessLifetimeRegistry {
  std::mutex mutex;
  std::vector<std::shared_ptr<void>> owners;
};

ProcessLifetimeRegistry& process_lifetime_registry() {
  // NOLINTNEXTLINE(cppcoreguidelines-owning-memory)
  static auto* const registry = new ProcessLifetimeRegistry();
  return *registry;
}

/// A swapchain whose queued presents never retired, with the parents it still uses.
struct RetainedPresentation {
  holoviz::Device device;
  holoviz::Surface surface;
  holoviz::Swapchain swapchain;
};

}  // namespace

void retain_for_process_lifetime(std::shared_ptr<void> owner) noexcept {
  ProcessLifetimeRegistry& registry = process_lifetime_registry();
  const std::scoped_lock lock(registry.mutex);
  registry.owners.push_back(std::move(owner));
}

std::size_t retained_for_process_lifetime_count() noexcept {
  ProcessLifetimeRegistry& registry = process_lifetime_registry();
  const std::scoped_lock lock(registry.mutex);
  return registry.owners.size();
}

ImagePresenter::~ImagePresenter() {
  stop();
}

// ---- start() ------------------------------------------------------------------

void ImagePresenter::start(holoviz::Surface surface, PresentMode present_mode,
                           const PresenterOptions& options) {
  stop();  // a restart after stop() begins from a clean slate
  options_ = options;
  surface_ = std::move(surface);
  const char* who = options_.who;

  try {
    device_ = value_or_throw(holoviz::create_device_for_surface({}, surface_),
                             "create_device_for_surface");
    cuda_device_ = static_cast<int>(value_or_throw(device_.cuda_device(), "Device::cuda_device"));
    cuda_context_ = value_or_throw(device_.cuda_context(), "Device::cuda_context");
    const holoviz::CapabilityReport caps =
        value_or_throw(device_.capabilities(), "Device::capabilities");
    max_image_extent_ = caps.max_image_extent != 0U ? caps.max_image_extent
                                                    : std::numeric_limits<std::uint32_t>::max();

    // CU_STREAM_DEFAULT, not NON_BLOCKING: some drivers land copies into Vulkan-imported arrays
    // only partially on a non-blocking stream (see HolovizRenderBackendDesc::stream).
    auto stream = create_cuda_stream(cuda_context_);
    if (!stream) {
      throw holoscan::RuntimeError{stream.error()};
    }
    upload_stream_ = *stream;
    {
      const ScopedCudaContext scope(cuda_context_);
      if (scope.result() != CUDA_SUCCESS) {
        throw holoscan::RuntimeError{translate_cuda_error(scope.result(), "cuCtxPushCurrent")};
      }
      if (const CUresult r = cuEventCreate(&producer_ready_, CU_EVENT_DISABLE_TIMING);
          r != CUDA_SUCCESS) {
        throw holoscan::RuntimeError{translate_cuda_error(r, "cuEventCreate")};
      }
      if (const CUresult r = cuEventCreate(&upload_complete_, CU_EVENT_DISABLE_TIMING);
          r != CUDA_SUCCESS) {
        throw holoscan::RuntimeError{translate_cuda_error(r, "cuEventCreate")};
      }
      semaphore_ = value_or_throw(device_.create_external_semaphore(upload_stream_),
                                  "Device::create_external_semaphore");
    }

    // Swapchain: UNORM scanout with sRGB presentation, the requested present mode resolved
    // against what the surface offers, and the image count clamped to that mode's bounds.
    const holoviz::SurfaceCapabilities surface_caps =
        value_or_throw(device_.surface_capabilities(surface_), "Device::surface_capabilities");
    const holoviz::Format format = value_or_throw(
        backends::resolve_unorm_surface_format(surface_caps.formats), "resolve surface format");
    const holoviz::PresentMode requested_mode = common::to_holoviz_present_mode(present_mode);
    const holoviz::PresentMode mode =
        value_or_throw(backends::resolve_present_mode(requested_mode, surface_caps.present_modes),
                       "resolve present mode");
    const holoviz::SurfaceCapabilities mode_caps = value_or_throw(
        device_.surface_capabilities(surface_, mode), "Device::surface_capabilities");
    std::uint32_t image_count = std::max(options_.image_count, mode_caps.min_image_count);
    if (mode_caps.max_image_count != 0U) {
      image_count = std::min(image_count, mode_caps.max_image_count);
    }
    const std::string swapchain_name = fmt::format("{} swapchain", who);
    swapchain_ = value_or_throw(device_.create_swapchain(holoviz::SwapchainDesc{
                                    .surface = std::cref(surface_),
                                    .format = format,
                                    .present_mode = mode,
                                    .image_count = image_count,
                                    .debug_name = swapchain_name.c_str(),
                                }),
                                "Device::create_swapchain");
    extent_ = value_or_throw(swapchain_.extent(), "Swapchain::extent");
    generation_ = value_or_throw(swapchain_.generation(), "Swapchain::generation");
    const holoviz::Format target_format = value_or_throw(swapchain_.format(), "Swapchain::format");

    render_pass_ =
        value_or_throw(device_.create_render_pass({.render_targets = {{.format = target_format}}}),
                       "Device::create_render_pass");
    const std::string pipeline_name = fmt::format("{} fullscreen", who);
    pipeline_ = value_or_throw(device_.create_pipeline(holoviz::PipelineDesc{
                                   .shader_blob = shader::make_shader_blob(),
                                   .topology = holoviz::PrimitiveTopology::kTriangleList,
                                   .debug_name = pipeline_name.c_str(),
                               }),
                               "Device::create_pipeline");

    // HoloViz compiles the pass-specific pipeline on its first bind inside a pass. Bind it once in
    // a discarded command list against a scratch target of the swapchain format, so the first
    // frame never compiles.
    {
      holoviz::Image warm_target =
          value_or_throw(device_.create_image(holoviz::ImageDesc{
                             .extent = {64U, 64U},
                             .format = target_format,
                             .usage = holoviz::ImageUsage::kRenderTarget,
                             .debug_name = "image presenter pipeline warm target",
                         }),
                         "Device::create_image (warm target)");
      holoviz::CommandList warm = value_or_throw(
          device_.create_command_list({.type = holoviz::CommandListType::kTransient}),
          "Device::create_command_list (warm)");
      check_or_throw(warm.begin(), "CommandList::begin (warm)");
      check_or_throw(render_pass_.set_render_image(warm_target, 0, kClearColor),
                     "RenderPass::set_render_image (warm)");
      check_or_throw(warm.begin_render(render_pass_, holoviz::Rect2D{0, 0, 64U, 64U}),
                     "CommandList::begin_render (warm)");
      check_or_throw(warm.bind_pipeline(pipeline_), "CommandList::bind_pipeline (warm)");
      check_or_throw(warm.end_render(), "CommandList::end_render (warm)");
      check_or_throw(warm.end(), "CommandList::end (warm)");
      check_or_throw(warm.destroy(), "CommandList::destroy (warm)");
      check_or_throw(warm_target.destroy(), "Image::destroy (warm target)");
    }

    if (auto created = create_per_image_resources(); !created) {
      throw holoscan::RuntimeError{created.error()};
    }

    HOLOSCAN_LOG_INFO("{}: presenting at {}x{} with {} images, present mode {}.",
                      who,
                      extent_.width,
                      extent_.height,
                      command_lists_.size(),
                      magic_enum::enum_name(mode));
  } catch (...) {
    stop();
    throw;
  }
}

holoscan::expected<void, holoscan::Error> ImagePresenter::create_per_image_resources() {
  const char* who = options_.who;
  auto image_count = swapchain_.image_count();
  if (!image_count) {
    return holoscan::make_unexpected(
        holoviz_failure(who, image_count.error(), "Swapchain::image_count"));
  }
  command_lists_.reserve(*image_count);
  for (std::uint32_t i = 0; i < *image_count; ++i) {
    auto image = swapchain_.image(i);
    if (!image) {
      return holoscan::make_unexpected(holoviz_failure(who, image.error(), "Swapchain::image"));
    }
    if (auto prepared = render_pass_.prepare_render_target(image->get()); !prepared) {
      return holoscan::make_unexpected(
          holoviz_failure(who, prepared.error(), "RenderPass::prepare_render_target"));
    }
    auto commands = device_.create_command_list({.type = holoviz::CommandListType::kTransient});
    if (!commands) {
      return holoscan::make_unexpected(
          holoviz_failure(who, commands.error(), "Device::create_command_list"));
    }
    command_lists_.push_back(std::move(*commands));
  }
  retained_inputs_.resize(*image_count);
  return {};
}

void ImagePresenter::destroy_per_image_resources() noexcept {
  retained_inputs_.clear();
  for (holoviz::CommandList& commands : command_lists_) {
    log_teardown_error(options_.who, commands.destroy(kTeardownTimeout), "CommandList::destroy");
  }
  command_lists_.clear();
}

holoscan::expected<void, holoscan::Error> ImagePresenter::adopt_image_count_change() {
  const char* who = options_.who;
  // Every per-image command list and retained input belongs to work that must retire first.
  if (auto idle = device_.wait_idle(); !idle) {
    return holoscan::make_unexpected(holoviz_failure(who, idle.error(), "Device::wait_idle"));
  }
  destroy_per_image_resources();
  if (auto created = create_per_image_resources(); !created) {
    return created;
  }
  return adopt_recreation();
}

holoscan::expected<void, holoscan::Error> ImagePresenter::adopt_recreation() {
  const char* who = options_.who;
  auto generation = swapchain_.generation();
  if (!generation) {
    return holoscan::make_unexpected(
        holoviz_failure(who, generation.error(), "Swapchain::generation"));
  }
  if (*generation == generation_) {
    return {};
  }
  auto extent = swapchain_.extent();
  if (!extent) {
    return holoscan::make_unexpected(holoviz_failure(who, extent.error(), "Swapchain::extent"));
  }
  // The recreated images are new render targets; prepare them off the record path.
  for (std::uint32_t i = 0; i < command_lists_.size(); ++i) {
    auto image = swapchain_.image(i);
    if (!image) {
      return holoscan::make_unexpected(holoviz_failure(who, image.error(), "Swapchain::image"));
    }
    if (auto prepared = render_pass_.prepare_render_target(image->get()); !prepared) {
      return holoscan::make_unexpected(
          holoviz_failure(who, prepared.error(), "RenderPass::prepare_render_target"));
    }
  }
  HOLOSCAN_LOG_DEBUG("{}: swapchain recreated at {}x{}.", who, extent->width, extent->height);
  extent_ = *extent;
  generation_ = *generation;
  return {};
}

holoscan::expected<void, holoscan::Error> ImagePresenter::recover_out_of_date() {
  const char* who = options_.who;
  // HoloViz recreates a swapchain at the surface's own size inside acquire(). A surface that
  // reports no size (Wayland) leaves it out of date until it is resized to an explicit extent:
  // the window's framebuffer size. Without one (not yet reported, or minimized), wait.
  if (!framebuffer_extent_ || framebuffer_extent_->width == 0U ||
      framebuffer_extent_->height == 0U) {
    HOLOSCAN_LOG_DEBUG("{}: swapchain out of date with no framebuffer extent; frame dropped.", who);
    return {};
  }
  if (auto resized = swapchain_.resize(*framebuffer_extent_, kResizeTimeout); !resized) {
    if (resized.error().code == holoviz::ErrorCode::kBackpressured) {
      HOLOSCAN_LOG_DEBUG("{}: swapchain resize timed out; frame dropped.", who);
      return {};
    }
    return holoscan::make_unexpected(holoviz_failure(who, resized.error(), "Swapchain::resize"));
  }
  auto image_count = swapchain_.image_count();
  if (!image_count) {
    return holoscan::make_unexpected(
        holoviz_failure(who, image_count.error(), "Swapchain::image_count"));
  }
  HOLOSCAN_LOG_DEBUG("{}: swapchain resized to {}x{}; frame dropped.",
                     who,
                     framebuffer_extent_->width,
                     framebuffer_extent_->height);
  if (*image_count != command_lists_.size()) {
    return adopt_image_count_change();
  }
  return adopt_recreation();
}

holoscan::expected<void, holoscan::Error> ImagePresenter::handle_present_failure(
    const holoviz::Error& error, const holoviz::PresentConsumed& consumed) {
  const char* who = options_.who;
  const holoviz::ErrorCode code = error.code;
  if (options_.resizable) {
    // A resizable swapchain heals itself inside present(): the frame was dropped and the
    // swapchain recreated, possibly with another image count. Adopt that before any image index
    // reaches the per-image state.
    if (code == holoviz::ErrorCode::kImageCountChanged) {
      HOLOSCAN_LOG_DEBUG("{}: swapchain image count changed on present; frame dropped.", who);
      return adopt_image_count_change();
    }
    if (code == holoviz::ErrorCode::kOutOfDate) {
      return {};
    }
    // The recovery's drain timed out after the frame was consumed: the swapchain is left as it
    // was and the next acquire() retries the recovery.
    if (code == holoviz::ErrorCode::kBackpressured && consumed.image) {
      HOLOSCAN_LOG_DEBUG("{}: swapchain recovery timed out on present; frame dropped.", who);
      return {};
    }
  }
  if (code == holoviz::ErrorCode::kFrameDropped) {
    return {};
  }
  // The submit consumed the frame's gates, so an image present() did not take cannot be given
  // back with an empty present either: the failure is fatal.
  return holoscan::make_unexpected(holoviz_failure(who, error, "Swapchain::present"));
}

// ---- present() ------------------------------------------------------------------

void ImagePresenter::note_frame_admission(FrameRejectReason reason, const std::string& detail) {
  if (reason == last_reject_) {
    return;
  }
  last_reject_ = reason;
  if (reason == FrameRejectReason::kAccepted) {
    HOLOSCAN_LOG_INFO("{}: frames are admitted again.", options_.who);
  } else {
    HOLOSCAN_LOG_ERROR("{}: dropping frames ({}): {} (logged once per reason).",
                       options_.who,
                       reject_reason_name(reason),
                       detail);
  }
}

holoscan::expected<ImagePresenter::CacheEntry*, holoscan::Error> ImagePresenter::cache_entry(
    const FramePlan& plan) {
  if (auto it = cache_.find(plan.key); it != cache_.end()) {
    return it->second.get();
  }

  const char* who = options_.who;
  const ScopedCudaContext scope(cuda_context_);
  if (scope.result() != CUDA_SUCCESS) {
    return holoscan::make_unexpected(cuda_failure(who, scope.result(), "cuCtxPushCurrent"));
  }
  auto entry = std::make_unique<CacheEntry>();
  for (std::uint32_t plane = 0; plane < plan.plane_count; ++plane) {
    auto texture = device_.create_image(holoviz::ImageDesc{
        .extent = plan.planes[plane].extent,
        .format = plan.planes[plane].format,
        .usage = holoviz::ImageUsage::kSampled,
        .share = holoviz::ShareMode::kExported,
        .debug_name = "image presenter frame texture",
        .cuda_surface_load_store = plan.expand_rgb,
    });
    if (!texture) {
      return holoscan::make_unexpected(
          holoviz_failure(who, texture.error(), "Device::create_image"));
    }
    entry->textures[plane] = std::move(*texture);
    auto array = entry->textures[plane].cuda_mipmapped_array_get_level(0);
    if (!array) {
      return holoscan::make_unexpected(
          holoviz_failure(who, array.error(), "Image::cuda_mipmapped_array_get_level"));
    }
    entry->arrays[plane] = *array;
  }
  if (plan.expand_rgb) {
    CUDA_RESOURCE_DESC resource{};
    resource.resType = CU_RESOURCE_TYPE_ARRAY;
    resource.res.array.hArray = entry->arrays[0];
    if (const CUresult r = cuSurfObjectCreate(&entry->surface, &resource); r != CUDA_SUCCESS) {
      return holoscan::make_unexpected(cuda_failure(who, r, "cuSurfObjectCreate"));
    }
  }

  auto descriptor = pipeline_.create_descriptor();
  if (!descriptor) {
    return holoscan::make_unexpected(
        holoviz_failure(who, descriptor.error(), "Pipeline::create_descriptor"));
  }
  entry->descriptor = std::move(*descriptor);
  // Single-plane frames bind their one texture to both slots; only NV12 samples the chroma slot.
  const holoviz::Image& chroma = plan.plane_count > 1U ? entry->textures[1] : entry->textures[0];
  if (auto bound = entry->descriptor.bind_image(entry->textures[0], "sourceTexture"); !bound) {
    return holoscan::make_unexpected(holoviz_failure(who, bound.error(), "Descriptor::bind_image"));
  }
  if (auto bound = entry->descriptor.bind_image(chroma, "chromaTexture"); !bound) {
    return holoscan::make_unexpected(holoviz_failure(who, bound.error(), "Descriptor::bind_image"));
  }
  if (auto bound = entry->descriptor.bind_sampler(device_, holoviz::SamplerDesc{}, "sourceSampler");
      !bound) {
    return holoscan::make_unexpected(
        holoviz_failure(who, bound.error(), "Descriptor::bind_sampler"));
  }

  HOLOSCAN_LOG_DEBUG("{}: allocated textures for {} {}x{} ({} cached).",
                     who,
                     schema::EnumNameImageEncoding(plan.key.encoding),
                     plan.key.width,
                     plan.key.height,
                     cache_.size() + 1U);
  CacheEntry* raw = entry.get();
  cache_.emplace(plan.key, std::move(entry));
  return raw;
}

holoscan::expected<holoviz::ExternalSyncToken, holoscan::Error> ImagePresenter::upload(
    const FramePlan& plan, CacheEntry& entry, CUstream producer) {
  const char* who = options_.who;
  const ScopedCudaContext scope(cuda_context_);
  if (scope.result() != CUDA_SUCCESS) {
    return holoscan::make_unexpected(cuda_failure(who, scope.result(), "cuCtxPushCurrent"));
  }
  // The Runtime has queued the producer's readiness on the activation stream; carry it over.
  if (producer != nullptr && producer != upload_stream_) {
    if (const CUresult r = cuEventRecord(producer_ready_, producer); r != CUDA_SUCCESS) {
      return holoscan::make_unexpected(cuda_failure(who, r, "cuEventRecord"));
    }
    if (const CUresult r = cuStreamWaitEvent(upload_stream_, producer_ready_, 0);
        r != CUDA_SUCCESS) {
      return holoscan::make_unexpected(cuda_failure(who, r, "cuStreamWaitEvent"));
    }
  }
  if (auto waited = semaphore_.wait(entry.last_use); !waited) {
    return holoscan::make_unexpected(
        holoviz_failure(who, waited.error(), "ExternalSemaphore::wait"));
  }

  if (plan.expand_rgb) {
    const cudaError_t error = backends::launch_rgb_to_rgba(plan.planes[0].source,
                                                           plan.planes[0].source_pitch,
                                                           plan.key.width,
                                                           plan.key.height,
                                                           entry.surface,
                                                           upload_stream_);
    if (error != cudaSuccess) {
      const holoscan::Error failure{
          holoscan::ErrorCode::kFailure,
          fmt::format("{}: RGB expansion launch failed: {}", who, cudaGetErrorString(error))};
      HOLOSCAN_LOG_ERROR(failure.message);
      return holoscan::make_unexpected(failure);
    }
  } else {
    for (std::uint32_t plane = 0; plane < plan.plane_count; ++plane) {
      const PlanePlan& p = plan.planes[plane];
      const CUDA_MEMCPY2D copy{
          .srcMemoryType = CU_MEMORYTYPE_DEVICE,
          .srcDevice = p.source,
          .srcPitch = p.source_pitch,
          .dstMemoryType = CU_MEMORYTYPE_ARRAY,
          .dstArray = entry.arrays[plane],
          .WidthInBytes = p.row_bytes,
          .Height = p.rows,
      };
      if (const CUresult r = cuMemcpy2DAsync(&copy, upload_stream_); r != CUDA_SUCCESS) {
        return holoscan::make_unexpected(cuda_failure(who, r, "cuMemcpy2DAsync"));
      }
    }
  }

  auto signaled = semaphore_.signal();
  if (!signaled) {
    return holoscan::make_unexpected(
        holoviz_failure(who, signaled.error(), "ExternalSemaphore::signal"));
  }
  return *signaled;
}

holoscan::expected<void, holoscan::Error> ImagePresenter::record(const FramePlan& plan,
                                                                 const CacheEntry& entry,
                                                                 std::uint32_t image_index,
                                                                 PresenterOverlay* overlay) {
  const char* who = options_.who;
  holoviz::CommandList& commands = command_lists_[image_index];
  auto target = swapchain_.image(image_index);
  if (!target) {
    return holoscan::make_unexpected(holoviz_failure(who, target.error(), "Swapchain::image"));
  }
  const holoviz::Rect2D area{0, 0, extent_.width, extent_.height};
  const shader::PushConstants push = plan.push;
  const auto push_bytes =
      std::span<const std::byte>(reinterpret_cast<const std::byte*>(&push), sizeof(push));
  std::optional<holoscan::Error> failure;
  const auto ok = [&](const holoviz::expected<void>& result, const char* what) {
    if (!result) {
      failure = holoviz_failure(who, result.error(), what);
    }
    return !failure;
  };
  // Each step runs only while the previous ones succeeded.
  const bool recorded =
      ok(commands.begin(), "CommandList::begin") &&
      ok(render_pass_.set_render_image(target->get(), 0, kClearColor),
         "RenderPass::set_render_image") &&
      ok(commands.begin_render(render_pass_, area), "CommandList::begin_render") &&
      ok(commands.set_viewport(area), "CommandList::set_viewport") &&
      ok(commands.set_scissor(area), "CommandList::set_scissor") &&
      ok(commands.bind_pipeline(pipeline_), "CommandList::bind_pipeline") &&
      ok(commands.bind_descriptor(entry.descriptor), "CommandList::bind_descriptor") &&
      ok(commands.set_push_data(pipeline_, push_bytes), "CommandList::set_push_data") &&
      ok(commands.draw(shader::kFullscreenTriangleVertices), "CommandList::draw");
  if (!recorded) {
    return holoscan::make_unexpected(std::move(*failure));
  }
  if (overlay != nullptr) {
    if (auto drawn = overlay->record(commands, extent_); !drawn) {
      return holoscan::make_unexpected(drawn.error());
    }
  }
  const bool ended = ok(commands.end_render(), "CommandList::end_render") &&
                     ok(commands.end(), "CommandList::end");
  if (!ended) {
    return holoscan::make_unexpected(std::move(*failure));
  }
  return {};
}

holoscan::expected<void, holoscan::Error> ImagePresenter::present(
    holoscan::ExecutionContext& context, holoscan::Input<holoscan::schema::ImageT>& input,
    PresenterOverlay* overlay) {
  const char* who = options_.who;
  if (!device_) {
    return holoscan::make_unexpected(holoscan::Error{
        holoscan::ErrorCode::kNotReady, fmt::format("{}::compute: start() has not run", who)});
  }

  // The upload, the textures, and the HoloViz device all live on cuda_device_; an activation
  // stream from another device cannot be ordered against them.
  const int activation_device = context.cuda_stream().device().get();
  if (activation_device != cuda_device_) {
    const std::string message = fmt::format(
        "{}::compute: activation stream is on CUDA device {}, but the surface is driven by "
        "CUDA device {}; cross-device activation is not supported.",
        who,
        activation_device,
        cuda_device_);
    HOLOSCAN_LOG_ERROR(message);
    return holoscan::make_unexpected(holoscan::Error{holoscan::ErrorCode::kIncompatible, message});
  }

  auto image = input.receive_data();
  if (!image) {
    HOLOSCAN_LOG_DEBUG("{}: no sample to show ({}).", who, image.error().message);
    return {};
  }
  FramePlan plan;
  if (auto rejection = plan_frame(*image, cuda_device_, max_image_extent_, plan)) {
    note_frame_admission(rejection->reason, rejection->detail);
    return {};
  }
  note_frame_admission(FrameRejectReason::kAccepted, {});

  // A minimized window has no presentable area: drop the frame without touching the swapchain.
  if (options_.resizable && framebuffer_extent_ &&
      (framebuffer_extent_->width == 0U || framebuffer_extent_->height == 0U)) {
    HOLOSCAN_LOG_DEBUG("{}: window minimized; frame dropped.", who);
    return {};
  }

  auto entry = cache_entry(plan);
  if (!entry) {
    return holoscan::make_unexpected(entry.error());
  }

  // A timed-out acquire drops the frame. A resizable surface may also be minimized (drop and
  // retry with the next frame), out of date with no size of its own (resize it to the window's
  // framebuffer extent, then drop), or have changed its image count (rebuild the per-image
  // state, then drop). A display surface never resizes, so kOutOfDate there is a lost display.
  auto acquired = swapchain_.acquire(kAcquireTimeout);
  if (!acquired) {
    const holoviz::ErrorCode code = acquired.error().code;
    if (code == holoviz::ErrorCode::kBackpressured) {
      HOLOSCAN_LOG_DEBUG(
          "{}: swapchain not ready ({}); frame dropped.", who, magic_enum::enum_name(code));
      return {};
    }
    if (options_.resizable && code == holoviz::ErrorCode::kOutOfDate) {
      return recover_out_of_date();
    }
    if (options_.resizable && code == holoviz::ErrorCode::kImageCountChanged) {
      return adopt_image_count_change();
    }
    return holoscan::make_unexpected(holoviz_failure(who, acquired.error(), "Swapchain::acquire"));
  }
  const std::uint32_t image_index = acquired->image_index;
  // Every error from here on must hand the acquired image back with an empty present. Once an
  // upload may have been enqueued, the frame will never be submitted, so drain the upload stream
  // first: nothing else orders the input's release after its queued reads.
  bool upload_enqueued = false;
  bool overlay_prepared = false;
  const auto release_image = [&](holoscan::Error error) {
    if (overlay_prepared) {
      overlay->abandoned();
    }
    if (upload_enqueued) {
      const ScopedCudaContext scope(cuda_context_);
      (void)cuStreamSynchronize(upload_stream_);
    }
    log_teardown_error(who,
                       swapchain_.present(std::move(*acquired), holoviz::SubmitSyncToken{}),
                       "Swapchain::present (empty)");
    return holoscan::make_unexpected(std::move(error));
  };

  // HoloViz recreates a resized window's swapchain inside acquire(); adopt its new extent.
  if (options_.resizable) {
    if (auto adopted = adopt_recreation(); !adopted) {
      return release_image(adopted.error());
    }
  }

  // Blocks until this image's previous submit has completed; afterwards the input retained for
  // that submit is no longer read.
  if (auto reset = command_lists_[image_index].reset(kCommandListResetTimeout); !reset) {
    return release_image(holoviz_failure(who, reset.error(), "CommandList::reset"));
  }
  retained_inputs_[image_index] = holoscan::Tensor{};

  // upload() may enqueue source reads before it fails.
  upload_enqueued = true;
  auto uploaded = upload(plan, **entry, context.cuda_stream().get());
  if (!uploaded) {
    return release_image(uploaded.error());
  }
  // Keep the input backing alive until the upload has read it. Join the upload back to the
  // activation stream and order the deallocation there when the allocator supports it: the
  // Runtime owns that stream and keeps it alive past this presenter's stop(), which destroys
  // the upload stream while an alias of the input may still hold the backing. Otherwise hold
  // the input until this image's command list is next reset. That reset only waits for a
  // submitted frame; the error paths below drain the upload stream instead.
  CUstream activation_stream = context.cuda_stream().get();
  {
    const ScopedCudaContext scope(cuda_context_);
    if (scope.result() != CUDA_SUCCESS) {
      return release_image(cuda_failure(who, scope.result(), "cuCtxPushCurrent"));
    }
    if (const CUresult r = cuEventRecord(upload_complete_, upload_stream_); r != CUDA_SUCCESS) {
      return release_image(cuda_failure(who, r, "cuEventRecord"));
    }
    if (const CUresult r = cuStreamWaitEvent(activation_stream, upload_complete_, 0);
        r != CUDA_SUCCESS) {
      return release_image(cuda_failure(who, r, "cuStreamWaitEvent"));
    }
  }
  holoscan::Tensor& input_tensor = *image->data;
  if (!input_tensor.set_deallocation_stream(activation_stream)) {
    retained_inputs_[image_index] = input_tensor;
  }

  // The frame's upload, then the overlay's, if any.
  std::array<holoviz::ExternalSyncToken, 2> wait_tokens{*uploaded, {}};
  std::size_t wait_token_count = 1U;
  if (overlay != nullptr) {
    const ScopedCudaContext scope(cuda_context_);
    if (scope.result() != CUDA_SUCCESS) {
      return release_image(cuda_failure(who, scope.result(), "cuCtxPushCurrent"));
    }
    auto prepared = overlay->prepare(*image, extent_);
    if (!prepared) {
      return release_image(prepared.error());
    }
    overlay_prepared = true;
    if (prepared->has_value()) {
      wait_tokens[wait_token_count++] = **prepared;
    }
  }

  if (auto recorded = record(plan, **entry, image_index, overlay); !recorded) {
    return release_image(recorded.error());
  }

  auto submitted = device_.submit(holoviz::SubmitDesc{
      .wait_external_sync_tokens = {wait_tokens.data(), wait_token_count},
      .command_lists = {&command_lists_[image_index], 1},
      .acquire_gates = {&acquired->acquire_gate, 1},
      .present_gates = {&acquired->present_gate, 1},
  });
  if (!submitted) {
    return release_image(holoviz_failure(who, submitted.error(), "Device::submit"));
  }
  (*entry)->last_use = *submitted;
  if (overlay != nullptr) {
    overlay->submitted(*submitted);
  }

  holoviz::PresentConsumed consumed;
  if (auto presented = swapchain_.present(std::move(*acquired), *submitted, 0, &consumed);
      !presented) {
    return handle_present_failure(presented.error(), consumed);
  }
  ++frames_presented_;
  return {};
}

// ---- stop() -------------------------------------------------------------------

void ImagePresenter::wait_idle() noexcept {
  if (device_) {
    log_teardown_error(options_.who, device_.wait_idle(), "Device::wait_idle");
  }
}

bool ImagePresenter::stop() noexcept {
  const char* who = options_.who;
  if (device_) {
    log_teardown_error(who, device_.wait_idle(), "Device::wait_idle");
  }
  if (cuda_context_ != nullptr) {
    const ScopedCudaContext scope(cuda_context_);
    if (upload_stream_ != nullptr) {
      (void)cuStreamSynchronize(upload_stream_);
    }
    // Destroy CUDA-imported objects while the context is current.
    log_teardown_error(who, semaphore_.destroy(kTeardownTimeout), "ExternalSemaphore::destroy");
    for (auto& [key, entry] : cache_) {
      log_teardown_error(who, entry->descriptor.destroy(kTeardownTimeout), "Descriptor::destroy");
      if (entry->surface != 0U) {
        (void)cuSurfObjectDestroy(entry->surface);
        entry->surface = 0;
      }
      for (holoviz::Image& texture : entry->textures) {
        log_teardown_error(who, texture.destroy(kTeardownTimeout), "Image::destroy");
      }
    }
    cache_.clear();
    if (producer_ready_ != nullptr) {
      (void)cuEventDestroy(producer_ready_);
      producer_ready_ = nullptr;
    }
    if (upload_complete_ != nullptr) {
      (void)cuEventDestroy(upload_complete_);
      upload_complete_ = nullptr;
    }
  }
  destroy_per_image_resources();
  log_teardown_error(who, pipeline_.destroy(kTeardownTimeout), "Pipeline::destroy");
  log_teardown_error(who, render_pass_.destroy(kTeardownTimeout), "RenderPass::destroy");
  // The swapchain goes before its surface; destroying a display surface releases the display.
  bool retired = true;
  const holoviz::expected<void> swapchain_destroyed = swapchain_.destroy(kTeardownTimeout);
  log_teardown_error(who, swapchain_destroyed, "Swapchain::destroy");
  if (!swapchain_destroyed &&
      swapchain_destroyed.error().code == holoviz::ErrorCode::kBackpressured) {
    // The presentation engine still owns queued presents, so the swapchain stays alive.
    // Destroying its surface or device now would free objects it still uses, so all three are
    // kept until the process exits. The surface is not released either: an exclusive display
    // stays acquired.
    try {
      HOLOSCAN_LOG_ERROR(
          "{}: the presentation engine never released the swapchain; keeping the swapchain, "
          "its surface, and its device until the process exits.",
          who);
    } catch (...) {
    }
    retain_for_process_lifetime(std::make_shared<RetainedPresentation>(
        RetainedPresentation{.device = std::move(device_),
                             .surface = std::move(surface_),
                             .swapchain = std::move(swapchain_)}));
    retired = false;
  }
  log_teardown_error(who, surface_.destroy(kTeardownTimeout), "Surface::destroy");
  if (upload_stream_ != nullptr) {
    if (auto destroyed = destroy_cuda_stream(cuda_context_, upload_stream_); !destroyed) {
      try {
        HOLOSCAN_LOG_ERROR("{}: {}", who, destroyed.error().message);
      } catch (...) {
      }
    }
    upload_stream_ = nullptr;
  }
  log_teardown_error(who, device_.destroy(kTeardownTimeout), "Device::destroy");
  cuda_context_ = nullptr;
  cuda_device_ = -1;
  max_image_extent_ = 0;
  extent_ = {};
  generation_ = 0;
  framebuffer_extent_.reset();
  frames_presented_ = 0;
  last_reject_ = FrameRejectReason::kAccepted;
  return retired;
}

}  // namespace holoscan::visualization::image_presenter
