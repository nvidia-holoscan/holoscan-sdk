// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// ImagePresenter: the surface-agnostic frame loop shared by DirectDisplayOp and WindowDisplayOp,
// written directly against the public HoloViz API. It owns the device created for a surface, the
// swapchain, one fullscreen pipeline, and the per-(encoding, size) texture cache; each arriving
// ImageT is uploaded into its cached texture and drawn stretched over the swapchain image. The
// operators only create the surface (an exclusive display or a window) and add their own policy.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include <cuda.h>

#include <holoscan/core/domain/tensor.hpp>
#include <holoscan/core/errors.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/expected.hpp>
#include <holoscan/core/port.hpp>
#include <holoscan/sensor_io/sensor_schema_package.hpp>
#include <holoscan/visualization/sink_desc.hpp>
#include <holoviz/holoviz.hpp>

#include "image_presenter/frame_plan.hpp"

namespace holoscan::visualization::image_presenter {

/// How an operator's surface behaves; fixed for the presenter's lifetime between start() and
/// stop().
struct PresenterOptions {
  /// Log and debug-name prefix, usually the operator's class name. Must outlive the presenter.
  const char* who = "ImagePresenter";
  /// Swapchain images requested; clamped to what the surface supports for the present mode.
  std::uint32_t image_count = 2U;
  /// True for surfaces whose extent can change (windows): an out-of-date or minimized surface
  /// drops the frame and a recreated swapchain is adopted. False (exclusive displays) treats an
  /// out-of-date swapchain as a lost display.
  bool resizable = false;
};

/// Extra drawing on top of each shown frame (ImGuiOp's ImGui overlay). The presenter calls the
/// hooks in frame order, on the thread that calls present(), only for frames it will submit.
class PresenterOverlay {
 public:
  PresenterOverlay() = default;
  PresenterOverlay(const PresenterOverlay&) = delete;
  PresenterOverlay& operator=(const PresenterOverlay&) = delete;
  virtual ~PresenterOverlay() = default;

  /// Build and upload the overlay for \p frame at the swapchain's \p extent. Called after the
  /// swapchain image is acquired and before recording, with the presenter's CUDA context
  /// current. A returned token is added to the frame's submit waits. On failure the overlay
  /// must leave no frame begun; the presenter drops the frame and returns the error.
  [[nodiscard]] virtual holoscan::expected<std::optional<holoviz::ExternalSyncToken>,
                                           holoscan::Error>
  prepare(const holoscan::schema::ImageT& frame, holoviz::Extent2D extent) = 0;

  /// Record the overlay's draws into \p commands, inside the render scope and after the frame's
  /// fullscreen draw.
  [[nodiscard]] virtual holoscan::expected<void, holoscan::Error> record(
      holoviz::CommandList& commands, holoviz::Extent2D extent) = 0;

  /// Report the submit that consumed the prepared overlay.
  virtual void submitted(holoviz::SubmitSyncToken token) = 0;

  /// Report that a prepared frame will never be submitted.
  virtual void abandoned() noexcept = 0;
};

/// Keep \p owner alive until the process exits, without ever destroying it. Teardown uses this
/// for objects a wedged presentation engine may still use: a swapchain whose queued presents never
/// retired, and every parent it depends on. The registry is reachable for the whole process, so
/// leak checkers do not report it. Terminates if the registry cannot grow.
void retain_for_process_lifetime(std::shared_ptr<void> owner) noexcept;

/// Number of owners retain_for_process_lifetime() holds in this library, for tests.
[[nodiscard]] std::size_t retained_for_process_lifetime_count() noexcept;

class ImagePresenter {
 public:
  ImagePresenter() = default;
  ImagePresenter(const ImagePresenter&) = delete;
  ImagePresenter& operator=(const ImagePresenter&) = delete;
  ~ImagePresenter();

  /// Create the device, swapchain, pipeline and per-image resources for \p surface, which the
  /// presenter takes over and destroys in stop(). Throws holoscan::RuntimeError on failure,
  /// having released everything it created.
  void start(holoviz::Surface surface, PresentMode present_mode, const PresenterOptions& options);

  /// Receive one sample from \p input and show it, with \p overlay (optional) drawn on top.
  /// Frames that cannot be shown are logged once per reason and dropped; only setup or backend
  /// failures, and overlay failures, return an error.
  [[nodiscard]] holoscan::expected<void, holoscan::Error> present(
      holoscan::ExecutionContext& context, holoscan::Input<holoscan::schema::ImageT>& input,
      PresenterOverlay* overlay = nullptr);

  /// Report the window's current framebuffer size in pixels, once per frame before present().
  /// Only for resizable surfaces. A zero extent means minimized: frames are dropped without
  /// touching the swapchain. A nonzero one is the size an out-of-date swapchain is explicitly
  /// recreated at, for surfaces that report no size of their own (Wayland).
  void set_framebuffer_extent(holoviz::Extent2D extent) noexcept { framebuffer_extent_ = extent; }

  /// Wait until the device has finished all submitted work, so objects created on device() can
  /// be destroyed before stop(). No-op before start(); logs, never throws.
  void wait_idle() noexcept;

  /// Destroy everything start() created, in dependency order. Idempotent; logs, never throws.
  /// Returns false when the swapchain could not retire because its queued presents never
  /// completed. The swapchain, surface, and device are then retained for the process lifetime
  /// instead of destroyed, and the caller must also retain whatever the surface was created from.
  /// Either way the presenter is empty afterwards, and start() begins with new objects.
  bool stop() noexcept;

  /// Number of cached (encoding, width, height) texture sets.
  [[nodiscard]] std::size_t cache_size() const noexcept { return cache_.size(); }
  /// CUDA device ordinal of the GPU driving the surface, -1 before start().
  [[nodiscard]] int cuda_device() const noexcept { return cuda_device_; }
  /// Extent of the current swapchain, zero before start().
  [[nodiscard]] holoviz::Extent2D extent() const noexcept { return extent_; }
  /// Reason the most recent frame was dropped, or kAccepted.
  [[nodiscard]] FrameRejectReason last_reject_reason() const noexcept { return last_reject_; }
  /// Frames presented since start(), not counting frames the swapchain dropped.
  [[nodiscard]] std::uint64_t frames_presented() const noexcept { return frames_presented_; }
  /// The device created for the surface, for overlays that render on it. Valid between start()
  /// and stop(); destroy what was created on it before stop().
  [[nodiscard]] holoviz::Device& device() noexcept { return device_; }
  /// The device's CUDA context, nullptr before start().
  [[nodiscard]] CUcontext cuda_context() const noexcept { return cuda_context_; }
  /// Number of swapchain images, 0 before start().
  [[nodiscard]] std::uint32_t image_count() const noexcept {
    return static_cast<std::uint32_t>(command_lists_.size());
  }
  /// The swapchain, for tests that inject faults into it. Valid between start() and stop().
  [[nodiscard]] holoviz::Swapchain& swapchain() noexcept { return swapchain_; }

  /// GPU textures for one (encoding, width, height) combination, created on first use and kept
  /// until stop(). \c last_use is the submit that last sampled them: the next CUDA upload into
  /// the same textures waits for it. Owns \c surface from creation, so an entry abandoned
  /// mid-construction releases it; destroy (or clear) it with the CUDA context current.
  struct CacheEntry {
    CacheEntry() = default;
    CacheEntry(const CacheEntry&) = delete;
    CacheEntry& operator=(const CacheEntry&) = delete;
    ~CacheEntry() {
      if (surface != 0U) {
        (void)cuSurfObjectDestroy(surface);
      }
    }

    std::array<holoviz::Image, 2> textures;  ///< plane 0, and the NV12 chroma plane
    std::array<CUarray, 2> arrays{};
    CUsurfObject surface = 0;  ///< RGB8 only: the expansion kernel's write target
    holoviz::Descriptor descriptor;
    holoviz::SubmitSyncToken last_use{};
  };

 private:
  /// Create one command list per swapchain image and prepare each image as a render target.
  [[nodiscard]] holoscan::expected<void, holoscan::Error> create_per_image_resources();
  /// Destroy the per-image command lists and retained inputs. Logs, never throws.
  void destroy_per_image_resources() noexcept;
  /// Rebuild the per-image resources after the swapchain changed its image count.
  [[nodiscard]] holoscan::expected<void, holoscan::Error> adopt_image_count_change();
  /// Adopt an extent-only swapchain recreation HoloViz performed inside acquire().
  [[nodiscard]] holoscan::expected<void, holoscan::Error> adopt_recreation();
  /// Recreate an out-of-date swapchain at the reported framebuffer extent, then adopt the new
  /// images. Drops the frame on every outcome but a fatal error.
  [[nodiscard]] holoscan::expected<void, holoscan::Error> recover_out_of_date();
  /// Handle a failed present() of a submitted frame. Only recoverable outcomes return success.
  [[nodiscard]] holoscan::expected<void, holoscan::Error> handle_present_failure(
      const holoviz::Error& error, const holoviz::PresentConsumed& consumed);
  /// Return the cached textures for \p plan, creating them on first use.
  [[nodiscard]] holoscan::expected<CacheEntry*, holoscan::Error> cache_entry(const FramePlan& plan);
  /// Upload \p plan's planes into \p entry on the upload stream, ordered after \p producer and
  /// after the entry's previous sampling; return the token the render submit must wait on.
  [[nodiscard]] holoscan::expected<holoviz::ExternalSyncToken, holoscan::Error> upload(
      const FramePlan& plan, CacheEntry& entry, CUstream producer);
  /// Record the fullscreen draw of \p entry into swapchain image \p image_index.
  [[nodiscard]] holoscan::expected<void, holoscan::Error> record(const FramePlan& plan,
                                                                 const CacheEntry& entry,
                                                                 std::uint32_t image_index,
                                                                 PresenterOverlay* overlay);
  /// Log \p reason once per change; kAccepted logs the recovery.
  void note_frame_admission(FrameRejectReason reason, const std::string& detail);

  PresenterOptions options_;
  holoviz::Surface surface_;
  holoviz::Device device_;
  int cuda_device_ = -1;
  CUcontext cuda_context_ = nullptr;
  std::uint32_t max_image_extent_ = 0;
  CUstream upload_stream_ = nullptr;
  CUevent producer_ready_ = nullptr;
  /// Recorded after each upload; the activation stream waits on it, so input retirement
  /// ordered on the activation stream follows the upload's reads.
  CUevent upload_complete_ = nullptr;
  holoviz::ExternalSemaphore semaphore_;
  holoviz::Swapchain swapchain_;
  holoviz::Extent2D extent_{};
  std::uint64_t generation_ = 0;  ///< swapchain generation the per-image state matches
  /// The window's framebuffer extent as last reported; nullopt for surfaces that never report
  /// one (displays).
  std::optional<holoviz::Extent2D> framebuffer_extent_;
  holoviz::RenderPass render_pass_;
  holoviz::Pipeline pipeline_;
  std::vector<holoviz::CommandList> command_lists_;  ///< one per swapchain image
  /// Input tensors whose allocator cannot order deallocation on the activation stream, held
  /// until the command list of the same swapchain image is next reset (its submit, and so the
  /// upload it waited on, has then completed).
  std::vector<holoscan::Tensor> retained_inputs_;
  std::unordered_map<CacheKey, std::unique_ptr<CacheEntry>, CacheKeyHash> cache_;
  FrameRejectReason last_reject_ = FrameRejectReason::kAccepted;
  std::uint64_t frames_presented_ = 0;
};

}  // namespace holoscan::visualization::image_presenter
