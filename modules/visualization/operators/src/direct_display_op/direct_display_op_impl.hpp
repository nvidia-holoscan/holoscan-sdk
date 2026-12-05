// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// DirectDisplayOp's private implementation: acquire an exclusive display and hand its surface to
// the shared image presenter. Kept out of <holoscan/visualization/direct_display_op.hpp> so the
// installed header depends on neither HoloViz nor CUDA.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

#include <holoscan/core/errors.hpp>
#include <holoscan/core/execution_context.hpp>
#include <holoscan/core/expected.hpp>
#include <holoscan/visualization/direct_display_op.hpp>
#include <holoviz/holoviz.hpp>

#include "image_presenter/image_presenter.hpp"

namespace holoscan::visualization {

/// The display mode \p op asks for, in HoloViz's terms: each 0 stays 0 (largest or fastest) and
/// the refresh rate becomes millihertz, saturating rather than wrapping.
[[nodiscard]] inline holoviz::DisplaySurfaceDesc display_surface_desc(
    const DirectDisplayOp& op) noexcept {
  constexpr std::uint32_t kMaxHz = std::numeric_limits<std::uint32_t>::max() / 1000U;
  return holoviz::DisplaySurfaceDesc{
      .mode = {.resolution = {op.width(), op.height()},
               .refresh_rate_mhz = std::min(op.refresh_hz(), kMaxHz) * 1000U}};
}

struct DirectDisplayOp::Impl {
  explicit Impl(DirectDisplayOp& owner) : op(owner) {}
  Impl(const Impl&) = delete;
  Impl& operator=(const Impl&) = delete;
  ~Impl() = default;

  /// The implementation behind \p op, for tests that inspect state the public API hides.
  [[nodiscard]] static Impl& of(DirectDisplayOp& op) noexcept { return *op.impl_; }

  void start();
  [[nodiscard]] holoscan::expected<void, holoscan::Error> compute(
      holoscan::ExecutionContext& context);
  void stop();

  /// Number of cached (encoding, width, height) texture sets.
  [[nodiscard]] std::size_t cache_size() const noexcept { return presenter_.cache_size(); }
  /// Number of frames presented since start().
  [[nodiscard]] std::uint64_t frames_presented() const noexcept {
    return presenter_.frames_presented();
  }
  /// CUDA device ordinal of the GPU driving the display, -1 before start().
  [[nodiscard]] int cuda_device() const noexcept { return presenter_.cuda_device(); }
  /// Extent of the acquired display mode, zero before start().
  [[nodiscard]] holoviz::Extent2D display_extent() const noexcept { return presenter_.extent(); }
  /// Reason the most recent frame was dropped, or kAccepted.
  [[nodiscard]] image_presenter::FrameRejectReason last_reject_reason() const noexcept {
    return presenter_.last_reject_reason();
  }

 private:
  DirectDisplayOp& op;
  image_presenter::ImagePresenter presenter_;
};

}  // namespace holoscan::visualization
