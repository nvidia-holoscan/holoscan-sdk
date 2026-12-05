// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// HolovizOp text-layer record admission, exercised through the production operator path: real
// holoscan::Tensor samples of fixed-width text records are bound to the layer ports with the
// private synthetic fixture and HolovizOp::compute() runs build_render_list() against a live
// window/swapchain. The oracle is the render backend's glyph high-water mark
// (AllocationStats::text_glyph_high_water, reached through the operator-private impl header):
// an admitted sample raises it to the sample's byte count, a rejected sample leaves it untouched
// while compute() still succeeds (per-layer soft drop, never a frame failure). The decoder's own
// rules are covered headless in test_text_input.cpp; the glyph rendering in
// test_holoviz_backend_text.cpp.
//
// Needs a window system and a presentable adapter (HolovizOp::start() supports WindowSinkDesc
// only); the whole suite skips otherwise, like the windowed WSI present backend tests.

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <holoscan/core/errors.hpp>
#include <holoscan/memory/tensor_storage.hpp>
#include <holoscan/memory/unbounded_allocator.hpp>
#include <holoscan/sensor_io/image_metadata.hpp>
#include <holoscan/visualization/holoviz_op.hpp>
#include <holoviz/holoviz.hpp>

#include <gtest/gtest.h>

#include "holoviz_op/backends/window_surface.hpp"
#include "holoviz_op/holoviz_op_impl.hpp"
#include "holoviz_test_skip.hpp"
#include "operator_test_fixture.hpp"

namespace holoscan::visualization {
namespace {

constexpr std::uint32_t kMaxDim = 32;  // declared max_width/max_height of the peer image layer
constexpr std::uint32_t kMaxGlyphs = 24;
constexpr std::size_t kTextBytes = 16;  // L
constexpr std::int64_t kRowBytes = static_cast<std::int64_t>(kTextRunHeaderBytes + kTextBytes);
constexpr DLDataType kU8{kDLUInt, 8U, 1U};

/// One producer-side record: header + NUL-padded text.
struct Record {
  TextRunHeader header{};
  std::string text;
};

class HolovizOpTextAdmissionTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // Same environment probe as the windowed WSI present backend tests: no window system or no
    // presentable adapter is a skip, not a failure. HolovizOp::start() would throw instead.
    auto window = holoviz::create_window(
        {.title = "holoviz op text admission probe", .size = {64, 64}, .resizable = false});
    if (!window) {
      HOLOVIZ_ENV_SKIP() << "no window system available: " << window.error().message;
    }
    auto surface = backends::make_window_surface_handle(*window);
    ASSERT_TRUE(surface.has_value()) << surface.error().message;
    auto device = holoviz::create_device_for_surface(
        {}, *std::static_pointer_cast<holoviz::Surface>(surface->impl));
    if (!device) {
      surface->impl.reset();
      (void)window->destroy();
      HOLOVIZ_ENV_SKIP() << "no presentable adapter: " << device.error().message;
    }
    ASSERT_TRUE(device->destroy(std::chrono::seconds(5)).has_value());
    surface->impl.reset();
    ASSERT_TRUE(window->destroy().has_value());

    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) {
      HOLOVIZ_ENV_SKIP() << "no CUDA device";
    }
    device_count_ = device_count;

    // Layer 0 = text under test, layer 1 = RGBA8 peer image whose extent proves a frame was
    // built. The peer is the trigger so the text port is a freshness-sampled side layer, as in
    // the common video-plus-labels composition.
    LayerStack stack;
    stack.add_text_layer("under_test", TextLayerDesc{.max_glyphs = kMaxGlyphs});
    stack.add_image_layer("peer", ImageLayerDesc{ImageFormat::kR8G8B8A8Unorm, kMaxDim, kMaxDim});
    op_ = std::make_unique<HolovizOp>(
        std::move(stack),
        WindowSinkDesc{.title = "holoviz op text admission", .width = 160, .height = 120},
        HolovizOpOptions{.trigger = LayerTrigger{1}});
    fixture_ = std::make_unique<holoscan::test::SyntheticOperatorFixture<HolovizOp>>(*op_);
    ASSERT_TRUE(fixture_->declare_ports().has_value());
    try {
      op_->start();
    } catch (const holoscan::RuntimeError& error) {
      FAIL() << "HolovizOp::start() failed: " << error.what();
    }
  }

  void TearDown() override {
    // The fixture's binding references the operator's ports: retire it before the operator.
    if (op_) {
      op_->stop();
    }
    fixture_.reset();
    op_.reset();
    if (stream_ != nullptr) {
      (void)cudaStreamDestroy(stream_);
      stream_ = nullptr;
    }
  }

  /// Pinned host Tensor (DLPack kDLCUDAHost) of the given shape and optional byte strides.
  static Tensor make_host_tensor(DLDataType dtype, const std::vector<std::int64_t>& shape,
                                 const std::optional<TensorByteStrides>& byte_strides = {}) {
    static const auto allocator = std::make_shared<UnboundedAllocator>();
    auto tensor = make_tensor(shape, dtype, byte_strides, MemoryStorageType::kHost, allocator);
    if (!tensor) {
      ADD_FAILURE() << "make_tensor failed: " << tensor.error().message;
      return Tensor{};
    }
    return std::move(*tensor);
  }

  /// A {records, kRowBytes} uint8 sample with the records packed as TextLayerDesc specifies.
  static Tensor make_records(const std::vector<Record>& records,
                             std::int64_t row_bytes = kRowBytes) {
    Tensor tensor = make_host_tensor(kU8, {static_cast<std::int64_t>(records.size()), row_bytes});
    // The test owns this freshly allocated storage; Tensor only hands out a read view.
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
    auto* bytes = static_cast<std::uint8_t*>(const_cast<void*>(tensor.data()));
    if (bytes == nullptr) {
      ADD_FAILURE() << "records tensor has no storage";
      return tensor;
    }
    std::memset(bytes, 0, records.size() * static_cast<std::size_t>(row_bytes));
    for (std::size_t i = 0; i < records.size(); ++i) {
      auto* row = bytes + i * static_cast<std::size_t>(row_bytes);
      const auto header_bytes = std::min<std::size_t>(sizeof(TextRunHeader), row_bytes);
      std::memcpy(row, &records[i].header, header_bytes);
      if (static_cast<std::size_t>(row_bytes) > kTextRunHeaderBytes) {
        const auto n = std::min(records[i].text.size(),
                                static_cast<std::size_t>(row_bytes) - kTextRunHeaderBytes);
        // TextRun stores length-delimited bytes; the payload is not a C string.
        // NOLINTNEXTLINE(bugprone-not-null-terminated-result)
        std::memcpy(row + kTextRunHeaderBytes, records[i].text.data(), n);
      }
    }
    return tensor;
  }

  /// A valid RGBA8 peer sample (a wire-correct schema::ImageT around a host tensor) whose extent
  /// differs on every call, so the peer cache proves that this activation's frame really was
  /// built (acquire()/begin_frame() may transiently skip a frame with kBackpressured, which
  /// compute() reports as success).
  schema::ImageT next_peer_sample(std::int64_t& height, std::int64_t& width) {
    ++peer_sequence_;
    height = 4 + static_cast<std::int64_t>(peer_sequence_ % 8U);
    width = 8 + static_cast<std::int64_t>(peer_sequence_ % 16U);
    schema::ImageT image;
    image.encoding = schema::ImageEncoding_RGBA8;
    image.color_space = schema::ColorSpace_UNSPECIFIED;
    image.height = static_cast<std::int32_t>(height);
    image.width = static_cast<std::int32_t>(width);
    image.data = std::make_shared<Tensor>(make_host_tensor(kU8, {height, width, 4}));
    return image;
  }

  /// Bind `sample` to the text layer and a fresh peer to the image layer, then run compute()
  /// until the frame with this peer extent has been built. Ports are pooled by kind: the text
  /// layer (declared first) is tensor slot 0 and the image layer is image slot 0.
  void activate(const Tensor& sample) {
    std::int64_t peer_height = 0;
    std::int64_t peer_width = 0;
    const schema::ImageT peer = next_peer_sample(peer_height, peer_width);

    for (int attempt = 0; attempt < 200; ++attempt) {
      ASSERT_TRUE(fixture_->bind_value(HolovizOp::Impl::of(*op_).tensor_layer_input(0), sample)
                      .has_value());
      ASSERT_TRUE(
          fixture_->bind_value(HolovizOp::Impl::of(*op_).image_layer_input(0), peer).has_value());
      auto result = fixture_->invoke_once(
          holoscan::detail::SyntheticActivationOptions{.cuda_stream = activation_stream()});
      if (!result && result.error().code == holoscan::ErrorCode::kIncompatible &&
          result.error().message.find("cross-device") != std::string::npos &&
          select_next_device()) {
        continue;  // multi-GPU host: HoloViz picked a different device than the current one
      }
      ASSERT_TRUE(result.has_value()) << result.error().message;
      const HolovizOp::Impl::ImageLayerCache& peer_cache =
          HolovizOp::Impl::of(*op_).image_layer_cache(1);
      if (peer_cache.height == static_cast<std::uint32_t>(peer_height) &&
          peer_cache.width == static_cast<std::uint32_t>(peer_width)) {
        return;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    FAIL() << "no frame was built for peer extent " << peer_width << "x" << peer_height;
  }

  /// Read claims still live on the text layer's current binding.
  std::uint32_t text_layer_read_claims() const {
    return fixture_->live_read_claims(HolovizOp::Impl::of(*op_).tensor_layer_input(0));
  }

  /// The text layer's redraw cache entry.
  const std::optional<Sample<Tensor>>& held_text_sample() const {
    return HolovizOp::Impl::of(*op_).held_tensor_samples_[0];
  }

  /// Ask the operator to hold a CUDA copy of `source` as the text layer's redraw sample.
  void hold_device_copy(const HolovizOp::Impl::HeldCopySource& source) {
    HolovizOp::Impl::of(*op_).hold_tensor_layer_copy(
        0, source, SampleMetadata{}, static_cast<CUstream>(activation_stream()));
  }

  /// The render backend's text glyph high-water mark: raised by record() for every admitted run.
  std::size_t glyph_high_water() {
    const auto stats = HolovizOp::Impl::of(*op_).render_->stats();
    if (!stats) {
      ADD_FAILURE() << "render backend stats unavailable: " << stats.error().message;
      return 0;
    }
    return stats->text_glyph_high_water;
  }

 private:
  cudaStream_t activation_stream() {
    if (stream_ == nullptr) {
      if (cudaSetDevice(device_ordinal_) != cudaSuccess ||
          cudaStreamCreate(&stream_) != cudaSuccess) {
        ADD_FAILURE() << "cannot create a CUDA stream on device " << device_ordinal_;
        stream_ = nullptr;
      }
    }
    return stream_;
  }

  bool select_next_device() {
    if (device_ordinal_ + 1 >= device_count_) {
      return false;
    }
    ++device_ordinal_;
    if (stream_ != nullptr) {
      (void)cudaStreamDestroy(stream_);
      stream_ = nullptr;
    }
    return true;
  }

  std::unique_ptr<HolovizOp> op_;
  std::unique_ptr<holoscan::test::SyntheticOperatorFixture<HolovizOp>> fixture_;
  cudaStream_t stream_ = nullptr;
  int device_count_ = 0;
  int device_ordinal_ = 0;
  std::uint32_t peer_sequence_ = 0;
};

TEST_F(HolovizOpTextAdmissionTest, AdmittedRecordsReachTheRendererAsGlyphs) {
  ASSERT_EQ(glyph_high_water(), 0U);

  // Two runs, 5 + 6 bytes; a blank third row is not a run.
  ASSERT_NO_FATAL_FAILURE(activate(make_records({
      {{.x = 0.1f, .y = 0.1f, .size_px = 20.0f, .color = 0xFF00D4FFu}, "hello"},
      {{.x = 0.1f, .y = 0.5f, .size_px = 12.0f}, "world!"},
      {{}, ""},
  })));
  EXPECT_EQ(glyph_high_water(), 11U);

  // A larger sample within the budget raises the mark to its own byte count.
  ASSERT_NO_FATAL_FAILURE(activate(make_records({{{}, "0123456789abcdef"}, {{}, "01234567"}})));
  EXPECT_EQ(glyph_high_water(), 24U);
}

// A rejected sample drops only the text layer for that activation: compute() succeeds, the peer
// image layer still renders (the frame was built), and the mark is untouched. The next valid
// sample resumes the layer.
TEST_F(HolovizOpTextAdmissionTest, RejectedRecordsDropOnlyThisActivationOfTheLayer) {
  ASSERT_NO_FATAL_FAILURE(activate(make_records({{{}, "abc"}})));
  ASSERT_EQ(glyph_high_water(), 3U);

  // Over the declared max_glyphs (25 bytes > 24).
  ASSERT_NO_FATAL_FAILURE(activate(make_records({{{}, "0123456789abcdef"}, {{}, "012345678"}})));
  EXPECT_EQ(glyph_high_water(), 3U);
  // A non-positive glyph size.
  ASSERT_NO_FATAL_FAILURE(activate(make_records({{{.size_px = 0.0f}, "0123456789abcdef"}})));
  EXPECT_EQ(glyph_high_water(), 3U);
  // Rows shorter than the 16-byte header (still a host uint8 rank-2 tensor, so the port's
  // typed contract admits it; the decoder does not).
  ASSERT_NO_FATAL_FAILURE(activate(make_records({{{}, "0123456789abcdef"}}, 8)));
  EXPECT_EQ(glyph_high_water(), 3U);
  // A sample of blank rows draws nothing and is not an error.
  ASSERT_NO_FATAL_FAILURE(activate(make_records({{{}, ""}, {{}, ""}})));
  EXPECT_EQ(glyph_high_water(), 3U);

  ASSERT_NO_FATAL_FAILURE(activate(make_records({{{}, "0123456789"}})));
  EXPECT_EQ(glyph_high_water(), 10U);
}

// The operator redraws the last text sample between producer updates, but it must not keep that
// sample's read claim across activations: a live claim makes a restart of only the producer fail
// with kBackpressured.
TEST_F(HolovizOpTextAdmissionTest, HeldSampleKeepsNoReadClaim) {
  ASSERT_NO_FATAL_FAILURE(activate(make_records({{{}, "held"}})));
  ASSERT_EQ(glyph_high_water(), 4U);
  EXPECT_EQ(text_layer_read_claims(), 0U);
}

// The redraw cache holds an operator-owned copy, never the producer's Tensor: a held producer
// Tensor would pin its pool slot past end-of-stream and block natural run completion.
TEST_F(HolovizOpTextAdmissionTest, HeldSampleIsACopyOfTheProducerTensor) {
  const Tensor sample = make_records({{{}, "copied"}});
  ASSERT_NO_FATAL_FAILURE(activate(sample));
  ASSERT_EQ(glyph_high_water(), 6U);

  const auto& held = held_text_sample();
  ASSERT_TRUE(held.has_value());
  ASSERT_NE(held->data.data(), nullptr);
  EXPECT_NE(held->data.data(), sample.data());
  EXPECT_TRUE(held->data.is_contiguous());
  constexpr std::size_t kDrawnBytes = kTextRunHeaderBytes + std::string_view{"copied"}.size();
  ASSERT_EQ(held->data.nbytes(), kDrawnBytes);
  EXPECT_EQ(std::memcmp(held->data.data(), sample.data(), kDrawnBytes), 0);
}

// A one-row sample may carry any row stride, because the decoder never addresses a second row.
// The layer admits it, so the redraw cache must hold it too, packed. Tensor::copy() rejects the
// unused stride as noncontiguous.
TEST_F(HolovizOpTextAdmissionTest, HeldOneRowSampleIgnoresItsUnusedRowStride) {
  const Tensor packed = make_records({{{}, "strided"}});
  Tensor sample = make_host_tensor(kU8, {1, kRowBytes}, TensorByteStrides{999, 1});
  ASSERT_FALSE(sample.is_contiguous());
  // The test owns this freshly allocated storage; Tensor only hands out a read view.
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
  auto* bytes = static_cast<std::uint8_t*>(const_cast<void*>(sample.data()));
  ASSERT_NE(bytes, nullptr);
  std::memcpy(bytes, packed.data(), static_cast<std::size_t>(kRowBytes));

  ASSERT_NO_FATAL_FAILURE(activate(sample));
  ASSERT_EQ(glyph_high_water(), 7U);

  const auto& held = held_text_sample();
  ASSERT_TRUE(held.has_value());
  EXPECT_NE(held->data.data(), sample.data());
  EXPECT_TRUE(held->data.is_contiguous());
  constexpr std::size_t kDrawnBytes = kTextRunHeaderBytes + std::string_view{"strided"}.size();
  ASSERT_EQ(held->data.nbytes(), kDrawnBytes);
  EXPECT_EQ(std::memcmp(held->data.data(), packed.data(), kDrawnBytes), 0);
}

// The held copy follows the admitted text, not the producer's layout: blank rows are dropped and
// each kept row, in source order, is cut to its header plus the longest run. A shorter run keeps
// its terminating NUL.
TEST_F(HolovizOpTextAdmissionTest, HeldSampleKeepsOnlyNonblankRowsAtTheLongestRunWidth) {
  constexpr std::int64_t kWideRowBytes = 1024;
  const Tensor sample =
      make_records({{{.x = 0.25f}, "B"}, {{}, ""}, {{.x = 0.75f}, "CD"}}, kWideRowBytes);
  ASSERT_NO_FATAL_FAILURE(activate(sample));
  ASSERT_EQ(glyph_high_water(), 3U);

  const auto& held = held_text_sample();
  ASSERT_TRUE(held.has_value());
  constexpr std::size_t kHeldRowBytes = kTextRunHeaderBytes + std::string_view{"CD"}.size();
  const auto shape = held->data.shape_span();
  ASSERT_EQ(shape.size(), 2U);
  EXPECT_EQ(shape[0], 2);
  EXPECT_EQ(shape[1], static_cast<std::int64_t>(kHeldRowBytes));
  ASSERT_EQ(held->data.nbytes(), 2U * kHeldRowBytes);
  const auto* from = static_cast<const std::uint8_t*>(sample.data());
  const auto* to = static_cast<const std::uint8_t*>(held->data.data());
  EXPECT_EQ(std::memcmp(to, from, kHeldRowBytes), 0);
  EXPECT_EQ(std::memcmp(to + kHeldRowBytes, from + 2 * kWideRowBytes, kHeldRowBytes), 0);
}

// Only an admitted sample is copied for redraw. A rejected sample clears the cache instead, so
// it costs no copy and an older sample is not redrawn in its place.
TEST_F(HolovizOpTextAdmissionTest, RejectedSampleIsNotHeld) {
  ASSERT_NO_FATAL_FAILURE(activate(make_records({{{}, "kept"}})));
  ASSERT_TRUE(held_text_sample().has_value());

  // Over the declared max_glyphs (25 bytes > 24).
  ASSERT_NO_FATAL_FAILURE(activate(make_records({{{}, "0123456789abcdef"}, {{}, "012345678"}})));
  EXPECT_FALSE(held_text_sample().has_value());
}

// A CUDA copy that cannot be allocated is handled without leaving the allocation's nonsticky
// error behind for the next kernel launch on the render thread (the LUT indexing kernel reports
// cudaGetLastError() as its own launch result).
TEST_F(HolovizOpTextAdmissionTest, FailedDeviceCopyLeavesNoLastCudaError) {
  ASSERT_NO_FATAL_FAILURE(activate(make_records({{{}, "kept"}})));
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);

  // No device can allocate 2^60 bytes; the source rows are never read.
  constexpr std::int64_t kUnallocatableBytes = std::int64_t{1} << 60;
  const std::int64_t shape[] = {1, kUnallocatableBytes};
  const std::byte source_byte{};
  HolovizOp::Impl::HeldCopySource source{
      .data = &source_byte,
      .rows = 1,
      .row_bytes = static_cast<std::size_t>(kUnallocatableBytes),
      .row_pitch = static_cast<std::size_t>(kUnallocatableBytes),
      .shape = shape,
      .dtype = kU8,
      .device = {kDLCUDA, 0},
  };
  hold_device_copy(source);

  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

// A LUT mask whose rows sit in separately mapped pages of sparse CUDA virtual memory is valid
// for the LUT kernel, which reads each row at its pitch, but CUDA rejects one 2D copy across the
// unmapped gap. The held copy then falls back to one copy per row and keeps every admitted row.
TEST_F(HolovizOpTextAdmissionTest, SparseDeviceRowsAreHeld) {
  ASSERT_NO_FATAL_FAILURE(activate(make_records({{{}, "kept"}})));
  int device = 0;
  ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
  ASSERT_EQ(cudaFree(nullptr), cudaSuccess);  // make the device's primary context current

  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = device;
  std::size_t granularity = 0;
  ASSERT_EQ(cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM),
            CUDA_SUCCESS);

  // Map one page for each row and leave the page between them unmapped.
  const std::size_t pitch = 2U * granularity;
  CUdeviceptr base = 0;
  ASSERT_EQ(cuMemAddressReserve(&base, pitch + granularity, granularity, 0U, 0U), CUDA_SUCCESS);
  std::array<CUmemGenericAllocationHandle, 2> pages{};
  for (std::size_t row = 0; row < pages.size(); ++row) {
    ASSERT_EQ(cuMemCreate(&pages[row], granularity, &prop, 0U), CUDA_SUCCESS);
    ASSERT_EQ(cuMemMap(base + row * pitch, granularity, 0U, pages[row], 0U), CUDA_SUCCESS);
    CUmemAccessDesc access{};
    access.location = prop.location;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    ASSERT_EQ(cuMemSetAccess(base + row * pitch, granularity, &access, 1U), CUDA_SUCCESS);
  }
  constexpr std::size_t kRowBytes = 64;
  auto* first = reinterpret_cast<std::byte*>(base);  // NOLINT(performance-no-int-to-ptr)
  ASSERT_EQ(cudaMemset(first, 0x11, kRowBytes), cudaSuccess);
  ASSERT_EQ(cudaMemset(first + pitch, 0x22, kRowBytes), cudaSuccess);

  const std::int64_t shape[] = {2, static_cast<std::int64_t>(kRowBytes)};
  HolovizOp::Impl::HeldCopySource source{
      .data = first,
      .rows = 2,
      .row_bytes = kRowBytes,
      .row_pitch = pitch,
      .shape = shape,
      .dtype = kU8,
      .device = {kDLCUDA, device},
  };
  hold_device_copy(source);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);

  for (std::size_t row = 0; row < pages.size(); ++row) {
    EXPECT_EQ(cuMemUnmap(base + row * pitch, granularity), CUDA_SUCCESS);
    EXPECT_EQ(cuMemRelease(pages[row]), CUDA_SUCCESS);
  }
  EXPECT_EQ(cuMemAddressFree(base, pitch + granularity), CUDA_SUCCESS);

  const auto& held = held_text_sample();
  ASSERT_TRUE(held.has_value());
  ASSERT_EQ(held->data.nbytes(), 2U * kRowBytes);
  std::vector<std::uint8_t> copied(2U * kRowBytes);
  ASSERT_EQ(cudaMemcpy(copied.data(), held->data.data(), copied.size(), cudaMemcpyDefault),
            cudaSuccess);
  EXPECT_TRUE(std::all_of(
      copied.begin(), copied.begin() + kRowBytes, [](std::uint8_t b) { return b == 0x11; }));
  EXPECT_TRUE(std::all_of(
      copied.begin() + kRowBytes, copied.end(), [](std::uint8_t b) { return b == 0x22; }));
}

}  // namespace
}  // namespace holoscan::visualization
