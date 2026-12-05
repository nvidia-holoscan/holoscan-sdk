// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// LUT layer tests for HolovizRenderBackend: known index bands must colorize to exact palette
// entries, and an empty per-frame lut span must keep the previously supplied palette even
// across frame-slot cycling.

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <thread>
#include <utility>
#include <vector>

#include <cuda.h>

#include <holoscan/visualization/holoviz_op.hpp>
#include <holoviz/holoviz.hpp>
#include "holoviz_op/backends/frame_data.hpp"
#include "holoviz_op/backends/holoviz_render_backend.hpp"
#include "holoviz_op/backends/render_backend.hpp"

#include "holoviz_op/backends/handles.hpp"
#include "image_compare_test_util.hpp"

// Module-private headers (src/ is on this target's include path).
#include "holoviz_op/backends/backend_tokens.hpp"

#include <gtest/gtest.h>

#include "holoviz_test_skip.hpp"

namespace holoscan::visualization::backends {

namespace test_util = holoviz::test_util;
namespace {

using test_util::try_create_device;

constexpr uint32_t kSize = 64;
constexpr uint32_t kLutSize = 4;

// 4 horizontal bands of indices 0..3.
std::vector<uint8_t> band_mask() {
  std::vector<uint8_t> mask(static_cast<size_t>(kSize) * kSize);
  for (uint32_t y = 0; y < kSize; ++y) {
    for (uint32_t x = 0; x < kSize; ++x) {
      mask[static_cast<size_t>(y) * kSize + x] = static_cast<uint8_t>(y / (kSize / kLutSize));
    }
  }
  return mask;
}

// Opaque, saturated, distinct.
constexpr std::array<float, kLutSize * 4> kPalette = {{
    1.0F,
    0.0F,
    0.0F,
    1.0F,  // 0: red
    0.0F,
    1.0F,
    0.0F,
    1.0F,  // 1: green
    0.0F,
    0.0F,
    1.0F,
    1.0F,  // 2: blue
    1.0F,
    1.0F,
    0.0F,
    1.0F,  // 3: yellow
}};

class HolovizBackendLutTest : public ::testing::Test {
 protected:
  // Keep this fixture setup lifecycle together so GPU prerequisites and skips remain visible.
  // NOLINTNEXTLINE(readability-function-cognitive-complexity)
  void SetUp() override {
    device_ = try_create_device();
    if (!device_) {
      HOLOVIZ_ENV_SKIP() << "no usable rendering device/adapter.";
    }
    const auto context = device_.cuda_context();
    ASSERT_TRUE(context.has_value());
    ASSERT_EQ(cuCtxSetCurrent(*context), CUDA_SUCCESS);

    auto backend = create_holoviz_render_backend(device_, {});
    ASSERT_TRUE(backend.has_value());
    backend_ = std::move(*backend);

    LayerStack bundle;
    bundle.add_lut_layer("mask", layer_desc());

    RenderConfig config;
    config.headless = true;
    config.headless_width = kSize;
    config.headless_height = kSize;
    config.max_frames_in_flight = 2;
    ASSERT_TRUE(backend_->allocate(bundle, config).has_value());
    ASSERT_TRUE(backend_->build(ImageFormat::kB8G8R8A8Unorm).has_value());

    const std::vector<uint8_t> mask = band_mask();
    ASSERT_EQ(cuMemAlloc(&mask_ptr_, mask.size()), CUDA_SUCCESS);
    ASSERT_EQ(cuMemcpyHtoD(mask_ptr_, mask.data(), mask.size()), CUDA_SUCCESS);
  }

  [[nodiscard]] virtual LUTLayerDesc layer_desc() const {
    // A transparent palette of kLutSize entries; most tests replace it with a frame palette.
    return LUTLayerDesc{.max_width = kSize,
                        .max_height = kSize,
                        .color_lut = std::vector<std::array<float, 4>>(kLutSize)};
  }

  void TearDown() override {
    backend_.reset();
    if (mask_ptr_ != 0) {
      cuMemFree(mask_ptr_);
    }
    if (device_) {
      ASSERT_TRUE(device_.destroy(std::chrono::seconds(5)).has_value());
    }
  }

  void render(std::span<const float> lut, std::vector<uint8_t>& out_pixels) {
    render_frame(LutFrameData{kSize, kSize, {mask_ptr_, kSize}, nullptr, lut}, out_pixels);
  }

  void render_frame(const LutFrameData& frame, std::vector<uint8_t>& out_pixels) {
    auto cmds = backend_->begin_frame(AcquireToken{}, 0);
    ASSERT_TRUE(cmds.has_value()) << cmds.error().message;
    RenderList list;
    list.layers.push_back(LayerFrame{0, &frame});
    ASSERT_TRUE(backend_->record(*cmds, list, CompositeSpec{}).has_value());
    auto token = backend_->submit(*cmds, SubmitContext{0});
    ASSERT_TRUE(token.has_value());
    const auto payload = submit_payload(*token, device_identity(device_));
    ASSERT_NE(payload.payload, nullptr);
    ASSERT_TRUE(
        device_.wait_on_submit(payload.payload->token, std::chrono::seconds(5)).has_value());

    auto* concrete = static_cast<HolovizRenderBackend*>(backend_.get());
    out_pixels.resize(static_cast<size_t>(kSize) * kSize * 4);
    ASSERT_TRUE(device_
                    .download_from_image(concrete->headless_target(0)->get(),
                                         0,
                                         std::as_writable_bytes(std::span(out_pixels)),
                                         static_cast<size_t>(kSize) * 4)
                    .has_value());
  }

  // Expect the 4 palette bands in columns [x_begin, x_end) and black (the clear) elsewhere.
  static void expect_bands(const std::vector<uint8_t>& pixels,
                           const std::array<float, kLutSize * 4>& palette, uint32_t x_begin = 0,
                           uint32_t x_end = kSize) {
    size_t wrong = 0;
    for (uint32_t y = 0; y < kSize && wrong < 8; ++y) {
      const uint32_t band = y / (kSize / kLutSize);
      for (uint32_t x = 0; x < kSize; ++x) {
        if (x < x_begin || x >= x_end) {
          const size_t i = (static_cast<size_t>(y) * kSize + x) * 4;
          if (pixels[i] > 1 || pixels[i + 1] > 1 || pixels[i + 2] > 1) {
            ++wrong;
            ADD_FAILURE() << "pixel (" << x << "," << y << ") outside the view is not black";
            break;
          }
          continue;
        }
        const size_t i = (static_cast<size_t>(y) * kSize + x) * 4;
        for (uint32_t c = 0; c < 3; ++c) {
          const auto expected = std::lround(palette[band * 4 + c] * 255.0F);
          if (std::abs(int{pixels[i + c]} - expected) > 1) {
            ++wrong;
            ADD_FAILURE() << "pixel (" << x << "," << y << ") channel " << c << ": got "
                          << int{pixels[i + c]} << " want " << expected;
            break;
          }
        }
      }
    }
    EXPECT_EQ(wrong, 0u);
  }

  holoviz::Device device_;
  std::unique_ptr<RenderBackend> backend_;
  CUdeviceptr mask_ptr_ = 0;
};

class HolovizBackendLutOpacityTest : public HolovizBackendLutTest {
 protected:
  [[nodiscard]] LUTLayerDesc layer_desc() const override {
    return LUTLayerDesc{.max_width = kSize,
                        .max_height = kSize,
                        .color_lut = std::vector<std::array<float, 4>>(kLutSize),
                        .opacity = 0.5F};
  }
};

TEST_F(HolovizBackendLutOpacityTest, LayerOpacityScalesPaletteAlpha) {
  // Opaque palette entries at layer opacity 0.5 over the opaque black clear compose to half
  // of each entry's color.
  std::vector<uint8_t> pixels;
  ASSERT_NO_FATAL_FAILURE(render(kPalette, pixels));
  std::array<float, kLutSize * 4> halved = kPalette;
  for (size_t i = 0; i < halved.size(); ++i) {
    if (i % 4 != 3) {
      halved[i] *= 0.5F;
    }
  }
  expect_bands(pixels, halved);
}

TEST_F(HolovizBackendLutTest, IndexBandsColorizeToExactPaletteEntries) {
  std::vector<uint8_t> pixels;
  ASSERT_NO_FATAL_FAILURE(render(kPalette, pixels));
  expect_bands(pixels, kPalette);
}

TEST_F(HolovizBackendLutTest, EmptyLutKeepsThePreviousPaletteAcrossSlots) {
  std::vector<uint8_t> pixels;
  ASSERT_NO_FATAL_FAILURE(render(kPalette, pixels));

  // Several palette-less frames (cycling both frame slots): the original palette must hold.
  for (int i = 0; i < 3; ++i) {
    ASSERT_NO_FATAL_FAILURE(render({}, pixels));
  }
  expect_bands(pixels, kPalette);

  // A new palette replaces it.
  constexpr std::array<float, kLutSize * 4> kInverted = {{
      1.0F,
      1.0F,
      0.0F,
      1.0F,
      0.0F,
      0.0F,
      1.0F,
      1.0F,
      0.0F,
      1.0F,
      0.0F,
      1.0F,
      1.0F,
      0.0F,
      0.0F,
      1.0F,
  }};
  ASSERT_NO_FATAL_FAILURE(render(kInverted, pixels));
  expect_bands(pixels, kInverted);
}

TEST_F(HolovizBackendLutTest, BackloggedProducerStreamDoesNotCorruptEarlierPalette) {
  // Deterministic reproduction of the shared-staging race: frame 0's palette HtoD copy is
  // queued on the backend stream behind a producer-stream event that a host function holds
  // back for ~150 ms; frame 1 stages its (different) palette immediately afterwards. With
  // per-slot staging, frame 0 must still render its own palette; with shared staging,
  // frame 1's memcpy overwrites the block before frame 0's copy executes.
  CUstream producer = nullptr;
  ASSERT_EQ(cuStreamCreate(&producer, CU_STREAM_DEFAULT), CUDA_SUCCESS);
  const CUhostFn sleep_fn = [](void*) {
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
  };
  ASSERT_EQ(cuLaunchHostFunc(producer, sleep_fn, nullptr), CUDA_SUCCESS);

  constexpr std::array<float, kLutSize * 4> kOtherPalette = {{
      1.0F,
      0.0F,
      1.0F,
      1.0F,  // 0: magenta
      0.0F,
      1.0F,
      1.0F,
      1.0F,  // 1: cyan
      1.0F,
      1.0F,
      1.0F,
      1.0F,  // 2: white
      0.0F,
      0.0F,
      0.0F,
      1.0F,  // 3: black
  }};

  std::array<SyncToken, 2> tokens{};
  const std::array<std::span<const float>, 2> palettes = {{kPalette, kOtherPalette}};
  const std::array<CUstream, 2> streams = {{producer, nullptr}};
  for (uint32_t slot = 0; slot < 2; ++slot) {
    auto cmds = backend_->begin_frame(AcquireToken{}, slot);
    ASSERT_TRUE(cmds.has_value()) << cmds.error().message;
    const LutFrameData frame{kSize, kSize, {mask_ptr_, kSize}, streams[slot], palettes[slot]};
    RenderList list;
    list.layers.push_back(LayerFrame{0, &frame});
    ASSERT_TRUE(backend_->record(*cmds, list, CompositeSpec{}).has_value());
    auto token = backend_->submit(*cmds, SubmitContext{slot});
    ASSERT_TRUE(token.has_value()) << token.error().message;
    tokens[slot] = *token;
  }

  auto* concrete = static_cast<HolovizRenderBackend*>(backend_.get());
  const auto payload_0 = submit_payload(tokens[0], device_identity(device_));
  ASSERT_NE(payload_0.payload, nullptr);
  ASSERT_TRUE(
      device_.wait_on_submit(payload_0.payload->token, std::chrono::seconds(5)).has_value());
  const auto payload_1 = submit_payload(tokens[1], device_identity(device_));
  ASSERT_NE(payload_1.payload, nullptr);
  ASSERT_TRUE(
      device_.wait_on_submit(payload_1.payload->token, std::chrono::seconds(5)).has_value());

  std::vector<uint8_t> pixels(static_cast<size_t>(kSize) * kSize * 4);
  ASSERT_TRUE(device_
                  .download_from_image(concrete->headless_target(0)->get(),
                                       0,
                                       std::as_writable_bytes(std::span(pixels)),
                                       static_cast<size_t>(kSize) * 4)
                  .has_value());
  expect_bands(pixels, kPalette);

  ASSERT_TRUE(device_
                  .download_from_image(concrete->headless_target(1)->get(),
                                       0,
                                       std::as_writable_bytes(std::span(pixels)),
                                       static_cast<size_t>(kSize) * 4)
                  .has_value());
  expect_bands(pixels, kOtherPalette);

  ASSERT_EQ(cuStreamSynchronize(producer), CUDA_SUCCESS);
  ASSERT_EQ(cuStreamDestroy(producer), CUDA_SUCCESS);
}

// One band mask of element type T: band b (rows y in [b * 16, b * 16 + 16)) holds value(b).
template <typename T, typename Value>
CUdeviceptr upload_band_mask(Value value) {
  std::vector<T> mask(static_cast<size_t>(kSize) * kSize);
  for (uint32_t y = 0; y < kSize; ++y) {
    for (uint32_t x = 0; x < kSize; ++x) {
      mask[static_cast<size_t>(y) * kSize + x] = static_cast<T>(value(y / (kSize / kLutSize)));
    }
  }
  CUdeviceptr ptr = 0;
  if (cuMemAlloc(&ptr, mask.size() * sizeof(T)) != CUDA_SUCCESS ||
      cuMemcpyHtoD(ptr, mask.data(), mask.size() * sizeof(T)) != CUDA_SUCCESS) {
    ADD_FAILURE() << "mask upload failed";
  }
  return ptr;
}

// Every HSDK 4 index element type selects the same palette entries: integers are indices and
// float32 values are rounded down.
TEST_F(HolovizBackendLutTest, EveryIndexTypeSelectsThePaletteEntryOfItsValue) {
  struct Case {
    LutIndexType type;
    uint32_t bytes;
    CUdeviceptr mask;
  };
  const auto band = [](uint32_t b) { return b; };
  const std::array<Case, 7> cases{{
      {LutIndexType::kUint8, 1, upload_band_mask<uint8_t>(band)},
      {LutIndexType::kUint16, 2, upload_band_mask<uint16_t>(band)},
      {LutIndexType::kUint32, 4, upload_band_mask<uint32_t>(band)},
      {LutIndexType::kInt8, 1, upload_band_mask<int8_t>(band)},
      {LutIndexType::kInt16, 2, upload_band_mask<int16_t>(band)},
      {LutIndexType::kInt32, 4, upload_band_mask<int32_t>(band)},
      {LutIndexType::kFloat32, 4, upload_band_mask<float>([](uint32_t b) {
         return static_cast<float>(b) + 0.75F;
       })},
  }};
  std::vector<uint8_t> pixels;
  bool first = true;
  for (const Case& c : cases) {
    SCOPED_TRACE(static_cast<int>(c.type));
    const LutFrameData frame{kSize,
                             kSize,
                             {c.mask, static_cast<size_t>(kSize) * c.bytes},
                             nullptr,
                             first ? std::span<const float>(kPalette) : std::span<const float>{},
                             c.type};
    first = false;
    ASSERT_NO_FATAL_FAILURE(render_frame(frame, pixels));
    expect_bands(pixels, kPalette);
    cuMemFree(c.mask);
  }
}

// An index outside the palette is clamped: values below 0 select entry 0 and values past the
// last entry select the last entry, for signed, unsigned, and float masks.
TEST_F(HolovizBackendLutTest, OutOfRangeIndicesClampToThePaletteEnds) {
  // Bands 0 and 1 are below the palette, bands 2 and 3 are past it.
  const auto out_of_range = [](uint32_t b) { return b < 2 ? -5 - static_cast<int>(b) : 100; };
  const CUdeviceptr signed_mask = upload_band_mask<int16_t>(out_of_range);
  const CUdeviceptr float_mask =
      upload_band_mask<float>([&](uint32_t b) { return static_cast<float>(out_of_range(b)); });
  const CUdeviceptr unsigned_mask =
      upload_band_mask<uint32_t>([](uint32_t b) { return b < 2 ? 0U : 0xFFFFFFFFU; });
  std::array<float, kLutSize * 4> clamped{};
  for (uint32_t b = 0; b < kLutSize; ++b) {
    const uint32_t entry = b < 2 ? 0 : kLutSize - 1;
    std::copy_n(&kPalette[entry * 4], 4, &clamped[b * 4]);
  }
  std::vector<uint8_t> pixels;
  ASSERT_NO_FATAL_FAILURE(render_frame(
      LutFrameData{kSize, kSize, {signed_mask, kSize * 2}, nullptr, kPalette, LutIndexType::kInt16},
      pixels));
  expect_bands(pixels, clamped);
  ASSERT_NO_FATAL_FAILURE(render_frame(
      LutFrameData{kSize, kSize, {float_mask, kSize * 4}, nullptr, {}, LutIndexType::kFloat32},
      pixels));
  expect_bands(pixels, clamped);
  ASSERT_NO_FATAL_FAILURE(render_frame(
      LutFrameData{kSize, kSize, {unsigned_mask, kSize * 4}, nullptr, {}, LutIndexType::kUint32},
      pixels));
  expect_bands(pixels, clamped);
  cuMemFree(signed_mask);
  cuMemFree(float_mask);
  cuMemFree(unsigned_mask);
}

// A float index is rounded down, NaN and every negative value select entry 0, and +Inf or a value
// past the range of a 32-bit index selects the last entry, without undefined narrowing.
TEST_F(HolovizBackendLutTest, FloatIndexEdgeCasesSelectTheExpectedEntry) {
  static_assert(kLutSize == 4);
  const auto expect_entries = [&](const std::array<float, kLutSize>& band_values,
                                  const std::array<uint32_t, kLutSize>& entries) {
    const CUdeviceptr mask = upload_band_mask<float>([&](uint32_t b) { return band_values[b]; });
    std::array<float, kLutSize * 4> expected{};
    for (uint32_t b = 0; b < kLutSize; ++b) {
      std::copy_n(&kPalette[entries[b] * 4], 4, &expected[b * 4]);
    }
    std::vector<uint8_t> pixels;
    ASSERT_NO_FATAL_FAILURE(render_frame(
        LutFrameData{kSize, kSize, {mask, kSize * 4}, nullptr, kPalette, LutIndexType::kFloat32},
        pixels));
    expect_bands(pixels, expected);
    cuMemFree(mask);
  };
  expect_entries({std::numeric_limits<float>::quiet_NaN(),
                  -0.5F,
                  std::numeric_limits<float>::infinity(),
                  3.0e9F},
                 {0, 0, 3, 3});
  expect_entries({2.7F, 1.999F, -0.0F, -std::numeric_limits<float>::infinity()}, {2, 1, 0, 0});
}

// A layer that declares color_lut draws with it from the first frame, so no frame needs to carry
// a palette; the declared view places the layer in the right half of the framebuffer.
class HolovizBackendLutDeclaredTest : public HolovizBackendLutTest {
 protected:
  [[nodiscard]] LUTLayerDesc layer_desc() const override {
    LUTLayerDesc desc{.max_width = kSize, .max_height = kSize};
    for (uint32_t i = 0; i < kLutSize; ++i) {
      desc.color_lut.push_back(
          {kPalette[i * 4], kPalette[i * 4 + 1], kPalette[i * 4 + 2], kPalette[i * 4 + 3]});
    }
    desc.view = ViewTransform{.offset_x = 0.5F, .scale_x = 0.5F};
    return desc;
  }
};

TEST_F(HolovizBackendLutDeclaredTest, DeclaredPaletteAndViewNeedNoFramePalette) {
  std::vector<uint8_t> pixels;
  for (int i = 0; i < 3; ++i) {  // cycle both frame slots
    ASSERT_NO_FATAL_FAILURE(render({}, pixels));
    expect_bands(pixels, kPalette, kSize / 2, kSize);
  }
}

// A layer that declares only a capacity has no table at first and draws nothing. A frame may
// then bring a table of any size up to the capacity, and a later frame a table of another size.
class HolovizBackendLutCapacityTest : public HolovizBackendLutTest {
 protected:
  [[nodiscard]] LUTLayerDesc layer_desc() const override {
    return LUTLayerDesc{.lut_size = 2 * kLutSize, .max_width = kSize, .max_height = kSize};
  }
};

TEST_F(HolovizBackendLutCapacityTest, DrawsNothingUntilAFrameBringsATable) {
  std::vector<uint8_t> pixels;
  for (int i = 0; i < 3; ++i) {  // cycle both frame slots
    ASSERT_NO_FATAL_FAILURE(render({}, pixels));
    expect_bands(pixels, kPalette, 0, 0);  // every pixel is the clear color
  }
  // A table smaller than the capacity.
  ASSERT_NO_FATAL_FAILURE(render(kPalette, pixels));
  expect_bands(pixels, kPalette);
  // The table stays for frames that bring none, on every frame slot.
  for (int i = 0; i < 3; ++i) {
    ASSERT_NO_FATAL_FAILURE(render({}, pixels));
    expect_bands(pixels, kPalette);
  }
}

TEST_F(HolovizBackendLutCapacityTest, AFrameMayChangeTheTableSize) {
  std::vector<uint8_t> pixels;
  ASSERT_NO_FATAL_FAILURE(render(kPalette, pixels));
  expect_bands(pixels, kPalette);
  // Two entries: an index past the end of the table selects its last entry.
  const std::span<const float> two_entries{kPalette.data(), 8};
  std::array<float, kLutSize * 4> clamped = kPalette;
  for (uint32_t band = 2; band < kLutSize; ++band) {
    std::copy_n(kPalette.begin() + 4, 4, clamped.begin() + band * 4);
  }
  for (int i = 0; i < 3; ++i) {
    ASSERT_NO_FATAL_FAILURE(render(i == 0 ? two_entries : std::span<const float>{}, pixels));
    expect_bands(pixels, clamped);
  }
}

TEST_F(HolovizBackendLutCapacityTest, RejectsATableLargerThanTheCapacity) {
  const std::vector<float> oversized((2 * kLutSize + 1) * 4, 0.5F);
  auto cmds = backend_->begin_frame(AcquireToken{}, 0);
  ASSERT_TRUE(cmds.has_value()) << cmds.error().message;
  const LutFrameData frame{kSize, kSize, {mask_ptr_, kSize}, nullptr, oversized};
  RenderList list;
  list.layers.push_back(LayerFrame{0, &frame});
  const auto recorded = backend_->record(*cmds, list, CompositeSpec{});
  ASSERT_FALSE(recorded.has_value());
  EXPECT_EQ(recorded.error().code, ErrorCode::kInvalidArgument);
}

// allocate() rejects a layer with no capacity, a palette larger than the capacity or
// kMaxLUTSize, and a palette whose values leave [0, 1].
TEST(HolovizBackendLutAllocationTest, RejectsMalformedPalettesAndSizes) {
  holoviz::Device device = try_create_device();
  if (!device) {
    HOLOVIZ_ENV_SKIP() << "no usable rendering device/adapter.";
  }
  const auto context = device.cuda_context();
  ASSERT_TRUE(context.has_value());
  ASSERT_EQ(cuCtxSetCurrent(*context), CUDA_SUCCESS);
  const auto rejects = [&](const LUTLayerDesc& desc) {
    auto backend = create_holoviz_render_backend(device, {});
    EXPECT_TRUE(backend.has_value());
    LayerStack bundle;
    bundle.add_lut_layer("mask", desc);
    RenderConfig config;
    config.headless = true;
    config.headless_width = kSize;
    config.headless_height = kSize;
    const auto allocated = (*backend)->allocate(bundle, config);
    EXPECT_FALSE(allocated.has_value());
    if (!allocated) {
      EXPECT_EQ(allocated.error().code, ErrorCode::kInvalidArgument);
    }
  };
  rejects(LUTLayerDesc{.max_width = kSize, .max_height = kSize});
  LUTLayerDesc bad_value{.max_width = kSize, .max_height = kSize};
  bad_value.color_lut = {{0.0F, 0.0F, 0.0F, 1.0F}, {0.0F, 1.5F, 0.0F, 1.0F}};
  rejects(bad_value);
  rejects(LUTLayerDesc{.max_width = kSize,
                       .max_height = kSize,
                       .color_lut = std::vector<std::array<float, 4>>(kMaxLUTSize + 1)});
  rejects(LUTLayerDesc{.lut_size = kMaxLUTSize + 1, .max_width = kSize, .max_height = kSize});
  rejects(LUTLayerDesc{.lut_size = 2,
                       .max_width = kSize,
                       .max_height = kSize,
                       .color_lut = std::vector<std::array<float, 4>>(3)});
  ASSERT_TRUE(device.destroy(std::chrono::seconds(5)).has_value());
}

}  // namespace
}  // namespace holoscan::visualization::backends
