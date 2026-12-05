// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <utility>
#include <variant>

#include <gtest/gtest.h>

#include <holoscan/visualization/holoviz_op.hpp>

namespace holoscan::visualization {

// Walks the declaration model against a reference app shape (endoscopy: one video layer +
// one geometry overlay layer).
TEST(LayerStackTest, DeclaresEndoscopyReferenceShape) {
  LayerStack stack;

  stack.add_image_layer("video_in",
                        ImageLayerDesc{ImageFormat::kNV12,
                                       1920,
                                       1080,
                                       ColorSpace::kPassThrough,
                                       YUVModelConversion::kBT709,
                                       YUVRange::kLimited,
                                       std::nullopt});
  stack.add_geometry_layer("detections",
                           GeometryLayerDesc{{GeometryTopology::kRectangleList}, 256, 1.0f});

  ASSERT_EQ(stack.layers().size(), 2u);

  const auto& video = stack.layers()[0];
  EXPECT_EQ(video.port_name, "video_in");
  ASSERT_TRUE(std::holds_alternative<ImageLayerDesc>(video.desc));
  EXPECT_EQ(std::get<ImageLayerDesc>(video.desc).max_width, 1920u);
  EXPECT_EQ(std::get<ImageLayerDesc>(video.desc).max_height, 1080u);

  const auto& detections = stack.layers()[1];
  ASSERT_TRUE(std::holds_alternative<GeometryLayerDesc>(detections.desc));
  EXPECT_EQ(std::get<GeometryLayerDesc>(detections.desc).max_primitives, 256u);
}

TEST(LayerStackTest, PreservesDeclarationOrderAsDefaultCompositeOrder) {
  LayerStack stack;
  stack.add_text_layer("label", TextLayerDesc{64});
  stack.add_lut_layer("mask_lut", LUTLayerDesc{});

  ASSERT_EQ(stack.layers().size(), 2u);
  EXPECT_TRUE(std::holds_alternative<TextLayerDesc>(stack.layers()[0].desc));
  EXPECT_TRUE(std::holds_alternative<LUTLayerDesc>(stack.layers()[1].desc));
}

// Each add_*_layer call returns a typed handle: image layers an ImageLayerHandle, every other
// kind a TensorLayerHandle. Handles carry the declared index and a process-unique identity of
// the declaration.
TEST(LayerStackTest, AddLayerReturnsTypedHandlesInDeclarationOrder) {
  LayerStack stack;
  const ImageLayerHandle video = stack.add_image_layer(
      "video",
      ImageLayerDesc{.format = ImageFormat::kR8G8B8A8Unorm, .max_width = 8, .max_height = 8});
  const TensorLayerHandle boxes = stack.add_geometry_layer(
      "boxes", GeometryLayerDesc{.topologies = {GeometryTopology::kLineList}, .max_primitives = 4});
  const TensorLayerHandle labels = stack.add_text_layer("labels", TextLayerDesc{16});
  const TensorLayerHandle mask = stack.add_lut_layer("mask", LUTLayerDesc{});

  EXPECT_EQ(video.index(), 0U);
  EXPECT_EQ(boxes.index(), 1U);
  EXPECT_EQ(labels.index(), 2U);
  EXPECT_EQ(mask.index(), 3U);
  EXPECT_EQ(boxes, TensorLayerHandle{boxes});
  EXPECT_NE(boxes, labels);
  // A default handle names no declaration, so it equals no declared handle, not even one at
  // index 0.
  EXPECT_EQ(ImageLayerHandle{}.index(), 0U);
  EXPECT_NE(ImageLayerHandle{}, video);
}

// Copies keep the identity of each declaration, so handles taken before the copy (for example
// before Graph::op captures the stack) still resolve against the copy.
TEST(LayerStackTest, CopiesKeepDeclarationIdentity) {
  LayerStack first;
  const ImageLayerHandle video = first.add_image_layer(
      "video", ImageLayerDesc{.format = ImageFormat::kR8Unorm, .max_width = 8, .max_height = 8});
  const LayerStack copy = first;
  const LayerStack moved = std::move(first);
  EXPECT_EQ(copy.find_image_layer("video"), video);
  EXPECT_EQ(moved.find_image_layer("video"), video);
}

// Two copies that diverge after a common prefix share the prefix's identities but give the
// layers declared after the copy different identities, even at the same index and of the same
// kind. Separately built stacks never share an identity.
TEST(LayerStackTest, DivergedCopiesAndDistinctStacksDoNotShareIdentity) {
  LayerStack left;
  const ImageLayerHandle video = left.add_image_layer(
      "video", ImageLayerDesc{.format = ImageFormat::kR8Unorm, .max_width = 8, .max_height = 8});
  LayerStack right = left;
  const TensorLayerHandle left_text = left.add_text_layer("text", TextLayerDesc{16});
  const TensorLayerHandle right_text = right.add_text_layer("text", TextLayerDesc{16});

  EXPECT_EQ(right.find_image_layer("video"), video);  // shared prefix
  EXPECT_EQ(left_text.index(), right_text.index());
  EXPECT_NE(left_text, right_text);

  LayerStack other;
  const ImageLayerHandle other_video = other.add_image_layer(
      "video", ImageLayerDesc{.format = ImageFormat::kR8Unorm, .max_width = 8, .max_height = 8});
  EXPECT_EQ(other_video.index(), video.index());
  EXPECT_NE(other_video, video);
}

// Reusing a moved-from stack declares new layers with new identities, so a handle from the
// reused stack never matches the layer the moved-to stack holds at that index.
TEST(LayerStackTest, MovedFromStackReuseMintsNewIdentities) {
  LayerStack source;
  const ImageLayerHandle first = source.add_image_layer(
      "video", ImageLayerDesc{.format = ImageFormat::kR8Unorm, .max_width = 8, .max_height = 8});
  const LayerStack destination = std::move(source);
  source = LayerStack{};
  const ImageLayerHandle reused = source.add_image_layer(
      "video", ImageLayerDesc{.format = ImageFormat::kR8Unorm, .max_width = 8, .max_height = 8});
  EXPECT_EQ(reused.index(), first.index());
  EXPECT_NE(reused, first);
  EXPECT_EQ(destination.find_image_layer("video"), first);
}

// The finders are the non-terminating way to resolve a name: a hit yields the handle of the
// first layer of that kind with the name, and a miss or a wrong-kind name yields nullopt.
TEST(LayerStackTest, FindersResolveNamesByKindWithoutTerminating) {
  LayerStack stack;
  const ImageLayerHandle video = stack.add_image_layer(
      "video", ImageLayerDesc{.format = ImageFormat::kR8Unorm, .max_width = 8, .max_height = 8});
  const TensorLayerHandle overlay = stack.add_geometry_layer(
      "overlay",
      GeometryLayerDesc{.topologies = {GeometryTopology::kLineList}, .max_primitives = 4});

  EXPECT_EQ(stack.find_image_layer("video"), video);
  EXPECT_EQ(stack.find_tensor_layer("overlay"), overlay);
  EXPECT_EQ(stack.find_image_layer("overlay"), std::nullopt);  // wrong kind
  EXPECT_EQ(stack.find_tensor_layer("video"), std::nullopt);   // wrong kind
  EXPECT_EQ(stack.find_image_layer("missing"), std::nullopt);
  EXPECT_EQ(stack.find_tensor_layer(""), std::nullopt);
  EXPECT_EQ(LayerStack{}.find_image_layer("video"), std::nullopt);
}

// The text layer's row header is a wire format: its size and field offsets are the contract a
// producer packs against, independent of the compiler laying it out.
TEST(TextRunHeaderTest, IsSixteenPackedBytesInWireOrder) {
  static_assert(kTextRunHeaderBytes == 16U);
  EXPECT_EQ(sizeof(TextRunHeader), 16U);
  EXPECT_EQ(offsetof(TextRunHeader, x), 0U);
  EXPECT_EQ(offsetof(TextRunHeader, y), 4U);
  EXPECT_EQ(offsetof(TextRunHeader, size_px), 8U);
  EXPECT_EQ(offsetof(TextRunHeader, color), 12U);

  const TextRunHeader header{.x = 0.25f, .y = 0.5f, .size_px = 24.0f, .color = 0xFF00D4FFu};
  std::array<unsigned char, 16> bytes{};
  std::memcpy(bytes.data(), &header, sizeof(bytes));
  TextRunHeader round_trip{};
  std::memcpy(&round_trip, bytes.data(), sizeof(round_trip));
  EXPECT_EQ(round_trip.x, 0.25f);
  EXPECT_EQ(round_trip.y, 0.5f);
  EXPECT_EQ(round_trip.size_px, 24.0f);
  EXPECT_EQ(round_trip.color, 0xFF00D4FFu);
  // Defaults: white, 16 px, top-left origin.
  const TextRunHeader defaults{};
  EXPECT_EQ(defaults.color, 0xFFFFFFFFu);
  EXPECT_EQ(defaults.size_px, 16.0f);
}

// The position unit is a layer-level, CPU-side choice: the record bytes never change. Pixels
// are the default; the normalized [0,1] interpretation is an opt-in on the descriptor, and the
// positional form `TextLayerDesc{n}` keeps meaning "n glyphs, pixel positions".
TEST(TextLayerDescTest, PositionsArePixelsUnlessNormalizedIsRequested) {
  EXPECT_FALSE(TextLayerDesc{}.normalized_coordinates);
  const TextLayerDesc positional{64};
  EXPECT_EQ(positional.max_glyphs, 64u);
  EXPECT_FALSE(positional.normalized_coordinates);
  const TextLayerDesc normalized{.max_glyphs = 64, .normalized_coordinates = true};
  EXPECT_TRUE(normalized.normalized_coordinates);
}

}  // namespace holoscan::visualization
