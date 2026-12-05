# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Examples that use the module's Holoscan operators in a real Graph.
# They link holoscan::core and the operator libraries like an application would, never the
# HoloViz backend directly (the samples under ../core and ../text cover that).
add_subdirectory(compositor_example)
add_subdirectory(cuda_sink_example)
add_subdirectory(gray_scale_example)
add_subdirectory(holoviz_cupy_pattern)
add_subdirectory(holoviz_image_topic)
add_subdirectory(image_display_example)
add_subdirectory(image_formats)
add_subdirectory(lut_layer_example)
add_subdirectory(text_layer_example)
