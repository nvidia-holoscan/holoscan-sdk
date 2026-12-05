# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

get_target_property(_vision_source vision SOURCE_DIR)
add_executable(vision_conversion_benchmark
    conversion_benchmark.cpp
)
holoscan_configure_cxx20_target(vision_conversion_benchmark PRIVATE)
target_include_directories(vision_conversion_benchmark PRIVATE "${_vision_source}/src")
target_link_libraries(vision_conversion_benchmark PRIVATE
    holoscan::vision vision_detail_objects benchmark::benchmark CUDA::cudart)
add_dependencies(holoscan-benchmark-targets vision_conversion_benchmark)
if(BUILD_TESTING)
    add_test(NAME BENCHMARK_VISION_CONVERSION
        COMMAND vision_conversion_benchmark
            --benchmark_filter=BGRA8_RGBA8/1080/GPU
            --benchmark_min_time=0.01s)
    set_tests_properties(BENCHMARK_VISION_CONVERSION PROPERTIES
        LABELS "benchmark;vision" SKIP_RETURN_CODE 77 TIMEOUT 60)
endif()
unset(_vision_source)
