# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 4.0)

# The layer source is a CUDA kernel; the module project itself is CXX-only.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

project(holoscan_compositor_example LANGUAGES CXX CUDA)

if(PROJECT_IS_TOP_LEVEL)
    include("${CMAKE_CURRENT_LIST_DIR}/CMakeLists.min.txt")
    return()
endif()

add_executable(compositor_example
    compositor_example.cpp
    layer_source.cu
)
target_compile_features(compositor_example PRIVATE cxx_std_20 cuda_std_20)
target_link_libraries(compositor_example
    PRIVATE
        CUDA::cudart
        holoscan::core
        holoscan::sensor_io
        holoscan::visualization::op_compositor
        holoscan::visualization::op_direct_display
        holoscan::visualization::op_window_display
        Threads::Threads
)
holoviz_copy_runtime_dlls(compositor_example)
holoscan_configure_example_install(compositor_example
    RUNTIME_DESTINATION "${HOLOVIZ_EXAMPLES_INSTALL_DIR}/operators/compositor_example/cpp"
)

# The windowed run needs a display, so CTest runs the --headless pipeline (a frame counter in
# place of the display operator) for a fixed frame count, plus argument validation, which happens before any
# CUDA or graph work: each malformed value must be rejected with a diagnostic naming the option.
if(HOLOSCAN_BUILD_TESTS AND BUILD_TESTING)
    foreach(_compositor_layers IN ITEMS 1 3 8)
        set(_compositor_test EXAMPLE_COMPOSITOR.headless_${_compositor_layers}_layers)
        add_test(NAME ${_compositor_test}
            COMMAND compositor_example --headless --layers ${_compositor_layers} --frames 30
                --fps 240)
        set_tests_properties(${_compositor_test}
            PROPERTIES
                PASS_REGULAR_EXPRESSION
                    "composited 30 frames of ${_compositor_layers} layers"
                LABELS "examples;visualization;compositor"
                TIMEOUT 60)
    endforeach()

    # option:value pairs; ':' keeps each pair one list element (';' would flatten the list).
    set(_compositor_bad_args
        layers:0
        layers:33
        layers:abc
        seconds:-1
        seconds:5junk
        frames:-1
        fps:0
        fps:1001
        device:-1
    )
    set(_compositor_case 0)
    foreach(_compositor_bad IN LISTS _compositor_bad_args)
        string(REPLACE ":" ";" _compositor_pair "${_compositor_bad}")
        list(GET _compositor_pair 0 _compositor_option)
        list(GET _compositor_pair 1 _compositor_value)
        math(EXPR _compositor_case "${_compositor_case} + 1")
        set(_compositor_test
            EXAMPLE_COMPOSITOR_ARGS.rejects_${_compositor_option}_${_compositor_case})
        add_test(NAME ${_compositor_test}
            COMMAND compositor_example --${_compositor_option} ${_compositor_value})
        set_tests_properties(${_compositor_test}
            PROPERTIES
                PASS_REGULAR_EXPRESSION
                    "invalid --${_compositor_option} value: '${_compositor_value}'"
                LABELS "examples;visualization;compositor"
                TIMEOUT 30)
    endforeach()
    unset(_compositor_bad_args)
    unset(_compositor_bad)
    unset(_compositor_pair)
    unset(_compositor_case)
    unset(_compositor_option)
    unset(_compositor_value)
    unset(_compositor_test)
    unset(_compositor_layers)
    holoscan_require_example_contract_evidence()
endif()

install(TARGETS compositor_example
    RUNTIME DESTINATION "${HOLOVIZ_EXAMPLES_INSTALL_DIR}/operators/compositor_example/cpp"
    COMPONENT ${HOLOSCAN_VISUALIZATION_EXAMPLES_INSTALL_COMPONENT}
)
