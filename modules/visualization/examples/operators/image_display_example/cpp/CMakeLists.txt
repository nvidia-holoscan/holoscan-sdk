# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 4.0)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND "$ENV{CUDAARCHS}" STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

project(holoscan_image_display_example LANGUAGES CXX CUDA)

if(PROJECT_IS_TOP_LEVEL)
    include("${CMAKE_CURRENT_LIST_DIR}/CMakeLists.min.txt")
    return()
endif()

add_executable(image_display_example
    image_display_example.cpp
    cycling_source.cu
)
target_compile_features(image_display_example PRIVATE cxx_std_20 cuda_std_20)
target_link_libraries(image_display_example
    PRIVATE
        CUDA::cudart
        holoscan::core
        holoscan::sensor_io
        holoscan::visualization::holoviz
        holoscan::visualization::op_direct_display
        holoscan::visualization::op_fullscreen_window_display
        holoscan::visualization::op_imgui
        holoscan::visualization::op_window_display
        Threads::Threads
)
holoviz_copy_runtime_dlls(image_display_example)
holoscan_configure_example_install(image_display_example
    RUNTIME_DESTINATION "${HOLOVIZ_EXAMPLES_INSTALL_DIR}/operators/image_display_example/cpp"
)

# The rendering run acquires a display for exclusive scanout, so it has no CTest entry. Argument
# validation happens before any CUDA, graph, or display work, so malformed inputs are checked on
# any host: each case must be rejected with a diagnostic naming the option.
if(HOLOSCAN_BUILD_TESTS AND BUILD_TESTING)
    # option:value pairs; ':' keeps each pair one list element (';' would flatten the list).
    set(_image_display_bad_args
        present-mode:vsync
        present-mode:FIFO
        seconds:abc
        seconds:-1
        phase-seconds:0
        phase-seconds:abc
        fps:0
        fps:1001
        device:-1
        width:abc
        height:-1
        hz:60.5
    )
    set(_image_display_case 0)
    foreach(_image_display_bad IN LISTS _image_display_bad_args)
        string(REPLACE ":" ";" _image_display_pair "${_image_display_bad}")
        list(GET _image_display_pair 0 _image_display_option)
        list(GET _image_display_pair 1 _image_display_value)
        math(EXPR _image_display_case "${_image_display_case} + 1")
        string(REPLACE "-" "_" _image_display_id "${_image_display_option}")
        set(_image_display_test
            EXAMPLE_IMAGE_DISPLAY_ARGS.rejects_${_image_display_id}_${_image_display_case})
        add_test(NAME ${_image_display_test}
            COMMAND image_display_example --${_image_display_option} ${_image_display_value})
        set_tests_properties(${_image_display_test}
            PROPERTIES
                PASS_REGULAR_EXPRESSION
                    "invalid --${_image_display_option} value: '${_image_display_value}'"
                LABELS "examples;visualization"
                TIMEOUT 30)
    endforeach()
    unset(_image_display_bad_args)
    unset(_image_display_bad)
    unset(_image_display_pair)
    unset(_image_display_case)
    unset(_image_display_option)
    unset(_image_display_value)
    unset(_image_display_id)
    unset(_image_display_test)

    # Option combinations the example refuses, with the diagnostic each must print.
    add_test(NAME EXAMPLE_IMAGE_DISPLAY_ARGS.rejects_fullscreen_with_display
        COMMAND image_display_example --fullscreen --display DP-2)
    add_test(NAME EXAMPLE_IMAGE_DISPLAY_ARGS.rejects_fullscreen_width_without_height
        COMMAND image_display_example --fullscreen DP-2 --width 1920)
    set_tests_properties(EXAMPLE_IMAGE_DISPLAY_ARGS.rejects_fullscreen_with_display
        PROPERTIES PASS_REGULAR_EXPRESSION "cannot be combined with --display"
            LABELS "examples;visualization" TIMEOUT 30)
    set_tests_properties(EXAMPLE_IMAGE_DISPLAY_ARGS.rejects_fullscreen_width_without_height
        PROPERTIES PASS_REGULAR_EXPRESSION "needs both --width and --height"
            LABELS "examples;visualization" TIMEOUT 30)
    holoscan_require_example_contract_evidence()
endif()

install(TARGETS image_display_example
    RUNTIME DESTINATION "${HOLOVIZ_EXAMPLES_INSTALL_DIR}/operators/image_display_example/cpp"
    COMPONENT ${HOLOSCAN_VISUALIZATION_EXAMPLES_INSTALL_COMPONENT}
)
