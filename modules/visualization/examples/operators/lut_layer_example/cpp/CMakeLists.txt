# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 4.0)

project(holoscan_lut_layer_example LANGUAGES CXX)

if(PROJECT_IS_TOP_LEVEL)
    include("${CMAKE_CURRENT_LIST_DIR}/CMakeLists.min.txt")
    return()
endif()

add_executable(lut_layer_example lut_layer_example.cpp)
target_compile_features(lut_layer_example PRIVATE cxx_std_20)
target_link_libraries(lut_layer_example
    PRIVATE
        CUDA::cudart
        holoscan::core
        holoscan::sensor_io
        holoscan::visualization::op_holoviz
        Threads::Threads
)
holoviz_copy_runtime_dlls(lut_layer_example)
holoscan_configure_example_install(lut_layer_example
    RUNTIME_DESTINATION "${HOLOVIZ_EXAMPLES_INSTALL_DIR}/operators/lut_layer_example/cpp"
)

# The rendering run opens a HoloViz window and needs a display, so it has no CTest entry. Argument
# validation happens before any CUDA, graph, or window work, so malformed inputs are checked on any
# host: each case must be rejected with a diagnostic naming the option.
if(HOLOSCAN_BUILD_TESTS AND BUILD_TESTING)
    # option:value pairs; ':' keeps each pair one list element (';' would flatten the list).
    set(_lut_layer_bad_args
        seconds:abc
        seconds:-1
        fps:0
        fps:1001
        opacity:abc
        opacity:-0.5
        opacity:1.5
        device:abc
        device:-1
    )
    set(_lut_layer_case 0)
    foreach(_lut_layer_bad IN LISTS _lut_layer_bad_args)
        string(REPLACE ":" ";" _lut_layer_pair "${_lut_layer_bad}")
        list(GET _lut_layer_pair 0 _lut_layer_option)
        list(GET _lut_layer_pair 1 _lut_layer_value)
        math(EXPR _lut_layer_case "${_lut_layer_case} + 1")
        set(_lut_layer_test EXAMPLE_LUT_LAYER_ARGS.rejects_${_lut_layer_option}_${_lut_layer_case})
        add_test(NAME ${_lut_layer_test}
            COMMAND lut_layer_example --${_lut_layer_option} ${_lut_layer_value})
        set_tests_properties(${_lut_layer_test}
            PROPERTIES
                PASS_REGULAR_EXPRESSION "invalid --${_lut_layer_option} value: '${_lut_layer_value}'"
                LABELS "examples;visualization"
                TIMEOUT 30)
    endforeach()
    unset(_lut_layer_bad_args)
    unset(_lut_layer_bad)
    unset(_lut_layer_pair)
    unset(_lut_layer_case)
    unset(_lut_layer_option)
    unset(_lut_layer_value)
    unset(_lut_layer_test)
endif()

install(TARGETS lut_layer_example
    RUNTIME DESTINATION "${HOLOVIZ_EXAMPLES_INSTALL_DIR}/operators/lut_layer_example/cpp"
    COMPONENT ${HOLOSCAN_VISUALIZATION_EXAMPLES_INSTALL_COMPONENT}
)
