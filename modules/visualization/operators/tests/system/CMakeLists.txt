# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Operator-level HolovizOp tests that link the operator DSO like an application does (never the
# backend object library, so there is exactly one copy of HoloViz in the process). They need
# Holoscan Core, so they only exist in the SDK build.
function(holoviz_operator_add_system_test target_name)
    add_executable(${target_name} ${ARGN})
    if(COMMAND holoscan_apply_test_optimization)
        holoscan_apply_test_optimization(${target_name})
    endif()
    target_compile_features(${target_name} PRIVATE cxx_std_20)
    target_link_libraries(${target_name}
        PRIVATE
            holoscan::core
            holoscan::visualization::op_holoviz
            GTest::gtest
    )
    holoviz_copy_runtime_dlls(${target_name})
    add_dependencies(holoscan_visualization_test ${target_name})
    add_test(NAME ${target_name} COMMAND ${target_name})
    set_tests_properties(${target_name} PROPERTIES
        ENVIRONMENT "HOLOVIZ_VALIDATION=1"
        LABELS "holoviz;visualization"
        SKIP_RETURN_CODE 77
    )
endfunction()

# An operator library from holoscan_visualization_add_operator_library(), tested on its own: the
# test links holoscan::core and holoscan::visualization::op_<name> only (plus LINKS), so it fails
# if the library needs HolovizOp's. Shared test helpers live in operators/tests/.
function(holoviz_operator_add_standalone_system_test target_name source)
    cmake_parse_arguments(PARSE_ARGV 2 arg "" "OPERATOR" "LINKS")
    add_executable(${target_name} ${source})
    if(COMMAND holoscan_apply_test_optimization)
        holoscan_apply_test_optimization(${target_name})
    endif()
    target_compile_features(${target_name} PRIVATE cxx_std_20)
    target_include_directories(${target_name} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/..")
    target_link_libraries(${target_name}
        PRIVATE
            holoscan::core
            holoscan::visualization::op_${arg_OPERATOR}
            ${arg_LINKS}
            GTest::gtest
    )
    holoviz_copy_runtime_dlls(${target_name})
    add_dependencies(holoscan_visualization_test ${target_name})
    add_test(NAME ${target_name} COMMAND ${target_name})
    set_tests_properties(${target_name} PROPERTIES
        ENVIRONMENT "HOLOVIZ_VALIDATION=1"
        LABELS "${arg_OPERATOR};visualization"
        SKIP_RETURN_CODE 77
    )
endfunction()

# start() sink dispatch without a Graph: unsupported sinks fail before any GPU resource exists.
holoviz_operator_add_system_test(holoviz_test_holoviz_op_sinks test_holoviz_op_sinks.cpp)
# The temporal contract as compiled (LayerTrigger -> OnEach, ClockTrigger -> OnClock) and the
# constructor's trigger validation; compile-only, no window or GPU.
holoviz_operator_add_system_test(holoviz_test_holoviz_op_contract test_holoviz_op_contract.cpp)
# HolovizOp's CUDA sink end to end: captured frames on the output port, pixel preservation, and a
# two-operator chain. Needs a CUDA device (skips otherwise), no window.
holoviz_operator_add_system_test(holoviz_test_holoviz_op_cuda_sink test_holoviz_op_cuda_sink.cpp)
target_link_libraries(holoviz_test_holoviz_op_cuda_sink
    PRIVATE CUDA::cuda_driver holoscan::visualization::holoviz)

# DirectDisplayOp without rendering on its own DSO (HolovizOp's library is not linked):
# construction, the compiled contract, the registry row, and start()'s fail-fast display
# resolution. No display, window system, or GPU needed.
holoviz_operator_add_standalone_system_test(holoviz_test_direct_display_op
    test_direct_display_op.cpp OPERATOR direct_display)

# WindowDisplayOp without rendering on its own DSO (HolovizOp's library is not linked):
# construction, the compiled contract, and the registry row. No window system or GPU needed.
holoviz_operator_add_standalone_system_test(holoviz_test_window_display_op
    test_window_display_op.cpp OPERATOR window_display)

# FullscreenWindowDisplayOp without rendering on its own DSO (HolovizOp's library is not linked):
# construction, the compiled contract, and the registry row. No window system or GPU needed.
holoviz_operator_add_standalone_system_test(holoviz_test_fullscreen_window_display_op
    test_fullscreen_window_display_op.cpp OPERATOR fullscreen_window_display)

# ImGuiOp without rendering on its own DSO (HolovizOp's library is not linked): construction and
# the compiled contract. No window system or GPU needed.
holoviz_operator_add_standalone_system_test(holoviz_test_imgui_op test_imgui_op.cpp
    OPERATOR imgui)

# CompositorOp end to end on its own DSO (no HoloViz in the process): constructor validation, the
# compiled contract, pixel-exact composition over several layer counts, and a failing size
# mismatch. The graph tests need a CUDA device (skip otherwise), no window.
holoviz_operator_add_standalone_system_test(holoviz_test_compositor_op test_compositor_op.cpp
    OPERATOR compositor LINKS CUDA::cudart)

# Shared presenter input contracts, through all four production operators and from CompositorOp;
# no rendering.
holoviz_operator_add_standalone_system_test(holoviz_test_display_op_contract
    test_display_op_contract.cpp OPERATOR direct_display
    LINKS holoscan::visualization::op_window_display
        holoscan::visualization::op_fullscreen_window_display
        holoscan::visualization::op_imgui
        holoscan::visualization::op_compositor)
