# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The Python twin of ../cpp: the same LayerSource -> CompositorOp -> display graph, authored in
# Python. It imports Core's `holoscan` package and the visualization provider
# `holoscan_visualization` beside it under HOLOSCAN_PYTHON_MODULE_ROOT. A standalone module build or
# HOLOSCAN_BUILD_PYTHON=OFF leaves that root undefined, and this directory is a no-op.
if(NOT HOLOSCAN_BUILD_PYTHON OR NOT DEFINED HOLOSCAN_PYTHON_MODULE_ROOT)
    return()
endif()

set(_compositor_py_script "${CMAKE_CURRENT_SOURCE_DIR}/compositor_example.py")

# The shared helper's test is a --headless run for a fixed frame count (needs CuPy and a CUDA
# device). The helper installs the script only when HOLOSCAN_INSTALL_EXAMPLE_SOURCE is ON.
# Depending on the provider target keeps a focused example build complete.
holoscan_add_python_example(
    NAME compositor_example
    SCRIPT compositor_example.py
    TEST_NAME EXAMPLE_COMPOSITOR_PY.headless_3_layers
    ARGS --headless --layers 3 --frames 30 --fps 240
    TIMEOUT 120
    LABELS examples visualization compositor python
    INSTALL_DESTINATION "${HOLOVIZ_EXAMPLES_INSTALL_DIR}/operators/compositor_example/python"
    INSTALL_COMPONENT ${HOLOSCAN_VISUALIZATION_EXAMPLES_INSTALL_COMPONENT}
    DEPENDS holoscan_visualization_python
)

# Argument validation happens before CuPy or the graph are touched.
if(HOLOSCAN_BUILD_TESTS AND BUILD_TESTING)
    set_tests_properties(EXAMPLE_COMPOSITOR_PY.headless_3_layers
        PROPERTIES PASS_REGULAR_EXPRESSION "composited 30 frames of 3 layers")

    # option:value pairs; ':' keeps each pair one list element (';' would flatten the list).
    set(_compositor_py_bad_args
        layers:0
        layers:33
        layers:abc
        seconds:-1
        frames:-1
        fps:0
        fps:1001
        device:-1
    )
    set(_compositor_py_case 0)
    foreach(_compositor_py_bad IN LISTS _compositor_py_bad_args)
        string(REPLACE ":" ";" _compositor_py_pair "${_compositor_py_bad}")
        list(GET _compositor_py_pair 0 _compositor_py_option)
        list(GET _compositor_py_pair 1 _compositor_py_value)
        math(EXPR _compositor_py_case "${_compositor_py_case} + 1")
        set(_compositor_py_test
            EXAMPLE_COMPOSITOR_PY_ARGS.rejects_${_compositor_py_option}_${_compositor_py_case})
        # "--opt=value" so argparse does not read a leading '-' in the value as an option.
        add_test(NAME ${_compositor_py_test}
            COMMAND "${Python3_EXECUTABLE}" "${_compositor_py_script}"
                "--${_compositor_py_option}=${_compositor_py_value}")
        set_tests_properties(${_compositor_py_test}
            PROPERTIES
                ENVIRONMENT "PYTHONPATH=${HOLOSCAN_PYTHON_MODULE_ROOT}"
                PASS_REGULAR_EXPRESSION
                    "invalid --${_compositor_py_option} value: '${_compositor_py_value}'"
                LABELS "examples;visualization;compositor;python"
                TIMEOUT 60)
    endforeach()
    unset(_compositor_py_bad_args)
    unset(_compositor_py_bad)
    unset(_compositor_py_pair)
    unset(_compositor_py_case)
    unset(_compositor_py_option)
    unset(_compositor_py_value)
    unset(_compositor_py_test)
    holoscan_require_example_contract_evidence()
endif()

unset(_compositor_py_script)
