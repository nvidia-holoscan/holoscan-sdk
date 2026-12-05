# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The Python port imports the built bindings under HOLOSCAN_PYTHON_MODULE_ROOT; a standalone module
# build or HOLOSCAN_BUILD_PYTHON=OFF leaves it undefined and this directory is a no-op.
if(NOT HOLOSCAN_BUILD_PYTHON OR NOT DEFINED HOLOSCAN_PYTHON_MODULE_ROOT)
    return()
endif()

# The headless --help path exits before any graph or window work: an import and argument-parse
# smoke test.
holoscan_add_python_example(
    NAME lut_layer_example
    SCRIPT lut_layer_example.py
    TEST_NAME EXAMPLE_LUT_LAYER_PYTHON_ARGS.help
    ARGS --help
    LABELS examples visualization python
    INSTALL_DESTINATION "${HOLOVIZ_EXAMPLES_INSTALL_DIR}/operators/lut_layer_example/python"
    INSTALL_COMPONENT ${HOLOSCAN_VISUALIZATION_EXAMPLES_INSTALL_COMPONENT}
    DEPENDS holoscan_visualization_python
)

if(HOLOSCAN_BUILD_TESTS AND BUILD_TESTING)
    set_tests_properties(EXAMPLE_LUT_LAYER_PYTHON_ARGS.help
        PROPERTIES PASS_REGULAR_EXPRESSION "--opacity")

    set(_lut_layer_py "${CMAKE_CURRENT_SOURCE_DIR}/lut_layer_example.py")
    set(_lut_layer_py_environment
        "PYTHONPATH=${HOLOSCAN_PYTHON_MODULE_ROOT}"
        "PYTHONUNBUFFERED=1"
    )

    # Run the real bounded graph when a display route is available. The example returns 77 only
    # when CuPy is missing or for the renderer's explicit missing-window-route diagnostic; other
    # runtime failures fail.
    add_test(NAME EXAMPLE_LUT_LAYER_PYTHON.window
        COMMAND "${Python3_EXECUTABLE}" "${_lut_layer_py}" --seconds 1 --fps 10)
    set_tests_properties(EXAMPLE_LUT_LAYER_PYTHON.window
        PROPERTIES
            ENVIRONMENT "${_lut_layer_py_environment}"
            PASS_REGULAR_EXPRESSION "lut_layer_example complete"
            LABELS "examples;visualization;python;display;gpu"
            RUN_SERIAL TRUE
            SKIP_RETURN_CODE 77
            TIMEOUT 120)

    # option:value pairs; ':' keeps each pair one list element (';' would flatten the list).
    set(_lut_layer_py_bad_args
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
    set(_lut_layer_py_case 0)
    foreach(_lut_layer_py_bad IN LISTS _lut_layer_py_bad_args)
        string(REPLACE ":" ";" _lut_layer_py_pair "${_lut_layer_py_bad}")
        list(GET _lut_layer_py_pair 0 _lut_layer_py_option)
        list(GET _lut_layer_py_pair 1 _lut_layer_py_value)
        math(EXPR _lut_layer_py_case "${_lut_layer_py_case} + 1")
        set(_lut_layer_py_test
            EXAMPLE_LUT_LAYER_PYTHON_ARGS.rejects_${_lut_layer_py_option}_${_lut_layer_py_case})
        add_test(NAME ${_lut_layer_py_test}
            COMMAND "${Python3_EXECUTABLE}" "${_lut_layer_py}"
                --${_lut_layer_py_option} ${_lut_layer_py_value})
        set_tests_properties(${_lut_layer_py_test}
            PROPERTIES
                ENVIRONMENT "${_lut_layer_py_environment}"
                PASS_REGULAR_EXPRESSION
                    "invalid --${_lut_layer_py_option} value: '${_lut_layer_py_value}'"
                LABELS "examples;visualization;python"
                TIMEOUT 30)
    endforeach()

    unset(_lut_layer_py)
    unset(_lut_layer_py_environment)
    unset(_lut_layer_py_bad_args)
    unset(_lut_layer_py_bad)
    unset(_lut_layer_py_pair)
    unset(_lut_layer_py_case)
    unset(_lut_layer_py_option)
    unset(_lut_layer_py_value)
    unset(_lut_layer_py_test)
endif()
