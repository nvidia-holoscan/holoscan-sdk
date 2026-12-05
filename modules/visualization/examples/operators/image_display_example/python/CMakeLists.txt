# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The Python twin of ../cpp: the same CyclingSource -> DirectDisplayOp graph, authored in Python.
if(NOT HOLOSCAN_BUILD_PYTHON)
    return()
endif()

set(_image_display_py_script "${CMAKE_CURRENT_SOURCE_DIR}/image_display_example.py")

install(FILES "${_image_display_py_script}"
    DESTINATION "${HOLOVIZ_EXAMPLES_INSTALL_DIR}/operators/image_display_example/python"
    COMPONENT ${HOLOSCAN_VISUALIZATION_EXAMPLES_INSTALL_COMPONENT}
)

# As for the C++ example, the rendering run acquires a display for exclusive scanout and has no
# CTest entry. Arguments are validated before CuPy, the graph, or the display are touched, so the
# same malformed inputs are checked on any host with the same diagnostic.
if(HOLOSCAN_BUILD_TESTS AND BUILD_TESTING)
    # option:value pairs; ':' keeps each pair one list element (';' would flatten the list).
    set(_image_display_py_bad_args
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
    set(_image_display_py_case 0)
    foreach(_image_display_py_bad IN LISTS _image_display_py_bad_args)
        string(REPLACE ":" ";" _image_display_py_pair "${_image_display_py_bad}")
        list(GET _image_display_py_pair 0 _image_display_py_option)
        list(GET _image_display_py_pair 1 _image_display_py_value)
        math(EXPR _image_display_py_case "${_image_display_py_case} + 1")
        string(REPLACE "-" "_" _image_display_py_id "${_image_display_py_option}")
        set(_image_display_py_test
            EXAMPLE_IMAGE_DISPLAY_PY_ARGS.rejects_${_image_display_py_id}_${_image_display_py_case})
        # "--opt=value" so argparse does not read a leading '-' in the value as an option.
        add_test(NAME ${_image_display_py_test}
            COMMAND "${Python3_EXECUTABLE}" "${_image_display_py_script}"
                "--${_image_display_py_option}=${_image_display_py_value}")
        set_tests_properties(${_image_display_py_test}
            PROPERTIES
                ENVIRONMENT "PYTHONPATH=${HOLOSCAN_PYTHON_MODULE_ROOT}"
                PASS_REGULAR_EXPRESSION
                    "invalid --${_image_display_py_option} value: '${_image_display_py_value}'"
                LABELS "examples;visualization;python"
                TIMEOUT 60)
    endforeach()
    unset(_image_display_py_bad_args)
    unset(_image_display_py_bad)
    unset(_image_display_py_pair)
    unset(_image_display_py_case)
    unset(_image_display_py_option)
    unset(_image_display_py_value)
    unset(_image_display_py_id)
    unset(_image_display_py_test)

    # Option combinations the example refuses, with the diagnostic each must print.
    add_test(NAME EXAMPLE_IMAGE_DISPLAY_PY_ARGS.rejects_fullscreen_with_display
        COMMAND "${Python3_EXECUTABLE}" "${_image_display_py_script}" --fullscreen --display DP-2)
    add_test(NAME EXAMPLE_IMAGE_DISPLAY_PY_ARGS.rejects_fullscreen_width_without_height
        COMMAND "${Python3_EXECUTABLE}" "${_image_display_py_script}"
            --fullscreen DP-2 --width 1920)
    set_tests_properties(EXAMPLE_IMAGE_DISPLAY_PY_ARGS.rejects_fullscreen_with_display
        PROPERTIES ENVIRONMENT "PYTHONPATH=${HOLOSCAN_PYTHON_MODULE_ROOT}"
            PASS_REGULAR_EXPRESSION "not allowed with argument"
            LABELS "examples;visualization;python" TIMEOUT 60)
    set_tests_properties(EXAMPLE_IMAGE_DISPLAY_PY_ARGS.rejects_fullscreen_width_without_height
        PROPERTIES ENVIRONMENT "PYTHONPATH=${HOLOSCAN_PYTHON_MODULE_ROOT}"
            PASS_REGULAR_EXPRESSION "needs both --width and --height"
            LABELS "examples;visualization;python" TIMEOUT 60)
    holoscan_require_example_contract_evidence()
endif()

unset(_image_display_py_script)
