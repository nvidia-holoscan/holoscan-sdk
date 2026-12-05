# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The shared example helper is on CMAKE_MODULE_PATH in the SDK build and ships next to
# holoscan-config.cmake in an installed SDK.
if(DEFINED HOLOSCAN_PYTHON_MODULE_ROOT)
    include(HoloscanExampleInstall)
    set(_conversion_python_path "${HOLOSCAN_PYTHON_MODULE_ROOT}")
    # The Vision provider target exists only in the SDK build, where it is defined after examples.
    set(_conversion_python_depends DEPENDS holoscan_vision_python)
else()
    include("${holoscan_DIR}/HoloscanExampleInstall.cmake")
    set(_conversion_python_path "${holoscan_PYTHON_PACKAGE_DIR}")
    set(_conversion_python_depends)
    # Wheel installations keep the bindings in the selected interpreter rather than under the
    # native SDK prefix. Resolve the package directory from the interpreter in that case so the
    # helper's package checks and PYTHONPATH see the same packages the driver imports.
    if(NOT EXISTS "${_conversion_python_path}/holoscan/__init__.py")
        find_package(Python3 3.12 REQUIRED COMPONENTS Interpreter)
        execute_process(
            COMMAND "${Python3_EXECUTABLE}" -c
                "import pathlib, holoscan, holoscan_vision; print(pathlib.Path(holoscan.__file__).resolve().parent.parent)"
            RESULT_VARIABLE _conversion_python_status
            OUTPUT_VARIABLE _conversion_python_path
            ERROR_VARIABLE _conversion_python_error
            OUTPUT_STRIP_TRAILING_WHITESPACE)
        if(NOT _conversion_python_status EQUAL 0)
            message(FATAL_ERROR
                "${Python3_EXECUTABLE} cannot import the holoscan and holoscan_vision packages, "
                "and the SDK at ${holoscan_DIR} provides no Python bindings:\n"
                "${_conversion_python_error}")
        endif()
        set(HOLOSCAN_PYTHON_EXAMPLE_PACKAGE_DIR "${_conversion_python_path}")
        set(HOLOSCAN_EXAMPLES_IN_SDK_BUILD OFF)
    endif()
endif()

holoscan_add_python_example(
    NAME pixel_color_conversion
    SCRIPT pixel_color_conversion.py
    TEST_NAME PIXEL_COLOR_CONVERSION_PYTHON_EXAMPLE
    LABELS vision examples python
    INSTALL_DESTINATION "${HOLOSCAN_VISION_EXAMPLES_INSTALL_DIR}/pixel_color_conversion/python"
    INSTALL_COMPONENT ${HOLOSCAN_VISION_EXAMPLES_INSTALL_COMPONENT}
    ${_conversion_python_depends}
)

if(BUILD_TESTING)
    set_tests_properties(PIXEL_COLOR_CONVERSION_PYTHON_EXAMPLE PROPERTIES
        PASS_REGULAR_EXPRESSION
            "pixel_color_conversion_python: NV12 -> RGBA16 -> BT.2020 PQ -> P010 passed"
        SKIP_RETURN_CODE 77
        RESOURCE_LOCK "pixel-color-conversion-example-gpu")

    # The tone-mapped variant reuses the helper's script target and runs the same driver with the
    # C++ example's arguments.
    find_package(Python3 3.12 REQUIRED COMPONENTS Interpreter)
    add_test(NAME PIXEL_COLOR_CONVERSION_TONE_MAPPED_PYTHON_EXAMPLE
        COMMAND "${CMAKE_COMMAND}" -E env
            "PYTHONPATH=${_conversion_python_path}"
            "PYTHONUNBUFFERED=1"
            "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/pixel_color_conversion.py"
            0.5 --tone-mapped-srgb
        WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(PIXEL_COLOR_CONVERSION_TONE_MAPPED_PYTHON_EXAMPLE PROPERTIES
        LABELS "vision;examples;python"
        PASS_REGULAR_EXPRESSION
            "pixel_color_conversion_python: tone-mapped sRGB NV12 -> RGBA16 -> BT.2020 PQ -> P010 passed"
        FAIL_REGULAR_EXPRESSION "Fatal Python error"
        SKIP_RETURN_CODE 77
        RESOURCE_LOCK "pixel-color-conversion-example-gpu"
        TIMEOUT 30)
endif()
unset(_conversion_python_path)
unset(_conversion_python_status)
unset(_conversion_python_error)
unset(_conversion_python_depends)

holoscan_require_example_contract_evidence()
