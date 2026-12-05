# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    cmake_minimum_required(VERSION 4.0)
    project(holoscan_cooperative_continuation_python LANGUAGES NONE)
    if(NOT DEFINED HOLOSCAN_PYTHON_EXAMPLE_PACKAGE_DIR AND
            NOT DEFINED HOLOSCAN_PYTHON_MODULE_ROOT)
        enable_language(CXX)
    endif()
    include(CTest)
    include("${CMAKE_CURRENT_LIST_DIR}/../../cmake/HoloscanExampleInstall.cmake")
endif()

# REQ: RUNTIME-115
holoscan_add_python_example(
    NAME cooperative_continuation
    SCRIPT cooperative_continuation.py
    TEST_NAME EXAMPLE_PYTHON_COOPERATIVE_CONTINUATION_COUNTER_SAME
    ARGS counter
    TIMEOUT 20
    LABELS examples python runtime continuation
)
if(BUILD_TESTING)
    if(NOT DEFINED HOLOSCAN_PYTHON_EXAMPLE_PACKAGE_DIR)
        if(DEFINED HOLOSCAN_PYTHON_MODULE_ROOT)
            set(HOLOSCAN_PYTHON_EXAMPLE_PACKAGE_DIR "${HOLOSCAN_PYTHON_MODULE_ROOT}")
        else()
            find_package(holoscan REQUIRED)
            set(HOLOSCAN_PYTHON_EXAMPLE_PACKAGE_DIR "${holoscan_PYTHON_PACKAGE_DIR}")
        endif()
    endif()
    foreach(case COUNTER_SPLIT IMAGES_SAME IMAGES_SPLIT)
        set(scenario images)
        if(case STREQUAL "COUNTER_SPLIT")
            set(scenario counter)
        endif()
        set(extra_args)
        if(case MATCHES "_SPLIT$")
            list(APPEND extra_args --split)
        endif()
        # REQ: RUNTIME-115
        add_test(NAME EXAMPLE_PYTHON_COOPERATIVE_CONTINUATION_${case}
            COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${HOLOSCAN_PYTHON_EXAMPLE_PACKAGE_DIR}"
                "PYTHONUNBUFFERED=1" "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/cooperative_continuation.py" ${scenario} ${extra_args})
        set_tests_properties(EXAMPLE_PYTHON_COOPERATIVE_CONTINUATION_${case}
            PROPERTIES TIMEOUT 20 LABELS "examples;python;runtime;continuation"
                PASS_REGULAR_EXPRESSION "natural EOS"
                FAIL_REGULAR_EXPRESSION "Fatal Python error")
    endforeach()
endif()
