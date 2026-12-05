# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 4.0)
project(python_example_options LANGUAGES NONE)

# These placeholder files test selected-prefix policy only. They are never imported or linked.
set(holoscan_PYTHON_PACKAGE_DIR "${PAYLOAD_ROOT}")
add_library(holoscan::essential INTERFACE IMPORTED)
include("${HOLOSCAN_EXAMPLE_HELPER}")
if(DEFINED PARENT_VALUE)
    set(HOLOSCAN_BUILD_PYTHON_EXAMPLES "${PARENT_VALUE}")
endif()
if(READINESS_ONLY)
    holoscan_configure_python_examples(READINESS_ONLY)
else()
    holoscan_configure_python_examples()
endif()

foreach(pair IN ITEMS
        "HOLOSCAN_BUILD_PYTHON_EXAMPLES;EXPECT_PYTHON"
        "_holoscan_readiness_python_examples;EXPECT_READINESS"
        "_holoscan_python_examples_explicit;EXPECT_EXPLICIT")
    list(GET pair 0 actual)
    list(GET pair 1 expected)
    if(${actual})
        set(actual_value ON)
    else()
        set(actual_value OFF)
    endif()
    if(NOT actual_value STREQUAL "${${expected}}")
        message(FATAL_ERROR "${actual}=${actual_value}, expected ${${expected}}")
    endif()
endforeach()
get_property(option_cached CACHE HOLOSCAN_BUILD_PYTHON_EXAMPLES PROPERTY TYPE SET)
if(NOT option_cached STREQUAL EXPECT_CACHED)
    message(FATAL_ERROR "Python example override cache presence changed: ${option_cached}")
endif()

get_cmake_property(cache_variables CACHE_VARIABLES)
foreach(variable IN LISTS cache_variables)
    if(variable MATCHES "^(Python|Python3|nanobind)_")
        message(FATAL_ERROR "Payload policy unexpectedly discovered ${variable}")
    endif()
endforeach()
