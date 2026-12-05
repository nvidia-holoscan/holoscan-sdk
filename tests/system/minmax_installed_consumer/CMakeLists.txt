# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 4.0)
project(holoscan_minmax_installed_consumer LANGUAGES CXX)

if(NOT HOLOSCAN_TEST_INSTALL_PREFIX)
    message(FATAL_ERROR "HOLOSCAN_TEST_INSTALL_PREFIX must name the isolated SDK install prefix")
endif()
list(PREPEND CMAKE_PREFIX_PATH "${HOLOSCAN_TEST_INSTALL_PREFIX}")
find_package(holoscan CONFIG REQUIRED COMPONENTS core sensor_io
    PATHS "${HOLOSCAN_TEST_INSTALL_PREFIX}" NO_DEFAULT_PATH)

add_executable(minmax_installed_consumer test_minmax_macros.cpp)
if(WIN32)
    target_sources(minmax_installed_consumer PRIVATE test_windows_include_order.cpp)
endif()
target_compile_features(minmax_installed_consumer PRIVATE cxx_std_20)
set_target_properties(minmax_installed_consumer PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(minmax_installed_consumer PRIVATE holoscan::core holoscan::sensor_io)

include(CTest)
add_test(NAME minmax_installed_consumer.compile COMMAND minmax_installed_consumer)
