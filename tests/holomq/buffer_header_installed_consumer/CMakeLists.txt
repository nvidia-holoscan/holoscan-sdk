# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 4.0)
project(holomq_buffer_header_installed_consumer LANGUAGES CXX)

if(NOT HOLOSCAN_TEST_INSTALL_PREFIX)
    message(FATAL_ERROR "HOLOSCAN_TEST_INSTALL_PREFIX must name the isolated SDK install prefix")
endif()
list(PREPEND CMAKE_PREFIX_PATH "${HOLOSCAN_TEST_INSTALL_PREFIX}")
find_package(holoscan CONFIG REQUIRED COMPONENTS holomq
    PATHS "${HOLOSCAN_TEST_INSTALL_PREFIX}" NO_DEFAULT_PATH)

include(CTest)
set(include_orders public_first device_first host_first)
if(WIN32)
    list(APPEND include_orders windows_first)
endif()
foreach(include_order IN LISTS include_orders)
    foreach(macro_state IN ITEMS undefined caller nominmax)
        set(consumer "holomq_buffer_headers_${include_order}_${macro_state}")
        add_executable(${consumer} test_header_macros.cpp)
        target_compile_features(${consumer} PRIVATE cxx_std_20)
        set_target_properties(${consumer} PROPERTIES CXX_EXTENSIONS OFF)
        string(TOUPPER "${include_order}" order_definition)
        string(TOUPPER "${macro_state}" state_definition)
        target_compile_definitions(${consumer} PRIVATE
            "HOLOMQ_TEST_${order_definition}=1" "HOLOMQ_TEST_${state_definition}=1")
        target_link_libraries(${consumer} PRIVATE holoscan::holomq)
        add_test(NAME ${consumer} COMMAND ${consumer})
    endforeach()
endforeach()

add_executable(holomq_buffer_native_capacity test_native_capacity.cpp)
target_compile_features(holomq_buffer_native_capacity PRIVATE cxx_std_20)
target_link_libraries(holomq_buffer_native_capacity PRIVATE holoscan::holomq)
add_test(NAME holomq_buffer_native_capacity COMMAND holomq_buffer_native_capacity)
