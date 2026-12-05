# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.30.4)
project(holoscan_cccl_installed_consumer LANGUAGES CXX)

if(NOT HOLOSCAN_TEST_INSTALL_PREFIX)
    message(FATAL_ERROR "HOLOSCAN_TEST_INSTALL_PREFIX must name the isolated SDK install prefix")
endif()
list(PREPEND CMAKE_PREFIX_PATH "${HOLOSCAN_TEST_INSTALL_PREFIX}")
# CCCL must be discovered by the SDK package, without a consumer-side find or target preload.
find_package(holoscan CONFIG REQUIRED COMPONENTS core
    PATHS "${HOLOSCAN_TEST_INSTALL_PREFIX}" NO_DEFAULT_PATH)

add_executable(cccl_installed_consumer main.cpp)
target_compile_features(cccl_installed_consumer PRIVATE cxx_std_20)
set_target_properties(cccl_installed_consumer PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(cccl_installed_consumer PRIVATE holoscan::core)

include(CTest)
add_test(NAME cccl_installed_consumer.run COMMAND cccl_installed_consumer)
if(WIN32)
    set_property(TEST cccl_installed_consumer.run PROPERTY
        ENVIRONMENT_MODIFICATION
            "PATH=path_list_prepend:$<TARGET_FILE_DIR:holoscan::core>"
            "PATH=path_list_prepend:${HOLOSCAN_TEST_INSTALL_PREFIX}/bin")
elseif(APPLE)
    set_tests_properties(cccl_installed_consumer.run PROPERTIES
        ENVIRONMENT_MODIFICATION
            "DYLD_LIBRARY_PATH=path_list_prepend:$<TARGET_FILE_DIR:holoscan::core>")
else()
    set_tests_properties(cccl_installed_consumer.run PROPERTIES
        ENVIRONMENT_MODIFICATION
            "LD_LIBRARY_PATH=path_list_prepend:$<TARGET_FILE_DIR:holoscan::core>")
endif()
