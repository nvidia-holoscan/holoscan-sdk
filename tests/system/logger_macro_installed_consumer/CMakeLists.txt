# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 4.0)
project(holoscan_logger_macro_installed_consumer LANGUAGES CXX)

if(NOT HOLOSCAN_TEST_INSTALL_PREFIX)
    message(FATAL_ERROR "HOLOSCAN_TEST_INSTALL_PREFIX must name the isolated SDK install prefix")
endif()
list(PREPEND CMAKE_PREFIX_PATH "${HOLOSCAN_TEST_INSTALL_PREFIX}")
find_package(holoscan CONFIG REQUIRED COMPONENTS logger
    PATHS "${HOLOSCAN_TEST_INSTALL_PREFIX}" NO_DEFAULT_PATH)

add_executable(logger_macro_installed_consumer main.cpp test_error_macro_defined.cpp)
target_compile_features(logger_macro_installed_consumer PRIVATE cxx_std_20)
set_target_properties(logger_macro_installed_consumer PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(logger_macro_installed_consumer PRIVATE holoscan::logger)

include(CTest)
add_test(NAME logger_macro_installed_consumer.run COMMAND logger_macro_installed_consumer)
string(CONCAT expected_logger_output
    "error:undefined macro 1[\r]*[\n]+"
    "error:undefined function 2[\r]*[\n]+"
    "error:defined macro 3[\r]*[\n]+"
    "error:defined function 4")
set_property(TEST logger_macro_installed_consumer.run PROPERTY
    PASS_REGULAR_EXPRESSION "${expected_logger_output}")
set_property(TEST logger_macro_installed_consumer.run PROPERTY ENVIRONMENT_MODIFICATION
    "HOLOSCAN_LOG_LEVEL=unset:" "HOLOSCAN_LOG_FORMAT=unset:")
if(WIN32)
    set_property(TEST logger_macro_installed_consumer.run APPEND PROPERTY ENVIRONMENT_MODIFICATION
        "PATH=path_list_prepend:$<TARGET_FILE_DIR:holoscan::logger>")
elseif(APPLE)
    set_property(TEST logger_macro_installed_consumer.run APPEND PROPERTY ENVIRONMENT_MODIFICATION
        "DYLD_LIBRARY_PATH=path_list_prepend:$<TARGET_FILE_DIR:holoscan::logger>")
else()
    set_property(TEST logger_macro_installed_consumer.run APPEND PROPERTY ENVIRONMENT_MODIFICATION
        "LD_LIBRARY_PATH=path_list_prepend:$<TARGET_FILE_DIR:holoscan::logger>")
endif()
