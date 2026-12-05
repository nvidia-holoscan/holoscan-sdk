# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.30.4)
project(holoscan_installed_two_dso_resource_provider LANGUAGES CXX)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(holoscan REQUIRED COMPONENTS core essential CONFIG
    PATHS "${HOLOSCAN_TEST_INSTALL_PREFIX}" NO_DEFAULT_PATH)
get_target_property(core_type holoscan::core TYPE)
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT core_type STREQUAL "SHARED_LIBRARY")
    message(FATAL_ERROR "The two-DSO proof requires Linux and a shared installed Core")
endif()
find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module Development.SABIModule)
include("${HOLOSCAN_TEST_NANOBIND_HELPER}")
holoscan_prepare_test_nanobind(nanobind_DIR "${HOLOSCAN_TEST_NANOBIND_SOURCE}"
    "${CMAKE_CURRENT_BINARY_DIR}/nanobind-package" "${CMAKE_GENERATOR}")
find_package(nanobind 3.0.1 CONFIG REQUIRED)

foreach(provider IN ITEMS a b)
    # Keep symbols solely to inspect independent hidden template instantiations in this fixture.
    nanobind_add_module(installed_provider_${provider} STABLE_ABI NOSTRIP provider_${provider}.cpp)
    target_compile_features(installed_provider_${provider} PRIVATE cxx_std_20)
    target_link_libraries(installed_provider_${provider} PRIVATE holoscan::core holoscan::essential)
    # Public SDK class visibility can otherwise make getter thunks interposable.
    set(export_map "${CMAKE_CURRENT_BINARY_DIR}/installed_provider_${provider}.map")
    configure_file(exports.map.in "${export_map}" @ONLY)
    target_link_options(installed_provider_${provider} PRIVATE "LINKER:--version-script=${export_map}")
    set_property(TARGET installed_provider_${provider} APPEND PROPERTY LINK_DEPENDS "${export_map}")
endforeach()
set(site_packages "${HOLOSCAN_TEST_INSTALL_PREFIX}/lib/python${Python_VERSION_MAJOR}.${Python_VERSION_MINOR}/site-packages")
include(CTest)
add_test(NAME installed_two_dso.behavior
    COMMAND Python::Interpreter -m pytest -q "${CMAKE_CURRENT_SOURCE_DIR}/test_provider.py"
        "--junitxml=${CMAKE_CURRENT_BINARY_DIR}/provider.xml")
add_test(NAME installed_two_dso.closure
    COMMAND Python::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/check_closure.py"
        "${HOLOSCAN_TEST_INSTALL_PREFIX}" "${CMAKE_CURRENT_BINARY_DIR}")
set_tests_properties(installed_two_dso.behavior installed_two_dso.closure PROPERTIES
    TIMEOUT 90
    ENVIRONMENT "PYTHONPATH=$<TARGET_FILE_DIR:installed_provider_a>:${site_packages};LD_LIBRARY_PATH=${HOLOSCAN_TEST_INSTALL_PREFIX}/lib;PYTHONNOUSERSITE=1;PYTHONDONTWRITEBYTECODE=1")
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/imported-sdk-roots.txt" CONTENT
    "core=$<TARGET_FILE:holoscan::core>\nessential=$<TARGET_FILE:holoscan::essential>\n")
