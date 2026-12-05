# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.30.4)
project(holoscan_installed_bridge_provider LANGUAGES CXX)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(provider_components essential)
if(NOT HOLOSCAN_TEST_CALLBACK_ONLY)
    list(APPEND provider_components rdma_readiness)
endif()
find_package(holoscan REQUIRED COMPONENTS ${provider_components} CONFIG
    PATHS "${HOLOSCAN_TEST_INSTALL_PREFIX}" NO_DEFAULT_PATH)
find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module Development.SABIModule)
find_package(nanobind CONFIG REQUIRED)
set(provider_source "${CMAKE_CURRENT_SOURCE_DIR}/provider.cpp")
set(provider_headers callback_binding rdma_binding)
if(HOLOSCAN_TEST_CALLBACK_ONLY)
    if(TARGET holoscan::rdma_readiness OR
       EXISTS "${HOLOSCAN_TEST_INSTALL_PREFIX}/include/holoscan/essential/rdma_readiness.hpp" OR
       EXISTS "${HOLOSCAN_TEST_INSTALL_PREFIX}/include/holoscan/python/rdma_binding.hpp")
        message(FATAL_ERROR "Callback-only provider installation contains RDMA")
    endif()
    set(provider_headers callback_binding)
    set(provider_source "${CMAKE_CURRENT_BINARY_DIR}/callback_provider.cpp")
    file(WRITE "${provider_source}"
        "// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n"
        "// SPDX-License-Identifier: Apache-2.0\n"
        "#include <holoscan/python/callback_binding.hpp>\n"
        "// NB_MODULE defines its module argument by value.\n"
        "// NOLINTNEXTLINE(performance-unnecessary-value-param)\n"
        "NB_MODULE(holoscan_bridge_provider, module) { module.attr(\"header_closure\") = true; }\n")
endif()
nanobind_add_module(holoscan_bridge_provider STABLE_ABI "${provider_source}")
target_compile_features(holoscan_bridge_provider PRIVATE cxx_std_20)
target_link_libraries(holoscan_bridge_provider PRIVATE holoscan::essential)
if(NOT HOLOSCAN_TEST_CALLBACK_ONLY)
    target_link_libraries(holoscan_bridge_provider PRIVATE holoscan::rdma_readiness)
endif()
# Compile every installed provider header first in its own translation unit. This catches
# missing generated dependencies and accidental reliance on another provider's include order.
foreach(header IN LISTS provider_headers)
    if(NOT EXISTS "${HOLOSCAN_TEST_INSTALL_PREFIX}/include/holoscan/python/${header}.hpp")
        message(FATAL_ERROR "Installed provider header is missing: ${header}.hpp")
    endif()
    set(header_source "${CMAKE_CURRENT_BINARY_DIR}/include_${header}.cpp")
    file(WRITE "${header_source}"
        "// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n"
        "// SPDX-License-Identifier: Apache-2.0\n"
        "#include <holoscan/python/${header}.hpp>\n")
    target_sources(holoscan_bridge_provider PRIVATE "${header_source}")
endforeach()
set(site_packages "${HOLOSCAN_TEST_INSTALL_PREFIX}/lib/python${Python_VERSION_MAJOR}.${Python_VERSION_MINOR}/site-packages")
include(CTest)
if(HOLOSCAN_TEST_CALLBACK_ONLY)
    add_test(NAME installed_callback.header_closure
        COMMAND Python::Interpreter -c
            "import holoscan_bridge_provider as provider; assert provider.header_closure")
    set_tests_properties(installed_callback.header_closure PROPERTIES TIMEOUT 30
        ENVIRONMENT "PYTHONPATH=$<TARGET_FILE_DIR:holoscan_bridge_provider>:${site_packages}"
        ENVIRONMENT_MODIFICATION "LD_LIBRARY_PATH=path_list_prepend:${HOLOSCAN_TEST_INSTALL_PREFIX}/lib")
    return()
endif()
add_test(NAME installed_bridge.behavior
    COMMAND Python::Interpreter -m pytest -q "${CMAKE_CURRENT_SOURCE_DIR}/test_provider.py"
        "--junitxml=${CMAKE_CURRENT_BINARY_DIR}/provider.xml")
set_tests_properties(installed_bridge.behavior PROPERTIES TIMEOUT 60
    ENVIRONMENT "PYTHONPATH=$<TARGET_FILE_DIR:holoscan_bridge_provider>:${site_packages}"
    ENVIRONMENT_MODIFICATION "LD_LIBRARY_PATH=path_list_prepend:${HOLOSCAN_TEST_INSTALL_PREFIX}/lib")
get_target_property(_core_library_type holoscan::core TYPE)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND _core_library_type STREQUAL "SHARED_LIBRARY")
    add_test(NAME installed_bridge.closure
        COMMAND Python::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/check_closure.py"
            "${HOLOSCAN_TEST_INSTALL_PREFIX}" "${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(installed_bridge.closure PROPERTIES TIMEOUT 30
        ENVIRONMENT "PYTHONPATH=$<TARGET_FILE_DIR:holoscan_bridge_provider>:${site_packages}"
        ENVIRONMENT_MODIFICATION "LD_LIBRARY_PATH=path_list_prepend:${HOLOSCAN_TEST_INSTALL_PREFIX}/lib")
endif()

# Record the imported libraries selected for this independent compilation/link.
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/imported-sdk-roots.txt" CONTENT
    "core=$<TARGET_FILE:holoscan::core>\nessential=$<TARGET_FILE:holoscan::essential>\nrdma=$<TARGET_FILE:holoscan::rdma_readiness>\n")
