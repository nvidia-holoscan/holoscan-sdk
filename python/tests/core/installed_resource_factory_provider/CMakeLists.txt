# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.30.4)
project(holoscan_installed_resource_factory_provider LANGUAGES CXX)

find_package(holoscan REQUIRED COMPONENTS core CONFIG
    PATHS "${HOLOSCAN_TEST_INSTALL_PREFIX}" NO_DEFAULT_PATH)
find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module Development.SABIModule)
find_package(nanobind CONFIG REQUIRED)
# Reuse the fixture source; its SDK includes and link targets must come only from installation.
nanobind_add_module(holoscan_resource_factory_provider STABLE_ABI
    ../resource_factory_provider.cpp)
target_compile_features(holoscan_resource_factory_provider PRIVATE cxx_std_20)
target_link_libraries(holoscan_resource_factory_provider PRIVATE holoscan::core)
# Compile every installed provider header first in its own translation unit. This catches
# missing generated dependencies and accidental reliance on another provider's include order.
foreach(header IN ITEMS
        constructor_handle_capsule
        binding_services_compatibility
        bridge_capsule
        resource_binding)
    if(NOT EXISTS "${HOLOSCAN_TEST_INSTALL_PREFIX}/include/holoscan/python/${header}.hpp")
        message(FATAL_ERROR "Installed provider header is missing: ${header}.hpp")
    endif()
    set(header_source "${CMAKE_CURRENT_BINARY_DIR}/include_${header}.cpp")
    file(WRITE "${header_source}"
        "// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n"
        "// SPDX-License-Identifier: Apache-2.0\n"
        "#include <holoscan/python/${header}.hpp>\n")
    target_sources(holoscan_resource_factory_provider PRIVATE "${header_source}")
endforeach()
foreach(header IN ITEMS callback_binding rdma_binding)
    if(EXISTS "${HOLOSCAN_TEST_INSTALL_PREFIX}/include/holoscan/python/${header}.hpp")
        message(FATAL_ERROR "Core-only Python installation contains optional ${header}.hpp")
    endif()
endforeach()
set(site_packages "${HOLOSCAN_TEST_INSTALL_PREFIX}/lib/python${Python_VERSION_MAJOR}.${Python_VERSION_MINOR}/site-packages")
include(CTest)
set(provider_tests installed_resource_factory.behavior)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # The mapped native-library closure oracle uses Linux /proc; behavior remains portable.
    add_test(NAME installed_resource_factory.closure
        COMMAND Python::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/check_closure.py"
            "${HOLOSCAN_TEST_INSTALL_PREFIX}" "${CMAKE_CURRENT_BINARY_DIR}")
    list(APPEND provider_tests installed_resource_factory.closure)
endif()
add_test(NAME installed_resource_factory.behavior
    COMMAND Python::Interpreter -m pytest -q "${CMAKE_CURRENT_SOURCE_DIR}/../test_resource_factories.py"
        "--junitxml=${CMAKE_CURRENT_BINARY_DIR}/provider.xml")
set_tests_properties(${provider_tests} PROPERTIES
    TIMEOUT 90
    ENVIRONMENT "PYTHONPATH=$<TARGET_FILE_DIR:holoscan_resource_factory_provider>:${site_packages}"
    ENVIRONMENT_MODIFICATION "LD_LIBRARY_PATH=path_list_prepend:${HOLOSCAN_TEST_INSTALL_PREFIX}/lib")
