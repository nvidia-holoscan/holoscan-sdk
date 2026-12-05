# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.30.4)
project(holoscan_rdma_installed_consumer LANGUAGES CXX)

find_package(holoscan REQUIRED COMPONENTS rdma_readiness
    PATHS "${HOLOSCAN_TEST_INSTALL_PREFIX}" NO_DEFAULT_PATH)
if(NOT TARGET holoscan::rdma_readiness OR TARGET holoscan::essential)
    message(FATAL_ERROR "RDMA must import independently from the FD/callback component")
endif()
add_executable(rdma_installed_consumer main.cpp)
target_compile_features(rdma_installed_consumer PRIVATE cxx_std_20)
target_compile_definitions(rdma_installed_consumer PRIVATE
    HAS_IBVERBS=$<BOOL:${holoscan_RDMA_WITH_IBVERBS}>)
target_link_libraries(rdma_installed_consumer PRIVATE holoscan::rdma_readiness)
include(CTest)
add_test(NAME rdma_installed_consumer.run COMMAND rdma_installed_consumer)
set_tests_properties(rdma_installed_consumer.run PROPERTIES TIMEOUT 30
    ENVIRONMENT_MODIFICATION
        "LD_LIBRARY_PATH=path_list_prepend:${HOLOSCAN_TEST_INSTALL_PREFIX}/lib")

if(HOLOSCAN_TEST_PYTHON_PROVIDER)
    find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module Development.SABIModule)
    find_package(nanobind CONFIG REQUIRED)
    nanobind_add_module(installed_rdma_provider NB_STATIC STABLE_ABI provider.cpp)
    target_compile_features(installed_rdma_provider PRIVATE cxx_std_20)
    target_compile_definitions(installed_rdma_provider PRIVATE
        HAS_IBVERBS=$<BOOL:${holoscan_RDMA_WITH_IBVERBS}>)
    target_link_libraries(installed_rdma_provider PRIVATE holoscan::rdma_readiness)
    # Compile every installed provider header first in its own translation unit. This catches
    # missing generated dependencies and accidental reliance on another provider's include order.
    foreach(header IN ITEMS
            rdma_binding)
        if(NOT EXISTS "${HOLOSCAN_TEST_INSTALL_PREFIX}/include/holoscan/python/${header}.hpp")
            message(FATAL_ERROR "Installed provider header is missing: ${header}.hpp")
        endif()
        set(header_source "${CMAKE_CURRENT_BINARY_DIR}/include_${header}.cpp")
        file(WRITE "${header_source}"
            "// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n"
            "// SPDX-License-Identifier: Apache-2.0\n"
            "#include <holoscan/python/${header}.hpp>\n")
        target_sources(installed_rdma_provider PRIVATE "${header_source}")
    endforeach()
    if(EXISTS "${HOLOSCAN_TEST_INSTALL_PREFIX}/include/holoscan/python/callback_binding.hpp")
        message(FATAL_ERROR "Independent RDMA installation contains the Essential Python bridge")
    endif()
    add_test(NAME rdma_installed_consumer.python_provider
        COMMAND "${CMAKE_COMMAND}" -E env
            "PYTHONPATH=$<TARGET_FILE_DIR:installed_rdma_provider>:${HOLOSCAN_TEST_INSTALL_PREFIX}/${HOLOSCAN_TEST_PYTHON_INSTALL_DIR}"
            "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test_python_provider.py"
            "${HOLOSCAN_TEST_INSTALL_PREFIX}")
    set_tests_properties(rdma_installed_consumer.python_provider PROPERTIES TIMEOUT 30
        ENVIRONMENT_MODIFICATION
            "LD_LIBRARY_PATH=path_list_prepend:${HOLOSCAN_TEST_INSTALL_PREFIX}/lib")
endif()
