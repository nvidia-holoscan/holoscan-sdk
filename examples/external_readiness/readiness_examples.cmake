# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(STATUS "External readiness examples require Linux nonblocking pipes")
    return()
endif()

find_package(Threads REQUIRED)

# The fixture remains example-private and adds no standalone GTest requirement.
if(BUILD_TESTING)
    add_executable(pipe_burst_test pipe_burst_test.cpp)
    target_compile_features(pipe_burst_test PRIVATE cxx_std_20)
    target_link_libraries(pipe_burst_test PRIVATE holoscan::core Threads::Threads)
    add_test(NAME EXAMPLE_READINESS_pipe_burst COMMAND pipe_burst_test)
    set_tests_properties(EXAMPLE_READINESS_pipe_burst PROPERTIES
        TIMEOUT 10 LABELS "examples;readiness;unit")
endif()

set(_readiness_examples fd_wait_modes condition_modes configured_capture callback_notifications)
if(TARGET holoscan::rdma_readiness)
    list(APPEND _readiness_examples rdma_admission)
endif()
foreach(example IN LISTS _readiness_examples)
    add_executable(${example} ${example}.cpp)
    target_compile_features(${example} PRIVATE cxx_std_20)
    if(example STREQUAL "rdma_admission")
        set(example_component holoscan-rdma-readiness-examples)
        target_link_libraries(${example} PRIVATE holoscan::rdma_readiness Threads::Threads)
        if(HOLOSCAN_EXAMPLES_IN_SDK_BUILD)
            set(_rdma_verbs "${HOLOSCAN_RDMA_WITH_IBVERBS}")
        else()
            set(_rdma_verbs "${holoscan_RDMA_WITH_IBVERBS}")
        endif()
        target_compile_definitions(${example} PRIVATE HAS_IBVERBS=$<BOOL:${_rdma_verbs}>)
    else()
        set(example_component holoscan-essential-examples)
        target_link_libraries(${example} PRIVATE holoscan::essential Threads::Threads)
    endif()
    holoscan_configure_example_install(${example})
    install(TARGETS ${example}
        RUNTIME DESTINATION "${HOLOSCAN_EXAMPLES_INSTALL_DIR}/external_readiness"
        COMPONENT ${example_component})
    if(BUILD_TESTING)
        foreach(mode IN ITEMS default sleeping busy)
            set(mode_args)
            if(NOT mode STREQUAL "default")
                list(APPEND mode_args "--wait-mode=${mode}")
            endif()
            add_test(NAME "EXAMPLE_READINESS_${example}_${mode}" COMMAND ${example} ${mode_args})
            set_tests_properties("EXAMPLE_READINESS_${example}_${mode}" PROPERTIES
                TIMEOUT 30 LABELS "examples;readiness"
                PASS_REGULAR_EXPRESSION "${example}:")
        endforeach()
    endif()
endforeach()

set(_readiness_python_enabled "${_holoscan_readiness_python_examples}")
if(HOLOSCAN_EXAMPLES_IN_SDK_BUILD)
    set(_readiness_python_enabled "${HOLOSCAN_BUILD_PYTHON_EXAMPLES}")
endif()
if(_readiness_python_enabled)
    if(HOLOSCAN_EXAMPLES_IN_SDK_BUILD)
        include("${holoscan_SOURCE_DIR}/python/holoscan/cmake/setup_dependencies.cmake")
    else()
        find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module Development.SABIModule)
        # Honor a caller's package choice; a broken hint must not select a different package.
        set(_readiness_nanobind_hint "${nanobind_DIR}")
        if(NOT _readiness_nanobind_hint AND DEFINED ENV{nanobind_DIR})
            set(_readiness_nanobind_hint "$ENV{nanobind_DIR}")
        endif()
        if(_readiness_nanobind_hint)
            find_package(nanobind 3.0.1 CONFIG REQUIRED
                PATHS "${_readiness_nanobind_hint}" NO_DEFAULT_PATH)
        else()
            find_package(nanobind 3.0.1 CONFIG QUIET)
            if(NOT nanobind_FOUND AND NOT nanobind_CONSIDERED_CONFIGS)
                execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
                    RESULT_VARIABLE _readiness_nanobind_result
                    OUTPUT_VARIABLE _readiness_nanobind_dir
                    OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET TIMEOUT 10)
                if(NOT _readiness_nanobind_result STREQUAL "0" OR NOT _readiness_nanobind_dir)
                    message(FATAL_ERROR
                        "Python readiness examples require nanobind 3.0.1 or newer. Install it "
                        "in ${Python_EXECUTABLE}'s environment or provide a valid nanobind_DIR.")
                endif()
                find_package(nanobind 3.0.1 CONFIG REQUIRED
                    PATHS "${_readiness_nanobind_dir}" NO_DEFAULT_PATH)
            elseif(NOT nanobind_FOUND)
                # Preserve the ordinary diagnostic for an incompatible CMake package.
                find_package(nanobind 3.0.1 CONFIG REQUIRED)
            endif()
        endif()
        unset(_readiness_nanobind_hint)
        unset(_readiness_nanobind_dir)
        unset(_readiness_nanobind_result)
        set(Python3_EXECUTABLE "${Python_EXECUTABLE}")
    endif()
    # Only the bundled third-party implementation suppresses diagnostics. The provider module
    # and public SDK headers retain the parent source/header tidy settings.
    nanobind_add_module(readiness_demo_native NB_STATIC STABLE_ABI NB_SUPPRESS_WARNINGS demo_native.cpp)
    target_compile_features(readiness_demo_native PRIVATE cxx_std_20)
    target_link_libraries(readiness_demo_native PRIVATE holoscan::essential Threads::Threads)
    set_target_properties(readiness_demo_native PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/python")
    holoscan_configure_example_install(readiness_demo_native)
    install(TARGETS readiness_demo_native
        LIBRARY DESTINATION "${HOLOSCAN_EXAMPLES_INSTALL_DIR}/external_readiness"
        COMPONENT holoscan-essential-examples)
    install(FILES readiness_demo.py async_readiness.py configured_capture.py callback_notifications.py
        DESTINATION "${HOLOSCAN_EXAMPLES_INSTALL_DIR}/external_readiness"
        COMPONENT holoscan-essential-examples)
    if(NOT HOLOSCAN_PYTHON_EXAMPLE_PACKAGE_DIR)
        set(HOLOSCAN_PYTHON_EXAMPLE_PACKAGE_DIR "${holoscan_PYTHON_PACKAGE_DIR}")
    endif()
    if(BUILD_TESTING)
        add_test(NAME EXAMPLE_READINESS_async
            COMMAND ${CMAKE_COMMAND} -E env
                "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}/python:${HOLOSCAN_PYTHON_EXAMPLE_PACKAGE_DIR}"
                "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/async_readiness.py")
        set_tests_properties(EXAMPLE_READINESS_async PROPERTIES
            TIMEOUT 30 LABELS "examples;readiness;python;asyncio")
        foreach(mode IN ITEMS default sleeping busy)
            add_test(NAME "EXAMPLE_READINESS_python_${mode}"
                COMMAND ${CMAKE_COMMAND} -E env
                    "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}/python:${HOLOSCAN_PYTHON_EXAMPLE_PACKAGE_DIR}"
                    "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/readiness_demo.py"
                    "--wait-mode=${mode}")
            set_tests_properties("EXAMPLE_READINESS_python_${mode}" PROPERTIES
                TIMEOUT 30 LABELS "examples;readiness;python")
            add_test(NAME "EXAMPLE_READINESS_capture_python_${mode}"
                COMMAND ${CMAKE_COMMAND} -E env
                    "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}/python:${HOLOSCAN_PYTHON_EXAMPLE_PACKAGE_DIR}"
                    "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/configured_capture.py"
                    "--wait-mode=${mode}")
            set_tests_properties("EXAMPLE_READINESS_capture_python_${mode}" PROPERTIES
                TIMEOUT 30 LABELS "examples;readiness;python;capture")
            add_test(NAME "EXAMPLE_READINESS_callback_python_${mode}"
                COMMAND ${CMAKE_COMMAND} -E env
                    "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}/python:${HOLOSCAN_PYTHON_EXAMPLE_PACKAGE_DIR}"
                    "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/callback_notifications.py"
                    "--wait-mode=${mode}")
            set_tests_properties("EXAMPLE_READINESS_callback_python_${mode}" PROPERTIES
                TIMEOUT 30 LABELS "examples;readiness;python;callback")
        endforeach()
    endif()
endif()
