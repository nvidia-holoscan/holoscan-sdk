# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Inspect only the selected prefix. A build-time package-directory setting does not mean that a
# native-only component install contains its Python payload, and host imports cannot fill that gap.
function(_holoscan_example_python_payload result package_directory module_name)
    set(available OFF)
    if(holoscan_PYTHON_PACKAGE_DIR
            AND EXISTS "${holoscan_PYTHON_PACKAGE_DIR}/${package_directory}/__init__.py")
        file(GLOB modules LIST_DIRECTORIES FALSE
            "${holoscan_PYTHON_PACKAGE_DIR}/${package_directory}/${module_name}*.so"
            "${holoscan_PYTHON_PACKAGE_DIR}/${package_directory}/${module_name}*.pyd"
            "${holoscan_PYTHON_PACKAGE_DIR}/${package_directory}/${module_name}*.dylib")
        foreach(module IN LISTS modules)
            if(EXISTS "${module}")
                set(available ON)
            endif()
        endforeach()
    endif()
    set(${result} "${available}" PARENT_SCOPE)
endfunction()

# Called once by an installed-source entry point, before Python/nanobind discovery. Automatic
# choices are normal variables so the next configure can distinguish them from an explicit cache
# override, even if that override has the same Boolean value as the previous automatic choice.
function(holoscan_configure_python_examples)
    cmake_parse_arguments(HCPE "READINESS_ONLY" "" "" ${ARGN})
    if(HCPE_UNPARSED_ARGUMENTS)
        message(FATAL_ERROR
            "holoscan_configure_python_examples received unknown arguments: ${HCPE_UNPARSED_ARGUMENTS}")
    endif()
    _holoscan_example_python_payload(core_available holoscan _core)
    _holoscan_example_python_payload(readiness_available holoscan/readiness _readiness)
    set(readiness_selected OFF)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        if(HCPE_READINESS_ONLY OR TARGET holoscan::essential)
            set(readiness_selected ON)
        endif()
    endif()

    set(explicit_override OFF)
    if(DEFINED HOLOSCAN_BUILD_PYTHON_EXAMPLES)
        set(explicit_override ON)
    else()
        set(HOLOSCAN_BUILD_PYTHON_EXAMPLES "${core_available}")
        if(HCPE_READINESS_ONLY AND NOT readiness_available)
            set(HOLOSCAN_BUILD_PYTHON_EXAMPLES OFF)
        endif()
    endif()
    if(HOLOSCAN_BUILD_PYTHON_EXAMPLES AND explicit_override)
        if(NOT core_available)
            message(FATAL_ERROR
                "HOLOSCAN_BUILD_PYTHON_EXAMPLES=ON requires the selected SDK's Core Python "
                "facade and extension in ${holoscan_PYTHON_PACKAGE_DIR}")
        endif()
        if(readiness_selected AND NOT readiness_available)
            message(FATAL_ERROR
                "HOLOSCAN_BUILD_PYTHON_EXAMPLES=ON requires the selected SDK's readiness "
                "Python facade and extension in ${holoscan_PYTHON_PACKAGE_DIR}")
        endif()
    endif()
    set(readiness_enabled OFF)
    if(HOLOSCAN_BUILD_PYTHON_EXAMPLES AND core_available AND readiness_available
            AND readiness_selected)
        set(readiness_enabled ON)
    endif()
    set(HOLOSCAN_BUILD_PYTHON_EXAMPLES "${HOLOSCAN_BUILD_PYTHON_EXAMPLES}" PARENT_SCOPE)
    set(_holoscan_python_examples_explicit "${explicit_override}" PARENT_SCOPE)
    set(_holoscan_readiness_python_examples "${readiness_enabled}" PARENT_SCOPE)
endfunction()

function(holoscan_configure_example_install target)
    set(one_value_args RUNTIME_DESTINATION)
    cmake_parse_arguments(HCEI "" "${one_value_args}" "" ${ARGN})
    if(HCEI_UNPARSED_ARGUMENTS)
        message(FATAL_ERROR
            "holoscan_configure_example_install received unknown arguments: "
            "${HCEI_UNPARSED_ARGUMENTS}")
    endif()
    if(NOT HCEI_RUNTIME_DESTINATION)
        file(RELATIVE_PATH HCEI_EXAMPLE_RELATIVE_DIR
            "${HOLOSCAN_EXAMPLES_SOURCE_DIR}"
            "${CMAKE_CURRENT_SOURCE_DIR}")
        set(HCEI_RUNTIME_DESTINATION
            "${HOLOSCAN_EXAMPLES_INSTALL_DIR}/${HCEI_EXAMPLE_RELATIVE_DIR}")
    endif()
    # Installed C++ binaries mirror their source directory under holoscan/examples:
    #
    #   <prefix>/<libdir>/holoscan/examples/<example path>/cpp/<binary>
    #
    # The SDK libraries live in <prefix>/<libdir>. Compute the path from the
    # runtime destination so each ../ corresponds to one layout component and
    # nested examples remain relocatable without LD_LIBRARY_PATH.
    file(RELATIVE_PATH HCEI_LIBDIR_RELATIVE_PATH
        "/${HCEI_RUNTIME_DESTINATION}"
        "/${CMAKE_INSTALL_LIBDIR}")
    set_target_properties(${target} PROPERTIES
        INSTALL_RPATH "$ORIGIN/${HCEI_LIBDIR_RELATIVE_PATH}")
endfunction()

# Register one runnable Python example for both the SDK build and installed-source consumers.
#
# ARGS are passed to the script by the test. SDK modules that ship examples outside the Core
# examples tree pass INSTALL_DESTINATION and INSTALL_COMPONENT (defaults: the mirrored Core
# examples path and holoscan-core-examples) and list their Python provider targets in DEPENDS, so
# building only the example target also builds the packages it imports.
function(holoscan_add_python_example)
    set(one_value_args NAME SCRIPT TEST_NAME TIMEOUT INSTALL_DESTINATION INSTALL_COMPONENT)
    set(multi_value_args LABELS ARGS DEPENDS)
    cmake_parse_arguments(HPE "" "${one_value_args}" "${multi_value_args}" ${ARGN})
    if(HPE_UNPARSED_ARGUMENTS)
        message(FATAL_ERROR
            "holoscan_add_python_example received unknown arguments: ${HPE_UNPARSED_ARGUMENTS}")
    endif()
    foreach(required_argument IN ITEMS NAME SCRIPT TEST_NAME)
        if(NOT HPE_${required_argument})
            message(FATAL_ERROR "holoscan_add_python_example requires ${required_argument}")
        endif()
    endforeach()
    if(NOT HPE_TIMEOUT)
        set(HPE_TIMEOUT 30)
    endif()
    if(NOT HPE_INSTALL_COMPONENT)
        set(HPE_INSTALL_COMPONENT holoscan-core-examples)
    endif()

    find_package(Python3 3.12 REQUIRED COMPONENTS Interpreter)
    if(NOT DEFINED HOLOSCAN_PYTHON_EXAMPLE_PACKAGE_DIR AND DEFINED HOLOSCAN_PYTHON_MODULE_ROOT)
        # SDK modules are configured before examples/ sets the package directory; the SDK build
        # stages every Python package under this root.
        set(HOLOSCAN_PYTHON_EXAMPLE_PACKAGE_DIR "${HOLOSCAN_PYTHON_MODULE_ROOT}")
        set(HOLOSCAN_EXAMPLES_IN_SDK_BUILD ON)
    elseif(NOT DEFINED HOLOSCAN_PYTHON_EXAMPLE_PACKAGE_DIR)
        find_package(holoscan REQUIRED)
        if(NOT holoscan_PYTHON_PACKAGE_DIR)
            message(FATAL_ERROR
                "The selected Holoscan SDK package does not provide Python bindings")
        endif()
        set(HOLOSCAN_PYTHON_EXAMPLE_PACKAGE_DIR "${holoscan_PYTHON_PACKAGE_DIR}")
        set(HOLOSCAN_EXAMPLES_IN_SDK_BUILD OFF)
    endif()

    if(NOT HOLOSCAN_EXAMPLES_IN_SDK_BUILD)
        if(NOT EXISTS "${HOLOSCAN_PYTHON_EXAMPLE_PACKAGE_DIR}/holoscan/__init__.py")
            message(FATAL_ERROR
                "The installed Holoscan Python package is missing from "
                "${HOLOSCAN_PYTHON_EXAMPLE_PACKAGE_DIR}")
        endif()
        file(GLOB core_modules LIST_DIRECTORIES FALSE
            "${HOLOSCAN_PYTHON_EXAMPLE_PACKAGE_DIR}/holoscan/_core*.so"
            "${HOLOSCAN_PYTHON_EXAMPLE_PACKAGE_DIR}/holoscan/_core*.pyd"
            "${HOLOSCAN_PYTHON_EXAMPLE_PACKAGE_DIR}/holoscan/_core*.dylib")
        if(NOT core_modules)
            message(FATAL_ERROR
                "The installed Holoscan Python package does not include its Core extension")
        endif()
    endif()

    set(example_source "${CMAKE_CURRENT_SOURCE_DIR}/${HPE_SCRIPT}")
    add_custom_target(python_${HPE_NAME} ALL SOURCES "${example_source}")
    if(HOLOSCAN_EXAMPLES_IN_SDK_BUILD)
        set_property(GLOBAL APPEND PROPERTY
            HOLOSCAN_PYTHON_EXAMPLE_TARGETS python_${HPE_NAME})
    endif()
    if(HPE_DEPENDS)
        add_dependencies(python_${HPE_NAME} ${HPE_DEPENDS})
    endif()

    if(BUILD_TESTING)
        # Execute the source file directly so build-tree and installed-source consumers exercise
        # the same public import path.
        add_test(NAME ${HPE_TEST_NAME}
            COMMAND ${CMAKE_COMMAND} -E env
                "PYTHONPATH=${HOLOSCAN_PYTHON_EXAMPLE_PACKAGE_DIR}"
                "PYTHONUNBUFFERED=1"
                "${Python3_EXECUTABLE}" "${example_source}" ${HPE_ARGS}
            WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
        )
        set_tests_properties(${HPE_TEST_NAME} PROPERTIES
            FAIL_REGULAR_EXPRESSION "Fatal Python error"
            LABELS "${HPE_LABELS}"
            TIMEOUT ${HPE_TIMEOUT}
        )
    endif()

    if(HOLOSCAN_EXAMPLES_IN_SDK_BUILD AND HOLOSCAN_INSTALL_EXAMPLE_SOURCE)
        if(NOT HPE_INSTALL_DESTINATION)
            file(RELATIVE_PATH example_relative_dir
                "${HOLOSCAN_EXAMPLES_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}")
            set(HPE_INSTALL_DESTINATION "${HOLOSCAN_EXAMPLES_INSTALL_DIR}/${example_relative_dir}")
        endif()
        install(FILES "${example_source}"
            DESTINATION "${HPE_INSTALL_DESTINATION}"
            COMPONENT ${HPE_INSTALL_COMPONENT})
    endif()
endfunction()

# Tutorial compiles use application defaults; their tests require complete evidence.
function(holoscan_require_example_contract_evidence)
    if(NOT BUILD_TESTING)
        return()
    endif()
    get_property(contract_tests DIRECTORY PROPERTY TESTS)
    if(NOT contract_tests)
        message(FATAL_ERROR
            "holoscan_require_example_contract_evidence requires registered tests in ${CMAKE_CURRENT_SOURCE_DIR}")
    endif()
    set_property(TEST ${contract_tests} APPEND PROPERTY
        FAIL_REGULAR_EXPRESSION "PORT_CONTRACT_RELAXED")
endfunction()
