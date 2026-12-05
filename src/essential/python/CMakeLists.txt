# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Remove only this build tree's retired experimental provider artifacts. Installed old wheels
# are diagnosed by the Core facade; configuration never mutates an installation prefix.
file(REMOVE_RECURSE
    "${HOLOSCAN_PYTHON_MODULE_ROOT}/holoscan_readiness"
    "${HOLOSCAN_PYTHON_MODULE_ROOT}/holoscan_rdma_readiness"
    "${HOLOSCAN_PYTHON_MODULE_ROOT}/holoscan_readiness-${PROJECT_VERSION}.dist-info"
    "${HOLOSCAN_PYTHON_MODULE_ROOT}/holoscan_rdma_readiness-${PROJECT_VERSION}.dist-info")

# Providers use this helper with the matching Core Python bridge headers.
install(FILES "${holoscan_SOURCE_DIR}/include/holoscan/python/callback_binding.hpp"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/holoscan/python" COMPONENT holoscan-essential-python_libs)

set(_readiness_package "${HOLOSCAN_PYTHON_MODULE_ROOT}/holoscan/readiness")
set(_readiness_install "${HOLOSCAN_PYTHON_INSTALL_DIR}/holoscan/readiness")
set(_readiness_files __init__.py)
if(HOLOSCAN_BUILD_PYTHON_STUBS)
    list(APPEND _readiness_files __init__.pyi py.typed)
endif()
foreach(package_file IN LISTS _readiness_files)
    configure_file("${holoscan_SOURCE_DIR}/python/holoscan/readiness/${package_file}"
        "${_readiness_package}/${package_file}" COPYONLY)
    install(FILES "${_readiness_package}/${package_file}"
        DESTINATION "${_readiness_install}" COMPONENT holoscan-essential-python_libs)
endforeach()

nanobind_add_module(holoscan_essential_python NB_STATIC STABLE_ABI readiness.cpp callback.cpp)
target_link_libraries(holoscan_essential_python PRIVATE holoscan::essential)
target_include_directories(holoscan_essential_python PRIVATE
    "${holoscan_SOURCE_DIR}/src" "${holoscan_SOURCE_DIR}/python/holoscan/core")
file(RELATIVE_PATH _readiness_install_lib_relative "/${_readiness_install}" "/${CMAKE_INSTALL_LIBDIR}")
set_target_properties(holoscan_essential_python PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${_readiness_package}"
    OUTPUT_NAME _readiness
    BUILD_RPATH "\$ORIGIN/../../../../lib"
    INSTALL_RPATH "\$ORIGIN/${_readiness_install_lib_relative}")
add_dependencies(holoscan-python holoscan_essential_python)
install(TARGETS holoscan_essential_python
    LIBRARY DESTINATION "${_readiness_install}" COMPONENT holoscan-essential-python_libs)


if(HOLOSCAN_BUILD_PYTHON_STUBS)
    holoscan_add_nanobind_stubs(
        TARGET holoscan-essential-python-stubs ALL
        MODULE holoscan.readiness
        OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/generated-readiness.pyi"
        EXTENSION_TARGETS holoscan_core_python holoscan_essential_python
        PYTHON_EXECUTABLE "${Python3_EXECUTABLE}"
        PYTHON_PATH "${HOLOSCAN_PYTHON_MODULE_ROOT}"
        GENERATOR_SCRIPT "${_holoscan_nanobind_stubgen}"
        DEPENDS "${_readiness_package}/__init__.py")
    holoscan_add_nanobind_stubs(
        TARGET holoscan-essential-python-native-stubs ALL
        MODULE holoscan.readiness._readiness
        OUTPUT "${_readiness_package}/_readiness.pyi"
        EXTENSION_TARGETS holoscan_core_python holoscan_essential_python
        PYTHON_EXECUTABLE "${Python3_EXECUTABLE}"
        PYTHON_PATH "${HOLOSCAN_PYTHON_MODULE_ROOT}"
        GENERATOR_SCRIPT "${_holoscan_nanobind_stubgen}")
    install(FILES "${_readiness_package}/_readiness.pyi"
        DESTINATION "${_readiness_install}" COMPONENT holoscan-essential-python_libs)
    list(APPEND _readiness_files _readiness.pyi)
    add_dependencies(holoscan-python holoscan-essential-python-stubs
        holoscan-essential-python-native-stubs)
    add_custom_target(check-holoscan-essential-python-stubs
        COMMAND "${Python3_EXECUTABLE}" "${holoscan_SOURCE_DIR}/python/holoscan/_tools/check_stub_coverage.py"
            --generated "${CMAKE_CURRENT_BINARY_DIR}/generated-readiness.pyi"
            --committed "${holoscan_SOURCE_DIR}/python/holoscan/readiness/__init__.pyi"
        DEPENDS holoscan-essential-python-stubs)
endif()

if(HOLOSCAN_BUILD_TESTS AND BUILD_TESTING)
    nanobind_add_module(holoscan_callback_test_support STABLE_ABI tests/callback_test_support.cpp)
    target_link_libraries(holoscan_callback_test_support PRIVATE holoscan::essential)
    target_include_directories(holoscan_callback_test_support PRIVATE
        "${holoscan_SOURCE_DIR}/python/holoscan/core")
    set_target_properties(holoscan_callback_test_support PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${HOLOSCAN_PYTHON_MODULE_ROOT}"
        OUTPUT_NAME _callback_test_support BUILD_RPATH "\$ORIGIN/../../lib")
    add_dependencies(holoscan-python holoscan_callback_test_support)
    nanobind_add_module(holoscan_bridge_test_support STABLE_ABI
        tests/bridge_test_support.cpp tests/bridge_gil_probe.cpp)
    target_link_libraries(holoscan_bridge_test_support PRIVATE holoscan::essential holoscan::rdma_readiness)
    target_include_directories(holoscan_bridge_test_support PRIVATE
        "${holoscan_SOURCE_DIR}/python/holoscan/core")
    set_target_properties(holoscan_bridge_test_support PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${HOLOSCAN_PYTHON_MODULE_ROOT}"
        OUTPUT_NAME _bridge_test_support BUILD_RPATH "\$ORIGIN/../../lib")
    add_dependencies(holoscan-python holoscan_bridge_test_support)
    nanobind_add_module(holoscan_condition_bridge_mismatch_support STABLE_ABI
        NB_DOMAIN holoscan_test_condition_bridge_mismatch tests/condition_bridge_mismatch.cpp)
    target_link_libraries(holoscan_condition_bridge_mismatch_support PRIVATE holoscan::core)
    set_target_properties(holoscan_condition_bridge_mismatch_support PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${HOLOSCAN_PYTHON_MODULE_ROOT}"
        OUTPUT_NAME _condition_bridge_mismatch_support BUILD_RPATH "\$ORIGIN/../../lib")
    add_dependencies(holoscan-python holoscan_condition_bridge_mismatch_support)
    add_test(NAME python-essential.bridge_compatibility
        COMMAND "${Python3_EXECUTABLE}" -m pytest -q
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_bridge_compatibility.py")
    set_tests_properties(python-essential.bridge_compatibility PROPERTIES
        ENVIRONMENT "PYTHONPATH=${HOLOSCAN_PYTHON_MODULE_ROOT}"
        TIMEOUT 60 LABELS "python;essential;unit")
    add_test(NAME python-essential.callback_readiness
        COMMAND "${Python3_EXECUTABLE}" -m pytest -q
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_callback_readiness.py")
    set_tests_properties(python-essential.callback_readiness PROPERTIES
        ENVIRONMENT "PYTHONPATH=${HOLOSCAN_PYTHON_MODULE_ROOT}"
        TIMEOUT 60 LABELS "python;essential;unit")
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        add_test(NAME python-essential.fd_readiness
            COMMAND "${Python3_EXECUTABLE}" -m pytest -q "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_fd_readiness.py")
        set_tests_properties(python-essential.fd_readiness PROPERTIES
            ENVIRONMENT "PYTHONPATH=${HOLOSCAN_PYTHON_MODULE_ROOT}"
            TIMEOUT 60 LABELS "python;essential;unit")
        # Native fixture resources are deliberately absent from installed packages.
        add_test(NAME python-essential.fd_resource_readiness
            COMMAND "${Python3_EXECUTABLE}" -m pytest -q
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_fd_resource_readiness.py")
        set_tests_properties(python-essential.fd_resource_readiness PROPERTIES
            ENVIRONMENT "PYTHONPATH=${HOLOSCAN_PYTHON_MODULE_ROOT}"
            TIMEOUT 60 LABELS "python;essential;unit")
    endif()
    add_test(NAME python-essential.prepare-installed-package
        COMMAND "${CMAKE_COMMAND}"
            "-DHOLOSCAN_BUILD_DIR=${holoscan_BINARY_DIR}"
            "-DHOLOSCAN_INSTALL_PREFIX=${CMAKE_CURRENT_BINARY_DIR}/installed-python"
            "-DHOLOSCAN_INSTALL_LIBDIR=${CMAKE_INSTALL_LIBDIR}"
            "-DHOLOSCAN_PYTHON_VERSION=${Python3_VERSION_MAJOR}.${Python3_VERSION_MINOR}"
            "-DHOLOSCAN_PYTHON_EXTENSION_SUFFIX=$<TARGET_PROPERTY:holoscan_core_python,SUFFIX>"
            "-DHOLOSCAN_REQUIRE_TYPING=${HOLOSCAN_BUILD_PYTHON_STUBS}"
            "-DHOLOSCAN_CORE_INSTALL_PREPARE=${holoscan_SOURCE_DIR}/python/tests/core/prepare_installed_python.cmake"
            "-DHOLOSCAN_CALLBACK_TEST_SUPPORT=$<TARGET_FILE:holoscan_callback_test_support>"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/prepare_installed_python.cmake")
    set_tests_properties(python-essential.prepare-installed-package PROPERTIES
        FIXTURES_SETUP python_essential_installed_package)
    set(_readiness_installed_python
        "${CMAKE_CURRENT_BINARY_DIR}/installed-python/${HOLOSCAN_PYTHON_INSTALL_DIR}")
    set(_readiness_installed_environment
        "PYTHONPATH=${_readiness_installed_python};LD_LIBRARY_PATH=${CMAKE_CURRENT_BINARY_DIR}/installed-python/${CMAKE_INSTALL_LIBDIR}")
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        add_test(NAME python-essential.installed-fd
            COMMAND "${Python3_EXECUTABLE}" -m pytest -q "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_fd_readiness.py")
        set_tests_properties(python-essential.installed-fd PROPERTIES
            FIXTURES_REQUIRED python_essential_installed_package
            ENVIRONMENT "${_readiness_installed_environment}" TIMEOUT 60)
    endif()
    add_test(NAME python-essential.installed-callback
        COMMAND "${Python3_EXECUTABLE}" -m pytest -q
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_callback_readiness.py")
    set_tests_properties(python-essential.installed-callback PROPERTIES
        FIXTURES_REQUIRED python_essential_installed_package
        ENVIRONMENT "${_readiness_installed_environment}" TIMEOUT 60)
    if(HOLOSCAN_BUILD_PYTHON_STUBS)
        add_test(NAME python-essential.stubtest
            COMMAND "${Python3_EXECUTABLE}" -m mypy.stubtest holoscan.readiness
                --allowlist "${CMAKE_CURRENT_SOURCE_DIR}/stubtest_allowlist.txt")
        add_test(NAME python-essential.type_completeness
            COMMAND "${Python3_EXECUTABLE}" "${holoscan_SOURCE_DIR}/python/holoscan/_tools/check_type_completeness.py"
                holoscan.readiness --minimum 100)
        set_tests_properties(python-essential.stubtest python-essential.type_completeness PROPERTIES
            FIXTURES_REQUIRED python_essential_installed_package
            ENVIRONMENT "${_readiness_installed_environment}")
    endif()
endif()

add_subdirectory(rdma)

if(HOLOSCAN_BUILD_TESTS AND BUILD_TESTING)
    # Separate provider project: only installed public headers and imported SDK targets.
    include("${holoscan_SOURCE_DIR}/tests/cmake/consumer_test.cmake")
    set(_bridge_provider_targets
        holoscan-python-init holoscan-python-graph-stubs holoscan_core_python
        holoscan_essential_python holoscan_rdma_python
        holoscan-essential-python-native-stubs holoscan-rdma-python-native-stubs)
    if(NOT HOLOSCAN_BUILD_PYTHON_STUBS)
        list(REMOVE_ITEM _bridge_provider_targets holoscan-python-graph-stubs
            holoscan-essential-python-native-stubs holoscan-rdma-python-native-stubs)
    endif()
    get_property(_bridge_schema_targets GLOBAL PROPERTY HOLOSCAN_PYTHON_SCHEMA_INSTALL_TARGETS)
    foreach(_schema IN LISTS _bridge_schema_targets)
        get_target_property(_component "${_schema}" HOLOSCAN_FLATBUFFER_PYTHON_INSTALL_COMPONENT)
        get_target_property(_codec "${_schema}" HOLOSCAN_FLATBUFFER_PYTHON_CODEC_TARGET)
        if(_component STREQUAL "holoscan-python_libs" AND _codec AND NOT _codec MATCHES "-NOTFOUND$")
            list(APPEND _bridge_provider_targets "${_codec}")
        endif()
    endforeach()
    set(_bridge_provider_work "${CMAKE_CURRENT_BINARY_DIR}/installed_bridge_provider")
    file(WRITE "${_bridge_provider_work}/dependencies.cmake"
        "set(nanobind_DIR [==[${nanobind_SOURCE_DIR}/cmake]==] CACHE PATH \"\")\n")
    # REQ: PY-API-048
    holoscan_add_installed_consumer_test(
        python-essential.installed_bridge_provider
        SOURCE_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/tests/installed_bridge_provider"
        WORKING_DIRECTORY "${_bridge_provider_work}"
        CMAKE_ARGS
            "-DHOLOSCAN_EXTRA_BUILD_TARGETS=${_bridge_provider_targets}"
            "-DHOLOSCAN_EXTRA_INSTALL_COMPONENTS=holoscan-python_libs;holoscan-essential;holoscan-essential-python_libs;holoscan-rdma-readiness;holoscan-rdma-readiness-python_libs"
            "-DHOLOSCAN_CONSUMER_INITIAL_CACHE=${_bridge_provider_work}/dependencies.cmake"
        LABELS python)
    # Reuse the completed SDK with an Essential-only prefix: no RDMA target or headers
    # can satisfy an accidental callback-provider include dependency.
    set(_callback_provider_targets ${_bridge_provider_targets})
    list(REMOVE_ITEM _callback_provider_targets holoscan_rdma_python
        holoscan-rdma-python-native-stubs)
    holoscan_add_installed_consumer_test(
        python-essential.installed_callback_header_closure
        SOURCE_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/tests/installed_bridge_provider"
        WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/installed_callback_provider"
        CMAKE_ARGS
            "-DHOLOSCAN_EXTRA_BUILD_TARGETS=${_callback_provider_targets}"
            "-DHOLOSCAN_EXTRA_INSTALL_COMPONENTS=holoscan-python_libs;holoscan-essential;holoscan-essential-python_libs"
            "-DHOLOSCAN_CONSUMER_INITIAL_CACHE=${_bridge_provider_work}/dependencies.cmake"
        CONFIGURE_ARGS "-DHOLOSCAN_TEST_CALLBACK_ONLY=ON"
        LABELS python)
    unset(_callback_provider_targets)
    unset(_bridge_provider_targets)
    unset(_bridge_provider_work)
    unset(_bridge_schema_targets)
    unset(_schema)
    unset(_component)
    unset(_codec)
endif()
