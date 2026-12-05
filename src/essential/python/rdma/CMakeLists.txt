# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Providers use this helper with the matching Core Python bridge headers.
install(FILES "${holoscan_SOURCE_DIR}/include/holoscan/python/rdma_binding.hpp"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/holoscan/python" COMPONENT holoscan-rdma-readiness-python_libs)

set(_rdma_package "${HOLOSCAN_PYTHON_MODULE_ROOT}/holoscan/rdma_readiness")
set(_rdma_install "${HOLOSCAN_PYTHON_INSTALL_DIR}/holoscan/rdma_readiness")
set(_rdma_files __init__.py)
if(HOLOSCAN_BUILD_PYTHON_STUBS)
    list(APPEND _rdma_files __init__.pyi py.typed)
endif()
foreach(package_file IN LISTS _rdma_files)
    configure_file("${holoscan_SOURCE_DIR}/python/holoscan/rdma_readiness/${package_file}" "${_rdma_package}/${package_file}" COPYONLY)
    install(FILES "${_rdma_package}/${package_file}" DESTINATION "${_rdma_install}"
        COMPONENT holoscan-rdma-readiness-python_libs)
endforeach()
nanobind_add_module(holoscan_rdma_python NB_STATIC STABLE_ABI ../rdma.cpp)
target_link_libraries(holoscan_rdma_python PRIVATE holoscan::rdma_readiness)
target_include_directories(holoscan_rdma_python PRIVATE
    "${holoscan_SOURCE_DIR}/src" "${holoscan_SOURCE_DIR}/python/holoscan/core")
file(RELATIVE_PATH _rdma_install_lib_relative "/${_rdma_install}" "/${CMAKE_INSTALL_LIBDIR}")
set_target_properties(holoscan_rdma_python PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${_rdma_package}" OUTPUT_NAME _rdma_readiness
    BUILD_RPATH "\$ORIGIN/../../../../lib" INSTALL_RPATH "\$ORIGIN/${_rdma_install_lib_relative}")
add_dependencies(holoscan-python holoscan_rdma_python)
install(TARGETS holoscan_rdma_python LIBRARY DESTINATION "${_rdma_install}"
    COMPONENT holoscan-rdma-readiness-python_libs)

if(HOLOSCAN_BUILD_PYTHON_STUBS)
    holoscan_add_nanobind_stubs(TARGET holoscan-rdma-python-stubs ALL
        MODULE holoscan.rdma_readiness OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/generated-rdma.pyi"
        EXTENSION_TARGETS holoscan_core_python holoscan_rdma_python
        PYTHON_EXECUTABLE "${Python3_EXECUTABLE}" PYTHON_PATH "${HOLOSCAN_PYTHON_MODULE_ROOT}"
        GENERATOR_SCRIPT "${_holoscan_nanobind_stubgen}" DEPENDS "${_rdma_package}/__init__.py")
    holoscan_add_nanobind_stubs(TARGET holoscan-rdma-python-native-stubs ALL
        MODULE holoscan.rdma_readiness._rdma_readiness OUTPUT "${_rdma_package}/_rdma_readiness.pyi"
        EXTENSION_TARGETS holoscan_core_python holoscan_rdma_python
        PYTHON_EXECUTABLE "${Python3_EXECUTABLE}" PYTHON_PATH "${HOLOSCAN_PYTHON_MODULE_ROOT}"
        GENERATOR_SCRIPT "${_holoscan_nanobind_stubgen}")
    install(FILES "${_rdma_package}/_rdma_readiness.pyi" DESTINATION "${_rdma_install}"
        COMPONENT holoscan-rdma-readiness-python_libs)
    list(APPEND _rdma_files _rdma_readiness.pyi)
    add_dependencies(holoscan-python holoscan-rdma-python-stubs holoscan-rdma-python-native-stubs)
    add_custom_target(check-holoscan-rdma-python-stubs
        COMMAND "${Python3_EXECUTABLE}" "${holoscan_SOURCE_DIR}/python/holoscan/_tools/check_stub_coverage.py"
            --generated "${CMAKE_CURRENT_BINARY_DIR}/generated-rdma.pyi"
            --committed "${holoscan_SOURCE_DIR}/python/holoscan/rdma_readiness/__init__.pyi"
        DEPENDS holoscan-rdma-python-stubs)
endif()
if(HOLOSCAN_BUILD_TESTS AND BUILD_TESTING)
    set(_rdma_fixture_loader_path "")
    if(HOLOSCAN_RDMA_WITH_IBVERBS)
        # The fixture DSO is never installed or packaged. Separate test processes select it via the
        # loader path; production bindings use only the normal typed native-provider bridge.
        add_library(holoscan_rdma_verbs_fixture SHARED ../tests/rdma_verbs_fixture.cpp)
        target_include_directories(holoscan_rdma_verbs_fixture PRIVATE ${HOLOSCAN_IBVERBS_INCLUDE_DIR})
        set_target_properties(holoscan_rdma_verbs_fixture PROPERTIES
            CXX_VISIBILITY_PRESET default OUTPUT_NAME ibverbs SOVERSION 1
            LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/verbs-fixture")
        set(_rdma_fixture_loader_path "$<TARGET_FILE_DIR:holoscan_rdma_verbs_fixture>")
    endif()
    nanobind_add_module(holoscan_rdma_test_support STABLE_ABI ../tests/rdma_test_support.cpp)
    target_link_libraries(holoscan_rdma_test_support PRIVATE holoscan::rdma_readiness ${CMAKE_DL_LIBS})
    target_compile_definitions(holoscan_rdma_test_support PRIVATE
        HOLOSCAN_TEST_RDMA_HAS_HEADERS=$<BOOL:${HOLOSCAN_RDMA_WITH_IBVERBS}>)
    if(HOLOSCAN_RDMA_WITH_IBVERBS)
        target_include_directories(holoscan_rdma_test_support PRIVATE ${HOLOSCAN_IBVERBS_INCLUDE_DIR})
        add_dependencies(holoscan_rdma_test_support holoscan_rdma_verbs_fixture)
    endif()
    set_target_properties(holoscan_rdma_test_support PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${HOLOSCAN_PYTHON_MODULE_ROOT}"
        OUTPUT_NAME _rdma_test_support BUILD_RPATH "\$ORIGIN/../../lib")
    add_dependencies(holoscan-python holoscan_rdma_test_support)
    set(_rdma_build_test_environment "PYTHONPATH=${HOLOSCAN_PYTHON_MODULE_ROOT}")
    set(_rdma_installed_loader_path "${CMAKE_CURRENT_BINARY_DIR}/installed-python/${CMAKE_INSTALL_LIBDIR}")
    if(HOLOSCAN_RDMA_WITH_IBVERBS)
        list(APPEND _rdma_build_test_environment "LD_LIBRARY_PATH=${_rdma_fixture_loader_path}")
        string(APPEND _rdma_installed_loader_path ":${_rdma_fixture_loader_path}")
    endif()
    add_test(NAME python-rdma.readiness COMMAND "${Python3_EXECUTABLE}" -m pytest -q
        "${CMAKE_CURRENT_SOURCE_DIR}/../tests/test_rdma_readiness.py")
    set_tests_properties(python-rdma.readiness PROPERTIES
        ENVIRONMENT "${_rdma_build_test_environment}" TIMEOUT 60 LABELS "python;rdma;unit")
    add_test(NAME python-rdma.prepare-installed-package COMMAND "${CMAKE_COMMAND}"
        "-DHOLOSCAN_BUILD_DIR=${holoscan_BINARY_DIR}"
        "-DHOLOSCAN_INSTALL_PREFIX=${CMAKE_CURRENT_BINARY_DIR}/installed-python"
        "-DHOLOSCAN_INSTALL_LIBDIR=${CMAKE_INSTALL_LIBDIR}"
        "-DHOLOSCAN_PYTHON_VERSION=${Python3_VERSION_MAJOR}.${Python3_VERSION_MINOR}"
        "-DHOLOSCAN_PYTHON_EXTENSION_SUFFIX=$<TARGET_PROPERTY:holoscan_core_python,SUFFIX>"
        "-DHOLOSCAN_REQUIRE_TYPING=${HOLOSCAN_BUILD_PYTHON_STUBS}"
        "-DHOLOSCAN_PYTHON_INSTALL_DIR=${HOLOSCAN_PYTHON_INSTALL_DIR}"
        "-DHOLOSCAN_CORE_INSTALL_PREPARE=${holoscan_SOURCE_DIR}/python/tests/core/prepare_installed_python.cmake"
        "-DHOLOSCAN_RDMA_TEST_SUPPORT=$<TARGET_FILE:holoscan_rdma_test_support>"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/prepare_installed_python.cmake")
    set_tests_properties(python-rdma.prepare-installed-package PROPERTIES
        FIXTURES_SETUP python_rdma_installed_package)
    add_test(NAME python-rdma.installed-readiness COMMAND "${Python3_EXECUTABLE}" -m pytest -q
        "${CMAKE_CURRENT_SOURCE_DIR}/../tests/test_rdma_readiness.py")
    set_tests_properties(python-rdma.installed-readiness PROPERTIES
        FIXTURES_REQUIRED python_rdma_installed_package TIMEOUT 60
        ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}/installed-python/${HOLOSCAN_PYTHON_INSTALL_DIR};LD_LIBRARY_PATH=${_rdma_installed_loader_path}")
    if(HOLOSCAN_BUILD_PYTHON_STUBS)
        add_test(NAME python-rdma.stubtest COMMAND "${Python3_EXECUTABLE}" -m mypy.stubtest
            holoscan.rdma_readiness --allowlist "${CMAKE_CURRENT_SOURCE_DIR}/stubtest_allowlist.txt")
        add_test(NAME python-rdma.type_completeness COMMAND "${Python3_EXECUTABLE}"
            "${holoscan_SOURCE_DIR}/python/holoscan/_tools/check_type_completeness.py"
            holoscan.rdma_readiness --minimum 100)
        set_tests_properties(python-rdma.stubtest python-rdma.type_completeness PROPERTIES
            FIXTURES_REQUIRED python_rdma_installed_package
            ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}/installed-python/${HOLOSCAN_PYTHON_INSTALL_DIR};LD_LIBRARY_PATH=${CMAKE_CURRENT_BINARY_DIR}/installed-python/${CMAKE_INSTALL_LIBDIR}" TIMEOUT 60)
    endif()
endif()
