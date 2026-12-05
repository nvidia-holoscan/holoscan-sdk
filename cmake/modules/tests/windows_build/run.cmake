# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 4.0)
file(MAKE_DIRECTORY "${TEST_ROOT}")
# Exercise every policy lane on each host; platform flags are explicit fixture inputs.
function(run_case name windows msvc)
    execute_process(COMMAND "${CMAKE_COMMAND}"
        -S "${CMAKE_CURRENT_LIST_DIR}" -B "${TEST_ROOT}/${name}"
        "-DHOLOSCAN_MODULE_DIR=${HOLOSCAN_MODULE_DIR}"
        "-DTEST_WINDOWS=${windows}" "-DTEST_MSVC=${msvc}"
        RESULT_VARIABLE _result OUTPUT_VARIABLE _out ERROR_VARIABLE _error)
    if(_result)
        message(FATAL_ERROR "${name} configure failed:\n${_out}\n${_error}")
    endif()
    file(READ "${TEST_ROOT}/${name}/c-options-C.txt" _c_options)
    file(READ "${TEST_ROOT}/${name}/cxx-options-CXX.txt" _cxx_options)
    if(_c_options MATCHES "/Zc:|/utf-8|/bigobj|-Xcompiler")
        message(FATAL_ERROR "MSVC C++/CUDA flags leaked to C: ${_c_options}")
    endif()
    if(msvc)
        foreach(_option IN ITEMS /Zc:__cplusplus /utf-8 /bigobj)
            if(NOT _option IN_LIST _cxx_options)
                message(FATAL_ERROR "CXX options omit ${_option}: ${_cxx_options}")
            endif()
        endforeach()
        if(_cxx_options MATCHES "-Xcompiler")
            message(FATAL_ERROR "CUDA driver flag leaked to CXX")
        endif()
    endif()
endfunction()

run_case(host OFF OFF)
run_case(windows_msvc ON ON)
run_case(windows_other ON OFF)
execute_process(COMMAND "${CMAKE_COMMAND}" --build "${TEST_ROOT}/host"
    RESULT_VARIABLE _result OUTPUT_VARIABLE _out ERROR_VARIABLE _error)
if(_result)
    message(FATAL_ERROR "Host policy probe did not build:\n${_out}\n${_error}")
endif()
foreach(_case IN ITEMS symlink_success symlink_windows_failure symlink_other_failure
        symlink_subproject symlink_in_source cuda_explicit cuda_missing_python cuda_native)
    # A Windows host need not grant symlink privileges; the forced-failure case still tests policy.
    if(WIN32 AND _case STREQUAL "symlink_success")
        continue()
    endif()
    execute_process(COMMAND "${CMAKE_COMMAND}"
        "-DHOLOSCAN_MODULE_DIR=${HOLOSCAN_MODULE_DIR}"
        "-DTEST_ROOT=${TEST_ROOT}/${_case}" "-DTEST_CASE=${_case}"
        -P "${CMAKE_CURRENT_LIST_DIR}/script_probe.cmake"
        RESULT_VARIABLE _result OUTPUT_VARIABLE _out ERROR_VARIABLE _error)
    if(_case STREQUAL "symlink_other_failure")
        if(NOT _result OR NOT _error MATCHES "Failed to create symbolic link")
            message(FATAL_ERROR "Non-Windows symlink failure was not fatal: ${_error}")
        endif()
    elseif(_case STREQUAL "cuda_missing_python")
        if(NOT _result OR NOT _error MATCHES "Python3 called with REQUIRED")
            message(FATAL_ERROR "Missing Python did not produce the expected diagnostic: ${_error}")
        endif()
    elseif(_result)
        message(FATAL_ERROR "${_case} failed:\n${_out}\n${_error}")
    endif()
    if(_case STREQUAL "symlink_windows_failure" AND NOT _error MATCHES "CMake Warning")
        message(FATAL_ERROR "Windows symlink failure did not warn")
    endif()
endforeach()
message(STATUS "Windows build policy fixtures passed (host execution; Windows/CUDA simulated)")
