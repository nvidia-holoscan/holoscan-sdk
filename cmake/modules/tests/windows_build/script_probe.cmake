# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 4.0)
list(APPEND CMAKE_MODULE_PATH "${HOLOSCAN_MODULE_DIR}")
include(HoloscanTargetConfiguration)
file(MAKE_DIRECTORY "${TEST_ROOT}/source/scripts" "${TEST_ROOT}/binary")
set(holoscan_SOURCE_DIR "${TEST_ROOT}/source")
set(holoscan_BINARY_DIR "${TEST_ROOT}/binary")
set(CMAKE_BINARY_DIR "${holoscan_BINARY_DIR}")
set(holoscan_IS_TOP_LEVEL TRUE)
if(TEST_CASE MATCHES "^symlink")
    set(WIN32 FALSE)
    if(TEST_CASE STREQUAL "symlink_windows_failure")
        set(WIN32 TRUE)
    endif()
    if(TEST_CASE MATCHES "failure$")
        # A nonempty directory cannot be replaced by create_symlink, on any host.
        file(MAKE_DIRECTORY "${holoscan_SOURCE_DIR}/compile_commands.json")
        file(WRITE "${holoscan_SOURCE_DIR}/compile_commands.json/blocker" "occupied")
    elseif(TEST_CASE STREQUAL "symlink_subproject")
        set(holoscan_IS_TOP_LEVEL FALSE)
    elseif(TEST_CASE STREQUAL "symlink_in_source")
        set(holoscan_BINARY_DIR "${holoscan_SOURCE_DIR}")
    endif()
    holoscan_prepare_compile_commands()
    if(TEST_CASE STREQUAL "symlink_success")
        file(READ_SYMLINK "${holoscan_SOURCE_DIR}/compile_commands.json" _link)
        if(NOT _link STREQUAL "${CMAKE_BINARY_DIR}/compile_commands.json")
            message(FATAL_ERROR "Compile database link points to ${_link}")
        endif()
    elseif(TEST_CASE MATCHES "subproject|in_source")
        if(IS_SYMLINK "${holoscan_SOURCE_DIR}/compile_commands.json")
            message(FATAL_ERROR "Created a compile database link in a skipped configuration")
        endif()
    endif()
elseif(TEST_CASE MATCHES "^cuda")
    # Exercise the real SetupCUDA module without claiming that this host has a CUDA compiler.
    macro(enable_language)
        set(CMAKE_CUDA_COMPILER "${TEST_ROOT}/nvcc path/nvcc")
        set(CMAKE_CUDA_COMPILER_VERSION 13.0)
    endmacro()
    set(CMAKE_CUDA_ARCHITECTURES "70;80")
    # This argument-checking stub belongs only to TEST_ROOT/source, set above.
    file(WRITE "${holoscan_SOURCE_DIR}/scripts/get_cmake_cuda_archs.py"
        "import sys\nassert sys.argv[1] == '70,80', sys.argv\n"
        "assert sys.argv[2] == '--nvcc-path', sys.argv\n"
        "assert sys.argv[3].endswith('/nvcc path/nvcc'), sys.argv\n"
        "assert sys.argv[4:] == ['--min-arch', '70', '--verbose'], sys.argv\n"
        "print('70;80')\n")
    # No shebang or executable permission: success requires an explicit interpreter.
    if(TEST_CASE STREQUAL "cuda_missing_python" OR TEST_CASE STREQUAL "cuda_native")
        set(CMAKE_DISABLE_FIND_PACKAGE_Python3 TRUE)
    endif()
    if(TEST_CASE STREQUAL "cuda_native")
        set(CMAKE_CUDA_ARCHITECTURES native)
    endif()
    include(SetupCUDA)
    if(NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "70;80" AND
       NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "native")
        message(FATAL_ERROR "Unexpected resolved architectures: ${CMAKE_CUDA_ARCHITECTURES}")
    endif()
endif()
