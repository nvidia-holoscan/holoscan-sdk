# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 4.0)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(holoscan_pixel_color_conversion_example LANGUAGES CXX)
    include(CTest)
    find_package(CUDAToolkit REQUIRED)
    find_package(holoscan COMPONENTS vision REQUIRED)
    set(_vision_python_default OFF)
    if(holoscan_PYTHON_PACKAGE_DIR AND
       EXISTS "${holoscan_PYTHON_PACKAGE_DIR}/holoscan_vision/__init__.py")
        set(_vision_python_default ON)
    endif()
    option(HOLOSCAN_BUILD_PYTHON_EXAMPLES "Build the Python examples" "${_vision_python_default}")
else()
    set(HOLOSCAN_BUILD_PYTHON_EXAMPLES "${HOLOSCAN_BUILD_PYTHON}")
endif()

include(GNUInstallDirs)
if(NOT HOLOSCAN_VISION_EXAMPLES_INSTALL_COMPONENT)
    set(HOLOSCAN_VISION_EXAMPLES_INSTALL_COMPONENT holoscan-vision-examples)
endif()
if(NOT HOLOSCAN_VISION_EXAMPLES_INSTALL_DIR)
    if(WIN32)
        set(HOLOSCAN_VISION_EXAMPLES_INSTALL_DIR "${CMAKE_INSTALL_BINDIR}/holoscan/examples")
    else()
        set(HOLOSCAN_VISION_EXAMPLES_INSTALL_DIR "${CMAKE_INSTALL_LIBDIR}/holoscan/examples")
    endif()
endif()

add_subdirectory(cpp)
if(HOLOSCAN_BUILD_PYTHON_EXAMPLES)
    add_subdirectory(python)
endif()
