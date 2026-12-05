# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 4.0)

get_property(_cmake_role GLOBAL PROPERTY CMAKE_ROLE)

# Build the in-development Holoscan Camera module as an optional SDK
# subproject. Camera owns its install/export surface and installs the
# holoscan-camera component in the SDK layout: libraries under lib, the V4L2
# header under include/v4l2_capture_op, exported targets under
# lib/cmake/holoscan/holoscan-camera-targets.cmake, and the package config
# under lib/cmake/holoscan-camera. The holoscan-camera-examples component
# installs the V4L2 demo executable under bin. Set HOLOSCAN_CAMERA_BUILD_DEB=ON
# to opt into producing the standalone .deb from the SDK build tree. When
# executed directly in CMake script mode, fetch sources into the working
# directory without configuring Camera or loading SDK build tools.

# Authentication is supplied by Git's environment or credential helper.
set(HOLOSCAN_CAMERA_GIT_REPOSITORY
    "https://github.com/nvidia-holoscan/holoscan-camera.git"
    CACHE STRING "Git repository used to fetch the Holoscan Camera module")
set(HOLOSCAN_CAMERA_GIT_TAG
    "1991223f1a9ca1ed550a8510ecd07fc2a12d3e84"
    CACHE STRING "Git commit, tag, or branch used to fetch the Holoscan Camera module")

if(NOT HOLOSCAN_CAMERA_GIT_REPOSITORY OR NOT HOLOSCAN_CAMERA_GIT_TAG)
    message(FATAL_ERROR "Holoscan Camera requires a nonempty Git repository and revision")
endif()

if(_cmake_role STREQUAL "SCRIPT")
    include(FetchContent)

    FetchContent_Populate(holoscan_camera
        GIT_REPOSITORY "${HOLOSCAN_CAMERA_GIT_REPOSITORY}"
        GIT_TAG "${HOLOSCAN_CAMERA_GIT_TAG}"
        GIT_SHALLOW FALSE
        SOURCE_DIR "${CMAKE_CURRENT_BINARY_DIR}/holoscan-camera-src"
    )

    message(STATUS "Holoscan Camera source: ${holoscan_camera_SOURCE_DIR}")
    unset(_cmake_role)
    return()
endif()

include(${rapids-cmake-dir}/cpm/find.cmake)

if(holoscan_camera_FOUND OR TARGET holoscan::v4l2_capture_op)
    message(STATUS "Found Holoscan Camera, skipping source build")
    unset(_cmake_role)
    return()
endif()

set(HOLOSCAN_CAMERA_VERSION 1.1.0)
set(HOLOSCAN_CAMERA_BUILD_TESTING ${HOLOSCAN_BUILD_TESTS} CACHE BOOL
    "Build the Holoscan Camera module's CTest suites" FORCE)

rapids_cpm_find(holoscan_camera ${HOLOSCAN_CAMERA_VERSION}
    GLOBAL_TARGETS
        holoscan::v4l2_capture_op

    CPM_ARGS
        GIT_REPOSITORY "${HOLOSCAN_CAMERA_GIT_REPOSITORY}"
        GIT_TAG "${HOLOSCAN_CAMERA_GIT_TAG}"
        GIT_SHALLOW FALSE
        GIT_PROGRESS TRUE

    # Select Camera components explicitly instead of HOLOSCAN_CAMERA_BUILD_ALL, which
    # also builds SIPL and Argus operators and applications.
    OPTIONS
        # Install the holoscan-camera package config and exports, and register Camera tests.
        "PKG_holoscan_camera ON"
        # V4L2 builds on every SDK platform with no BSP-specific headers.
        "OP_v4l2_capture_op ON"
        # Build the V4L2 demo that the development container installs from
        # holoscan-camera-examples; its --validate mode needs no capture device.
        "APP_holoscan_camera_v4l2 ON"
        # SIPL needs Jetson SIPL API headers that SDK build environments don't provide;
        # Camera's package defaults would otherwise enable it on ARM64.
        "OP_sipl_capture_op OFF"
        # Argus needs Jetson Multimedia API headers; Camera's package defaults enable it on R39.
        "OP_argus_capture_op OFF"
)

unset(_cmake_role)
