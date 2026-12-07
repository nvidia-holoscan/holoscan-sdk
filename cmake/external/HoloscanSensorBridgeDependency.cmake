# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 4.0)

get_property(_cmake_role GLOBAL PROPERTY CMAKE_ROLE)

# Build the pinned Holoscan Sensor Bridge release as an optional SDK
# subproject. HSB keeps its own install rules: HSB is not part of SDK packages,
# but `cmake --install` also installs HSB. When executed directly in CMake
# script mode, fetch sources in the working directory without configuring HSB
# or loading SDK build tools. Both paths apply the SDK patch series; CI
# configures from the pre-fetched tree through CPM_hololink_SOURCE, which skips
# PATCH_COMMAND.

# Authentication is supplied by Git's environment or credential helper.
set(HOLOSCAN_SENSOR_BRIDGE_GIT_REPOSITORY
    "https://github.com/nvidia-holoscan/holoscan-sensor-bridge.git"
    CACHE STRING "Git repository used to fetch Holoscan Sensor Bridge")
set(HOLOSCAN_SENSOR_BRIDGE_GIT_TAG
    "305f21d362433a437ebf8b4c5423d001e4c99921" # Holoscan Sensor Bridge 3.0.0
    CACHE STRING "Git commit, tag, or branch used to fetch Holoscan Sensor Bridge")

if(NOT HOLOSCAN_SENSOR_BRIDGE_GIT_REPOSITORY OR NOT HOLOSCAN_SENSOR_BRIDGE_GIT_TAG)
    message(FATAL_ERROR
        "Holoscan Sensor Bridge requires a nonempty Git repository and revision")
endif()

include("${CMAKE_CURRENT_LIST_DIR}/../modules/HoloscanApplyPatches.cmake")
set(_holoscan_sensor_bridge_patch_dir "${CMAKE_CURRENT_LIST_DIR}/../deps/patches/hololink")
holoscan_generate_dependency_patch_command(_holoscan_sensor_bridge_patch_command
    PATCHES
        "${_holoscan_sensor_bridge_patch_dir}/0001-find-holoscan-from-hololink-config.patch"
        "${_holoscan_sensor_bridge_patch_dir}/0002-find-cuda-and-fmt-from-hololink-config.patch"
        "${_holoscan_sensor_bridge_patch_dir}/0003-serialize-hsb-emulator-suites.patch"
        "${_holoscan_sensor_bridge_patch_dir}/0004-export-compute-crc-nvcomp-dependency.patch"
        "${_holoscan_sensor_bridge_patch_dir}/0005-match-cpu-roce-errors-before-diagnostic-formatting.patch"
        "${_holoscan_sensor_bridge_patch_dir}/0006-declare-fixed-rgba16-demosaic-output.patch"
        "${_holoscan_sensor_bridge_patch_dir}/0007-reuse-existing-fmt-target.patch")
unset(_holoscan_sensor_bridge_patch_dir)

if(_cmake_role STREQUAL "SCRIPT")
    include(FetchContent)

    FetchContent_Populate(hololink
        GIT_REPOSITORY "${HOLOSCAN_SENSOR_BRIDGE_GIT_REPOSITORY}"
        GIT_TAG "${HOLOSCAN_SENSOR_BRIDGE_GIT_TAG}"
        GIT_SHALLOW FALSE
        GIT_PROGRESS TRUE
        SOURCE_DIR "${CMAKE_CURRENT_BINARY_DIR}/holoscan-sensor-bridge-src"
        PATCH_COMMAND ${_holoscan_sensor_bridge_patch_command}
    )

    message(STATUS "Holoscan Sensor Bridge source: ${hololink_SOURCE_DIR}")
    unset(_holoscan_sensor_bridge_patch_command)
    unset(_cmake_role)
    return()
endif()

include(${rapids-cmake-dir}/cpm/find.cmake)

if(hololink_FOUND OR TARGET hololink OR TARGET hololink::core)
    message(STATUS "Found Holoscan Sensor Bridge, skipping source build")
    unset(_holoscan_sensor_bridge_patch_command)
    unset(_cmake_role)
    return()
endif()

set(HOLOLINK_VERSION 3.0.0)

rapids_cpm_find(hololink ${HOLOLINK_VERSION}
    GLOBAL_TARGETS
        hololink
        hololink::core
        hololink::sensor
        hololink::emulation
        hololink::emulation::sensors
        hololink::module
        hololink::module_core
        hololink::module_headers
        hololink::module_runtime
        hololink::operators::gpu_roce_transceiver

    CPM_ARGS
        GIT_REPOSITORY "${HOLOSCAN_SENSOR_BRIDGE_GIT_REPOSITORY}"
        GIT_TAG "${HOLOSCAN_SENSOR_BRIDGE_GIT_TAG}"
        GIT_SHALLOW FALSE
        GIT_PROGRESS TRUE
        PATCH_COMMAND ${_holoscan_sensor_bridge_patch_command}

    OPTIONS
        "HOLOLINK_BUILD_PYTHON ${HOLOSCAN_BUILD_PYTHON}"
        "HOLOLINK_BUILD_EXAMPLES ON"
        "HOLOLINK_BUILD_EMULATOR ON"
        "HOLOLINK_BUILD_TESTS ON"
        "HOLOLINK_BUILD_TOOLS ON"
        "HOLOLINK_BUILD_ROCE ON"
        "HOLOLINK_BUILD_GPUNETIO_ROCE ON"

        # AudioPacketizerOp still uses the removed HSDK 4 GXF entity API.
        "HOLOLINK_BUILD_UNPORTED_OPERATORS OFF"

        "HOLOLINK_MODULE_BUILD_OPERATORS ON"
)

unset(_holoscan_sensor_bridge_patch_command)
unset(_cmake_role)
