# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 4.0)

# Documentation-only source fetch. Keep this separate from SDK build dependencies;
# importing module pages does not configure or build the module.
get_property(_cmake_role GLOBAL PROPERTY CMAKE_ROLE)
if(NOT _cmake_role STREQUAL "SCRIPT")
    message(FATAL_ERROR "Run HoloscanMultimediaDependency.cmake with cmake -P")
endif()

# No default public pin is qualified yet. Callers select the reviewed source pair.
set(HOLOSCAN_MULTIMEDIA_GIT_REPOSITORY "" CACHE STRING
    "Git repository used to fetch Holoscan Multimedia documentation")
set(HOLOSCAN_MULTIMEDIA_GIT_TAG "" CACHE STRING
    "Git commit, tag, or branch used to fetch Holoscan Multimedia documentation")
if(NOT HOLOSCAN_MULTIMEDIA_GIT_REPOSITORY OR NOT HOLOSCAN_MULTIMEDIA_GIT_TAG)
    message(FATAL_ERROR
        "Multimedia documentation requires explicit HOLOSCAN_MULTIMEDIA_GIT_REPOSITORY and HOLOSCAN_MULTIMEDIA_GIT_TAG")
endif()

include(FetchContent)
FetchContent_Populate(holoscan_multimedia
    GIT_REPOSITORY "${HOLOSCAN_MULTIMEDIA_GIT_REPOSITORY}"
    GIT_TAG "${HOLOSCAN_MULTIMEDIA_GIT_TAG}"
    GIT_SHALLOW FALSE
    SOURCE_DIR "${CMAKE_CURRENT_BINARY_DIR}/holoscan-multimedia-src"
)
message(STATUS "Holoscan Multimedia source: ${holoscan_multimedia_SOURCE_DIR}")
