# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    cmake_minimum_required(VERSION 4.0)
    project(holoscan_pixel_color_conversion_example LANGUAGES CXX)
    include(CTest)
    find_package(CUDAToolkit REQUIRED)
    find_package(holoscan COMPONENTS vision REQUIRED)
endif()

include(GNUInstallDirs)

if(NOT COMMAND holoscan_require_example_contract_evidence)
    if(EXISTS "${holoscan_SOURCE_DIR}/examples/cmake/HoloscanExampleInstall.cmake")
        include("${holoscan_SOURCE_DIR}/examples/cmake/HoloscanExampleInstall.cmake")
    else()
        include("${holoscan_DIR}/HoloscanExampleInstall.cmake")
    endif()
endif()

# Direct configuration of cpp/ bypasses the parent install defaults.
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

add_executable(pixel_color_conversion pixel_color_conversion.cpp)
target_compile_features(pixel_color_conversion PRIVATE cxx_std_20)
target_link_libraries(pixel_color_conversion PRIVATE holoscan::vision CUDA::cudart)
if(NOT WIN32)
    set_target_properties(pixel_color_conversion PROPERTIES INSTALL_RPATH "$ORIGIN/../../../..")
endif()

install(TARGETS pixel_color_conversion
    RUNTIME DESTINATION "${HOLOSCAN_VISION_EXAMPLES_INSTALL_DIR}/pixel_color_conversion/cpp"
    COMPONENT ${HOLOSCAN_VISION_EXAMPLES_INSTALL_COMPONENT}
)

if(HOLOSCAN_INSTALL_EXAMPLE_SOURCE)
    install(DIRECTORY "${CMAKE_CURRENT_LIST_DIR}/../"
        DESTINATION "${HOLOSCAN_VISION_EXAMPLES_INSTALL_DIR}/pixel_color_conversion"
        COMPONENT ${HOLOSCAN_VISION_EXAMPLES_INSTALL_COMPONENT}
        FILES_MATCHING
            PATTERN "CMakeLists.txt"
            PATTERN "*.cmake"
            PATTERN "*.cpp"
            PATTERN "*.cu"
            PATTERN "*.hpp"
            PATTERN "*.json"
            PATTERN "*.yaml"
            PATTERN "*.sh"
            PATTERN "*.md"
        PATTERN "__pycache__" EXCLUDE
        PATTERN "build" EXCLUDE
        PATTERN "build-*" EXCLUDE
        PATTERN "CMakeFiles" EXCLUDE
        PATTERN "_deps" EXCLUDE
    )
endif()

if(BUILD_TESTING)
    add_test(NAME PIXEL_COLOR_CONVERSION_EXAMPLE COMMAND pixel_color_conversion)
    set_tests_properties(PIXEL_COLOR_CONVERSION_EXAMPLE
        PROPERTIES
            LABELS "vision;examples"
            PASS_REGULAR_EXPRESSION "pixel_color_conversion: NV12 -> RGBA16 -> BT.2020 PQ -> P010 passed"
            SKIP_RETURN_CODE 77
            RESOURCE_LOCK "pixel-color-conversion-example-gpu"
            TIMEOUT 30
    )

    add_test(NAME PIXEL_COLOR_CONVERSION_TONE_MAPPED_EXAMPLE
        COMMAND pixel_color_conversion 0.5 --tone-mapped-srgb)
    set_tests_properties(PIXEL_COLOR_CONVERSION_TONE_MAPPED_EXAMPLE
        PROPERTIES
            LABELS "vision;examples"
            PASS_REGULAR_EXPRESSION "pixel_color_conversion: tone-mapped sRGB NV12 -> RGBA16 -> BT.2020 PQ -> P010 passed"
            SKIP_RETURN_CODE 77
            RESOURCE_LOCK "pixel-color-conversion-example-gpu"
            TIMEOUT 30
    )
endif()

holoscan_require_example_contract_evidence()
