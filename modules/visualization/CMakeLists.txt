# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# In this directory:
# - Holoscan Visualization: Top-level project bundling HolovizOp and Holoviz
# - Holoviz: Backend library for real-time GPU visualization, agnostic of Holoscan SDK APIs
# - HolovizOp: Holoscan SDK operator wrapping Holoviz for pipeline integration
# - Further operators (operators/src/<name>_op/): each its own library, op_<name>
#
# To build:
# - Default: Build the top-level Holoscan SDK with "-DHOLOSCAN_BUILD_VISUALIZATION=ON"
# - (Alternative) standalone: Build from this source and provide a standalone Holoscan SDK installation
#
# To consume: find_package(holoscan COMPONENTS visualization) imports
# holoscan::visualization::holoviz (the rendering library), holoscan::visualization::op_holoviz
# (HolovizOp), one holoscan::visualization::op_<name> per further operator, and the
# holoscan::visualization umbrella that links them all. Every target the module ships lives in the
# holoscan::visualization:: namespace. All ship in the module's own export set
# (holoscan-visualization-exports -> holoscan-visualization-targets.cmake), reachable either
# through that component or directly via find_package(holoscan-visualization).

cmake_minimum_required(VERSION 4.0)

# Core Modules share the SDK version: the enclosing SDK project's when embedded, otherwise the
# installed SDK's, set after find_package(holoscan) below.
if(holoscan_VERSION)
    project(holoscan_visualization
        VERSION ${holoscan_VERSION}
        DESCRIPTION "Holoscan Visualization module"
        LANGUAGES CXX
    )
else()
    project(holoscan_visualization
        DESCRIPTION "Holoscan Visualization module"
        LANGUAGES CXX
    )
endif()

include(GenerateExportHeader)
include(CMakePackageConfigHelpers)
include(GNUInstallDirs)
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

set(HOLOSCAN_VISUALIZATION_INSTALL_COMPONENT holoscan-visualization)
set(HOLOSCAN_VISUALIZATION_EXAMPLES_INSTALL_COMPONENT holoscan-visualization-examples)

if(holoscan_visualization_IS_TOP_LEVEL)
    # Allow building Holoscan Visualization as a standalone project against a pre-existing Holoscan SDK core
    option(HOLOSCAN_BUILD_EXAMPLES "Build HoloViz examples" OFF)
    option(HOLOSCAN_BUILD_TESTS "Build HoloViz tests" ON)

    # Request Core explicitly: an unqualified find_package(holoscan) also imports every optional
    # component the SDK prefix carries, and an SDK installed with the visualization module would
    # then define the very holoscan::visualization::holoviz / holoscan::visualization::op_holoviz
    # targets this project builds. Core's export set carries holoscan::sensor_io, which
    # op_holoviz links PUBLIC for its Input<schema::ImageT> layer ports.
    find_package(holoscan 5 COMPONENTS core REQUIRED)
    project(holoscan_visualization
        VERSION ${holoscan_VERSION}
        DESCRIPTION "Holoscan Visualization module"
        LANGUAGES CXX
    )

    include(SetupRapidsCMake OPTIONAL)
    include(setup_dependencies OPTIONAL)
    # Shared-library hardening helper from the SDK source tree; absent from the installed package.
    include(HoloscanTargetConfiguration OPTIONAL)

    # Check for Holoscan CMake modules existence
    if(NOT COMMAND rapids_cpm_find OR NOT COMMAND holoscan_add_dependency)
        message(FATAL_ERROR "Failed to load Holoscan CMake dependency functions. Please add to CMAKE_MODULE_PATH and try again.")
    endif()
    if(HOLOSCAN_BUILD_EXAMPLES)
        # The example helpers ship with the installed SDK next to holoscan-config.cmake and also
        # live in the SDK source tree under public/examples/cmake.
        include(HoloscanExampleInstall OPTIONAL)
        if(NOT COMMAND holoscan_configure_example_install
           AND EXISTS "${holoscan_DIR}/HoloscanExampleInstall.cmake")
            include("${holoscan_DIR}/HoloscanExampleInstall.cmake")
        endif()
        if(NOT COMMAND holoscan_configure_example_install)
            message(FATAL_ERROR "Failed to load Holoscan CMake example functions (HoloscanExampleInstall.cmake). Please add to CMAKE_MODULE_PATH and try again.")
        endif()
    endif()
endif()

include(CTest)

include(holoviz_dependencies)

if(NOT CMAKE_CUDA_COMPILER_LOADED)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES native)
    endif()
    enable_language(CUDA)
endif()

# Build-time shader compilation is part of the module's development surface: downstream projects
# generate the same embedded-SPIR-V headers the library uses. The CMake helper locates the Python
# tool beside itself, so both ship together next to the Holoscan package configuration, and
# holoscan-config.cmake includes the helper when the visualization component is installed.
install(FILES
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/HolovizShaderHeader.cmake"
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/holoviz_shader_compiler.py"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/holoscan
    COMPONENT ${HOLOSCAN_VISUALIZATION_INSTALL_COMPONENT}
)

##########################################################
# Holoviz backend library
##########################################################
add_subdirectory(src)

##########################################################
# HolovizOp
##########################################################
add_subdirectory(operators)

add_library(holoscan_visualization INTERFACE)
add_library(holoscan::visualization ALIAS holoscan_visualization)
set_target_properties(holoscan_visualization PROPERTIES EXPORT_NAME visualization)
# Operators added through holoscan_visualization_add_operator_library() (operators/cmake/) join the
# umbrella without editing this list.
get_property(_visualization_operator_libraries GLOBAL PROPERTY
    HOLOSCAN_VISUALIZATION_OPERATOR_LIBRARIES)
list(TRANSFORM _visualization_operator_libraries PREPEND holoscan::visualization::op_)
target_link_libraries(holoscan_visualization INTERFACE
    holoscan::visualization::holoviz
    holoscan::visualization::op_holoviz
    ${_visualization_operator_libraries})
unset(_visualization_operator_libraries)
# Match the fixed provider/export identity in standalone builds, where the SDK-root
# HOLOSCAN_PACKAGE_NAME variable is unset.
install(TARGETS holoscan_visualization
    EXPORT holoscan-visualization-exports
    COMPONENT ${HOLOSCAN_VISUALIZATION_INSTALL_COMPONENT})

##########################################################
# Holoscan Visualization
##########################################################
if(HOLOSCAN_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

if(HOLOSCAN_BUILD_TESTS AND BUILD_TESTING)
    add_subdirectory(tests)
endif()

##########################################################
# Installation (based on project config)
##########################################################
set(_holoscan_visualization_package_dir
    "${CMAKE_CURRENT_BINARY_DIR}/holoscan-visualization-package")
set(_holoscan_visualization_cmake_install_dir
    "${CMAKE_INSTALL_LIBDIR}/cmake/holoscan")
file(MAKE_DIRECTORY "${_holoscan_visualization_package_dir}")

configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/Config.cmake.in"
    "${_holoscan_visualization_package_dir}/holoscan-visualization-config.cmake"
    INSTALL_DESTINATION "${_holoscan_visualization_cmake_install_dir}"
)
write_basic_package_version_file(
    "${_holoscan_visualization_package_dir}/holoscan-visualization-config-version.cmake"
    COMPATIBILITY SameMajorVersion
)

install(EXPORT holoscan-visualization-exports
    FILE holoscan-visualization-targets.cmake
    NAMESPACE holoscan::
    DESTINATION "${_holoscan_visualization_cmake_install_dir}"
    COMPONENT ${HOLOSCAN_VISUALIZATION_INSTALL_COMPONENT}
)
install(FILES
    "${_holoscan_visualization_package_dir}/holoscan-visualization-config.cmake"
    "${_holoscan_visualization_package_dir}/holoscan-visualization-config-version.cmake"
    DESTINATION "${_holoscan_visualization_cmake_install_dir}"
    COMPONENT ${HOLOSCAN_VISUALIZATION_INSTALL_COMPONENT}
)
# Ship this module's legal files with its own package.
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/NOTICE.txt"
    DESTINATION "${CMAKE_INSTALL_DATAROOTDIR}/doc/holoscan-visualization"
    RENAME NOTICE
    COMPONENT ${HOLOSCAN_VISUALIZATION_INSTALL_COMPONENT}
)
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/../../LICENSE.txt"
    DESTINATION "${CMAKE_INSTALL_DATAROOTDIR}/doc/holoscan-visualization"
    COMPONENT ${HOLOSCAN_VISUALIZATION_INSTALL_COMPONENT}
)
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/../../LICENSE.txt"
    DESTINATION "${CMAKE_INSTALL_DATAROOTDIR}/doc/holoscan-visualization"
    RENAME copyright
    COMPONENT ${HOLOSCAN_VISUALIZATION_INSTALL_COMPONENT}
)

unset(_holoscan_visualization_cmake_install_dir)
unset(_holoscan_visualization_package_dir)
