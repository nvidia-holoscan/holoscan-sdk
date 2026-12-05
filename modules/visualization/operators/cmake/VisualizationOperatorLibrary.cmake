# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# holoscan_visualization_add_operator_library(<name> [CXX_ONLY] SOURCES <src>...
#                                             [PRIVATE_LINKS <lib>...])
#
# Adds one Visualization operator as its own shared library. Every name derives from <name>:
#   target op_<name>, alias holoscan::visualization::op_<name>, file libholoscan_op_<name>
#   public headers <holoscan/visualization/<name>_op.hpp> and <name>_operator_catalog.hpp
#   export header <holoscan/visualization/holoscan_operator_<name>_export.h> with the macro
#   HOLOSCAN_OPERATOR_<NAME>_EXPORT, and the catalog entry point register_<name>_operator_catalog()
#
# The library links holoscan::core and holoscan::sensor_io PUBLIC (operator headers declare
# Input/Output<schema::ImageT> ports) and PRIVATE_LINKS privately, hides every symbol the export
# macro does not mark, and installs into the module's export set and install component.
#
# <name> is appended to the HOLOSCAN_VISUALIZATION_OPERATOR_LIBRARIES global property, from which
# the holoscan::visualization umbrella and the installed-package consumer tests are derived, and,
# unless CXX_ONLY is given, to HOLOSCAN_VISUALIZATION_PYTHON_OPERATOR_LIBRARIES, from which the
# Python provider (link, catalog registration) and the wheel payload are derived; a new operator
# edits none of them. A CXX_ONLY operator has no registry row, no <name>_operator_catalog.hpp and
# no Python facade, for operators whose arguments the registry cannot carry (a C++ callback).
# HolovizOp predates this helper and keeps its own target, op_holoviz.
function(holoscan_visualization_add_operator_library name)
    cmake_parse_arguments(PARSE_ARGV 1 arg "CXX_ONLY" "" "SOURCES;PRIVATE_LINKS")
    if(NOT arg_SOURCES)
        message(FATAL_ERROR "holoscan_visualization_add_operator_library(${name}) needs SOURCES")
    endif()
    set(target op_${name})
    string(TOUPPER "${name}" upper_name)
    set(export_header
        "${CMAKE_CURRENT_BINARY_DIR}/include/holoscan/visualization/holoscan_operator_${name}_export.h")

    add_library(${target} SHARED ${arg_SOURCES})
    add_library(holoscan::visualization::${target} ALIAS ${target})

    target_include_directories(${target}
        PUBLIC
            "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
            "$<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>"
            "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
        PRIVATE
            # Operator bodies include their private headers as "<name>_op/...".
            "${CMAKE_CURRENT_SOURCE_DIR}/src"
    )
    target_link_libraries(${target}
        PUBLIC holoscan::core holoscan::sensor_io
        PRIVATE ${arg_PRIVATE_LINKS}
    )

    target_compile_features(${target} PUBLIC cxx_std_20)
    generate_export_header(${target}
        BASE_NAME HOLOSCAN_OPERATOR_${upper_name}
        EXPORT_MACRO_NAME HOLOSCAN_OPERATOR_${upper_name}_EXPORT
        NO_EXPORT_MACRO_NAME HOLOSCAN_OPERATOR_${upper_name}_NO_EXPORT
        INCLUDE_GUARD_NAME HOLOSCAN_OPERATOR_${upper_name}_EXPORT_H_GENERATED
        EXPORT_FILE_NAME "${export_header}"
    )
    set_target_properties(${target} PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
        CUDA_VISIBILITY_PRESET hidden
        CXX_VISIBILITY_PRESET hidden
        EXPORT_NAME visualization::${target}
        OUTPUT_NAME holoscan_${target}
        POSITION_INDEPENDENT_CODE ON
        SOVERSION ${PROJECT_VERSION_MAJOR}
        VERSION ${PROJECT_VERSION}
        VISIBILITY_INLINES_HIDDEN YES
    )
    # SDK-internal helper (cmake/modules/HoloscanTargetConfiguration.cmake); a top-level module build
    # without the SDK source tree on CMAKE_MODULE_PATH gets the toolchain defaults instead.
    if(COMMAND holoscan_configure_linux_shared_link)
        holoscan_configure_linux_shared_link(${target})
    endif()

    install(TARGETS ${target}
        EXPORT holoscan-visualization-exports
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
            COMPONENT ${HOLOSCAN_VISUALIZATION_INSTALL_COMPONENT}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
            COMPONENT ${HOLOSCAN_VISUALIZATION_INSTALL_COMPONENT}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
            COMPONENT ${HOLOSCAN_VISUALIZATION_INSTALL_COMPONENT}
    )
    install(FILES "${export_header}"
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/holoscan/visualization
        COMPONENT ${HOLOSCAN_VISUALIZATION_INSTALL_COMPONENT}
    )

    set_property(GLOBAL APPEND PROPERTY HOLOSCAN_VISUALIZATION_OPERATOR_LIBRARIES ${name})
    if(NOT arg_CXX_ONLY)
        set_property(GLOBAL APPEND PROPERTY HOLOSCAN_VISUALIZATION_PYTHON_OPERATOR_LIBRARIES ${name})
    endif()
endfunction()
