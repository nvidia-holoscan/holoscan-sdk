# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

include_guard(GLOBAL)

# Create an ordinary upstream package from the exact dependency selected by the SDK. The caller
# owns work_directory; shared dependency sources and the SDK's install/cache settings stay intact.
function(holoscan_prepare_test_nanobind output_variable source_directory work_directory generator)
    if(NOT IS_DIRECTORY "${source_directory}" OR
       NOT EXISTS "${source_directory}/cmake/nanobind-config.cmake")
        message(FATAL_ERROR "The selected nanobind source directory is required")
    endif()
    if(NOT IS_ABSOLUTE "${work_directory}" OR generator STREQUAL "")
        message(FATAL_ERROR "A fixture-owned absolute work directory and generator are required")
    endif()
    set(package_build "${work_directory}/build")
    set(package_prefix "${work_directory}/install")
    file(REMOVE_RECURSE "${package_build}" "${package_prefix}")
    file(MAKE_DIRECTORY "${work_directory}")
    set(configure_command "${CMAKE_COMMAND}"
        -S "${source_directory}" -B "${package_build}" -G "${generator}"
        -DNB_TEST:BOOL=OFF -DNB_CREATE_INSTALL_RULES:BOOL=ON
        -DCMAKE_SKIP_INSTALL_RULES:BOOL=OFF -DCMAKE_BUILD_TYPE:STRING=Release
        "-DCMAKE_INSTALL_PREFIX:PATH=${package_prefix}")
    if(HOLOSCAN_GENERATOR_PLATFORM)
        list(APPEND configure_command -A "${HOLOSCAN_GENERATOR_PLATFORM}")
    endif()
    if(HOLOSCAN_GENERATOR_TOOLSET)
        list(APPEND configure_command -T "${HOLOSCAN_GENERATOR_TOOLSET}")
    endif()
    execute_process(COMMAND ${configure_command} RESULT_VARIABLE result
        OUTPUT_VARIABLE output ERROR_VARIABLE error TIMEOUT 60)
    file(WRITE "${work_directory}/configure.log" "${output}${error}")
    if(NOT result STREQUAL "0")
        message(FATAL_ERROR "Selected nanobind package configure failed: ${output}${error}")
    endif()
    execute_process(COMMAND "${CMAKE_COMMAND}" --install "${package_build}" --config Release
        RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error TIMEOUT 60)
    file(WRITE "${work_directory}/install.log" "${output}${error}")
    if(NOT result STREQUAL "0")
        message(FATAL_ERROR "Selected nanobind package installation failed: ${output}${error}")
    endif()
    set(package_directory "${package_prefix}/nanobind/cmake")
    foreach(name IN ITEMS nanobind-config.cmake nanobind-config-version.cmake)
        if(NOT EXISTS "${package_directory}/${name}")
            message(FATAL_ERROR "Selected nanobind package is incomplete: ${name}")
        endif()
    endforeach()
    set(${output_variable} "${package_directory}" PARENT_SCOPE)
endfunction()
