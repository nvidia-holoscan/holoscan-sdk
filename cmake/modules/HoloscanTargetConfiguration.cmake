# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

include_guard(GLOBAL)

include(HoloscanLoggingPolicy)

# Return whether the active C++ driver accepts the GNU-style ELF options used by the SDK. Checking
# both platform and frontend keeps clang-cl out even though its compiler id is Clang.
function(holoscan_is_linux_gnu_like_frontend output_variable)
    set(_holoscan_is_linux_gnu_like_frontend FALSE)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT MSVC AND
       CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND
       NOT CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
        set(_holoscan_is_linux_gnu_like_frontend TRUE)
    endif()
    set(${output_variable} ${_holoscan_is_linux_gnu_like_frontend} PARENT_SCOPE)
endfunction()

# Return whether the target platform provides the Linux file-descriptor primitives used by public
# Channel readiness handles. Keep this separate from compiler classification: the implementation
# relies on epoll and eventfd even when another platform uses a GNU-like frontend.
function(holoscan_platform_has_native_descriptor_readiness output_variable)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        set(${output_variable} 1 PARENT_SCOPE)
    else()
        set(${output_variable} 0 PARENT_SCOPE)
    endif()
endfunction()

# Select the implementation source for a native descriptor readiness handle. Unsupported platforms
# retain the exported API through a checked kNotSupported implementation rather than compiling the
# Linux system headers or fabricating a Windows HANDLE-to-int conversion.
function(holoscan_select_native_descriptor_readiness_source
         output_variable linux_source unsupported_source)
    holoscan_platform_has_native_descriptor_readiness(_holoscan_has_descriptor_readiness)
    if(_holoscan_has_descriptor_readiness)
        set(${output_variable} "${linux_source}" PARENT_SCOPE)
    else()
        set(${output_variable} "${unsupported_source}" PARENT_SCOPE)
    endif()
    unset(_holoscan_has_descriptor_readiness)
endfunction()

# Configure the ELF origin-relative build and install lookup paths only for the frontend/platform
# lane that owns that loader convention. CMAKE_LIBRARY_OUTPUT_DIRECTORY is the configured build-tree
# library location; the install layout remains independent. Directory-scope variables are returned
# to the caller so one top-level invocation applies consistently to subsequently created targets.
function(holoscan_configure_linux_origin_rpath)
    holoscan_is_linux_gnu_like_frontend(_holoscan_linux_origin_rpath)
    if(_holoscan_linux_origin_rpath)
        set(CMAKE_BUILD_RPATH "\$ORIGIN:${CMAKE_LIBRARY_OUTPUT_DIRECTORY}" PARENT_SCOPE)
        set(CMAKE_INSTALL_RPATH "\$ORIGIN" PARENT_SCOPE)
    endif()
    unset(_holoscan_linux_origin_rpath)
endfunction()

# Apply the portable C++ frontend contract without leaking one compiler's flags to another. The
# MSVC-conforming preprocessor is required by the public expected-propagation macros and applies to
# both native MSVC and clang-cl frontends that advertise MSVC command-line semantics.
function(holoscan_configure_cxx20_target target_name visibility)
    target_compile_features(${target_name} ${visibility} cxx_std_20)
    if(MSVC)
        target_compile_options(${target_name} ${visibility}
            "$<$<COMPILE_LANGUAGE:CXX>:/permissive->"
            "$<$<COMPILE_LANGUAGE:CXX>:/Zc:__cplusplus>"
            "$<$<COMPILE_LANGUAGE:CXX>:/Zc:preprocessor>"
        )
    endif()
endfunction()

# Define HOLOSCAN_TEST_OPTIMIZATION, the optimization flag for C++ test sources in non-Debug builds.
# Test sources do not need the libraries' optimization level: optimization and code generation
# dominate the largest test translation units. MSVC has no -Og equivalent, so its frontend disables
# optimization instead. Call after project() has enabled CXX.
macro(holoscan_define_test_optimization)
    if(NOT DEFINED CACHE{HOLOSCAN_TEST_OPTIMIZATION})
        if(CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
            set(_holoscan_default_test_optimization "/Od")
        else()
            set(_holoscan_default_test_optimization "-Og")
        endif()
        set(HOLOSCAN_TEST_OPTIMIZATION "${_holoscan_default_test_optimization}" CACHE STRING
            "Optimization flag for C++ test targets in non-Debug builds; empty keeps the build type's flags")
        unset(_holoscan_default_test_optimization)
    endif()
endmacro()

# Apply HOLOSCAN_TEST_OPTIMIZATION to one test target defined outside tests/, which applies it to
# its whole directory. A target that compiles library sources (under src/, modules/<m>/src/, or
# modules/<m>/operators/src/) keeps the build type's flags so the code under test is unchanged.
# Link such sources from an object library instead to let the test itself use the policy.
function(holoscan_apply_test_optimization target_name)
    holoscan_define_test_optimization()
    if(NOT HOLOSCAN_TEST_OPTIMIZATION)
        return()
    endif()
    get_target_property(_holoscan_sources ${target_name} SOURCES)
    get_target_property(_holoscan_source_dir ${target_name} SOURCE_DIR)
    foreach(_holoscan_source IN LISTS _holoscan_sources)
        if(_holoscan_source MATCHES "^\\$<")
            continue()
        endif()
        cmake_path(ABSOLUTE_PATH _holoscan_source BASE_DIRECTORY "${_holoscan_source_dir}"
            NORMALIZE OUTPUT_VARIABLE _holoscan_source_path)
        cmake_path(RELATIVE_PATH _holoscan_source_path BASE_DIRECTORY "${holoscan_SOURCE_DIR}")
        if(_holoscan_source_path MATCHES "^(src|modules/[^/]+/src|modules/[^/]+/operators/src)/")
            return()
        endif()
    endforeach()
    target_compile_options(${target_name} PRIVATE
        "$<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CONFIG:Debug>>>:${HOLOSCAN_TEST_OPTIMIZATION}>")
endfunction()

# ELF linker hardening flags are meaningful only on Linux GNU-like driver lanes. In particular,
# CMAKE_CXX_COMPILER_ID=Clang also covers clang-cl, where these options are invalid.
function(holoscan_configure_linux_shared_link target_name)
    holoscan_is_linux_gnu_like_frontend(_holoscan_linux_elf_link_options)
    if(BUILD_SHARED_LIBS AND _holoscan_linux_elf_link_options)
        target_link_options(${target_name} PRIVATE
            LINKER:--exclude-libs,ALL
            LINKER:--no-undefined
            LINKER:--gc-sections
        )
    endif()
    unset(_holoscan_linux_elf_link_options)
endfunction()

# Hide one static dependency archive only on Linux GNU-like driver lanes. This is separate from
# shared-library hardening because an INTERFACE dependency such as spdlog must propagate the option
# to the final SDK link without exporting an incompatible option on MSVC-semantic frontends.
function(holoscan_configure_linux_archive_hiding target_name archive_name)
    holoscan_is_linux_gnu_like_frontend(_holoscan_linux_archive_hiding)
    if(_holoscan_linux_archive_hiding)
        target_link_options(${target_name} INTERFACE "LINKER:--exclude-libs,${archive_name}")
    endif()
    unset(_holoscan_linux_archive_hiding)
endfunction()

# Keep build-tree DLLs beside executables, including the generator's configuration subdirectory.
# Import libraries retain CMAKE_ARCHIVE_OUTPUT_DIRECTORY; installed destinations are unchanged.
# Directory-wide definitions also apply to dependencies built as subdirectories.
function(holoscan_configure_windows_build)
    if(WIN32)
        set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${holoscan_BINARY_DIR}/bin" PARENT_SCOPE)
        # Prevent min/max macro collisions and retain GDI declarations used by Windows dependencies.
        add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN)
    endif()
    if(MSVC)
        # Dependencies need the same __cplusplus value and source encoding as SDK targets.
        # /bigobj accommodates the section count in templated channel/schema translation units.
        foreach(_option IN ITEMS /Zc:__cplusplus /utf-8 /bigobj)
            add_compile_options(
                "$<$<COMPILE_LANGUAGE:CXX>:${_option}>"
                "$<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:-Xcompiler=${_option}>"
            )
        endforeach()
        # nvcc's front end can still reject fmt's UTF-8 assertion despite the host /utf-8 flag.
        # Disable fmt's Unicode mode only in those CUDA units. This also changes fmt's Unicode
        # formatting behavior there; it is not equivalent to enabling UTF-8 in both compilers.
        add_compile_definitions("$<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:FMT_UNICODE=0>")
    endif()
endfunction()

# Clangd searches parent directories and build/ for a compile database. Only the top-level,
# out-of-source SDK build owns the source-tree convenience link to CMake's complete database.
function(holoscan_prepare_compile_commands)
    if(NOT holoscan_IS_TOP_LEVEL)
        return()
    endif()
    if(holoscan_SOURCE_DIR STREQUAL holoscan_BINARY_DIR)
        message(STATUS "Skipping compile_commands.json symlink because this is an in-source build.")
        return()
    endif()
    execute_process(
        COMMAND "${CMAKE_COMMAND}" -E create_symlink
                "${CMAKE_BINARY_DIR}/compile_commands.json"
                "${holoscan_SOURCE_DIR}/compile_commands.json"
        RESULT_VARIABLE _result
        ERROR_VARIABLE _error
    )
    if(_result)
        # Windows symlink creation may require Developer Mode or elevation. An unavailable editor
        # convenience should not prevent configuration there; preserve other platforms' policy.
        if(WIN32)
            message(WARNING "Failed to create symbolic link for compile_commands.json: ${_error}")
        else()
            message(FATAL_ERROR "Failed to create symbolic link for compile_commands.json: ${_error}")
        endif()
    endif()
endfunction()
