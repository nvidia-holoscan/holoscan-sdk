# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

include_guard(GLOBAL)

# iceoryx2 exposes its Rust shared artifact through an INTERFACE wrapper rather
# than a SHARED target. Read the selected link input, not an SDK install prefix.
# This adapter intentionally handles the pinned Linux source/export contracts;
# it is not a recursive runtime dependency collector.
function(_holoscan_get_iceoryx2_ffi_library output)
    if(NOT TARGET iceoryx2-c::shared-lib)
        message(FATAL_ERROR "iceoryx2 must provide iceoryx2-c::shared-lib for wheel packaging")
    endif()
    get_target_property(link_inputs iceoryx2-c::shared-lib INTERFACE_LINK_LIBRARIES)
    set(artifacts "")
    foreach(input IN LISTS link_inputs)
        if(input MATCHES "^\\$<BUILD_INTERFACE:(.*)>$")
            set(input "${CMAKE_MATCH_1}")
        endif()
        if(IS_ABSOLUTE "${input}" AND input MATCHES "/libiceoryx2_ffi_c\\.so$")
            list(APPEND artifacts "${input}")
        endif()
    endforeach()
    list(REMOVE_DUPLICATES artifacts)
    list(LENGTH artifacts artifact_count)
    if(NOT artifact_count EQUAL 1)
        message(FATAL_ERROR
            "iceoryx2 must expose exactly one absolute Linux FFI shared-library link input; "
            "cannot select the wheel runtime from its package metadata")
    endif()
    # Source-build byproducts need not exist until the native build completes.
    set(${output} "${artifacts}" PARENT_SCOPE)
endfunction()

include(${rapids-cmake-dir}/cpm/find.cmake)

if(BUILD_SHARED_LIBS)
    set(_holomq_iceoryx2_cxx_target iceoryx2-cxx::shared-lib-cxx)
    set(_holomq_iceoryx2_cxx_unqualified_target shared-lib-cxx)
else()
    set(_holomq_iceoryx2_cxx_target iceoryx2-cxx::static-lib-cxx)
    set(_holomq_iceoryx2_cxx_unqualified_target static-lib-cxx)
endif()

if(TARGET ${_holomq_iceoryx2_cxx_target})
    unset(_holomq_iceoryx2_cxx_target)
    unset(_holomq_iceoryx2_cxx_unqualified_target)
    return()
endif()

set(HOLOMQ_ICEORYX2_CXX_VERSION "0.9.3" CACHE STRING "iceoryx2-cxx package version required by HoloMQ")
set(HOLOMQ_ICEORYX2_REPOSITORY
    "https://github.com/nvidia-holoscan/iceoryx2.git")
set(HOLOMQ_ICEORYX2_GIT_TAG "e9e9cfc6d9d05b6529e936079f896f451d98a77f")

# Load one installation at a time. Package configs can create imported targets,
# so an incomplete or mixed family must fail rather than retry after loading it.
function(_holoscan_find_iceoryx2_package prefix)
    set(CMAKE_REQUIRE_FIND_PACKAGE_iceoryx2-cxx OFF)
    if(prefix)
        list(PREPEND CMAKE_PREFIX_PATH "${prefix}")
        foreach(package IN ITEMS iceoryx2-cxx iceoryx2-bb-cxx iceoryx2-c)
            set(${package}_DIR "${package}_DIR-NOTFOUND")
            set(${package}_ROOT "${prefix}")
        endforeach()
    endif()
    find_package(iceoryx2-cxx ${HOLOMQ_ICEORYX2_CXX_VERSION} EXACT CONFIG QUIET
        HINTS "${prefix}" NO_DEFAULT_PATH)
    if(NOT TARGET ${_holomq_iceoryx2_cxx_target})
        if(iceoryx2-cxx_FOUND OR TARGET iceoryx2-cxx::static-lib-cxx OR
           TARGET iceoryx2-cxx::shared-lib-cxx OR TARGET iceoryx2-c::static-lib OR
           TARGET iceoryx2-c::shared-lib OR TARGET iceoryx2-bb-cxx::iceoryx2-bb-cxx)
            message(FATAL_ERROR
                "The selected iceoryx2 installation is incomplete or does not provide "
                "${_holomq_iceoryx2_cxx_target}. Select a complete matching installation.")
        endif()
        return()
    endif()

    # Explicit prefixes bound every sibling lookup. A cached package without an
    # explicit prefix uses the fork's sibling config layout. Check versions too:
    # unversioned find_dependency permits newer packages.
    file(REAL_PATH "${iceoryx2-cxx_DIR}/.." config_parent)
    if(prefix)
        file(REAL_PATH "${prefix}" install_root)
        file(REAL_PATH "${iceoryx2-cxx_DIR}" cxx_config_dir)
        cmake_path(IS_PREFIX install_root "${cxx_config_dir}" NORMALIZE inside_prefix)
        # A toolchain can resolve a logical prefix such as /usr inside a sysroot.
        # Match the physical prefix to the package CMake actually selected.
        if(NOT inside_prefix AND IS_ABSOLUTE "${prefix}" AND
           NOT CMAKE_FIND_ROOT_PATH_MODE_PACKAGE STREQUAL "NEVER")
            cmake_path(GET prefix RELATIVE_PART relative_prefix)
            foreach(root IN LISTS CMAKE_FIND_ROOT_PATH CMAKE_SYSROOT)
                if(root)
                    file(REAL_PATH "${root}/${relative_prefix}" rooted_prefix)
                    cmake_path(IS_PREFIX rooted_prefix "${cxx_config_dir}" NORMALIZE inside_root)
                    if(inside_root)
                        set(install_root "${rooted_prefix}")
                        break()
                    endif()
                endif()
            endforeach()
        endif()
    endif()
    foreach(package IN ITEMS iceoryx2-cxx iceoryx2-bb-cxx iceoryx2-c)
        file(REAL_PATH "${${package}_DIR}/.." package_parent)
        if((NOT prefix AND NOT package_parent STREQUAL config_parent) OR
           NOT "${${package}_VERSION}" VERSION_EQUAL HOLOMQ_ICEORYX2_CXX_VERSION)
            message(FATAL_ERROR
                "${package} ${${package}_VERSION} at ${${package}_DIR} does not belong to "
                "the selected iceoryx2 ${HOLOMQ_ICEORYX2_CXX_VERSION} package family at "
                "${iceoryx2-cxx_DIR}. Select a complete matching installation.")
        endif()
        if(prefix)
            file(REAL_PATH "${${package}_DIR}" package_dir)
            cmake_path(IS_PREFIX install_root "${package_dir}" NORMALIZE inside_prefix)
            if(NOT inside_prefix)
                message(FATAL_ERROR "${package} resolved outside selected prefix ${install_root}")
            endif()
        endif()
    endforeach()
    if(prefix)
        set_property(GLOBAL PROPERTY HOLOMQ_SELECTED_ICEORYX2_PREFIX "${install_root}")
    endif()
endfunction()

set(_holomq_iceoryx2_prefixes "${HOLOMQ_ICEORYX2_PREFIX}" "$ENV{HOLOMQ_ICEORYX2_PREFIX}")
list(FILTER _holomq_iceoryx2_prefixes EXCLUDE REGEX "^$")
list(REMOVE_DUPLICATES _holomq_iceoryx2_prefixes)
if(CPM_iceoryx2-cxx_SOURCE AND CMAKE_REQUIRE_FIND_PACKAGE_iceoryx2-cxx)
    message(FATAL_ERROR
        "An explicit iceoryx2 source checkout conflicts with required installed-package mode. "
        "Select either CPM_iceoryx2-cxx_SOURCE or CMAKE_REQUIRE_FIND_PACKAGE_iceoryx2-cxx.")
endif()
if(_holomq_iceoryx2_prefixes)
    foreach(_holomq_iceoryx2_prefix IN LISTS _holomq_iceoryx2_prefixes)
        _holoscan_find_iceoryx2_package("${_holomq_iceoryx2_prefix}")
        if(TARGET ${_holomq_iceoryx2_cxx_target})
            break()
        endif()
    endforeach()
elseif(NOT CPM_iceoryx2-cxx_SOURCE)
    _holoscan_find_iceoryx2_package("")
endif()
unset(_holomq_iceoryx2_prefixes)
unset(_holomq_iceoryx2_prefix)

if(TARGET ${_holomq_iceoryx2_cxx_target})
    unset(_holomq_iceoryx2_cxx_target)
    unset(_holomq_iceoryx2_cxx_unqualified_target)
    return()
endif()
if(CMAKE_REQUIRE_FIND_PACKAGE_iceoryx2-cxx)
    message(FATAL_ERROR
        "Required iceoryx2-cxx ${HOLOMQ_ICEORYX2_CXX_VERSION} installation was not found "
        "with target ${_holomq_iceoryx2_cxx_target}.")
endif()
if(CPM_LOCAL_PACKAGES_ONLY AND NOT CPM_iceoryx2-cxx_SOURCE)
    message(FATAL_ERROR
        "Local-only mode requires a compatible iceoryx2 installation or explicit source checkout.")
endif()

if(NOT CPM_iceoryx2-cxx_SOURCE AND
   NOT HOLOMQ_ICEORYX2_CXX_VERSION VERSION_EQUAL "0.9.3")
    message(FATAL_ERROR
        "The default iceoryx2 source snapshot provides 0.9.3, but the requested package version "
        "is ${HOLOMQ_ICEORYX2_CXX_VERSION}. Supply a matching patched install prefix or source checkout.")
endif()

find_program(CARGO_EXECUTABLE cargo)
if(NOT CARGO_EXECUTABLE)
    message(FATAL_ERROR
        "HoloMQ iceoryx2 backend requires either a prebuilt iceoryx2 install prefix or cargo "
        "for the from-source fallback. Set HOLOMQ_ICEORYX2_PREFIX to an install prefix that "
        "provides iceoryx2-cxx ${HOLOMQ_ICEORYX2_CXX_VERSION}, or install a Rust toolchain.")
endif()

# Both CPM lookup stages must use the selected source fallback. Keep the
# caller's package policy intact for dependencies configured after iceoryx2.
foreach(_holomq_policy IN ITEMS
        CPM_DOWNLOAD_iceoryx2-cxx CPM_USE_LOCAL_PACKAGES CPM_LOCAL_PACKAGES_ONLY)
    set(_holomq_${_holomq_policy}_defined FALSE)
    if(DEFINED ${_holomq_policy})
        set(_holomq_${_holomq_policy}_defined TRUE)
        set(_holomq_${_holomq_policy}_saved "${${_holomq_policy}}")
    endif()
endforeach()
set(CPM_DOWNLOAD_iceoryx2-cxx ON)
set(CPM_USE_LOCAL_PACKAGES OFF)
set(CPM_LOCAL_PACKAGES_ONLY OFF)
rapids_cpm_find(iceoryx2-cxx ${HOLOMQ_ICEORYX2_CXX_VERSION}
    GLOBAL_TARGETS
        ${_holomq_iceoryx2_cxx_target}
    CPM_ARGS
        GIT_REPOSITORY ${HOLOMQ_ICEORYX2_REPOSITORY}
        GIT_TAG ${HOLOMQ_ICEORYX2_GIT_TAG}
        GIT_SHALLOW FALSE
        EXCLUDE_FROM_ALL OFF
        OVERRIDE_FIND_PACKAGE
    OPTIONS
        "BUILD_EXAMPLES OFF"
        "BUILD_TESTING OFF"
        "BUILD_CXX ON"
)
foreach(_holomq_policy IN ITEMS
        CPM_DOWNLOAD_iceoryx2-cxx CPM_USE_LOCAL_PACKAGES CPM_LOCAL_PACKAGES_ONLY)
    if(_holomq_${_holomq_policy}_defined)
        set(${_holomq_policy} "${_holomq_${_holomq_policy}_saved}")
    else()
        unset(${_holomq_policy})
    endif()
    unset(_holomq_${_holomq_policy}_defined)
    unset(_holomq_${_holomq_policy}_saved)
endforeach()
unset(_holomq_policy)

if(NOT TARGET ${_holomq_iceoryx2_cxx_target} AND TARGET ${_holomq_iceoryx2_cxx_unqualified_target})
    add_library(${_holomq_iceoryx2_cxx_target} ALIAS ${_holomq_iceoryx2_cxx_unqualified_target})
endif()

if(NOT TARGET ${_holomq_iceoryx2_cxx_target})
    message(FATAL_ERROR
        "iceoryx2-cxx dependency must provide ${_holomq_iceoryx2_cxx_target} "
        "when BUILD_SHARED_LIBS=${BUILD_SHARED_LIBS}")
endif()

if(CPM_iceoryx2-cxx_SOURCE)
    get_target_property(_holomq_source_dir ${_holomq_iceoryx2_cxx_target} SOURCE_DIR)
    get_directory_property(_holomq_source_version DIRECTORY "${_holomq_source_dir}"
        DEFINITION PROJECT_VERSION)
    if(NOT _holomq_source_version VERSION_EQUAL HOLOMQ_ICEORYX2_CXX_VERSION)
        message(FATAL_ERROR
            "iceoryx2 source provides version '${_holomq_source_version}', requested "
            "${HOLOMQ_ICEORYX2_CXX_VERSION}. Select a matching checkout or requested version.")
    endif()
    unset(_holomq_source_dir)
    unset(_holomq_source_version)
endif()

unset(_holomq_iceoryx2_cxx_target)
unset(_holomq_iceoryx2_cxx_unqualified_target)
