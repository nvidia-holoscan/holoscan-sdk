# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

include_guard(GLOBAL)

# CCCL is part of the public Core interface and a dependency of MatX.
set(CCCL_REQUESTED_VERSION 3.3.3)
# Share the acquisition minimum with the installed-package template outside this dependency scope.
set(CCCL_REQUESTED_VERSION "${CCCL_REQUESTED_VERSION}" PARENT_SCOPE)

# Try to find system CCCL in the build container first.
# Subsequent RAPIDS CPM components (MatX) can get confused
# if both a compatible system and cache CCCL are present.
find_package(CCCL ${CCCL_REQUESTED_VERSION} CONFIG QUIET
    COMPONENTS Thrust CUB libcudacxx
    PATHS
        /usr/local/cuda/lib64/cmake
        "${CUDAToolkit_TARGET_DIR}/lib/cmake"
        "${CUDAToolkit_TARGET_DIR}/lib64/cmake"
        "${CUDAToolkit_LIBRARY_DIR}/cmake"
        "${CUDAToolkit_LIBRARY_ROOT}/lib64/cmake"
        "${CUDAToolkit_LIBRARY_ROOT}/lib/cmake"
)

# The CUDA Toolkit (notably CUDA 13.0) bundles a CCCL older than ${CCCL_REQUESTED_VERSION} that
# lacks headers the SDK's public API uses (e.g. <cuda/stream> in core/domain/tensor.hpp). So when
# no new-enough system CCCL is found, the SDK must SHIP this CCCL to installed consumers: the
# ENABLE_INSTALL_RULES options and the include/cccl header layout arrange that, but
# they only take effect if the subdirectory is NOT EXCLUDE_FROM_ALL (CMake 3.28+ excludes a
# subproject's install rules otherwise). The installed package's front door calls
# find_dependency(CCCL) with the requested minimum before importing the Core targets.
# Install fetched CCCL headers under include/cccl/ to preserve their user "-I" priority over
# older CUDA Toolkit headers. Existing package targets retain their installed header layout.
set(_holoscan_cccl_saved_includedir "${CMAKE_INSTALL_INCLUDEDIR}")
set(CMAKE_INSTALL_INCLUDEDIR "include/cccl" CACHE PATH "Installation directory for header files" FORCE)

# Register existing compatible system targets for build-tree exports; RAPIDS skips CPM
# when GLOBAL_TARGETS already exist. Installed consumers use the explicit front-door lookup.
rapids_cpm_find(CCCL ${CCCL_REQUESTED_VERSION}
    COMPONENTS Thrust CUB libcudacxx
    GLOBAL_TARGETS CCCL CCCL::CCCL CCCL::CUB CCCL::libcudacxx
    BUILD_EXPORT_SET ${HOLOSCAN_PACKAGE_NAME}-exports

    CPM_ARGS
        GIT_REPOSITORY https://github.com/NVIDIA/cccl.git
        GIT_TAG v${CCCL_REQUESTED_VERSION}
        GIT_SHALLOW TRUE

        # Key the persistent checkout by the requested version. A version bump then populates
        # a new source tree instead of silently reusing older package metadata, while ordinary
        # reconfiguration stays disconnected and reproducible.
        SOURCE_DIR _deps/cccl-${CCCL_REQUESTED_VERSION}-src
        UPDATE_DISCONNECTED TRUE

    # CPM options override inherited and cached settings for this subproject.
    # Holoscan uses stable CCCL components only, so do not build or install cudax.
    OPTIONS "CCCL_TOPLEVEL_PROJECT OFF"
            "CCCL_ENABLE_UNSTABLE OFF"
            "CCCL_ENABLE_CUDAX OFF"
            "cudax_ENABLE_INSTALL_RULES OFF"
            "CCCL_ENABLE_INSTALL_RULES ON"
            "CUB_ENABLE_INSTALL_RULES ON"
            "Thrust_ENABLE_INSTALL_RULES ON"
            "libcudacxx_ENABLE_INSTALL_RULES ON"
)

set(CMAKE_INSTALL_INCLUDEDIR "${_holoscan_cccl_saved_includedir}" CACHE PATH "Installation directory for header files" FORCE)
unset(_holoscan_cccl_saved_includedir)
