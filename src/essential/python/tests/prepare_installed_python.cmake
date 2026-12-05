# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Reuse Core's bounded, build-local install setup and install the actual native closure.
include("${HOLOSCAN_CORE_INSTALL_PREPARE}")
include("${CMAKE_CURRENT_LIST_DIR}/prepare_installed_runtime.cmake")
holoscan_readiness_install_runtime(holoscan-essential)
execute_process(
    COMMAND "${CMAKE_COMMAND}" --install "${HOLOSCAN_BUILD_DIR}"
        --prefix "${HOLOSCAN_INSTALL_PREFIX}" --component holoscan-essential-python_libs
    RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error)
if(NOT result EQUAL 0)
    message(FATAL_ERROR "Failed to stage Essential Python component (${result})\n${output}\n${error}")
endif()
if(DEFINED HOLOSCAN_CALLBACK_TEST_SUPPORT)
    file(COPY "${HOLOSCAN_CALLBACK_TEST_SUPPORT}"
        DESTINATION "${HOLOSCAN_INSTALL_PREFIX}/${HOLOSCAN_INSTALL_LIBDIR}/python${HOLOSCAN_PYTHON_VERSION}/site-packages")
endif()
