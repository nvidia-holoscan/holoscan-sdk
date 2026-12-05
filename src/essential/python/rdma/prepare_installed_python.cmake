# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
include("${HOLOSCAN_CORE_INSTALL_PREPARE}")
include("${CMAKE_CURRENT_LIST_DIR}/../tests/prepare_installed_runtime.cmake")
holoscan_readiness_install_runtime(holoscan-rdma-readiness)
execute_process(COMMAND "${CMAKE_COMMAND}" --install "${HOLOSCAN_BUILD_DIR}"
    --prefix "${HOLOSCAN_INSTALL_PREFIX}" --component holoscan-rdma-readiness-python_libs
    RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error)
if(NOT result EQUAL 0)
    message(FATAL_ERROR "Failed to stage RDMA Python component (${result})\n${output}\n${error}")
endif()
file(COPY "${HOLOSCAN_RDMA_TEST_SUPPORT}"
    DESTINATION "${HOLOSCAN_INSTALL_PREFIX}/${HOLOSCAN_PYTHON_INSTALL_DIR}")
