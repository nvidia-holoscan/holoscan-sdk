# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# These fixtures exercise selected native install components, independently of wheel ownership.
# Resolving from the staged prefix prevents build-tree libraries from hiding package omissions.
function(holoscan_readiness_install_runtime adapter_component)
    foreach(component IN ITEMS holoscan-config holoscan-config-io holoscan-core
            holoscan-holomq holoscan-sensor-io holoscan-dependencies iceoryx2-lib
            "${adapter_component}")
        execute_process(COMMAND "${CMAKE_COMMAND}" --install "${HOLOSCAN_BUILD_DIR}"
            --prefix "${HOLOSCAN_INSTALL_PREFIX}" --component "${component}"
            RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error)
        if(NOT result EQUAL 0)
            message(FATAL_ERROR
                "Failed to stage ${component} (${result})\n${output}\n${error}")
        endif()
    endforeach()
endfunction()
