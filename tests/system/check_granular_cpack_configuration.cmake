# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

if(NOT DEFINED HOLOSCAN_CPACK_CONFIG OR NOT EXISTS "${HOLOSCAN_CPACK_CONFIG}")
    message(FATAL_ERROR "HOLOSCAN_CPACK_CONFIG must name the generated CPack configuration")
endif()

include("${HOLOSCAN_CPACK_CONFIG}")

if(NOT CPACK_COMPONENTS_GROUPING STREQUAL "ONE_PER_GROUP")
    message(FATAL_ERROR "The configured default must use granular package groups")
endif()
if(NOT EXISTS "${CPACK_PROJECT_CONFIG_FILE}")
    message(FATAL_ERROR "Missing CPack project configuration: ${CPACK_PROJECT_CONFIG_FILE}")
endif()

if("holoscan-inference" IN_LIST CPACK_COMPONENTS_ALL)
    foreach(tensorrt_runtime_package IN ITEMS
            libnvinfer10 libnvinfer-plugin10 libnvonnxparsers10)
        string(FIND "${CPACK_DEBIAN_PACKAGE_DEPENDS}" "${tensorrt_runtime_package} (>= "
            monolithic_dependency_index)
        if(monolithic_dependency_index EQUAL -1)
            message(FATAL_ERROR
                "The monolithic package lacks the ${tensorrt_runtime_package} dependency: "
                "${CPACK_DEBIAN_PACKAGE_DEPENDS}")
        endif()
    endforeach()
endif()
if("holoscan-visualization" IN_LIST CPACK_COMPONENTS_ALL
        AND NOT CPACK_DEBIAN_PACKAGE_DEPENDS MATCHES "(^|, )libvulkan1(,|$)")
    message(FATAL_ERROR
        "The monolithic package lacks the libvulkan1 dependency: ${CPACK_DEBIAN_PACKAGE_DEPENDS}")
endif()
if("holoscan-archive-license" IN_LIST CPACK_COMPONENTS_ALL
        AND NOT "${CPACK_COMPONENT_HOLOSCAN-ARCHIVE-LICENSE_GROUP}" STREQUAL "core")
    message(FATAL_ERROR "The archive-root license must belong to the core archive group")
endif()

if(NOT "${CPACK_COMPONENT_HOLOSCAN-CORE_GROUP}" STREQUAL "core")
    message(FATAL_ERROR "holoscan-core must belong to the core package group")
endif()
if("holoscan-vision" IN_LIST CPACK_COMPONENTS_ALL
        AND NOT "${CPACK_COMPONENT_HOLOSCAN-VISION_GROUP}" STREQUAL "vision")
    message(FATAL_ERROR "holoscan-vision must belong to the vision package group")
endif()
if("holoscan-vision-python_libs" IN_LIST CPACK_COMPONENTS_ALL
        AND NOT "${CPACK_COMPONENT_HOLOSCAN-VISION-PYTHON_LIBS_GROUP}" STREQUAL "vision")
    message(FATAL_ERROR "Vision Python bindings must belong to the vision archive group")
endif()
if("holoscan-inference" IN_LIST CPACK_COMPONENTS_ALL
        AND NOT "${CPACK_COMPONENT_HOLOSCAN-INFERENCE_GROUP}" STREQUAL "inference")
    message(FATAL_ERROR "holoscan-inference must belong to the inference package group")
endif()
if("holoscan-inference-python_libs" IN_LIST CPACK_COMPONENTS_ALL
        AND NOT "${CPACK_COMPONENT_HOLOSCAN-INFERENCE-PYTHON_LIBS_GROUP}" STREQUAL "inference")
    message(FATAL_ERROR "Inference Python bindings must belong to the inference archive group")
endif()
if("holoscan-visualization" IN_LIST CPACK_COMPONENTS_ALL
        AND NOT "${CPACK_COMPONENT_HOLOSCAN-VISUALIZATION_GROUP}" STREQUAL "visualization")
    message(FATAL_ERROR "holoscan-visualization must belong to the visualization package group")
endif()
if("holoscan-visualization-python_libs" IN_LIST CPACK_COMPONENTS_ALL
        AND NOT "${CPACK_COMPONENT_HOLOSCAN-VISUALIZATION-PYTHON_LIBS_GROUP}" STREQUAL "visualization")
    message(FATAL_ERROR "Visualization Python bindings must belong to the visualization archive group")
endif()

if("holoscan-testing" IN_LIST CPACK_COMPONENTS_ALL
        AND NOT "${CPACK_COMPONENT_HOLOSCAN-TESTING_GROUP}" STREQUAL "core")
    message(FATAL_ERROR "holoscan-testing must belong to the core package group")
endif()

# Target-derived expectations keep optional/non-Linux configurations honest while checking that
# every configured readiness example has an opt-in component.
if(HOLOSCAN_EXPECT_ESSENTIAL_EXAMPLES
        AND NOT "holoscan-essential-examples" IN_LIST CPACK_HOLOSCAN_EXAMPLE_COMPONENTS)
    message(FATAL_ERROR "Configured Essential examples require holoscan-essential-examples")
endif()
if(HOLOSCAN_EXPECT_RDMA_READINESS_EXAMPLES
        AND NOT "holoscan-rdma-readiness-examples" IN_LIST CPACK_HOLOSCAN_EXAMPLE_COMPONENTS)
    message(FATAL_ERROR "Configured RDMA readiness examples require holoscan-rdma-readiness-examples")
endif()

# Opt-in example components must split into the same package groups as their modules.
foreach(component IN LISTS CPACK_HOLOSCAN_EXAMPLE_COMPONENTS)
    if(component STREQUAL "holoscan-rdma-readiness-examples")
        set(expected_group rdma_readiness)
    elseif(component MATCHES "^holoscan-(essential|vision|inference|visualization)-examples$")
        set(expected_group "${CMAKE_MATCH_1}")
    else()
        set(expected_group core)
    endif()
    string(TOUPPER "${component}" component_upper)
    if(NOT "${CPACK_COMPONENT_${component_upper}_GROUP}" STREQUAL expected_group)
        message(FATAL_ERROR "${component} must belong to the ${expected_group} package group")
    endif()
endforeach()

# A grouped archive needs one owner for the schema root stub. The selected component set, after
# generator filtering, must control that install-time choice on every CPack invocation.
function(assert_schema_root_selection expected)
    set(expected_variables
        "UNRELATED_OPTION=keep"
        "_HOLOSCAN_CPACK_SCHEMA_ROOT_SENSOR_EXTRA=preserve"
        "_HOLOSCAN_CPACK_SCHEMA_ROOT_SENSOR=${expected}")
    if(NOT "${CPACK_CUSTOM_INSTALL_VARIABLES}" STREQUAL "${expected_variables}")
        message(FATAL_ERROR
            "Schema root composition must select ${expected} and preserve unrelated variables: "
            "${CPACK_CUSTOM_INSTALL_VARIABLES}")
    endif()
endfunction()

function(check_schema_root_selection generator expected)
    set(CPACK_COMPONENTS_ALL ${ARGN})
    set(CPACK_GENERATOR "${generator}")
    set(HOLOSCAN_CPACK_INCLUDE_EXAMPLES OFF)
    set(CPACK_CUSTOM_INSTALL_VARIABLES
        "UNRELATED_OPTION=keep"
        "_HOLOSCAN_CPACK_SCHEMA_ROOT_SENSOR=ON"
        "_HOLOSCAN_CPACK_SCHEMA_ROOT_SENSOR_EXTRA=preserve"
        "_HOLOSCAN_CPACK_SCHEMA_ROOT_SENSOR=OFF")
    include("${CPACK_PROJECT_CONFIG_FILE}")
    assert_schema_root_selection("${expected}")
    # Reusing the script in the same process must replace its own value, not accumulate it.
    include("${CPACK_PROJECT_CONFIG_FILE}")
    assert_schema_root_selection("${expected}")
endfunction()

check_schema_root_selection(TGZ ON holoscan-python_libs holoscan-sensor-io-python_libs)
check_schema_root_selection(TGZ OFF holoscan-python_libs)
check_schema_root_selection(TGZ OFF holoscan-sensor-io-python_libs)
check_schema_root_selection(TGZ OFF holoscan-core)
check_schema_root_selection(DEB OFF holoscan-python_libs holoscan-sensor-io-python_libs)

function(check_schema_root_generator_switch)
    set(HOLOSCAN_CPACK_INCLUDE_EXAMPLES OFF)
    set(CPACK_CUSTOM_INSTALL_VARIABLES
        "UNRELATED_OPTION=keep" "_HOLOSCAN_CPACK_SCHEMA_ROOT_SENSOR_EXTRA=preserve")
    set(CPACK_COMPONENTS_ALL holoscan-python_libs holoscan-sensor-io-python_libs)
    set(CPACK_GENERATOR TGZ)
    include("${CPACK_PROJECT_CONFIG_FILE}")
    assert_schema_root_selection(ON)
    set(CPACK_GENERATOR DEB)
    include("${CPACK_PROJECT_CONFIG_FILE}")
    assert_schema_root_selection(OFF)
    set(CPACK_GENERATOR TGZ)
    include("${CPACK_PROJECT_CONFIG_FILE}")
    assert_schema_root_selection(OFF)
    set(CPACK_COMPONENTS_ALL holoscan-python_libs holoscan-sensor-io-python_libs)
    include("${CPACK_PROJECT_CONFIG_FILE}")
    assert_schema_root_selection(ON)
endfunction()
check_schema_root_generator_switch()

set(CPACK_GENERATOR DEB)
include("${CPACK_PROJECT_CONFIG_FILE}")
if(NOT CPACK_COMPONENTS_GROUPING STREQUAL "ONE_PER_GROUP")
    message(FATAL_ERROR "Granular CPack must emit one artifact per component group")
endif()
if(NOT CPACK_DEB_COMPONENT_INSTALL OR NOT CPACK_DEBIAN_ENABLE_COMPONENT_DEPENDS)
    message(FATAL_ERROR "Granular Debian component packaging and dependencies must be enabled")
endif()
if(NOT CPACK_ARCHIVE_COMPONENT_INSTALL)
    message(FATAL_ERROR "Granular archive component packaging must be enabled")
endif()
foreach(group IN ITEMS CORE ESSENTIAL RDMA_READINESS VISION INFERENCE VISUALIZATION)
    if(NOT DEFINED CPACK_ARCHIVE_${group}_FILE_NAME
            OR "${CPACK_ARCHIVE_${group}_FILE_NAME}" STREQUAL "")
        message(FATAL_ERROR "Granular archive name is missing for ${group}")
    endif()
endforeach()

# Examples are packaged only when requested at CPack time.
foreach(include_examples IN ITEMS OFF ON)
    if(include_examples AND NOT CPACK_HOLOSCAN_EXAMPLE_COMPONENTS)
        continue()
    endif()
    include("${HOLOSCAN_CPACK_CONFIG}")
    set(HOLOSCAN_CPACK_INCLUDE_EXAMPLES ${include_examples})
    set(CPACK_GENERATOR TGZ)
    include("${CPACK_PROJECT_CONFIG_FILE}")
    foreach(component IN LISTS CPACK_HOLOSCAN_EXAMPLE_COMPONENTS)
        if(include_examples AND NOT component IN_LIST CPACK_COMPONENTS_ALL)
            message(FATAL_ERROR "HOLOSCAN_CPACK_INCLUDE_EXAMPLES must package ${component}")
        elseif(NOT include_examples AND component IN_LIST CPACK_COMPONENTS_ALL)
            message(FATAL_ERROR "Packages must exclude ${component} by default")
        endif()
    endforeach()
endforeach()
unset(HOLOSCAN_CPACK_INCLUDE_EXAMPLES)

# Reload the complete inventory so each mode must independently exclude Python bindings.
foreach(monolithic IN ITEMS OFF ON)
    include("${HOLOSCAN_CPACK_CONFIG}")
    set(HOLOSCAN_CPACK_MONOLITHIC_PACKAGE ${monolithic})
    set(CPACK_GENERATOR DEB)
    include("${CPACK_PROJECT_CONFIG_FILE}")
    foreach(component IN LISTS CPACK_COMPONENTS_ALL)
        if(component MATCHES "-python_libs$")
            message(FATAL_ERROR
                "Debian packages must omit ${component} (monolithic=${monolithic})")
        endif()
    endforeach()
endforeach()
