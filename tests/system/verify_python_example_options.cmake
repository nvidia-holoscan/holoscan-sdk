# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

foreach(required IN ITEMS HOLOSCAN_EXAMPLE_HELPER HOLOSCAN_TEST_WORK_DIR HOLOSCAN_GENERATOR)
    if(NOT DEFINED ${required} OR "${${required}}" STREQUAL "")
        message(FATAL_ERROR "${required} is required")
    endif()
endforeach()
file(REMOVE_RECURSE "${HOLOSCAN_TEST_WORK_DIR}")
file(MAKE_DIRECTORY "${HOLOSCAN_TEST_WORK_DIR}")
foreach(payload IN ITEMS native core full)
    set(root "${HOLOSCAN_TEST_WORK_DIR}/payload-${payload}")
    file(MAKE_DIRECTORY "${root}")
    if(NOT payload STREQUAL "native")
        file(MAKE_DIRECTORY "${root}/holoscan")
        file(WRITE "${root}/holoscan/__init__.py" "# Policy-only fixture; not imported.\n")
        file(WRITE "${root}/holoscan/_core.abi3.so" "Policy-only placeholder\n")
    endif()
    if(payload STREQUAL "full")
        file(MAKE_DIRECTORY "${root}/holoscan/readiness")
        file(WRITE "${root}/holoscan/readiness/__init__.py" "# Policy-only fixture.\n")
        file(WRITE "${root}/holoscan/readiness/_readiness.abi3.so" "Policy-only placeholder\n")
    endif()
endforeach()

function(configure_case label payload standalone expected_python expected_readiness
        expected_explicit expected_cached expected_error)
    set(command "${CMAKE_COMMAND}"
        -S "${CMAKE_CURRENT_LIST_DIR}/python_example_options"
        -B "${HOLOSCAN_TEST_WORK_DIR}/${label}"
        -G "${HOLOSCAN_GENERATOR}"
        "-DHOLOSCAN_EXAMPLE_HELPER:FILEPATH=${HOLOSCAN_EXAMPLE_HELPER}"
        "-DPAYLOAD_ROOT:PATH=${HOLOSCAN_TEST_WORK_DIR}/payload-${payload}"
        "-DREADINESS_ONLY:BOOL=${standalone}"
        "-DEXPECT_PYTHON=${expected_python}"
        "-DEXPECT_READINESS=${expected_readiness}"
        "-DEXPECT_EXPLICIT=${expected_explicit}"
        "-DEXPECT_CACHED=${expected_cached}"
        ${ARGN})
    if(DEFINED HOLOSCAN_GENERATOR_PLATFORM AND NOT HOLOSCAN_GENERATOR_PLATFORM STREQUAL "")
        list(APPEND command -A "${HOLOSCAN_GENERATOR_PLATFORM}")
    endif()
    if(DEFINED HOLOSCAN_GENERATOR_TOOLSET AND NOT HOLOSCAN_GENERATOR_TOOLSET STREQUAL "")
        list(APPEND command -T "${HOLOSCAN_GENERATOR_TOOLSET}")
    endif()
    execute_process(COMMAND ${command} RESULT_VARIABLE result
        OUTPUT_VARIABLE output ERROR_VARIABLE error TIMEOUT 30)
    file(APPEND "${HOLOSCAN_TEST_WORK_DIR}/${label}.log" "${output}${error}\n")
    if(expected_error STREQUAL "")
        if(NOT result EQUAL 0)
            message(FATAL_ERROR "${label} failed: ${output}${error}")
        endif()
    elseif(result EQUAL 0 OR NOT "${output}${error}" MATCHES "${expected_error}")
        message(FATAL_ERROR "${label} did not reject the missing selected payload: ${output}${error}")
    endif()
endfunction()

# No override is passed in these rows. Reusing each build directory discriminates accidental
# caching of the first automatic value from recomputing the selected-prefix policy.
foreach(standalone IN ITEMS OFF ON)
    foreach(payload IN ITEMS native core full)
        set(expected_python OFF)
        set(expected_readiness OFF)
        if(payload STREQUAL "full")
            set(expected_python ON)
            set(expected_readiness ON)
        elseif(payload STREQUAL "core" AND NOT standalone)
            set(expected_python ON)
        endif()
        foreach(repeat RANGE 1 2)
            configure_case("auto-${standalone}-${payload}" "${payload}" "${standalone}"
                "${expected_python}" "${expected_readiness}" OFF 0 "")
        endforeach()
    endforeach()
endforeach()

# Changing the selected payload in the same build directory must recompute both automatic
# choices, including transitions back to the initial complete payload. No override is supplied.
foreach(standalone IN ITEMS OFF ON)
    foreach(payload IN ITEMS full core native full)
        set(expected_python OFF)
        set(expected_readiness OFF)
        if(payload STREQUAL "full")
            set(expected_python ON)
            set(expected_readiness ON)
        elseif(payload STREQUAL "core" AND NOT standalone)
            set(expected_python ON)
        endif()
        configure_case("transition-${standalone}" "${payload}" "${standalone}"
            "${expected_python}" "${expected_readiness}" OFF 0 "")
    endforeach()
endforeach()

# The umbrella previously chose ON automatically for Core-only. The same-valued explicit cache
# override must now reject missing readiness instead of being mistaken for another auto choice.
configure_case(auto-OFF-core core OFF ON OFF ON 1 "requires.*readiness"
    -DHOLOSCAN_BUILD_PYTHON_EXAMPLES:BOOL=ON)
configure_case(explicit-missing-core native ON OFF OFF ON 1 "requires.*Core"
    -DHOLOSCAN_BUILD_PYTHON_EXAMPLES:BOOL=ON)
foreach(standalone IN ITEMS OFF ON)
    configure_case("explicit-off-${standalone}" native "${standalone}" OFF OFF ON 1 ""
        -DHOLOSCAN_BUILD_PYTHON_EXAMPLES:BOOL=OFF)
    configure_case("parent-off-${standalone}" full "${standalone}" OFF OFF ON 0 ""
        -DPARENT_VALUE=OFF)
    configure_case("parent-on-${standalone}" full "${standalone}" ON ON ON 0 ""
        -DPARENT_VALUE=ON)
endforeach()
