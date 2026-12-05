# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 4.0)
project(holoscan_cooperative_continuation LANGUAGES CXX)

if(PROJECT_IS_TOP_LEVEL)
    include("${CMAKE_CURRENT_LIST_DIR}/CMakeLists.min.txt")
    return()
endif()

add_executable(cooperative_continuation cooperative_continuation.cpp)
target_link_libraries(cooperative_continuation PRIVATE holoscan::core)

if(BUILD_TESTING)
    foreach(scenario counter images)
        string(TOUPPER "${scenario}" scenario_upper)
        foreach(placement SAME SPLIT)
            set(extra_args)
            if(placement STREQUAL "SPLIT")
                list(APPEND extra_args --split)
            endif()
            # REQ: RUNTIME-115
            add_test(NAME EXAMPLE_COOPERATIVE_CONTINUATION_${scenario_upper}_${placement}
                COMMAND cooperative_continuation ${scenario} ${extra_args})
            set_tests_properties(EXAMPLE_COOPERATIVE_CONTINUATION_${scenario_upper}_${placement}
                PROPERTIES TIMEOUT 20 LABELS "examples;runtime;continuation"
                    PASS_REGULAR_EXPRESSION "natural EOS")
        endforeach()
    endforeach()
endif()

holoscan_configure_example_install(cooperative_continuation)
install(TARGETS cooperative_continuation
    RUNTIME DESTINATION "${HOLOSCAN_EXAMPLES_INSTALL_DIR}/cooperative_continuation/cpp"
    COMPONENT holoscan-core-examples
)
