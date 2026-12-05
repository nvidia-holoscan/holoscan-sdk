# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(holoscan_subprocess_test_support STATIC subprocess.cpp)
target_compile_features(holoscan_subprocess_test_support PRIVATE cxx_std_20)
target_include_directories(holoscan_subprocess_test_support PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/..)
if(WIN32)
    target_compile_definitions(holoscan_subprocess_test_support PRIVATE
        NOMINMAX WIN32_LEAN_AND_MEAN)
endif()
holoscan_configure_test_clang_tidy(holoscan_subprocess_test_support)

add_executable(subprocess_deadline_test subprocess_deadline_test.cpp)
target_compile_features(subprocess_deadline_test PRIVATE cxx_std_20)
target_link_libraries(subprocess_deadline_test PRIVATE holoscan_subprocess_test_support)
if(WIN32)
    target_compile_definitions(subprocess_deadline_test PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
endif()
holoscan_configure_test_clang_tidy(subprocess_deadline_test)
add_test(NAME TEST_SUPPORT.subprocess_write_deadlines COMMAND subprocess_deadline_test)
add_test(NAME TEST_SUPPORT.subprocess_lifetime COMMAND subprocess_deadline_test --lifetime)
set_tests_properties(TEST_SUPPORT.subprocess_write_deadlines TEST_SUPPORT.subprocess_lifetime
    PROPERTIES LABELS "test-support;subprocess" TIMEOUT 20)
