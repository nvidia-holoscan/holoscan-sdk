# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

include(GoogleTest)

function(holoscan_configure_cuda_execution_test_clang_tidy target_name)
    if(HOLOSCAN_ENABLE_CLANG_TIDY AND CMAKE_CXX_CLANG_TIDY)
        # Keep high-signal clang-tidy checks on test targets, but disable checks made noisy by
        # GTest assertion macro expansions.
        set(_holoscan_cuda_execution_test_clang_tidy_checks
            "${CLANG_TIDY_CHECKS},-readability-function-cognitive-complexity"
        )
        set_target_properties(${target_name}
            PROPERTIES
                CXX_CLANG_TIDY "${CMAKE_CXX_CLANG_TIDY};--checks=${_holoscan_cuda_execution_test_clang_tidy_checks}"
        )
        unset(_holoscan_cuda_execution_test_clang_tidy_checks)
    endif()
endfunction()

add_executable(cuda_execution_test
    test_cuda_event_pool.cpp
    test_cuda_graph_region_resources.cpp
    test_gpu_resident_graph.cu
    test_gpu_resident_copy_policy.cpp
    test_gpu_resident_copy_rewrite.cu
    test_cuda_condition_lifetime.cu
    test_cuda_condition_retirement.cu
    test_cuda_condition_restart.cu
    test_cuda_green_context.cpp
    test_cuda_green_context_driver.cpp
    test_cuda_stream_pool.cpp
    ../common/allocation_counter.cpp
)
holoscan_configure_cuda_execution_test_clang_tidy(cuda_execution_test)
set_target_properties(cuda_execution_test PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)

# Private test entry points require the archive alongside the public shared library. Each image
# has its own private static state: never compare a direct private registry with run_async() state.
# Use public session assertions and separate same-image private-owner tests for retention.
target_link_libraries(cuda_execution_test
    PRIVATE
        holoscan_core_private_archive
        holoscan::core
        GTest::gtest_main
)

target_include_directories(cuda_execution_test
    PRIVATE
        ${holoscan_SOURCE_DIR}/src
)

gtest_discover_tests(cuda_execution_test
    DISCOVERY_MODE PRE_TEST
    TEST_PREFIX CUDA_EXECUTION.
    WORKING_DIRECTORY ${holoscan_BINARY_DIR}
)

# Build the standalone hardware self-test even when the full examples tree is disabled.
add_executable(gpu_resident_mapped_input_test
    ${holoscan_SOURCE_DIR}/examples/cuda_graph_region/cpp/gpu_resident_mapped_input.cu
)
target_compile_features(gpu_resident_mapped_input_test PRIVATE cxx_std_20 cuda_std_20)
target_link_libraries(gpu_resident_mapped_input_test
    PRIVATE CUDA::cudart holoscan::core Threads::Threads
)
add_test(NAME CUDA_EXECUTION.GPUResidentMappedInput COMMAND gpu_resident_mapped_input_test)
set_tests_properties(CUDA_EXECUTION.GPUResidentMappedInput
    PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 30 LABELS "cuda;gpu-resident"
)

# CDP support depends on the toolkit and the complete configured architecture list.
# Probe device linking rather than excluding capable systems by host architecture.
include("${CMAKE_CURRENT_LIST_DIR}/check_cuda_dynamic_parallelism.cmake")
holoscan_check_cuda_dynamic_parallelism(_holoscan_test_cdp_supported)
if(_holoscan_test_cdp_supported)
    # CDP must be device-linked separately; keep relocatable device code out of the ordinary suite.
    add_executable(gpu_resident_cdp_fallback_test test_gpu_resident_cdp_fallback.cu)
    set_target_properties(gpu_resident_cdp_fallback_test PROPERTIES
        CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON
        CUDA_SEPARABLE_COMPILATION ON CUDA_RESOLVE_DEVICE_SYMBOLS ON
    )
    target_include_directories(gpu_resident_cdp_fallback_test PRIVATE ${holoscan_SOURCE_DIR}/src)
    target_link_libraries(gpu_resident_cdp_fallback_test PRIVATE
        holoscan_core_private_archive holoscan::core GTest::gtest_main
    )
    gtest_discover_tests(gpu_resident_cdp_fallback_test
        DISCOVERY_MODE PRE_TEST TEST_PREFIX CUDA_EXECUTION.
        WORKING_DIRECTORY ${holoscan_BINARY_DIR}
        PROPERTIES TIMEOUT 20 LABELS "cuda;negative" RUN_SERIAL TRUE
    )

    # Independent native CUDA API investigation; deliberately links no Holoscan runtime.
    add_executable(cuda_conditional_launch_restrictions_test
        test_cuda_conditional_launch_restrictions.cu
    )
    set_target_properties(cuda_conditional_launch_restrictions_test PROPERTIES
        CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON
        CUDA_SEPARABLE_COMPILATION ON CUDA_RESOLVE_DEVICE_SYMBOLS ON
    )
    target_link_libraries(cuda_conditional_launch_restrictions_test PRIVATE CUDA::cudart GTest::gtest_main)
    gtest_discover_tests(cuda_conditional_launch_restrictions_test
        DISCOVERY_MODE PRE_TEST TEST_PREFIX CUDA_EXECUTION.
        WORKING_DIRECTORY ${holoscan_BINARY_DIR}
        PROPERTIES TIMEOUT 20 LABELS "cuda;negative" RUN_SERIAL TRUE
    )
else()
    message(STATUS
        "Skipping CDP characterization targets: this CUDA toolchain cannot device-link "
        "child kernel launches for architectures ${CMAKE_CUDA_ARCHITECTURES}. "
        "Production GPU-resident tests remain enabled; see CMakeConfigureLog.yaml.")
endif()

# REQ: RUNTIME-112
# REQ: RUNTIME-113
foreach(_mode LAZY EAGER)
    add_test(NAME CUDA_EXECUTION.GPUResidentProducerLoading.${_mode}
        COMMAND ${CMAKE_COMMAND} -E env "CUDA_MODULE_LOADING=${_mode}"
            $<TARGET_FILE:cuda_execution_test>
            --gtest_filter=GPUResidentGraphTest.PreloadedProducerKernelStartsAfterLaunchWithAdvisoryOnly)
    set_tests_properties(CUDA_EXECUTION.GPUResidentProducerLoading.${_mode}
        PROPERTIES TIMEOUT 30 LABELS "cuda;gpu-resident")
endforeach()
