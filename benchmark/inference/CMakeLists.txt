# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# HoloInfer TRT dispatch-overhead benchmark.
#
# Purpose: regression guard for HoloInfer dispatch latency on the TRT backend.
#   * Produces Google Benchmark JSON (one measurement block, N repetitions).
#   * A companion Python checker (scripts/check_baseline.py) compares the median of
#     repetition medians against a committed per-GPU baseline under baselines/.
#   * Default push CI must exclude the `benchmark` label (see README); this target
#     is intended for the explicit perf job.

set(_inference_benchmark_source_root "${holoscan_SOURCE_DIR}")

add_executable(inference_dispatch_benchmark
    bench_inference_dispatch.cpp
)
holoscan_configure_cxx20_target(inference_dispatch_benchmark PRIVATE)

target_include_directories(inference_dispatch_benchmark PRIVATE
    "${_inference_benchmark_source_root}/modules/inference/src/include"
)

if(NOT TARGET TensorRT::nvinfer)
    include("${_inference_benchmark_source_root}/cmake/deps/tensorrt.cmake")
endif()

target_link_libraries(inference_dispatch_benchmark PRIVATE
    benchmark::benchmark
    holoinfer
    CUDA::cudart
    TensorRT::nvinfer
)

# Stage the ONNX test model next to the benchmark binary so the benchmark can
# load it with a stable relative path regardless of the invoking CWD.
set(_inference_benchmark_models_dst
    "${CMAKE_CURRENT_BINARY_DIR}/test_models")
file(COPY
    "${_inference_benchmark_source_root}/modules/inference/tests/test_models"
    DESTINATION "${CMAKE_CURRENT_BINARY_DIR}"
)
target_compile_definitions(inference_dispatch_benchmark PRIVATE
    HOLOSCAN_INFERENCE_BENCHMARK_MODEL_DIR="${_inference_benchmark_models_dst}"
)

add_dependencies(holoscan-benchmark-targets inference_dispatch_benchmark)

if(BUILD_TESTING)
    find_package(Python3 COMPONENTS Interpreter QUIET)

    # CPU-only regression checks belong in ordinary MR validation.
    if(Python3_Interpreter_FOUND)
        add_test(NAME INFERENCE_BENCHMARK_TOOL_TESTS
            COMMAND ${Python3_EXECUTABLE} -m pytest -q "${CMAKE_CURRENT_SOURCE_DIR}/tests"
        )
        set_tests_properties(INFERENCE_BENCHMARK_TOOL_TESTS PROPERTIES
            LABELS "unit;inference"
            TIMEOUT 120
        )
    endif()

    set(_inference_bench_json
        "${CMAKE_CURRENT_BINARY_DIR}/inference_dispatch_benchmark.json")
    set(_inference_bench_baselines_dir
        "${CMAKE_CURRENT_SOURCE_DIR}/baselines")
    set(_inference_bench_check
        "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_baseline.py")
    set(_inference_bench_ctest_runner
        "${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_ctest.sh")

    # Record exit 77 because CTest considers a skipped fixture setup successful.
    add_test(NAME BENCHMARK_INFERENCE_DISPATCH
        COMMAND sh "${_inference_bench_ctest_runner}" measure "${_inference_bench_json}"
            $<TARGET_FILE:inference_dispatch_benchmark>
            --benchmark_filter=TRT_IdentityFp32_Batch1_DispatchOverhead
            --benchmark_repetitions=5
            --benchmark_min_time=10000x
            --benchmark_display_aggregates_only=false
            --benchmark_out=${_inference_bench_json}
            --benchmark_out_format=json
    )
    set_tests_properties(BENCHMARK_INFERENCE_DISPATCH PROPERTIES
        LABELS "benchmark;inference_benchmark"
        FIXTURES_SETUP inference_dispatch_results
        RUN_SERIAL TRUE
        SKIP_RETURN_CODE 77
        TIMEOUT 300
        ENVIRONMENT "LD_LIBRARY_PATH=${${HOLOSCAN_PACKAGE_NAME}_BINARY_DIR}/lib:$ENV{LD_LIBRARY_PATH}"
    )

    # Compare the measured numbers against the committed per-GPU baseline.
    # Exit 77 (treated as SKIP by CTest) when the baseline for the current GPU
    # is missing, so a fresh runner doesn't fail CI before first-time capture.
    if(Python3_Interpreter_FOUND)
        add_test(NAME BENCHMARK_INFERENCE_DISPATCH_BASELINE_CHECK
            COMMAND sh "${_inference_bench_ctest_runner}" check "${_inference_bench_json}"
                ${Python3_EXECUTABLE} ${_inference_bench_check}
                --results ${_inference_bench_json}
                --baselines ${_inference_bench_baselines_dir}
        )
        set_tests_properties(BENCHMARK_INFERENCE_DISPATCH_BASELINE_CHECK PROPERTIES
            LABELS "benchmark;inference_benchmark"
            SKIP_RETURN_CODE 77
            TIMEOUT 60
            FIXTURES_REQUIRED inference_dispatch_results
        )
    endif()
endif()

unset(_inference_benchmark_source_root)
unset(_inference_benchmark_models_dst)
unset(_inference_bench_json)
unset(_inference_bench_baselines_dir)
unset(_inference_bench_check)
unset(_inference_bench_ctest_runner)
