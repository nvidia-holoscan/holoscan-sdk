# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the production CMake subtree and event owner without CUDA hardware."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[1]
SDK = SOURCE.parents[1]


@pytest.mark.skipif(
    not shutil.which("cmake") or not shutil.which("c++"), reason="CMake and a C++ compiler required"
)
def test_embedded_project_keeps_sdk_paths_and_separates_performance_tests(tmp_path):
    (tmp_path / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 4.0)\nproject(outer LANGUAGES CXX)\n"
        "include(CTest)\n"
        "function(holoscan_configure_cxx20_target)\nendfunction()\n"
        "add_library(holoinfer INTERFACE)\n"
        "add_library(benchmark::benchmark INTERFACE IMPORTED)\n"
        "add_library(CUDA::cudart INTERFACE IMPORTED)\n"
        "add_library(TensorRT::nvinfer INTERFACE IMPORTED)\n"
        "add_custom_target(holoscan-benchmark-targets)\n"
        f'set(holoscan_SOURCE_DIR "{SDK.as_posix()}")\n'
        f'add_subdirectory("{SOURCE.as_posix()}" inference)\n'
        'add_test(NAME ordinary_unit COMMAND "${CMAKE_COMMAND}" -E true)\n'
        "get_target_property(dirs inference_dispatch_benchmark INCLUDE_DIRECTORIES)\n"
        'file(WRITE "${CMAKE_BINARY_DIR}/includes.txt" "${dirs}")\n'
    )
    build = tmp_path / "build"
    configured = subprocess.run(
        ["cmake", "-S", str(tmp_path), "-B", str(build)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert configured.returncode == 0, configured.stdout + configured.stderr
    assert str(SDK / "modules/inference/src/include") in (build / "includes.txt").read_text()
    assert (build / "inference/test_models/identity_model.onnx").is_file()
    # Exercise the same label exclusion used by ordinary MR CI, against the
    # production CTest declarations. CPU regressions remain selected.
    listed = subprocess.run(
        ["ctest", "--test-dir", str(build), "--show-only=json-v1", "-LE", "benchmark"],
        capture_output=True,
        text=True,
        check=True,
    )
    names = {test["name"] for test in json.loads(listed.stdout)["tests"]}
    assert "ordinary_unit" in names
    assert "INFERENCE_BENCHMARK_TOOL_TESTS" in names
    assert "BENCHMARK_INFERENCE_DISPATCH" not in names
    assert "BENCHMARK_INFERENCE_DISPATCH_BASELINE_CHECK" not in names


@pytest.mark.skipif(not shutil.which("c++"), reason="C++ compiler required")
def test_event_owner_releases_on_create_failure_and_exception(tmp_path):
    (tmp_path / "cuda_runtime.h").write_text(
        "#pragma once\nusing cudaEvent_t = int*;\n"
        "inline int created = 0, destroyed = 0, fail_on = 0;\n"
        "inline int cudaEventCreate(cudaEvent_t* event) {\n"
        "  if (++created == fail_on) return 1;\n"
        "  *event = new int; return 0;\n}\n"
        "inline int cudaEventDestroy(cudaEvent_t event) {\n"
        "  delete event; ++destroyed; return 0;\n}\n"
    )
    source = tmp_path / "event_test.cpp"
    source.write_text(
        '#include "cuda_event.hpp"\n#include <cassert>\n#include <new>\n'
        "#include <type_traits>\n#include <initializer_list>\n"
        "static_assert(!std::is_copy_constructible_v<ScopedCudaEvent>);\n"
        "static_assert(!std::is_copy_assignable_v<ScopedCudaEvent>);\n"
        "int main() {\n"
        "  for (int failure : {0, 1, 2, 3}) {\n"
        "    created = destroyed = 0; fail_on = failure;\n"
        "    try {\n"
        "      ScopedCudaEvent first, second;\n"
        "      if (cudaEventCreate(&first.handle) == 0 &&\n"
        "          cudaEventCreate(&second.handle) == 0 && failure == 3)\n"
        "        throw std::bad_alloc();\n"
        "    } catch (const std::bad_alloc&) {}\n"
        "    assert(destroyed == (failure == 1 ? 0 : failure == 2 ? 1 : 2));\n"
        "  }\n}\n"
    )
    binary = tmp_path / "event-test"
    compiled = subprocess.run(
        [
            "c++",
            "-std=c++20",
            "-I",
            str(tmp_path),
            "-I",
            str(SOURCE),
            str(source),
            "-o",
            str(binary),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert compiled.returncode == 0, compiled.stderr
    subprocess.run([str(binary)], check=True)
