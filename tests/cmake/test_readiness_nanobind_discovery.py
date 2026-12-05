# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configure actual readiness examples with isolated external package choices.

The SDK link targets are placeholders: these tests qualify package discovery,
not compilation or execution of an installed provider. Nanobind comes from the
development environment's genuine package; nothing is fetched by the fixture.
"""

import os
import shutil
import subprocess
import venv
from pathlib import Path

import nanobind
import pytest

SDK = Path(__file__).resolve().parents[2]


@pytest.fixture
def discovery(tmp_path):
    environment = tmp_path / "python"
    venv.EnvBuilder(with_pip=False).create(environment)
    python = environment / "bin/python"
    site = Path(
        subprocess.check_output(
            [str(python), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
            text=True,
            timeout=10,
        ).strip()
    )
    package = tmp_path / "external/nanobind"
    shutil.copytree(
        Path(nanobind.__file__).parent, package, ignore=shutil.ignore_patterns("__pycache__")
    )
    assert (package / "cmake/nanobind-config-version.cmake").is_file()
    source = tmp_path / "source"
    source.mkdir()
    (source / "CMakeLists.txt").write_text(
        f"""cmake_minimum_required(VERSION 4.0)
project(readiness_discovery LANGUAGES CXX)
include(GNUInstallDirs)
add_library(holoscan::core INTERFACE IMPORTED)
add_library(holoscan::essential INTERFACE IMPORTED)
include([==[{SDK / "examples/cmake/HoloscanExampleInstall.cmake"}]==])
set(HOLOSCAN_EXAMPLES_SOURCE_DIR [==[{SDK / "examples"}]==])
set(HOLOSCAN_EXAMPLES_INSTALL_DIR "lib/holoscan/examples")
set(HOLOSCAN_EXAMPLES_IN_SDK_BUILD OFF)
set(_holoscan_readiness_python_examples "${{ENABLE_PYTHON}}")
add_subdirectory([==[{SDK / "examples/external_readiness"}]==] readiness)
if(ENABLE_PYTHON)
    if(NOT TARGET readiness_demo_native)
        message(FATAL_ERROR "Python provider was not configured")
    endif()
    get_directory_property(selected DIRECTORY [==[{SDK / "examples/external_readiness"}]==]
        DEFINITION nanobind_DIR)
    file(WRITE "${{CMAKE_BINARY_DIR}}/selected.txt" "${{selected}}")
    get_target_property(suffix readiness_demo_native SUFFIX)
    if(NOT suffix STREQUAL ".abi3.so")
        message(FATAL_ERROR "Provider lost its stable ABI suffix: ${{suffix}}")
    endif()
elseif(TARGET readiness_demo_native OR DEFINED Python_VERSION OR DEFINED nanobind_FOUND)
    message(FATAL_ERROR "Native-only configuration discovered Python or nanobind")
endif()
"""
    )
    return source, tmp_path / "build", python, site, package


def configure(discovery, *args, python_package=False, enabled=True, environment_hint=None):
    source, build, python, site, package = discovery
    if python_package:
        shutil.copytree(package, site / "nanobind")
    env = os.environ.copy()
    for name in (
        "PYTHONPATH",
        "PYTHONHOME",
        "CMAKE_PREFIX_PATH",
        "nanobind_DIR",
        "nanobind_ROOT",
        "NANOBIND_ROOT",
    ):
        env.pop(name, None)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if environment_hint is not None:
        env["nanobind_DIR"] = str(environment_hint)
    result = subprocess.run(
        [
            "cmake",
            "-S",
            str(source),
            "-B",
            str(build),
            f"-DPython_EXECUTABLE={python}",
            f"-DENABLE_PYTHON={'ON' if enabled else 'OFF'}",
            "-DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF",
            "-DCMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY=OFF",
            *args,
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    (source.parent / "configure.log").write_text(result.stdout + result.stderr)
    return result


def assert_selected(discovery, result, expected):
    assert result.returncode == 0, result.stdout + result.stderr
    assert Path((discovery[1] / "selected.txt").read_text()).resolve() == expected.resolve()


def test_absent_package_fails_without_fetching(discovery):
    result = configure(discovery)
    assert result.returncode != 0
    assert "nanobind" in result.stdout + result.stderr
    assert not (discovery[3] / "nanobind").exists()


@pytest.mark.parametrize("cached", [False, True])
def test_python_package_is_discovered_without_a_hint(discovery, cached):
    args = ["-Dnanobind_DIR=nanobind_DIR-NOTFOUND"] if cached else []
    result = configure(discovery, *args, python_package=True)
    assert_selected(discovery, result, discovery[3] / "nanobind/cmake")


@pytest.mark.parametrize("hint", ["directory", "prefix", "environment"])
def test_external_config_works_without_python_package(discovery, hint):
    package = discovery[4]
    args = []
    environment_hint = None
    if hint == "directory":
        args.append(f"-Dnanobind_DIR={package / 'cmake'}")
    elif hint == "prefix":
        args.append(f"-DCMAKE_PREFIX_PATH={package}")
    else:
        environment_hint = package / "cmake"
    result = configure(discovery, *args, environment_hint=environment_hint)
    assert_selected(discovery, result, package / "cmake")
    assert not (discovery[3] / "nanobind").exists()


def test_explicit_config_precedes_python_package(discovery):
    package = discovery[4]
    result = configure(discovery, f"-Dnanobind_DIR={package / 'cmake'}", python_package=True)
    assert_selected(discovery, result, package / "cmake")


@pytest.mark.parametrize("hint", ["directory", "environment"])
def test_broken_explicit_directory_is_not_replaced(discovery, hint):
    missing = discovery[4].parent / "missing"
    args = [f"-DCMAKE_PREFIX_PATH={discovery[4]}"]
    if hint == "directory":
        args.append(f"-Dnanobind_DIR={missing}")
    result = configure(
        discovery,
        *args,
        python_package=True,
        environment_hint=missing if hint == "environment" else None,
    )
    assert result.returncode != 0, result.stdout + result.stderr
    assert "nanobind" in result.stdout + result.stderr


@pytest.mark.parametrize("hint", ["directory", "prefix"])
def test_incompatible_config_is_not_replaced_by_python_package(discovery, hint):
    rejected = discovery[4].parent / "incompatible"
    shutil.copytree(discovery[4], rejected)
    version = rejected / "cmake/nanobind-config-version.cmake"
    # Deliberate negative fixture only: make the genuine package reject this request.
    version.write_text(
        "set(PACKAGE_VERSION_COMPATIBLE FALSE)\nset(PACKAGE_VERSION_EXACT FALSE)\nreturn()\n"
        + version.read_text()
    )
    args = (
        [f"-Dnanobind_DIR={rejected / 'cmake'}"]
        if hint == "directory"
        else [f"-DCMAKE_PREFIX_PATH={rejected}"]
    )
    result = configure(discovery, *args, python_package=True)
    assert result.returncode != 0, result.stdout + result.stderr
    assert "not accepted" in result.stdout + result.stderr


def test_native_only_does_not_discover_python_or_nanobind(discovery):
    result = configure(
        discovery,
        "-DPython_EXECUTABLE=/missing/python",
        "-Dnanobind_DIR=/missing/nanobind",
        enabled=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
