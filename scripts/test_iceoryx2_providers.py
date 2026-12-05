#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check patched source and external iceoryx2 provider selection without Rust/CUDA."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from _git_environment import git_environment

ROOT = Path(__file__).resolve().parents[1]
DEPENDENCY = ROOT / "cmake/deps/iceoryx2.cmake"


@unittest.skipUnless(shutil.which("cmake") and shutil.which("git"), "requires CMake and Git")
class Iceoryx2ProviderTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="iceoryx2 providers ")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.environment = git_environment()
        self.environment.pop("HOLOMQ_ICEORYX2_PREFIX", None)
        self.source = self.root / "caller source"
        self.source.mkdir()
        (self.source / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 4.0)\nproject(external VERSION 0.9.3 LANGUAGES NONE)\n"
            "add_library(static-lib-cxx INTERFACE)\nadd_library(shared-lib-cxx INTERFACE)\n"
            "set_property(TARGET static-lib-cxx shared-lib-cxx PROPERTY ORIGIN caller)\n"
        )
        self.run_command(["git", "init", "-q"], cwd=self.source)
        self.run_command(["git", "add", "."], cwd=self.source)
        self.run_command(
            [
                "git",
                "-c",
                "user.name=Provider fixture",
                "-c",
                "user.email=provider@example.invalid",
                "-c",
                "commit.gpgsign=false",
                "commit",
                "-qm",
                "fixture",
            ],
            cwd=self.source,
        )
        self.commit = self.run_command(["git", "rev-parse", "HEAD"], cwd=self.source).stdout.strip()
        self.project = self.root / "project"
        (self.project / "rapids/cpm").mkdir(parents=True)
        # Model the RAPIDS/CPM boundary; actual CMake find_package, targets and
        # source add_subdirectory execute below. Fetching is validated separately.
        (self.project / "rapids/cpm/find.cmake").write_text(
            "function(rapids_cpm_find name version)\n"
            "if(NOT CPM_DOWNLOAD_iceoryx2-cxx)\n"
            'message(FATAL_ERROR "Patched source fallback was not forced")\nendif()\n'
            "if(CPM_iceoryx2-cxx_SOURCE)\n"
            'add_subdirectory("${CPM_iceoryx2-cxx_SOURCE}" supplier)\n'
            "else()\nadd_library(static-lib-cxx INTERFACE)\n"
            "add_library(shared-lib-cxx INTERFACE)\n"
            "set_property(TARGET static-lib-cxx shared-lib-cxx PROPERTY ORIGIN snapshot)\n"
            "endif()\n"
            'file(WRITE "${CMAKE_BINARY_DIR}/pin" '
            '"${HOLOMQ_ICEORYX2_REPOSITORY}\\n${HOLOMQ_ICEORYX2_GIT_TAG}")\n'
            "endfunction()\n"
        )
        (self.project / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 4.0)\nproject(consumer LANGUAGES NONE)\n"
            'set(rapids-cmake-dir "${CMAKE_SOURCE_DIR}/rapids")\n'
            'set(CARGO_EXECUTABLE "${CMAKE_COMMAND}")\n'
            "if(PREDECLARED)\n"
            "add_library(iceoryx2-cxx::static-lib-cxx INTERFACE IMPORTED GLOBAL)\n"
            "set_property(TARGET iceoryx2-cxx::static-lib-cxx PROPERTY ORIGIN parent)\n"
            "endif()\n"
            f'include("{DEPENDENCY.as_posix()}")\n'
            "if(BUILD_SHARED_LIBS)\nset(target iceoryx2-cxx::shared-lib-cxx)\n"
            "else()\nset(target iceoryx2-cxx::static-lib-cxx)\nendif()\n"
            "get_target_property(origin ${target} ORIGIN)\n"
            'file(WRITE "${CMAKE_BINARY_DIR}/origin" "${origin}")\n'
            "if(DEFINED CPM_DOWNLOAD_iceoryx2-cxx AND NOT CPM_DOWNLOAD_iceoryx2-cxx STREQUAL OFF)\n"
            'message(FATAL_ERROR "Source download policy leaked")\nendif()\n'
        )

    def run_command(self, arguments, cwd=None, check=True, env=None):
        result = subprocess.run(
            arguments,
            cwd=cwd or self.root,
            env=env or self.environment,
            capture_output=True,
            text=True,
            check=False,
        )
        if check:
            assert result.returncode == 0, result.stdout + result.stderr
        return result

    def configure(self, *options, check=True, env=None):
        return self.run_command(
            ["cmake", "-S", str(self.project), "-B", str(self.project / "build"), *options],
            check=check,
            env=env,
        )

    def package(self, name, version="0.9.3"):
        prefix = self.root / name
        for package in ("iceoryx2-cxx", "iceoryx2-c", "iceoryx2-bb-cxx"):
            directory = prefix / "lib/cmake" / package
            directory.mkdir(parents=True)
            (directory / f"{package}-config-version.cmake").write_text(
                f'set(PACKAGE_VERSION "{version}")\nset(PACKAGE_VERSION_COMPATIBLE TRUE)\n'
                f'if(PACKAGE_FIND_VERSION VERSION_EQUAL "{version}")\n'
                "set(PACKAGE_VERSION_EXACT TRUE)\nendif()\n"
            )
            dependencies = (
                "include(CMakeFindDependencyMacro)\n"
                "find_dependency(iceoryx2-bb-cxx)\nfind_dependency(iceoryx2-c)\n"
                if package == "iceoryx2-cxx"
                else ""
            )
            content = dependencies
            names = {
                "iceoryx2-cxx": ("static-lib-cxx", "shared-lib-cxx"),
                "iceoryx2-c": ("static-lib", "shared-lib"),
                "iceoryx2-bb-cxx": ("iceoryx2-bb-cxx",),
            }
            for target_name in names[package]:
                target = f"{package}::{target_name}"
                content += f"add_library({target} INTERFACE IMPORTED GLOBAL)\n"
                content += f'set_property(TARGET {target} PROPERTY ORIGIN "{name}")\n'
            (directory / f"{package}-config.cmake").write_text(content)
        return prefix

    def record_package_origins(self):
        with (self.project / "CMakeLists.txt").open("a") as stream:
            stream.write(
                'set(origins "")\n'
                "foreach(target IN ITEMS iceoryx2-cxx::static-lib-cxx "
                "iceoryx2-c::static-lib iceoryx2-bb-cxx::iceoryx2-bb-cxx)\n"
                "get_target_property(origin ${target} ORIGIN)\n"
                'list(APPEND origins "${origin}")\nendforeach()\n'
                'file(WRITE "${CMAKE_BINARY_DIR}/origins" "${origins}")\n'
            )

    def test_default_snapshot_is_pinned_and_download_setting_is_restored(self):
        self.configure("-DCPM_DOWNLOAD_iceoryx2-cxx=OFF")
        assert (self.project / "build/origin").read_text() == "snapshot"
        assert (self.project / "build/pin").read_text() == (
            "https://github.com/nvidia-holoscan/iceoryx2.git\n"
            "e9e9cfc6d9d05b6529e936079f896f451d98a77f"
        )

    def test_parent_target_is_reused(self):
        self.configure("-DPREDECLARED=ON")
        assert (self.project / "build/origin").read_text() == "parent"
        assert not (self.project / "build/pin").exists()

    def test_caller_checkout_supplies_shared_and_static_targets(self):
        for shared in ("ON", "OFF"):
            self.configure(
                f"-DBUILD_SHARED_LIBS={shared}", f"-DCPM_iceoryx2-cxx_SOURCE={self.source}"
            )
            assert (self.project / "build/origin").read_text() == "caller"

    def test_installed_prefix_switch_reselects_all_three_packages(self):
        prefixes = [self.package("install A"), self.package("install B")]
        self.record_package_origins()
        for prefix in prefixes:
            self.configure(f"-DHOLOMQ_ICEORYX2_PREFIX={prefix}")
            assert (self.project / "build/origins").read_text() == ";".join([prefix.name] * 3)
            assert not (self.project / "build/pin").exists()

    def test_environment_prefix_is_accepted(self):
        prefix = self.package("environment install")
        environment = dict(self.environment, HOLOMQ_ICEORYX2_PREFIX=str(prefix))
        self.configure(env=environment)
        assert (self.project / "build/origin").read_text() == prefix.name

    def test_required_installed_package_uses_the_selected_prefix(self):
        prefix = self.package("required install")
        self.configure(
            f"-DHOLOMQ_ICEORYX2_PREFIX={prefix}",
            "-DCMAKE_REQUIRE_FIND_PACKAGE_iceoryx2-cxx=ON",
        )
        assert (self.project / "build/origin").read_text() == prefix.name
        assert not (self.project / "build/pin").exists()

    def test_required_installed_package_rejects_missing_or_incompatible_provider(self):
        incompatible = self.package("incompatible install", version="0.10.0")
        for prefix in (self.root / "missing install", incompatible):
            with self.subTest(prefix=prefix):
                result = self.configure(
                    f"-DHOLOMQ_ICEORYX2_PREFIX={prefix}",
                    "-DCMAKE_REQUIRE_FIND_PACKAGE_iceoryx2-cxx=ON",
                    check=False,
                )
                assert result.returncode != 0
                assert "iceoryx2-cxx" in result.stdout + result.stderr
                assert not (self.project / "build/pin").exists()

    def test_required_installed_package_resolves_from_target_sysroot(self):
        prefix = self.package("target sysroot/usr")
        host = self.package("host install")
        self.record_package_origins()
        self.configure(
            f"-DHOLOMQ_ICEORYX2_PREFIX={prefix}",
            "-DCMAKE_REQUIRE_FIND_PACKAGE_iceoryx2-cxx=ON",
            f"-DCMAKE_FIND_ROOT_PATH={prefix.parent}",
            "-DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=ONLY",
            f"-DCMAKE_PREFIX_PATH={host}",
        )
        assert (self.project / "build/origins").read_text() == ";".join(["target sysroot/usr"] * 3)
        assert not (self.project / "build/pin").exists()

    def test_required_installed_package_accepts_logical_sysroot_prefix(self):
        prefix = self.package("logical target sysroot/usr")
        host = self.package("logical host install")
        self.record_package_origins()
        with (self.project / "CMakeLists.txt").open("a") as stream:
            stream.write(
                "get_property(selected GLOBAL PROPERTY HOLOMQ_SELECTED_ICEORYX2_PREFIX)\n"
                'file(WRITE "${CMAKE_BINARY_DIR}/selected-prefix" "${selected}")\n'
            )
        for root_variable in ("CMAKE_FIND_ROOT_PATH", "CMAKE_SYSROOT"):
            with self.subTest(root_variable=root_variable):
                build = self.project / root_variable
                self.run_command(
                    [
                        "cmake",
                        "-S",
                        str(self.project),
                        "-B",
                        str(build),
                        "-DHOLOMQ_ICEORYX2_PREFIX=/usr",
                        "-DCMAKE_REQUIRE_FIND_PACKAGE_iceoryx2-cxx=ON",
                        f"-D{root_variable}={prefix.parent}",
                        "-DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=ONLY",
                        f"-DCMAKE_PREFIX_PATH={host}",
                    ]
                )
                assert (build / "origins").read_text() == ";".join(
                    ["logical target sysroot/usr"] * 3
                )
                assert (build / "selected-prefix").read_text() == prefix.resolve().as_posix()
                assert not (build / "pin").exists()

    def test_incompatible_external_version_falls_back_to_the_pinned_snapshot(self):
        prefix = self.package("wrong version", version="0.10.0")
        self.configure(f"-DHOLOMQ_ICEORYX2_PREFIX={prefix}")
        assert (self.project / "build/origin").read_text() == "snapshot"

    def test_requested_external_version_must_not_silently_use_default_source(self):
        result = self.configure("-DHOLOMQ_ICEORYX2_CXX_VERSION=0.10.0", check=False)
        assert result.returncode != 0
        assert "default iceoryx2 source snapshot provides 0.9.3" in result.stdout + result.stderr
        prefix = self.package("requested version", version="0.10.0")
        self.configure("-DHOLOMQ_ICEORYX2_CXX_VERSION=0.10.0", f"-DHOLOMQ_ICEORYX2_PREFIX={prefix}")
        assert (self.project / "build/origin").read_text() == prefix.name

    def test_prefix_candidates_select_one_exact_package_family(self):
        newer = self.package("newer", version="0.10.0")
        exact = self.package("exact")
        self.record_package_origins()
        self.configure(
            f"-DHOLOMQ_ICEORYX2_PREFIX={newer}",
            "-DCMAKE_REQUIRE_FIND_PACKAGE_iceoryx2-cxx=ON",
            env=dict(self.environment, HOLOMQ_ICEORYX2_PREFIX=str(exact)),
        )
        assert (self.project / "build/origins").read_text() == "exact;exact;exact"

    def test_incomplete_family_rejects_ambient_siblings_before_source_fallback(self):
        selected = self.package("incomplete")
        ambient = self.package("ambient")
        shutil.rmtree(selected / "lib/cmake/iceoryx2-c")
        result = self.configure(
            f"-DHOLOMQ_ICEORYX2_PREFIX={selected}",
            f"-DCMAKE_PREFIX_PATH={ambient}",
            check=False,
        )
        assert result.returncode != 0
        assert "outside selected prefix" in result.stdout + result.stderr
        assert not (self.project / "build/pin").exists()

    def test_incomplete_loaded_family_never_enters_source_fallback(self):
        prefix = self.package("incomplete")
        shutil.rmtree(prefix / "lib/cmake/iceoryx2-c")
        result = self.configure(f"-DHOLOMQ_ICEORYX2_PREFIX={prefix}", check=False)
        assert result.returncode != 0
        assert "incomplete or does not provide" in result.stdout + result.stderr
        assert not (self.project / "build/pin").exists()

    def test_same_prefix_with_mismatched_sibling_version_is_rejected(self):
        prefix = self.package("mixed versions")
        version_file = prefix / "lib/cmake/iceoryx2-c/iceoryx2-c-config-version.cmake"
        version_file.write_text(version_file.read_text().replace("0.9.3", "0.10.0"))
        result = self.configure(f"-DHOLOMQ_ICEORYX2_PREFIX={prefix}", check=False)
        assert result.returncode != 0
        assert "package family" in result.stdout + result.stderr
        assert not (self.project / "build/pin").exists()

    def test_source_override_replaces_cached_install(self):
        prefix = self.package("old install")
        self.configure(f"-DHOLOMQ_ICEORYX2_PREFIX={prefix}")
        self.configure("-UHOLOMQ_ICEORYX2_PREFIX", f"-DCPM_iceoryx2-cxx_SOURCE={self.source}")
        assert (self.project / "build/origin").read_text() == "caller"

    def test_required_installation_rejects_source_override(self):
        result = self.configure(
            f"-DCPM_iceoryx2-cxx_SOURCE={self.source}",
            "-DCMAKE_REQUIRE_FIND_PACKAGE_iceoryx2-cxx=ON",
            check=False,
        )
        assert result.returncode != 0
        assert "conflicts with required" in result.stdout + result.stderr
        assert not (self.project / "build/pin").exists()

    def test_source_version_must_match_requested_version(self):
        result = self.configure(
            f"-DCPM_iceoryx2-cxx_SOURCE={self.source}",
            "-DHOLOMQ_ICEORYX2_CXX_VERSION=0.10.0",
            check=False,
        )
        assert result.returncode != 0
        assert "source provides version '0.9.3'" in result.stdout + result.stderr
        source_project = self.source / "CMakeLists.txt"
        source_project.write_text(source_project.read_text().replace("0.9.3", "0.10.0"))
        self.configure(
            f"-DCPM_iceoryx2-cxx_SOURCE={self.source}",
            "-DHOLOMQ_ICEORYX2_CXX_VERSION=0.10.0",
        )
        assert (self.project / "build/origin").read_text() == "caller"

    def test_wrong_linkage_install_never_enters_source_fallback(self):
        prefix = self.package("static only")
        cxx_config = prefix / "lib/cmake/iceoryx2-cxx/iceoryx2-cxx-config.cmake"
        cxx_config.write_text(
            "".join(
                line for line in cxx_config.read_text().splitlines(True) if "shared" not in line
            )
        )
        for required in ("ON", "OFF"):
            with self.subTest(required=required):
                result = self.configure(
                    f"-DHOLOMQ_ICEORYX2_PREFIX={prefix}",
                    f"-DCMAKE_REQUIRE_FIND_PACKAGE_iceoryx2-cxx={required}",
                    "-DBUILD_SHARED_LIBS=ON",
                    check=False,
                )
                assert result.returncode != 0
                assert "shared-lib-cxx" in result.stdout + result.stderr
                assert not (self.project / "build/pin").exists()

    def test_local_only_mode_needs_an_external_provider(self):
        result = self.configure("-DCPM_LOCAL_PACKAGES_ONLY=ON", check=False)
        assert result.returncode != 0
        assert "Local-only mode" in result.stdout + result.stderr
        assert not (self.project / "build/pin").exists()
        self.configure("-DCPM_LOCAL_PACKAGES_ONLY=ON", f"-DCPM_iceoryx2-cxx_SOURCE={self.source}")
        assert (self.project / "build/origin").read_text() == "caller"

    def test_source_fallback_restores_all_caller_package_policies(self):
        with (self.project / "CMakeLists.txt").open("a") as stream:
            stream.write(
                "if(NOT CPM_USE_LOCAL_PACKAGES OR NOT CPM_LOCAL_PACKAGES_ONLY)\n"
                'message(FATAL_ERROR "CPM package policy leaked")\nendif()\n'
            )
        self.configure(
            "-DCPM_USE_LOCAL_PACKAGES=ON",
            "-DCPM_LOCAL_PACKAGES_ONLY=ON",
            f"-DCPM_iceoryx2-cxx_SOURCE={self.source}",
        )
        assert (self.project / "build/origin").read_text() == "caller"

    @unittest.skipUnless(
        os.environ.get("HOLOSCAN_TEST_CPM_MODULE"), "set HOLOSCAN_TEST_CPM_MODULE for real CPM"
    )
    def test_real_cpm_source_fallback_rejects_newer_ambient_package(self):
        cpm = Path(os.environ["HOLOSCAN_TEST_CPM_MODULE"]).resolve()
        assert cpm.is_file()
        newer = self.package("newer ambient", version="0.10.0")
        (self.project / "rapids/cpm/find.cmake").write_text(
            f'include("{cpm.as_posix()}")\n'
            "function(rapids_cpm_find name version)\n"
            "CPMAddPackage(NAME ${name} VERSION ${version} "
            f'SOURCE_DIR "{self.source.as_posix()}")\n'
            "endfunction()\n"
        )
        self.configure("-DCPM_USE_LOCAL_PACKAGES=ON", f"-DCMAKE_PREFIX_PATH={newer}")
        assert (self.project / "build/origin").read_text() == "caller"

    def test_nested_subproject_preserves_dependency_overrides(self):
        self.check_nested_sdk_configures("CMAKE.subproject_configure")

    @unittest.skipIf(sys.platform == "win32", "FlatBuffers install fixture uses a POSIX shell stub")
    def test_nested_flatbuffers_preserves_dependency_overrides(self):
        self.check_nested_sdk_configures("CHANNEL_SCHEMA.predeclared_flatbuffers_provider_install")

    def check_nested_sdk_configures(self, test_name):
        source = self.source
        prefix = self.root / "installed prefix"
        prefix.mkdir()
        system = ROOT / "tests/system"
        declarations = (system / "CMakeLists.txt").read_text()
        preamble_start = declarations.index("set(_holoscan_test_iceoryx2_source ")
        preamble_end = declarations.index("\n# Configures Holoscan", preamble_start)
        preamble = declarations[preamble_start:preamble_end] + "\n"
        start = declarations.index(f"add_test(NAME {test_name}\n")
        registration = declarations[start : declarations.index("\n)\n", start) + 3]

        for use_source, use_prefix, use_git in (
            (True, False, False),
            (False, True, False),
            (True, True, False),
            (False, False, False),
            (False, False, True),
            (False, "environment", False),
        ):
            with self.subTest(source=use_source, prefix=use_prefix, git=use_git):
                project = self.root / f"nested-{use_source}-{use_prefix}-{use_git}"
                sdk = project / "sdk"
                sdk.mkdir(parents=True)
                validation = (
                    "cmake_minimum_required(VERSION 4.0)\nproject(fixture LANGUAGES NONE)\n"
                )
                options = ""
                if use_git:
                    options = (
                        f'set(HOLOMQ_ICEORYX2_REPOSITORY "{self.source.as_posix()}")\n'
                        f'set(HOLOMQ_ICEORYX2_GIT_TAG "{self.commit}")\n'
                        "FetchContent_Declare(iceoryx2-cxx\n"
                        ' GIT_REPOSITORY "${HOLOMQ_ICEORYX2_REPOSITORY}"\n'
                        ' GIT_TAG "${HOLOMQ_ICEORYX2_GIT_TAG}"\n'
                        f' SOURCE_DIR "{(project / "populated-source").as_posix()}")\n'
                        "FetchContent_MakeAvailable(iceoryx2-cxx)\n"
                    )
                expected_source = (
                    source.as_posix()
                    if use_source
                    else ((project / "populated-source").as_posix() if use_git else "")
                )
                for name, value in (
                    ("CPM_iceoryx2-cxx_SOURCE", expected_source),
                    ("HOLOMQ_ICEORYX2_CXX_VERSION", "0.10.0"),
                    ("HOLOMQ_ICEORYX2_PREFIX", prefix.as_posix() if use_prefix else ""),
                ):
                    if value:
                        if not (use_git and name == "CPM_iceoryx2-cxx_SOURCE"):
                            options += f'set({name} "{value}" CACHE PATH "")\n'
                        validation += (
                            f'if(NOT "${{{name}}}" STREQUAL "{value}")\n'
                            f'  message(FATAL_ERROR "Lost {name} in nested configure")\nendif()\n'
                        )
                    else:
                        validation += (
                            f"if(DEFINED {name})\n"
                            f'  message(FATAL_ERROR "Unexpected empty {name}")\nendif()\n'
                        )
                (sdk / "CMakeLists.txt").write_text(
                    validation
                    + 'file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/generated/holoscan/schemas")\n'
                    + 'file(WRITE "${CMAKE_BINARY_DIR}/generated/holoscan/schemas/'
                    'tensor_generated.h" "fixture")\n'
                    + "add_custom_target(holoscan_flatbuffer_schemas_generated)\n"
                    + "add_custom_target(flatbuffers_provider_header_consumer)\n"
                )
                subproject = project / "subproject"
                subproject.mkdir()
                (subproject / "CMakeLists.txt").write_text(
                    validation
                    + 'file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/holoscan-sdk")\n'
                    + 'file(WRITE "${CMAKE_BINARY_DIR}/holoscan-sdk/cmake_install.cmake" "")\n'
                )
                (project / "verify_subproject_install_sources.cmake").write_text(
                    'if(NOT EXISTS "${HOLOSCAN_INSTALL_SCRIPT}")\n'
                    '  message(FATAL_ERROR "Missing fixture install script")\nendif()\n'
                )
                provider = project / "flatbuffers_predeclared_provider"
                provider.mkdir()
                flatc = provider / "flatc"
                flatc.write_text('#!/bin/sh\necho "flatc version 25.12.19"\n')
                flatc.chmod(0o755)
                (provider / "flatbuffers.h").write_text("// fixture\n")
                (provider / "predeclare_flatbuffers_provider.cmake").write_text("# fixture\n")
                (provider / "CMakeLists.txt").write_text(
                    "cmake_minimum_required(VERSION 4.0)\nproject(provider LANGUAGES NONE)\n"
                    'install(PROGRAMS "${CMAKE_CURRENT_SOURCE_DIR}/flatc" '
                    "DESTINATION bin/holoscan)\n"
                    'install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/flatbuffers.h" '
                    "DESTINATION include/holoscan/third_party/flatbuffers)\n"
                )
                for name in ("run_subproject_configure", "run_flatbuffers_predeclared_provider"):
                    shutil.copy(system / f"{name}.cmake", project)
                if use_prefix == "environment":
                    options = options.replace(
                        f'set(HOLOMQ_ICEORYX2_PREFIX "{prefix.as_posix()}" CACHE PATH "")\n', ""
                    )
                (project / "CMakeLists.txt").write_text(
                    "cmake_minimum_required(VERSION 4.0)\nproject(parent LANGUAGES NONE)\n"
                    "enable_testing()\ninclude(FetchContent)\n"
                    f'set(holoscan_SOURCE_DIR "{sdk.as_posix()}")\n'
                    f'set(Flatbuffers_SOURCE_DIR "{provider.as_posix()}")\n'
                    'set(CMAKE_C_COMPILER "unused-cc")\nset(CMAKE_CXX_COMPILER "unused-cxx")\n'
                    "add_executable(flatbuffers::flatc IMPORTED GLOBAL)\n"
                    "set_property(TARGET flatbuffers::flatc PROPERTY IMPORTED_LOCATION "
                    f'"{flatc.as_posix()}")\n' + options + preamble + registration
                )
                build = project / "build"
                parent_environment = dict(self.environment)
                if use_prefix == "environment":
                    parent_environment["HOLOMQ_ICEORYX2_PREFIX"] = str(prefix)
                self.run_command(
                    ["cmake", "-S", str(project), "-B", str(build)], env=parent_environment
                )
                self.run_command(["ctest", "--test-dir", str(build), "--output-on-failure"])


if __name__ == "__main__":
    unittest.main()
