#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise actual CMake launcher commands with inert native passthrough executables."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1]


class SccacheLauncherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cmake = shutil.which("cmake")
        if not cls.cmake:
            raise unittest.SkipTest("Existing CMake required for compiler-launcher controls")
        ninja = shutil.which("ninja")
        if os.name == "nt" and not ninja:
            raise unittest.SkipTest("Ninja required for native Windows compiler-launcher controls")
        cls.generator = "Ninja" if ninja else "Unix Makefiles"
        cls.temporary = tempfile.TemporaryDirectory(prefix="hsdk-sccache-control-")
        cls.root = Path(cls.temporary.name).resolve()
        cls.environment = {k: v for k, v in os.environ.items() if not k.startswith("SCCACHE_")}
        bootstrap = cls.root / "bootstrap"
        bootstrap.mkdir()
        (bootstrap / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 4.0)\nproject(cache_control LANGUAGES C)\n"
            "add_executable(cache_control cache_control.c)\n"
            'set_target_properties(cache_control PROPERTIES SUFFIX ".exe")\n'
        )
        (bootstrap / "cache_control.c").write_text(r"""
#include <stdio.h>
#include <stdlib.h>
#if defined(_WIN32)
#include <wchar.h>
#include <windows.h>
#else
#include <unistd.h>
#endif
int main(int argc, char **argv) {
    if (argc < 2) return 80;
    FILE *log = fopen(getenv("HSDK_CACHE_CONTROL_LOG"), "a");
    if (!log) return 81;
    const char *names[] = {"SCCACHE_DIR", "SCCACHE_CACHE_SIZE", "SCCACHE_SERVER_UDS"};
    for (int i = 0; i < 3; ++i) {
        const char *value = getenv(names[i]);
        fprintf(log, "%s=%s\n", names[i], value ? value : "<unset>");
    }
    for (int i = 1; i < argc; ++i) fprintf(log, "ARG=%s\n", argv[i]);
    fclose(log);
#if defined(_WIN32)
    // Strip only this executable; preserve CMake's original quoting of compiler arguments.
    const wchar_t *tail = GetCommandLineW();
    if (*tail == L'"') { ++tail; while (*tail && *tail != L'"') ++tail; if (*tail) ++tail; }
    else { while (*tail && *tail != L' ' && *tail != L'\t') ++tail; }
    while (*tail == L' ' || *tail == L'\t') ++tail;
    wchar_t *command = _wcsdup(tail);
    STARTUPINFOW start = {0}; start.cb = sizeof(start);
    PROCESS_INFORMATION child = {0};
    if (!CreateProcessW(NULL, command, NULL, NULL, TRUE, 0, NULL, NULL, &start, &child)) return 83;
    free(command);
    WaitForSingleObject(child.hProcess, INFINITE);
    DWORD exit_code = 84;
    GetExitCodeProcess(child.hProcess, &exit_code);
    CloseHandle(child.hThread); CloseHandle(child.hProcess);
    return (int)exit_code;
#else
    execv(argv[1], argv + 1);
    return 82;
#endif
}
""")
        cls.run_cmake("-S", bootstrap, "-B", bootstrap / "build", "-G", cls.generator)
        cls.run_cmake("--build", bootstrap / "build", "--config", "Release")
        cls.control = next((bootstrap / "build").rglob("cache_control.exe"))

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    @classmethod
    def run_cmake(cls, *args, env=None, expected=0):
        result = subprocess.run(
            [cls.cmake, *map(str, args)],
            env=env or cls.environment,
            capture_output=True,
            text=True,
            timeout=90,
        )
        if result.returncode != expected:
            raise AssertionError(result.stdout + result.stderr)
        return result

    def configure(
        self, name, *, windows=True, enabled=True, msvc=True, extra="", env=None, expected=0
    ):
        source = self.root / name
        source.mkdir()
        binary = source / "build"
        tool = source / "cache tool [1]+=control.exe" if windows else self.root / "unix-cache.exe"
        shutil.copy2(self.control, tool)
        cache = source / "owned cache [1]+"
        (source / "main.c").write_text("int value(void); int main(void) { return value() - 7; }\n")
        (source / "value.cpp").write_text('extern "C" int value() { return 7; }\n')
        (source / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 4.0)\nproject(consumer LANGUAGES C CXX)\n"
            f"set(WIN32 {'TRUE' if windows else 'FALSE'})\n"
            f"set(MSVC {'TRUE' if msvc else 'FALSE'})\n"
            "set(HOLOSCAN_USE_CACHE_DIR ON)\n"
            f"set(HOLOSCAN_USE_SCCACHE {'ON' if enabled else 'OFF'})\n"
            f'set(HOLOSCAN_CACHE_DIR "{cache.as_posix()}")\n'
            f'set(SCCACHE_BIN_PATH "{tool.as_posix()}")\n'
            + extra
            + f'include("{(SOURCE / "cmake/modules/SetupCache.cmake").as_posix()}")\n'
            + 'file(WRITE "${CMAKE_BINARY_DIR}/launchers.txt" '
            '"C=${CMAKE_C_COMPILER_LAUNCHER}\nCXX=${CMAKE_CXX_COMPILER_LAUNCHER}\n'
            'CUDA=${CMAKE_CUDA_COMPILER_LAUNCHER}\nDEBUG=${CMAKE_MSVC_DEBUG_INFORMATION_FORMAT}\n")\n'
            + "add_executable(consumer main.c value.cpp)\n"
        )
        result = self.run_cmake(
            "-S", source, "-B", binary, "-G", self.generator, env=env, expected=expected
        )
        (source / "configure.log").write_text(result.stdout + result.stderr)
        return source, binary, cache

    def test_native_windows_branch_runs_real_c_and_cxx_without_bash(self):
        # On non-Windows hosts only the platform branch is simulated; the generated launcher
        # still builds and runs real host C/C++ code. This is not MSVC/cache-hit qualification.
        log = self.root / "native-log.txt"
        env = dict(self.environment, HSDK_CACHE_CONTROL_LOG=str(log))
        source, binary, cache = self.configure(
            "native path with spaces",
            extra='set(CMAKE_CUDA_COMPILER_LAUNCHER "caller-cuda")\n',
            env=env,
        )
        self.run_cmake("--build", binary, "--config", "Release", env=env)
        data = log.read_text()
        assert "main.c" in data
        assert "value.cpp" in data
        assert data.count("SCCACHE_DIR=" + (cache / "sccache").as_posix()) == 2
        assert data.count("SCCACHE_CACHE_SIZE=20G") == 2
        assert data.count("SCCACHE_SERVER_UDS=<unset>") == 2
        launchers = (binary / "launchers.txt").read_text()
        assert ";-E;env;" in launchers
        assert "CUDA=caller-cuda" in launchers
        assert "DEBUG=$<$<CONFIG:Debug,RelWithDebInfo>:Embedded>" in launchers
        assert not list(binary.glob("launch_sccache_*"))
        exe = binary / ("consumer.exe" if os.name == "nt" else "consumer")
        if not exe.exists():
            exe = binary / "Release/consumer.exe"
        subprocess.run([exe], check=True, capture_output=True, timeout=15)
        assert source.is_dir()

    def test_native_branch_preserves_explicit_cache_and_debug_settings(self):
        log = self.root / "explicit-log.txt"
        configured = self.root / "chosen cache"
        env = dict(
            self.environment,
            HSDK_CACHE_CONTROL_LOG=str(log),
            SCCACHE_DIR=str(configured),
            SCCACHE_CACHE_SIZE="2G",
        )
        _, binary, _ = self.configure(
            "explicit native settings",
            env=env,
            extra='set(CMAKE_MSVC_DEBUG_INFORMATION_FORMAT "ProgramDatabase")\n',
        )
        self.run_cmake("--build", binary, "--config", "Release", env=env)
        assert log.read_text().count("SCCACHE_DIR=" + str(configured)) == 2
        assert log.read_text().count("SCCACHE_CACHE_SIZE=2G") == 2
        assert "DEBUG=ProgramDatabase" in (binary / "launchers.txt").read_text()

    def test_native_branch_rejects_wrong_toolchain_and_missing_executable(self):
        source, _, _ = self.configure("wrong compiler", msvc=False, expected=1)
        assert "MSVC-compatible toolchain" in (source / "configure.log").read_text()
        source, _, _ = self.configure(
            "missing executable",
            expected=1,
            extra='set(SCCACHE_BIN_PATH "${CMAKE_BINARY_DIR}/absent.exe")\n',
        )
        assert "executable does not exist" in (source / "configure.log").read_text()

    def test_disabled_cache_has_no_launcher_and_linux_retains_all_three(self):
        _, disabled, _ = self.configure("disabled", enabled=False)
        assert (disabled / "launchers.txt").read_text() == "C=\nCXX=\nCUDA=\nDEBUG=\n"
        log = self.root / "linux-log.txt"
        env = dict(self.environment, HSDK_CACHE_CONTROL_LOG=str(log))
        _, binary, _ = self.configure("linux", windows=False, msvc=False, env=env)
        for language in ["c", "cxx", "cuda"]:
            assert (binary / ("launch_sccache_" + language)).is_file()
        if os.name != "nt":
            self.run_cmake("--build", binary, "--config", "Release", env=env)
            assert "main.c" in log.read_text()
            assert "value.cpp" in log.read_text()


if __name__ == "__main__":
    unittest.main()
