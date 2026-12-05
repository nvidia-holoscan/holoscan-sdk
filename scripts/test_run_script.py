#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Integration tests for the run script."""

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from _git_environment import git_environment

PUBLIC_ROOT = Path(__file__).resolve().parents[1]
RUN_SCRIPT = PUBLIC_ROOT / "run"
VERSION_FILE = PUBLIC_ROOT / "VERSION"
DEV_DOCKERFILE = PUBLIC_ROOT / "Dockerfile.dev"


def source_run_script(run_script: Path, command: str) -> subprocess.CompletedProcess[str]:
    """Source run_script and execute one of its functions."""
    return subprocess.run(
        ["bash", "-c", f'source "$1"\n{command}', str(run_script), str(run_script)],
        env=git_environment(),
        check=False,
        capture_output=True,
        text=True,
    )


def copy_source_archive(destination: Path) -> Path:
    """Create the minimal source-archive layout needed to exercise run."""
    destination.mkdir()
    shutil.copy2(RUN_SCRIPT, destination / "run")
    shutil.copy2(VERSION_FILE, destination / "VERSION")
    return destination / "run"


def run_dryrun_command(
    command: str,
    *extra_arguments: str,
    environment_overrides: dict[str, str | None] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a CLI command without Docker or host-device dependencies."""
    with tempfile.TemporaryDirectory() as temporary_directory:
        fake_bin = Path(temporary_directory)
        fake_commands = {
            "cat": """#!/bin/sh
if [ "${1-}" = "/etc/group" ]; then
    printf '%s' "${FAKE_ETC_GROUP-}"
    exit 0
fi
exec /bin/cat "$@"
""",
            "docker": """#!/bin/sh
if [ "${1-}" = "inspect" ]; then
    exit 0
fi
exit 99
""",
            "custom-docker": """#!/bin/sh
if [ "${1-}" = "inspect" ]; then
    printf '%s\n' custom-docker-inspect >&2
    exit 0
fi
exit 99
""",
            "find": "#!/bin/sh\nexit 0\n",
            "realpath": "#!/bin/sh\nprintf .\n",
        }
        for name, contents in fake_commands.items():
            executable = fake_bin / name
            executable.write_text(contents)
            executable.chmod(0o755)

        environment = git_environment()
        environment.update(
            {
                "CMAKE_BUILD_PARALLEL_LEVEL": "2",
                "HOLOSCAN_BUILD_ARCH": "x86_64",
                "HOLOSCAN_USE_SCCACHE": "OFF",
                "PATH": f"{fake_bin}{os.pathsep}{environment['PATH']}",
            }
        )
        environment.pop("SCCACHE_MEMCACHED_ENDPOINT", None)
        environment.pop("SCCACHE_RECACHE", None)
        for name, value in (environment_overrides or {}).items():
            if value is None:
                environment.pop(name, None)
            else:
                environment[name] = value
        environment.pop("DISPLAY", None)
        environment.pop("WAYLAND_DISPLAY", None)

        return subprocess.run(
            [
                shutil.which("bash") or "bash",
                str(RUN_SCRIPT),
                command,
                "--dryrun",
                "--standalone",
                *extra_arguments,
            ],
            cwd=PUBLIC_ROOT,
            env=environment,
            check=False,
            capture_output=True,
            text=True,
        )


def run_build_install_selection(
    components: set[str], *, python_enabled: bool
) -> tuple[list[str], str]:
    """Execute the CLI's generated build script with recorded CMake operations."""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        build = root / "build"
        build.mkdir()
        (build / "build.ninja").touch()
        (build / "cmake_install.cmake").write_text(
            "".join(
                f'if(CMAKE_INSTALL_COMPONENT STREQUAL "{component}")\nendif()\n'
                for component in sorted(components)
            )
        )
        prefix = root / "fresh-install"
        docker_arguments = root / "docker.json"
        cmake_arguments = root / "cmake.jsonl"
        docker = root / "docker"
        docker.write_text(
            """#!/usr/bin/env python3
import json
import os
import sys
from pathlib import Path

args = sys.argv[1:]
expected = [
    "run", "--rm", "--net=host", "--ulimit", "memlock=-1",
    "--ulimit", "stack=67108864", "--interactive", "--entrypoint=bash",
    "--runtime=runc", "--platform", "linux/amd64", "-u", f"{os.getuid()}:{os.getgid()}",
    "-v", os.environ["BUILD_TEST_SOURCE"] + ":/workspace/holoscan-sdk",
    "-w", "/workspace/holoscan-sdk",
    "-e", "CARGO_HOME=/workspace/holoscan-sdk/.cache/cargo",
]
if (len(args) != len(expected) + 3 or args[:-3] != expected or args[-2] != "-c"
        or not args[-3].startswith("holoscan-sdk-build-x86_64:")
        or not args[-1].startswith("set -e\\n")):
    raise SystemExit("Unexpected Docker invocation: " + repr(args))
with Path(os.environ["BUILD_TEST_DOCKER_ARGS"]).open("x") as stream:
    json.dump(args, stream)
"""
        )
        docker.chmod(0o755)
        cmake = root / "cmake"
        cmake.write_text(
            """#!/usr/bin/env python3
import json
import os
import sys

args = sys.argv[1:]
build = os.environ["BUILD_TEST_BUILD"]
prefix = os.environ["BUILD_TEST_PREFIX"]
allowed = json.loads(os.environ["BUILD_TEST_COMPONENTS"])
is_build = args == ["--build", build, "-j", "2"]
is_install = (len(args) == 6 and args[:2] == ["--install", build]
              and args[2:5] == ["--prefix", prefix, "--component"]
              and args[5] in allowed)
if not (is_build or is_install):
    raise SystemExit("Unexpected CMake invocation: " + repr(args))
with open(os.environ["BUILD_TEST_CMAKE_ARGS"], "a") as stream:
    stream.write(json.dumps(args) + "\\n")
"""
        )
        cmake.chmod(0o755)
        environment = git_environment()
        environment.update(
            {
                "HOLOSCAN_BUILD_ARCH": "x86_64",
                "HOLOSCAN_BUILD_PYTHON": "ON" if python_enabled else "OFF",
                "HOLOSCAN_DOCKER_EXE": str(docker),
                "HOLOSCAN_USE_SCCACHE": "OFF",
                "CMAKE_CUDA_ARCHITECTURES": "86",
                "BUILD_TEST_DOCKER_ARGS": str(docker_arguments),
                "BUILD_TEST_CMAKE_ARGS": str(cmake_arguments),
                "BUILD_TEST_BUILD": str(build),
                "BUILD_TEST_SOURCE": str(PUBLIC_ROOT),
                "BUILD_TEST_PREFIX": str(prefix),
                "BUILD_TEST_COMPONENTS": json.dumps(
                    sorted(
                        components
                        | {"holoscan", "holoscan-core", "holoscan-holomq", "holoscan-sensor-io"}
                    )
                ),
                "PATH": f"{root}{os.pathsep}{environment['PATH']}",
            }
        )
        result = subprocess.run(
            [
                "bash",
                str(RUN_SCRIPT),
                "build",
                "--standalone",
                "--buildpath",
                str(build),
                "--installprefix",
                str(prefix),
                "--parallel",
                "2",
            ],
            cwd=PUBLIC_ROOT,
            env=environment,
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        arguments = json.loads(docker_arguments.read_text())
        executed = subprocess.run(
            ["bash", "-c", arguments[-1]],
            cwd=root,
            env=environment,
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert executed.returncode == 0, executed.stdout + executed.stderr
        commands = [json.loads(line) for line in cmake_arguments.read_text().splitlines()]
        assert commands[0] == ["--build", str(build), "-j", "2"]
        assert all(command[0] == "--install" for command in commands[1:])
        return [command[-1] for command in commands[1:]], executed.stdout


class RunScriptIntegrationTestCase(unittest.TestCase):
    def dryrun_output(self, command: str, *extra_arguments: str) -> str:
        result = run_dryrun_command(command, *extra_arguments)
        output = result.stdout + result.stderr

        assert result.returncode == 0, output
        assert "[dryrun]" in output
        return output

    def assert_dryrun_command(self, command: str, *expected_fragments: str) -> None:
        output = self.dryrun_output(command)

        for fragment in expected_fragments:
            assert fragment in output

    def assert_archive_fallback(self, run_script: Path) -> None:
        version = VERSION_FILE.read_text().strip()

        result = source_run_script(
            run_script,
            "if is_git_repo; then printf true; else printf false; fi",
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout == "false"

        result = source_run_script(run_script, "get_git_sha")
        assert result.returncode != 0

        result = source_run_script(run_script, "get_build_img_tag")
        assert result.returncode == 0, result.stderr
        assert result.stdout == version

        result = source_run_script(run_script, "get_image_tag_flags holoscan-test")
        assert result.returncode == 0, result.stderr
        assert result.stdout == f"-t holoscan-test:latest -t holoscan-test:{version} "

    def test_git_checkout_uses_commit_sha(self) -> None:
        expected_sha = subprocess.run(
            ["git", "-C", str(PUBLIC_ROOT), "rev-parse", "--short=9", "HEAD"],
            env=git_environment(),
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

        result = source_run_script(RUN_SCRIPT, "get_build_img_tag")

        assert result.returncode == 0, result.stderr
        assert result.stdout == expected_sha

    def test_image_tag_flags_deduplicate_repeated_values(self) -> None:
        result = source_run_script(
            RUN_SCRIPT,
            """
is_git_repo() { return 0; }
get_version() { printf duplicate; }
get_git_branch() { printf duplicate; }
get_git_tag() { printf duplicate; }
get_git_sha() { printf duplicate; }
get_image_tag_flags holoscan-test
""",
        )

        assert result.returncode == 0, result.stderr
        assert result.stdout == "-t holoscan-test:latest -t holoscan-test:duplicate "

    def test_build_image_dryrun(self) -> None:
        self.assert_dryrun_command(
            "build_image",
            "docker build",
            "--platform linux/amd64",
            "holoscan-sdk-build-x86_64:latest",
        )

    def test_build_dev_image_dryrun(self) -> None:
        output = self.dryrun_output("build_dev_image")

        assert "--target pytorch-downloader" not in output
        assert "-f " + str(DEV_DOCKERFILE) in output
        assert "holoscan-sdk-dev-x86_64:latest" in output
        assert "HOLOSCAN_RELEASE_STAGE" not in output

    def test_build_dev_image_builds_sdk_prerequisite_by_default(self) -> None:
        result = source_run_script(
            RUN_SCRIPT,
            """
ARCH=x86_64
DO_DRY_RUN=true
build() { printf 'sdk-prerequisite args=%s\\n' "$#"; }
build_dev_image --label=development-image
""",
        )
        output = result.stdout + result.stderr

        assert result.returncode == 0, output
        assert "sdk-prerequisite args=0" in output
        assert output.index("sdk-prerequisite") < output.index("-f " + str(DEV_DOCKERFILE))
        assert output.count("--label=development-image") == 1

    def test_build_dev_image_standalone_skips_sdk_prerequisite(self) -> None:
        result = source_run_script(
            RUN_SCRIPT,
            """
ARCH=x86_64
DO_DRY_RUN=true
DO_STANDALONE=true
build() { printf 'unexpected-sdk-prerequisite\\n'; return 1; }
build_dev_image
""",
        )
        output = result.stdout + result.stderr

        assert result.returncode == 0, output
        assert "unexpected-sdk-prerequisite" not in output
        assert "--target pytorch-downloader" not in output

    def test_build_dev_image_standalone_requires_install_tree(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            run_script = copy_source_archive(Path(temporary_directory) / "archive")
            result = source_run_script(
                run_script,
                "ARCH=x86_64; DO_STANDALONE=true; build_dev_image",
            )
        output = result.stdout + result.stderr

        assert result.returncode != 0
        assert "SDK installation" in output
        assert "Run './public/run build' first" in output

    def test_source_archive_builds_development_image_without_torch_wheel_stage(self) -> None:
        version = VERSION_FILE.read_text().strip()
        with tempfile.TemporaryDirectory() as temporary_directory:
            run_script = copy_source_archive(Path(temporary_directory) / "archive")
            result = source_run_script(
                run_script,
                "ARCH=x86_64; DO_DRY_RUN=true; DO_STANDALONE=true; build_dev_image",
            )

        output = result.stdout + result.stderr
        assert result.returncode == 0, output
        assert f"holoscan-sdk-dev-x86_64:{version}" in output
        assert "--target pytorch-downloader" not in output

    def test_source_archive_launches_the_matching_development_image_tag(self) -> None:
        version = VERSION_FILE.read_text().strip()
        with tempfile.TemporaryDirectory() as temporary_directory:
            run_script = copy_source_archive(Path(temporary_directory) / "archive")
            result = source_run_script(
                run_script,
                "ARCH=x86_64; DO_DRY_RUN=true; DO_STANDALONE=true; launch_dev --run-cmd true",
            )

        output = result.stdout + result.stderr
        assert result.returncode == 0, output
        assert f"holoscan-sdk-dev-x86_64:{version}" in output

    def test_launch_dev_builds_artifact_by_default(self) -> None:
        result = source_run_script(
            RUN_SCRIPT,
            """
ARCH=x86_64
DO_DRY_RUN=true
build_dev_image() { printf 'development-image-prerequisite\\n'; }
launch_dev --run-cmd true
""",
        )
        output = result.stdout + result.stderr

        assert result.returncode == 0, output
        assert output.count("development-image-prerequisite") == 1
        assert output.index("development-image-prerequisite") < output.index("docker run")

    def test_dev_dockerfile_uses_usr_contract_with_optional_sensor_bridge(self) -> None:
        dockerfile = DEV_DOCKERFILE.read_text()

        assert "ARG INSTALL_PATH=/usr\n" in dockerfile
        assert "ARG SAMPLE_DATA_PATH=/usr/share/holoscan/data\n" in dockerfile
        assert "WORKDIR ${WORKSPACE_PATH}" in dockerfile
        assert "ARG DEV_CONTAINER_SENSOR_BRIDGE=off\n" in dockerfile
        assert "ARG HOLOLINK_INSTALL_PATH=/opt/nvidia/hololink\n" in dockerfile
        assert "FROM deps-common AS deps-sensor-bridge-off\n" in dockerfile
        assert "FROM release-with-holoscan-sdk AS sdk-sensor-bridge-off\n" in dockerfile
        assert "FROM sdk-feature AS release\n" in dockerfile
        assert "release-with-hololink" not in dockerfile

    def test_build_dev_image_selects_sensor_bridge_feature(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            top = Path(temporary_directory)
            result = source_run_script(
                RUN_SCRIPT,
                f"""
ARCH=x86_64
DO_DRY_RUN=true
TOP={top}
build() {{ printf 'sdk-build %s\\n' "$*"; }}
build_dev_image --feature sensor-bridge
""",
            )
        output = result.stdout + result.stderr

        assert result.returncode == 0, output
        assert "sdk-build --config -DHOLOSCAN_BUILD_SENSOR_BRIDGE:BOOL=ON" in output
        assert "--build-arg DEV_CONTAINER_SENSOR_BRIDGE=on" in output
        assert "--build-arg HOST_HOLOLINK_INSTALL_DIR=install-hololink-x86_64" in output

    def test_build_dev_image_selects_camera_feature(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            top = Path(temporary_directory)
            result = source_run_script(
                RUN_SCRIPT,
                f"""
ARCH=x86_64
DO_DRY_RUN=true
TOP={top}
build() {{ printf 'sdk-build %s\\n' "$*"; }}
build_dev_image --feature sensor-bridge --feature camera
""",
            )
        output = result.stdout + result.stderr

        assert result.returncode == 0, output
        assert (
            "sdk-build --config -DHOLOSCAN_BUILD_SENSOR_BRIDGE:BOOL=ON "
            "--config -DHOLOSCAN_BUILD_CAMERA:BOOL=ON"
        ) in output
        assert "--build-arg DEV_CONTAINER_SENSOR_BRIDGE=on" in output
        assert "--build-arg DEV_CONTAINER_CAMERA=on" in output

    def test_build_dev_image_defaults_to_no_feature(self) -> None:
        result = run_dryrun_command("build_dev_image", "--standalone")
        output = result.stdout + result.stderr

        assert result.returncode == 0, output
        assert "DEV_CONTAINER_SENSOR_BRIDGE" not in output
        assert "DEV_CONTAINER_CAMERA" not in output
        assert "HOST_HOLOLINK_INSTALL_DIR" not in output

    def test_build_dev_image_rejects_unknown_features(self) -> None:
        result = run_dryrun_command("build_dev_image", "--feature", "hololink")
        output = result.stdout + result.stderr

        assert result.returncode != 0
        assert "Unsupported development-container feature 'hololink'" in output

    def test_launch_dev_rejects_unknown_features(self) -> None:
        result = run_dryrun_command("launch_dev", "--feature", "hololink")
        output = result.stdout + result.stderr

        assert result.returncode != 0
        assert "Unsupported development-container feature 'hololink'" in output

    def test_build_dryrun(self) -> None:
        self.assert_dryrun_command(
            "build",
            "docker run",
            "cmake --build build-x86_64 -j 2",
            "holoscan-sdk-build-x86_64:",
        )

    def test_build_initializes_cache_before_parallel_compilation(self) -> None:
        for mode, has_launcher, startup_status, expected in (
            ("ON", True, 0, ["--zero-stats", "build", "--show-stats"]),
            ("ON", True, 1, ["--zero-stats"]),
            ("OFF", True, 0, ["build"]),
            ("ON", False, 0, ["build"]),
        ):
            with self.subTest(mode=mode, launcher=has_launcher, startup=startup_status):
                result = run_dryrun_command(
                    "build", environment_overrides={"HOLOSCAN_USE_SCCACHE": mode}
                )
                assert result.returncode == 0, result.stderr
                # Execute the emitted build phase without Docker, CMake configuration, or install.
                output = result.stdout + result.stderr
                start = output.index(f"            if [ '{mode}' = 'ON' ] &&")
                end = output.index("            # Install Holoscan SDK", start)
                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    build = root / "build-x86_64"
                    build.mkdir()
                    log = root / "commands.log"
                    cmake = root / "cmake"
                    cmake.write_text('#!/bin/sh\nprintf "build\\n" >> "$BUILD_TEST_LOG"\n')
                    cmake.chmod(0o755)
                    if has_launcher:
                        launcher = build / "launch_sccache_c"
                        launcher.write_text(
                            '#!/bin/sh\nprintf "%s\\n" "$1" >> "$BUILD_TEST_LOG"\n'
                            f'if [ "$1" = --zero-stats ]; then exit {startup_status}; fi\n'
                        )
                        launcher.chmod(0o755)
                    environment = git_environment()
                    environment.update(
                        PATH=f"{root}{os.pathsep}{environment['PATH']}",
                        BUILD_TEST_LOG=str(log),
                    )
                    executed = subprocess.run(
                        ["bash", "-ec", output[start:end]],
                        cwd=root,
                        env=environment,
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    assert executed.returncode == startup_status, executed.stderr
                    assert log.read_text().splitlines() == expected

    def test_build_test_and_launch_share_compiler_cache_storage(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cache = str(Path(directory) / "cache with spaces")
            for command in ("build", "test", "launch"):
                with self.subTest(command=command):
                    result = run_dryrun_command(
                        command,
                        environment_overrides={
                            "HOLOSCAN_USE_SCCACHE": "ON",
                            "SCCACHE_DIR": cache,
                        },
                    )
                    output = result.stdout + result.stderr
                    assert result.returncode == 0, output
                    assert f"-v {cache}:/.cache/sccache -e SCCACHE_DIR=/.cache/sccache" in output
            assert not Path(cache).exists(), "Dry runs must not create cache directories"

    def test_default_compiler_cache_storage_matches_build(self) -> None:
        for command in ("build", "test", "launch"):
            with self.subTest(command=command):
                result = run_dryrun_command(
                    command,
                    environment_overrides={"HOLOSCAN_USE_SCCACHE": "ON", "SCCACHE_DIR": None},
                )
                output = result.stdout + result.stderr
                assert result.returncode == 0, output
                assert f"-v {Path.home()}/.cache/sccache:/.cache/sccache" in output

    def test_recache_is_forwarded_only_when_requested_and_cache_enabled(self) -> None:
        for command in ("build", "test", "launch"):
            for mode in ("ON", "OFF"):
                for recache in (None, "", "0", "1"):
                    with self.subTest(command=command, mode=mode, recache=recache):
                        result = run_dryrun_command(
                            command,
                            environment_overrides={
                                "HOLOSCAN_USE_SCCACHE": mode,
                                "SCCACHE_RECACHE": recache,
                            },
                        )
                        output = result.stdout + result.stderr
                        assert result.returncode == 0, output
                        assert ("-e SCCACHE_RECACHE" in output) == (mode == "ON" and bool(recache))

    def test_cache_mount_preserves_argument_boundaries(self) -> None:
        with mock.patch.dict(
            os.environ,
            {
                "SCCACHE_DIR": "/tmp/cache with spaces/$literal",
                "SCCACHE_MEMCACHED_ENDPOINT": "",
                "SCCACHE_RECACHE": "",
            },
        ):
            result = source_run_script(
                RUN_SCRIPT,
                """
DO_DRY_RUN=true
cache_options=()
configure_sccache_docker_args cache_options ON
printf '%s\\0' "${cache_options[@]}"
""",
            )
        assert result.returncode == 0, result.stderr
        assert result.stdout.split("\0")[:-1] == [
            "-v",
            "/tmp/cache with spaces/$literal:/.cache/sccache",
            "-e",
            "SCCACHE_DIR=/.cache/sccache",
        ]

    def test_cache_mount_disabled_does_not_touch_storage_or_endpoint(self) -> None:
        result = source_run_script(
            RUN_SCRIPT,
            """
DO_DRY_RUN=false
run_command() { printf 'unexpected-storage-access'; return 1; }
timeout() { printf 'unexpected-endpoint-probe'; return 1; }
cache_options=(old-value)
configure_sccache_docker_args cache_options OFF
printf '%s' "${#cache_options[@]}"
""",
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout == "0"

    def test_launch_cache_mode_respects_configuration_and_overrides(self) -> None:
        cases = (
            ("", None, "ON"),
            ("HOLOSCAN_USE_SCCACHE:BOOL=OFF\n", None, "OFF"),
            ("HOLOSCAN_USE_SCCACHE:BOOL=ON\nHOLOSCAN_USE_CACHE_DIR:BOOL=OFF\n", None, "OFF"),
            ("HOLOSCAN_USE_SCCACHE:BOOL=OFF\n", "ON", "ON"),
            ("HOLOSCAN_USE_SCCACHE:BOOL=ON\n", "OFF", "OFF"),
        )
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / "CMakeCache.txt"
            for content, override, expected in cases:
                with self.subTest(content=content, override=override):
                    cache.write_text(content)
                    with mock.patch.dict(os.environ, {"CACHE_MODE_TEST_FILE": str(cache)}):
                        command = "unset HOLOSCAN_USE_SCCACHE\n"
                        if override is not None:
                            command = f"HOLOSCAN_USE_SCCACHE={override}\n"
                        result = source_run_script(
                            RUN_SCRIPT,
                            command + 'get_launch_sccache_mode "$CACHE_MODE_TEST_FILE"',
                        )
                    assert result.returncode == 0, result.stderr
                    assert result.stdout == expected

    def test_distributed_cache_backend_is_shared_with_local_fallback(self) -> None:
        for reachable in (True, False):
            with (
                self.subTest(reachable=reachable),
                mock.patch.dict(
                    os.environ,
                    {"SCCACHE_MEMCACHED_ENDPOINT": "cache.example:11211"},
                ),
            ):
                result = source_run_script(
                    RUN_SCRIPT,
                    f"""
DO_DRY_RUN=false
run_command() {{ return 0; }}
timeout() {{ return {0 if reachable else 1}; }}
cache_options=()
configure_sccache_docker_args cache_options ON
printf '%s\\0' "${{cache_options[@]}}"
""",
                )
            assert result.returncode == 0, result.stderr
            arguments = result.stdout.split("\0")[:-1]
            assert "SCCACHE_DIR=/.cache/sccache" in arguments
            assert ("SCCACHE_MEMCACHED_ENDPOINT" in arguments) == reachable

    def test_build_selects_inference_python_install_component(self) -> None:
        enabled = self.dryrun_output("build")
        assert "if [ \"ON\" != 'OFF' ]; then" in enabled
        assert "install_component_if_present holoscan-inference-python_libs" in enabled

        disabled = self.dryrun_output("build", "--build-python", "false")
        assert "if [ \"OFF\" != 'OFF' ]; then" in disabled
        assert "install_component_if_present holoscan-inference-python_libs" in disabled

    def test_build_selects_optional_testing_python_install_component(self) -> None:
        for enabled in (True, False):
            output = self.dryrun_output("build", "--build-python", str(enabled).lower())
            guard = 'if [ "' + ("ON" if enabled else "OFF") + "\" != 'OFF' ]; then"
            assert guard in output
            _, _, after_guard = output.partition(guard)
            python_branch, terminator, _ = after_guard.partition("\n            fi")
            assert terminator
            component = "install_component_if_present holoscan-testing-python_libs"
            assert component in python_branch
            assert output.count(component) == 1

    def test_build_installs_generated_readiness_components(self) -> None:
        readiness = {
            "holoscan-essential",
            "holoscan-rdma-readiness",
            "holoscan-essential-examples",
            "holoscan-rdma-readiness-examples",
            "holoscan-essential-python_libs",
            "holoscan-rdma-readiness-python_libs",
        }
        selected, _ = run_build_install_selection(
            readiness | {"holoscan-visualization-python_libs", "holoscan-graph-artifacts"},
            python_enabled=True,
        )
        for component in sorted(readiness):
            assert selected.count(component) == 1, component
        assert selected.count("holoscan-visualization-python_libs") == 1
        assert "holoscan-graph-artifacts" not in selected

    def test_build_skips_absent_readiness_components(self) -> None:
        present = {
            "holoscan-essential",
            "holoscan-rdma-readiness",
            "holoscan-essential-python_libs",
        }
        selected, output = run_build_install_selection(present, python_enabled=True)
        for component in sorted(present):
            assert selected.count(component) == 1, component
        for component in (
            "holoscan-essential-examples",
            "holoscan-rdma-readiness-examples",
            "holoscan-rdma-readiness-python_libs",
            "holoscan-vision",
        ):
            assert component not in selected
            assert f"Skipping install component {component};" in output

    def test_build_python_off_skips_generated_python_components(self) -> None:
        native = {
            "holoscan-essential",
            "holoscan-rdma-readiness",
            "holoscan-essential-examples",
            "holoscan-rdma-readiness-examples",
        }
        python_components = {
            "holoscan-python_libs",
            "holoscan-testing-python_libs",
            "holoscan-visualization-python_libs",
            "holoscan-inference-python_libs",
            "holoscan-vision-python_libs",
            "holoscan-sensor-io-python_libs",
            "holoscan-essential-python_libs",
            "holoscan-rdma-readiness-python_libs",
        }
        selected, _ = run_build_install_selection(native | python_components, python_enabled=False)
        for component in sorted(native):
            assert selected.count(component) == 1, component
        assert not any(component.endswith("-python_libs") for component in selected)

    def test_test_dryrun(self) -> None:
        self.assert_dryrun_command(
            "test",
            "docker run",
            "ctest .",
            "--timeout 480",
        )

    def test_test_uses_private_ipc_unless_overridden(self) -> None:
        default = self.dryrun_output("test")
        assert default.index("--ipc=host") < default.index("--ipc=private")
        assert "--shm-size=1g" in default

        host_ipc = self.dryrun_output("test", "--ipc=host")
        assert host_ipc.index("--ipc=private") < host_ipc.rindex("--ipc=host")

    def test_launch_dryrun(self) -> None:
        self.assert_dryrun_command(
            "launch",
            "docker run",
            "-w /workspace/holoscan-sdk/./build-x86_64",
            "--runtime=nvidia",
            "            bash",
        )

    def test_launch_selects_runc_without_a_gpu_runtime_flag(self) -> None:
        for runtime_args in (("--runtime=runc",), ("--runtime", "runc")):
            with self.subTest(runtime_args=runtime_args):
                output = self.dryrun_output("launch", "..", *runtime_args)
                docker_command = next(
                    line for line in output.splitlines() if "[dryrun] $ docker run" in line
                )

                assert docker_command.count("--runtime=") == 1
                assert "--runtime=runc" in docker_command
                assert "--runtime=nvidia" not in docker_command
                assert "--gpus" not in docker_command

    def test_launch_rejects_an_empty_runtime(self) -> None:
        for runtime_args in (("--runtime=",), ("--runtime",)):
            with self.subTest(runtime_args=runtime_args):
                result = run_dryrun_command("launch", "..", *runtime_args)

                assert result.returncode != 0
                assert "--runtime requires a value" in result.stdout + result.stderr

    def test_launch_keeps_a_leading_flag_out_of_the_working_directory(self) -> None:
        output = self.dryrun_output("launch", "--cpus=8")

        assert "-w /workspace/holoscan-sdk/./build-x86_64" in output
        assert "--cpus=8" in output, "the flag must still reach docker run"
        assert "/./--cpus=8" not in output

    def test_launch_uses_a_leading_positional_working_directory(self) -> None:
        output = self.dryrun_output("launch", "install-x86_64")

        assert "-w /workspace/holoscan-sdk/./install-x86_64" in output

    def test_launch_preserves_whitespace_in_path_arguments(self) -> None:
        output = self.dryrun_output(
            "launch", "build  directory", "--mount-point", "/tmp/source  directory"
        )

        assert "-v /tmp/source  directory:/workspace/holoscan-sdk" in output
        assert "-w /workspace/holoscan-sdk/./build  directory" in output
        assert "HOLOSCAN_LIB_PATH=/workspace/holoscan-sdk/./build  directory/lib" in output
        assert 'export PATH="$PATH:/workspace/holoscan-sdk/./build  directory/bin";' in output

    def test_launch_omits_missing_optional_groups(self) -> None:
        output = self.dryrun_output("launch")

        assert "--group-add" not in output

    def test_launch_uses_configured_docker_executable_for_inspection(self) -> None:
        with mock.patch.dict(os.environ, {"HOLOSCAN_DOCKER_EXE": "custom-docker"}):
            output = self.dryrun_output("launch")

        assert "custom-docker-inspect" in output
        assert "custom-docker run" in output

    def test_pass_through_arguments_keep_their_quoting(self) -> None:
        # run_command echoes "$*", so the doubled space is the signal here: it survives only when
        # the argument reaches docker as one element. If quoting is lost the argument is split and
        # rejoined, collapsing the two spaces into one.
        for command in ("build_image", "build", "test", "launch", "bench"):
            with self.subTest(command=command):
                output = self.dryrun_output(command, "--label=a  b")

                assert "--label=a  b" in output

    def test_source_archive_outside_git_uses_version(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            run_script = copy_source_archive(Path(temporary_directory) / "archive")
            self.assert_archive_fallback(run_script)

    def test_untracked_source_archive_inside_git_uses_version(self) -> None:
        with tempfile.TemporaryDirectory(dir=PUBLIC_ROOT) as temporary_directory:
            run_script = copy_source_archive(Path(temporary_directory) / "archive")
            self.assert_archive_fallback(run_script)


if __name__ == "__main__":
    unittest.main()
