# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Observe the Runtime's first profiler initialization in independent Python processes."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


def run_probe(mode):
    environment = os.environ.copy()
    environment["NVTX_INJECTION64_PATH"] = environment["HOLOSCAN_RUNTIME_PROFILING_INJECTOR"]
    completed = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("runtime_profiling_child.py")), mode],
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "profiling_checked=True" in completed.stdout, completed.stderr
    return completed


@pytest.mark.parametrize("mode", ["run", "run_async"])
# REQ: PY-API-051
def test_application_initializes_runtime_profiling_before_native_start(mode):
    run_probe(mode)


@pytest.mark.skipif(
    os.environ.get("HOLOSCAN_RUNTIME_PROFILING_TEST_HARNESS") != "1",
    reason="the optional holoscan.testing target is not configured",
)
@pytest.mark.parametrize("mode", ["harness_run", "harness_run_async", "harness_clock"])
# REQ: PY-API-031
def test_harness_initializes_runtime_profiling_before_native_start(mode):
    run_probe(mode)


# REQ: PY-API-051
def test_fork_after_runtime_profiling_admission_keeps_both_processes_usable():
    completed = run_probe("fork")
    assert completed.returncode == 0, completed.stderr
    assert "inherited_joined_rejected=True" in completed.stdout, completed.stderr
    assert "child_ran=True" in completed.stdout, completed.stderr
    assert "child_exit=0" in completed.stdout, completed.stdout
    assert "parent_running=True" in completed.stdout
    assert "parent_stopped=True" in completed.stdout


# REQ: PY-API-051
# REQ: PY-API-031
def test_profiler_reentry_rejects_without_consuming_application_or_harness_owners():
    run_probe("reentry")
