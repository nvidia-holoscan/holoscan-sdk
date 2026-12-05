# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the actual logger used by Python-owned Runtime workers across fork."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


def run_probe(mode):
    completed = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("runtime_logging_child.py")), mode],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "logging_checked=True" in completed.stdout, completed.stdout + completed.stderr
    return completed


@pytest.mark.parametrize("mode", ["run", "run_async"])
# REQ: PY-API-051
def test_application_initializes_logger_on_the_caller_before_workers(mode):
    run_probe(mode)


@pytest.mark.skipif(
    os.environ.get("HOLOSCAN_RUNTIME_PROFILING_TEST_HARNESS") != "1",
    reason="the optional holoscan.testing target is not configured",
)
@pytest.mark.parametrize("mode", ["harness_run", "harness_run_async", "harness_clock"])
# REQ: PY-API-031
def test_harness_initializes_logger_on_the_caller_before_workers(mode):
    run_probe(mode)


# REQ: PY-API-051
def test_logger_preparation_preserves_existing_configuration():
    run_probe("configured")


# REQ: PY-API-051
def test_fork_waits_for_the_held_default_sink_and_both_processes_can_log():
    completed = run_probe("held_sink")
    assert "logger_child_alive" in completed.stderr, completed.stderr
    assert "logger_parent_alive" in completed.stderr, completed.stderr
    assert "child_exit=0" in completed.stdout, completed.stdout
    assert "sink_released_after_prepare=True" in completed.stdout, completed.stdout
