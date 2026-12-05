# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise baseline validation through the public command-line tools."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
BENCHMARK = "TRT_IdentityFp32_Batch1_DispatchOverhead"
GPU = "validation_fixture"


def measurement(value=100, **extra):
    return {"name": BENCHMARK, "label": f"gpu={GPU} trt=test", "gpu_p50_ns": value, **extra}


def invoke(tmp_path, script, rows, *, baseline=True, force=False):
    results = tmp_path / "results.json"
    results.write_text(json.dumps({"benchmarks": rows}))
    directory = tmp_path / "baselines"
    path = directory / f"{GPU}.json"
    if baseline:
        directory.mkdir(exist_ok=True)
        path.write_text(json.dumps({"measurements": {BENCHMARK: {"p50_ns": 100}}}))
    args = [
        sys.executable,
        str(SCRIPTS / script),
        "--results",
        str(results),
        "--baselines",
        str(directory),
    ]
    if force:
        args.append("--force")
    return subprocess.run(args, capture_output=True, text=True, check=False), path


@pytest.mark.parametrize("script", ["check_baseline.py", "update_baseline.py"])
@pytest.mark.parametrize("baseline", [False, True])
@pytest.mark.parametrize("mixed", [False, True])
def test_failed_repetition_rejects_entire_run(tmp_path, script, baseline, mixed):
    failed = measurement(1, error_occurred=True, error_message="injected dispatch failure")
    rows = [measurement(), failed, measurement()] if mixed else [failed] * 3
    result, path = invoke(
        tmp_path, script, rows, baseline=baseline, force=script == "update_baseline.py"
    )
    assert result.returncode == 1
    assert "injected dispatch failure" in result.stderr
    assert "verdict = PASS" not in result.stdout
    if baseline:
        assert json.loads(path.read_text()) == {"measurements": {BENCHMARK: {"p50_ns": 100}}}
    else:
        assert not path.exists()


@pytest.mark.parametrize("script", ["check_baseline.py", "update_baseline.py"])
def test_failed_row_without_counter_is_also_rejected(tmp_path, script):
    failed = {"name": BENCHMARK, "error_occurred": True, "error_message": "prepare failed"}
    result, path = invoke(tmp_path, script, [measurement()] * 3 + [failed], baseline=False)
    assert result.returncode == 1
    assert "prepare failed" in result.stderr
    assert not path.exists()


def test_valid_results_keep_pass_fail_and_skip_behavior(tmp_path):
    for value, baseline, expected in ((100, True, 0), (200, True, 1), (100, False, 77)):
        directory = tmp_path / f"{value}-{baseline}"
        directory.mkdir()
        result, _ = invoke(
            directory, "check_baseline.py", [measurement(value)] * 3, baseline=baseline
        )
        assert result.returncode == expected, result.stderr


def test_valid_capture_ignores_aggregate_and_other_benchmarks(tmp_path):
    rows = [
        measurement(98),
        measurement(100),
        measurement(102),
        measurement(1, run_type="aggregate", error_occurred=True),
        measurement(1, name="AnotherBenchmark", error_occurred=True),
    ]
    result, path = invoke(tmp_path, "update_baseline.py", rows, baseline=False)
    assert result.returncode == 0, result.stderr
    recorded = json.loads(path.read_text())["measurements"][BENCHMARK]
    assert recorded["p50_ns"] == 100
    assert recorded["repetitions"] == 3
