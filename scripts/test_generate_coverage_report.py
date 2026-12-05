#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Counter-safety checks and opt-in native report qualification.

Run native checks in the SDK development container with
HOLOSCAN_COVERAGE_INTEGRATION=1. Ordinary lint checks do not compile host code.
"""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import generate_coverage_report as coverage
import pytest
from _coverage_report import source_filters


@pytest.fixture
def source_root(tmp_path):
    source = tmp_path / "sdk"
    (source / "src").mkdir(parents=True)
    return source


@pytest.fixture
def build_dir(source_root):
    build = source_root / "build-coverage"
    build.mkdir()
    (build / "CMakeCache.txt").write_text(
        f"CMAKE_HOME_DIRECTORY:INTERNAL={source_root}\nHOLOSCAN_ENABLE_COVERAGE:BOOL=ON\n"
    )
    return build


def test_reset_preserves_notes_and_does_not_follow_symlinks(source_root, build_dir):
    obj = build_dir / "object"
    obj.mkdir()
    (obj / "source.gcda").write_text("counter")
    (obj / "source.gcno").write_text("notes")
    outside = source_root / "another-build"
    outside.mkdir()
    (outside / "source.gcda").write_text("other counter")
    (build_dir / "linked-build").symlink_to(outside, target_is_directory=True)
    (obj / "linked.gcda").symlink_to(outside / "source.gcda")
    assert coverage.reset_counters(build_dir) == 1
    assert (obj / "source.gcno").read_text() == "notes"
    assert (outside / "source.gcda").read_text() == "other counter"


def test_wrong_source_and_noncoverage_build_are_rejected(source_root, build_dir):
    cache = build_dir / "CMakeCache.txt"
    coverage.validate_build(source_root, build_dir)
    cache.write_text(cache.read_text().replace("=ON", "=OFF"))
    with pytest.raises(ValueError, match="does not have"):
        coverage.validate_build(source_root, build_dir)
    cache.write_text(
        "HOLOSCAN_ENABLE_COVERAGE:BOOL=ON\nCMAKE_HOME_DIRECTORY:INTERNAL=/another/source\n"
    )
    with pytest.raises(ValueError, match="different source"):
        coverage.validate_build(source_root, build_dir)
    with pytest.raises(ValueError, match="dedicated build"):
        coverage.validate_build(source_root, source_root)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux coverage workflow")
def test_empty_selection_preserves_existing_measurement(
    source_root, build_dir, monkeypatch, capsys
):
    counter = build_dir / "source.gcda"
    counter.write_text("previous run")
    (build_dir / "source.gcno").touch()
    inventory = subprocess.CompletedProcess([], 0, stdout='{"tests": []}')
    monkeypatch.setattr(shutil, "which", lambda _name: "/tool")
    monkeypatch.setattr(subprocess, "run", lambda *_args, **_kwargs: inventory)
    status = coverage.main(
        ["run", "--source-root", str(source_root), "--build-dir", str(build_dir), "-R", "nothing"]
    )
    assert status != 0
    assert "CTest selection is empty" in capsys.readouterr().err
    assert counter.read_text() == "previous run"
    assert not (build_dir / "coverage-html").exists()


def test_output_keeps_snapshots_and_rejects_unowned_directories(source_root, build_dir):
    output = build_dir / "reports"
    first = coverage.prepare_output(output, source_root, build_dir)
    (first / "index.html").write_text("old report")
    second = coverage.prepare_output(output, source_root, build_dir)
    assert first != second
    assert (first / "index.html").read_text() == "old report"
    unowned = build_dir / "notes"
    unowned.mkdir()
    (unowned / "index.html").write_text("my notes")
    with pytest.raises(ValueError, match="not a coverage report"):
        coverage.prepare_output(unowned, source_root, build_dir)
    with pytest.raises(ValueError, match="source/build"):
        coverage.prepare_output(build_dir, source_root, build_dir)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux coverage workflow")
@pytest.mark.parametrize("executable", ["gcovr", "gcov", "ctest"])
@pytest.mark.parametrize("diagnostic_stream", ["stderr", "stdout", None])
def test_subprocess_failures_show_diagnostics_and_preserve_counters(
    source_root, build_dir, monkeypatch, capsys, executable, diagnostic_stream
):
    counter = build_dir / "source.gcda"
    counter.write_text("previous run")
    (build_dir / "source.gcno").touch()
    diagnostic = f"{executable}: diagnostic from the failing tool"
    output = {}
    if diagnostic_stream:
        key = "stderr" if diagnostic_stream == "stderr" else "output"
        output[key] = f"\n{diagnostic}\n"
    command = (
        [executable, "--show-only=json-v1", "-R", "["]
        if executable == "ctest"
        else [executable, "--version"]
    )
    index = ("gcovr", "gcov", "ctest").index(executable)
    results = iter([subprocess.CompletedProcess([], 0, stdout="tool 1.0\n")] * index)
    failure = subprocess.CalledProcessError(8, command, **output)

    def run(*_args, **_kwargs):
        result = next(results, None)
        if result is None:
            raise failure
        return result

    monkeypatch.setattr(shutil, "which", lambda name: name)
    monkeypatch.setattr(subprocess, "run", run)
    status = coverage.main(
        ["run", "--source-root", str(source_root), "--build-dir", str(build_dir), "-R", "["]
    )
    errors = capsys.readouterr().err
    assert status != 0
    assert executable in errors
    assert "exit status 8" in errors
    if diagnostic_stream:
        assert diagnostic in errors
    assert counter.read_text() == "previous run"
    assert not (build_dir / "coverage-html").exists()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux coverage workflow")
def test_report_failure_replaces_latest_link_with_an_error_attempt(
    source_root, build_dir, monkeypatch, capsys
):
    output = build_dir / "coverage-html"
    old = coverage.prepare_output(output, source_root, build_dir)
    (old / "index.html").write_text("previous successful report")
    (build_dir / "value.gcno").touch()
    version = subprocess.CompletedProcess([], 0, stdout="tool 1.0\n")

    def fail_report(*_args, **_kwargs):
        raise ValueError("invalid counters")

    monkeypatch.setattr(shutil, "which", lambda _name: "/tool")
    monkeypatch.setattr(subprocess, "run", lambda *_args, **_kwargs: version)
    monkeypatch.setattr(coverage, "revision", lambda _source: None)
    monkeypatch.setattr(coverage, "generate", fail_report)
    status = coverage.main(
        ["report", "--source-root", str(source_root), "--build-dir", str(build_dir)]
    )
    assert status != 0
    assert "invalid counters" in capsys.readouterr().err
    report = next(path for path in output.iterdir() if path.is_dir() and path != old)
    assert "Coverage report failed" in (report / "index.html").read_text()
    assert report.name in (output / "index.html").read_text()
    assert json.loads((report / "run.json").read_text())["state"] == "report-failed"
    assert (old / "index.html").read_text() == "previous successful report"


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux coverage workflow")
def test_competing_counter_operations_are_rejected(build_dir):
    with (
        coverage.build_lock(build_dir),
        pytest.raises(ValueError, match="Another coverage operation"),
        coverage.build_lock(build_dir),
    ):
        pytest.fail("A second operation acquired the same build lock")
    with coverage.build_lock(build_dir):
        pass  # The first operation released its lock.


def test_production_filters_separate_tests_and_fetched_sources(source_root):
    for directory in (
        "include",
        "examples",
        "modules/vision/src",
        "modules/vision/python/holoscan_vision",
    ):
        (source_root / directory).mkdir(parents=True)
    filters = source_filters(source_root)
    for name in (
        "src/core.cpp",
        "include/api.hpp",
        "modules/vision/src/resize.cpp",
        "modules/vision/python/holoscan_vision/binding.cpp",
    ):
        assert any(re.match(pattern, str(source_root / name)) for pattern in filters)
    for name in (
        "tests/test_core.cpp",
        ".cache/cpm/vendor/source.cpp",
        "modules/vision/tests/test_resize.cpp",
        "src_tests/test_core.cpp",
        "modules/vision/python/tests/test_binding.cpp",
    ):
        assert not any(re.match(pattern, str(source_root / name)) for pattern in filters)


def test_html_pages_prominently_identify_the_measurement_scope(build_dir):
    report = build_dir / "report"
    report.mkdir()
    for name in ("index.html", "source.html"):
        (report / name).write_text('<html><body class="theme">Coverage: 1%</body></html>')
    metadata = {
        "mode": "run",
        "selection": ["-R", "clock<selection>"],
        "configuration": {"HOLOSCAN_BUILD_PYTHON": "OFF", "HOLOSCAN_BUILD_EXAMPLES": "OFF"},
        "tests": {"selected": 24, "failures": 0, "skipped": 0, "exit_code": 0},
    }
    coverage.add_scope_summary(report, metadata)
    for page in report.glob("*.html"):
        content = page.read_text()
        assert "Filtered measurement" in content
        assert "not an SDK-wide" in content
        assert "Python bindings: OFF" in content
        assert "Examples: OFF" in content
        assert "clock&lt;selection&gt;" in content
        assert 'href="run.json"' in content


@pytest.mark.skipif(
    os.environ.get("HOLOSCAN_COVERAGE_INTEGRATION") != "1",
    reason="Set HOLOSCAN_COVERAGE_INTEGRATION=1 inside the SDK development container",
)
def test_fresh_accumulated_and_failed_measurements(tmp_path):
    source = tmp_path / "sdk"
    build = tmp_path / "build"
    (source / "src").mkdir(parents=True)
    (source / "tests").mkdir()
    (source / "src/value.cpp").write_text(
        "template <typename T> T identity(T n) { return n; }\n"
        "int value(int n) {\n  if (n) return identity(1);\n"
        "  return static_cast<int>(identity(2.0));\n}\n"
    )
    (source / "tests/main.cpp").write_text(
        "#include <cstdlib>\nint value(int);\n"
        "int main(int argc, char** argv) {\n"
        "  const int mode = argc > 1 ? std::atoi(argv[1]) : 0;\n"
        "  volatile int result = value(mode);\n"
        "  (void)result;\n  return mode == 7 ? 7 : mode == 77 ? 77 : 0;\n}\n"
    )
    policy = Path(__file__).resolve().parents[1] / "cmake/modules/HoloscanCoverage.cmake"
    (source / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.24)\nproject(CoverageFixture C CXX)\n"
        f'include("{policy}")\nenable_testing()\n'
        "add_executable(probe tests/main.cpp src/value.cpp)\n"
        "add_test(NAME positive COMMAND probe 1)\n"
        "add_test(NAME negative COMMAND probe 0)\n"
        "add_test(NAME failure COMMAND probe 7)\n"
        "add_test(NAME skipped COMMAND probe 77)\n"
        "set_tests_properties(skipped PROPERTIES SKIP_RETURN_CODE 77)\n"
    )
    subprocess.run(
        [
            "cmake",
            "-S",
            str(source),
            "-B",
            str(build),
            "-G",
            "Ninja",
            "-DHOLOSCAN_ENABLE_COVERAGE=ON",
            "-DCMAKE_C_COMPILER=gcc",
            "-DCMAKE_CXX_COMPILER=g++",
        ],
        check=True,
    )
    subprocess.run(["cmake", "--build", str(build)], check=True)
    output = build / "coverage-html"

    def measure(mode, *options):
        old = set(output.iterdir()) if output.exists() else set()
        status = coverage.main(
            [
                mode,
                "--source-root",
                str(source),
                "--build-dir",
                str(build),
                "-j",
                "1",
                *options,
            ]
        )
        report = next(path for path in set(output.iterdir()) - old if path.is_dir())
        metadata = json.loads((report / "run.json").read_text())
        data = json.loads((report / "coverage.json").read_text())
        assert [file["file"] for file in data["files"]] == ["src/value.cpp"]
        lines = data["files"][0]["lines"]
        # Detailed JSON retains per-instantiation records; summary totals count
        # each source line once and mark it hit if any instance ran.
        hits = {}
        for line in lines:
            number = line["line_number"]
            hits[number] = hits.get(number, False) or line["count"] > 0
        assert len(lines) > len(hits)
        totals = json.loads((report / "summary.json").read_text())
        assert (totals["line_covered"], totals["line_total"]) == (
            sum(hits.values()),
            len(hits),
        )
        branches = [
            branch["count"]
            for file in data["files"]
            for line in file["lines"]
            for branch in line.get("branches", [])
        ]
        assert (report / "index.html").is_file()
        assert "coverage-measurement-scope" in (report / "index.html").read_text()
        assert len(list(report.glob("*.html"))) > 1
        return status, metadata, branches

    status, metadata, branches = measure("run", "-R", "^positive$")
    assert status == 0
    assert metadata["tests"]["selected"] == 1
    assert 0 in branches
    status, _, branches = measure("run", "-R", "^negative$")
    assert status == 0
    assert 0 in branches  # The prior positive execution was reset.
    status, _, branches = measure("run", "-R", "^(positive|negative)$")
    assert status == 0
    assert all(count > 0 for count in branches)
    assert measure("report")[0] == 0
    selected = source / "selected-tests.txt"
    selected.write_text("positive\n")
    status, metadata, branches = measure("run", "--tests-from-file", str(selected))
    assert status == 0
    assert metadata["selected_tests"] == ["positive"]
    assert 0 in branches
    status, metadata, _ = measure("run", "-R", "^failure$")
    assert status != 0
    assert metadata["state"] == "partial"
    assert metadata["tests"]["failures"] == 1
    status, metadata, _ = measure("run", "-R", "^skipped$")
    assert status != 0
    assert metadata["state"] == "partial"
    assert metadata["tests"]["skipped"] == 1
    status, metadata, _ = measure("run", "-R", "^(positive|skipped)$")
    assert status == 0
    assert metadata["state"] == "partial"
    assert metadata["tests"]["skipped"] == 1
