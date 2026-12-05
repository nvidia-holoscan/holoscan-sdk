#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collect fresh host C/C++ coverage, or report/reset an existing coverage build.

Run inside the SDK development container. See DEVELOP.md for configuration and
examples. Each measurement gets its own report directory; index.html links to
the latest attempt, including attempts whose tests or report generation failed.
"""

from __future__ import annotations

import argparse
import fcntl
import html
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from xml.etree import ElementTree

from _coverage_report import consumer_exclusion_args, source_filters
from _git_environment import git_environment


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for mode in ("run", "report", "reset"):
        command = commands.add_parser(mode)
        command.add_argument("--build-dir", type=Path, default=Path.cwd())
        command.add_argument(
            "--source-root", type=Path, default=Path(__file__).resolve().parents[1]
        )
        if mode != "reset":
            command.add_argument("--output-dir", type=Path, help="Default: <build>/coverage-html")
            command.add_argument("--gcov", default="gcov", help="gcov matching the GCC build")
            command.add_argument("-j", "--jobs", type=positive_int, default=4)
        if mode == "run":
            command.add_argument("-R", "--tests-regex")
            command.add_argument("-E", "--exclude-regex")
            command.add_argument("-L", "--label-regex")
            command.add_argument("--tests-from-file", type=Path)
            command.add_argument("--timeout", type=positive_int)
    return parser.parse_args(argv)


def validate_build(source: Path, build: Path) -> dict[str, str]:
    if not source.is_dir() or not build.is_dir():
        raise ValueError("Source and build directories must exist")
    if build == source or source.is_relative_to(build):
        raise ValueError(
            "Use a dedicated build directory, not the source directory or its ancestor"
        )
    cache = build / "CMakeCache.txt"
    if not cache.is_file():
        raise ValueError(f"Missing {cache}; configure with HOLOSCAN_ENABLE_COVERAGE=ON first")
    values = {}
    for line in cache.read_text().splitlines():
        key, separator, value = line.partition("=")
        if separator and ":" in key and not key.startswith(("#", "//")):
            values[key.split(":", 1)[0]] = value
    if values.get("HOLOSCAN_ENABLE_COVERAGE", "").upper() not in {"ON", "TRUE", "YES", "1"}:
        raise ValueError("The selected build does not have HOLOSCAN_ENABLE_COVERAGE=ON")
    if Path(values.get("CMAKE_HOME_DIRECTORY", "")).resolve() != source:
        raise ValueError("CMakeCache.txt belongs to a different source checkout")
    return values


def counter_files(build: Path, suffix: str) -> list[Path]:
    """Never traverse directory symlinks or touch counters belonging to another build."""
    result = []
    for directory, _, files in os.walk(build, followlinks=False):
        for name in files:
            path = Path(directory) / name
            if path.suffix == suffix and not path.is_symlink():
                result.append(path)
    return result


@contextmanager
def build_lock(build: Path):
    with (build / ".holoscan-coverage.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("Another coverage operation is active in this build") from error
        yield


def reset_counters(build: Path) -> int:
    counters = counter_files(build, ".gcda")
    for path in counters:
        path.unlink()
    print(f"Reset {len(counters)} runtime counter files; compiler notes and binaries retained.")
    return len(counters)


def run_logged(command: list[str], directory: Path, log: Path) -> int:
    print("Running:", " ".join(command), flush=True)
    with (
        log.open("w") as stream,
        subprocess.Popen(
            command, cwd=directory, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        ) as process,
    ):
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            stream.write(line)
        return process.wait()


def revision(source: Path) -> str | None:
    if not shutil.which("git"):
        return None
    result = subprocess.run(
        ["git", "-C", str(source), "rev-parse", "HEAD"],
        env=git_environment(),
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def prepare_output(output: Path, source: Path, build: Path) -> Path:
    if output == build or build.is_relative_to(output) or source.is_relative_to(output):
        raise ValueError("Report output must not be the source/build directory or their ancestor")
    marker = output / ".holoscan-coverage-reports"
    if output.exists() and any(output.iterdir()) and not marker.is_file():
        raise ValueError(
            f"{output} is not a coverage report directory; select a new output directory"
        )
    output.mkdir(parents=True, exist_ok=True)
    marker.touch()
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ-")
    return Path(tempfile.mkdtemp(prefix=stamp, dir=output))


def write_status(output: Path, report: Path, metadata: dict) -> None:
    (report / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    target = f"{report.name}/index.html"
    (output / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Holoscan coverage</title>'
        f'<meta http-equiv="refresh" content="0;url={html.escape(target, quote=True)}">'
        f'<a href="{html.escape(target, quote=True)}">Latest coverage attempt</a>\n'
    )


def ctest_options(args: argparse.Namespace) -> list[str]:
    options = []
    for option, value in (
        ("-R", args.tests_regex),
        ("-E", args.exclude_regex),
        ("-L", args.label_regex),
        ("--tests-from-file", args.tests_from_file),
    ):
        if value is not None:
            options.extend([option, str(value.resolve()) if isinstance(value, Path) else value])
    return options


def add_scope_summary(report: Path, metadata: dict) -> None:
    """Keep coverage percentages visibly tied to their test selection and build scope."""
    selection = metadata.get("selection")
    if metadata["mode"] == "report":
        heading = "Accumulated counters — test selection unknown"
    elif selection:
        heading = f"Filtered measurement — {metadata['tests']['selected']} CTest entries"
    else:
        heading = f"All configured CTest entries in this build — {metadata['tests']['selected']}"
    configuration = metadata["configuration"]
    options = "; ".join(
        f"{label}: {configuration.get(key, 'not recorded')}"
        for label, key in (
            ("Python bindings", "HOLOSCAN_BUILD_PYTHON"),
            ("Examples", "HOLOSCAN_BUILD_EXAMPLES"),
            ("Benchmarks", "HOLOSCAN_BUILD_BENCHMARKS"),
            ("Inference", "HOLOSCAN_BUILD_INFERENCE"),
            ("Vision", "HOLOSCAN_BUILD_VISION"),
            ("Visualization", "HOLOSCAN_BUILD_VISUALIZATION"),
        )
    )
    banner = (
        '<section id="coverage-measurement-scope" style="padding:1rem;border:2px solid #777">'
        f"<h2>{html.escape(heading)}</h2>"
        "<p>Percentages compare this run's execution with compiled host C/C++ production code. "
        "They are not an SDK-wide test-coverage baseline. CUDA device kernels are not measured.</p>"
        f"<p>{html.escape(options)}</p>"
    )
    if selection:
        banner += f"<p>CTest selection: <code>{html.escape(' '.join(selection))}</code></p>"
    if "tests" in metadata:
        results = metadata["tests"]
        banner += (
            f"<p>Failed: {results['failures']}; skipped: {results['skipped']}; "
            f"CTest result: {results['exit_code']}.</p>"
        )
    banner += '<p><a href="run.json">Measurement metadata and selected test names</a></p></section>'
    for page in report.glob("*.html"):
        content, count = re.subn(
            r"<body\b[^>]*>",
            lambda match: match.group(0) + banner,
            page.read_text(),
            count=1,
            flags=re.IGNORECASE,
        )
        if not count:
            raise ValueError(f"Cannot add measurement scope to {page}")
        page.write_text(content)


def collect(
    args: argparse.Namespace, build: Path, report: Path, selected: list[dict]
) -> tuple[int, dict]:
    reset_counters(build)
    command = [
        "ctest",
        *ctest_options(args),
        "--output-on-failure",
        "-j",
        str(args.jobs),
        "--output-junit",
        str(report / "ctest.xml"),
        "--no-tests=error",
    ]
    if args.timeout:
        command.extend(["--timeout", str(args.timeout)])
    status = run_logged(command, build, report / "ctest.log")
    results = {"selected": len(selected), "failures": None, "skipped": None}
    junit = report / "ctest.xml"
    if junit.is_file():
        cases = list(ElementTree.parse(junit).getroot().iter("testcase"))
        results.update(
            executed=len(cases),
            failures=sum(case.find("failure") is not None for case in cases),
            skipped=sum(case.find("skipped") is not None for case in cases),
        )
        if len(cases) != len(selected) or results["skipped"] == len(cases):
            status = status or 1
    else:
        status = status or 1
    results["exit_code"] = status
    return status, results


def generate(
    args: argparse.Namespace, source: Path, build: Path, report: Path, gcovr: str, metadata: dict
) -> int:
    if not counter_files(build, ".gcda"):
        raise ValueError("No runtime counters found; run instrumented tests before reporting")
    filters = source_filters(source)
    if not filters:
        raise ValueError("No SDK production source roots found")
    title = "Holoscan host C/C++ coverage"
    if metadata["mode"] == "report":
        title += " — accumulated counters; test selection unknown"
    else:
        scope = (
            "filtered CTest entries" if metadata.get("selection") else "configured CTest entries"
        )
        title += f" — {metadata['tests']['selected']} {scope}"
        if metadata["tests"]["exit_code"]:
            title += " — PARTIAL: CTest failed or did not execute the selection"
        elif metadata["tests"]["skipped"]:
            title += " — PARTIAL: some tests skipped"
    command = [
        gcovr,
        "--root",
        str(source),
        "--object-directory",
        str(build),
        "--gcov-executable",
        args.gcov,
        "-j",
        str(args.jobs),
        "--html-nested",
        str(report / "index.html"),
        "--html-title",
        title,
        "--json",
        str(report / "coverage.json"),
        "--json-summary",
        str(report / "summary.json"),
        "--exclude-throw-branches",
        "--exclude-unreachable-branches",
        # GCC can emit negative counters, including function summaries gcovr cannot parse.
        # Match the CI report's warning policy so these anomalies do not abort local reports.
        "--gcov-ignore-parse-errors=negative_hits.warn_once_per_file",
        "--gcov-ignore-parse-errors=all",
        "--gcov-suspicious-hits-threshold=0",
        "--merge-mode-functions=separate",
        "--merge-lines",
    ]
    for pattern in filters:
        command.extend(["--filter", pattern])
    command.extend(consumer_exclusion_args(build))
    command.append(str(build))
    metadata["source_filters"] = filters
    metadata["html_line_semantics"] = "source lines merged across function/template instantiations"
    status = run_logged(command, source, report / "gcovr.log")
    if status:
        raise ValueError(f"gcovr failed with exit {status}; inspect {report / 'gcovr.log'}")
    data = json.loads((report / "coverage.json").read_text())
    if not data.get("files"):
        raise ValueError("Coverage report contains no production files")
    metadata["measured_source_files"] = len(data["files"])
    add_scope_summary(report, metadata)
    return status


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        source, build = args.source_root.resolve(), args.build_dir.resolve()
        cache = validate_build(source, build)
        with build_lock(build):
            if args.mode == "reset":
                reset_counters(build)
                return 0
            gcovr = shutil.which("gcovr")
            if not gcovr or not shutil.which(args.gcov):
                raise ValueError(
                    "gcovr and matching gcov are required; use the SDK development image"
                )
            versions = {}
            for name, executable in (("gcovr", gcovr), ("gcov", args.gcov)):
                version = subprocess.run(
                    [executable, "--version"], capture_output=True, text=True, check=True
                )
                versions[name] = version.stdout.splitlines()[0]
            if not counter_files(build, ".gcno"):
                raise ValueError(
                    "No compiler coverage notes found; build the selected test targets first"
                )
            selected = []
            if args.mode == "run":
                if args.tests_from_file and not args.tests_from_file.is_file():
                    raise ValueError(f"CTest name list not found: {args.tests_from_file}")
                inventory = subprocess.run(
                    ["ctest", "--show-only=json-v1", *ctest_options(args)],
                    cwd=build,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                selected = json.loads(inventory.stdout)["tests"]
                if not selected:
                    raise ValueError("CTest selection is empty; existing counters were retained")
            output = (args.output_dir or build / "coverage-html").resolve()
            report = prepare_output(output, source, build)
            metadata = {
                "mode": args.mode,
                "created_utc": datetime.now(UTC).isoformat(),
                "source_root": str(source),
                "build_dir": str(build),
                "revision": revision(source),
                "tools": versions,
                "state": "running",
                "configuration": {
                    key: value
                    for key, value in cache.items()
                    if key.startswith("HOLOSCAN_BUILD_")
                    or key in {"CMAKE_BUILD_TYPE", "CMAKE_C_COMPILER", "CMAKE_CXX_COMPILER"}
                },
                "selected_tests": [test["name"] for test in selected],
                "selection": ctest_options(args) if args.mode == "run" else None,
                "scope": "compiled host C/C++ production sources; CUDA device kernels excluded",
            }
            (report / "index.html").write_text("Coverage collection in progress.\n")
            write_status(output, report, metadata)
            test_status = 0
            try:
                if args.mode == "run":
                    test_status, metadata["tests"] = collect(args, build, report, selected)
                generate(args, source, build, report, gcovr, metadata)
                skipped = metadata.get("tests", {}).get("skipped", 0)
                metadata["state"] = "partial" if test_status or skipped else "complete"
            except (OSError, ValueError, ElementTree.ParseError) as error:
                metadata.update(state="report-failed", error=str(error))
                (report / "index.html").write_text(
                    '<!doctype html><meta charset="utf-8"><h1>Coverage report failed</h1>'
                    f"<pre>{html.escape(str(error))}</pre>\n"
                )
                print(f"Coverage error: {error}", file=sys.stderr)
                test_status = test_status or 1
            write_status(output, report, metadata)
            print(f"Report: {report / 'index.html'}\nMetadata: {report / 'run.json'}", flush=True)
            return test_status
    except subprocess.CalledProcessError as error:
        print(f"Coverage error: {error}", file=sys.stderr)
        diagnostic = error.stderr or error.stdout
        if diagnostic:
            print(diagnostic.strip(), file=sys.stderr)
        return 1
    except (OSError, ValueError) as error:
        print(f"Coverage error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
