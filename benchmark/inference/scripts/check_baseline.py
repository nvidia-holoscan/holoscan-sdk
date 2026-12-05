#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression gate for HoloInfer dispatch-overhead benchmark.

Reads Google Benchmark JSON output, finds the measurement for the GPU this run
executed on, and compares it to the committed baseline under
``benchmark/inference/baselines/<gpu_key>.json``.

Exit codes:
    0  pass (current p50 within margin of baseline p50)
    1  fail (regression detected; name both numbers and the margin)
    77 skip (baseline file for this gpu_key is missing; CTest reads this as SKIP
       via SKIP_RETURN_CODE=77 so a fresh runner does not fail CI before
       first-time baseline capture)

Margin formula:
    margin_ns = max(3 * baseline.p50_stdev_ns, 0.10 * baseline.p50_ns)
The 3-sigma band is variance-derived; the 10% floor keeps the gate from being
unreasonably tight for very low-noise baselines (where stdev underestimates
real cross-run variability).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

EXIT_PASS = 0
EXIT_FAIL = 1
EXIT_SKIP = 77


def _load_results(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fp:
        return json.load(fp)


def _gpu_key_from_label(label: str) -> str | None:
    # Label format written by bench_inference_dispatch.cpp:
    #   "gpu=sm120_... device='...' trt=..."
    for token in label.split():
        if token.startswith("gpu="):
            return token[len("gpu=") :]
    return None


def _find_measurement(
    results: dict[str, Any], benchmark_name: str
) -> tuple[dict[str, Any], str] | None:
    """Return (measurement, gpu_key) for the first matching, non-aggregate row."""
    for row in results.get("benchmarks", []):
        if row.get("name", "").split("/")[0] != benchmark_name:
            continue
        # Skip Google Benchmark aggregates (mean/median/stddev rows).
        if row.get("run_type") == "aggregate":
            continue
        gpu_key = _gpu_key_from_label(row.get("label", ""))
        if not gpu_key:
            continue
        return row, gpu_key
    return None


def _collect_p50_samples(results: dict[str, Any], benchmark_name: str) -> list[float]:
    """Return per-repetition ``gpu_p50_ns`` samples.

    Google Benchmark serializes user counters as top-level row keys, not under
    a ``counters`` sub-object. Honor both shapes for robustness.
    """
    samples: list[float] = []
    for row in results.get("benchmarks", []):
        if row.get("name", "").split("/")[0] != benchmark_name:
            continue
        if row.get("run_type") == "aggregate":
            continue
        if row.get("error_occurred"):
            raise ValueError(
                f"benchmark repetition failed: {row.get('error_message', 'unknown error')}"
            )
        value = row.get("gpu_p50_ns")
        if value is None:
            counters = row.get("counters") or {}
            value = counters.get("gpu_p50_ns")
        if isinstance(value, dict):
            value = value.get("value")
        if isinstance(value, (int, float)):
            samples.append(float(value))
    return samples


def _median(samples: list[float]) -> float:
    if not samples:
        raise ValueError("empty sample list")
    ordered = sorted(samples)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results", required=True, type=Path, help="Google Benchmark JSON output path"
    )
    parser.add_argument(
        "--baselines",
        required=True,
        type=Path,
        help="Directory that holds <gpu_key>.json baselines",
    )
    parser.add_argument(
        "--benchmark-name",
        default="TRT_IdentityFp32_Batch1_DispatchOverhead",
        help="Base benchmark name to check (default: dispatch-overhead case)",
    )
    args = parser.parse_args(argv)

    if not args.results.is_file():
        print(f"FAIL: results file not found: {args.results}", file=sys.stderr)
        return EXIT_FAIL

    results = _load_results(args.results)
    # Validate every matching repetition before a missing baseline can cause SKIP.
    try:
        samples = _collect_p50_samples(results, args.benchmark_name)
    except ValueError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return EXIT_FAIL
    found = _find_measurement(results, args.benchmark_name)
    if found is None:
        print(
            f"FAIL: no non-aggregate measurement with gpu= label for "
            f"'{args.benchmark_name}' in {args.results}",
            file=sys.stderr,
        )
        return EXIT_FAIL
    _row, gpu_key = found

    baseline_path = args.baselines / f"{gpu_key}.json"
    if not baseline_path.is_file():
        print(
            f"SKIP: no baseline file for gpu_key='{gpu_key}' at {baseline_path}. "
            f"Capture one with scripts/update_baseline.py and commit it to enable "
            f"regression gating on this GPU."
        )
        return EXIT_SKIP

    with baseline_path.open("r", encoding="utf-8") as fp:
        baseline = json.load(fp)

    measurements = baseline.get("measurements", {})
    recorded = measurements.get(args.benchmark_name)
    if recorded is None:
        print(f"SKIP: baseline {baseline_path} has no entry for '{args.benchmark_name}'.")
        return EXIT_SKIP

    baseline_p50_ns = float(recorded["p50_ns"])
    baseline_stdev_ns = float(recorded.get("p50_stdev_ns", 0.0))
    margin_ns = max(3.0 * baseline_stdev_ns, 0.10 * baseline_p50_ns)

    if not samples:
        print("FAIL: no per-repetition gpu_p50_ns counters found", file=sys.stderr)
        return EXIT_FAIL
    current_p50_ns = _median(samples)

    delta_ns = current_p50_ns - baseline_p50_ns
    verdict = "PASS" if delta_ns <= margin_ns else "FAIL"

    print(f"[baseline] gpu_key = {gpu_key}")
    print(f"[baseline] file    = {baseline_path}")
    print(f"[baseline] p50     = {baseline_p50_ns:.1f} ns (stdev {baseline_stdev_ns:.1f} ns)")
    print(
        f"[current]  p50     = {current_p50_ns:.1f} ns "
        f"(median of {len(samples)} repetition medians)"
    )
    print(f"[gate]     margin  = {margin_ns:.1f} ns (max(3*stdev, 10% of baseline))")
    print(f"[gate]     delta   = {delta_ns:+.1f} ns")
    print(f"[gate]     verdict = {verdict}")

    return EXIT_PASS if verdict == "PASS" else EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main())
