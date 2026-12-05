#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Capture or refresh a HoloInfer dispatch-overhead baseline from a benchmark run.

Usage:
    python3 update_baseline.py \
        --results <inference_dispatch_benchmark.json> \
        --baselines <benchmark/inference/baselines> \
        [--commit <sha>] [--force]

This is a manual tool. CI should never call it. After it writes the JSON
file, commit the file by hand and link the MR in the commit message so the
review trail shows why the baseline moved.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import statistics
import sys
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fp:
        return json.load(fp)


def _collect_rows(results: dict[str, Any], benchmark_name: str) -> list[dict[str, Any]]:
    rows = []
    for row in results.get("benchmarks", []):
        if row.get("name", "").split("/")[0] != benchmark_name:
            continue
        if row.get("run_type") == "aggregate":
            continue
        if row.get("error_occurred"):
            raise ValueError(
                f"benchmark repetition failed: {row.get('error_message', 'unknown error')}"
            )
        rows.append(row)
    return rows


def _gpu_key_from_label(label: str) -> str | None:
    for token in label.split():
        if token.startswith("gpu="):
            return token[len("gpu=") :]
    return None


def _counter(row: dict[str, Any], name: str) -> float | None:
    # Google Benchmark writes user counters at row top-level. Honor the nested
    # shape too in case a future version flips that.
    value = row.get(name)
    if value is None:
        value = (row.get("counters") or {}).get(name)
    if isinstance(value, dict):
        value = value.get("value")
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _median(samples: list[float]) -> float:
    return statistics.median(sorted(samples))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--baselines", required=True, type=Path)
    parser.add_argument(
        "--benchmark-name",
        default="TRT_IdentityFp32_Batch1_DispatchOverhead",
    )
    parser.add_argument(
        "--commit", default=None, help="Commit SHA to record as the source of this baseline"
    )
    parser.add_argument(
        "--force", action="store_true", help="Overwrite an existing baseline file without prompting"
    )
    args = parser.parse_args(argv)

    results = _load(args.results)
    try:
        rows = _collect_rows(results, args.benchmark_name)
    except ValueError as exc:
        print(f"refusing failed benchmark results: {exc}", file=sys.stderr)
        return 1
    if not rows:
        print(f"no rows for '{args.benchmark_name}' in {args.results}", file=sys.stderr)
        return 1

    gpu_key = _gpu_key_from_label(rows[0].get("label", ""))
    if not gpu_key:
        print("row is missing a gpu= label; rebuild the benchmark and rerun", file=sys.stderr)
        return 1

    p50_samples = [v for v in (_counter(r, "gpu_p50_ns") for r in rows) if v is not None]
    if len(p50_samples) < 3:
        print(
            f"need at least 3 repetitions for a stdev; got {len(p50_samples)}",
            file=sys.stderr,
        )
        return 1
    p50_med = _median(p50_samples)
    p50_stdev = statistics.pstdev(p50_samples) if len(p50_samples) >= 2 else 0.0

    label = rows[0].get("label", "")
    trt_version = ""
    for token in label.split():
        if token.startswith("trt="):
            trt_version = token[len("trt=") :]

    # Pull driver / runtime / sm_clock from the counter block.
    driver_version = _counter(rows[0], "driver_version") or 0
    runtime_version = _counter(rows[0], "cuda_runtime_version") or 0
    sm_clock_khz = _counter(rows[0], "sm_clock_khz") or 0

    baseline = {
        "gpu_key": gpu_key,
        "trt_version": trt_version,
        "driver_version": int(driver_version),
        "cuda_runtime_version": int(runtime_version),
        "sm_clock_khz": int(sm_clock_khz),
        "measurements": {
            args.benchmark_name: {
                "p50_ns": round(p50_med, 1),
                "p50_stdev_ns": round(p50_stdev, 1),
                "samples_per_rep": int(rows[0].get("iterations", 0)),
                "repetitions": len(p50_samples),
            }
        },
        "updated_at": _dt.date.today().isoformat(),
        "updated_by_commit": args.commit or "",
    }

    args.baselines.mkdir(parents=True, exist_ok=True)
    out_path = args.baselines / f"{gpu_key}.json"
    if out_path.exists() and not args.force:
        print(f"refusing to overwrite existing {out_path} without --force", file=sys.stderr)
        return 1

    with out_path.open("w", encoding="utf-8") as fp:
        json.dump(baseline, fp, indent=2, sort_keys=True)
        fp.write("\n")
    print(f"wrote {out_path}")
    print(f"  p50     = {p50_med:.1f} ns")
    print(f"  p50_stdev= {p50_stdev:.1f} ns  (n={len(p50_samples)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
