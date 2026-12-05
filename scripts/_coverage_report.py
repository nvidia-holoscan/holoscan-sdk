# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Coverage source selection and temporary-consumer exclusions shared by local and CI reports."""

import os
import re
from pathlib import Path

COVERAGE_EXCLUDE_MARKER = ".holoscan-coverage-exclude"


def excluded_consumer_directories(build_dir: Path) -> list[Path]:
    """Discover fixture-owned exclusions without following directory symlinks.

    Markers belong in individual temporary consumer builds, never the SDK build root.
    They exclude local objects, not execution of the packaging/relocation tests or
    counters written by those tests into the main SDK library build.
    """
    build_dir = build_dir.resolve(strict=True)
    excluded = []

    def walk_error(error: OSError) -> None:
        raise error

    for directory, children, files in os.walk(build_dir, onerror=walk_error):
        if COVERAGE_EXCLUDE_MARKER not in files + children:
            continue
        path = Path(directory).resolve(strict=True)
        marker = path / COVERAGE_EXCLUDE_MARKER
        if path == build_dir or not path.is_relative_to(build_dir):
            raise ValueError(f"Cannot exclude SDK coverage build root or outside directory: {path}")
        if marker.is_symlink() or not marker.is_file():
            raise ValueError(f"Invalid installed-consumer coverage marker: {marker}")
        excluded.append(path)
        children.clear()
    return sorted(excluded)


def consumer_exclusion_args(build_dir: Path) -> list[str]:
    args = []
    for directory in excluded_consumer_directories(build_dir):
        print(f"Excluding installed-consumer coverage objects: {directory}", flush=True)
        args.extend(["--gcov-exclude-directory", re.escape(directory.as_posix()) + r"(?:/|$)"])
    return args


def source_filters(source_root: Path) -> list[str]:
    """Select SDK production sources; test trees and fetched dependencies stay outside totals."""
    roots = [source_root / name for name in ("src", "include", "examples", "python/holoscan")]
    modules = source_root / "modules"
    if modules.is_dir():
        for module in sorted(modules.iterdir()):
            if not module.is_dir():
                continue
            roots.extend(module / name for name in ("src", "include", "operators", "examples"))
            python = module / "python"
            if python.is_dir():
                roots.extend(python.glob("*.cpp"))
                roots.extend(python.glob("*.hpp"))
                roots.extend(path for path in python.glob("holoscan_*") if path.is_dir())
    return [
        re.escape(path.resolve().as_posix()) + ("/" if path.is_dir() else "$")
        for path in roots
        if path.exists()
    ]
