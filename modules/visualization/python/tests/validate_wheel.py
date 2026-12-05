#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the separately owned Holoscan Visualization wheel."""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

from packaging.utils import parse_wheel_filename

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from scripts.check_python_wheel import (  # noqa: E402
    WheelValidationError,
    _installed_path,
    validate_structure,
    validate_wheel_native_loader,
    validate_wheel_structure,
)

PACKAGE = "holoscan_visualization"
EXTENSION = PurePosixPath(PACKAGE, "_visualization.abi3.so")
HOLOVIZ = PurePosixPath(PACKAGE, "lib", "libholoviz.so.5")
OP_HOLOVIZ = PurePosixPath(PACKAGE, "lib", "libholoscan_op_holoviz.so.5")
# Operator libraries beyond HolovizOp, one per holoscan_visualization_add_operator_library() call:
# <name> -> the libraries op_<name> must NEED. Adding an operator adds one entry here.
OPERATOR_LIBRARIES = {
    "direct_display": ("libholoviz.so", "libholoscan_core.so"),
    "window_display": ("libholoviz.so", "libholoscan_core.so"),
    "fullscreen_window_display": ("libholoviz.so", "libholoscan_core.so"),
    "compositor": ("libholoscan_core.so", "libholoscan_sensor_io.so"),
}


def _operator_library(name: str) -> PurePosixPath:
    return PurePosixPath(PACKAGE, "lib", f"libholoscan_op_{name}.so.5")


# Operator libraries built on the image presenter: each compiles its own copy of the helpers it
# shares with HolovizOp, so none may link HolovizOp's library.
IMAGE_PRESENTER_OPERATORS = ("direct_display", "window_display", "fullscreen_window_display")


def validate_presenter_operators_independent_of_holoviz_op(wheel_path: Path) -> None:
    """Reject an image presenter operator library that links HolovizOp's library."""

    with tempfile.TemporaryDirectory() as temp_dir, zipfile.ZipFile(wheel_path) as wheel:
        for name in IMAGE_PRESENTER_OPERATORS:
            path = _operator_library(name)
            member = next(
                member
                for member in wheel.namelist()
                if _installed_path(PurePosixPath(member)) == path
            )
            library = wheel.extract(member, temp_dir)
            dynamic = subprocess.run(
                ["readelf", "--dynamic", library], check=True, capture_output=True, text=True
            ).stdout
            if "libholoscan_op_holoviz" in dynamic:
                raise WheelValidationError(f"{path} must not link libholoscan_op_holoviz")


OP_COMPOSITOR = _operator_library("compositor")


def validate_compositor_independent_of_holoviz(wheel_path: Path) -> None:
    """Reject a CompositorOp library that links HoloViz: it is the module's Vulkan-free DSO."""

    with tempfile.TemporaryDirectory() as temp_dir, zipfile.ZipFile(wheel_path) as wheel:
        member = next(
            name
            for name in wheel.namelist()
            if _installed_path(PurePosixPath(name)) == OP_COMPOSITOR
        )
        library = wheel.extract(member, temp_dir)
        dynamic = subprocess.run(
            ["readelf", "--dynamic", library], check=True, capture_output=True, text=True
        ).stdout
    if "libholoviz" in dynamic:
        raise WheelValidationError(f"{OP_COMPOSITOR} must not link libholoviz")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("--core-wheel", required=True, type=Path)
    parser.add_argument("--require-typing", action="store_true")
    args = parser.parse_args()

    distribution, version, _, tags = parse_wheel_filename(args.wheel.name)
    core_distribution, core_version, _, core_tags = parse_wheel_filename(args.core_wheel.name)
    if distribution != "holoscan-visualization-cu13":
        raise WheelValidationError(f"unexpected distribution: {distribution}")
    if core_distribution != "holoscan-core-cu13" or core_version != version or core_tags != tags:
        raise WheelValidationError("Core and Visualization versions/platform tags must match")

    native_members = validate_wheel_structure(
        args.wheel,
        package=PACKAGE,
        expected_extension=EXTENSION,
        expected_entry_points={"visualization": PACKAGE},
        required_dependencies=("holoscan-core-cu13",),
        require_typing=args.require_typing,
    )
    with zipfile.ZipFile(args.wheel) as wheel:
        installed = {_installed_path(PurePosixPath(name)) for name in wheel.namelist()}
    if any(member.parts[:1] == ("holoscan",) for member in installed):
        raise WheelValidationError("Visualization wheel must not own holoscan files")
    actual_libraries = {
        member
        for member in installed
        if member.parent == PurePosixPath(PACKAGE, "lib") and ".so" in member.name
    }
    expected_libraries = {HOLOVIZ, OP_HOLOVIZ, *map(_operator_library, OPERATOR_LIBRARIES)}
    if actual_libraries != expected_libraries:
        raise WheelValidationError(
            f"Visualization native ownership mismatch: {sorted(map(str, actual_libraries))}"
        )

    core_members = validate_structure(args.core_wheel)
    validate_wheel_native_loader(
        args.wheel,
        native_members,
        required_runpaths={
            EXTENSION: ("$ORIGIN/lib", "$ORIGIN/../holoscan/lib"),
            HOLOVIZ: ("$ORIGIN", "$ORIGIN/../../holoscan/lib"),
            OP_HOLOVIZ: ("$ORIGIN", "$ORIGIN/../../holoscan/lib"),
            **{
                _operator_library(name): ("$ORIGIN", "$ORIGIN/../../holoscan/lib")
                for name in OPERATOR_LIBRARIES
            },
        },
        required_linkage={
            EXTENSION: (
                "libholoscan_op_holoviz.so",
                *(f"libholoscan_op_{name}.so" for name in OPERATOR_LIBRARIES),
            ),
            OP_HOLOVIZ: ("libholoviz.so", "libholoscan_core.so"),
            **{_operator_library(name): needed for name, needed in OPERATOR_LIBRARIES.items()},
        },
        companion_members=core_members,
    )
    validate_presenter_operators_independent_of_holoviz_op(args.wheel)
    validate_compositor_independent_of_holoviz(args.wheel)
    print(f"Validated {args.wheel}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
