# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the native Core install without optional Python components."""

import sys
from pathlib import Path

import holoscan as hs


def missing_sensor_value_message(name: str) -> str:
    """Return the optional-component diagnostic for one absent sensor value."""
    try:
        getattr(hs.schema, name)
    except AttributeError as error:
        return str(error)
    raise AssertionError(f"holoscan.schema.{name} unexpectedly available")


def missing_adapter_message(name: str) -> str:
    """Return the optional-component diagnostic for one absent adapter."""
    try:
        getattr(hs, name)
    except AttributeError as error:
        return str(error)
    raise AssertionError(f"Unexpected optional adapter: {name}")


# REQ: PY-API-052
def main() -> None:
    """Check that Core schemas remain usable and optional sensor values explain their absence."""
    namespace = {}
    exec("from holoscan import *", namespace)
    assert namespace["Graph"] is hs.Graph
    for name in ("readiness", "rdma_readiness"):
        assert name not in dir(hs)
        assert name not in hs.__all__
        assert f"holoscan.{name}" not in sys.modules
        assert "unavailable in this installation" in missing_adapter_message(name)
    root_stub = Path(hs.__file__).with_suffix(".pyi")
    if root_stub.is_file():
        for name in ("readiness", "rdma_readiness"):
            assert f"from . import {name} as {name}" not in root_stub.read_text()

    assert hs.schema.Time(time_ns=13).time_ns == 13
    assert hs.payload.schema.Time.name == "holoscan.schema.Time"

    schema_stub = Path(hs.schema.__file__).with_suffix(".pyi")
    if schema_stub.is_file():
        schema_text = schema_stub.read_text()
        for name in ("Image", "Imu"):
            assert f"from .{name.lower()} import {name}" not in schema_text

    for name in ("Image", "Imu"):
        assert name not in hs.schema.__all__
        assert name not in dir(hs.schema)
        assert "holoscan-sensor-io-python_libs" in missing_sensor_value_message(name)


if __name__ == "__main__":
    main()
