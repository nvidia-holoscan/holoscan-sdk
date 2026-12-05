# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Noninstalled drivers for two test-only symbols in the actual loaded Core module."""

import ctypes
import functools
import importlib


@functools.cache
def _loaded_core():
    core = importlib.import_module("holoscan._core")
    # Keep both owners alive. PyDLL preserves the GIL on entry; the retirement wait releases
    # it only inside C++. Never search a global symbol namespace or load a second registry DSO.
    return core, ctypes.PyDLL(core.__file__)


def mark_native_entry_closed():
    """Close only native Python entry, leaving run admission open in this subprocess."""
    _, library = _loaded_core()
    mark = library.holoscan_python_test_mark_native_entry_closed_v1
    mark.argtypes = []
    mark.restype = ctypes.c_int
    if mark() != 1:
        raise RuntimeError("Native-entry test seam rejected the inherited process")


def wait_for_existing_retirements(seconds):
    """Wait for existing cleanup and its production notifier; never create or drain an owner."""
    seconds = float(seconds)
    if not 0 <= seconds <= ((1 << 63) - 1) / 1_000_000_000:
        raise ValueError("Retirement timeout must be finite, nonnegative, and representable")
    timeout_ns = min(int(seconds * 1_000_000_000), (1 << 63) - 1)
    _, library = _loaded_core()
    wait = library.holoscan_python_test_wait_existing_retirements_v1
    wait.argtypes = [ctypes.c_int64]
    wait.restype = ctypes.c_int
    result = wait(timeout_ns)
    if result < 0:
        raise RuntimeError("Retirement test seam rejected the inherited process or timeout")
    return bool(result)
