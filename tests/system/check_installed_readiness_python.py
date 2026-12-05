# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the shipped example provider against only its selected installed SDK."""

import importlib
import json
import sys
from pathlib import Path

package, helper, prefix = (Path(value).resolve() for value in sys.argv[1:4])
shared = sys.argv[4].lower() in ("1", "on", "true")
sys.path[:0] = [str(helper), str(package)]
modules = {}
for name, root in (
    ("holoscan._core", package),
    ("holoscan.readiness._readiness", package),
    ("readiness_demo_native", helper),
):
    module = importlib.import_module(name)
    location = Path(module.__file__).resolve()
    if not location.is_relative_to(root):
        raise AssertionError(f"{name} came from {location}, outside {root}")
    modules[name] = str(location)

mapped = set()
for line in Path("/proc/self/maps").read_text().splitlines():
    fields = line.split()
    if len(fields) < 6 or not fields[-1].startswith("/"):
        continue
    path = Path(fields[-1]).resolve()
    if path.name.startswith(("libholoscan", "libholomq", "libiceoryx2")):
        if not path.is_relative_to(prefix):
            raise AssertionError(f"SDK dependency escaped the selected prefix: {path}")
        mapped.add(str(path))
if shared:
    for stem in ("libholoscan_core.so", "libholoscan_essential.so"):
        if not any(Path(path).name.startswith(stem) for path in mapped):
            raise AssertionError(f"Missing shared SDK mapping: {stem}")
print(json.dumps({"modules": modules, "mapped_sdk_libraries": sorted(mapped)}, indent=2))
