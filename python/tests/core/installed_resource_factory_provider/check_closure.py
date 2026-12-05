# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""An independently linked provider must use the selected installed Core and SDK libraries."""

import hashlib
import json
from pathlib import Path
import sys

import holoscan._core as core
import holoscan_resource_factory_provider as provider

prefix = Path(sys.argv[1]).resolve()
consumer = Path(sys.argv[2]).resolve()
core_path = Path(core.__file__).resolve()
provider_path = Path(provider.__file__).resolve()
assert core_path.is_relative_to(prefix), core_path
assert provider_path.is_relative_to(consumer), provider_path
paths = {core_path, provider_path}
for line in Path("/proc/self/maps").read_text().splitlines():
    name = line.split()[-1]
    if "/" not in name:
        continue
    path = Path(name)
    if path.name.startswith(("libholoscan", "libholomq")):
        path = path.resolve()
        assert path.is_relative_to(prefix), path
        paths.add(path)
assert any(path.name.startswith("libholoscan_core.") for path in paths)
assert provider.factory_registration_available
(consumer / "runtime-closure.json").write_text(json.dumps([
    {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    for path in sorted(paths)
], indent=2) + "\n")
