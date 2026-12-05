# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import sys
from pathlib import Path

import holoscan_bridge_provider as provider

import holoscan._core as core
import holoscan.rdma_readiness._rdma_readiness as rdma
import holoscan.readiness._readiness as readiness

prefix = Path(sys.argv[1]).resolve()
consumer_build = Path(sys.argv[2]).resolve()
modules = []
for module in (provider, core, readiness, rdma):
    path = Path(module.__file__).resolve()
    assert path.is_relative_to(consumer_build if module is provider else prefix), str(
        path
    )
    modules.append(
        {
            "module": module.__name__,
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    )
# Construction imports the adapters but does not bind or load the optional verbs backend.
registration = provider.registration()
resource = provider.rdma_resource()
mapped = []
for name in sorted(
    {
        line.split()[-1]
        for line in Path("/proc/self/maps").read_text().splitlines()
        if "/" in line
    }
):
    path = Path(name)
    assert not path.name.startswith("libibverbs"), str(path)
    if path.name.startswith(("libholoscan", "libholomq")):
        path = path.resolve()
        assert path.is_relative_to(prefix), str(path)
        mapped.append(
            {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        )
for name in ("libholoscan_core", "libholoscan_essential", "libholoscan_rdma_readiness"):
    assert any(Path(row["path"]).name.startswith(name + ".") for row in mapped), name
(consumer_build / "closure.json").write_text(
    json.dumps({"modules": modules, "mapped_sdk_libraries": mapped}, indent=2) + "\n"
)
