# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check bundled readiness ownership, lazy imports and typing in an installed Core wheel."""

import argparse
import importlib
import importlib.metadata
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--import-order", choices=("direct", "attribute", "from"), required=True)
    parser.add_argument("--module", choices=("readiness", "rdma_readiness"), default="readiness")
    args = parser.parse_args()
    name = args.module
    hs = importlib.import_module("holoscan")
    assert name in dir(hs)
    assert f"holoscan.{name}" not in sys.modules
    assert f"holoscan.{name}._{name}" not in sys.modules
    assert "libibverbs.so" not in Path("/proc/self/maps").read_text()
    if args.import_order == "direct":
        first = importlib.import_module(f"holoscan.{name}")
    elif args.import_order == "attribute":
        first = getattr(hs, name)
    elif name == "readiness":
        from holoscan import readiness as first  # noqa: PLC0415 - Check the from-import entry path.
    else:
        from holoscan import rdma_readiness as first  # noqa: PLC0415 - Test from-import.
    package = importlib.import_module(f"holoscan.{name}")
    native = importlib.import_module(f"holoscan.{name}._{name}")
    assert first is getattr(hs, name) is package
    assert package.__spec__.name == f"holoscan.{name}"
    assert native.__spec__.name == f"holoscan.{name}._{name}"
    assert "libibverbs.so" not in Path("/proc/self/maps").read_text()
    assert not hasattr(native, "_rdma_test_bridge_v1")
    assert f"holoscan_{name}" not in sys.modules
    exported = "bind_fd" if name == "readiness" else "RDMACompletionBinding"
    assert getattr(package, exported) is getattr(native, exported)
    assert getattr(package, exported).__module__ == f"holoscan.{name}"

    core = importlib.metadata.distribution("holoscan-core-cu13")
    owned = {str(path) for path in core.files}
    root = Path(hs.__file__).parent.resolve()
    assert Path(package.__file__).parent.resolve() == root / name
    assert Path(core.locate_file("holoscan")).resolve() == root
    for file in ("__init__.py", "__init__.pyi", f"_{name}.abi3.so", f"_{name}.pyi", "py.typed"):
        assert f"holoscan/{name}/{file}" in owned, file
        assert (root / name / file).is_file(), file
    for retired in (
        "holoscan-readiness",
        "holoscan-readiness-cu13",
        "holoscan-rdma-readiness",
        "holoscan-rdma-readiness-cu13",
    ):
        try:
            importlib.metadata.distribution(retired)
        except importlib.metadata.PackageNotFoundError:
            pass
        else:
            raise AssertionError(f"Core-only qualification found retired distribution: {retired}")
    library = "essential" if name == "readiness" else "rdma_readiness"
    library_name = f"libholoscan_{library}.so.5"
    assert f"holoscan/lib/{library_name}" in owned
    mapped = {
        Path(fields[5]).resolve()
        for line in Path("/proc/self/maps").read_text().splitlines()
        if len(fields := line.split(maxsplit=5)) == 6
        and Path(fields[5]).name.startswith(f"libholoscan_{library}.so")
    }
    assert mapped == {(root / "lib" / library_name).resolve()}, mapped

    with hs.RunBindings() as bindings:
        bindings.close()
    if name == "readiness":
        assert package.FDReadinessOptions().hangup is package.FDHangupPolicy.READABLE
    else:
        package.RDMACompletionBinding(acknowledgement_batch_size=2)
    print(f"Core wheel bundled readiness smoke passed: {root / name}")


if __name__ == "__main__":
    main()
