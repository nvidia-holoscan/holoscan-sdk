# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Record the installed SDK, independent native instantiations, and actual mapped libraries."""

import hashlib
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

import holoscan._core as core
import holoscan.readiness._readiness as readiness
import installed_provider_a as provider_a
import installed_provider_b as provider_b

prefix = Path(sys.argv[1]).resolve()
consumer = Path(sys.argv[2]).resolve()
fixture = Path(__file__).resolve().parent


def local_definitions(text, fragment):
    """Select actual defined function/storage symbols with noninterposable ELF visibility."""
    rows = []
    pattern = r"\s*\d+:\s+([0-9a-fA-F]+)\s+(\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(.+)"
    for line in text.splitlines():
        match = re.fullmatch(pattern, line)
        if match is None:
            continue
        value, size, kind, binding, visibility, section, name = match.groups()
        if (
            fragment in name
            and section.isdecimal()
            and kind in {"FUNC", "OBJECT"}
            and (binding == "LOCAL" or visibility == "HIDDEN")
        ):
            rows.append(
                {
                    "raw": line,
                    "value": value,
                    "size": int(size),
                    "type": kind,
                    "binding": binding,
                    "visibility": visibility,
                    "section": section,
                    "name": name,
                }
            )
    return rows


def record(path):
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


modules = []
for module in (core, readiness, provider_a, provider_b):
    path = Path(module.__file__).resolve()
    assert path.is_relative_to(prefix if module in (core, readiness) else consumer), path
    modules.append({"module": module.__name__, **record(path)})

mapped_paths = {
    Path(line.split()[-1]).resolve()
    for line in Path("/proc/self/maps").read_text().splitlines()
    if "/" in line and not line.endswith(" (deleted)")
}
for row in modules:
    assert Path(row["path"]) in mapped_paths, row
mapped_sdk = []
for path in sorted(mapped_paths):
    if path.name.startswith(("libholoscan", "libholomq")):
        assert path.is_relative_to(prefix), path
        mapped_sdk.append(record(path))
for stem in ("libholoscan_core.", "libholoscan_essential."):
    assert any(Path(row["path"]).name.startswith(stem) for row in mapped_sdk), stem

symbols = []
for row in modules[2:]:
    result = subprocess.run(
        ["nm", "-a", "-C", row["path"]], capture_output=True, text=True, timeout=15, check=True
    )
    output = consumer / f"{row['module']}-symbols.txt"
    output.write_text(result.stdout)
    # Both actual hidden extensions instantiate the same ODR types independently; the behavior
    # tests separately compare distinct declaration addresses and the same native recipe values.
    required = (
        "ResourceFactoryStorageModel<installed_two_dso::Device>",
        "ConditionResourceStorage<installed_two_dso::Device,",
        "FDReadinessBinding::declare<installed_two_dso::Device>",
    )
    elf = subprocess.run(
        ["readelf", "--syms", "--wide", "--demangle", row["path"]],
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    elf_output = consumer / f"{row['module']}-readelf.txt"
    elf_output.write_text(elf.stdout)
    definitions = {name: local_definitions(elf.stdout, name) for name in required}
    for name, matches in definitions.items():
        assert matches, (row["module"], name, "no defined LOCAL/HIDDEN function/storage symbol")
    symbols.append(
        {
            "module": row["module"],
            "definitions": definitions,
            "nm_audit": record(output),
            "readelf_audit": record(elf_output),
        }
    )

commands = json.loads((consumer / "compile_commands.json").read_text())
provider_commands = [row for row in commands if Path(row["file"]).name in {"provider_a.cpp", "provider_b.cpp"}]
assert len(provider_commands) == 2, provider_commands
for row in provider_commands:
    argv = row.get("arguments") or shlex.split(row["command"])
    includes = []
    for index, word in enumerate(argv):
        if word in {"-isystem", "-I"}:
            includes.append(Path(argv[index + 1]).resolve())
        elif word.startswith("-I"):
            includes.append(Path(word[2:]).resolve())
    assert prefix / "include" in includes, includes
    for path in includes:
        # Installed SDK and fixture-local includes are allowed; an SDK source/build fallback is not.
        if "/holoscan-sdk" in str(path) or "candidate2658-build" in str(path):
            assert path.is_relative_to(prefix) or path.is_relative_to(consumer) or path == fixture, path
    row["resolved_include_paths"] = [str(path) for path in includes]

imports = (consumer / "imported-sdk-roots.txt").read_text().splitlines()
assert len(imports) == 2, imports
for line in imports:
    path = Path(line.split("=", 1)[1]).resolve()
    assert path.is_relative_to(prefix), line
    assert path in mapped_paths, line

(consumer / "closure.json").write_text(
    json.dumps(
        {
            "modules": modules,
            "mapped_sdk_libraries": mapped_sdk,
            "independent_instantiations": symbols,
            "provider_compile_commands": provider_commands,
            "imported_targets": imports,
        },
        indent=2,
    )
    + "\n"
)
