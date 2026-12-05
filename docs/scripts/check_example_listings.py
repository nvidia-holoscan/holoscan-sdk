#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check marked MDX listings and excerpts against SDK example sources compiled by CTest."""

import argparse
import re
import sys
from pathlib import Path

MARKER = re.compile(r"^( *)\{/\* example-source: (\S+) \*/\}$")
LANGUAGES = {".cpp": "cpp", ".py": "python"}


def check_listing(page: Path, sdk_root: Path) -> list[str]:
    """Return drift, missing-source, and malformed-listing diagnostics for one page."""
    errors = []
    lines = page.read_text().splitlines()
    for index, line in enumerate(lines):
        if "{/* example-source:" not in line:
            continue
        context = f"{page}:{index + 1}"
        marker = MARKER.fullmatch(line)
        if marker is None:
            errors.append(f"{context}: malformed example-source marker")
            continue
        indent, relative = marker.groups()
        relative, _, region = relative.partition("#")
        source = (sdk_root / relative).resolve()
        if not source.is_relative_to((sdk_root / "examples").resolve()):
            errors.append(f"{context}: source must stay under examples/: {relative}")
            continue
        if not source.is_file():
            errors.append(f"{context}: missing example source: {relative}")
            continue
        language = LANGUAGES.get(source.suffix)
        if language is None or lines[index + 1 : index + 2] != [f"{indent}```{language}"]:
            errors.append(f"{context}: expected a {language or 'supported'} code fence")
            continue
        end = next((i for i in range(index + 2, len(lines)) if lines[i] == f"{indent}```"), None)
        if end is None:
            errors.append(f"{context}: unclosed example listing")
            continue
        body = lines[index + 2 : end]
        if any(text and not text.startswith(indent) for text in body):
            errors.append(f"{context}: inconsistent listing indentation")
            continue
        actual = "\n".join(text[len(indent) :] if text else "" for text in body)
        expected = source.read_text().rstrip("\n")
        if region:
            prefix = "//" if source.suffix == ".cpp" else "#"
            begin, finish = (f"{prefix} [docs:{kind} {region}]" for kind in ("begin", "end"))
            source_lines = expected.splitlines()
            if source_lines.count(begin) != 1 or source_lines.count(finish) != 1:
                errors.append(f"{context}: excerpt {region!r} needs exactly one begin/end pair")
                continue
            start, stop = source_lines.index(begin), source_lines.index(finish)
            if start >= stop:
                errors.append(f"{context}: reversed excerpt markers: {region}")
                continue
            expected = "\n".join(source_lines[start + 1 : stop]).strip("\n")
        if actual != expected:
            target = f"{relative}#{region}" if region else relative
            errors.append(f"{context}: listing differs from {target}; copy the source listing")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--sdk-root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    docs = args.docs_root.resolve()
    errors = []
    for page in sorted(docs.rglob("*.mdx")):
        if "fern" not in page.relative_to(docs).parts:
            errors.extend(check_listing(page, args.sdk_root.resolve()))
    for error in errors:
        print(error, file=sys.stderr)
    if not errors:
        print("Example listings and excerpts match their SDK sources.")
    return bool(errors)


if __name__ == "__main__":
    raise SystemExit(main())
