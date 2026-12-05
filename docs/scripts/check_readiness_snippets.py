# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check annotated readiness guide excerpts against their compiled example sources."""

import re
from pathlib import Path


def main():
    sdk = Path(__file__).resolve().parents[2]
    pattern = re.compile(
        r"\{/\* snippet-source: (examples/external_readiness/[\w./]+) \*/\}\s*"
        r"```(?:cpp|python)\n(.*?)\n```",
        re.DOTALL,
    )
    count = 0
    for name in ("external_readiness.mdx", "configuring_applications.mdx"):
        document = (sdk / "docs" / name).read_text()
        snippets = pattern.findall(document)
        assert len(snippets) == document.count("snippet-source:"), f"invalid marker in {name}"
        for source, excerpt in snippets:
            path = (sdk / source).resolve()
            assert path.is_relative_to(sdk / "examples" / "external_readiness"), source
            expected = " ".join(excerpt.split())
            actual = " ".join(path.read_text().split())
            assert expected in actual, f"{name}: excerpt drifted from {source}"
            count += 1
    assert count == 4, f"expected four checked readiness excerpts, found {count}"
    print(f"Readiness documentation: {count} excerpts match compiled example sources")


if __name__ == "__main__":
    main()
