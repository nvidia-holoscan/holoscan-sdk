# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep compiled examples and displayed listings tied together, including failure cases."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main

sys.path.insert(0, str(Path(__file__).parents[1]))

from check_example_listings import check_listing  # noqa: E402


class ExampleListingsTest(TestCase):
    def test_indented_listing_matches_compiled_source_and_detects_drift(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "examples" / "hello.cpp"
            source.parent.mkdir()
            source.write_text("int main() {\n  return 0;\n}\n")
            page = root / "page.mdx"
            listing = (
                "    {/* example-source: examples/hello.cpp */}\n"
                "    ```cpp\n    int main() {\n      return 0;\n    }\n    ```\n"
            )
            page.write_text(listing)
            assert check_listing(page, root) == []
            page.write_text(listing.replace("return 0", "return 1"))
            assert "listing differs" in check_listing(page, root)[0]
            page.write_text(listing)
            source.write_text("int main() {}\n")
            assert "listing differs" in check_listing(page, root)[0]

    def test_missing_and_outside_sources_are_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            page = root / "page.mdx"
            page.write_text("{/* example-source: examples/missing.py */}\n```python\n```\n")
            assert "missing example" in check_listing(page, root)[0]
            page.write_text("{/* example-source: examples/../secret.py */}\n")
            assert "must stay under examples/" in check_listing(page, root)[0]

    def test_wrong_language_and_unclosed_fences_are_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "examples" / "hello.py"
            source.parent.mkdir()
            source.write_text("print('hello')\n")
            page = root / "page.mdx"
            page.write_text("{/* example-source: examples/hello.py */}\n```cpp\n```\n")
            assert "expected a python" in check_listing(page, root)[0]
            page.write_text("{/* example-source: examples/hello.py */}\n```python\n")
            assert "unclosed" in check_listing(page, root)[0]

    def test_excerpt_omits_license_and_rejects_missing_duplicate_or_reversed_markers(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "examples" / "hello.py"
            source.parent.mkdir()
            valid = "# license\n# [docs:begin hello]\nprint('hello')\n# [docs:end hello]\n"
            source.write_text(valid)
            page = root / "page.mdx"
            page.write_text(
                "{/* example-source: examples/hello.py#hello */}\n```python\nprint('hello')\n```\n"
            )
            assert check_listing(page, root) == []
            for malformed, message in (
                (valid.replace("# [docs:end hello]", ""), "needs exactly one begin/end pair"),
                (valid + "# [docs:begin hello]\n", "needs exactly one begin/end pair"),
                ("# [docs:end hello]\n# [docs:begin hello]\n", "reversed excerpt markers"),
            ):
                source.write_text(malformed)
                assert message in check_listing(page, root)[0]


if __name__ == "__main__":
    main()
