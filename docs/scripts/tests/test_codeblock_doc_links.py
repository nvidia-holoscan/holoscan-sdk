# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check generated link maps before and after 5.0 archive assembly."""

import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

from check_doc_links import check  # noqa: E402
from fix_archive_links import version_site_links  # noqa: E402
from mdx_codeblock_links import CodeBlockLinkError, codeblock_link_maps  # noqa: E402

SITE = "/holoscan/sdk-user-guide"


def block(links):
    return (
        "<CodeBlock links={" + json.dumps(links) + "}>\n```cpp\nError value;\n```\n</CodeBlock>\n"
    )


def project(root):
    fern = root / "fern"
    cpp = fern / "generated/cpp/holoscan"
    (cpp / "functions").mkdir(parents=True)
    (fern / "docs.yml").write_text("title: SDK documentation\n")
    (fern / "index.yml").write_text(
        "navigation:\n  - page: Guide\n    path: ../guide.mdx\n    slug: guide\n"
        "  - folder: ./generated/cpp/holoscan\n    title: API\n"
        "    slug: api-reference/holoscan\n"
    )
    (root / "guide.mdx").write_text("Guide.\n")
    (cpp / "Error.mdx").write_text("## Error\n")
    (cpp / "functions/set_log_level.mdx").write_text("## Usage\n")
    return fern, cpp


class CodeBlockDocLinksTest(TestCase):
    def test_literal_maps_preserve_offsets_and_ignore_examples(self):
        text = (
            "```mdx\n<CodeBlock links={dynamic} />\n```\n"
            "{/* <CodeBlock links={dynamic} /> */}\n"
            "`<CodeBlock links={dynamic} />`\n"
            '<CodeBlock title="links=example" />\n'
            '<CodeBlock title="T > U" links={{"T<U>": "../error#value"}} />\n'
        )
        maps = codeblock_link_maps(text)
        assert len(maps) == 1
        assert maps[0].links == {"T<U>": "../error#value"}
        assert json.loads(text[maps[0].start : maps[0].end]) == maps[0].links

    def test_unsupported_maps_fail_without_evaluating_javascript(self):
        for attribute in (
            "links={dynamic}",
            'links={{"T": getTarget()}}',
            'links={{"T": "one", "T": "two"}}',
            'links={{"T": 42}}',
            'links={{"T": "one"}} links={{"U": "two"}}',
        ):
            with self.subTest(attribute=attribute):
                try:
                    codeblock_link_maps("\n<CodeBlock " + attribute + " />")
                except CodeBlockLinkError as error:
                    observed_line = error.line
                else:
                    raise AssertionError("Unsupported map accepted")
                assert observed_line == 2

    def test_explicit_generated_heading_ids_reserve_duplicate_slugs(self):
        for marker in ("[#resourcetype]", r"\[#resourcetype]"):
            with self.subTest(marker=marker), TemporaryDirectory() as directory:
                root = Path(directory)
                fern, cpp = project(root)
                source = cpp / "Error.mdx"
                source.write_text(
                    "## Methods\n### resource_type "
                    + marker
                    + "\n"
                    + block({"ResourceType": "#resourcetype-1"})
                    + "## Types\n### ResourceType\n"
                    + block({"method": "#resourcetype", "type": "#resourcetype-1"})
                    + "### Other name [#custom-id]\n"
                    + block({"custom": "#custom-id"})
                )
                assert check(root, fern, require_generated=True) == []
                source.write_text(source.read_text() + block({"bad": "#custom-id-1"}))
                findings = check(root, fern, require_generated=True)
                assert len(findings) == 1
                assert "missing anchor 'custom-id-1'" in findings[0].message

    def test_generated_maps_use_actual_routes_relative_links_and_anchors(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fern, cpp = project(root)
            source = cpp / "Error.mdx"
            source.write_text(
                "## Error\n"
                + block(
                    {
                        "Error": "#error",
                        "set_log_level": "functions/setloglevel#usage",
                    }
                )
            )
            assert check(root, fern, require_generated=True) == []
            for target, message in (
                ("functions/set_log_level", "no such page"),
                ("functions/setloglevel#missing", "missing anchor"),
                ("functions/missing", "no such page"),
                ("../../../outside", "leaves this guide version"),
            ):
                source.write_text("## Error\n" + block({"token": target}))
                findings = check(root, fern, require_generated=True)
                assert len(findings) == 1
                assert message in findings[0].message

    def test_authored_maps_are_checked_and_fenced_examples_are_ignored(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fern, _ = project(root)
            guide = root / "guide.mdx"
            guide.write_text(block({"Error": SITE + "/api-reference/holoscan/error"}))
            assert check(root, fern, require_generated=True) == []
            guide.write_text(block({"Error": SITE + "/api-reference/holoscan/missing"}))
            assert "no such page" in check(root, fern, require_generated=True)[0].message
            guide.write_text("````mdx\n" + block({"Error": "missing"}) + "````\n")
            assert check(root, fern, require_generated=True) == []

    def test_source_only_allows_absent_api_but_release_requires_it(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fern, cpp = project(root)
            shutil.rmtree(cpp)
            (root / "guide.mdx").write_text(
                block(
                    {
                        "Error": SITE + "/api-reference/holoscan/error",
                    }
                )
            )
            assert check(root, fern) == []
            with self.assertRaisesRegex(ValueError, "no MDX pages"):  # noqa: PT027
                check(root, fern, require_generated=True)

    def test_explicit_generated_slug_and_malformed_map_diagnostic(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fern, cpp = project(root)
            (cpp / "Error.mdx").write_text(
                "---\nslug: python/api-reference/holoscan/Error\n---\n## Error\n"
                + block({"Error": "#error"})
            )
            (root / "guide.mdx").write_text(
                block(
                    {
                        "Error": SITE + "/python/api-reference/holoscan/Error#error",
                    }
                )
            )
            assert check(root, fern, require_generated=True) == []
            (root / "guide.mdx").write_text("<CodeBlock links={dynamic} />")
            findings = check(root, fern, require_generated=True)
            assert len(findings) == 1
            assert "unsupported CodeBlock links" in findings[0].message
            assert findings[0].line == 1
            with self.assertRaisesRegex(CodeBlockLinkError, "unterminated"):  # noqa: PT027
                codeblock_link_maps('<CodeBlock links={{"T": "#error"}}')

    def test_codeblock_redirect_sources_match_markdown_validation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fern, _ = project(root)
            config = fern / "docs.yml"
            config.write_text(
                "title: SDK documentation\nredirects:\n"
                "  - source: " + SITE + "/old\n"
                "    destination: " + SITE + "/guide\n"
                "  - source: /outside\n"
                "    destination: " + SITE + "/guide\n"
            )
            guide = root / "guide.mdx"
            guide.write_text(block({"old": SITE + "/old#not-an-anchor"}))
            assert check(root, fern, require_generated=True) == []
            guide.write_text(block({"outside": "/outside"}))
            findings = check(root, fern, require_generated=True)
            assert len(findings) == 1
            assert "leaves this guide version" in findings[0].message
            guide.write_text(block({"old": SITE + "/old"}))
            config.write_text("title: SDK documentation\n")
            findings = check(root, fern, require_generated=True)
            assert len(findings) == 1
            assert "no such page" in findings[0].message

    def test_generated_python_maps_resolve_source_files_and_explicit_anchors(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fern, cpp = project(root)
            package = cpp / "index.mdx"
            package.write_text(
                "---\nslug: python/api-reference/holoscan\n---\n"
                '<Anchor id="holoscan-Operator">Operator</Anchor>\n'
            )
            module = cpp / "Error.mdx"
            module.write_text(
                "---\nslug: python/api-reference/holoscan/errors\n---\n"
                + block({"holoscan.Operator": "./index.mdx#holoscan-Operator"})
            )
            assert check(root, fern, require_generated=True) == []
            for target, message in (
                ("./index.mdx#missing", "missing anchor"),
                ("./missing.mdx#holoscan-Operator", "no such page"),
            ):
                module.write_text(block({"holoscan.Operator": target}))
                findings = check(root, fern, require_generated=True)
                assert len(findings) == 1
                assert message in findings[0].message

    def test_protocol_relative_sdk_urls_are_checked_and_archived(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fern, _ = project(root)
            target = "//docs.nvidia.com" + SITE + "/guide"
            guide = root / "guide.mdx"
            guide.write_text(block({"guide": target}))
            assert check(root, fern, require_generated=True) == []
            guide.write_text(block({"bad": target + "#missing"}))
            assert "missing anchor" in check(root, fern, require_generated=True)[0].message
            guide.write_text(block({"bad": target + "-missing"}))
            assert "no such page" in check(root, fern, require_generated=True)[0].message
            guide.write_text("Guide.\n")
            archive = fern / "v5.0"
            archive.mkdir()
            shutil.copytree(fern / "generated", archive / "generated")
            (archive / "index.yml").write_text(
                (fern / "index.yml").read_text().replace("../guide.mdx", "./guide.mdx")
            )
            archived_page = archive / "guide.mdx"
            links = {
                "current": target,
                "external": "//example.org" + SITE + "/guide",
                "lookalike": "//docs.nvidia.com.example.org" + SITE + "/guide",
                "other docs": "//docs.nvidia.com/other-guide/page",
                "already archived": "//docs.nvidia.com" + SITE + "/5-0/guide",
            }
            archived_page.write_text(block(links))
            findings = check(root, fern, require_generated=True)
            assert len(findings) == 1
            assert "leaves this guide version" in findings[0].message
            before = archived_page.read_text()
            assert version_site_links(archive, "v5.0", write=False) == (1, 1)
            assert archived_page.read_text() == before
            assert version_site_links(archive, "v5.0") == (1, 1)
            expected = links | {"current": SITE + "/5-0/guide"}
            assert codeblock_link_maps(archived_page.read_text())[0].links == expected
            assert check(root, fern, require_generated=True) == []
            assert version_site_links(archive, "v5.0", write=False) == (0, 0)
            archived_page.write_text(
                block(
                    {
                        "wrong version": "//docs.nvidia.com" + SITE + "/5-1/guide",
                    }
                )
            )
            assert (
                "leaves this guide version" in check(root, fern, require_generated=True)[0].message
            )

    def test_same_snapshot_validates_as_current_and_as_5_0_archive(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fern, cpp = project(root)
            (cpp / "Error.mdx").write_text(
                "## Error\n"
                + block(
                    {
                        "absolute": SITE + "/api-reference/holoscan/functions/setloglevel#usage",
                        "public": "https://docs.nvidia.com"
                        + SITE
                        + "/api-reference/holoscan/error#error",
                        "relative": "functions/setloglevel#usage",
                    }
                )
            )
            assert check(root, fern, require_generated=True) == []
            archive = fern / "v5.0"
            archive.mkdir()
            shutil.copytree(fern / "generated", archive / "generated")
            (archive / "guide.mdx").write_text("5.0 guide.\n")
            (archive / "index.yml").write_text(
                (fern / "index.yml").read_text().replace("../guide.mdx", "./guide.mdx")
            )
            findings = check(root, fern, require_generated=True)
            assert sum("leaves this guide version" in item.message for item in findings) == 2
            before = (archive / "generated/cpp/holoscan/Error.mdx").read_text()
            assert version_site_links(archive, "v5.0", write=False) == (1, 2)
            assert (archive / "generated/cpp/holoscan/Error.mdx").read_text() == before
            assert version_site_links(archive, "v5.0") == (1, 2)
            assert check(root, fern, require_generated=True) == []
            assert version_site_links(archive, "v5.0", write=False) == (0, 0)
            archived_page = archive / "generated/cpp/holoscan/Error.mdx"
            archived_page.write_text(block({"wrong version": SITE + "/5-1/guide"}))
            assert (
                "leaves this guide version" in check(root, fern, require_generated=True)[0].message
            )


if __name__ == "__main__":
    main()
