# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the Make depfile grammar used by the shader build tool."""

# CTest runs these standard-library tests directly, without a pytest dependency.
# ruff: noqa: PT009, PT027

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

_compiler_path = Path(__file__).resolve().parents[1] / "cmake/holoviz_shader_compiler.py"
_compiler_spec = importlib.util.spec_from_file_location("holoviz_shader_compiler", _compiler_path)
assert _compiler_spec is not None
assert _compiler_spec.loader is not None
compiler = importlib.util.module_from_spec(_compiler_spec)
sys.modules[_compiler_spec.name] = compiler
_compiler_spec.loader.exec_module(compiler)


class ReadDepfileSourcesTest(unittest.TestCase):
    def read_sources(self, text: str) -> list[str]:
        with tempfile.TemporaryDirectory() as directory:
            depfile = Path(directory) / "shader.d"
            depfile.write_bytes(text.encode("utf-8"))
            return compiler._read_depfile_sources(str(depfile))

    def test_windows_slang_rule_excludes_escaped_drive_target(self):
        # Slang 2026.14 emits this escaping on Windows, including the target's drive colon.
        text = (
            r"C\:\\build\ output\\vertex_main.vertex.spv: "
            r"C\:\\src\\shader.slang C\:\\src\\shader_interface.hpp "
            r"C\:\\include\\holoviz\\shader_interop.hpp"
            "\n"
        )
        self.assertEqual(
            self.read_sources(text),
            [
                r"C:\src\shader.slang",
                r"C:\src\shader_interface.hpp",
                r"C:\include\holoviz\shader_interop.hpp",
            ],
        )

    def test_linux_rule_preserves_the_three_shader_inputs(self):
        text = (
            "/build/vertex_main.vertex.spv: /src/imgui/shader.slang "
            "/src/imgui/shader_interface.hpp /include/holoviz/shader_interop.hpp\n"
        )
        self.assertEqual(
            self.read_sources(text),
            [
                "/src/imgui/shader.slang",
                "/src/imgui/shader_interface.hpp",
                "/include/holoviz/shader_interop.hpp",
            ],
        )

    def test_escaped_colon_and_space_are_part_of_each_path(self):
        self.assertEqual(
            self.read_sources(r"out: /src/shader\ source.slang /src/interface\:shared.hpp"),
            ["/src/shader source.slang", "/src/interface:shared.hpp"],
        )

    def test_make_dollars_and_escaped_hashes_are_literal_path_characters(self):
        self.assertEqual(
            self.read_sources(r"out: /src/shader$$name.slang /src/interface\#shared.hpp"),
            ["/src/shader$name.slang", "/src/interface#shared.hpp"],
        )

    def test_escaped_backslash_does_not_escape_the_following_separator(self):
        self.assertEqual(
            self.read_sources(r"out: /src/backslash\\ /src/two\ words.hpp"),
            ["/src/backslash\\", "/src/two words.hpp"],
        )

    def test_continuations_and_tabs_separate_prerequisites(self):
        text = "out: /src/one.hpp \\\r\n\t/src/two\\ words.hpp \\\n /src/three.hpp\n"
        self.assertEqual(
            self.read_sources(text),
            ["/src/one.hpp", "/src/two words.hpp", "/src/three.hpp"],
        )

    def test_escaped_drive_colon_alone_is_not_a_rule(self):
        with self.assertRaisesRegex(compiler.ShaderCompilerError, "without a rule"):
            self.read_sources(r"C\:\\out\\shader.spv /src/shader.slang")

    def test_truncated_escape_is_rejected(self):
        with self.assertRaisesRegex(compiler.ShaderCompilerError, "unterminated escape"):
            self.read_sources("out: /src/shader\\")


class FormatDepfileTest(unittest.TestCase):
    def test_windows_target_and_sources_use_make_escapes(self):
        self.assertEqual(
            compiler._format_depfile(
                r"C:\build output\shader.hpp", {r"C:\src\shader source.slang"}
            ),
            r"C\:\\build\ output\\shader.hpp: C\:\\src\\shader\ source.slang" "\n",
        )

    def test_literal_dollars_and_hashes_are_quoted_for_make(self):
        self.assertEqual(
            compiler._format_depfile(
                "out", {"/src/shader$name.slang", "/src/interface#shared.hpp"}
            ),
            r"out: /src/interface\#shared.hpp /src/shader$$name.slang" "\n",
        )

    def test_posix_colons_backslashes_and_spaces_use_make_escapes(self):
        self.assertEqual(
            compiler._format_depfile(
                "/build/shader.hpp",
                {"/src/input file.slang", r"/src/literal\name.hpp", "/src/path:name.hpp"},
            ),
            r"/build/shader.hpp: /src/input\ file.slang /src/literal\\name.hpp /src/path\:name.hpp"
            "\n",
        )


if __name__ == "__main__":
    unittest.main()
