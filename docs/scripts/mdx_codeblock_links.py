#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read literal Fern CodeBlock link maps without evaluating JavaScript."""

import json
import re
from dataclasses import dataclass


class CodeBlockLinkError(ValueError):
    def __init__(self, line: int, message: str):
        self.line = line
        super().__init__(message)


@dataclass(frozen=True)
class CodeBlockLinks:
    start: int
    end: int
    line: int
    links: dict[str, str]


def mask_code(text: str) -> str:
    """Mask examples/comments while preserving source offsets and line numbers."""
    result = []
    fence = None
    for line in text.splitlines(keepends=True):
        marker = re.match(r"[ \t]*(`{3,}|~{3,})", line)
        hidden = fence is not None or marker is not None
        if marker:
            token = marker[1]
            if fence is None:
                fence = token
            elif (
                token[0] == fence[0]
                and len(token) >= len(fence)
                and not line[marker.end() :].strip()
            ):
                fence = None
        result.append(re.sub(r"[^\r\n]", " ", line) if hidden else line)
    masked = "".join(result)
    return re.sub(
        r"\{/\*.*?\*/\}|<!--.*?-->|(`+)[^\n]*?\1",
        lambda match: re.sub(r"[^\r\n]", " ", match[0]),
        masked,
        flags=re.DOTALL,
    )


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate CodeBlock link key: {key}")
        result[key] = value
    return result


def codeblock_link_maps(text: str) -> list[CodeBlockLinks]:
    """Return JSON object spans in links={{...}}; reject unsupported expressions."""
    masked = mask_code(text)
    decoder = json.JSONDecoder(object_pairs_hook=_unique_object)
    maps = []
    for tag in re.finditer(r"<CodeBlock\b", masked):
        # Find the tag end outside strings and JSX expressions. In particular,
        # a template token containing '>' must not terminate the tag early.
        quote = None
        escaped = False
        depth = 0
        end = len(masked)
        attributes = []
        for cursor in range(tag.end(), len(masked)):
            character = masked[cursor]
            if quote:
                if escaped:
                    escaped = False
                elif character == "\\":
                    escaped = True
                elif character == quote:
                    quote = None
            elif character in "\"'":
                quote = character
            elif character == "{":
                depth += 1
            elif character == "}":
                depth -= 1
            elif character == ">" and depth == 0:
                end = cursor
                break
            elif (
                depth == 0
                and character == "l"
                and masked[cursor - 1].isspace()
                and (attribute := re.match(r"links\s*=\s*", masked[cursor:]))
            ):
                attributes.append(cursor + attribute.end())
        if not attributes:
            continue
        offset = attributes[0]
        line = text.count("\n", 0, offset) + 1
        if end == len(masked):
            raise CodeBlockLinkError(line, "unterminated CodeBlock opening tag")
        if len(attributes) != 1:
            raise CodeBlockLinkError(line, "duplicate CodeBlock links attribute")
        try:
            if masked[offset : offset + 1] != "{":
                raise ValueError("expected links={{...}}")
            start = offset + 1
            while start < end and masked[start].isspace():
                start += 1
            links, length = decoder.raw_decode(text[start:end])
            stop = start + length
            if not masked[stop:end].lstrip().startswith("}"):
                raise ValueError("expected a literal JSON link map")
            if not isinstance(links, dict) or any(
                not isinstance(key, str) or not isinstance(value, str) or not value
                for key, value in links.items()
            ):
                raise ValueError("link maps require string tokens and nonempty string targets")
        except ValueError as error:
            raise CodeBlockLinkError(line, f"unsupported CodeBlock links: {error}") from error
        maps.append(CodeBlockLinks(start, stop, line, links))
    return maps
