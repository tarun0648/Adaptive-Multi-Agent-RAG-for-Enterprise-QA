"""Plain text and Markdown parsing.

Markdown is parsed structurally rather than rendered: ATX headings become real
headings, fenced code blocks stay intact, and list markers are preserved. Running
it through an HTML renderer first would throw away exactly the structure the
chunker wants.
"""

from __future__ import annotations

import re

from argus.ingestion.parsers.base import BlockKind, ParsedBlock, ParsedDocument

_ATX_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*#*$")
_SETEXT_H1 = re.compile(r"^=+\s*$")
_SETEXT_H2 = re.compile(r"^-{2,}\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")
_BULLET = re.compile(r"^\s*([-*+]|\d+[.)])\s+\S")


# Tried in order. latin-1 is last and deliberate: it maps every possible byte to
# a character, so decoding never fails once it is reached. That is the right
# product behaviour -- rejecting a document because its encoding was not declared
# is worse than indexing it with a few mangled characters -- but it means the
# caller has to be told when a lossy fallback was used rather than being allowed
# to assume the text is clean.
ENCODINGS = ("utf-8", "utf-8-sig", "cp1252", "latin-1")
LOSSLESS_ENCODINGS = frozenset({"utf-8", "utf-8-sig"})


def decode_with_encoding(data: bytes) -> tuple[str, str]:
    """Decode bytes, returning the text and the encoding that worked."""
    for encoding in ENCODINGS:
        try:
            return data.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    # Unreachable: latin-1 accepts every byte. Kept as a guard in case the
    # encoding list is ever reordered or trimmed.
    return data.decode("utf-8", errors="replace"), "utf-8-replace"


def decode(data: bytes, *, filename: str) -> str:
    """Decode bytes as text, tolerating the encodings real files arrive in."""
    text, _encoding = decode_with_encoding(data)
    return text


def encoding_warning(encoding: str, filename: str) -> str | None:
    """A warning when the text was decoded with a lossy fallback."""
    if encoding in LOSSLESS_ENCODINGS:
        return None
    return (
        f"{filename}: not valid UTF-8; decoded as {encoding}, "
        "which may have altered some characters"
    )


class TextParser:
    """Plain text: blank-line-separated paragraphs, no structure claimed."""

    def parse(self, data: bytes, *, filename: str) -> ParsedDocument:
        """Split ``data`` into paragraphs on blank lines."""
        content, encoding = decode_with_encoding(data)
        parsed = ParsedDocument(page_count=None)
        warning = encoding_warning(encoding, filename)
        if warning:
            parsed.warnings.append(warning)
        for chunk in re.split(r"\n\s*\n", content):
            text = " ".join(line.strip() for line in chunk.splitlines()).strip()
            if text:
                parsed.blocks.append(ParsedBlock(text=text, kind=BlockKind.PARAGRAPH))
        if not parsed.blocks:
            parsed.warnings.append("file contained no text")
        return parsed


class MarkdownParser:
    """Markdown, parsed for structure rather than rendered."""

    def parse(self, data: bytes, *, filename: str) -> ParsedDocument:
        """Parse ``data`` into headings, paragraphs, list items and code blocks."""
        content, encoding = decode_with_encoding(data)
        parsed = ParsedDocument(page_count=None)
        warning = encoding_warning(encoding, filename)
        if warning:
            parsed.warnings.append(warning)
        heading: str | None = None
        level: int | None = None
        paragraph: list[str] = []
        fence: list[str] | None = None

        def flush() -> None:
            if not paragraph:
                return
            text = " ".join(paragraph).strip()
            paragraph.clear()
            if text:
                parsed.blocks.append(
                    ParsedBlock(
                        text=text,
                        kind=BlockKind.PARAGRAPH,
                        heading=heading,
                        heading_level=level,
                    )
                )

        lines = content.splitlines()
        for index, line in enumerate(lines):
            if _FENCE.match(line):
                if fence is None:
                    flush()
                    fence = []
                else:
                    parsed.blocks.append(
                        ParsedBlock(
                            text="\n".join(fence),
                            kind=BlockKind.CODE,
                            heading=heading,
                            heading_level=level,
                        )
                    )
                    fence = None
                continue
            if fence is not None:
                fence.append(line)
                continue

            atx = _ATX_HEADING.match(line)
            if atx:
                flush()
                heading, level = atx.group(2).strip(), len(atx.group(1))
                parsed.blocks.append(
                    ParsedBlock(
                        text=heading,
                        kind=BlockKind.HEADING,
                        heading=heading,
                        heading_level=level,
                    )
                )
                continue

            # Setext headings: the underline belongs to the line above, which has
            # already been buffered.
            if paragraph and (_SETEXT_H1.match(line) or _SETEXT_H2.match(line)):
                heading = " ".join(paragraph).strip()
                level = 1 if _SETEXT_H1.match(line) else 2
                paragraph.clear()
                parsed.blocks.append(
                    ParsedBlock(
                        text=heading,
                        kind=BlockKind.HEADING,
                        heading=heading,
                        heading_level=level,
                    )
                )
                continue

            if not line.strip():
                flush()
                continue

            if _BULLET.match(line):
                flush()
                parsed.blocks.append(
                    ParsedBlock(
                        text=line.strip(),
                        kind=BlockKind.LIST_ITEM,
                        heading=heading,
                        heading_level=level,
                    )
                )
                continue

            paragraph.append(line.strip())
            _ = index

        flush()
        if fence is not None and fence:
            parsed.warnings.append("unterminated code fence at end of file")
            parsed.blocks.append(
                ParsedBlock(text="\n".join(fence), kind=BlockKind.CODE, heading=heading)
            )
        if not parsed.blocks:
            parsed.warnings.append("file contained no text")
        return parsed
