"""HTML and CSV parsing."""

from __future__ import annotations

import csv
import io

from bs4 import BeautifulSoup, Tag

from argus.errors import InvalidRequestError
from argus.ingestion.parsers.base import BlockKind, ParsedBlock, ParsedDocument
from argus.ingestion.parsers.text import decode

# Stripped before extraction. `script` and `style` are the obvious ones; `nav`,
# `header` and `footer` matter more than they look -- site chrome repeated on
# every page becomes hundreds of near-identical chunks that crowd out real
# content in the retrieval results.
_NOISE_TAGS = ("script", "style", "nav", "header", "footer", "noscript", "svg")
_HEADING_TAGS = ("h1", "h2", "h3", "h4", "h5", "h6")
_BLOCK_TAGS = ("p", "li", "td", "th", "pre", "blockquote", "dd", "dt")


class HtmlParser:
    """Extract readable prose from HTML, discarding chrome."""

    def parse(self, data: bytes, *, filename: str) -> ParsedDocument:
        """Parse ``data`` into heading-annotated blocks in document order."""
        content = decode(data, filename=filename)
        # lxml over html.parser: real-world HTML is malformed often enough that
        # the stricter parser silently drops content.
        soup = BeautifulSoup(content, "lxml")

        for tag_name in _NOISE_TAGS:
            for element in soup.find_all(tag_name):
                element.decompose()

        # Prefer the semantic content root when the document has one: it excludes
        # sidebars and related-links blocks that survive the noise-tag strip.
        root = soup.find("main") or soup.find("article") or soup.body or soup
        parsed = ParsedDocument(page_count=None)
        heading: str | None = None
        level: int | None = None

        elements = root.find_all([*_HEADING_TAGS, *_BLOCK_TAGS]) if isinstance(root, Tag) else []
        for element in elements:
            text = element.get_text(" ", strip=True)
            if not text:
                continue

            if element.name in _HEADING_TAGS:
                heading = text
                level = int(element.name[1])
                parsed.blocks.append(
                    ParsedBlock(
                        text=text,
                        kind=BlockKind.HEADING,
                        heading=text,
                        heading_level=level,
                    )
                )
                continue

            kind = {
                "li": BlockKind.LIST_ITEM,
                "td": BlockKind.TABLE_ROW,
                "th": BlockKind.TABLE_ROW,
                "pre": BlockKind.CODE,
            }.get(element.name or "", BlockKind.PARAGRAPH)
            parsed.blocks.append(
                ParsedBlock(text=text, kind=kind, heading=heading, heading_level=level)
            )

        if not parsed.blocks:
            parsed.warnings.append("no extractable text in HTML")
        return parsed


class CsvParser:
    """Turn tabular rows into retrievable sentences.

    A CSV row indexed verbatim (``"E00042,Engineering,84000"``) retrieves badly:
    it shares no vocabulary with the question someone would actually ask. Pairing
    each value with its column header gives the embedding something to match
    against, so a row becomes ``"employee_number: E00042 | department:
    Engineering | salary: 84000"``.
    """

    max_rows = 5000

    def parse(self, data: bytes, *, filename: str) -> ParsedDocument:
        """Parse ``data`` into one block per row, headers folded into the text."""
        content = decode(data, filename=filename)
        parsed = ParsedDocument(page_count=None)

        try:
            dialect = csv.Sniffer().sniff(content[:8192])
        except csv.Error:
            # Sniffing fails on single-column files and unusual quoting; comma is
            # the right guess and a wrong guess degrades rather than breaks.
            dialect = csv.excel

        try:
            reader = csv.reader(io.StringIO(content), dialect)
            rows = list(reader)
        except csv.Error as exc:
            raise InvalidRequestError(
                f"Could not read {filename} as CSV: {exc}",
                details={"filename": filename},
            ) from exc

        if not rows:
            parsed.warnings.append("CSV contained no rows")
            return parsed

        headers = [cell.strip() or f"column_{i + 1}" for i, cell in enumerate(rows[0])]
        body = rows[1:]
        if len(body) > self.max_rows:
            parsed.warnings.append(
                f"CSV truncated to the first {self.max_rows} rows of {len(body)}"
            )
            body = body[: self.max_rows]

        parsed.blocks.append(
            ParsedBlock(
                text=" | ".join(headers),
                kind=BlockKind.HEADING,
                heading=filename,
                heading_level=1,
            )
        )
        for row in body:
            pairs = [
                f"{headers[i] if i < len(headers) else f'column_{i + 1}'}: {value.strip()}"
                for i, value in enumerate(row)
                if value.strip()
            ]
            if pairs:
                parsed.blocks.append(
                    ParsedBlock(
                        text=" | ".join(pairs),
                        kind=BlockKind.TABLE_ROW,
                        heading=filename,
                        heading_level=1,
                    )
                )
        return parsed
