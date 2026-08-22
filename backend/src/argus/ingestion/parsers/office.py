"""DOCX parsing."""

from __future__ import annotations

import io
from zipfile import BadZipFile

from docx import Document as DocxDocument
from docx.opc.exceptions import PackageNotFoundError

from argus.errors import InvalidRequestError
from argus.ingestion.parsers.base import BlockKind, ParsedBlock, ParsedDocument


class DocxParser:
    """Extract heading-annotated blocks from a Word document.

    DOCX carries real structure -- paragraph styles name headings explicitly --
    so unlike the PDF parser this one does not have to guess. Page numbers are
    genuinely absent: pagination in Word is computed at render time by the layout
    engine and is not stored in the file, so ``page_number`` stays ``None`` rather
    than being invented. Citations from DOCX sources cite the section instead.
    """

    def parse(self, data: bytes, *, filename: str) -> ParsedDocument:
        """Parse ``data`` into blocks.

        Raises:
            InvalidRequestError: if the file is not a readable DOCX package.
        """
        try:
            document = DocxDocument(io.BytesIO(data))
        # A DOCX is a zip archive, so non-DOCX input surfaces as BadZipFile --
        # which is not an OSError and escaped the original handler, turning a
        # bad upload into a 500 instead of a 400.
        except (PackageNotFoundError, BadZipFile, ValueError, KeyError, OSError) as exc:
            raise InvalidRequestError(
                f"Could not read {filename} as a DOCX document: {exc}",
                details={"filename": filename},
            ) from exc

        parsed = ParsedDocument(page_count=None)
        heading: str | None = None
        level: int | None = None

        for paragraph in document.paragraphs:
            text = paragraph.text.strip()
            if not text:
                continue
            style = (paragraph.style.name or "") if paragraph.style else ""

            if style.startswith("Heading"):
                heading = text
                level = _heading_level(style)
                parsed.blocks.append(
                    ParsedBlock(
                        text=text,
                        kind=BlockKind.HEADING,
                        heading=text,
                        heading_level=level,
                    )
                )
                continue

            kind = BlockKind.LIST_ITEM if "List" in style else BlockKind.PARAGRAPH
            parsed.blocks.append(
                ParsedBlock(text=text, kind=kind, heading=heading, heading_level=level)
            )

        for table_index, table in enumerate(document.tables, start=1):
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells]
                if not any(cells):
                    continue
                # Flattened to a pipe-delimited row. Crude, and honest about it:
                # preserving real table semantics needs a different chunking
                # strategy than prose, which is out of scope here.
                parsed.blocks.append(
                    ParsedBlock(
                        text=" | ".join(cells),
                        kind=BlockKind.TABLE_ROW,
                        heading=heading or f"Table {table_index}",
                        heading_level=level,
                    )
                )

        if not parsed.blocks:
            parsed.warnings.append("document contained no extractable text")
        return parsed


def _heading_level(style_name: str) -> int:
    """Map a Word style name ("Heading 2") to a numeric level."""
    tail = style_name.replace("Heading", "").strip()
    return int(tail) if tail.isdigit() else 1
