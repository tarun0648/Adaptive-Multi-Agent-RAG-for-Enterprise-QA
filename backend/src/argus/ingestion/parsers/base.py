"""Types every parser produces.

Parsers emit a flat sequence of :class:`ParsedBlock`, each carrying the page it
came from and the heading it sits under. That structure is the whole point: a
citation that says "page 20, Leave Entitlement" can be checked by a human, and
one that says "chunk 47" cannot. Everything downstream -- chunking, indexing,
the citations in Phase 5 -- depends on parsers preserving it faithfully.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Protocol

from pydantic import BaseModel, Field


class BlockKind(StrEnum):
    """What a block of text is, structurally.

    The chunker treats these differently: it will split between paragraphs
    freely, is reluctant to split inside one, and never wants to orphan a heading
    from the text it introduces.
    """

    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST_ITEM = "list_item"
    TABLE_ROW = "table_row"
    CODE = "code"


class ParsedBlock(BaseModel):
    """One structural unit of a document."""

    text: str
    kind: BlockKind = BlockKind.PARAGRAPH
    # 1-based, matching what a reader sees printed on the page. None for formats
    # with no pagination (Markdown, HTML, CSV) -- honest absence rather than a
    # misleading 1.
    page_number: int | None = None
    # The nearest preceding heading, carried down so a chunk knows its section
    # without the chunker having to reconstruct document order.
    heading: str | None = None
    heading_level: int | None = None


class ParsedDocument(BaseModel):
    """The full result of parsing one file."""

    blocks: list[ParsedBlock] = Field(default_factory=list)
    page_count: int | None = None
    # Anything the parser noticed but could not act on: an empty page, an
    # unextractable image, a malformed row. Surfaced on the document row so a
    # user can tell "we indexed this" from "we indexed most of this".
    warnings: list[str] = Field(default_factory=list)

    @property
    def text(self) -> str:
        """All block text joined, for hashing and golden-file comparison."""
        return "\n\n".join(block.text for block in self.blocks)


class Parser(Protocol):
    """What every format parser implements."""

    def parse(self, data: bytes, *, filename: str) -> ParsedDocument:
        """Extract structured blocks from raw file bytes."""
        ...
