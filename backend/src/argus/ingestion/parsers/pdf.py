"""PDF parsing.

**pypdf, not pdfplumber.** Both were on the table and the tradeoff is real:

* ``pdfplumber`` exposes per-character coordinates and font sizes, which makes
  heading detection and multi-column reflow genuinely better. It is also built on
  pdfminer.six and is roughly an order of magnitude slower.
* ``pypdf`` is pure Python, actively maintained, and fast enough that ingesting a
  40-page policy document is not something you wait for.

The corpus this system is built for -- HR policies, handbooks, product docs --
is overwhelmingly single-column prose, which is the case where the extra fidelity
buys least. Speed matters more than it looks here: Phase 8's retrieval sweep
re-ingests the corpus once per chunking configuration, so parser cost is
multiplied by the size of the sweep.

**The honest limitation:** on multi-column layouts and table-heavy PDFs, pypdf
interleaves columns and flattens tables into unusable rows. Documents like that
would need pdfplumber (or a layout model), and the parser registry makes swapping
the backend a one-module change. This is recorded in ADR 0007.

Heading detection is heuristic -- pypdf gives text, not font sizes -- so it keys
on the shapes real policy documents actually use: numbered sections, short
all-caps or title-case lines with no terminal punctuation.
"""

from __future__ import annotations

import io
import re

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from argus.errors import InvalidRequestError
from argus.ingestion.parsers.base import BlockKind, ParsedBlock, ParsedDocument

# "1.", "1.2", "3.4.5 Scope", "Section 4", "Appendix B"
_NUMBERED_HEADING = re.compile(r"^\s*(\d+(\.\d+)*\.?|Section\s+\d+|Appendix\s+[A-Z])\s+\S")
# Bullets seen in real policy PDFs: ASCII dashes, bullet, en dash, and
# lettered/numbered list markers.
_BULLET = re.compile("^\\s*([-*\u2022\u2013]|\\(?[a-z0-9]{1,3}[.)])\\s+")
_SENTENCE_END = re.compile(r"[.!?:;,]$")
_MAX_HEADING_WORDS = 14
# How many lines at each end of a page are candidates for being furniture, and
# what fraction of pages a line must appear on to count as such.
_FURNITURE_LINES = 3
_FURNITURE_PAGE_FRACTION = 0.5

# A line ending in one of these is a wrapped sentence, not a heading. PDF text
# extraction breaks paragraphs at the rendered line width, so a fragment like
# "22 of Form 499R-2/W-2PR), unless the substance of the" is short, has no
# terminal punctuation, and otherwise looks exactly like a heading -- and being
# wrong here is expensive, because the heading is prepended to the chunk before
# embedding and shown in the citation.
_CONTINUATION_SOURCE = (
    "a an the and or but of in on at to for with from by as is are was were be been "
    "that this these those which who whom whose if when while than then into onto "
    "upon per not no nor so such over under between during"
)
_CONTINUATION_WORDS = frozenset(_CONTINUATION_SOURCE.split(" "))


def looks_like_heading(line: str) -> tuple[bool, int]:
    """Guess whether a line is a heading, and at what level.

    Returns ``(is_heading, level)``. Heuristic by necessity: pypdf reports text,
    not font size, so the only signals available are shape and punctuation.
    """
    stripped = line.strip()
    if not stripped or len(stripped.split()) > _MAX_HEADING_WORDS:
        return False, 0
    if _SENTENCE_END.search(stripped):
        # Real headings almost never end in a full stop or a comma.
        return False, 0
    if _BULLET.match(stripped):
        return False, 0
    if stripped.split()[-1].lower().strip(",;:") in _CONTINUATION_WORDS:
        return False, 0

    match = _NUMBERED_HEADING.match(stripped)
    if match:
        # "3.4.5" is deeper than "3". Level follows the numbering depth.
        dotted = match.group(1).rstrip(".")
        level = dotted.count(".") + 1 if dotted[0].isdigit() else 1
        return True, min(level, 6)

    letters = [c for c in stripped if c.isalpha()]
    if letters and all(c.isupper() for c in letters):
        return True, 1
    if stripped.istitle() and len(stripped.split()) >= 2:
        return True, 2
    return False, 0


def find_repeated_furniture(pages: list[str], *, min_pages: int = 4) -> set[str]:
    """Lines that appear near the top or bottom of most pages.

    Running headers and footers -- "Publication 15 (2026)", "Page 20 of 59",
    draft watermarks, confidentiality notices -- repeat on every page of a real
    document. Indexed verbatim they become hundreds of near-identical chunks
    that compete with actual content: on the corpus this was built against, a
    furniture chunk was the *top* retrieval result for a question about per diem
    rates, ahead of the page that answered it.

    Detection is positional and frequency-based rather than pattern-based, so it
    generalises past the specific boilerplate of any one publisher. Only the
    first and last few lines of each page are considered, so a sentence that
    happens to recur in the body is not mistaken for a header.
    """
    if len(pages) < min_pages:
        return set()

    counts: dict[str, int] = {}
    for page in pages:
        lines = [line.strip() for line in page.splitlines() if line.strip()]
        for line in {*lines[:_FURNITURE_LINES], *lines[-_FURNITURE_LINES:]}:
            counts[line] = counts.get(line, 0) + 1

    threshold = max(min_pages, int(len(pages) * _FURNITURE_PAGE_FRACTION))
    return {line for line, count in counts.items() if count >= threshold}


def strip_page_numbers(line: str) -> str:
    """Normalise a line so "Page 3 of 59" and "Page 20 of 59" compare equal."""
    return re.sub(r"\d+", "#", line)


class PdfParser:
    """Extract page-numbered, heading-annotated blocks from a PDF."""

    def parse(self, data: bytes, *, filename: str) -> ParsedDocument:
        """Parse ``data`` into blocks, one page at a time.

        Raises:
            InvalidRequestError: if the file is not a readable PDF.
        """
        try:
            reader = PdfReader(io.BytesIO(data))
        except (PdfReadError, ValueError, OSError) as exc:
            raise InvalidRequestError(
                f"Could not read {filename} as a PDF: {exc}",
                details={"filename": filename},
            ) from exc

        if reader.is_encrypted:
            # Try the empty password, which unlocks the common "owner password
            # only" case where the file is readable but flagged as protected.
            try:
                reader.decrypt("")
            except Exception as exc:  # pypdf raises several unrelated types here
                raise InvalidRequestError(
                    f"{filename} is encrypted and cannot be read.",
                    details={"filename": filename, "reason": str(exc)},
                ) from exc

        document = ParsedDocument(page_count=len(reader.pages))
        current_heading: str | None = None
        current_level: int | None = None

        raw_pages: list[str] = []
        for index, page in enumerate(reader.pages, start=1):
            try:
                raw_pages.append(page.extract_text() or "")
            except Exception as exc:  # noqa: BLE001 - malformed pages raise varied errors
                document.warnings.append(f"page {index}: extraction failed ({exc})")
                raw_pages.append("")

        # Two passes: the first finds what repeats, the second parses without it.
        # Single-pass parsing cannot know a line is a running header until it has
        # seen the rest of the document.
        normalised = [
            "\n".join(strip_page_numbers(line) for line in text.splitlines()) for text in raw_pages
        ]
        furniture = find_repeated_furniture(normalised)
        if furniture:
            document.warnings.append(f"removed {len(furniture)} repeated header/footer lines")

        for index, raw in enumerate(raw_pages, start=1):
            if not raw.strip():
                # Usually a scanned image. Recorded rather than skipped silently,
                # so "we indexed this" is distinguishable from "we indexed most
                # of this". OCR is out of scope.
                document.warnings.append(f"page {index}: no extractable text")
                continue

            # Guard against an over-eager detector. A document whose pages are
            # genuinely near-identical would otherwise have every line
            # classified as furniture and the whole page silently dropped --
            # losing content is far worse than keeping some boilerplate.
            page_furniture = furniture
            surviving = [
                line
                for line in raw.splitlines()
                if line.strip() and strip_page_numbers(line.strip()) not in furniture
            ]
            if not surviving:
                page_furniture = set()
                document.warnings.append(
                    f"page {index}: furniture removal would have emptied the page; kept as is"
                )

            for block, heading, level in self._blocks_for_page(
                raw, index, current_heading, current_level, page_furniture
            ):
                current_heading, current_level = heading, level
                document.blocks.append(block)

        return document

    def _blocks_for_page(
        self,
        raw: str,
        page_number: int,
        heading: str | None,
        level: int | None,
        furniture: set[str],
    ) -> list[tuple[ParsedBlock, str | None, int | None]]:
        """Group a page's lines into blocks, tracking the current heading."""
        results: list[tuple[ParsedBlock, str | None, int | None]] = []
        paragraph: list[str] = []

        def flush() -> None:
            if not paragraph:
                return
            text = " ".join(paragraph).strip()
            paragraph.clear()
            if text:
                results.append(
                    (
                        ParsedBlock(
                            text=text,
                            kind=BlockKind.PARAGRAPH,
                            page_number=page_number,
                            heading=heading,
                            heading_level=level,
                        ),
                        heading,
                        level,
                    )
                )

        for line in raw.splitlines():
            stripped = line.strip()
            if not stripped:
                flush()
                continue
            if strip_page_numbers(stripped) in furniture:
                # A running header or footer. Dropped rather than indexed: it
                # carries no information and repeats on every page.
                flush()
                continue

            is_heading, heading_level = looks_like_heading(stripped)
            if is_heading:
                flush()
                heading, level = stripped, heading_level
                results.append(
                    (
                        ParsedBlock(
                            text=stripped,
                            kind=BlockKind.HEADING,
                            page_number=page_number,
                            heading=stripped,
                            heading_level=heading_level,
                        ),
                        heading,
                        level,
                    )
                )
                continue

            if _BULLET.match(stripped):
                flush()
                results.append(
                    (
                        ParsedBlock(
                            text=stripped,
                            kind=BlockKind.LIST_ITEM,
                            page_number=page_number,
                            heading=heading,
                            heading_level=level,
                        ),
                        heading,
                        level,
                    )
                )
                continue

            paragraph.append(stripped)

        flush()
        return results
