"""Format parsers, selected by MIME type.

A registry rather than a chain of ``if`` statements: the supported formats are
also what the upload endpoint validates against and what the tests enumerate, so
there is one list rather than three that can disagree.
"""

from __future__ import annotations

from argus.errors import InvalidRequestError
from argus.ingestion.parsers.base import BlockKind, ParsedBlock, ParsedDocument, Parser
from argus.ingestion.parsers.markup import CsvParser, HtmlParser
from argus.ingestion.parsers.office import DocxParser
from argus.ingestion.parsers.pdf import PdfParser
from argus.ingestion.parsers.text import MarkdownParser, TextParser

DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"

PARSERS: dict[str, Parser] = {
    "application/pdf": PdfParser(),
    DOCX_MIME: DocxParser(),
    "text/plain": TextParser(),
    "text/markdown": MarkdownParser(),
    "text/x-markdown": MarkdownParser(),
    "text/html": HtmlParser(),
    "text/csv": CsvParser(),
}

# Fallback for uploads whose declared MIME type is generic or wrong, which is
# routine: browsers send application/octet-stream for anything they do not
# recognise, and .md is frequently reported as text/plain.
EXTENSIONS: dict[str, str] = {
    ".pdf": "application/pdf",
    ".docx": DOCX_MIME,
    ".txt": "text/plain",
    ".text": "text/plain",
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".html": "text/html",
    ".htm": "text/html",
    ".csv": "text/csv",
}

__all__ = [
    "DOCX_MIME",
    "EXTENSIONS",
    "PARSERS",
    "BlockKind",
    "CsvParser",
    "DocxParser",
    "HtmlParser",
    "MarkdownParser",
    "ParsedBlock",
    "ParsedDocument",
    "Parser",
    "PdfParser",
    "TextParser",
    "parse_document",
    "resolve_mime_type",
]


def resolve_mime_type(filename: str, declared: str | None = None) -> str:
    """Decide which parser a file needs.

    The extension wins over the declared type. Clients lie about MIME types
    constantly -- ``application/octet-stream`` for a PDF, ``text/plain`` for
    Markdown -- and the filename is the more reliable signal in practice. Note
    this is a *parser selection* decision, not a security control: Phase 10 adds
    content sniffing for upload validation.

    Raises:
        InvalidRequestError: if neither signal names a supported format.
    """
    suffix = filename[filename.rfind(".") :].lower() if "." in filename else ""
    if suffix in EXTENSIONS:
        return EXTENSIONS[suffix]
    if declared and declared.split(";")[0].strip() in PARSERS:
        return declared.split(";")[0].strip()
    raise InvalidRequestError(
        f"Unsupported file type for {filename!r}.",
        details={
            "filename": filename,
            "declared_mime_type": declared,
            "supported": sorted(EXTENSIONS),
        },
    )


def parse_document(data: bytes, *, filename: str, mime_type: str) -> ParsedDocument:
    """Parse ``data`` with the parser registered for ``mime_type``.

    Raises:
        InvalidRequestError: if no parser handles the type, or parsing fails.
    """
    parser = PARSERS.get(mime_type)
    if parser is None:
        raise InvalidRequestError(
            f"No parser for MIME type {mime_type!r}.",
            details={"mime_type": mime_type, "supported": sorted(PARSERS)},
        )
    return parser.parse(data, filename=filename)
