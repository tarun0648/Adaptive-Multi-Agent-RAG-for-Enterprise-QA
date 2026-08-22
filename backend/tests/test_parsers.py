"""Golden-file tests for every format parser.

A golden file pins the *entire* structured output -- every block's text, kind,
page number and heading -- rather than asserting a handful of properties. That
matters for parsers specifically: a change to heading detection or paragraph
joining does not break an assertion about "does it find the leave policy", it
quietly changes which text lands in which chunk, which changes retrieval, which
changes every number in Phase 8. A golden file makes that visible in a diff.

Regenerate deliberately, and read the diff, with::

    pytest tests/test_parsers.py --update-golden
"""

from __future__ import annotations

import json
import pathlib

import pytest

from argus.errors import InvalidRequestError
from argus.ingestion.parsers import DOCX_MIME, ParsedDocument, parse_document, resolve_mime_type
from tests.fixtures.documents import (
    CSV,
    HTML,
    MARKDOWN,
    PAGE_20_HEADING,
    PAGE_20_MARKER,
    PLAIN_TEXT,
    build_docx,
    build_pdf,
)

GOLDEN_DIR = pathlib.Path(__file__).parent / "fixtures" / "golden"


def _serialise(document: ParsedDocument) -> dict[str, object]:
    return {
        "page_count": document.page_count,
        "warnings": document.warnings,
        "blocks": [
            {
                "text": block.text,
                "kind": block.kind.value,
                "page_number": block.page_number,
                "heading": block.heading,
                "heading_level": block.heading_level,
            }
            for block in document.blocks
        ],
    }


def assert_golden(name: str, document: ParsedDocument, *, update: bool) -> None:
    """Compare a parse against its golden file, or rewrite it."""
    path = GOLDEN_DIR / f"{name}.json"
    actual = _serialise(document)
    if update or not path.exists():
        GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(actual, indent=2, ensure_ascii=False) + "\n")
        if not update:
            pytest.fail(f"Golden file {path.name} did not exist; it has been written. Review it.")
        return
    expected = json.loads(path.read_text())
    assert actual == expected, (
        f"Parser output changed for {name}. If this is intended, rerun with "
        f"--update-golden and review the diff -- parser changes move text between "
        f"chunks and therefore move every retrieval metric."
    )


@pytest.fixture
def update_golden(request) -> bool:
    return bool(request.config.getoption("--update-golden"))


class TestGoldenFiles:
    def test_pdf(self, update_golden):
        parsed = parse_document(build_pdf(), filename="fixture.pdf", mime_type="application/pdf")
        assert_golden("pdf", parsed, update=update_golden)

    def test_docx(self, update_golden):
        parsed = parse_document(build_docx(), filename="fixture.docx", mime_type=DOCX_MIME)
        assert_golden("docx", parsed, update=update_golden)

    def test_markdown(self, update_golden):
        parsed = parse_document(MARKDOWN.encode(), filename="fixture.md", mime_type="text/markdown")
        assert_golden("markdown", parsed, update=update_golden)

    def test_html(self, update_golden):
        parsed = parse_document(HTML.encode(), filename="fixture.html", mime_type="text/html")
        assert_golden("html", parsed, update=update_golden)

    def test_csv(self, update_golden):
        parsed = parse_document(CSV.encode(), filename="fixture.csv", mime_type="text/csv")
        assert_golden("csv", parsed, update=update_golden)

    def test_plain_text(self, update_golden):
        parsed = parse_document(PLAIN_TEXT.encode(), filename="fixture.txt", mime_type="text/plain")
        assert_golden("text", parsed, update=update_golden)


class TestPdfStructure:
    @pytest.fixture(scope="class")
    def parsed(self):
        return parse_document(build_pdf(), filename="fixture.pdf", mime_type="application/pdf")

    def test_page_count(self, parsed):
        assert parsed.page_count == 35

    def test_page_numbers_are_one_based_and_complete(self, parsed):
        pages = {block.page_number for block in parsed.blocks}
        assert min(pages) == 1
        assert max(pages) == 35

    def test_the_marker_is_attributed_to_page_20(self, parsed):
        # The property every citation depends on. Off-by-one here would make
        # every page citation in the product subtly wrong.
        marker = next(b for b in parsed.blocks if PAGE_20_MARKER[:40] in b.text)
        assert marker.page_number == 20

    def test_headings_are_detected_and_carried_down(self, parsed):
        marker = next(b for b in parsed.blocks if PAGE_20_MARKER[:40] in b.text)
        assert marker.heading == PAGE_20_HEADING


class TestDocxStructure:
    @pytest.fixture(scope="class")
    def parsed(self):
        return parse_document(build_docx(), filename="fixture.docx", mime_type=DOCX_MIME)

    def test_headings_come_from_styles_not_guesswork(self, parsed):
        headings = [b.text for b in parsed.blocks if b.kind.value == "heading"]
        assert headings == ["Expense Policy", "Approval Limits"]

    def test_page_numbers_are_absent_rather_than_invented(self, parsed):
        # Word does not store pagination; it is computed at render time. Claiming
        # page 1 for everything would put a false citation in front of a user.
        assert parsed.page_count is None
        assert all(block.page_number is None for block in parsed.blocks)

    def test_list_items_are_marked(self, parsed):
        assert any(b.kind.value == "list_item" for b in parsed.blocks)

    def test_table_rows_are_flattened(self, parsed):
        rows = [b.text for b in parsed.blocks if b.kind.value == "table_row"]
        assert "Travel | 1200" in rows


class TestMarkdownStructure:
    @pytest.fixture(scope="class")
    def parsed(self):
        return parse_document(MARKDOWN.encode(), filename="f.md", mime_type="text/markdown")

    def test_atx_and_setext_headings_both_work(self, parsed):
        headings = [b.text for b in parsed.blocks if b.kind.value == "heading"]
        assert "Leave Policy" in headings
        assert "Annual Leave" in headings
        assert "Setext Heading" in headings

    def test_code_fence_is_preserved_whole(self, parsed):
        code = next(b for b in parsed.blocks if b.kind.value == "code")
        assert "def accrual" in code.text
        assert "return months * 2.08" in code.text

    def test_heading_level_reflects_depth(self, parsed):
        levels = {b.text: b.heading_level for b in parsed.blocks if b.kind.value == "heading"}
        assert levels["Leave Policy"] == 1
        assert levels["Annual Leave"] == 2


class TestHtmlStructure:
    @pytest.fixture(scope="class")
    def parsed(self):
        return parse_document(HTML.encode(), filename="f.html", mime_type="text/html")

    def test_chrome_is_discarded(self, parsed):
        # Nav and footer repeat on every page of a site and would otherwise
        # produce hundreds of near-identical chunks crowding out real content.
        text = parsed.text
        assert "Home | Policies | Contact" not in text
        assert "Copyright 2026" not in text
        assert "tracking" not in text

    def test_content_survives(self, parsed):
        assert "All laptops must be encrypted." in parsed.text
        assert "Minimum twelve characters." in parsed.text


class TestCsvStructure:
    @pytest.fixture(scope="class")
    def parsed(self):
        return parse_document(CSV.encode(), filename="staff.csv", mime_type="text/csv")

    def test_rows_carry_their_column_names(self, parsed):
        # "E00001,Engineering,London,25" shares no vocabulary with any question a
        # person would ask. Folding the headers in gives the embedding something
        # to match.
        row = next(b for b in parsed.blocks if "E00001" in b.text)
        assert "employee_number: E00001" in row.text
        assert "department: Engineering" in row.text


class TestMimeResolution:
    @pytest.mark.parametrize(
        ("filename", "declared", "expected"),
        [
            ("a.pdf", None, "application/pdf"),
            ("a.PDF", None, "application/pdf"),
            # Browsers send octet-stream for anything they do not recognise, and
            # .md is routinely reported as text/plain. The extension wins.
            ("a.pdf", "application/octet-stream", "application/pdf"),
            ("notes.md", "text/plain", "text/markdown"),
            ("a.htm", None, "text/html"),
            ("data.csv", None, "text/csv"),
        ],
    )
    def test_resolution(self, filename, declared, expected):
        assert resolve_mime_type(filename, declared) == expected

    def test_declared_type_is_used_when_there_is_no_extension(self):
        assert resolve_mime_type("attachment", "text/plain") == "text/plain"

    @pytest.mark.parametrize("filename", ["a.exe", "a.zip", "archive.tar.gz", "noextension"])
    def test_unsupported_types_are_rejected(self, filename):
        with pytest.raises(InvalidRequestError):
            resolve_mime_type(filename, None)


class TestMalformedInput:
    def test_a_non_pdf_is_rejected_clearly(self):
        with pytest.raises(InvalidRequestError, match="PDF"):
            parse_document(b"this is not a pdf", filename="x.pdf", mime_type="application/pdf")

    def test_a_non_docx_is_rejected_clearly(self):
        with pytest.raises(InvalidRequestError, match="DOCX"):
            parse_document(b"not a zip archive", filename="x.docx", mime_type=DOCX_MIME)

    def test_truncated_pdf_is_rejected(self):
        with pytest.raises(InvalidRequestError):
            parse_document(build_pdf()[:200], filename="x.pdf", mime_type="application/pdf")

    def test_unknown_mime_type_is_rejected(self):
        with pytest.raises(InvalidRequestError, match="No parser"):
            parse_document(b"x", filename="x.bin", mime_type="application/x-unknown")

    def test_non_utf8_bytes_are_decoded_with_a_warning_not_rejected(self):
        # latin-1 is the final fallback and accepts every byte, so decoding never
        # fails. Rejecting a document because its encoding was not declared is
        # worse than indexing it slightly imperfectly -- but the caller is told.
        parsed = parse_document(
            "Café costs £5".encode("cp1252"), filename="x.txt", mime_type="text/plain"
        )
        assert parsed.blocks
        assert any("not valid UTF-8" in w for w in parsed.warnings)

    def test_clean_utf8_produces_no_encoding_warning(self):
        parsed = parse_document("Café costs £5".encode(), filename="x.txt", mime_type="text/plain")
        assert not parsed.warnings
        assert "Café costs £5" in parsed.text

    def test_empty_text_file_produces_a_warning_not_a_crash(self):
        parsed = parse_document(b"   \n\n  ", filename="x.txt", mime_type="text/plain")
        assert parsed.blocks == []
        assert parsed.warnings


class TestRepeatedFurniture:
    """Running headers and footers are detected and dropped.

    Not a cosmetic concern. On the real corpus this project benchmarks against,
    a boilerplate chunk ("Page 20 of 59 ... MUST be removed before printing")
    was the **top** retrieval result for a question about per diem rates, ahead
    of the page that actually answered it. Repeated on 59 pages, furniture
    becomes dozens of near-identical chunks competing with real content.
    """

    def test_lines_on_most_pages_are_furniture(self):
        from argus.ingestion.parsers.pdf import find_repeated_furniture

        pages = [f"CONFIDENTIAL DRAFT\nreal content {i}\nPage # of 10" for i in range(10)]
        furniture = find_repeated_furniture(pages)
        assert "CONFIDENTIAL DRAFT" in furniture
        assert "Page # of 10" in furniture

    def test_body_text_is_not_furniture(self):
        from argus.ingestion.parsers.pdf import find_repeated_furniture

        pages = [f"Header\nunique body {i}\nFooter" for i in range(10)]
        assert "unique body 3" not in find_repeated_furniture(pages)

    def test_a_short_document_keeps_everything(self):
        # With two pages, "appears on most pages" is not evidence of anything.
        from argus.ingestion.parsers.pdf import find_repeated_furniture

        assert find_repeated_furniture(["Header\nbody", "Header\nbody"]) == set()

    def test_page_numbers_are_normalised_before_comparison(self):
        # "Page 3 of 59" and "Page 20 of 59" are the same header with a counter
        # in it; comparing them literally would find no repetition at all.
        from argus.ingestion.parsers.pdf import strip_page_numbers

        assert strip_page_numbers("Page 3 of 59") == strip_page_numbers("Page 20 of 59")

    def test_only_the_edges_of_a_page_are_considered(self):
        from argus.ingestion.parsers.pdf import find_repeated_furniture

        # A sentence repeated deep in the body of every page is not a header.
        pages = [f"Top {i}\na\nb\nc\nboilerplate sentence\nd\ne\nf\nBottom {i}" for i in range(10)]
        assert "boilerplate sentence" not in find_repeated_furniture(pages)


class TestHeadingHeuristic:
    """Wrapped sentence fragments must not be mistaken for headings.

    PDF extraction breaks paragraphs at the rendered line width, so a fragment
    like "22 of Form 499R-2/W-2PR), unless the substance of the" is short, has no
    terminal punctuation, and otherwise looks exactly like a heading. Getting it
    wrong is expensive: the heading is prepended to the chunk before embedding
    and is shown to the user in the citation. This exact string was produced by
    the real corpus.
    """

    @pytest.mark.parametrize(
        "line",
        [
            "22 of Form 499R -2/W-2PR), unless the substance of the",
            "the value of meals is not taxable income to the",
            "an employee who submitted a form in any year before",
            "payments are subject to withholding under",
        ],
    )
    def test_a_line_ending_in_a_continuation_word_is_not_a_heading(self, line):
        from argus.ingestion.parsers.pdf import looks_like_heading

        assert looks_like_heading(line)[0] is False

    @pytest.mark.parametrize(
        ("line", "level"),
        [
            ("5.3 Commuting Allowance", 2),
            ("3 Annual Leave", 1),
            ("Section 4 Expenses", 1),
            ("ANNUAL LEAVE ENTITLEMENT", 1),
            ("Monthly Deposit Schedule", 2),
        ],
    )
    def test_real_headings_are_still_detected(self, line, level):
        from argus.ingestion.parsers.pdf import looks_like_heading

        detected, detected_level = looks_like_heading(line)
        assert detected is True
        assert detected_level == level

    @pytest.mark.parametrize(
        "line",
        [
            "Employees accrue twenty-five days of annual leave per year.",
            "- a bullet point",
            "",
            "   ",
        ],
    )
    def test_body_text_is_not_a_heading(self, line):
        from argus.ingestion.parsers.pdf import looks_like_heading

        assert looks_like_heading(line)[0] is False
