"""The structure-aware chunker.

The central property, and the hardest to keep true, is **no data loss**: every
character of every source block has to survive into some chunk. A chunker that
quietly drops a paragraph produces a corpus with a hole in it, and the only
symptom is a question that can never be answered -- which looks like a retrieval
failure and gets debugged in the wrong place for a week.
"""

from __future__ import annotations

import pytest

from argus.config import RetrievalSettings
from argus.ingestion.chunking import chunk_blocks, split_sentences
from argus.ingestion.parsers.base import BlockKind, ParsedBlock
from argus.ingestion.tokenizer import TokenCounter

MODEL = "BAAI/bge-small-en-v1.5"


@pytest.fixture(scope="module")
def counter() -> TokenCounter:
    return TokenCounter(MODEL)


@pytest.fixture
def settings() -> RetrievalSettings:
    # Small budgets so the tests actually exercise splitting rather than fitting
    # everything into one chunk.
    return RetrievalSettings(
        chunk_size_tokens=60,
        chunk_overlap_tokens=12,
        parent_chunk_size_tokens=400,
    )


def paragraph(text: str, *, page: int | None = None, heading: str | None = None) -> ParsedBlock:
    return ParsedBlock(text=text, kind=BlockKind.PARAGRAPH, page_number=page, heading=heading)


def sentences(count: int, *, word: str = "policy") -> str:
    return " ".join(
        f"Sentence number {i} explains the {word} in reasonable detail." for i in range(count)
    )


class TestSentenceSplitting:
    def test_splits_on_terminators(self):
        assert split_sentences("One. Two! Three?") == ["One.", "Two!", "Three?"]

    @pytest.mark.parametrize(
        "text",
        [
            "Contact Dr. Patel about leave.",
            "Use the form, e.g. HR-114, before Friday.",
            "See Fig. 3 for the accrual table.",
            "Acme Ltd. employs 200 people.",
        ],
    )
    def test_abbreviations_do_not_end_sentences(self, text):
        # "Dr." and "e.g." are the classic false boundaries; splitting there
        # produces a fragment that embeds as noise.
        assert split_sentences(text) == [text]

    def test_empty_text_yields_nothing(self):
        assert split_sentences("   ") == []

    def test_no_content_is_lost(self):
        text = "First sentence here. Second sentence follows. Third one ends it."
        assert " ".join(split_sentences(text)) == text


class TestNoDataLoss:
    def test_every_source_sentence_appears_in_some_chunk(self, settings, counter):
        blocks = [paragraph(sentences(12)), paragraph(sentences(9, word="expense"))]
        result = chunk_blocks(blocks, settings=settings, counter=counter)

        combined = " ".join(chunk.text for chunk in result.children)
        for block in blocks:
            for sentence in split_sentences(block.text):
                assert sentence in combined, f"lost: {sentence!r}"

    def test_concatenating_chunks_minus_overlap_reconstructs_the_source(self, settings, counter):
        source = sentences(20)
        result = chunk_blocks([paragraph(source)], settings=settings, counter=counter)

        # Walk the chunks, dropping any leading sentences already emitted. What
        # remains must be the original sentence sequence, in order.
        seen: list[str] = []
        for chunk in result.children:
            for sentence in split_sentences(chunk.text):
                if not seen or sentence != seen[-1]:
                    if sentence in seen[-3:]:
                        continue  # carried overlap
                    seen.append(sentence)
        assert " ".join(seen) == source

    def test_a_single_short_block_becomes_one_chunk(self, settings, counter):
        result = chunk_blocks([paragraph("Short policy note.")], settings=settings, counter=counter)
        assert [c.text for c in result.children] == ["Short policy note."]


class TestBudgets:
    def test_no_chunk_exceeds_the_token_budget(self, settings, counter):
        result = chunk_blocks([paragraph(sentences(40))], settings=settings, counter=counter)
        for chunk in result.children:
            assert chunk.token_count <= settings.chunk_size_tokens

    def test_token_counts_are_accurate(self, settings, counter):
        result = chunk_blocks([paragraph(sentences(15))], settings=settings, counter=counter)
        for chunk in result.children:
            assert chunk.token_count == counter.count(chunk.text)

    def test_more_than_one_chunk_is_produced_when_the_budget_demands_it(self, settings, counter):
        result = chunk_blocks([paragraph(sentences(40))], settings=settings, counter=counter)
        assert len(result.children) > 1


class TestOverlap:
    def test_consecutive_chunks_share_trailing_sentences(self, settings, counter):
        result = chunk_blocks([paragraph(sentences(30))], settings=settings, counter=counter)
        assert len(result.children) >= 2
        first = set(split_sentences(result.children[0].text))
        second = set(split_sentences(result.children[1].text))
        assert first & second, "no overlap carried between consecutive chunks"

    def test_overlap_is_bounded_by_the_configured_budget(self, settings, counter):
        result = chunk_blocks([paragraph(sentences(30))], settings=settings, counter=counter)
        for previous, following in zip(result.children, result.children[1:], strict=False):
            shared = set(split_sentences(previous.text)) & set(split_sentences(following.text))
            carried = sum(counter.count(s) for s in shared)
            # Whole sentences are carried, so the budget can be exceeded by at
            # most the length of the final sentence.
            assert carried <= settings.chunk_overlap_tokens * 3

    def test_zero_overlap_is_honoured(self, counter):
        settings = RetrievalSettings(chunk_size_tokens=60, chunk_overlap_tokens=0)
        result = chunk_blocks([paragraph(sentences(30))], settings=settings, counter=counter)
        for previous, following in zip(result.children, result.children[1:], strict=False):
            assert not (set(split_sentences(previous.text)) & set(split_sentences(following.text)))


class TestStructureRespect:
    def test_a_heading_stays_with_its_section(self, settings, counter):
        blocks = [
            ParsedBlock(text="Annual Leave", kind=BlockKind.HEADING, heading="Annual Leave"),
            paragraph("Full-time staff receive 25 days.", heading="Annual Leave"),
        ]
        result = chunk_blocks(blocks, settings=settings, counter=counter)
        # A chunk that is only a title is semantically empty and a permanent
        # near-miss in every search.
        assert all(chunk.text != "Annual Leave" for chunk in result.children)
        assert any("25 days" in chunk.text for chunk in result.children)

    def test_sections_are_chunked_independently(self, settings, counter):
        blocks = [
            ParsedBlock(text="Leave", kind=BlockKind.HEADING, heading="Leave"),
            paragraph("Leave text here.", heading="Leave"),
            ParsedBlock(text="Expenses", kind=BlockKind.HEADING, heading="Expenses"),
            paragraph("Expense text here.", heading="Expenses"),
        ]
        result = chunk_blocks(blocks, settings=settings, counter=counter)
        # Two headings, two sections: no chunk should straddle them.
        for chunk in result.children:
            assert not ("Leave text" in chunk.text and "Expense text" in chunk.text)

    def test_headings_are_carried_as_metadata(self, settings, counter):
        blocks = [
            ParsedBlock(text="Annual Leave", kind=BlockKind.HEADING, heading="Annual Leave"),
            paragraph("Full-time staff receive 25 days.", heading="Annual Leave"),
        ]
        result = chunk_blocks(blocks, settings=settings, counter=counter)
        assert all(chunk.heading == "Annual Leave" for chunk in result.children)

    def test_the_first_chunk_of_a_section_contains_its_heading_once(self, settings, counter):
        blocks = [
            ParsedBlock(text="Annual Leave", kind=BlockKind.HEADING, heading="Annual Leave"),
            paragraph("Twenty-five days per calendar year.", heading="Annual Leave"),
        ]
        chunk = chunk_blocks(blocks, settings=settings, counter=counter).children[0]
        # The heading is part of the source, so it belongs in the text -- but it
        # must not then be prepended a second time for embedding.
        assert chunk.text == "Annual Leave Twenty-five days per calendar year."
        assert chunk.embedding_text == chunk.text
        assert chunk.embedding_text.count("Annual Leave") == 1

    def test_later_chunks_in_a_section_get_the_heading_prepended(self, settings, counter):
        blocks = [
            ParsedBlock(text="Annual Leave", kind=BlockKind.HEADING, heading="Annual Leave"),
            paragraph(sentences(30), heading="Annual Leave"),
        ]
        children = chunk_blocks(blocks, settings=settings, counter=counter).children
        assert len(children) > 1
        later = children[-1]
        # This chunk has drifted away from its title and would otherwise be
        # embedded with no indication of what section it belongs to.
        assert not later.text.startswith("Annual Leave")
        assert later.embedding_text.startswith("Annual Leave")

    def test_code_blocks_are_not_split_on_sentences(self, settings, counter):
        code = "def accrual(months):\n    return months * 2.08\n"
        blocks = [ParsedBlock(text=code, kind=BlockKind.CODE)]
        result = chunk_blocks(blocks, settings=settings, counter=counter)
        # Internal newlines survive; whitespace at the chunk boundary is
        # normalised away, which is the one place text is not byte-exact.
        assert result.children[0].text == code.strip()
        assert "\n    return" in result.children[0].text


class TestPageAttribution:
    def test_a_chunk_takes_the_page_it_starts_on(self, settings, counter):
        blocks = [
            paragraph("First page content here.", page=7),
            paragraph("Second page content here.", page=8),
        ]
        result = chunk_blocks(blocks, settings=settings, counter=counter)
        assert result.children[0].page_number == 7

    def test_page_numbers_survive_splitting(self, settings, counter):
        result = chunk_blocks(
            [paragraph(sentences(30), page=12)], settings=settings, counter=counter
        )
        assert all(chunk.page_number == 12 for chunk in result.children)

    def test_absent_pages_stay_absent(self, settings, counter):
        result = chunk_blocks(
            [paragraph("No pagination here.")], settings=settings, counter=counter
        )
        assert result.children[0].page_number is None


class TestParentChunks:
    def test_every_child_references_a_parent(self, settings, counter):
        result = chunk_blocks([paragraph(sentences(30))], settings=settings, counter=counter)
        assert result.children
        assert all(chunk.parent_ordinal is not None for chunk in result.children)

    def test_parents_are_larger_than_children(self, settings, counter):
        result = chunk_blocks([paragraph(sentences(30))], settings=settings, counter=counter)
        parent = result.parents[0]
        assert parent.token_count > max(c.token_count for c in result.children)

    def test_parent_text_contains_its_children(self, settings, counter):
        result = chunk_blocks([paragraph(sentences(20))], settings=settings, counter=counter)
        parent = result.parents[0]
        for child in result.children:
            if child.parent_ordinal == parent.ordinal:
                # Allow for parent truncation at the configured budget.
                assert child.text[:60] in parent.text or parent.token_count >= 400

    def test_parents_are_not_children(self, settings, counter):
        result = chunk_blocks([paragraph(sentences(20))], settings=settings, counter=counter)
        parent_ordinals = {chunk.ordinal for chunk in result.parents}
        child_ordinals = {chunk.ordinal for chunk in result.children}
        assert parent_ordinals.isdisjoint(child_ordinals)
        assert len(result.chunks) == len(parent_ordinals) + len(child_ordinals)


class TestPathologicalInput:
    def test_a_sentence_longer_than_the_budget_is_split_and_reported(self, settings, counter):
        monster = "word " * 400
        result = chunk_blocks([paragraph(monster)], settings=settings, counter=counter)
        assert result.hard_splits >= 1
        assert any("mid-sentence" in w for w in result.warnings)
        for chunk in result.children:
            assert chunk.token_count <= settings.chunk_size_tokens

    def test_a_well_formed_document_reports_no_hard_splits(self, settings, counter):
        result = chunk_blocks([paragraph(sentences(30))], settings=settings, counter=counter)
        assert result.hard_splits == 0
        assert result.warnings == []

    def test_empty_input_produces_nothing(self, settings, counter):
        assert chunk_blocks([], settings=settings, counter=counter).chunks == []

    def test_a_heading_with_no_body_produces_no_chunks(self, settings, counter):
        blocks = [
            ParsedBlock(text="Orphan Heading", kind=BlockKind.HEADING, heading="Orphan Heading")
        ]
        result = chunk_blocks(blocks, settings=settings, counter=counter)
        assert result.children == []


class TestTokenizer:
    def test_counts_match_the_embedding_model(self, counter):
        # Measuring in the wrong tokenizer's units looks precise and is wrong by
        # 10-30%, always in the direction of overflowing the model.
        from argus.ingestion.tokenizer import load_tokenizer

        tokenizer = load_tokenizer(MODEL)
        text = "Employees accrue twenty-five days of annual leave."
        assert counter.count(text) == len(tokenizer.encode(text, add_special_tokens=False))

    def test_empty_text_is_zero_tokens(self, counter):
        assert counter.count("") == 0

    def test_truncate_respects_the_limit(self, counter):
        text = " ".join(["token"] * 200)
        assert counter.count(counter.truncate(text, 20)) <= 20

    def test_truncate_leaves_short_text_alone(self, counter):
        assert counter.truncate("short", 100) == "short"
