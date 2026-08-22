"""Retrieval metrics, against hand-computed values.

These caught a real bug. Relevance is defined at page level, but a page produces
several chunks, and counting each duplicate chunk as a fresh relevant result made
nDCG exceed 1.0 on 11 of 24 benchmark queries -- an impossible number that looked
completely plausible in a results table. Every expectation below is worked out by
hand for exactly that reason.
"""

from __future__ import annotations

import math

import pytest
from scripts.bench_retrieval import (
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    unique_pages,
)


class TestUniquePages:
    def test_duplicates_collapse_keeping_first_occurrence(self):
        assert unique_pages([33, 32, 33, 34, 34]) == [33, 32, 34]

    def test_order_is_preserved(self):
        assert unique_pages([5, 1, 9]) == [5, 1, 9]

    def test_empty_input(self):
        assert unique_pages([]) == []


class TestRecall:
    def test_all_relevant_pages_found(self):
        assert recall_at_k({33, 34}, [33, 34, 99], 5) == 1.0

    def test_half_found(self):
        assert recall_at_k({33, 34}, [33, 99, 98], 5) == 0.5

    def test_beyond_k_does_not_count(self):
        assert recall_at_k({33}, [1, 2, 3, 4, 5, 33], 5) == 0.0

    def test_duplicate_chunks_from_one_page_count_once(self):
        # Otherwise a retriever returning five chunks from one page would score
        # as though it had found five relevant pages.
        assert recall_at_k({33, 34}, [33, 33, 33, 33, 33], 5) == 0.5

    def test_no_relevant_pages_is_zero_not_an_error(self):
        assert recall_at_k(set(), [1, 2], 5) == 0.0


class TestPrecision:
    def test_all_retrieved_are_relevant(self):
        assert precision_at_k({33}, [33, 33], 5) == 1.0

    def test_none_relevant(self):
        assert precision_at_k({33}, [1, 2, 3], 5) == 0.0

    def test_chunk_level_by_design(self):
        # Two of five chunks come from the relevant page. Precision measures how
        # much of the context is on-topic, so both count.
        assert precision_at_k({33}, [33, 1, 33, 2, 3], 5) == pytest.approx(0.4)

    def test_empty_retrieval(self):
        assert precision_at_k({33}, [], 5) == 0.0


class TestReciprocalRank:
    @pytest.mark.parametrize(
        ("pages", "expected"),
        [
            ([33, 1, 2], 1.0),
            ([1, 33, 2], 0.5),
            ([1, 2, 33], pytest.approx(1 / 3)),
            ([1, 2, 3], 0.0),
        ],
    )
    def test_rank_of_first_hit(self, pages, expected):
        assert reciprocal_rank({33}, pages) == expected

    def test_duplicates_do_not_change_it(self):
        assert reciprocal_rank({33}, [33, 33, 33]) == 1.0


class TestNdcg:
    def test_perfect_ranking_is_one(self):
        assert ndcg_at_k({33}, [33, 1, 2], 10) == pytest.approx(1.0)

    def test_second_place_is_the_log_discount(self):
        # DCG = 1/log2(3) = 0.6309 ; ideal = 1/log2(2) = 1.0
        assert ndcg_at_k({33}, [1, 33, 2], 10) == pytest.approx(1 / math.log2(3))

    def test_two_relevant_pages_found_in_order(self):
        # DCG = 1/log2(2) + 1/log2(3) ; ideal is the same, so nDCG is 1.0
        assert ndcg_at_k({33, 34}, [33, 34, 1], 10) == pytest.approx(1.0)

    def test_never_exceeds_one_when_a_page_repeats(self):
        # The regression this whole module exists for.
        assert ndcg_at_k({33}, [33, 33, 33, 33, 33], 10) == pytest.approx(1.0)

    @pytest.mark.parametrize(
        "retrieved",
        [
            [33, 32, 33, 34, 34],
            [33, 33, 34, 34, 34],
            [36, 36, 38, 39, 21],
            [28, 28, 26, 11, 27],
        ],
    )
    def test_real_benchmark_rankings_stay_in_range(self, retrieved):
        # Sampled from an actual benchmark run: every one of these scored above
        # 1.0 before the fix.
        for relevant in ({33}, {36}, {28}):
            assert 0.0 <= ndcg_at_k(relevant, retrieved, 10) <= 1.0

    def test_nothing_relevant_is_zero(self):
        assert ndcg_at_k({33}, [1, 2, 3], 10) == 0.0

    def test_no_relevant_pages_is_zero_not_a_division_by_zero(self):
        assert ndcg_at_k(set(), [1, 2], 10) == 0.0

    def test_ideal_is_capped_at_the_number_of_relevant_pages(self):
        # A query with one relevant page must not be scored against an
        # unreachable ideal of ten relevant results.
        assert ndcg_at_k({33}, [33], 10) == pytest.approx(1.0)


class TestCitationSerialisation:
    """The citation must survive serialisation, not just exist in Python.

    It was a plain ``@property`` at first, so it was absent from every API
    response -- a citation the backend knows how to build but never sends is one
    the frontend has to rebuild, and the two would drift apart.
    """

    def test_citation_is_present_in_the_serialised_model(self):
        from argus.retrieval.models import RetrievedChunk

        chunk = RetrievedChunk(
            chunk_id=1,
            document_id=2,
            org_id=3,
            text="Employees accrue twenty-five days.",
            ordinal=0,
            page_number=20,
            heading="Annual Leave",
            document_filename="handbook.pdf",
        )
        payload = chunk.model_dump()
        assert payload["citation"] == "handbook.pdf, page 20, Annual Leave"

    def test_citation_degrades_when_metadata_is_absent(self):
        from argus.retrieval.models import RetrievedChunk

        chunk = RetrievedChunk(chunk_id=1, document_id=2, org_id=3, text="x", ordinal=0)
        # No filename, no page, no heading: name the document by id rather than
        # emitting a citation that looks authoritative and says nothing.
        assert chunk.model_dump()["citation"] == "document 2"

    def test_docx_style_citation_names_the_section(self):
        from argus.retrieval.models import RetrievedChunk

        chunk = RetrievedChunk(
            chunk_id=1,
            document_id=2,
            org_id=3,
            text="x",
            ordinal=0,
            heading="Approval Limits",
            document_filename="expenses.docx",
        )
        assert chunk.model_dump()["citation"] == "expenses.docx, Approval Limits"
