"""Fusion, against hand-computed expectations.

Every expected value below is worked out by hand in the test itself rather than
captured from a run. Fusion is the one place where a plausible-looking bug --
an off-by-one in the rank, the wrong ``k``, a normalisation that divides by the
wrong span -- produces output that still looks like a sensible ranking. Only
arithmetic you did yourself catches that.
"""

from __future__ import annotations

import pytest

from argus.retrieval.fusion import (
    ScoredId,
    fuse,
    reciprocal_rank_fusion,
    weighted_fusion,
)
from argus.retrieval.models import FusionMethod


def ids(*pairs: tuple[int, float]) -> list[ScoredId]:
    return [ScoredId(chunk_id=chunk_id, score=score) for chunk_id, score in pairs]


class TestReciprocalRankFusion:
    def test_single_list_scores_are_one_over_k_plus_rank(self):
        result = reciprocal_rank_fusion(ids((10, 0.9), (11, 0.8), (12, 0.7)), [], k=60)
        # rank 1 -> 1/61, rank 2 -> 1/62, rank 3 -> 1/63
        assert result[0].chunk_id == 10
        assert result[0].fused_score == pytest.approx(1 / 61)
        assert result[1].fused_score == pytest.approx(1 / 62)
        assert result[2].fused_score == pytest.approx(1 / 63)

    def test_a_chunk_in_both_lists_accumulates_both_contributions(self):
        dense = ids((10, 0.9), (11, 0.8))
        keyword = ids((11, 5.0), (10, 4.0))
        result = reciprocal_rank_fusion(dense, keyword, k=60)

        # 10: dense rank 1, keyword rank 2 -> 1/61 + 1/62
        # 11: dense rank 2, keyword rank 1 -> 1/62 + 1/61
        by_id = {item.chunk_id: item.fused_score for item in result}
        assert by_id[10] == pytest.approx(1 / 61 + 1 / 62)
        assert by_id[11] == pytest.approx(1 / 62 + 1 / 61)

    def test_agreement_beats_a_single_strong_hit(self):
        # 10 is second in both lists; 99 is first in one and absent from the other.
        dense = ids((99, 0.99), (10, 0.5))
        keyword = ids((77, 9.0), (10, 3.0))
        result = reciprocal_rank_fusion(dense, keyword, k=60)
        # 10: 1/62 + 1/62 = 0.03226 ; 99: 1/61 = 0.01639
        assert result[0].chunk_id == 10
        # This is the entire point of running two retrievers: consensus is
        # stronger evidence than one confident opinion.
        assert result[0].fused_score > result[1].fused_score

    def test_k_damps_the_advantage_of_the_top_rank(self):
        dense = ids((10, 0.9), (11, 0.8))
        small_k = reciprocal_rank_fusion(dense, [], k=1)
        large_k = reciprocal_rank_fusion(dense, [], k=1000)
        small_gap = small_k[0].fused_score - small_k[1].fused_score
        large_gap = large_k[0].fused_score - large_k[1].fused_score
        assert small_gap > large_gap

    def test_raw_scores_are_ignored(self):
        # RRF's defining property: only the ordering matters. A BM25 score of
        # 400 and a cosine of 0.4 are not comparable quantities, and this is how
        # the algorithm avoids having to make them so.
        first = reciprocal_rank_fusion(ids((10, 0.9), (11, 0.1)), [], k=60)
        second = reciprocal_rank_fusion(ids((10, 400.0), (11, 399.0)), [], k=60)
        assert [i.fused_score for i in first] == [i.fused_score for i in second]

    def test_provenance_is_preserved(self):
        result = reciprocal_rank_fusion(ids((10, 0.9)), ids((10, 4.2)), k=60)
        assert result[0].dense_score == 0.9
        assert result[0].dense_rank == 1
        assert result[0].bm25_score == 4.2
        assert result[0].bm25_rank == 1

    def test_empty_inputs_produce_nothing(self):
        assert reciprocal_rank_fusion([], [], k=60) == []


class TestWeightedFusion:
    def test_min_max_normalisation_is_applied_per_list(self):
        dense = ids((10, 1.0), (11, 0.5), (12, 0.0))
        result = weighted_fusion(dense, [], alpha=1.0)
        by_id = {item.chunk_id: item.fused_score for item in result}
        # (1.0-0.0)/1.0 = 1.0 ; (0.5-0.0)/1.0 = 0.5 ; (0.0-0.0)/1.0 = 0.0
        assert by_id[10] == pytest.approx(1.0)
        assert by_id[11] == pytest.approx(0.5)
        assert by_id[12] == pytest.approx(0.0)

    def test_alpha_weights_the_two_sides(self):
        dense = ids((10, 1.0), (11, 0.0))
        keyword = ids((11, 10.0), (10, 0.0))
        result = weighted_fusion(dense, keyword, alpha=0.75)
        by_id = {item.chunk_id: item.fused_score for item in result}
        # 10: 0.75*1.0 + 0.25*0.0 = 0.75 ; 11: 0.75*0.0 + 0.25*1.0 = 0.25
        assert by_id[10] == pytest.approx(0.75)
        assert by_id[11] == pytest.approx(0.25)

    def test_alpha_one_is_dense_only(self):
        result = weighted_fusion(ids((10, 1.0)), ids((99, 5.0)), alpha=1.0)
        by_id = {item.chunk_id: item.fused_score for item in result}
        assert by_id[10] == pytest.approx(1.0)
        assert by_id[99] == pytest.approx(0.0)

    def test_alpha_zero_is_keyword_only(self):
        result = weighted_fusion(ids((10, 1.0)), ids((99, 5.0)), alpha=0.0)
        by_id = {item.chunk_id: item.fused_score for item in result}
        assert by_id[99] == pytest.approx(1.0)
        assert by_id[10] == pytest.approx(0.0)

    def test_identical_scores_do_not_divide_by_zero(self):
        result = weighted_fusion(ids((10, 0.5), (11, 0.5)), [], alpha=1.0)
        assert all(item.fused_score == pytest.approx(1.0) for item in result)

    def test_a_chunk_only_one_retriever_found_still_surfaces(self):
        # The reason for running two retrievers at all: a strong dense hit that
        # BM25 never saw must not be dropped.
        result = weighted_fusion(ids((10, 1.0)), ids((99, 5.0)), alpha=0.5)
        assert {item.chunk_id for item in result} == {10, 99}

    def test_a_single_outlier_rescales_everything_below_it(self):
        # The known weakness of min-max on a short list, asserted so the tradeoff
        # against RRF is documented in code rather than only in a comment.
        without = weighted_fusion(ids((10, 1.0), (11, 0.9)), [], alpha=1.0)
        with_outlier = weighted_fusion(ids((10, 100.0), (11, 1.0), (12, 0.9)), [], alpha=1.0)
        assert without[1].fused_score == pytest.approx(0.0)
        assert with_outlier[1].fused_score < 0.02


class TestDeterminism:
    def test_ties_break_on_chunk_id(self):
        # Without a deterministic tie-break, equal scores order by dict insertion
        # and a benchmark re-run produces different numbers for the same config.
        result = reciprocal_rank_fusion(ids((30, 0.5)), ids((10, 0.5)), k=60)
        assert [item.chunk_id for item in result] == [10, 30]

    def test_repeated_fusion_is_identical(self):
        dense = ids((10, 0.9), (11, 0.8), (12, 0.8))
        keyword = ids((12, 4.0), (10, 4.0))
        first = [i.chunk_id for i in reciprocal_rank_fusion(dense, keyword, k=60)]
        second = [i.chunk_id for i in reciprocal_rank_fusion(dense, keyword, k=60)]
        assert first == second


class TestDispatch:
    @pytest.mark.parametrize(
        ("method", "expected_ids"),
        [
            (FusionMethod.DENSE_ONLY, {10, 11}),
            (FusionMethod.BM25_ONLY, {20, 21}),
            (FusionMethod.RRF, {10, 11, 20, 21}),
            (FusionMethod.WEIGHTED, {10, 11, 20, 21}),
        ],
    )
    def test_method_selects_the_right_inputs(self, method, expected_ids):
        dense = ids((10, 0.9), (11, 0.8))
        keyword = ids((20, 5.0), (21, 4.0))
        result = fuse(dense, keyword, method=method, rrf_k=60, alpha=0.5)
        assert {item.chunk_id for item in result} == expected_ids
