"""Combining dense and keyword result lists.

Two methods, because "which fusion is better" is a real question this project
intends to answer rather than assume.

**Reciprocal Rank Fusion** ignores scores and uses only ranks::

    score(d) = sum over lists of  1 / (k + rank(d))

That is its whole appeal. Dense cosine similarities live in [-1, 1] and BM25
scores are unbounded and corpus-dependent, so any score-based combination has to
normalise two incomparable quantities first -- and how you normalise silently
becomes a tuning parameter. RRF sidesteps it. The constant ``k`` (60 in Cormack
et al., 2009) damps the influence of the very top ranks so one list cannot
dominate on a single confident hit.

**Weighted score fusion** min-max normalises each list into [0, 1] and takes a
weighted sum. It can exploit *how much* better the top hit was, which RRF throws
away -- but it inherits the normalisation problem, and min-max over a short
candidate list is unstable: one outlier rescales everything below it.

Phase 8 measures both. Neither is assumed to win here.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from argus.retrieval.models import FusionMethod


@dataclass(frozen=True)
class ScoredId:
    """One result from one retriever."""

    chunk_id: int
    score: float


@dataclass
class FusedResult:
    """A chunk's combined score and where it came from."""

    chunk_id: int
    fused_score: float
    dense_score: float | None = None
    dense_rank: int | None = None
    bm25_score: float | None = None
    bm25_rank: int | None = None


def reciprocal_rank_fusion(
    dense: list[ScoredId],
    keyword: list[ScoredId],
    *,
    k: int = 60,
) -> list[FusedResult]:
    """Fuse two ranked lists by reciprocal rank.

    Ranks are 1-based. A chunk appearing in both lists accumulates both
    contributions, which is what makes agreement between the two retrievers
    count for more than a strong showing in either alone.
    """
    contributions: dict[int, float] = defaultdict(float)
    dense_ranks: dict[int, int] = {}
    bm25_ranks: dict[int, int] = {}
    dense_scores: dict[int, float] = {}
    bm25_scores: dict[int, float] = {}

    for rank, item in enumerate(dense, start=1):
        contributions[item.chunk_id] += 1.0 / (k + rank)
        dense_ranks[item.chunk_id] = rank
        dense_scores[item.chunk_id] = item.score

    for rank, item in enumerate(keyword, start=1):
        contributions[item.chunk_id] += 1.0 / (k + rank)
        bm25_ranks[item.chunk_id] = rank
        bm25_scores[item.chunk_id] = item.score

    return _ordered(contributions, dense_scores, dense_ranks, bm25_scores, bm25_ranks)


def weighted_fusion(
    dense: list[ScoredId],
    keyword: list[ScoredId],
    *,
    alpha: float = 0.5,
) -> list[FusedResult]:
    """Fuse by min-max normalised weighted score.

    ``alpha`` is the dense weight: 1.0 is dense only, 0.0 is BM25 only.

    A chunk missing from one list contributes 0 from that side rather than being
    dropped, so a strong dense hit that BM25 never saw can still surface -- which
    is the entire reason for running two retrievers.
    """
    dense_normalised = _min_max(dense)
    keyword_normalised = _min_max(keyword)

    dense_ranks = {item.chunk_id: rank for rank, item in enumerate(dense, start=1)}
    bm25_ranks = {item.chunk_id: rank for rank, item in enumerate(keyword, start=1)}
    dense_scores = {item.chunk_id: item.score for item in dense}
    bm25_scores = {item.chunk_id: item.score for item in keyword}

    combined: dict[int, float] = defaultdict(float)
    for chunk_id, value in dense_normalised.items():
        combined[chunk_id] += alpha * value
    for chunk_id, value in keyword_normalised.items():
        combined[chunk_id] += (1.0 - alpha) * value

    return _ordered(combined, dense_scores, dense_ranks, bm25_scores, bm25_ranks)


def _min_max(items: list[ScoredId]) -> dict[int, float]:
    """Normalise scores into [0, 1] within one list."""
    if not items:
        return {}
    scores = [item.score for item in items]
    lowest, highest = min(scores), max(scores)
    if highest - lowest < 1e-12:
        # Every score identical: normalising would divide by zero, and there is
        # no ordering information to preserve, so they all rank equally.
        return {item.chunk_id: 1.0 for item in items}
    span = highest - lowest
    return {item.chunk_id: (item.score - lowest) / span for item in items}


def _ordered(
    combined: dict[int, float],
    dense_scores: dict[int, float],
    dense_ranks: dict[int, int],
    bm25_scores: dict[int, float],
    bm25_ranks: dict[int, int],
) -> list[FusedResult]:
    """Sort by fused score, breaking ties by chunk id so results are stable."""
    results = [
        FusedResult(
            chunk_id=chunk_id,
            fused_score=score,
            dense_score=dense_scores.get(chunk_id),
            dense_rank=dense_ranks.get(chunk_id),
            bm25_score=bm25_scores.get(chunk_id),
            bm25_rank=bm25_ranks.get(chunk_id),
        )
        for chunk_id, score in combined.items()
    ]
    # Deterministic tie-break: without it, equal scores order by dict insertion
    # and a benchmark re-run can produce different numbers for the same config.
    results.sort(key=lambda r: (-r.fused_score, r.chunk_id))
    return results


def fuse(
    dense: list[ScoredId],
    keyword: list[ScoredId],
    *,
    method: FusionMethod,
    rrf_k: int = 60,
    alpha: float = 0.5,
) -> list[FusedResult]:
    """Dispatch to the configured fusion method."""
    if method is FusionMethod.DENSE_ONLY:
        return reciprocal_rank_fusion(dense, [], k=rrf_k)
    if method is FusionMethod.BM25_ONLY:
        return reciprocal_rank_fusion([], keyword, k=rrf_k)
    if method is FusionMethod.WEIGHTED:
        return weighted_fusion(dense, keyword, alpha=alpha)
    return reciprocal_rank_fusion(dense, keyword, k=rrf_k)
