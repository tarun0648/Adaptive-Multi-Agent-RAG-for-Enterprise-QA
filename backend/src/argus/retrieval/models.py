"""Typed results for the retrieval pipeline.

The shape here is driven by what has to be *inspectable*, not by what the
retriever needs to work. Phase 9's trace viewer renders every field, and Phase 8
compares configurations against each other -- so a result that only carried the
final ranked chunks would make it impossible to answer "why did this chunk win?"
or "how much of the latency was reranking?" after the fact.

Hence: per-chunk scores from every stage that touched them, per-stage timings,
the fusion method actually used, and the access filter actually applied.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field, computed_field


class RetrievalStage(StrEnum):
    """A step in the retrieval pipeline."""

    QUERY_TRANSFORM = "query_transform"
    EMBED = "embed"
    DENSE = "dense"
    BM25 = "bm25"
    FUSION = "fusion"
    RERANK = "rerank"
    EXPAND = "expand"


class FusionMethod(StrEnum):
    """How dense and keyword results were combined."""

    RRF = "rrf"
    WEIGHTED = "weighted"
    DENSE_ONLY = "dense_only"
    BM25_ONLY = "bm25_only"


class AppliedFilter(BaseModel):
    """The access-control filter that was in force for this search.

    Recorded on every result so that "why did I not get that document?" is
    answerable from the trace alone, without re-deriving the caller's grants.
    """

    org_id: int
    all_documents: bool = False
    document_ids: list[int] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    # True when the caller has no grants at all, so the search was skipped
    # entirely rather than run with an empty filter.
    denies_everything: bool = False


class ChunkScores(BaseModel):
    """Every score a chunk picked up on its way through the pipeline.

    All optional: a chunk found only by BM25 has no dense score, and that absence
    is information. Defaulting the missing ones to 0.0 would make a chunk that
    scored badly indistinguishable from one that was never a candidate.
    """

    dense: float | None = None
    dense_rank: int | None = None
    bm25: float | None = None
    bm25_rank: int | None = None
    fused: float | None = None
    fused_rank: int | None = None
    rerank: float | None = None


class RetrievedChunk(BaseModel):
    """One chunk, with its provenance and its scores."""

    chunk_id: int
    document_id: int
    org_id: int
    text: str
    ordinal: int
    page_number: int | None = None
    heading: str | None = None
    tags: list[str] = Field(default_factory=list)
    document_filename: str | None = None
    scores: ChunkScores = Field(default_factory=ChunkScores)
    # Set when small-to-big expansion replaced the text with its parent's.
    expanded_from_parent: bool = False

    @computed_field  # type: ignore[prop-decorator]
    @property
    def citation(self) -> str:
        """Human-checkable source reference.

        A computed field, not a plain property: it has to appear in the serialised
        response. A citation the API knows how to build but never sends is a
        citation the frontend has to rebuild, and the two would drift.

        The point of carrying page numbers and headings all the way from the
        parser: "handbook.pdf, page 20, Annual Leave" can be verified by a person
        in seconds, and "chunk 4417" cannot.
        """
        parts = [self.document_filename or f"document {self.document_id}"]
        if self.page_number is not None:
            parts.append(f"page {self.page_number}")
        if self.heading:
            parts.append(self.heading)
        return ", ".join(parts)


class StageTiming(BaseModel):
    """How long one stage took, and how much it handled."""

    stage: RetrievalStage
    duration_ms: float
    candidates_in: int | None = None
    candidates_out: int | None = None
    # Populated for the embed stage. A run served from cache and a run that
    # computed everything have very different cost profiles.
    cache_hits: int | None = None
    cache_misses: int | None = None


class RetrievalResult(BaseModel):
    """Everything one retrieval call produced."""

    query: str
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    fusion_method: FusionMethod = FusionMethod.RRF
    applied_filter: AppliedFilter
    timings: list[StageTiming] = Field(default_factory=list)
    # The queries actually searched with, when HyDE or multi-query expansion is
    # on. Always contains at least the original.
    searched_queries: list[str] = Field(default_factory=list)
    reranked: bool = False
    total_ms: float = 0.0

    @property
    def chunk_ids(self) -> list[int]:
        """Ranked chunk ids, best first."""
        return [chunk.chunk_id for chunk in self.chunks]

    def timing_for(self, stage: RetrievalStage) -> StageTiming | None:
        """The timing recorded for one stage, if it ran."""
        return next((t for t in self.timings if t.stage is stage), None)
