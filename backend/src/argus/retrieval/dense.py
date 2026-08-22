"""Dense vector search over Qdrant."""

from __future__ import annotations

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Filter

from argus.errors import VectorStoreError
from argus.retrieval.filters import PAYLOAD_CHUNK_ID
from argus.retrieval.fusion import ScoredId


async def search(
    client: AsyncQdrantClient,
    *,
    collection: str,
    vector: list[float],
    query_filter: Filter,
    limit: int,
    score_threshold: float | None = None,
) -> list[ScoredId]:
    """Nearest-neighbour search with the access filter applied server-side.

    ``query_filter`` is not optional and not defaulted. Making it a required
    argument means a call site cannot accidentally run an unfiltered search --
    the failure would be silent, cross-tenant, and exactly what this layer exists
    to prevent.

    Raises:
        VectorStoreError: if Qdrant is unreachable or rejects the query.
    """
    try:
        response = await client.query_points(
            collection_name=collection,
            query=vector,
            query_filter=query_filter,
            limit=limit,
            score_threshold=score_threshold,
            with_payload=True,
        )
    except Exception as exc:  # qdrant-client raises unrelated types
        raise VectorStoreError(
            f"Dense search failed on {collection}: {exc}",
            details={"collection": collection},
        ) from exc

    results: list[ScoredId] = []
    for point in response.points:
        payload = point.payload or {}
        chunk_id = payload.get(PAYLOAD_CHUNK_ID)
        if isinstance(chunk_id, int):
            results.append(ScoredId(chunk_id=chunk_id, score=float(point.score)))
    return results
