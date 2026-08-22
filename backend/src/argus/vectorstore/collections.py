"""Per-organisation Qdrant collections and their payload indexes.

One collection per organisation, named ``{prefix}_{org_id}``. Tenancy is enforced
twice: by the collection a search runs against, and by an ``org_id`` predicate in
the filter. That redundancy is deliberate -- a bug in either one alone cannot
leak across tenants.

Payload indexes matter more than they look. Qdrant will happily filter on an
unindexed field, by scanning; with an index it uses the filter to restrict the
HNSW traversal itself. Since every single search here is filtered, an unindexed
``org_id`` would turn every query into a full scan.
"""

from __future__ import annotations

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Distance, PayloadSchemaType, VectorParams

from argus.config import Settings
from argus.errors import VectorStoreError
from argus.logging import get_logger
from argus.retrieval.filters import (
    PAYLOAD_CHUNK_ID,
    PAYLOAD_DOCUMENT_ID,
    PAYLOAD_ORG_ID,
    PAYLOAD_PAGE,
    PAYLOAD_TAGS,
)

logger = get_logger(__name__)

# Fields the access filter and the citation path query on. Anything not listed
# here is stored but not indexed.
INDEXED_FIELDS: dict[str, PayloadSchemaType] = {
    PAYLOAD_ORG_ID: PayloadSchemaType.INTEGER,
    PAYLOAD_DOCUMENT_ID: PayloadSchemaType.INTEGER,
    PAYLOAD_CHUNK_ID: PayloadSchemaType.INTEGER,
    PAYLOAD_TAGS: PayloadSchemaType.KEYWORD,
    PAYLOAD_PAGE: PayloadSchemaType.INTEGER,
}


def collection_name(settings: Settings, org_id: int) -> str:
    """Collection holding one organisation's chunks."""
    return f"{settings.qdrant.collection_prefix}_{org_id}"


async def ensure_collection(
    client: AsyncQdrantClient,
    settings: Settings,
    org_id: int,
) -> str:
    """Create the collection and its payload indexes if they do not exist.

    Idempotent, because ingestion calls it on every job rather than tracking
    which organisations have been initialised.

    Raises:
        VectorStoreError: if Qdrant rejects the operation.
    """
    name = collection_name(settings, org_id)
    try:
        if not await client.collection_exists(name):
            await client.create_collection(
                collection_name=name,
                vectors_config=VectorParams(
                    size=settings.embeddings.dimension,
                    # Cosine because bge models are trained for cosine similarity
                    # and the encoder normalises; on normalised vectors cosine and
                    # dot product rank identically, but cosine keeps scores in
                    # [-1, 1], which is what the weighted fusion assumes.
                    distance=Distance.COSINE,
                ),
            )
            logger.info("qdrant_collection_created", collection=name, org_id=org_id)

        for field_name, schema in INDEXED_FIELDS.items():
            await client.create_payload_index(
                collection_name=name,
                field_name=field_name,
                field_schema=schema,
                wait=True,
            )
    except Exception as exc:  # qdrant-client raises unrelated types
        raise VectorStoreError(
            f"Could not prepare Qdrant collection {name}: {exc}",
            details={"collection": name, "org_id": org_id},
        ) from exc
    return name
