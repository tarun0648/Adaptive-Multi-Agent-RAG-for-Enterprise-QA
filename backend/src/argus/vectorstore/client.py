"""Qdrant client construction and health probe."""

from __future__ import annotations

import time

from qdrant_client import AsyncQdrantClient

from argus.config import Settings
from argus.errors import VectorStoreError


def create_qdrant_client(settings: Settings) -> AsyncQdrantClient:
    """Build the process-wide async Qdrant client."""
    cfg = settings.qdrant
    return AsyncQdrantClient(
        host=cfg.host,
        port=cfg.port,
        grpc_port=cfg.grpc_port,
        prefer_grpc=cfg.prefer_grpc,
        api_key=cfg.api_key.get_secret_value() if cfg.api_key else None,
        timeout=cfg.timeout_seconds,
        check_compatibility=cfg.check_compatibility,
    )


async def ping(client: AsyncQdrantClient) -> float:
    """List collections as a liveness probe and return the latency in milliseconds.

    Qdrant has no dedicated ping endpoint that the async client exposes uniformly
    across HTTP and gRPC; ``get_collections`` is the cheapest call that proves the
    service is not merely accepting TCP but actually serving.

    Raises:
        VectorStoreError: if Qdrant is unreachable or returns an error.
    """
    started = time.perf_counter()
    try:
        await client.get_collections()
    except Exception as exc:
        # The client wraps httpx, grpc and its own errors without a common base,
        # so a broad catch is the only option. It is immediately re-raised as a
        # typed ArgusError, so nothing is swallowed.
        raise VectorStoreError(f"Qdrant health check failed: {exc}") from exc
    return (time.perf_counter() - started) * 1000
