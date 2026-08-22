"""Cross-encoder reranking.

A bi-encoder embeds the query and the document separately, so it never sees them
together and can only compare summaries. A cross-encoder reads the pair jointly
and scores the actual relationship, which is markedly more accurate and far too
slow to run over a whole corpus. Hence the shape of the pipeline: cheap retrieval
gets the candidate pool down to tens of chunks, and the expensive model reorders
those.

It is toggleable because it is an experiment variable, not a default that happens
to be on: Phase 8 measures what it costs in latency against what it buys in
accuracy, and the answer is not obvious in advance.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from argus.errors import ConfigurationError
from argus.logging import get_logger

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

logger = get_logger(__name__)

_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="argus-rerank")


@lru_cache(maxsize=2)
def load_reranker(model_name: str, device: str) -> CrossEncoder:
    """Load and cache a cross-encoder.

    Raises:
        ConfigurationError: if the model cannot be loaded.
    """
    from sentence_transformers import CrossEncoder

    try:
        model: CrossEncoder = CrossEncoder(model_name, device=device)
    except Exception as exc:  # sentence-transformers raises many unrelated types
        raise ConfigurationError(
            f"Could not load reranker {model_name!r} on {device!r}: {exc}",
            details={"model": model_name, "device": device},
        ) from exc
    logger.info("reranker_loaded", model=model_name, device=device)
    return model


def _score_sync(model_name: str, device: str, pairs: Sequence[tuple[str, str]]) -> list[float]:
    model = load_reranker(model_name, device)
    # `predict` carries a large overload set covering multimodal inputs; the
    # text-pair case is not statically resolvable, so the result is coerced.
    predict: Any = model.predict
    scores: Any = predict(list(pairs), show_progress_bar=False, convert_to_numpy=True)
    return [float(value) for value in scores]


async def rerank(
    query: str,
    candidates: list[tuple[int, str]],
    *,
    model_name: str,
    device: str,
    top_n: int,
) -> list[tuple[int, float]]:
    """Score (query, chunk) pairs and return the best ``top_n``, best first.

    Runs in a thread pool for the same reason encoding does: ``predict`` is
    synchronous and CPU-bound, and calling it from the event loop stalls every
    other request in the process.
    """
    if not candidates:
        return []

    loop = asyncio.get_running_loop()
    pairs = [(query, text) for _chunk_id, text in candidates]
    scores = await loop.run_in_executor(_executor, _score_sync, model_name, device, pairs)

    ranked = [
        (chunk_id, score) for (chunk_id, _text), score in zip(candidates, scores, strict=True)
    ]
    # Tie-break on chunk id so a rerun of the same benchmark produces the same
    # ordering and therefore the same metrics.
    ranked.sort(key=lambda item: (-item[1], item[0]))
    return ranked[:top_n]
