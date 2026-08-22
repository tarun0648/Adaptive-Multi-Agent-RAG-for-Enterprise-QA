"""Optional query rewriting before retrieval.

Both techniques exist because of the same underlying problem: a user's question
and the passage that answers it are written in different registers. "How many
holidays do I get?" and "Employees accrue 25 days of annual leave per calendar
year" share almost no vocabulary, and a bi-encoder has to bridge that gap on its
own.

**HyDE** (Hypothetical Document Embeddings, Gao et al. 2022) asks the model to
*write* a plausible answer and embeds that instead of the question. The invented
answer may be factually wrong -- it is never shown to anyone and never cited --
but it is written in the register of the corpus, so it lands nearer the real
passage in embedding space.

**Multi-query expansion** generates several paraphrases and searches with all of
them, fusing the results. It trades cost for recall on questions where one
phrasing happens to miss.

Both are **off by default** and both cost an LLM call on the critical path,
which is the point: Phase 8 measures whether that latency and cost buy enough
accuracy to justify themselves, rather than assuming they do.
"""

from __future__ import annotations

from argus.config import RetrievalSettings
from argus.errors import LLMError
from argus.llm.base import LLMMessage, LLMProvider
from argus.logging import get_logger

logger = get_logger(__name__)

HYDE_SYSTEM = (
    "You write short, factual passages in the style of an internal company "
    "policy document. Write the passage that would answer the user's question. "
    "Do not hedge, do not mention that you are an AI, and do not say the answer "
    "is unknown. Two or three sentences."
)

MULTI_QUERY_SYSTEM = (
    "Rewrite the user's question in several different ways that a company's "
    "internal documentation might phrase it. Return one rewrite per line, with "
    "no numbering, no bullets and no commentary."
)


async def hypothetical_document(
    query: str,
    *,
    provider: LLMProvider,
    model: str,
    max_tokens: int = 256,
) -> str:
    """Generate a hypothetical answer passage to embed instead of the question.

    Falls back to the original query if generation fails. A failed rewrite should
    degrade retrieval, not break the request -- HyDE is an optimisation, and
    losing it is not worth a 503.
    """
    try:
        result = await provider.complete(
            [
                LLMMessage(role="system", content=HYDE_SYSTEM),
                LLMMessage(role="user", content=query),
            ],
            model=model,
            max_tokens=max_tokens,
        )
    except LLMError as exc:
        logger.warning("hyde_failed", error=str(exc))
        return query
    text = result.text.strip()
    return text or query


async def expand_queries(
    query: str,
    *,
    provider: LLMProvider,
    model: str,
    settings: RetrievalSettings,
    max_tokens: int = 256,
) -> list[str]:
    """Return the original query plus generated paraphrases.

    The original is always first and always present. A rewrite that drifts off
    topic degrades results; keeping the original guarantees the baseline search
    still happens.
    """
    try:
        result = await provider.complete(
            [
                LLMMessage(role="system", content=MULTI_QUERY_SYSTEM),
                LLMMessage(role="user", content=query),
            ],
            model=model,
            max_tokens=max_tokens,
        )
    except LLMError as exc:
        logger.warning("multi_query_failed", error=str(exc))
        return [query]

    rewrites = [
        line.strip().lstrip("-*0123456789. ").strip()
        for line in result.text.splitlines()
        if line.strip()
    ]
    unique: list[str] = [query]
    for rewrite in rewrites:
        if rewrite and rewrite.lower() != query.lower() and rewrite not in unique:
            unique.append(rewrite)
        if len(unique) >= settings.multi_query_count:
            break
    return unique
