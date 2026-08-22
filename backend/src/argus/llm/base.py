"""The LLM provider contract.

This is one of only two interfaces the project introduces before a second
implementation exists (the other is the architecture interface in Phase 5). It
earns the exception because the experiment depends on it: every measured run must
be able to swap a real provider for a deterministic fake without any call site
knowing, or the numbers are not reproducible.

Embeddings deliberately do **not** live behind this protocol. They run locally on
CPU via sentence-transformers, they are not billed per token, and they have no
streaming or structured-output concern -- folding them in would produce an
interface where half the methods are meaningless for half the implementations.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field

MessageRole = Literal["system", "user", "assistant"]
FinishReason = Literal["stop", "length", "content_filter", "tool_calls", "error"]


class LLMMessage(BaseModel):
    """One turn in a chat completion request."""

    role: MessageRole
    content: str


class TokenUsage(BaseModel):
    """Token accounting for a single provider call.

    Persisted on every trace span in Phase 4 and summed into the per-query cost
    reported by the evaluation harness, so these counts are load-bearing for the
    research results rather than decorative.
    """

    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)

    @property
    def total_tokens(self) -> int:
        """Total tokens billed for the call."""
        return self.prompt_tokens + self.completion_tokens


class CompletionResult(BaseModel):
    """The outcome of a non-streaming completion."""

    text: str
    model: str
    usage: TokenUsage
    finish_reason: FinishReason = "stop"
    latency_ms: float = Field(ge=0.0)


@runtime_checkable
class LLMProvider(Protocol):
    """What every language model provider must offer.

    ``structured(...)`` -- JSON-schema-constrained output -- is specified in Phase
    4 and is deliberately absent here rather than stubbed, because its contract
    depends on how NIM actually behaves with malformed output, which is not yet
    known. Adding it now would be inventing an API.
    """

    @property
    def name(self) -> str:
        """Short identifier for the provider, recorded on trace spans."""
        ...

    async def complete(
        self,
        messages: Sequence[LLMMessage],
        *,
        model: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> CompletionResult:
        """Run a chat completion to completion and return the whole result."""
        ...

    def stream(
        self,
        messages: Sequence[LLMMessage],
        *,
        model: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        """Yield text deltas as the model produces them."""
        ...
