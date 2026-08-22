"""A deterministic in-process LLM provider for tests.

Every later phase leans on this, so it is shipped code under mypy and coverage
rather than a fixture hidden in ``conftest.py``. Phase 4 promotes it alongside the
real NIM provider.

It supports the four things tests actually need:

* **Scripted responses** -- a FIFO queue, so a multi-step agent loop in Phase 6
  can be driven turn by turn with exact control over what the "model" says.
* **Recorded calls** -- assert on how the system prompted the model, which is the
  only way to test prompt construction without a live endpoint.
* **Simulated failures** -- queue an exception to test retry, circuit-breaking and
  graceful degradation (Phase 4 and Phase 10) without waiting for a real 429.
* **Simulated latency and token counts** -- so cost and timing code paths execute
  against non-zero numbers instead of zeros that hide arithmetic bugs.

Token counts are estimated at 4 characters per token. That is an approximation,
not a real tokenizer, and it is used **only** by this fake -- never for a real
measurement. Real counts come from the provider response in Phase 4.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field

from argus.errors import LLMError
from argus.llm.base import CompletionResult, FinishReason, LLMMessage, TokenUsage

_CHARS_PER_TOKEN = 4


class FakeLLMExhaustedError(LLMError):
    """The fake ran out of scripted responses and has no default.

    Raised loudly on purpose: a test that consumes more model calls than it
    scripted has almost certainly changed behaviour, and silently returning an
    empty string would let that change pass unnoticed.
    """

    code = "fake_llm_exhausted"


def estimate_tokens(text: str) -> int:
    """Approximate a token count from character length (fake provider only)."""
    return max(1, len(text) // _CHARS_PER_TOKEN)


@dataclass(frozen=True)
class RecordedCall:
    """A call the system made to the provider, captured for assertions."""

    messages: tuple[LLMMessage, ...]
    model: str
    temperature: float
    max_tokens: int | None
    streamed: bool

    @property
    def prompt_text(self) -> str:
        """All message contents joined, for substring assertions in tests."""
        return "\n".join(message.content for message in self.messages)

    def message_with_role(self, role: str) -> LLMMessage | None:
        """Return the first message with ``role``, or ``None``."""
        return next((m for m in self.messages if m.role == role), None)


@dataclass
class ScriptedResponse:
    """One queued outcome: either text to return or an exception to raise."""

    text: str = ""
    error: Exception | None = None
    latency_ms: float = 0.0
    finish_reason: FinishReason = "stop"
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


@dataclass
class FakeLLMProvider:
    """Deterministic provider driven by a queue of scripted responses."""

    default_response: str | None = None
    default_latency_ms: float = 0.0
    simulate_latency: bool = False
    _queue: deque[ScriptedResponse] = field(default_factory=deque, repr=False)
    _calls: list[RecordedCall] = field(default_factory=list, repr=False)

    @property
    def name(self) -> str:
        """Provider identifier recorded on trace spans."""
        return "fake"

    # -- scripting ---------------------------------------------------------

    def queue_response(
        self,
        text: str,
        *,
        latency_ms: float | None = None,
        finish_reason: FinishReason = "stop",
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
    ) -> FakeLLMProvider:
        """Queue one successful response. Returns self so calls can chain."""
        self._queue.append(
            ScriptedResponse(
                text=text,
                latency_ms=self.default_latency_ms if latency_ms is None else latency_ms,
                finish_reason=finish_reason,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )
        )
        return self

    def queue_responses(self, *texts: str) -> FakeLLMProvider:
        """Queue several successful responses in order."""
        for text in texts:
            self.queue_response(text)
        return self

    def queue_error(self, error: Exception, *, latency_ms: float | None = None) -> FakeLLMProvider:
        """Queue a failure. The exception is raised from the next call."""
        self._queue.append(
            ScriptedResponse(
                error=error,
                latency_ms=self.default_latency_ms if latency_ms is None else latency_ms,
            )
        )
        return self

    def reset(self) -> None:
        """Clear queued responses and recorded calls."""
        self._queue.clear()
        self._calls.clear()

    # -- inspection --------------------------------------------------------

    @property
    def calls(self) -> list[RecordedCall]:
        """Every call made to this provider, in order."""
        return list(self._calls)

    @property
    def call_count(self) -> int:
        """How many times the provider was called."""
        return len(self._calls)

    @property
    def pending(self) -> int:
        """How many scripted responses remain unconsumed."""
        return len(self._queue)

    @property
    def last_call(self) -> RecordedCall | None:
        """The most recent call, or ``None`` if there was none."""
        return self._calls[-1] if self._calls else None

    # -- provider protocol -------------------------------------------------

    async def complete(
        self,
        messages: Sequence[LLMMessage],
        *,
        model: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> CompletionResult:
        """Return the next scripted response, or raise its scripted error."""
        self._record(messages, model, temperature, max_tokens, streamed=False)
        scripted = self._next_scripted()
        started = time.perf_counter()
        await self._simulate(scripted.latency_ms)
        if scripted.error is not None:
            raise scripted.error

        prompt_text = "\n".join(message.content for message in messages)
        usage = TokenUsage(
            prompt_tokens=(
                estimate_tokens(prompt_text)
                if scripted.prompt_tokens is None
                else scripted.prompt_tokens
            ),
            completion_tokens=(
                estimate_tokens(scripted.text)
                if scripted.completion_tokens is None
                else scripted.completion_tokens
            ),
        )
        elapsed_ms = (time.perf_counter() - started) * 1000
        return CompletionResult(
            text=scripted.text,
            model=model,
            usage=usage,
            finish_reason=scripted.finish_reason,
            # Report the scripted latency when one was requested so cost/latency
            # assertions are deterministic; otherwise report what actually elapsed.
            latency_ms=scripted.latency_ms or elapsed_ms,
        )

    async def stream(
        self,
        messages: Sequence[LLMMessage],
        *,
        model: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        """Yield the next scripted response word by word."""
        self._record(messages, model, temperature, max_tokens, streamed=True)
        scripted = self._next_scripted()
        if scripted.error is not None:
            await self._simulate(scripted.latency_ms)
            raise scripted.error

        words = scripted.text.split(" ")
        # Latency is spread across chunks so a consumer measuring time-to-first
        # -token sees something realistic rather than everything arriving at once.
        per_chunk_ms = scripted.latency_ms / len(words) if words else 0.0
        for index, word in enumerate(words):
            await self._simulate(per_chunk_ms)
            yield word if index == 0 else f" {word}"

    # -- internals ---------------------------------------------------------

    def _record(
        self,
        messages: Sequence[LLMMessage],
        model: str,
        temperature: float,
        max_tokens: int | None,
        *,
        streamed: bool,
    ) -> None:
        self._calls.append(
            RecordedCall(
                messages=tuple(messages),
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                streamed=streamed,
            )
        )

    def _next_scripted(self) -> ScriptedResponse:
        if self._queue:
            return self._queue.popleft()
        if self.default_response is not None:
            return ScriptedResponse(
                text=self.default_response,
                latency_ms=self.default_latency_ms,
            )
        raise FakeLLMExhaustedError(
            f"FakeLLMProvider has no scripted response left (call #{len(self._calls)}). "
            "Queue one with queue_response(...) or set default_response.",
            details={"calls_made": len(self._calls)},
        )

    async def _simulate(self, latency_ms: float) -> None:
        if self.simulate_latency and latency_ms > 0:
            await asyncio.sleep(latency_ms / 1000)
