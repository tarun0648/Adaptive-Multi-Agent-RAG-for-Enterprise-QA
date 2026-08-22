"""The fake LLM provider.

Tested thoroughly on purpose: every architecture, agent and evaluation test from
Phase 5 onward asserts against this object. A bug here would produce confident,
wrong conclusions everywhere downstream.
"""

from __future__ import annotations

import time

import pytest

from argus.errors import LLMError
from argus.llm import CompletionResult, FakeLLMExhaustedError, FakeLLMProvider, LLMMessage
from argus.llm.base import LLMProvider
from argus.llm.fake import estimate_tokens

MESSAGES = [
    LLMMessage(role="system", content="You are a helpful assistant."),
    LLMMessage(role="user", content="What is the leave policy?"),
]


class TestProtocolConformance:
    def test_fake_satisfies_the_provider_protocol(self, fake_llm):
        # runtime_checkable Protocols only check attribute presence, which is
        # exactly the guard we want here; mypy --strict checks the signatures.
        assert isinstance(fake_llm, LLMProvider)

    def test_name_is_reported(self, fake_llm):
        assert fake_llm.name == "fake"


class TestScriptedResponses:
    async def test_returns_queued_response(self, fake_llm):
        fake_llm.queue_response("Twenty-five days.")
        result = await fake_llm.complete(MESSAGES, model="test-model")
        assert isinstance(result, CompletionResult)
        assert result.text == "Twenty-five days."
        assert result.model == "test-model"

    async def test_responses_are_returned_in_fifo_order(self, fake_llm):
        fake_llm.queue_responses("first", "second", "third")
        texts = [(await fake_llm.complete(MESSAGES, model="m")).text for _ in range(3)]
        assert texts == ["first", "second", "third"]

    async def test_default_response_used_when_queue_is_empty(self):
        provider = FakeLLMProvider(default_response="fallback")
        assert (await provider.complete(MESSAGES, model="m")).text == "fallback"
        assert (await provider.complete(MESSAGES, model="m")).text == "fallback"

    async def test_queue_takes_precedence_over_default(self):
        provider = FakeLLMProvider(default_response="fallback")
        provider.queue_response("scripted")
        assert (await provider.complete(MESSAGES, model="m")).text == "scripted"
        assert (await provider.complete(MESSAGES, model="m")).text == "fallback"

    async def test_exhaustion_raises_loudly(self, fake_llm):
        # Silently returning "" would let a behaviour change slip past a test
        # that stopped scripting enough turns.
        with pytest.raises(FakeLLMExhaustedError) as excinfo:
            await fake_llm.complete(MESSAGES, model="m")
        assert "no scripted response" in str(excinfo.value)

    async def test_exhaustion_error_is_an_llm_error(self, fake_llm):
        assert issubclass(FakeLLMExhaustedError, LLMError)

    def test_pending_counts_unconsumed_responses(self, fake_llm):
        fake_llm.queue_responses("a", "b")
        assert fake_llm.pending == 2

    def test_queue_methods_chain(self, fake_llm):
        assert fake_llm.queue_response("a").queue_response("b").pending == 2


class TestCallRecording:
    async def test_records_every_call(self, fake_llm):
        fake_llm.queue_responses("a", "b")
        await fake_llm.complete(MESSAGES, model="m1", temperature=0.3)
        await fake_llm.complete(MESSAGES, model="m2", max_tokens=64)
        assert fake_llm.call_count == 2
        assert [call.model for call in fake_llm.calls] == ["m1", "m2"]
        assert fake_llm.calls[0].temperature == 0.3
        assert fake_llm.calls[1].max_tokens == 64

    async def test_records_messages_for_prompt_assertions(self, fake_llm):
        fake_llm.queue_response("ok")
        await fake_llm.complete(MESSAGES, model="m")
        call = fake_llm.last_call
        assert call is not None
        assert "leave policy" in call.prompt_text
        system = call.message_with_role("system")
        assert system is not None
        assert system.content.startswith("You are")

    async def test_message_with_role_returns_none_when_absent(self, fake_llm):
        fake_llm.queue_response("ok")
        await fake_llm.complete([LLMMessage(role="user", content="hi")], model="m")
        call = fake_llm.last_call
        assert call is not None
        assert call.message_with_role("system") is None

    def test_last_call_is_none_before_any_call(self, fake_llm):
        assert fake_llm.last_call is None

    async def test_streaming_calls_are_marked(self, fake_llm):
        fake_llm.queue_response("hello world")
        async for _ in fake_llm.stream(MESSAGES, model="m"):
            pass
        call = fake_llm.last_call
        assert call is not None
        assert call.streamed is True

    async def test_reset_clears_queue_and_history(self, fake_llm):
        fake_llm.queue_response("a")
        await fake_llm.complete(MESSAGES, model="m")
        fake_llm.queue_response("b")
        fake_llm.reset()
        assert fake_llm.call_count == 0
        assert fake_llm.pending == 0


class TestFailureInjection:
    async def test_queued_error_is_raised(self, fake_llm):
        fake_llm.queue_error(LLMError("rate limited"))
        with pytest.raises(LLMError, match="rate limited"):
            await fake_llm.complete(MESSAGES, model="m")

    async def test_failure_then_success_models_a_retry(self, fake_llm):
        fake_llm.queue_error(LLMError("503")).queue_response("recovered")
        with pytest.raises(LLMError):
            await fake_llm.complete(MESSAGES, model="m")
        assert (await fake_llm.complete(MESSAGES, model="m")).text == "recovered"

    async def test_failed_calls_are_still_recorded(self, fake_llm):
        fake_llm.queue_error(LLMError("boom"))
        with pytest.raises(LLMError):
            await fake_llm.complete(MESSAGES, model="m")
        assert fake_llm.call_count == 1

    async def test_streaming_can_fail(self, fake_llm):
        fake_llm.queue_error(LLMError("stream died"))
        with pytest.raises(LLMError, match="stream died"):
            async for _ in fake_llm.stream(MESSAGES, model="m"):
                pass


class TestTokenAccounting:
    async def test_token_counts_are_non_zero(self, fake_llm):
        # Zeros would let a cost-arithmetic bug (multiplying by zero) pass.
        fake_llm.queue_response("a reasonably long answer about leave policy")
        usage = (await fake_llm.complete(MESSAGES, model="m")).usage
        assert usage.prompt_tokens > 0
        assert usage.completion_tokens > 0

    async def test_total_tokens_is_the_sum(self, fake_llm):
        fake_llm.queue_response("answer")
        usage = (await fake_llm.complete(MESSAGES, model="m")).usage
        assert usage.total_tokens == usage.prompt_tokens + usage.completion_tokens

    async def test_explicit_token_counts_are_honoured(self, fake_llm):
        fake_llm.queue_response("x", prompt_tokens=1234, completion_tokens=56)
        usage = (await fake_llm.complete(MESSAGES, model="m")).usage
        assert usage.prompt_tokens == 1234
        assert usage.completion_tokens == 56

    def test_estimate_is_deterministic_and_never_zero(self):
        assert estimate_tokens("abcdefgh") == estimate_tokens("abcdefgh")
        assert estimate_tokens("") == 1
        assert estimate_tokens("a" * 400) == 100


class TestLatencySimulation:
    async def test_latency_is_reported_without_being_slept(self, fake_llm):
        # simulate_latency defaults to False so the suite stays fast while cost
        # and timing code still sees realistic non-zero numbers.
        fake_llm.queue_response("x", latency_ms=250.0)
        started = time.perf_counter()
        result = await fake_llm.complete(MESSAGES, model="m")
        elapsed_ms = (time.perf_counter() - started) * 1000
        assert result.latency_ms == 250.0
        assert elapsed_ms < 100

    async def test_latency_is_actually_slept_when_enabled(self):
        provider = FakeLLMProvider(simulate_latency=True)
        provider.queue_response("x", latency_ms=50.0)
        started = time.perf_counter()
        await provider.complete(MESSAGES, model="m")
        assert (time.perf_counter() - started) * 1000 >= 45

    async def test_default_latency_applies_to_queued_responses(self):
        provider = FakeLLMProvider(default_latency_ms=42.0)
        provider.queue_response("x")
        assert (await provider.complete(MESSAGES, model="m")).latency_ms == 42.0


class TestStreaming:
    async def test_stream_yields_incrementally_and_reassembles(self, fake_llm):
        fake_llm.queue_response("the leave policy is generous")
        chunks = [chunk async for chunk in fake_llm.stream(MESSAGES, model="m")]
        assert len(chunks) > 1
        assert "".join(chunks) == "the leave policy is generous"

    async def test_single_word_streams_as_one_chunk(self, fake_llm):
        fake_llm.queue_response("yes")
        chunks = [chunk async for chunk in fake_llm.stream(MESSAGES, model="m")]
        assert chunks == ["yes"]

    async def test_stream_consumes_one_queued_response(self, fake_llm):
        fake_llm.queue_responses("first", "second")
        async for _ in fake_llm.stream(MESSAGES, model="m"):
            pass
        assert (await fake_llm.complete(MESSAGES, model="m")).text == "second"
