"""The embedding cache and encoder.

Caching embeddings is unusually safe -- the same text through the same model
gives the same vector forever, so there is no invalidation problem -- and
unusually valuable, because encoding on CPU is the slowest step in ingestion.
The tests below are mostly about the two ways that goes wrong: serving a vector
computed by a *different* model, and reporting cache hits inaccurately so a
benchmark cannot tell a warm run from a cold one.
"""

from __future__ import annotations

import pytest

from argus.embeddings.cache import EmbeddingCache, cache_key, pack, unpack

pytestmark = pytest.mark.integration

MODEL = "BAAI/bge-small-en-v1.5"
TEXTS = [
    "Employees accrue twenty-five days of annual leave per calendar year.",
    "Expense claims must be submitted within ninety days.",
    "Laptops must be encrypted at rest.",
]


@pytest.fixture
async def cache(redis_client) -> EmbeddingCache:
    return EmbeddingCache(redis_client, model=MODEL, ttl_seconds=60)


class TestPacking:
    def test_round_trip(self):
        vector = [0.1, -0.25, 1.0, 0.0]
        assert unpack(pack(vector)) == pytest.approx(vector)

    def test_packed_form_is_compact(self):
        # float32, not JSON: 384 floats is 1536 bytes packed and roughly 8KB as
        # JSON text, and unpacking is faster than parsing.
        assert len(pack([0.0] * 384)) == 384 * 4

    def test_binary_safety(self):
        # These bytes are not valid UTF-8. If the Redis client were configured
        # with decode_responses=True they would be silently corrupted.
        blob = pack([-1.5, 2.5])
        assert unpack(blob) == pytest.approx([-1.5, 2.5])


class TestCacheKeys:
    def test_same_text_same_key(self):
        assert cache_key(MODEL, "hello") == cache_key(MODEL, "hello")

    def test_different_text_different_key(self):
        assert cache_key(MODEL, "hello") != cache_key(MODEL, "hello ")

    def test_the_model_is_part_of_the_key(self):
        # Two models produce different vectors, of possibly different widths, for
        # the same string. Serving one where the other is expected corrupts the
        # index silently.
        assert cache_key("model-a", "hello") != cache_key("model-b", "hello")

    def test_keys_are_namespaced(self):
        assert cache_key(MODEL, "hello").startswith("argus:emb:")


class TestCacheHitsAndMisses:
    async def test_everything_misses_on_a_cold_cache(self, cache):
        found, stats = await cache.get_many(TEXTS)
        assert found == {}
        assert stats.hits == 0
        assert stats.misses == len(TEXTS)
        assert stats.hit_rate == 0.0

    async def test_stored_vectors_are_returned_by_index(self, cache):
        await cache.set_many([(TEXTS[0], [0.1, 0.2]), (TEXTS[2], [0.3, 0.4])])
        found, stats = await cache.get_many(TEXTS)
        assert set(found) == {0, 2}
        assert found[0] == pytest.approx([0.1, 0.2])
        assert stats.hits == 2
        assert stats.misses == 1

    async def test_hit_rate_is_reported(self, cache):
        await cache.set_many([(TEXTS[0], [0.1])])
        _found, stats = await cache.get_many(TEXTS)
        assert stats.hit_rate == pytest.approx(1 / 3)

    async def test_an_empty_batch_is_not_a_division_by_zero(self, cache):
        found, stats = await cache.get_many([])
        assert found == {}
        assert stats.hit_rate == 0.0


class TestEncoderIntegration:
    async def test_encoding_produces_the_configured_dimension(self, encoder, settings):
        result = await encoder.encode(TEXTS[:1], use_cache=False)
        assert result.dimension == settings.embeddings.dimension

    async def test_vectors_are_normalised(self, encoder):
        # bge is trained for cosine similarity and the collection is created with
        # Distance.COSINE; unnormalised vectors would make the weighted fusion's
        # assumption about score range wrong.
        result = await encoder.encode(TEXTS[:1], use_cache=False)
        magnitude = sum(value * value for value in result.vectors[0]) ** 0.5
        assert magnitude == pytest.approx(1.0, abs=1e-3)

    async def test_encoding_is_deterministic(self, encoder):
        first = await encoder.encode(TEXTS[:1], use_cache=False)
        second = await encoder.encode(TEXTS[:1], use_cache=False)
        assert first.vectors[0] == pytest.approx(second.vectors[0], abs=1e-6)

    async def test_semantically_close_texts_are_close_in_vector_space(self, encoder):
        result = await encoder.encode(
            [
                "How much annual leave do I get?",
                "Employees accrue twenty-five days of annual leave.",
                "Laptops must be encrypted at rest.",
            ],
            use_cache=False,
        )
        related = sum(a * b for a, b in zip(result.vectors[0], result.vectors[1], strict=True))
        unrelated = sum(a * b for a, b in zip(result.vectors[0], result.vectors[2], strict=True))
        # A sanity check on the model itself: if this ever fails, the wrong
        # model is loaded and every retrieval number is meaningless.
        assert related > unrelated

    async def test_cache_hits_are_reported_and_skip_recomputation(self, settings, redis_client):
        from argus.embeddings.encoder import Encoder

        instance = Encoder(
            settings.embeddings,
            cache=EmbeddingCache(redis_client, model=MODEL, ttl_seconds=60),
        )
        try:
            cold = await instance.encode(TEXTS)
            assert cold.cache.hits == 0
            assert cold.computed == len(TEXTS)

            warm = await instance.encode(TEXTS)
            assert warm.cache.hits == len(TEXTS)
            assert warm.computed == 0
            # A warm run and a cold run have very different cost and latency
            # profiles; a benchmark that cannot distinguish them is fiction.
            assert warm.encode_ms == 0.0
            assert warm.vectors[0] == pytest.approx(cold.vectors[0], abs=1e-6)
        finally:
            instance.shutdown()

    async def test_a_partially_warm_batch_computes_only_the_misses(self, settings, redis_client):
        from argus.embeddings.encoder import Encoder

        instance = Encoder(
            settings.embeddings,
            cache=EmbeddingCache(redis_client, model=MODEL, ttl_seconds=60),
        )
        try:
            await instance.encode(TEXTS[:2])
            result = await instance.encode(TEXTS)
            assert result.cache.hits == 2
            assert result.computed == 1
            assert all(vector for vector in result.vectors)
        finally:
            instance.shutdown()

    async def test_cache_can_be_bypassed(self, settings, redis_client):
        from argus.embeddings.encoder import Encoder

        instance = Encoder(
            settings.embeddings,
            cache=EmbeddingCache(redis_client, model=MODEL, ttl_seconds=60),
        )
        try:
            await instance.encode(TEXTS)
            result = await instance.encode(TEXTS, use_cache=False)
            assert result.cache.hits == 0
            assert result.computed == len(TEXTS)
        finally:
            instance.shutdown()

    async def test_an_empty_input_returns_nothing(self, encoder):
        result = await encoder.encode([])
        assert result.vectors == []
        assert result.dimension == 0


class TestCacheDegradation:
    async def test_a_broken_cache_degrades_to_a_miss(self, settings):
        from argus.embeddings.encoder import Encoder
        from tests.test_auth_resilience import BrokenRedis

        cache = EmbeddingCache(BrokenRedis(), model=MODEL, ttl_seconds=60)  # type: ignore[arg-type]
        instance = Encoder(settings.embeddings, cache=cache)
        try:
            # A cache that takes the system down when it is unreachable is not a
            # cache. The vectors are still correct, just slower to obtain.
            result = await instance.encode(TEXTS[:1])
            assert result.vectors[0]
            assert result.cache.errors == 1
        finally:
            instance.shutdown()
