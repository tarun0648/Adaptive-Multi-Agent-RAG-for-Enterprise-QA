"""Integration tests against the real containerised stack.

These talk to MySQL, Redis and Qdrant over the network. They are the tests that
prove the Phase 1 plumbing works; everything else in this suite would pass
against a mock.
"""

from __future__ import annotations

import uuid

import pytest
from qdrant_client.models import PointStruct
from sqlalchemy import func, select, text

from argus.db.models.organization import Organization

pytestmark = pytest.mark.integration

# Written and rolled back by the transaction-isolation tests below. Uses a real
# table now that Phase 2 has a schema; the Phase 1 scratch table it replaced left
# an object behind that `alembic downgrade base` could not remove.
PROBE_SLUG = "rollback-probe"


async def _probe_count(session) -> int:
    statement = (
        select(func.count()).select_from(Organization).where(Organization.slug == PROBE_SLUG)
    )
    return int((await session.execute(statement)).scalar_one())


class TestMySQL:
    async def test_round_trips_a_query(self, db_session):
        result = await db_session.execute(text("SELECT 1 AS answer"))
        assert result.scalar_one() == 1

    async def test_server_is_mysql_8(self, db_session):
        version = (await db_session.execute(text("SELECT VERSION()"))).scalar_one()
        assert version.startswith("8.")

    async def test_charset_is_utf8mb4(self, db_session):
        # utf8mb3 silently mangles emoji, curly quotes and CJK in document text.
        charset = (await db_session.execute(text("SELECT @@character_set_database"))).scalar_one()
        assert charset == "utf8mb4"

    async def test_writes_are_visible_inside_the_test(self, db_session, migrated_database):
        db_session.add(Organization(name="Rollback probe", slug=PROBE_SLUG))
        await db_session.flush()
        assert await _probe_count(db_session) == 1

    async def test_previous_test_was_rolled_back(self, db_session, migrated_database):
        # Depends on the test above having inserted a row. If the rollback
        # fixture regressed, this is the test that catches it.
        assert await _probe_count(db_session) == 0

    async def test_commit_inside_a_test_is_still_rolled_back(self, db_session, migrated_database):
        db_session.add(Organization(name="Rollback probe", slug=PROBE_SLUG))
        # Code under test may legitimately commit; the outer transaction still
        # discards it because the session joined it via SAVEPOINT.
        await db_session.commit()
        assert await _probe_count(db_session) == 1

    async def test_commit_did_not_survive(self, db_session, migrated_database):
        assert await _probe_count(db_session) == 0


class TestRedis:
    async def test_set_and_get(self, redis_client):
        await redis_client.set("argus:test:key", b"value")
        assert await redis_client.get("argus:test:key") == b"value"

    async def test_responses_are_bytes_not_decoded_text(self, redis_client):
        # Phase 3 stores packed float32 embedding vectors; UTF-8 decoding them
        # would corrupt the data, so decode_responses must stay off.
        await redis_client.set("argus:test:binary", b"\xff\xfe\x00\x01")
        assert await redis_client.get("argus:test:binary") == b"\xff\xfe\x00\x01"

    async def test_expiry_is_supported(self, redis_client):
        await redis_client.set("argus:test:ttl", b"v", ex=60)
        assert 0 < await redis_client.ttl("argus:test:ttl") <= 60

    async def test_database_is_flushed_between_tests(self, redis_client):
        assert await redis_client.get("argus:test:key") is None


class TestQdrant:
    async def test_collection_is_created_empty(self, qdrant_client, qdrant_collection):
        info = await qdrant_client.get_collection(qdrant_collection)
        assert info.points_count == 0

    async def test_collection_dimension_matches_configuration(
        self, qdrant_client, qdrant_collection, settings
    ):
        # A mismatch here surfaces in Phase 3 as an opaque upsert failure.
        info = await qdrant_client.get_collection(qdrant_collection)
        assert info.config.params.vectors.size == settings.embeddings.dimension

    async def test_upsert_and_search(self, qdrant_client, qdrant_collection, settings):
        dimension = settings.embeddings.dimension
        await qdrant_client.upsert(
            collection_name=qdrant_collection,
            points=[
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector=[1.0] + [0.0] * (dimension - 1),
                    payload={"org_id": 1, "text": "annual leave"},
                ),
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector=[0.0, 1.0] + [0.0] * (dimension - 2),
                    payload={"org_id": 2, "text": "expenses"},
                ),
            ],
            wait=True,
        )
        hits = await qdrant_client.query_points(
            collection_name=qdrant_collection,
            query=[1.0] + [0.0] * (dimension - 1),
            limit=1,
        )
        assert hits.points[0].payload is not None
        assert hits.points[0].payload["text"] == "annual leave"

    async def test_payload_filter_restricts_results(
        self, qdrant_client, qdrant_collection, settings
    ):
        # This is the mechanism Phase 3 uses to enforce access control at the
        # vector store, so it is proven to work before anything depends on it.
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        dimension = settings.embeddings.dimension
        await qdrant_client.upsert(
            collection_name=qdrant_collection,
            points=[
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector=[1.0] + [0.0] * (dimension - 1),
                    payload={"org_id": 1, "text": "org one secret"},
                ),
            ],
            wait=True,
        )
        hits = await qdrant_client.query_points(
            collection_name=qdrant_collection,
            query=[1.0] + [0.0] * (dimension - 1),
            query_filter=Filter(must=[FieldCondition(key="org_id", match=MatchValue(value=2))]),
            limit=10,
        )
        assert hits.points == []
